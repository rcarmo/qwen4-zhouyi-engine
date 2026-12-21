#include "engine.h"
#include "quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GATE_UP_EXPERT_BYTES ((QWEN4_N_EMBD * QWEN4_FFN_EXP / 256u) * 84u)   /* 344064 B */
#define DOWN_EXPERT_BYTES    ((QWEN4_FFN_EXP * QWEN4_N_EMBD / 256u) * 144u)  /* 589824 B */

static double profile_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

int forward_pass_init(forward_pass_ctx *ctx, const gguf_model_set *set,
                      size_t cache_slots, size_t cache_bytes) {
    if (!ctx || !set || set->n_shards <= 0) return -1;
    memset(ctx, 0, sizeof(*ctx));

    ctx->num_blocks = QWEN4_N_BLOCKS;
    ctx->hidden_dim = QWEN4_N_EMBD;
    ctx->intermediate_dim = QWEN4_FFN_EXP;
    ctx->vocab_size = QWEN4_VOCAB_SIZE;
    ctx->num_experts = QWEN4_N_EXPERTS;
    ctx->rms_eps = QWEN4_DEFAULT_RMS_EPS;
    ctx->expert_weights_scale = 1.0f;

    /* Read checkpoint hparams when present in shard 0 KV section */
    float kv_eps = 0.0f, kv_scale = 0.0f;
    if (gguf_set_get_f32(set, "qwen4exp.attention.layer_norm_rms_epsilon", &kv_eps) == 0 && kv_eps > 0.0f) {
        ctx->rms_eps = kv_eps;
    }
    if (gguf_set_get_f32(set, "qwen4exp.expert_weights_scale", &kv_scale) == 0 && kv_scale > 0.0f) {
        ctx->expert_weights_scale = kv_scale;
    }

    const uint64_t embd_dims[2] = {QWEN4_N_EMBD, QWEN4_VOCAB_SIZE};
    ctx->token_embd_weight = gguf_set_require_tensor(set, "token_embd.weight",
                                                     GGML_T_Q8_0, 2, embd_dims, NULL);
    ctx->output_weight = gguf_set_require_tensor(set, "output.weight",
                                                 GGML_T_Q8_0, 2, embd_dims, NULL);
    if (!ctx->token_embd_weight || !ctx->output_weight) goto fail;

    if (hc_bind_head(&ctx->output_hc, set, ctx->rms_eps) != 0) goto fail;

    if (cache_slots == 0) cache_slots = QWEN4_DEFAULT_CACHE_SLOTS;
    if (cache_bytes == 0) cache_bytes = QWEN4_DEFAULT_CACHE_BYTES;
    if (expert_cache_init(&ctx->expert_cache, cache_slots, cache_bytes) != 0) goto fail;

    const uint64_t router_dims[2] = {QWEN4_N_EMBD, QWEN4_N_EXPERTS};
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        qwen4_block_ctx *blk = &ctx->blocks[b];
        blk->is_qsa = qwen4_is_qsa_block(b);

        if (ple_init(&blk->ple, set, b) != 0) goto fail;
        if (hc_bind_stage(&blk->hc_attn, set, b, 0, ctx->rms_eps) != 0) goto fail;
        if (hc_bind_stage(&blk->hc_ffn,  set, b, 1, ctx->rms_eps) != 0) goto fail;

        if (blk->is_qsa) {
            if (attention_init(&blk->qsa, set, b, ctx->rms_eps) != 0) goto fail;
        } else {
            if (ssm_init(&blk->ssm, set, b, ctx->rms_eps) != 0) goto fail;
        }

        char rname[64];
        snprintf(rname, sizeof(rname), "blk.%d.ffn_gate_inp.weight", b);
        const float *rw = gguf_set_require_tensor(set, rname, GGML_T_F32, 2, router_dims, NULL);
        if (!rw || expert_router_init(&blk->router, rw, b, ctx->expert_weights_scale) != 0) goto fail;

        if (shared_expert_init_set(&blk->shared_expert, set, b) != 0) goto fail;

        size_t gs = 0, us = 0, ds = 0;
        const void *gd = NULL, *ud = NULL, *dd = NULL;
        if (layer_load_experts_set(set, b, &gd, &gs, &ud, &us, &dd, &ds) != 0) goto fail;
        if (gs != QWEN4_N_EXPERTS * GATE_UP_EXPERT_BYTES ||
            us != QWEN4_N_EXPERTS * GATE_UP_EXPERT_BYTES ||
            ds != QWEN4_N_EXPERTS * DOWN_EXPERT_BYTES) {
            goto fail;
        }
        blk->gate_exps = (const uint8_t *) gd;
        blk->up_exps   = (const uint8_t *) ud;
        blk->down_exps = (const uint8_t *) dd;
    }

    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            ctx->kv_cache[b] = qwen4_attention_state_create(QWEN4_DEFAULT_CONTEXT);
            if (!ctx->kv_cache[b]) goto fail;
        } else {
            ctx->ssm_state[b] = qwen4_recurrent_state_create();
            if (!ctx->ssm_state[b]) goto fail;
        }
    }
    return 0;

fail:
    forward_pass_cleanup(ctx);
    return -1;
}

static inline int qwen4_ssm_slot(int b) {
    return b - (b / 4);
}

void forward_pass_reset(forward_pass_ctx *ctx) {
    if (!ctx) return;
    ctx->pos = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) qwen4_attention_state_reset(ctx->kv_cache[b]);
        else qwen4_recurrent_state_reset(ctx->ssm_state[b]);
    }
}

int forward_pass_truncate_kv(forward_pass_ctx *ctx, int new_pos) {
    if (!ctx || new_pos < 0 || new_pos > ctx->pos) return -1;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            if (qwen4_attention_state_truncate(ctx->kv_cache[b], (size_t) new_pos) != 0)
                return -1;
        }
    }
    ctx->pos = new_pos;
    return 0;
}

int qwen4_checkpoint_save(const forward_pass_ctx *ctx, const float *mtp_pending_h,
                          qwen4_state_checkpoint *ckpt) {
    if (!ctx || !ckpt || ctx->pos < 0) return -1;
    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static)
#endif
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        const qwen4_recurrent_state *st = (const qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(ckpt->ssm[s].conv_history, st->conv_history, sizeof(st->conv_history));
        memcpy(ckpt->ssm[s].delta_state, st->delta_state, sizeof(st->delta_state));
    }
    memset(&ckpt->ple, 0, sizeof(ckpt->ple));
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            const qwen4_recurrent_state *st = (const qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(ckpt->ple.ple_conv_history, st->ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(ckpt->ple.ple_prev_tokens, st->ple_prev_tokens, sizeof(st->ple_prev_tokens));
            ckpt->ple.ple_prev_count = st->ple_prev_count;
            break;
        }
    }
    if (mtp_pending_h) {
        memcpy(ckpt->mtp_pending_h, mtp_pending_h, QWEN4_HC_DIM * sizeof(float));
    } else {
        memset(ckpt->mtp_pending_h, 0, sizeof(ckpt->mtp_pending_h));
    }
    ckpt->pos = ctx->pos;
    ckpt->valid = 1;
    return 0;
}

int qwen4_checkpoint_restore(forward_pass_ctx *ctx, float *mtp_pending_h_out,
                             const qwen4_state_checkpoint *ckpt) {
    if (!ctx || !ckpt || !ckpt->valid || ckpt->pos < 0 || ckpt->pos > ctx->pos) return -1;
    if (forward_pass_truncate_kv(ctx, ckpt->pos) != 0) return -1;

    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static)
#endif
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        memcpy(st->delta_state, ckpt->ssm[s].delta_state, sizeof(st->delta_state));
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, ckpt->ple.ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens, ckpt->ple.ple_prev_tokens, sizeof(st->ple_prev_tokens));
            st->ple_prev_count = ckpt->ple.ple_prev_count;
            break;
        }
    }
    if (mtp_pending_h_out) {
        memcpy(mtp_pending_h_out, ckpt->mtp_pending_h, QWEN4_HC_DIM * sizeof(float));
    }
    return 0;
}

int forward_pass_fast_forward_accepted(forward_pass_ctx *ctx,
                                       const qwen4_state_checkpoint *post_t0_ckpt,
                                       const int *draft_tokens, int accepted) {
    if (!ctx || !post_t0_ckpt || !post_t0_ckpt->valid || !draft_tokens || accepted <= 0)
        return -1;
    const int target_pos = post_t0_ckpt->pos + accepted;
    if (post_t0_ckpt->pos < 0 || target_pos > ctx->pos) return -1;

    /* 1. Truncate QSA KV/indexer caches directly to `target_pos` (already computed causally!) */
    if (forward_pass_truncate_kv(ctx, target_pos) != 0) return -1;

    /* 2. Restore recurrent + PLE state to post-t=0 (`post_t0_ckpt->pos`), then fast-forward
     *    only the L2-resident GDN states + PLE history across `accepted` verified steps! */
    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static)
#endif
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, post_t0_ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        memcpy(st->delta_state, post_t0_ckpt->ssm[s].delta_state, sizeof(st->delta_state));
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, post_t0_ckpt->ple.ple_conv_history,
                   sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens, post_t0_ckpt->ple.ple_prev_tokens,
                   sizeof(st->ple_prev_tokens));
            st->ple_prev_count = post_t0_ckpt->ple.ple_prev_count;
            if (ple_fast_forward(&ctx->blocks[b].ple, st, draft_tokens, (size_t) accepted) != 0)
                return -1;
            break;
        }
    }
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        if (ssm_fast_forward(&ctx->blocks[b].ssm, ctx->ssm_state[b], accepted) != 0)
            return -1;
    }
    ctx->pos = target_pos;
    return 0;
}

void forward_pass_engram_stats(const forward_pass_ctx *ctx, uint64_t *hits, uint64_t *misses) {
    uint64_t h = 0, m = 0;
    if (ctx) {
        for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
            if (ctx->blocks[b].ple.enabled) {
                h += ctx->blocks[b].ple.engram_hits;
                m += ctx->blocks[b].ple.engram_misses;
            }
        }
    }
    if (hits) *hits = h;
    if (misses) *misses = m;
}

void forward_pass_cleanup(forward_pass_ctx *ctx) {
    if (!ctx) return;
    hc_cleanup(&ctx->output_hc);
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        ple_cleanup(&ctx->blocks[b].ple);
        hc_cleanup(&ctx->blocks[b].hc_attn);
        hc_cleanup(&ctx->blocks[b].hc_ffn);
        attention_cleanup(&ctx->blocks[b].qsa);
        ssm_cleanup(&ctx->blocks[b].ssm);
        expert_router_cleanup(&ctx->blocks[b].router);
        shared_expert_cleanup(&ctx->blocks[b].shared_expert);
        qwen4_attention_state_free(ctx->kv_cache[b]);
        ctx->kv_cache[b] = NULL;
        qwen4_recurrent_state_free(ctx->ssm_state[b]);
        ctx->ssm_state[b] = NULL;
    }
    expert_cache_cleanup(&ctx->expert_cache);
    memset(ctx, 0, sizeof(*ctx));
}

int engine_embed_token(const forward_pass_ctx *ctx, int token_id, float *out_embd_2048) {
    if (!ctx || !ctx->token_embd_weight || !out_embd_2048) return -1;
    if (token_id < 0 || token_id >= ctx->vocab_size) return -1;

    /* Q8_0 row stride is 2048 / 32 * 34 = 2176 bytes (NOT 2048 bytes!). */
    size_t row_bytes = q8_size((size_t) ctx->hidden_dim);
    if (row_bytes == 0) return -1;
    const uint8_t *row_ptr = ctx->token_embd_weight + (size_t) token_id * row_bytes;
    return q8_dequant(row_ptr, out_embd_2048, (size_t) ctx->hidden_dim);
}

static int run_packed_expert_rows(const uint8_t *x_q8k, size_t cnt,
                                  const uint8_t *gw, const uint8_t *uw,
                                  const uint8_t *dw, float *out_rows) {
    float gate_stack[8 * QWEN4_FFN_EXP];
    float up_stack[8 * QWEN4_FFN_EXP];
    float act_stack[8 * QWEN4_FFN_EXP];
    float *gate_out = cnt <= 8 ? gate_stack : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float *up_out   = cnt <= 8 ? up_stack   : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float *act      = cnt <= 8 ? act_stack  : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    int rc = -1;
    if (!gw || !uw || !dw || !gate_out || !up_out || !act) goto out;
    if (matmul_q2k_q8k_prequant(x_q8k, gw, gate_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0 ||
        matmul_q2k_q8k_prequant(x_q8k, uw, up_out,   cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0) goto out;
    for (size_t i = 0; i < cnt * QWEN4_FFN_EXP; i++) {
        float g = gate_out[i];
        act[i] = (g / (1.0f + expf(-g))) * up_out[i];
    }
    if (matmul_q4k_q8k(act, dw, out_rows, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) goto out;
    for (size_t d = 0; d < cnt * QWEN4_N_EMBD; d++) if (!isfinite(out_rows[d])) goto out;
    rc = 0;
out:
    if (gate_out != gate_stack) free(gate_out);
    if (up_out   != up_stack)   free(up_out);
    if (act      != act_stack)  free(act);
    return rc;
}

static int run_packed_expert(const uint8_t *x_q8k,
                             const uint8_t *gw, const uint8_t *uw,
                             const uint8_t *dw, float *out_2048) {
    return run_packed_expert_rows(x_q8k, 1, gw, uw, dw, out_2048);
}

int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out) {
    if (!ctx || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS || !ffn_in || !ffn_out || n_rows == 0)
        return -1;

    /* Full 24-row routes use the mixed Q2_K/Q4_K Zhouyi path; all other routes, missing
     * devices, and quarantined jobs continue on the verified CPU graph below. */
    const qwen4_block_ctx *blk = &ctx->blocks[block_idx];
    float scores_stack[QWEN4_N_EXPERTS];
    int   sel_ids_stack[QWEN4_TOP_K];
    float sel_w_stack[QWEN4_TOP_K];
    float sh_out_stack[QWEN4_N_EMBD];
    float *scores  = n_rows == 1 ? scores_stack  : malloc(n_rows * QWEN4_N_EXPERTS * sizeof(float));
    int   *sel_ids = n_rows == 1 ? sel_ids_stack : malloc(n_rows * QWEN4_TOP_K * sizeof(int));
    float *sel_w   = n_rows == 1 ? sel_w_stack   : malloc(n_rows * QWEN4_TOP_K * sizeof(float));
    float *sh_out  = n_rows == 1 ? sh_out_stack  : malloc(n_rows * QWEN4_N_EMBD * sizeof(float));
    int rc = -1;

    if (!scores || !sel_ids || !sel_w || !sh_out) goto cleanup;

    if (expert_router_select_rows(&blk->router, ffn_in, n_rows, scores, sel_ids, sel_w) != 0)
        goto cleanup;
    if (shared_expert_run_rows(&blk->shared_expert, ffn_in, n_rows, sh_out) != 0)
        goto cleanup;

    if (n_rows == 24 && ctx->npu_prefill && ctx->npu_prefill->ready) {
        if (prefill_run_routed_moe(ctx->npu_prefill, ffn_in, n_rows, sel_ids, sel_w,
                                   blk->gate_exps, blk->up_exps, blk->down_exps,
                                   ffn_out) == 0) {
            for (size_t i = 0; i < n_rows * QWEN4_N_EMBD; i++) {
                ffn_out[i] += sh_out[i];
                if (!isfinite(ffn_out[i])) goto cleanup;
            }
            rc = 0;
            goto cleanup;
        }
        /* Device missing, quarantined, short batches, or a contained job failure all fall
         * through to the already-verified CPU Q2_K/Q4_K graph. */
    }

    /* Multi-row MUL_MAT_ID expert grouping: stream each unique selected expert once across
     * all routed batch rows (critical for speculative verification & prompt prefill). */
    if (n_rows > 1) {
        size_t counts[QWEN4_N_EXPERTS];
        memset(counts, 0, sizeof(counts));
        const size_t total_assign = n_rows * QWEN4_TOP_K;
        for (size_t i = 0; i < total_assign; i++) counts[sel_ids[i]]++;

        int active_eids[QWEN4_N_EXPERTS];
        int eid_to_u[QWEN4_N_EXPERTS];
        size_t exp_offs[QWEN4_N_EXPERTS + 1];
        size_t n_active = 0;
        exp_offs[0] = 0;
        for (int e = 0; e < QWEN4_N_EXPERTS; e++) {
            if (counts[e] > 0) {
                eid_to_u[e] = (int) n_active;
                active_eids[n_active] = e;
                exp_offs[n_active + 1] = exp_offs[n_active] + counts[e];
                n_active++;
            } else {
                eid_to_u[e] = -1;
            }
        }
        const size_t per_exp_bytes = 2u * GATE_UP_EXPERT_BYTES + DOWN_EXPERT_BYTES;
        if (n_active * 3u <= ctx->expert_cache.max_entries &&
            n_active <= ctx->expert_cache.max_bytes / per_exp_bytes) {
            const size_t q8k_in_row  = (QWEN4_N_EMBD / 256u) * 292u;
            const size_t q8k_act_row = (QWEN4_FFN_EXP / 256u) * 292u;
            uint8_t *all_q8k     = malloc(n_rows * q8k_in_row);
            uint8_t *grouped_q8k = malloc(total_assign * q8k_in_row);
            float   *act_all     = malloc(total_assign * QWEN4_FFN_EXP * sizeof(float));
            uint8_t *act_q8k     = malloc(total_assign * q8k_act_row);
            size_t  *assign_tok  = malloc(total_assign * sizeof(size_t));
            int     *assign_slot = malloc(total_assign * sizeof(int));
            float   *all_exp_out = malloc(total_assign * QWEN4_N_EMBD * sizeof(float));
            const uint8_t *agw[QWEN4_N_EXPERTS], *auw[QWEN4_N_EXPERTS], *adw[QWEN4_N_EXPERTS];
            memset(agw, 0, sizeof(agw));
            memset(auw, 0, sizeof(auw));
            memset(adw, 0, sizeof(adw));

            if (!all_q8k || !grouped_q8k || !act_all || !act_q8k ||
                !assign_tok || !assign_slot || !all_exp_out) {
                free(all_q8k); free(grouped_q8k); free(act_all); free(act_q8k);
                free(assign_tok); free(assign_slot); free(all_exp_out);
                goto cleanup;
            }
            for (size_t t = 0; t < n_rows; t++) {
                q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, all_q8k + t * q8k_in_row, QWEN4_N_EMBD);
            }
            size_t cur_pos[QWEN4_N_EXPERTS];
            memcpy(cur_pos, exp_offs, n_active * sizeof(size_t));
            for (size_t t = 0; t < n_rows; t++) {
                for (int k = 0; k < QWEN4_TOP_K; k++) {
                    int u = eid_to_u[sel_ids[t * QWEN4_TOP_K + k]];
                    size_t p = cur_pos[u]++;
                    assign_tok[p] = t;
                    assign_slot[p] = k;
                    memcpy(grouped_q8k + p * q8k_in_row, all_q8k + t * q8k_in_row, q8k_in_row);
                }
            }
            int acq_ok = 1;
            for (size_t u = 0; u < n_active; u++) {
                int eid = active_eids[u];
                agw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                    blk->gate_exps + (size_t) eid * GATE_UP_EXPERT_BYTES, GATE_UP_EXPERT_BYTES, GGML_T_Q2_K);
                auw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                    blk->up_exps + (size_t) eid * GATE_UP_EXPERT_BYTES, GATE_UP_EXPERT_BYTES, GGML_T_Q2_K);
                adw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                    blk->down_exps + (size_t) eid * DOWN_EXPERT_BYTES, DOWN_EXPERT_BYTES, GGML_T_Q4_K);
                if (!agw[u] || !auw[u] || !adw[u]) { acq_ok = 0; break; }
            }
            int any_fail = !acq_ok;
            const size_t n_tiles = n_active * 4u;
            if (acq_ok) {
                /* Stage 1: 4x128 gate/up + SwiGLU tiles per active expert across all 8 cores */
#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static) reduction(|:any_fail)
#endif
                for (size_t tile = 0; tile < n_tiles; tile++) {
                    size_t u = tile / 4u;
                    size_t s = tile % 4u;
                    size_t off = exp_offs[u];
                    size_t cnt = exp_offs[u + 1] - off;
                    const size_t slice_n = QWEN4_FFN_EXP / 4u; /* 128 */
                    const size_t r0 = s * slice_n;
                    const size_t q2_row_bytes = (QWEN4_N_EMBD / 256u) * 84u;
                    float gs_stack[8 * 128], us_stack[8 * 128];
                    float *gs = cnt <= 8 ? gs_stack : malloc(cnt * slice_n * sizeof(float));
                    float *us = cnt <= 8 ? us_stack : malloc(cnt * slice_n * sizeof(float));
                    if (!gs || !us) {
                        if (gs != gs_stack) free(gs);
                        if (us != us_stack) free(us);
                        any_fail = 1;
                        continue;
                    }
                    if (matmul_q2k_q8k_prequant(grouped_q8k + off * q8k_in_row,
                                                agw[u] + r0 * q2_row_bytes,
                                                gs, cnt, slice_n, QWEN4_N_EMBD) != 0 ||
                        matmul_q2k_q8k_prequant(grouped_q8k + off * q8k_in_row,
                                                auw[u] + r0 * q2_row_bytes,
                                                us, cnt, slice_n, QWEN4_N_EMBD) != 0) {
                        any_fail = 1;
                    } else {
                        for (size_t r = 0; r < cnt; r++) {
                            float *dst_act = act_all + (off + r) * QWEN4_FFN_EXP + r0;
                            for (size_t i = 0; i < slice_n; i++) {
                                float g = gs[r * slice_n + i];
                                dst_act[i] = (g / (1.0f + expf(-g))) * us[r * slice_n + i];
                            }
                        }
                    }
                    if (gs != gs_stack) free(gs);
                    if (us != us_stack) free(us);
                }

                if (!any_fail) {
                    for (size_t p = 0; p < total_assign; p++) {
                        q8k_quant_row(act_all + p * QWEN4_FFN_EXP,
                                      act_q8k + p * q8k_act_row, QWEN4_FFN_EXP);
                    }
                    /* Stage 2: 4x512 Q4_K down tiles per active expert across all 8 cores */
#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static) reduction(|:any_fail)
#endif
                    for (size_t tile = 0; tile < n_tiles; tile++) {
                        size_t u = tile / 4u;
                        size_t s = tile % 4u;
                        size_t off = exp_offs[u];
                        size_t cnt = exp_offs[u + 1] - off;
                        const size_t slice_n = QWEN4_N_EMBD / 4u; /* 512 */
                        const size_t r0 = s * slice_n;
                        const size_t q4_row_bytes = (QWEN4_FFN_EXP / 256u) * 144u;
                        float ds_stack[8 * 512];
                        float *ds = cnt <= 8 ? ds_stack : malloc(cnt * slice_n * sizeof(float));
                        if (!ds) {
                            any_fail = 1;
                            continue;
                        }
                        if (matmul_q4k_q8k_prequant(act_q8k + off * q8k_act_row,
                                                    adw[u] + r0 * q4_row_bytes,
                                                    ds, cnt, slice_n, QWEN4_FFN_EXP) != 0) {
                            any_fail = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                size_t dst_slot = assign_tok[off + r] * QWEN4_TOP_K +
                                                  (size_t) assign_slot[off + r];
                                memcpy(all_exp_out + dst_slot * QWEN4_N_EMBD + r0,
                                       ds + r * slice_n, slice_n * sizeof(float));
                            }
                        }
                        if (ds != ds_stack) free(ds);
                    }
                }
            }
            for (size_t u = 0; u < n_active; u++) {
                if (adw[u]) expert_cache_release(&ctx->expert_cache, adw[u]);
                if (auw[u]) expert_cache_release(&ctx->expert_cache, auw[u]);
                if (agw[u]) expert_cache_release(&ctx->expert_cache, agw[u]);
            }
            if (!any_fail) {
                memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
                for (size_t t = 0; t < n_rows; t++) {
                    float *dst = ffn_out + t * QWEN4_N_EMBD;
                    for (int k = 0; k < QWEN4_TOP_K; k++) {
                        float w = sel_w[t * QWEN4_TOP_K + k];
                        const float *eo = all_exp_out + (t * QWEN4_TOP_K + (size_t) k) * QWEN4_N_EMBD;
                        for (int d = 0; d < QWEN4_N_EMBD; d++) {
                            dst[d] += w * eo[d];
                            if (!isfinite(dst[d])) { any_fail = 1; break; }
                        }
                        if (any_fail) break;
                    }
                    if (any_fail) break;
                }
            }
            free(all_q8k); free(grouped_q8k); free(act_all); free(act_q8k);
            free(assign_tok); free(assign_slot); free(all_exp_out);
            if (!any_fail) rc = 0;
            goto cleanup;
        }
    }

    float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
    const uint8_t *gw[QWEN4_TOP_K], *uw[QWEN4_TOP_K], *dw[QWEN4_TOP_K];
    for (size_t t = 0; t < n_rows; t++) {
        const float *x = ffn_in + t * QWEN4_N_EMBD;
        float *dst = ffn_out + t * QWEN4_N_EMBD;
        memcpy(dst, sh_out + t * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));

        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int eid = sel_ids[t * QWEN4_TOP_K + k];
            gw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                blk->gate_exps + (size_t) eid * GATE_UP_EXPERT_BYTES, GATE_UP_EXPERT_BYTES, GGML_T_Q2_K);
            uw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                blk->up_exps + (size_t) eid * GATE_UP_EXPERT_BYTES, GATE_UP_EXPERT_BYTES, GGML_T_Q2_K);
            dw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                blk->down_exps + (size_t) eid * DOWN_EXPERT_BYTES, DOWN_EXPERT_BYTES, GGML_T_Q4_K);
            if (!gw[k] || !uw[k] || !dw[k]) goto cleanup;
        }
        uint8_t x_q8k[(QWEN4_N_EMBD / 256) * 292];
        q8k_quant_row(x, x_q8k, QWEN4_N_EMBD);
        int expert_fail[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for num_threads(8) schedule(static)
#endif
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            expert_fail[k] = run_packed_expert(x_q8k, gw[k], uw[k], dw[k], exp_out[k]);
        }
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            expert_cache_release(&ctx->expert_cache, dw[k]);
            expert_cache_release(&ctx->expert_cache, uw[k]);
            expert_cache_release(&ctx->expert_cache, gw[k]);
            if (expert_fail[k] != 0) goto cleanup;
            float w = sel_w[t * QWEN4_TOP_K + k];
            for (int d = 0; d < QWEN4_N_EMBD; d++) {
                dst[d] += w * exp_out[k][d];
                if (!isfinite(dst[d])) goto cleanup;
            }
        }
    }
    rc = 0;

cleanup:
    if (scores  != scores_stack)  free(scores);
    if (sel_ids != sel_ids_stack) free(sel_ids);
    if (sel_w   != sel_w_stack)   free(sel_w);
    if (sh_out  != sh_out_stack)  free(sh_out);
    return rc;
}

int forward_pass_run_ex(forward_pass_ctx *ctx, const int *input_tokens,
                        int seq_len, int logits_all, float *output_logits,
                        float *out_h_nextn, int snap_idx,
                        qwen4_state_checkpoint *out_ckpt) {
    if (!ctx || !input_tokens || seq_len <= 0) return -1;
    const size_t T = (size_t) seq_len;
    const size_t logit_rows = output_logits ? (logits_all ? T : 1u) : 0u;
    const int do_snap = (out_ckpt != NULL && snap_idx >= 0 && snap_idx < seq_len);

    float *streams   = malloc(T * QWEN4_HC_DIM * sizeof(float));
    float *mixed     = malloc(T * QWEN4_N_EMBD * sizeof(float));
    float *inject    = malloc(T * QWEN4_HC_STREAMS * sizeof(float));
    float *blk_out   = malloc(T * QWEN4_N_EMBD * sizeof(float));
    float *last_norm = logit_rows > 0 ? malloc(logit_rows * QWEN4_N_EMBD * sizeof(float)) : NULL;
    int rc = -1;
    int do_profile = getenv("QWEN4_PROFILE") != NULL;
    double t_hc = 0.0, t_mix = 0.0, t_ssm = 0.0, t_qsa = 0.0, t_moe = 0.0, t_head = 0.0, tb;

    if (!streams || !mixed || !inject || !blk_out || (logit_rows > 0 && !last_norm)) goto cleanup;
    if (out_ckpt) {
        out_ckpt->valid = 0;
        memset(&out_ckpt->ple, 0, sizeof(out_ckpt->ple));
        memset(out_ckpt->mtp_pending_h, 0, sizeof(out_ckpt->mtp_pending_h));
    }

    /* 1. Embed each token and replicate across the 4 hyper-connection streams [T, 4, 2048] */
    for (size_t t = 0; t < T; t++) {
        float emb[QWEN4_N_EMBD];
        if (engine_embed_token(ctx, input_tokens[t], emb) != 0) goto cleanup;
        float *tok_streams = streams + t * QWEN4_HC_DIM;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            memcpy(tok_streams + s * QWEN4_N_EMBD, emb, QWEN4_N_EMBD * sizeof(float));
        }
    }

    /* 2. Run all 40 blocks in exact qwen4exp order: PLE -> attn HC -> mixer -> combine -> ffn HC -> MoE -> combine */
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        qwen4_block_ctx *blk = &ctx->blocks[b];

        if (blk->ple.enabled) {
            qwen4_ple_snapshot *psnap = do_snap ? &out_ckpt->ple : NULL;
            if (ple_run_ex(&blk->ple, input_tokens, T, ctx->ssm_state[b], streams,
                           do_snap ? snap_idx : -1, psnap) != 0)
                goto cleanup;
        }

        tb = profile_now_ms();
        if (hc_mix(&blk->hc_attn, streams, T, mixed, inject) != 0) goto cleanup;
        if (do_profile) t_hc += profile_now_ms() - tb;

        tb = profile_now_ms();
        if (blk->is_qsa) {
            if (attention_run(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos, seq_len) != 0)
                goto cleanup;
        } else {
            qwen4_ssm_snapshot *ssnap = do_snap ? &out_ckpt->ssm[qwen4_ssm_slot(b)] : NULL;
            if (ssm_run_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b], seq_len,
                           do_snap ? snap_idx : -1, ssnap) != 0)
                goto cleanup;
        }
        if (do_profile) {
            double elapsed = profile_now_ms() - tb;
            t_mix += elapsed;
            if (blk->is_qsa) t_qsa += elapsed; else t_ssm += elapsed;
        }

        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;

        tb = profile_now_ms();
        if (hc_mix(&blk->hc_ffn, streams, T, mixed, inject) != 0) goto cleanup;
        if (do_profile) t_hc += profile_now_ms() - tb;

        tb = profile_now_ms();
        if (engine_run_block_moe(ctx, b, mixed, T, blk_out) != 0) goto cleanup;
        if (do_profile) t_moe += profile_now_ms() - tb;

        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;
    }

    if (out_h_nextn) {
        memcpy(out_h_nextn, streams, T * QWEN4_HC_DIM * sizeof(float));
    }
    if (do_snap) {
        memcpy(out_ckpt->mtp_pending_h, streams + (size_t) snap_idx * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
        out_ckpt->pos = ctx->pos + snap_idx + 1;
        out_ckpt->valid = 1;
    }

    /* 3. Final output HC -> Q8_0 LM head [2048 -> 248320] when logits are requested */
    if (logit_rows > 0) {
        tb = profile_now_ms();
        const float *head_streams = logits_all ? streams : (streams + (T - 1) * QWEN4_HC_DIM);
        if (hc_mix(&ctx->output_hc, head_streams, logit_rows, last_norm, NULL) != 0) goto cleanup;
        if (matmul_q8_0_f32(last_norm, ctx->output_weight, output_logits,
                            logit_rows, (size_t) ctx->vocab_size, QWEN4_N_EMBD) != 0) {
            goto cleanup;
        }
        for (size_t v = 0; v < logit_rows * (size_t) ctx->vocab_size; v++) {
            if (!isfinite(output_logits[v])) goto cleanup;
        }
        if (do_profile) t_head += profile_now_ms() - tb;
    }

    if (do_profile) {
        fprintf(stderr, "profile forward(T=%d): HC=%.3fms GDN=%.3fms QSA=%.3fms MoE=%.3fms head=%.3fms total=%.3fms\n",
                seq_len, t_hc, t_ssm, t_qsa, t_moe, t_head, t_hc + t_mix + t_moe + t_head);
    }
    ctx->pos += seq_len;
    rc = 0;

cleanup:
    free(streams);
    free(mixed);
    free(inject);
    free(blk_out);
    free(last_norm);
    return rc;
}

int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits) {
    if (!output_logits) return -1;
    return forward_pass_run_ex(ctx, input_tokens, seq_len, 0, output_logits, NULL, -1, NULL);
}
