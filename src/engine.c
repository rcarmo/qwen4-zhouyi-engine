#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "engine.h"
#include "npu.h"
#include "hw_caps.h"
#include "quant.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "cpu_moe.h"
static const void *engine_require_matrix(const gguf_model_set *set, const char *name,
                                         uint32_t ndim, const uint64_t *dims,
                                         uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != ndim || !ggml_is_supported_linear_type(t->type)) return NULL;
    for (uint32_t d = 0; d < ndim; d++) if (t->dims[d] != dims[d]) return NULL;
    if (out_type) *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static double profile_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

typedef struct {
    double prep_ms, submit_ms, shared_ms, cpu_ms, wait_ms, combine_ms;
    size_t blocks, tokens, assigns, unique_experts, cpu_rows, dev_rows, cpu_slices;
    size_t hist[5];
#ifdef QWEN4_VERIFY_EXPERIMENT
    size_t reuse_candidates, reuse_executed, reuse_skipped;
#endif
} moe_profile_state;
static _Thread_local moe_profile_state g_moe_prof;

#include "gpu_weights.h"
#include "trace.h"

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
    ctx->token_embd_weight = (const uint8_t *) engine_require_matrix(set, "token_embd.weight",
                                                                      2, embd_dims, &ctx->token_embd_type);
    ctx->output_weight = (const uint8_t *) engine_require_matrix(set, "output.weight",
                                                                 2, embd_dims, &ctx->output_type);
    if (!ctx->token_embd_weight || !ctx->output_weight) goto fail;

    if (hc_bind_head(&ctx->output_hc, set, ctx->rms_eps) != 0) goto fail;

    if (cache_bytes == 0) cache_bytes = qwen4_default_cache_bytes();
    if (cache_slots == 0) cache_slots = qwen4_default_cache_slots(cache_bytes);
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
        if (layer_load_experts_set_ex(set, b,
                                       &gd, &gs, &blk->gate_exp_type,
                                       &ud, &us, &blk->up_exp_type,
                                       &dd, &ds, &blk->down_exp_type) != 0) goto fail;
        blk->gate_exp_stride = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD * QWEN4_FFN_EXP);
        blk->up_exp_stride = ggml_weight_row_bytes(blk->up_exp_type, QWEN4_N_EMBD * QWEN4_FFN_EXP);
        blk->down_exp_stride = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP * QWEN4_N_EMBD);
        if (!blk->gate_exp_stride || !blk->up_exp_stride || !blk->down_exp_stride ||
            gs != QWEN4_N_EXPERTS * blk->gate_exp_stride ||
            us != QWEN4_N_EXPERTS * blk->up_exp_stride ||
            ds != QWEN4_N_EXPERTS * blk->down_exp_stride) goto fail;
        blk->gate_exps = (const uint8_t *) gd;
        blk->up_exps   = (const uint8_t *) ud;
        blk->down_exps = (const uint8_t *) dd;
        gpu_bind_block(blk, set, gd, gs, ud, us, dd, ds);
    }

    gpu_bind_head(ctx, set);

    size_t ctx_cap = QWEN4_DEFAULT_CONTEXT;
    {
        const char *env_ctx = getenv("QWEN4_CTX_SIZE");
        if (env_ctx && *env_ctx) {
            long v = strtol(env_ctx, NULL, 10);
            if (v >= 512 && v <= 1048576) ctx_cap = (size_t) v;
        }
    }
    ctx->context_len = ctx_cap;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            ctx->kv_cache[b] = qwen4_attention_state_create(ctx_cap);
            if (!ctx->kv_cache[b]) goto fail;
        } else {
            ctx->ssm_state[b] = qwen4_recurrent_state_create();
            if (!ctx->ssm_state[b]) goto fail;
        }
    }

    /* The target is full vocabulary by default, including compact-HC runs.
     * Keep the approximate head as an explicit bandwidth experiment only;
     * the MTP drafter can still pack its own coarse head independently. */
    {
        const char *approx = getenv("QWEN4_TRUNK_Q2H");
        if (approx && !strcmp(approx, "1") && qwen4_compact_hc_enabled() &&
            ctx->output_type == GGML_T_Q8_0 && ctx->vocab_size == QWEN4_VOCAB_SIZE &&
            !getenv("QWEN4_MTP_FULL_Q8_HEAD") && !getenv("QWEN4_TRUNK_FULL_Q8_HEAD")) {
            size_t q2h_bytes = (size_t) QWEN4_VOCAB_SIZE * q2h_row_bytes(QWEN4_N_EMBD);
            uint8_t *q2h = qwen4_alloc_huge(q2h_bytes);
            if (q2h) {
                if (q2h_pack_from_q8_0(ctx->output_weight, q2h, QWEN4_VOCAB_SIZE, QWEN4_N_EMBD) == 0) {
                    ctx->owned_output_q2h = q2h;
                    ctx->output_q2h = q2h;
                } else {
                    free(q2h);
                }
            }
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

void qwen4_checkpoint_release(qwen4_state_checkpoint *ckpt) {
    if (!ckpt) return;
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        ssm_cow_snap_release(&ckpt->ssm[s]);
    }
    free(ckpt->kv_tail_blob);
    ckpt->kv_tail_blob   = NULL;
    ckpt->kv_tail_floats = 0;
    ckpt->in_live_kv     = 0;
    ckpt->kv_tail_from   = 0;
    ckpt->kv_has_mtp     = 0;
    ckpt->has_head_streams = 0;
    ckpt->priority       = 0;
    ckpt->role           = 0;
    ckpt->valid          = 0;
}

int qwen4_checkpoint_save(const forward_pass_ctx *ctx, const float *mtp_pending_h,
                          qwen4_state_checkpoint *ckpt) {
    if (!ctx || !ckpt || ctx->pos < 0) return -1;
    qwen4_checkpoint_release(ckpt);
    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(ckpt->ssm[s].conv_history, st->conv_history, sizeof(st->conv_history));
        ssm_cow_snap_retain(st, &ckpt->ssm[s]);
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
    ckpt->pos        = ctx->pos;
    ckpt->in_live_kv = 1;
    ckpt->priority   = 1;
    ckpt->valid      = 1;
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

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &ckpt->ssm[s]) != 0) return -1;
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

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, post_t0_ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &post_t0_ckpt->ssm[s]) != 0) return -1;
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

int forward_pass_select_tree2_branch2(forward_pass_ctx *ctx,
                                      const qwen4_state_checkpoint *post_t0_ckpt,
                                      int alt_tok0) {
    if (!ctx || !post_t0_ckpt || !post_t0_ckpt->valid) return -1;
    const int pos_t0 = post_t0_ckpt->pos - 1;
    if (pos_t0 < 0) return -1;

    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            if (attention_commit_tree2_branch2(&ctx->blocks[b].qsa, ctx->kv_cache[b], pos_t0) != 0)
                return -1;
        }
    }

    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        ssm_ctx *sc = &ctx->blocks[b].ssm;
        if (!sc->verify_qkv || !sc->verify_conv || !sc->verify_gates || !sc->verify_betas || sc->verify_len < 3u)
            return -1;
        memcpy(sc->verify_qkv   + 1u * QWEN4_SSM_CONV_CHANNELS, sc->verify_qkv   + 2u * QWEN4_SSM_CONV_CHANNELS, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(sc->verify_conv  + 1u * QWEN4_SSM_CONV_CHANNELS, sc->verify_conv  + 2u * QWEN4_SSM_CONV_CHANNELS, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(sc->verify_gates + 1u * QWEN4_SSM_V_HEADS,       sc->verify_gates + 2u * QWEN4_SSM_V_HEADS,       QWEN4_SSM_V_HEADS * sizeof(float));
        memcpy(sc->verify_betas + 1u * QWEN4_SSM_V_HEADS,       sc->verify_betas + 2u * QWEN4_SSM_V_HEADS,       QWEN4_SSM_V_HEADS * sizeof(float));
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, post_t0_ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &post_t0_ckpt->ssm[s]) != 0) return -1;
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            ple_ctx *pc = &ctx->blocks[b].ple;
            if (!pc->verify_norm_hist || pc->verify_cap < 3u) return -1;
            memcpy(pc->verify_norm_hist + 1u * QWEN4_HC_DIM,
                   pc->verify_norm_hist + 2u * QWEN4_HC_DIM,
                   QWEN4_HC_DIM * sizeof(float));
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, post_t0_ckpt->ple.ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens,  post_t0_ckpt->ple.ple_prev_tokens,  sizeof(st->ple_prev_tokens));
            st->ple_prev_count = post_t0_ckpt->ple.ple_prev_count;
            if (ple_fast_forward(pc, st, &alt_tok0, 1u) != 0) return -1;
            break;
        }
    }
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        if (ssm_fast_forward(&ctx->blocks[b].ssm, ctx->ssm_state[b], 1) != 0) return -1;
    }
    ctx->pos = post_t0_ckpt->pos + 1;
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
    gpu_release_weights();

    free(ctx->owned_output_q2h);
    free(ctx->ws_streams);
    free(ctx->ws_mixed);
    free(ctx->ws_inject);
    free(ctx->ws_blk_out);
    free(ctx->ws_last_norm);
    free(ctx->moe_scores);
    free(ctx->moe_sel_ids);
    free(ctx->moe_sel_w);
    free(ctx->moe_sh_out);
    free(ctx->moe_npu_accum);
    free(ctx->moe_all_q8k);
    free(ctx->moe_act_all);
    free(ctx->moe_act_q8k);
    free(ctx->moe_assign_tok);
    free(ctx->moe_assign_slot);
    free(ctx->moe_all_exp_out);
    free(ctx->moe_accel_tiles);
    memset(ctx, 0, sizeof(*ctx));
}

static int engine_ensure_pass_ws(forward_pass_ctx *ctx, size_t T, size_t logit_rows) {
    if (T > ctx->ws_seq_cap) {
        size_t cap = ctx->ws_seq_cap ? ctx->ws_seq_cap * 2u : 64u;
        while (cap < T) cap *= 2u;
        float *s = realloc(ctx->ws_streams, cap * QWEN4_HC_DIM * sizeof(float));
        float *m = realloc(ctx->ws_mixed,   cap * QWEN4_N_EMBD * sizeof(float));
        float *i = realloc(ctx->ws_inject,  cap * QWEN4_HC_STREAMS * sizeof(float));
        float *b = realloc(ctx->ws_blk_out, cap * QWEN4_N_EMBD * sizeof(float));
        if (s) ctx->ws_streams = s;
        if (m) ctx->ws_mixed   = m;
        if (i) ctx->ws_inject  = i;
        if (b) ctx->ws_blk_out = b;
        if (!s || !m || !i || !b) return -1;
        qwen4_advise_huge(s, cap * QWEN4_HC_DIM * sizeof(float));
        qwen4_advise_huge(m, cap * QWEN4_N_EMBD * sizeof(float));
        qwen4_advise_huge(b, cap * QWEN4_N_EMBD * sizeof(float));
        ctx->ws_seq_cap = cap;
    }
    if (logit_rows > ctx->ws_logit_cap) {
        size_t lcap = ctx->ws_logit_cap ? ctx->ws_logit_cap * 2u : 8u;
        while (lcap < logit_rows) lcap *= 2u;
        float *ln = realloc(ctx->ws_last_norm, lcap * QWEN4_N_EMBD * sizeof(float));
        if (!ln) return -1;
        ctx->ws_last_norm = ln;
        ctx->ws_logit_cap = lcap;
    }
    return 0;
}

static int engine_ensure_moe_ws(forward_pass_ctx *ctx, size_t n_rows) {
    if (n_rows <= ctx->moe_ws_cap) return 0;
    size_t cap = ctx->moe_ws_cap ? ctx->moe_ws_cap * 2u : 64u;
    while (cap < n_rows) cap *= 2u;
    const size_t total_assign = cap * QWEN4_TOP_K;
    const size_t q8k_in_row   = (QWEN4_N_EMBD / 256u) * 292u;
    const size_t q8k_act_row  = (QWEN4_FFN_EXP / 256u) * 292u;

    float        *sc  = realloc(ctx->moe_scores,      cap * QWEN4_N_EXPERTS * sizeof(float));
    int          *sid = realloc(ctx->moe_sel_ids,     total_assign * sizeof(int));
    float        *sw  = realloc(ctx->moe_sel_w,       total_assign * sizeof(float));
    float        *sho = realloc(ctx->moe_sh_out,      cap * QWEN4_N_EMBD * sizeof(float));
    float        *npa = realloc(ctx->moe_npu_accum,   cap * QWEN4_N_EMBD * sizeof(float));
    uint8_t      *aq  = realloc(ctx->moe_all_q8k,     cap * q8k_in_row);
    float        *aa  = realloc(ctx->moe_act_all,     total_assign * QWEN4_FFN_EXP * sizeof(float));
    uint8_t      *acq = realloc(ctx->moe_act_q8k,     total_assign * q8k_act_row);
    size_t       *at  = realloc(ctx->moe_assign_tok,  total_assign * sizeof(size_t));
    int          *as  = realloc(ctx->moe_assign_slot, total_assign * sizeof(int));
    float        *aeo = realloc(ctx->moe_all_exp_out, total_assign * QWEN4_N_EMBD * sizeof(float));
    const size_t tile_bytes = npu_tile_bytes(total_assign);
    void *ntl = tile_bytes > ctx->moe_accel_bytes
              ? realloc(ctx->moe_accel_tiles, tile_bytes) : ctx->moe_accel_tiles;

    if (sc)  ctx->moe_scores      = sc;
    if (sid) ctx->moe_sel_ids     = sid;
    if (sw)  ctx->moe_sel_w       = sw;
    if (sho) ctx->moe_sh_out      = sho;
    if (npa) ctx->moe_npu_accum   = npa;
    if (aq)  ctx->moe_all_q8k     = aq;
    if (aa)  ctx->moe_act_all     = aa;
    if (acq) ctx->moe_act_q8k     = acq;
    if (at)  ctx->moe_assign_tok  = at;
    if (as)  ctx->moe_assign_slot = as;
    if (aeo) ctx->moe_all_exp_out = aeo;
    if (ntl) {
        ctx->moe_accel_tiles = ntl;
        if (tile_bytes > ctx->moe_accel_bytes) ctx->moe_accel_bytes = tile_bytes;
    }
    if (!sc || !sid || !sw || !sho || !npa || !aq || !aa || !acq || !at || !as || !aeo || (tile_bytes && !ntl)) {
        return -1;
    }
    qwen4_advise_huge(aa,  total_assign * QWEN4_FFN_EXP * sizeof(float));
    qwen4_advise_huge(acq, total_assign * q8k_act_row);
    qwen4_advise_huge(aeo, total_assign * QWEN4_N_EMBD * sizeof(float));
    ctx->moe_ws_cap = cap;
    return 0;
}

int engine_embed_token(const forward_pass_ctx *ctx, int token_id, float *out_embd_2048) {
    if (!ctx || !ctx->token_embd_weight || !out_embd_2048) return -1;
    if (token_id < 0 || token_id >= ctx->vocab_size) return -1;

    size_t row_bytes = ggml_weight_row_bytes(ctx->token_embd_type, (size_t) ctx->hidden_dim);
    if (row_bytes == 0) return -1;
    const uint8_t *row_ptr = ctx->token_embd_weight + (size_t) token_id * row_bytes;
    return ggml_dequant_row_f32(ctx->token_embd_type, row_ptr, out_embd_2048,
                                (size_t) ctx->hidden_dim);
}

/* Only the cooperative callback supplies a worker. No global worker context. */
#if QWEN4_TRACE_MOE_WORKERS
#define MOE_TRACE_ARG(x) , x
#define MOE_TRACE_MARK(field) do { if (worker) qwen4_moe_elapsed(&worker->field, &stage); } while (0)
#else
#define MOE_TRACE_ARG(x)
#define MOE_TRACE_MARK(field) ((void)0)
#endif
static int run_packed_expert_rows(const uint8_t *x_q8k, size_t cnt,
                                  const uint8_t *gw, uint32_t gw_type,
                                  const uint8_t *uw, uint32_t uw_type,
                                  const uint8_t *dw, uint32_t dw_type, float *out_rows
                                  MOE_TRACE_ARG(qwen4_moe_worker *worker)) {
    const size_t q8k_act_row = (QWEN4_FFN_EXP / 256u) * 292u;
    float gate_stack[32 * QWEN4_FFN_EXP];
    float up_stack[32 * QWEN4_FFN_EXP];
    float act_stack[32 * QWEN4_FFN_EXP];
    uint8_t aq8_stack[32 * (QWEN4_FFN_EXP / 256u) * 292u];
    float   *gate_out = cnt <= 32 ? gate_stack : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float   *up_out   = cnt <= 32 ? up_stack   : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float   *act      = cnt <= 32 ? act_stack  : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    uint8_t *act_q8k  = cnt <= 32 ? aq8_stack  : malloc(cnt * q8k_act_row);
    int rc = -1;
    if (!gw || !uw || !dw || !gate_out || !up_out || !act || !act_q8k) goto out;
#if QWEN4_TRACE_MOE_WORKERS
    double stage = worker ? qwen4_trace_now_ms() : 0;
#endif
    if (gw_type == uw_type && gw_type == GGML_T_Q2_K) {
        if (matmul_dual_q2k_q8k_prequant(x_q8k, gw, uw, gate_out, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            goto out;
    } else if (gw_type == uw_type && gw_type == GGML_T_Q4_K) {
        if (matmul_dual_q4k_q8k_prequant(x_q8k, gw, uw, gate_out, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            goto out;
    } else if (matmul_q8k_any_prequant(x_q8k, gw, gw_type, gate_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0 ||
               matmul_q8k_any_prequant(x_q8k, uw, uw_type, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0) {
        goto out;
    }
    MOE_TRACE_MARK(gate_up_ms);
    moe_swiglu_apply(act, gate_out, up_out, cnt * QWEN4_FFN_EXP);
    if (ggml_is_q8k_type(dw_type)) {
        for (size_t r = 0; r < cnt; r++) {
            q8k_quant_row(act + r * QWEN4_FFN_EXP, act_q8k + r * q8k_act_row, QWEN4_FFN_EXP);
        }
        MOE_TRACE_MARK(act_quant_ms);
        if (matmul_q8k_any_prequant(act_q8k, dw, dw_type, out_rows, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0)
            goto out;
    } else {
        MOE_TRACE_MARK(act_quant_ms);
        if (matmul_any_f32(act, dw, dw_type, out_rows, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) goto out;
    }
    MOE_TRACE_MARK(down_ms);
    for (size_t d = 0; d < cnt * QWEN4_N_EMBD; d++) if (!isfinite(out_rows[d])) goto out;
    MOE_TRACE_MARK(finite_ms);
    rc = 0;
out:
    if (gate_out != gate_stack) free(gate_out);
    if (up_out   != up_stack)   free(up_out);
    if (act      != act_stack)  free(act);
    if (act_q8k  != aq8_stack)  free(act_q8k);
    return rc;
}

#undef MOE_TRACE_MARK

static int run_packed_expert(const uint8_t *x_q8k,
                             const uint8_t *gw, uint32_t gw_type,
                             const uint8_t *uw, uint32_t uw_type,
                             const uint8_t *dw, uint32_t dw_type, float *out_2048) {
    return run_packed_expert_rows(x_q8k, 1, gw, gw_type, uw, uw_type, dw, dw_type, out_2048 MOE_TRACE_ARG(NULL));
}

#include "gpu_engine.h"
#include "npu_moe.h"

/* A scan-bypass borrow has no cache pin and must never release a cache key. */
static const uint8_t *engine_expert_acquire(forward_pass_ctx *ctx, int bypass,
                                            int block, int expert, int component,
                                            const uint8_t *source, size_t bytes, uint32_t type) {
    return expert_cache_acquire_raw_mode(&ctx->expert_cache, bypass, block, expert, component,
                                         source, bytes, type);
}
static int engine_expert_release(forward_pass_ctx *ctx, int bypass, int block, int expert, int component) {
    return bypass ? 0 : expert_cache_release_key(&ctx->expert_cache, block, expert, component);
}

#ifdef QWEN4_VERIFY_EXPERIMENT
#include "verify_reuse.h"
#endif

static int small_moe_fits(const forward_pass_ctx *ctx, const qwen4_block_ctx *blk, size_t rows) {
    const size_t bytes = blk->gate_exp_stride + blk->up_exp_stride + blk->down_exp_stride;
    return bytes && rows >= 2u && rows <= 15u &&
           rows * QWEN4_TOP_K * 3u <= ctx->expert_cache.max_entries &&
           rows * QWEN4_TOP_K <= ctx->expert_cache.max_bytes / bytes;
}

static int engine_run_block_moe_mode(forward_pass_ctx *ctx, int block_idx,
                                     const float *ffn_in, size_t n_rows, float *ffn_out,
                                     int bypass, int verify_reuse, int stable) {
    (void)verify_reuse;
    if (!ctx || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS || !ffn_in || !ffn_out || n_rows == 0)
        return -1;

    const qwen4_block_ctx *blk = &ctx->blocks[block_idx];
    const int do_prof = getenv("QWEN4_PROFILE_MOE_DETAIL") != NULL;
    double t_entry = do_prof ? profile_now_ms() : 0.0;
    float scores_stack[QWEN4_N_EXPERTS];
    int   sel_ids_stack[QWEN4_TOP_K];
    float sel_w_stack[QWEN4_TOP_K];
    float sh_out_stack[QWEN4_N_EMBD];

    if (n_rows > 1 && engine_ensure_moe_ws(ctx, n_rows) != 0) return -1;

    float *scores  = n_rows == 1 ? scores_stack  : ctx->moe_scores;
    int   *sel_ids = n_rows == 1 ? sel_ids_stack : ctx->moe_sel_ids;
    float *sel_w   = n_rows == 1 ? sel_w_stack   : ctx->moe_sel_w;
    float *sh_out  = n_rows == 1 ? sh_out_stack  : ctx->moe_sh_out;

    if (expert_router_select_rows(&blk->router, ffn_in, n_rows, scores, sel_ids, sel_w) != 0)
        return -1;

#ifdef QWEN4_VERIFY_EXPERIMENT
    const int observe = verify_reuse && g_verify_audit;
    if (observe) {
        unsigned char seen[QWEN4_N_EXPERTS] = {0};
        g_verify_metrics.blocks++;
        g_verify_metrics.assignments += n_rows * QWEN4_TOP_K;
        for (size_t i = 0; i < n_rows * QWEN4_TOP_K; i++) {
            int id = sel_ids[i];
            if ((unsigned)id >= QWEN4_N_EXPERTS) return -1;
            if (!seen[id]) { seen[id] = 1; g_verify_metrics.unique_sum++; }
        }
        if (g_verify_audit(block_idx, n_rows, ffn_in, sel_ids, sel_w, g_verify_audit_user)) return -1;
    }
#endif
    /* Single-token decode fast path: single OpenMP team fuses shared_expert + 8 routed experts */
    if (n_rows == 1) {
        float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
        const uint8_t *gw[QWEN4_TOP_K] = {0}, *uw[QWEN4_TOP_K] = {0}, *dw[QWEN4_TOP_K] = {0};

        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int eid = sel_ids[k];
            gw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE,
                blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
            uw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_UP,
                blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
            dw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN,
                blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
            if (!gw[k] || !uw[k] || !dw[k]) {
                for (int j = 0; j <= k; j++) {
                    int e = sel_ids[j];
                    if (gw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_GATE);
                    if (uw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_UP);
                    if (dw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_DOWN);
                }
                return -1;
            }
        }
        uint8_t x_q8k[(QWEN4_N_EMBD / 256) * 292];
        q8k_quant_row(ffn_in, x_q8k, QWEN4_N_EMBD);
        int any_exp_fail = 0;
#ifdef _OPENMP
        const int nth_moe = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
        const int nth_moe = 1;
#endif
        int fused_sh = 0;
        fused_sh = nth_moe >= 8 && ggml_is_q8k_type(blk->down_exp_type) && cpu_fuse_shared(1u);
        if (!fused_sh) {
            if (shared_expert_run_rows(&blk->shared_expert, ffn_in, 1, sh_out) != 0) any_exp_fail = 1;
            else memcpy(ffn_out, sh_out, QWEN4_N_EMBD * sizeof(float));
        }

        if (!any_exp_fail && nth_moe >= 8 && ggml_is_q8k_type(blk->down_exp_type)) {
            float act_all[QWEN4_TOP_K][QWEN4_FFN_EXP];
            uint8_t act_q8k[QWEN4_TOP_K][(QWEN4_FFN_EXP / 256) * 292];
            const size_t g_rb = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
            const size_t u_rb = ggml_weight_row_bytes(blk->up_exp_type,   QWEN4_N_EMBD);
            const size_t d_rb = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
            cpu_shared_ws shared;
            if (fused_sh) cpu_shared_init(&shared, ffn_in, 1u);
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_exp_fail)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                if (fused_sh) cpu_shared_gate_up(&shared, blk, 1u, tid, nth, 0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                for (size_t ktu = 0; ktu < (size_t) QWEN4_TOP_K * 4u; ktu++) {
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    size_t r0 = (size_t) s * 128u;
                    float gs[128], us[128];
                    int gu_rc;
                    if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) {
                        gu_rc = matmul_dual_q2k_q8k_prequant(x_q8k, gw[k] + r0 * g_rb, uw[k] + r0 * u_rb,
                                                             gs, us, 1u, 128u, QWEN4_N_EMBD);
                    } else if (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K) {
                        gu_rc = matmul_dual_q4k_q8k_prequant(x_q8k, gw[k] + r0 * g_rb, uw[k] + r0 * u_rb,
                                                             gs, us, 1u, 128u, QWEN4_N_EMBD);
                    } else {
                        gu_rc = (matmul_q8k_any_prequant(x_q8k, gw[k] + r0 * g_rb, blk->gate_exp_type, gs, 1, 128u, QWEN4_N_EMBD) != 0 ||
                                 matmul_q8k_any_prequant(x_q8k, uw[k] + r0 * u_rb, blk->up_exp_type,   us, 1, 128u, QWEN4_N_EMBD) != 0) ? -1 : 0;
                    }
                    if (gu_rc != 0) {
                        any_exp_fail = 1;
                    } else {
                        moe_swiglu_apply(&act_all[k][r0], gs, us, 128u);
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (fused_sh && tid == 0) any_exp_fail |= cpu_shared_mid(&shared, blk, ffn_in, 1u);
                for (int k = tid; k < QWEN4_TOP_K; k += nth) {
                    if (!any_exp_fail) q8k_quant_row(act_all[k], act_q8k[k], QWEN4_FFN_EXP);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (fused_sh && !any_exp_fail) any_exp_fail |= cpu_shared_down(&shared, blk, 1u, tid, nth, ffn_out);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                for (size_t ktu = 0; ktu < (size_t) QWEN4_TOP_K * 4u; ktu++) {
                    if (any_exp_fail) continue;
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    size_t r0 = (size_t) s * 512u;
                    if (matmul_q8k_any_prequant(act_q8k[k], dw[k] + r0 * d_rb, blk->down_exp_type,
                                                exp_out[k] + r0, 1, 512u, QWEN4_FFN_EXP) != 0) {
                        any_exp_fail = 1;
                    }
                }
            }
        } else if (!any_exp_fail) {
            int expert_fail[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                expert_fail[k] = run_packed_expert(x_q8k, gw[k], blk->gate_exp_type, uw[k], blk->up_exp_type, dw[k], blk->down_exp_type, exp_out[k]);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) any_exp_fail |= (expert_fail[k] != 0);
        }
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int eid = sel_ids[k];
            engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN);
            engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_UP);
            engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE);
        }
        if (any_exp_fail) return -1;
        const float *eo_ptrs[QWEN4_TOP_K];
        for (int k = 0; k < QWEN4_TOP_K; k++) eo_ptrs[k] = exp_out[k];
        if (moe_madd8_check_2048(ffn_out, eo_ptrs, sel_w) != 0) return -1;
        return 0;
    }

    if (gpu_try_moe(ctx, blk, ffn_in, n_rows, sel_ids, sel_w, ffn_out) == 0) return 0;

    /* Small/medium multi-row speculative verify fast path (T = 2..15, including N-Gram 9 & 13):
     * 1 OpenMP barrier per block, fusing gate + up + SwiGLU + q8k + down in L1 cache! */
    if (small_moe_fits(ctx, blk, n_rows)) {
#ifdef QWEN4_VERIFY_EXPERIMENT
        if (observe) { g_verify_metrics.small_group_blocks++; g_verify_metrics.group_assignments += n_rows * QWEN4_TOP_K; }
#endif
        size_t counts_s[QWEN4_N_EXPERTS];
        memset(counts_s, 0, sizeof(counts_s));
        const size_t tot_s = n_rows * QWEN4_TOP_K;
        for (size_t i = 0; i < tot_s; i++) counts_s[sel_ids[i]]++;

        int act_eids[128];
        int map_u[QWEN4_N_EXPERTS];
        size_t offs_s[129];
        size_t n_act = 0;
        offs_s[0] = 0;
        for (int e = 0; e < QWEN4_N_EXPERTS; e++) {
            if (counts_s[e] > 0) {
                map_u[e] = (int) n_act;
                act_eids[n_act] = e;
                offs_s[n_act + 1] = offs_s[n_act] + counts_s[e];
                n_act++;
            } else {
                map_u[e] = -1;
            }
        }

        const size_t q8k_row = (QWEN4_N_EMBD / 256u) * 292u;
        uint8_t in_q8k[16 * (QWEN4_N_EMBD / 256u) * 292u];
        uint8_t grp_q8k[120 * (QWEN4_N_EMBD / 256u) * 292u];
        float   exp_res_stk[32 * QWEN4_N_EMBD];
        float   *exp_res = n_rows <= 4u ? exp_res_stk : ctx->moe_all_exp_out;
        size_t  slot_p[16][QWEN4_TOP_K];
        for (size_t t = 0; t < n_rows; t++) {
            q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, in_q8k + t * q8k_row, QWEN4_N_EMBD);
        }

        size_t cur_s[128];
        memcpy(cur_s, offs_s, n_act * sizeof(size_t));
        for (size_t t = 0; t < n_rows; t++) {
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int u = map_u[sel_ids[t * QWEN4_TOP_K + k]];
                size_t p = cur_s[u]++;
                slot_p[t][k] = p;
                memcpy(grp_q8k + p * q8k_row, in_q8k + t * q8k_row, q8k_row);
            }
        }

        const uint8_t *gw_s[128], *uw_s[128], *dw_s[128];
        memset(gw_s, 0, n_act * sizeof(gw_s[0]));
        memset(uw_s, 0, n_act * sizeof(uw_s[0]));
        memset(dw_s, 0, n_act * sizeof(dw_s[0]));
        int acq_ok = 1;
        for (size_t u = 0; u < n_act; u++) {
            int eid = act_eids[u];
            gw_s[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE,
                blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
            uw_s[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_UP,
                blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
            dw_s[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN,
                blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
            if (!gw_s[u] || !uw_s[u] || !dw_s[u]) { acq_ok = 0; break; }
        }

        int fail_s = !acq_ok;
        int fused_sh_s = 0;
        if (acq_ok) {
#ifdef _OPENMP
            const int nth_s = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
            const int nth_s = 1;
#endif
        fused_sh_s = nth_s >= 8 && n_act < 32u && ggml_is_q8k_type(blk->down_exp_type) && cpu_fuse_shared(n_rows);
            if (!fused_sh_s) {
                if (shared_expert_run_rows(&blk->shared_expert, ffn_in, n_rows, sh_out) != 0) fail_s = 1;
                else memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
            }
            if (!fail_s && nth_s >= 8 && ggml_is_q8k_type(blk->down_exp_type) && n_act < 32u) {
                /* Single OpenMP team fuses shared_expert + sub-tiled routed experts via static qwen4_omp_range! */
                float act_s_stk[32 * QWEN4_FFN_EXP];
                uint8_t act_qs_stk[32 * (QWEN4_FFN_EXP / 256u) * 292u];
                float   *act_s  = tot_s <= 32u ? act_s_stk  : ctx->moe_act_all;
                uint8_t *act_qs = tot_s <= 32u ? act_qs_stk : ctx->moe_act_q8k;
                const size_t q8k_act_rb = (QWEN4_FFN_EXP / 256u) * 292u;
                const size_t g_rb = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
                const size_t u_rb = ggml_weight_row_bytes(blk->up_exp_type,   QWEN4_N_EMBD);
                const size_t d_rb = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
                size_t u_lpt[32];
                for (size_t u = 0; u < n_act; u++) {
                    size_t kc = offs_s[u + 1] - offs_s[u];
                    size_t j = u;
                    while (j > 0 && (offs_s[u_lpt[j - 1] + 1] - offs_s[u_lpt[j - 1]]) < kc) {
                        u_lpt[j] = u_lpt[j - 1];
                        j--;
                    }
                    u_lpt[j] = u;
                }
                cpu_shared_ws shared;
                if (fused_sh_s) cpu_shared_init(&shared, ffn_in, n_rows);
#ifdef _OPENMP
#pragma omp parallel reduction(|:fail_s)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    if (fused_sh_s) cpu_shared_gate_up(&shared, blk, n_rows, tid, nth, stable);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                    for (size_t ut = 0; ut < n_act * 4u; ut++) {
                        size_t u = u_lpt[ut / 4u], s = ut % 4u;
                        size_t off = offs_s[u], cnt = offs_s[u + 1] - off;
                        size_t r0 = s * 128u;
                        float gs[16 * 128], us[16 * 128];
                        int gu_rc;
                        if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) {
                            gu_rc = matmul_dual_q2k_q8k_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                                 uw_s[u] + r0 * u_rb, gs, us, cnt, 128u, QWEN4_N_EMBD);
                        } else if (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K) {
                            gu_rc = matmul_dual_q4k_q8k_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                                 uw_s[u] + r0 * u_rb, gs, us, cnt, 128u, QWEN4_N_EMBD);
                        } else {
                            gu_rc = (matmul_q8k_any_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                             blk->gate_exp_type, gs, cnt, 128u, QWEN4_N_EMBD) != 0 ||
                                     matmul_q8k_any_prequant(grp_q8k + off * q8k_row, uw_s[u] + r0 * u_rb,
                                                             blk->up_exp_type,   us, cnt, 128u, QWEN4_N_EMBD) != 0) ? -1 : 0;
                        }
                        if (gu_rc != 0) {
                            fail_s = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                moe_swiglu_apply(act_s + (off + r) * QWEN4_FFN_EXP + r0,
                                                 gs + r * 128u, us + r * 128u, 128u);
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    if (fused_sh_s && tid == 0) fail_s |= cpu_shared_mid(&shared, blk, ffn_in, n_rows);
                    for (size_t p = (size_t) tid; p < tot_s; p += (size_t) nth) {
                        if (!fail_s) {
                            q8k_quant_row(act_s + p * QWEN4_FFN_EXP, act_qs + p * q8k_act_rb, QWEN4_FFN_EXP);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    if (fused_sh_s && !fail_s) fail_s |= cpu_shared_down(&shared, blk, n_rows, tid, nth, ffn_out);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                    for (size_t ut = 0; ut < n_act * 4u; ut++) {
                        if (fail_s) continue;
                        size_t u = u_lpt[ut / 4u], s = ut % 4u;
                        size_t off = offs_s[u], cnt = offs_s[u + 1] - off;
                        size_t r0 = s * 512u;
                        if (cnt == 1u) {
                            if (matmul_q8k_any_prequant(act_qs + off * q8k_act_rb, dw_s[u] + r0 * d_rb,
                                                        blk->down_exp_type, exp_res + off * QWEN4_N_EMBD + r0,
                                                        1u, 512u, QWEN4_FFN_EXP) != 0) {
                                fail_s = 1;
                            }
                        } else {
                            float ds[16 * 512];
                            if (matmul_q8k_any_prequant(act_qs + off * q8k_act_rb, dw_s[u] + r0 * d_rb,
                                                        blk->down_exp_type, ds, cnt, 512u, QWEN4_FFN_EXP) != 0) {
                                fail_s = 1;
                            } else {
                                for (size_t r = 0; r < cnt; r++) {
                                    memcpy(exp_res + (off + r) * QWEN4_N_EMBD + r0, ds + r * 512u, 512u * sizeof(float));
                                }
                            }
                        }
                    }
                }
            } else if (!fail_s) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:fail_s)
#endif
                for (size_t u = 0; u < n_act; u++) {
                    size_t off = offs_s[u];
                    size_t cnt = offs_s[u + 1] - off;
                    if (run_packed_expert_rows(grp_q8k + off * q8k_row, cnt,
                                               gw_s[u], blk->gate_exp_type, uw_s[u], blk->up_exp_type, dw_s[u], blk->down_exp_type,
                                               exp_res + off * QWEN4_N_EMBD MOE_TRACE_ARG(NULL)) != 0) {
                        fail_s = 1;
                    }
                }
            }
        }
        for (size_t u = 0; u < n_act; u++) {
            int eid = act_eids[u];
            if (dw_s[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN);
            if (uw_s[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_UP);
            if (gw_s[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE);
        }
        if (fail_s) return -1;

        for (size_t t = 0; t < n_rows; t++) {
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            const float *eo_ptrs[QWEN4_TOP_K];
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                eo_ptrs[k] = exp_res + slot_p[t][k] * QWEN4_N_EMBD;
            }
            if (moe_madd8_check_2048(dst, eo_ptrs, sel_w + t * QWEN4_TOP_K) != 0) return -1;
        }
        return 0;
    }


    /* Multi-row MUL_MAT_ID expert grouping + heterogeneous Zhouyi NPU / CPU overlap */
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

    size_t  *assign_tok  = ctx->moe_assign_tok;
    int     *assign_slot = ctx->moe_assign_slot;
    size_t cur_pos[QWEN4_N_EXPERTS];
    memcpy(cur_pos, exp_offs, n_active * sizeof(size_t));
    for (size_t t = 0; t < n_rows; t++) {
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int u = eid_to_u[sel_ids[t * QWEN4_TOP_K + k]];
            size_t p = cur_pos[u]++;
            assign_tok[p] = t;
            assign_slot[p] = k;
        }
    }

    /* Partition >=8-row expert slices onto Zhouyi NPU (2-bit Q2_K + 4-bit Q4_K) when batch >= 16 */
    size_t cpu_start[QWEN4_N_EXPERTS];
    size_t cpu_cnt[QWEN4_N_EXPERTS];
    if (do_prof) {
        double now = profile_now_ms();
        g_moe_prof.prep_ms += now - t_entry;
        g_moe_prof.blocks++;
        g_moe_prof.tokens += n_rows;
        g_moe_prof.assigns += total_assign;
        g_moe_prof.unique_experts += n_active;
        t_entry = now;
    }
    const int log_route = ctx->npu_prefill && getenv("QWEN4_PROFILE_MOE");
    const int time_route = log_route || (ctx->npu_prefill && npu_adapt_routes(n_rows));
    double submit_start = (time_route || do_prof) ? profile_now_ms() : 0;
    int npu_submitted = npu_submit_moe(ctx, blk, block_idx, ffn_in, n_rows, sel_w,
                                       n_active, active_eids, exp_offs, assign_tok,
                                       assign_slot, cpu_start, cpu_cnt);

    double submit_end = (time_route || do_prof) ? profile_now_ms() : 0;
    if (do_prof) g_moe_prof.submit_ms += submit_end - submit_start;
    if (!npu_submitted) {
        for (size_t u = 0; u < n_active; u++) {
            cpu_start[u] = exp_offs[u];
            cpu_cnt[u]   = exp_offs[u + 1] - exp_offs[u];
        }
    }

    /* Run Q8_0 shared expert on CPU CONCURRENTLY with Zhouyi NPU routed tiles! */
    double t_shared = do_prof ? profile_now_ms() : 0.0;
    int shared_rc = shared_expert_run_rows(&blk->shared_expert, ffn_in, n_rows, sh_out);
    if (do_prof) g_moe_prof.shared_ms += profile_now_ms() - t_shared;
    if (shared_rc != 0) {
        if (npu_submitted) (void) npu_wait_async(ctx->npu_prefill);
        return -1;
    }

    const size_t per_exp_bytes = blk->gate_exp_stride + blk->up_exp_stride + blk->down_exp_stride;
    const int cache_fits_all = (n_active * 3u <= ctx->expert_cache.max_entries &&
                                n_active <= ctx->expert_cache.max_bytes / per_exp_bytes);

    if (!cache_fits_all) {
        if (npu_submitted) (void) npu_wait_async(ctx->npu_prefill);
#ifdef QWEN4_VERIFY_EXPERIMENT
        /* No accelerator, no grouped kernels, no changed dispatch on a miss. */
        verify_reuse_entry *reuse = NULL;
        size_t reuse_n = 0;
        const char *reuse_env = getenv("QWEN4_VERIFY_EXPERT_REUSE");
        if (verify_reuse && n_rows >= 2 && n_rows <= 15 && !ctx->npu_prefill &&
            !npu_submitted && reuse_env && strcmp(reuse_env, "1") == 0)
            reuse = malloc(n_rows * QWEN4_TOP_K * sizeof(*reuse));
        if (observe) {
            g_verify_metrics.per_row_blocks++;
            g_verify_metrics.per_row_assignments += n_rows * QWEN4_TOP_K;
            int eligible = n_rows >= 2 && n_rows <= 15 && !ctx->npu_prefill && !npu_submitted;
            if (eligible) g_verify_metrics.eligible_blocks++;
            if (eligible && reuse_env && strcmp(reuse_env, "1") == 0 && !reuse) g_verify_metrics.scratch_failures++;
        }
#endif
        float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
        const uint8_t *gw[QWEN4_TOP_K] = {0}, *uw[QWEN4_TOP_K] = {0}, *dw[QWEN4_TOP_K] = {0};
        for (size_t t = 0; t < n_rows; t++) {
            const float *x = ffn_in + t * QWEN4_N_EMBD;
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            memcpy(dst, sh_out + t * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int eid = sel_ids[t * QWEN4_TOP_K + k];
                gw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE,
                    blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
                uw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_UP,
                    blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
                dw[k] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN,
                    blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
                if (!gw[k] || !uw[k] || !dw[k]) {
                    for (int j = 0; j <= k; j++) {
                        int e = sel_ids[t * QWEN4_TOP_K + j];
                        if (gw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_GATE);
                        if (uw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_UP);
                        if (dw[j]) engine_expert_release(ctx, bypass, block_idx, e, EXPERT_COMP_DOWN);
                    }
                    goto row_failure;
                }
            }
            uint8_t x_q8k[(QWEN4_N_EMBD / 256) * 292];
            q8k_quant_row(x, x_q8k, QWEN4_N_EMBD);
            int expert_fail[QWEN4_TOP_K] = {0};
#ifdef QWEN4_VERIFY_EXPERIMENT
            if (reuse) {
                verify_run_row(blk, sel_ids + t * QWEN4_TOP_K, x_q8k, gw, uw, dw,
                               exp_out, expert_fail, reuse, &reuse_n, observe);
            } else
#endif
            {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (int k = 0; k < QWEN4_TOP_K; k++) {
                    expert_fail[k] = run_packed_expert(x_q8k, gw[k], blk->gate_exp_type, uw[k], blk->up_exp_type,
                                                       dw[k], blk->down_exp_type, exp_out[k]);
                }
#ifdef QWEN4_VERIFY_EXPERIMENT
                if (observe) g_verify_metrics.per_row_executed += QWEN4_TOP_K;
#endif
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int eid = sel_ids[t * QWEN4_TOP_K + k];
                engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN);
                engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_UP);
                engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                if (expert_fail[k] != 0) goto row_failure;
                float w = sel_w[t * QWEN4_TOP_K + k];
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * exp_out[k][d];
                    if (!isfinite(dst[d])) goto row_failure;
                }
            }
        }
#ifdef QWEN4_VERIFY_EXPERIMENT
        free(reuse);
#endif
        return 0;
row_failure:
#ifdef QWEN4_VERIFY_EXPERIMENT
        free(reuse);
#endif
        return -1;
    }

#ifdef QWEN4_VERIFY_EXPERIMENT
    if (observe) { g_verify_metrics.other_group_blocks++; g_verify_metrics.group_assignments += n_rows * QWEN4_TOP_K; }
#endif
    /* Execute CPU active/remainder expert slices via zero-copy indexed 8-thread SVE2 MUL_MAT_ID */
    const size_t q8k_in_row  = (QWEN4_N_EMBD / 256u) * 292u;
    const size_t q8k_act_row = (QWEN4_FFN_EXP / 256u) * 292u;
    uint8_t *all_q8k     = ctx->moe_all_q8k;
    float   *act_all     = ctx->moe_act_all;
    uint8_t *act_q8k     = ctx->moe_act_q8k;
    float   *all_exp_out = ctx->moe_all_exp_out;

    int q8_prepared = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t cpu_active_u[QWEN4_N_EXPERTS];
        size_t n_cpu_u = 0;
        size_t total_cpu_rows = 0;
        for (size_t u = 0; u < n_active; u++) {
            if (cpu_cnt[u] > 0) {
                cpu_active_u[n_cpu_u++] = u;
                total_cpu_rows += cpu_cnt[u];
            }
        }
        if (do_prof && pass == 0) {
            for (size_t u = 0; u < n_active; u++) {
                size_t cnt = cpu_cnt[u];
                if (cnt == 0) continue;
                g_moe_prof.cpu_slices++;
                if (cnt < 8) g_moe_prof.hist[0]++;
                else if (cnt < 16) g_moe_prof.hist[1]++;
                else if (cnt < 24) g_moe_prof.hist[2]++;
                else if (cnt < 32) g_moe_prof.hist[3]++;
                else g_moe_prof.hist[4]++;
            }
        }

        if (n_cpu_u > 0) {
            double t_cpu = do_prof ? profile_now_ms() : 0.0;
            if (!q8_prepared) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8)
#endif
                for (size_t t = 0; t < n_rows; t++) {
                    q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, all_q8k + t * q8k_in_row, QWEN4_N_EMBD);
                }
                q8_prepared = 1;
            }

            const uint8_t *agw[QWEN4_N_EXPERTS], *auw[QWEN4_N_EXPERTS], *adw[QWEN4_N_EXPERTS];
            int acq_ok = 1;
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                agw[u] = auw[u] = adw[u] = NULL;
            }
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                int eid = active_eids[u];
                agw[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE,
                    blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
                auw[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_UP,
                    blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
                adw[u] = engine_expert_acquire(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN,
                    blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
                if (!agw[u] || !auw[u] || !adw[u]) { acq_ok = 0; break; }
            }
            int any_fail = !acq_ok;
            if (acq_ok) {
                const size_t n_sub = (qwen4_compact_hc_enabled() && n_rows >= 16u && n_cpu_u >= 16u) ? 2u : 8u;
                const size_t n_tiles = n_cpu_u * n_sub;
                int gate_fail = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_fail)
#endif
                {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (size_t tile = 0; tile < n_tiles; tile++) {
                        size_t u = cpu_active_u[tile / n_sub];
                        size_t s = tile % n_sub;
                        size_t off = cpu_start[u];
                        size_t cnt = cpu_cnt[u];
                        const size_t slice_n = QWEN4_FFN_EXP / n_sub; /* 256 or 64 */
                        const size_t r0 = s * slice_n;
                        const size_t gate_bytes = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
                        const size_t up_bytes = ggml_weight_row_bytes(blk->up_exp_type, QWEN4_N_EMBD);
                        float gs_stack[32 * 256], us_stack[32 * 256];
                        float *gs = cnt <= 32u ? gs_stack : malloc(cnt * slice_n * sizeof(float));
                        float *us = cnt <= 32u ? us_stack : malloc(cnt * slice_n * sizeof(float));
                        if (!gs || !us) {
                            if (gs != gs_stack) free(gs);
                            if (us != us_stack) free(us);

#ifdef _OPENMP
#pragma omp atomic write
#endif
                            gate_fail = 1;
                            continue;
                        }
                        if (matmul_q8k_any_indexed(all_q8k, assign_tok + off,
                                                   agw[u] + r0 * gate_bytes, blk->gate_exp_type,
                                                   gs, cnt, slice_n, QWEN4_N_EMBD) != 0 ||
                            matmul_q8k_any_indexed(all_q8k, assign_tok + off,
                                                   auw[u] + r0 * up_bytes, blk->up_exp_type,
                                                   us, cnt, slice_n, QWEN4_N_EMBD) != 0) {

#ifdef _OPENMP
#pragma omp atomic write
#endif
                            gate_fail = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                float *dst_act = act_all + (off + r) * QWEN4_FFN_EXP + r0;
                                moe_swiglu_apply(dst_act, gs + r * slice_n, us + r * slice_n, slice_n);
                            }
                        }
                        if (gs != gs_stack) free(gs);
                        if (us != us_stack) free(us);
                    }

                    if (!gate_fail) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (size_t ci = 0; ci < n_cpu_u; ci++) {
                            size_t u = cpu_active_u[ci];
                            for (size_t p = cpu_start[u]; p < cpu_start[u] + cpu_cnt[u]; p++) {
                                q8k_quant_row(act_all + p * QWEN4_FFN_EXP,
                                              act_q8k + p * q8k_act_row, QWEN4_FFN_EXP);
                            }
                        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                        for (size_t tile = 0; tile < n_tiles; tile++) {
                            size_t u = cpu_active_u[tile / n_sub];
                            size_t s = tile % n_sub;
                            size_t off = cpu_start[u];
                            size_t cnt = cpu_cnt[u];
                            const size_t slice_n = QWEN4_N_EMBD / n_sub; /* 1024 or 256 */
                            const size_t r0 = s * slice_n;
                            const size_t down_bytes = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
                            float ds_stack[32 * 1024];
                            float *ds = cnt <= 32u ? ds_stack : malloc(cnt * slice_n * sizeof(float));
                            if (!ds) {
                                any_fail = 1;
                                continue;
                            }
                            if (matmul_q8k_any_prequant(act_q8k + off * q8k_act_row,
                                                        adw[u] + r0 * down_bytes, blk->down_exp_type,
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
                any_fail |= gate_fail;
            }
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                int eid = active_eids[u];
                if (adw[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_DOWN);
                if (auw[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_UP);
                if (agw[u]) engine_expert_release(ctx, bypass, block_idx, eid, EXPERT_COMP_GATE);
            }
            if (any_fail) {
                if (npu_submitted && pass == 0) (void) npu_wait_async(ctx->npu_prefill);
                return -1;
            }
            npu_count_cpu(ctx->npu_prefill, total_cpu_rows);
            if (do_prof) g_moe_prof.cpu_ms += profile_now_ms() - t_cpu;
        }
        if (do_prof && pass == 0) {
            g_moe_prof.cpu_rows += total_cpu_rows;
            g_moe_prof.dev_rows += total_assign - total_cpu_rows;
        }

        if (pass == 0 && npu_submitted) {
            double wait_start = time_route ? profile_now_ms() : 0;
            double t_wait = do_prof ? profile_now_ms() : 0.0;
            int wait_rc = npu_wait_async(ctx->npu_prefill);
            if (do_prof) g_moe_prof.wait_ms += profile_now_ms() - t_wait;
            if (wait_rc == 0) {
                unsigned next = npu_route_feedback(ctx->npu_prefill, n_rows, total_assign - total_cpu_rows,
                                                   submit_end, wait_start);
                if (log_route) {
                    double done = profile_now_ms();
                    fprintf(stderr, "route block=%d rows=%zu device_rows=%zu submit_ms=%.3f host_ms=%.3f wait_ms=%.3f next_pct=%u\n",
                            block_idx, n_rows, total_assign - total_cpu_rows, submit_end - submit_start,
                            wait_start - submit_end, done - wait_start, next);
                }
                break;
            }
            /* Contained NPU failure: discard uncommitted NPU buffer and recompute those slices on CPU */
            npu_submitted = 0;
            for (size_t u = 0; u < n_active; u++) {
                size_t npu_done = cpu_start[u] - exp_offs[u];
                cpu_start[u] = exp_offs[u];
                cpu_cnt[u]   = npu_done;
            }
            continue;
        }
        break;
    }

    /* Combine shared expert + NPU routed tiles + CPU routed remainders */
    double t_comb = do_prof ? profile_now_ms() : 0.0;
    if (npu_submitted) {
        for (size_t i = 0; i < n_rows * QWEN4_N_EMBD; i++) {
            ffn_out[i] = sh_out[i] + ctx->moe_npu_accum[i];
            if (!isfinite(ffn_out[i])) return -1;
        }
        for (size_t u = 0; u < n_active; u++) {
            for (size_t p = cpu_start[u]; p < cpu_start[u] + cpu_cnt[u]; p++) {
                size_t tok = assign_tok[p];
                int slot = assign_slot[p];
                float w = sel_w[tok * QWEN4_TOP_K + (size_t) slot];
                float *dst = ffn_out + tok * QWEN4_N_EMBD;
                const float *eo = all_exp_out + (tok * QWEN4_TOP_K + (size_t) slot) * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * eo[d];
                    if (!isfinite(dst[d])) return -1;
                }
            }
        }
    } else {
        memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
        for (size_t t = 0; t < n_rows; t++) {
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                float w = sel_w[t * QWEN4_TOP_K + k];
                const float *eo = all_exp_out + (t * QWEN4_TOP_K + (size_t) k) * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * eo[d];
                    if (!isfinite(dst[d])) return -1;
                }
            }
        }
    }
    if (do_prof) g_moe_prof.combine_ms += profile_now_ms() - t_comb;
    return 0;
}


/* Preserve the serial gate/up and down reductions. At four assignments
 * per expert the packed kernels move the scales across the reduction. A
 * tile of three also fits the fused shared expert and has <=24 experts.
 * The enclosing target pass still owns all snapshots and draft rows. */
static int verify_moe(forward_pass_ctx *ctx, int block, const float *x, size_t rows,
                      float *y, int bypass) {
    size_t tile = 3;
#ifdef _OPENMP
    if (omp_in_parallel() || omp_get_max_threads() < 8) tile = 1;
#else
    tile = 1;
#endif
    const qwen4_block_ctx *blk = &ctx->blocks[block];
    /* A grouped Q2_K down tile (N=512) can change the scale order
     * even at two or three rows. Keep the serial down kernel in verification. */
    if (blk->down_exp_type == GGML_T_Q2_K || !ggml_is_q8k_type(blk->down_exp_type)) tile = 1;
    /* Never fall through to the general grouped path on a small cache. */
    while (tile > 1 && !small_moe_fits(ctx, blk, tile)) tile--;
    for (size_t t = 0; t < rows; t += tile) {
        size_t n = rows - t < tile ? rows - t : tile;
        if (engine_run_block_moe_mode(ctx, block, x + t * QWEN4_N_EMBD, n,
                                      y + t * QWEN4_N_EMBD, bypass, 1, 1)) return -1;
    }
    return 0;
}

int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out) {
    return engine_run_block_moe_mode(ctx, block_idx, ffn_in, n_rows, ffn_out, 0, 0, 0);
}

#ifdef QWEN4_VERIFY_EXPERIMENT
/* Offline fixture hook: exercises exactly the production block implementation. */
int qwen4_test_verify_reuse_block(forward_pass_ctx *ctx, int block_idx, const float *input,
                                  size_t rows, float *output, int verify,
                                  size_t stats[3]) {
    g_moe_prof.reuse_candidates = g_moe_prof.reuse_executed = g_moe_prof.reuse_skipped = 0;
    int rc = engine_run_block_moe_mode(ctx, block_idx, input, rows, output, 0, verify, 0);
    stats[0] = g_moe_prof.reuse_candidates;
    stats[1] = g_moe_prof.reuse_executed;
    stats[2] = g_moe_prof.reuse_skipped;
    return rc;
}
#endif

static int score_streams(forward_pass_ctx *ctx, const float *head_streams, size_t logit_rows,
                         float *last_norm, float *output_logits, int *out_argmax_ids, int stable);

/* Keep the short 8-channel gate and its reduction order for every verified
 * row. The wide path can use packed dots or scalar sigmoid tails. */
static int pass_hc(hc_ctx *hc, const float *streams, size_t rows, float *mixed,
                   float *inject, int stable) {
    if (!stable || rows <= 4) return hc_mix(hc, streams, rows, mixed, inject);
    for (size_t t = 0; t < rows; t += 4) {
        size_t n = rows - t < 4 ? rows - t : 4;
        if (hc_mix(hc, streams + t * QWEN4_HC_DIM, n, mixed + t * QWEN4_N_EMBD,
                   inject ? inject + t * QWEN4_HC_STREAMS : NULL)) return -1;
    }
    return 0;
}

static int forward_pass_run_impl(forward_pass_ctx *ctx, const int *input_tokens,
                                 int seq_len, int tree_fork, int prefill, int head_all,
                                 float *output_logits, int *out_argmax_ids, float *out_h_nextn,
                                 int n_snaps, const int *snap_indices,
                                 qwen4_state_checkpoint *const *out_ckpts) {
    if (!ctx || !input_tokens || seq_len <= 0) return -1;
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_ckpts)) return -1;
    if (tree_fork && (seq_len != 3 || n_snaps != 1 || snap_indices[0] != 0 || !out_ckpts[0])) return -1;

    const size_t T = (size_t) seq_len;
    const int want_head = (output_logits != NULL || out_argmax_ids != NULL);
    const size_t logit_rows = want_head ? (head_all ? T : 1u) : 0u;

    int valid_snaps = 0;
    int eff_indices[QWEN4_MAX_INLINE_SNAPS];
    qwen4_state_checkpoint *eff_ckpts[QWEN4_MAX_INLINE_SNAPS];
    memset(eff_indices, 0, sizeof(eff_indices));
    memset(eff_ckpts, 0, sizeof(eff_ckpts));
    for (int s = 0; s < n_snaps; s++) {
        if (out_ckpts[s] && snap_indices[s] >= 0 && snap_indices[s] < seq_len) {
            if (valid_snaps > 0 && snap_indices[s] <= eff_indices[valid_snaps - 1]) return -1;
            eff_indices[valid_snaps] = snap_indices[s];
            eff_ckpts[valid_snaps]   = out_ckpts[s];
            valid_snaps++;
        }
    }

    const int trace = qwen4_trace_enabled();
    const double pass_start = trace ? profile_now_ms() : 0;
    if (engine_ensure_pass_ws(ctx, T, logit_rows) != 0) return -1;
    if (trace) qwen4_trace_set_pass(T);
    float *streams   = ctx->ws_streams;
    float *mixed     = ctx->ws_mixed;
    float *inject    = ctx->ws_inject;
    float *blk_out   = ctx->ws_blk_out;
    float *last_norm = logit_rows > 0 ? ctx->ws_last_norm : NULL;
    int rc = -1;
    const int do_profile = getenv("QWEN4_PROFILE") != NULL;
    const char *scan_env = getenv("QWEN4_EXPERT_SCAN_BYPASS");
    const int scan_pass = prefill || tree_fork || valid_snaps > 0;
    const int stable = !prefill && out_argmax_ids && head_all && ctx->output_type == GGML_T_Q8_0 &&
                       !ctx->output_q2h && !ctx->npu_prefill && valid_snaps == 1 && eff_indices[0] == 0 &&
                       T > 1 && cpu_stable_verify() && gpu_allows_stable_verify();
    const int scan_bypass = scan_env && strcmp(scan_env, "1") == 0 && scan_pass;
    const char *raw_env = trace ? getenv("QWEN4_EXPERT_RAW_PROFILE") : NULL;
    const int raw_profile = raw_env && strcmp(raw_env, "1") == 0 &&
                            expert_raw_profile_begin(&ctx->expert_cache, scan_pass) == 0;
    const int timed = do_profile || trace;
    double t_hc = 0.0, t_mix = 0.0, t_ssm = 0.0, t_qsa = 0.0, t_moe = 0.0, t_head = 0.0, tb;
    if (do_profile) memset(&g_moe_prof, 0, sizeof(g_moe_prof));
    ssm_profile_reset();

    for (int s = 0; s < valid_snaps; s++) {
        qwen4_checkpoint_release(eff_ckpts[s]);
        memset(&eff_ckpts[s]->ple, 0, sizeof(eff_ckpts[s]->ple));
        memset(eff_ckpts[s]->mtp_pending_h, 0, sizeof(eff_ckpts[s]->mtp_pending_h));
    }

    /* Kick off asynchronous NVMe `MADV_WILLNEED` DMA for Block 1's 41 GB PLE rows
     * BEFORE Block 0 starts, hiding NVMe latency behind Block 0's compute (2.2 ms decode / 210 ms prefill)! */
    if (T <= 4096u && QWEN4_N_BLOCKS > 1 && ctx->blocks[1].ple.enabled && ctx->ssm_state[1]) {
        ple_prefetch_async(&ctx->blocks[1].ple, input_tokens, T, ctx->ssm_state[1], tree_fork);
    }

    /* 1. Embed each token (or inject multimodal visual embeddings) and replicate across 4 HC streams */
    for (size_t t = 0; t < T; t++) {
        float emb[QWEN4_N_EMBD];
        const float *vis_row = NULL;
        if (ctx->n_vis_spans > 0 && ctx->vis_spans) {
            int kv_pos = ctx->pos + (int) t;
            for (int v = 0; v < ctx->n_vis_spans; v++) {
                const qwen4_vis_span_t *sp = &ctx->vis_spans[v];
                int n_sp = sp->nx * sp->ny;
                if (sp->embd && kv_pos >= sp->kv_start && kv_pos < sp->kv_start + n_sp) {
                    vis_row = sp->embd + (size_t)(kv_pos - sp->kv_start) * QWEN4_N_EMBD;
                    break;
                }
            }
        }
        const float *src_emb = vis_row;
        if (!src_emb) {
            if (engine_embed_token(ctx, input_tokens[t], emb) != 0) goto cleanup;
            src_emb = emb;
        }
        float *tok_streams = streams + t * QWEN4_HC_DIM;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            memcpy(tok_streams + s * QWEN4_N_EMBD, src_emb, QWEN4_N_EMBD * sizeof(float));
        }
    }

    /* 2. Run all 40 blocks in exact qwen4exp order: PLE -> attn HC -> mixer -> combine -> ffn HC -> MoE -> combine */
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        qwen4_block_ctx *blk = &ctx->blocks[b];
        blk->hc_attn.npu = ctx->npu_prefill;
        blk->hc_ffn.npu  = ctx->npu_prefill;
        blk->ssm.npu     = ctx->npu_prefill;
        blk->qsa.npu     = ctx->npu_prefill;

        const double layer_start = trace ? profile_now_ms() : 0;
        if (trace) {
            qwen4_trace_set_layer(b);
            qwen4_trace_set_phase("ple");
        }
        if (blk->ple.enabled) {
            if (tree_fork) {
                if (ple_run_tree2_ex(&blk->ple, input_tokens, ctx->ssm_state[b], streams,
                                     &eff_ckpts[0]->ple) != 0)
                    goto cleanup;
            } else {
                qwen4_ple_snapshot *psnaps[QWEN4_MAX_INLINE_SNAPS] = {0};
                for (int s = 0; s < valid_snaps; s++) psnaps[s] = &eff_ckpts[s]->ple;
                if (ple_run_multi_ex(&blk->ple, input_tokens, T, ctx->ssm_state[b], streams,
                                     valid_snaps, eff_indices, psnaps) != 0)
                    goto cleanup;
            }
        }

        tb = timed ? profile_now_ms() : 0;
        const double ple_ms = trace && blk->ple.enabled ? tb - layer_start : 0;
        if (trace) qwen4_trace_set_phase("hc_attn");
        if (pass_hc(&blk->hc_attn, streams, T, mixed, inject, stable) != 0) goto cleanup;
        const double mixer_start = timed ? profile_now_ms() : 0;
        const double attn_ms = mixer_start - tb;

        const char *mixer = blk->is_qsa ? "qsa" : "gdn";
        if (trace) qwen4_trace_set_phase(mixer);
        if (blk->is_qsa) {
            int arc = stable ? attention_run_verify(&blk->qsa, mixed, blk_out, ctx->kv_cache[b],
                                                     ctx->pos, seq_len, tree_fork)
                : tree_fork
                ? attention_run_tree2(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos)
                : (prefill
                   ? attention_run_prefill(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos, seq_len)
                   : attention_run(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos, seq_len));
            if (arc != 0) goto cleanup;
        } else {
            int sslot = qwen4_ssm_slot(b);
            if (stable) {
                if (ssm_run_verify(&blk->ssm, mixed, blk_out, ctx->ssm_state[b],
                                   seq_len, tree_fork, &eff_ckpts[0]->ssm[sslot]) != 0)
                    goto cleanup;
            } else if (tree_fork) {
                if (ssm_run_tree2_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b],
                                     &eff_ckpts[0]->ssm[sslot]) != 0)
                    goto cleanup;
            } else {
                qwen4_ssm_snapshot *ssnaps[QWEN4_MAX_INLINE_SNAPS] = {0};
                for (int s = 0; s < valid_snaps; s++) ssnaps[s] = &eff_ckpts[s]->ssm[sslot];
                int src = prefill
                    ? ssm_run_prefill_multi_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b], seq_len,
                                               valid_snaps, eff_indices, ssnaps)
                    : ssm_run_multi_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b], seq_len,
                                       valid_snaps, eff_indices, ssnaps);
                if (src != 0) goto cleanup;
            }
        }
        const double mixer_ms = timed ? profile_now_ms() - mixer_start : 0;
        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;

        if (trace) qwen4_trace_set_phase("hc_ffn");
        tb = timed ? profile_now_ms() : 0;
        if (pass_hc(&blk->hc_ffn, streams, T, mixed, inject, stable) != 0) goto cleanup;
        const double moe_start = timed ? profile_now_ms() : 0;
        const double ffn_ms = moe_start - tb;

        if (trace) qwen4_trace_set_phase("moe");
        int moe_rc = stable ? verify_moe(ctx, b, mixed, T, blk_out, scan_bypass)
                            : engine_run_block_moe_mode(ctx, b, mixed, T, blk_out, scan_bypass,
                                                       !prefill && (tree_fork || valid_snaps > 0), 0);
        if (moe_rc) goto cleanup;
        const double moe_ms = timed ? profile_now_ms() - moe_start : 0;
        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;
        if (do_profile) {
            t_hc += attn_ms + ffn_ms;
            t_mix += mixer_ms;
            if (blk->is_qsa) t_qsa += mixer_ms; else t_ssm += mixer_ms;
            t_moe += moe_ms;
        }
        if (trace) qwen4_trace_layer_event(layer_start, mixer, ple_ms, attn_ms, mixer_ms, ffn_ms, moe_ms,
                                   profile_now_ms() - layer_start);

        if (T >= 64u && ctx->on_block_step &&
            ctx->on_block_step(b + 1, QWEN4_N_BLOCKS, ctx->block_step_user) != 0) {
            goto cleanup;
        }
    }

    if (out_h_nextn) {
        memcpy(out_h_nextn, streams, T * QWEN4_HC_DIM * sizeof(float));
    }
    for (int s = 0; s < valid_snaps; s++) {
        int sidx = eff_indices[s];
        memcpy(eff_ckpts[s]->mtp_pending_h, streams + (size_t) sidx * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
        eff_ckpts[s]->has_head_streams = 1;
        eff_ckpts[s]->pos = ctx->pos + sidx + 1;
        eff_ckpts[s]->in_live_kv = 1;
        eff_ckpts[s]->valid = 1;
    }

    /* 3. Final output HC -> Q8_0 LM head [2048 -> 248320] */
    if (logit_rows > 0) {
        if (trace) {
            qwen4_trace_set_layer(-1);
            qwen4_trace_set_phase("head");
        }
        tb = timed ? profile_now_ms() : 0;
        const float *head_streams = head_all ? streams : (streams + (T - 1) * QWEN4_HC_DIM);
        int head_rc = score_streams(ctx, head_streams, logit_rows, last_norm, output_logits, out_argmax_ids, stable);
        if (timed) t_head = profile_now_ms() - tb;
        if (trace) qwen4_trace_head_event(tb, logit_rows, t_head, head_rc);
        if (head_rc) goto cleanup;
    }
    if (do_profile) {
        fprintf(stderr, "profile forward(T=%d): HC=%.3fms GDN=%.3fms QSA=%.3fms MoE=%.3fms head=%.3fms total=%.3fms\n",
                seq_len, t_hc, t_ssm, t_qsa, t_moe, t_head, t_hc + t_mix + t_moe + t_head);
        ssm_profile_report(seq_len, t_ssm);
        if (g_moe_prof.blocks > 0) {
            double known = g_moe_prof.prep_ms + g_moe_prof.submit_ms + g_moe_prof.shared_ms +
                           g_moe_prof.cpu_ms + g_moe_prof.wait_ms + g_moe_prof.combine_ms;
            fprintf(stderr, "profile moe(T=%d): total=%.3fms prep=%.3fms submit=%.3fms shared=%.3fms cpu=%.3fms wait=%.3fms combine=%.3fms other=%.3fms blocks=%zu tokens=%zu assigns=%zu unique=%zu cpu_rows=%zu dev_rows=%zu cpu_slices=%zu hist=%zu/%zu/%zu/%zu/%zu\n",
                    seq_len, t_moe, g_moe_prof.prep_ms, g_moe_prof.submit_ms, g_moe_prof.shared_ms,
                    g_moe_prof.cpu_ms, g_moe_prof.wait_ms, g_moe_prof.combine_ms, t_moe - known,
                    g_moe_prof.blocks, g_moe_prof.tokens, g_moe_prof.assigns, g_moe_prof.unique_experts,
                    g_moe_prof.cpu_rows, g_moe_prof.dev_rows, g_moe_prof.cpu_slices,
                    g_moe_prof.hist[0], g_moe_prof.hist[1], g_moe_prof.hist[2], g_moe_prof.hist[3],
                    g_moe_prof.hist[4]);
        }
    }
    ctx->pos += tree_fork ? 2 : seq_len;
    rc = 0;
cleanup:
    if (raw_profile) {
        expert_raw_report r;
        if (expert_raw_profile_end(&ctx->expert_cache, &r) == 0) {
            qwen4_trace_set_layer(-1);
            qwen4_trace_set_phase("pass");
            qwen4_trace_event("expert_raw", pass_start,
                              "\"kind\":\"%s\",\"bypass\":%d,\"rc\":%d,"
                              "\"hits\":%" PRIu64 ",\"misses\":%" PRIu64 ","
                              "\"admissions\":%" PRIu64 ",\"evictions\":%" PRIu64 ",\"bypasses\":%" PRIu64 ","
                              "\"protected_before\":%zu,\"protected_after\":%zu,"
                              "\"entries_before\":%zu,\"entries_after\":%zu,"
                              "\"logical_bytes_before\":%zu,\"logical_bytes_after\":%zu,"
                              "\"entry_cap\":%zu,\"logical_byte_cap\":%zu",
                              prefill ? "prefill" : tree_fork ? "tree" : valid_snaps > 0 ? "verify" : "decode",
                              scan_bypass, rc, r.hits, r.misses, r.admissions, r.evictions, r.bypasses,
                              r.protected_before, r.protected_after, r.entries_before, r.entries_after,
                              r.logical_bytes_before, r.logical_bytes_after,
                              ctx->expert_cache.max_entries, ctx->expert_cache.max_bytes);
        }
    }
    if (trace) qwen4_trace_pass_event(pass_start, t_head, profile_now_ms() - pass_start, rc);
    return rc;
}

int forward_pass_score_checkpoint(forward_pass_ctx *ctx, const qwen4_state_checkpoint *ckpt,
                                  float *logits, int *argmax) {
    if (!ctx || !ckpt || !ckpt->valid || !ckpt->has_head_streams || ckpt->pos != ctx->pos ||
        (!logits && !argmax)) return -1;
    float norm[QWEN4_N_EMBD];
    return score_streams(ctx, ckpt->mtp_pending_h, 1, norm, logits, argmax, 0);
}

static int score_streams(forward_pass_ctx *ctx, const float *head_streams, size_t logit_rows, float *last_norm,
                         float *output_logits, int *out_argmax_ids, int stable) {
    if (pass_hc(&ctx->output_hc, head_streams, logit_rows, last_norm, NULL, stable) != 0)
        goto cleanup;
    int head_done = stable ? 0 : gpu_head(ctx, last_norm, logit_rows, output_logits, out_argmax_ids);
    if (head_done < 0)
        goto cleanup;
    if (!head_done && ctx->output_q2h && ctx->output_type == GGML_T_Q8_0 && logit_rows >= 1u && logit_rows <= 8u &&
        cpu_has_q2h_fast()) {
        if (matmul_q2h_trunk_q8_0_rows(last_norm, ctx->output_q2h, ctx->output_weight, logit_rows,
                                       (size_t)ctx->vocab_size, QWEN4_N_EMBD, output_logits,
                                       out_argmax_ids) == 0) {
            head_done = 1;
        }
    }
    if (!head_done && output_logits) {
        if (matmul_any_f32(last_norm, ctx->output_weight, ctx->output_type, output_logits, logit_rows,
                           (size_t)ctx->vocab_size, QWEN4_N_EMBD) != 0) {
            goto cleanup;
        }
        if (check_finite_f32_buf(output_logits, logit_rows * (size_t)ctx->vocab_size) != 0)
            goto cleanup;
        if (out_argmax_ids) {
            for (size_t r = 0; r < logit_rows; r++) {
                const float *row = output_logits + r * (size_t)ctx->vocab_size;
                int best = 0;
                float best_v = row[0];
                for (int v = 1; v < ctx->vocab_size; v++) {
                    if (row[v] > best_v) {
                        best_v = row[v];
                        best = v;
                    }
                }
                out_argmax_ids[r] = best;
            }
        }
    } else if (!head_done && out_argmax_ids) {
        if (matmul_any_argmax_rows(last_norm, ctx->output_weight, ctx->output_type, logit_rows,
                                   (size_t)ctx->vocab_size, QWEN4_N_EMBD, out_argmax_ids) != 0) {
            goto cleanup;
        }
    }
    return 0;
cleanup:
    return -1;
}

int forward_pass_run_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                              int seq_len, int logits_all, float *output_logits,
                              float *out_h_nextn, int n_snaps, const int *snap_indices,
                              qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, logits_all,
                                 output_logits, NULL, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_prefill_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                      int seq_len, int logits_all, float *output_logits,
                                      float *out_h_nextn, int n_snaps, const int *snap_indices,
                                      qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 1, logits_all,
                                 output_logits, NULL, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_greedy_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                     int seq_len, int argmax_all, int *out_argmax_ids,
                                     float *out_h_nextn, int n_snaps, const int *snap_indices,
                                     qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, argmax_all,
                                 NULL, out_argmax_ids, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_prefill_greedy_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                             int seq_len, int argmax_all, int *out_argmax_ids,
                                             float *out_h_nextn, int n_snaps, const int *snap_indices,
                                             qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 1, argmax_all,
                                 NULL, out_argmax_ids, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_tree2_greedy(forward_pass_ctx *ctx, const int tokens[3],
                                  int out_argmax_ids[3], float *out_h_nextn,
                                  qwen4_state_checkpoint *out_ckpt0) {
    if (!out_ckpt0 || !out_argmax_ids) return -1;
    const int s0 = 0;
    qwen4_state_checkpoint *arr[1] = {out_ckpt0};
    return forward_pass_run_impl(ctx, tokens, 3, 1, 0, 1, NULL, out_argmax_ids, out_h_nextn,
                                 1, &s0, arr);
}

int forward_pass_run_tree2_ex(forward_pass_ctx *ctx, const int tokens[3],
                              float *output_logits, float *out_h_nextn,
                              qwen4_state_checkpoint *out_ckpt0) {
    if (!out_ckpt0 || !output_logits) return -1;
    const int s0 = 0;
    qwen4_state_checkpoint *arr[1] = {out_ckpt0};
    return forward_pass_run_impl(ctx, tokens, 3, 1, 0, 1, output_logits, NULL, out_h_nextn,
                                 1, &s0, arr);
}

int forward_pass_run_ex(forward_pass_ctx *ctx, const int *input_tokens,
                        int seq_len, int logits_all, float *output_logits,
                        float *out_h_nextn, int snap_idx,
                        qwen4_state_checkpoint *out_ckpt) {
    if (out_ckpt && snap_idx >= 0) {
        qwen4_state_checkpoint *arr[1] = {out_ckpt};
        return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, logits_all,
                                     output_logits, NULL, out_h_nextn, 1, &snap_idx, arr);
    }
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, logits_all,
                                 output_logits, NULL, out_h_nextn, 0, NULL, NULL);
}

int forward_pass_run_greedy_ex(forward_pass_ctx *ctx, const int *input_tokens,
                               int seq_len, int argmax_all, int *out_argmax_ids,
                               float *out_h_nextn, int snap_idx,
                               qwen4_state_checkpoint *out_ckpt) {
    if (out_ckpt && snap_idx >= 0) {
        qwen4_state_checkpoint *arr[1] = {out_ckpt};
        return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, argmax_all,
                                     NULL, out_argmax_ids, out_h_nextn, 1, &snap_idx, arr);
    }
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 0, argmax_all,
                                 NULL, out_argmax_ids, out_h_nextn, 0, NULL, NULL);
}

int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits) {
    if (!output_logits) return -1;
    return forward_pass_run_ex(ctx, input_tokens, seq_len, 0, output_logits, NULL, -1, NULL);
}

int forward_pass_run_prefill(forward_pass_ctx *ctx, const int *input_tokens,
                             int seq_len, float *output_logits) {
    if (!output_logits) return -1;
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, 1, 0,
                                 output_logits, NULL, NULL, 0, NULL, NULL);
}
