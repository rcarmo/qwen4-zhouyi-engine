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

void forward_pass_reset(forward_pass_ctx *ctx) {
    if (!ctx) return;
    ctx->pos = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) qwen4_attention_state_reset(ctx->kv_cache[b]);
        else qwen4_recurrent_state_reset(ctx->ssm_state[b]);
    }
}

void forward_pass_cleanup(forward_pass_ctx *ctx) {
    if (!ctx) return;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        ple_cleanup(&ctx->blocks[b].ple);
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

static int run_packed_expert(const uint8_t *x_q8k,
                             const uint8_t *gw, const uint8_t *uw,
                             const uint8_t *dw, float *out_2048) {
    float gate_out[QWEN4_FFN_EXP];
    float up_out[QWEN4_FFN_EXP];
    float act[QWEN4_FFN_EXP];
    if (!gw || !uw || !dw) return -1;
    if (matmul_q2k_q8k_prequant(x_q8k, gw, gate_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0 ||
        matmul_q2k_q8k_prequant(x_q8k, uw, up_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0) return -1;
    for (int i = 0; i < QWEN4_FFN_EXP; i++) {
        float g = gate_out[i];
        act[i] = (g / (1.0f + expf(-g))) * up_out[i];
    }
    if (matmul_q4k_q8k(act, dw, out_2048, 1, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) return -1;
    for (int d = 0; d < QWEN4_N_EMBD; d++) if (!isfinite(out_2048[d])) return -1;
    return 0;
}

int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out) {
    if (!ctx || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS || !ffn_in || !ffn_out || n_rows == 0)
        return -1;

    /* Full 24-row routes use the mixed Q2_K/Q4_K Zhouyi path; all other routes, missing
     * devices, and quarantined jobs continue on the verified CPU graph below. */
    const qwen4_block_ctx *blk = &ctx->blocks[block_idx];
    float *scores  = malloc(n_rows * QWEN4_N_EXPERTS * sizeof(float));
    int   *sel_ids = malloc(n_rows * QWEN4_TOP_K * sizeof(int));
    float *sel_w   = malloc(n_rows * QWEN4_TOP_K * sizeof(float));
    float *sh_out  = malloc(n_rows * QWEN4_N_EMBD * sizeof(float));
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
    free(scores);
    free(sel_ids);
    free(sel_w);
    free(sh_out);
    return rc;
}

int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits) {
    if (!ctx || !input_tokens || !output_logits || seq_len <= 0) return -1;
    const size_t T = (size_t) seq_len;

    float *streams  = malloc(T * QWEN4_HC_DIM * sizeof(float));
    float *mixed    = malloc(T * QWEN4_N_EMBD * sizeof(float));
    float *inject   = malloc(T * QWEN4_HC_STREAMS * sizeof(float));
    float *blk_out  = malloc(T * QWEN4_N_EMBD * sizeof(float));
    float *last_norm = malloc(QWEN4_N_EMBD * sizeof(float));
    int rc = -1;
    int do_profile = getenv("QWEN4_PROFILE") != NULL;
    double t_hc = 0.0, t_mix = 0.0, t_ssm = 0.0, t_qsa = 0.0, t_moe = 0.0, t_head = 0.0, tb;

    if (!streams || !mixed || !inject || !blk_out || !last_norm) goto cleanup;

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
            if (ple_run(&blk->ple, input_tokens, T, ctx->ssm_state[b], streams) != 0) goto cleanup;
        }

        tb = profile_now_ms();
        if (hc_mix(&blk->hc_attn, streams, T, mixed, inject) != 0) goto cleanup;
        if (do_profile) t_hc += profile_now_ms() - tb;

        tb = profile_now_ms();
        if (blk->is_qsa) {
            if (attention_run(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos, seq_len) != 0)
                goto cleanup;
        } else {
            if (ssm_run(&blk->ssm, mixed, blk_out, ctx->ssm_state[b], seq_len) != 0)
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

    /* 3. Final output HC on the last token's 4 streams -> Q8_0 LM head [2048 -> 248320] */
    tb = profile_now_ms();
    const float *last_streams = streams + (T - 1) * QWEN4_HC_DIM;
    if (hc_mix(&ctx->output_hc, last_streams, 1, last_norm, NULL) != 0) goto cleanup;
    if (matmul_q8_0_f32(last_norm, ctx->output_weight, output_logits,
                        1, (size_t) ctx->vocab_size, QWEN4_N_EMBD) != 0) {
        goto cleanup;
    }
    for (int v = 0; v < ctx->vocab_size; v++) {
        if (!isfinite(output_logits[v])) goto cleanup;
    }

    if (do_profile) {
        t_head += profile_now_ms() - tb;
        fprintf(stderr, "profile forward: HC=%.3fms GDN=%.3fms QSA=%.3fms MoE=%.3fms head=%.3fms total=%.3fms\n",
                t_hc, t_ssm, t_qsa, t_moe, t_head, t_hc + t_mix + t_moe + t_head);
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
