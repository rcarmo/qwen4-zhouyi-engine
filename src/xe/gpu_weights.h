#pragma once

#include "xe_backend.h"
#if defined(QWEN4_HAVE_XE) && defined(__linux__)
static void xe_drop_gguf_span(const gguf_model_set *set, const void *ptr, size_t len) {
    long pg_l = sysconf(_SC_PAGESIZE);
    if (!set || !ptr || !len || pg_l <= 0) return;
    const size_t pg = (size_t) pg_l;
    const uintptr_t p = (uintptr_t) ptr;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *sh = &set->shards[s];
        const uintptr_t sb = (uintptr_t) sh->base;
        if (!sh->base || p < sb || p - sb >= sh->file_size) continue;
        uintptr_t beg = (p + pg - 1u) & ~(pg - 1u);
        uintptr_t end = (p + len) & ~(pg - 1u);
        if (end > beg) {
            /* Unmap PTEs first so folio_mapped() == 0, then evict clean file page cache. */
            (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
            if (sh->fd >= 0) {
                (void) posix_fadvise(sh->fd, (off_t)(beg - sb), (off_t)(end - beg), POSIX_FADV_DONTNEED);
            }
        }
        break;
    }
}
#endif
static inline void gpu_bind_block(qwen4_block_ctx *blk, const gguf_model_set *set, const void *gd, size_t gs, const void *ud, size_t us, const void *dd, size_t ds) {
        if (qwen4_xe_is_enabled() &&
            ((blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) ||
             (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K)) &&
            blk->down_exp_type == GGML_T_Q4_K) {
            const uint8_t *ag = NULL, *au = NULL, *ad = NULL;
            if (qwen4_xe_setup_moe_arena((const uint8_t *) gd, gs,
                                         (const uint8_t *) ud, us,
                                         (const uint8_t *) dd, ds,
                                         &ag, &au, &ad) == 0) {
                blk->gate_exps = ag;
                blk->up_exps   = au;
                blk->down_exps = ad;
#if defined(__linux__)
                xe_drop_gguf_span(set, gd, gs);
                xe_drop_gguf_span(set, ud, us);
                xe_drop_gguf_span(set, dd, ds);
#endif
            }
        }
        if (qwen4_xe_is_enabled()) {
            const uint8_t *d_srcs[2];
            size_t         d_lens[2];
            const uint8_t *d_outs[2];
            int            d_kinds[2];
            size_t         nd = 0;

            if (blk->is_qsa) {
                if (blk->qsa.q_type == GGML_T_Q8_0 && blk->qsa.q_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->qsa.q_weight;
                    d_lens[nd] = 8192u * (2048u / 32u) * 34u;
                    d_kinds[nd++] = 0;
                }
                if (blk->qsa.output_type == GGML_T_Q8_0 && blk->qsa.output_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->qsa.output_weight;
                    d_lens[nd] = 2048u * (4096u / 32u) * 34u;
                    d_kinds[nd++] = 1;
                }
            } else {
                if (blk->ssm.qkv_gate_type == GGML_T_Q8_0 && blk->ssm.qkv_gate_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->ssm.qkv_gate_weight;
                    d_lens[nd] = 12288u * (2048u / 32u) * 34u;
                    d_kinds[nd++] = 2;
                }
                if (blk->ssm.out_type == GGML_T_Q8_0 && blk->ssm.out_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->ssm.out_weight;
                    d_lens[nd] = 2048u * (4096u / 32u) * 34u;
                    d_kinds[nd++] = 3;
                }
            }
            if (nd > 0 && qwen4_xe_setup_dense_spans(nd, d_srcs, d_lens, d_outs) == 0) {
                for (size_t di = 0; di < nd; di++) {
                    switch (d_kinds[di]) {
                        case 0: blk->qsa.q_weight        = d_outs[di]; break;
                        case 1: blk->qsa.output_weight   = d_outs[di]; break;
                        case 2: blk->ssm.qkv_gate_weight = d_outs[di]; break;
                        case 3: blk->ssm.out_weight      = d_outs[di]; break;
                    }
#if defined(__linux__)
                    xe_drop_gguf_span(set, d_srcs[di], d_lens[di]);
#endif
                }
            }
        }
}

static inline void gpu_bind_head(forward_pass_ctx *ctx, const gguf_model_set *set) {
    if (qwen4_xe_is_enabled() && ctx->output_type == GGML_T_Q8_0 && ctx->output_weight) {
        const uint8_t *h_src = ctx->output_weight;
        const size_t   h_len = (size_t) ctx->vocab_size * (QWEN4_N_EMBD / 32u) * 34u;
        const uint8_t *h_out = NULL;
        if (qwen4_xe_setup_dense_spans(1u, &h_src, &h_len, &h_out) == 0 && h_out) {
            ctx->output_weight = h_out;
#if defined(__linux__)
            xe_drop_gguf_span(set, h_src, h_len);
#endif
        }
    }
}

static inline void gpu_release_weights(void) {
    qwen4_xe_release_moe_arenas();
}
