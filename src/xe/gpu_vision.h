#pragma once

#include "xe_backend.h"
typedef struct {
    const uint8_t *aq8;
    const uint8_t *bq8;
    float         *c;
    size_t         m, n_total, k, xe_n;
} vis_xe_ncol_job;

static int vis_xe_ncol_cpu_cb(void *opaque) {
    vis_xe_ncol_job *j = (vis_xe_ncol_job *) opaque;
    if (j->xe_n >= j->n_total) return 0;
    const size_t q8_row = (j->k / 32u) * 34u;
    return matmul_q8_0_prequant_cols_cpu(j->aq8, j->bq8 + j->xe_n * q8_row,
                                         j->c + j->xe_n, j->m, j->n_total - j->xe_n,
                                         j->n_total, j->k);
}
static inline int gpu_vis_q8(const uint8_t *aq8, const uint8_t *w_q8, float *C, size_t M, size_t N, size_t K) {
    if (qwen4_xe_is_enabled() && M >= 64u && N >= 256u && (N & 3u) == 0u && (K & 63u) == 0u) {
        size_t pct = 40u; /* Measured minimum (2,633 ms vs 5,688 ms baseline) on 4P+8E + Iris Xe */
        const char *ep = getenv("QWEN4_XE_VIS_PCT");
        if (ep && *ep) {
            long v = strtol(ep, NULL, 10);
            if (v >= 0 && v <= 100) pct = (size_t) v;
        }
        if (pct > 0u) {
            size_t xe_n = (pct >= 100u) ? N : (((N * pct / 100u + 3u) / 4u) * 4u);
            if (xe_n >= 64u && xe_n <= N) {
                vis_xe_ncol_job job = {
                    .aq8 = aq8, .bq8 = w_q8, .c = C,
                    .m = M, .n_total = N, .k = K, .xe_n = xe_n
                };
                if (qwen4_xe_dense_q8_0_ncol_coop(aq8, w_q8, C, M, xe_n, N, K,
                                                  vis_xe_ncol_cpu_cb, &job) == 0) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

static inline void gpu_release_vision(qwen4_vision_ctx *ctx) {
    for (int i = 0; i < ctx->n_gpu_arenas; i++) {
        if (ctx->gpu_arena_anchors[i]) {
            qwen4_xe_release_arena_containing(ctx->gpu_arena_anchors[i]);
        }
    }
}

static inline void gpu_bind_vision(qwen4_vision_ctx *ctx, const gguf_file *sh0, size_t merged_dim) {
        /* Upload Q8_0 ViT + merger matrices into unified-RAM HOST_CACHED Iris Xe arenas
         * (default 40% Xe / 60% 12-core CPU split; set QWEN4_XE_VIS_PCT=0 to disable). */
        const char *evp = getenv("QWEN4_XE_VIS_PCT");
        if (qwen4_xe_is_enabled() && (!evp || !*evp || atoi(evp) > 0)) {
            int all_uploaded = 1;
            for (int b0 = 0; b0 < ctx->n_blocks; b0 += 9) {
                int b1 = (b0 + 9 <= ctx->n_blocks) ? (b0 + 9) : ctx->n_blocks;
                const uint8_t *srcs[36];
                size_t lens[36];
                const uint8_t *outs[36];
                size_t cnt = 0;
                for (int il = b0; il < b1; il++) {
                    qwen4_vis_block_t *b = &ctx->blocks[il];
                    srcs[cnt] = (const uint8_t *) b->qkv_w;
                    lens[cnt++] = (size_t)(3 * ctx->n_embd) * (b->qkv_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->out_w;
                    lens[cnt++] = (size_t) ctx->n_embd * (b->out_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->ffn_up_w;
                    lens[cnt++] = (size_t) ctx->n_ffn * (b->ffn_up_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->ffn_down_w;
                    lens[cnt++] = (size_t) ctx->n_embd * (b->ffn_down_k_pad / 32u) * 34u;
                }
                if (qwen4_xe_setup_dense_spans(cnt, srcs, lens, outs) == 0) {
                    ctx->gpu_arena_anchors[ctx->n_gpu_arenas++] = outs[0];
                    size_t idx = 0;
                    for (int il = b0; il < b1; il++) {
                        qwen4_vis_block_t *b = &ctx->blocks[il];
                        b->qkv_w      = outs[idx++];
                        b->out_w      = outs[idx++];
                        b->ffn_up_w   = outs[idx++];
                        b->ffn_down_w = outs[idx++];
                    }
                } else {
                    all_uploaded = 0;
                }
            }
            {
                const uint8_t *msrcs[2] = {
                    (const uint8_t *) ctx->mm0_w,
                    (const uint8_t *) ctx->mm2_w
                };
                size_t mlens[2] = {
                    merged_dim * (ctx->mm0_k_pad / 32u) * 34u,
                    (size_t) ctx->proj_dim * (ctx->mm2_k_pad / 32u) * 34u
                };
                const uint8_t *mouts[2] = { NULL, NULL };
                if (qwen4_xe_setup_dense_spans(2u, msrcs, mlens, mouts) == 0) {
                    ctx->gpu_arena_anchors[ctx->n_gpu_arenas++] = mouts[0];
                    ctx->mm0_w = mouts[0];
                    ctx->mm2_w = mouts[1];
                } else {
                    all_uploaded = 0;
                }
            }
            if (all_uploaded) {
                /* `ffn_down_w` now lives inside unified HOST_CACHED Vulkan arenas; free heap copy
                 * and evict duplicate GGUF page cache (~575 MiB freed, leaving only ~11 MiB F32 norms/pos)! */
                free(ctx->owned_ffn_down_q8);
                ctx->owned_ffn_down_q8 = NULL;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                if (sh0->fd >= 0 && sh0->file_size > 0)
                    (void) posix_fadvise(sh0->fd, 0, (off_t) sh0->file_size, POSIX_FADV_DONTNEED);
#endif
            }
        }
}
