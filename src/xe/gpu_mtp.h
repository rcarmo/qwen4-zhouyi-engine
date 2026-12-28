#pragma once

#include "xe_backend.h"
#include "trace.h"
typedef struct {
    const float *a_f32;
    const uint8_t *w_q8;
    float *c;
    size_t m, n, k, col_beg;
} spec_xe_ncol_job;

static int spec_xe_ncol_cb(void *opaque) {
    spec_xe_ncol_job *j = (spec_xe_ncol_job *)opaque;
    if (j->col_beg >= j->n) return 0;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->w_q8, j->c, j->m, j->n, j->k, j->col_beg, j->n);
}
static inline int gpu_spec_q8(const float *x, const void *w, float *y, size_t M, size_t N, size_t K) {
    const char *emin = getenv("QWEN4_XE_DENSE_MIN_ROWS");
    long min_r = (emin && *emin) ? strtol(emin, NULL, 10) : 384;
    if (qwen4_xe_is_enabled() && min_r > 0 && M >= (size_t)(min_r * 4) && N >= 512u && (N & 3u) == 0 &&
        (K & 63u) == 0) {
        qwen4_trace_shape(M, N);
        if (M <= 256u) {
            size_t xe_n = ((N * 20u / 100u + 3u) / 4u) * 4u;
            if (xe_n < 64u || xe_n > N) xe_n = N;
            spec_xe_ncol_job tail = {
                .a_f32 = x, .w_q8 = (const uint8_t *)w, .c = y, .m = M, .n = N, .k = K, .col_beg = xe_n};
            if (qwen4_xe_dense_q8_0_f32_ncol_coop(x, (const uint8_t *)w, y, M, xe_n, N, K,
                                                  xe_n < N ? spec_xe_ncol_cb : NULL, &tail) == 0) {
                return 0;
            }
        } else {
            size_t xe_m = ((M * 20u / 100u + 3u) / 4u) * 4u;
            if (xe_m < 4u || xe_m > M) xe_m = M;
            spec_xe_ncol_job rtail = {.a_f32 = x + xe_m * K,
                                      .w_q8 = (const uint8_t *)w,
                                      .c = y + xe_m * N,
                                      .m = M - xe_m,
                                      .n = N,
                                      .k = K,
                                      .col_beg = 0u};
            if (qwen4_xe_dense_q8_0_f32_coop(x, (const uint8_t *)w, y, xe_m, N, K,
                                             rtail.m > 0 ? spec_xe_ncol_cb : NULL, &rtail) == 0) {
                return 0;
            }
        }
    }
    return 1;
}

static inline void gpu_bind_mtp(qwen4_mtp_ctx *mtp) {
    if (qwen4_xe_is_enabled()) {
        const uint8_t *msrcs[2];
        size_t mlens[2];
        const uint8_t *mouts[2];
        int mkinds[2];
        size_t mnd = 0;
        if (mtp->eh_proj_type == GGML_T_Q8_0 && mtp->eh_proj) {
            msrcs[mnd] = (const uint8_t *)mtp->eh_proj;
            mlens[mnd] = QWEN4_N_EMBD * (2u * QWEN4_N_EMBD / 32u) * 34u;
            mkinds[mnd++] = 0;
        }
        if (mtp->qsa.q_type == GGML_T_Q8_0 && mtp->qsa.q_weight) {
            msrcs[mnd] = (const uint8_t *)mtp->qsa.q_weight;
            mlens[mnd] = 8192u * (QWEN4_N_EMBD / 32u) * 34u;
            mkinds[mnd++] = 1;
        }
        if (mnd > 0 && qwen4_xe_setup_dense_spans(mnd, msrcs, mlens, mouts) == 0) {
            const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
            for (size_t mi = 0; mi < mnd; mi++) {
                if (mkinds[mi] == 0)
                    mtp->eh_proj = mouts[mi];
                else
                    mtp->qsa.q_weight = mouts[mi];
                if (mtp->owns_set && pg > 0) {
                    uintptr_t beg = ((uintptr_t)msrcs[mi] + pg - 1u) & ~(uintptr_t)(pg - 1u);
                    uintptr_t end = ((uintptr_t)msrcs[mi] + mlens[mi]) & ~(uintptr_t)(pg - 1u);
                    if (end > beg) (void)madvise((void *)beg, (size_t)(end - beg), MADV_DONTNEED);
                }
            }
        }
    }
}

static inline size_t gpu_chunk_size(size_t fallback) {
    if (qwen4_xe_is_enabled()) return QWEN4_XE_MOE_MAX_ROWS;
    return fallback;
}
