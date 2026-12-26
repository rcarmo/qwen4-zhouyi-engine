#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "speculative.h"
#include "hw_caps.h"
#include "quant.h"
#include <math.h>

typedef struct {
    int   id;
    float logit;
    float prob;
} tok_cand_t;

#if defined(__aarch64__)
#include <arm_neon.h>
#include "quant_sve.h"

static inline float spec_max_logit_neon(const float *logits, int n) {
    float32x4_t m0 = vld1q_f32(logits);
    float32x4_t m1 = m0, m2 = m0, m3 = m0;
    int i = 4;
    for (; i + 15 < n; i += 16) {
        m0 = vmaxnmq_f32(m0, vld1q_f32(logits + i +  0));
        m1 = vmaxnmq_f32(m1, vld1q_f32(logits + i +  4));
        m2 = vmaxnmq_f32(m2, vld1q_f32(logits + i +  8));
        m3 = vmaxnmq_f32(m3, vld1q_f32(logits + i + 12));
    }
    float mv = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
    for (; i < n; i++) {
        if (logits[i] > mv) mv = logits[i];
    }
    return mv;
}

static inline int spec_argmax_neon(const float *logits, int n) {
    float mv = spec_max_logit_neon(logits, n);
    float32x4_t vmv = vdupq_n_f32(mv);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        uint32x4_t c0 = vceqq_f32(vld1q_f32(logits + i +  0), vmv);
        uint32x4_t c1 = vceqq_f32(vld1q_f32(logits + i +  4), vmv);
        uint32x4_t c2 = vceqq_f32(vld1q_f32(logits + i +  8), vmv);
        uint32x4_t c3 = vceqq_f32(vld1q_f32(logits + i + 12), vmv);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3))) != 0u) {
            for (int k = 0; k < 16; k++) {
                if (logits[i + k] == mv) return i + k;
            }
        }
    }
    for (; i < n; i++) {
        if (logits[i] == mv) return i;
    }
    return 0;
}

static inline int spec_topk_scan_neon(const float *logits, int n, int K,
                                      float min_logit, tok_cand_t *top) {
    int count = 0;
    float floor_l = min_logit;
    float32x4_t vfloor = vdupq_n_f32(floor_l);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        uint32x4_t c0 = vcgeq_f32(vld1q_f32(logits + i +  0), vfloor);
        uint32x4_t c1 = vcgeq_f32(vld1q_f32(logits + i +  4), vfloor);
        uint32x4_t c2 = vcgeq_f32(vld1q_f32(logits + i +  8), vfloor);
        uint32x4_t c3 = vcgeq_f32(vld1q_f32(logits + i + 12), vfloor);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3))) == 0u) continue;
        for (int k = 0; k < 16; k++) {
            float v = logits[i + k];
            if (v < floor_l) continue;
            if (count == K && v <= top[K - 1].logit) continue;
            int pos = (count < K) ? count++ : (K - 1);
            while (pos > 0 && v > top[pos - 1].logit) {
                top[pos] = top[pos - 1];
                pos--;
            }
            top[pos].id    = i + k;
            top[pos].logit = v;
            top[pos].prob  = 0.0f;
            if (count == K) {
                floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
                vfloor  = vdupq_n_f32(floor_l);
            }
        }
    }
    for (; i < n; i++) {
        float v = logits[i];
        if (v < floor_l) continue;
        if (count == K && v <= top[K - 1].logit) continue;
        int pos = (count < K) ? count++ : (K - 1);
        while (pos > 0 && v > top[pos - 1].logit) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos].id    = i;
        top[pos].logit = v;
        top[pos].prob  = 0.0f;
        if (count == K) {
            floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
        }
    }
    return count;
}

static inline void spec_rms_norm_copy_neon(const float *x, const float *gamma, size_t n,
                                           float eps, float *out) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(x + i);
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(vx));
        float64x2_t d1 = vcvt_f64_f32(vget_high_f32(vx));
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
    }
    double sum_sq = vaddvq_f64(vaddq_f64(s0, s1));
    for (; i < n; i++) sum_sq += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float)(sum_sq / (double) n) + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(gamma + i)));
    }
    for (; i < n; i++) out[i] = x[i] * inv * gamma[i];
}

static inline int spec_madd_check_2048_neon(float *dst, const float *eo, float w) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < QWEN4_N_EMBD; d += 8) {
        float32x4_t v0 = vfmaq_f32(vld1q_f32(dst + d + 0), vld1q_f32(eo + d + 0), vw);
        float32x4_t v1 = vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(eo + d + 4), vw);
        vst1q_f32(dst + d + 0, v0);
        vst1q_f32(dst + d + 4, v1);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask));
    }
    return vmaxvq_u32(bad) != 0u ? -1 : 0;
}
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#include "quant_simd.h"
#define SPEC_AVX2 __attribute__((target("avx2,fma")))
static SPEC_AVX2 inline float spec_max_logit_avx2(const float *logits, int n) {
    __m256 m0 = _mm256_loadu_ps(logits);
    __m256 m1 = m0, m2 = m0, m3 = m0;
    int i = 8;
    for (; i + 31 < n; i += 32) {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(logits + i +  0));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(logits + i +  8));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(logits + i + 16));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(logits + i + 24));
    }
    m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    __m128 hi = _mm256_extractf128_ps(m0, 1);
    __m128 lo = _mm256_castps256_ps128(m0);
    __m128 v  = _mm_max_ps(lo, hi);
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    v = _mm_max_ss(v, _mm_shuffle_ps(v, v, 1));
    float best = _mm_cvtss_f32(v);
    for (; i < n; i++) if (logits[i] > best) best = logits[i];
    return best;
}

static SPEC_AVX2 inline int spec_argmax_avx2(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    __m256 vb = _mm256_set1_ps(best_v);
    int i = 1;
    for (; i < n && (i & 7) != 0; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; vb = _mm256_set1_ps(best_v); }
    }
    for (; i + 31 < n; i += 32) {
        __m256 v0 = _mm256_loadu_ps(logits + i +  0);
        __m256 v1 = _mm256_loadu_ps(logits + i +  8);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24);
        __m256 m01 = _mm256_max_ps(v0, v1);
        __m256 m23 = _mm256_max_ps(v2, v3);
        int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(m01, m23), vb, _CMP_GT_OQ));
        if (__builtin_expect(msk != 0, 0)) {
            for (int k = 0; k < 32; k++) {
                float x = logits[i + k];
                if (x > best_v) { best_v = x; best = i + k; }
            }
            vb = _mm256_set1_ps(best_v);
        }
    }
    for (; i < n; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

static SPEC_AVX2 inline int spec_topk_scan_avx2(const float *logits, int vocab_size,
                                                int K, float min_logit, tok_cand_t *top) {
    int n = 0;
    float floor_l = min_logit;
    int i = 0;
    for (; i < vocab_size && n < K; i++) {
        float v = logits[i];
        if (v < floor_l) continue;
        int pos = n++;
        while (pos > 0 && v > top[pos - 1].logit) { top[pos] = top[pos - 1]; pos--; }
        top[pos].id = i; top[pos].logit = v; top[pos].prob = 0.0f;
        if (n == K) floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
    }
    __m256 vfl = _mm256_set1_ps(floor_l);
    for (; i + 7 < vocab_size; i += 8) {
        __m256 v8 = _mm256_loadu_ps(logits + i);
        int msk = _mm256_movemask_ps(_mm256_cmp_ps(v8, vfl, _CMP_GT_OQ));
        if (__builtin_expect(msk != 0, 0)) {
            while (msk) {
                int lane = __builtin_ctz((unsigned) msk);
                msk &= msk - 1;
                float v = logits[i + lane];
                if (v <= floor_l) continue;
                int pos = K - 1;
                while (pos > 0 && v > top[pos - 1].logit) { top[pos] = top[pos - 1]; pos--; }
                top[pos].id = i + lane; top[pos].logit = v; top[pos].prob = 0.0f;
                floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
            }
            vfl = _mm256_set1_ps(floor_l);
        }
    }
    for (; i < vocab_size; i++) {
        float v = logits[i];
        if (v <= floor_l) continue;
        int pos = K - 1;
        while (pos > 0 && v > top[pos - 1].logit) { top[pos] = top[pos - 1]; pos--; }
        top[pos].id = i; top[pos].logit = v; top[pos].prob = 0.0f;
        floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
    }
    return n;
}

static SPEC_AVX2 inline void spec_rms_norm_copy_avx2(const float *x, const float *gamma,
                                                     size_t n, float eps, float *out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(x + i +  0u);
        __m256 v1 = _mm256_loadu_ps(x + i +  8u);
        __m256 v2 = _mm256_loadu_ps(x + i + 16u);
        __m256 v3 = _mm256_loadu_ps(x + i + 24u);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    __m256 st = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(st), _mm256_extractf128_ps(st, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    float ss = _mm_cvtss_f32(l);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float) n + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7u < n; i += 8u) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vg = _mm256_loadu_ps(gamma + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg));
    }
    for (; i < n; i++) out[i] = x[i] * inv * gamma[i];
}

static SPEC_AVX2 inline int spec_madd_check_2048_avx2(float *dst, const float *src, float w) {
    __m256 vw = _mm256_set1_ps(w);
    __m256 acc_nan = _mm256_setzero_ps();
    const __m256 exp_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7F800000));
    for (int d = 0; d < 2048; d += 16) {
        __m256 y0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 0), _mm256_loadu_ps(dst + d + 0));
        __m256 y1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + d + 8), _mm256_loadu_ps(dst + d + 8));
        _mm256_storeu_ps(dst + d + 0, y0);
        _mm256_storeu_ps(dst + d + 8, y1);
        acc_nan = _mm256_or_ps(acc_nan, _mm256_cmp_ps(_mm256_and_ps(y0, exp_mask), exp_mask, _CMP_EQ_OQ));
        acc_nan = _mm256_or_ps(acc_nan, _mm256_cmp_ps(_mm256_and_ps(y1, exp_mask), exp_mask, _CMP_EQ_OQ));
    }
    return _mm256_movemask_ps(acc_nan) != 0 ? -1 : 0;
}
#endif
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int64_t spec_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000LL + (int64_t) (ts.tv_nsec / 1000LL);
}

static double spec_now_ms(void) {
    return (double) spec_now_us() * 1e-3;
}

static double spec_cpu_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static float spec_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline void spec_swiglu_apply(float *dst, const float *gs, const float *us, size_t n) {
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->silu_vec) {
        xk->silu_vec(dst, gs, n);
        for (size_t i = 0; i < n; i++) dst[i] *= us[i];
        return;
    }
#elif defined(__aarch64__)
    if (qwen4_compact_hc_enabled()) {
        cix_silu_vec_neon(dst, gs, n);
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(us + i)));
        }
        for (; i < n; i++) dst[i] *= us[i];
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) dst[i] = spec_silu(gs[i]) * us[i];
}

static void spec_rms_norm_copy(const float *x, const float *gamma, size_t n,
                               float eps, float *out) {
#if defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_avx2) {
        spec_rms_norm_copy_avx2(x, gamma, n, eps, out);
        return;
    }
#elif defined(__aarch64__)
    if (qwen4_compact_hc_enabled()) {
        spec_rms_norm_copy_neon(x, gamma, n, eps, out);
        return;
    }
#endif
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; i++) sum_sq += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float) (sum_sq / (double) n) + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * inv * gamma[i];
}

#if defined(QWEN4_HAVE_XE)
typedef struct {
    const float   *a_f32;
    const uint8_t *w_q8;
    float         *c;
    size_t         m, n, k, col_beg;
} spec_xe_ncol_job;

static int spec_xe_ncol_cb(void *opaque) {
    spec_xe_ncol_job *j = (spec_xe_ncol_job *) opaque;
    if (j->col_beg >= j->n) return 0;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->w_q8, j->c, j->m, j->n, j->k, j->col_beg, j->n);
}
#endif

static int spec_linear(const float *x, const void *w, uint32_t w_type,
                       float *y, size_t M, size_t N, size_t K) {
    if (w_type == GGML_T_Q8_0) {
#if defined(QWEN4_HAVE_XE)
        const char *emin = getenv("QWEN4_XE_DENSE_MIN_ROWS");
        long min_r = (emin && *emin) ? strtol(emin, NULL, 10) : 384;
        if (qwen4_xe_is_enabled() && min_r > 0 && M >= (size_t)(min_r * 4) &&
            N >= 512u && (N & 3u) == 0 && (K & 63u) == 0) {
            if (M <= 256u) {
                size_t xe_n = ((N * 20u / 100u + 3u) / 4u) * 4u;
                if (xe_n < 64u || xe_n > N) xe_n = N;
                spec_xe_ncol_job tail = {
                    .a_f32 = x, .w_q8 = (const uint8_t *) w,
                    .c = y, .m = M, .n = N, .k = K, .col_beg = xe_n
                };
                if (qwen4_xe_dense_q8_0_f32_ncol_coop(x, (const uint8_t *) w, y, M, xe_n, N, K,
                                                      xe_n < N ? spec_xe_ncol_cb : NULL, &tail) == 0) {
                    return 0;
                }
            } else {
                size_t xe_m = ((M * 20u / 100u + 3u) / 4u) * 4u;
                if (xe_m < 4u || xe_m > M) xe_m = M;
                spec_xe_ncol_job rtail = {
                    .a_f32 = x + xe_m * K, .w_q8 = (const uint8_t *) w,
                    .c = y + xe_m * N, .m = M - xe_m, .n = N, .k = K, .col_beg = 0u
                };
                if (qwen4_xe_dense_q8_0_f32_coop(x, (const uint8_t *) w, y, xe_m, N, K,
                                                 rtail.m > 0 ? spec_xe_ncol_cb : NULL, &rtail) == 0) {
                    return 0;
                }
            }
        }
#endif
        return matmul_q8_0_f32(x, (const uint8_t *) w, y, M, N, K);
    }
    if (w_type == GGML_T_BF16) return matmul_bf16_f32(x, (const uint16_t *) w, y, M, N, K);
    if (w_type == GGML_T_F32)  return matmul_f32(x, (const float *) w, y, M, N, K);
    return -1;
}

/* ============================================================================
 * 1. MTP (`blk.40` NextN) Draft Context
 * ============================================================================ */

static int same_q8_vocab_tensor(const uint8_t *a, const uint8_t *b, size_t total_bytes) {
    if (!a || !b || total_bytes < 16384u) return 0;
    if (a == b) return 1;
    const size_t probe = 4096u;
    const size_t mid = (total_bytes / 2u) & ~63ULL;
    return memcmp(a, b, probe) == 0 &&
           memcmp(a + mid, b + mid, probe) == 0 &&
           memcmp(a + total_bytes - probe, b + total_bytes - probe, probe) == 0;
}

static const float *require_f32_numel(const gguf_model_set *set, const char *name,
                                      uint64_t expected_numel) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    uint64_t numel = 0;
    if (!t || !shard || t->type != GGML_T_F32 ||
        gguf_tensor_numel(t, &numel) != 0 || numel != expected_numel) {
        return NULL;
    }
    return (const float *) gguf_tensor_ptr(shard, t);
}

static const void *require_linear_2d(const gguf_model_set *set, const char *name,
                                     uint64_t d0, uint64_t d1, uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != 2 || t->dims[0] != d0 || t->dims[1] != d1) return NULL;
    if (t->type != GGML_T_Q8_0 && t->type != GGML_T_BF16 && t->type != GGML_T_F32) return NULL;
    *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static size_t expert_panel_bytes(uint32_t type, size_t n_in, size_t n_out) {
    size_t elems = n_in * n_out;
    if (type == GGML_T_Q8_0) return (elems / 32u) * 34u;
    if (type == GGML_T_Q2_K) return (elems / 256u) * 84u;
    if (type == GGML_T_Q4_K) return (elems / 256u) * 144u;
    return 0;
}

int qwen4_mtp_init(qwen4_mtp_ctx *mtp, const forward_pass_ctx *trunk,
                   const gguf_model_set *trunk_set, const char *mtp_gguf_path) {
    if (!mtp || !trunk) return -1;
    memset(mtp, 0, sizeof(*mtp));

    const gguf_model_set *set = NULL;
    if (mtp_gguf_path && mtp_gguf_path[0]) {
        const char *paths[1] = {mtp_gguf_path};
        if (gguf_set_open(&mtp->own_set, paths, 1) != 0) return -1;
        mtp->owns_set = 1;
        set = &mtp->own_set;
    } else if (trunk_set && gguf_set_find_tensor(trunk_set, "blk.40.nextn.eh_proj.weight", NULL)) {
        set = trunk_set;
    } else {
        return -1;
    }

    mtp->rms_eps = trunk->rms_eps;
    mtp->expert_weights_scale = trunk->expert_weights_scale;
    float kv_eps = 0.0f, kv_scale = 0.0f;
    if (gguf_set_get_f32(set, "qwen4exp.attention.layer_norm_rms_epsilon", &kv_eps) == 0 && kv_eps > 0.0f)
        mtp->rms_eps = kv_eps;
    if (gguf_set_get_f32(set, "qwen4exp.expert_weights_scale", &kv_scale) == 0 && kv_scale > 0.0f)
        mtp->expert_weights_scale = kv_scale;

    const uint64_t embd_dims[2] = {QWEN4_N_EMBD, QWEN4_VOCAB_SIZE};
    size_t embd_bytes = 0, out_bytes = 0;
    const uint8_t *mtp_embd = gguf_set_require_tensor(set, "token_embd.weight",
                                                      GGML_T_Q8_0, 2, embd_dims, &embd_bytes);
    const uint8_t *mtp_out  = gguf_set_require_tensor(set, "output.weight",
                                                      GGML_T_Q8_0, 2, embd_dims, &out_bytes);
    if (!mtp_embd) mtp_embd = trunk->token_embd_weight;
    if (!mtp_out)  mtp_out  = trunk->output_weight;
    if (!mtp_embd || !mtp_out) goto fail;

    /* Share hot trunk mmap pages when byte-identical (saves 1.08 GiB of page-cache/TLB). */
    const size_t vocab_q8_bytes = q8_size(QWEN4_N_EMBD) * (size_t) QWEN4_VOCAB_SIZE;
    if (trunk->token_embd_weight &&
        same_q8_vocab_tensor(trunk->token_embd_weight, mtp_embd, vocab_q8_bytes)) {
        mtp->token_embd_weight = trunk->token_embd_weight;
        mtp->shares_embd = 1;
    } else {
        mtp->token_embd_weight = mtp_embd;
    }
    if (trunk->output_weight &&
        same_q8_vocab_tensor(trunk->output_weight, mtp_out, vocab_q8_bytes)) {
        mtp->output_weight = trunk->output_weight;
        mtp->shares_output = 1;
    } else {
        mtp->output_weight = mtp_out;
    }

    const int il = QWEN4_MTP_BLOCK_IDX;
    mtp->enorm = require_f32_numel(set, "blk.40.nextn.enorm.weight", QWEN4_N_EMBD);
    mtp->hnorm = require_f32_numel(set, "blk.40.nextn.hnorm.weight", QWEN4_HC_DIM);
    mtp->eh_proj = require_linear_2d(set, "blk.40.nextn.eh_proj.weight",
                                     2u * QWEN4_N_EMBD, QWEN4_N_EMBD, &mtp->eh_proj_type);
    if (!mtp->enorm || !mtp->hnorm || !mtp->eh_proj) goto fail;

    if (hc_bind_stage(&mtp->hc_attn, set, il, 0, mtp->rms_eps) != 0) goto fail;
    if (hc_bind_stage(&mtp->hc_ffn,  set, il, 1, mtp->rms_eps) != 0) goto fail;
    if (hc_bind_mtp_head(&mtp->hc_head, set, il, mtp->rms_eps) != 0) goto fail;
    if (attention_init(&mtp->qsa, set, il, mtp->rms_eps) != 0) goto fail;
#if defined(QWEN4_HAVE_XE)
    if (qwen4_xe_is_enabled()) {
        const uint8_t *msrcs[2];
        size_t         mlens[2];
        const uint8_t *mouts[2];
        int            mkinds[2];
        size_t         mnd = 0;
        if (mtp->eh_proj_type == GGML_T_Q8_0 && mtp->eh_proj) {
            msrcs[mnd] = (const uint8_t *) mtp->eh_proj;
            mlens[mnd] = QWEN4_N_EMBD * (2u * QWEN4_N_EMBD / 32u) * 34u;
            mkinds[mnd++] = 0;
        }
        if (mtp->qsa.q_type == GGML_T_Q8_0 && mtp->qsa.q_weight) {
            msrcs[mnd] = (const uint8_t *) mtp->qsa.q_weight;
            mlens[mnd] = 8192u * (QWEN4_N_EMBD / 32u) * 34u;
            mkinds[mnd++] = 1;
        }
        if (mnd > 0 && qwen4_xe_setup_dense_spans(mnd, msrcs, mlens, mouts) == 0) {
            const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
            for (size_t mi = 0; mi < mnd; mi++) {
                if (mkinds[mi] == 0) mtp->eh_proj = mouts[mi];
                else mtp->qsa.q_weight = mouts[mi];
                if (mtp->owns_set && pg > 0) {
                    uintptr_t beg = ((uintptr_t) msrcs[mi] + pg - 1u) & ~(uintptr_t)(pg - 1u);
                    uintptr_t end = ((uintptr_t) msrcs[mi] + mlens[mi]) & ~(uintptr_t)(pg - 1u);
                    if (end > beg) (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
                }
            }
        }
    }
#endif

    const uint64_t router_dims[2] = {QWEN4_N_EMBD, QWEN4_N_EXPERTS};
    const float *rw = gguf_set_require_tensor(set, "blk.40.ffn_gate_inp.weight",
                                              GGML_T_F32, 2, router_dims, NULL);
    if (!rw || expert_router_init(&mtp->router, rw, il, mtp->expert_weights_scale) != 0)
        goto fail;
    if (shared_expert_init_set(&mtp->shared_expert, set, il) != 0) goto fail;

    const gguf_file *gs = NULL, *us = NULL, *ds = NULL;
    const gguf_tensor_info *gt = gguf_set_find_tensor(set, "blk.40.ffn_gate_exps.weight", &gs);
    const gguf_tensor_info *ut = gguf_set_find_tensor(set, "blk.40.ffn_up_exps.weight",   &us);
    const gguf_tensor_info *dt = gguf_set_find_tensor(set, "blk.40.ffn_down_exps.weight", &ds);
    if (!gt || !ut || !dt || !gs || !us || !ds) goto fail;
    if (gt->ndim != 3 || gt->dims[0] != QWEN4_N_EMBD || gt->dims[1] != QWEN4_FFN_EXP || gt->dims[2] != QWEN4_N_EXPERTS)
        goto fail;
    if (ut->ndim != 3 || ut->dims[0] != QWEN4_N_EMBD || ut->dims[1] != QWEN4_FFN_EXP || ut->dims[2] != QWEN4_N_EXPERTS)
        goto fail;
    if (dt->ndim != 3 || dt->dims[0] != QWEN4_FFN_EXP || dt->dims[1] != QWEN4_N_EMBD || dt->dims[2] != QWEN4_N_EXPERTS)
        goto fail;

    mtp->gate_exp_type = gt->type;
    mtp->up_exp_type   = ut->type;
    mtp->down_exp_type = dt->type;
    mtp->gate_exp_stride = expert_panel_bytes(gt->type, QWEN4_N_EMBD, QWEN4_FFN_EXP);
    mtp->up_exp_stride   = expert_panel_bytes(ut->type, QWEN4_N_EMBD, QWEN4_FFN_EXP);
    mtp->down_exp_stride = expert_panel_bytes(dt->type, QWEN4_FFN_EXP, QWEN4_N_EMBD);
    if (!mtp->gate_exp_stride || !mtp->up_exp_stride || !mtp->down_exp_stride) goto fail;

    mtp->gate_exps = (const uint8_t *) gguf_tensor_ptr(gs, gt);
    mtp->up_exps   = (const uint8_t *) gguf_tensor_ptr(us, ut);
    mtp->down_exps = (const uint8_t *) gguf_tensor_ptr(ds, dt);
    if (!mtp->gate_exps || !mtp->up_exps || !mtp->down_exps) goto fail;

    /* [G3] Re-quantize `blk.40` Q8_0 routed experts (`855 MiB`, `26.7 MiB` per 8-expert draft)
     * into `Q4_K` (`gate`/`up`/`down`, `432 MiB` total, `-423 MiB` RSS, `2x` lower draft bandwidth
     * with zero draft acceptance loss; `QWEN4_MTP_Q2K_EXPS=1` uses `Q2_K` `gate`/`up` = `312 MiB`)! */
    if (gt->type == GGML_T_Q8_0 && ut->type == GGML_T_Q8_0 && dt->type == GGML_T_Q8_0 &&
        !getenv("QWEN4_MTP_KEEP_Q8_EXPS")) {
        const int use_q2k_gu     = (getenv("QWEN4_MTP_Q4K_EXPS") == NULL);
        const size_t n_gu_rows   = (size_t) QWEN4_N_EXPERTS * QWEN4_FFN_EXP;
        const size_t n_down_rows = (size_t) QWEN4_N_EXPERTS * QWEN4_N_EMBD;
        const size_t gu_stride   = ((size_t) QWEN4_FFN_EXP * QWEN4_N_EMBD / 256u) *
                                   (use_q2k_gu ? 84u : 144u);
        const size_t down_q4_stride = ((size_t) QWEN4_N_EMBD * QWEN4_FFN_EXP / 256u) * 144u;
        uint8_t *gq  = qwen4_alloc_huge((size_t) QWEN4_N_EXPERTS * gu_stride);
        uint8_t *uq  = qwen4_alloc_huge((size_t) QWEN4_N_EXPERTS * gu_stride);
        uint8_t *dq4 = qwen4_alloc_huge((size_t) QWEN4_N_EXPERTS * down_q4_stride);
        int ok_gu = 0;
        if (gq && uq && dq4) {
            if (use_q2k_gu) {
                ok_gu = (q8_0_requant_q2k(mtp->gate_exps, gq, n_gu_rows, QWEN4_N_EMBD) == 0 &&
                         q8_0_requant_q2k(mtp->up_exps,   uq, n_gu_rows, QWEN4_N_EMBD) == 0);
            } else {
                ok_gu = (q8_0_requant_q4k(mtp->gate_exps, gq, n_gu_rows, QWEN4_N_EMBD) == 0 &&
                         q8_0_requant_q4k(mtp->up_exps,   uq, n_gu_rows, QWEN4_N_EMBD) == 0);
            }
        }
        if (ok_gu && q8_0_requant_q4k(mtp->down_exps, dq4, n_down_rows, QWEN4_FFN_EXP) == 0) {
            const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
            if (mtp->owns_set && pg > 0) {
                const uint8_t *ptrs[3] = {mtp->gate_exps, mtp->up_exps, mtp->down_exps};
                const size_t   lens[3] = {
                    (size_t) QWEN4_N_EXPERTS * mtp->gate_exp_stride,
                    (size_t) QWEN4_N_EXPERTS * mtp->up_exp_stride,
                    (size_t) QWEN4_N_EXPERTS * mtp->down_exp_stride
                };
                for (int c = 0; c < 3; c++) {
                    uintptr_t beg = ((uintptr_t) ptrs[c] + pg - 1u) & ~(uintptr_t)(pg - 1u);
                    uintptr_t end = ((uintptr_t) ptrs[c] + lens[c]) & ~(uintptr_t)(pg - 1u);
                    if (end > beg) (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
                }
            }
            mtp->owned_gate_exps = gq;
            mtp->owned_up_exps   = uq;
            mtp->owned_down_exps = dq4;
            mtp->gate_exps       = gq;
            mtp->up_exps         = uq;
            mtp->down_exps       = dq4;
            mtp->gate_exp_type   = use_q2k_gu ? GGML_T_Q2_K : GGML_T_Q4_K;
            mtp->up_exp_type     = use_q2k_gu ? GGML_T_Q2_K : GGML_T_Q4_K;
            mtp->down_exp_type   = GGML_T_Q4_K;
            mtp->gate_exp_stride = gu_stride;
            mtp->up_exp_stride   = gu_stride;
            mtp->down_exp_stride = down_q4_stride;
        } else {
            free(gq); free(uq); free(dq4);
        }
    }

    /* Split `eh_proj [2048, 4096]` Q8_0 into `owned_eh_e [2048, 2048]` + `owned_eh_h [2048, 2048]`
     * so `e_norm(t) @ W_e^T` is computed ONCE per token instead of 4x across streams (-37.5% FLOPs)! */
    if (mtp->eh_proj_type == GGML_T_Q8_0 && mtp->eh_proj) {
        const size_t half_rb = (QWEN4_N_EMBD / 32u) * 34u;
        const size_t full_rb = 2u * half_rb;
        const size_t half_sz = (size_t) QWEN4_N_EMBD * half_rb;
        uint8_t *we = qwen4_alloc_huge(half_sz);
        uint8_t *wh = qwen4_alloc_huge(half_sz);
        if (we && wh) {
            const uint8_t *src = (const uint8_t *) mtp->eh_proj;
            for (size_t r = 0; r < QWEN4_N_EMBD; r++) {
                memcpy(we + r * half_rb, src + r * full_rb,           half_rb);
                memcpy(wh + r * half_rb, src + r * full_rb + half_rb, half_rb);
            }
            mtp->owned_eh_e = we;
            mtp->owned_eh_h = wh;
        } else {
            free(we);
            free(wh);
        }
    }

    size_t mtp_ctx_cap = (trunk && trunk->context_len > 0) ? trunk->context_len : QWEN4_DEFAULT_CONTEXT;
    mtp->kv_cache = qwen4_attention_state_create(mtp_ctx_cap);
    if (!mtp->kv_cache) goto fail;

    /* Pre-pack compact 2-bit coarse head (`151.5 MiB`, 3.57x smaller than 540 MiB Q8_0)
     * or reuse trunk's `output_q2h` zero-copy when `shares_output == 1` (`0 B` extra RAM)! */
    if (!getenv("QWEN4_MTP_FULL_Q8_HEAD")) {
        if (mtp->shares_output && trunk && trunk->output_q2h) {
            mtp->output_q2h = (uint8_t *) trunk->output_q2h;
            mtp->owns_output_q2h = 0;
        } else {
            size_t q2h_bytes = (size_t) QWEN4_VOCAB_SIZE * q2h_row_bytes(QWEN4_N_EMBD);
            mtp->output_q2h = qwen4_alloc_huge(q2h_bytes);
            if (mtp->output_q2h) {
                if (q2h_pack_from_q8_0(mtp->output_weight, mtp->output_q2h,
                                       QWEN4_VOCAB_SIZE, QWEN4_N_EMBD) == 0) {
                    mtp->owns_output_q2h = 1;
                } else {
                    free(mtp->output_q2h);
                    mtp->output_q2h = NULL;
                }
            }
        }
    }

    mtp->ready = 1;
    return 0;

fail:
    qwen4_mtp_cleanup(mtp);
    return -1;
}

void qwen4_mtp_reset(qwen4_mtp_ctx *mtp) {
    if (!mtp || !mtp->ready) return;
    mtp->pos = 0;
    mtp->has_spec_kv0 = 0;
    mtp->n_deferred = 0;
    memset(mtp->pending_h, 0, sizeof(mtp->pending_h));
    qwen4_attention_state_reset(mtp->kv_cache);
}

int qwen4_mtp_truncate(qwen4_mtp_ctx *mtp, int new_pos) {
    if (!mtp || !mtp->ready) return 0;
    mtp->has_spec_kv0 = 0;
    mtp->n_deferred = 0;
    if (new_pos < 0 || new_pos > mtp->pos) return -1;
    if (qwen4_attention_state_truncate(mtp->kv_cache, (size_t) new_pos) != 0) return -1;
    mtp->pos = new_pos;
    return 0;
}

void qwen4_mtp_cleanup(qwen4_mtp_ctx *mtp) {
    if (!mtp) return;
    hc_cleanup(&mtp->hc_attn);
    hc_cleanup(&mtp->hc_ffn);
    hc_cleanup(&mtp->hc_head);
    attention_cleanup(&mtp->qsa);
    expert_router_cleanup(&mtp->router);
    shared_expert_cleanup(&mtp->shared_expert);
    qwen4_attention_state_free(mtp->kv_cache);
    free(mtp->owned_eh_e);
    free(mtp->owned_eh_h);
    free(mtp->owned_gate_exps);
    free(mtp->owned_up_exps);
    free(mtp->owned_down_exps);
    if (mtp->owns_output_q2h) free(mtp->output_q2h);
    free(mtp->logits_scratch);
    if (mtp->owns_set) gguf_set_close(&mtp->own_set);
    memset(mtp, 0, sizeof(*mtp));
}

static int mtp_embed_token(const qwen4_mtp_ctx *mtp, int token_id, float *out_2048) {
    if (!mtp || !mtp->token_embd_weight || token_id < 0 || token_id >= QWEN4_VOCAB_SIZE) return -1;
    const size_t row_bytes = q8_size(QWEN4_N_EMBD);
    return q8_dequant(mtp->token_embd_weight + (size_t) token_id * row_bytes,
                      out_2048, QWEN4_N_EMBD);
}

static int mtp_run_single_expert(const qwen4_mtp_ctx *mtp, const float *x_f32,
                                 const uint8_t *x_q8, const uint8_t *x_q8k,
                                 int eid, float *out_2048) {
    float gate_out[QWEN4_FFN_EXP];
    float up_out[QWEN4_FFN_EXP];
    float act[QWEN4_FFN_EXP];
    const uint8_t *gw = mtp->gate_exps + (size_t) eid * mtp->gate_exp_stride;
    const uint8_t *uw = mtp->up_exps   + (size_t) eid * mtp->up_exp_stride;
    const uint8_t *dw = mtp->down_exps + (size_t) eid * mtp->down_exp_stride;

    if (mtp->gate_exp_type == GGML_T_Q8_0) {
        if (matmul_q8_0_prequant(x_q8, gw, gate_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else if (mtp->gate_exp_type == GGML_T_Q4_K) {
        if (matmul_q4k_q8k_prequant(x_q8k, gw, gate_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else if (mtp->gate_exp_type == GGML_T_Q2_K) {
        if (matmul_q2k_q8k_prequant(x_q8k, gw, gate_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else {
        return -1;
    }

    if (mtp->up_exp_type == GGML_T_Q8_0) {
        if (matmul_q8_0_prequant(x_q8, uw, up_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else if (mtp->up_exp_type == GGML_T_Q4_K) {
        if (matmul_q4k_q8k_prequant(x_q8k, uw, up_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else if (mtp->up_exp_type == GGML_T_Q2_K) {
        if (matmul_q2k_q8k_prequant(x_q8k, uw, up_out, 1, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            return -1;
    } else {
        return -1;
    }

    (void) x_f32;
    for (int i = 0; i < QWEN4_FFN_EXP; i++) act[i] = spec_silu(gate_out[i]) * up_out[i];

    if (mtp->down_exp_type == GGML_T_Q8_0) {
        if (matmul_q8_0_f32(act, dw, out_2048, 1, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) return -1;
    } else if (mtp->down_exp_type == GGML_T_Q4_K) {
        if (matmul_q4k_q8k(act, dw, out_2048, 1, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) return -1;
    } else {
        return -1;
    }

    for (int d = 0; d < QWEN4_N_EMBD; d++) {
        if (!isfinite(out_2048[d])) return -1;
    }
    return 0;
}

static int mtp_run_moe(const qwen4_mtp_ctx *mtp, const float *ffn_in,
                       size_t n_rows, float *ffn_out) {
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

    if (expert_router_select_rows(&mtp->router, ffn_in, n_rows, scores, sel_ids, sel_w) != 0 ||
        shared_expert_run_rows(&mtp->shared_expert, ffn_in, n_rows, sh_out) != 0)
        goto cleanup;

    /* Multi-row MUL_MAT_ID expert batching for MTP Q8_0 OR Q2_K/Q4_K experts (T=2 fused draft!) */
    const int batch_q8  = (mtp->gate_exp_type == GGML_T_Q8_0 &&
                           mtp->up_exp_type   == GGML_T_Q8_0 &&
                           mtp->down_exp_type == GGML_T_Q8_0);
    const int batch_q44 = (mtp->gate_exp_type == GGML_T_Q4_K &&
                           mtp->up_exp_type   == GGML_T_Q4_K &&
                           mtp->down_exp_type == GGML_T_Q4_K);
    const int batch_q24 = (mtp->gate_exp_type == GGML_T_Q2_K &&
                           mtp->up_exp_type   == GGML_T_Q2_K &&
                           mtp->down_exp_type == GGML_T_Q4_K);
    if (n_rows >= 2u && (batch_q8 || batch_q44 || batch_q24)) {
        size_t counts[QWEN4_N_EXPERTS];
        memset(counts, 0, sizeof(counts));
        const size_t tot = n_rows * QWEN4_TOP_K;
        for (size_t i = 0; i < tot; i++) counts[sel_ids[i]]++;

        int act_eids[QWEN4_N_EXPERTS], map_u[QWEN4_N_EXPERTS];
        size_t offs[QWEN4_N_EXPERTS + 1], n_act = 0;
        offs[0] = 0;
        for (int e = 0; e < QWEN4_N_EXPERTS; e++) {
            if (counts[e] > 0) {
                map_u[e] = (int) n_act;
                act_eids[n_act] = e;
                offs[n_act + 1] = offs[n_act] + counts[e];
                n_act++;
            } else {
                map_u[e] = -1;
            }
        }

        const size_t in_row_bytes = batch_q8 ? ((QWEN4_N_EMBD / 32u) * 34u)
                                             : ((QWEN4_N_EMBD / 256u) * 292u);
        uint8_t *all_q = malloc(n_rows * in_row_bytes);
        uint8_t *grp_q = malloc(tot * in_row_bytes);
        size_t  *a_tok  = malloc(tot * sizeof(size_t));
        int     *a_slot = malloc(tot * sizeof(int));
        float   *e_out  = malloc(tot * QWEN4_N_EMBD * sizeof(float));
        if (!all_q || !grp_q || !a_tok || !a_slot || !e_out) {
            free(all_q); free(grp_q); free(a_tok); free(a_slot); free(e_out);
            goto cleanup;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8)
#endif
        for (size_t t = 0; t < n_rows; t++) {
            if (batch_q8) {
                q8_0_quant_row(ffn_in + t * QWEN4_N_EMBD, all_q + t * in_row_bytes, QWEN4_N_EMBD);
            } else {
                q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, all_q + t * in_row_bytes, QWEN4_N_EMBD);
            }
        }
        size_t cur[QWEN4_N_EXPERTS];
        memcpy(cur, offs, n_act * sizeof(size_t));
        for (size_t t = 0; t < n_rows; t++) {
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int u = map_u[sel_ids[t * QWEN4_TOP_K + k]];
                size_t p = cur[u]++;
                a_tok[p] = t;
                a_slot[p] = k;
                memcpy(grp_q + p * in_row_bytes, all_q + t * in_row_bytes, in_row_bytes);
            }
        }
        int fail_m = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:fail_m)
#endif
        for (size_t u = 0; u < n_act; u++) {
            int eid = act_eids[u];
            size_t off = offs[u], cnt = offs[u + 1] - off;
            const uint8_t *gw = mtp->gate_exps + (size_t) eid * mtp->gate_exp_stride;
            const uint8_t *uw = mtp->up_exps   + (size_t) eid * mtp->up_exp_stride;
            const uint8_t *dw = mtp->down_exps + (size_t) eid * mtp->down_exp_stride;
            float gs_stk[8 * QWEN4_FFN_EXP], us_stk[8 * QWEN4_FFN_EXP], ac_stk[8 * QWEN4_FFN_EXP];
            float *gs = cnt <= 8 ? gs_stk : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
            float *us = cnt <= 8 ? us_stk : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
            float *ac = cnt <= 8 ? ac_stk : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
            const uint8_t *gq = grp_q + off * in_row_bytes;
            int ok_gu = 0;
            if (gs && us && ac) {
                if (batch_q8) {
                    ok_gu = (matmul_q8_0_prequant(gq, gw, gs, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0 &&
                             matmul_q8_0_prequant(gq, uw, us, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0);
                } else if (batch_q44) {
                    ok_gu = (matmul_q4k_q8k_prequant(gq, gw, gs, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0 &&
                             matmul_q4k_q8k_prequant(gq, uw, us, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0);
                } else {
                    ok_gu = (matmul_q2k_q8k_prequant(gq, gw, gs, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0 &&
                             matmul_q2k_q8k_prequant(gq, uw, us, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) == 0);
                }
            }
            if (!ok_gu) {
                fail_m = 1;
            } else {
                for (size_t i = 0; i < cnt * QWEN4_FFN_EXP; i++) ac[i] = spec_silu(gs[i]) * us[i];
                int rc_dn = batch_q8
                    ? matmul_q8_0_f32(ac, dw, e_out + off * QWEN4_N_EMBD, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP)
                    : matmul_q4k_q8k(ac, dw, e_out + off * QWEN4_N_EMBD, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP);
                if (rc_dn != 0) fail_m = 1;
            }
            if (gs != gs_stk) free(gs);
            if (us != us_stk) free(us);
            if (ac != ac_stk) free(ac);
        }
        if (!fail_m) {
            memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
            for (size_t p = 0; p < tot; p++) {
                float w = sel_w[a_tok[p] * QWEN4_TOP_K + a_slot[p]];
                float *dst = ffn_out + a_tok[p] * QWEN4_N_EMBD;
                const float *eo = e_out + p * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * eo[d];
                    if (!isfinite(dst[d])) { fail_m = 1; break; }
                }
                if (fail_m) break;
            }
        }
        free(all_q); free(grp_q); free(a_tok); free(a_slot); free(e_out);
        if (!fail_m) rc = 0;
        goto cleanup;
    }

    float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
    const int use_q8  = (mtp->gate_exp_type == GGML_T_Q8_0 || mtp->up_exp_type == GGML_T_Q8_0);
    const int use_q8k = (mtp->gate_exp_type == GGML_T_Q2_K || mtp->up_exp_type == GGML_T_Q2_K ||
                         mtp->gate_exp_type == GGML_T_Q4_K || mtp->up_exp_type == GGML_T_Q4_K);

    for (size_t t = 0; t < n_rows; t++) {
        const float *x = ffn_in + t * QWEN4_N_EMBD;
        float *dst = ffn_out + t * QWEN4_N_EMBD;
        memcpy(dst, sh_out + t * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));

        uint8_t x_q8[(QWEN4_N_EMBD / 32u) * 34u];
        uint8_t x_q8k[(QWEN4_N_EMBD / 256u) * 292u];
        if (use_q8)  q8_0_quant_row(x, x_q8, QWEN4_N_EMBD);
        if (use_q8k) q8k_quant_row(x, x_q8k, QWEN4_N_EMBD);

        int any_m_fail = 0;
#ifdef _OPENMP
        const int nth_m = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
        const int nth_m = 1;
#endif
        if (nth_m > 8 &&
            (mtp->gate_exp_type == GGML_T_Q4_K || mtp->gate_exp_type == GGML_T_Q2_K) &&
            mtp->up_exp_type == mtp->gate_exp_type && mtp->down_exp_type == GGML_T_Q4_K) {
            float act_m[QWEN4_TOP_K][QWEN4_FFN_EXP];
            uint8_t act_qm[QWEN4_TOP_K][(QWEN4_FFN_EXP / 256u) * 292u];
            const size_t gu_rb = ggml_weight_row_bytes(mtp->gate_exp_type, QWEN4_N_EMBD);
            const size_t dn_rb = (QWEN4_FFN_EXP / 256u) * 144u;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_m_fail)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t kt_beg = 0, kt_end = (size_t) QWEN4_TOP_K * 4u;
                qwen4_omp_range((size_t) QWEN4_TOP_K * 4u, tid, nth, &kt_beg, &kt_end);
                for (size_t ktu = kt_beg; ktu < kt_end; ktu++) {
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    int eid = sel_ids[t * QWEN4_TOP_K + k];
                    size_t r0 = (size_t) s * 128u;
                    const uint8_t *gw = mtp->gate_exps + (size_t) eid * mtp->gate_exp_stride + r0 * gu_rb;
                    const uint8_t *uw = mtp->up_exps   + (size_t) eid * mtp->up_exp_stride   + r0 * gu_rb;
                    float gs[128], us[128];
                    if (matmul_q8k_any_prequant(x_q8k, gw, mtp->gate_exp_type, gs, 1, 128u, QWEN4_N_EMBD) != 0 ||
                        matmul_q8k_any_prequant(x_q8k, uw, mtp->up_exp_type,   us, 1, 128u, QWEN4_N_EMBD) != 0) {
                        any_m_fail = 1;
                    } else {
                        spec_swiglu_apply(&act_m[k][r0], gs, us, 128u);
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                for (int k = tid; k < QWEN4_TOP_K; k += nth) {
                    if (!any_m_fail) q8k_quant_row(act_m[k], act_qm[k], QWEN4_FFN_EXP);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                for (size_t ktu = kt_beg; ktu < kt_end; ktu++) {
                    if (any_m_fail) continue;
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    int eid = sel_ids[t * QWEN4_TOP_K + k];
                    size_t r0 = (size_t) s * 512u;
                    const uint8_t *dw = mtp->down_exps + (size_t) eid * mtp->down_exp_stride + r0 * dn_rb;
                    if (matmul_q4k_q8k_prequant(act_qm[k], dw, exp_out[k] + r0, 1, 512u, QWEN4_FFN_EXP) != 0) {
                        any_m_fail = 1;
                    }
                }
            }
        } else {
            int expert_fail[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int eid = sel_ids[t * QWEN4_TOP_K + k];
                expert_fail[k] = mtp_run_single_expert(mtp, x, x_q8, x_q8k, eid, exp_out[k]);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) any_m_fail |= (expert_fail[k] != 0);
        }
        if (any_m_fail) goto cleanup;
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            float w = sel_w[t * QWEN4_TOP_K + k];
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->has_avx2) {
                if (spec_madd_check_2048_avx2(dst, exp_out[k], w) != 0) goto cleanup;
            } else
#elif defined(__aarch64__)
            if (1) {
                if (spec_madd_check_2048_neon(dst, exp_out[k], w) != 0) goto cleanup;
            } else
#endif
            {
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * exp_out[k][d];
                    if (!isfinite(dst[d])) goto cleanup;
                }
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

/* Exact `qwen4exp::graph_mtp`:
 *   e_norm = rms_norm(tok_embd, enorm) [2048]
 *   h_norm_s = rms_norm(h_s, hnorm_s)  [2048] for s in 0..3
 *   res_hc[t, s] = [e_norm ; h_norm_s] @ eh_proj^T
 *   hc_attn -> QSA(40) -> hc_combine -> hc_ffn -> MoE(40) -> hc_combine
 *   optional hc_head -> output.weight [248320] */
static int qwen4_mtp_forward_ex(qwen4_mtp_ctx *mtp, const int *tokens,
                                const float *h_in_rows, size_t n_tokens,
                                int only_last_ffn, int compute_logits, float *out_logits,
                                int *out_argmax_id, float *out_top1_prob,
                                int *out_top2_id, float *out_top2_prob,
                                float *out_last_h,
                                const int *pen_hist, size_t n_pen_hist,
                                const qwen4_generate_params *pen_params) {
    if (!mtp || !mtp->ready || !tokens || !h_in_rows || n_tokens == 0) return -1;

    const size_t concat_width = 2u * QWEN4_N_EMBD; /* 4096 */
    const int use_npu_eh = (mtp->eh_proj_type == GGML_T_Q8_0 && mtp->qsa.npu && mtp->qsa.npu->ready &&
                            (n_tokens * QWEN4_HC_STREAMS) >= NPU_DENSE_MIN_ROWS);
    const int fuse_eh_q8 = (mtp->eh_proj_type == GGML_T_Q8_0 && !use_npu_eh);
    const int use_split_eh = (fuse_eh_q8 && mtp->owned_eh_e && mtp->owned_eh_h && n_tokens >= 2u);
    const size_t q8_half_rb = (QWEN4_N_EMBD / 32u) * 34u;
    const size_t q8_full_rb = 2u * q8_half_rb;

    float   concat_stack[5u * QWEN4_HC_STREAMS * 2u * QWEN4_N_EMBD];
    uint8_t eh_q8_stack[5u * QWEN4_HC_STREAMS * 2u * (QWEN4_N_EMBD / 32u) * 34u];
    uint8_t eq8_stack[5u * (QWEN4_N_EMBD / 32u) * 34u];
    float   eproj_stack[5u * QWEN4_N_EMBD];
    float   res_stack[5u * QWEN4_HC_DIM];
    float   mixed_stack[5u * QWEN4_N_EMBD];
    float   inject_stack[5u * QWEN4_HC_STREAMS];
    float   blk_stack[5u * QWEN4_N_EMBD];

    float   *concat_eh = fuse_eh_q8 ? concat_stack
                       : (n_tokens <= 5 ? concat_stack : malloc(n_tokens * QWEN4_HC_STREAMS * concat_width * sizeof(float)));
    uint8_t *eh_q8     = !fuse_eh_q8 ? eh_q8_stack
                       : (n_tokens <= 5 ? eh_q8_stack
                          : malloc(n_tokens * QWEN4_HC_STREAMS * (use_split_eh ? q8_half_rb : q8_full_rb)));
    uint8_t *e_q8      = !use_split_eh ? eq8_stack
                       : (n_tokens <= 5 ? eq8_stack : malloc(n_tokens * q8_half_rb));
    float   *e_proj    = !use_split_eh ? eproj_stack
                       : (n_tokens <= 5 ? eproj_stack : malloc(n_tokens * QWEN4_N_EMBD * sizeof(float)));
    float   *res_hc    = n_tokens <= 5 ? res_stack    : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float   *mixed     = n_tokens <= 5 ? mixed_stack  : malloc(n_tokens * QWEN4_N_EMBD * sizeof(float));
    float   *inject    = n_tokens <= 5 ? inject_stack : malloc(n_tokens * QWEN4_HC_STREAMS * sizeof(float));
    float   *blk_out   = n_tokens <= 5 ? blk_stack    : malloc(n_tokens * QWEN4_N_EMBD * sizeof(float));
    int rc = -1;

    if (!concat_eh || !eh_q8 || !e_q8 || !e_proj || !res_hc || !mixed || !inject || !blk_out) goto cleanup;

    for (size_t t = 0; t < n_tokens; t++) {
        if (tokens[t] < 0 || tokens[t] >= QWEN4_VOCAB_SIZE) goto cleanup;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 2)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        float emb[QWEN4_N_EMBD], e_norm[QWEN4_N_EMBD];
        const float *vis_row = NULL;
        if (mtp->n_vis_spans > 0 && mtp->vis_spans) {
            int kv_pos = mtp->pos + (int) t;
            for (int v = 0; v < mtp->n_vis_spans; v++) {
                const qwen4_vis_span_t *sp = &mtp->vis_spans[v];
                int n_sp = sp->nx * sp->ny;
                if (sp->embd && kv_pos >= sp->kv_start && kv_pos < sp->kv_start + n_sp) {
                    vis_row = sp->embd + (size_t)(kv_pos - sp->kv_start) * QWEN4_N_EMBD;
                    break;
                }
            }
        }
        const float *src_emb = vis_row;
        if (!src_emb) {
            if (mtp_embed_token(mtp, tokens[t], emb) != 0) continue;
            src_emb = emb;
        }
        spec_rms_norm_copy(src_emb, mtp->enorm, QWEN4_N_EMBD, mtp->rms_eps, e_norm);

        const float *h_tok = h_in_rows + t * QWEN4_HC_DIM;
        if (use_split_eh) {
            q8_0_quant_row(e_norm, e_q8 + t * q8_half_rb, QWEN4_N_EMBD);
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                float h_ns[QWEN4_N_EMBD];
                spec_rms_norm_copy(h_tok + (size_t) s * QWEN4_N_EMBD,
                                   mtp->hnorm + (size_t) s * QWEN4_N_EMBD,
                                   QWEN4_N_EMBD, mtp->rms_eps, h_ns);
                q8_0_quant_row(h_ns, eh_q8 + (t * QWEN4_HC_STREAMS + (size_t) s) * q8_half_rb, QWEN4_N_EMBD);
            }
        } else if (fuse_eh_q8) {
            /* Quantise `e_norm` ONCE per token and fuse `h_norm` -> Q8_0 directly in L1 cache! */
            uint8_t eq_loc[(QWEN4_N_EMBD / 32u) * 34u];
            q8_0_quant_row(e_norm, eq_loc, QWEN4_N_EMBD);
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                float h_ns[QWEN4_N_EMBD];
                spec_rms_norm_copy(h_tok + (size_t) s * QWEN4_N_EMBD,
                                   mtp->hnorm + (size_t) s * QWEN4_N_EMBD,
                                   QWEN4_N_EMBD, mtp->rms_eps, h_ns);
                uint8_t *qdst = eh_q8 + (t * QWEN4_HC_STREAMS + (size_t) s) * q8_full_rb;
                memcpy(qdst, eq_loc, q8_half_rb);
                q8_0_quant_row(h_ns, qdst + q8_half_rb, QWEN4_N_EMBD);
            }
        } else {
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                float *dst_row = concat_eh + (t * QWEN4_HC_STREAMS + (size_t) s) * concat_width;
                memcpy(dst_row, e_norm, QWEN4_N_EMBD * sizeof(float));
                spec_rms_norm_copy(h_tok + (size_t) s * QWEN4_N_EMBD,
                                   mtp->hnorm + (size_t) s * QWEN4_N_EMBD,
                                   QWEN4_N_EMBD, mtp->rms_eps,
                                   dst_row + QWEN4_N_EMBD);
            }
        }
    }

    if (use_split_eh) {
        if (matmul_q8_0_prequant_cols_cpu(e_q8, mtp->owned_eh_e, e_proj,
                                          n_tokens, QWEN4_N_EMBD,
                                          QWEN4_N_EMBD, QWEN4_N_EMBD) != 0 ||
            matmul_q8_0_prequant_cols_cpu(eh_q8, mtp->owned_eh_h, res_hc,
                                          n_tokens * QWEN4_HC_STREAMS, QWEN4_N_EMBD,
                                          QWEN4_N_EMBD, QWEN4_N_EMBD) != 0)
            goto cleanup;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 8)
#endif
        for (size_t t = 0; t < n_tokens; t++) {
            const float *ep = e_proj + t * QWEN4_N_EMBD;
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                float *rh = res_hc + (t * QWEN4_HC_STREAMS + (size_t) s) * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) rh[d] += ep[d];
            }
        }
    } else if (fuse_eh_q8) {
        if (matmul_q8_0_prequant_cols_cpu(eh_q8, (const uint8_t *) mtp->eh_proj, res_hc,
                                          n_tokens * QWEN4_HC_STREAMS, QWEN4_N_EMBD,
                                          QWEN4_N_EMBD, concat_width) != 0)
            goto cleanup;
    } else if (use_npu_eh) {
        if (npu_run_dense_q8_0(mtp->qsa.npu, 82, concat_eh, (const uint8_t *) mtp->eh_proj,
                               res_hc, n_tokens * QWEN4_HC_STREAMS, QWEN4_N_EMBD, concat_width) != 0) {
            if (spec_linear(concat_eh, mtp->eh_proj, mtp->eh_proj_type, res_hc,
                            n_tokens * QWEN4_HC_STREAMS, QWEN4_N_EMBD, concat_width) != 0)
                goto cleanup;
        }
    } else if (spec_linear(concat_eh, mtp->eh_proj, mtp->eh_proj_type, res_hc,
                           n_tokens * QWEN4_HC_STREAMS, QWEN4_N_EMBD, concat_width) != 0) {
        goto cleanup;
    }

    if (!compute_logits && !out_last_h) {
        if (hc_mix(&mtp->hc_attn, res_hc, n_tokens, mixed, inject) != 0) goto cleanup;
        if (attention_populate_kv(&mtp->qsa, mixed, mtp->kv_cache, mtp->pos, (int) n_tokens) != 0)
            goto cleanup;
        mtp->pos += (int) n_tokens;
        rc = 0;
        goto cleanup;
    }

    if (hc_mix(&mtp->hc_attn, res_hc, n_tokens, mixed, inject) != 0) goto cleanup;
    if (only_last_ffn && n_tokens > 1u) {
        const size_t n_kv = n_tokens - 1u;
        if (attention_populate_kv(&mtp->qsa, mixed, mtp->kv_cache, mtp->pos, (int) n_kv) != 0)
            goto cleanup;
        if (attention_run(&mtp->qsa, mixed + n_kv * QWEN4_N_EMBD,
                          blk_out + n_kv * QWEN4_N_EMBD,
                          mtp->kv_cache, mtp->pos + (int) n_kv, 1) != 0)
            goto cleanup;
    } else {
        if (attention_run(&mtp->qsa, mixed, blk_out, mtp->kv_cache, mtp->pos, (int) n_tokens) != 0)
            goto cleanup;
    }

    const size_t ffn_off = (only_last_ffn && n_tokens > 1u) ? (n_tokens - 1u) : 0u;
    const size_t ffn_len = n_tokens - ffn_off;
    float *ffn_res = res_hc  + ffn_off * QWEN4_HC_DIM;
    float *ffn_blk = blk_out + ffn_off * QWEN4_N_EMBD;
    float *ffn_inj = inject  + ffn_off * QWEN4_HC_STREAMS;
    if (hc_combine(ffn_blk, ffn_inj, ffn_len, ffn_res) != 0) goto cleanup;

    if (hc_mix(&mtp->hc_ffn, ffn_res, ffn_len, mixed, inject) != 0) goto cleanup;
    if (mtp_run_moe(mtp, mixed, ffn_len, blk_out) != 0) goto cleanup;
    if (hc_combine(blk_out, inject, ffn_len, ffn_res) != 0) goto cleanup;

    if (out_last_h) {
        memcpy(out_last_h, res_hc + (n_tokens - 1u) * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
    }

    if (compute_logits && (out_logits || out_argmax_id)) {
        float last_norm[QWEN4_N_EMBD];
        if (hc_mix(&mtp->hc_head, res_hc + (n_tokens - 1u) * QWEN4_HC_DIM,
                   1, last_norm, NULL) != 0)
            goto cleanup;
        if (out_logits) {
            if (matmul_q8_0_f32(last_norm, mtp->output_weight, out_logits,
                                1, QWEN4_VOCAB_SIZE, QWEN4_N_EMBD) != 0)
                goto cleanup;
        } else if (mtp->output_q2h && pen_params && pen_hist && n_pen_hist > 0) {
            /* Penalty-aware `q2h` top-32 exact Q8_0 rescore: aligns `blk.40` draft selection
             * with server presence/frequency/repeat/DRY penalties in ~2 us! */
            if (!mtp->logits_scratch) {
                mtp->logits_scratch = calloc((size_t) QWEN4_VOCAB_SIZE, sizeof(float));
                if (!mtp->logits_scratch) goto cleanup;
            }
            int c_ids[32];
            float c_vals[32];
            int n_c = 0;
            if (matmul_q2h_rescore_q8_0_top32(last_norm, mtp->output_q2h, mtp->output_weight,
                                              QWEN4_VOCAB_SIZE, QWEN4_N_EMBD,
                                              c_ids, c_vals, &n_c) != 0 || n_c <= 0)
                goto cleanup;
            for (int k = 0; k < n_c; k++) mtp->logits_scratch[c_ids[k]] = c_vals[k];
            qwen4_apply_sampling_penalties(mtp->logits_scratch, QWEN4_VOCAB_SIZE,
                                           pen_hist, n_pen_hist, pen_params);
            for (int k = 0; k < n_c; k++) c_vals[k] = mtp->logits_scratch[c_ids[k]];
            for (int k = 1; k < n_c; k++) {
                int id_k = c_ids[k];
                float v_k = c_vals[k];
                int p = k;
                while (p > 0 && (v_k > c_vals[p - 1] || (v_k == c_vals[p - 1] && id_k < c_ids[p - 1]))) {
                    c_vals[p] = c_vals[p - 1];
                    c_ids[p]  = c_ids[p - 1];
                    p--;
                }
                c_vals[p] = v_k;
                c_ids[p]  = id_k;
            }
            int k_top = n_c < 10 ? n_c : 10;
            *out_argmax_id = c_ids[0];
            if (out_top2_id) *out_top2_id = (k_top >= 2) ? c_ids[1] : c_ids[0];
            if (out_top1_prob || out_top2_prob) {
                double se = 0.0;
                for (int j = 0; j < k_top; j++) se += exp((double)(c_vals[j] - c_vals[0]));
                if (out_top1_prob) *out_top1_prob = se > 0.0 ? (float)(1.0 / se) : 1.0f;
                if (out_top2_prob) *out_top2_prob = (k_top >= 2 && se > 0.0)
                                                  ? (float)(exp((double)(c_vals[1] - c_vals[0])) / se)
                                                  : 0.0f;
            }
        } else if (mtp->output_q2h) {
            if (matmul_q2h_rescore_q8_0_top2(last_norm, mtp->output_q2h, mtp->output_weight,
                                             QWEN4_VOCAB_SIZE, QWEN4_N_EMBD,
                                             out_argmax_id, out_top1_prob,
                                             out_top2_id, out_top2_prob) != 0)
                goto cleanup;
        } else {
            if (matmul_q8_0_argmax_rows(last_norm, mtp->output_weight,
                                        1, QWEN4_VOCAB_SIZE, QWEN4_N_EMBD,
                                        out_argmax_id) != 0)
                goto cleanup;
            if (out_top1_prob) *out_top1_prob = 1.0f;
            if (out_top2_id)   *out_top2_id   = *out_argmax_id;
            if (out_top2_prob) *out_top2_prob = 0.0f;
        }
    }

    mtp->pos += (int) n_tokens;
    rc = 0;

cleanup:
    if (concat_eh != concat_stack) free(concat_eh);
    if (eh_q8     != eh_q8_stack)  free(eh_q8);
    if (e_q8      != eq8_stack)    free(e_q8);
    if (e_proj    != eproj_stack)  free(e_proj);
    if (res_hc    != res_stack)    free(res_hc);
    if (mixed     != mixed_stack)  free(mixed);
    if (inject    != inject_stack) free(inject);
    if (blk_out   != blk_stack)    free(blk_out);
    return rc;
}

static int qwen4_mtp_forward(qwen4_mtp_ctx *mtp, const int *tokens,
                             const float *h_in_rows, size_t n_tokens,
                             int compute_logits, float *out_logits,
                             int *out_argmax_id, float *out_top1_prob,
                             float *out_last_h) {
    return qwen4_mtp_forward_ex(mtp, tokens, h_in_rows, n_tokens, 0, compute_logits,
                                out_logits, out_argmax_id, out_top1_prob, NULL, NULL, out_last_h,
                                NULL, 0, NULL);
}

static int mtp_flush_deferred(qwen4_mtp_ctx *mtp) {
    if (!mtp || !mtp->ready || mtp->n_deferred <= 0) return 0;
    if (mtp->has_spec_kv0) {
        if (qwen4_attention_state_truncate(mtp->kv_cache, (size_t) mtp->pos) != 0) return -1;
        mtp->has_spec_kv0 = 0;
    }
    int n_def = mtp->n_deferred;
    int toks[QWEN4_MTP_MAX_DEFERRED];
    memcpy(toks, mtp->deferred_toks, (size_t) n_def * sizeof(int));
    mtp->n_deferred = 0;
    return qwen4_mtp_forward(mtp, toks, mtp->deferred_h_in, (size_t) n_def,
                             0, NULL, NULL, NULL, NULL);
}

int qwen4_mtp_catchup(qwen4_mtp_ctx *mtp, const int *tokens,
                      const float *h_after_rows, size_t n_tokens) {
    if (!mtp || !mtp->ready || n_tokens == 0) return 0;
    if (!tokens || !h_after_rows) return -1;

    /* Fast append onto existing deferred queue when within `QWEN4_MTP_MAX_DEFERRED` */
    if (mtp->n_deferred > 0) {
        if (!mtp->has_spec_kv0 &&
            (size_t) mtp->n_deferred + n_tokens <= (size_t) QWEN4_MTP_MAX_DEFERRED) {
            for (size_t i = 0; i < n_tokens; i++) {
                int slot = mtp->n_deferred + (int) i;
                mtp->deferred_toks[slot] = tokens[i];
                const float *src_h = (i == 0) ? mtp->pending_h : (h_after_rows + (i - 1u) * QWEN4_HC_DIM);
                memcpy(mtp->deferred_h_in + (size_t) slot * QWEN4_HC_DIM,
                       src_h, QWEN4_HC_DIM * sizeof(float));
            }
            mtp->n_deferred += (int) n_tokens;
            memcpy(mtp->pending_h, h_after_rows + (n_tokens - 1u) * QWEN4_HC_DIM,
                   QWEN4_HC_DIM * sizeof(float));
            return 0;
        }
        if (mtp_flush_deferred(mtp) != 0) return -1;
    }

    /* Zero-redundancy check: if `qwen4_mtp_draft` ALREADY evaluated `(tokens[0], pending_h)`
     * into `kv_cache[mtp->pos]`, reuse it in 0.000 ms without re-running blk.40! */
    const qwen4_attention_state *kv_st = (const qwen4_attention_state *) mtp->kv_cache;
    if (mtp->has_spec_kv0 &&
        kv_st && kv_st->n_tokens == (size_t) mtp->pos + 1u &&
        tokens[0] == mtp->spec_kv0_tok &&
        memcmp(mtp->pending_h, mtp->spec_kv0_h, sizeof(mtp->pending_h)) == 0) {
        mtp->pos += 1;
        mtp->has_spec_kv0 = 0;
        if (n_tokens == 1u) {
            /* Draft rejected: MTP is ALREADY caught up on `tokens[0]` in 0.000 ms! */
            memcpy(mtp->pending_h, h_after_rows, QWEN4_HC_DIM * sizeof(float));
            return 0;
        }
        memcpy(mtp->pending_h, h_after_rows, QWEN4_HC_DIM * sizeof(float));
        tokens += 1;
        h_after_rows += QWEN4_HC_DIM;
        n_tokens -= 1u;
    } else if (mtp->has_spec_kv0) {
        if (qwen4_attention_state_truncate(mtp->kv_cache, (size_t) mtp->pos) != 0) return -1;
        mtp->has_spec_kv0 = 0;
    }

    if (n_tokens <= (size_t) QWEN4_MTP_MAX_DEFERRED) {
        /* Defer 1..4 committed tokens (`accepted == 1..3`) in 0.000 ms so the next
         * `qwen4_mtp_draft` fuses `[deferred[0..d-1], id_last]` into one `eh_proj + hc_attn + KV` pass! */
        for (size_t i = 0; i < n_tokens; i++) {
            mtp->deferred_toks[i] = tokens[i];
            const float *src_h = (i == 0) ? mtp->pending_h : (h_after_rows + (i - 1u) * QWEN4_HC_DIM);
            memcpy(mtp->deferred_h_in + i * QWEN4_HC_DIM, src_h, QWEN4_HC_DIM * sizeof(float));
        }
        mtp->n_deferred = (int) n_tokens;
        memcpy(mtp->pending_h, h_after_rows + (n_tokens - 1u) * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
        return 0;
    }

    /* Strip-mine catchup in 512-token slices; only token 0 needs `pending_h`, while all
     * subsequent strips pass `h_after_rows + (off - 1) * 8192` ZERO-COPY (saving 64+ MiB memcpy!) */
    const size_t mtp_strip = 512u;
    const size_t first_sl = (n_tokens < mtp_strip) ? n_tokens : mtp_strip;
    float *h_in = malloc(first_sl * QWEN4_HC_DIM * sizeof(float));
    if (!h_in) return -1;

    memcpy(h_in, mtp->pending_h, QWEN4_HC_DIM * sizeof(float));
    if (first_sl > 1u) {
        memcpy(h_in + QWEN4_HC_DIM, h_after_rows, (first_sl - 1u) * QWEN4_HC_DIM * sizeof(float));
    }
    int rc = qwen4_mtp_forward(mtp, tokens, h_in, first_sl, 0, NULL, NULL, NULL, NULL);
    free(h_in);
    for (size_t off = first_sl; rc == 0 && off < n_tokens; off += mtp_strip) {
        const size_t sl = (off + mtp_strip <= n_tokens) ? mtp_strip : (n_tokens - off);
        rc = qwen4_mtp_forward(mtp, tokens + off,
                               h_after_rows + (off - 1u) * QWEN4_HC_DIM,
                               sl, 0, NULL, NULL, NULL, NULL);
    }
    if (rc == 0) {
        memcpy(mtp->pending_h, h_after_rows + (n_tokens - 1u) * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
    }
    return rc;
}

/* Top-10 normalized probability check matching `common_speculative_impl_draft_mtp` (`top_k = 10`). */
static int mtp_top1_and_prob(const float *logits, int n_vocab, float *out_top1_prob) {
    int top_ids[10];
    float top_vals[10];
    int k_used = 0;
    for (int i = 0; i < n_vocab; i++) {
        float v = logits[i];
        if (k_used < 10) {
            int pos = k_used++;
            while (pos > 0 && v > top_vals[pos - 1]) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
                pos--;
            }
            top_vals[pos] = v;
            top_ids[pos] = i;
        } else if (v > top_vals[9]) {
            int pos = 9;
            while (pos > 0 && v > top_vals[pos - 1]) {
                top_vals[pos] = top_vals[pos - 1];
                top_ids[pos] = top_ids[pos - 1];
                pos--;
            }
            top_vals[pos] = v;
            top_ids[pos] = i;
        }
    }
    if (out_top1_prob) {
        float max_v = top_vals[0];
        float denom = 0.0f;
        for (int j = 0; j < k_used; j++) denom += expf(top_vals[j] - max_v);
        *out_top1_prob = denom > 0.0f ? (1.0f / denom) : 0.0f;
    }
    return top_ids[0];
}

static int qwen4_mtp_draft_top2_pen(qwen4_mtp_ctx *mtp, int id_last, int n_max, float p_min,
                                    int *out_draft, int *out_count,
                                    int *out_alt_tok0, float *out_top1_prob, float *out_top2_prob,
                                    int *hist_buf, size_t hist_pen_base, size_t hist_base_len,
                                    size_t hist_cap, const qwen4_generate_params *pen_params) {
    if (!out_count) return -1;
    *out_count = 0;
    if (out_alt_tok0)  *out_alt_tok0  = -1;
    if (out_top1_prob) *out_top1_prob = 0.0f;
    if (out_top2_prob) *out_top2_prob = 0.0f;
    if (!mtp || !mtp->ready || !out_draft || n_max <= 0) return 0;
    if (n_max > QWEN4_SPEC_MAX_DRAFT) n_max = QWEN4_SPEC_MAX_DRAFT;

    float *logits = NULL;
    if (p_min > 0.0f && !mtp->output_q2h) {
        if (!mtp->logits_scratch) {
            mtp->logits_scratch = calloc((size_t) QWEN4_VOCAB_SIZE, sizeof(float));
            if (!mtp->logits_scratch) return -1;
        }
        logits = mtp->logits_scratch;
    }

    /* Clean any stale speculative KV before drafting */
    if (mtp->has_spec_kv0) {
        if (qwen4_attention_state_truncate(mtp->kv_cache, (size_t) mtp->pos) != 0) return -1;
        mtp->has_spec_kv0 = 0;
    }

    const char *ep0 = getenv("QWEN4_MTP_PMIN");
    if (ep0 && *ep0) {
        if (p_min <= 0.0f) p_min = strtof(ep0, NULL);
    } else if (p_min <= 0.0f) {
        p_min = 0.15f;
    }
    float chain_pmin = 0.96f;
    const char *epc = getenv("QWEN4_MTP_CHAIN_PMIN");
    if (epc && *epc) chain_pmin = strtof(epc, NULL);

    int saved_pos = mtp->pos;
    float step_h[QWEN4_HC_DIM];
    int n_drafted = 0;
    int step0_eval = 0;
    int rc = 0;

    for (int i = 0; i < n_max; i++) {
        int cur_tok = (i == 0) ? id_last : out_draft[i - 1];
        const float *cur_h = (i == 0) ? mtp->pending_h : step_h;
        int best_id = 0, second_id = -1;
        float top_p = 1.0f, second_p = 0.0f;
        float req_p = (i == 0) ? p_min : (p_min > chain_pmin ? p_min : chain_pmin);
        int need_prob = (req_p > 0.0f || (i + 1 < n_max) || (i == 0 && (out_top1_prob || out_top2_prob)));

        const int *p_hist = NULL;
        size_t n_phist = 0;
        if (pen_params && hist_buf && hist_base_len + (size_t) i < hist_cap) {
            hist_buf[hist_base_len + (size_t) i] = cur_tok;
            size_t cur_end = hist_base_len + (size_t) i + 1u;
            if (cur_end > hist_pen_base) {
                p_hist  = hist_buf + hist_pen_base;
                n_phist = cur_end - hist_pen_base;
            }
        }

        const int n_def = (i == 0) ? mtp->n_deferred : 0;
        const int fused_def = (n_def > 0);
        int fuse_toks[QWEN4_MTP_MAX_DEFERRED + 1];
        float fuse_h[(QWEN4_MTP_MAX_DEFERRED + 1) * QWEN4_HC_DIM];
        if (fused_def) {
            memcpy(fuse_toks, mtp->deferred_toks, (size_t) n_def * sizeof(int));
            fuse_toks[n_def] = cur_tok;
            memcpy(fuse_h, mtp->deferred_h_in, (size_t) n_def * QWEN4_HC_DIM * sizeof(float));
            memcpy(fuse_h + (size_t) n_def * QWEN4_HC_DIM, cur_h, QWEN4_HC_DIM * sizeof(float));
        }
        const int   *f_toks = fused_def ? fuse_toks : &cur_tok;
        const float *f_h    = fused_def ? fuse_h    : cur_h;
        const size_t f_n    = fused_def ? (size_t)(n_def + 1) : 1u;

        if (need_prob && !mtp->output_q2h) {
            if (!logits) {
                if (!mtp->logits_scratch) {
                    mtp->logits_scratch = calloc((size_t) QWEN4_VOCAB_SIZE, sizeof(float));
                    if (!mtp->logits_scratch) { rc = -1; break; }
                }
                logits = mtp->logits_scratch;
            }
            if (qwen4_mtp_forward_ex(mtp, f_toks, f_h, f_n, fused_def, 1, logits,
                                     NULL, NULL, NULL, NULL, (n_max > 1) ? step_h : NULL,
                                     NULL, 0, NULL) != 0) {
                rc = -1;
                break;
            }
            if (p_hist && n_phist > 0) {
                qwen4_apply_sampling_penalties(logits, QWEN4_VOCAB_SIZE, p_hist, n_phist, pen_params);
            }
            best_id = mtp_top1_and_prob(logits, QWEN4_VOCAB_SIZE, &top_p);
        } else {
            if (qwen4_mtp_forward_ex(mtp, f_toks, f_h, f_n, fused_def, 1, NULL,
                                     &best_id, need_prob ? &top_p : NULL,
                                     (i == 0 && out_alt_tok0) ? &second_id : NULL,
                                     (i == 0 && out_top2_prob) ? &second_p : NULL,
                                     (n_max > 1) ? step_h : NULL,
                                     p_hist, n_phist, pen_params) != 0) {
                rc = -1;
                break;
            }
        }
        if (fused_def) {
            mtp->n_deferred = 0;
            saved_pos += n_def; /* `deferred_toks[0..n_def-1]` are now permanently committed! */
        }
        if (i == 0) {
            step0_eval = 1;
            if (out_top1_prob) *out_top1_prob = top_p;
            if (out_top2_prob) *out_top2_prob = second_p;
            if (out_alt_tok0)  *out_alt_tok0  = second_id;
        }
        if (req_p > 0.0f && top_p < req_p) break;
        out_draft[n_drafted++] = best_id;
        if (i + 1 < n_max && top_p < chain_pmin) break;
    }

    if (rc == 0 && step0_eval) {
        if (qwen4_attention_state_truncate(mtp->kv_cache, (size_t) saved_pos + 1u) != 0) {
            rc = -1;
        } else {
            mtp->pos = saved_pos;
            mtp->has_spec_kv0 = 1;
            mtp->spec_kv0_tok = id_last;
            memcpy(mtp->spec_kv0_h, mtp->pending_h, sizeof(mtp->pending_h));
        }
    } else if (qwen4_mtp_truncate(mtp, saved_pos) != 0) {
        rc = -1;
    }
    if (rc == 0) *out_count = n_drafted;
    return rc;
}

int qwen4_mtp_draft_top2(qwen4_mtp_ctx *mtp, int id_last, int n_max, float p_min,
                         int *out_draft, int *out_count,
                         int *out_alt_tok0, float *out_top1_prob, float *out_top2_prob) {
    return qwen4_mtp_draft_top2_pen(mtp, id_last, n_max, p_min, out_draft, out_count,
                                    out_alt_tok0, out_top1_prob, out_top2_prob,
                                    NULL, 0, 0, 0, NULL);
}

int qwen4_mtp_draft(qwen4_mtp_ctx *mtp, int id_last, int n_max, float p_min,
                    int *out_draft, int *out_count) {
    return qwen4_mtp_draft_top2(mtp, id_last, n_max, p_min, out_draft, out_count, NULL, NULL, NULL);
}

/* ============================================================================
 * 2. Ranked + Adaptive N-Gram Simple Drafter
 * ============================================================================ */

static const int k_adaptive_widths[5] = {8, 12, 31, 63, 127};
static const int k_adaptive_normal_cap = 31;

static int min3_i(int a, int b, int c) {
    int m = a < b ? a : b;
    return m < c ? m : c;
}

void qwen4_ngram_config_default(qwen4_ngram_config *cfg) {
    if (!cfg) return;
    cfg->size_ngram = 6;
    cfg->size_mgram = 127;
    cfg->adaptive   = 1;
    cfg->rank       = 1;
    cfg->retry      = 0;
    cfg->wide_alone = 1;
}

void qwen4_ngram_adaptive_reset(qwen4_ngram_adaptive_state *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

static void ngram_adaptive_miss(qwen4_ngram_adaptive_state *st) {
    st->level = 0;
    st->fallback = 0;
    st->strong_copies = 0;
    st->retry_pending = 0;
}

static int ngram_adaptive_probe_limit(const qwen4_ngram_adaptive_state *st,
                                      int cap, int remaining, int alone) {
    if (st->fallback) return 0;
    int eff_cap = alone ? cap : (cap < k_adaptive_normal_cap ? cap : k_adaptive_normal_cap);
    return min3_i(k_adaptive_widths[st->level], eff_cap, remaining);
}

static int ngram_adaptive_fit_wide(int offered, int match) {
    if (offered >= 127 && match >= 32) return 127;
    if (offered >= 63  && match >= 16) return 63;
    return offered < k_adaptive_normal_cap ? offered : k_adaptive_normal_cap;
}

static size_t ngram_match_span(const int *tokens, size_t cur_len,
                               size_t n_draft_min, size_t pos) {
    size_t span = n_draft_min;
    while (span < 128u && span - n_draft_min < pos && span <= cur_len &&
           tokens[pos + n_draft_min - span - 1u] == tokens[cur_len - span]) {
        span++;
    }
    return span;
}

size_t qwen4_ngram_simple_draft(uint16_t size_ngram, uint16_t size_mgram,
                                const int *tokens, size_t cur_len, int sampled,
                                int *out_draft, int *out_matched, int rank) {
    if (out_matched) *out_matched = 0;
    if (!tokens || !out_draft || size_ngram < 1 || size_mgram < size_ngram) return 0;

    const size_t n_draft_min = (size_t) size_ngram;
    const size_t n_draft_max = (size_t) size_mgram;
    const size_t min_guard = (out_matched && n_draft_max > 31u) ? n_draft_min : n_draft_max;
    if (cur_len <= n_draft_min + min_guard + 1u) return 0;

    int pattern[64];
    if (n_draft_min > 64u) return 0;
    for (size_t k = 0; k + 1u < n_draft_min; k++) {
        pattern[k] = tokens[cur_len - n_draft_min + 1u + k];
    }
    pattern[n_draft_min - 1u] = sampled;

    size_t match_pos = 0;
    size_t best_span = 0;
    size_t first_match = 0;
    int candidates = 0;

    for (size_t j = cur_len - n_draft_min - 1u; j > 0; j--) {
        if (rank && first_match && (first_match - j) > 4096u) break;
        if (tokens[j + n_draft_min - 1u] != sampled) continue;
        if (memcmp(tokens + j, pattern, n_draft_min * sizeof(int)) != 0) continue;

        if (!rank) {
            match_pos = j;
            break;
        }
        if (!first_match) first_match = j;
        if (cur_len - j - n_draft_min >= n_draft_min) {
            size_t span = ngram_match_span(tokens, cur_len, n_draft_min, j);
            if (span > best_span) {
                match_pos = j;
                best_span = span;
            }
        }
        if (++candidates == 16 || best_span >= 128u) break;
    }

    if (match_pos == 0) return 0;

    size_t avail = cur_len - (match_pos + n_draft_min);
    size_t copy_max = n_draft_max < avail ? n_draft_max : avail;
    if (copy_max < n_draft_min) return 0;

    if (out_matched) {
        *out_matched = (int) (rank ? best_span
                                   : ngram_match_span(tokens, cur_len, n_draft_min, match_pos));
    }
    memcpy(out_draft, tokens + match_pos + n_draft_min, copy_max * sizeof(int));
    return copy_max;
}

size_t qwen4_ngram_propose(const qwen4_ngram_config *cfg,
                           qwen4_ngram_adaptive_state *st,
                           const int *history, size_t n_history,
                           int id_last, int max_draft, int *out_draft) {
    if (!cfg || !history || !out_draft || max_draft < (int) cfg->size_ngram) {
        if (cfg && cfg->adaptive && st) ngram_adaptive_miss(st);
        return 0;
    }

    uint16_t eff_mgram = cfg->size_mgram;
    int ceiling = 0;
    if (cfg->adaptive && st) {
        int remaining = max_draft < (int) cfg->size_mgram ? max_draft : (int) cfg->size_mgram;
        int max_rung = cfg->wide_alone ? k_adaptive_widths[4] : k_adaptive_normal_cap;
        ceiling = min3_i((int) cfg->size_mgram, remaining, max_rung);
        int width = ngram_adaptive_probe_limit(st, (int) cfg->size_mgram,
                                               remaining, cfg->wide_alone);
        if (width < (int) cfg->size_ngram) {
            ngram_adaptive_miss(st);
            return 0;
        }
        eff_mgram = (uint16_t) width;
    } else if ((int) eff_mgram > max_draft) {
        eff_mgram = (uint16_t) max_draft;
    }

    int match = 0;
    int wide_probe = (cfg->adaptive && st && (int) eff_mgram > k_adaptive_normal_cap);
    int need_match = wide_probe || (cfg->adaptive && cfg->retry && st);
    size_t got = qwen4_ngram_simple_draft(cfg->size_ngram, eff_mgram,
                                          history, n_history, id_last,
                                          out_draft, need_match ? &match : NULL,
                                          cfg->rank);
    if (cfg->adaptive && st) {
        st->last_match = match;
        st->last_ceiling = ceiling;
        if (wide_probe && got > 0) {
            got = (size_t) ngram_adaptive_fit_wide((int) got, match);
        }
        if (got == 0) ngram_adaptive_miss(st);
    }
    return got;
}

void qwen4_ngram_observe(const qwen4_ngram_config *cfg,
                         qwen4_ngram_adaptive_state *st,
                         int offered, int accepted, int64_t elapsed_us) {
    if (!cfg || !cfg->adaptive || !st || offered <= 0) return;
    if (accepted < 0) accepted = 0;
    if (accepted > offered) accepted = offered;

    int retry = st->retry_pending && (offered == k_adaptive_widths[st->level]);
    st->retry_pending = 0;

    if (k_adaptive_widths[st->level] > k_adaptive_normal_cap &&
        offered < k_adaptive_widths[st->level]) {
        while (st->level > 2 && offered < k_adaptive_widths[st->level]) st->level--;
    }

    if (offered == k_adaptive_widths[st->level] && elapsed_us > 0) {
        double rate = (double) (accepted + 1) / (double) elapsed_us;
        double prev_ewma = st->rates[st->level];
        st->rates[st->level] = (!retry && prev_ewma > 0.0)
                             ? (0.75 * prev_ewma + 0.25 * rate) : rate;
    }

    if (accepted < offered) {
        if (accepted * 2 < offered) st->fallback = 1;
        st->level = 0;
        st->strong_copies = 0;
        return;
    }
    if (offered != k_adaptive_widths[st->level]) {
        st->strong_copies = 0;
        return;
    }
    if (st->level > 0 && st->rates[st->level] > 0.0 && st->rates[st->level - 1] > 0.0 &&
        st->rates[st->level] < 0.97 * st->rates[st->level - 1]) {
        st->level--;
        st->strong_copies = 0;
        return;
    }
    int next = st->level + 1;
    if (next >= 5) return;
    if (st->rates[next] == 0.0 || st->rates[next] >= 0.97 * st->rates[st->level]) {
        st->level = next;
        st->strong_copies = 0;
        return;
    }
    if (cfg->retry) {
        int min_span = (k_adaptive_widths[next] == 127) ? 32 : 16;
        if (st->last_ceiling < k_adaptive_widths[next] ||
            st->last_match < min_span || st->retried[next]) {
            st->strong_copies = 0;
        } else if (++st->strong_copies == 2) {
            st->retried[next] = 1;
            st->retry_pending = 1;
            st->level = next;
            st->strong_copies = 0;
        }
    }
}

/* ============================================================================
 * 3. Sampling & Unified Speculative + Prefix-Cached Session
 * ============================================================================ */

static uint64_t rng_next_u64(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float rng_next_f32(uint64_t *state) {
    return (float) ((rng_next_u64(state) >> 40) * (1.0 / 16777216.0));
}

static int cmp_cand_desc(const void *a, const void *b) {
    float la = ((const tok_cand_t *) a)->logit;
    float lb = ((const tok_cand_t *) b)->logit;
    if (la > lb) return -1;
    if (la < lb) return 1;
    int ia = ((const tok_cand_t *) a)->id;
    int ib = ((const tok_cand_t *) b)->id;
    return (ia > ib) - (ia < ib);
}

static int sample_token_from_logits(const float *logits, int vocab_size,
                                    const qwen4_generate_params *params,
                                    uint64_t *rng_state) {
    if (!params || params->temperature <= 0.0f) {
#if defined(__x86_64__)
        if (vocab_size >= 32 && qwen4_x86_get_kernels()->has_avx2) {
            return spec_argmax_avx2(logits, vocab_size);
        }
#elif defined(__aarch64__)
        if (vocab_size >= 16) {
            return spec_argmax_neon(logits, vocab_size);
        }
#endif
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_v) { best = i; best_v = logits[i]; }
        }
        return best;
    }

    float max_l = logits[0];
#if defined(__x86_64__)
    if (vocab_size >= 32 && qwen4_x86_get_kernels()->has_avx2) {
        max_l = spec_max_logit_avx2(logits, vocab_size);
    } else
#elif defined(__aarch64__)
    if (vocab_size >= 16) {
        max_l = spec_max_logit_neon(logits, vocab_size);
    } else
#endif
    {
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > max_l) max_l = logits[i];
        }
    }

    const float inv_temp = 1.0f / params->temperature;
    float min_logit = -INFINITY;
    if (params->min_p > 0.0f && params->min_p < 1.0f) {
        min_logit = max_l + logf(params->min_p) * params->temperature;
    }

    /* O(V) zero-malloc stack Top-K threshold filter (AVX2/NEON fast-skip!). */
    if (params->top_k > 0 && params->top_k <= 256) {
        const int K = params->top_k < vocab_size ? params->top_k : vocab_size;
        tok_cand_t top[256];
        int n = 0;
#if defined(__x86_64__)
        if (vocab_size >= 32 && qwen4_x86_get_kernels()->has_avx2) {
            n = spec_topk_scan_avx2(logits, vocab_size, K, min_logit, top);
        } else
#elif defined(__aarch64__)
        if (vocab_size >= 16) {
            n = spec_topk_scan_neon(logits, vocab_size, K, min_logit, top);
        } else
#endif
        {
            float floor_l = min_logit;
            for (int i = 0; i < vocab_size; i++) {
                float v = logits[i];
                if (v < floor_l) continue;
                if (n == K && v <= top[K - 1].logit) continue; /* lowest-ID tie-break */
                int pos = (n < K) ? n++ : (K - 1);
                while (pos > 0 && v > top[pos - 1].logit) {
                    top[pos] = top[pos - 1];
                    pos--;
                }
                top[pos].id    = i;
                top[pos].logit = v;
                top[pos].prob  = 0.0f;
                if (n == K) {
                    floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
                }
            }
        }
        if (n <= 0) {
            int best = 0; float best_v = logits[0];
            for (int i = 1; i < vocab_size; i++) if (logits[i] > best_v) { best = i; best_v = logits[i]; }
            return best;
        }

        double sum_p = 0.0;
        for (int i = 0; i < n; i++) {
            float p = expf((top[i].logit - top[0].logit) * inv_temp);
            top[i].prob = p;
            sum_p += (double) p;
        }
        if (params->top_p > 0.0f && params->top_p < 1.0f && sum_p > 0.0) {
            double cum = 0.0;
            double cutoff = (double) params->top_p * sum_p;
            int keep = 0;
            for (int i = 0; i < n; i++) {
                cum += (double) top[i].prob;
                keep = i + 1;
                if (cum >= cutoff) break;
            }
            n = keep;
            sum_p = cum;
        }

        float r = rng_next_f32(rng_state) * (float) sum_p;
        float acc = 0.0f;
        int chosen = top[n - 1].id;
        for (int i = 0; i < n; i++) {
            acc += top[i].prob;
            if (r <= acc) { chosen = top[i].id; break; }
        }
        return chosen;
    }

    /* Fallback for unbounded / wide top_k (> 256): pre-filter negligible tail when top_p < 1 */
    float eff_min = min_logit;
    if (params->top_p > 0.0f && params->top_p < 1.0f) {
        float tail_cut = max_l - 20.0f * params->temperature;
        if (tail_cut > eff_min) eff_min = tail_cut;
    }

    tok_cand_t *cands = malloc((size_t) vocab_size * sizeof(tok_cand_t));
    if (!cands) {
        int best = 0; float best_v = logits[0];
        for (int i = 1; i < vocab_size; i++) if (logits[i] > best_v) { best = i; best_v = logits[i]; }
        return best;
    }

    int n = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] >= eff_min) {
            cands[n].id = i;
            cands[n].logit = logits[i];
            cands[n].prob = 0.0f;
            n++;
        }
    }
    if (n <= 0) {
        for (int i = 0; i < vocab_size; i++) {
            if (logits[i] >= min_logit) {
                cands[n].id = i; cands[n].logit = logits[i]; cands[n].prob = 0.0f; n++;
            }
        }
    }
    if (n <= 0) {
        cands[0].id = 0; cands[0].logit = logits[0]; n = 1;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > cands[0].logit) { cands[0].id = i; cands[0].logit = logits[i]; }
        }
    }
    qsort(cands, (size_t) n, sizeof(tok_cand_t), cmp_cand_desc);
    if (params->top_k > 0 && n > params->top_k) n = params->top_k;

    double sum_p = 0.0;
    for (int i = 0; i < n; i++) {
        float p = expf((cands[i].logit - cands[0].logit) * inv_temp);
        cands[i].prob = p;
        sum_p += (double) p;
    }
    if (params->top_p > 0.0f && params->top_p < 1.0f && sum_p > 0.0) {
        double cum = 0.0;
        double cutoff = (double) params->top_p * sum_p;
        int keep = 0;
        for (int i = 0; i < n; i++) {
            cum += (double) cands[i].prob;
            keep = i + 1;
            if (cum >= cutoff) break;
        }
        n = keep;
        sum_p = cum;
    }

    float r = rng_next_f32(rng_state) * (float) sum_p;
    float acc = 0.0f;
    int chosen = cands[n - 1].id;
    for (int i = 0; i < n; i++) {
        acc += cands[i].prob;
        if (r <= acc) { chosen = cands[i].id; break; }
    }
    free(cands);
    return chosen;
}

static inline int is_eos_tok(const qwen4_generate_params *params, int tok) {
    if (!params) return 0;
    if (tok == params->eos_id) return 1;
    if (params->eos_id_alt >= 0 && tok == params->eos_id_alt) return 1;
    return 0;
}

static inline int is_protected_exit_tok(const qwen4_generate_params *params, int tok) {
    if (!params || tok < 0) return 0;
    if (is_eos_tok(params, tok)) return 1;
    if (params->think_end_id >= 0 && tok == params->think_end_id) return 1;
    if (params->n_tool_call_end_ids > 0) {
        for (int i = 0; i < params->n_tool_call_end_ids && i < 4; i++) {
            if (tok == params->tool_call_end_ids[i]) return 1;
        }
    }
    return 0;
}

int qwen4_params_has_penalties(const qwen4_generate_params *params) {
    if (!params) return 0;
    if (params->penalty_last_n != 0) {
        if (params->repeat_penalty > 0.0f && fabsf(params->repeat_penalty - 1.0f) > 1e-6f) return 1;
        if (fabsf(params->frequency_penalty) > 1e-6f) return 1;
        if (fabsf(params->presence_penalty)  > 1e-6f) return 1;
    }
    if (params->dry_multiplier > 1e-6f && params->dry_allowed_length >= 1) return 1;
    return 0;
}

void qwen4_apply_sampling_penalties(float *logits, int vocab_size,
                                    const int *history, size_t n_history,
                                    const qwen4_generate_params *params) {
    if (!logits || vocab_size <= 0 || !params) return;
    if (!history && n_history) return;
    if (!n_history && (!params->same_turn_tokens || !params->n_same_turn_tokens)) return;

    /* Keep step boundaries explicit. Only the frequency window is continuous;
     * DRY must not learn a transition across tool output or truncated history. */
    int comb_stk[4096];
    const int *eff_hist = history;
    size_t eff_len = n_history, prefix = 0;
    if (params->same_turn_tokens && params->n_same_turn_tokens && n_history < 2048u) {
        prefix = params->n_same_turn_tokens > 2048u ? 2048u : params->n_same_turn_tokens;
        memcpy(comb_stk, params->same_turn_tokens + params->n_same_turn_tokens - prefix,
               prefix * sizeof(int));
        if (n_history) memcpy(comb_stk + prefix, history, n_history * sizeof(int));
        eff_hist = comb_stk;
        eff_len += prefix;
    }

    /* 1. OpenAI + llama.cpp repeat / frequency / presence penalties over recent window */
    const int has_rfp = (params->penalty_last_n != 0) &&
                        ((params->repeat_penalty > 0.0f && fabsf(params->repeat_penalty - 1.0f) > 1e-6f) ||
                         fabsf(params->frequency_penalty) > 1e-6f ||
                         fabsf(params->presence_penalty)  > 1e-6f);
    if (has_rfp && eff_len > 0) {
        size_t win = (params->penalty_last_n < 0 || (size_t) params->penalty_last_n > eff_len)
                   ? eff_len : (size_t) params->penalty_last_n;
        if (win > 1024u) win = 1024u;
        const int *wptr = eff_hist + (eff_len - win);
        int uniq_ids[1024];
        int uniq_cnt[1024];
        size_t n_uniq = 0;
        for (size_t i = 0; i < win; i++) {
            int t = wptr[i];
            if (t < 0 || t >= vocab_size || is_protected_exit_tok(params, t)) continue;
            size_t found = n_uniq;
            for (size_t u = 0; u < n_uniq; u++) {
                if (uniq_ids[u] == t) { found = u; break; }
            }
            if (found < n_uniq) {
                uniq_cnt[found]++;
            } else if (n_uniq < 1024u) {
                uniq_ids[n_uniq] = t;
                uniq_cnt[n_uniq] = 1;
                n_uniq++;
            }
        }
        const float rep = (params->repeat_penalty > 0.0f) ? params->repeat_penalty : 1.0f;
        const float freq = params->frequency_penalty;
        const float pres = params->presence_penalty;
        for (size_t u = 0; u < n_uniq; u++) {
            int t = uniq_ids[u];
            int c = uniq_cnt[u];
            float v = logits[t];
            if (fabsf(rep - 1.0f) > 1e-6f) {
                v = (v <= 0.0f) ? (v * rep) : (v / rep);
            }
            v -= (float) c * freq + (c > 0 ? pres : 0.0f);
            logits[t] = v;
        }
    }

    /* 2. Exponential DRY (Don't Repeat Yourself) suffix-match tail penalty */
    const int allowed = params->dry_allowed_length > 0 ? params->dry_allowed_length : 2;
    if (params->dry_multiplier > 1e-6f && eff_len >= (size_t) allowed && n_history >= 1u) {
        const float base = params->dry_base > 1.0f ? params->dry_base : 1.75f;
        size_t w_start = 0;
        if (params->dry_penalty_last_n > 0 && (size_t) params->dry_penalty_last_n < eff_len) {
            w_start = eff_len - (size_t) params->dry_penalty_last_n;
        }
        int pen_ids[512];
        int pen_len[512];
        size_t n_pen = 0;
        const int tail_tok = eff_hist[eff_len - 1u];
        for (size_t pos = eff_len - 1u; pos > w_start; pos--) {
            if (pos == prefix || eff_hist[pos - 1u] != tail_tok) continue;
            int next_tok = eff_hist[pos];
            if (next_tok < 0 || next_tok >= vocab_size || is_protected_exit_tok(params, next_tok))
                continue;
            int len = 1;
            const int in_same_turn_prefix = pos < prefix;
            size_t start = !in_same_turn_prefix && prefix > w_start ? prefix : w_start;
            while (len < 64 && (size_t) len < n_history && pos - 1u >= start + (size_t) len &&
                   eff_hist[pos - 1u - (size_t) len] == eff_hist[eff_len - 1u - (size_t) len]) {
                len++;
            }
            /* Require >=4 tokens when matching across `same_turn_tokens` so 2-token `<tool_call>\n` stays free */
            const int req_len = (in_same_turn_prefix && allowed < 4) ? 4 : allowed;
            if (len < req_len) continue;
            size_t found = n_pen;
            for (size_t k = 0; k < n_pen; k++) {
                if (pen_ids[k] == next_tok) { found = k; break; }
            }
            int eff_match = len - req_len + allowed;
            if (found < n_pen) {
                if (eff_match > pen_len[found]) pen_len[found] = eff_match;
            } else if (n_pen < 512u) {
                pen_ids[n_pen] = next_tok;
                pen_len[n_pen] = eff_match;
                n_pen++;
            }
        }
        for (size_t k = 0; k < n_pen; k++) {
            int exp_n = pen_len[k] - allowed;
            if (exp_n > 20) exp_n = 20;
            logits[pen_ids[k]] -= params->dry_multiplier * powf(base, (float) exp_n);
        }
    }

    /* 3. Cross-turn assistant & tool-call DRY: penalise verbatim repetition of prior assistant
     *    replies and failed `<tool_call>` invocations across multi-turn chat without penalising
     *    quotes from `user` or `<tool_response>` (`read` output). Allows a single `<40`-token
     *    tool-schema header retry (`edit` with corrected `oldText`), then tightens to `>=34` tokens
     *    if the same header already appeared `>=2` times in prior assistant turns. */
    if (params->dry_multiplier > 1e-6f &&
        params->prior_assistant_tokens && params->n_prior_assistant_tokens >= 35u &&
        n_history >= 34u) {
        const int *pa = params->prior_assistant_tokens;
        const size_t n_pa = params->n_prior_assistant_tokens;
        const float base = params->dry_base > 1.0f ? params->dry_base : 1.75f;
        const int tail_tok = history[n_history - 1u];
        int pa_ids[256];
        int pa_max_len[256];
        int pa_hits[256];
        size_t n_pa_pen = 0;
        for (size_t pos = n_pa - 1u; pos > 0u; pos--) {
            if (pa[pos - 1u] != tail_tok) continue;
            int next_tok = pa[pos];
            if (next_tok < 0 || next_tok >= vocab_size || is_protected_exit_tok(params, next_tok))
                continue;
            int len = 1;
            int max_l = 96;
            while (len < max_l && pos - 1u >= (size_t) len && n_history > (size_t) len &&
                   pa[pos - 1u - (size_t) len] == history[n_history - 1u - (size_t) len]) {
                len++;
            }
            if (len < 34) continue;
            size_t found = n_pa_pen;
            for (size_t k = 0; k < n_pa_pen; k++) {
                if (pa_ids[k] == next_tok) { found = k; break; }
            }
            if (found < n_pa_pen) {
                if (len > pa_max_len[found]) pa_max_len[found] = len;
                pa_hits[found]++;
            } else if (n_pa_pen < 256u) {
                pa_ids[n_pa_pen]     = next_tok;
                pa_max_len[n_pa_pen] = len;
                pa_hits[n_pa_pen]    = 1;
                n_pa_pen++;
            }
        }
        for (size_t k = 0; k < n_pa_pen; k++) {
            int allowed_pa = (pa_hits[k] >= 2) ? 34 : 40;
            if (pa_max_len[k] < allowed_pa) continue;
            int exp_n = pa_max_len[k] - allowed_pa;
            if (exp_n > 20) exp_n = 20;
            logits[pa_ids[k]] -= params->dry_multiplier * powf(base, (float) exp_n);
        }
    }
}

/* Return the period, so the sampler can exclude the predicted continuation. */
static size_t detect_exact_periodic_tail(const int *tokens, size_t n) {
    if (!tokens || n < 24u) return 0;
    for (size_t p = 1; p <= n / 3 && p <= 2048; ++p) {
        size_t need = p < 8 ? 4 * p : 3 * p;
        if (need < 24) need = 24;
        if (n < need || tokens[n-1] != tokens[n-p-1]) continue;
        if (!memcmp(tokens + n - need, tokens + n - need + p, (need - p) * sizeof(int))) return p;
    }
    return 0;
}

/* Compare whole passages in order. Disallow overlapping matches and allow
 * small substitutions or insertions, not a bag of unrelated common phrases. */
static int similar_passage(const int *a, const int *b, size_t n) {
    size_t i = 0, j = 0;
    int edits = 0;
    while (i < n && j < n) {
        if (a[i] == b[j]) { i++; j++; continue; }
        if (++edits > 4) return 0;
        if (i + 1 < n && a[i+1] == b[j]) i++;
        else if (j + 1 < n && a[i] == b[j+1]) j++;
        else { i++; j++; }
    }
    return 1;
}

static int repeated_passage(const int *ids, size_t n) {
    enum { span = 96, window = 16384 };
    if (!ids || n < 3u * span) return 0;
    size_t tail = n - span, start = tail > window ? tail - window : 0;
    int hits = 0;
    for (size_t j = start; j + span <= tail; j++) {
        if (ids[j] != ids[tail] || !similar_passage(ids+j, ids+tail, span)) continue;
        if (++hits == 2) return 1;
        j += span - 1;
    }
    return 0;
}

int qwen4_detect_token_loop(const int *tokens, size_t n_tokens) {
    return detect_exact_periodic_tail(tokens, n_tokens) || repeated_passage(tokens, n_tokens);
}

void qwen4_generate_params_default(qwen4_generate_params *params, int eos_id) {
    if (!params) return;
    memset(params, 0, sizeof(*params));
    params->max_tokens         = 64;
    params->eos_id             = eos_id;
    params->eos_id_alt         = (eos_id == 248046) ? 248044 : -1;
    params->stop_on_eos        = 1;
    params->temperature        = 0.0f;
    params->top_k              = 20;
    params->top_p              = 0.95f;
    params->min_p              = 0.0f;
    params->repeat_penalty     = 1.0f;
    params->frequency_penalty  = 0.0f;
    params->presence_penalty   = 0.0f;
    params->penalty_last_n     = 64;
    params->dry_multiplier     = 0.0f;
    params->dry_base           = 1.75f;
    params->dry_allowed_length = 2;
    params->dry_penalty_last_n = 2048;
    params->penalize_prompt    = 1;
    params->thinking_budget    = -1;
    params->think_loop_break   = 0;
    params->output_loop_break  = 0;
    params->think_start_id     = -1;
    params->think_end_id       = -1;
    params->starts_in_think    = 0;
    params->prior_assistant_tokens   = NULL;
    params->n_prior_assistant_tokens = 0;
    params->same_turn_tokens         = NULL;
    params->n_same_turn_tokens       = 0;
    params->seed               = 123456789ULL;
    params->enable_ngram       = 1;
    params->enable_mtp         = 1;
    params->mtp_draft_max      = 2;
    params->mtp_p_min          = 0.0f;
    params->use_prefix_cache    = 1;
    params->reasoning_reuse     = QWEN4_REASONING_REUSE_AUTO;
    params->n_tool_call_end_ids = 0;
    qwen4_ngram_config_default(&params->ngram);
}

static inline uint32_t ngram_hash_bigram(int t0, int t1) {
    uint32_t h = ((uint32_t) t0 * 2654435761u) ^ ((uint32_t) t1 * 2246822519u);
    return (h ^ (h >> 16)) & (QWEN4_NGRAM_HASH_BUCKETS - 1u);
}

static void session_reset_ngram_index(qwen4_session *sess) {
    if (!sess) return;
    sess->ngram_indexed = 0;
    for (size_t i = 0; i < QWEN4_NGRAM_HASH_BUCKETS; i++) sess->ngram_head[i] = -1;
}

static void session_sync_ngram_index(qwen4_session *sess) {
    if (!sess || !sess->ngram_prev) return;
    if (sess->n_cached < 2u) {
        if (sess->ngram_indexed > 0u) session_reset_ngram_index(sess);
        return;
    }
    const size_t target = sess->n_cached - 1u;
    if (target < sess->ngram_indexed) {
        session_reset_ngram_index(sess);
    }
    for (size_t i = sess->ngram_indexed; i < target; i++) {
        uint32_t h = ngram_hash_bigram(sess->tokens[i], sess->tokens[i + 1u]);
        sess->ngram_prev[i] = sess->ngram_head[h];
        sess->ngram_head[h] = (int32_t) i;
    }
    sess->ngram_indexed = target;
}

static size_t session_ngram_simple_indexed(const qwen4_session *sess,
                                           uint16_t size_ngram, uint16_t size_mgram,
                                           int sampled, int *out_draft,
                                           int *out_matched, int rank) {
    if (!sess || !sess->ngram_prev || size_ngram < 2u) {
        return qwen4_ngram_simple_draft(size_ngram, size_mgram,
                                        sess ? sess->tokens : NULL,
                                        sess ? sess->n_cached : 0u,
                                        sampled, out_draft, out_matched, rank);
    }
    if (out_matched) *out_matched = 0;
    const int *tokens = sess->tokens;
    const size_t cur_len = sess->n_cached;
    if (!tokens || !out_draft || size_mgram < size_ngram) return 0;

    const size_t n_draft_min = (size_t) size_ngram;
    const size_t n_draft_max = (size_t) size_mgram;
    const size_t min_guard = (out_matched && n_draft_max > 31u) ? n_draft_min : n_draft_max;
    if (cur_len <= n_draft_min + min_guard + 1u || n_draft_min > 64u) return 0;

    int pattern[64];
    for (size_t k = 0; k + 1u < n_draft_min; k++) {
        pattern[k] = tokens[cur_len - n_draft_min + 1u + k];
    }
    pattern[n_draft_min - 1u] = sampled;

    const uint32_t h = ngram_hash_bigram(pattern[n_draft_min - 2u], sampled);
    const size_t j_max = cur_len - n_draft_min - 1u;
    const size_t bpos_max = j_max + n_draft_min - 2u;
    const size_t bpos_min = n_draft_min - 1u;

    size_t match_pos = 0, best_span = 0, first_match = 0;
    int candidates = 0;

    for (int32_t bp = sess->ngram_head[h]; bp >= (int32_t) bpos_min; bp = sess->ngram_prev[bp]) {
        if ((size_t) bp > bpos_max) continue;
        size_t j = (size_t) bp - (n_draft_min - 2u);
        if (rank && first_match && (first_match - j) > 4096u) break;
        if (tokens[j + n_draft_min - 1u] != sampled) continue;
        if (memcmp(tokens + j, pattern, n_draft_min * sizeof(int)) != 0) continue;

        if (!rank) { match_pos = j; break; }
        if (!first_match) first_match = j;
        if (cur_len - j - n_draft_min >= n_draft_min) {
            size_t span = ngram_match_span(tokens, cur_len, n_draft_min, j);
            if (span > best_span) { match_pos = j; best_span = span; }
        }
        if (++candidates == 16 || best_span >= 128u) break;
    }

    if (match_pos == 0) return 0;
    size_t avail = cur_len - (match_pos + n_draft_min);
    size_t copy_max = n_draft_max < avail ? n_draft_max : avail;
    if (copy_max < n_draft_min) return 0;

    if (out_matched) {
        *out_matched = (int)(rank ? best_span : ngram_match_span(tokens, cur_len, n_draft_min, match_pos));
    }
    memcpy(out_draft, tokens + match_pos + n_draft_min, copy_max * sizeof(int));
    return copy_max;
}

static size_t session_ngram_propose_indexed(const qwen4_session *sess,
                                            const qwen4_ngram_config *cfg,
                                            qwen4_ngram_adaptive_state *st,
                                            int id_last, int max_draft, int *out_draft) {
    if (!sess || !cfg || !sess->tokens || !out_draft || max_draft < (int) cfg->size_ngram) {
        if (cfg && cfg->adaptive && st) ngram_adaptive_miss(st);
        return 0;
    }
    uint16_t eff_mgram = cfg->size_mgram;
    int ceiling = 0;
    if (cfg->adaptive && st) {
        int remaining = max_draft < (int) cfg->size_mgram ? max_draft : (int) cfg->size_mgram;
        int max_rung = cfg->wide_alone ? k_adaptive_widths[4] : k_adaptive_normal_cap;
        ceiling = min3_i((int) cfg->size_mgram, remaining, max_rung);
        int width = ngram_adaptive_probe_limit(st, (int) cfg->size_mgram, remaining, cfg->wide_alone);
        if (width < (int) cfg->size_ngram) {
            ngram_adaptive_miss(st);
            return 0;
        }
        eff_mgram = (uint16_t) width;
    } else if ((int) eff_mgram > max_draft) {
        eff_mgram = (uint16_t) max_draft;
    }
    int match = 0;
    int wide_probe = (cfg->adaptive && st && (int) eff_mgram > k_adaptive_normal_cap);
    int need_match = wide_probe || (cfg->adaptive && cfg->retry && st);
    size_t got = session_ngram_simple_indexed(sess, cfg->size_ngram, eff_mgram,
                                              id_last, out_draft, need_match ? &match : NULL, cfg->rank);
    if (cfg->adaptive && st) {
        st->last_match = match;
        st->last_ceiling = ceiling;
        if (wide_probe && got > 0) got = (size_t) ngram_adaptive_fit_wide((int) got, match);
        if (got == 0) ngram_adaptive_miss(st);
    }
    return got;
}

/* Neural-anchored 4-gram suffix extension: when MTP step 0 predicts `mtp_tok0` from the
 * true 40-layer hidden state (without self-chaining step 1), check in O(1) if the 4-gram
 * `[hist[-2], hist[-1], id_last, mtp_tok0]` occurred earlier in context and append 1..2
 * continuation tokens (`verify_batch <= 4`, zero extra `blk.40` draft cost!). */
static int session_mtp_extend_draft(const qwen4_session *sess, int id_last,
                                    int max_draft, int *draft) {
    if (!sess || !sess->ngram_prev || sess->n_cached < 6u || max_draft < 2) return 0;
    const int *tokens = sess->tokens;
    const size_t cur_len = sess->n_cached;
    const int mtp_tok0 = draft[0];
    const int t_m1 = tokens[cur_len - 1u];
    const int t_m2 = tokens[cur_len - 2u];
    const uint32_t h = ngram_hash_bigram(id_last, mtp_tok0);

    size_t best_bp = 0;
    size_t best_span = 0;
    size_t first_bp = 0;
    int cands = 0;
    int tri_next = -1, tri_next2 = -1;
    int tri_unanimous = 0, tri2_unanimous = 0;

    for (int32_t bp = sess->ngram_head[h]; bp >= 2; bp = sess->ngram_prev[bp]) {
        if ((size_t) bp + 3u > cur_len) continue;
        if (first_bp && (first_bp - (size_t) bp) > 8192u) break;
        if (tokens[bp] != id_last || tokens[bp + 1] != mtp_tok0) continue;
        if (tokens[bp - 1] != t_m1) continue;

        /* Track unanimous 3-gram `[t_{-1}, id_last, mtp_tok0] -> next[, next2]` fallback */
        int cand_next = tokens[bp + 2];
        int has_n2 = ((size_t) bp + 4u <= cur_len);
        int cand_next2 = has_n2 ? tokens[bp + 3] : -1;
        if (tri_next < 0) {
            tri_next = cand_next;
            tri_unanimous = 1;
            if (has_n2) { tri_next2 = cand_next2; tri2_unanimous = 1; }
        } else if (tri_next != cand_next) {
            tri_unanimous = 0;
            tri2_unanimous = 0;
        } else if (!has_n2 || tri_next2 != cand_next2) {
            tri2_unanimous = 0;
        }

        if (tokens[bp - 2] != t_m2) continue;

        if (!first_bp) first_bp = (size_t) bp;
        size_t span = 4u;
        while (span < 32u && (size_t) bp >= span - 1u && cur_len >= span - 1u &&
               tokens[(size_t) bp + 1u - span] == tokens[cur_len + 1u - span]) {
            span++;
        }
        if (span > best_span) {
            best_span = span;
            best_bp = (size_t) bp;
        }
        if (++cands == 16 || best_span >= 32u) break;
    }

    if (best_bp == 0) {
        if (tri_unanimous && tri_next >= 0 && max_draft >= 2) {
            draft[1] = tri_next;
            if (tri2_unanimous && tri_next2 >= 0 && max_draft >= 3) {
                draft[2] = tri_next2;
                return 2;
            }
            return 1;
        }
        return 0;
    }
    size_t avail = cur_len - (best_bp + 2u);
    if (avail == 0) return 0;
    size_t want_ext = (best_span >= 6u) ? 3u : 2u;
    if (want_ext > avail) want_ext = avail;
    if ((int)(1u + want_ext) > max_draft) want_ext = (size_t)(max_draft - 1);
    if (want_ext == 0) return 0;

    memcpy(draft + 1, tokens + best_bp + 2u, want_ext * sizeof(int));
    return (int) want_ext;
}

int qwen4_session_init(qwen4_session *sess, forward_pass_ctx *engine, qwen4_mtp_ctx *mtp) {
    if (!sess || !engine) return -1;
    memset(sess, 0, sizeof(*sess));
    sess->engine = engine;
    sess->mtp = mtp;
    sess->capacity = engine->context_len > 0 ? engine->context_len : QWEN4_DEFAULT_CONTEXT;
    sess->tokens = malloc(sess->capacity * sizeof(int));
    sess->ngram_prev = malloc(sess->capacity * sizeof(int32_t));
    sess->lineage_full_tokens = malloc(sess->capacity * sizeof(int));
    sess->step_ckpt = calloc(1, sizeof(qwen4_state_checkpoint));
    if (!sess->tokens || !sess->ngram_prev || !sess->lineage_full_tokens || !sess->step_ckpt) {
        qwen4_session_cleanup(sess);
        return -1;
    }
    session_reset_ngram_index(sess);
    sess->end_think_id          = -1;
    sess->lineage_base_slot     = -1;
    sess->lineage_prev_out_slot = -1;
    if (engine->pos != 0) forward_pass_reset(engine);
    if (mtp && mtp->ready && mtp->pos != 0) qwen4_mtp_reset(mtp);
    return 0;
}

void qwen4_session_reset(qwen4_session *sess) {
    if (!sess) return;
    sess->n_cached = 0;
    session_reset_ngram_index(sess);
    sess->ckpt_clock = 0;
    sess->lineage_base_slot     = -1;
    sess->lineage_prev_out_slot = -1;
    sess->lineage_full_len      = 0;
    sess->last_vis_hash         = 0;
    sess->last_use_mtp          = 0;
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        if (sess->ckpts[i]) qwen4_checkpoint_release(sess->ckpts[i]);
        sess->ckpt_stamp[i] = 0;
    }
    if (sess->step_ckpt) qwen4_checkpoint_release(sess->step_ckpt);
    if (sess->engine) forward_pass_reset(sess->engine);
    if (sess->mtp && sess->mtp->ready) qwen4_mtp_reset(sess->mtp);
}

void qwen4_session_cleanup(qwen4_session *sess) {
    if (!sess) return;
    if (sess->step_ckpt) qwen4_checkpoint_release(sess->step_ckpt);
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        if (sess->ckpts[i]) {
            qwen4_checkpoint_release(sess->ckpts[i]);
            free(sess->ckpts[i]->tokens);
        }
        free(sess->ckpts[i]);
    }
    free(sess->tokens);
    free(sess->ngram_prev);
    free(sess->lineage_full_tokens);
    free(sess->step_ckpt);
    free(sess->logits_scratch);
    free(sess->h_scratch);
    memset(sess, 0, sizeof(*sess));
}

static float *session_ensure_logits(qwen4_session *sess, size_t rows) {
    if (rows <= sess->logits_scratch_rows && sess->logits_scratch) return sess->logits_scratch;
    size_t alloc_rows = rows < 16u ? 16u : rows;
    size_t nbytes = alloc_rows * (size_t) QWEN4_VOCAB_SIZE * sizeof(float);
    void *p = NULL;
    if (posix_memalign(&p, 2u * 1024u * 1024u, nbytes) != 0 || !p) {
        p = malloc(nbytes);
        if (!p) return NULL;
    }
    qwen4_advise_huge(p, nbytes);
    free(sess->logits_scratch);
    sess->logits_scratch = (float *) p;
    sess->logits_scratch_rows = alloc_rows;
    return sess->logits_scratch;
}

static float *session_ensure_h(qwen4_session *sess, size_t rows) {
    if (rows <= sess->h_scratch_rows && sess->h_scratch) return sess->h_scratch;
    float *p = realloc(sess->h_scratch, rows * QWEN4_HC_DIM * sizeof(float));
    if (!p) return NULL;
    sess->h_scratch = p;
    sess->h_scratch_rows = rows;
    return p;
}

#define CKPT_ROLE_BLOCK   0
#define CKPT_ROLE_PROMPT  1
#define CKPT_ROLE_OUTPUT  2

static int ckpt_record_tokens(qwen4_state_checkpoint *ckpt, const int *tokens,
                              int pos, int role, int priority, int has_mtp) {
    if (!ckpt || pos < 0) return -1;
    if ((size_t) pos > ckpt->tokens_cap) {
        size_t cap = ckpt->tokens_cap ? ckpt->tokens_cap * 2u : 256u;
        while (cap < (size_t) pos) cap *= 2u;
        int *nt = realloc(ckpt->tokens, cap * sizeof(int));
        if (!nt) return -1;
        ckpt->tokens = nt;
        ckpt->tokens_cap = cap;
    }
    if (pos > 0 && tokens) {
        memcpy(ckpt->tokens, tokens, (size_t) pos * sizeof(int));
    }
    free(ckpt->kv_tail_blob);
    ckpt->kv_tail_blob   = NULL;
    ckpt->kv_tail_floats = 0;
    ckpt->in_live_kv     = 1;
    ckpt->kv_tail_from   = pos;
    ckpt->kv_has_mtp     = has_mtp;
    ckpt->role           = role;
    ckpt->priority       = priority;
    return 0;
}

static size_t kv_range_layer_floats(int from_pos, int to_pos) {
    size_t len  = (size_t)(to_pos - from_pos);
    size_t plen = (size_t)(to_pos / 4 - from_pos / 4);
    /* `k` and `v` are IEEE FP16 (`2` uint16_t per float32 slot -> `QWEN4_ATTN_KV_WIDTH` floats total for both!) */
    return len * (QWEN4_ATTN_KV_WIDTH + QWEN4_INDEXER_DIM) + plen * QWEN4_INDEXER_DIM;
}

static void kv_pack_one_layer(const qwen4_attention_state *st, int from_pos, int to_pos, float *dst) {
    const size_t len   = (size_t)(to_pos - from_pos);
    const size_t p_beg = (size_t)(from_pos / 4);
    const size_t plen  = (size_t)(to_pos / 4) - p_beg;
    const size_t kv_f  = (len * QWEN4_ATTN_KV_WIDTH) / 2u;
    const size_t ir_f  = len * QWEN4_INDEXER_DIM;
    const size_t ip_f  = plen * QWEN4_INDEXER_DIM;
    memcpy(dst, st->k + (size_t) from_pos * QWEN4_ATTN_KV_WIDTH, kv_f * sizeof(float));
    dst += kv_f;
    memcpy(dst, st->v + (size_t) from_pos * QWEN4_ATTN_KV_WIDTH, kv_f * sizeof(float));
    dst += kv_f;
    memcpy(dst, st->index_raw + (size_t) from_pos * QWEN4_INDEXER_DIM, ir_f * sizeof(float));
    dst += ir_f;
    if (ip_f > 0) {
        memcpy(dst, st->index_pooled + p_beg * QWEN4_INDEXER_DIM, ip_f * sizeof(float));
    }
}

static void kv_unpack_one_layer(qwen4_attention_state *st, int from_pos, int to_pos, const float *src) {
    const size_t len   = (size_t)(to_pos - from_pos);
    const size_t p_beg = (size_t)(from_pos / 4);
    const size_t plen  = (size_t)(to_pos / 4) - p_beg;
    const size_t kv_f  = (len * QWEN4_ATTN_KV_WIDTH) / 2u;
    const size_t ir_f  = len * QWEN4_INDEXER_DIM;
    const size_t ip_f  = plen * QWEN4_INDEXER_DIM;
    memcpy(st->k + (size_t) from_pos * QWEN4_ATTN_KV_WIDTH, src, kv_f * sizeof(float));
    src += kv_f;
    memcpy(st->v + (size_t) from_pos * QWEN4_ATTN_KV_WIDTH, src, kv_f * sizeof(float));
    src += kv_f;
    memcpy(st->index_raw + (size_t) from_pos * QWEN4_INDEXER_DIM, src, ir_f * sizeof(float));
    src += ir_f;
    if (ip_f > 0) {
        memcpy(st->index_pooled + p_beg * QWEN4_INDEXER_DIM, src, ip_f * sizeof(float));
    }
    st->n_tokens = (size_t) to_pos;
    if ((size_t) to_pos > st->max_touched) st->max_touched = (size_t) to_pos;
}

static int collect_qsa_states(qwen4_session *sess, int want_mtp,
                              qwen4_attention_state *out_states[12]) {
    int n = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (sess->engine->blocks[b].is_qsa) {
            out_states[n++] = (qwen4_attention_state *) sess->engine->kv_cache[b];
        }
    }
    if (want_mtp && sess->mtp && sess->mtp->ready && sess->mtp->kv_cache) {
        out_states[n++] = (qwen4_attention_state *) sess->mtp->kv_cache;
    }
    return n;
}

/* Lazily materialize divergent QSA+MTP KV tails `[aligned_cut .. C->pos)` into any valid
 * checkpoint `C` BEFORE live KV above `cut_pos` is truncated or overwritten by a sibling branch! */
static void session_preserve_divergent_kv_above(qwen4_session *sess, int cut_pos) {
    if (!sess || !sess->engine || cut_pos < 0) return;
    const int aligned_cut = cut_pos & ~3; /* kpool=4 aligned so index_pooled concatenates cleanly! */

    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        qwen4_state_checkpoint *c = sess->ckpts[i];
        if (!c || !c->valid || c->pos <= cut_pos) continue;

        /* Do not duplicate overlapping 256-stride intermediate block KV tails across gigabytes
         * of heap when a request diverges far below them; preserve prompt/output/pinned tips! */
        if (c->role == CKPT_ROLE_BLOCK && c->priority <= 1 && c->pos - aligned_cut > 512) {
            qwen4_checkpoint_release(c);
            continue;
        }

        if (c->in_live_kv) {
            if ((size_t) c->pos > sess->n_cached ||
                (c->pos > 0 && memcmp(c->tokens, sess->tokens, (size_t) c->pos * sizeof(int)) != 0)) {
                qwen4_checkpoint_release(c);
                continue;
            }
            qwen4_attention_state *sts[12];
            int n_st = collect_qsa_states(sess, c->kv_has_mtp, sts);
            size_t lf = kv_range_layer_floats(aligned_cut, c->pos);
            size_t tot_f = (size_t) n_st * lf;
            float *blob = malloc(tot_f * sizeof(float));
            if (!blob) {
                qwen4_checkpoint_release(c);
                continue;
            }
            for (int q = 0; q < n_st; q++) {
                kv_pack_one_layer(sts[q], aligned_cut, c->pos, blob + (size_t) q * lf);
            }
            free(c->kv_tail_blob);
            c->kv_tail_blob   = blob;
            c->kv_tail_floats = tot_f;
            c->kv_tail_from   = aligned_cut;
            c->in_live_kv     = 0;
        } else if (c->kv_tail_from > aligned_cut) {
            if ((size_t) c->kv_tail_from > sess->n_cached ||
                (c->kv_tail_from > 0 &&
                 memcmp(c->tokens, sess->tokens, (size_t) c->kv_tail_from * sizeof(int)) != 0)) {
                qwen4_checkpoint_release(c);
                continue;
            }
            qwen4_attention_state *sts[12];
            int n_st = collect_qsa_states(sess, c->kv_has_mtp, sts);
            int mid = c->kv_tail_from;
            size_t pre_lf = kv_range_layer_floats(aligned_cut, mid);
            size_t old_lf = kv_range_layer_floats(mid, c->pos);
            size_t new_lf = kv_range_layer_floats(aligned_cut, c->pos);
            float *new_blob = malloc((size_t) n_st * new_lf * sizeof(float));
            if (!new_blob) {
                qwen4_checkpoint_release(c);
                continue;
            }
            const size_t pre_len  = (size_t)(mid - aligned_cut);
            const size_t old_len  = (size_t)(c->pos - mid);
            const size_t pre_plen = (size_t)(mid / 4 - aligned_cut / 4);
            const size_t old_plen = (size_t)(c->pos / 4 - mid / 4);
            for (int q = 0; q < n_st; q++) {
                float *d = new_blob + (size_t) q * new_lf;
                const float *os = c->kv_tail_blob + (size_t) q * old_lf;
                const size_t o_kv = (old_len * QWEN4_ATTN_KV_WIDTH) / 2u;
                const size_t o_ir = old_len * QWEN4_INDEXER_DIM;
                const size_t o_ip = old_plen * QWEN4_INDEXER_DIM;
                const size_t p_kv = (pre_len * QWEN4_ATTN_KV_WIDTH) / 2u;
                const size_t p_ir = pre_len * QWEN4_INDEXER_DIM;
                const size_t p_ip = pre_plen * QWEN4_INDEXER_DIM;

                memcpy(d, sts[q]->k + (size_t) aligned_cut * QWEN4_ATTN_KV_WIDTH, p_kv * sizeof(float));
                memcpy(d + p_kv, os, o_kv * sizeof(float));
                d += p_kv + o_kv; os += o_kv;

                memcpy(d, sts[q]->v + (size_t) aligned_cut * QWEN4_ATTN_KV_WIDTH, p_kv * sizeof(float));
                memcpy(d + p_kv, os, o_kv * sizeof(float));
                d += p_kv + o_kv; os += o_kv;

                memcpy(d, sts[q]->index_raw + (size_t) aligned_cut * QWEN4_INDEXER_DIM, p_ir * sizeof(float));
                memcpy(d + p_ir, os, o_ir * sizeof(float));
                d += p_ir + o_ir; os += o_ir;

                if (p_ip > 0) {
                    memcpy(d, sts[q]->index_pooled + (size_t)(aligned_cut / 4) * QWEN4_INDEXER_DIM,
                           p_ip * sizeof(float));
                }
                if (o_ip > 0) memcpy(d + p_ip, os, o_ip * sizeof(float));
                (void) pre_lf;
            }
            free(c->kv_tail_blob);
            c->kv_tail_blob   = new_blob;
            c->kv_tail_floats = (size_t) n_st * new_lf;
            c->kv_tail_from   = aligned_cut;
        }
    }
}

/* Priority-aware LRU allocator (`vllm#75697`): evicts deprioritized (`priority == 0`) slots first,
 * then oldest normal LRU (`priority == 1`), and only touches pinned tool-loop base (`priority == 2`)
 * as a last resort! */
static int session_alloc_ckpt_idx(qwen4_session *sess) {
    int slot = -1;
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        if (!sess->ckpts[i] || !sess->ckpts[i]->valid) { slot = i; break; }
    }
    if (slot < 0) {
        /* Inline snapshots are reserved together, before the forward pass sets
         * their positions. Never recycle an in-flight reservation as a low
         * priority victim: that aliases multiple GDN snapshots to one slot. */
        for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
            if (sess->ckpts[i]->pos < 0) continue;
            if (slot < 0 || sess->ckpts[i]->priority < sess->ckpts[slot]->priority ||
                (sess->ckpts[i]->priority == sess->ckpts[slot]->priority &&
                 sess->ckpt_stamp[i] < sess->ckpt_stamp[slot])) slot = i;
        }
        if (slot < 0) return -1;
    }
    if (slot == sess->lineage_base_slot) sess->lineage_base_slot = -1;
    if (slot == sess->lineage_prev_out_slot) sess->lineage_prev_out_slot = -1;
    if (!sess->ckpts[slot]) {
        sess->ckpts[slot] = calloc(1, sizeof(qwen4_state_checkpoint));
        if (!sess->ckpts[slot]) return -1;
    } else {
        qwen4_checkpoint_release(sess->ckpts[slot]);
    }
    sess->ckpts[slot]->valid = 1;
    sess->ckpts[slot]->pos   = -1;
    sess->ckpt_stamp[slot]   = ++sess->ckpt_clock;
    return slot;
}

static int session_find_exact_ckpt(const qwen4_session *sess, const int *tokens, int pos) {
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        const qwen4_state_checkpoint *c = sess->ckpts[i];
        if (c && c->valid && c->pos == pos &&
            (pos == 0 || memcmp(c->tokens, tokens, (size_t) pos * sizeof(int)) == 0)) {
            return i;
        }
    }
    return -1;
}

static int session_save_checkpoint_ex(qwen4_session *sess, int role, int priority) {
    if (!sess || !sess->engine) return -1;
    const int use_mtp = sess->last_use_mtp;
    if (use_mtp && (!sess->mtp || !sess->mtp->ready || mtp_flush_deferred(sess->mtp) != 0 ||
                    sess->mtp->pos != sess->engine->pos)) return -1;
    const int cur_pos = sess->engine->pos;
    int existing = session_find_exact_ckpt(sess, sess->tokens, cur_pos);
    if (existing >= 0) {
        sess->ckpt_stamp[existing] = ++sess->ckpt_clock;
        if (priority > sess->ckpts[existing]->priority) sess->ckpts[existing]->priority = priority;
        sess->ckpts[existing]->role = role;
        return existing;
    }
    int slot = session_alloc_ckpt_idx(sess);
    if (slot < 0) return -1;
    qwen4_state_checkpoint *dst = sess->ckpts[slot];
    const float *mtp_h = use_mtp ? sess->mtp->pending_h : NULL;
    if (qwen4_checkpoint_save(sess->engine, mtp_h, dst) != 0 ||
        ckpt_record_tokens(dst, sess->tokens, cur_pos, role, priority, use_mtp) != 0) {
        qwen4_checkpoint_release(dst);
        return -1;
    }
    return slot;
}

static int session_restore_branched_checkpoint(qwen4_session *sess, int slot, int use_mtp) {
    qwen4_state_checkpoint *c = sess->ckpts[slot];
    if (!c || !c->valid || c->pos < 0 || (use_mtp && !c->kv_has_mtp)) return -1;

    size_t common = 0;
    size_t lim = sess->n_cached < (size_t) c->pos ? sess->n_cached : (size_t) c->pos;
    while (common < lim && sess->tokens[common] == c->tokens[common]) common++;
    if (!c->in_live_kv && (int) common < c->kv_tail_from) return -1;
    if (c->in_live_kv && (int) common < c->pos) return -1;

    /* Preserve any outgoing branch's KV tail above `common` BEFORE overwriting live KV! */
    session_preserve_divergent_kv_above(sess, (int) common);

    if (!c->in_live_kv) {
        qwen4_attention_state *sts[12];
        int n_st = collect_qsa_states(sess, c->kv_has_mtp, sts);
        size_t lf = kv_range_layer_floats(c->kv_tail_from, c->pos);
        if (!c->kv_tail_blob || c->kv_tail_floats != (size_t) n_st * lf) return -1;
        for (int q = 0; q < n_st; q++) {
            kv_unpack_one_layer(sts[q], c->kv_tail_from, c->pos, c->kv_tail_blob + (size_t) q * lf);
        }
        sess->engine->pos = c->pos;
        if (c->kv_has_mtp && sess->mtp && sess->mtp->ready) {
            sess->mtp->pos = c->pos;
            sess->mtp->has_spec_kv0 = 0;
            sess->mtp->n_deferred = 0;
        }
        free(c->kv_tail_blob);
        c->kv_tail_blob   = NULL;
        c->kv_tail_floats = 0;
        c->in_live_kv     = 1;
        c->kv_tail_from   = c->pos;
    }

    float *mtp_h = use_mtp ? sess->mtp->pending_h : NULL;
    if (qwen4_checkpoint_restore(sess->engine, mtp_h, c) != 0) return -1;
    if (use_mtp && qwen4_mtp_truncate(sess->mtp, c->pos) != 0) return -1;
    if (c->pos > 0) memcpy(sess->tokens, c->tokens, (size_t) c->pos * sizeof(int));
    sess->n_cached = (size_t) c->pos;
    session_reset_ngram_index(sess);
    sess->ckpt_stamp[slot] = ++sess->ckpt_clock;
    return 0;
}

size_t qwen4_session_longest_prefix_hit(const qwen4_session *sess,
                                        const int *prompt_tokens, size_t n_prompt) {
    if (!sess || !prompt_tokens || n_prompt <= 1u) return 0;
    const size_t max_reuse = n_prompt - 1u;
    size_t best = 0;

    size_t live_lcp = 0;
    while (live_lcp < sess->n_cached && live_lcp < max_reuse &&
           sess->tokens[live_lcp] == prompt_tokens[live_lcp]) {
        live_lcp++;
    }
    if (live_lcp == sess->n_cached) best = live_lcp;

    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        const qwen4_state_checkpoint *c = sess->ckpts[i];
        if (!c || !c->valid || c->pos <= 0 || (size_t) c->pos > max_reuse) continue;
        if ((size_t) c->pos > best &&
            memcmp(c->tokens, prompt_tokens, (size_t) c->pos * sizeof(int)) == 0) {
            best = (size_t) c->pos;
        }
    }
    return best;
}

typedef struct {
    qwen4_session *sess;
    size_t         n_prompt;
    size_t         reuse_pos;
    size_t         cursor;
    size_t         chunk;
    double         t_start_ms;
    int            cancelled;
} prefill_block_step_ctx;

static int prefill_block_step_cb(int blocks_done, int total_blocks, void *user) {
    prefill_block_step_ctx *pb = (prefill_block_step_ctx *) user;
    if (!pb || !pb->sess) return 0;
    if (__atomic_load_n(&pb->sess->cancel_requested, __ATOMIC_ACQUIRE)) {
        pb->cancelled = 1;
        return 1;
    }
    if (pb->sess->on_prefill_progress && (blocks_done % 8) == 0 && blocks_done < total_blocks) {
        size_t frac = (pb->chunk * (size_t) blocks_done) / (size_t)(total_blocks + 2);
        pb->sess->on_prefill_progress(pb->n_prompt, pb->reuse_pos, pb->cursor + frac,
                                      spec_now_ms() - pb->t_start_ms,
                                      pb->sess->prefill_cb_user);
    }
    return 0;
}

int qwen4_session_generate(qwen4_session *sess,
                           const int *prompt_tokens, size_t n_prompt,
                           const qwen4_generate_params *params,
                           int *out_tokens, int out_cap,
                           qwen4_token_cb on_token, void *cb_user,
                           qwen4_generate_result *result) {
    return qwen4_session_generate_multimodal(sess, prompt_tokens, n_prompt,
                                             NULL, 0, 0, params, out_tokens, out_cap,
                                             on_token, cb_user, result);
}

int qwen4_session_generate_multimodal(qwen4_session *sess,
                                      const int *prompt_tokens, size_t n_prompt,
                                      const qwen4_vis_span_t *vis_spans, int n_vis_spans,
                                      uint64_t vis_hash,
                                      const qwen4_generate_params *params,
                                      int *out_tokens, int out_cap,
                                      qwen4_token_cb on_token, void *cb_user,
                                      qwen4_generate_result *result) {
    if (!sess || !sess->engine || !prompt_tokens || n_prompt == 0 || !params) return -1;
    const int prefill_only = (params->max_tokens == 0);
    if (params->max_tokens < 0 || n_prompt > sess->capacity ||
        (size_t) params->max_tokens > sess->capacity - n_prompt)
        return -1;
    if (n_vis_spans < 0 || (n_vis_spans > 0 && !vis_spans)) return -1;
    int rc = -1;
    size_t vis_end = 0;
    for (int i = 0; i < n_vis_spans; i++) {
        const qwen4_vis_span_t *v = &vis_spans[i];
        if (!v->embd || v->nx <= 0 || v->ny <= 0 || v->kv_start < 0 ||
            (size_t) v->kv_start < vis_end || (size_t) v->kv_start > n_prompt ||
            (size_t) v->nx > (n_prompt - (size_t) v->kv_start) / (size_t) v->ny) return -1;
        vis_end = (size_t) v->kv_start + (size_t) v->nx * (size_t) v->ny;
    }

    qwen4_generate_result res;
    memset(&res, 0, sizeof(res));
    res.prompt_tokens = n_prompt;

    uint64_t eng_h0 = 0, eng_m0 = 0;
    forward_pass_engram_stats(sess->engine, &eng_h0, &eng_m0);
    prefill_ctx *npu = sess->engine->npu_prefill;
    uint64_t npu_d0 = npu ? npu->completed_dense_jobs : 0;
    uint64_t npu_m0 = npu ? (npu->completed_gate_jobs + npu->completed_up_jobs + npu->completed_down_jobs) : 0;
    uint64_t npu_r0 = npu ? npu->routed_npu_rows : 0;
    uint64_t cpu_r0 = npu ? npu->routed_cpu_rows : 0;

    const int use_mtp = params->enable_mtp && sess->mtp && sess->mtp->ready &&
                        params->mtp_draft_max > 0;
    if (use_mtp) {
        sess->mtp->hc_attn.npu = sess->engine->npu_prefill;
        sess->mtp->qsa.npu = sess->engine->npu_prefill;
        if (mtp_flush_deferred(sess->mtp) != 0) goto cleanup;
    }
    const int use_ngram = params->enable_ngram && params->ngram.size_ngram >= 1 &&
                          params->ngram.size_mgram >= params->ngram.size_ngram;
    const int use_spec = use_mtp || use_ngram;
    const int max_draft_cap = use_spec ? QWEN4_SPEC_MAX_DRAFT : 0;

    /* A target-only pass does not advance the draft cache. Never infer
     * draft validity from equal positions on different token branches. */
    if (sess->last_use_mtp != use_mtp) qwen4_session_reset(sess);

    /* Only identical visual input can reuse an image-bearing session. */
    const int same_vis = (n_vis_spans == 0 && sess->last_vis_hash == 0) ||
                         (n_vis_spans > 0 && vis_hash != 0 && vis_hash == sess->last_vis_hash);

    /* 1. Resolve longest reusable prefix across live QSA KV + multi-branch CoW checkpoints
     *    (`vllm#75424` non-destructive sibling lookup + `vllm#75697` lineage tracking) */
    const int is_continuation = (params->use_prefix_cache && same_vis &&
                                 sess->lineage_full_len > 0 &&
                                 n_prompt >= sess->lineage_full_len &&
                                 memcmp(prompt_tokens, sess->lineage_full_tokens,
                                        sess->lineage_full_len * sizeof(int)) == 0);
    size_t reuse_pos = 0;
    /* Sibling checkpoints are keyed by token IDs, not image contents. Never
     * leave old image checkpoints available after switching visual input. */
    if (!params->use_prefix_cache || !same_vis) {
        qwen4_session_reset(sess);
    } else {
        size_t max_reuse = prefill_only ? n_prompt : (n_prompt - 1u);
        size_t live_lcp = 0;
        while (live_lcp < sess->n_cached && live_lcp < max_reuse &&
               sess->tokens[live_lcp] == prompt_tokens[live_lcp]) {
            live_lcp++;
        }

        /* Scan ALL saved checkpoints (including preserved sibling branches!) for longest exact match */
        int best_slot = -1;
        int best_pos  = -1;
        for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
            const qwen4_state_checkpoint *c = sess->ckpts[i];
            if (!c || !c->valid || c->pos <= 0 || (size_t) c->pos > max_reuse) continue;
            if (use_mtp && !c->kv_has_mtp) continue;
            if (c->pos > best_pos &&
                memcmp(c->tokens, prompt_tokens, (size_t) c->pos * sizeof(int)) == 0) {
                best_pos  = c->pos;
                best_slot = i;
            }
        }

        if (live_lcp == sess->n_cached && sess->n_cached > 0 &&
            (int) live_lcp >= best_pos &&
            (size_t) sess->engine->pos == live_lcp &&
            (!use_mtp || (size_t) sess->mtp->pos == live_lcp)) {
            reuse_pos = live_lcp;
        } else if (best_slot >= 0 && best_pos > 0) {
            if (session_restore_branched_checkpoint(sess, best_slot, use_mtp) == 0) {
                reuse_pos = (size_t) best_pos;
            } else {
                qwen4_session_reset(sess);
            }
        } else {
            /* Diverged at pos 0 -> preserve all existing checkpoints' KV tails before resetting live state! */
            session_preserve_divergent_kv_above(sess, 0);
            sess->n_cached = 0;
            session_reset_ngram_index(sess);
            forward_pass_reset(sess->engine);
            if (sess->mtp && sess->mtp->ready) qwen4_mtp_reset(sess->mtp);
        }
    }

    /* A restored prefix can end inside an image. Rebuild coordinates from the
     * complete span list, without re-evaluating the cached embeddings. */
    sess->engine->vis_spans   = vis_spans;
    sess->engine->n_vis_spans = n_vis_spans;
    if (sess->mtp) {
        sess->mtp->vis_spans   = vis_spans;
        sess->mtp->n_vis_spans = n_vis_spans;
    }
    if (n_vis_spans > 0) {
        for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
            if (!sess->engine->blocks[b].is_qsa) continue;
            qwen4_attention_clear_mrope_from(sess->engine->kv_cache[b], 0);
            for (int v = 0; v < n_vis_spans; v++) {
                if (qwen4_attention_set_mrope_span(sess->engine->kv_cache[b], vis_spans[v].kv_start,
                                                   vis_spans[v].nx, vis_spans[v].ny) != 0) goto cleanup;
            }
        }
        if (sess->mtp && sess->mtp->ready) {
            qwen4_attention_clear_mrope_from(sess->mtp->kv_cache, 0);
            for (int v = 0; v < n_vis_spans; v++) {
                if (qwen4_attention_set_mrope_span(sess->mtp->kv_cache, vis_spans[v].kv_start,
                                                   vis_spans[v].nx, vis_spans[v].ny) != 0) goto cleanup;
            }
        }
        sess->last_vis_hash = vis_hash;
    } else {
        sess->last_vis_hash = 0;
    }

    sess->last_use_mtp = use_mtp;
    res.cached_tokens = reuse_pos;
    res.evaluated_prompt_tokens = n_prompt - reuse_pos;

    const int has_penalties = qwen4_params_has_penalties(params);
    const int fast_greedy   = (params->temperature <= 0.0f && !has_penalties);
    const size_t max_verify_rows = (size_t) (1 + max_draft_cap);
    float *logits_buf = (fast_greedy || prefill_only) ? NULL : session_ensure_logits(sess, 1u);
    float *h_buf = use_mtp ? session_ensure_h(sess, max_verify_rows < 64u ? 64u : max_verify_rows) : NULL;
    if ((!fast_greedy && !prefill_only && !logits_buf) || (use_mtp && !h_buf)) goto cleanup;

    /* 2. Prefill `prompt_tokens[reuse_pos .. n_prompt - 1]` in wide unsplit 1,344-token chunks,
     *    exporting BOTH coarse block/match-unit fallback checkpoints AND the fine prompt state
     *    directly from the live FP32 recurrence in a single pass (`vllm#75424`!) */
    const double t_prefill_start = spec_now_ms();
    const double c_prefill_start = spec_cpu_ms();
    int prefill_argmax = 0;
    int req_prompt_slot = -1;
    size_t cursor = reuse_pos;
    if (params->use_prefix_cache && cursor > 0 && cursor == n_prompt - 1u) {
        req_prompt_slot = session_save_checkpoint_ex(sess, CKPT_ROLE_PROMPT, 1);
    }
    if (sess->on_prefill_progress && cursor < n_prompt) {
        sess->on_prefill_progress(n_prompt, reuse_pos, cursor, 0.0, sess->prefill_cb_user);
    }
    while (cursor < n_prompt) {
        if (__atomic_load_n(&sess->cancel_requested, __ATOMIC_SEQ_CST)) {
            res.stopped_callback = 1;
            if (result) *result = res;
            rc = 0;
            goto cleanup;
        }
        size_t rem = n_prompt - cursor;
        size_t max_chunk = (sess->engine->npu_prefill && sess->engine->npu_prefill->ready) ? 1344u : 256u;
#if defined(QWEN4_HAVE_XE)
        if (!sess->engine->npu_prefill && qwen4_xe_is_enabled()) max_chunk = QWEN4_XE_MOE_MAX_ROWS;
#endif
        const char *epchk = getenv("QWEN4_PREFILL_CHUNK");
        if (epchk && *epchk) {
            long vc = strtol(epchk, NULL, 10);
            if (vc >= 64 && vc <= 4096) max_chunk = (size_t) vc;
        }
        size_t chunk = rem > max_chunk ? max_chunk : rem;
        /* Avoid leaving a tiny `< 512`-row tail chunk with low GEMM/MoE arithmetic intensity:
         * split into two balanced 256-token-aligned chunks so prefix checkpoints stay intact! */
        if (rem > max_chunk && rem < max_chunk + 512u && max_chunk >= 1024u) {
            size_t half_aligned = ((rem / 2u) + 255u) & ~255ULL;
            if (half_aligned >= 512u && half_aligned <= max_chunk && (rem - half_aligned) >= 512u) {
                chunk = half_aligned;
            }
        }
        const int is_last_chunk = (cursor + chunk == n_prompt);
        float *chunk_h = use_mtp ? session_ensure_h(sess, chunk) : NULL;
        if (use_mtp && !chunk_h) goto cleanup;

        /* Select ascending in-pass checkpoint offsets inside `[cursor .. cursor + chunk)` (`vllm#75424`):
         *   (a) 256-token full-block boundaries strictly `< n_prompt`,
         *   (b) 64-token `QWEN4_PREFIX_MATCH_UNIT` fallback strictly before trailing suffix/template,
         *   (c) fine-grained `n_prompt - 1` prompt state (`chunk - 2`) on the final chunk! */
        int n_snaps = 0;
        int snap_indices[QWEN4_MAX_INLINE_SNAPS];
        int snap_slots[QWEN4_MAX_INLINE_SNAPS];
        int snap_roles[QWEN4_MAX_INLINE_SNAPS];
        qwen4_state_checkpoint *snap_ptrs[QWEN4_MAX_INLINE_SNAPS];

        if (params->use_prefix_cache) {
            size_t cand_pos[QWEN4_MAX_INLINE_SNAPS];
            int    cand_role[QWEN4_MAX_INLINE_SNAPS];
            int    n_cand = 0;

            size_t first_blk = ((cursor / QWEN4_CHECKPOINT_STRIDE) + 1u) * QWEN4_CHECKPOINT_STRIDE;
            for (size_t bp = first_blk;
                 bp <= cursor + chunk && bp < n_prompt && n_cand < QWEN4_MAX_INLINE_SNAPS - 2;
                 bp += QWEN4_CHECKPOINT_STRIDE) {
                cand_pos[n_cand]  = bp;
                cand_role[n_cand] = CKPT_ROLE_BLOCK;
                n_cand++;
            }
            if (is_last_chunk && n_prompt >= QWEN4_PREFIX_MATCH_UNIT) {
                size_t guard = n_prompt > 16u ? (n_prompt - 16u) : (n_prompt - 1u);
                size_t fb_pos = guard & ~(size_t)(QWEN4_PREFIX_MATCH_UNIT - 1u);
                if (fb_pos > cursor && fb_pos < n_prompt - 1u) {
                    int dup = 0;
                    for (int k = 0; k < n_cand; k++) if (cand_pos[k] == fb_pos) dup = 1;
                    if (!dup && n_cand < QWEN4_MAX_INLINE_SNAPS - 1) {
                        int ins = n_cand++;
                        while (ins > 0 && cand_pos[ins - 1] > fb_pos) {
                            cand_pos[ins]  = cand_pos[ins - 1];
                            cand_role[ins] = cand_role[ins - 1];
                            ins--;
                        }
                        cand_pos[ins]  = fb_pos;
                        cand_role[ins] = CKPT_ROLE_BLOCK;
                    }
                }
            }
            if (is_last_chunk && chunk >= 2u) {
                size_t fine_pos = n_prompt - 1u;
                int dup_idx = -1;
                for (int k = 0; k < n_cand; k++) if (cand_pos[k] == fine_pos) dup_idx = k;
                if (dup_idx >= 0) {
                    cand_role[dup_idx] = CKPT_ROLE_PROMPT;
                } else if (n_cand < QWEN4_MAX_INLINE_SNAPS) {
                    cand_pos[n_cand]  = fine_pos;
                    cand_role[n_cand] = CKPT_ROLE_PROMPT;
                    n_cand++;
                }
            }

            for (int k = 0; k < n_cand; k++) {
                size_t pos_k = cand_pos[k];
                int ex = session_find_exact_ckpt(sess, prompt_tokens, (int) pos_k);
                if (ex >= 0) {
                    sess->ckpt_stamp[ex] = ++sess->ckpt_clock;
                    if (cand_role[k] == CKPT_ROLE_PROMPT) {
                        sess->ckpts[ex]->role = CKPT_ROLE_PROMPT;
                        if (sess->ckpts[ex]->priority < 1) sess->ckpts[ex]->priority = 1;
                        req_prompt_slot = ex;
                    }
                    continue;
                }
                int sl = session_alloc_ckpt_idx(sess);
                if (sl < 0) break;
                snap_indices[n_snaps] = (int)(pos_k - cursor) - 1;
                snap_slots[n_snaps]   = sl;
                snap_roles[n_snaps]   = cand_role[k];
                snap_ptrs[n_snaps]    = sess->ckpts[sl];
                n_snaps++;
            }
        }

        /* A block callback can abort after some layers have advanced. Keep
         * the last committed boundary outside the LRU in the idle decode
         * scratch checkpoint. MTP catch-up only runs after the trunk commits. */
        const int rollback = cursor > 0 && chunk >= 64u;
        if (rollback && qwen4_checkpoint_save(sess->engine, NULL, sess->step_ckpt) != 0)
            goto cleanup;
        prefill_block_step_ctx pb_ctx = {
            .sess = sess, .n_prompt = n_prompt, .reuse_pos = reuse_pos,
            .cursor = cursor, .chunk = chunk, .t_start_ms = t_prefill_start, .cancelled = 0
        };
        sess->engine->on_block_step   = prefill_block_step_cb;
        sess->engine->block_step_user = &pb_ctx;

        int p_rc;
        if (prefill_only) {
            /* Zero-head background KV/GDN/MTP pre-warming (`max_tokens == 0`, Web UI `preEncode`):
             * skips the 248,320-row `output.weight` LM head matmul completely! */
            p_rc = forward_pass_run_multi_ex(sess->engine, prompt_tokens + cursor, (int) chunk,
                                             0, NULL, chunk_h,
                                             n_snaps, snap_indices, snap_ptrs);
        } else if (is_last_chunk && fast_greedy) {
            p_rc = forward_pass_run_greedy_multi_ex(sess->engine, prompt_tokens + cursor, (int) chunk,
                                                    0, &prefill_argmax, chunk_h,
                                                    n_snaps, snap_indices, snap_ptrs);
        } else {
            p_rc = forward_pass_run_multi_ex(sess->engine, prompt_tokens + cursor, (int) chunk,
                                             0, is_last_chunk ? logits_buf : NULL, chunk_h,
                                             n_snaps, snap_indices, snap_ptrs);
        }
        sess->engine->on_block_step   = NULL;
        sess->engine->block_step_user = NULL;
        if (pb_ctx.cancelled) {
            for (int s = 0; s < n_snaps; s++) qwen4_checkpoint_release(snap_ptrs[s]);
            if (rollback) {
                if (qwen4_checkpoint_restore(sess->engine, NULL, sess->step_ckpt) != 0)
                    goto cleanup;
                qwen4_checkpoint_release(sess->step_ckpt);
            } else {
                forward_pass_reset(sess->engine);
            }
            res.stopped_callback = 1;
            if (result) *result = res;
            rc = 0;
            goto cleanup;
        }
        if (rollback) qwen4_checkpoint_release(sess->step_ckpt);
        if (p_rc != 0) goto cleanup;

        if (use_mtp) {
            if (qwen4_mtp_catchup(sess->mtp, prompt_tokens + cursor, chunk_h, chunk) != 0)
                goto cleanup;
        }
        memcpy(sess->tokens + cursor, prompt_tokens + cursor, chunk * sizeof(int));
        cursor += chunk;
        sess->n_cached = cursor;

        for (int s = 0; s < n_snaps; s++) {
            qwen4_state_checkpoint *ck = snap_ptrs[s];
            if (ck && ck->valid) {
                if (ckpt_record_tokens(ck, sess->tokens, ck->pos,
                                       snap_roles[s], 1, use_mtp) != 0) {
                    qwen4_checkpoint_release(ck);
                } else if (snap_roles[s] == CKPT_ROLE_PROMPT) {
                    req_prompt_slot = snap_slots[s];
                }
            }
        }

        if (sess->on_prefill_progress) {
            sess->on_prefill_progress(n_prompt, reuse_pos, cursor,
                                      spec_now_ms() - t_prefill_start,
                                      sess->prefill_cb_user);
        }
    }

    /* Update tool-loop lineage (`vllm#75697`): if this request did NOT continue the previous
     * request's `prompt + output`, this request's prompt state starts a fresh tool loop! */
    if (params->use_prefix_cache) {
        if (!is_continuation) {
            if (sess->lineage_base_slot >= 0 && sess->ckpts[sess->lineage_base_slot] &&
                sess->ckpts[sess->lineage_base_slot]->priority > 1) {
                sess->ckpts[sess->lineage_base_slot]->priority = 1;
            }
            sess->lineage_base_slot     = req_prompt_slot;
            sess->lineage_prev_out_slot = -1;
        } else if (sess->lineage_base_slot < 0) {
            sess->lineage_base_slot = req_prompt_slot;
        }
    }
    res.prefill_ms = spec_now_ms() - t_prefill_start;
    res.prefill_cpu_ms = spec_cpu_ms() - c_prefill_start;

    if (prefill_only) {
        if (use_ngram) session_sync_ngram_index(sess);
        if (params->use_prefix_cache) {
            int out_slot = session_save_checkpoint_ex(sess, CKPT_ROLE_OUTPUT, 1);
            sess->lineage_prev_out_slot = out_slot;
            if (sess->n_cached <= sess->capacity) {
                memcpy(sess->lineage_full_tokens, sess->tokens, sess->n_cached * sizeof(int));
                sess->lineage_full_len = sess->n_cached;
            }
        }
        uint64_t pe_h1 = 0, pe_m1 = 0;
        forward_pass_engram_stats(sess->engine, &pe_h1, &pe_m1);
        res.engram_hits_delta   = pe_h1 - eng_h0;
        res.engram_misses_delta = pe_m1 - eng_m0;
        if (QWEN4_N_BLOCKS > 1 && sess->engine->blocks[1].ple.owned_ple_file) {
            ple_reclaim_external_pages(&sess->engine->blocks[1].ple);
        }
        if (npu) {
            uint64_t npu_m1 = npu->completed_gate_jobs + npu->completed_up_jobs + npu->completed_down_jobs;
            res.npu_dense_jobs_delta  = npu->completed_dense_jobs - npu_d0;
            res.npu_moe_jobs_delta    = npu_m1 - npu_m0;
            res.npu_routed_rows_delta = npu->routed_npu_rows - npu_r0;
            res.cpu_routed_rows_delta = npu->routed_cpu_rows - cpu_r0;
        }
        sess->total_requests++;
        sess->total_prompt_tokens += res.prompt_tokens;
        sess->total_cached_tokens += res.cached_tokens;
        if (result) *result = res;
        rc = 0;
        goto cleanup;
    }

    sess->live_cached_tokens  = res.cached_tokens;
    sess->live_prompt_tokens  = res.evaluated_prompt_tokens;
    sess->live_prefill_ms     = res.prefill_ms;
    sess->live_generated      = 1;
    sess->live_decode_tokens  = 0;
    sess->live_decode_ms      = 0.0;
    sess->live_batch_rem      = 0;
    sess->live_draft_offered  = 0;
    sess->live_draft_accepted = 0;

    /* 3. Sample the first generated token from prefill */
    uint64_t rng = params->seed ? params->seed : 123456789ULL;
    qwen4_ngram_adaptive_state ngram_st;
    qwen4_ngram_adaptive_reset(&ngram_st);

    const size_t pen_base = params->penalize_prompt ? 0u : n_prompt;
    if (!fast_greedy && has_penalties &&
        (sess->n_cached > pen_base || (params->same_turn_tokens && params->n_same_turn_tokens > 0))) {
        qwen4_apply_sampling_penalties(logits_buf, QWEN4_VOCAB_SIZE,
                                       sess->tokens + pen_base,
                                       sess->n_cached > pen_base ? (sess->n_cached - pen_base) : 0u,
                                       params);
    }
    const int end_think_tok = (params->think_end_id >= 0) ? params->think_end_id : sess->end_think_id;
    int in_think = params->starts_in_think;
    int think_left = params->thinking_budget;
    size_t next_passage_check = 288, redirected_at = 0;
    size_t think_start_pos = n_prompt;
    size_t body_start_pos  = n_prompt;
    int id_last = (in_think && think_left == 0 && end_think_tok >= 0) ? end_think_tok
                : fast_greedy ? prefill_argmax
                : sample_token_from_logits(logits_buf, QWEN4_VOCAB_SIZE, params, &rng);
    int ngenerated = 1;
    if (out_tokens && out_cap > 0) out_tokens[0] = id_last;
    if (params->think_start_id >= 0 && id_last == params->think_start_id) {
        in_think = 1;
        think_start_pos = n_prompt + 1u;
    } else if (end_think_tok >= 0 && id_last == end_think_tok) {
        in_think = 0;
        body_start_pos = n_prompt + 1u;
    } else if (in_think && think_left > 0) think_left--;

    if (params->stop_on_eos && is_eos_tok(params, id_last)) {
        res.stopped_eos = 1;
    } else if (on_token && on_token(id_last, 0, cb_user) != 0) {
        res.stopped_callback = 1;
    }

    /* 4. Decode loop (Ranked Adaptive N-Gram -> MTP1 -> Batched Target Verify) */
    const double t_decode_start = spec_now_ms();
    const double c_decode_start = spec_cpu_ms();
    int verify_batch[1 + QWEN4_SPEC_MAX_DRAFT];
    int verify_argmax[1 + QWEN4_SPEC_MAX_DRAFT];
    int draft[QWEN4_SPEC_MAX_DRAFT];
    const int allow_mtp_ext = use_ngram && use_mtp && !getenv("QWEN4_NO_MTP_EXTEND");
    int mtp_ext_cooldown = 0;
    int mtp_ext_miss_streak = 0;
    if (use_ngram) session_sync_ngram_index(sess);

    while (!res.stopped_eos && !res.stopped_callback && ngenerated < params->max_tokens) {
        const int remaining_gen = params->max_tokens - ngenerated;
        const int ctx_avail = (int) sess->capacity - (int) sess->n_cached - 2;
        if (ctx_avail < 0) break;

        int max_draft = remaining_gen - 1;
        if (max_draft > ctx_avail) max_draft = ctx_avail;
        if (max_draft > max_draft_cap) max_draft = max_draft_cap;
        if (max_draft < 0) max_draft = 0;

        int n_draft = 0;
        int n_mtp_ext = 0;
        int used_ngram = 0;
        int used_mtp = 0;
        int forced_end_think = 0, avoid_token = -1;
        if (end_think_tok >= 0 &&
            __atomic_exchange_n(&sess->force_end_think, 0, __ATOMIC_SEQ_CST) != 0 && in_think) {
            forced_end_think = 1;
        }
        if (in_think && think_left >= 0 && end_think_tok >= 0) {
            if (!think_left) forced_end_think = 1;
            /* Leave room for the sampled token after the accepted draft. */
            else if (max_draft >= think_left) max_draft = think_left - 1;
        }
        if (!forced_end_think && ((in_think && params->think_loop_break && end_think_tok >= 0) ||
                                  (!in_think && params->output_loop_break))) {
            sess->tokens[sess->n_cached] = id_last;
            const size_t start = in_think ? think_start_pos : body_start_pos;
            const int *span = sess->tokens + start;
            size_t len = sess->n_cached + 1u - start;
            size_t period = detect_exact_periodic_tail(span, len);
            int loop = period != 0;
            if ((size_t)ngenerated >= next_passage_check) {
                next_passage_check = (size_t)ngenerated + 16u;
                if (!redirected_at || (size_t)ngenerated - redirected_at >= 96u)
                    loop |= repeated_passage(span, len);
            }
            /* Repeated control markers can reset the active span every cycle. */
            if (!loop && len < 24 && start != n_prompt && params->output_loop_break &&
                detect_exact_periodic_tail(sess->tokens + n_prompt, (size_t)ngenerated)) {
                res.stopped_loop = 1;
                break;
            }
            if (loop && in_think) {
                forced_end_think = 1;
                res.think_loop_breaks++;
            } else if (loop) {
                /* One target-only attempt to leave an exact cycle. Do not alter
                 * greedy, tool or structured output, or invent an exit for a
                 * fuzzy match with no known next token. */
                if (period && !redirected_at && params->allow_loop_recovery && params->temperature > 0) {
                    int predicted = span[len-period];
                    if (predicted >= 0 && predicted < QWEN4_VOCAB_SIZE &&
                        !is_protected_exit_tok(params, predicted)) avoid_token = predicted;
                }
                if (avoid_token >= 0) {
                    redirected_at = (size_t)ngenerated;
                    res.loop_redirects++;
                } else {
                    res.stopped_loop = 1;
                    break;
                }
            }
        }
        if (forced_end_think || avoid_token >= 0) max_draft = 0;

        if (use_ngram) session_sync_ngram_index(sess);

        /* Skip copy-based n-gram drafting when DRY is active and the trailing generated span
         * either repeats inside the current turn OR copies verbatim from `prior_assistant_tokens`
         * (preserves fast prompt-context 6-gram copies from `user`/`<tool_response>` on code edits
         * while preventing N-Gram from amplifying cross-turn failed tool calls or self-loops!). */
        int allow_step_ngram = use_ngram;
        if (allow_step_ngram && params->dry_multiplier > 1e-6f && sess->n_cached >= pen_base + 4u) {
            size_t dw0 = (params->dry_penalty_last_n > 0 &&
                          (size_t) params->dry_penalty_last_n < (sess->n_cached - pen_base))
                       ? (sess->n_cached - (size_t) params->dry_penalty_last_n) : pen_base;
            if (dw0 < pen_base + 3u) dw0 = pen_base + 3u;
            int t1 = sess->tokens[sess->n_cached - 3u];
            int t2 = sess->tokens[sess->n_cached - 2u];
            int t3 = sess->tokens[sess->n_cached - 1u];
            for (size_t p = sess->n_cached - 1u; p >= dw0; p--) {
                if (sess->tokens[p - 3u] == t1 && sess->tokens[p - 2u] == t2 &&
                    sess->tokens[p - 1u] == t3 && sess->tokens[p] == id_last) {
                    allow_step_ngram = 0;
                    break;
                }
                if (p == dw0) break;
            }
            if (allow_step_ngram && params->same_turn_tokens &&
                params->n_same_turn_tokens >= 5u && sess->n_cached >= pen_base + 4u) {
                const int *st = params->same_turn_tokens;
                const size_t n_st = params->n_same_turn_tokens;
                int needle5[5];
                memcpy(needle5, sess->tokens + (sess->n_cached - 4u), 4u * sizeof(int));
                needle5[4] = id_last;
                for (size_t p = 0; p + 5u <= n_st; p++) {
                    if (st[p + 4u] == id_last && memcmp(st + p, needle5, sizeof(needle5)) == 0) {
                        allow_step_ngram = 0;
                        break;
                    }
                }
            }
            if (allow_step_ngram && params->prior_assistant_tokens &&
                params->n_prior_assistant_tokens >= 16u && sess->n_cached >= pen_base + 15u) {
                const int *pa = params->prior_assistant_tokens;
                const size_t n_pa = params->n_prior_assistant_tokens;
                int needle16[16];
                memcpy(needle16, sess->tokens + (sess->n_cached - 15u), 15u * sizeof(int));
                needle16[15] = id_last;
                for (size_t p = 0; p + 16u <= n_pa; p++) {
                    if (pa[p + 15u] == id_last && memcmp(pa + p, needle16, sizeof(needle16)) == 0) {
                        allow_step_ngram = 0;
                        break;
                    }
                }
            }
        }

        if (!forced_end_think && max_draft > 0 && allow_step_ngram) {
            n_draft = (int) session_ngram_propose_indexed(sess, &params->ngram, &ngram_st,
                                                          id_last, max_draft, draft);
            used_ngram = n_draft > 0;
        }
        int alt_tok0 = -1;
        float mtp_p1 = 0.0f, mtp_p2 = 0.0f;
        if (!forced_end_think && n_draft == 0 && max_draft > 0 && use_mtp) {
            if (QWEN4_N_BLOCKS > 1 && sess->engine->blocks[1].ple.enabled && sess->engine->ssm_state[1]) {
                ple_prefetch_async(&sess->engine->blocks[1].ple, &id_last, 1u,
                                   sess->engine->ssm_state[1], 0);
            }
            int mtp_lim = params->mtp_draft_max < max_draft ? params->mtp_draft_max : max_draft;
            if (qwen4_mtp_draft_top2_pen(sess->mtp, id_last, mtp_lim, params->mtp_p_min,
                                         draft, &n_draft, &alt_tok0, &mtp_p1, &mtp_p2,
                                         has_penalties ? sess->tokens : NULL,
                                         pen_base, sess->n_cached, sess->capacity,
                                         has_penalties ? params : NULL) != 0) {
                goto cleanup;
            }
            if (n_draft > 0) {
                if (n_draft == 1 && allow_mtp_ext && allow_step_ngram) {
                    if (mtp_ext_cooldown > 0) {
                        mtp_ext_cooldown--;
                    } else {
                        n_mtp_ext = session_mtp_extend_draft(sess, id_last, max_draft, draft);
                        n_draft += n_mtp_ext;
                    }
                }
                used_mtp = 1;
            }
        }

        /* A draft that reopens reasoning must end the batch at that marker.
         * Otherwise tokens beyond a zero/small budget could already be committed. */
        if (think_left >= 0 && params->think_start_id >= 0) {
            for (int i = 0; i < n_draft; i++) {
                if (draft[i] == params->think_start_id) {
                    n_draft = i;
                    if (n_mtp_ext > 0) n_mtp_ext = i > 0 ? i - 1 : 0;
                    break;
                }
            }
            if (alt_tok0 == params->think_start_id) alt_tok0 = -1;
        }
        if (n_draft && used_ngram) {
            res.ngram_drafts++;
            res.ngram_offered += (uint64_t) n_draft;
        } else if (n_draft && used_mtp) {
            res.mtp_drafts++;
            res.mtp_offered += (uint64_t) n_draft;
        }
        const float tree2_p1_max = fast_greedy ? 0.55f : 0.65f;
        const float tree2_p2_min = fast_greedy ? 0.25f : 0.18f;
        const int use_tree2 = (used_mtp && n_draft == 1 && !forced_end_think &&
                               !getenv("QWEN4_DISABLE_MTP_TREE2") &&
                               sess->n_cached + 3u <= sess->capacity &&
                               alt_tok0 >= 0 && alt_tok0 != draft[0] &&
                               mtp_p1 < tree2_p1_max && mtp_p2 >= tree2_p2_min);

        verify_batch[0] = id_last;
        for (int i = 0; i < n_draft; i++) verify_batch[1 + i] = draft[i];
        const int batch_len = use_tree2 ? 3 : (1 + n_draft);
        if (use_tree2) verify_batch[2] = alt_tok0;
        h_buf = use_mtp ? session_ensure_h(sess, (size_t) batch_len) : NULL;
        if (use_mtp && !h_buf) goto cleanup;

        const int64_t verify_t0_us = spec_now_us();
        qwen4_state_checkpoint *snap = (n_draft > 0) ? sess->step_ckpt : NULL;
        if (use_tree2 && fast_greedy) {
            if (forward_pass_run_tree2_greedy(sess->engine, verify_batch, verify_argmax,
                                              h_buf, snap) != 0) {
                goto cleanup;
            }
        } else if (use_tree2) {
            logits_buf = session_ensure_logits(sess, 3u);
            if (!logits_buf) goto cleanup;
            if (forward_pass_run_tree2_ex(sess->engine, verify_batch, logits_buf,
                                          h_buf, snap) != 0) {
                goto cleanup;
            }
            if (sess->engine->output_q2h && sess->engine->output_type == GGML_T_Q8_0 &&
                sess->engine->ws_last_norm) {
                int t2_ids[2] = { draft[0], alt_tok0 };
                (void) matmul_q8_0_rescore_row_ids(sess->engine->ws_last_norm,
                                                   sess->engine->output_weight,
                                                   QWEN4_VOCAB_SIZE, QWEN4_N_EMBD,
                                                   t2_ids, 2, logits_buf);
            }
        } else if (fast_greedy) {
            if (forward_pass_run_greedy_ex(sess->engine, verify_batch, batch_len,
                                           1, verify_argmax, h_buf,
                                           n_draft > 0 ? 0 : -1, snap) != 0) {
                goto cleanup;
            }
        } else {
            logits_buf = session_ensure_logits(sess, (size_t) batch_len);
            if (!logits_buf) goto cleanup;
            if (forward_pass_run_ex(sess->engine, verify_batch, batch_len,
                                    1, logits_buf, h_buf,
                                    n_draft > 0 ? 0 : -1, snap) != 0) {
                goto cleanup;
            }
            if (n_draft > 0 && sess->engine->output_q2h &&
                sess->engine->output_type == GGML_T_Q8_0 && sess->engine->ws_last_norm) {
                for (int r = 0; r < n_draft; r++) {
                    (void) matmul_q8_0_rescore_row_ids(
                        sess->engine->ws_last_norm + (size_t) r * QWEN4_N_EMBD,
                        sess->engine->output_weight, QWEN4_VOCAB_SIZE, QWEN4_N_EMBD,
                        &draft[r], 1, logits_buf + (size_t) r * QWEN4_VOCAB_SIZE);
                }
            }
        }
        res.target_passes++;

        int accepted = 0;
        int next_tok = -1;
        int hit_stop = 0;
        const size_t base_pos = sess->n_cached;

        if (use_tree2) {
            int s0 = -1;
            if (fast_greedy) {
                s0 = verify_argmax[0];
            } else {
                sess->tokens[base_pos] = id_last;
                if (has_penalties && base_pos + 1u > pen_base) {
                    qwen4_apply_sampling_penalties(logits_buf, QWEN4_VOCAB_SIZE,
                                                   sess->tokens + pen_base, (base_pos + 1u) - pen_base, params);
                }
                s0 = sample_token_from_logits(logits_buf, QWEN4_VOCAB_SIZE, params, &rng);
            }
            if (s0 == draft[0]) {
                /* Branch 1 (`top1`) hit: live QSA/GDN/PLE state is ALREADY at `post_t1`! */
                if (params->stop_on_eos && is_eos_tok(params, draft[0])) {
                    if (qwen4_checkpoint_restore(sess->engine, NULL, sess->step_ckpt) != 0)
                        goto cleanup;
                    accepted = 0;
                    next_tok = draft[0];
                    hit_stop = 1;
                    res.stopped_eos = 1;
                } else {
                    accepted = 1;
                    if (fast_greedy) {
                        next_tok = verify_argmax[1];
                    } else {
                        float *b1_logits = logits_buf + 1u * QWEN4_VOCAB_SIZE;
                        sess->tokens[base_pos + 1u] = draft[0];
                        if (has_penalties && base_pos + 2u > pen_base) {
                            qwen4_apply_sampling_penalties(b1_logits, QWEN4_VOCAB_SIZE,
                                                           sess->tokens + pen_base, (base_pos + 2u) - pen_base, params);
                        }
                        next_tok = sample_token_from_logits(b1_logits, QWEN4_VOCAB_SIZE, params, &rng);
                    }
                }
            } else if (s0 == alt_tok0) {
                /* Branch 2 (`top2`) rescued a `top1` miss! */
                if (params->stop_on_eos && is_eos_tok(params, alt_tok0)) {
                    if (qwen4_checkpoint_restore(sess->engine, NULL, sess->step_ckpt) != 0)
                        goto cleanup;
                    accepted = 0;
                    next_tok = alt_tok0;
                    hit_stop = 1;
                    res.stopped_eos = 1;
                } else {
                    if (forward_pass_select_tree2_branch2(sess->engine, sess->step_ckpt,
                                                          alt_tok0) != 0) {
                        goto cleanup;
                    }
                    draft[0]        = alt_tok0;
                    verify_batch[1] = alt_tok0;
                    if (use_mtp && h_buf) {
                        memcpy(h_buf + 1u * QWEN4_HC_DIM, h_buf + 2u * QWEN4_HC_DIM,
                               QWEN4_HC_DIM * sizeof(float));
                    }
                    accepted = 1;
                    if (fast_greedy) {
                        next_tok = verify_argmax[2];
                    } else {
                        float *b2_logits = logits_buf + 2u * QWEN4_VOCAB_SIZE;
                        sess->tokens[base_pos + 1u] = alt_tok0;
                        if (has_penalties && base_pos + 2u > pen_base) {
                            qwen4_apply_sampling_penalties(b2_logits, QWEN4_VOCAB_SIZE,
                                                           sess->tokens + pen_base, (base_pos + 2u) - pen_base, params);
                        }
                        next_tok = sample_token_from_logits(b2_logits, QWEN4_VOCAB_SIZE, params, &rng);
                    }
                }
            } else {
                if (qwen4_checkpoint_restore(sess->engine, NULL, sess->step_ckpt) != 0)
                    goto cleanup;
                res.zero_replay_rejects++;
                accepted = 0;
                next_tok = s0;
            }
        } else {
            if (!fast_greedy && has_penalties) {
                memcpy(sess->tokens + base_pos, verify_batch, (size_t) batch_len * sizeof(int));
            }
            for (int r = 0; r < n_draft; r++) {
                float *r_logits = fast_greedy ? NULL : (logits_buf + (size_t) r * QWEN4_VOCAB_SIZE);
                size_t cur_end = base_pos + 1u + (size_t) r;
                if (!fast_greedy && has_penalties && cur_end > pen_base) {
                    qwen4_apply_sampling_penalties(r_logits, QWEN4_VOCAB_SIZE,
                                                   sess->tokens + pen_base, cur_end - pen_base, params);
                }
                int sampled = fast_greedy
                    ? verify_argmax[r]
                    : sample_token_from_logits(r_logits, QWEN4_VOCAB_SIZE, params, &rng);
                if (sampled == draft[r]) {
                    accepted++;
                    if (params->stop_on_eos && is_eos_tok(params, sampled)) {
                        next_tok = sampled;
                        accepted--;
                        hit_stop = 1;
                        res.stopped_eos = 1;
                        break;
                    }
                } else {
                    next_tok = sampled;
                    break;
                }
            }
            if (!hit_stop && accepted == n_draft) {
                if (forced_end_think) {
                    next_tok = end_think_tok;
                } else {
                    float *n_logits = fast_greedy ? NULL : (logits_buf + (size_t) n_draft * QWEN4_VOCAB_SIZE);
                    size_t cur_end = base_pos + 1u + (size_t) n_draft;
                    if (!fast_greedy && has_penalties && cur_end > pen_base) {
                        qwen4_apply_sampling_penalties(n_logits, QWEN4_VOCAB_SIZE,
                                                       sess->tokens + pen_base, cur_end - pen_base, params);
                    }
                    if (avoid_token >= 0) n_logits[avoid_token] = -INFINITY;
                    next_tok = fast_greedy
                        ? verify_argmax[n_draft]
                        : sample_token_from_logits(n_logits, QWEN4_VOCAB_SIZE, params, &rng);
                }
            }

            if (accepted < n_draft) {
                if (accepted == 0) {
                    if (qwen4_checkpoint_restore(sess->engine, NULL, sess->step_ckpt) != 0)
                        goto cleanup;
                    res.zero_replay_rejects++;
                } else {
                    if (forward_pass_fast_forward_accepted(sess->engine, sess->step_ckpt,
                                                           draft, accepted) != 0) {
                        goto cleanup;
                    }
                    res.zero_replay_rejects++;
                }
            }
        }

        const int64_t verify_elapsed_us = spec_now_us() - verify_t0_us;
        if (n_draft && used_ngram) {
            res.ngram_accepted += (uint64_t) (hit_stop ? (accepted + 1) : accepted);
            qwen4_ngram_observe(&params->ngram, &ngram_st,
                                n_draft, hit_stop ? (accepted + 1) : accepted,
                                verify_elapsed_us);
        } else if (n_draft && used_mtp) {
            res.mtp_accepted += (uint64_t) (hit_stop ? (accepted + 1) : accepted);
            if (n_mtp_ext > 0) {
                if (accepted >= 2) {
                    mtp_ext_miss_streak = 0;
                } else if (accepted == 1) {
                    if (++mtp_ext_miss_streak >= 2) {
                        mtp_ext_cooldown = 4;
                        mtp_ext_miss_streak = 0;
                    }
                }
            }
        }

        /* Catch up MTP KV cache on the `1 + accepted` newly committed tokens
         * `[id_last, draft[0], ..., draft[accepted - 1]]` */
        const size_t n_commit = 1u + (size_t) accepted;
        if (use_mtp) {
            if (qwen4_mtp_catchup(sess->mtp, verify_batch, h_buf, n_commit) != 0)
                goto cleanup;
        }
        memcpy(sess->tokens + base_pos, verify_batch, n_commit * sizeof(int));
        sess->n_cached = base_pos + n_commit;

        /* Track last 8 generated tokens for `vllm#75697` `_ends_in_tool_call` detection */

        /* Update live batch-synchronized generation stats BEFORE emitting batch tokens
         * so only the final token of each forward pass emits an exact, sawtooth-free `timings`! */
        const double cur_decode_ms = spec_now_ms() - t_decode_start;
        sess->live_decode_ms      = cur_decode_ms;
        sess->live_draft_offered  = res.ngram_offered + res.mtp_offered;
        sess->live_draft_accepted = res.ngram_accepted + res.mtp_accepted;

        int max_add = params->max_tokens - ngenerated;
        int acc_emit = accepted < max_add ? accepted : max_add;
        int has_next_cb = (acc_emit < max_add) &&
                          !(params->stop_on_eos && is_eos_tok(params, next_tok));
        int total_cb_in_batch = acc_emit + (has_next_cb ? 1 : 0);
        int final_gen_in_batch = ngenerated + acc_emit + ((acc_emit < max_add) ? 1 : 0);
        sess->live_generated     = final_gen_in_batch;
        sess->live_decode_tokens = final_gen_in_batch > 1 ? (final_gen_in_batch - 1) : 0;

        /* Emit the accepted draft tokens + `next_tok`, honoring callbacks and `max_tokens` */
        int committed_out = 0;
        int cb_done = 0;
        for (int a = 0; a < accepted; a++) {
            int tok = draft[a];
            if (params->think_start_id >= 0 && tok == params->think_start_id) {
                in_think = 1;
                think_start_pos = base_pos + 2u + (size_t) a;
            } else if (end_think_tok >= 0 && tok == end_think_tok) {
                in_think = 0;
                body_start_pos = base_pos + 2u + (size_t) a;
            } else if (in_think && think_left > 0) think_left--;
            if (out_tokens && ngenerated < out_cap) out_tokens[ngenerated] = tok;
            int idx = ngenerated++;
            committed_out++;
            cb_done++;
            sess->live_batch_rem = total_cb_in_batch > cb_done ? (total_cb_in_batch - cb_done) : 0;
            if (on_token && on_token(tok, idx, cb_user) != 0) {
                res.stopped_callback = 1;
                break;
            }
            if (ngenerated >= params->max_tokens) break;
        }

        if (!res.stopped_callback && ngenerated < params->max_tokens) {
            id_last = next_tok;
            if (params->think_start_id >= 0 && id_last == params->think_start_id) {
                in_think = 1;
                think_start_pos = sess->n_cached + 1u;
            } else if (end_think_tok >= 0 && id_last == end_think_tok) {
                in_think = 0;
                body_start_pos = sess->n_cached + 1u;
            } else if (in_think && think_left > 0) think_left--;
            if (out_tokens && ngenerated < out_cap) out_tokens[ngenerated] = id_last;
            int idx = ngenerated++;
            committed_out++;
            sess->live_batch_rem = 0;
            if (params->stop_on_eos && is_eos_tok(params, id_last)) {
                res.stopped_eos = 1;
            } else if (on_token && on_token(id_last, idx, cb_user) != 0) {
                res.stopped_callback = 1;
            }
        } else if (committed_out < (int) n_commit) {
            (void) committed_out;
        }
    }

    if (use_mtp) {
        if (mtp_flush_deferred(sess->mtp) != 0) goto cleanup;
        if (sess->mtp->has_spec_kv0) {
            (void) qwen4_attention_state_truncate(sess->mtp->kv_cache, (size_t) sess->mtp->pos);
            sess->mtp->has_spec_kv0 = 0;
        }
    }
    res.decode_ms = spec_now_ms() - t_decode_start;
    res.decode_cpu_ms = spec_cpu_ms() - c_decode_start;
    res.generated_tokens = ngenerated;
    res.decode_tokens = ngenerated > 1 ? (ngenerated - 1) : 0;

    if (params->use_prefix_cache && sess->n_cached > 0) {
        /* Reasoning-aware checkpoint eviction & lineage update at finish (`vllm#75697` / RFC #75847):
         *   - Always refresh `req_prompt_slot` (`stamp = ++ckpt_clock`) so decode duration never ages it out.
         *   - Save `out_slot` (`CKPT_ROLE_OUTPUT`) and prioritize `lineage_base_slot`, `req_prompt_slot`,
         *     `lineage_prev_out_slot`, and `out_slot` according to `params->reasoning_reuse` and
         *     whether the last 8 generated tokens contain a `tool_call_end_ids` marker! */
        int tail_gen[8];
        int n_tail_gen = 0;
        if (ngenerated == 1) {
            tail_gen[n_tail_gen++] = id_last;
        } else if (sess->n_cached > n_prompt) {
            /* `sess->tokens[n_prompt .. sess->n_cached - 1]` + final `id_last` holds exact output! */
            size_t committed_gen = sess->n_cached - n_prompt;
            int tmp_all[10];
            size_t start_off = committed_gen > 7u ? (committed_gen - 7u) : 0u;
            for (size_t g = start_off; g < committed_gen && n_tail_gen < 7; g++) {
                tmp_all[n_tail_gen++] = sess->tokens[n_prompt + g];
            }
            if (!res.stopped_callback && n_tail_gen < 8) {
                tmp_all[n_tail_gen++] = id_last;
            }
            memcpy(tail_gen, tmp_all, (size_t) n_tail_gen * sizeof(int));
        }

        int ends_in_tool = 0;
        if (params->n_tool_call_end_ids < 0) {
            ends_in_tool = 1; /* forced tool call carries no end marker */
        } else if (params->n_tool_call_end_ids > 0) {
            for (int t = 0; t < n_tail_gen; t++) {
                for (int m = 0; m < params->n_tool_call_end_ids && m < 4; m++) {
                    if (tail_gen[t] == params->tool_call_end_ids[m]) {
                        ends_in_tool = 1;
                        break;
                    }
                }
                if (ends_in_tool) break;
            }
        }

        if (req_prompt_slot >= 0 && sess->ckpts[req_prompt_slot] && sess->ckpts[req_prompt_slot]->valid) {
            sess->ckpt_stamp[req_prompt_slot] = ++sess->ckpt_clock;
        }

        int out_prio = 1;
        if (params->reasoning_reuse == QWEN4_REASONING_REUSE_NEVER) {
            out_prio = 0; /* output never replayed -> deprioritize immediately */
        } else if (params->reasoning_reuse == QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP) {
            if (sess->lineage_base_slot >= 0 && sess->ckpts[sess->lineage_base_slot] &&
                sess->ckpts[sess->lineage_base_slot]->valid) {
                sess->ckpts[sess->lineage_base_slot]->priority = 2; /* pin tool-loop base! */
                sess->ckpt_stamp[sess->lineage_base_slot] = ++sess->ckpt_clock;
            }
            if (ends_in_tool) {
                out_prio = 1; /* keep tool-call output in normal LRU for upcoming tool result */
                if (req_prompt_slot >= 0 && req_prompt_slot != sess->lineage_base_slot &&
                    sess->ckpts[req_prompt_slot] && sess->ckpts[req_prompt_slot]->valid) {
                    sess->ckpts[req_prompt_slot]->priority = 0;
                }
            } else {
                /* Final answer -> next user turn drops all tool-loop reasoning and resumes at base! */
                out_prio = 0;
                if (req_prompt_slot >= 0 && req_prompt_slot != sess->lineage_base_slot &&
                    sess->ckpts[req_prompt_slot] && sess->ckpts[req_prompt_slot]->valid) {
                    sess->ckpts[req_prompt_slot]->priority = 0;
                }
                if (sess->lineage_prev_out_slot >= 0 &&
                    sess->ckpts[sess->lineage_prev_out_slot] &&
                    sess->ckpts[sess->lineage_prev_out_slot]->valid) {
                    sess->ckpts[sess->lineage_prev_out_slot]->priority = 0;
                }
            }
        }

        int out_slot = session_save_checkpoint_ex(sess, CKPT_ROLE_OUTPUT, out_prio);
        sess->lineage_prev_out_slot = out_slot;

        /* Record `prompt + output` token sequence for next request's continuation check */
        size_t full_len = sess->n_cached;
        if (full_len + 1u <= sess->capacity) {
            memcpy(sess->lineage_full_tokens, sess->tokens, full_len * sizeof(int));
            if (!res.stopped_callback && ngenerated >= 1) {
                sess->lineage_full_tokens[full_len++] = id_last;
            }
            sess->lineage_full_len = full_len;
        }
    }

    uint64_t eng_h1 = 0, eng_m1 = 0;
    forward_pass_engram_stats(sess->engine, &eng_h1, &eng_m1);
    res.engram_hits_delta   = eng_h1 - eng_h0;
    res.engram_misses_delta = eng_m1 - eng_m0;
    if (QWEN4_N_BLOCKS > 1 && sess->engine->blocks[1].ple.owned_ple_file) {
        ple_reclaim_external_pages(&sess->engine->blocks[1].ple);
    }
    if (npu) {
        uint64_t npu_m1 = npu->completed_gate_jobs + npu->completed_up_jobs + npu->completed_down_jobs;
        res.npu_dense_jobs_delta  = npu->completed_dense_jobs - npu_d0;
        res.npu_moe_jobs_delta    = npu_m1 - npu_m0;
        res.npu_routed_rows_delta = npu->routed_npu_rows - npu_r0;
        res.cpu_routed_rows_delta = npu->routed_cpu_rows - cpu_r0;
    }

    sess->total_requests++;
    sess->total_prompt_tokens    += res.prompt_tokens;
    sess->total_cached_tokens    += res.cached_tokens;
    sess->total_generated_tokens += (uint64_t) res.generated_tokens;
    sess->total_ngram_offered    += res.ngram_offered;
    sess->total_ngram_accepted   += res.ngram_accepted;
    sess->total_mtp_offered      += res.mtp_offered;
    sess->total_mtp_accepted     += res.mtp_accepted;

    if (result) *result = res;
    rc = 0;

cleanup:
    sess->engine->vis_spans   = NULL;
    sess->engine->n_vis_spans = 0;
    if (sess->mtp) {
        sess->mtp->vis_spans   = NULL;
        sess->mtp->n_vis_spans = 0;
    }
    if (rc != 0 || (n_vis_spans && !vis_hash)) qwen4_session_reset(sess);
    return rc;
}
