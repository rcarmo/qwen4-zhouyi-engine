/* Private x86_64 implementation; included by the shared module. */
#pragma once

#include <immintrin.h>
#include "quant_simd.h"
#define SPEC_AVX2 __attribute__((target("avx2,fma")))
static SPEC_AVX2 inline float spec_max_logit_avx2(const float *logits, int n) {
    __m256 m0 = _mm256_loadu_ps(logits);
    __m256 m1 = m0, m2 = m0, m3 = m0;
    int i = 8;
    for (; i + 31 < n; i += 32) {
        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(logits + i + 0));
        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(logits + i + 8));
        m2 = _mm256_max_ps(m2, _mm256_loadu_ps(logits + i + 16));
        m3 = _mm256_max_ps(m3, _mm256_loadu_ps(logits + i + 24));
    }
    m0 = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    __m128 hi = _mm256_extractf128_ps(m0, 1);
    __m128 lo = _mm256_castps256_ps128(m0);
    __m128 v = _mm_max_ps(lo, hi);
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    v = _mm_max_ss(v, _mm_shuffle_ps(v, v, 1));
    float best = _mm_cvtss_f32(v);
    for (; i < n; i++)
        if (logits[i] > best) best = logits[i];
    return best;
}

static SPEC_AVX2 inline int spec_argmax_avx2(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    __m256 vb = _mm256_set1_ps(best_v);
    int i = 1;
    for (; i < n && (i & 7) != 0; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
            vb = _mm256_set1_ps(best_v);
        }
    }
    for (; i + 31 < n; i += 32) {
        __m256 v0 = _mm256_loadu_ps(logits + i + 0);
        __m256 v1 = _mm256_loadu_ps(logits + i + 8);
        __m256 v2 = _mm256_loadu_ps(logits + i + 16);
        __m256 v3 = _mm256_loadu_ps(logits + i + 24);
        __m256 m01 = _mm256_max_ps(v0, v1);
        __m256 m23 = _mm256_max_ps(v2, v3);
        int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_max_ps(m01, m23), vb, _CMP_GT_OQ));
        if (__builtin_expect(msk != 0, 0)) {
            for (int k = 0; k < 32; k++) {
                float x = logits[i + k];
                if (x > best_v) {
                    best_v = x;
                    best = i + k;
                }
            }
            vb = _mm256_set1_ps(best_v);
        }
    }
    for (; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static SPEC_AVX2 inline int spec_topk_scan_avx2(const float *logits, int vocab_size, int K, float min_logit,
                                                tok_cand_t *top) {
    int n = 0;
    float floor_l = min_logit;
    int i = 0;
    for (; i < vocab_size && n < K; i++) {
        float v = logits[i];
        if (v < floor_l) continue;
        int pos = n++;
        while (pos > 0 && v > top[pos - 1].logit) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos].id = i;
        top[pos].logit = v;
        top[pos].prob = 0.0f;
        if (n == K) floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
    }
    __m256 vfl = _mm256_set1_ps(floor_l);
    for (; i + 7 < vocab_size; i += 8) {
        __m256 v8 = _mm256_loadu_ps(logits + i);
        int msk = _mm256_movemask_ps(_mm256_cmp_ps(v8, vfl, _CMP_GT_OQ));
        if (__builtin_expect(msk != 0, 0)) {
            while (msk) {
                int lane = __builtin_ctz((unsigned)msk);
                msk &= msk - 1;
                float v = logits[i + lane];
                if (v <= floor_l) continue;
                int pos = K - 1;
                while (pos > 0 && v > top[pos - 1].logit) {
                    top[pos] = top[pos - 1];
                    pos--;
                }
                top[pos].id = i + lane;
                top[pos].logit = v;
                top[pos].prob = 0.0f;
                floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
            }
            vfl = _mm256_set1_ps(floor_l);
        }
    }
    for (; i < vocab_size; i++) {
        float v = logits[i];
        if (v <= floor_l) continue;
        int pos = K - 1;
        while (pos > 0 && v > top[pos - 1].logit) {
            top[pos] = top[pos - 1];
            pos--;
        }
        top[pos].id = i;
        top[pos].logit = v;
        top[pos].prob = 0.0f;
        floor_l = top[K - 1].logit > min_logit ? top[K - 1].logit : min_logit;
    }
    return n;
}

static SPEC_AVX2 inline void spec_rms_norm_copy_avx2(const float *x, const float *gamma, size_t n, float eps,
                                                     float *out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 31u < n; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0u);
        __m256 v1 = _mm256_loadu_ps(x + i + 8u);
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
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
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

static inline int x86_argmax(const float *x, int n) {
    if (n >= 32 && qwen4_x86_get_kernels()->has_avx2) return spec_argmax_avx2(x, n);
    return cpu_spec_argmax(x, n);
}

#define cpu_spec_argmax x86_argmax
static inline float x86_max_logit(const float *x, int n) {
    if (n >= 32 && qwen4_x86_get_kernels()->has_avx2) return spec_max_logit_avx2(x, n);
    return cpu_spec_max_logit(x, n);
}

#define cpu_spec_max_logit x86_max_logit
static inline void x86_norm_copy(const float *x, const float *gamma, size_t n, float eps, float *out, int fast) {
    if (qwen4_x86_get_kernels()->has_avx2)
        spec_rms_norm_copy_avx2(x, gamma, n, eps, out);
    else
        cpu_rms_norm_copy(x, gamma, n, eps, out, fast);
}

#define cpu_rms_norm_copy x86_norm_copy
static inline int cpu_spec_madd(float *dst, const float *src, float w) {
    if (qwen4_x86_get_kernels()->has_avx2) return spec_madd_check_2048_avx2(dst, src, w);
    return cpu_madd_check_2048(dst, src, w);
}

static inline int cpu_scan_candidates(const float *logits, int vocab_size, int K, float min_logit,
                                      tok_cand_t *top) {
    if (vocab_size >= 32 && qwen4_x86_get_kernels()->has_avx2)
        return spec_topk_scan_avx2(logits, vocab_size, K, min_logit, top);
    int ids[256];
    float scores[256];
    int n = cpu_spec_topk_scan(logits, vocab_size, K, min_logit, ids, scores);
    for (int i = 0; i < n; ++i) top[i] = (tok_cand_t){.id = ids[i], .logit = scores[i]};
    return n;
}
