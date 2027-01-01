/* Private x86_64 implementation; included by the shared module. */
#pragma once

#include <immintrin.h>
#include "quant_simd.h"
#include "wy_crossover_probe.h"
#define LAYERS_AVX2 __attribute__((target("avx2,f16c,fma")))
static LAYERS_AVX2 inline float hsum256_ps(__m256 v) {
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}

/* Simultaneous 4-vector horizontal reduction with ZERO microcoded vhaddps instructions,
 * preserving exact `((a+b)+(c+d))` pairwise rounding order of `hsum256_ps` (0-ULP bit-exact)! */
static LAYERS_AVX2 inline __m128 hsum4x256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    __m128 l1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    __m128 l2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    __m128 l3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
    __m128 t0 = _mm_unpacklo_ps(l0, l1);
    __m128 t1 = _mm_unpacklo_ps(l2, l3);
    __m128 t2 = _mm_unpackhi_ps(l0, l1);
    __m128 t3 = _mm_unpackhi_ps(l2, l3);
    __m128 c0 = _mm_movelh_ps(t0, t1);
    __m128 c1 = _mm_movehl_ps(t1, t0);
    __m128 c2 = _mm_movelh_ps(t2, t3);
    __m128 c3 = _mm_movehl_ps(t3, t2);
    return _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3));
}

static LAYERS_AVX2 inline __m256 layers_exp256_ps(__m256 x) {
    const __m256 x_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 x_lo = _mm256_set1_ps(-87.336544750402f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p5 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p4 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p3 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p2 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p1 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p0 = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 orig = x;
    x = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, c2, _mm256_fnmadd_ps(fx, c1, x));
    __m256 y = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
    return _mm256_andnot_ps(_mm256_cmp_ps(orig, x_lo, _CMP_LT_OQ), y);
}

static LAYERS_AVX2 inline void rms_norm_128_x86(float *x, const float *gamma, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(s0, s1)) * (1.0f / 128.0f) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < 128; i += 8) {
        _mm256_storeu_ps(x + i,
                         _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(gamma + i)));
    }
}

static LAYERS_AVX2 inline void rms_norm_256_x86(float *x, const float *gamma, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0), v1 = _mm256_loadu_ps(x + i + 8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16), v3 = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    float inv =
        1.0f /
        sqrtf(hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))) * (1.0f / 256.0f) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(x + i,
                         _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(gamma + i)));
    }
}

static LAYERS_AVX2 inline int scale_check_2048_x86(float *y, float g) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    __m256 vg = _mm256_set1_ps(g);
    for (int d = 0; d < QWEN4_N_EMBD; d += 16) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(y + d + 0), vg);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(y + d + 8), vg);
        _mm256_storeu_ps(y + d + 0, v0);
        _mm256_storeu_ps(y + d + 8, v1);
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}

static LAYERS_AVX2 inline void mul512_inplace_x86(float *a, const float *b) {
    for (int d = 0; d < QWEN4_FFN_EXP; d += 16) {
        _mm256_storeu_ps(a + d + 0, _mm256_mul_ps(_mm256_loadu_ps(a + d + 0), _mm256_loadu_ps(b + d + 0)));
        _mm256_storeu_ps(a + d + 8, _mm256_mul_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8)));
    }
}

static LAYERS_AVX2 inline void mul128_inplace_x86(float *a, const float *b) {
    for (int i = 0; i < 128; i += 16) {
        _mm256_storeu_ps(a + i + 0, _mm256_mul_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0)));
        _mm256_storeu_ps(a + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
}

static LAYERS_AVX2 inline void ssm_gates_betas_32_x86(const float *ba_t, const float *dt_bias, const float *ssm_a,
                                                      float *betas_t, float *gates_t, qwen4_vec_act_fn sig_fn) {
    sig_fn(betas_t, ba_t, QWEN4_SSM_V_HEADS);
    float sp[QWEN4_SSM_V_HEADS];
    for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
        float x = ba_t[QWEN4_SSM_V_HEADS + h] + dt_bias[h];
        sp[h] = x > 20.0f ? x : log1pf(expf(x));
    }
    for (int h = 0; h < QWEN4_SSM_V_HEADS; h += 8) {
        __m256 va = _mm256_loadu_ps(ssm_a + h);
        __m256 vs = _mm256_loadu_ps(sp + h);
        _mm256_storeu_ps(gates_t + h, layers_exp256_ps(_mm256_mul_ps(va, vs)));
    }
}

static LAYERS_AVX2 inline float qsa_exp_sum_scale_x86(float *row, int n, float max_val) {
    __m256 vm = _mm256_set1_ps(max_val);
    __m256 vs = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < n; j += 8) {
        __m256 e = layers_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vm));
        _mm256_storeu_ps(row + j, e);
        vs = _mm256_add_ps(vs, e);
    }
    float denom = hsum256_ps(vs);
    for (; j < n; j++) {
        float e = expf(row[j] - max_val);
        row[j] = e;
        denom += e;
    }
    return denom;
}

static LAYERS_AVX2 inline void qsa_mul256_x86(float *dst, const float *a, const float *b) {
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
        _mm256_storeu_ps(dst + d + 0, _mm256_mul_ps(_mm256_loadu_ps(a + d + 0), _mm256_loadu_ps(b + d + 0)));
        _mm256_storeu_ps(dst + d + 8, _mm256_mul_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8)));
    }
}

/* The vector reduction reorders additions. Keep the reference order for
 * ordinary CIX inference, including snapshots and speculative replay. */
static inline int gdn_fast_recurrence_x86(void) {
    return qwen4_compact_hc_enabled() && qwen4_x86_get_kernels()->has_avx2;
}

static LAYERS_AVX2 inline float gdn_scale_dot_cow_x86(float *dst_row, const float *src_row, const float *other,
                                                      float scale) {
    __m256 vs = _mm256_set1_ps(scale);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 0), vs);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 8), vs);
        __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 16), vs);
        __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 24), vs);
        _mm256_storeu_ps(dst_row + i + 0, v0);
        _mm256_storeu_ps(dst_row + i + 8, v1);
        _mm256_storeu_ps(dst_row + i + 16, v2);
        _mm256_storeu_ps(dst_row + i + 24, v3);
        a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(other + i + 0), a0);
        a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(other + i + 8), a1);
        a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(other + i + 16), a2);
        a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(other + i + 24), a3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static LAYERS_AVX2 inline float gdn_mad_dot_x86(float *row, const float *other, float scale, const float *query) {
    __m256 vs = _mm256_set1_ps(scale);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        __m256 v0 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 0), vs, _mm256_loadu_ps(row + i + 0));
        __m256 v1 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 8), vs, _mm256_loadu_ps(row + i + 8));
        __m256 v2 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 16), vs, _mm256_loadu_ps(row + i + 16));
        __m256 v3 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 24), vs, _mm256_loadu_ps(row + i + 24));
        _mm256_storeu_ps(row + i + 0, v0);
        _mm256_storeu_ps(row + i + 8, v1);
        _mm256_storeu_ps(row + i + 16, v2);
        _mm256_storeu_ps(row + i + 24, v3);
        a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(query + i + 0), a0);
        a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(query + i + 8), a1);
        a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(query + i + 16), a2);
        a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(query + i + 24), a3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static LAYERS_AVX2 inline float dot128_f32_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(b + i + 8), _mm256_loadu_ps(a + i + 8), s1);
    }
    return hsum256_ps(_mm256_add_ps(s0, s1));
}

/* Exact IEEE-754 left-to-right `((w0*s0 + w1*s1) + w2*s2) + w3*s3` 128-channel causal conv1d */
static LAYERS_AVX2 inline void ssm_conv1d_128_x86(float *dst, const float *s0, const float *s1, const float *s2,
                                                  const float *s3, const float *w0, const float *w1,
                                                  const float *w2, const float *w3) {
    for (int d = 0; d < 128; d += 8) {
        __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w0 + d), _mm256_loadu_ps(s0 + d));
        __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(w1 + d), _mm256_loadu_ps(s1 + d));
        __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(w2 + d), _mm256_loadu_ps(s2 + d));
        __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(w3 + d), _mm256_loadu_ps(s3 + d));
        _mm256_storeu_ps(dst + d, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), p2), p3));
    }
}

static LAYERS_AVX2 inline void ple_conv1d_8192_x86(float *dst, const float *s0, const float *s1, const float *s2,
                                                   const float *s3, const float *w0, const float *w1,
                                                   const float *w2, const float *w3) {
    for (int c = 0; c < QWEN4_HC_DIM; c += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(w0 + c), _mm256_loadu_ps(s0 + c));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), _mm256_loadu_ps(s1 + c), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), _mm256_loadu_ps(s2 + c), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), _mm256_loadu_ps(s3 + c), acc);
        _mm256_storeu_ps(dst + c, acc);
    }
}

static LAYERS_AVX2 inline void ssm_l2norm_128_x86(float *dst, float eps) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < 128; d += 16) {
        __m256 v0 = _mm256_loadu_ps(dst + d + 0);
        __m256 v1 = _mm256_loadu_ps(dst + d + 8);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(a0, a1)) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int d = 0; d < 128; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vinv));
    }
}

static LAYERS_AVX2 inline float sum_sq_2048_x86(const float *x) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16);
        __m256 v3 = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static LAYERS_AVX2 inline float dot2048_f32_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static LAYERS_AVX2 inline void gdn_stream128_x86(float *dst, const float *src) {
    for (int i = 0; i < 128; i += 32) {
        _mm256_stream_ps(dst + i + 0, _mm256_load_ps(src + i + 0));
        _mm256_stream_ps(dst + i + 8, _mm256_load_ps(src + i + 8));
        _mm256_stream_ps(dst + i + 16, _mm256_load_ps(src + i + 16));
        _mm256_stream_ps(dst + i + 24, _mm256_load_ps(src + i + 24));
    }
}

/* Spill-free 2-pass (2x4 + 2x4) WY GEMM: uses <=14 of 16 YMM registers (eliminates 8-YMM stack spill!)
 * while preserving `hsum256_ps` reduction order for exact `vllm#75424` WY-vs-sequential parity! */
static LAYERS_AVX2 inline void wy_gemm_4x4_x86(const float *s0, const float *s1, const float *s2, const float *s3,
                                               const float *k0, const float *k1, const float *k2, const float *k3,
                                               float *out_r0, float *out_r1, float *out_r2, float *out_r3) {
    {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(),
               c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(),
               c13 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            __m256 sv0 = _mm256_loadu_ps(s0 + i), sv1 = _mm256_loadu_ps(s1 + i);
            __m256 sv2 = _mm256_loadu_ps(s2 + i), sv3 = _mm256_loadu_ps(s3 + i);
            __m256 kv0 = _mm256_loadu_ps(k0 + i), kv1 = _mm256_loadu_ps(k1 + i);
            c00 = _mm256_fmadd_ps(sv0, kv0, c00);
            c01 = _mm256_fmadd_ps(sv1, kv0, c01);
            c02 = _mm256_fmadd_ps(sv2, kv0, c02);
            c03 = _mm256_fmadd_ps(sv3, kv0, c03);
            c10 = _mm256_fmadd_ps(sv0, kv1, c10);
            c11 = _mm256_fmadd_ps(sv1, kv1, c11);
            c12 = _mm256_fmadd_ps(sv2, kv1, c12);
            c13 = _mm256_fmadd_ps(sv3, kv1, c13);
        }
        _mm_storeu_ps(out_r0, hsum4x256_ps(c00, c01, c02, c03));
        _mm_storeu_ps(out_r1, hsum4x256_ps(c10, c11, c12, c13));
    }
    {
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(),
               c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(),
               c33 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            __m256 sv0 = _mm256_loadu_ps(s0 + i), sv1 = _mm256_loadu_ps(s1 + i);
            __m256 sv2 = _mm256_loadu_ps(s2 + i), sv3 = _mm256_loadu_ps(s3 + i);
            __m256 kv2 = _mm256_loadu_ps(k2 + i), kv3 = _mm256_loadu_ps(k3 + i);
            c20 = _mm256_fmadd_ps(sv0, kv2, c20);
            c21 = _mm256_fmadd_ps(sv1, kv2, c21);
            c22 = _mm256_fmadd_ps(sv2, kv2, c22);
            c23 = _mm256_fmadd_ps(sv3, kv2, c23);
            c30 = _mm256_fmadd_ps(sv0, kv3, c30);
            c31 = _mm256_fmadd_ps(sv1, kv3, c31);
            c32 = _mm256_fmadd_ps(sv2, kv3, c32);
            c33 = _mm256_fmadd_ps(sv3, kv3, c33);
        }
        _mm_storeu_ps(out_r2, hsum4x256_ps(c20, c21, c22, c23));
        _mm_storeu_ps(out_r3, hsum4x256_ps(c30, c31, c32, c33));
    }
}

static LAYERS_AVX2 inline void wy_rank_b_update_x86(float *h_work, const float *s_prev, const float K_blk[64][128],
                                                    const float Delta[64][128], int B, int j, float eg_end) {
    __m256 veg = _mm256_set1_ps(eg_end);
    for (int i = 0; i < 128; i += 16) {
        __m256 s00 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 0) * 128u + i + 0));
        __m256 s01 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 0) * 128u + i + 8));
        __m256 s10 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 1) * 128u + i + 0));
        __m256 s11 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 1) * 128u + i + 8));
        __m256 s20 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 2) * 128u + i + 0));
        __m256 s21 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 2) * 128u + i + 8));
        __m256 s30 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 3) * 128u + i + 0));
        __m256 s31 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 3) * 128u + i + 8));
        for (int r = 0; r < B; r++) {
            __m256 k0 = _mm256_loadu_ps(K_blk[r] + i + 0), k1 = _mm256_loadu_ps(K_blk[r] + i + 8);
            __m256 d0 = _mm256_set1_ps(Delta[r][j + 0]), d1 = _mm256_set1_ps(Delta[r][j + 1]);
            __m256 d2 = _mm256_set1_ps(Delta[r][j + 2]), d3 = _mm256_set1_ps(Delta[r][j + 3]);
            s00 = _mm256_fmadd_ps(k0, d0, s00);
            s01 = _mm256_fmadd_ps(k1, d0, s01);
            s10 = _mm256_fmadd_ps(k0, d1, s10);
            s11 = _mm256_fmadd_ps(k1, d1, s11);
            s20 = _mm256_fmadd_ps(k0, d2, s20);
            s21 = _mm256_fmadd_ps(k1, d2, s21);
            s30 = _mm256_fmadd_ps(k0, d3, s30);
            s31 = _mm256_fmadd_ps(k1, d3, s31);
        }
        _mm256_storeu_ps(h_work + (size_t)(j + 0) * 128u + i + 0, s00);
        _mm256_storeu_ps(h_work + (size_t)(j + 0) * 128u + i + 8, s01);
        _mm256_storeu_ps(h_work + (size_t)(j + 1) * 128u + i + 0, s10);
        _mm256_storeu_ps(h_work + (size_t)(j + 1) * 128u + i + 8, s11);
        _mm256_storeu_ps(h_work + (size_t)(j + 2) * 128u + i + 0, s20);
        _mm256_storeu_ps(h_work + (size_t)(j + 2) * 128u + i + 8, s21);
        _mm256_storeu_ps(h_work + (size_t)(j + 3) * 128u + i + 0, s30);
        _mm256_storeu_ps(h_work + (size_t)(j + 3) * 128u + i + 8, s31);
    }
}

static LAYERS_AVX2 inline void kv_store_512_x86(uint16_t *dst, const float *src) {
    for (int d = 0; d < QWEN4_ATTN_KV_WIDTH; d += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(dst + d), h);
    }
}

static LAYERS_AVX2 inline float qsa_dot_256_f16_x86(const float *q, const uint16_t *k) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
        __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0)));
        __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 0), kv0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), kv1, a1);
    }
    return hsum256_ps(_mm256_add_ps(a0, a1));
}

static LAYERS_AVX2 inline void qsa_dot8_256_f16_x86(const float *qg, const uint16_t *k, float scale,
                                                    float out8[8]) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps(), s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 0 * 512 + d), kv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 1 * 512 + d), kv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 2 * 512 + d), kv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 3 * 512 + d), kv, s3);
        s4 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 4 * 512 + d), kv, s4);
        s5 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 5 * 512 + d), kv, s5);
        s6 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 6 * 512 + d), kv, s6);
        s7 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 7 * 512 + d), kv, s7);
    }
    __m128 vsc = _mm_set1_ps(scale);
    _mm_storeu_ps(out8 + 0, _mm_mul_ps(hsum4x256_ps(s0, s1, s2, s3), vsc));
    _mm_storeu_ps(out8 + 4, _mm_mul_ps(hsum4x256_ps(s4, s5, s6, s7), vsc));
}

static LAYERS_AVX2 inline void gdn_mad_only_x86(float *row, const float *other, float scale) {
    __m256 vs = _mm256_set1_ps(scale);
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        _mm256_storeu_ps(row + i + 0,
                         _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 0), vs, _mm256_loadu_ps(row + i + 0)));
        _mm256_storeu_ps(row + i + 8,
                         _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 8), vs, _mm256_loadu_ps(row + i + 8)));
        _mm256_storeu_ps(row + i + 16,
                         _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 16), vs, _mm256_loadu_ps(row + i + 16)));
        _mm256_storeu_ps(row + i + 24,
                         _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 24), vs, _mm256_loadu_ps(row + i + 24)));
    }
}

static LAYERS_AVX2 inline void wy_delta_row_x86(float Delta[64][128], const float *v_row, const float *p_row,
                                                const float *l_row, int b, float bt, float eg) {
    __m256 vbt = _mm256_set1_ps(bt), veg = _mm256_set1_ps(eg);
    for (int j = 0; j < 128; j += 64) {
        __m256 d0 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 0), _mm256_loadu_ps(v_row + j + 0)));
        __m256 d1 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 8), _mm256_loadu_ps(v_row + j + 8)));
        __m256 d2 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 16), _mm256_loadu_ps(v_row + j + 16)));
        __m256 d3 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 24), _mm256_loadu_ps(v_row + j + 24)));
        __m256 d4 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 32), _mm256_loadu_ps(v_row + j + 32)));
        __m256 d5 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 40), _mm256_loadu_ps(v_row + j + 40)));
        __m256 d6 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 48), _mm256_loadu_ps(v_row + j + 48)));
        __m256 d7 = _mm256_mul_ps(
            vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 56), _mm256_loadu_ps(v_row + j + 56)));
        for (int r = 0; r < b; r++) {
            __m256 vlr = _mm256_set1_ps(l_row[r]);
            const float *dr = Delta[r] + j;
            d0 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 0), vlr, d0);
            d1 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 8), vlr, d1);
            d2 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 16), vlr, d2);
            d3 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 24), vlr, d3);
            d4 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 32), vlr, d4);
            d5 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 40), vlr, d5);
            d6 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 48), vlr, d6);
            d7 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 56), vlr, d7);
        }
        _mm256_storeu_ps(Delta[b] + j + 0, d0);
        _mm256_storeu_ps(Delta[b] + j + 8, d1);
        _mm256_storeu_ps(Delta[b] + j + 16, d2);
        _mm256_storeu_ps(Delta[b] + j + 24, d3);
        _mm256_storeu_ps(Delta[b] + j + 32, d4);
        _mm256_storeu_ps(Delta[b] + j + 40, d5);
        _mm256_storeu_ps(Delta[b] + j + 48, d6);
        _mm256_storeu_ps(Delta[b] + j + 56, d7);
    }
}

static LAYERS_AVX2 inline void wy_core_row_x86(float *core_ht, const float *p_row, const float Delta[64][128],
                                               const float *m_row, int b, float eg, float inv_sqrt_dim) {
    __m256 veg = _mm256_set1_ps(eg), vis = _mm256_set1_ps(inv_sqrt_dim);
    for (int j = 0; j < 128; j += 64) {
        __m256 o0 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 0));
        __m256 o1 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 8));
        __m256 o2 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 16));
        __m256 o3 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 24));
        __m256 o4 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 32));
        __m256 o5 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 40));
        __m256 o6 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 48));
        __m256 o7 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 56));
        for (int r = 0; r <= b; r++) {
            __m256 vmr = _mm256_set1_ps(m_row[r]);
            const float *dr = Delta[r] + j;
            o0 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 0), vmr, o0);
            o1 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 8), vmr, o1);
            o2 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 16), vmr, o2);
            o3 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 24), vmr, o3);
            o4 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 32), vmr, o4);
            o5 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 40), vmr, o5);
            o6 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 48), vmr, o6);
            o7 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 56), vmr, o7);
        }
        _mm256_storeu_ps(core_ht + j + 0, _mm256_mul_ps(o0, vis));
        _mm256_storeu_ps(core_ht + j + 8, _mm256_mul_ps(o1, vis));
        _mm256_storeu_ps(core_ht + j + 16, _mm256_mul_ps(o2, vis));
        _mm256_storeu_ps(core_ht + j + 24, _mm256_mul_ps(o3, vis));
        _mm256_storeu_ps(core_ht + j + 32, _mm256_mul_ps(o4, vis));
        _mm256_storeu_ps(core_ht + j + 40, _mm256_mul_ps(o5, vis));
        _mm256_storeu_ps(core_ht + j + 48, _mm256_mul_ps(o6, vis));
        _mm256_storeu_ps(core_ht + j + 56, _mm256_mul_ps(o7, vis));
    }
}

static LAYERS_AVX2 inline void wy_scale_delta_128_x86(float *row, float ds) {
    __m256 vds = _mm256_set1_ps(ds);
    for (int j = 0; j < 128; j += 32) {
        _mm256_storeu_ps(row + j + 0, _mm256_mul_ps(_mm256_loadu_ps(row + j + 0), vds));
        _mm256_storeu_ps(row + j + 8, _mm256_mul_ps(_mm256_loadu_ps(row + j + 8), vds));
        _mm256_storeu_ps(row + j + 16, _mm256_mul_ps(_mm256_loadu_ps(row + j + 16), vds));
        _mm256_storeu_ps(row + j + 24, _mm256_mul_ps(_mm256_loadu_ps(row + j + 24), vds));
    }
}

static LAYERS_AVX2 inline void rope_apply_tables_32_x86(float *x, const float cos_tab[32],
                                                        const float sin_tab[32]) {
    for (int i = 0; i < 32; i += 8) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + 32 + i);
        __m256 vc = _mm256_loadu_ps(cos_tab + i);
        __m256 vs = _mm256_loadu_ps(sin_tab + i);
        _mm256_storeu_ps(x + i, _mm256_sub_ps(_mm256_mul_ps(x0, vc), _mm256_mul_ps(x1, vs)));
        _mm256_storeu_ps(x + 32 + i, _mm256_add_ps(_mm256_mul_ps(x0, vs), _mm256_mul_ps(x1, vc)));
    }
}

static LAYERS_AVX2 inline int hc_combine_tok_x86(const float *b, const float w[4], float *tok_st) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad_b = _mm256_setzero_si256();
    __m256 w0 = _mm256_set1_ps(w[0]), w1 = _mm256_set1_ps(w[1]);
    __m256 w2 = _mm256_set1_ps(w[2]), w3 = _mm256_set1_ps(w[3]);
    float *s0 = tok_st + 0 * QWEN4_N_EMBD, *s1 = tok_st + 1 * QWEN4_N_EMBD;
    float *s2 = tok_st + 2 * QWEN4_N_EMBD, *s3 = tok_st + 3 * QWEN4_N_EMBD;
    for (int i = 0; i < QWEN4_N_EMBD; i += 8) {
        __m256 vb = _mm256_loadu_ps(b + i);
        bad_b = _mm256_or_si256(bad_b,
                                _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vb), exp_mask), exp_mask));
        _mm256_storeu_ps(s0 + i, _mm256_add_ps(_mm256_loadu_ps(s0 + i), _mm256_mul_ps(w0, vb)));
        _mm256_storeu_ps(s1 + i, _mm256_add_ps(_mm256_loadu_ps(s1 + i), _mm256_mul_ps(w1, vb)));
        _mm256_storeu_ps(s2 + i, _mm256_add_ps(_mm256_loadu_ps(s2 + i), _mm256_mul_ps(w2, vb)));
        _mm256_storeu_ps(s3 + i, _mm256_add_ps(_mm256_loadu_ps(s3 + i), _mm256_mul_ps(w3, vb)));
    }
    return _mm256_testz_si256(bad_b, bad_b) ? 0 : 1;
}

static LAYERS_AVX2 inline void rms_scale_2048_x86(const float *st, const float *gm, float inv_rms, float *dst) {
    __m256 vinv = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < QWEN4_N_EMBD; i += 16) {
        __m256 x0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 0), vinv), _mm256_loadu_ps(gm + i + 0));
        __m256 x1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 8), vinv), _mm256_loadu_ps(gm + i + 8));
        _mm256_storeu_ps(dst + i + 0, x0);
        _mm256_storeu_ps(dst + i + 8, x1);
    }
}

/* Fused single-pass RMSNorm + SmoothQuant (`onm`) + bit-exact `Q8_0` quantisation over 2,048 floats:
 * eliminates the `2.68 GB/pass` `qsrc[2048]` stack array and 3 extra L1 read/write passes per stream! */
static LAYERS_AVX2 inline void hc_rms_smooth_q8_2048_x86(const float *st, const float *gm, const float *onm,
                                                         float inv_rms, float *dst, uint8_t *qdst) {
    const __m256 vinv = _mm256_set1_ps(inv_rms);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half_pred = _mm256_castsi256_ps(_mm256_set1_epi32(0x3effffff));
    for (size_t b = 0; b < 64u; b++) {
        const size_t i = b * 32u;
        __m256 d0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 0), vinv), _mm256_loadu_ps(gm + i + 0));
        __m256 d1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 8), vinv), _mm256_loadu_ps(gm + i + 8));
        __m256 d2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 16), vinv), _mm256_loadu_ps(gm + i + 16));
        __m256 d3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 24), vinv), _mm256_loadu_ps(gm + i + 24));
        _mm256_storeu_ps(dst + i + 0, d0);
        _mm256_storeu_ps(dst + i + 8, d1);
        _mm256_storeu_ps(dst + i + 16, d2);
        _mm256_storeu_ps(dst + i + 24, d3);
        if (onm) {
            d0 = _mm256_mul_ps(d0, _mm256_loadu_ps(onm + i + 0));
            d1 = _mm256_mul_ps(d1, _mm256_loadu_ps(onm + i + 8));
            d2 = _mm256_mul_ps(d2, _mm256_loadu_ps(onm + i + 16));
            d3 = _mm256_mul_ps(d3, _mm256_loadu_ps(onm + i + 24));
        }
        __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, d0), _mm256_andnot_ps(sign_mask, d1));
        __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, d2), _mm256_andnot_ps(sign_mask, d3));
        __m256 mv = _mm256_max_ps(m0, m1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = q4k_f32_to_f16(d);
        memcpy(qdst + b * 34u, &dh, 2);
        __m256 vid = _mm256_set1_ps(id);
#define HC_ROUND_AWAY_8(SV)                                                                                       \
    ({                                                                                                            \
        __m256 sv_ = _mm256_mul_ps((SV), vid);                                                                    \
        __m256 av_ = _mm256_andnot_ps(sign_mask, sv_);                                                            \
        __m256 rv_ = _mm256_or_ps(_mm256_floor_ps(_mm256_add_ps(av_, half_pred)), _mm256_and_ps(sv_, sign_mask)); \
        _mm256_cvttps_epi32(rv_);                                                                                 \
    })
        __m256i q0 = HC_ROUND_AWAY_8(d0), q1 = HC_ROUND_AWAY_8(d1);
        __m256i q2 = HC_ROUND_AWAY_8(d2), q3 = HC_ROUND_AWAY_8(d3);
#undef HC_ROUND_AWAY_8
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
        _mm_storeu_si128((__m128i *)(qdst + b * 34u + 2u), _mm_packs_epi16(p0, p1));
        _mm_storeu_si128((__m128i *)(qdst + b * 34u + 18u), _mm_packs_epi16(p2, p3));
    }
}

static LAYERS_AVX2 inline void hc_up_accum8_x86(float (*acc8)[8], const float *xn_st, const float *sig8, size_t bt,
                                                size_t s, size_t i0) {
    const size_t s_off = s * QWEN4_N_EMBD + i0;
    for (size_t r = 0; r < bt; r++) {
        __m256 xs = _mm256_loadu_ps(xn_st + r * QWEN4_HC_DIM + s_off);
        __m256 sg = _mm256_loadu_ps(sig8 + r * 8u);
        _mm256_storeu_ps(acc8[r], _mm256_fmadd_ps(xs, sg, _mm256_loadu_ps(acc8[r])));
    }
}

static LAYERS_AVX2 inline int hc_up_store8_x86(float *mixed, float (*acc8)[8], size_t bt, size_t t0, size_t i0,
                                               float inv_hc) {
    const __m256 vinv = _mm256_set1_ps(inv_hc);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    for (size_t r = 0; r < bt; r++) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(acc8[r]), vinv);
        _mm256_storeu_ps(mixed + (t0 + r) * QWEN4_N_EMBD + i0, v);
        bad =
            _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}

static LAYERS_AVX2 inline void gdn_rmsnorm128_sigmoid_x86(float *core_ht, const float *gamma, const float *z_h,
                                                          float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m256 v0 = _mm256_loadu_ps(core_ht + i + 0);
        __m256 v1 = _mm256_loadu_ps(core_ht + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(s0, s1)) * (1.0f / 128.0f) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 nzero = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < 128; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(core_ht + i), vinv), _mm256_loadu_ps(gamma + i));
        __m256 nz = _mm256_xor_ps(_mm256_loadu_ps(z_h + i), nzero);
        __m256 sig = _mm256_div_ps(vone, _mm256_add_ps(vone, layers_exp256_ps(nz)));
        _mm256_storeu_ps(core_ht + i, _mm256_mul_ps(x, sig));
    }
}

static LAYERS_AVX2 inline void wy_decay_l_row_x86(float *D_row, float *L_row, const float *gamma_f,
                                                  const float *KK_row, int b, float bt, float gb) {
    const __m256 vgb = _mm256_set1_ps(gb);
    const __m256 vbt = _mm256_set1_ps(bt);
    int r = 0;
    for (; r + 7 < b; r += 8) {
        __m256 dg = _mm256_sub_ps(vgb, _mm256_loadu_ps(gamma_f + r));
        __m256 dec = layers_exp256_ps(dg);
        _mm256_storeu_ps(D_row + r, dec);
        _mm256_storeu_ps(L_row + r, _mm256_mul_ps(_mm256_mul_ps(vbt, dec), _mm256_loadu_ps(KK_row + r)));
    }
    for (; r < b; r++) {
        float dg = gb - gamma_f[r];
        float dec = dg < -88.0f ? 0.0f : expf(dg);
        D_row[r] = dec;
        L_row[r] = bt * dec * KK_row[r];
    }
}

static LAYERS_AVX2 inline void wy_kq_l_row_x86(float *L_row, const float *D_row, const float *KQ_row, int b) {
    int r = 0;
    for (; r + 7 <= b; r += 8) {
        _mm256_storeu_ps(L_row + r, _mm256_mul_ps(_mm256_loadu_ps(D_row + r), _mm256_loadu_ps(KQ_row + r)));
    }
    for (; r <= b; r++) L_row[r] = D_row[r] * KQ_row[r];
}

static LAYERS_AVX2 inline void qsa_acc8_v_256_f16_x86(const uint16_t *v_base, const int *sel, int j_len, int kh,
                                                      const float *scores, size_t score_stride,
                                                      float out_acc[8][QWEN4_ATTN_HEAD_DIM]) {
    /* Use a 16 KiB V tile alongside the 8 KiB output accumulator. */
    const size_t kh_off = (size_t)kh * QWEN4_ATTN_HEAD_DIM;
    const float *sc0 = scores + 0u * score_stride, *sc1 = scores + 1u * score_stride;
    const float *sc2 = scores + 2u * score_stride, *sc3 = scores + 3u * score_stride;
    const float *sc4 = scores + 4u * score_stride, *sc5 = scores + 5u * score_stride;
    const float *sc6 = scores + 6u * score_stride, *sc7 = scores + 7u * score_stride;
    memset(out_acc, 0, 8u * QWEN4_ATTN_HEAD_DIM * sizeof(float));
    float v_tile[16][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    for (int jb = 0; jb < j_len; jb += 16) {
        const int bk = (jb + 16 <= j_len) ? 16 : (j_len - jb);
        for (int j = 0; j < bk; j++) {
            const uint16_t *vp = v_base + (size_t)sel[jb + j] * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(v_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d))));
            }
        }
        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
            __m256 c0 = _mm256_loadu_ps(out_acc[0] + d), c1 = _mm256_loadu_ps(out_acc[1] + d);
            __m256 c2 = _mm256_loadu_ps(out_acc[2] + d), c3 = _mm256_loadu_ps(out_acc[3] + d);
            __m256 c4 = _mm256_loadu_ps(out_acc[4] + d), c5 = _mm256_loadu_ps(out_acc[5] + d);
            __m256 c6 = _mm256_loadu_ps(out_acc[6] + d), c7 = _mm256_loadu_ps(out_acc[7] + d);
            for (int j = 0; j < bk; j++) {
                __m256 vv = _mm256_load_ps(v_tile[j] + d);
                const int jj = jb + j;
                c0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc0[jj]), c0);
                c1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc1[jj]), c1);
                c2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc2[jj]), c2);
                c3 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc3[jj]), c3);
                c4 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc4[jj]), c4);
                c5 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc5[jj]), c5);
                c6 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc6[jj]), c6);
                c7 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc7[jj]), c7);
            }
            _mm256_storeu_ps(out_acc[0] + d, c0);
            _mm256_storeu_ps(out_acc[1] + d, c1);
            _mm256_storeu_ps(out_acc[2] + d, c2);
            _mm256_storeu_ps(out_acc[3] + d, c3);
            _mm256_storeu_ps(out_acc[4] + d, c4);
            _mm256_storeu_ps(out_acc[5] + d, c5);
            _mm256_storeu_ps(out_acc[6] + d, c6);
            _mm256_storeu_ps(out_acc[7] + d, c7);
        }
    }
}

/* 8-query-token (64 query heads = 8 tokens x 8 GQA heads) x 16-key L1d-resident Flash-GQA
 * for contiguous causal prefill (`pos < 2,048`): cuts KV DRAM reads & FP16 conversions 8x,
 * keeps the single 16 KiB `kv_tile[16][256]` 100% inside 32 KiB E-core / 48 KiB P-core L1d,
 * and replaces 221M scalar expf/sigmoid_f32 calls with AVX2! */
static LAYERS_AVX2 void qsa_flash8_gqa_x86(const float *qfull, size_t qn, const uint16_t *k_base,
                                           const uint16_t *v_base, float *attnflat, size_t nout, int pos_offset,
                                           int t0, int nt, int kh, float scale, qwen4_vec_act_fn sig_fn) {
    const int nq = nt * 8; /* up to 64 query heads (always multiple of 8 >= 8) */
    const int max_pos = pos_offset + t0 + nt - 1;
    const size_t kh_off = (size_t)kh * QWEN4_ATTN_HEAD_DIM;

    const float *q_ptrs[64];
    int q_pos[64];
    for (int qt = 0; qt < nt; qt++) {
        const float *qr = qfull + (size_t)(t0 + qt) * qn + (size_t)(kh * 8) * 512u;
        for (int g = 0; g < 8; g++) {
            q_ptrs[qt * 8 + g] = qr + (size_t)g * 512u;
            q_pos[qt * 8 + g] = pos_offset + t0 + qt;
        }
    }

    float m_max[64];
    float l_sum[64];
    float o_acc[64][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    float kv_tile[16][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32))); /* 16 KiB -> 100% L1d! */
    float s_tile[64][16] __attribute__((aligned(32)));                   /*  4 KiB -> 100% L1d! */

    for (int r = 0; r < nq; r++) {
        m_max[r] = -INFINITY;
        l_sum[r] = 0.0f;
    }
    memset(o_acc, 0, (size_t)nq * QWEN4_ATTN_HEAD_DIM * sizeof(float));
    const __m128 vsc4 = _mm_set1_ps(scale);

    for (int k0 = 0; k0 <= max_pos; k0 += 16) {
        const int bk = (k0 + 16 <= max_pos + 1) ? 16 : (max_pos + 1 - k0);
        /* 1. Convert 16 keys (16 KiB) into L1d once for all 64 query heads */
        for (int j = 0; j < bk; j++) {
            const uint16_t *kp = k_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(kv_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kp + d))));
            }
        }

        /* 2. 4x4 register-tiled Q[r..r+3] * K[j..j+3]^T (kv_tile stays 100% in L1d!) */
        for (int r = 0; r < nq; r += 4) {
            const float *qr0 = q_ptrs[r + 0], *qr1 = q_ptrs[r + 1];
            const float *qr2 = q_ptrs[r + 2], *qr3 = q_ptrs[r + 3];
            int j = 0;
            for (; j + 3 < bk; j += 4) {
                const float *kj0 = kv_tile[j + 0], *kj1 = kv_tile[j + 1];
                const float *kj2 = kv_tile[j + 2], *kj3 = kv_tile[j + 3];
                {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(),
                           c03 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(),
                           c13 = _mm256_setzero_ps();
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                        __m256 q0 = _mm256_loadu_ps(qr0 + d), q1 = _mm256_loadu_ps(qr1 + d);
                        __m256 k0v = _mm256_load_ps(kj0 + d), k1v = _mm256_load_ps(kj1 + d);
                        __m256 k2v = _mm256_load_ps(kj2 + d), k3v = _mm256_load_ps(kj3 + d);
                        c00 = _mm256_fmadd_ps(q0, k0v, c00);
                        c01 = _mm256_fmadd_ps(q0, k1v, c01);
                        c02 = _mm256_fmadd_ps(q0, k2v, c02);
                        c03 = _mm256_fmadd_ps(q0, k3v, c03);
                        c10 = _mm256_fmadd_ps(q1, k0v, c10);
                        c11 = _mm256_fmadd_ps(q1, k1v, c11);
                        c12 = _mm256_fmadd_ps(q1, k2v, c12);
                        c13 = _mm256_fmadd_ps(q1, k3v, c13);
                    }
                    _mm_store_ps(&s_tile[r + 0][j], _mm_mul_ps(hsum4x256_ps(c00, c01, c02, c03), vsc4));
                    _mm_store_ps(&s_tile[r + 1][j], _mm_mul_ps(hsum4x256_ps(c10, c11, c12, c13), vsc4));
                }
                {
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(),
                           c23 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(),
                           c33 = _mm256_setzero_ps();
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                        __m256 q2 = _mm256_loadu_ps(qr2 + d), q3 = _mm256_loadu_ps(qr3 + d);
                        __m256 k0v = _mm256_load_ps(kj0 + d), k1v = _mm256_load_ps(kj1 + d);
                        __m256 k2v = _mm256_load_ps(kj2 + d), k3v = _mm256_load_ps(kj3 + d);
                        c20 = _mm256_fmadd_ps(q2, k0v, c20);
                        c21 = _mm256_fmadd_ps(q2, k1v, c21);
                        c22 = _mm256_fmadd_ps(q2, k2v, c22);
                        c23 = _mm256_fmadd_ps(q2, k3v, c23);
                        c30 = _mm256_fmadd_ps(q3, k0v, c30);
                        c31 = _mm256_fmadd_ps(q3, k1v, c31);
                        c32 = _mm256_fmadd_ps(q3, k2v, c32);
                        c33 = _mm256_fmadd_ps(q3, k3v, c33);
                    }
                    _mm_store_ps(&s_tile[r + 2][j], _mm_mul_ps(hsum4x256_ps(c20, c21, c22, c23), vsc4));
                    _mm_store_ps(&s_tile[r + 3][j], _mm_mul_ps(hsum4x256_ps(c30, c31, c32, c33), vsc4));
                }
            }
            for (; j < bk; j++) {
                const float *kj = kv_tile[j];
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                    __m256 kv = _mm256_load_ps(kj + d);
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(qr0 + d), kv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(qr1 + d), kv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(qr2 + d), kv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(qr3 + d), kv, c3);
                }
                float r4[4];
                _mm_storeu_ps(r4, _mm_mul_ps(hsum4x256_ps(c0, c1, c2, c3), vsc4));
                s_tile[r + 0][j] = r4[0];
                s_tile[r + 1][j] = r4[1];
                s_tile[r + 2][j] = r4[2];
                s_tile[r + 3][j] = r4[3];
            }
        }

        /* 3. Online softmax update with AVX2 exp256_ps */
        for (int r = 0; r < nq; r++) {
            const int vlen = (k0 + bk <= q_pos[r] + 1) ? bk : (q_pos[r] + 1 - k0);
            if (vlen <= 0) {
                memset(s_tile[r], 0, (size_t)bk * sizeof(float));
                continue;
            }
            float tmax = s_tile[r][0];
            for (int j = 1; j < vlen; j++)
                if (s_tile[r][j] > tmax) tmax = s_tile[r][j];
            float m_old = m_max[r];
            float m_new = tmax > m_old ? tmax : m_old;
            if (m_old > -1e30f && m_new > m_old) {
                float alpha = expf(m_old - m_new);
                __m256 va = _mm256_set1_ps(alpha);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 32) {
                    _mm256_store_ps(o_acc[r] + d + 0, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 0), va));
                    _mm256_store_ps(o_acc[r] + d + 8, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 8), va));
                    _mm256_store_ps(o_acc[r] + d + 16, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 16), va));
                    _mm256_store_ps(o_acc[r] + d + 24, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 24), va));
                }
                l_sum[r] *= alpha;
            }
            m_max[r] = m_new;
            __m256 vm = _mm256_set1_ps(m_new);
            __m256 vds = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < vlen; j += 8) {
                __m256 p = layers_exp256_ps(_mm256_sub_ps(_mm256_load_ps(&s_tile[r][j]), vm));
                _mm256_store_ps(&s_tile[r][j], p);
                vds = _mm256_add_ps(vds, p);
            }
            float psum = hsum256_ps(vds);
            for (; j < vlen; j++) {
                float p = expf(s_tile[r][j] - m_new);
                s_tile[r][j] = p;
                psum += p;
            }
            for (; j < bk; j++) s_tile[r][j] = 0.0f;
            l_sum[r] += psum;
        }

        /* 4. Reuse `kv_tile` (16 KiB in L1d!) for V[k0..k0+bk-1] and accumulate O_acc */
        for (int j = 0; j < bk; j++) {
            const uint16_t *vp = v_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(kv_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d))));
            }
        }
        for (int r = 0; r < nq; r += 4) {
            const float *p0 = s_tile[r + 0], *p1 = s_tile[r + 1];
            const float *p2 = s_tile[r + 2], *p3 = s_tile[r + 3];
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
                __m256 a00 = _mm256_load_ps(o_acc[r + 0] + d + 0), a01 = _mm256_load_ps(o_acc[r + 0] + d + 8);
                __m256 a10 = _mm256_load_ps(o_acc[r + 1] + d + 0), a11 = _mm256_load_ps(o_acc[r + 1] + d + 8);
                __m256 a20 = _mm256_load_ps(o_acc[r + 2] + d + 0), a21 = _mm256_load_ps(o_acc[r + 2] + d + 8);
                __m256 a30 = _mm256_load_ps(o_acc[r + 3] + d + 0), a31 = _mm256_load_ps(o_acc[r + 3] + d + 8);
                for (int j = 0; j < bk; j++) {
                    __m256 v0 = _mm256_load_ps(kv_tile[j] + d + 0), v1 = _mm256_load_ps(kv_tile[j] + d + 8);
                    __m256 w0 = _mm256_set1_ps(p0[j]), w1 = _mm256_set1_ps(p1[j]);
                    __m256 w2 = _mm256_set1_ps(p2[j]), w3 = _mm256_set1_ps(p3[j]);
                    a00 = _mm256_fmadd_ps(v0, w0, a00);
                    a01 = _mm256_fmadd_ps(v1, w0, a01);
                    a10 = _mm256_fmadd_ps(v0, w1, a10);
                    a11 = _mm256_fmadd_ps(v1, w1, a11);
                    a20 = _mm256_fmadd_ps(v0, w2, a20);
                    a21 = _mm256_fmadd_ps(v1, w2, a21);
                    a30 = _mm256_fmadd_ps(v0, w3, a30);
                    a31 = _mm256_fmadd_ps(v1, w3, a31);
                }
                _mm256_store_ps(o_acc[r + 0] + d + 0, a00);
                _mm256_store_ps(o_acc[r + 0] + d + 8, a01);
                _mm256_store_ps(o_acc[r + 1] + d + 0, a10);
                _mm256_store_ps(o_acc[r + 1] + d + 8, a11);
                _mm256_store_ps(o_acc[r + 2] + d + 0, a20);
                _mm256_store_ps(o_acc[r + 2] + d + 8, a21);
                _mm256_store_ps(o_acc[r + 3] + d + 0, a30);
                _mm256_store_ps(o_acc[r + 3] + d + 8, a31);
            }
        }
    }

    for (int qt = 0; qt < nt; qt++) {
        float *out_flat = attnflat + (size_t)(t0 + qt) * nout;
        for (int g = 0; g < 8; g++) {
            const int r = qt * 8 + g;
            const int h = kh * 8 + g;
            const float inv = l_sum[r] > 0.0f ? (1.0f / l_sum[r]) : 0.0f;
            const float *gate = q_ptrs[r] + QWEN4_ATTN_HEAD_DIM;
            float *dst = out_flat + (size_t)h * QWEN4_ATTN_HEAD_DIM;
            if (sig_fn) {
                float sig_g[QWEN4_ATTN_HEAD_DIM];
                sig_fn(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
                __m256 vinv = _mm256_set1_ps(inv);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(o_acc[r] + d), vinv),
                                                            _mm256_loadu_ps(sig_g + d)));
                }
            } else {
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                    dst[d] = (o_acc[r][d] * inv) * sigmoid_f32(gate[d]);
                }
            }
        }
    }
}

static LAYERS_AVX2 inline void qsa_acc8_v_f64_x86(const uint16_t *v_base, const int *sel, int j_len, int kh,
                                                  const float *scores, size_t score_stride, const float inv_s[8],
                                                  double acc8[8][QWEN4_ATTN_HEAD_DIM]) {
    const size_t kh_off = (size_t)kh * QWEN4_ATTN_HEAD_DIM;
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
        __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
        __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
        __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
        __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();
        __m256d c60 = _mm256_setzero_pd(), c61 = _mm256_setzero_pd();
        __m256d c70 = _mm256_setzero_pd(), c71 = _mm256_setzero_pd();
        for (int jj = 0; jj < j_len; jj++) {
            const uint16_t *vp = v_base + (size_t)sel[jj] * QWEN4_ATTN_KV_WIDTH + kh_off + d;
            __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)vp));
            __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
            __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
            __m256d w0 = _mm256_set1_pd((double)(scores[0u * score_stride + (size_t)jj] * inv_s[0]));
            __m256d w1 = _mm256_set1_pd((double)(scores[1u * score_stride + (size_t)jj] * inv_s[1]));
            __m256d w2 = _mm256_set1_pd((double)(scores[2u * score_stride + (size_t)jj] * inv_s[2]));
            __m256d w3 = _mm256_set1_pd((double)(scores[3u * score_stride + (size_t)jj] * inv_s[3]));
            __m256d w4 = _mm256_set1_pd((double)(scores[4u * score_stride + (size_t)jj] * inv_s[4]));
            __m256d w5 = _mm256_set1_pd((double)(scores[5u * score_stride + (size_t)jj] * inv_s[5]));
            __m256d w6 = _mm256_set1_pd((double)(scores[6u * score_stride + (size_t)jj] * inv_s[6]));
            __m256d w7 = _mm256_set1_pd((double)(scores[7u * score_stride + (size_t)jj] * inv_s[7]));
            c00 = _mm256_fmadd_pd(vd0, w0, c00);
            c01 = _mm256_fmadd_pd(vd1, w0, c01);
            c10 = _mm256_fmadd_pd(vd0, w1, c10);
            c11 = _mm256_fmadd_pd(vd1, w1, c11);
            c20 = _mm256_fmadd_pd(vd0, w2, c20);
            c21 = _mm256_fmadd_pd(vd1, w2, c21);
            c30 = _mm256_fmadd_pd(vd0, w3, c30);
            c31 = _mm256_fmadd_pd(vd1, w3, c31);
            c40 = _mm256_fmadd_pd(vd0, w4, c40);
            c41 = _mm256_fmadd_pd(vd1, w4, c41);
            c50 = _mm256_fmadd_pd(vd0, w5, c50);
            c51 = _mm256_fmadd_pd(vd1, w5, c51);
            c60 = _mm256_fmadd_pd(vd0, w6, c60);
            c61 = _mm256_fmadd_pd(vd1, w6, c61);
            c70 = _mm256_fmadd_pd(vd0, w7, c70);
            c71 = _mm256_fmadd_pd(vd1, w7, c71);
        }
        _mm256_storeu_pd(acc8[0] + d, c00);
        _mm256_storeu_pd(acc8[0] + d + 4, c01);
        _mm256_storeu_pd(acc8[1] + d, c10);
        _mm256_storeu_pd(acc8[1] + d + 4, c11);
        _mm256_storeu_pd(acc8[2] + d, c20);
        _mm256_storeu_pd(acc8[2] + d + 4, c21);
        _mm256_storeu_pd(acc8[3] + d, c30);
        _mm256_storeu_pd(acc8[3] + d + 4, c31);
        _mm256_storeu_pd(acc8[4] + d, c40);
        _mm256_storeu_pd(acc8[4] + d + 4, c41);
        _mm256_storeu_pd(acc8[5] + d, c50);
        _mm256_storeu_pd(acc8[5] + d + 4, c51);
        _mm256_storeu_pd(acc8[6] + d, c60);
        _mm256_storeu_pd(acc8[6] + d + 4, c61);
        _mm256_storeu_pd(acc8[7] + d, c70);
        _mm256_storeu_pd(acc8[7] + d + 4, c71);
    }
}

static LAYERS_AVX2 inline void qsa_acc1_v_f64_x86(double *acc, const uint16_t *v, double weight) {
    __m256d wv = _mm256_set1_pd(weight);
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
        __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
        __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
        _mm256_storeu_pd(acc + d + 0, _mm256_fmadd_pd(vd0, wv, _mm256_loadu_pd(acc + d + 0)));
        _mm256_storeu_pd(acc + d + 4, _mm256_fmadd_pd(vd1, wv, _mm256_loadu_pd(acc + d + 4)));
    }
}
static inline int cpu_batch_indexer(void) {
    return qwen4_x86_get_kernels()->has_avx2;
}

static inline float cpu_index_dot(const float *q, const float *k) {
    if (qwen4_x86_get_kernels()->has_avx2) return dot128_f32_x86(q, k);
    return cpu_dot128_f32(q, k);
}

static inline float dispatch_dot128_f32(const float *q, const float *k) {
    if (qwen4_compact_hc_enabled() && qwen4_x86_get_kernels()->has_avx2) return dot128_f32_x86(q, k);
    return cpu_dot128_f32(q, k);
}
#define cpu_dot128_f32 dispatch_dot128_f32

static inline void dispatch_wy_decay(float *d, float *l, const double *gamma, const float *inv, const float *kk,
                                     int b, float beta, float eg, int fast) {
    if (qwen4_x86_get_kernels()->silu_vec && gamma[b] > -80.0) {
        float gf[64];
        for (int r = 0; r <= b; ++r) gf[r] = (float)gamma[r];
        wy_decay_l_row_x86(d, l, gf, kk, b, beta, gf[b]);
        return;
    }
    cpu_wy_decay_l_row(d, l, gamma, inv, kk, b, beta, eg, fast);
}
#define cpu_wy_decay_l_row dispatch_wy_decay

static inline int cpu_flash_available(void) {
    return qwen4_x86_get_kernels()->silu_vec && qwen4_x86_get_kernels()->has_f16c;
}

static inline void cpu_flash_tile(const float *qfull, size_t qn, const uint16_t *k, const uint16_t *v,
                                  float *attnflat, size_t nout, int pos_offset, int t0, int nt, int kh,
                                  float scale) {
    qsa_flash8_gqa_x86(qfull, qn, k, v, attnflat, nout, pos_offset, t0, nt, kh, scale,
                       qwen4_x86_get_kernels()->sigmoid_vec);
}

static inline void cpu_ple_conv(float *dst, const float *a, const float *b, const float *c, const float *d,
                                const float *w) {
    if (qwen4_x86_get_kernels()->silu_vec) {
        ple_conv1d_8192_x86(dst, a, b, c, d, w, w + 8192, w + 16384, w + 24576);
        qwen4_x86_get_kernels()->silu_vec(dst, dst, 8192);
        return;
    }
    for (int i = 0; i < QWEN4_HC_DIM; ++i)
        dst[i] = silu_f32(w[i] * a[i] + w[8192 + i] * b[i] + w[16384 + i] * c[i] + w[24576 + i] * d[i]);
}

static inline void cpu_gate128(float *dst, const float *z) {
    if (qwen4_x86_get_kernels()->sigmoid_vec) {
        float sg[128];
        qwen4_x86_get_kernels()->sigmoid_vec(sg, z, 128);
        mul128_inplace_x86(dst, sg);
        return;
    }
    for (int d = 0; d < 128; d++) dst[d] *= sigmoid_f32(z[d]);
}

static inline float cpu_exp_sum(float *row, int n, float m) {
    if (qwen4_x86_get_kernels()->silu_vec) return qsa_exp_sum_scale_x86(row, n, m);
    float sum = 0;
    for (int j = 0; j < n; j++) {
        row[j] = expf(row[j] - m);
        sum += row[j];
    }
    return sum;
}

static inline int cpu_try_shared(const shared_expert_ctx *ctx, const float *input, float *output, size_t n_rows,
                                 size_t in_q8_row) {
    {
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        int fuse_all = (n_rows <= 4u && xk->has_avx2 && xk->q8_mx4 && xk->q8_prep && xk->silu_vec);
#ifdef _OPENMP
        if (omp_in_parallel()) fuse_all = 0;
#endif
        if (fuse_all) {
            /* Single-team fused shared expert: gate + up + SwiGLU + Q8_0 quant + down + sigmoid gate! */
            const size_t nb_in = QWEN4_N_EMBD / 32u;   /* 64 */
            const size_t nb_act = QWEN4_FFN_EXP / 32u; /* 16 */
            const size_t rb_act = nb_act * 34u;        /* 544 */
            const uint8_t *w_gate = (const uint8_t *)ctx->gate_weight;
            const uint8_t *w_up = (const uint8_t *)ctx->up_weight;
            const uint8_t *w_down = (const uint8_t *)ctx->down_weight;

            uint8_t x_q8[4u * 64u * 34u];
            float x_ad[4u * 64u];
            int32_t x_as[4u * 64u];
            float act_s[4u * QWEN4_FFN_EXP];
            uint8_t act_q8[4u * 16u * 34u];
            float act_ad[4u * 16u];
            int32_t act_as[4u * 16u];
            float sgate[4];
            int nonfinite = 0;

            for (size_t t = 0; t < n_rows; t++) {
                q8_0_quant_row(input + t * QWEN4_N_EMBD, x_q8 + t * in_q8_row, QWEN4_N_EMBD);
            }
            xk->q8_prep(x_q8, in_q8_row, n_rows, nb_in, x_ad, x_as);

#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                const size_t gu_quads = QWEN4_FFN_EXP / 4u; /* 128 */
                size_t q_beg = 0, q_end = gu_quads;
                qwen4_omp_range(gu_quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t r0 = 4u * q;
                    float g4[4][4], u4[4][4], sg4[16];
                    xk->q8_mx4(x_q8, in_q8_row, x_ad, x_as, w_gate + (r0 + 0u) * in_q8_row,
                               w_gate + (r0 + 1u) * in_q8_row, w_gate + (r0 + 2u) * in_q8_row,
                               w_gate + (r0 + 3u) * in_q8_row, nb_in, n_rows, g4[0], n_rows > 1u ? g4[1] : NULL,
                               n_rows > 2u ? g4[2] : NULL, n_rows > 3u ? g4[3] : NULL);
                    xk->q8_mx4(x_q8, in_q8_row, x_ad, x_as, w_up + (r0 + 0u) * in_q8_row,
                               w_up + (r0 + 1u) * in_q8_row, w_up + (r0 + 2u) * in_q8_row,
                               w_up + (r0 + 3u) * in_q8_row, nb_in, n_rows, u4[0], n_rows > 1u ? u4[1] : NULL,
                               n_rows > 2u ? u4[2] : NULL, n_rows > 3u ? u4[3] : NULL);
                    xk->silu_vec(sg4, &g4[0][0], n_rows * 4u);
                    for (size_t t = 0; t < n_rows; t++) {
                        float *da = act_s + t * QWEN4_FFN_EXP + r0;
                        const float *gs = sg4 + t * 4u;
                        for (size_t k = 0; k < 4u; k++) da[k] = gs[k] * u4[t][k];
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (tid == 0) {
                    for (size_t t = 0; t < n_rows; t++) {
                        q8_0_quant_row(act_s + t * QWEN4_FFN_EXP, act_q8 + t * rb_act, QWEN4_FFN_EXP);
                        float dot = dot2048_f32_x86(input + t * QWEN4_N_EMBD, ctx->gate_inp_weight);
                        sgate[t] = sigmoid_f32(dot);
                        if (!isfinite(sgate[t])) nonfinite = 1;
                    }
                    xk->q8_prep(act_q8, rb_act, n_rows, nb_act, act_ad, act_as);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                const size_t dn_quads = QWEN4_N_EMBD / 4u; /* 512 */
                size_t d_beg = 0, d_end = dn_quads;
                qwen4_omp_range(dn_quads, tid, nth, &d_beg, &d_end);
                for (size_t q = d_beg; q < d_end; q++) {
                    const size_t d0 = 4u * q;
                    float d4[4][4];
                    xk->q8_mx4(act_q8, rb_act, act_ad, act_as, w_down + (d0 + 0u) * rb_act,
                               w_down + (d0 + 1u) * rb_act, w_down + (d0 + 2u) * rb_act,
                               w_down + (d0 + 3u) * rb_act, nb_act, n_rows, d4[0], n_rows > 1u ? d4[1] : NULL,
                               n_rows > 2u ? d4[2] : NULL, n_rows > 3u ? d4[3] : NULL);
                    for (size_t t = 0; t < n_rows; t++) {
                        float *yo = output + t * QWEN4_N_EMBD + d0;
                        float sg = sgate[t];
                        for (size_t k = 0; k < 4u; k++) {
                            float v = d4[t][k] * sg;
                            yo[k] = v;
                            if (!isfinite(v)) nonfinite = 1;
                        }
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
    return 1;
}

static inline void dispatch_rms_scale_2048(const float *st, const float *gm, float inv_rms, float *dst) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2) {
        rms_scale_2048_x86(st, gm, inv_rms, dst);
        return;
    }
    cpu_rms_scale_2048(st, gm, inv_rms, dst);
}

#define cpu_rms_scale_2048 dispatch_rms_scale_2048
static inline int dispatch_hc_combine_tok(const float *b, const float w[4], float *tok_st) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2) {
        return hc_combine_tok_x86(b, w, tok_st);
    }
    return cpu_hc_combine_tok(b, w, tok_st);
}

#define cpu_hc_combine_tok dispatch_hc_combine_tok
static inline void dispatch_ssm_conv1d_128(float *dst, const float *s0, const float *s1, const float *s2,
                                           const float *s3, const float *owned_conv_t, const float *conv1d_w,
                                           int ch0, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (owned_conv_t && kernels->has_avx2) {
        ssm_conv1d_128_x86(dst, s0 + ch0, s1 + ch0, s2 + ch0, s3 + ch0, owned_conv_t + ch0,
                           owned_conv_t + 8192 + ch0, owned_conv_t + 16384 + ch0, owned_conv_t + 24576 + ch0);
        return;
    }
    cpu_ssm_conv1d_128(dst, s0, s1, s2, s3, owned_conv_t, conv1d_w, ch0, fast_approx);
}

#define cpu_ssm_conv1d_128 dispatch_ssm_conv1d_128
static inline void dispatch_ssm_l2norm_128(float *dst, float eps, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        ssm_l2norm_128_x86(dst, eps);
        return;
    }
    cpu_ssm_l2norm_128(dst, eps, fast_approx);
}

#define cpu_ssm_l2norm_128 dispatch_ssm_l2norm_128
static inline void dispatch_ssm_gates_betas_32(const float *ba_t, const float *dt_bias, const float *ssm_a,
                                               float *betas_t, float *gates_t, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->sigmoid_vec) {
        ssm_gates_betas_32_x86(ba_t, dt_bias, ssm_a, betas_t, gates_t, kernels->sigmoid_vec);
        return;
    }
    cpu_ssm_gates_betas_32(ba_t, dt_bias, ssm_a, betas_t, gates_t, fast_approx);
}

#define cpu_ssm_gates_betas_32 dispatch_ssm_gates_betas_32
static inline void dispatch_silu_vec(float *dst, const float *src, size_t n, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->silu_vec) {
        kernels->silu_vec(dst, src, n);
        return;
    }
    cpu_silu_vec(dst, src, n, fast_approx);
}

#define cpu_silu_vec dispatch_silu_vec
static inline void dispatch_sigmoid_vec(float *dst, const float *src, size_t n, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->sigmoid_vec) {
        kernels->sigmoid_vec(dst, src, n);
        return;
    }
    cpu_sigmoid_vec(dst, src, n, fast_approx);
}

#define cpu_sigmoid_vec dispatch_sigmoid_vec
static inline float dispatch_gdn_scale_dot_cow_128(float *dst_row, const float *src_row, const float *other,
                                                   float scale, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2 && qwen4_compact_hc_enabled()) {
        return gdn_scale_dot_cow_x86(dst_row, src_row, other, scale);
    }
    return cpu_gdn_scale_dot_cow_128(dst_row, src_row, other, scale, fast_approx);
}

#define cpu_gdn_scale_dot_cow_128 dispatch_gdn_scale_dot_cow_128
static inline float dispatch_gdn_mad_dot_128(float *row, const float *other, float scale, const float *query,
                                             int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2 && qwen4_compact_hc_enabled()) {
        return gdn_mad_dot_x86(row, other, scale, query);
    }
    return cpu_gdn_mad_dot_128(row, other, scale, query, fast_approx);
}

#define cpu_gdn_mad_dot_128 dispatch_gdn_mad_dot_128
static inline void dispatch_gdn_mad_only_128(float *row, const float *other, float scale) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2 && qwen4_compact_hc_enabled()) {
        gdn_mad_only_x86(row, other, scale);
        return;
    }
    cpu_gdn_mad_only_128(row, other, scale);
}

#define cpu_gdn_mad_only_128 dispatch_gdn_mad_only_128
static inline void dispatch_gdn_stream128(float *dst, const float *src, int allow_nt) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (allow_nt && kernels->has_avx2 && ((uintptr_t)dst % 32 == 0)) {
        gdn_stream128_x86(dst, src);
        return;
    }
    cpu_gdn_stream128(dst, src, allow_nt);
}

#define cpu_gdn_stream128 dispatch_gdn_stream128
static inline void dispatch_gdn_sfence(int used_nt) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (used_nt && kernels->has_avx2) {
        _mm_sfence();
        return;
    }
    cpu_gdn_sfence(used_nt);
}

#define cpu_gdn_sfence dispatch_gdn_sfence
static inline void dispatch_wy_gemm_4x4(const float *s0, const float *s1, const float *s2, const float *s3,
                                        const float *q0, const float *q1, const float *q2, const float *q3,
                                        float *o0, float *o1, float *o2, float *o3, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_gemm_4x4_x86(s0, s1, s2, s3, q0, q1, q2, q3, o0, o1, o2, o3);
        return;
    }
    cpu_wy_gemm_4x4(s0, s1, s2, s3, q0, q1, q2, q3, o0, o1, o2, o3, fast_approx);
}

#define cpu_wy_gemm_4x4 dispatch_wy_gemm_4x4
static inline void dispatch_wy_delta_row(float Delta[64][128], const float *v_row, const float *p_row,
                                         const float *L_row, int b, float bt, float eg, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_delta_row_x86(Delta, v_row, p_row, L_row, b, bt, eg);
        return;
    }
    cpu_wy_delta_row(Delta, v_row, p_row, L_row, b, bt, eg, fast_approx);
}

#define cpu_wy_delta_row dispatch_wy_delta_row
static inline void dispatch_wy_kq_l_row(float *L_row, const float *D_row, const float *KQ_row, int b,
                                        int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_kq_l_row_x86(L_row, D_row, KQ_row, b);
        return;
    }
    cpu_wy_kq_l_row(L_row, D_row, KQ_row, b, fast_approx);
}

#define cpu_wy_kq_l_row dispatch_wy_kq_l_row
static inline void dispatch_wy_core_row(float *core_ht, const float *p_row, float Delta[64][128],
                                        const float *L_row, int b, float eg, float inv_sqrt_dim, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_core_row_x86(core_ht, p_row, Delta, L_row, b, eg, inv_sqrt_dim);
        return;
    }
    cpu_wy_core_row(core_ht, p_row, Delta, L_row, b, eg, inv_sqrt_dim, fast_approx);
}

#define cpu_wy_core_row dispatch_wy_core_row
static inline void dispatch_wy_rank_b_update(float *h_work, const float *s_prev, float K_blk[64][128],
                                             float Delta[64][128], int B, int j, float eg_end, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_rank_b_update_x86(h_work, s_prev, K_blk, Delta, B, j, eg_end);
        return;
    }
    cpu_wy_rank_b_update(h_work, s_prev, K_blk, Delta, B, j, eg_end, fast_approx);
}

#define cpu_wy_rank_b_update dispatch_wy_rank_b_update
static inline void dispatch_wy_scale_delta_128(float *row, float ds, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        wy_scale_delta_128_x86(row, ds);
        return;
    }
    cpu_wy_scale_delta_128(row, ds, fast_approx);
}

#define cpu_wy_scale_delta_128 dispatch_wy_scale_delta_128
static inline void dispatch_gdn_rmsnorm128_sigmoid(float *core_ht, const float *gamma, const float *z_ht,
                                                   float eps, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->sigmoid_vec) {
        gdn_rmsnorm128_sigmoid_x86(core_ht, gamma, z_ht, eps);
        return;
    }
    cpu_gdn_rmsnorm128_sigmoid(core_ht, gamma, z_ht, eps, fast_approx);
}

#define cpu_gdn_rmsnorm128_sigmoid dispatch_gdn_rmsnorm128_sigmoid
static inline void dispatch_rope_apply_tables_32(float *x, const float cos_tab[32], const float sin_tab[32]) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2) {
        rope_apply_tables_32_x86(x, cos_tab, sin_tab);
        return;
    }
    cpu_rope_apply_tables_32(x, cos_tab, sin_tab);
}

#define cpu_rope_apply_tables_32 dispatch_rope_apply_tables_32
static inline void dispatch_kv_store_f32_to_f16_512(uint16_t *dst, const float *src, uint16_t (*f16_fn)(float)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        kv_store_512_x86(dst, src);
        return;
    }
    cpu_kv_store_f32_to_f16_512(dst, src, f16_fn);
}

#define cpu_kv_store_f32_to_f16_512 dispatch_kv_store_f32_to_f16_512
static inline float dispatch_qsa_dot_256_f16(const float *q, const uint16_t *k, float (*f32_fn)(uint16_t)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        return qsa_dot_256_f16_x86(q, k);
    }
    return cpu_qsa_dot_256_f16(q, k, f32_fn);
}

#define cpu_qsa_dot_256_f16 dispatch_qsa_dot_256_f16
static inline void dispatch_qsa_dot8_256_f16(const float *q_group_base, const uint16_t *k, float scale,
                                             float out8[8], float (*f32_fn)(uint16_t)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        qsa_dot8_256_f16_x86(q_group_base, k, scale, out8);
        return;
    }
    cpu_qsa_dot8_256_f16(q_group_base, k, scale, out8, f32_fn);
}

#define cpu_qsa_dot8_256_f16 dispatch_qsa_dot8_256_f16
static inline void dispatch_qsa_acc8_v_256_f16(const uint16_t *v_base, const int *sel, int j_len, int kh,
                                               const float *scores, size_t score_stride, float out_acc[8][256],
                                               float (*f32_fn)(uint16_t)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        qsa_acc8_v_256_f16_x86(v_base, sel, j_len, kh, scores, score_stride, out_acc);
        return;
    }
    cpu_qsa_acc8_v_256_f16(v_base, sel, j_len, kh, scores, score_stride, out_acc, f32_fn);
}

#define cpu_qsa_acc8_v_256_f16 dispatch_qsa_acc8_v_256_f16
static inline void dispatch_qsa_acc8_v_f64(const uint16_t *v_base, const int *sel, int j_len, int kh,
                                           const float *scores, size_t score_stride, const float inv_s[8],
                                           double out_acc[8][256], float (*f32_fn)(uint16_t)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        qsa_acc8_v_f64_x86(v_base, sel, j_len, kh, scores, score_stride, inv_s, out_acc);
        return;
    }
    cpu_qsa_acc8_v_f64(v_base, sel, j_len, kh, scores, score_stride, inv_s, out_acc, f32_fn);
}

#define cpu_qsa_acc8_v_f64 dispatch_qsa_acc8_v_f64
static inline void dispatch_qsa_acc1_v_f64(double *acc, const uint16_t *v, double weight,
                                           float (*f32_fn)(uint16_t)) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_f16c) {
        qsa_acc1_v_f64_x86(acc, v, weight);
        return;
    }
    cpu_qsa_acc1_v_f64(acc, v, weight, f32_fn);
}

#define cpu_qsa_acc1_v_f64 dispatch_qsa_acc1_v_f64
static inline float dispatch_dot2048_f32(const float *a, const float *b, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (fast_approx && kernels->has_avx2) {
        return dot2048_f32_x86(a, b);
    }
    return cpu_dot2048_f32(a, b, fast_approx);
}

#define cpu_dot2048_f32 dispatch_dot2048_f32
static inline int dispatch_scale_check_2048(float *y, float g) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->has_avx2) {
        return scale_check_2048_x86(y, g);
    }
    return cpu_scale_check_2048(y, g);
}

#define cpu_scale_check_2048 dispatch_scale_check_2048
static inline void dispatch_rms_norm_inplace(float *x, const float *gamma, size_t n, float eps, int fast_approx) {
    const qwen4_x86_kernels *kernels = qwen4_x86_get_kernels();
    if (kernels->silu_vec && (n == 128 || n == 256)) {
        (n == 128 ? rms_norm_128_x86 : rms_norm_256_x86)(x, gamma, eps);
        return;
    }
    cpu_rms_norm_inplace(x, gamma, n, eps, fast_approx);
}

#define cpu_rms_norm_inplace dispatch_rms_norm_inplace
