/* Private x86_64 implementation; included by the shared module. */
#pragma once

#include <immintrin.h>
#include "quant_simd.h"
#define ENGINE_AVX2 __attribute__((target("avx2")))
static ENGINE_AVX2 inline int moe_madd_check_2048_x86(float *dst, const float *eo, float w) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < QWEN4_N_EMBD; d += 16) {
        __m256 y0 = _mm256_add_ps(_mm256_loadu_ps(dst + d + 0), _mm256_mul_ps(vw, _mm256_loadu_ps(eo + d + 0)));
        __m256 y1 = _mm256_add_ps(_mm256_loadu_ps(dst + d + 8), _mm256_mul_ps(vw, _mm256_loadu_ps(eo + d + 8)));
        _mm256_storeu_ps(dst + d + 0, y0);
        _mm256_storeu_ps(dst + d + 8, y1);
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y1), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : -1;
}

static ENGINE_AVX2 inline int check_finite_f32_x86(const float *buf, size_t n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + i + 8u));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask));
    }
    if (!_mm256_testz_si256(bad, bad)) return -1;
    for (; i < n; i++)
        if (!isfinite(buf[i])) return -1;
    return 0;
}

static __attribute__((target("avx2,fma"))) inline float engine_dot2048_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 st = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(st), _mm256_extractf128_ps(st, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}
static inline int check_finite_f32_buf(const float *buf, size_t n) {
    if (qwen4_x86_get_kernels()->has_avx2) return check_finite_f32_x86(buf, n);
    for (size_t i = 0; i < n; i++)
        if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline void moe_swiglu_apply(float *dst, const float *gs, const float *us, size_t n) {
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->silu_vec) {
        xk->silu_vec(dst, gs, n);
        for (size_t i = 0; i < n; i++) dst[i] *= us[i];
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}
static ENGINE_AVX2 inline int moe_madd8_check_2048_x86(float *dst, const float *const eo[8], const float w[8]) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    const __m256 vw0 = _mm256_set1_ps(w[0]), vw1 = _mm256_set1_ps(w[1]);
    const __m256 vw2 = _mm256_set1_ps(w[2]), vw3 = _mm256_set1_ps(w[3]);
    const __m256 vw4 = _mm256_set1_ps(w[4]), vw5 = _mm256_set1_ps(w[5]);
    const __m256 vw6 = _mm256_set1_ps(w[6]), vw7 = _mm256_set1_ps(w[7]);
    const float *e0 = eo[0], *e1 = eo[1], *e2 = eo[2], *e3 = eo[3];
    const float *e4 = eo[4], *e5 = eo[5], *e6 = eo[6], *e7 = eo[7];
    for (int d = 0; d < QWEN4_N_EMBD; d += 16) {
        __m256 y0 = _mm256_loadu_ps(dst + d + 0);
        __m256 y1 = _mm256_loadu_ps(dst + d + 8);
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw0, _mm256_loadu_ps(e0 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw0, _mm256_loadu_ps(e0 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw1, _mm256_loadu_ps(e1 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw1, _mm256_loadu_ps(e1 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw2, _mm256_loadu_ps(e2 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw2, _mm256_loadu_ps(e2 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw3, _mm256_loadu_ps(e3 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw3, _mm256_loadu_ps(e3 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw4, _mm256_loadu_ps(e4 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw4, _mm256_loadu_ps(e4 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw5, _mm256_loadu_ps(e5 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw5, _mm256_loadu_ps(e5 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw6, _mm256_loadu_ps(e6 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw6, _mm256_loadu_ps(e6 + d + 8)));
        y0 = _mm256_add_ps(y0, _mm256_mul_ps(vw7, _mm256_loadu_ps(e7 + d + 0)));
        y1 = _mm256_add_ps(y1, _mm256_mul_ps(vw7, _mm256_loadu_ps(e7 + d + 8)));
        _mm256_storeu_ps(dst + d + 0, y0);
        _mm256_storeu_ps(dst + d + 8, y1);
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad,
                              _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y1), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : -1;
}

static inline int moe_madd_check_2048(float *dst, const float *eo, float w) {
    if (qwen4_x86_get_kernels()->has_avx2) return moe_madd_check_2048_x86(dst, eo, w);
    return cpu_madd_check_2048(dst, eo, w);
}

static inline int moe_madd8_check_2048(float *dst, const float *const eo[8], const float w[8]) {
    if (qwen4_x86_get_kernels()->has_avx2) return moe_madd8_check_2048_x86(dst, eo, w);
    for (int k = 0; k < 8; k++) {
        if (cpu_madd_check_2048(dst, eo[k], w[k]) != 0) return -1;
    }
    return 0;
}

static inline int cpu_fuse_shared(size_t n) {
    const qwen4_x86_kernels *k = qwen4_x86_get_kernels();
    return n <= 4 && k->has_avx2 && k->q8_prep && k->q8_mx4 && k->silu_vec;
}

typedef struct {
    uint8_t sh_xq8[4u * 64u * 34u], sh_aq8[4u * 16u * 34u];
    float sh_act[4u * QWEN4_FFN_EXP], sh_sg[4];
    float sh_xad[4u * 64u], sh_aad[4u * 16u];
    int32_t sh_xas[4u * 64u], sh_aas[4u * 16u];
} cpu_shared_ws;

static inline void cpu_shared_init(cpu_shared_ws *ws, const float *ffn_in, size_t n_rows) {
    for (size_t t = 0; t < n_rows; t++) {
        q8_0_quant_row(ffn_in + t * QWEN4_N_EMBD, ws->sh_xq8 + t * (64u * 34u), QWEN4_N_EMBD);
    }
    qwen4_x86_get_kernels()->q8_prep(ws->sh_xq8, 64u * 34u, n_rows, 64u, ws->sh_xad, ws->sh_xas);
}

static inline void cpu_shared_gate_up(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid,
                                      int nth, int stable) {
    {
        const uint8_t *wg = (const uint8_t *)blk->shared_expert.gate_weight;
        const uint8_t *wu = (const uint8_t *)blk->shared_expert.up_weight;
        size_t qb = 0, qe = 128u;
        qwen4_omp_range(128u, tid, nth, &qb, &qe);
        for (size_t q = qb; q < qe; q++) {
            size_t r0 = 4u * q;
            float g4[4][4], u4[4][4], sg4[16];
            qwen4_x86_get_kernels()->q8_mx4(
                ws->sh_xq8, 64u * 34u, ws->sh_xad, ws->sh_xas, wg + (r0 + 0u) * (64u * 34u),
                wg + (r0 + 1u) * (64u * 34u), wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u), 64u,
                n_rows, g4[0], n_rows > 1u ? g4[1] : NULL, n_rows > 2u ? g4[2] : NULL, n_rows > 3u ? g4[3] : NULL);
            qwen4_x86_get_kernels()->q8_mx4(
                ws->sh_xq8, 64u * 34u, ws->sh_xad, ws->sh_xas, wu + (r0 + 0u) * (64u * 34u),
                wu + (r0 + 1u) * (64u * 34u), wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u), 64u,
                n_rows, u4[0], n_rows > 1u ? u4[1] : NULL, n_rows > 2u ? u4[2] : NULL, n_rows > 3u ? u4[3] : NULL);
            /* Four values select the scalar tail in single-token decode.
             * Do not switch to approximate vector exp when verifying peers. */
            if (stable) {
                for (size_t t = 0; t < n_rows; t++)
                    qwen4_x86_get_kernels()->silu_vec(sg4 + 4*t, g4[t], 4u);
            } else {
                qwen4_x86_get_kernels()->silu_vec(sg4, &g4[0][0], n_rows * 4u);
            }
            for (size_t t = 0; t < n_rows; t++) {
                float *da = ws->sh_act + t * QWEN4_FFN_EXP + r0;
                const float *gs4 = sg4 + t * 4u;
                for (size_t c = 0; c < 4u; c++) da[c] = gs4[c] * u4[t][c];
            }
        }
    }
}

static inline int cpu_shared_mid(cpu_shared_ws *ws, const qwen4_block_ctx *blk, const float *ffn_in,
                                 size_t n_rows) {
    int fail_s = 0;
    {
        for (size_t t = 0; t < n_rows; t++) {
            q8_0_quant_row(ws->sh_act + t * QWEN4_FFN_EXP, ws->sh_aq8 + t * (16u * 34u), QWEN4_FFN_EXP);
            float dot = engine_dot2048_x86(ffn_in + t * QWEN4_N_EMBD, blk->shared_expert.gate_inp_weight);
            ws->sh_sg[t] = 1.0f / (1.0f + expf(-dot));
            if (!isfinite(ws->sh_sg[t])) fail_s = 1;
        }
        qwen4_x86_get_kernels()->q8_prep(ws->sh_aq8, 16u * 34u, n_rows, 16u, ws->sh_aad, ws->sh_aas);
    }
    return fail_s;
}

static inline int cpu_shared_down(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid, int nth,
                                  float *ffn_out) {
    int fail_s = 0;
    {
        const uint8_t *wd = (const uint8_t *)blk->shared_expert.down_weight;
        size_t db = 0, de = 512u;
        qwen4_omp_range(512u, tid, nth, &db, &de);
        for (size_t q = db; q < de; q++) {
            size_t d0 = 4u * q;
            float d4[4][4];
            qwen4_x86_get_kernels()->q8_mx4(
                ws->sh_aq8, 16u * 34u, ws->sh_aad, ws->sh_aas, wd + (d0 + 0u) * (16u * 34u),
                wd + (d0 + 1u) * (16u * 34u), wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u), 16u,
                n_rows, d4[0], n_rows > 1u ? d4[1] : NULL, n_rows > 2u ? d4[2] : NULL, n_rows > 3u ? d4[3] : NULL);
            for (size_t t = 0; t < n_rows; t++) {
                float *yo = ffn_out + t * QWEN4_N_EMBD + d0;
                float sg = ws->sh_sg[t];
                for (size_t c = 0; c < 4u; c++) {
                    float v = d4[t][c] * sg;
                    yo[c] = v;
                    if (!isfinite(v)) fail_s = 1;
                }
            }
        }
    }
    return fail_s;
}
