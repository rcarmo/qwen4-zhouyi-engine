#ifndef QWEN4_CPU_ARCH_H
#define QWEN4_CPU_ARCH_H

/*
 * Arm64 (`NEON + FP16 + SVE2`) inline SIMD primitives (`src/cpu/arm64/cpu_arch.h`).
 * Reusable across all Armv8/Armv9 SoCs (CIX P1, RK3588, Snapdragon, Apple Silicon, etc.).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <arm_neon.h>
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif
#include "quant_sve.h"

#define CPU_HYBRID_ORDER_P_FIRST 0

static inline int cpu_has_q2h_fast(void) { return 1; }

static inline float cpu_f16_to_f32(uint16_t h, float (*fallback)(uint16_t)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) fallback;
    __fp16 x;
    memcpy(&x, &h, 2);
    return (float) x;
#else
    return fallback(h);
#endif
}

static inline uint16_t cpu_f32_to_f16(float f, uint16_t (*fallback)(float)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) fallback;
    __fp16 x = (__fp16) f;
    uint16_t h;
    memcpy(&h, &x, 2);
    return h;
#else
    return fallback(f);
#endif
}

static inline void cpu_silu_vec(float *dst, const float *src, size_t n, int fast_approx) {
    if (fast_approx) {
        cix_silu_vec_neon(dst, src, n);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + expf(-x));
    }
}

static inline void cpu_sigmoid_vec(float *dst, const float *src, size_t n, int fast_approx) {
    if (fast_approx) {
        cix_sigmoid_vec_neon(dst, src, n);
        return;
    }
    for (size_t i = 0; i < n; i++) {
        dst[i] = 1.0f / (1.0f + expf(-src[i]));
    }
}

static inline void cpu_swiglu_apply(float *dst, const float *gs, const float *us,
                                    size_t n, int fast_approx) {
    if (fast_approx) {
        cix_silu_vec_neon(dst, gs, n);
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(us + i)));
        }
        for (; i < n; i++) dst[i] *= us[i];
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}

static inline void cpu_rms_norm_inplace(float *x, const float *gamma, size_t n,
                                        float eps, int fast_approx) {
    if (fast_approx) {
        cix_rms_norm_inplace_neon(x, gamma, n, eps);
        return;
    }
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double) n) + eps);
    for (size_t i = 0; i < n; i++) x[i] = (x[i] * inv) * gamma[i];
}

static inline void cpu_rms_norm_copy(const float *x, const float *gamma, size_t n,
                                     float eps, float *out, int fast_approx) {
    if (fast_approx) {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 16u <= n; i += 16u) {
            float32x4_t v0 = vld1q_f32(x + i +  0), v1 = vld1q_f32(x + i +  4);
            float32x4_t v2 = vld1q_f32(x + i +  8), v3 = vld1q_f32(x + i + 12);
            s0 = vfmaq_f32(s0, v0, v0); s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2); s3 = vfmaq_f32(s3, v3, v3);
        }
        float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        for (; i < n; i++) ss += x[i] * x[i];
        float inv = 1.0f / sqrtf(ss / (float) n + eps);
        float32x4_t vinv = vdupq_n_f32(inv);
        i = 0;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(gamma + i)));
        }
        for (; i < n; i++) out[i] = (x[i] * inv) * gamma[i];
        return;
    }
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double) n) + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * inv * gamma[i];
}

static inline void cpu_rms_scale_2048(const float *st, const float *gm,
                                      float inv_rms, float *dst) {
    for (int i = 0; i < 2048; i += 4) {
        vst1q_f32(dst + i, vmulq_f32(vmulq_n_f32(vld1q_f32(st + i), inv_rms),
                                     vld1q_f32(gm + i)));
    }
}

static inline float cpu_dot128_f32(const float *a, const float *b) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i),     vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

static inline float cpu_dot2048_f32(const float *a, const float *b, int fast_approx) {
    if (fast_approx) return cix_dot2048_neon(a, b);
    float s = 0.0f;
    for (int i = 0; i < 2048; i++) s += a[i] * b[i];
    return s;
}

static inline int cpu_madd_check_2048(float *dst, const float *eo, float w) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < 2048; d += 8) {
        float32x4_t v0 = vfmaq_f32(vld1q_f32(dst + d + 0), vld1q_f32(eo + d + 0), vw);
        float32x4_t v1 = vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(eo + d + 4), vw);
        vst1q_f32(dst + d + 0, v0);
        vst1q_f32(dst + d + 4, v1);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask));
    }
    return vmaxvq_u32(bad) != 0u ? -1 : 0;
}

static inline int cpu_scale_check_2048(float *y, float g) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    float32x4_t vg = vdupq_n_f32(g);
    for (int d = 0; d < 2048; d += 8) {
        float32x4_t v0 = vmulq_f32(vld1q_f32(y + d + 0), vg);
        float32x4_t v1 = vmulq_f32(vld1q_f32(y + d + 4), vg);
        vst1q_f32(y + d + 0, v0);
        vst1q_f32(y + d + 4, v1);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask));
    }
    return vmaxvq_u32(bad) != 0u ? -1 : 0;
}

static inline int cpu_check_finite_f32(const float *buf, size_t n) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint32x4_t v0 = vld1q_u32((const uint32_t *)(buf + i));
        uint32x4_t v1 = vld1q_u32((const uint32_t *)(buf + i + 4u));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v0, exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v1, exp_mask), exp_mask));
    }
    if (vmaxvq_u32(bad) != 0u) return -1;
    for (; i < n; i++) if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline int cpu_hc_combine_tok(const float *b, const float w[4], float *tok_st) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    float32x4_t w0 = vdupq_n_f32(w[0]), w1 = vdupq_n_f32(w[1]);
    float32x4_t w2 = vdupq_n_f32(w[2]), w3 = vdupq_n_f32(w[3]);
    float *s0 = tok_st + 0u * 2048u, *s1 = tok_st + 1u * 2048u;
    float *s2 = tok_st + 2u * 2048u, *s3 = tok_st + 3u * 2048u;
    for (int i = 0; i < 2048; i += 4) {
        float32x4_t vb = vld1q_f32(b + i);
        float32x4_t y0 = vfmaq_f32(vld1q_f32(s0 + i), vb, w0);
        float32x4_t y1 = vfmaq_f32(vld1q_f32(s1 + i), vb, w1);
        float32x4_t y2 = vfmaq_f32(vld1q_f32(s2 + i), vb, w2);
        float32x4_t y3 = vfmaq_f32(vld1q_f32(s3 + i), vb, w3);
        vst1q_f32(s0 + i, y0); vst1q_f32(s1 + i, y1);
        vst1q_f32(s2 + i, y2); vst1q_f32(s3 + i, y3);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y1), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y2), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y3), exp_mask), exp_mask));
    }
    return vmaxvq_u32(bad) != 0u ? 1 : 0;
}

static inline void cpu_rope_apply_tables_32(float *x, const float cos_tab[32],
                                            const float sin_tab[32]) {
    for (int i = 0; i < 32; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 32);
        float32x4_t vc = vld1q_f32(cos_tab + i);
        float32x4_t vs = vld1q_f32(sin_tab + i);
        vst1q_f32(x + i,      vfmsq_f32(vmulq_f32(x0, vc), x1, vs));
        vst1q_f32(x + i + 32, vfmaq_f32(vmulq_f32(x0, vs), x1, vc));
    }
}

static inline void cpu_ple_conv1d_8192(float *dst,
                                       const float *s0, const float *s1,
                                       const float *s2, const float *s3,
                                       const float *owned_conv_t,
                                       const float *conv1d_w, int fast_approx) {
    if (owned_conv_t && fast_approx) {
        cix_ple_conv1d_8192_neon(dst, s0, s1, s2, s3,
                                 owned_conv_t + 0u * 8192u,
                                 owned_conv_t + 1u * 8192u,
                                 owned_conv_t + 2u * 8192u,
                                 owned_conv_t + 3u * 8192u);
        return;
    }
    for (int d = 0; d < 8192; d++) {
        const float *w = conv1d_w + (size_t) d * 4u;
        dst[d] = w[0] * s0[d] + w[1] * s1[d] + w[2] * s2[d] + w[3] * s3[d];
    }
}

static inline void cpu_ssm_conv1d_128(float *dst,
                                      const float *s0, const float *s1,
                                      const float *s2, const float *s3,
                                      const float *owned_conv_t,
                                      const float *conv1d_w, int ch0, int fast_approx) {
    if (owned_conv_t && fast_approx) {
        cix_ssm_conv1d_128_neon(dst, s0 + ch0, s1 + ch0, s2 + ch0, s3 + ch0,
                                owned_conv_t + 0u * 8192u + ch0,
                                owned_conv_t + 1u * 8192u + ch0,
                                owned_conv_t + 2u * 8192u + ch0,
                                owned_conv_t + 3u * 8192u + ch0);
        return;
    }
    for (int d = 0; d < 128; d++) {
        int c = ch0 + d;
        const float *w = conv1d_w + (size_t) c * 4u;
        dst[d] = w[0] * s0[c] + w[1] * s1[c] + w[2] * s2[c] + w[3] * s3[c];
    }
}

static inline void cpu_ssm_l2norm_128(float *dst, float eps, int fast_approx) {
    if (fast_approx) {
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int d = 0; d < 128; d += 8) {
            float32x4_t v0 = vld1q_f32(dst + d), v1 = vld1q_f32(dst + d + 4);
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
        }
        float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(vaddq_f32(s0, s1)) + eps));
        for (int d = 0; d < 128; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vinv));
        return;
    }
    float ss = 0.0f;
    for (int d = 0; d < 128; d++) ss += dst[d] * dst[d];
    float inv = 1.0f / sqrtf(ss + eps);
    for (int d = 0; d < 128; d++) dst[d] *= inv;
}

static inline void cpu_ssm_gates_betas_32(const float *ba_t, const float *dt_bias,
                                          const float *ssm_a, float *betas_t,
                                          float *gates_t, int fast_approx) {
    if (fast_approx) {
        cix_sigmoid_vec_neon(betas_t, ba_t, 32u);
        for (int h = 0; h < 32; h++) {
            float x = ba_t[32 + h] + dt_bias[h];
            float softplus = x > 20.0f ? x : log1pf(expf(x));
            gates_t[h] = expf(ssm_a[h] * softplus);
        }
        return;
    }
    for (int h = 0; h < 32; h++) {
        betas_t[h] = 1.0f / (1.0f + expf(-ba_t[h]));
        float x = ba_t[32 + h] + dt_bias[h];
        float softplus = x > 20.0f ? x : log1pf(expf(x));
        gates_t[h] = expf(ssm_a[h] * softplus);
    }
}

static inline float cpu_gdn_scale_dot_cow_128(float *dst_row, const float *src_row,
                                              const float *other, float scale,
                                              int fast_approx) {
    (void) fast_approx;
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        const svbool_t pg = svptrue_b32();
        svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
        svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
        svfloat32_t a4 = svdup_f32(0.0f), a5 = svdup_f32(0.0f);
        svfloat32_t a6 = svdup_f32(0.0f), a7 = svdup_f32(0.0f);
        for (int i = 0; i < 128; i += 32) {
#define CIX_GDN_SD(LANE, OFF) do { \
            svfloat32_t v = svmul_n_f32_x(pg, svld1_f32(pg, src_row + i + OFF), scale); \
            svst1_f32(pg, dst_row + i + OFF, v); \
            a##LANE = svmla_f32_x(pg, a##LANE, v, svld1_f32(pg, other + i + OFF)); \
        } while (0)
            CIX_GDN_SD(0, 0);  CIX_GDN_SD(1, 4);  CIX_GDN_SD(2, 8);  CIX_GDN_SD(3, 12);
            CIX_GDN_SD(4, 16); CIX_GDN_SD(5, 20); CIX_GDN_SD(6, 24); CIX_GDN_SD(7, 28);
#undef CIX_GDN_SD
        }
        a0 = svadd_f32_x(pg, a0, a1); a2 = svadd_f32_x(pg, a2, a3);
        a4 = svadd_f32_x(pg, a4, a5); a6 = svadd_f32_x(pg, a6, a7);
        return svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a2), svadd_f32_x(pg, a4, a6)));
    }
#endif
    float dot = 0.0f;
    for (int i = 0; i < 128; i++) {
        float v = src_row[i] * scale;
        dst_row[i] = v;
        dot += v * other[i];
    }
    return dot;
}

static inline float cpu_gdn_mad_dot_128(float *row, const float *other, float scale,
                                        const float *query, int fast_approx) {
    (void) fast_approx;
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        const svbool_t pg = svptrue_b32();
        svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
        svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
        svfloat32_t a4 = svdup_f32(0.0f), a5 = svdup_f32(0.0f);
        svfloat32_t a6 = svdup_f32(0.0f), a7 = svdup_f32(0.0f);
        for (int i = 0; i < 128; i += 32) {
#define CIX_GDN_MD(LANE, OFF) do { \
            svfloat32_t v = svmla_n_f32_x(pg, svld1_f32(pg, row + i + OFF), svld1_f32(pg, other + i + OFF), scale); \
            svst1_f32(pg, row + i + OFF, v); \
            a##LANE = svmla_f32_x(pg, a##LANE, v, svld1_f32(pg, query + i + OFF)); \
        } while (0)
            CIX_GDN_MD(0, 0);  CIX_GDN_MD(1, 4);  CIX_GDN_MD(2, 8);  CIX_GDN_MD(3, 12);
            CIX_GDN_MD(4, 16); CIX_GDN_MD(5, 20); CIX_GDN_MD(6, 24); CIX_GDN_MD(7, 28);
#undef CIX_GDN_MD
        }
        a0 = svadd_f32_x(pg, a0, a1); a2 = svadd_f32_x(pg, a2, a3);
        a4 = svadd_f32_x(pg, a4, a5); a6 = svadd_f32_x(pg, a6, a7);
        return svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a2), svadd_f32_x(pg, a4, a6)));
    }
#endif
    float dot = 0.0f;
    for (int i = 0; i < 128; i++) row[i] += scale * other[i];
    for (int i = 0; i < 128; i++) dot += row[i] * query[i];
    return dot;
}

static inline void cpu_gdn_mad_only_128(float *row, const float *other, float scale) {
    for (int i = 0; i < 128; i += 4) {
        vst1q_f32(row + i, vfmaq_n_f32(vld1q_f32(row + i), vld1q_f32(other + i), scale));
    }
}

static inline void cpu_gdn_stream128(float *dst, const float *src, int allow_nt) {
    (void) allow_nt;
    memcpy(dst, src, 128u * sizeof(float));
}

static inline void cpu_gdn_sfence(int used_nt) { (void) used_nt; }

/* 2-way accumulator pairing matches `cpu_dot128_f32` FP32 associativity bit-for-bit! */
static inline void cix_wy_gemm_2x4_pass(const float *s0, const float *s1,
                                        const float *s2, const float *s3,
                                        const float *q0, const float *q1,
                                        float *o0, float *o1) {
    float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
    float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
    float32x4_t c02a = vdupq_n_f32(0.0f), c02b = vdupq_n_f32(0.0f);
    float32x4_t c03a = vdupq_n_f32(0.0f), c03b = vdupq_n_f32(0.0f);
    float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
    float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
    float32x4_t c12a = vdupq_n_f32(0.0f), c12b = vdupq_n_f32(0.0f);
    float32x4_t c13a = vdupq_n_f32(0.0f), c13b = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 8) {
        float32x4_t v0a = vld1q_f32(s0 + i), v0b = vld1q_f32(s0 + i + 4);
        float32x4_t v1a = vld1q_f32(s1 + i), v1b = vld1q_f32(s1 + i + 4);
        float32x4_t v2a = vld1q_f32(s2 + i), v2b = vld1q_f32(s2 + i + 4);
        float32x4_t v3a = vld1q_f32(s3 + i), v3b = vld1q_f32(s3 + i + 4);
        float32x4_t u0a = vld1q_f32(q0 + i), u0b = vld1q_f32(q0 + i + 4);
        float32x4_t u1a = vld1q_f32(q1 + i), u1b = vld1q_f32(q1 + i + 4);
        c00a = vfmaq_f32(c00a, v0a, u0a); c00b = vfmaq_f32(c00b, v0b, u0b);
        c01a = vfmaq_f32(c01a, v1a, u0a); c01b = vfmaq_f32(c01b, v1b, u0b);
        c02a = vfmaq_f32(c02a, v2a, u0a); c02b = vfmaq_f32(c02b, v2b, u0b);
        c03a = vfmaq_f32(c03a, v3a, u0a); c03b = vfmaq_f32(c03b, v3b, u0b);
        c10a = vfmaq_f32(c10a, v0a, u1a); c10b = vfmaq_f32(c10b, v0b, u1b);
        c11a = vfmaq_f32(c11a, v1a, u1a); c11b = vfmaq_f32(c11b, v1b, u1b);
        c12a = vfmaq_f32(c12a, v2a, u1a); c12b = vfmaq_f32(c12b, v2b, u1b);
        c13a = vfmaq_f32(c13a, v3a, u1a); c13b = vfmaq_f32(c13b, v3b, u1b);
    }
    o0[0] = vaddvq_f32(vaddq_f32(c00a, c00b)); o0[1] = vaddvq_f32(vaddq_f32(c01a, c01b));
    o0[2] = vaddvq_f32(vaddq_f32(c02a, c02b)); o0[3] = vaddvq_f32(vaddq_f32(c03a, c03b));
    o1[0] = vaddvq_f32(vaddq_f32(c10a, c10b)); o1[1] = vaddvq_f32(vaddq_f32(c11a, c11b));
    o1[2] = vaddvq_f32(vaddq_f32(c12a, c12b)); o1[3] = vaddvq_f32(vaddq_f32(c13a, c13b));
}

static inline void cpu_wy_gemm_4x4(const float *s0, const float *s1, const float *s2, const float *s3,
                                   const float *q0, const float *q1, const float *q2, const float *q3,
                                   float *o0, float *o1, float *o2, float *o3, int fast_approx) {
    (void) fast_approx;
    cix_wy_gemm_2x4_pass(s0, s1, s2, s3, q0, q1, o0, o1);
    cix_wy_gemm_2x4_pass(s0, s1, s2, s3, q2, q3, o2, o3);
}

static inline void cpu_wy_decay_l_row(float *D_row, float *L_row,
                                      const double *gamma_d, const float *inv_egamma,
                                      const float *KK_row, int b, float bt,
                                      float eg, int fast_approx) {
    if (fast_approx && gamma_d[b] > -80.0) {
        int r = 0;
        float32x4_t veg = vdupq_n_f32(eg), vbt = vdupq_n_f32(bt);
        for (; r + 4 <= b; r += 4) {
            float32x4_t vi = vld1q_f32(inv_egamma + r);
            if (vminvq_f32(vabsq_f32(vi)) > 0.0f) {
                float32x4_t vd = vmulq_f32(veg, vi);
                vst1q_f32(D_row + r, vd);
                vst1q_f32(L_row + r, vmulq_f32(vbt, vmulq_f32(vd, vld1q_f32(KK_row + r))));
                continue;
            }
            for (int l = 0; l < 4; l++) {
                float decay = (inv_egamma[r + l] != 0.0f)
                            ? (eg * inv_egamma[r + l])
                            : ((gamma_d[b] - gamma_d[r + l] < -88.0) ? 0.0f : expf((float)(gamma_d[b] - gamma_d[r + l])));
                D_row[r + l] = decay;
                L_row[r + l] = bt * decay * KK_row[r + l];
            }
        }
        for (; r < b; r++) {
            float decay = (inv_egamma[r] != 0.0f)
                        ? (eg * inv_egamma[r])
                        : ((gamma_d[b] - gamma_d[r] < -88.0) ? 0.0f : expf((float)(gamma_d[b] - gamma_d[r])));
            D_row[r] = decay;
            L_row[r] = bt * decay * KK_row[r];
        }
        return;
    }
    for (int r = 0; r < b; r++) {
        float decay = (inv_egamma[r] != 0.0f && gamma_d[b] > -80.0)
                    ? (eg * inv_egamma[r])
                    : ((gamma_d[b] - gamma_d[r] < -88.0) ? 0.0f : expf((float)(gamma_d[b] - gamma_d[r])));
        D_row[r] = decay;
        L_row[r] = bt * decay * KK_row[r];
    }
}

static inline void cpu_wy_delta_row(float Delta[64][128], const float *v_row,
                                    const float *p_row, const float *L_row,
                                    int b, float bt, float eg, int fast_approx) {
    if (fast_approx) {
        float32x4_t vbt = vdupq_n_f32(bt), veg = vdupq_n_f32(eg);
        for (int j = 0; j < 128; j += 16) {
            float32x4_t d0 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(v_row + j +  0), veg, vld1q_f32(p_row + j +  0)));
            float32x4_t d1 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(v_row + j +  4), veg, vld1q_f32(p_row + j +  4)));
            float32x4_t d2 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(v_row + j +  8), veg, vld1q_f32(p_row + j +  8)));
            float32x4_t d3 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(v_row + j + 12), veg, vld1q_f32(p_row + j + 12)));
            for (int r = 0; r < b; r++) {
                float lr = L_row[r];
                d0 = vfmsq_n_f32(d0, vld1q_f32(Delta[r] + j +  0), lr);
                d1 = vfmsq_n_f32(d1, vld1q_f32(Delta[r] + j +  4), lr);
                d2 = vfmsq_n_f32(d2, vld1q_f32(Delta[r] + j +  8), lr);
                d3 = vfmsq_n_f32(d3, vld1q_f32(Delta[r] + j + 12), lr);
            }
            vst1q_f32(Delta[b] + j +  0, d0); vst1q_f32(Delta[b] + j +  4, d1);
            vst1q_f32(Delta[b] + j +  8, d2); vst1q_f32(Delta[b] + j + 12, d3);
        }
        return;
    }
    for (int j = 0; j < 128; j++) {
        float dj = bt * (v_row[j] - eg * p_row[j]);
        for (int r = 0; r < b; r++) dj -= L_row[r] * Delta[r][j];
        Delta[b][j] = dj;
    }
}

static inline void cpu_wy_kq_l_row(float *L_row, const float *D_row,
                                   const float *KQ_row, int b, int fast_approx) {
    if (fast_approx) {
        int r = 0;
        for (; r + 4 <= b + 1; r += 4)
            vst1q_f32(L_row + r, vmulq_f32(vld1q_f32(D_row + r), vld1q_f32(KQ_row + r)));
        for (; r <= b; r++) L_row[r] = D_row[r] * KQ_row[r];
        return;
    }
    for (int r = 0; r <= b; r++) L_row[r] = D_row[r] * KQ_row[r];
}

static inline void cpu_wy_core_row(float *core_ht, const float *p_row,
                                   float Delta[64][128], const float *L_row,
                                   int b, float eg, float inv_sqrt_dim, int fast_approx) {
    if (fast_approx) {
        float32x4_t veg = vdupq_n_f32(eg), vis = vdupq_n_f32(inv_sqrt_dim);
        for (int j = 0; j < 128; j += 16) {
            float32x4_t o0 = vmulq_f32(veg, vld1q_f32(p_row + j +  0));
            float32x4_t o1 = vmulq_f32(veg, vld1q_f32(p_row + j +  4));
            float32x4_t o2 = vmulq_f32(veg, vld1q_f32(p_row + j +  8));
            float32x4_t o3 = vmulq_f32(veg, vld1q_f32(p_row + j + 12));
            for (int r = 0; r <= b; r++) {
                float mr = L_row[r];
                o0 = vfmaq_n_f32(o0, vld1q_f32(Delta[r] + j +  0), mr);
                o1 = vfmaq_n_f32(o1, vld1q_f32(Delta[r] + j +  4), mr);
                o2 = vfmaq_n_f32(o2, vld1q_f32(Delta[r] + j +  8), mr);
                o3 = vfmaq_n_f32(o3, vld1q_f32(Delta[r] + j + 12), mr);
            }
            vst1q_f32(core_ht + j +  0, vmulq_f32(o0, vis));
            vst1q_f32(core_ht + j +  4, vmulq_f32(o1, vis));
            vst1q_f32(core_ht + j +  8, vmulq_f32(o2, vis));
            vst1q_f32(core_ht + j + 12, vmulq_f32(o3, vis));
        }
        return;
    }
    for (int j = 0; j < 128; j++) {
        float oj = eg * p_row[j];
        for (int r = 0; r <= b; r++) oj += L_row[r] * Delta[r][j];
        core_ht[j] = oj * inv_sqrt_dim;
    }
}

static inline void cpu_wy_scale_delta_128(float *row, float ds, int fast_approx) {
    if (fast_approx) {
        for (int j = 0; j < 128; j += 4)
            vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(row + j), ds));
        return;
    }
    for (int j = 0; j < 128; j++) row[j] *= ds;
}

static inline void cpu_wy_rank_b_update(float *h_work, const float *s_prev,
                                        float K_blk[64][128], float Delta[64][128],
                                        int B, int j, float eg_end, int fast_approx) {
    if (fast_approx) {
        float32x4_t veg = vdupq_n_f32(eg_end);
        for (int i = 0; i < 128; i += 16) {
            float32x4_t s00 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  0));
            float32x4_t s01 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  4));
            float32x4_t s02 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  8));
            float32x4_t s03 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i + 12));
            float32x4_t s10 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  0));
            float32x4_t s11 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  4));
            float32x4_t s12 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  8));
            float32x4_t s13 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i + 12));
            float32x4_t s20 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  0));
            float32x4_t s21 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  4));
            float32x4_t s22 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  8));
            float32x4_t s23 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i + 12));
            float32x4_t s30 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  0));
            float32x4_t s31 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  4));
            float32x4_t s32 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  8));
            float32x4_t s33 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i + 12));
            for (int r = 0; r < B; r++) {
                float32x4_t k0 = vld1q_f32(K_blk[r] + i +  0), k1 = vld1q_f32(K_blk[r] + i +  4);
                float32x4_t k2 = vld1q_f32(K_blk[r] + i +  8), k3 = vld1q_f32(K_blk[r] + i + 12);
                float d0 = Delta[r][j + 0], d1 = Delta[r][j + 1];
                float d2 = Delta[r][j + 2], d3 = Delta[r][j + 3];
                s00 = vfmaq_n_f32(s00, k0, d0); s01 = vfmaq_n_f32(s01, k1, d0); s02 = vfmaq_n_f32(s02, k2, d0); s03 = vfmaq_n_f32(s03, k3, d0);
                s10 = vfmaq_n_f32(s10, k0, d1); s11 = vfmaq_n_f32(s11, k1, d1); s12 = vfmaq_n_f32(s12, k2, d1); s13 = vfmaq_n_f32(s13, k3, d1);
                s20 = vfmaq_n_f32(s20, k0, d2); s21 = vfmaq_n_f32(s21, k1, d2); s22 = vfmaq_n_f32(s22, k2, d2); s23 = vfmaq_n_f32(s23, k3, d2);
                s30 = vfmaq_n_f32(s30, k0, d3); s31 = vfmaq_n_f32(s31, k1, d3); s32 = vfmaq_n_f32(s32, k2, d3); s33 = vfmaq_n_f32(s33, k3, d3);
            }
            vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  0, s00); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  4, s01);
            vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  8, s02); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i + 12, s03);
            vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  0, s10); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  4, s11);
            vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  8, s12); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i + 12, s13);
            vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  0, s20); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  4, s21);
            vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  8, s22); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i + 12, s23);
            vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  0, s30); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  4, s31);
            vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  8, s32); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i + 12, s33);
        }
        return;
    }
    for (int dj = 0; dj < 4; dj++) {
        float *dr = h_work + (size_t)(j + dj) * 128u;
        const float *sr = s_prev + (size_t)(j + dj) * 128u;
        for (int i = 0; i < 128; i++) dr[i] = eg_end * sr[i];
        for (int r = 0; r < B; r++) {
            float d_rj = Delta[r][j + dj];
            for (int i = 0; i < 128; i++) dr[i] += d_rj * K_blk[r][i];
        }
    }
}

static inline void cpu_gdn_rmsnorm128_sigmoid(float *core_ht, const float *gamma,
                                              const float *z_ht, float eps,
                                              int fast_approx) {
    if (fast_approx) {
        cix_rms_norm_inplace_neon(core_ht, gamma, 128u, eps);
        float sig_z[128];
        cix_sigmoid_vec_neon(sig_z, z_ht, 128u);
        for (int d = 0; d < 128; d += 4)
            vst1q_f32(core_ht + d, vmulq_f32(vld1q_f32(core_ht + d), vld1q_f32(sig_z + d)));
        return;
    }
    cpu_rms_norm_inplace(core_ht, gamma, 128u, eps, 0);
    for (int d = 0; d < 128; d++) core_ht[d] *= 1.0f / (1.0f + expf(-z_ht[d]));
}

static inline void cpu_kv_store_f32_to_f16_512(uint16_t *dst, const float *src,
                                               uint16_t (*f16_fn)(float)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) f16_fn;
    for (int d = 0; d < 512; d += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + d + 0));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + d + 4));
        vst1q_u16(dst + d, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
#else
    for (int d = 0; d < 512; d++) dst[d] = f16_fn(src[d]);
#endif
}

static inline float cpu_qsa_dot_256_f16(const float *q, const uint16_t *k,
                                        float (*f32_fn)(uint16_t)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) f32_fn;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 256; d += 16) {
        float16x8_t kh0 = vreinterpretq_f16_u16(vld1q_u16(k + d + 0));
        float16x8_t kh1 = vreinterpretq_f16_u16(vld1q_u16(k + d + 8));
        a0 = vfmaq_f32(a0, vld1q_f32(q + d +  0), vcvt_f32_f16(vget_low_f16(kh0)));
        a1 = vfmaq_f32(a1, vld1q_f32(q + d +  4), vcvt_f32_f16(vget_high_f16(kh0)));
        a2 = vfmaq_f32(a2, vld1q_f32(q + d +  8), vcvt_f32_f16(vget_low_f16(kh1)));
        a3 = vfmaq_f32(a3, vld1q_f32(q + d + 12), vcvt_f32_f16(vget_high_f16(kh1)));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float dot = 0.0f;
    for (int d = 0; d < 256; d++) dot += q[d] * f32_fn(k[d]);
    return dot;
#endif
}

static inline void cpu_qsa_dot8_256_f16(const float *q_group_base, const uint16_t *k,
                                        float scale, float out8[8],
                                        float (*f32_fn)(uint16_t)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) f32_fn;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    float32x4_t s4 = vdupq_n_f32(0.0f), s5 = vdupq_n_f32(0.0f);
    float32x4_t s6 = vdupq_n_f32(0.0f), s7 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 256; d += 8) {
        float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(k + d));
        float32x4_t kv0 = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t kv1 = vcvt_f32_f16(vget_high_f16(kh));
        s0 = vfmaq_f32(vfmaq_f32(s0, vld1q_f32(q_group_base + 0 * 512 + d), kv0), vld1q_f32(q_group_base + 0 * 512 + d + 4), kv1);
        s1 = vfmaq_f32(vfmaq_f32(s1, vld1q_f32(q_group_base + 1 * 512 + d), kv0), vld1q_f32(q_group_base + 1 * 512 + d + 4), kv1);
        s2 = vfmaq_f32(vfmaq_f32(s2, vld1q_f32(q_group_base + 2 * 512 + d), kv0), vld1q_f32(q_group_base + 2 * 512 + d + 4), kv1);
        s3 = vfmaq_f32(vfmaq_f32(s3, vld1q_f32(q_group_base + 3 * 512 + d), kv0), vld1q_f32(q_group_base + 3 * 512 + d + 4), kv1);
        s4 = vfmaq_f32(vfmaq_f32(s4, vld1q_f32(q_group_base + 4 * 512 + d), kv0), vld1q_f32(q_group_base + 4 * 512 + d + 4), kv1);
        s5 = vfmaq_f32(vfmaq_f32(s5, vld1q_f32(q_group_base + 5 * 512 + d), kv0), vld1q_f32(q_group_base + 5 * 512 + d + 4), kv1);
        s6 = vfmaq_f32(vfmaq_f32(s6, vld1q_f32(q_group_base + 6 * 512 + d), kv0), vld1q_f32(q_group_base + 6 * 512 + d + 4), kv1);
        s7 = vfmaq_f32(vfmaq_f32(s7, vld1q_f32(q_group_base + 7 * 512 + d), kv0), vld1q_f32(q_group_base + 7 * 512 + d + 4), kv1);
    }
    out8[0] = vaddvq_f32(s0) * scale; out8[1] = vaddvq_f32(s1) * scale;
    out8[2] = vaddvq_f32(s2) * scale; out8[3] = vaddvq_f32(s3) * scale;
    out8[4] = vaddvq_f32(s4) * scale; out8[5] = vaddvq_f32(s5) * scale;
    out8[6] = vaddvq_f32(s6) * scale; out8[7] = vaddvq_f32(s7) * scale;
#else
    for (int g = 0; g < 8; g++) out8[g] = cpu_qsa_dot_256_f16(q_group_base + g * 512, k, f32_fn) * scale;
#endif
}

static inline float cpu_qsa_exp_sum_scale(float *row, int n, float max_val, int fast_approx) {
    if (fast_approx) {
        float32x4_t vmax = vdupq_n_f32(max_val);
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            float32x4_t ve = cix_exp_ps_neon(vsubq_f32(vld1q_f32(row + j), vmax));
            vst1q_f32(row + j, ve);
            vsum = vaddq_f32(vsum, ve);
        }
        float denom = vaddvq_f32(vsum);
        for (; j < n; j++) {
            row[j] = expf(row[j] - max_val);
            denom += row[j];
        }
        float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
        j = 0;
        for (; j + 4 <= n; j += 4) vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(row + j), inv));
        for (; j < n; j++) row[j] *= inv;
        return denom;
    }
    float denom = 0.0f;
    for (int j = 0; j < n; j++) {
        row[j] = expf(row[j] - max_val);
        denom += row[j];
    }
    float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    for (int j = 0; j < n; j++) row[j] *= inv;
    return denom;
}

static inline void cpu_qsa_acc8_v_256_f16(const uint16_t *v_base, const int *sel,
                                          int j_len, int kh,
                                          const float *scores, size_t score_stride,
                                          float out_acc[8][256],
                                          float (*f32_fn)(uint16_t)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) f32_fn;
    const size_t kh_off = (size_t) kh * 256u;
    const float *sc0 = scores + 0u * score_stride, *sc1 = scores + 1u * score_stride;
    const float *sc2 = scores + 2u * score_stride, *sc3 = scores + 3u * score_stride;
    const float *sc4 = scores + 4u * score_stride, *sc5 = scores + 5u * score_stride;
    const float *sc6 = scores + 6u * score_stride, *sc7 = scores + 7u * score_stride;
    for (int d = 0; d < 256; d += 8) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
        float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f);
        float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f);
        float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f);
        float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f);
        for (int jj = 0; jj < j_len; jj++) {
            const uint16_t *vp = v_base + (size_t) sel[jj] * 512u + kh_off + d;
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp));
            float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh));
            float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh));
            float w0 = sc0[jj], w1 = sc1[jj], w2 = sc2[jj], w3 = sc3[jj];
            float w4 = sc4[jj], w5 = sc5[jj], w6 = sc6[jj], w7 = sc7[jj];
            c00 = vfmaq_n_f32(c00, v0, w0); c01 = vfmaq_n_f32(c01, v1, w0);
            c10 = vfmaq_n_f32(c10, v0, w1); c11 = vfmaq_n_f32(c11, v1, w1);
            c20 = vfmaq_n_f32(c20, v0, w2); c21 = vfmaq_n_f32(c21, v1, w2);
            c30 = vfmaq_n_f32(c30, v0, w3); c31 = vfmaq_n_f32(c31, v1, w3);
            c40 = vfmaq_n_f32(c40, v0, w4); c41 = vfmaq_n_f32(c41, v1, w4);
            c50 = vfmaq_n_f32(c50, v0, w5); c51 = vfmaq_n_f32(c51, v1, w5);
            c60 = vfmaq_n_f32(c60, v0, w6); c61 = vfmaq_n_f32(c61, v1, w6);
            c70 = vfmaq_n_f32(c70, v0, w7); c71 = vfmaq_n_f32(c71, v1, w7);
        }
        vst1q_f32(out_acc[0] + d, c00); vst1q_f32(out_acc[0] + d + 4, c01);
        vst1q_f32(out_acc[1] + d, c10); vst1q_f32(out_acc[1] + d + 4, c11);
        vst1q_f32(out_acc[2] + d, c20); vst1q_f32(out_acc[2] + d + 4, c21);
        vst1q_f32(out_acc[3] + d, c30); vst1q_f32(out_acc[3] + d + 4, c31);
        vst1q_f32(out_acc[4] + d, c40); vst1q_f32(out_acc[4] + d + 4, c41);
        vst1q_f32(out_acc[5] + d, c50); vst1q_f32(out_acc[5] + d + 4, c51);
        vst1q_f32(out_acc[6] + d, c60); vst1q_f32(out_acc[6] + d + 4, c61);
        vst1q_f32(out_acc[7] + d, c70); vst1q_f32(out_acc[7] + d + 4, c71);
    }
#else
    memset(out_acc, 0, 8u * 256u * sizeof(float));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *vp = v_base + (size_t) sel[jj] * 512u + (size_t) kh * 256u;
        float vf[256];
        for (int d = 0; d < 256; d++) vf[d] = f32_fn(vp[d]);
        for (int g = 0; g < 8; g++) {
            float w = scores[(size_t) g * score_stride + (size_t) jj];
            for (int d = 0; d < 256; d++) out_acc[g][d] += w * vf[d];
        }
    }
#endif
}

static inline void cpu_qsa_acc8_v_f64(const uint16_t *v_base, const int *sel,
                                      int j_len, int kh,
                                      const float *scores, size_t score_stride,
                                      const float inv_s[8],
                                      double out_acc[8][256],
                                      float (*f32_fn)(uint16_t)) {
    memset(out_acc, 0, 8u * 256u * sizeof(double));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *vp = v_base + (size_t) sel[jj] * 512u + (size_t) kh * 256u;
        for (int g = 0; g < 8; g++) {
            double weight = (double)(scores[(size_t) g * score_stride + (size_t) jj] * inv_s[g]);
#if defined(__ARM_FP16_FORMAT_IEEE)
            (void) f32_fn;
            float64x2_t wv = vdupq_n_f64(weight);
            for (int d = 0; d < 256; d += 4) {
                float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vp + d)));
                vst1q_f64(out_acc[g] + d + 0, vaddq_f64(vld1q_f64(out_acc[g] + d + 0), vmulq_f64(vcvt_f64_f32(vget_low_f32(vf)),  wv)));
                vst1q_f64(out_acc[g] + d + 2, vaddq_f64(vld1q_f64(out_acc[g] + d + 2), vmulq_f64(vcvt_f64_f32(vget_high_f32(vf)), wv)));
            }
#else
            for (int d = 0; d < 256; d++) out_acc[g][d] += weight * (double) f32_fn(vp[d]);
#endif
        }
    }
}

static inline void cpu_qsa_acc1_v_f64(double *acc, const uint16_t *v,
                                      double weight, float (*f32_fn)(uint16_t)) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    (void) f32_fn;
    float64x2_t wv = vdupq_n_f64(weight);
    for (int d = 0; d < 256; d += 4) {
        float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + d)));
        vst1q_f64(acc + d + 0, vaddq_f64(vld1q_f64(acc + d + 0), vmulq_f64(vcvt_f64_f32(vget_low_f32(vf)),  wv)));
        vst1q_f64(acc + d + 2, vaddq_f64(vld1q_f64(acc + d + 2), vmulq_f64(vcvt_f64_f32(vget_high_f32(vf)), wv)));
    }
#else
    for (int d = 0; d < 256; d++) acc[d] += weight * (double) f32_fn(v[d]);
#endif
}

static inline void cpu_qsa_mul_sigmoid_256(float *dst, const float *src,
                                           float scale, const float *gate,
                                           int fast_approx) {
    if (fast_approx) {
        float sig_g[256];
        cix_sigmoid_vec_neon(sig_g, gate, 256u);
        for (int d = 0; d < 256; d += 4) {
            vst1q_f32(dst + d, vmulq_f32(vmulq_n_f32(vld1q_f32(src + d), scale), vld1q_f32(sig_g + d)));
        }
        return;
    }
    for (int d = 0; d < 256; d++) {
        dst[d] = (src[d] * scale) * (1.0f / (1.0f + expf(-gate[d])));
    }
}

static inline void cpu_qsa_f64_mul_sigmoid_256(float *dst, const double *acc,
                                               const float *gate, int fast_approx) {
    if (fast_approx) {
        float sig_g[256];
        cix_sigmoid_vec_neon(sig_g, gate, 256u);
        for (int d = 0; d < 256; d++) dst[d] = (float) acc[d] * sig_g[d];
        return;
    }
    for (int d = 0; d < 256; d++) {
        dst[d] = (float) acc[d] * (1.0f / (1.0f + expf(-gate[d])));
    }
}

static inline int cpu_spec_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    if (n < 16) {
        for (int i = 1; i < n; i++) if (logits[i] > best_v) { best = i; best_v = logits[i]; }
        return best;
    }
    float32x4_t vb = vdupq_n_f32(best_v);
    int i = 1;
    for (; i < n && (i & 3) != 0; i++) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; vb = vdupq_n_f32(best_v); }
    }
    for (; i + 15 < n; i += 16) {
        float32x4_t m01 = vmaxnmq_f32(vld1q_f32(logits + i + 0), vld1q_f32(logits + i +  4));
        float32x4_t m23 = vmaxnmq_f32(vld1q_f32(logits + i + 8), vld1q_f32(logits + i + 12));
        if (__builtin_expect(vmaxvq_u32(vcgtq_f32(vmaxnmq_f32(m01, m23), vb)) != 0u, 0)) {
            for (int k = 0; k < 16; k++) {
                float x = logits[i + k];
                if (x > best_v) { best_v = x; best = i + k; }
            }
            vb = vdupq_n_f32(best_v);
        }
    }
    for (; i < n; i++) if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    return best;
}

static inline float cpu_spec_max_logit(const float *logits, int n) {
    if (n < 16) {
        float b = logits[0];
        for (int i = 1; i < n; i++) if (logits[i] > b) b = logits[i];
        return b;
    }
    float32x4_t m0 = vld1q_f32(logits), m1 = m0, m2 = m0, m3 = m0;
    int i = 4;
    for (; i + 15 < n; i += 16) {
        m0 = vmaxnmq_f32(m0, vld1q_f32(logits + i +  0));
        m1 = vmaxnmq_f32(m1, vld1q_f32(logits + i +  4));
        m2 = vmaxnmq_f32(m2, vld1q_f32(logits + i +  8));
        m3 = vmaxnmq_f32(m3, vld1q_f32(logits + i + 12));
    }
    float best = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m0, m1), vmaxnmq_f32(m2, m3)));
    for (; i < n; i++) if (logits[i] > best) best = logits[i];
    return best;
}

static inline int cpu_spec_topk_scan(const float *logits, int vocab_size, int K,
                                     float min_logit, int *out_ids, float *out_logits) {
    int n = 0;
    float floor_l = min_logit;
    int i = 0;
    for (; i < vocab_size && n < K; i++) {
        float v = logits[i];
        if (v < floor_l) continue;
        int pos = n++;
        while (pos > 0 && v > out_logits[pos - 1]) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos]    = out_ids[pos - 1];
            pos--;
        }
        out_ids[pos] = i; out_logits[pos] = v;
        if (n == K) floor_l = out_logits[K - 1] > min_logit ? out_logits[K - 1] : min_logit;
    }
    float32x4_t vfl = vdupq_n_f32(floor_l);
    for (; i + 15 < vocab_size; i += 16) {
        float32x4_t m01 = vmaxnmq_f32(vld1q_f32(logits + i + 0), vld1q_f32(logits + i +  4));
        float32x4_t m23 = vmaxnmq_f32(vld1q_f32(logits + i + 8), vld1q_f32(logits + i + 12));
        if (__builtin_expect(vmaxvq_u32(vcgtq_f32(vmaxnmq_f32(m01, m23), vfl)) != 0u, 0)) {
            for (int k = 0; k < 16; k++) {
                float v = logits[i + k];
                if (v <= floor_l) continue;
                int pos = K - 1;
                while (pos > 0 && v > out_logits[pos - 1]) {
                    out_logits[pos] = out_logits[pos - 1];
                    out_ids[pos]    = out_ids[pos - 1];
                    pos--;
                }
                out_ids[pos] = i + k; out_logits[pos] = v;
                floor_l = out_logits[K - 1] > min_logit ? out_logits[K - 1] : min_logit;
            }
            vfl = vdupq_n_f32(floor_l);
        }
    }
    for (; i < vocab_size; i++) {
        float v = logits[i];
        if (v <= floor_l) continue;
        int pos = K - 1;
        while (pos > 0 && v > out_logits[pos - 1]) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos]    = out_ids[pos - 1];
            pos--;
        }
        out_ids[pos] = i; out_logits[pos] = v;
        floor_l = out_logits[K - 1] > min_logit ? out_logits[K - 1] : min_logit;
    }
    return n;
}

static inline void cpu_vit_gelu_range(float *buf, size_t beg, size_t end) {
    const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
    const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    size_t i = beg;
    for (; i + 4u <= end; i += 4u) {
        float32x4_t vx = vld1q_f32(buf + i);
        float32x4_t x2 = vmulq_f32(vx, vx);
        float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
        vst1q_f32(buf + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
    }
    for (; i < end; i++) {
        float x = buf[i];
        buf[i] = 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
    }
}

static inline void cpu_vit_bias_gelu_pad(const float *x, const float *bias,
                                         float *dst, size_t k_src, size_t k_pad) {
    const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
    const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4u <= k_src; i += 4u) {
        float32x4_t vx = vaddq_f32(vld1q_f32(x + i), vld1q_f32(bias + i));
        float32x4_t x2 = vmulq_f32(vx, vx);
        float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
        vst1q_f32(dst + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
    }
    for (; i < k_src; i++) {
        float v = x[i] + bias[i];
        dst[i] = 0.5f * v * (1.0f + tanhf(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
    }
    for (; i < k_pad; i++) dst[i] = 0.0f;
}

static inline float32x4_t cix_dot72_4q_neon(const float *q0, const float *q1,
                                            const float *q2, const float *q3,
                                            const float *kj, float32x4_t vscale) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 72; d += 4) {
        float32x4_t vk = vld1q_f32(kj + d);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
    }
    float32x4_t r = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
    return vmulq_f32(r, vscale);
}

static inline void cpu_vit_score_tile(float q_loc[8][72], size_t qn,
                                      const float *kh_base, size_t j0, size_t bk,
                                      float kq_scale, float s_blk[8][64], float b_max[8]) {
    if (qn == 8u) {
        const float32x4_t vsc = vdupq_n_f32(kq_scale);
        float32x4_t vm03 = vld1q_f32(b_max + 0);
        float32x4_t vm47 = vld1q_f32(b_max + 4);
        for (size_t j = 0; j < bk; j++) {
            const float *kj = kh_base + (j0 + j) * 72u;
            float32x4_t s03 = cix_dot72_4q_neon(q_loc[0], q_loc[1], q_loc[2], q_loc[3], kj, vsc);
            float32x4_t s47 = cix_dot72_4q_neon(q_loc[4], q_loc[5], q_loc[6], q_loc[7], kj, vsc);
            vm03 = vmaxnmq_f32(vm03, s03);
            vm47 = vmaxnmq_f32(vm47, s47);
            float t03[4], t47[4];
            vst1q_f32(t03, s03); vst1q_f32(t47, s47);
            s_blk[0][j] = t03[0]; s_blk[1][j] = t03[1]; s_blk[2][j] = t03[2]; s_blk[3][j] = t03[3];
            s_blk[4][j] = t47[0]; s_blk[5][j] = t47[1]; s_blk[6][j] = t47[2]; s_blk[7][j] = t47[3];
        }
        vst1q_f32(b_max + 0, vm03);
        vst1q_f32(b_max + 4, vm47);
        return;
    }
    for (size_t j = 0; j < bk; j++) {
        const float *kj = kh_base + (j0 + j) * 72u;
        for (size_t r = 0; r < qn; r++) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int d = 0; d < 72; d += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(q_loc[r] + d),     vld1q_f32(kj + d));
                a1 = vfmaq_f32(a1, vld1q_f32(q_loc[r] + d + 4), vld1q_f32(kj + d + 4));
            }
            float sc = vaddvq_f32(vaddq_f32(a0, a1)) * kq_scale;
            s_blk[r][j] = sc;
            if (sc > b_max[r]) b_max[r] = sc;
        }
    }
}

static inline float cpu_vit_online_softmax_acc(float *o_acc_r, float *s_blk_r,
                                               const float *vh_base, size_t j0, size_t bk,
                                               float m_new, float alpha, float l_prev) {
    float32x4_t valpha = vdupq_n_f32(alpha);
    for (int d = 0; d < 72; d += 4) vst1q_f32(o_acc_r + d, vmulq_f32(vld1q_f32(o_acc_r + d), valpha));
    float l_new = l_prev * alpha;
    float32x4_t vm = vdupq_n_f32(m_new), vlsum = vdupq_n_f32(0.0f);
    size_t j = 0;
    for (; j + 4u <= bk; j += 4u) {
        float32x4_t ve = cix_exp_ps_neon(vsubq_f32(vld1q_f32(s_blk_r + j), vm));
        vst1q_f32(s_blk_r + j, ve);
        vlsum = vaddq_f32(vlsum, ve);
    }
    l_new += vaddvq_f32(vlsum);
    for (; j < bk; j++) {
        float e = expf(s_blk_r[j] - m_new);
        s_blk_r[j] = e;
        l_new += e;
    }
    for (j = 0; j < bk; j++) {
        float w = s_blk_r[j];
        const float *vj = vh_base + (j0 + j) * 72u;
        for (int d = 0; d < 72; d += 8) {
            vst1q_f32(o_acc_r + d + 0, vfmaq_n_f32(vld1q_f32(o_acc_r + d + 0), vld1q_f32(vj + d + 0), w));
            vst1q_f32(o_acc_r + d + 4, vfmaq_n_f32(vld1q_f32(o_acc_r + d + 4), vld1q_f32(vj + d + 4), w));
        }
    }
    return l_new;
}

#endif /* QWEN4_CPU_ARCH_H */
