#ifndef QWEN4_ARM64_QUANT_SVE_H
#define QWEN4_ARM64_QUANT_SVE_H

/*
 * Arm64 (`SVE2 + I8MM + BF16 + FP16 + NEON`) low-level quantized kernels
 * (`src/cpu/arm64/quant_sve.{h,c}`).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__aarch64__)
#include <arm_neon.h>

/* Cephes degree-5 polynomial exp(x) on 4x FP32 lanes (< 2e-7 relative error, 0.0 on underflow). */
static inline float32x4_t cix_exp_ps_neon(float32x4_t x) {
    const float32x4_t x_hi  = vdupq_n_f32(88.3762626647949f);
    const float32x4_t x_lo  = vdupq_n_f32(-87.336544750402f);
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t c1    = vdupq_n_f32(0.693359375f);
    const float32x4_t c2    = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t p5    = vdupq_n_f32(1.9875691500e-4f);
    const float32x4_t p4    = vdupq_n_f32(1.3981999507e-3f);
    const float32x4_t p3    = vdupq_n_f32(8.3334519073e-3f);
    const float32x4_t p2    = vdupq_n_f32(4.1665795894e-2f);
    const float32x4_t p1    = vdupq_n_f32(1.6666665459e-1f);
    const float32x4_t p0    = vdupq_n_f32(5.0000001201e-1f);
    const float32x4_t one   = vdupq_n_f32(1.0f);

    uint32x4_t under = vcltq_f32(x, x_lo);
    x = vminq_f32(vmaxq_f32(x, x_lo), x_hi);
    float32x4_t fx = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(x, fx, c1), fx, c2);
    float32x4_t y  = vfmaq_f32(p4, p5, r);
    y = vfmaq_f32(p3, y, r);
    y = vfmaq_f32(p2, y, r);
    y = vfmaq_f32(p1, y, r);
    y = vfmaq_f32(p0, y, r);
    y = vfmaq_f32(vaddq_f32(r, one), y, vmulq_f32(r, r));
    int32x4_t emm0 = vaddq_s32(vcvtnq_s32_f32(fx), vdupq_n_s32(0x7f));
    y = vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(emm0, 23)));
    return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(y), under));
}

static inline void cix_silu_vec_neon(float *dst, const float *src, size_t n) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(src + i);
        vst1q_f32(dst + i, vdivq_f32(vx, vaddq_f32(one, cix_exp_ps_neon(vnegq_f32(vx)))));
    }
    for (; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + expf(-x));
    }
}

static inline void cix_sigmoid_vec_neon(float *dst, const float *src, size_t n) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(src + i);
        vst1q_f32(dst + i, vdivq_f32(one, vaddq_f32(one, cix_exp_ps_neon(vnegq_f32(vx)))));
    }
    for (; i < n; i++) {
        dst[i] = 1.0f / (1.0f + expf(-src[i]));
    }
}

static inline float cix_dot2048_neon(const float *a, const float *b) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 2048; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}

static inline void cix_rms_norm_inplace_neon(float *x, const float *gamma, size_t n, float eps) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4u);
        s0 = vfmaq_f32(s0, v0, v0);
        s1 = vfmaq_f32(s1, v1, v1);
    }
    float ss = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float) n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(gamma + i)));
    }
    for (; i < n; i++) x[i] = (x[i] * inv) * gamma[i];
}

static inline void cix_ssm_conv1d_128_neon(float *dst,
                                           const float *s0, const float *s1,
                                           const float *s2, const float *s3,
                                           const float *w0, const float *w1,
                                           const float *w2, const float *w3) {
    for (int d = 0; d < 128; d += 4) {
        float32x4_t acc = vmulq_f32(vld1q_f32(w0 + d), vld1q_f32(s0 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w1 + d), vld1q_f32(s1 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w2 + d), vld1q_f32(s2 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w3 + d), vld1q_f32(s3 + d));
        vst1q_f32(dst + d, acc);
    }
}

static inline void cix_ple_conv1d_8192_neon(float *dst,
                                            const float *s0, const float *s1,
                                            const float *s2, const float *s3,
                                            const float *w0, const float *w1,
                                            const float *w2, const float *w3) {
    for (int d = 0; d < 8192; d += 4) {
        float32x4_t acc = vmulq_f32(vld1q_f32(w0 + d), vld1q_f32(s0 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w1 + d), vld1q_f32(s1 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w2 + d), vld1q_f32(s2 + d));
        acc = vfmaq_f32(acc, vld1q_f32(w3 + d), vld1q_f32(s3 + d));
        vst1q_f32(dst + d, acc);
    }
}

typedef struct {
    float  d0, d1;
    int8_t qs[4][16];
} cix_q8_pack2_blk;

#ifdef __ARM_FEATURE_SVE
void  q2h_dot_pair_sve128(const uint8_t *aq, const float *a2, const float *abias,
                          const uint8_t *r0, const uint8_t *r1, size_t npairs,
                          float *out0, float *out1);
void  q2h_quad_sve128(const uint8_t *aq, const float *a2, const float *abias,
                      const uint8_t *w4, size_t q2h_stride, size_t npairs,
                      float out4[4]);
void  q2h_oct_sve128(const uint8_t *aq, const float *a2, const float *abias,
                     const uint8_t *w8, size_t q2h_stride, size_t npairs,
                     float out8[8]);
void  q2h_mx4_sve128(const uint8_t *aq_base, size_t aq_stride,
                     const float *a2_base, size_t a_stride, const float *abias_base,
                     size_t M, const uint8_t *w4, size_t q2h_stride, size_t npairs,
                     float *out_m4);

float q2k_q8k_dot_sve128(const uint8_t *q2, const uint8_t *q8, size_t blocks);
void  q2k_q8k_dot_pair_sve128(const uint8_t *q2_0, const uint8_t *q2_1,
                              const uint8_t *q8, size_t blocks, float *out0, float *out1);
void  q2k_q8k_dot_quad_sve128(const uint8_t *w0, const uint8_t *w1,
                              const uint8_t *w2, const uint8_t *w3,
                              const uint8_t *q8_all, size_t nb, float out4[4]);
void  q2k_q8k_dot_2x1_sve128(const uint8_t *q2, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out2);
void  q2k_q8k_dot_2ptrs_sve128(const uint8_t *q2, const uint8_t *q8_0, const uint8_t *q8_1,
                               size_t blocks, float *out2);
void  q2k_q8k_dot_4x1_sve128(const uint8_t *q2, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out4);
void  q2k_q8k_dot_4ptrs_sve128(const uint8_t *q2, const uint8_t *q8_0, const uint8_t *q8_1,
                               const uint8_t *q8_2, const uint8_t *q8_3,
                               size_t blocks, float *out4);

float q4k_q8k_dot_sve128(const uint8_t *q4, const uint8_t *q8, size_t blocks);
void  q4k_q8k_dot_pair_sve128(const uint8_t *q4_0, const uint8_t *q4_1,
                              const uint8_t *q8, size_t blocks, float *out0, float *out1);
void  q4k_q8k_dot_quad_sve128(const uint8_t *w0, const uint8_t *w1,
                              const uint8_t *w2, const uint8_t *w3,
                              const uint8_t *q8_all, size_t nb, float out4[4]);
void  q4k_q8k_dot_2x1_sve128(const uint8_t *q4, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out2);
void  q4k_q8k_dot_4x1_sve128(const uint8_t *q4, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out4);

float q8_0_q8_0_dot_sve128(const uint8_t *aq, const uint8_t *bq, size_t blocks);
void  q8_0_q8_0_dot_pair_sve128(const uint8_t *aq, const uint8_t *bq0,
                                const uint8_t *bq1, size_t blocks, float *out0, float *out1);
void  q8_0_q8_0_dot_quad_sve128(const uint8_t *aq_all,
                                const uint8_t *bq0_all, const uint8_t *bq1_all,
                                const uint8_t *bq2_all, const uint8_t *bq3_all,
                                size_t nb, float out4[4]);
void  q8_0_q8_0_dot_2x2_sve128(const uint8_t *aq, size_t aq_stride,
                               const uint8_t *bq0, const uint8_t *bq1,
                               size_t blocks, float *c0, float *c1, size_t c_col1_off);
void  q8_0_q8_0_dot_3x2_sve128(const uint8_t *aq, size_t aq_stride,
                               const uint8_t *bq0, const uint8_t *bq1,
                               size_t blocks, float *c0, float *c1, float *c2,
                               size_t c_col1_off);
void  q8_0_q8_0_dot_4x2_sve128(const uint8_t *aq, size_t aq_stride,
                               const uint8_t *bq0, const uint8_t *bq1,
                               size_t blocks, float *c0, float *c1, float *c2, float *c3,
                               size_t c_col1_off);
#endif

#ifdef __ARM_FEATURE_MATMUL_INT8
void cix_q8_pack2(const uint8_t *aq, size_t aq_stride, size_t valid_m, size_t nb,
                  cix_q8_pack2_blk *out);
void cix_q8_pack_mx4_i8mm(const cix_q8_pack2_blk *pk, size_t nb_stride,
                          size_t valid_m,
                          const uint8_t *b0, const uint8_t *b1,
                          const uint8_t *b2, const uint8_t *b3,
                          size_t nb, float *out_c, size_t ldc);
void cix_q2h_mx4_i8mm(const cix_q8_pack2_blk *pk, size_t nb_stride,
                      const float *a2_base, size_t a_stride, const float *abias_base,
                      size_t valid_m, const uint8_t *w4, size_t q2h_stride, size_t npairs,
                      float *out_m4);
int  cix_q4k_mm_i8mm_ex(const uint8_t *A_q8k, const size_t *row_indices, const uint8_t *B_q4k,
                        float *C, size_t M, size_t N, size_t ldc, size_t nb);
int  cix_q2k_mm_i8mm_ex(const uint8_t *A_q8k, const size_t *row_indices, const uint8_t *B_q2k,
                        float *C, size_t M, size_t N, size_t ldc, size_t nb);
int  cix_q4k_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B_q4k,
                     float *C, size_t M, size_t N, size_t ldc, size_t nb);
int  cix_q2k_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B_q2k,
                     float *C, size_t M, size_t N, size_t ldc, size_t nb);
int  cix_q2k_dual_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                          float *C0, float *C1, size_t M, size_t N, size_t nb);
#endif

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
int  cix_bf16_mm_2d(const uint16_t *A_bf16, const uint16_t *B_bf16,
                    float *C, size_t M, size_t N, size_t K);
#endif

int  cix_f32_mm_neon(const float *A, const float *B, float *C,
                     size_t M, size_t N, size_t K);

#endif /* __aarch64__ */

#endif /* QWEN4_ARM64_QUANT_SVE_H */
