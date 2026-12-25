#ifndef QWEN4_QUANT_SIMD_H
#define QWEN4_QUANT_SIMD_H
#if defined(__x86_64__)
#include <stddef.h>
#include <stdint.h>

typedef float (*qwen4_quant_dot)(const uint8_t *, const uint8_t *, size_t);
typedef void  (*qwen4_quant_pair)(const uint8_t *, const uint8_t *, const uint8_t *, size_t, float *, float *);
typedef void  (*qwen4_quant_quad)(const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *,
                                  const uint8_t *, size_t, float *);
typedef void  (*qwen4_k_mx1_fn)(const uint8_t *w, const uint8_t *const *q_ptrs, size_t m_rows,
                                size_t nb, float *out_m);
typedef void  (*qwen4_k_mx4_fn)(const uint8_t *aq, size_t rba, size_t m_rows,
                                const uint8_t *w0, const uint8_t *w1,
                                const uint8_t *w2, const uint8_t *w3,
                                size_t nb, float *C, size_t ldc);
typedef void  (*qwen4_q8_prep_fn)(const uint8_t *aq, size_t row_bytes, size_t m_rows, size_t nb,
                                  float *ad_out, int32_t *asum128_out);
typedef void  (*qwen4_q8_mx2_fn)(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                 const uint8_t *b0, const uint8_t *b1, size_t nb, size_t m_rows,
                                 float *c0, float *c1, float *c2, float *c3, size_t c_col1_off);
typedef struct {
    int32_t qs[8][8];
    float   ad[8];
    int32_t asum128[8];
} qwen4_q8_pack8_blk;

typedef struct {
    uint8_t qs[8][32];
    float   ad[8];
    int32_t asum128[8];
} qwen4_q8_pack4_blk;

typedef void  (*qwen4_q8_pack8_fn)(const uint8_t *aq, size_t row_bytes, size_t m_rows, size_t nb,
                                   qwen4_q8_pack8_blk *dst);
typedef void  (*qwen4_q8_pack8_mm_fn)(const qwen4_q8_pack8_blk *ap, size_t n_m8,
                                      const uint8_t *b_cols, size_t nb, float *c_col0, size_t ldc);
typedef void  (*qwen4_q8_pack4_fn)(const uint8_t *aq, size_t row_bytes, size_t valid_m, size_t nb,
                                   qwen4_q8_pack4_blk *dst);
typedef void  (*qwen4_q8_pack4_mm_fn)(const qwen4_q8_pack4_blk *ap, size_t valid_m,
                                      const uint8_t *w_cols, size_t row_bytes, size_t nb,
                                      float *C, size_t ldc);

typedef void  (*qwen4_q8_mx4_fn)(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                 const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                 size_t nb, size_t m_rows, float *c0, float *c1, float *c2, float *c3);
typedef void  (*qwen4_q8_mx8_fn)(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                 const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                 size_t nb, float *c_base, size_t ldc);
typedef void  (*qwen4_q2h_pair_fn)(const uint8_t *aq, const float *a2, const float *abias,
                                   const uint8_t *r0, const uint8_t *r1, size_t npairs,
                                   float *out0, float *out1);
typedef void  (*qwen4_q2h_quad_fn)(const uint8_t *aq, const float *a2, const float *abias,
                                   const uint8_t *r0, const uint8_t *r1,
                                   const uint8_t *r2, const uint8_t *r3,
                                   size_t npairs, float out4[4]);
typedef void  (*qwen4_q2h_oct_fn)(const uint8_t *aq, const float *a2, const float *abias,
                                  const uint8_t *rows, size_t stride, size_t npairs, float out8[8]);
typedef void  (*qwen4_q2h_mx4_fn)(const uint8_t *aq, size_t aq_stride,
                                  const float *a2, size_t a_stride, const float *abias,
                                  size_t M, const uint8_t *rows, size_t w_stride,
                                  size_t npairs, float *out_m4);
typedef int   (*qwen4_bf16_mm_fn)(const uint16_t *abf, const uint16_t *B_bf16, float *C,
                                  size_t M, size_t N, size_t K);
typedef int   (*qwen4_f16_mm_fn)(const float *A, const uint16_t *B_f16, float *C,
                                 size_t M, size_t N, size_t K);
typedef int   (*qwen4_f32_mm_fn)(const float *A, const float *B, float *C,
                                 size_t M, size_t N, size_t K);
typedef int   (*qwen4_kq_mm_fn)(const uint8_t *A_q8k, const uint8_t *B_kq, float *C,
                                size_t M, size_t N, size_t nb);
typedef int   (*qwen4_kq_dual_fn)(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                  float *C0, float *C1, size_t M, size_t N, size_t nb);
typedef void  (*qwen4_q8_quant_fn)(const float *x, uint8_t *qrow, size_t K);
typedef void  (*qwen4_vec_act_fn)(float *dst, const float *src, size_t n);

typedef struct {
    const char        *name;
    int                has_avx2;
    int                has_f16c;
    int                has_fma;
    qwen4_quant_dot    q8, q2k, q4k;
    qwen4_quant_pair   q2k_pair, q4k_pair;
    qwen4_quant_quad   q2k_quad, q4k_quad;
    qwen4_k_mx1_fn     q2k_mx1, q4k_mx1;
    qwen4_k_mx4_fn     q2k_mx4, q4k_mx4;
    qwen4_q8_prep_fn   q8_prep;
    qwen4_q8_mx2_fn    q8_mx2;
    qwen4_q8_mx4_fn      q8_mx4;
    qwen4_q8_mx8_fn      q8_mx8;
    qwen4_q8_pack8_fn    q8_pack8;
    qwen4_q8_pack8_mm_fn q8_pack8x8;
    qwen4_q8_pack8_mm_fn q8_pack8x4;
    qwen4_q8_pack4_fn    q8_pack4;
    qwen4_q8_pack4_mm_fn q8_pack4x8;
    qwen4_q2h_pair_fn  q2h_pair;
    qwen4_q2h_quad_fn  q2h_quad;
    qwen4_q2h_oct_fn   q2h_oct;
    qwen4_q2h_mx4_fn   q2h_mx4;
    qwen4_bf16_mm_fn   bf16_mm;
    qwen4_f16_mm_fn    f16_mm;
    qwen4_f32_mm_fn      f32_mm;
    qwen4_kq_mm_fn       q2k_mm_fast;
    qwen4_kq_mm_fn       q4k_mm_fast;
    qwen4_kq_dual_fn     q2k_dual_fast;
    qwen4_kq_dual_fn     q4k_dual_fast;
    qwen4_q8_quant_fn  q8_quant;
    qwen4_q8_quant_fn  q8k_quant;
    qwen4_vec_act_fn   silu_vec;
    qwen4_vec_act_fn   sigmoid_vec;
} qwen4_x86_kernels;

/* Auto-select unless QWEN4_X86_SIMD is scalar, avx2, or avx-vnni. */
const qwen4_x86_kernels *qwen4_x86_get_kernels(void);
#endif
#endif
