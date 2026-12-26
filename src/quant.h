#ifndef ZHOUYI_QUANT_H
#define ZHOUYI_QUANT_H

/*
 * Consolidated numeric conversions, GGUF block dequantizers, Zhouyi q4m weight
 * packer, and reference CPU matmuls.
 *
 * Weight formats in Qwen4-35B-A3B-Q2_K-ggml-org:
 *   - Routed gate / up: Q2_K (type 10), 84 B per 256 weights
 *   - Routed down:      Q4_K (type 12), 144 B per 256 weights -> q4m NPU stream
 *   - Shared expert, embeddings, LM head, attn/ssm dense: Q8_0 (type 8), 34 B / 32 weights
 *   - FFN/head HC & SSM beta_alpha: BF16 (type 30), 2 B / weight
 *   - PLE global table: IQ4_NL (type 20), 18 B / 32 weights
 *   - Norms, router gates, shared scalar gate: F32 (type 0), 4 B / weight
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static inline int qwen4_compact_hc_enabled(void) {
    const char *v = getenv("QWEN4_COMPACT_HC");
    return v && (*v == '1' || *v == 'y' || *v == 'Y' || *v == 't' || *v == 'T');
}

/* IEEE-754 half / bfloat16 conversions (exact subnormals, round-to-nearest-even, NaN preserving) */
uint16_t q4k_f32_to_f16(float f);
float    q4k_f16_to_f32(uint16_t h);
float    bf16_to_f32(uint16_t b);
uint16_t f32_to_bf16(float f);

static inline float f16_to_f32_fast(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 x;
    memcpy(&x, &h, 2);
    return (float) x;
#else
    return q4k_f16_to_f32(h);
#endif
}

static inline float bf16_to_f32_fast(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Capacity-aware OpenMP partitioning for heterogeneous (P+E / big.LITTLE) CPU teams. */
int  qwen4_omp_perf_threads(void);
void qwen4_omp_range(size_t total, int tid, int nth, size_t *out_beg, size_t *out_end);

/* Q4_K (144 B -> 256 weights) + Zhouyi gemm_gs q4m packer */
void    q4k_superblock(const uint8_t blk[144], uint8_t u[256], float a[8], float b[8]);
size_t  q4k_pack_expert_bytes(size_t N, size_t K, size_t ns);
size_t  q4k_pack_expert(const uint8_t *w, size_t N, size_t K, size_t ns, uint8_t *out);
int64_t q4k_dequant_to_f32(const uint8_t *src, int64_t num_blocks, float *dst);

/* Q2_K (84 B -> 256 weights) + Zhouyi gemm_gs native 2-bit q2k packer */
void    q2k_deblock(const uint8_t blk[84], float out[256]);
size_t  q2k_pack_expert_bytes(size_t N, size_t K, size_t ns);
size_t  q2k_pack_expert(const uint8_t *w, size_t N, size_t K, size_t ns, uint8_t *out);
int64_t q2k_dequant_tensor(const uint8_t *src, int64_t num_blocks, uint16_t *dst);
int64_t q2k_dequant_to_f32(const uint8_t *src, int64_t num_blocks, float *dst);

/* Q8_0 (34 B -> 32 weights) + Zhouyi gemm_gs native q8f packer */
size_t  q8_size(size_t num_elements);
int     q8_dequant(const uint8_t *src, float *dst, size_t num_elements);
void    q8_0_quant_row(const float *x, uint8_t *out, size_t K);
size_t  q8_0_pack_q8f_bytes(size_t N, size_t K, size_t ns);
size_t  q8_0_pack_q8f_matrix(const uint8_t *w_q8, size_t N, size_t K, size_t ns, uint8_t *out);

/* IQ4_NL (18 B -> 32 weights, used by per_layer_token_embd.weight) */
int     iq4_nl_dequant_row(const uint8_t *src, float *dst, size_t num_elements);

/* Reference CPU matrix multiplications: C[M, N] = A[M, K] @ B[N, K]^T
 * Note: GGML weight tensor with dims [K, N] has N rows of K contiguous elements! */
int matmul_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K);
int matmul_q8_0_prequant(const uint8_t *A_q8, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t K);
int matmul_q8_0_prequant_cpu(const uint8_t *A, const uint8_t *B, float *C, size_t M, size_t N, size_t K);
int matmul_q8_0_prequant_cols_cpu(const uint8_t *A_q8, const uint8_t *B_q8, float *C,
                                  size_t M, size_t N, size_t ldc, size_t K);
int matmul_multi_q8_0_prequant_cpu(const uint8_t *A_q8, size_t n_mats,
                                   const uint8_t *const *B_list, const size_t *N_list,
                                   float *const *C_list, size_t M, size_t K);
int matmul_q8_0_f32(const float *A, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t K);
int matmul_q8_0_f32_cols_cpu(const float *A, const uint8_t *B_q8, float *C,
                             size_t M, size_t N, size_t K, size_t col_beg, size_t col_end);
int matmul_q8_0_argmax_rows(const float *A, const uint8_t *B_q8,
                            size_t M, size_t N, size_t K, int *out_argmax);
int matmul_q8_0_argmax_cols_cpu(const float *A, const uint8_t *B_q8,
                                size_t M, size_t K, size_t col_beg, size_t col_end,
                                float *out_vals, int *out_ids);
int matmul_bf16_f32(const float *A, const uint16_t *B_bf16, float *C, size_t M, size_t N, size_t K);

/* Reconstruct CPU ggml's Q8_K activation quantization, then evaluate A_q8k @ B^T.
 * B is an independently dequantized F32 weight row panel. */
int matmul_f32_q8k_graph(const float *A, const float *B_f32, float *C,
                         size_t M, size_t N, size_t K);

/* Native K-quant dot products against CPU ggml's Q8_K activation representation. */
int matmul_q2k_q8k(const float *A, const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K);
int matmul_q4k_q8k(const float *A, const uint8_t *B_q4k, float *C, size_t M, size_t N, size_t K);
void q8k_quant_row(const float *x, uint8_t *out, size_t K);
int matmul_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q2k,
                            float *C, size_t M, size_t N, size_t K);
int matmul_q2k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                           const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K);
int matmul_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q4k,
                            float *C, size_t M, size_t N, size_t K);
int matmul_dual_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                 float *C0, float *C1, size_t M, size_t N, size_t K);
int matmul_dual_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                 float *C0, float *C1, size_t M, size_t N, size_t K);

/* Compact 2-bit coarse + exact-Q8_0/Q6_K top-K rescored speculative draft head (`10 B` per 32 weights) */
size_t q2h_row_bytes(size_t K);
int    q2h_pack_from_q8_0(const uint8_t *B_q8, uint8_t *B_q2h, size_t N, size_t K);
int    q2h_pack_from_any(const void *B_w, uint32_t w_type, uint8_t *B_q2h, size_t N, size_t K);
int    matmul_q2h_rescore_q8_0(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                               size_t N, size_t K, int *out_best_id, float *out_top1_prob);
int    matmul_q2h_rescore_q8_0_top2(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                                    size_t N, size_t K, int *out_best_id, float *out_top1_prob,
                                    int *out_top2_id, float *out_top2_prob);
int    matmul_q2h_rescore_q8_0_top32(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                                     size_t N, size_t K, int out_ids[32], float out_vals[32],
                                     int *out_n);
int    matmul_q2h_trunk_q8_0_rows(const float *A, const uint8_t *B_q2h, const uint8_t *B_q8,
                                  size_t M, size_t N, size_t K,
                                  float *out_logits, int *out_argmax_ids);
int    matmul_q8_0_rescore_row_ids(const float *arow, const uint8_t *B_q8,
                                   size_t N, size_t K, const int *ids, int n_ids,
                                   float *logits_row);
int    matmul_q2h_rescore_any(const float *arow, const uint8_t *B_q2h,
                              const void *B_w, uint32_t w_type,
                              size_t N, size_t K, int *out_best_id, float *out_top1_prob);

/*Polymorphic GGML linear & expert kernels (supports Q8_0, BF16, F32, Q2_K..Q6_K, IQ1..IQ4_XS) */
int    ggml_is_supported_linear_type(uint32_t w_type);
int    ggml_is_q8k_type(uint32_t w_type);
size_t ggml_weight_row_bytes(uint32_t w_type, size_t K);
int    ggml_dequant_row_f32(uint32_t w_type, const void *src, float *dst, size_t K);
int    matmul_any_f32(const float *A, const void *B, uint32_t w_type,
                      float *C, size_t M, size_t N, size_t K);
int    matmul_any_argmax_rows(const float *A, const void *B, uint32_t w_type,
                              size_t M, size_t N, size_t K, int *out_argmax);
int    matmul_q8k_any_prequant(const uint8_t *A_q8k, const void *B, uint32_t w_type,
                               float *C, size_t M, size_t N, size_t K);
int    matmul_q8k_any_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                              const void *B, uint32_t w_type,
                              float *C, size_t M, size_t N, size_t K);

/* Column-equilibrated BF16 -> Q8_0 quantizer (eliminates channel/singular-value outliers!) */
int    bf16_SmoothQuant_to_q8_0(const uint16_t *B_bf16, uint8_t *B_q8, float *out_col_scale,
                                size_t N, size_t K, float alpha);
int    q8_0_requant_q2k(const uint8_t *src_q8, uint8_t *dst_q2k, size_t n_rows, size_t K);
int    q8_0_requant_q4k(const uint8_t *src_q8, uint8_t *dst_q4k, size_t n_rows, size_t K);

#ifdef __ARM_FEATURE_SVE
void  q2h_dot_pair_sve128(const uint8_t *aq, const float *a2, const float *abias,
                          const uint8_t *r0, const uint8_t *r1, size_t npairs,
                          float *out0, float *out1);
float q2k_q8k_dot_sve128(const uint8_t *q2, const uint8_t *q8, size_t blocks);
void  q2k_q8k_dot_pair_sve128(const uint8_t *q2_0, const uint8_t *q2_1,
                              const uint8_t *q8, size_t blocks, float *out0, float *out1);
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
void  q4k_q8k_dot_2x1_sve128(const uint8_t *q4, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out2);
void  q4k_q8k_dot_4x1_sve128(const uint8_t *q4, const uint8_t *q8, size_t q8_stride,
                             size_t blocks, float *out4);
float q8_0_q8_0_dot_sve128(const uint8_t *aq, const uint8_t *bq, size_t blocks);
void q8_0_q8_0_dot_pair_sve128(const uint8_t *aq, const uint8_t *bq0,
                               const uint8_t *bq1, size_t blocks, float *out0, float *out1);
void q8_0_q8_0_dot_2x2_sve128(const uint8_t *aq, size_t aq_stride,
                              const uint8_t *bq0, const uint8_t *bq1,
                              size_t blocks, float *c0, float *c1, size_t c_col1_off);
void q8_0_q8_0_dot_3x2_sve128(const uint8_t *aq, size_t aq_stride,
                              const uint8_t *bq0, const uint8_t *bq1,
                              size_t blocks, float *c0, float *c1, float *c2,
                              size_t c_col1_off);
void q8_0_q8_0_dot_4x2_sve128(const uint8_t *aq, size_t aq_stride,
                              const uint8_t *bq0, const uint8_t *bq1,
                              size_t blocks, float *c0, float *c1, float *c2, float *c3,
                              size_t c_col1_off);
#endif

#endif /* ZHOUYI_QUANT_H */
