/*
 * Portable ISO C11 fallback CPU dispatch (`src/cpu/generic/cpu_ops.c`).
 * Returns `1` ("not handled") on all optional SIMD hooks so `src/*.c`
 * exercises its clean portable C reference paths.
 */

#include "cpu_simd.h"

int cpu_try_q8_0_quant_row(const float *src, uint8_t *dst, size_t K) {
    (void) src; (void) dst; (void) K; return 1;
}
int cpu_try_q8k_quant_row(const float *src, uint8_t *dst, size_t K) {
    (void) src; (void) dst; (void) K; return 1;
}
int cpu_try_matmul_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    (void) A; (void) B; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_f16_f32(const float *A, const uint16_t *B_f16, float *C, size_t M, size_t N, size_t K) {
    (void) A; (void) B_f16; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_bf16_f32(const uint16_t *A_bf16, const uint16_t *B_bf16, float *C, size_t M, size_t N, size_t K) {
    (void) A_bf16; (void) B_bf16; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_q8_0_prequant_cols(const uint8_t *aq, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t ldc, size_t K) {
    (void) aq; (void) B_q8; (void) C; (void) M; (void) N; (void) ldc; (void) K; return 1;
}
int cpu_try_matmul_multi_q8_0_prequant(const uint8_t *aq, size_t n_mats, const uint8_t *const *B_list, const size_t *N_list, float *const *C_list, size_t M, size_t K) {
    (void) aq; (void) n_mats; (void) B_list; (void) N_list; (void) C_list; (void) M; (void) K; return 1;
}
int cpu_try_matmul_q8_0_argmax_cols(const float *A, const uint8_t *B_q8, size_t M, size_t K, size_t col_beg, size_t col_end, float *out_vals, int *out_ids) {
    (void) A; (void) B_q8; (void) M; (void) K; (void) col_beg; (void) col_end; (void) out_vals; (void) out_ids; return 1;
}
int cpu_try_matmul_q8_0_argmax_rows(const float *A, const uint8_t *B_q8, size_t M, size_t N, size_t K, int *out_argmax) {
    (void) A; (void) B_q8; (void) M; (void) N; (void) K; (void) out_argmax; return 1;
}
int cpu_try_matmul_dual_q2k_q8k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0, float *C1, size_t M, size_t N, size_t K) {
    (void) A_q8k; (void) B0; (void) B1; (void) C0; (void) C1; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_dual_q4k_q8k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0, float *C1, size_t M, size_t N, size_t K) {
    (void) A_q8k; (void) B0; (void) B1; (void) C0; (void) C1; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K) {
    (void) A_q8k; (void) B_q2k; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_q2k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K) {
    (void) A_q8k_pool; (void) row_indices; (void) B_q2k; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q4k, float *C, size_t M, size_t N, size_t K) {
    (void) A_q8k; (void) B_q4k; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_matmul_q4k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *B_q4k, float *C, size_t M, size_t N, size_t K) {
    (void) A_q8k_pool; (void) row_indices; (void) B_q4k; (void) C; (void) M; (void) N; (void) K; return 1;
}
int cpu_try_q8_0_dot_row(const uint8_t *aq, const uint8_t *bq, size_t nb, float *out) {
    (void) aq; (void) bq; (void) nb; (void) out; return 1;
}
int cpu_try_q2k_q8k_dot_row(const uint8_t *q2, const uint8_t *q8k, size_t nb, float *out) {
    (void) q2; (void) q8k; (void) nb; (void) out; return 1;
}
int cpu_try_q4k_q8k_dot_row(const uint8_t *q4, const uint8_t *q8k, size_t nb, float *out) {
    (void) q4; (void) q8k; (void) nb; (void) out; return 1;
}
int cpu_try_q8k_dot_generic(uint32_t w_type, const uint8_t *w, const uint8_t *q8k, size_t nb, float *out) {
    (void) w_type; (void) w; (void) q8k; (void) nb; (void) out; return 1;
}
size_t cpu_q2h_scan_1row(const uint8_t *aq, const float *a2, const float *abias,
                         const uint8_t *B_q2h, size_t q2h_stride, size_t npairs,
                         size_t p_beg, size_t p_end,
                         float *my_v, int *my_i, int *used, int heap_k) {
    (void) aq; (void) a2; (void) abias; (void) B_q2h; (void) q2h_stride; (void) npairs;
    (void) p_end; (void) my_v; (void) my_i; (void) used; (void) heap_k;
    return p_beg;
}
size_t cpu_q2h_scan_rows(const uint8_t aq[8][128 * 34],
                         const float a2[8][128], const float abias[8][128],
                         size_t M, const uint8_t *B_q2h, size_t q2h_stride,
                         size_t npairs, size_t N, size_t p_beg, size_t p_end,
                         float *out_logits, float my_v[8][32], int my_i[8][32],
                         int used[8], int heap_k) {
    (void) aq; (void) a2; (void) abias; (void) M; (void) B_q2h; (void) q2h_stride;
    (void) npairs; (void) N; (void) p_end; (void) out_logits;
    (void) my_v; (void) my_i; (void) used; (void) heap_k;
    return p_beg;
}
int cpu_try_q2h_dot_pair(const uint8_t *aq, const float *a2, const float *abias,
                         const uint8_t *r0, const uint8_t *r1, size_t npairs,
                         float *v0, float *v1) {
    (void) aq; (void) a2; (void) abias; (void) r0; (void) r1; (void) npairs;
    (void) v0; (void) v1; return 1;
}
int cpu_try_hc_mix_fast(const struct hc_ctx *ctx, const float *streams,
                        size_t n_tokens, float *mixed, float *inject) {
    (void) ctx; (void) streams; (void) n_tokens; (void) mixed; (void) inject; return 1;
}
int cpu_try_qsa_flash8_gqa(const float *qfull, size_t qn,
                           const uint16_t *st_k, const uint16_t *st_v,
                           int pos_offset, int seq_len, int tree_fork,
                           float attn_scale, float *attnflat, size_t nout) {
    (void) qfull; (void) qn; (void) st_k; (void) st_v; (void) pos_offset;
    (void) seq_len; (void) tree_fork; (void) attn_scale; (void) attnflat; (void) nout;
    return 1;
}
int  cpu_can_fuse_moe_shared(size_t n_rows) { (void) n_rows; return 0; }
void cpu_moe_sh_prep(cpu_moe_sh_ws *ws, const float *ffn_in, size_t n_rows) {
    (void) ws; (void) ffn_in; (void) n_rows;
}
void cpu_moe_sh_gate_up_tid(cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                            size_t n_rows, int tid, int nth) {
    (void) ws; (void) sh; (void) n_rows; (void) tid; (void) nth;
}
int  cpu_moe_sh_mid_tid0(cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                         const float *ffn_in, size_t n_rows) {
    (void) ws; (void) sh; (void) ffn_in; (void) n_rows; return -1;
}
int  cpu_moe_sh_down_tid(const cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                         size_t n_rows, int tid, int nth, float *ffn_out) {
    (void) ws; (void) sh; (void) n_rows; (void) tid; (void) nth; (void) ffn_out; return -1;
}
