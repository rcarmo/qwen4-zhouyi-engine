#ifndef QWEN4_CPU_SIMD_H
#define QWEN4_CPU_SIMD_H

/*
 * Unified CPU SIMD & Quantized Kernel Contract (`src/cpu/<isa>/`).
 *
 * Core modules (`src/*.c`) `#include "cpu_simd.h"` and NEVER scatter
 * `#ifdef __x86_64__` / `#ifdef __aarch64__` / `#ifdef __ARM_FEATURE_*`
 * throughout model logic. The active ISA directory (`src/cpu/arm64`,
 * `src/cpu/x86_64`, or `src/cpu/generic`) is selected via `-I` in `Makefile`
 * and provides `cpu_arch.h` (inline elementwise/recurrence primitives &
 * ISA-tuned constants) plus `cpu_ops.c` (multi-row quantized GEMMs and fused
 * layer kernels).
 *
 * Tri-state convention for `cpu_try_*` functions:
 *   0  -> handled and succeeded
 *   1  -> not handled (caller runs portable C fallback)
 *  -1  -> error (allocation failure or non-finite output)
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Pull in inline SIMD primitives & constants for the selected CPU ISA. */
#include "cpu_arch.h"

struct hc_ctx;
struct shared_expert_ctx;

/* Opaque stack workspace (~12 KiB) for single-team fused decode `shared_expert` (`T = 1..4`). */
typedef struct {
    uint64_t opaque[1600]; /* 12,800 B, 8-byte aligned */
} cpu_moe_sh_ws;

/* Shared min-heap helper for 2-bit `output_q2h` coarse vocabulary scans. */
static inline void q2h_heap_push_cand(float *vals, int *ids, int *used,
                                      int heap_k, float v, int id) {
    int n = *used;
    if (n < heap_k) {
        int i = n++;
        *used = n;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (vals[p] < v || (vals[p] == v && ids[p] > id)) break;
            vals[i] = vals[p];
            ids[i]  = ids[p];
            i = p;
        }
        vals[i] = v;
        ids[i]  = id;
        return;
    }
    if (v < vals[0] || (v == vals[0] && id >= ids[0])) return;
    int i = 0;
    for (;;) {
        int l = (i << 1) + 1;
        if (l >= heap_k) break;
        int r = l + 1;
        int sm = l;
        if (r < heap_k && (vals[r] < vals[l] || (vals[r] == vals[l] && ids[r] > ids[l])))
            sm = r;
        if (v < vals[sm] || (v == vals[sm] && id >= ids[sm])) break;
        vals[i] = vals[sm];
        ids[i]  = ids[sm];
        i = sm;
    }
    vals[i] = v;
    ids[i]  = id;
}

/* Quantization & GEMM dispatch (`src/cpu/<isa>/cpu_ops.c`) */
int cpu_try_q8_0_quant_row(const float *src, uint8_t *dst, size_t K);
int cpu_try_q8k_quant_row(const float *src, uint8_t *dst, size_t K);

int cpu_try_matmul_f32(const float *A, const float *B, float *C,
                       size_t M, size_t N, size_t K);
int cpu_try_matmul_f16_f32(const float *A, const uint16_t *B_f16, float *C,
                           size_t M, size_t N, size_t K);
int cpu_try_matmul_bf16_f32(const uint16_t *A_bf16, const uint16_t *B_bf16, float *C,
                            size_t M, size_t N, size_t K);

int cpu_try_matmul_q8_0_prequant_cols(const uint8_t *aq, const uint8_t *B_q8, float *C,
                                      size_t M, size_t N, size_t ldc, size_t K);
int cpu_try_matmul_multi_q8_0_prequant(const uint8_t *aq, size_t n_mats,
                                       const uint8_t *const *B_list, const size_t *N_list,
                                       float *const *C_list, size_t M, size_t K);
int cpu_try_matmul_q8_0_argmax_cols(const float *A, const uint8_t *B_q8,
                                    size_t M, size_t K, size_t col_beg, size_t col_end,
                                    float *out_vals, int *out_ids);
int cpu_try_matmul_q8_0_argmax_rows(const float *A, const uint8_t *B_q8,
                                    size_t M, size_t N, size_t K, int *out_argmax);

int cpu_try_matmul_dual_q2k_q8k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                float *C0, float *C1, size_t M, size_t N, size_t K);
int cpu_try_matmul_dual_q4k_q8k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                float *C0, float *C1, size_t M, size_t N, size_t K);
int cpu_try_matmul_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q2k,
                                    float *C, size_t M, size_t N, size_t K);
int cpu_try_matmul_q2k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                                   const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K);
int cpu_try_matmul_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q4k,
                                    float *C, size_t M, size_t N, size_t K);
int cpu_try_matmul_q4k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                                   const uint8_t *B_q4k, float *C, size_t M, size_t N, size_t K);

int cpu_try_q8_0_dot_row(const uint8_t *aq, const uint8_t *bq, size_t nb, float *out);
int cpu_try_q2k_q8k_dot_row(const uint8_t *q2, const uint8_t *q8k, size_t nb, float *out);
int cpu_try_q4k_q8k_dot_row(const uint8_t *q4, const uint8_t *q8k, size_t nb, float *out);
int cpu_try_q8k_dot_generic(uint32_t w_type, const uint8_t *w, const uint8_t *q8k, size_t nb, float *out);

/* Coarse 2-bit `output_q2h` inner-range scanners (return next unprocessed `rp` in `[p_beg, p_end)`). */
size_t cpu_q2h_scan_1row(const uint8_t *aq, const float *a2, const float *abias,
                         const uint8_t *B_q2h, size_t q2h_stride, size_t npairs,
                         size_t p_beg, size_t p_end,
                         float *my_v, int *my_i, int *used, int heap_k);
size_t cpu_q2h_scan_rows(const uint8_t aq[8][128 * 34],
                         const float a2[8][128], const float abias[8][128],
                         size_t M, const uint8_t *B_q2h, size_t q2h_stride,
                         size_t npairs, size_t N, size_t p_beg, size_t p_end,
                         float *out_logits, float my_v[8][32], int my_i[8][32],
                         int used[8], int heap_k);
int cpu_try_q2h_dot_pair(const uint8_t *aq, const float *a2, const float *abias,
                         const uint8_t *r0, const uint8_t *r1, size_t npairs,
                         float *v0, float *v1);

/* Fused layer & MoE kernels (`src/cpu/<isa>/cpu_ops.c`) */
int cpu_try_hc_mix_fast(const struct hc_ctx *ctx, const float *streams,
                        size_t n_tokens, float *mixed, float *inject);
int cpu_try_qsa_flash8_gqa(const float *qfull, size_t qn,
                           const uint16_t *st_k, const uint16_t *st_v,
                           int pos_offset, int seq_len, int tree_fork,
                           float attn_scale, float *attnflat, size_t nout);

int  cpu_can_fuse_moe_shared(size_t n_rows);
void cpu_moe_sh_prep(cpu_moe_sh_ws *ws, const float *ffn_in, size_t n_rows);
void cpu_moe_sh_gate_up_tid(cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                            size_t n_rows, int tid, int nth);
int  cpu_moe_sh_mid_tid0(cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                         const float *ffn_in, size_t n_rows);
int  cpu_moe_sh_down_tid(const cpu_moe_sh_ws *ws, const struct shared_expert_ctx *sh,
                         size_t n_rows, int tid, int nth, float *ffn_out);

#endif /* QWEN4_CPU_SIMD_H */
