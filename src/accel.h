#ifndef QWEN4_ACCEL_H
#define QWEN4_ACCEL_H

/*
 * Unified NPU / GPU Accelerator Contract (`src/<chip>/`).
 *
 * Decouples the shared Qwen4-35B-A3B model core (`src/*.c`) from chip-specific
 * NPU and GPU backends (`src/cix/` Zhouyi v3 NPU, `src/xe/` Intel Iris Xe
 * Vulkan GPU, `src/accel_none/` CPU-only, and future SoC GPU/NPU backends).
 *
 * Tri-state convention for `accel_try_*` compute hooks:
 *   0  -> handled by accelerator (+ cooperative CPU overlap) and succeeded
 *   1  -> not handled (caller runs pure CPU path)
 *  -1  -> unrecoverable error (e.g. non-finite output or allocation failure)
 */

#include <stddef.h>
#include <stdint.h>

/* Pull in chip-specific constants (`ACCEL_BACKEND_NAME`, etc.). */
#include "accel_chip.h"

struct prefill_ctx;
struct gguf_model_set;
struct ssm_ctx;
struct attention_ctx;
struct forward_pass_ctx;
struct qwen4_mtp_ctx;
struct qwen4_vision_ctx;

/* CLI opt-in (`--xe`, etc.) and capability queries */
int    accel_enable_gpu_cli(void);
int    accel_gpu_compiled_in(void);
size_t accel_default_prefill_chunk(const struct forward_pass_ctx *ctx);

/* GGUF file-mapping hooks (e.g. anonymous FICLONE reflink for i915 userptr) */
size_t accel_gguf_try_shared_reflink(int fd, size_t file_size, const uint8_t **inout_base);
void   accel_gguf_track_mapping(const void *base, size_t file_size, size_t shared_bytes);
int    accel_gguf_untrack_mapping(const void *base);

/* Weight arena setup & teardown */
void accel_bind_trunk_weights(struct forward_pass_ctx *ctx, const struct gguf_model_set *set);
void accel_release_trunk_weights(struct forward_pass_ctx *ctx);
void accel_bind_mtp_weights(struct qwen4_mtp_ctx *mtp);
void accel_bind_vision_weights(struct qwen4_vision_ctx *vis);
void accel_release_vision_weights(struct qwen4_vision_ctx *vis);

/* Cooperative dense Q8_0, mixer, MoE, LM head & ViT offload hooks */
int accel_try_q8_0_prequant(const uint8_t *aq, const uint8_t *B_q8, float *C,
                            size_t M, size_t N, size_t K);
int accel_try_hc_q8_0(struct prefill_ctx *npu, int npu_slot,
                      const float *x, const uint8_t *w_q8, float *y,
                      size_t M, size_t N, size_t K);
int accel_try_ssm_in(struct ssm_ctx *ctx, const float *input,
                     float *ba, float *qkvz, int seq_len,
                     uint8_t *tmp_ws_stk, size_t tmp_ws_stk_bytes);
int accel_try_qsa_in(struct attention_ctx *ctx, const float *input,
                     float *qfull, float *knew, float *vnew,
                     float *iq, float *ik, int seq_len);
int accel_try_out_q8_0(struct prefill_ctx *npu, int use_npu, int slot_id,
                       const float *in_mat, const uint8_t *w_q8, float *out_mat,
                       size_t M, size_t N, size_t K);
int accel_try_mtp_eh_q8_0(struct prefill_ctx *npu, int slot_id,
                          const float *concat_eh, const uint8_t *eh_w,
                          float *res_hc, size_t M, size_t N, size_t K);
int accel_try_spec_q8_0(const float *x, const uint8_t *w_q8, float *y,
                        size_t M, size_t N, size_t K);
int accel_try_vis_q8_prequant(const uint8_t *aq8, const uint8_t *w_q8,
                              float *C, size_t M, size_t N, size_t K);
int accel_try_vis_dense_q8_0(struct prefill_ctx *npu, int slot_id,
                             const float *A, const uint8_t *B_q8,
                             float *C, size_t M, size_t N, size_t K);
int accel_try_block_moe(struct forward_pass_ctx *ctx, int block_idx,
                        const float *ffn_in, size_t n_rows,
                        const int *sel_ids, const float *sel_w, float *ffn_out);
int accel_try_lm_head(struct forward_pass_ctx *ctx, const float *last_norm,
                      size_t logit_rows, float *output_logits, int *out_argmax_ids);

#endif /* QWEN4_ACCEL_H */
