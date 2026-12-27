/*
 * No-op CPU-only accelerator backend (`src/accel_none/accel_none.c`).
 */

#include "accel.h"
#include "engine.h"

int accel_enable_gpu_cli(void) { return -1; }
int accel_gpu_compiled_in(void) { return 0; }

size_t accel_default_prefill_chunk(const struct forward_pass_ctx *ctx) {
    (void) ctx;
    return ACCEL_CPU_PREFILL_CHUNK_MAX;
}

size_t accel_gguf_try_shared_reflink(int fd, size_t file_size, const uint8_t **inout_base) {
    (void) fd; (void) file_size; (void) inout_base; return 0;
}
void accel_gguf_track_mapping(const void *base, size_t file_size, size_t shared_bytes) {
    (void) base; (void) file_size; (void) shared_bytes;
}
int accel_gguf_untrack_mapping(const void *base) {
    (void) base; return 0;
}

void accel_bind_trunk_weights(struct forward_pass_ctx *ctx, const struct gguf_model_set *set) {
    (void) ctx; (void) set;
}
void accel_release_trunk_weights(struct forward_pass_ctx *ctx) { (void) ctx; }
void accel_bind_mtp_weights(struct qwen4_mtp_ctx *mtp) { (void) mtp; }
void accel_bind_vision_weights(struct qwen4_vision_ctx *vis) { (void) vis; }
void accel_release_vision_weights(struct qwen4_vision_ctx *vis) { (void) vis; }

int accel_try_q8_0_prequant(const uint8_t *aq, const uint8_t *B_q8, float *C,
                            size_t M, size_t N, size_t K) {
    (void) aq; (void) B_q8; (void) C; (void) M; (void) N; (void) K; return 1;
}
int accel_try_hc_q8_0(struct prefill_ctx *npu, int npu_slot,
                      const float *x, const uint8_t *w_q8, float *y,
                      size_t M, size_t N, size_t K) {
    (void) npu; (void) npu_slot; (void) x; (void) w_q8; (void) y;
    (void) M; (void) N; (void) K; return 1;
}
int accel_try_ssm_in(struct ssm_ctx *ctx, const float *input,
                     float *ba, float *qkvz, int seq_len,
                     uint8_t *tmp_ws_stk, size_t tmp_ws_stk_bytes) {
    (void) ctx; (void) input; (void) ba; (void) qkvz; (void) seq_len;
    (void) tmp_ws_stk; (void) tmp_ws_stk_bytes; return 1;
}
int accel_try_qsa_in(struct attention_ctx *ctx, const float *input,
                     float *qfull, float *knew, float *vnew,
                     float *iq, float *ik, int seq_len) {
    (void) ctx; (void) input; (void) qfull; (void) knew; (void) vnew;
    (void) iq; (void) ik; (void) seq_len; return 1;
}
int accel_try_out_q8_0(struct prefill_ctx *npu, int use_npu, int slot_id,
                       const float *in_mat, const uint8_t *w_q8, float *out_mat,
                       size_t M, size_t N, size_t K) {
    (void) npu; (void) use_npu; (void) slot_id; (void) in_mat; (void) w_q8;
    (void) out_mat; (void) M; (void) N; (void) K; return 1;
}
int accel_try_mtp_eh_q8_0(struct prefill_ctx *npu, int slot_id,
                          const float *concat_eh, const uint8_t *eh_w,
                          float *res_hc, size_t M, size_t N, size_t K) {
    (void) npu; (void) slot_id; (void) concat_eh; (void) eh_w; (void) res_hc;
    (void) M; (void) N; (void) K; return 1;
}
int accel_try_spec_q8_0(const float *x, const uint8_t *w_q8, float *y,
                        size_t M, size_t N, size_t K) {
    (void) x; (void) w_q8; (void) y; (void) M; (void) N; (void) K; return 1;
}
int accel_try_vis_q8_prequant(const uint8_t *aq8, const uint8_t *w_q8,
                              float *C, size_t M, size_t N, size_t K) {
    (void) aq8; (void) w_q8; (void) C; (void) M; (void) N; (void) K; return 1;
}
int accel_try_vis_dense_q8_0(struct prefill_ctx *npu, int slot_id,
                             const float *A, const uint8_t *B_q8,
                             float *C, size_t M, size_t N, size_t K) {
    (void) npu; (void) slot_id; (void) A; (void) B_q8; (void) C;
    (void) M; (void) N; (void) K; return 1;
}
int accel_try_block_moe(struct forward_pass_ctx *ctx, int block_idx,
                        const float *ffn_in, size_t n_rows,
                        const int *sel_ids, const float *sel_w, float *ffn_out) {
    (void) ctx; (void) block_idx; (void) ffn_in; (void) n_rows;
    (void) sel_ids; (void) sel_w; (void) ffn_out; return 1;
}
int accel_try_lm_head(struct forward_pass_ctx *ctx, const float *last_norm,
                      size_t logit_rows, float *output_logits, int *out_argmax_ids) {
    (void) ctx; (void) last_norm; (void) logit_rows;
    (void) output_logits; (void) out_argmax_ids; return 1;
}
