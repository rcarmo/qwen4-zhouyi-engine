#pragma once

static inline size_t npu_submit_input(prefill_ctx *npu, int block, const float *input, const uint8_t *weights,
                                      float *output, size_t rows, size_t cols) {
    (void)npu;
    (void)block;
    (void)input;
    (void)weights;
    (void)output;
    (void)rows;
    (void)cols;
    return 0;
}

static inline int npu_try_hc(prefill_ctx *npu, int npu_slot, const float *x, const void *w, float *y, size_t M,
                             size_t N, size_t K) {
    (void)npu;
    (void)npu_slot;
    (void)x;
    (void)w;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline void npu_hc_slots(hc_ctx *ctx, int block_idx, int is_ffn) {
    (void)ctx;
    (void)block_idx;
    (void)is_ffn;
    ctx->npu_slot_up = ctx->npu_slot_down = -1;
}

static inline int npu_try_out(struct prefill_ctx *npu, int slot_id, const float *in_mat, const uint8_t *w_q8,
                              float *out_mat, size_t M, size_t N, size_t K) {
    (void)npu;
    (void)slot_id;
    (void)in_mat;
    (void)w_q8;
    (void)out_mat;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}
