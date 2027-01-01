#pragma once

static inline int gpu_allows_stable_verify(void) { return 1; }

static inline int gpu_try_moe(forward_pass_ctx *ctx, const qwen4_block_ctx *blk, const float *ffn_in,
                              size_t n_rows, const int *sel_ids, const float *sel_w, float *ffn_out) {
    (void)ctx;
    (void)blk;
    (void)ffn_in;
    (void)n_rows;
    (void)sel_ids;
    (void)sel_w;
    (void)ffn_out;
    return 1;
}

static inline int gpu_head(forward_pass_ctx *ctx, const float *last_norm, size_t logit_rows, float *output_logits,
                           int *out_argmax_ids) {
    (void)ctx;
    (void)last_norm;
    (void)logit_rows;
    (void)output_logits;
    (void)out_argmax_ids;
    return 0;
}
