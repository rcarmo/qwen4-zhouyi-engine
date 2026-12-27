#pragma once

static inline void gpu_bind_block(qwen4_block_ctx *blk, const gguf_model_set *set, const void *gd, size_t gs,
                                  const void *ud, size_t us, const void *dd, size_t ds) {
    (void)blk;
    (void)set;
    (void)gd;
    (void)gs;
    (void)ud;
    (void)us;
    (void)dd;
    (void)ds;
}

static inline void gpu_bind_head(forward_pass_ctx *ctx, const gguf_model_set *set) {
    (void)ctx;
    (void)set;
}

static inline void gpu_release_weights(void) {}
