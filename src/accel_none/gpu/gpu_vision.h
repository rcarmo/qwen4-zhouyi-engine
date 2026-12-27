#pragma once

static inline int gpu_vis_q8(const uint8_t *aq8, const uint8_t *w_q8, float *C, size_t M, size_t N, size_t K) {
    (void)aq8;
    (void)w_q8;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline void gpu_release_vision(qwen4_vision_ctx *ctx) {
    (void)ctx;
}

static inline void gpu_bind_vision(qwen4_vision_ctx *ctx, const gguf_file *sh0, size_t merged_dim) {
    (void)ctx;
    (void)sh0;
    (void)merged_dim;
}
