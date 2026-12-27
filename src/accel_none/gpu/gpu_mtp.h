#pragma once

static inline int gpu_spec_q8(const float *x, const void *w, float *y, size_t M, size_t N, size_t K) {
    (void)x;
    (void)w;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline void gpu_bind_mtp(qwen4_mtp_ctx *mtp) {
    (void)mtp;
}

static inline size_t gpu_chunk_size(size_t fallback) {
    return fallback;
}
