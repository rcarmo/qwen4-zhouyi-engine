#pragma once
#include <stddef.h>
#include <stdint.h>
static inline uint64_t gpu_gdn_jobs(void) { return 0; }
static inline uint64_t gpu_sparse_jobs(void) { return 0; }

static inline int gpu_default_enabled(void) {
    return 0;
}
static inline int gpu_enable(void) {
    return -1;
}
static inline int gpu_try_q8(const uint8_t *a, const uint8_t *b, float *c, size_t m, size_t n, size_t k) {
    (void)a;
    (void)b;
    (void)c;
    (void)m;
    (void)n;
    (void)k;
    return 1;
}
