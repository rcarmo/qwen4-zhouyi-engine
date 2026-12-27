#pragma once
#include "xe_backend.h"

/* Experimental: explicit --gpu only. Never intercept width-one decode. */
static inline int gpu_default_enabled(void) { return 0; }
static inline int gpu_enable(void) { return qwen4_xe_enable(); }
static inline int gpu_try_q8(const uint8_t *a, const uint8_t *b, float *c, size_t m, size_t n, size_t k) {
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
    return 1;
}
