#pragma once
#include "xe_backend.h"
static inline uint64_t gpu_gdn_jobs(void) { return 0; }
static inline uint64_t gpu_sparse_jobs(void) { return 0; }
#include <stdlib.h>
#include <string.h>

static inline int gpu_default_enabled(void) {
    return !getenv("QWEN4_NO_XE");
}
static inline int gpu_enable(void) {
    return qwen4_xe_enable();
}

static inline int gpu_try_q8(const uint8_t *a, const uint8_t *b, float *c, size_t m, size_t n, size_t k) {
    /* Single-row userptr dispatch is slower than AVX-VNNI; keep it opt-in. */
    const char *opt = getenv("QWEN4_XE_Q8_DECODE");
    if (!opt || strcmp(opt, "1")) return 1;
    return qwen4_xe_global_q8_0_prequant(a, b, c, m, n, k);
}
