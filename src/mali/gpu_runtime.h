#pragma once
#include "xe_backend.h"
#include "vk_mixer.h"
static inline uint64_t gpu_gdn_jobs(void) { return qwen4_vk_mix_count(VK_MIX_GDN); }
static inline uint64_t gpu_sparse_jobs(void) { return qwen4_vk_mix_count(VK_MIX_SPARSE); }
#include <stdlib.h>
#include <string.h>

/* Opt in via --gpu or the dev service environment. Never intercept decode. */
static inline int gpu_default_enabled(void) {
    const char *flag = getenv("QWEN4_MALI");
    return flag && !strcmp(flag, "1");
}
static inline int gpu_enable(void) { return qwen4_xe_enable(); }
static inline int gpu_try_q8(const uint8_t *a, const uint8_t *b, float *c, size_t m, size_t n, size_t k) {
    (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
    return 1;
}
