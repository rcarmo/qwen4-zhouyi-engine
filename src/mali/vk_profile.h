#pragma once
/* CIX P1 Mali-G720 MC10. PanVK exposes coherent arenas, not host imports. */
#define VK_ENGINE_VENDOR 0x13b5u
#define VK_ENGINE_DEVICE 0xc8700008u
#define VK_ENGINE_IMPORT_HOST 0
static const uint32_t mali_dense_spv[] =
#include "mali_spv.inc"
;
#define VK_BATCH_SHADER mali_dense_spv
/* 4, 8 or 16 workgroup rows of threads, four output rows per thread. */
static inline uint32_t vk_batch_local_y(void) {
    const char *v = getenv("QWEN4_MALI_LOCAL_Y");
    if (v && !strcmp(v, "16")) return 16;
    if (v && !strcmp(v, "8")) return 8;
    return 4;
}
#define VK_BATCH_TILE_COLS 64u
#define VK_BATCH_WEIGHT_PAIR_BYTES 72u
