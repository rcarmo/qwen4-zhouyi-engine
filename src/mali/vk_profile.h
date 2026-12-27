#pragma once
/* CIX P1 Mali-G720 MC10. PanVK exposes coherent arenas, not host imports. */
#define VK_ENGINE_VENDOR 0x13b5u
#define VK_ENGINE_DEVICE 0xc8700008u
#define VK_ENGINE_IMPORT_HOST 0
static const uint32_t mali_dense_spv[] =
#include "mali_spv.inc"
;
#define VK_BATCH_SHADER mali_dense_spv
#define VK_BATCH_TILE_ROWS 16u
#define VK_BATCH_TILE_COLS 64u
#define VK_BATCH_WEIGHT_PAIR_BYTES 72u
