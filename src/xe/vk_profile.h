#pragma once
/* Intel Raptor Lake-P. Keep imports restricted to the validated device. */
#define VK_ENGINE_VENDOR 0x8086u
#define VK_ENGINE_DEVICE 0xa7a0u
#define VK_ENGINE_IMPORT_HOST 1
#define VK_BATCH_SHADER qwen4_xe_q8_0_spv
#include "xe_q8_0_tiled_spv.h"
#define VK_BATCH_PHASE2_TILED_SHADER qwen4_xe_q8_0_tiled_spv
static inline uint32_t vk_batch_local_y(void) { return 0; } /* Xe specializes on phase. */
#define VK_BATCH_TILE_COLS 4u
#define VK_BATCH_WEIGHT_PAIR_BYTES 68u
