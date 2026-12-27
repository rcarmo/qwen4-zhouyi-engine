#pragma once
#include <stddef.h>
#include <stdint.h>

/* Private to the Vulkan providers. Four input buffers plus a staged FP32
 * result. CPU work may run between submit and wait; it must not call Vulkan. */
enum vk_mixer_op { VK_MIX_GDN, VK_MIX_SPARSE, VK_MIX_COUNT };
uint64_t qwen4_vk_mix_count(enum vk_mixer_op op);
int qwen4_vk_mix(enum vk_mixer_op op, const uint32_t *shader, size_t shader_bytes,
                 const void *inputs[4], const size_t bytes[5], float *out,
                 uint32_t rows, int (*work)(void *), void *arg);
