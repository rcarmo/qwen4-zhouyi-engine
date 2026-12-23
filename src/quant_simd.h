#ifndef QWEN4_QUANT_SIMD_H
#define QWEN4_QUANT_SIMD_H
#if defined(__x86_64__)
#include <stddef.h>
#include <stdint.h>

typedef float (*qwen4_quant_dot)(const uint8_t *, const uint8_t *, size_t);
typedef struct {
    const char *name;
    qwen4_quant_dot q8, q2k, q4k;
} qwen4_x86_kernels;
/* Auto-select unless QWEN4_X86_SIMD is scalar, avx2, or avx-vnni. */
const qwen4_x86_kernels *qwen4_x86_get_kernels(void);
#endif
#endif
