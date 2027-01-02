#ifndef QWEN4_CPU_SIMD_H
#define QWEN4_CPU_SIMD_H

/* Make selects the CPU include directory independently of device support.
 * Inline operations are private to this build; no device headers belong here. */
#include "cpu_arch.h"
#ifndef cpu_stable_verify
#define cpu_stable_verify() 0
#endif

#endif
