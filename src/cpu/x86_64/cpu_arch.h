#ifndef QWEN4_X86_CPU_ARCH_H
#define QWEN4_X86_CPU_ARCH_H
#include "quant_simd.h"
#include "../generic/cpu_arch.h"
#define cpu_has_q2h_fast() (qwen4_x86_get_kernels()->silu_vec != NULL)
/* Compact VNNI has a row-order-preserving small expert kernel. */
#define cpu_stable_verify() (qwen4_x86_get_kernels()->q2k_mx4 != NULL)
#undef CPU_HYBRID_ORDER_P_FIRST
#define CPU_HYBRID_ORDER_P_FIRST 1
#endif
