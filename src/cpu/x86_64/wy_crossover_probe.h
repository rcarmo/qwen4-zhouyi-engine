#pragma once

#include "wy_crossover.h"

/* Only compiled by the Linux x86 provider for private WY diagnostics. */
#if ((defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER) || WY_GATE_RISK) && defined(__linux__)
#include <asm/prctl.h>
#include <cpuid.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#define CPU_WY_XOVER_PROBE 1

typedef struct {
    int singleton_cpu, before_cpu, after_cpu;
    int cpuid_allowed, intel, hybrid;
    unsigned max_leaf, native_type, mxcsr;
} wy_xover_probe_data;

#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
/* Standalone synthetic fixture exercises the same provider validation. */
wy_xover_probe_data qwen4_test_wy_xover_probe(int tid, int after);
#endif

static inline wy_xover_slot cpu_wy_xover_probe(int tid, int after) {
#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
    const wy_xover_probe_data d = qwen4_test_wy_xover_probe(tid, after);
#else
    (void)tid;
    (void)after;
    wy_xover_probe_data d = {.singleton_cpu = -1, .before_cpu = -1, .after_cpu = -1};
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0 || CPU_COUNT(&set) != 1)
        return (wy_xover_slot){.cpu = -1};
    d.before_cpu = sched_getcpu();
    if (d.before_cpu < 0 || d.before_cpu >= CPU_SETSIZE || !CPU_ISSET(d.before_cpu, &set))
        return (wy_xover_slot){.cpu = d.before_cpu};
    d.singleton_cpu = d.before_cpu;
#if defined(ARCH_GET_CPUID) && defined(SYS_arch_prctl)
    /* Do not execute CPUID in a thread with userspace CPUID disabled. */
    d.cpuid_allowed = syscall(SYS_arch_prctl, ARCH_GET_CPUID, 0UL) == 1;
#endif
    if (!d.cpuid_allowed) return (wy_xover_slot){.cpu = d.before_cpu};
    unsigned a, b, c, e;
    __cpuid(0, a, b, c, e);
    d.max_leaf = a;
    d.intel = b == 0x756e6547u && e == 0x49656e69u && c == 0x6c65746eu; /* GenuineIntel */
    if (!d.intel || d.max_leaf < 0x1au) return (wy_xover_slot){.cpu = d.before_cpu};
    __cpuid_count(7, 0, a, b, c, e);
    d.hybrid = (e & (1u << 15)) != 0;
    __cpuid_count(0x1a, 0, a, b, c, e);
    d.native_type = a >> 24;
    d.mxcsr = _mm_getcsr();
    d.after_cpu = sched_getcpu();
#endif
    const int cpu = d.before_cpu;
    wy_xover_slot result = {.cpu = cpu, .fp_control = d.mxcsr & 0xffc0u}; /* Ignore sticky exception flags. */
    if (cpu < 0 || d.singleton_cpu != cpu || d.after_cpu != cpu || !d.cpuid_allowed ||
        !d.intel || !d.hybrid || d.max_leaf < 0x1au) return result;
    if ((cpu == 0 || cpu == 2 || cpu == 4 || cpu == 6) && d.native_type == 0x40)
        result.kind = WY_XOVER_P;
    if (cpu >= 8 && cpu <= 15 && d.native_type == 0x20) result.kind = WY_XOVER_E;
    /* The underflow experiment is defined for the default IEEE controls. */
    result.ok = result.kind != 0 && result.fp_control == 0x1f80u;
    return result;
}
#endif
