#pragma once

#if defined(QWEN4_WY_RISK) && QWEN4_WY_RISK && defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
#define WY_GATE_RISK 1
#else
#define WY_GATE_RISK 0
#endif
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER && WY_GATE_RISK
#error Build WY risk observations separately from scheduling experiments
#endif

/* Private, diagnostic-only contract between the WY region and CPU provider. */
enum { WY_XOVER_TEAM = 12, WY_XOVER_P = 1, WY_XOVER_E = 2 };
typedef struct {
    int cpu, kind, ok;
    unsigned fp_control;
} wy_xover_slot;

#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
void qwen4_test_wy_xover_pair(int kh, int tid);
#endif
