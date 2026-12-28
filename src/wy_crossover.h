#pragma once

/* Private, diagnostic-only contract between the WY region and CPU provider. */
enum { WY_XOVER_TEAM = 12, WY_XOVER_P = 1, WY_XOVER_E = 2 };
typedef struct {
    int cpu, kind, ok;
    unsigned fp_control;
} wy_xover_slot;

#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
void qwen4_test_wy_xover_pair(int kh, int tid);
#endif
