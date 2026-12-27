/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_try_hc(hc_ctx *ctx, const float *streams, size_t n_tokens, float *mixed, float *inject,
                             size_t di_cols) {
    (void)ctx;
    (void)streams;
    (void)n_tokens;
    (void)mixed;
    (void)inject;
    (void)di_cols;
    return 1;
}
