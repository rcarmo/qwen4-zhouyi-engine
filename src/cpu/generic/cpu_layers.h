/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_batch_indexer(void) {
    return 0;
}

static inline float cpu_index_dot(const float *q, const float *k) {
    return cpu_dot128_f32(q, k);
}

static inline int cpu_flash_available(void) {
    return 0;
}

static inline void cpu_flash_tile(const float *qfull, size_t qn, const uint16_t *k, const uint16_t *v,
                                  float *attnflat, size_t nout, int pos_offset, int t0, int nt, int kh,
                                  float scale) {
    (void)qfull;
    (void)qn;
    (void)k;
    (void)v;
    (void)attnflat;
    (void)nout;
    (void)pos_offset;
    (void)t0;
    (void)nt;
    (void)kh;
    (void)scale;
}

static inline void cpu_ple_conv(float *dst, const float *a, const float *b, const float *c, const float *d,
                                const float *w) {
    for (int i = 0; i < QWEN4_HC_DIM; ++i)
        dst[i] = silu_f32(w[i] * a[i] + w[8192 + i] * b[i] + w[16384 + i] * c[i] + w[24576 + i] * d[i]);
}

static inline void cpu_gate128(float *dst, const float *z) {
    for (int d = 0; d < 128; d++) dst[d] *= sigmoid_f32(z[d]);
}

static inline float cpu_exp_sum(float *row, int n, float m) {
    float sum = 0;
    for (int j = 0; j < n; j++) {
        row[j] = expf(row[j] - m);
        sum += row[j];
    }
    return sum;
}

static inline int cpu_try_shared(const shared_expert_ctx *ctx, const float *input, float *output, size_t n_rows,
                                 size_t in_q8_row) {
    (void)ctx;
    (void)input;
    (void)output;
    (void)n_rows;
    (void)in_q8_row;
    return 1;
}
