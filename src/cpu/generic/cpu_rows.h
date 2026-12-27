/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_try_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline float cpu_dot_f32(const float *arow, const float *brow, size_t K) {
    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) sum += arow[k] * brow[k];
    return sum;
}

static inline int cpu_quant_q8(const float *arow, uint8_t *qrow, size_t K) {
    (void)arow;
    (void)qrow;
    (void)K;
    return 0;
}

static inline int cpu_quant_q8k(const float *x, uint8_t *out, size_t K) {
    (void)x;
    (void)out;
    (void)K;
    return 0;
}

static inline int cpu_q2k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    (void)a;
    (void)b;
    (void)nb;
    (void)out;
    return 0;
}

static inline int cpu_q4k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    (void)a;
    (void)b;
    (void)nb;
    (void)out;
    return 0;
}

static inline int cpu_q8_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    (void)a;
    (void)b;
    (void)nb;
    (void)out;
    return 0;
}
