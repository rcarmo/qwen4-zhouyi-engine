/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_try_indexed_format(const uint8_t *A_q8k_pool, const size_t *row_indices, const void *B,
                                         uint32_t t, float *C, size_t M, size_t N, size_t K, size_t nb, size_t br,
                                         size_t ar) {
    (void)A_q8k_pool;
    (void)row_indices;
    (void)B;
    (void)t;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    (void)nb;
    (void)br;
    (void)ar;
    return 1;
}

static inline int cpu_try_f16(const float *A, const void *B, float *C, size_t M, size_t N, size_t K) {
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}
