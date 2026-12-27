/* Private generic implementation; included by the shared module. */
#pragma once

static inline int cpu_q8_cols(const uint8_t *aq, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t ldc,
                              size_t nb, size_t row_bytes, size_t K, size_t *done) {
    (void)aq;
    (void)B_q8;
    (void)C;
    (void)M;
    (void)N;
    (void)ldc;
    (void)nb;
    (void)row_bytes;
    size_t tail = 0;
    (void)K;
    *done = tail;
    return 0;
}

static inline int cpu_try_multi_q8(const uint8_t *aq, size_t n_mats, const uint8_t *const *B_list,
                                   const size_t *N_list, float *const *C_list, size_t M, size_t K) {
    (void)aq;
    (void)n_mats;
    (void)B_list;
    (void)N_list;
    (void)C_list;
    (void)M;
    (void)K;
    return 1;
}

static inline int cpu_try_argmax_cols(const float *A, const uint8_t *B_sub, size_t M, size_t K, size_t col_beg,
                                      size_t N, float *out_vals, int *out_ids) {
    (void)A;
    (void)B_sub;
    (void)M;
    (void)K;
    (void)col_beg;
    (void)N;
    (void)out_vals;
    (void)out_ids;
    return 1;
}

static inline int cpu_try_argmax(const float *A, const uint8_t *B_q8, size_t M, size_t N, size_t K,
                                 int *out_argmax) {
    (void)A;
    (void)B_q8;
    (void)M;
    (void)N;
    (void)K;
    (void)out_argmax;

    return 1;
}

static inline int cpu_try_dual_q2k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
    (void)A_q8k;
    (void)B0;
    (void)B1;
    (void)C0;
    (void)C1;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline int cpu_try_dual_q4k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
    (void)A_q8k;
    (void)B0;
    (void)B1;
    (void)C0;
    (void)C1;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline int cpu_try_q2k(const uint8_t *A_q8k, const uint8_t *B_q2k, float *C, size_t M, size_t N,
                              size_t nb) {
    (void)A_q8k;
    (void)B_q2k;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    return 1;
}

static inline size_t cpu_q2k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    (void)A_q8k;
    (void)brow;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    size_t m = 0;
    return m;
}

static inline int cpu_try_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *B_q2k,
                                  float *C, size_t M, size_t N, size_t nb) {
    (void)A_q8k_pool;
    (void)row_indices;
    (void)B_q2k;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    return 1;
}

static inline size_t cpu_indexed_rows(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *brow,
                                      float *C, size_t M, size_t N, size_t nb) {
    (void)A_q8k_pool;
    (void)row_indices;
    (void)brow;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    size_t m = 0;
    return m;
}

static inline int cpu_try_q4k(const uint8_t *A_q8k, const uint8_t *B_q4k, float *C, size_t M, size_t N,
                              size_t nb) {
    (void)A_q8k;
    (void)B_q4k;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    return 1;
}

static inline size_t cpu_q4k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    (void)A_q8k;
    (void)brow;
    (void)C;
    (void)M;
    (void)N;
    (void)nb;
    size_t m = 0;
    return m;
}

static inline int cpu_try_bf16(const uint16_t *abf, const uint16_t *B_bf16, float *C, size_t M, size_t N,
                               size_t K) {
    (void)abf;
    (void)B_bf16;
    (void)C;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}
