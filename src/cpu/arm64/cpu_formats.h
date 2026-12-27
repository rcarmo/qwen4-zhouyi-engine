/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_indexed_format(const uint8_t *A_q8k_pool, const size_t *row_indices, const void *B,
                                         uint32_t t, float *C, size_t M, size_t N, size_t K, size_t nb, size_t br,
                                         size_t ar) {
    if (t == GGML_T_Q4_K && qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q4k_mm_i8mm_ex(A_q8k_pool, row_indices, (const uint8_t *)B, C, M, N, N, nb);
    }
#if defined(__ARM_FEATURE_SVE)
    if (t == GGML_T_Q4_K && svcntb() == 16) {
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite) if (!omp_in_parallel() && N * M * K >= 262144u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            const size_t n_pairs = N / 2u;
            size_t p_beg = 0, p_end = n_pairs;
            qwen4_omp_range(n_pairs, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                const uint8_t *b0 = (const uint8_t *)B + (n + 0u) * br;
                const uint8_t *b1 = (const uint8_t *)B + (n + 1u) * br;
                for (size_t m = 0; m < M; m++) {
                    float v0, v1;
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k_pool + row_indices[m] * ar, nb, &v0, &v1);
                    C[m * N + n + 0u] = v0;
                    C[m * N + n + 1u] = v1;
                    if (!isfinite(v0) || !isfinite(v1)) nonfinite = 1;
                }
            }
            if (tid == nth - 1 && (N & 1u)) {
                const size_t ln = N - 1u;
                const uint8_t *bl = (const uint8_t *)B + ln * br;
                for (size_t m = 0; m < M; m++) {
                    float vl = q4k_q8k_dot_sve128(bl, A_q8k_pool + row_indices[m] * ar, nb);
                    C[m * N + ln] = vl;
                    if (!isfinite(vl)) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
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
