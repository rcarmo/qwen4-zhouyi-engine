/* Private x86_64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_indexed_format(const uint8_t *A_q8k_pool, const size_t *row_indices, const void *B,
                                         uint32_t t, float *C, size_t M, size_t N, size_t K, size_t nb, size_t br,
                                         size_t ar) {
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (t == GGML_T_Q4_K && xk->q4k_mx1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && N * M * K >= 262144u)
#endif
        for (size_t n = 0; n < N; n++) {
            const uint8_t *brow = (const uint8_t *)B + n * br;
            if (n + 2u < N) __builtin_prefetch((const uint8_t *)B + (n + 2u) * br, 0, 0);
            for (size_t m = 0; m < M;) {
                size_t step = (M - m >= 4u) ? 4u : (M - m);
                const uint8_t *ptrs[4];
                float out4[4];
                for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k_pool + row_indices[m + r] * ar;
                xk->q4k_mx1(brow, ptrs, step, nb, out4);
                for (size_t r = 0; r < step; r++) C[(m + r) * N + n] = out4[r];
                m += step;
            }
        }
        for (size_t i = 0; i < M * N; i++)
            if (!isfinite(C[i])) return -1;
        return 0;
    }
    return 1;
}

static inline int cpu_try_f16(const float *A, const void *B, float *C, size_t M, size_t N, size_t K) {
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->f16_mm) {
        if (xk->f16_mm(A, (const uint16_t *)B, C, M, N, K) != 0) return -1;
        for (size_t i = 0; i < M * N; i++)
            if (!isfinite(C[i])) return -1;
        return 0;
    }
    return 1;
}
