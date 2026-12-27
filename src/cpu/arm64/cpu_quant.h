/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline int cpu_q8_cols(const uint8_t *aq, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t ldc,
                              size_t nb, size_t row_bytes, size_t K, size_t *done) {
    size_t tail = 0;
    (void)K;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (tail == 0u && qwen4_compact_hc_enabled() && M >= 2u && (N & 3u) == 0u && nb <= 256u) {
        const size_t quads = N / 4u;
        const size_t bm_step = 64u; /* 32 pack2 groups * 256 * 72B = 576 KiB L2-resident */
        cix_q8_pack2_blk pk_stk[32 * 256];
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step <= M) ? bm_step : (M - m0);
            const size_t n_mp = (m_len + 1u) / 2u;
            for (size_t mp = 0; mp < n_mp; mp++) {
                size_t rm = m0 + 2u * mp;
                size_t vm = (rm + 2u <= m0 + m_len) ? 2u : 1u;
                cix_q8_pack2(aq + rm * row_bytes, row_bytes, vm, nb, pk_stk + mp * nb);
            }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t nn = 4u * q;
                    if (q + 2u < q_end) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                    size_t m = 0;
                    for (; m + 7u < m_len; m += 8u) {
                        cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, 8u, b0, b1, b2, b3, nb,
                                             &C[(m0 + m) * ldc + nn], ldc);
                    }
                    if (m < m_len) {
                        cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, m_len - m, b0, b1, b2, b3, nb,
                                             &C[(m0 + m) * ldc + nn], ldc);
                    }
                }
            }
        }
        for (size_t m = 0; m < M; m++) {
            for (size_t n = 0; n < N; n++) {
                if (!isfinite(C[m * ldc + n])) return -1;
            }
        }
        *done = N;
        return 0;
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        if (M == 1u && N >= 4u && qwen4_compact_hc_enabled()) {
            const size_t quads = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
            for (size_t q = 0; q < quads; q++) {
                const size_t nn = 4u * q;
                if (q + 2u < quads) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                q8_0_q8_0_dot_quad_sve128(aq, B_q8 + (nn + 0u) * row_bytes, B_q8 + (nn + 1u) * row_bytes,
                                          B_q8 + (nn + 2u) * row_bytes, B_q8 + (nn + 3u) * row_bytes, nb, &C[nn]);
            }
            tail = quads * 4u;
            if ((N - tail) >= 2u) {
                q8_0_q8_0_dot_pair_sve128(aq, B_q8 + tail * row_bytes, B_q8 + (tail + 1u) * row_bytes, nb,
                                          &C[tail], &C[tail + 1u]);
                tail += 2u;
            }
        } else {
            size_t pairs = N / 2;
            const size_t bm_step = 32u; /* L2-resident activation tile */
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
                for (size_t p = 0; p < pairs; p++) {
                    size_t nn = 2 * p;
                    if (p + 2 < pairs) __builtin_prefetch(B_q8 + (nn + 4) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + nn * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1) * row_bytes;
                    size_t m = m0;
                    for (; m + 3 < m_end; m += 4) {
                        q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, &C[(m + 0) * ldc + nn],
                                                 &C[(m + 1) * ldc + nn], &C[(m + 2) * ldc + nn],
                                                 &C[(m + 3) * ldc + nn], 1);
                    }
                    if (m + 3 == m_end) {
                        q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, &C[(m + 0) * ldc + nn],
                                                 &C[(m + 1) * ldc + nn], &C[(m + 2) * ldc + nn], 1);
                        m += 3;
                    }
                    for (; m + 1 < m_end; m += 2) {
                        q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, &C[(m + 0) * ldc + nn],
                                                 &C[(m + 1) * ldc + nn], 1);
                    }
                    for (; m < m_end; m++) {
                        q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb, &C[m * ldc + nn],
                                                  &C[m * ldc + nn + 1]);
                    }
                }
            }
            tail = pairs * 2;
        }
    }
#endif
    *done = tail;
    return 0;
}

static inline int cpu_try_multi_q8(const uint8_t *aq, size_t n_mats, const uint8_t *const *B_list,
                                   const size_t *N_list, float *const *C_list, size_t M, size_t K) {
#if defined(__ARM_FEATURE_SVE)
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (K / 32u) <= 256u) {
        size_t q_offs[9] = {0};
        int all_div4 = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 3u) != 0u) {
                all_div4 = 0;
                break;
            }
            q_offs[i + 1u] = q_offs[i] + (N_list[i] / 4u);
        }
        const size_t total_quads = q_offs[n_mats];
        if (all_div4 && total_quads > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            const size_t bm_step = 64u;
            cix_q8_pack2_blk pk_stk[32 * 256];
            int nonfinite = 0;
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step <= M) ? bm_step : (M - m0);
                const size_t n_mp = (m_len + 1u) / 2u;
                for (size_t mp = 0; mp < n_mp; mp++) {
                    size_t rm = m0 + 2u * mp;
                    size_t vm = (rm + 2u <= m0 + m_len) ? 2u : 1u;
                    cix_q8_pack2(aq + rm * row_bytes, row_bytes, vm, nb, pk_stk + mp * nb);
                }
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite) if (QUANT_CAN_OMP(total_quads * 4u, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    size_t q_beg = 0, q_end = total_quads;
                    qwen4_omp_range(total_quads, tid, nth, &q_beg, &q_end);
                    size_t mi = 0;
                    for (size_t q = q_beg; q < q_end; q++) {
                        while (mi + 1u < n_mats && q >= q_offs[mi + 1u]) mi++;
                        const size_t nn = 4u * (q - q_offs[mi]);
                        const size_t ldc = N_list[mi];
                        const uint8_t *B_q8 = B_list[mi];
                        float *C = C_list[mi];
                        const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                        const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                        const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                        size_t m = 0;
                        for (; m + 7u < m_len; m += 8u) {
                            cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, 8u, b0, b1, b2, b3, nb,
                                                 &C[(m0 + m) * ldc + nn], ldc);
                        }
                        if (m < m_len) {
                            cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, m_len - m, b0, b1, b2, b3, nb,
                                                 &C[(m0 + m) * ldc + nn], ldc);
                        }
                        for (size_t r = 0; r < m_len; r++) {
                            for (size_t c = 0; c < 4u; c++) {
                                if (!isfinite(C[(m0 + r) * ldc + nn + c])) nonfinite = 1;
                            }
                        }
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
#endif
    if (svcntb() == 16) {
        size_t p_offs[9] = {0};
        int all_even = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 1u) != 0) {
                all_even = 0;
                break;
            }
            p_offs[i + 1u] = p_offs[i] + (N_list[i] / 2u);
        }
        const size_t total_pairs = p_offs[n_mats];
        if (all_even && total_pairs > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite) if (QUANT_CAN_OMP(total_pairs * 2u, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t p_beg = 0, p_end = total_pairs;
                qwen4_omp_range(total_pairs, tid, nth, &p_beg, &p_end);
                size_t mi = 0;
                for (size_t p = p_beg; p < p_end; p++) {
                    while (mi + 1u < n_mats && p >= p_offs[mi + 1u]) mi++;
                    const size_t nn = 2u * (p - p_offs[mi]);
                    const size_t ldc = N_list[mi];
                    const uint8_t *b0 = B_list[mi] + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_list[mi] + (nn + 1u) * row_bytes;
                    float *C = C_list[mi];
                    if (M == 1u && qwen4_compact_hc_enabled() && p + 1u < p_end && (p + 1u) < p_offs[mi + 1u]) {
                        const uint8_t *b2 = B_list[mi] + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_list[mi] + (nn + 3u) * row_bytes;
                        q8_0_q8_0_dot_quad_sve128(aq, b0, b1, b2, b3, nb, &C[nn]);
                        for (size_t d = 0; d < 4u; d++) {
                            if (!isfinite(C[nn + d])) nonfinite = 1;
                        }
                        p++;
                        continue;
                    }
                    size_t m = 0;
                    for (; m + 3u < M; m += 4u) {
                        q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn],
                                                 &C[(m + 2u) * ldc + nn], &C[(m + 3u) * ldc + nn], 1u);
                    }
                    if (M - m == 3u) {
                        q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn],
                                                 &C[(m + 2u) * ldc + nn], 1u);
                    } else if (M - m == 2u) {
                        q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn], 1u);
                    } else if (M - m == 1u) {
                        q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb, &C[m * ldc + nn + 0u],
                                                  &C[m * ldc + nn + 1u]);
                    }
                    for (size_t r = 0; r < M; r++) {
                        if (!isfinite(C[r * ldc + nn]) || !isfinite(C[r * ldc + nn + 1u])) nonfinite = 1;
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
#endif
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

#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16 && (N % 2) == 0) {
        const size_t nb = K / 32;
        const size_t row_bytes = nb * 34;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        if (!aq) return -1;
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[16 * 32];
        int thr_ids[16 * 32];
        const size_t n_slots = (size_t)max_th * M;
        float *tvals = n_slots <= 512u ? thr_vals : malloc(n_slots * sizeof(float));
        int *tids = n_slots <= 512u ? thr_ids : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids != thr_ids) free(tids);
            if (aq != stack_buf) free(aq);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) {
            tvals[i] = -INFINITY;
            tids[i] = -1;
        }

        const size_t pairs = N / 2;
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : any_nonfinite) if (!omp_in_parallel() && pairs >= 256)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = (pairs * (size_t)tid) / (size_t)nth;
            size_t p_end = (pairs * (size_t)(tid + 1)) / (size_t)nth;
            float *my_val = tvals + (size_t)tid * M;
            int *my_id = tids + (size_t)tid * M;

            for (size_t p = p_beg; p < p_end; p++) {
                size_t nn = 2 * p;
                if (p + 2 < p_end) __builtin_prefetch(B_q8 + (nn + 4) * row_bytes, 0, 0);
                const uint8_t *b0 = B_q8 + nn * row_bytes;
                const uint8_t *b1 = B_q8 + (nn + 1) * row_bytes;
                size_t m = 0;
                for (; m + 3 < M; m += 4) {
                    float c[4][2];
                    q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, c[0], c[1], c[2], c[3], 1);
                    for (size_t r = 0; r < 4; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) {
                            any_nonfinite = 1;
                            continue;
                        }
                        if (v0 > my_val[m + r]) {
                            my_val[m + r] = v0;
                            my_id[m + r] = (int)nn;
                        }
                        if (v1 > my_val[m + r]) {
                            my_val[m + r] = v1;
                            my_id[m + r] = (int)(nn + 1);
                        }
                    }
                }
                if (m + 3 == M) {
                    float c[3][2];
                    q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, c[0], c[1], c[2], 1);
                    for (size_t r = 0; r < 3; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) {
                            any_nonfinite = 1;
                            continue;
                        }
                        if (v0 > my_val[m + r]) {
                            my_val[m + r] = v0;
                            my_id[m + r] = (int)nn;
                        }
                        if (v1 > my_val[m + r]) {
                            my_val[m + r] = v1;
                            my_id[m + r] = (int)(nn + 1);
                        }
                    }
                    m += 3;
                }
                for (; m + 1 < M; m += 2) {
                    float c[2][2];
                    q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb, c[0], c[1], 1);
                    for (size_t r = 0; r < 2; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) {
                            any_nonfinite = 1;
                            continue;
                        }
                        if (v0 > my_val[m + r]) {
                            my_val[m + r] = v0;
                            my_id[m + r] = (int)nn;
                        }
                        if (v1 > my_val[m + r]) {
                            my_val[m + r] = v1;
                            my_id[m + r] = (int)(nn + 1);
                        }
                    }
                }
                for (; m < M; m++) {
                    float v0, v1;
                    q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb, &v0, &v1);
                    if (!isfinite(v0) || !isfinite(v1)) {
                        any_nonfinite = 1;
                        continue;
                    }
                    if (v0 > my_val[m]) {
                        my_val[m] = v0;
                        my_id[m] = (int)nn;
                    }
                    if (v1 > my_val[m]) {
                        my_val[m] = v1;
                        my_id[m] = (int)(nn + 1);
                    }
                }
            }
        }

        if (!any_nonfinite) {
            for (size_t m = 0; m < M; m++) {
                float best_v = -INFINITY;
                int best_i = 0;
                for (int t = 0; t < max_th; t++) {
                    int id = tids[(size_t)t * M + m];
                    float v = tvals[(size_t)t * M + m];
                    if (id >= 0 && v > best_v) {
                        best_v = v;
                        best_i = id;
                    }
                }
                out_argmax[m] = best_i;
            }
        }

        if (tvals != thr_vals) free(tvals);
        if (tids != thr_ids) free(tids);
        if (aq != stack_buf) free(aq);
        return any_nonfinite ? -1 : 0;
    }
#endif
    return 1;
}

static inline int cpu_try_dual_q2k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
#if defined(__ARM_FEATURE_SVE)
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && (K / 256u) <= 8u) {
        return cix_q2k_dual_mm_i8mm(A_q8k, B0, B1, C0, C1, M, N, K / 256u);
    }
#endif
    if (svcntb() == 16 && M >= 1u && M <= 4u && (N & 1u) == 0u && (!qwen4_compact_hc_enabled() || M == 1u)) {
        const size_t nb = K / 256u;
        const size_t np = N / 2u;
        const size_t tot = np * 2u;
        const size_t rb = nb * 84u;
        const size_t rba = nb * 292u;
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite) if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gp = g_beg; gp < g_end; gp++) {
                const uint8_t *Bm = (gp < np) ? B0 : B1;
                float *Cm = (gp < np) ? C0 : C1;
                const size_t n = 2u * ((gp < np) ? gp : (gp - np));
                const uint8_t *b0 = Bm + (n + 0u) * rb;
                const uint8_t *b1 = Bm + (n + 1u) * rb;
                if (M == 1u) {
                    q2k_q8k_dot_pair_sve128(b0, b1, A_q8k, nb, &Cm[n + 0u], &Cm[n + 1u]);
                } else if (M == 2u) {
                    float o0[2], o1[2];
                    q2k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0];
                    Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1];
                    Cm[1u * N + n + 1u] = o1[1];
                } else if (M == 3u) {
                    float o0[2], o1[2];
                    q2k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0];
                    Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1];
                    Cm[1u * N + n + 1u] = o1[1];
                    q2k_q8k_dot_pair_sve128(b0, b1, A_q8k + 2u * rba, nb, &Cm[2u * N + n + 0u],
                                            &Cm[2u * N + n + 1u]);
                } else {
                    float o0[4], o1[4];
                    q2k_q8k_dot_4x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_4x1_sve128(b1, A_q8k, rba, nb, o1);
                    for (size_t r = 0; r < 4u; r++) {
                        Cm[r * N + n + 0u] = o0[r];
                        Cm[r * N + n + 1u] = o1[r];
                    }
                }
                for (size_t r = 0; r < M; r++) {
                    if (!isfinite(Cm[r * N + n + 0u]) || !isfinite(Cm[r * N + n + 1u])) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
    return 1;
}

static inline int cpu_try_dual_q4k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
#if defined(__ARM_FEATURE_SVE)
    if (svcntb() == 16 && M >= 1u && M <= 4u && (N & 1u) == 0u && (!qwen4_compact_hc_enabled() || M == 1u)) {
        const size_t nb = K / 256u;
        const size_t np = N / 2u;
        const size_t tot = np * 2u;
        const size_t rb = nb * 144u;
        const size_t rba = nb * 292u;
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite) if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gp = g_beg; gp < g_end; gp++) {
                const uint8_t *Bm = (gp < np) ? B0 : B1;
                float *Cm = (gp < np) ? C0 : C1;
                const size_t n = 2u * ((gp < np) ? gp : (gp - np));
                const uint8_t *b0 = Bm + (n + 0u) * rb;
                const uint8_t *b1 = Bm + (n + 1u) * rb;
                if (M == 1u) {
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k, nb, &Cm[n + 0u], &Cm[n + 1u]);
                } else if (M == 2u) {
                    float o0[2], o1[2];
                    q4k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0];
                    Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1];
                    Cm[1u * N + n + 1u] = o1[1];
                } else if (M == 3u) {
                    float o0[2], o1[2];
                    q4k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0];
                    Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1];
                    Cm[1u * N + n + 1u] = o1[1];
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k + 2u * rba, nb, &Cm[2u * N + n + 0u],
                                            &Cm[2u * N + n + 1u]);
                } else {
                    float o0[4], o1[4];
                    q4k_q8k_dot_4x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_4x1_sve128(b1, A_q8k, rba, nb, o1);
                    for (size_t r = 0; r < 4u; r++) {
                        Cm[r * N + n + 0u] = o0[r];
                        Cm[r * N + n + 1u] = o1[r];
                    }
                }
                for (size_t r = 0; r < M; r++) {
                    if (!isfinite(Cm[r * N + n + 0u]) || !isfinite(Cm[r * N + n + 1u])) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
    return 1;
}

static inline int cpu_try_q2k(const uint8_t *A_q8k, const uint8_t *B_q2k, float *C, size_t M, size_t N,
                              size_t nb) {
    const size_t K = nb * 256u;
    (void)K;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q2k_mm_i8mm(A_q8k, B_q2k, C, M, N, N, nb);
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (M == 1u && (N & 3u) == 0u && svcntb() == 16 && qwen4_compact_hc_enabled()) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t q = 0; q < nq; q++) {
            const size_t n = 4u * q;
            if (q + 2u < nq) __builtin_prefetch(B_q2k + (n + 8u) * nb * 84u, 0, 0);
            q2k_q8k_dot_quad_sve128(B_q2k + (n + 0u) * nb * 84u, B_q2k + (n + 1u) * nb * 84u,
                                    B_q2k + (n + 2u) * nb * 84u, B_q2k + (n + 3u) * nb * 84u, A_q8k, nb, &C[n]);
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && svcntb() == 16) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < np; p++) {
            const size_t n = 2u * p;
            if (p + 2u < np) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
            q2k_q8k_dot_pair_sve128(B_q2k + n * nb * 84u, B_q2k + (n + 1u) * nb * 84u, A_q8k, nb, &C[n],
                                    &C[n + 1u]);
        }
        return 0;
    }
#endif
    return 1;
}

static inline size_t cpu_q2k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    size_t m = 0;
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        for (; m + 3 < M; m += 4) {
            float out4[4];
            q2k_q8k_dot_4x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out4);
            C[(m + 0) * N] = out4[0];
            C[(m + 1) * N] = out4[1];
            C[(m + 2) * N] = out4[2];
            C[(m + 3) * N] = out4[3];
        }
        for (; m + 1 < M; m += 2) {
            float out2[2];
            q2k_q8k_dot_2x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out2);
            C[(m + 0) * N] = out2[0];
            C[(m + 1) * N] = out2[1];
        }
    }
#endif
    return m;
}

static inline int cpu_try_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *B_q2k,
                                  float *C, size_t M, size_t N, size_t nb) {
    const size_t K = nb * 256u;
    (void)K;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q2k_mm_i8mm_ex(A_q8k_pool, row_indices, B_q2k, C, M, N, N, nb);
    }
#endif
    return 1;
}

static inline size_t cpu_indexed_rows(const uint8_t *A_q8k_pool, const size_t *row_indices, const uint8_t *brow,
                                      float *C, size_t M, size_t N, size_t nb) {
    size_t m = 0;
    const size_t row_stride = nb * 292u;
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        for (; m + 3 < M; m += 4) {
            float out4[4];
            q2k_q8k_dot_4ptrs_sve128(brow, A_q8k_pool + row_indices[m + 0] * row_stride,
                                     A_q8k_pool + row_indices[m + 1] * row_stride,
                                     A_q8k_pool + row_indices[m + 2] * row_stride,
                                     A_q8k_pool + row_indices[m + 3] * row_stride, nb, out4);
            C[(m + 0) * N] = out4[0];
            C[(m + 1) * N] = out4[1];
            C[(m + 2) * N] = out4[2];
            C[(m + 3) * N] = out4[3];
        }
        for (; m + 1 < M; m += 2) {
            float out2[2];
            q2k_q8k_dot_2ptrs_sve128(brow, A_q8k_pool + row_indices[m + 0] * row_stride,
                                     A_q8k_pool + row_indices[m + 1] * row_stride, nb, out2);
            C[(m + 0) * N] = out2[0];
            C[(m + 1) * N] = out2[1];
        }
    }
#endif
    return m;
}

static inline int cpu_try_q4k(const uint8_t *A_q8k, const uint8_t *B_q4k, float *C, size_t M, size_t N,
                              size_t nb) {
    const size_t K = nb * 256u;
    (void)K;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q4k_mm_i8mm(A_q8k, B_q4k, C, M, N, N, nb);
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (M == 1u && (N & 3u) == 0u && svcntb() == 16 && qwen4_compact_hc_enabled()) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t q = 0; q < nq; q++) {
            const size_t n = 4u * q;
            if (q + 2u < nq) __builtin_prefetch(B_q4k + (n + 8u) * nb * 144u, 0, 0);
            q4k_q8k_dot_quad_sve128(B_q4k + (n + 0u) * nb * 144u, B_q4k + (n + 1u) * nb * 144u,
                                    B_q4k + (n + 2u) * nb * 144u, B_q4k + (n + 3u) * nb * 144u, A_q8k, nb, &C[n]);
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && svcntb() == 16) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < np; p++) {
            const size_t n = 2u * p;
            if (p + 2u < np) __builtin_prefetch(B_q4k + (n + 4u) * nb * 144u, 0, 0);
            q4k_q8k_dot_pair_sve128(B_q4k + n * nb * 144u, B_q4k + (n + 1u) * nb * 144u, A_q8k, nb, &C[n],
                                    &C[n + 1u]);
        }
        return 0;
    }
#endif
    return 1;
}

static inline size_t cpu_q4k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    size_t m = 0;
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        for (; m + 3 < M; m += 4) {
            float out4[4];
            q4k_q8k_dot_4x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out4);
            C[(m + 0) * N] = out4[0];
            C[(m + 1) * N] = out4[1];
            C[(m + 2) * N] = out4[2];
            C[(m + 3) * N] = out4[3];
        }
        for (; m + 1 < M; m += 2) {
            float out2[2];
            q4k_q8k_dot_2x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out2);
            C[(m + 0) * N] = out2[0];
            C[(m + 1) * N] = out2[1];
        }
    }
#endif
    return m;
}

static inline int cpu_try_bf16(const uint16_t *abf, const uint16_t *B_bf16, float *C, size_t M, size_t N,
                               size_t K) {
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && (K & 7u) == 0u) {
        int rc = cix_bf16_mm_2d(abf, B_bf16, C, M, N, K);
        return rc;
    }
#endif
    /* L2-resident M-blocking (32 * 8192 * 2 = 512 KiB fits in private A720 L2!) + 2-col pairing,
     * preserving exact `vshll_n_u16 + vfmaq_f32` dual-accumulator rounding order! */
    const size_t bm_step = 32u;
    const size_t n_pairs = N / 2u;
    for (size_t m0 = 0; m0 < M; m0 += bm_step) {
        const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < n_pairs; p++) {
            const size_t n = 2u * p;
            const uint16_t *b0 = B_bf16 + n * K;
            const uint16_t *b1 = B_bf16 + (n + 1u) * K;
            if (p + 2u < n_pairs) {
                __builtin_prefetch(B_bf16 + (n + 4u) * K, 0, 0);
                __builtin_prefetch(B_bf16 + (n + 5u) * K, 0, 0);
            }
            size_t m = m0;
            for (; m + 3u < m_end; m += 4u) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                const uint16_t *a2 = abf + (m + 2u) * K;
                const uint16_t *a3 = abf + (m + 3u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                float32x4_t c20a = vdupq_n_f32(0.0f), c20b = vdupq_n_f32(0.0f);
                float32x4_t c21a = vdupq_n_f32(0.0f), c21b = vdupq_n_f32(0.0f);
                float32x4_t c30a = vdupq_n_f32(0.0f), c30b = vdupq_n_f32(0.0f);
                float32x4_t c31a = vdupq_n_f32(0.0f), c31b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
#define BF16_PAIR_ACC(APTR, C0A, C0B, C1A, C1B)                                                                   \
    do {                                                                                                          \
        const uint16x8_t vx = vld1q_u16((APTR) + k);                                                              \
        const float32x4_t xf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16));                         \
        const float32x4_t xf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16));                        \
        C0A = vfmaq_f32(C0A, xf0, y0f0);                                                                          \
        C0B = vfmaq_f32(C0B, xf1, y0f1);                                                                          \
        C1A = vfmaq_f32(C1A, xf0, y1f0);                                                                          \
        C1B = vfmaq_f32(C1B, xf1, y1f1);                                                                          \
    } while (0)
                    BF16_PAIR_ACC(a0, c00a, c00b, c01a, c01b);
                    BF16_PAIR_ACC(a1, c10a, c10b, c11a, c11b);
                    BF16_PAIR_ACC(a2, c20a, c20b, c21a, c21b);
                    BF16_PAIR_ACC(a3, c30a, c30b, c31a, c31b);
#undef BF16_PAIR_ACC
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                float s20 = vaddvq_f32(vaddq_f32(c20a, c20b)), s21 = vaddvq_f32(vaddq_f32(c21a, c21b));
                float s30 = vaddvq_f32(vaddq_f32(c30a, c30b)), s31 = vaddvq_f32(vaddq_f32(c31a, c31b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]);
                    float x2 = bf16_to_f32_fast(a2[k]), x3 = bf16_to_f32_fast(a3[k]);
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                    s20 += x2 * y0;
                    s21 += x2 * y1;
                    s30 += x3 * y0;
                    s31 += x3 * y1;
                }
                C[(m + 0u) * N + n] = s00;
                C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10;
                C[(m + 1u) * N + n + 1u] = s11;
                C[(m + 2u) * N + n] = s20;
                C[(m + 2u) * N + n + 1u] = s21;
                C[(m + 3u) * N + n] = s30;
                C[(m + 3u) * N + n + 1u] = s31;
            }
            if (m + 3u == m_end) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                const uint16_t *a2 = abf + (m + 2u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                float32x4_t c20a = vdupq_n_f32(0.0f), c20b = vdupq_n_f32(0.0f);
                float32x4_t c21a = vdupq_n_f32(0.0f), c21b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    const uint16x8_t vx0 = vld1q_u16(a0 + k);
                    const uint16x8_t vx1 = vld1q_u16(a1 + k);
                    const uint16x8_t vx2 = vld1q_u16(a2 + k);
                    const float32x4_t x0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx0), 16));
                    const float32x4_t x0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx0), 16));
                    const float32x4_t x1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx1), 16));
                    const float32x4_t x1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx1), 16));
                    const float32x4_t x2f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx2), 16));
                    const float32x4_t x2f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx2), 16));
                    c00a = vfmaq_f32(c00a, x0f0, y0f0);
                    c00b = vfmaq_f32(c00b, x0f1, y0f1);
                    c01a = vfmaq_f32(c01a, x0f0, y1f0);
                    c01b = vfmaq_f32(c01b, x0f1, y1f1);
                    c10a = vfmaq_f32(c10a, x1f0, y0f0);
                    c10b = vfmaq_f32(c10b, x1f1, y0f1);
                    c11a = vfmaq_f32(c11a, x1f0, y1f0);
                    c11b = vfmaq_f32(c11b, x1f1, y1f1);
                    c20a = vfmaq_f32(c20a, x2f0, y0f0);
                    c20b = vfmaq_f32(c20b, x2f1, y0f1);
                    c21a = vfmaq_f32(c21a, x2f0, y1f0);
                    c21b = vfmaq_f32(c21b, x2f1, y1f1);
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                float s20 = vaddvq_f32(vaddq_f32(c20a, c20b)), s21 = vaddvq_f32(vaddq_f32(c21a, c21b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]), x2 = bf16_to_f32_fast(a2[k]);
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                    s20 += x2 * y0;
                    s21 += x2 * y1;
                }
                C[(m + 0u) * N + n] = s00;
                C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10;
                C[(m + 1u) * N + n + 1u] = s11;
                C[(m + 2u) * N + n] = s20;
                C[(m + 2u) * N + n + 1u] = s21;
                m += 3u;
            }
            for (; m + 1u < m_end; m += 2u) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    const uint16x8_t vx0 = vld1q_u16(a0 + k);
                    const uint16x8_t vx1 = vld1q_u16(a1 + k);
                    const float32x4_t x0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx0), 16));
                    const float32x4_t x0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx0), 16));
                    const float32x4_t x1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx1), 16));
                    const float32x4_t x1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx1), 16));
                    c00a = vfmaq_f32(c00a, x0f0, y0f0);
                    c00b = vfmaq_f32(c00b, x0f1, y0f1);
                    c01a = vfmaq_f32(c01a, x0f0, y1f0);
                    c01b = vfmaq_f32(c01b, x0f1, y1f1);
                    c10a = vfmaq_f32(c10a, x1f0, y0f0);
                    c10b = vfmaq_f32(c10b, x1f1, y0f1);
                    c11a = vfmaq_f32(c11a, x1f0, y1f0);
                    c11b = vfmaq_f32(c11b, x1f1, y1f1);
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]);
                    s00 += x0 * y0;
                    s01 += x0 * y1;
                    s10 += x1 * y0;
                    s11 += x1 * y1;
                }
                C[(m + 0u) * N + n] = s00;
                C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10;
                C[(m + 1u) * N + n + 1u] = s11;
            }
            for (; m < m_end; m++) {
                const uint16_t *arow = abf + m * K;
                float32x4_t c0a = vdupq_n_f32(0.0f), c0b = vdupq_n_f32(0.0f);
                float32x4_t c1a = vdupq_n_f32(0.0f), c1b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vx = vld1q_u16(arow + k);
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t xf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16));
                    const float32x4_t xf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16));
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    c0a = vfmaq_f32(c0a, xf0, y0f0);
                    c0b = vfmaq_f32(c0b, xf1, y0f1);
                    c1a = vfmaq_f32(c1a, xf0, y1f0);
                    c1b = vfmaq_f32(c1b, xf1, y1f1);
                }
                float s0 = vaddvq_f32(vaddq_f32(c0a, c0b));
                float s1 = vaddvq_f32(vaddq_f32(c1a, c1b));
                for (; k < K; k++) {
                    float xv = bf16_to_f32_fast(arow[k]);
                    s0 += xv * bf16_to_f32_fast(b0[k]);
                    s1 += xv * bf16_to_f32_fast(b1[k]);
                }
                C[m * N + n] = s0;
                C[m * N + n + 1u] = s1;
            }
        }
        if (N & 1u) {
            const size_t n = N - 1u;
            const uint16_t *brow = B_bf16 + n * K;
            for (size_t m = m0; m < m_end; m++) {
                const uint16_t *arow = abf + m * K;
                float32x4_t c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vx = vld1q_u16(arow + k);
                    const uint16x8_t vy = vld1q_u16(brow + k);
                    c1 = vfmaq_f32(c1, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16)),
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy), 16)));
                    c2 = vfmaq_f32(c2, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16)),
                                   vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy), 16)));
                }
                float sum = vaddvq_f32(vaddq_f32(c1, c2));
                for (; k < K; k++) sum += bf16_to_f32_fast(arow[k]) * bf16_to_f32_fast(brow[k]);
                C[m * N + n] = sum;
            }
        }
    }
    return 0;
}
