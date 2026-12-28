/* Private x86_64 implementation; included by the shared module. */
#pragma once

#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
#include "trace.h"
#endif

static int g_q8_pack_busy = 0;
static size_t g_q8_pack_cap = 0;
static qwen4_q8_pack8_blk *g_q8_pack_buf = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor)) static void q8_pack_shared_dtor(void) {
    free(g_q8_pack_buf);
    g_q8_pack_buf = NULL;
    g_q8_pack_cap = 0;
}
#endif

static qwen4_q8_pack8_blk *q8_acquire_pack8_ws(size_t n_blks, int *out_claimed) {
    *out_claimed = 0;
    if (__atomic_exchange_n(&g_q8_pack_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (n_blks > g_q8_pack_cap) {
            size_t ncap = n_blks < 8192u ? 8192u : n_blks;
            qwen4_q8_pack8_blk *nb = realloc(g_q8_pack_buf, ncap * sizeof(*nb));
            if (nb) {
                g_q8_pack_buf = nb;
                g_q8_pack_cap = ncap;
            }
        }
        if (g_q8_pack_cap >= n_blks && g_q8_pack_buf) {
            *out_claimed = 1;
            return g_q8_pack_buf;
        }
        __atomic_store_n(&g_q8_pack_busy, 0, __ATOMIC_RELEASE);
    }
    return malloc(n_blks * sizeof(qwen4_q8_pack8_blk));
}

static void q8_release_pack8_ws(qwen4_q8_pack8_blk *p, int claimed) {
    if (claimed)
        __atomic_store_n(&g_q8_pack_busy, 0, __ATOMIC_RELEASE);
    else
        free(p);
}

/* Only this provider has a cooperative packed-Q8 partition. The scope is a
 * call argument, never shared or inherited by another matmul on the caller. */
#define CPU_Q8_COOP_ROWS 1
static inline int q8_coop_eligible(size_t M, size_t N, size_t K, size_t full_m) {
    return full_m >= 512u && M >= 8u && M < full_m && K == 2048u && (N == 12288u || N == 8192u);
}

static uint32_t q8_coop_weight(const char *s) {
    if (!s || s[0] < '1' || s[0] > '8' || s[1] < '0' || s[1] > '9' ||
        s[2] < '0' || s[2] > '9' || s[3]) return 0;
    unsigned w = 100u * (s[0] - '0') + 10u * (s[1] - '0') + (s[2] - '0');
    return w <= 800u ? w : 0;
}

static uint32_t q8_coop_cum[QWEN4_MAX_OMP_SLOTS + 1];
static void q8_coop_init(void) {
    uint32_t w = q8_coop_weight(getenv("QWEN4_XE_Q8_PE_WEIGHT"));
    if (!w) return;
    pthread_once(&g_omp_w_once, init_omp_weights);
    if (!g_omp_hetero || g_omp_n_cpus < 2 || g_omp_n_cpus > QWEN4_MAX_OMP_SLOTS) return;
    for (int i = 0; i < g_omp_n_cpus; i++)
        q8_coop_cum[i + 1] = q8_coop_cum[i] + (g_omp_is_perf[i] ? w : 100u);
}

static const uint32_t *q8_coop_weights(void) {
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, q8_coop_init);
    return q8_coop_cum[1] ? q8_coop_cum : NULL;
}

static inline void q8_coop_range(const uint32_t *cum, size_t total, int tid, int nth,
                                 size_t *beg, size_t *end) {
    if (!cum || nth <= 1 || nth != g_omp_n_cpus || nth > QWEN4_MAX_OMP_SLOTS || tid < 0 || tid >= nth) {
        qwen4_omp_range(total, tid, nth, beg, end);
        return;
    }
    /* At most 3072 quads, each partition boundary rounded down identically. */
    *beg = (size_t)((uint64_t)total * cum[tid] / cum[nth]);
    *end = (size_t)((uint64_t)total * cum[tid + 1] / cum[nth]);
}

static inline int cpu_q8_cols(const uint8_t *aq, const uint8_t *B_q8, float *C, size_t M, size_t N, size_t ldc,
                              size_t nb, size_t row_bytes, size_t K, size_t *done, size_t full_m) {
    size_t tail = 0;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (M >= 8u && nb <= 256u && N >= 4u && xk->q8_pack8 && xk->q8_pack8x8 && xk->q8_pack8x4 && xk->q8_mx4 &&
        xk->q8_prep) {
        const size_t bm_step = 1024u;
        const size_t quads = N / 4u;
        const size_t octs = N / 8u;
        const int has_q4 = ((quads & 1u) != 0);
        const size_t max_m8 = ((M < bm_step ? M : bm_step) / 8u);
        int claimed_pk = 0;
        qwen4_q8_pack8_blk *ap = q8_acquire_pack8_ws(max_m8 * nb, &claimed_pk);
        if (ap) {
            const uint32_t *cum = q8_coop_eligible(M, N, K, full_m) ? q8_coop_weights() : NULL;
            float ad_tail[8 * 256];
            int32_t as_tail[8 * 256];
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                const size_t n_m8 = m_len / 8u;
                const size_t m8 = n_m8 * 8u;
                const size_t m_rem = m_len - m8;
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                /* Only the primary projection has the dispatch's full output stride. */
                qwen4_q8_chunk *chunk = NULL;
                if (K == 2048u && ldc == qwen4_trace_q8_ldc) {
                    int capacity = 1;
#ifdef _OPENMP
                    capacity = omp_get_max_threads();
#endif
                    chunk = qwen4_trace_q8_chunk(m0, m_len, N, capacity);
                }
#endif
                if (n_m8 > 0) {
                    xk->q8_pack8(aq + m0 * row_bytes, row_bytes, m8, nb, ap);
                }
                if (m_rem > 0) {
                    xk->q8_prep(aq + (m0 + m8) * row_bytes, row_bytes, m_rem, nb, ad_tail, as_tail);
                }
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                if (chunk) chunk->gemm = qwen4_trace_now_ms();
#endif
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                    qwen4_q8_worker *w = chunk && tid < chunk->capacity ? &chunk->workers[tid] : NULL;
                    if (w) {
                        if (tid == 0) chunk->nth = nth;
                        w->cpu_start = qwen4_trace_cpu_id();
                        w->start = qwen4_trace_now_ms();
                        w->tiles8 = w->tail_quads = 0;
                    }
#endif
                    if (n_m8 > 0 && octs > 0) {
                        size_t o_beg = 0, o_end = octs;
                        q8_coop_range(cum, octs, tid, nth, &o_beg, &o_end);
                        for (size_t o = o_beg; o < o_end; o++) {
                            const size_t nn = 8u * o;
                            xk->q8_pack8x8(ap, n_m8, B_q8 + nn * row_bytes, nb, &C[m0 * ldc + nn], ldc);
                        }
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                        if (w) w->tiles8 = o_end - o_beg;
#endif
                        if (has_q4 && tid == 0) {
                            const size_t nn = octs * 8u;
                            xk->q8_pack8x4(ap, n_m8, B_q8 + nn * row_bytes, nb, &C[m0 * ldc + nn], ldc);
                        }
                    } else if (n_m8 > 0 && has_q4 && tid == 0) {
                        xk->q8_pack8x4(ap, n_m8, B_q8, nb, &C[m0 * ldc], ldc);
                    }
                    if (m_rem > 0) {
                        size_t q_beg = 0, q_end = quads;
                        q8_coop_range(cum, quads, tid, nth, &q_beg, &q_end);
                        for (size_t q = q_beg; q < q_end; q++) {
                            const size_t nn = 4u * q;
                            const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                            const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                            const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                            const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                            size_t tm = 0;
                            for (; tm + 3u < m_rem; tm += 4u) {
                                xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes, ad_tail + tm * nb,
                                           as_tail + tm * nb, b0, b1, b2, b3, nb, 4u,
                                           &C[(m0 + m8 + tm + 0u) * ldc + nn], &C[(m0 + m8 + tm + 1u) * ldc + nn],
                                           &C[(m0 + m8 + tm + 2u) * ldc + nn], &C[(m0 + m8 + tm + 3u) * ldc + nn]);
                            }
                            if (tm < m_rem) {
                                const size_t r = m_rem - tm;
                                xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes, ad_tail + tm * nb,
                                           as_tail + tm * nb, b0, b1, b2, b3, nb, r,
                                           &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                           r > 1u ? &C[(m0 + m8 + tm + 1u) * ldc + nn] : NULL,
                                           r > 2u ? &C[(m0 + m8 + tm + 2u) * ldc + nn] : NULL, NULL);
                            }
                        }
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                        if (w) w->tail_quads = q_end - q_beg;
#endif
                    }
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                    if (w) {
                        w->finish = qwen4_trace_now_ms();
                        w->cpu_finish = qwen4_trace_cpu_id();
                        w->tiles4 = n_m8 && has_q4 && tid == 0;
                    }
#endif
                }
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
                if (chunk) chunk->end = qwen4_trace_now_ms();
#endif
            }
            q8_release_pack8_ws(ap, claimed_pk);
            tail = quads * 4u;
            goto col_tail;
        }
    }
    if (M >= 2u && M <= 7u && nb <= 256u && N >= 8u && (N & 7u) == 0u && xk->q8_pack4 && xk->q8_pack4x8) {
        const size_t noct = N / 8u;
        const size_t n_m4 = (M + 3u) / 4u; /* 1 or 2 */
        qwen4_q8_pack4_blk p4[2 * 256] __attribute__((aligned(32)));
        for (size_t mb = 0; mb < n_m4; mb++) {
            size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
            xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4 + mb * nb);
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
            size_t o_beg = 0, o_end = noct;
            qwen4_omp_range(noct, tid, nth, &o_beg, &o_end);
            for (size_t o = o_beg; o < o_end; o++) {
                const size_t nn = 8u * o;
                if (o + 1u < o_end) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                for (size_t mb = 0; mb < n_m4; mb++) {
                    size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                    xk->q8_pack4x8(p4 + mb * nb, vm, B_q8 + nn * row_bytes, row_bytes, nb,
                                   &C[(mb * 4u) * ldc + nn], ldc);
                }
            }
        }
        tail = noct * 8u;
        goto col_tail;
    }
    if (xk->q8_mx4 && xk->q8_prep && N >= 4u) {
        const size_t quads = N / 4u;
        const size_t bm_step = 1024u;
        float ad_stk[32 * 256];
        int32_t as_stk[32 * 256];
        const size_t need = (M < bm_step ? M : bm_step) * nb;
        float *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
        int32_t *as_buf = need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
        if (!ad_buf || !as_buf) {
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return -1;
        }
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
            xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t nn = 4u * q;
                    if (q + 1u < q_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                    size_t m = 0;
                    if (xk->q8_mx8) {
                        for (; m + 7u < m_len; m += 8u) {
                            xk->q8_mx8(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0,
                                       b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                        }
                    }
                    for (; m + 3u < m_len; m += 4u) {
                        xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0, b1,
                                   b2, b3, nb, 4u, &C[(m0 + m + 0u) * ldc + nn], &C[(m0 + m + 1u) * ldc + nn],
                                   &C[(m0 + m + 2u) * ldc + nn], &C[(m0 + m + 3u) * ldc + nn]);
                    }
                    if (m < m_len) {
                        const size_t rem = m_len - m;
                        xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0, b1,
                                   b2, b3, nb, rem, &C[(m0 + m + 0u) * ldc + nn],
                                   rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                   rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL, NULL);
                    }
                }
            }
        }
        if (ad_buf != ad_stk) free(ad_buf);
        if (as_buf != as_stk) free(as_buf);
        tail = quads * 4u;
    } else if (xk->q8_mx2 && xk->q8_prep && N >= 2u) {
        const size_t pairs = N / 2u;
        const size_t bm_step = 32u;
        float ad_stk[32 * 256];
        int32_t as_stk[32 * 256];
        const size_t need = (M < bm_step ? M : bm_step) * nb;
        float *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
        int32_t *as_buf = need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
        if (!ad_buf || !as_buf) {
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return -1;
        }
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
            xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t p_beg = 0, p_end = pairs;
                qwen4_omp_range(pairs, tid, nth, &p_beg, &p_end);
                for (size_t p = p_beg; p < p_end; p++) {
                    const size_t nn = 2u * p;
                    if (p + 2u < p_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + nn * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    size_t m = 0;
                    for (; m + 3u < m_len; m += 4u) {
                        xk->q8_mx2(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0, b1,
                                   nb, 4u, &C[(m0 + m + 0u) * ldc + nn], &C[(m0 + m + 1u) * ldc + nn],
                                   &C[(m0 + m + 2u) * ldc + nn], &C[(m0 + m + 3u) * ldc + nn], 1u);
                    }
                    if (m < m_len) {
                        const size_t rem = m_len - m;
                        xk->q8_mx2(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0, b1,
                                   nb, rem, &C[(m0 + m + 0u) * ldc + nn],
                                   rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                   rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL, NULL, 1u);
                    }
                }
            }
        }
        if (ad_buf != ad_stk) free(ad_buf);
        if (as_buf != as_stk) free(as_buf);
        tail = pairs * 2u;
    }
col_tail:;
    *done = tail;
    return 0;
}

static inline int cpu_try_multi_q8(const uint8_t *aq, size_t n_mats, const uint8_t *const *B_list,
                                   const size_t *N_list, float *const *C_list, size_t M, size_t K) {
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx4 && xk->q8_prep) {
        size_t q_offs[9];
        q_offs[0] = 0;
        int all_div4 = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 3u) != 0) {
                all_div4 = 0;
                break;
            }
            q_offs[i + 1u] = q_offs[i] + (N_list[i] / 4u);
        }
        const size_t total_quads = q_offs[n_mats];
        if (all_div4 && total_quads > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            const size_t bm_step = 1024u;
            if (M >= 8u && nb <= 256u && xk->q8_pack8 && xk->q8_pack8x8 && xk->q8_pack8x4) {
                size_t o_offs[9];
                o_offs[0] = 0;
                int all_div8 = 1;
                for (size_t i = 0; i < n_mats; i++) {
                    if ((N_list[i] & 7u) != 0) {
                        all_div8 = 0;
                        break;
                    }
                    o_offs[i + 1u] = o_offs[i] + (N_list[i] / 8u);
                }
                if (all_div8) {
                    const size_t total_octs = o_offs[n_mats];
                    const size_t max_m8 = ((M < bm_step ? M : bm_step) / 8u);
                    int claimed_pk = 0;
                    qwen4_q8_pack8_blk *ap = q8_acquire_pack8_ws(max_m8 * nb, &claimed_pk);
                    if (ap) {
                        float ad_tail[8 * 256];
                        int32_t as_tail[8 * 256];
                        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                            const size_t n_m8 = m_len / 8u;
                            const size_t m8 = n_m8 * 8u;
                            const size_t m_rem = m_len - m8;
                            if (n_m8 > 0) xk->q8_pack8(aq + m0 * row_bytes, row_bytes, m8, nb, ap);
                            if (m_rem > 0)
                                xk->q8_prep(aq + (m0 + m8) * row_bytes, row_bytes, m_rem, nb, ad_tail, as_tail);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_octs * 8u, K))
#endif
                            {
#ifdef _OPENMP
                                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                                int tid = 0, nth = 1;
#endif
                                if (n_m8 > 0) {
                                    size_t o_beg = 0, o_end = total_octs;
                                    qwen4_omp_range(total_octs, tid, nth, &o_beg, &o_end);
                                    size_t mi = 0;
                                    for (size_t o = o_beg; o < o_end; o++) {
                                        while (mi + 1u < n_mats && o >= o_offs[mi + 1u]) mi++;
                                        const size_t nn = 8u * (o - o_offs[mi]);
                                        xk->q8_pack8x8(ap, n_m8, B_list[mi] + nn * row_bytes, nb,
                                                       &C_list[mi][m0 * N_list[mi] + nn], N_list[mi]);
                                    }
                                }
                                if (m_rem > 0) {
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
                                        size_t tm = 0;
                                        for (; tm + 3u < m_rem; tm += 4u) {
                                            xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                                       ad_tail + tm * nb, as_tail + tm * nb, b0, b1, b2, b3, nb,
                                                       4u, &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 1u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 2u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 3u) * ldc + nn]);
                                        }
                                        if (tm < m_rem) {
                                            const size_t r = m_rem - tm;
                                            xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                                       ad_tail + tm * nb, as_tail + tm * nb, b0, b1, b2, b3, nb, r,
                                                       &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                                       r > 1u ? &C[(m0 + m8 + tm + 1u) * ldc + nn] : NULL,
                                                       r > 2u ? &C[(m0 + m8 + tm + 2u) * ldc + nn] : NULL, NULL);
                                        }
                                    }
                                }
                            }
                        }
                        q8_release_pack8_ws(ap, claimed_pk);
                        return 0;
                    }
                }
            }
            if (M >= 2u && M <= 7u && nb <= 256u && xk->q8_pack4 && xk->q8_pack4x8) {
                int all_oct_m = 1;
                size_t o_offs_m[9] = {0};
                for (size_t i = 0; i < n_mats; i++) {
                    if ((N_list[i] & 7u) != 0u) {
                        all_oct_m = 0;
                        break;
                    }
                    o_offs_m[i + 1u] = o_offs_m[i] + (N_list[i] / 8u);
                }
                if (all_oct_m && o_offs_m[n_mats] > 0) {
                    const size_t total_octs_m = o_offs_m[n_mats];
                    const size_t n_m4 = (M + 3u) / 4u;
                    qwen4_q8_pack4_blk p4_m[2 * 256] __attribute__((aligned(32)));
                    for (size_t mb = 0; mb < n_m4; mb++) {
                        size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                        xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4_m + mb * nb);
                    }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_octs_m * 8u, K))
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                        int tid = 0, nth = 1;
#endif
                        size_t o_beg = 0, o_end = total_octs_m;
                        qwen4_omp_range(total_octs_m, tid, nth, &o_beg, &o_end);
                        size_t mi = 0;
                        for (size_t o = o_beg; o < o_end; o++) {
                            while (mi + 1u < n_mats && o >= o_offs_m[mi + 1u]) mi++;
                            const size_t nn = 8u * (o - o_offs_m[mi]);
                            const uint8_t *B_q8 = B_list[mi];
                            float *C = C_list[mi];
                            const size_t ldc = N_list[mi];
                            if (o + 1u < o_offs_m[mi + 1u]) {
                                __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                            }
                            for (size_t mb = 0; mb < n_m4; mb++) {
                                size_t m0 = mb * 4u;
                                size_t vm = (m0 + 4u <= M) ? 4u : (M - m0);
                                xk->q8_pack4x8(p4_m + mb * nb, vm, B_q8 + nn * row_bytes, row_bytes, nb,
                                               &C[m0 * ldc + nn], ldc);
                            }
                        }
                    }
                    return 0;
                }
            }
            float ad_stk[32 * 256];
            int32_t as_stk[32 * 256];
            const size_t need = (M < bm_step ? M : bm_step) * nb;
            float *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
            int32_t *as_buf =
                need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
            if (!ad_buf || !as_buf) {
                if (ad_buf != ad_stk) free(ad_buf);
                if (as_buf != as_stk) free(as_buf);
                return -1;
            }
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_quads * 4u, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    size_t q_beg = 0, q_end = total_quads;
                    qwen4_omp_range(total_quads, tid, nth, &q_beg, &q_end);
                    size_t mi = 0;
                    for (size_t q = q_beg; q < q_end; q++) {
                        while (mi + 1u < n_mats && q >= q_offs[mi + 1u]) mi++;
                        const size_t lq = q - q_offs[mi];
                        const size_t nn = 4u * lq;
                        const size_t ldc = N_list[mi];
                        const uint8_t *B_q8 = B_list[mi];
                        float *C = C_list[mi];
                        if (q + 1u < q_offs[mi + 1u]) {
                            __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                        }
                        const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                        const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                        const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                        size_t m = 0;
                        if (xk->q8_mx8) {
                            for (; m + 7u < m_len; m += 8u) {
                                xk->q8_mx8(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                           b0, b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                            }
                        }
                        for (; m + 3u < m_len; m += 4u) {
                            xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0,
                                       b1, b2, b3, nb, 4u, &C[(m0 + m + 0u) * ldc + nn],
                                       &C[(m0 + m + 1u) * ldc + nn], &C[(m0 + m + 2u) * ldc + nn],
                                       &C[(m0 + m + 3u) * ldc + nn]);
                        }
                        if (m < m_len) {
                            const size_t rem = m_len - m;
                            xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb, b0,
                                       b1, b2, b3, nb, rem, &C[(m0 + m + 0u) * ldc + nn],
                                       rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                       rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL, NULL);
                        }
                    }
                }
            }
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return 0;
        }
    }
    return 1;
}

static inline int cpu_try_argmax_cols(const float *A, const uint8_t *B_sub, size_t M, size_t K, size_t col_beg,
                                      size_t N, float *out_vals, int *out_ids) {
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx4 && xk->q8_prep && (N % 4u) == 0u) {
        const size_t nb = K / 32u;
        const size_t row_bytes = nb * 34u;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        float ad_stk[8 * 256];
        int32_t as_stk[8 * 256];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        float *ad = (M * nb) <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(M * nb * sizeof(float));
        int32_t *as = (M * nb) <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(M * nb * sizeof(int32_t));
        if (!aq || !ad || !as) {
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
        xk->q8_prep(aq, row_bytes, M, nb, ad, as);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[32 * 32];
        int thr_ids[32 * 32];
        const size_t n_slots = (size_t)max_th * M;
        float *tvals = n_slots <= 1024u ? thr_vals : malloc(n_slots * sizeof(float));
        int *tids = n_slots <= 1024u ? thr_ids : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids != thr_ids) free(tids);
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) {
            tvals[i] = -INFINITY;
            tids[i] = -1;
        }

        const size_t quads = N / 4u;
        const int use_p4_arg =
            (M >= 2u && M <= 7u && nb <= 256u && (N % 8u) == 0u && xk->q8_pack4 && xk->q8_pack4x8);
        qwen4_q8_pack4_blk p4_arg[2 * 256] __attribute__((aligned(32)));
        const size_t n_m4_arg = (M + 3u) / 4u;
        if (use_p4_arg) {
            for (size_t mb = 0; mb < n_m4_arg; mb++) {
                size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4_arg + mb * nb);
            }
        }
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : any_nonfinite) if (!omp_in_parallel() && quads >= 128u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            float *my_val = tvals + (size_t)tid * M;
            int *my_id = tids + (size_t)tid * M;

            if (use_p4_arg) {
                const size_t noct = N / 8u;
                size_t o_beg = 0, o_end = noct;
                qwen4_omp_range(noct, tid, nth, &o_beg, &o_end);
                for (size_t o = o_beg; o < o_end; o++) {
                    const size_t nn = 8u * o;
                    if (o + 1u < o_end) __builtin_prefetch(B_sub + (nn + 8u) * row_bytes, 0, 0);
                    const int gid0 = (int)(col_beg + nn);
                    for (size_t mb = 0; mb < n_m4_arg; mb++) {
                        size_t m0 = mb * 4u;
                        size_t vm = (m0 + 4u <= M) ? 4u : (M - m0);
                        float c8[4][8];
                        xk->q8_pack4x8(p4_arg + mb * nb, vm, B_sub + nn * row_bytes, row_bytes, nb, c8[0], 8u);
                        for (size_t r = 0; r < vm; r++) {
                            for (int j = 0; j < 8; j++) {
                                float vj = c8[r][j];
                                if (!isfinite(vj)) {
                                    any_nonfinite = 1;
                                    continue;
                                }
                                if (vj > my_val[m0 + r]) {
                                    my_val[m0 + r] = vj;
                                    my_id[m0 + r] = gid0 + j;
                                }
                            }
                        }
                    }
                }
            } else {
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    size_t nn = 4u * q;
                    if (q + 1u < q_end) __builtin_prefetch(B_sub + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_sub + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_sub + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_sub + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_sub + (nn + 3u) * row_bytes;
                    const int gid0 = (int)(col_beg + nn);
                    size_t m = 0;
                    for (; m < M;) {
                        size_t step = (M - m >= 4u) ? 4u : (M - m);
                        float c[4][4];
                        xk->q8_mx4(aq + m * row_bytes, row_bytes, ad + m * nb, as + m * nb, b0, b1, b2, b3, nb,
                                   step, c[0], c[1], c[2], c[3]);
                        for (size_t r = 0; r < step; r++) {
                            for (int j = 0; j < 4; j++) {
                                float vj = c[r][j];
                                if (!isfinite(vj)) {
                                    any_nonfinite = 1;
                                    continue;
                                }
                                if (vj > my_val[m + r]) {
                                    my_val[m + r] = vj;
                                    my_id[m + r] = gid0 + j;
                                }
                            }
                        }
                        m += step;
                    }
                }
            }
        }

        if (!any_nonfinite) {
            for (size_t m = 0; m < M; m++) {
                float best_v = -INFINITY;
                int best_i = (int)col_beg;
                for (int t = 0; t < max_th; t++) {
                    int id = tids[(size_t)t * M + m];
                    float v = tvals[(size_t)t * M + m];
                    if (id >= 0 && v > best_v) {
                        best_v = v;
                        best_i = id;
                    }
                }
                out_vals[m] = best_v;
                out_ids[m] = best_i;
            }
        }

        if (tvals != thr_vals) free(tvals);
        if (tids != thr_ids) free(tids);
        if (aq != stack_buf) free(aq);
        if (ad != ad_stk) free(ad);
        if (as != as_stk) free(as);
        return any_nonfinite ? -1 : 0;
    }
    return 1;
}

static inline int cpu_try_argmax(const float *A, const uint8_t *B_q8, size_t M, size_t N, size_t K,
                                 int *out_argmax) {
    const qwen4_x86_kernels *xk_arg = qwen4_x86_get_kernels();
    if (xk_arg->q8_mx4 && xk_arg->q8_prep && (N % 4u) == 0u) {
        float v_stk[32];
        float *v_buf = M <= 32u ? v_stk : malloc(M * sizeof(float));
        if (!v_buf) return -1;
        int rc = matmul_q8_0_argmax_cols_cpu(A, B_q8, M, K, 0u, N, v_buf, out_argmax);
        if (v_buf != v_stk) free(v_buf);
        return rc;
    }

    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx2 && xk->q8_prep && (N % 2u) == 0u) {
        const size_t nb = K / 32u;
        const size_t row_bytes = nb * 34u;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        float ad_stk[8 * 256];
        int32_t as_stk[8 * 256];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        float *ad = (M * nb) <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(M * nb * sizeof(float));
        int32_t *as = (M * nb) <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(M * nb * sizeof(int32_t));
        if (!aq || !ad || !as) {
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
        xk->q8_prep(aq, row_bytes, M, nb, ad, as);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[32 * 32];
        int thr_ids[32 * 32];
        const size_t n_slots = (size_t)max_th * M;
        float *tvals = n_slots <= 1024u ? thr_vals : malloc(n_slots * sizeof(float));
        int *tids = n_slots <= 1024u ? thr_ids : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids != thr_ids) free(tids);
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) {
            tvals[i] = -INFINITY;
            tids[i] = -1;
        }

        const size_t pairs = N / 2u;
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : any_nonfinite) if (!omp_in_parallel() && pairs >= 256u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = pairs;
            qwen4_omp_range(pairs, tid, nth, &p_beg, &p_end);
            float *my_val = tvals + (size_t)tid * M;
            int *my_id = tids + (size_t)tid * M;

            for (size_t p = p_beg; p < p_end; p++) {
                size_t nn = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                const uint8_t *b0 = B_q8 + nn * row_bytes;
                const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                size_t m = 0;
                for (; m < M;) {
                    size_t step = (M - m >= 4u) ? 4u : (M - m);
                    float c[4][2];
                    xk->q8_mx2(aq + m * row_bytes, row_bytes, ad + m * nb, as + m * nb, b0, b1, nb, step, c[0],
                               c[1], c[2], c[3], 1u);
                    for (size_t r = 0; r < step; r++) {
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
                            my_id[m + r] = (int)(nn + 1u);
                        }
                    }
                    m += step;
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
        if (ad != ad_stk) free(ad);
        if (as != as_stk) free(as);
        return any_nonfinite ? -1 : 0;
    }

    return 1;
}

static inline int cpu_try_dual_q2k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
    const size_t nb = K / 256u;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= 512u)) && (N & 3u) == 0u && nb <= 8u && xk->q2k_dual_fast) {
        return xk->q2k_dual_fast(A_q8k, B0, B1, C0, C1, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N & 3u) == 0u && xk->q2k_mx4) {
        const size_t nq = N / 4u;
        const size_t tot = nq * 2u;
        const size_t rb = nb * 84u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gq = g_beg; gq < g_end; gq++) {
                const uint8_t *Bm = (gq < nq) ? B0 : B1;
                float *Cm = (gq < nq) ? C0 : C1;
                const size_t q = (gq < nq) ? gq : (gq - nq);
                const size_t n = 4u * q;
                xk->q2k_mx4(A_q8k, rba, M, Bm + (n + 0u) * rb, Bm + (n + 1u) * rb, Bm + (n + 2u) * rb,
                            Bm + (n + 3u) * rb, nb, &Cm[n], N);
            }
        }
        return 0;
    }
    return 1;
}

static inline int cpu_try_dual_q4k(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1, float *C0,
                                   float *C1, size_t M, size_t N, size_t K) {
    const size_t nb = K / 256u;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= (K == 2048u ? 512u : 2048u))) && (N % 4u) == 0u && nb <= 8u &&
        xk->q4k_dual_fast) {
        return xk->q4k_dual_fast(A_q8k, B0, B1, C0, C1, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N % 4u) == 0u && xk->q4k_mx4) {
        const size_t nq = N / 4u;
        const size_t tot = nq * 2u;
        const size_t rb = nb * 144u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gq = g_beg; gq < g_end; gq++) {
                const uint8_t *Bm = (gq < nq) ? B0 : B1;
                float *Cm = (gq < nq) ? C0 : C1;
                const size_t q = (gq < nq) ? gq : (gq - nq);
                const size_t n = 4u * q;
                xk->q4k_mx4(A_q8k, rba, M, Bm + (n + 0u) * rb, Bm + (n + 1u) * rb, Bm + (n + 2u) * rb,
                            Bm + (n + 3u) * rb, nb, &Cm[n], N);
            }
        }
        return 0;
    }
    return 1;
}

static inline int cpu_try_q2k(const uint8_t *A_q8k, const uint8_t *B_q2k, float *C, size_t M, size_t N,
                              size_t nb) {
    const size_t K = nb * 256u;
    (void)K;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= 512u)) && (N & 3u) == 0u && nb <= 8u && xk->q2k_mm_fast) {
        return xk->q2k_mm_fast(A_q8k, B_q2k, C, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N & 3u) == 0u && xk->q2k_mx4) {
        const size_t nq = N / 4u;
        const size_t rb = nb * 84u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q2k + (n + 4u) * rb, 0, 0);
                xk->q2k_mx4(A_q8k, rba, M, B_q2k + (n + 0u) * rb, B_q2k + (n + 1u) * rb, B_q2k + (n + 2u) * rb,
                            B_q2k + (n + 3u) * rb, nb, &C[n], N);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 3u) == 0u && xk->q2k_quad) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
                xk->q2k_quad(B_q2k + (n + 0u) * nb * 84u, B_q2k + (n + 1u) * nb * 84u, B_q2k + (n + 2u) * nb * 84u,
                             B_q2k + (n + 3u) * nb * 84u, A_q8k, nb, &C[n]);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && xk->q2k_pair) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = np;
            qwen4_omp_range(np, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
                xk->q2k_pair(B_q2k + n * nb * 84u, B_q2k + (n + 1u) * nb * 84u, A_q8k, nb, &C[n], &C[n + 1u]);
            }
        }
        return 0;
    }
    return 1;
}

static inline size_t cpu_q2k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    size_t m = 0;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q2k_mx1) {
        for (; m < M;) {
            size_t step = (M - m >= 4u) ? 4u : (M - m);
            const uint8_t *ptrs[4];
            float out4[4];
            for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k + (m + r) * nb * 292u;
            xk->q2k_mx1(brow, ptrs, step, nb, out4);
            for (size_t r = 0; r < step; r++) C[(m + r) * N] = out4[r];
            m += step;
        }
    }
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
    size_t m = 0;
    const size_t row_stride = nb * 292u;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q2k_mx1) {
        for (; m < M;) {
            size_t step = (M - m >= 4u) ? 4u : (M - m);
            const uint8_t *ptrs[4];
            float out4[4];
            for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k_pool + row_indices[m + r] * row_stride;
            xk->q2k_mx1(brow, ptrs, step, nb, out4);
            for (size_t r = 0; r < step; r++) C[(m + r) * N] = out4[r];
            m += step;
        }
    }
    return m;
}

static inline int cpu_try_q4k(const uint8_t *A_q8k, const uint8_t *B_q4k, float *C, size_t M, size_t N,
                              size_t nb) {
    const size_t K = nb * 256u;
    (void)K;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= (K == 2048u ? 512u : 2048u))) && (N % 4u) == 0u && nb <= 8u &&
        xk->q4k_mm_fast) {
        return xk->q4k_mm_fast(A_q8k, B_q4k, C, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N % 4u) == 0u && xk->q4k_mx4) {
        const size_t nq = N / 4u;
        const size_t rb = nb * 144u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q4k + (n + 4u) * rb, 0, 0);
                xk->q4k_mx4(A_q8k, rba, M, B_q4k + (n + 0u) * rb, B_q4k + (n + 1u) * rb, B_q4k + (n + 2u) * rb,
                            B_q4k + (n + 3u) * rb, nb, &C[n], N);
            }
        }
        return 0;
    }
    if (M == 1u && (N % 4u) == 0u && xk->q4k_quad) {
        const size_t nq = N / 4u;
        const size_t rb = nb * 144u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q4k + (n + 4u) * rb, 0, 0);
                xk->q4k_quad(B_q4k + (n + 0u) * rb, B_q4k + (n + 1u) * rb, B_q4k + (n + 2u) * rb,
                             B_q4k + (n + 3u) * rb, A_q8k, nb, &C[n]);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && xk->q4k_pair) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = np;
            qwen4_omp_range(np, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q4k + (n + 4u) * nb * 144u, 0, 0);
                xk->q4k_pair(B_q4k + n * nb * 144u, B_q4k + (n + 1u) * nb * 144u, A_q8k, nb, &C[n], &C[n + 1u]);
            }
        }
        return 0;
    }
    return 1;
}

static inline size_t cpu_q4k_rows(const uint8_t *A_q8k, const uint8_t *brow, float *C, size_t M, size_t N,
                                  size_t nb) {
    size_t m = 0;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q4k_mx1) {
        for (; m < M;) {
            size_t step = (M - m >= 4u) ? 4u : (M - m);
            const uint8_t *ptrs[4];
            float out4[4];
            for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k + (m + r) * nb * 292u;
            xk->q4k_mx1(brow, ptrs, step, nb, out4);
            for (size_t r = 0; r < step; r++) C[(m + r) * N] = out4[r];
            m += step;
        }
    }
    return m;
}

static inline int cpu_try_bf16(const uint16_t *abf, const uint16_t *B_bf16, float *C, size_t M, size_t N,
                               size_t K) {
    qwen4_bf16_mm_fn bf16_fn = qwen4_x86_get_kernels()->bf16_mm;
    if (bf16_fn) {
        int rc = bf16_fn(abf, B_bf16, C, M, N, K);
        return rc;
    }
    return 1;
}
