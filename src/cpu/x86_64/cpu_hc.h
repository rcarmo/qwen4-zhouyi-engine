/* Private x86_64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_hc(hc_ctx *ctx, const float *streams, size_t n_tokens, float *mixed, float *inject, size_t di_cols) {
    {
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        int can_fuse_hc = (ctx->down_type == GGML_T_Q8_0 &&
                           ctx->up_type == GGML_T_Q8_0 &&
                           (!ctx->npu || !ctx->npu->ready) &&
                           xk->has_avx2 && xk->q8_mx4 && xk->q8_prep &&
                           xk->silu_vec && xk->sigmoid_vec);
#ifdef _OPENMP
        if (omp_in_parallel()) can_fuse_hc = 0;
#endif
        if (can_fuse_hc) {
            const size_t nb_dn = QWEN4_HC_DIM / 32u;      /* 256 */
            const size_t rb_dn = nb_dn * 34u;             /* 8704 */
            const size_t nb_up = QWEN4_HC_LOW_RANK / 32u; /* 8 */
            const size_t rb_up = nb_up * 34u;             /* 272 */
            const size_t di_quads = di_cols / 4u;         /* 64 or 65 */
            const float inv_hc = 1.0f / (float) QWEN4_HC_STREAMS;
            const uint8_t *w_dn = (const uint8_t *) ctx->down_inject;
            const uint8_t *w_up = (const uint8_t *) ctx->up;

            if (n_tokens <= 4u) {
                /* Decode / speculative verify (T = 1..4): single OpenMP team, 0 heap bytes! */
                float   xn_stk[4u * QWEN4_HC_DIM];
                float   di_stk[4u * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS)];
                uint8_t xn_q8[4u * 256u * 34u];
                float   xn_ad[4u * 256u];
                int32_t xn_as[4u * 256u];
                int nonfinite = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    const size_t n_ts = n_tokens * QWEN4_HC_STREAMS;
                    for (size_t ts = (size_t) tid; ts < n_ts; ts += (size_t) nth) {
                        size_t t = ts / QWEN4_HC_STREAMS;
                        size_t s = ts % QWEN4_HC_STREAMS;
                        const float *st = streams + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                        const float *gm = ctx->norm + s * QWEN4_N_EMBD;
                        float sum_sq = sum_sq_2048_x86(st);
                        float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / (float) QWEN4_N_EMBD) + ctx->rms_eps);
                        float *dst = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                        uint8_t *qdst = xn_q8 + t * rb_dn + s * (64u * 34u);
                        rms_scale_2048_x86(st, gm, inv_rms, dst);
                        if (ctx->owned_norm) {
                            const float *onm = ctx->owned_norm + s * QWEN4_N_EMBD;
                            float qsrc[QWEN4_N_EMBD];
                            for (int i = 0; i < QWEN4_N_EMBD; i++) qsrc[i] = dst[i] * onm[i];
                            q8_0_quant_row(qsrc, qdst, QWEN4_N_EMBD);
                        } else {
                            q8_0_quant_row(dst, qdst, QWEN4_N_EMBD);
                        }
                        xk->q8_prep(qdst, 64u * 34u, 1u, 64u,
                                    xn_ad + t * nb_dn + s * 64u,
                                    xn_as + t * nb_dn + s * 64u);
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    size_t dq_beg = 0, dq_end = di_quads;
                    qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                    for (size_t q = dq_beg; q < dq_end; q++) {
                        const size_t nn = 4u * q;
                        xk->q8_mx4(xn_q8, rb_dn, xn_ad, xn_as,
                                   w_dn + (nn + 0u) * rb_dn, w_dn + (nn + 1u) * rb_dn,
                                   w_dn + (nn + 2u) * rb_dn, w_dn + (nn + 3u) * rb_dn,
                                   nb_dn, n_tokens,
                                   &di_stk[0u * di_cols + nn],
                                   n_tokens > 1u ? &di_stk[1u * di_cols + nn] : NULL,
                                   n_tokens > 2u ? &di_stk[2u * di_cols + nn] : NULL,
                                   n_tokens > 3u ? &di_stk[3u * di_cols + nn] : NULL);
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    if (tid == 0 && ctx->has_inject && inject) {
                        for (size_t t = 0; t < n_tokens; t++) {
                            const float *row = di_stk + t * di_cols;
                            float *inj_row = inject + t * QWEN4_HC_STREAMS;
                            for (int s = 0; s < QWEN4_HC_STREAMS; s++)
                                inj_row[s] = row[QWEN4_HC_LOW_RANK + s] * inv_hc;
                        }
                    }

                    const size_t ch_octs = QWEN4_N_EMBD / 8u; /* 256 */
                    size_t co_beg = 0, co_end = ch_octs;
                    qwen4_omp_range(ch_octs, tid, nth, &co_beg, &co_end);
                    if (co_beg < co_end) {
                        /* Thread-local L1d quantise of the tiny 256-dim low-rank vector (eliminates barrier!) */
                        float   lo_loc[4u * QWEN4_HC_LOW_RANK];
                        uint8_t lo_q8[4u * 8u * 34u];
                        float   lo_ad[4u * 8u];
                        int32_t lo_as[4u * 8u];
                        for (size_t t = 0; t < n_tokens; t++) {
                            const float *row = di_stk + t * di_cols;
                            float *lo_row = lo_loc + t * QWEN4_HC_LOW_RANK;
                            float scaled[QWEN4_HC_LOW_RANK];
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) scaled[i] = row[i] * inv_hc;
                            xk->silu_vec(lo_row, scaled, QWEN4_HC_LOW_RANK);
                            if (ctx->up_col_scale) {
                                for (int i = 0; i < QWEN4_HC_LOW_RANK; i++)
                                    lo_row[i] *= ctx->up_col_scale[i];
                            }
                            q8_0_quant_row(lo_row, lo_q8 + t * rb_up, QWEN4_HC_LOW_RANK);
                        }
                        xk->q8_prep(lo_q8, rb_up, n_tokens, nb_up, lo_ad, lo_as);

                        for (size_t co = co_beg; co < co_end; co++) {
                            const size_t i0 = 8u * co;
                            float acc[4][8] = {{0}};
                            float g8[4][8];
                            float sig8[32];
                            for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                                const size_t rn = s * QWEN4_N_EMBD + i0;
                                xk->q8_mx4(lo_q8, rb_up, lo_ad, lo_as,
                                           w_up + (rn + 0u) * rb_up, w_up + (rn + 1u) * rb_up,
                                           w_up + (rn + 2u) * rb_up, w_up + (rn + 3u) * rb_up,
                                           nb_up, n_tokens,
                                           &g8[0][0], n_tokens > 1u ? &g8[1][0] : NULL,
                                           n_tokens > 2u ? &g8[2][0] : NULL, n_tokens > 3u ? &g8[3][0] : NULL);
                                xk->q8_mx4(lo_q8, rb_up, lo_ad, lo_as,
                                           w_up + (rn + 4u) * rb_up, w_up + (rn + 5u) * rb_up,
                                           w_up + (rn + 6u) * rb_up, w_up + (rn + 7u) * rb_up,
                                           nb_up, n_tokens,
                                           &g8[0][4], n_tokens > 1u ? &g8[1][4] : NULL,
                                           n_tokens > 2u ? &g8[2][4] : NULL, n_tokens > 3u ? &g8[3][4] : NULL);
                                xk->sigmoid_vec(sig8, &g8[0][0], n_tokens * 8u);
                                for (size_t t = 0; t < n_tokens; t++) {
                                    const float *xs = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD + i0;
                                    const float *sg = sig8 + t * 8u;
                                    for (size_t k = 0; k < 8u; k++) acc[t][k] += xs[k] * sg[k];
                                }
                            }
                            for (size_t t = 0; t < n_tokens; t++) {
                                float *mx = mixed + t * QWEN4_N_EMBD + i0;
                                for (size_t k = 0; k < 8u; k++) {
                                    float v = acc[t][k] * inv_hc;
                                    mx[k] = v;
                                    if (!isfinite(v)) nonfinite = 1;
                                }
                            }
                        }
                    }
                }
                return nonfinite ? -1 : 0;
            }

            /* Prefill (T > 4): L3-resident 64-token strip-mined column-parallel kernel!
             * Keeps `xn_st` + `xn_pk` (~3.1 MiB) 100% inside the 12 MiB shared L3 alongside Iris Xe,
             * and fuses RMSNorm + SmoothQuant + AVX2 Q8_0 quantisation! */
            #define HC_STRIP_T 64u
            static int     g_hc_ws_busy = 0;
            static uint8_t *g_hc_ws_buf = NULL;
            const size_t n_m8_cap = HC_STRIP_T / 8u;
            const size_t ws_bytes =
                HC_STRIP_T * QWEN4_HC_DIM * sizeof(float) +
                HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float) +
                n_m8_cap * nb_dn * sizeof(qwen4_q8_pack8_blk) +
                n_m8_cap * nb_up * sizeof(qwen4_q8_pack8_blk) +
                HC_STRIP_T * rb_dn +
                HC_STRIP_T * nb_dn * sizeof(float) +
                HC_STRIP_T * nb_dn * sizeof(int32_t) +
                HC_STRIP_T * rb_up +
                HC_STRIP_T * nb_up * sizeof(float) +
                HC_STRIP_T * nb_up * sizeof(int32_t) + 256u;

            uint8_t *ws_raw = NULL;
            int claimed_hc = 0;
            if (__atomic_exchange_n(&g_hc_ws_busy, 1, __ATOMIC_ACQ_REL) == 0) {
                if (!g_hc_ws_buf) g_hc_ws_buf = malloc(ws_bytes);
                if (g_hc_ws_buf) {
                    ws_raw = g_hc_ws_buf;
                    claimed_hc = 1;
                } else {
                    __atomic_store_n(&g_hc_ws_busy, 0, __ATOMIC_RELEASE);
                }
            }
            if (!ws_raw) {
                ws_raw = malloc(ws_bytes);
                if (!ws_raw) return -1;
            }

            uint8_t *p = ws_raw;
            qwen4_q8_pack8_blk *xn_pk = (qwen4_q8_pack8_blk *) p; p += n_m8_cap * nb_dn * sizeof(qwen4_q8_pack8_blk);
            qwen4_q8_pack8_blk *lo_pk = (qwen4_q8_pack8_blk *) p; p += n_m8_cap * nb_up * sizeof(qwen4_q8_pack8_blk);
            float   *xn_st = (float *) p; p += HC_STRIP_T * QWEN4_HC_DIM * sizeof(float);
            float   *di_st = (float *) p; p += HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float);
            float   *xn_ad = (float *) p; p += HC_STRIP_T * nb_dn * sizeof(float);
            int32_t *xn_as = (int32_t *) p; p += HC_STRIP_T * nb_dn * sizeof(int32_t);
            float   *lo_ad = (float *) p; p += HC_STRIP_T * nb_up * sizeof(float);
            int32_t *lo_as = (int32_t *) p; p += HC_STRIP_T * nb_up * sizeof(int32_t);
            uint8_t *xn_q8 = p; p += HC_STRIP_T * rb_dn;
            uint8_t *lo_q8 = p;

            const size_t ch_quads = QWEN4_N_EMBD / 4u;
            const size_t ch_octs  = QWEN4_N_EMBD / 8u;
            const size_t di_octs  = di_cols / 8u;
            const int use_pk8 = (xk->q8_pack8 && xk->q8_pack8x8 && xk->q8_pack8x4);
            int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t dq_beg = 0, dq_end = di_quads;
                qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                size_t do_beg = 0, do_end = di_octs;
                qwen4_omp_range(di_octs, tid, nth, &do_beg, &do_end);
                size_t cq_beg = 0, cq_end = ch_quads;
                qwen4_omp_range(ch_quads, tid, nth, &cq_beg, &cq_end);
                size_t co_beg = 0, co_end = ch_octs;
                qwen4_omp_range(ch_octs, tid, nth, &co_beg, &co_end);

                for (size_t t0 = 0; t0 < n_tokens; t0 += HC_STRIP_T) {
                    const size_t bt = (t0 + HC_STRIP_T <= n_tokens) ? HC_STRIP_T : (n_tokens - t0);
                    const size_t n_m8 = use_pk8 ? (bt / 8u) : 0u;
                    const size_t m8   = n_m8 * 8u;
                    const size_t n_ts = bt * QWEN4_HC_STREAMS;

                    /* 1. Parallel fused RMSNorm + SmoothQuant + AVX2 Q8_0 quant across all 12 cores */
                    for (size_t ts = (size_t) tid; ts < n_ts; ts += (size_t) nth) {
                        size_t r = ts / QWEN4_HC_STREAMS;
                        size_t s = ts % QWEN4_HC_STREAMS;
                        const float *st = streams + (t0 + r) * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                        const float *gm = ctx->norm + s * QWEN4_N_EMBD;
                        const float *onm = ctx->owned_norm ? (ctx->owned_norm + s * QWEN4_N_EMBD) : NULL;
                        float sum_sq = sum_sq_2048_x86(st);
                        float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / (float) QWEN4_N_EMBD) + ctx->rms_eps);
                        float *dst = xn_st + r * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                        uint8_t *qdst = xn_q8 + r * rb_dn + s * (64u * 34u);
                        hc_rms_smooth_q8_2048_x86(st, gm, onm, inv_rms, dst, qdst);
                        if (r >= m8) {
                            xk->q8_prep(qdst, 64u * 34u, 1u, 64u,
                                        xn_ad + r * nb_dn + s * 64u,
                                        xn_as + r * nb_dn + s * 64u);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    if (n_m8 > 0) {
                        for (size_t mb = (size_t) tid; mb < n_m8; mb += (size_t) nth) {
                            xk->q8_pack8(xn_q8 + mb * 8u * rb_dn, rb_dn, 8u, nb_dn, xn_pk + mb * nb_dn);
                        }
#ifdef _OPENMP
#pragma omp barrier
#endif
                        for (size_t o = do_beg; o < do_end; o++) {
                            const size_t nn = 8u * o;
                            xk->q8_pack8x8(xn_pk, n_m8, w_dn + nn * rb_dn, nb_dn, &di_st[nn], di_cols);
                        }
                        if ((di_quads & 1u) != 0 && tid == 0) {
                            const size_t nn = di_octs * 8u;
                            xk->q8_pack8x4(xn_pk, n_m8, w_dn + nn * rb_dn, nb_dn, &di_st[nn], di_cols);
                        }
                    }
                    if (m8 < bt) {
                        for (size_t q = dq_beg; q < dq_end; q++) {
                            const size_t nn = 4u * q;
                            const uint8_t *w0 = w_dn + (nn + 0u) * rb_dn;
                            const uint8_t *w1 = w_dn + (nn + 1u) * rb_dn;
                            const uint8_t *w2 = w_dn + (nn + 2u) * rb_dn;
                            const uint8_t *w3 = w_dn + (nn + 3u) * rb_dn;
                            for (size_t m = m8; m < bt; m += 4u) {
                                size_t mr = (m + 4u <= bt) ? 4u : (bt - m);
                                xk->q8_mx4(xn_q8 + m * rb_dn, rb_dn,
                                           xn_ad + m * nb_dn, xn_as + m * nb_dn,
                                           w0, w1, w2, w3, nb_dn, mr,
                                           &di_st[(m + 0u) * di_cols + nn],
                                           mr > 1u ? &di_st[(m + 1u) * di_cols + nn] : NULL,
                                           mr > 2u ? &di_st[(m + 2u) * di_cols + nn] : NULL,
                                           mr > 3u ? &di_st[(m + 3u) * di_cols + nn] : NULL);
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    /* 3. Parallel SiLU * up_col_scale + inject + Q8_0 prep across `bt` tokens */
                    for (size_t r = (size_t) tid; r < bt; r += (size_t) nth) {
                        const float *row = di_st + r * di_cols;
                        float lo_row[QWEN4_HC_LOW_RANK];
                        float scaled[QWEN4_HC_LOW_RANK];
                        for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) scaled[i] = row[i] * inv_hc;
                        xk->silu_vec(lo_row, scaled, QWEN4_HC_LOW_RANK);
                        if (ctx->up_col_scale) {
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++)
                                lo_row[i] *= ctx->up_col_scale[i];
                        }
                        if (ctx->has_inject && inject) {
                            float *inj_row = inject + (t0 + r) * QWEN4_HC_STREAMS;
                            for (int s = 0; s < QWEN4_HC_STREAMS; s++)
                                inj_row[s] = row[QWEN4_HC_LOW_RANK + s] * inv_hc;
                        }
                        uint8_t *lq = lo_q8 + r * rb_up;
                        q8_0_quant_row(lo_row, lq, QWEN4_HC_LOW_RANK);
                        if (r >= m8) {
                            xk->q8_prep(lq, rb_up, 1u, nb_up, lo_ad + r * nb_up, lo_as + r * nb_up);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    if (n_m8 > 0) {
                        for (size_t mb = (size_t) tid; mb < n_m8; mb += (size_t) nth) {
                            xk->q8_pack8(lo_q8 + mb * 8u * rb_up, rb_up, 8u, nb_up, lo_pk + mb * nb_up);
                        }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    }
                    /* 4. Stream-outer 8-col VNNI up [8192 x 256] + sigmoid_vec + 4-stream reduction! */
                    if (n_m8 > 0 && m8 == bt) {
                        for (size_t co = co_beg; co < co_end; co++) {
                            const size_t i0 = 8u * co;
                            float acc8[HC_STRIP_T][8];
                            memset(acc8, 0, bt * 8u * sizeof(float));
                            for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                                const size_t rn = s * QWEN4_N_EMBD + i0;
                                float g8[HC_STRIP_T][8];
                                float sig8[HC_STRIP_T * 8u];
                                xk->q8_pack8x8(lo_pk, n_m8, w_up + rn * rb_up, nb_up, &g8[0][0], 8u);
                                xk->sigmoid_vec(sig8, &g8[0][0], bt * 8u);
                                hc_up_accum8_x86(acc8, xn_st, sig8, bt, s, i0);
                            }
                            if (hc_up_store8_x86(mixed, acc8, bt, t0, i0, inv_hc) != 0) nonfinite = 1;
                        }
                    } else {
                        for (size_t cq = cq_beg; cq < cq_end; cq++) {
                            const size_t i0 = 4u * cq;
                            float acc[HC_STRIP_T][4];
                            memset(acc, 0, bt * 4u * sizeof(float));
                            for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                                const size_t rn = s * QWEN4_N_EMBD + i0;
                                float g_all[HC_STRIP_T][4];
                                float sig_all[HC_STRIP_T * 4u];
                                if (n_m8 > 0) {
                                    xk->q8_pack8x4(lo_pk, n_m8, w_up + rn * rb_up, nb_up, &g_all[0][0], 4u);
                                }
                                for (size_t m = m8; m < bt; m += 4u) {
                                    const size_t mr = (m + 4u <= bt) ? 4u : (bt - m);
                                    xk->q8_mx4(lo_q8 + m * rb_up, rb_up,
                                               lo_ad + m * nb_up, lo_as + m * nb_up,
                                               w_up + (rn + 0u) * rb_up, w_up + (rn + 1u) * rb_up,
                                               w_up + (rn + 2u) * rb_up, w_up + (rn + 3u) * rb_up,
                                               nb_up, mr,
                                               g_all[m + 0u],
                                               mr > 1u ? g_all[m + 1u] : NULL,
                                               mr > 2u ? g_all[m + 2u] : NULL,
                                               mr > 3u ? g_all[m + 3u] : NULL);
                                }
                                xk->sigmoid_vec(sig_all, &g_all[0][0], bt * 4u);
                                for (size_t r = 0; r < bt; r++) {
                                    const float *xs = xn_st + r * QWEN4_HC_DIM + s * QWEN4_N_EMBD + i0;
                                    const float *sg = sig_all + r * 4u;
                                    acc[r][0] += xs[0] * sg[0];
                                    acc[r][1] += xs[1] * sg[1];
                                    acc[r][2] += xs[2] * sg[2];
                                    acc[r][3] += xs[3] * sg[3];
                                }
                            }
                            for (size_t r = 0; r < bt; r++) {
                                float *mx = mixed + (t0 + r) * QWEN4_N_EMBD + i0;
                                for (size_t k = 0; k < 4u; k++) {
                                    float v = acc[r][k] * inv_hc;
                                    mx[k] = v;
                                    if (!isfinite(v)) nonfinite = 1;
                                }
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                }
            }
            if (claimed_hc) __atomic_store_n(&g_hc_ws_busy, 0, __ATOMIC_RELEASE);
            else free(ws_raw);
            #undef HC_STRIP_T
            return nonfinite ? -1 : 0;
        }
    }
    return 1;
}
