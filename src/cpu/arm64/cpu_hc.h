/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_hc(hc_ctx *ctx, const float *streams, size_t n_tokens, float *mixed, float *inject,
                             size_t di_cols) {
#if defined(__ARM_FEATURE_SVE)
    if (ctx->down_type == GGML_T_Q8_0 && ctx->up_type == GGML_T_Q8_0 && svcntb() == 16
#ifdef _OPENMP
        && !omp_in_parallel()
#endif
    ) {
        const size_t nb_dn = QWEN4_HC_DIM / 32u;      /* 256 */
        const size_t rb_dn = nb_dn * 34u;             /* 8704 */
        const size_t nb_up = QWEN4_HC_LOW_RANK / 32u; /* 8 */
        const size_t rb_up = nb_up * 34u;             /* 272 */
        const size_t di_quads = di_cols / 4u;         /* 64 or 65 */
        const size_t di_pairs = di_cols / 2u;         /* 128 or 130 */
        const float inv_hc = 1.0f / (float)QWEN4_HC_STREAMS;
        const uint8_t *w_dn = (const uint8_t *)ctx->down_inject;
        const uint8_t *w_up = (const uint8_t *)ctx->up;
        const int fast_hc = qwen4_compact_hc_enabled();

        if (n_tokens <= 4u) {
            /* Decode / speculative verify (T = 1..4) on Cortex-A720 SVE2+I8MM:
             * Single OpenMP team, 0 heap bytes, 4-col I8MM/SVE2 + NEON silu/sigmoid! */
            float xn_stk[4u * QWEN4_HC_DIM];
            float di_stk[4u * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS)];
            uint8_t xn_q8[4u * 256u * 34u];
#ifdef __ARM_FEATURE_MATMUL_INT8
            cix_q8_pack2_blk xn_pk[2u * 256u];
#endif
            int nonfinite = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                const size_t n_ts = n_tokens * QWEN4_HC_STREAMS;
                for (size_t ts = (size_t)tid; ts < n_ts; ts += (size_t)nth) {
                    size_t t = ts / QWEN4_HC_STREAMS;
                    size_t s = ts % QWEN4_HC_STREAMS;
                    const float *st = streams + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                    const float *gm = ctx->norm + s * QWEN4_N_EMBD;
                    float sum_sq = fast_hc ? cix_dot2048_neon(st, st) : 0.0f;
                    if (!fast_hc) {
                        for (int i = 0; i < QWEN4_N_EMBD; i++) sum_sq += st[i] * st[i];
                    }
                    float inv_rms = 1.0f / sqrtf(sum_sq / (float)QWEN4_N_EMBD + ctx->rms_eps);
                    float *dst = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                    for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
                        vst1q_f32(dst + i, vmulq_f32(vmulq_n_f32(vld1q_f32(st + i), inv_rms), vld1q_f32(gm + i)));
                    }
                    uint8_t *qdst = xn_q8 + t * rb_dn + s * (64u * 34u);
                    if (ctx->owned_norm) {
                        const float *onm = ctx->owned_norm + s * QWEN4_N_EMBD;
                        float qsrc[QWEN4_N_EMBD];
                        for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
                            vst1q_f32(qsrc + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(onm + i)));
                        }
                        q8_0_quant_row(qsrc, qdst, QWEN4_N_EMBD);
                    } else {
                        q8_0_quant_row(dst, qdst, QWEN4_N_EMBD);
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
#ifdef __ARM_FEATURE_MATMUL_INT8
                if (fast_hc && n_tokens >= 2u) {
                    if (tid == 0) cix_q8_pack2(xn_q8, rb_dn, n_tokens, nb_dn, xn_pk);
#ifdef _OPENMP
#pragma omp barrier
#endif
                    size_t dq_beg = 0, dq_end = di_quads;
                    qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                    for (size_t q = dq_beg; q < dq_end; q++) {
                        const size_t nn = 4u * q;
                        cix_q8_pack_mx4_i8mm(xn_pk, nb_dn, n_tokens, w_dn + (nn + 0u) * rb_dn,
                                             w_dn + (nn + 1u) * rb_dn, w_dn + (nn + 2u) * rb_dn,
                                             w_dn + (nn + 3u) * rb_dn, nb_dn, &di_stk[nn], di_cols);
                    }
                } else
#endif
                    if (fast_hc && n_tokens == 1u) {
                    size_t dq_beg = 0, dq_end = di_quads;
                    qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                    for (size_t q = dq_beg; q < dq_end; q++) {
                        const size_t nn = 4u * q;
                        q8_0_q8_0_dot_quad_sve128(xn_q8, w_dn + (nn + 0u) * rb_dn, w_dn + (nn + 1u) * rb_dn,
                                                  w_dn + (nn + 2u) * rb_dn, w_dn + (nn + 3u) * rb_dn, nb_dn,
                                                  &di_stk[nn]);
                    }
                } else {
                    size_t dp_beg = 0, dp_end = di_pairs;
                    qwen4_omp_range(di_pairs, tid, nth, &dp_beg, &dp_end);
                    for (size_t p = dp_beg; p < dp_end; p++) {
                        const size_t nn = 2u * p;
                        const uint8_t *b0 = w_dn + (nn + 0u) * rb_dn;
                        const uint8_t *b1 = w_dn + (nn + 1u) * rb_dn;
                        if (n_tokens == 4u) {
                            q8_0_q8_0_dot_4x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn, &di_stk[0u * di_cols + nn],
                                                     &di_stk[1u * di_cols + nn], &di_stk[2u * di_cols + nn],
                                                     &di_stk[3u * di_cols + nn], 1u);
                        } else if (n_tokens == 3u) {
                            q8_0_q8_0_dot_3x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn, &di_stk[0u * di_cols + nn],
                                                     &di_stk[1u * di_cols + nn], &di_stk[2u * di_cols + nn], 1u);
                        } else if (n_tokens == 2u) {
                            q8_0_q8_0_dot_2x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn, &di_stk[0u * di_cols + nn],
                                                     &di_stk[1u * di_cols + nn], 1u);
                        } else {
                            q8_0_q8_0_dot_pair_sve128(xn_q8, b0, b1, nb_dn, &di_stk[nn + 0u], &di_stk[nn + 1u]);
                        }
                    }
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

                const size_t ch_quads = QWEN4_N_EMBD / 4u; /* 512 */
                size_t cq_beg = 0, cq_end = ch_quads;
                qwen4_omp_range(ch_quads, tid, nth, &cq_beg, &cq_end);
                if (cq_beg < cq_end) {
                    uint8_t lo_q8[4u * 8u * 34u];
#ifdef __ARM_FEATURE_MATMUL_INT8
                    cix_q8_pack2_blk lo_pk[2u * 8u];
#endif
                    for (size_t t = 0; t < n_tokens; t++) {
                        const float *row = di_stk + t * di_cols;
                        float lo_row[QWEN4_HC_LOW_RANK];
                        if (fast_hc) {
                            float scaled[QWEN4_HC_LOW_RANK];
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i += 4)
                                vst1q_f32(scaled + i, vmulq_n_f32(vld1q_f32(row + i), inv_hc));
                            cix_silu_vec_neon(lo_row, scaled, QWEN4_HC_LOW_RANK);
                            if (ctx->up_col_scale) {
                                for (int i = 0; i < QWEN4_HC_LOW_RANK; i += 4)
                                    vst1q_f32(lo_row + i,
                                              vmulq_f32(vld1q_f32(lo_row + i), vld1q_f32(ctx->up_col_scale + i)));
                            }
                        } else if (ctx->up_col_scale) {
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++)
                                lo_row[i] = silu_f32(row[i] * inv_hc) * ctx->up_col_scale[i];
                        } else {
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) lo_row[i] = silu_f32(row[i] * inv_hc);
                        }
                        q8_0_quant_row(lo_row, lo_q8 + t * rb_up, QWEN4_HC_LOW_RANK);
                    }
#ifdef __ARM_FEATURE_MATMUL_INT8
                    if (fast_hc && n_tokens >= 2u) {
                        cix_q8_pack2(lo_q8, rb_up, n_tokens, nb_up, lo_pk);
                    }
#endif
                    for (size_t cq = cq_beg; cq < cq_end; cq++) {
                        const size_t i0 = 4u * cq;
                        float32x4_t acc_v[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                                vdupq_n_f32(0.0f)};
                        float g4[4][4];
                        for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                            const size_t rn = s * QWEN4_N_EMBD + i0;
                            const uint8_t *u0 = w_up + (rn + 0u) * rb_up, *u1 = w_up + (rn + 1u) * rb_up;
                            const uint8_t *u2 = w_up + (rn + 2u) * rb_up, *u3 = w_up + (rn + 3u) * rb_up;
#ifdef __ARM_FEATURE_MATMUL_INT8
                            if (fast_hc && n_tokens >= 2u) {
                                cix_q8_pack_mx4_i8mm(lo_pk, nb_up, n_tokens, u0, u1, u2, u3, nb_up, &g4[0][0], 4u);
                            } else
#endif
                                if (fast_hc && n_tokens == 1u) {
                                q8_0_q8_0_dot_quad_sve128(lo_q8, u0, u1, u2, u3, nb_up, &g4[0][0]);
                            } else if (n_tokens == 1u) {
                                q8_0_q8_0_dot_pair_sve128(lo_q8, u0, u1, nb_up, &g4[0][0], &g4[0][1]);
                                q8_0_q8_0_dot_pair_sve128(lo_q8, u2, u3, nb_up, &g4[0][2], &g4[0][3]);
                            } else if (n_tokens == 4u) {
                                q8_0_q8_0_dot_4x2_sve128(lo_q8, rb_up, u0, u1, nb_up, &g4[0][0], &g4[1][0],
                                                         &g4[2][0], &g4[3][0], 1u);
                                q8_0_q8_0_dot_4x2_sve128(lo_q8, rb_up, u2, u3, nb_up, &g4[0][2], &g4[1][2],
                                                         &g4[2][2], &g4[3][2], 1u);
                            } else if (n_tokens == 3u) {
                                q8_0_q8_0_dot_3x2_sve128(lo_q8, rb_up, u0, u1, nb_up, &g4[0][0], &g4[1][0],
                                                         &g4[2][0], 1u);
                                q8_0_q8_0_dot_3x2_sve128(lo_q8, rb_up, u2, u3, nb_up, &g4[0][2], &g4[1][2],
                                                         &g4[2][2], 1u);
                            } else {
                                q8_0_q8_0_dot_2x2_sve128(lo_q8, rb_up, u0, u1, nb_up, &g4[0][0], &g4[1][0], 1u);
                                q8_0_q8_0_dot_2x2_sve128(lo_q8, rb_up, u2, u3, nb_up, &g4[0][2], &g4[1][2], 1u);
                            }
                            if (fast_hc) {
                                float sig4[16] = {0};
                                cix_sigmoid_vec_neon(sig4, &g4[0][0], n_tokens * 4u);
                                for (size_t t = 0; t < n_tokens; t++) {
                                    const float *xs = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD + i0;
                                    acc_v[t] = vfmaq_f32(acc_v[t], vld1q_f32(xs), vld1q_f32(sig4 + t * 4u));
                                }
                            } else {
                                for (size_t t = 0; t < n_tokens; t++) {
                                    const float *xs = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD + i0;
                                    float sv[4];
                                    for (int k = 0; k < 4; k++) sv[k] = sigmoid_f32(g4[t][k]);
                                    acc_v[t] = vfmaq_f32(acc_v[t], vld1q_f32(xs), vld1q_f32(sv));
                                }
                            }
                        }
                        for (size_t t = 0; t < n_tokens; t++) {
                            float32x4_t mv = vmulq_n_f32(acc_v[t], inv_hc);
                            float o4[4];
                            vst1q_f32(o4, mv);
                            vst1q_f32(mixed + t * QWEN4_N_EMBD + i0, mv);
                            for (int k = 0; k < 4; k++)
                                if (!isfinite(o4[k])) nonfinite = 1;
                        }
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }

#ifdef __ARM_FEATURE_MATMUL_INT8
        if (fast_hc) {
/* Prefill / N-Gram verify (T > 4): cache-resident 64-token strip-mined I8MM `hc_mix`!
 * Eliminates the 40.7 MB `gate[T, 8192]` DRAM buffer (-9.9 GB DRAM traffic per 1.2K pass)! */
#define CIX_HC_STRIP_T 64u
            static int g_cix_hc_busy = 0;
            static uint8_t *g_cix_hc_buf = NULL;
            const size_t n_m2_cap = CIX_HC_STRIP_T / 2u;
            const size_t ws_bytes = n_m2_cap * nb_dn * sizeof(cix_q8_pack2_blk) +
                                    n_m2_cap * nb_up * sizeof(cix_q8_pack2_blk) +
                                    CIX_HC_STRIP_T * QWEN4_HC_DIM * sizeof(float) +
                                    CIX_HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float) +
                                    CIX_HC_STRIP_T * rb_dn + CIX_HC_STRIP_T * rb_up + 256u;

            uint8_t *ws_raw = NULL;
            int claimed_cix = 0;
            if (__atomic_exchange_n(&g_cix_hc_busy, 1, __ATOMIC_ACQ_REL) == 0) {
                if (!g_cix_hc_buf) g_cix_hc_buf = malloc(ws_bytes);
                if (g_cix_hc_buf) {
                    ws_raw = g_cix_hc_buf;
                    claimed_cix = 1;
                } else
                    __atomic_store_n(&g_cix_hc_busy, 0, __ATOMIC_RELEASE);
            }
            if (!ws_raw) {
                ws_raw = malloc(ws_bytes);
                if (!ws_raw) return -1;
            }

            uint8_t *p = ws_raw;
            cix_q8_pack2_blk *xn_pk = (cix_q8_pack2_blk *)p;
            p += n_m2_cap * nb_dn * sizeof(cix_q8_pack2_blk);
            cix_q8_pack2_blk *lo_pk = (cix_q8_pack2_blk *)p;
            p += n_m2_cap * nb_up * sizeof(cix_q8_pack2_blk);
            float *xn_st = (float *)p;
            p += CIX_HC_STRIP_T * QWEN4_HC_DIM * sizeof(float);
            float *di_st = (float *)p;
            p += CIX_HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float);
            uint8_t *xn_q8 = p;
            p += CIX_HC_STRIP_T * rb_dn;
            uint8_t *lo_q8 = p;

            const size_t ch_quads = QWEN4_N_EMBD / 4u;
            int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(| : nonfinite)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t dq_beg = 0, dq_end = di_quads;
                qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                size_t cq_beg = 0, cq_end = ch_quads;
                qwen4_omp_range(ch_quads, tid, nth, &cq_beg, &cq_end);

                for (size_t t0 = 0; t0 < n_tokens; t0 += CIX_HC_STRIP_T) {
                    const size_t bt = (t0 + CIX_HC_STRIP_T <= n_tokens) ? CIX_HC_STRIP_T : (n_tokens - t0);
                    const size_t n_mp = (bt + 1u) / 2u;

                    /* 1. Fused RMSNorm + SmoothQuant + Q8_0 quantize + I8MM `cix_q8_pack2` in L1d */
                    for (size_t mp = (size_t)tid; mp < n_mp; mp += (size_t)nth) {
                        const size_t rm = 2u * mp;
                        const size_t vm = (rm + 2u <= bt) ? 2u : 1u;
                        for (size_t dr = 0; dr < vm; dr++) {
                            const size_t r = rm + dr;
                            for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                                const float *st = streams + (t0 + r) * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                                const float *gm = ctx->norm + s * QWEN4_N_EMBD;
                                float inv_rms =
                                    1.0f /
                                    sqrtf(cix_dot2048_neon(st, st) * (1.0f / (float)QWEN4_N_EMBD) + ctx->rms_eps);
                                float *dst = xn_st + r * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                                for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
                                    vst1q_f32(dst + i, vmulq_f32(vmulq_n_f32(vld1q_f32(st + i), inv_rms),
                                                                 vld1q_f32(gm + i)));
                                }
                                uint8_t *qdst = xn_q8 + r * rb_dn + s * (64u * 34u);
                                if (ctx->owned_norm) {
                                    const float *onm = ctx->owned_norm + s * QWEN4_N_EMBD;
                                    float qsrc[QWEN4_N_EMBD];
                                    for (int i = 0; i < QWEN4_N_EMBD; i += 4)
                                        vst1q_f32(qsrc + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(onm + i)));
                                    q8_0_quant_row(qsrc, qdst, QWEN4_N_EMBD);
                                } else {
                                    q8_0_quant_row(dst, qdst, QWEN4_N_EMBD);
                                }
                            }
                        }
                        cix_q8_pack2(xn_q8 + rm * rb_dn, rb_dn, vm, nb_dn, xn_pk + mp * nb_dn);
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    /* 2. 8x4 I8MM `vmmlaq_s32` down_inject [bt, 8192 -> 260] */
                    for (size_t q = dq_beg; q < dq_end; q++) {
                        const size_t nn = 4u * q;
                        const uint8_t *b0 = w_dn + (nn + 0u) * rb_dn, *b1 = w_dn + (nn + 1u) * rb_dn;
                        const uint8_t *b2 = w_dn + (nn + 2u) * rb_dn, *b3 = w_dn + (nn + 3u) * rb_dn;
                        size_t m = 0;
                        for (; m + 7u < bt; m += 8u) {
                            cix_q8_pack_mx4_i8mm(xn_pk + (m / 2u) * nb_dn, nb_dn, 8u, b0, b1, b2, b3, nb_dn,
                                                 &di_st[m * di_cols + nn], di_cols);
                        }
                        if (m < bt) {
                            cix_q8_pack_mx4_i8mm(xn_pk + (m / 2u) * nb_dn, nb_dn, bt - m, b0, b1, b2, b3, nb_dn,
                                                 &di_st[m * di_cols + nn], di_cols);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    /* 3. Fused SiLU * up_col_scale + inject + Q8_0 quantize + I8MM `cix_q8_pack2` in L1d */
                    for (size_t mp = (size_t)tid; mp < n_mp; mp += (size_t)nth) {
                        const size_t rm = 2u * mp;
                        const size_t vm = (rm + 2u <= bt) ? 2u : 1u;
                        for (size_t dr = 0; dr < vm; dr++) {
                            const size_t r = rm + dr;
                            const float *row = di_st + r * di_cols;
                            float lo_row[QWEN4_HC_LOW_RANK], scaled[QWEN4_HC_LOW_RANK];
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i += 4)
                                vst1q_f32(scaled + i, vmulq_n_f32(vld1q_f32(row + i), inv_hc));
                            cix_silu_vec_neon(lo_row, scaled, QWEN4_HC_LOW_RANK);
                            if (ctx->up_col_scale) {
                                for (int i = 0; i < QWEN4_HC_LOW_RANK; i += 4)
                                    vst1q_f32(lo_row + i,
                                              vmulq_f32(vld1q_f32(lo_row + i), vld1q_f32(ctx->up_col_scale + i)));
                            }
                            if (ctx->has_inject && inject) {
                                float *inj_row = inject + (t0 + r) * QWEN4_HC_STREAMS;
                                for (int s = 0; s < QWEN4_HC_STREAMS; s++)
                                    inj_row[s] = row[QWEN4_HC_LOW_RANK + s] * inv_hc;
                            }
                            q8_0_quant_row(lo_row, lo_q8 + r * rb_up, QWEN4_HC_LOW_RANK);
                        }
                        cix_q8_pack2(lo_q8 + rm * rb_up, rb_up, vm, nb_up, lo_pk + mp * nb_up);
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    /* 4. Fused 8x4 I8MM up [bt, 256 -> 8192] + sigmoid_vec + 4-stream reduction in L1d! */
                    for (size_t cq = cq_beg; cq < cq_end; cq++) {
                        const size_t i0 = 4u * cq;
                        float32x4_t acc_v[CIX_HC_STRIP_T];
                        for (size_t r = 0; r < bt; r++) acc_v[r] = vdupq_n_f32(0.0f);
                        float g_buf[CIX_HC_STRIP_T * 4u];
                        float s_buf[CIX_HC_STRIP_T * 4u];

                        for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                            const size_t rn = s * QWEN4_N_EMBD + i0;
                            const uint8_t *u0 = w_up + (rn + 0u) * rb_up, *u1 = w_up + (rn + 1u) * rb_up;
                            const uint8_t *u2 = w_up + (rn + 2u) * rb_up, *u3 = w_up + (rn + 3u) * rb_up;
                            size_t m = 0;
                            for (; m + 7u < bt; m += 8u) {
                                cix_q8_pack_mx4_i8mm(lo_pk + (m / 2u) * nb_up, nb_up, 8u, u0, u1, u2, u3, nb_up,
                                                     g_buf + m * 4u, 4u);
                            }
                            if (m < bt) {
                                cix_q8_pack_mx4_i8mm(lo_pk + (m / 2u) * nb_up, nb_up, bt - m, u0, u1, u2, u3,
                                                     nb_up, g_buf + m * 4u, 4u);
                            }
                            cix_sigmoid_vec_neon(s_buf, g_buf, bt * 4u);
                            for (size_t r = 0; r < bt; r++) {
                                const float *xs = xn_st + r * QWEN4_HC_DIM + s * QWEN4_N_EMBD + i0;
                                acc_v[r] = vfmaq_f32(acc_v[r], vld1q_f32(xs), vld1q_f32(s_buf + r * 4u));
                            }
                        }
                        for (size_t r = 0; r < bt; r++) {
                            float32x4_t mv = vmulq_n_f32(acc_v[r], inv_hc);
                            float o4[4];
                            vst1q_f32(o4, mv);
                            vst1q_f32(mixed + (t0 + r) * QWEN4_N_EMBD + i0, mv);
                            for (int k = 0; k < 4; k++)
                                if (!isfinite(o4[k])) nonfinite = 1;
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                }
            }
            if (claimed_cix)
                __atomic_store_n(&g_cix_hc_busy, 0, __ATOMIC_RELEASE);
            else
                free(ws_raw);
#undef CIX_HC_STRIP_T
            return nonfinite ? -1 : 0;
        }
#endif
    }
#endif
    return 1;
}
