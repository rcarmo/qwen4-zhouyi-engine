/* Inline body shared by the default fused-WY loop and its diagnostic crossover. */
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER && defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
                if (xover.mode) qwen4_test_wy_xover_pair(kh, tid);
#endif
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                if (trace_wy) {
                    wy_heads[kh].ready = wy_ready;
                    wy_heads[kh].tid = tid;
                    wy_heads[kh].nth = nth;
                    wy_heads[kh].start = qwen4_trace_now_ms();
                }
                wy_v_sample *detail_pair = detail_mode && (kh == 0 || kh == hot_kh) ? wy_detail[kh != 0] : NULL;
#endif
                float Q_blk[64][128], K_blk[64][128], V_blk[64][128];
                float KK_mat[64][64], KQ_mat[64][64];
                float Delta[64][128], P_mat[64][128], U_mat[64][128], L_mat[64][64], D_mat[64][64];
                double gamma[64];
                float egamma[64], inv_egamma[64], beta_c[64];

                for (int c0 = 0; c0 < seq_len; c0 += 64) {
                    const int B = (c0 + 64 <= seq_len) ? 64 : (seq_len - c0);
                    const int c_end = c0 + B;

                    int has_interior_snap = 0;
                    for (int s = 0; s < n_snaps; s++) {
                        int sidx = snap_indices[s];
                        if (snap_bases[s] && sidx >= c0 && sidx < c_end - 1) {
                            has_interior_snap = 1;
                            break;
                        }
                    }

                    /* 1. Compute shared `Q_blk` (`group = kh`) & `K_blk` (`group = 16 + kh`) ONCE in L1/L2! */
                    for (int b = 0; b < B; b++) {
                        const int t = c0 + b;
                        const float *s0 = (t - 3 < 0) ? (prev_hist + (size_t)(t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                      : (qkvz + (size_t)(t - 3) * 12288u);
                        const float *s1 = (t - 2 < 0) ? (prev_hist + (size_t)(t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                      : (qkvz + (size_t)(t - 2) * 12288u);
                        const float *s2 = (t - 1 < 0) ? (prev_hist + (size_t)(t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                      : (qkvz + (size_t)(t - 1) * 12288u);
                        const float *s3 = qkvz + (size_t) t * 12288u;

                        for (int qk = 0; qk < 2; qk++) {
                            const int ch0 = (qk == 0 ? kh : (QWEN4_SSM_K_HEADS + kh)) * QWEN4_SSM_STATE_DIM;
                            float *dst = qk == 0 ? Q_blk[b] : K_blk[b];
                            cpu_ssm_conv1d_128(dst, s0, s1, s2, s3, ctx->owned_conv_t, ctx->conv1d_weight, ch0, fast_recurrence);
                            cpu_silu_vec(dst, dst, 128, fast_recurrence);
                            cpu_ssm_l2norm_128(dst, ctx->rms_eps, fast_recurrence);
                        }
                    }

                    /* 2. Precompute `KK_mat` & `KQ_mat` ONCE for both V-heads `kh` and `kh + 16`! */
                    if (B >= 16 && !has_interior_snap) {
                            for (int b = 0; b < B; b += 4) {
                                if (b + 3 < B) {
                                    int r = 0;
                                    for (; r + 3 < b; r += 4) {
                                        cpu_wy_gemm_4x4(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                         K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                         &KK_mat[b+0][r], &KK_mat[b+1][r], &KK_mat[b+2][r], &KK_mat[b+3][r], fast_recurrence);
                                        cpu_wy_gemm_4x4(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                         Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                         &KQ_mat[b+0][r], &KQ_mat[b+1][r], &KQ_mat[b+2][r], &KQ_mat[b+3][r], fast_recurrence);
                                    }
                                    for (int db = 0; db < 4; db++) {
                                        int bb = b + db;
                                        for (int rr = r; rr < bb; rr++)  KK_mat[bb][rr] = cpu_dot128_f32(K_blk[rr], K_blk[bb]);
                                        for (int rr = r; rr <= bb; rr++) KQ_mat[bb][rr] = cpu_dot128_f32(K_blk[rr], Q_blk[bb]);
                                    }
                                } else {
                                    for (int bb = b; bb < B; bb++) {
                                        for (int rr = 0; rr < bb; rr++)  KK_mat[bb][rr] = cpu_dot128_f32(K_blk[rr], K_blk[bb]);
                                        for (int rr = 0; rr <= bb; rr++) KQ_mat[bb][rr] = cpu_dot128_f32(K_blk[rr], Q_blk[bb]);
                                    }
                                }
                            }
                    }

                    /* 3. Update both paired V-heads `h = kh` and `h = kh + 16`! */
                    for (int vp = 0; vp < 2; vp++) {
                        const int h = kh + vp * QWEN4_SSM_K_HEADS;
                        const int v_ch0 = (2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM;
                        const float *h_init = init_base + (size_t) h * head_elems;
                        float *h_work       = work_base + (size_t) h * head_elems;
                        const float *s_prev = (c0 == 0) ? h_init : h_work;
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        wy_v_sample *detail = detail_pair ? &detail_pair[vp] : NULL;
                        const int detail_timing = detail && detail_mode == WY_DETAIL_TIMING;
                        wy_clock detail_stage = detail_timing ? wy_detail_now() : (wy_clock){0};
                        if (detail) detail->tid = tid;
#endif

                        for (int b = 0; b < B; b++) {
                            const int t = c0 + b;
                            const float *s0 = (t - 3 < 0) ? (prev_hist + (size_t)(t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                          : (qkvz + (size_t)(t - 3) * 12288u);
                            const float *s1 = (t - 2 < 0) ? (prev_hist + (size_t)(t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                          : (qkvz + (size_t)(t - 2) * 12288u);
                            const float *s2 = (t - 1 < 0) ? (prev_hist + (size_t)(t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                          : (qkvz + (size_t)(t - 1) * 12288u);
                            const float *s3 = qkvz + (size_t) t * 12288u;
                            float *dst = V_blk[b];
                            cpu_ssm_conv1d_128(dst, s0, s1, s2, s3, ctx->owned_conv_t, ctx->conv1d_weight, v_ch0, fast_recurrence);
                            cpu_silu_vec(dst, dst, 128, fast_recurrence);
                        }

                        if (B < 16 || has_interior_snap) {
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                            if (detail) detail->recur_tiles++;
                            if (detail_timing) wy_detail_mark(detail, WY_PREP, &detail_stage);
#endif
                            for (int j = 0; j < 128; j++) {
                                const size_t r_off = (size_t) j * 128u;
                                float *dst_row = h_work + r_off;
                                for (int b = 0; b < B; b++) {
                                    const int t = c0 + b;
                                    const float *src_row = (t == 0) ? (h_init + r_off) : dst_row;
                                    const float gate_ht = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                                    const float beta_ht = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                                    const float *q = Q_blk[b];
                                    const float *k = K_blk[b];
                                    const float vj = V_blk[b][j];
                                    float dot = cpu_gdn_scale_dot_cow_128(dst_row, src_row, k, gate_ht, fast_recurrence);
                                    float delta = (vj - dot) * beta_ht;
                                    float attn = cpu_gdn_mad_dot_128(dst_row, k, delta, q, fast_recurrence);
                                    core[(size_t) t * 4096u + h * 128 + j] = attn * inv_sqrt_dim;
                                    for (int s = 0; s < n_snaps; s++) {
                                        if (snap_bases[s] && snap_indices[s] == t) {
                                            double ts = prof ? ssm_prof_now_ms() : 0.0;
                                            memcpy(snap_bases[s] + (size_t) h * head_elems + r_off, dst_row, 128u * sizeof(float));
                                            if (prof) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                                                prof_state->snap_ms += ssm_prof_now_ms() - ts;
                                            }
                                        }
                                    }
                                }
                            }
                            for (int t = c0; t < c_end; t++) {
                                const float *z = qkvz + (size_t) t * 12288u + 8192u;
                                float *core_ht = core + (size_t) t * 4096u + h * 128;
                                rms_norm_inplace(core_ht, ctx->norm_weight, 128, ctx->rms_eps);
                        cpu_gate128(core_ht, z + h * 128);
                            }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                            if (detail_timing) wy_detail_mark(detail, WY_RECUR, &detail_stage);
#endif
                            continue;
                        }

#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        if (detail) detail->wy_tiles++;
#endif
                        double g_acc = 0.0;
                        for (int b = 0; b < B; b++) {
                            const int t = c0 + b;
                            float g_t = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            beta_c[b] = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            g_acc += (g_t > 0.0f) ? (double) logf(g_t) : -1000.0;
                            gamma[b]   = g_acc;
                            egamma[b]  = (g_acc < -88.0) ? 0.0f : expf((float) g_acc);
                            inv_egamma[b] = (g_acc > -80.0) ? (1.0f / egamma[b]) : 0.0f;
                        }

                        /* Single-pass `s_prev` stream: computes BOTH `P_mat = S_prev * K^T`
                         * and `U_mat = S_prev * Q^T` while `s0..s3` stay hot in L1! */
                        for (int j = 0; j < 128; j += 4) {
                            const float *s0 = s_prev + (size_t)(j + 0) * 128u;
                            const float *s1 = s_prev + (size_t)(j + 1) * 128u;
                            const float *s2 = s_prev + (size_t)(j + 2) * 128u;
                            const float *s3 = s_prev + (size_t)(j + 3) * 128u;
                            int b = 0;
                            for (; b + 3 < B; b += 4) {
                                cpu_wy_gemm_4x4(s0, s1, s2, s3, K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                 &P_mat[b+0][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j], fast_recurrence);
                                cpu_wy_gemm_4x4(s0, s1, s2, s3, Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                 &U_mat[b+0][j], &U_mat[b+1][j], &U_mat[b+2][j], &U_mat[b+3][j], fast_recurrence);
                            }
                            for (; b < B; b++) {
                                for (int dj = 0; dj < 4; dj++) {
                                    const float *sr = s_prev + (size_t)(j + dj) * 128u;
                                    float sk = 0.0f, sq = 0.0f;
                                    for (int i = 0; i < 128; i++) {
                                        sk += sr[i] * K_blk[b][i];
                                        sq += sr[i] * Q_blk[b][i];
                                    }
                                    P_mat[b][j + dj] = sk;
                                    U_mat[b][j + dj] = sq;
                                }
                            }
                        }

#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        if (detail_timing) wy_detail_mark(detail, WY_PREP, &detail_stage);
#endif
                        for (int b = 0; b < B; b++) {
                            const float bt = beta_c[b];
                            const float eg = egamma[b];
                            D_mat[b][b] = 1.0f;
                            cpu_wy_decay_l_row(D_mat[b], L_mat[b], gamma, inv_egamma, KK_mat[b], b, bt, eg, fast_recurrence);
                            cpu_wy_delta_row(Delta, V_blk[b], P_mat[b], L_mat[b], b, bt, eg, fast_recurrence);
                        }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        if (detail_timing) wy_detail_mark(detail, WY_DECAY_DELTA, &detail_stage);
                        if (detail && detail_mode == WY_DETAIL_COUNTS)
                            wy_detail_count_decay(detail, B, gamma, egamma, D_mat, L_mat, Delta);
#endif

                        for (int b = 0; b < B; b++) {
                            float *core_ht = core + (size_t)(c0 + b) * 4096u + h * 128;
                            const float eg = egamma[b];
                            cpu_wy_kq_l_row(L_mat[b], D_mat[b], KQ_mat[b], b, fast_recurrence);
                            cpu_wy_core_row(core_ht, U_mat[b], Delta, L_mat[b], b, eg, inv_sqrt_dim, fast_recurrence);
                            const float *z = qkvz + (size_t)(c0 + b) * 12288u + 8192u;
                            cpu_gdn_rmsnorm128_sigmoid(core_ht, ctx->norm_weight, z + h * 128, ctx->rms_eps, fast_recurrence);
                        }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        if (detail_timing) wy_detail_mark(detail, WY_CORE, &detail_stage);
                        if (detail && detail_mode == WY_DETAIL_COUNTS)
                            for (int b = 0; b < B; b++) detail->sub_l_core += wy_subnormal_count(L_mat[b], b + 1);
#endif

                        for (int r = 0; r < B - 1; r++) {
                            float ds = D_mat[B - 1][r];
                            cpu_wy_scale_delta_128(Delta[r], ds, fast_recurrence);
                        }
                        const float eg_end = egamma[B - 1];
                        for (int j = 0; j < 128; j += 4) {
                            cpu_wy_rank_b_update(h_work, s_prev, K_blk, Delta, B, j, eg_end, fast_recurrence);
                        }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                        if (detail_timing) wy_detail_mark(detail, WY_RANK, &detail_stage);
                        if (detail && detail_mode == WY_DETAIL_COUNTS)
                            for (int r = 0; r < B - 1; r++) detail->sub_delta_scaled += wy_subnormal_count(Delta[r], 128);
#endif

                        for (int s = 0; s < n_snaps; s++) {
                            if (snap_bases[s] && snap_indices[s] == c_end - 1) {
                                double ts = prof ? ssm_prof_now_ms() : 0.0;
                                memcpy(snap_bases[s] + (size_t) h * head_elems, h_work, head_elems * sizeof(float));
                                if (prof) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                                    prof_state->snap_ms += ssm_prof_now_ms() - ts;
                                }
                            }
                        }
                    }
                }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                if (trace_wy) wy_heads[kh].finish = qwen4_trace_now_ms();
#endif
