/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline int check_finite_f32_buf(const float *buf, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline void moe_swiglu_apply(float *dst, const float *gs, const float *us, size_t n) {
    if (qwen4_compact_hc_enabled()) {
        cix_silu_vec_neon(dst, gs, n);
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(us + i)));
        }
        for (; i < n; i++) dst[i] *= us[i];
        return;
    }
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}
static inline int moe_madd_check_2048(float *dst, const float *eo, float w) {
    return cpu_madd_check_2048(dst, eo, w);
}

static inline int cpu_fuse_shared(size_t n) {
#ifdef __ARM_FEATURE_SVE
    return n <= 4 && svcntb() == 16;
#else
    (void) n; return 0;
#endif
}

typedef struct {
    uint8_t sh_xq8[4u * 64u * 34u], sh_aq8[4u * 16u * 34u];
    float sh_act[4u * QWEN4_FFN_EXP], sh_sg[4];
#ifdef __ARM_FEATURE_MATMUL_INT8
                cix_q8_pack2_blk sh_xpk[2u * 64u], sh_apk[2u * 16u];
#endif
} cpu_shared_ws;

static inline void cpu_shared_init(cpu_shared_ws *ws, const float *ffn_in, size_t n_rows) {
        for (size_t t = 0; t < n_rows; t++) {
            q8_0_quant_row(ffn_in + t * QWEN4_N_EMBD, ws->sh_xq8 + t * (64u * 34u), QWEN4_N_EMBD);
        }
#ifdef __ARM_FEATURE_MATMUL_INT8
        if (qwen4_compact_hc_enabled() && n_rows >= 2u) cix_q8_pack2(ws->sh_xq8, 64u * 34u, n_rows, 64u, ws->sh_xpk);
#endif
}

static inline void cpu_shared_gate_up(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid, int nth) {
#ifdef __ARM_FEATURE_SVE
#if defined(__ARM_FEATURE_SVE)
        {
            const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
            const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
#ifdef __ARM_FEATURE_MATMUL_INT8
            if (qwen4_compact_hc_enabled() && n_rows >= 2u) {
                size_t qb = 0, qe = 128u;
                qwen4_omp_range(128u, tid, nth, &qb, &qe);
                for (size_t q = qb; q < qe; q++) {
                    size_t r0 = 4u * q;
                    float g4[4][4], u4[4][4], sg4[16];
                    cix_q8_pack_mx4_i8mm(ws->sh_xpk, 64u, n_rows,
                                         wg + (r0 + 0u) * (64u * 34u), wg + (r0 + 1u) * (64u * 34u),
                                         wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u),
                                         64u, &g4[0][0], 4u);
                    cix_q8_pack_mx4_i8mm(ws->sh_xpk, 64u, n_rows,
                                         wu + (r0 + 0u) * (64u * 34u), wu + (r0 + 1u) * (64u * 34u),
                                         wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u),
                                         64u, &u4[0][0], 4u);
                    cix_silu_vec_neon(sg4, &g4[0][0], n_rows * 4u);
                    for (size_t t = 0; t < n_rows; t++) {
                        vst1q_f32(ws->sh_act + t * QWEN4_FFN_EXP + r0,
                                  vmulq_f32(vld1q_f32(sg4 + t * 4u), vld1q_f32(u4[t])));
                    }
                }
            } else
#endif
            {
                size_t pb = 0, pe = 256u;
                qwen4_omp_range(256u, tid, nth, &pb, &pe);
                for (size_t p = pb; p < pe; p++) {
                    size_t r0 = 2u * p;
                    const uint8_t *g0 = wg + (r0 + 0u) * (64u * 34u), *g1 = wg + (r0 + 1u) * (64u * 34u);
                    const uint8_t *u0 = wu + (r0 + 0u) * (64u * 34u), *u1 = wu + (r0 + 1u) * (64u * 34u);
                    float g2[4][2], u2[4][2];
                    if (n_rows == 4u) {
                        q8_0_q8_0_dot_4x2_sve128(ws->sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], g2[2], g2[3], 1u);
                        q8_0_q8_0_dot_4x2_sve128(ws->sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], u2[2], u2[3], 1u);
                    } else if (n_rows == 3u) {
                        q8_0_q8_0_dot_3x2_sve128(ws->sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], g2[2], 1u);
                        q8_0_q8_0_dot_3x2_sve128(ws->sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], u2[2], 1u);
                    } else if (n_rows == 2u) {
                        q8_0_q8_0_dot_2x2_sve128(ws->sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], 1u);
                        q8_0_q8_0_dot_2x2_sve128(ws->sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], 1u);
                    } else {
                        q8_0_q8_0_dot_pair_sve128(ws->sh_xq8, g0, g1, 64u, &g2[0][0], &g2[0][1]);
                        q8_0_q8_0_dot_pair_sve128(ws->sh_xq8, u0, u1, 64u, &u2[0][0], &u2[0][1]);
                    }
                    if (qwen4_compact_hc_enabled()) {
                        float sg2[8];
                        cix_silu_vec_neon(sg2, &g2[0][0], n_rows * 2u);
                        for (size_t t = 0; t < n_rows; t++) {
                            ws->sh_act[t * QWEN4_FFN_EXP + r0 + 0u] = sg2[t * 2u + 0u] * u2[t][0];
                            ws->sh_act[t * QWEN4_FFN_EXP + r0 + 1u] = sg2[t * 2u + 1u] * u2[t][1];
                        }
                    } else {
                        for (size_t t = 0; t < n_rows; t++) {
                            float gv0 = g2[t][0], gv1 = g2[t][1];
                            ws->sh_act[t * QWEN4_FFN_EXP + r0 + 0u] = (gv0 / (1.0f + expf(-gv0))) * u2[t][0];
                            ws->sh_act[t * QWEN4_FFN_EXP + r0 + 1u] = (gv1 / (1.0f + expf(-gv1))) * u2[t][1];
                        }
                    }
                }
            }
        }
#endif
#endif
}

static inline int cpu_shared_mid(cpu_shared_ws *ws, const qwen4_block_ctx *blk, const float *ffn_in, size_t n_rows) {
    int fail_s = 0;
#if defined(__ARM_FEATURE_SVE)
        {
            for (size_t t = 0; t < n_rows; t++) {
                q8_0_quant_row(ws->sh_act + t * QWEN4_FFN_EXP, ws->sh_aq8 + t * (16u * 34u), QWEN4_FFN_EXP);
                const float *xr = ffn_in + t * QWEN4_N_EMBD;
                float dot = 0.0f;
                if (qwen4_compact_hc_enabled()) dot = cix_dot2048_neon(xr, blk->shared_expert.gate_inp_weight);
                else for (int d = 0; d < QWEN4_N_EMBD; d++) dot += xr[d] * blk->shared_expert.gate_inp_weight[d];
                ws->sh_sg[t] = 1.0f / (1.0f + expf(-dot));
                if (!isfinite(ws->sh_sg[t])) fail_s = 1;
            }
#ifdef __ARM_FEATURE_MATMUL_INT8
            if (qwen4_compact_hc_enabled() && n_rows >= 2u) cix_q8_pack2(ws->sh_aq8, 16u * 34u, n_rows, 16u, ws->sh_apk);
#endif
        }
#endif
    return fail_s;
}

static inline int cpu_shared_down(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid, int nth, float *ffn_out) {
    int fail_s = 0;
#ifdef __ARM_FEATURE_SVE
#if defined(__ARM_FEATURE_SVE)
        {
            const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
#ifdef __ARM_FEATURE_MATMUL_INT8
            if (qwen4_compact_hc_enabled() && n_rows >= 2u) {
                size_t qb = 0, qe = 512u;
                qwen4_omp_range(512u, tid, nth, &qb, &qe);
                for (size_t q = qb; q < qe; q++) {
                    size_t d0 = 4u * q;
                    float d4[4][4];
                    cix_q8_pack_mx4_i8mm(ws->sh_apk, 16u, n_rows,
                                         wd + (d0 + 0u) * (16u * 34u), wd + (d0 + 1u) * (16u * 34u),
                                         wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u),
                                         16u, &d4[0][0], 4u);
                    for (size_t t = 0; t < n_rows; t++) {
                        float32x4_t vo = vmulq_n_f32(vld1q_f32(d4[t]), ws->sh_sg[t]);
                        float o4[4];
                        vst1q_f32(o4, vo);
                        vst1q_f32(ffn_out + t * QWEN4_N_EMBD + d0, vo);
                        for (int c = 0; c < 4; c++) if (!isfinite(o4[c])) fail_s = 1;
                    }
                }
            } else
#endif
            {
                size_t pb = 0, pe = 1024u;
                qwen4_omp_range(1024u, tid, nth, &pb, &pe);
                for (size_t p = pb; p < pe; p++) {
                    size_t d0 = 2u * p;
                    const uint8_t *w0 = wd + (d0 + 0u) * (16u * 34u), *w1 = wd + (d0 + 1u) * (16u * 34u);
                    float d2[4][2];
                    if (n_rows == 4u) {
                        q8_0_q8_0_dot_4x2_sve128(ws->sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], d2[2], d2[3], 1u);
                    } else if (n_rows == 3u) {
                        q8_0_q8_0_dot_3x2_sve128(ws->sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], d2[2], 1u);
                    } else if (n_rows == 2u) {
                        q8_0_q8_0_dot_2x2_sve128(ws->sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], 1u);
                    } else {
                        q8_0_q8_0_dot_pair_sve128(ws->sh_aq8, w0, w1, 16u, &d2[0][0], &d2[0][1]);
                    }
                    for (size_t t = 0; t < n_rows; t++) {
                        float v0 = d2[t][0] * ws->sh_sg[t], v1 = d2[t][1] * ws->sh_sg[t];
                        ffn_out[t * QWEN4_N_EMBD + d0 + 0u] = v0;
                        ffn_out[t * QWEN4_N_EMBD + d0 + 1u] = v1;
                        if (!isfinite(v0) || !isfinite(v1)) fail_s = 1;
                    }
                }
            }
        }
#endif
#endif
    return fail_s;
}
