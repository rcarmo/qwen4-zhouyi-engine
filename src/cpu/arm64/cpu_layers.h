/* Private arm64 implementation; included by the shared module. */
#pragma once

#if defined(__ARM_FP16_FORMAT_IEEE)
/* 8-query-token (64 query heads = 8 tokens x 8 GQA heads) x 16-key L1d-resident Flash-GQA
 * on Cortex-A720 NEON + IEEE FP16 (`pos < 2,048`): keeps 16 KiB `kv_tile[16][256]` in 64 KiB L1d,
 * cuts KV DRAM reads & FP16->FP32 conversions 8x, and vectorizes exp/sigmoid! */
static void qsa_flash8_gqa_neon(const float *qfull, size_t qn, const uint16_t *k_base, const uint16_t *v_base,
                                float *attnflat, size_t nout, int pos_offset, int t0, int nt, int kh,
                                float scale) {
    const int nq = nt * 8;
    const int max_pos = pos_offset + t0 + nt - 1;
    const size_t kh_off = (size_t)kh * QWEN4_ATTN_HEAD_DIM;

    const float *q_ptrs[64];
    int q_pos[64];
    for (int qt = 0; qt < nt; qt++) {
        const float *qr = qfull + (size_t)(t0 + qt) * qn + (size_t)(kh * 8) * 512u;
        for (int g = 0; g < 8; g++) {
            q_ptrs[qt * 8 + g] = qr + (size_t)g * 512u;
            q_pos[qt * 8 + g] = pos_offset + t0 + qt;
        }
    }

    float m_max[64];
    float l_sum[64];
    float o_acc[64][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    float kv_tile[16][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    float s_tile[64][16] __attribute__((aligned(32)));

    for (int r = 0; r < nq; r++) {
        m_max[r] = -INFINITY;
        l_sum[r] = 0.0f;
    }
    memset(o_acc, 0, (size_t)nq * QWEN4_ATTN_HEAD_DIM * sizeof(float));
    const float32x4_t vsc4 = vdupq_n_f32(scale);

    for (int k0 = 0; k0 <= max_pos; k0 += 16) {
        const int bk = (k0 + 16 <= max_pos + 1) ? 16 : (max_pos + 1 - k0);
        for (int j = 0; j < bk; j++) {
            const uint16_t *kp = k_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                vst1q_f32(kv_tile[j] + d + 0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(kp + d + 0))));
                vst1q_f32(kv_tile[j] + d + 4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(kp + d + 4))));
            }
        }

        for (int r = 0; r < nq; r += 4) {
            const float *qr0 = q_ptrs[r + 0], *qr1 = q_ptrs[r + 1];
            const float *qr2 = q_ptrs[r + 2], *qr3 = q_ptrs[r + 3];
            int j = 0;
            for (; j + 3 < bk; j += 4) {
                const float *kj0 = kv_tile[j + 0], *kj1 = kv_tile[j + 1];
                const float *kj2 = kv_tile[j + 2], *kj3 = kv_tile[j + 3];
                for (int pair = 0; pair < 2; pair++) {
                    const float *qa = pair == 0 ? qr0 : qr2;
                    const float *qb = pair == 0 ? qr1 : qr3;
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f),
                                c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f),
                                c13 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                        float32x4_t vqa = vld1q_f32(qa + d), vqb = vld1q_f32(qb + d);
                        float32x4_t vk0 = vld1q_f32(kj0 + d), vk1 = vld1q_f32(kj1 + d);
                        float32x4_t vk2 = vld1q_f32(kj2 + d), vk3 = vld1q_f32(kj3 + d);
                        c00 = vfmaq_f32(c00, vqa, vk0);
                        c01 = vfmaq_f32(c01, vqa, vk1);
                        c02 = vfmaq_f32(c02, vqa, vk2);
                        c03 = vfmaq_f32(c03, vqa, vk3);
                        c10 = vfmaq_f32(c10, vqb, vk0);
                        c11 = vfmaq_f32(c11, vqb, vk1);
                        c12 = vfmaq_f32(c12, vqb, vk2);
                        c13 = vfmaq_f32(c13, vqb, vk3);
                    }
                    float32x4_t ra = {vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03)};
                    float32x4_t rb = {vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13)};
                    vst1q_f32(&s_tile[r + pair * 2 + 0][j], vmulq_f32(ra, vsc4));
                    vst1q_f32(&s_tile[r + pair * 2 + 1][j], vmulq_f32(rb, vsc4));
                }
            }
            for (; j < bk; j++) {
                const float *kj = kv_tile[j];
                float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                    float32x4_t kv = vld1q_f32(kj + d);
                    c0 = vfmaq_f32(c0, vld1q_f32(qr0 + d), kv);
                    c1 = vfmaq_f32(c1, vld1q_f32(qr1 + d), kv);
                    c2 = vfmaq_f32(c2, vld1q_f32(qr2 + d), kv);
                    c3 = vfmaq_f32(c3, vld1q_f32(qr3 + d), kv);
                }
                s_tile[r + 0][j] = vaddvq_f32(c0) * scale;
                s_tile[r + 1][j] = vaddvq_f32(c1) * scale;
                s_tile[r + 2][j] = vaddvq_f32(c2) * scale;
                s_tile[r + 3][j] = vaddvq_f32(c3) * scale;
            }
        }

        for (int r = 0; r < nq; r++) {
            const int vlen = (k0 + bk <= q_pos[r] + 1) ? bk : (q_pos[r] + 1 - k0);
            if (vlen <= 0) {
                memset(s_tile[r], 0, (size_t)bk * sizeof(float));
                continue;
            }
            float tmax = s_tile[r][0];
            for (int j = 1; j < vlen; j++)
                if (s_tile[r][j] > tmax) tmax = s_tile[r][j];
            float m_old = m_max[r];
            float m_new = tmax > m_old ? tmax : m_old;
            if (m_old > -1e30f && m_new > m_old) {
                float alpha = expf(m_old - m_new);
                float32x4_t va = vdupq_n_f32(alpha);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
                    vst1q_f32(o_acc[r] + d + 0, vmulq_f32(vld1q_f32(o_acc[r] + d + 0), va));
                    vst1q_f32(o_acc[r] + d + 4, vmulq_f32(vld1q_f32(o_acc[r] + d + 4), va));
                    vst1q_f32(o_acc[r] + d + 8, vmulq_f32(vld1q_f32(o_acc[r] + d + 8), va));
                    vst1q_f32(o_acc[r] + d + 12, vmulq_f32(vld1q_f32(o_acc[r] + d + 12), va));
                }
                l_sum[r] *= alpha;
            }
            m_max[r] = m_new;
            float32x4_t vm = vdupq_n_f32(m_new);
            float32x4_t vds = vdupq_n_f32(0.0f);
            int j = 0;
            for (; j + 3 < vlen; j += 4) {
                float32x4_t p = cix_exp_ps_neon(vsubq_f32(vld1q_f32(&s_tile[r][j]), vm));
                vst1q_f32(&s_tile[r][j], p);
                vds = vaddq_f32(vds, p);
            }
            float psum = vaddvq_f32(vds);
            for (; j < vlen; j++) {
                float p = expf(s_tile[r][j] - m_new);
                s_tile[r][j] = p;
                psum += p;
            }
            for (; j < bk; j++) s_tile[r][j] = 0.0f;
            l_sum[r] += psum;
        }

        for (int j = 0; j < bk; j++) {
            const uint16_t *vp = v_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                vst1q_f32(kv_tile[j] + d + 0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vp + d + 0))));
                vst1q_f32(kv_tile[j] + d + 4, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(vp + d + 4))));
            }
        }
        for (int r = 0; r < nq; r += 4) {
            const float *p0 = s_tile[r + 0], *p1 = s_tile[r + 1];
            const float *p2 = s_tile[r + 2], *p3 = s_tile[r + 3];
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                float32x4_t a00 = vld1q_f32(o_acc[r + 0] + d + 0), a01 = vld1q_f32(o_acc[r + 0] + d + 4);
                float32x4_t a10 = vld1q_f32(o_acc[r + 1] + d + 0), a11 = vld1q_f32(o_acc[r + 1] + d + 4);
                float32x4_t a20 = vld1q_f32(o_acc[r + 2] + d + 0), a21 = vld1q_f32(o_acc[r + 2] + d + 4);
                float32x4_t a30 = vld1q_f32(o_acc[r + 3] + d + 0), a31 = vld1q_f32(o_acc[r + 3] + d + 4);
                for (int j = 0; j < bk; j++) {
                    float32x4_t v0 = vld1q_f32(kv_tile[j] + d + 0), v1 = vld1q_f32(kv_tile[j] + d + 4);
                    a00 = vfmaq_n_f32(a00, v0, p0[j]);
                    a01 = vfmaq_n_f32(a01, v1, p0[j]);
                    a10 = vfmaq_n_f32(a10, v0, p1[j]);
                    a11 = vfmaq_n_f32(a11, v1, p1[j]);
                    a20 = vfmaq_n_f32(a20, v0, p2[j]);
                    a21 = vfmaq_n_f32(a21, v1, p2[j]);
                    a30 = vfmaq_n_f32(a30, v0, p3[j]);
                    a31 = vfmaq_n_f32(a31, v1, p3[j]);
                }
                vst1q_f32(o_acc[r + 0] + d + 0, a00);
                vst1q_f32(o_acc[r + 0] + d + 4, a01);
                vst1q_f32(o_acc[r + 1] + d + 0, a10);
                vst1q_f32(o_acc[r + 1] + d + 4, a11);
                vst1q_f32(o_acc[r + 2] + d + 0, a20);
                vst1q_f32(o_acc[r + 2] + d + 4, a21);
                vst1q_f32(o_acc[r + 3] + d + 0, a30);
                vst1q_f32(o_acc[r + 3] + d + 4, a31);
            }
        }
    }

    for (int qt = 0; qt < nt; qt++) {
        float *out_flat = attnflat + (size_t)(t0 + qt) * nout;
        for (int g = 0; g < 8; g++) {
            const int r = qt * 8 + g;
            const int h = kh * 8 + g;
            const float inv = l_sum[r] > 0.0f ? (1.0f / l_sum[r]) : 0.0f;
            const float *gate = q_ptrs[r] + QWEN4_ATTN_HEAD_DIM;
            float *dst = out_flat + (size_t)h * QWEN4_ATTN_HEAD_DIM;
            float sig_g[QWEN4_ATTN_HEAD_DIM];
            cix_sigmoid_vec_neon(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                vst1q_f32(dst + d, vmulq_f32(vmulq_f32(vld1q_f32(o_acc[r] + d), vinv), vld1q_f32(sig_g + d)));
            }
        }
    }
}
#endif
static inline int cpu_batch_indexer(void) {
    return 0;
}

static inline float cpu_index_dot(const float *q, const float *k) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < QWEN4_INDEXER_DIM; d += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(q + d + 0), vld1q_f32(k + d + 0));
        a1 = vfmaq_f32(a1, vld1q_f32(q + d + 4), vld1q_f32(k + d + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(q + d + 8), vld1q_f32(k + d + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(q + d + 12), vld1q_f32(k + d + 12));
    }
    float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    return dot;
}

static inline int cpu_flash_available(void) {
    return qwen4_compact_hc_enabled();
}

static inline void cpu_flash_tile(const float *qfull, size_t qn, const uint16_t *k, const uint16_t *v,
                                  float *attnflat, size_t nout, int pos_offset, int t0, int nt, int kh,
                                  float scale) {
    qsa_flash8_gqa_neon(qfull, qn, k, v, attnflat, nout, pos_offset, t0, nt, kh, scale);
}

static inline void cpu_ple_conv(float *dst, const float *a, const float *b, const float *c, const float *d,
                                const float *w) {
    if (qwen4_compact_hc_enabled()) {
        cix_ple_conv1d_8192_neon(dst, a, b, c, d, w, w + 8192, w + 16384, w + 24576);
        cix_silu_vec_neon(dst, dst, 8192);
        return;
    }
    for (int i = 0; i < QWEN4_HC_DIM; ++i)
        dst[i] = silu_f32(w[i] * a[i] + w[8192 + i] * b[i] + w[16384 + i] * c[i] + w[24576 + i] * d[i]);
}

static inline void cpu_gate128(float *dst, const float *z) {
    for (int d = 0; d < 128; d++) dst[d] *= sigmoid_f32(z[d]);
}

static inline float cpu_exp_sum(float *row, int n, float m) {
    float sum = 0;
    for (int j = 0; j < n; j++) {
        row[j] = expf(row[j] - m);
        sum += row[j];
    }
    return sum;
}

static inline int cpu_try_shared(const shared_expert_ctx *ctx, const float *input, float *output, size_t n_rows,
                                 size_t in_q8_row) {
    (void)ctx;
    (void)input;
    (void)output;
    (void)n_rows;
    (void)in_q8_row;
    return 1;
}
