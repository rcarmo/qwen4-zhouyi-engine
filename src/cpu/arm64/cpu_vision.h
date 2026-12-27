/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline void cpu_vit_gelu_range(float *buf, size_t beg, size_t end) {
    const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
    const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    size_t i = beg;
    for (; i + 4u <= end; i += 4u) {
        float32x4_t vx = vld1q_f32(buf + i);
        float32x4_t x2 = vmulq_f32(vx, vx);
        float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
        vst1q_f32(buf + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
    }
    for (; i < end; i++) {
        float x = buf[i];
        buf[i] = 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x)));
    }
}

static inline void cpu_vit_bias_gelu_pad(const float *x, const float *bias,
                                         float *dst, size_t k_src, size_t k_pad) {
    const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
    const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
    const float32x4_t vone  = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4u <= k_src; i += 4u) {
        float32x4_t vx = vaddq_f32(vld1q_f32(x + i), vld1q_f32(bias + i));
        float32x4_t x2 = vmulq_f32(vx, vx);
        float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
        vst1q_f32(dst + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
    }
    for (; i < k_src; i++) {
        float v = x[i] + bias[i];
        dst[i] = 0.5f * v * (1.0f + tanhf(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v)));
    }
    for (; i < k_pad; i++) dst[i] = 0.0f;
}

static inline float32x4_t cix_dot72_4q_neon(const float *q0, const float *q1,
                                            const float *q2, const float *q3,
                                            const float *kj, float32x4_t vscale) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 72; d += 4) {
        float32x4_t vk = vld1q_f32(kj + d);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
    }
    float32x4_t r = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
    return vmulq_f32(r, vscale);
}

static inline void cpu_vit_score_tile(float q_loc[8][72], size_t qn,
                                      const float *kh_base, size_t j0, size_t bk,
                                      float kq_scale, float s_blk[8][64], float b_max[8]) {
    if (qn == 8u) {
        const float32x4_t vsc = vdupq_n_f32(kq_scale);
        float32x4_t vm03 = vld1q_f32(b_max + 0);
        float32x4_t vm47 = vld1q_f32(b_max + 4);
        for (size_t j = 0; j < bk; j++) {
            const float *kj = kh_base + (j0 + j) * 72u;
            float32x4_t s03 = cix_dot72_4q_neon(q_loc[0], q_loc[1], q_loc[2], q_loc[3], kj, vsc);
            float32x4_t s47 = cix_dot72_4q_neon(q_loc[4], q_loc[5], q_loc[6], q_loc[7], kj, vsc);
            vm03 = vmaxnmq_f32(vm03, s03);
            vm47 = vmaxnmq_f32(vm47, s47);
            float t03[4], t47[4];
            vst1q_f32(t03, s03); vst1q_f32(t47, s47);
            s_blk[0][j] = t03[0]; s_blk[1][j] = t03[1]; s_blk[2][j] = t03[2]; s_blk[3][j] = t03[3];
            s_blk[4][j] = t47[0]; s_blk[5][j] = t47[1]; s_blk[6][j] = t47[2]; s_blk[7][j] = t47[3];
        }
        vst1q_f32(b_max + 0, vm03);
        vst1q_f32(b_max + 4, vm47);
        return;
    }
    for (size_t j = 0; j < bk; j++) {
        const float *kj = kh_base + (j0 + j) * 72u;
        for (size_t r = 0; r < qn; r++) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int d = 0; d < 72; d += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(q_loc[r] + d),     vld1q_f32(kj + d));
                a1 = vfmaq_f32(a1, vld1q_f32(q_loc[r] + d + 4), vld1q_f32(kj + d + 4));
            }
            float sc = vaddvq_f32(vaddq_f32(a0, a1)) * kq_scale;
            s_blk[r][j] = sc;
            if (sc > b_max[r]) b_max[r] = sc;
        }
    }
}

static inline float cpu_vit_online_softmax_acc(float *o_acc_r, float *s_blk_r,
                                               const float *vh_base, size_t j0, size_t bk,
                                               float m_new, float alpha, float l_prev) {
    float32x4_t valpha = vdupq_n_f32(alpha);
    for (int d = 0; d < 72; d += 4) vst1q_f32(o_acc_r + d, vmulq_f32(vld1q_f32(o_acc_r + d), valpha));
    float l_new = l_prev * alpha;
    float32x4_t vm = vdupq_n_f32(m_new), vlsum = vdupq_n_f32(0.0f);
    size_t j = 0;
    for (; j + 4u <= bk; j += 4u) {
        float32x4_t ve = cix_exp_ps_neon(vsubq_f32(vld1q_f32(s_blk_r + j), vm));
        vst1q_f32(s_blk_r + j, ve);
        vlsum = vaddq_f32(vlsum, ve);
    }
    l_new += vaddvq_f32(vlsum);
    for (; j < bk; j++) {
        float e = expf(s_blk_r[j] - m_new);
        s_blk_r[j] = e;
        l_new += e;
    }
    for (j = 0; j < bk; j++) {
        float w = s_blk_r[j];
        const float *vj = vh_base + (j0 + j) * 72u;
        for (int d = 0; d < 72; d += 8) {
            vst1q_f32(o_acc_r + d + 0, vfmaq_n_f32(vld1q_f32(o_acc_r + d + 0), vld1q_f32(vj + d + 0), w));
            vst1q_f32(o_acc_r + d + 4, vfmaq_n_f32(vld1q_f32(o_acc_r + d + 4), vld1q_f32(vj + d + 4), w));
        }
    }
    return l_new;
}
