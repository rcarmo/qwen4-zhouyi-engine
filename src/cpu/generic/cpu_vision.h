/* Private generic implementation; included by the shared module. */
#pragma once

static inline void cpu_vit_gelu_range(float *buf, size_t beg, size_t end) {
    const float c_a = 0.044715f;
    const float s2p = 0.79788456080286535588f;
    for (size_t i = beg; i < end; i++) {
        float x = buf[i];
        buf[i] = 0.5f * x * (1.0f + tanhf(s2p * x * (1.0f + c_a * x * x)));
    }
}

static inline void cpu_vit_bias_gelu_pad(const float *x, const float *bias,
                                         float *dst, size_t k_src, size_t k_pad) {
    const float c_a = 0.044715f;
    const float s2p = 0.79788456080286535588f;
    size_t i = 0;
    for (; i < k_src; i++) {
        float v = x[i] + bias[i];
        dst[i] = 0.5f * v * (1.0f + tanhf(s2p * v * (1.0f + c_a * v * v)));
    }
    for (; i < k_pad; i++) dst[i] = 0.0f;
}

static inline void cpu_vit_score_tile(float q_loc[8][72], size_t qn,
                                      const float *kh_base, size_t j0, size_t bk,
                                      float kq_scale, float s_blk[8][64], float b_max[8]) {
    for (size_t j = 0; j < bk; j++) {
        const float *kj = kh_base + (j0 + j) * 72u;
        for (size_t r = 0; r < qn; r++) {
            float sc = 0.0f;
            for (int d = 0; d < 72; d++) sc += q_loc[r][d] * kj[d];
            sc *= kq_scale;
            s_blk[r][j] = sc;
            if (sc > b_max[r]) b_max[r] = sc;
        }
    }
}

static inline float cpu_vit_online_softmax_acc(float *o_acc_r, float *s_blk_r,
                                               const float *vh_base, size_t j0, size_t bk,
                                               float m_new, float alpha, float l_prev) {
    for (int d = 0; d < 72; d++) o_acc_r[d] *= alpha;
    float l_new = l_prev * alpha;
    for (size_t j = 0; j < bk; j++) {
        float e = expf(s_blk_r[j] - m_new);
        s_blk_r[j] = e;
        l_new += e;
    }
    for (size_t j = 0; j < bk; j++) {
        float w = s_blk_r[j];
        const float *vj = vh_base + (j0 + j) * 72u;
        for (int d = 0; d < 72; d++) o_acc_r[d] += w * vj[d];
    }
    return l_new;
}
