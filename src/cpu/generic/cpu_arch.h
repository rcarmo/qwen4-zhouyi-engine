#ifndef QWEN4_CPU_ARCH_H
#define QWEN4_CPU_ARCH_H

/*
 * Portable ISO C11 scalar CPU backend (`src/cpu/generic/cpu_arch.h`).
 * Zero SIMD intrinsics; builds and runs on any C11 target.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CPU_HYBRID_ORDER_P_FIRST 0

static inline int cpu_has_q2h_fast(void) { return 1; }

static inline float cpu_f16_to_f32(uint16_t h, float (*fallback)(uint16_t)) {
    return fallback(h);
}

static inline uint16_t cpu_f32_to_f16(float f, uint16_t (*fallback)(float)) {
    return fallback(f);
}

static inline void cpu_silu_vec(float *dst, const float *src, size_t n, int fast_approx) {
    (void) fast_approx;
    for (size_t i = 0; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + expf(-x));
    }
}

static inline void cpu_sigmoid_vec(float *dst, const float *src, size_t n, int fast_approx) {
    (void) fast_approx;
    for (size_t i = 0; i < n; i++) {
        dst[i] = 1.0f / (1.0f + expf(-src[i]));
    }
}

static inline void cpu_swiglu_apply(float *dst, const float *gs, const float *us,
                                    size_t n, int fast_approx) {
    (void) fast_approx;
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}

static inline void cpu_rms_norm_inplace(float *x, const float *gamma, size_t n,
                                        float eps, int fast_approx) {
    (void) fast_approx;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double) n) + eps);
    for (size_t i = 0; i < n; i++) x[i] = (x[i] * inv) * gamma[i];
}

static inline void cpu_rms_norm_copy(const float *x, const float *gamma, size_t n,
                                     float eps, float *out, int fast_approx) {
    (void) fast_approx;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double) n) + eps);
    for (size_t i = 0; i < n; i++) out[i] = x[i] * inv * gamma[i];
}

static inline void cpu_rms_scale_2048(const float *st, const float *gm,
                                      float inv_rms, float *dst) {
    for (int i = 0; i < 2048; i++) dst[i] = (st[i] * inv_rms) * gm[i];
}

static inline float cpu_dot128_f32(const float *a, const float *b) {
    float s = 0.0f;
    for (int i = 0; i < 128; i++) s += a[i] * b[i];
    return s;
}

static inline float cpu_dot2048_f32(const float *a, const float *b, int fast_approx) {
    (void) fast_approx;
    float s = 0.0f;
    for (int i = 0; i < 2048; i++) s += a[i] * b[i];
    return s;
}

static inline int cpu_madd_check_2048(float *dst, const float *eo, float w) {
    for (int d = 0; d < 2048; d++) {
        dst[d] += w * eo[d];
        if (!isfinite(dst[d])) return -1;
    }
    return 0;
}

static inline int cpu_scale_check_2048(float *y, float g) {
    for (int d = 0; d < 2048; d++) {
        y[d] *= g;
        if (!isfinite(y[d])) return -1;
    }
    return 0;
}

static inline int cpu_check_finite_f32(const float *buf, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline int cpu_hc_combine_tok(const float *b, const float w[4], float *tok_st) {
    int bad = 0;
    for (int s = 0; s < 4; s++) {
        float ws = w[s];
        float *dst = tok_st + (size_t) s * 2048u;
        for (int i = 0; i < 2048; i++) {
            float v = dst[i] + ws * b[i];
            dst[i] = v;
            if (!isfinite(v)) bad = 1;
        }
    }
    return bad;
}

static inline void cpu_rope_apply_tables_32(float *x, const float cos_tab[32],
                                            const float sin_tab[32]) {
    for (int i = 0; i < 32; i++) {
        float x0 = x[i], x1 = x[i + 32];
        x[i]      = x0 * cos_tab[i] - x1 * sin_tab[i];
        x[i + 32] = x0 * sin_tab[i] + x1 * cos_tab[i];
    }
}

static inline void cpu_ple_conv1d_8192(float *dst,
                                       const float *s0, const float *s1,
                                       const float *s2, const float *s3,
                                       const float *owned_conv_t,
                                       const float *conv1d_w, int fast_approx) {
    (void) owned_conv_t; (void) fast_approx;
    for (int d = 0; d < 8192; d++) {
        const float *w = conv1d_w + (size_t) d * 4u;
        dst[d] = w[0] * s0[d] + w[1] * s1[d] + w[2] * s2[d] + w[3] * s3[d];
    }
}

static inline void cpu_ssm_conv1d_128(float *dst,
                                      const float *s0, const float *s1,
                                      const float *s2, const float *s3,
                                      const float *owned_conv_t,
                                      const float *conv1d_w, int ch0, int fast_approx) {
    (void) owned_conv_t; (void) fast_approx;
    for (int d = 0; d < 128; d++) {
        int c = ch0 + d;
        const float *w = conv1d_w + (size_t) c * 4u;
        dst[d] = w[0] * s0[c] + w[1] * s1[c] + w[2] * s2[c] + w[3] * s3[c];
    }
}

static inline void cpu_ssm_l2norm_128(float *dst, float eps, int fast_approx) {
    (void) fast_approx;
    float ss = 0.0f;
    for (int d = 0; d < 128; d++) ss += dst[d] * dst[d];
    float inv = 1.0f / sqrtf(ss + eps);
    for (int d = 0; d < 128; d++) dst[d] *= inv;
}

static inline void cpu_ssm_gates_betas_32(const float *ba_t, const float *dt_bias,
                                          const float *ssm_a, float *betas_t,
                                          float *gates_t, int fast_approx) {
    (void) fast_approx;
    for (int h = 0; h < 32; h++) {
        betas_t[h] = 1.0f / (1.0f + expf(-ba_t[h]));
        float x = ba_t[32 + h] + dt_bias[h];
        float softplus = x > 20.0f ? x : log1pf(expf(x));
        gates_t[h] = expf(ssm_a[h] * softplus);
    }
}

static inline float cpu_gdn_scale_dot_cow_128(float *dst_row, const float *src_row,
                                              const float *other, float scale,
                                              int fast_approx) {
    (void) fast_approx;
    float dot = 0.0f;
    for (int i = 0; i < 128; i++) {
        float v = src_row[i] * scale;
        dst_row[i] = v;
        dot += v * other[i];
    }
    return dot;
}

static inline float cpu_gdn_mad_dot_128(float *row, const float *other, float scale,
                                        const float *query, int fast_approx) {
    (void) fast_approx;
    float dot = 0.0f;
    for (int i = 0; i < 128; i++) row[i] += scale * other[i];
    for (int i = 0; i < 128; i++) dot += row[i] * query[i];
    return dot;
}

static inline void cpu_gdn_mad_only_128(float *row, const float *other, float scale) {
    for (int i = 0; i < 128; i++) row[i] += scale * other[i];
}

static inline void cpu_gdn_stream128(float *dst, const float *src, int allow_nt) {
    (void) allow_nt;
    memcpy(dst, src, 128u * sizeof(float));
}

static inline void cpu_gdn_sfence(int used_nt) {
    (void) used_nt;
}

static inline void cpu_wy_gemm_4x4(const float *s0, const float *s1, const float *s2, const float *s3,
                                   const float *q0, const float *q1, const float *q2, const float *q3,
                                   float *o0, float *o1, float *o2, float *o3, int fast_approx) {
    (void) fast_approx;
    const float *ss[4] = { s0, s1, s2, s3 };
    const float *qq[4] = { q0, q1, q2, q3 };
    float *oo[4] = { o0, o1, o2, o3 };
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            oo[r][c] = cpu_dot128_f32(ss[c], qq[r]);
        }
    }
}

static inline void cpu_wy_decay_l_row(float *D_row, float *L_row,
                                      const double *gamma_d, const float *inv_egamma,
                                      const float *KK_row, int b, float bt,
                                      float eg, int fast_approx) {
    (void) fast_approx;
    for (int r = 0; r < b; r++) {
        float decay = (inv_egamma[r] != 0.0f && gamma_d[b] > -80.0)
                    ? (eg * inv_egamma[r])
                    : ((gamma_d[b] - gamma_d[r] < -88.0) ? 0.0f : expf((float)(gamma_d[b] - gamma_d[r])));
        D_row[r] = decay;
        L_row[r] = bt * decay * KK_row[r];
    }
}

static inline void cpu_wy_delta_row(float Delta[64][128], const float *v_row,
                                    const float *p_row, const float *L_row,
                                    int b, float bt, float eg, int fast_approx) {
    (void) fast_approx;
    for (int j = 0; j < 128; j++) {
        float dj = bt * (v_row[j] - eg * p_row[j]);
        for (int r = 0; r < b; r++) dj -= L_row[r] * Delta[r][j];
        Delta[b][j] = dj;
    }
}

static inline void cpu_wy_kq_l_row(float *L_row, const float *D_row,
                                   const float *KQ_row, int b, int fast_approx) {
    (void) fast_approx;
    for (int r = 0; r <= b; r++) L_row[r] = D_row[r] * KQ_row[r];
}

static inline void cpu_wy_core_row(float *core_ht, const float *p_row,
                                   float Delta[64][128], const float *L_row,
                                   int b, float eg, float inv_sqrt_dim, int fast_approx) {
    (void) fast_approx;
    for (int j = 0; j < 128; j++) {
        float oj = eg * p_row[j];
        for (int r = 0; r <= b; r++) oj += L_row[r] * Delta[r][j];
        core_ht[j] = oj * inv_sqrt_dim;
    }
}

static inline void cpu_wy_scale_delta_128(float *row, float ds, int fast_approx) {
    (void) fast_approx;
    for (int j = 0; j < 128; j++) row[j] *= ds;
}

static inline void cpu_wy_rank_b_update(float *h_work, const float *s_prev,
                                        float K_blk[64][128], float Delta[64][128],
                                        int B, int j, float eg_end, int fast_approx) {
    (void) fast_approx;
    for (int dj = 0; dj < 4; dj++) {
        float *dr = h_work + (size_t)(j + dj) * 128u;
        const float *sr = s_prev + (size_t)(j + dj) * 128u;
        for (int i = 0; i < 128; i++) dr[i] = eg_end * sr[i];
        for (int r = 0; r < B; r++) {
            float d_rj = Delta[r][j + dj];
            for (int i = 0; i < 128; i++) dr[i] += d_rj * K_blk[r][i];
        }
    }
}

static inline void cpu_gdn_rmsnorm128_sigmoid(float *core_ht, const float *gamma,
                                              const float *z_ht, float eps,
                                              int fast_approx) {
    cpu_rms_norm_inplace(core_ht, gamma, 128u, eps, fast_approx);
    for (int d = 0; d < 128; d++) core_ht[d] *= 1.0f / (1.0f + expf(-z_ht[d]));
}

static inline void cpu_kv_store_f32_to_f16_512(uint16_t *dst, const float *src,
                                               uint16_t (*f16_fn)(float)) {
    for (int d = 0; d < 512; d++) dst[d] = f16_fn(src[d]);
}

static inline float cpu_qsa_dot_256_f16(const float *q, const uint16_t *k,
                                        float (*f32_fn)(uint16_t)) {
    float dot = 0.0f;
    for (int d = 0; d < 256; d++) dot += q[d] * f32_fn(k[d]);
    return dot;
}

static inline void cpu_qsa_dot8_256_f16(const float *q_group_base, const uint16_t *k,
                                        float scale, float out8[8],
                                        float (*f32_fn)(uint16_t)) {
    for (int g = 0; g < 8; g++) {
        out8[g] = cpu_qsa_dot_256_f16(q_group_base + g * 512, k, f32_fn) * scale;
    }
}

static inline float cpu_qsa_exp_sum_scale(float *row, int n, float max_val, int fast_approx) {
    (void) fast_approx;
    float denom = 0.0f;
    for (int j = 0; j < n; j++) {
        row[j] = expf(row[j] - max_val);
        denom += row[j];
    }
    float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    for (int j = 0; j < n; j++) row[j] *= inv;
    return denom;
}

static inline void cpu_qsa_acc8_v_256_f16(const uint16_t *v_base, const int *sel,
                                          int j_len, int kh,
                                          const float *scores, size_t score_stride,
                                          float out_acc[8][256],
                                          float (*f32_fn)(uint16_t)) {
    memset(out_acc, 0, 8u * 256u * sizeof(float));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *vp = v_base + (size_t) sel[jj] * 512u + (size_t) kh * 256u;
        float vf[256];
        for (int d = 0; d < 256; d++) vf[d] = f32_fn(vp[d]);
        for (int g = 0; g < 8; g++) {
            float w = scores[(size_t) g * score_stride + (size_t) jj];
            for (int d = 0; d < 256; d++) out_acc[g][d] += w * vf[d];
        }
    }
}

static inline void cpu_qsa_acc8_v_f64(const uint16_t *v_base, const int *sel,
                                      int j_len, int kh,
                                      const float *scores, size_t score_stride,
                                      const float inv_s[8],
                                      double out_acc[8][256],
                                      float (*f32_fn)(uint16_t)) {
    memset(out_acc, 0, 8u * 256u * sizeof(double));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *vp = v_base + (size_t) sel[jj] * 512u + (size_t) kh * 256u;
        for (int g = 0; g < 8; g++) {
            double w = (double)(scores[(size_t) g * score_stride + (size_t) jj] * inv_s[g]);
            for (int d = 0; d < 256; d++) out_acc[g][d] += w * (double) f32_fn(vp[d]);
        }
    }
}

static inline void cpu_qsa_acc1_v_f64(double *acc, const uint16_t *v,
                                      double weight, float (*f32_fn)(uint16_t)) {
    for (int d = 0; d < 256; d++) acc[d] += weight * (double) f32_fn(v[d]);
}

static inline void cpu_qsa_mul_sigmoid_256(float *dst, const float *src,
                                           float scale, const float *gate,
                                           int fast_approx) {
    (void) fast_approx;
    for (int d = 0; d < 256; d++) {
        dst[d] = (src[d] * scale) * (1.0f / (1.0f + expf(-gate[d])));
    }
}

static inline void cpu_qsa_f64_mul_sigmoid_256(float *dst, const double *acc,
                                               const float *gate, int fast_approx) {
    (void) fast_approx;
    for (int d = 0; d < 256; d++) {
        dst[d] = (float) acc[d] * (1.0f / (1.0f + expf(-gate[d])));
    }
}

static inline int cpu_spec_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) { best = i; best_v = logits[i]; }
    }
    return best;
}

static inline float cpu_spec_max_logit(const float *logits, int n) {
    float max_l = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    return max_l;
}

static inline int cpu_spec_topk_scan(const float *logits, int vocab_size, int K,
                                     float min_logit, int *out_ids, float *out_logits) {
    int n = 0;
    float floor_l = min_logit;
    for (int i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (v < floor_l) continue;
        if (n == K && v <= out_logits[K - 1]) continue;
        int pos = (n < K) ? n++ : (K - 1);
        while (pos > 0 && v > out_logits[pos - 1]) {
            out_logits[pos] = out_logits[pos - 1];
            out_ids[pos]    = out_ids[pos - 1];
            pos--;
        }
        out_ids[pos]    = i;
        out_logits[pos] = v;
        if (n == K) floor_l = out_logits[K - 1] > min_logit ? out_logits[K - 1] : min_logit;
    }
    return n;
}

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

#endif /* QWEN4_CPU_ARCH_H */
