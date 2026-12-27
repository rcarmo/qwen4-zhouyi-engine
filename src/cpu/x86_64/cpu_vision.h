/* Private x86_64 implementation; included by the shared module. */
#pragma once

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
static inline float gelu_tanh_f32(float x) {
    const float c_a = 0.044715f;
    const float s2p = 0.79788456080286535588f; /* sqrt(2 / pi) */
    return 0.5f * x * (1.0f + tanhf(s2p * x * (1.0f + c_a * x * x)));
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
static inline __m256 vis_exp256_ps(__m256 x) {
    const __m256 x_hi  = _mm256_set1_ps(88.3762626647949f);
    const __m256 x_lo  = _mm256_set1_ps(-87.336544750402f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1    = _mm256_set1_ps(0.693359375f);
    const __m256 c2    = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p5    = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p4    = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p3    = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p2    = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p1    = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p0    = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one   = _mm256_set1_ps(1.0f);
    __m256 orig = x;
    x = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, c2, _mm256_fnmadd_ps(fx, c1, x));
    __m256 y = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
    return _mm256_andnot_ps(_mm256_cmp_ps(orig, x_lo, _CMP_LT_OQ), y);
}

static inline float hsum256_ps(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}
#endif
static inline void x86_gelu_range(float *buf, size_t i, size_t end) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
            const __m256 vc_a  = _mm256_set1_ps(0.044715f);
            const __m256 vs2p2 = _mm256_set1_ps(-1.59576912160573071176f);
            const __m256 vone  = _mm256_set1_ps(1.0f);
            for (; i + 8u <= end; i += 8u) {
                __m256 vx = _mm256_loadu_ps(buf + i);
                __m256 x2 = _mm256_mul_ps(vx, vx);
                __m256 u2 = _mm256_mul_ps(vs2p2, _mm256_mul_ps(vx, _mm256_fmadd_ps(vc_a, x2, vone)));
                _mm256_storeu_ps(buf + i, _mm256_div_ps(vx, _mm256_add_ps(vone, vis_exp256_ps(u2))));
            }
#endif
            for (; i < end; i++) buf[i] = gelu_tanh_f32(buf[i]);
}

static inline void x86_bias_gelu_pad(const float *x, const float *bias, float *row_l1, size_t k_src, size_t k_pad) {
            size_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
            const __m256 vc_a  = _mm256_set1_ps(0.044715f);
            const __m256 vs2p2 = _mm256_set1_ps(-1.59576912160573071176f);
            const __m256 vone  = _mm256_set1_ps(1.0f);
            for (; i + 8u <= k_src; i += 8u) {
                __m256 vx = _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(bias + i));
                __m256 x2 = _mm256_mul_ps(vx, vx);
                __m256 u2 = _mm256_mul_ps(vs2p2, _mm256_mul_ps(vx, _mm256_fmadd_ps(vc_a, x2, vone)));
                _mm256_storeu_ps(row_l1 + i, _mm256_div_ps(vx, _mm256_add_ps(vone, vis_exp256_ps(u2))));
            }
#endif
            for (; i < k_src; i++) row_l1[i] = gelu_tanh_f32(x[i] + bias[i]);
            for (; i < k_pad; i++) row_l1[i] = 0.0f;
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
static inline __m128 vis_hsum4_ps(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m256 h01 = _mm256_hadd_ps(s0, s1), h23 = _mm256_hadd_ps(s2, s3);
    __m256 hall = _mm256_hadd_ps(h01, h23);
    return _mm_add_ps(_mm256_castps256_ps128(hall), _mm256_extractf128_ps(hall, 1));
}

static inline __m128 dot72_4q_f32(const float *q0, const float *q1,
                                  const float *q2, const float *q3,
                                  const float *kj, __m128 vscale) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int d = 0; d < 72; d += 8) {
        __m256 vk = _mm256_loadu_ps(kj + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
    }
    return _mm_mul_ps(vis_hsum4_ps(a0, a1, a2, a3), vscale);
}
#endif
static inline float dot72_f32(const float *a, const float *b) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a +  0), _mm256_loadu_ps(b +  0),
                                _mm256_mul_ps(_mm256_loadu_ps(a +  8), _mm256_loadu_ps(b +  8)));
    __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24)));
    __m256 s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40)));
    __m256 s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56)));
    __m256 sa = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    sa = _mm256_fmadd_ps(_mm256_loadu_ps(a + 64), _mm256_loadu_ps(b + 64), sa);
    return hsum256_ps(sa);
#else
    float s = 0.0f;
    for (int d = 0; d < 72; d++) s += a[d] * b[d];
    return s;
#endif
}
static inline void x86_score_tile(float q_loc[8][72], size_t qn, const float *kh_base, size_t j0, size_t bk, float kq_scale, float s_blk[8][64], float b_max[8]) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
                if (qn == 8u) {
                    const __m128 vsc = _mm_set1_ps(kq_scale);
                    __m128 vm03 = _mm_loadu_ps(b_max + 0);
                    __m128 vm47 = _mm_loadu_ps(b_max + 4);
                    for (size_t j = 0; j < bk; j++) {
                        const float *kj = kh_base + (j0 + j) * 72u;
                        __m128 s03 = dot72_4q_f32(q_loc[0], q_loc[1], q_loc[2], q_loc[3], kj, vsc);
                        __m128 s47 = dot72_4q_f32(q_loc[4], q_loc[5], q_loc[6], q_loc[7], kj, vsc);
                        vm03 = _mm_max_ps(vm03, s03);
                        vm47 = _mm_max_ps(vm47, s47);
                        float t03[4], t47[4];
                        _mm_storeu_ps(t03, s03);
                        _mm_storeu_ps(t47, s47);
                        s_blk[0][j] = t03[0]; s_blk[1][j] = t03[1]; s_blk[2][j] = t03[2]; s_blk[3][j] = t03[3];
                        s_blk[4][j] = t47[0]; s_blk[5][j] = t47[1]; s_blk[6][j] = t47[2]; s_blk[7][j] = t47[3];
                    }
                    _mm_storeu_ps(b_max + 0, vm03);
                    _mm_storeu_ps(b_max + 4, vm47);
                } else
#endif
                {
                    for (size_t j = 0; j < bk; j++) {
                        const float *kj = kh_base + (j0 + j) * 72u;
                        for (size_t r = 0; r < qn; r++) {
                            float sc = dot72_f32(q_loc[r], kj) * kq_scale;
                            s_blk[r][j] = sc;
                            if (sc > b_max[r]) b_max[r] = sc;
                        }
                    }
                }
}

static inline float x86_online_softmax_acc(float *acc, float *scores, const float *vh_base, size_t j0, size_t bk, float m_new, float alpha, float l_prev) {
                    float l_new = l_prev * alpha;

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
                    __m256 valpha = _mm256_set1_ps(alpha);
                    __m256 o0 = _mm256_mul_ps(_mm256_loadu_ps(acc +  0), valpha);
                    __m256 o1 = _mm256_mul_ps(_mm256_loadu_ps(acc +  8), valpha);
                    __m256 o2 = _mm256_mul_ps(_mm256_loadu_ps(acc + 16), valpha);
                    __m256 o3 = _mm256_mul_ps(_mm256_loadu_ps(acc + 24), valpha);
                    __m256 o4 = _mm256_mul_ps(_mm256_loadu_ps(acc + 32), valpha);
                    __m256 o5 = _mm256_mul_ps(_mm256_loadu_ps(acc + 40), valpha);
                    __m256 o6 = _mm256_mul_ps(_mm256_loadu_ps(acc + 48), valpha);
                    __m256 o7 = _mm256_mul_ps(_mm256_loadu_ps(acc + 56), valpha);
                    __m256 o8 = _mm256_mul_ps(_mm256_loadu_ps(acc + 64), valpha);

                    __m256 vm = _mm256_set1_ps(m_new);
                    __m256 vlsum = _mm256_setzero_ps();
                    size_t j = 0;
                    for (; j + 8u <= bk; j += 8u) {
                        __m256 ve = vis_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + j), vm));
                        _mm256_storeu_ps(scores + j, ve);
                        vlsum = _mm256_add_ps(vlsum, ve);
                    }
                    l_new += hsum256_ps(vlsum);
                    for (; j < bk; j++) {
                        float e = expf(scores[j] - m_new);
                        scores[j] = e;
                        l_new += e;
                    }
                    for (j = 0; j < bk; j++) {
                        __m256 vw = _mm256_set1_ps(scores[j]);
                        const float *vj = vh_base + (j0 + j) * 72u;
                        o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj +  0), o0);
                        o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj +  8), o1);
                        o2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 16), o2);
                        o3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 24), o3);
                        o4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 32), o4);
                        o5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 40), o5);
                        o6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 48), o6);
                        o7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 56), o7);
                        o8 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 64), o8);
                    }
                    _mm256_storeu_ps(acc +  0, o0); _mm256_storeu_ps(acc +  8, o1);
                    _mm256_storeu_ps(acc + 16, o2); _mm256_storeu_ps(acc + 24, o3);
                    _mm256_storeu_ps(acc + 32, o4); _mm256_storeu_ps(acc + 40, o5);
                    _mm256_storeu_ps(acc + 48, o6); _mm256_storeu_ps(acc + 56, o7);
                    _mm256_storeu_ps(acc + 64, o8);
#else
                    for (int d = 0; d < 72; d++) acc[d] *= alpha;
                    for (size_t j = 0; j < bk; j++) {
                        float e = expf(scores[j] - m_new);
                        l_new += e;
                        const float *vj = vh_base + (j0 + j) * 72u;
                        for (int d = 0; d < 72; d++) acc[d] += e * vj[d];
                    }
#endif
    return l_new;
}

#define cpu_vit_gelu_range x86_gelu_range
#define cpu_vit_bias_gelu_pad x86_bias_gelu_pad
#define cpu_vit_score_tile x86_score_tile
#define cpu_vit_online_softmax_acc x86_online_softmax_acc
