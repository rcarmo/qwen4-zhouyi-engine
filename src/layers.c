#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "layers.h"
#include "hw_caps.h"
#include "npu_prefill.h"
#include "quant.h"
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#include "quant_sve.h"
#endif
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#include "quant_simd.h"
#define LAYERS_AVX2 __attribute__((target("avx2,f16c,fma")))
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#if defined(__aarch64__)
static inline float dot128_f32_neon(const float *a, const float *b) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i),     vld1q_f32(b + i));
        a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

/* 4x4 register-blocked 128-dim NEON GEMM tile (two 2-row passes of 8x2 = 16 accumulators,
 * preserving exact 2-way `dot128_f32_neon` `a0 + a1` FP32 associativity for 0-ULP parity):
 * computes out_m[j] = dot(s_j, x_m) for m = 0..3, j = 0..3 in L1! */
static inline void wy_gemm_2x4_neon_pass(const float *s0, const float *s1, const float *s2, const float *s3,
                                         const float *x0, const float *x1,
                                         float *out0, float *out1) {
    float32x4_t a00 = vdupq_n_f32(0.0f), b00 = vdupq_n_f32(0.0f);
    float32x4_t a01 = vdupq_n_f32(0.0f), b01 = vdupq_n_f32(0.0f);
    float32x4_t a02 = vdupq_n_f32(0.0f), b02 = vdupq_n_f32(0.0f);
    float32x4_t a03 = vdupq_n_f32(0.0f), b03 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), b10 = vdupq_n_f32(0.0f);
    float32x4_t a11 = vdupq_n_f32(0.0f), b11 = vdupq_n_f32(0.0f);
    float32x4_t a12 = vdupq_n_f32(0.0f), b12 = vdupq_n_f32(0.0f);
    float32x4_t a13 = vdupq_n_f32(0.0f), b13 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 8) {
        float32x4_t s0a = vld1q_f32(s0 + i), s0b = vld1q_f32(s0 + i + 4);
        float32x4_t s1a = vld1q_f32(s1 + i), s1b = vld1q_f32(s1 + i + 4);
        float32x4_t s2a = vld1q_f32(s2 + i), s2b = vld1q_f32(s2 + i + 4);
        float32x4_t s3a = vld1q_f32(s3 + i), s3b = vld1q_f32(s3 + i + 4);
        float32x4_t x0a = vld1q_f32(x0 + i), x0b = vld1q_f32(x0 + i + 4);
        float32x4_t x1a = vld1q_f32(x1 + i), x1b = vld1q_f32(x1 + i + 4);
        a00 = vfmaq_f32(a00, s0a, x0a); b00 = vfmaq_f32(b00, s0b, x0b);
        a01 = vfmaq_f32(a01, s1a, x0a); b01 = vfmaq_f32(b01, s1b, x0b);
        a02 = vfmaq_f32(a02, s2a, x0a); b02 = vfmaq_f32(b02, s2b, x0b);
        a03 = vfmaq_f32(a03, s3a, x0a); b03 = vfmaq_f32(b03, s3b, x0b);
        a10 = vfmaq_f32(a10, s0a, x1a); b10 = vfmaq_f32(b10, s0b, x1b);
        a11 = vfmaq_f32(a11, s1a, x1a); b11 = vfmaq_f32(b11, s1b, x1b);
        a12 = vfmaq_f32(a12, s2a, x1a); b12 = vfmaq_f32(b12, s2b, x1b);
        a13 = vfmaq_f32(a13, s3a, x1a); b13 = vfmaq_f32(b13, s3b, x1b);
    }
    float32x4_t r0 = { vaddvq_f32(vaddq_f32(a00, b00)), vaddvq_f32(vaddq_f32(a01, b01)),
                       vaddvq_f32(vaddq_f32(a02, b02)), vaddvq_f32(vaddq_f32(a03, b03)) };
    float32x4_t r1 = { vaddvq_f32(vaddq_f32(a10, b10)), vaddvq_f32(vaddq_f32(a11, b11)),
                       vaddvq_f32(vaddq_f32(a12, b12)), vaddvq_f32(vaddq_f32(a13, b13)) };
    vst1q_f32(out0, r0);
    vst1q_f32(out1, r1);
}

static inline void wy_gemm_4x4_neon(const float *s0, const float *s1, const float *s2, const float *s3,
                                    const float *x0, const float *x1, const float *x2, const float *x3,
                                    float *out0, float *out1, float *out2, float *out3) {
    wy_gemm_2x4_neon_pass(s0, s1, s2, s3, x0, x1, out0, out1);
    wy_gemm_2x4_neon_pass(s0, s1, s2, s3, x2, x3, out2, out3);
}

#if defined(__ARM_FP16_FORMAT_IEEE)
/* 8-query-token (64 query heads = 8 tokens x 8 GQA heads) x 16-key L1d-resident Flash-GQA
 * on Cortex-A720 NEON + IEEE FP16 (`pos < 2,048`): keeps 16 KiB `kv_tile[16][256]` in 64 KiB L1d,
 * cuts KV DRAM reads & FP16->FP32 conversions 8x, and vectorizes exp/sigmoid! */
static void qsa_flash8_gqa_neon(const float *qfull, size_t qn,
                                const uint16_t *k_base, const uint16_t *v_base,
                                float *attnflat, size_t nout,
                                int pos_offset, int t0, int nt, int kh, float scale) {
    const int nq = nt * 8;
    const int max_pos = pos_offset + t0 + nt - 1;
    const size_t kh_off = (size_t) kh * QWEN4_ATTN_HEAD_DIM;

    const float *q_ptrs[64];
    int q_pos[64];
    for (int qt = 0; qt < nt; qt++) {
        const float *qr = qfull + (size_t)(t0 + qt) * qn + (size_t)(kh * 8) * 512u;
        for (int g = 0; g < 8; g++) {
            q_ptrs[qt * 8 + g] = qr + (size_t) g * 512u;
            q_pos[qt * 8 + g]  = pos_offset + t0 + qt;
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
    memset(o_acc, 0, (size_t) nq * QWEN4_ATTN_HEAD_DIM * sizeof(float));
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
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                        float32x4_t vqa = vld1q_f32(qa + d), vqb = vld1q_f32(qb + d);
                        float32x4_t vk0 = vld1q_f32(kj0 + d), vk1 = vld1q_f32(kj1 + d);
                        float32x4_t vk2 = vld1q_f32(kj2 + d), vk3 = vld1q_f32(kj3 + d);
                        c00 = vfmaq_f32(c00, vqa, vk0); c01 = vfmaq_f32(c01, vqa, vk1);
                        c02 = vfmaq_f32(c02, vqa, vk2); c03 = vfmaq_f32(c03, vqa, vk3);
                        c10 = vfmaq_f32(c10, vqb, vk0); c11 = vfmaq_f32(c11, vqb, vk1);
                        c12 = vfmaq_f32(c12, vqb, vk2); c13 = vfmaq_f32(c13, vqb, vk3);
                    }
                    float32x4_t ra = { vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03) };
                    float32x4_t rb = { vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13) };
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
                memset(s_tile[r], 0, (size_t) bk * sizeof(float));
                continue;
            }
            float tmax = s_tile[r][0];
            for (int j = 1; j < vlen; j++) if (s_tile[r][j] > tmax) tmax = s_tile[r][j];
            float m_old = m_max[r];
            float m_new = tmax > m_old ? tmax : m_old;
            if (m_old > -1e30f && m_new > m_old) {
                float alpha = expf(m_old - m_new);
                float32x4_t va = vdupq_n_f32(alpha);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
                    vst1q_f32(o_acc[r] + d +  0, vmulq_f32(vld1q_f32(o_acc[r] + d +  0), va));
                    vst1q_f32(o_acc[r] + d +  4, vmulq_f32(vld1q_f32(o_acc[r] + d +  4), va));
                    vst1q_f32(o_acc[r] + d +  8, vmulq_f32(vld1q_f32(o_acc[r] + d +  8), va));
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
                    a00 = vfmaq_n_f32(a00, v0, p0[j]); a01 = vfmaq_n_f32(a01, v1, p0[j]);
                    a10 = vfmaq_n_f32(a10, v0, p1[j]); a11 = vfmaq_n_f32(a11, v1, p1[j]);
                    a20 = vfmaq_n_f32(a20, v0, p2[j]); a21 = vfmaq_n_f32(a21, v1, p2[j]);
                    a30 = vfmaq_n_f32(a30, v0, p3[j]); a31 = vfmaq_n_f32(a31, v1, p3[j]);
                }
                vst1q_f32(o_acc[r + 0] + d + 0, a00); vst1q_f32(o_acc[r + 0] + d + 4, a01);
                vst1q_f32(o_acc[r + 1] + d + 0, a10); vst1q_f32(o_acc[r + 1] + d + 4, a11);
                vst1q_f32(o_acc[r + 2] + d + 0, a20); vst1q_f32(o_acc[r + 2] + d + 4, a21);
                vst1q_f32(o_acc[r + 3] + d + 0, a30); vst1q_f32(o_acc[r + 3] + d + 4, a31);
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
            float *dst = out_flat + (size_t) h * QWEN4_ATTN_HEAD_DIM;
            float sig_g[QWEN4_ATTN_HEAD_DIM];
            cix_sigmoid_vec_neon(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                vst1q_f32(dst + d, vmulq_f32(vmulq_f32(vld1q_f32(o_acc[r] + d), vinv),
                                             vld1q_f32(sig_g + d)));
            }
        }
    }
}
#endif
#endif

#if defined(__x86_64__)
static LAYERS_AVX2 inline float hsum256_ps(__m256 v) {
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}

/* Simultaneous 4-vector horizontal reduction with ZERO microcoded vhaddps instructions,
 * preserving exact `((a+b)+(c+d))` pairwise rounding order of `hsum256_ps` (0-ULP bit-exact)! */
static LAYERS_AVX2 inline __m128 hsum4x256_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(v0), _mm256_extractf128_ps(v0, 1));
    __m128 l1 = _mm_add_ps(_mm256_castps256_ps128(v1), _mm256_extractf128_ps(v1, 1));
    __m128 l2 = _mm_add_ps(_mm256_castps256_ps128(v2), _mm256_extractf128_ps(v2, 1));
    __m128 l3 = _mm_add_ps(_mm256_castps256_ps128(v3), _mm256_extractf128_ps(v3, 1));
    __m128 t0 = _mm_unpacklo_ps(l0, l1);
    __m128 t1 = _mm_unpacklo_ps(l2, l3);
    __m128 t2 = _mm_unpackhi_ps(l0, l1);
    __m128 t3 = _mm_unpackhi_ps(l2, l3);
    __m128 c0 = _mm_movelh_ps(t0, t1);
    __m128 c1 = _mm_movehl_ps(t1, t0);
    __m128 c2 = _mm_movelh_ps(t2, t3);
    __m128 c3 = _mm_movehl_ps(t3, t2);
    return _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3));
}

static LAYERS_AVX2 inline __m256 layers_exp256_ps(__m256 x) {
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
    __m256 r  = _mm256_fnmadd_ps(fx, c2, _mm256_fnmadd_ps(fx, c1, x));
    __m256 y  = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
    return _mm256_andnot_ps(_mm256_cmp_ps(orig, x_lo, _CMP_LT_OQ), y);
}

static LAYERS_AVX2 inline void rms_norm_128_x86(float *x, const float *gamma, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i + 0);
        __m256 v1 = _mm256_loadu_ps(x + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(s0, s1)) * (1.0f / 128.0f) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < 128; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv),
                                              _mm256_loadu_ps(gamma + i)));
    }
}

static LAYERS_AVX2 inline void rms_norm_256_x86(float *x, const float *gamma, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i +  0), v1 = _mm256_loadu_ps(x + i +  8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16), v3 = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0); s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2); s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3))) * (1.0f / 256.0f) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < 256; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv),
                                              _mm256_loadu_ps(gamma + i)));
    }
}

static LAYERS_AVX2 inline int scale_check_2048_x86(float *y, float g) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    __m256 vg = _mm256_set1_ps(g);
    for (int d = 0; d < QWEN4_N_EMBD; d += 16) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(y + d + 0), vg);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(y + d + 8), vg);
        _mm256_storeu_ps(y + d + 0, v0);
        _mm256_storeu_ps(y + d + 8, v1);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}

static LAYERS_AVX2 inline void mul512_inplace_x86(float *a, const float *b) {
    for (int d = 0; d < QWEN4_FFN_EXP; d += 16) {
        _mm256_storeu_ps(a + d + 0, _mm256_mul_ps(_mm256_loadu_ps(a + d + 0), _mm256_loadu_ps(b + d + 0)));
        _mm256_storeu_ps(a + d + 8, _mm256_mul_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8)));
    }
}

static LAYERS_AVX2 inline void mul128_inplace_x86(float *a, const float *b) {
    for (int i = 0; i < 128; i += 16) {
        _mm256_storeu_ps(a + i + 0, _mm256_mul_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0)));
        _mm256_storeu_ps(a + i + 8, _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8)));
    }
}

static LAYERS_AVX2 inline void ssm_gates_betas_32_x86(const float *ba_t, const float *dt_bias,
                                                      const float *ssm_a, float *betas_t,
                                                      float *gates_t, qwen4_vec_act_fn sig_fn) {
    sig_fn(betas_t, ba_t, QWEN4_SSM_V_HEADS);
    float sp[QWEN4_SSM_V_HEADS];
    for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
        float x = ba_t[QWEN4_SSM_V_HEADS + h] + dt_bias[h];
        sp[h] = x > 20.0f ? x : log1pf(expf(x));
    }
    for (int h = 0; h < QWEN4_SSM_V_HEADS; h += 8) {
        __m256 va = _mm256_loadu_ps(ssm_a + h);
        __m256 vs = _mm256_loadu_ps(sp + h);
        _mm256_storeu_ps(gates_t + h, layers_exp256_ps(_mm256_mul_ps(va, vs)));
    }
}

static LAYERS_AVX2 inline float qsa_exp_sum_scale_x86(float *row, int n, float max_val) {
    __m256 vm = _mm256_set1_ps(max_val);
    __m256 vs = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < n; j += 8) {
        __m256 e = layers_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(row + j), vm));
        _mm256_storeu_ps(row + j, e);
        vs = _mm256_add_ps(vs, e);
    }
    float denom = hsum256_ps(vs);
    for (; j < n; j++) {
        float e = expf(row[j] - max_val);
        row[j] = e;
        denom += e;
    }
    return denom;
}

static LAYERS_AVX2 inline void qsa_mul256_x86(float *dst, const float *a, const float *b) {
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
        _mm256_storeu_ps(dst + d + 0, _mm256_mul_ps(_mm256_loadu_ps(a + d + 0), _mm256_loadu_ps(b + d + 0)));
        _mm256_storeu_ps(dst + d + 8, _mm256_mul_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8)));
    }
}

/* The vector reduction reorders additions. Keep the reference order for
 * ordinary CIX inference, including snapshots and speculative replay. */
static inline int gdn_fast_recurrence_x86(void) {
    return qwen4_compact_hc_enabled() && qwen4_x86_get_kernels()->has_avx2;
}

static LAYERS_AVX2 inline float gdn_scale_dot_cow_x86(float *dst_row, const float *src_row,
                                                      const float *other, float scale) {
    __m256 vs = _mm256_set1_ps(scale);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i +  0), vs);
        __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i +  8), vs);
        __m256 v2 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 16), vs);
        __m256 v3 = _mm256_mul_ps(_mm256_loadu_ps(src_row + i + 24), vs);
        _mm256_storeu_ps(dst_row + i +  0, v0);
        _mm256_storeu_ps(dst_row + i +  8, v1);
        _mm256_storeu_ps(dst_row + i + 16, v2);
        _mm256_storeu_ps(dst_row + i + 24, v3);
        a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(other + i +  0), a0);
        a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(other + i +  8), a1);
        a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(other + i + 16), a2);
        a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(other + i + 24), a3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static LAYERS_AVX2 inline float gdn_mad_dot_x86(float *row, const float *other, float scale,
                                                const float *query) {
    __m256 vs = _mm256_set1_ps(scale);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        __m256 v0 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i +  0), vs, _mm256_loadu_ps(row + i +  0));
        __m256 v1 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i +  8), vs, _mm256_loadu_ps(row + i +  8));
        __m256 v2 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 16), vs, _mm256_loadu_ps(row + i + 16));
        __m256 v3 = _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 24), vs, _mm256_loadu_ps(row + i + 24));
        _mm256_storeu_ps(row + i +  0, v0);
        _mm256_storeu_ps(row + i +  8, v1);
        _mm256_storeu_ps(row + i + 16, v2);
        _mm256_storeu_ps(row + i + 24, v3);
        a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(query + i +  0), a0);
        a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(query + i +  8), a1);
        a2 = _mm256_fmadd_ps(v2, _mm256_loadu_ps(query + i + 16), a2);
        a3 = _mm256_fmadd_ps(v3, _mm256_loadu_ps(query + i + 24), a3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

static LAYERS_AVX2 inline float dot128_f32_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0), _mm256_loadu_ps(b + i + 0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(b + i + 8), _mm256_loadu_ps(a + i + 8), s1);
    }
    return hsum256_ps(_mm256_add_ps(s0, s1));
}

/* Exact IEEE-754 left-to-right `((w0*s0 + w1*s1) + w2*s2) + w3*s3` 128-channel causal conv1d */
static LAYERS_AVX2 inline void ssm_conv1d_128_x86(float *dst,
                                                  const float *s0, const float *s1,
                                                  const float *s2, const float *s3,
                                                  const float *w0, const float *w1,
                                                  const float *w2, const float *w3) {
    for (int d = 0; d < 128; d += 8) {
        __m256 p0 = _mm256_mul_ps(_mm256_loadu_ps(w0 + d), _mm256_loadu_ps(s0 + d));
        __m256 p1 = _mm256_mul_ps(_mm256_loadu_ps(w1 + d), _mm256_loadu_ps(s1 + d));
        __m256 p2 = _mm256_mul_ps(_mm256_loadu_ps(w2 + d), _mm256_loadu_ps(s2 + d));
        __m256 p3 = _mm256_mul_ps(_mm256_loadu_ps(w3 + d), _mm256_loadu_ps(s3 + d));
        _mm256_storeu_ps(dst + d, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), p2), p3));
    }
}

static LAYERS_AVX2 inline void ple_conv1d_8192_x86(float *dst,
                                                   const float *s0, const float *s1,
                                                   const float *s2, const float *s3,
                                                   const float *w0, const float *w1,
                                                   const float *w2, const float *w3) {
    for (int c = 0; c < QWEN4_HC_DIM; c += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(w0 + c), _mm256_loadu_ps(s0 + c));
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), _mm256_loadu_ps(s1 + c), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), _mm256_loadu_ps(s2 + c), acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), _mm256_loadu_ps(s3 + c), acc);
        _mm256_storeu_ps(dst + c, acc);
    }
}

static LAYERS_AVX2 inline void ssm_l2norm_128_x86(float *dst, float eps) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < 128; d += 16) {
        __m256 v0 = _mm256_loadu_ps(dst + d + 0);
        __m256 v1 = _mm256_loadu_ps(dst + d + 8);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(a0, a1)) + eps);
    __m256 vinv = _mm256_set1_ps(inv);
    for (int d = 0; d < 128; d += 8) {
        _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vinv));
    }
}

static LAYERS_AVX2 inline float sum_sq_2048_x86(const float *x) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        __m256 v0 = _mm256_loadu_ps(x + i +  0);
        __m256 v1 = _mm256_loadu_ps(x + i +  8);
        __m256 v2 = _mm256_loadu_ps(x + i + 16);
        __m256 v3 = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static LAYERS_AVX2 inline float dot2048_f32_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    return hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}

static LAYERS_AVX2 inline void gdn_stream128_x86(float *dst, const float *src) {
    for (int i = 0; i < 128; i += 32) {
        _mm256_stream_ps(dst + i +  0, _mm256_load_ps(src + i +  0));
        _mm256_stream_ps(dst + i +  8, _mm256_load_ps(src + i +  8));
        _mm256_stream_ps(dst + i + 16, _mm256_load_ps(src + i + 16));
        _mm256_stream_ps(dst + i + 24, _mm256_load_ps(src + i + 24));
    }
}

/* Spill-free 2-pass (2x4 + 2x4) WY GEMM: uses <=14 of 16 YMM registers (eliminates 8-YMM stack spill!)
 * while preserving `hsum256_ps` reduction order for exact `vllm#75424` WY-vs-sequential parity! */
static LAYERS_AVX2 inline void wy_gemm_4x4_x86(const float *s0, const float *s1, const float *s2, const float *s3,
                                               const float *k0, const float *k1, const float *k2, const float *k3,
                                               float *out_r0, float *out_r1, float *out_r2, float *out_r3) {
    {
        __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            __m256 sv0 = _mm256_loadu_ps(s0 + i), sv1 = _mm256_loadu_ps(s1 + i);
            __m256 sv2 = _mm256_loadu_ps(s2 + i), sv3 = _mm256_loadu_ps(s3 + i);
            __m256 kv0 = _mm256_loadu_ps(k0 + i), kv1 = _mm256_loadu_ps(k1 + i);
            c00 = _mm256_fmadd_ps(sv0, kv0, c00); c01 = _mm256_fmadd_ps(sv1, kv0, c01);
            c02 = _mm256_fmadd_ps(sv2, kv0, c02); c03 = _mm256_fmadd_ps(sv3, kv0, c03);
            c10 = _mm256_fmadd_ps(sv0, kv1, c10); c11 = _mm256_fmadd_ps(sv1, kv1, c11);
            c12 = _mm256_fmadd_ps(sv2, kv1, c12); c13 = _mm256_fmadd_ps(sv3, kv1, c13);
        }
        _mm_storeu_ps(out_r0, hsum4x256_ps(c00, c01, c02, c03));
        _mm_storeu_ps(out_r1, hsum4x256_ps(c10, c11, c12, c13));
    }
    {
        __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8) {
            __m256 sv0 = _mm256_loadu_ps(s0 + i), sv1 = _mm256_loadu_ps(s1 + i);
            __m256 sv2 = _mm256_loadu_ps(s2 + i), sv3 = _mm256_loadu_ps(s3 + i);
            __m256 kv2 = _mm256_loadu_ps(k2 + i), kv3 = _mm256_loadu_ps(k3 + i);
            c20 = _mm256_fmadd_ps(sv0, kv2, c20); c21 = _mm256_fmadd_ps(sv1, kv2, c21);
            c22 = _mm256_fmadd_ps(sv2, kv2, c22); c23 = _mm256_fmadd_ps(sv3, kv2, c23);
            c30 = _mm256_fmadd_ps(sv0, kv3, c30); c31 = _mm256_fmadd_ps(sv1, kv3, c31);
            c32 = _mm256_fmadd_ps(sv2, kv3, c32); c33 = _mm256_fmadd_ps(sv3, kv3, c33);
        }
        _mm_storeu_ps(out_r2, hsum4x256_ps(c20, c21, c22, c23));
        _mm_storeu_ps(out_r3, hsum4x256_ps(c30, c31, c32, c33));
    }
}

static LAYERS_AVX2 inline void wy_rank_b_update_x86(float *h_work, const float *s_prev,
                                                    const float K_blk[64][128], const float Delta[64][128],
                                                    int B, int j, float eg_end) {
    __m256 veg = _mm256_set1_ps(eg_end);
    for (int i = 0; i < 128; i += 16) {
        __m256 s00 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 0) * 128u + i + 0));
        __m256 s01 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 0) * 128u + i + 8));
        __m256 s10 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 1) * 128u + i + 0));
        __m256 s11 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 1) * 128u + i + 8));
        __m256 s20 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 2) * 128u + i + 0));
        __m256 s21 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 2) * 128u + i + 8));
        __m256 s30 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 3) * 128u + i + 0));
        __m256 s31 = _mm256_mul_ps(veg, _mm256_loadu_ps(s_prev + (size_t)(j + 3) * 128u + i + 8));
        for (int r = 0; r < B; r++) {
            __m256 k0 = _mm256_loadu_ps(K_blk[r] + i + 0), k1 = _mm256_loadu_ps(K_blk[r] + i + 8);
            __m256 d0 = _mm256_set1_ps(Delta[r][j + 0]), d1 = _mm256_set1_ps(Delta[r][j + 1]);
            __m256 d2 = _mm256_set1_ps(Delta[r][j + 2]), d3 = _mm256_set1_ps(Delta[r][j + 3]);
            s00 = _mm256_fmadd_ps(k0, d0, s00); s01 = _mm256_fmadd_ps(k1, d0, s01);
            s10 = _mm256_fmadd_ps(k0, d1, s10); s11 = _mm256_fmadd_ps(k1, d1, s11);
            s20 = _mm256_fmadd_ps(k0, d2, s20); s21 = _mm256_fmadd_ps(k1, d2, s21);
            s30 = _mm256_fmadd_ps(k0, d3, s30); s31 = _mm256_fmadd_ps(k1, d3, s31);
        }
        _mm256_storeu_ps(h_work + (size_t)(j + 0) * 128u + i + 0, s00);
        _mm256_storeu_ps(h_work + (size_t)(j + 0) * 128u + i + 8, s01);
        _mm256_storeu_ps(h_work + (size_t)(j + 1) * 128u + i + 0, s10);
        _mm256_storeu_ps(h_work + (size_t)(j + 1) * 128u + i + 8, s11);
        _mm256_storeu_ps(h_work + (size_t)(j + 2) * 128u + i + 0, s20);
        _mm256_storeu_ps(h_work + (size_t)(j + 2) * 128u + i + 8, s21);
        _mm256_storeu_ps(h_work + (size_t)(j + 3) * 128u + i + 0, s30);
        _mm256_storeu_ps(h_work + (size_t)(j + 3) * 128u + i + 8, s31);
    }
}

static LAYERS_AVX2 inline void kv_store_512_x86(uint16_t *dst, const float *src) {
    for (int d = 0; d < QWEN4_ATTN_KV_WIDTH; d += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(dst + d), h);
    }
}

static LAYERS_AVX2 inline float qsa_dot_256_f16_x86(const float *q, const uint16_t *k) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
        __m256 kv0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 0)));
        __m256 kv1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d + 8)));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 0), kv0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + d + 8), kv1, a1);
    }
    return hsum256_ps(_mm256_add_ps(a0, a1));
}

static LAYERS_AVX2 inline void qsa_dot8_256_f16_x86(const float *qg, const uint16_t *k, float scale, float out8[8]) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps(), s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + d)));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 0 * 512 + d), kv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 1 * 512 + d), kv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 2 * 512 + d), kv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 3 * 512 + d), kv, s3);
        s4 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 4 * 512 + d), kv, s4);
        s5 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 5 * 512 + d), kv, s5);
        s6 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 6 * 512 + d), kv, s6);
        s7 = _mm256_fmadd_ps(_mm256_loadu_ps(qg + 7 * 512 + d), kv, s7);
    }
    __m128 vsc = _mm_set1_ps(scale);
    _mm_storeu_ps(out8 + 0, _mm_mul_ps(hsum4x256_ps(s0, s1, s2, s3), vsc));
    _mm_storeu_ps(out8 + 4, _mm_mul_ps(hsum4x256_ps(s4, s5, s6, s7), vsc));
}

static LAYERS_AVX2 inline void gdn_mad_only_x86(float *row, const float *other, float scale) {
    __m256 vs = _mm256_set1_ps(scale);
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
        _mm256_storeu_ps(row + i +  0, _mm256_fmadd_ps(_mm256_loadu_ps(other + i +  0), vs, _mm256_loadu_ps(row + i +  0)));
        _mm256_storeu_ps(row + i +  8, _mm256_fmadd_ps(_mm256_loadu_ps(other + i +  8), vs, _mm256_loadu_ps(row + i +  8)));
        _mm256_storeu_ps(row + i + 16, _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 16), vs, _mm256_loadu_ps(row + i + 16)));
        _mm256_storeu_ps(row + i + 24, _mm256_fmadd_ps(_mm256_loadu_ps(other + i + 24), vs, _mm256_loadu_ps(row + i + 24)));
    }
}

static LAYERS_AVX2 inline void wy_delta_row_x86(float Delta[64][128], const float *v_row, const float *p_row,
                                                const float *l_row, int b, float bt, float eg) {
    __m256 vbt = _mm256_set1_ps(bt), veg = _mm256_set1_ps(eg);
    for (int j = 0; j < 128; j += 64) {
        __m256 d0 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j +  0), _mm256_loadu_ps(v_row + j +  0)));
        __m256 d1 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j +  8), _mm256_loadu_ps(v_row + j +  8)));
        __m256 d2 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 16), _mm256_loadu_ps(v_row + j + 16)));
        __m256 d3 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 24), _mm256_loadu_ps(v_row + j + 24)));
        __m256 d4 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 32), _mm256_loadu_ps(v_row + j + 32)));
        __m256 d5 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 40), _mm256_loadu_ps(v_row + j + 40)));
        __m256 d6 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 48), _mm256_loadu_ps(v_row + j + 48)));
        __m256 d7 = _mm256_mul_ps(vbt, _mm256_fnmadd_ps(veg, _mm256_loadu_ps(p_row + j + 56), _mm256_loadu_ps(v_row + j + 56)));
        for (int r = 0; r < b; r++) {
            __m256 vlr = _mm256_set1_ps(l_row[r]);
            const float *dr = Delta[r] + j;
            d0 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr +  0), vlr, d0);
            d1 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr +  8), vlr, d1);
            d2 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 16), vlr, d2);
            d3 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 24), vlr, d3);
            d4 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 32), vlr, d4);
            d5 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 40), vlr, d5);
            d6 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 48), vlr, d6);
            d7 = _mm256_fnmadd_ps(_mm256_loadu_ps(dr + 56), vlr, d7);
        }
        _mm256_storeu_ps(Delta[b] + j +  0, d0); _mm256_storeu_ps(Delta[b] + j +  8, d1);
        _mm256_storeu_ps(Delta[b] + j + 16, d2); _mm256_storeu_ps(Delta[b] + j + 24, d3);
        _mm256_storeu_ps(Delta[b] + j + 32, d4); _mm256_storeu_ps(Delta[b] + j + 40, d5);
        _mm256_storeu_ps(Delta[b] + j + 48, d6); _mm256_storeu_ps(Delta[b] + j + 56, d7);
    }
}

static LAYERS_AVX2 inline void wy_core_row_x86(float *core_ht, const float *p_row,
                                               const float Delta[64][128], const float *m_row,
                                               int b, float eg, float inv_sqrt_dim) {
    __m256 veg = _mm256_set1_ps(eg), vis = _mm256_set1_ps(inv_sqrt_dim);
    for (int j = 0; j < 128; j += 64) {
        __m256 o0 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j +  0));
        __m256 o1 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j +  8));
        __m256 o2 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 16));
        __m256 o3 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 24));
        __m256 o4 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 32));
        __m256 o5 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 40));
        __m256 o6 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 48));
        __m256 o7 = _mm256_mul_ps(veg, _mm256_loadu_ps(p_row + j + 56));
        for (int r = 0; r <= b; r++) {
            __m256 vmr = _mm256_set1_ps(m_row[r]);
            const float *dr = Delta[r] + j;
            o0 = _mm256_fmadd_ps(_mm256_loadu_ps(dr +  0), vmr, o0);
            o1 = _mm256_fmadd_ps(_mm256_loadu_ps(dr +  8), vmr, o1);
            o2 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 16), vmr, o2);
            o3 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 24), vmr, o3);
            o4 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 32), vmr, o4);
            o5 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 40), vmr, o5);
            o6 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 48), vmr, o6);
            o7 = _mm256_fmadd_ps(_mm256_loadu_ps(dr + 56), vmr, o7);
        }
        _mm256_storeu_ps(core_ht + j +  0, _mm256_mul_ps(o0, vis));
        _mm256_storeu_ps(core_ht + j +  8, _mm256_mul_ps(o1, vis));
        _mm256_storeu_ps(core_ht + j + 16, _mm256_mul_ps(o2, vis));
        _mm256_storeu_ps(core_ht + j + 24, _mm256_mul_ps(o3, vis));
        _mm256_storeu_ps(core_ht + j + 32, _mm256_mul_ps(o4, vis));
        _mm256_storeu_ps(core_ht + j + 40, _mm256_mul_ps(o5, vis));
        _mm256_storeu_ps(core_ht + j + 48, _mm256_mul_ps(o6, vis));
        _mm256_storeu_ps(core_ht + j + 56, _mm256_mul_ps(o7, vis));
    }
}

static LAYERS_AVX2 inline void wy_scale_delta_128_x86(float *row, float ds) {
    __m256 vds = _mm256_set1_ps(ds);
    for (int j = 0; j < 128; j += 32) {
        _mm256_storeu_ps(row + j +  0, _mm256_mul_ps(_mm256_loadu_ps(row + j +  0), vds));
        _mm256_storeu_ps(row + j +  8, _mm256_mul_ps(_mm256_loadu_ps(row + j +  8), vds));
        _mm256_storeu_ps(row + j + 16, _mm256_mul_ps(_mm256_loadu_ps(row + j + 16), vds));
        _mm256_storeu_ps(row + j + 24, _mm256_mul_ps(_mm256_loadu_ps(row + j + 24), vds));
    }
}

static LAYERS_AVX2 inline void rope_apply_tables_32_x86(float *x, const float cos_tab[32],
                                                        const float sin_tab[32]) {
    for (int i = 0; i < 32; i += 8) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + 32 + i);
        __m256 vc = _mm256_loadu_ps(cos_tab + i);
        __m256 vs = _mm256_loadu_ps(sin_tab + i);
        _mm256_storeu_ps(x + i,      _mm256_sub_ps(_mm256_mul_ps(x0, vc), _mm256_mul_ps(x1, vs)));
        _mm256_storeu_ps(x + 32 + i, _mm256_add_ps(_mm256_mul_ps(x0, vs), _mm256_mul_ps(x1, vc)));
    }
}

static LAYERS_AVX2 inline int hc_combine_tok_x86(const float *b, const float w[4], float *tok_st) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad_b = _mm256_setzero_si256();
    __m256 w0 = _mm256_set1_ps(w[0]), w1 = _mm256_set1_ps(w[1]);
    __m256 w2 = _mm256_set1_ps(w[2]), w3 = _mm256_set1_ps(w[3]);
    float *s0 = tok_st + 0 * QWEN4_N_EMBD, *s1 = tok_st + 1 * QWEN4_N_EMBD;
    float *s2 = tok_st + 2 * QWEN4_N_EMBD, *s3 = tok_st + 3 * QWEN4_N_EMBD;
    for (int i = 0; i < QWEN4_N_EMBD; i += 8) {
        __m256 vb = _mm256_loadu_ps(b + i);
        bad_b = _mm256_or_si256(bad_b, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vb), exp_mask), exp_mask));
        _mm256_storeu_ps(s0 + i, _mm256_add_ps(_mm256_loadu_ps(s0 + i), _mm256_mul_ps(w0, vb)));
        _mm256_storeu_ps(s1 + i, _mm256_add_ps(_mm256_loadu_ps(s1 + i), _mm256_mul_ps(w1, vb)));
        _mm256_storeu_ps(s2 + i, _mm256_add_ps(_mm256_loadu_ps(s2 + i), _mm256_mul_ps(w2, vb)));
        _mm256_storeu_ps(s3 + i, _mm256_add_ps(_mm256_loadu_ps(s3 + i), _mm256_mul_ps(w3, vb)));
    }
    return _mm256_testz_si256(bad_b, bad_b) ? 0 : 1;
}

static LAYERS_AVX2 inline void rms_scale_2048_x86(const float *st, const float *gm, float inv_rms, float *dst) {
    __m256 vinv = _mm256_set1_ps(inv_rms);
    for (int i = 0; i < QWEN4_N_EMBD; i += 16) {
        __m256 x0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 0), vinv), _mm256_loadu_ps(gm + i + 0));
        __m256 x1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 8), vinv), _mm256_loadu_ps(gm + i + 8));
        _mm256_storeu_ps(dst + i + 0, x0);
        _mm256_storeu_ps(dst + i + 8, x1);
    }
}

/* Fused single-pass RMSNorm + SmoothQuant (`onm`) + bit-exact `Q8_0` quantisation over 2,048 floats:
 * eliminates the `2.68 GB/pass` `qsrc[2048]` stack array and 3 extra L1 read/write passes per stream! */
static LAYERS_AVX2 inline void hc_rms_smooth_q8_2048_x86(const float *st, const float *gm,
                                                         const float *onm, float inv_rms,
                                                         float *dst, uint8_t *qdst) {
    const __m256 vinv = _mm256_set1_ps(inv_rms);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half_pred = _mm256_castsi256_ps(_mm256_set1_epi32(0x3effffff));
    for (size_t b = 0; b < 64u; b++) {
        const size_t i = b * 32u;
        __m256 d0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i +  0), vinv), _mm256_loadu_ps(gm + i +  0));
        __m256 d1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i +  8), vinv), _mm256_loadu_ps(gm + i +  8));
        __m256 d2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 16), vinv), _mm256_loadu_ps(gm + i + 16));
        __m256 d3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(st + i + 24), vinv), _mm256_loadu_ps(gm + i + 24));
        _mm256_storeu_ps(dst + i +  0, d0);
        _mm256_storeu_ps(dst + i +  8, d1);
        _mm256_storeu_ps(dst + i + 16, d2);
        _mm256_storeu_ps(dst + i + 24, d3);
        if (onm) {
            d0 = _mm256_mul_ps(d0, _mm256_loadu_ps(onm + i +  0));
            d1 = _mm256_mul_ps(d1, _mm256_loadu_ps(onm + i +  8));
            d2 = _mm256_mul_ps(d2, _mm256_loadu_ps(onm + i + 16));
            d3 = _mm256_mul_ps(d3, _mm256_loadu_ps(onm + i + 24));
        }
        __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, d0), _mm256_andnot_ps(sign_mask, d1));
        __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, d2), _mm256_andnot_ps(sign_mask, d3));
        __m256 mv = _mm256_max_ps(m0, m1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = q4k_f32_to_f16(d);
        memcpy(qdst + b * 34u, &dh, 2);
        __m256 vid = _mm256_set1_ps(id);
#define HC_ROUND_AWAY_8(SV) ({ \
            __m256 sv_ = _mm256_mul_ps((SV), vid); \
            __m256 av_ = _mm256_andnot_ps(sign_mask, sv_); \
            __m256 rv_ = _mm256_or_ps(_mm256_floor_ps(_mm256_add_ps(av_, half_pred)), _mm256_and_ps(sv_, sign_mask)); \
            _mm256_cvttps_epi32(rv_); \
        })
        __m256i q0 = HC_ROUND_AWAY_8(d0), q1 = HC_ROUND_AWAY_8(d1);
        __m256i q2 = HC_ROUND_AWAY_8(d2), q3 = HC_ROUND_AWAY_8(d3);
#undef HC_ROUND_AWAY_8
        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
        __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
        __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
        _mm_storeu_si128((__m128i *)(qdst + b * 34u +  2u), _mm_packs_epi16(p0, p1));
        _mm_storeu_si128((__m128i *)(qdst + b * 34u + 18u), _mm_packs_epi16(p2, p3));
    }
}

static LAYERS_AVX2 inline void hc_up_accum8_x86(float (*acc8)[8], const float *xn_st,
                                                const float *sig8, size_t bt, size_t s, size_t i0) {
    const size_t s_off = s * QWEN4_N_EMBD + i0;
    for (size_t r = 0; r < bt; r++) {
        __m256 xs = _mm256_loadu_ps(xn_st + r * QWEN4_HC_DIM + s_off);
        __m256 sg = _mm256_loadu_ps(sig8 + r * 8u);
        _mm256_storeu_ps(acc8[r], _mm256_fmadd_ps(xs, sg, _mm256_loadu_ps(acc8[r])));
    }
}

static LAYERS_AVX2 inline int hc_up_store8_x86(float *mixed, float (*acc8)[8],
                                               size_t bt, size_t t0, size_t i0, float inv_hc) {
    const __m256 vinv = _mm256_set1_ps(inv_hc);
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    for (size_t r = 0; r < bt; r++) {
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(acc8[r]), vinv);
        _mm256_storeu_ps(mixed + (t0 + r) * QWEN4_N_EMBD + i0, v);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}

static LAYERS_AVX2 inline void gdn_rmsnorm128_sigmoid_x86(float *core_ht, const float *gamma,
                                                          const float *z_h, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int i = 0; i < 128; i += 16) {
        __m256 v0 = _mm256_loadu_ps(core_ht + i + 0);
        __m256 v1 = _mm256_loadu_ps(core_ht + i + 8);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
    }
    float inv = 1.0f / sqrtf(hsum256_ps(_mm256_add_ps(s0, s1)) * (1.0f / 128.0f) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vone = _mm256_set1_ps(1.0f);
    const __m256 nzero = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < 128; i += 8) {
        __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(core_ht + i), vinv), _mm256_loadu_ps(gamma + i));
        __m256 nz = _mm256_xor_ps(_mm256_loadu_ps(z_h + i), nzero);
        __m256 sig = _mm256_div_ps(vone, _mm256_add_ps(vone, layers_exp256_ps(nz)));
        _mm256_storeu_ps(core_ht + i, _mm256_mul_ps(x, sig));
    }
}

static LAYERS_AVX2 inline void wy_decay_l_row_x86(float *D_row, float *L_row,
                                                  const float *gamma_f, const float *KK_row,
                                                  int b, float bt, float gb) {
    const __m256 vgb = _mm256_set1_ps(gb);
    const __m256 vbt = _mm256_set1_ps(bt);
    int r = 0;
    for (; r + 7 < b; r += 8) {
        __m256 dg = _mm256_sub_ps(vgb, _mm256_loadu_ps(gamma_f + r));
        __m256 dec = layers_exp256_ps(dg);
        _mm256_storeu_ps(D_row + r, dec);
        _mm256_storeu_ps(L_row + r, _mm256_mul_ps(_mm256_mul_ps(vbt, dec), _mm256_loadu_ps(KK_row + r)));
    }
    for (; r < b; r++) {
        float dg = gb - gamma_f[r];
        float dec = dg < -88.0f ? 0.0f : expf(dg);
        D_row[r] = dec;
        L_row[r] = bt * dec * KK_row[r];
    }
}

static LAYERS_AVX2 inline void wy_kq_l_row_x86(float *L_row, const float *D_row,
                                               const float *KQ_row, int b) {
    int r = 0;
    for (; r + 7 <= b; r += 8) {
        _mm256_storeu_ps(L_row + r, _mm256_mul_ps(_mm256_loadu_ps(D_row + r), _mm256_loadu_ps(KQ_row + r)));
    }
    for (; r <= b; r++) L_row[r] = D_row[r] * KQ_row[r];
}

static LAYERS_AVX2 inline void qsa_acc8_v_256_f16_x86(const uint16_t *v_base, const int *sel, int j_len,
                                                      int kh, const float *scores, size_t score_stride,
                                                      float out_acc[8][QWEN4_ATTN_HEAD_DIM]) {
    /* Use a 16 KiB V tile alongside the 8 KiB output accumulator. */
    const size_t kh_off = (size_t) kh * QWEN4_ATTN_HEAD_DIM;
    const float *sc0 = scores + 0u * score_stride, *sc1 = scores + 1u * score_stride;
    const float *sc2 = scores + 2u * score_stride, *sc3 = scores + 3u * score_stride;
    const float *sc4 = scores + 4u * score_stride, *sc5 = scores + 5u * score_stride;
    const float *sc6 = scores + 6u * score_stride, *sc7 = scores + 7u * score_stride;
    memset(out_acc, 0, 8u * QWEN4_ATTN_HEAD_DIM * sizeof(float));
    float v_tile[16][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    for (int jb = 0; jb < j_len; jb += 16) {
        const int bk = (jb + 16 <= j_len) ? 16 : (j_len - jb);
        for (int j = 0; j < bk; j++) {
            const uint16_t *vp = v_base + (size_t) sel[jb + j] * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(v_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d))));
            }
        }
        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
            __m256 c0 = _mm256_loadu_ps(out_acc[0] + d), c1 = _mm256_loadu_ps(out_acc[1] + d);
            __m256 c2 = _mm256_loadu_ps(out_acc[2] + d), c3 = _mm256_loadu_ps(out_acc[3] + d);
            __m256 c4 = _mm256_loadu_ps(out_acc[4] + d), c5 = _mm256_loadu_ps(out_acc[5] + d);
            __m256 c6 = _mm256_loadu_ps(out_acc[6] + d), c7 = _mm256_loadu_ps(out_acc[7] + d);
            for (int j = 0; j < bk; j++) {
                __m256 vv = _mm256_load_ps(v_tile[j] + d);
                const int jj = jb + j;
                c0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc0[jj]), c0);
                c1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc1[jj]), c1);
                c2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc2[jj]), c2);
                c3 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc3[jj]), c3);
                c4 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc4[jj]), c4);
                c5 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc5[jj]), c5);
                c6 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc6[jj]), c6);
                c7 = _mm256_fmadd_ps(vv, _mm256_set1_ps(sc7[jj]), c7);
            }
            _mm256_storeu_ps(out_acc[0] + d, c0); _mm256_storeu_ps(out_acc[1] + d, c1);
            _mm256_storeu_ps(out_acc[2] + d, c2); _mm256_storeu_ps(out_acc[3] + d, c3);
            _mm256_storeu_ps(out_acc[4] + d, c4); _mm256_storeu_ps(out_acc[5] + d, c5);
            _mm256_storeu_ps(out_acc[6] + d, c6); _mm256_storeu_ps(out_acc[7] + d, c7);
        }
    }
}

/* 8-query-token (64 query heads = 8 tokens x 8 GQA heads) x 16-key L1d-resident Flash-GQA
 * for contiguous causal prefill (`pos < 2,048`): cuts KV DRAM reads & FP16 conversions 8x,
 * keeps the single 16 KiB `kv_tile[16][256]` 100% inside 32 KiB E-core / 48 KiB P-core L1d,
 * and replaces 221M scalar expf/sigmoid_f32 calls with AVX2! */
static LAYERS_AVX2 void qsa_flash8_gqa_x86(const float *qfull, size_t qn,
                                           const uint16_t *k_base, const uint16_t *v_base,
                                           float *attnflat, size_t nout,
                                           int pos_offset, int t0, int nt, int kh, float scale,
                                           qwen4_vec_act_fn sig_fn) {
    const int nq = nt * 8; /* up to 64 query heads (always multiple of 8 >= 8) */
    const int max_pos = pos_offset + t0 + nt - 1;
    const size_t kh_off = (size_t) kh * QWEN4_ATTN_HEAD_DIM;

    const float *q_ptrs[64];
    int q_pos[64];
    for (int qt = 0; qt < nt; qt++) {
        const float *qr = qfull + (size_t)(t0 + qt) * qn + (size_t)(kh * 8) * 512u;
        for (int g = 0; g < 8; g++) {
            q_ptrs[qt * 8 + g] = qr + (size_t) g * 512u;
            q_pos[qt * 8 + g]  = pos_offset + t0 + qt;
        }
    }

    float m_max[64];
    float l_sum[64];
    float o_acc[64][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32)));
    float kv_tile[16][QWEN4_ATTN_HEAD_DIM] __attribute__((aligned(32))); /* 16 KiB -> 100% L1d! */
    float s_tile[64][16] __attribute__((aligned(32)));                   /*  4 KiB -> 100% L1d! */

    for (int r = 0; r < nq; r++) {
        m_max[r] = -INFINITY;
        l_sum[r] = 0.0f;
    }
    memset(o_acc, 0, (size_t) nq * QWEN4_ATTN_HEAD_DIM * sizeof(float));
    const __m128 vsc4 = _mm_set1_ps(scale);

    for (int k0 = 0; k0 <= max_pos; k0 += 16) {
        const int bk = (k0 + 16 <= max_pos + 1) ? 16 : (max_pos + 1 - k0);
        /* 1. Convert 16 keys (16 KiB) into L1d once for all 64 query heads */
        for (int j = 0; j < bk; j++) {
            const uint16_t *kp = k_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(kv_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kp + d))));
            }
        }

        /* 2. 4x4 register-tiled Q[r..r+3] * K[j..j+3]^T (kv_tile stays 100% in L1d!) */
        for (int r = 0; r < nq; r += 4) {
            const float *qr0 = q_ptrs[r + 0], *qr1 = q_ptrs[r + 1];
            const float *qr2 = q_ptrs[r + 2], *qr3 = q_ptrs[r + 3];
            int j = 0;
            for (; j + 3 < bk; j += 4) {
                const float *kj0 = kv_tile[j + 0], *kj1 = kv_tile[j + 1];
                const float *kj2 = kv_tile[j + 2], *kj3 = kv_tile[j + 3];
                {
                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                        __m256 q0 = _mm256_loadu_ps(qr0 + d), q1 = _mm256_loadu_ps(qr1 + d);
                        __m256 k0v = _mm256_load_ps(kj0 + d), k1v = _mm256_load_ps(kj1 + d);
                        __m256 k2v = _mm256_load_ps(kj2 + d), k3v = _mm256_load_ps(kj3 + d);
                        c00 = _mm256_fmadd_ps(q0, k0v, c00); c01 = _mm256_fmadd_ps(q0, k1v, c01);
                        c02 = _mm256_fmadd_ps(q0, k2v, c02); c03 = _mm256_fmadd_ps(q0, k3v, c03);
                        c10 = _mm256_fmadd_ps(q1, k0v, c10); c11 = _mm256_fmadd_ps(q1, k1v, c11);
                        c12 = _mm256_fmadd_ps(q1, k2v, c12); c13 = _mm256_fmadd_ps(q1, k3v, c13);
                    }
                    _mm_store_ps(&s_tile[r + 0][j], _mm_mul_ps(hsum4x256_ps(c00, c01, c02, c03), vsc4));
                    _mm_store_ps(&s_tile[r + 1][j], _mm_mul_ps(hsum4x256_ps(c10, c11, c12, c13), vsc4));
                }
                {
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps(), c23 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps(), c32 = _mm256_setzero_ps(), c33 = _mm256_setzero_ps();
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                        __m256 q2 = _mm256_loadu_ps(qr2 + d), q3 = _mm256_loadu_ps(qr3 + d);
                        __m256 k0v = _mm256_load_ps(kj0 + d), k1v = _mm256_load_ps(kj1 + d);
                        __m256 k2v = _mm256_load_ps(kj2 + d), k3v = _mm256_load_ps(kj3 + d);
                        c20 = _mm256_fmadd_ps(q2, k0v, c20); c21 = _mm256_fmadd_ps(q2, k1v, c21);
                        c22 = _mm256_fmadd_ps(q2, k2v, c22); c23 = _mm256_fmadd_ps(q2, k3v, c23);
                        c30 = _mm256_fmadd_ps(q3, k0v, c30); c31 = _mm256_fmadd_ps(q3, k1v, c31);
                        c32 = _mm256_fmadd_ps(q3, k2v, c32); c33 = _mm256_fmadd_ps(q3, k3v, c33);
                    }
                    _mm_store_ps(&s_tile[r + 2][j], _mm_mul_ps(hsum4x256_ps(c20, c21, c22, c23), vsc4));
                    _mm_store_ps(&s_tile[r + 3][j], _mm_mul_ps(hsum4x256_ps(c30, c31, c32, c33), vsc4));
                }
            }
            for (; j < bk; j++) {
                const float *kj = kv_tile[j];
                __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                    __m256 kv = _mm256_load_ps(kj + d);
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(qr0 + d), kv, c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(qr1 + d), kv, c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(qr2 + d), kv, c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(qr3 + d), kv, c3);
                }
                float r4[4];
                _mm_storeu_ps(r4, _mm_mul_ps(hsum4x256_ps(c0, c1, c2, c3), vsc4));
                s_tile[r + 0][j] = r4[0]; s_tile[r + 1][j] = r4[1];
                s_tile[r + 2][j] = r4[2]; s_tile[r + 3][j] = r4[3];
            }
        }

        /* 3. Online softmax update with AVX2 exp256_ps */
        for (int r = 0; r < nq; r++) {
            const int vlen = (k0 + bk <= q_pos[r] + 1) ? bk : (q_pos[r] + 1 - k0);
            if (vlen <= 0) {
                memset(s_tile[r], 0, (size_t) bk * sizeof(float));
                continue;
            }
            float tmax = s_tile[r][0];
            for (int j = 1; j < vlen; j++) if (s_tile[r][j] > tmax) tmax = s_tile[r][j];
            float m_old = m_max[r];
            float m_new = tmax > m_old ? tmax : m_old;
            if (m_old > -1e30f && m_new > m_old) {
                float alpha = expf(m_old - m_new);
                __m256 va = _mm256_set1_ps(alpha);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 32) {
                    _mm256_store_ps(o_acc[r] + d +  0, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d +  0), va));
                    _mm256_store_ps(o_acc[r] + d +  8, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d +  8), va));
                    _mm256_store_ps(o_acc[r] + d + 16, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 16), va));
                    _mm256_store_ps(o_acc[r] + d + 24, _mm256_mul_ps(_mm256_load_ps(o_acc[r] + d + 24), va));
                }
                l_sum[r] *= alpha;
            }
            m_max[r] = m_new;
            __m256 vm = _mm256_set1_ps(m_new);
            __m256 vds = _mm256_setzero_ps();
            int j = 0;
            for (; j + 7 < vlen; j += 8) {
                __m256 p = layers_exp256_ps(_mm256_sub_ps(_mm256_load_ps(&s_tile[r][j]), vm));
                _mm256_store_ps(&s_tile[r][j], p);
                vds = _mm256_add_ps(vds, p);
            }
            float psum = hsum256_ps(vds);
            for (; j < vlen; j++) {
                float p = expf(s_tile[r][j] - m_new);
                s_tile[r][j] = p;
                psum += p;
            }
            for (; j < bk; j++) s_tile[r][j] = 0.0f;
            l_sum[r] += psum;
        }

        /* 4. Reuse `kv_tile` (16 KiB in L1d!) for V[k0..k0+bk-1] and accumulate O_acc */
        for (int j = 0; j < bk; j++) {
            const uint16_t *vp = v_base + (size_t)(k0 + j) * QWEN4_ATTN_KV_WIDTH + kh_off;
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                _mm256_store_ps(kv_tile[j] + d, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vp + d))));
            }
        }
        for (int r = 0; r < nq; r += 4) {
            const float *p0 = s_tile[r + 0], *p1 = s_tile[r + 1];
            const float *p2 = s_tile[r + 2], *p3 = s_tile[r + 3];
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
                __m256 a00 = _mm256_load_ps(o_acc[r + 0] + d + 0), a01 = _mm256_load_ps(o_acc[r + 0] + d + 8);
                __m256 a10 = _mm256_load_ps(o_acc[r + 1] + d + 0), a11 = _mm256_load_ps(o_acc[r + 1] + d + 8);
                __m256 a20 = _mm256_load_ps(o_acc[r + 2] + d + 0), a21 = _mm256_load_ps(o_acc[r + 2] + d + 8);
                __m256 a30 = _mm256_load_ps(o_acc[r + 3] + d + 0), a31 = _mm256_load_ps(o_acc[r + 3] + d + 8);
                for (int j = 0; j < bk; j++) {
                    __m256 v0 = _mm256_load_ps(kv_tile[j] + d + 0), v1 = _mm256_load_ps(kv_tile[j] + d + 8);
                    __m256 w0 = _mm256_set1_ps(p0[j]), w1 = _mm256_set1_ps(p1[j]);
                    __m256 w2 = _mm256_set1_ps(p2[j]), w3 = _mm256_set1_ps(p3[j]);
                    a00 = _mm256_fmadd_ps(v0, w0, a00); a01 = _mm256_fmadd_ps(v1, w0, a01);
                    a10 = _mm256_fmadd_ps(v0, w1, a10); a11 = _mm256_fmadd_ps(v1, w1, a11);
                    a20 = _mm256_fmadd_ps(v0, w2, a20); a21 = _mm256_fmadd_ps(v1, w2, a21);
                    a30 = _mm256_fmadd_ps(v0, w3, a30); a31 = _mm256_fmadd_ps(v1, w3, a31);
                }
                _mm256_store_ps(o_acc[r + 0] + d + 0, a00); _mm256_store_ps(o_acc[r + 0] + d + 8, a01);
                _mm256_store_ps(o_acc[r + 1] + d + 0, a10); _mm256_store_ps(o_acc[r + 1] + d + 8, a11);
                _mm256_store_ps(o_acc[r + 2] + d + 0, a20); _mm256_store_ps(o_acc[r + 2] + d + 8, a21);
                _mm256_store_ps(o_acc[r + 3] + d + 0, a30); _mm256_store_ps(o_acc[r + 3] + d + 8, a31);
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
            float *dst = out_flat + (size_t) h * QWEN4_ATTN_HEAD_DIM;
            if (sig_fn) {
                float sig_g[QWEN4_ATTN_HEAD_DIM];
                sig_fn(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
                __m256 vinv = _mm256_set1_ps(inv);
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
                    _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(o_acc[r] + d), vinv),
                                                            _mm256_loadu_ps(sig_g + d)));
                }
            } else {
                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                    dst[d] = (o_acc[r][d] * inv) * sigmoid_f32(gate[d]);
                }
            }
        }
    }
}

static LAYERS_AVX2 inline void qsa_acc8_v_f64_x86(const uint16_t *v_base, const int *sel, int j_len,
                                                  int kh, const float *scores, size_t score_stride,
                                                  const float inv_s[8],
                                                  double acc8[8][QWEN4_ATTN_HEAD_DIM]) {
    const size_t kh_off = (size_t) kh * QWEN4_ATTN_HEAD_DIM;
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
        __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
        __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
        __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
        __m256d c40 = _mm256_setzero_pd(), c41 = _mm256_setzero_pd();
        __m256d c50 = _mm256_setzero_pd(), c51 = _mm256_setzero_pd();
        __m256d c60 = _mm256_setzero_pd(), c61 = _mm256_setzero_pd();
        __m256d c70 = _mm256_setzero_pd(), c71 = _mm256_setzero_pd();
        for (int jj = 0; jj < j_len; jj++) {
            const uint16_t *vp = v_base + (size_t) sel[jj] * QWEN4_ATTN_KV_WIDTH + kh_off + d;
            __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)vp));
            __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
            __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
            __m256d w0 = _mm256_set1_pd((double)(scores[0u * score_stride + (size_t) jj] * inv_s[0]));
            __m256d w1 = _mm256_set1_pd((double)(scores[1u * score_stride + (size_t) jj] * inv_s[1]));
            __m256d w2 = _mm256_set1_pd((double)(scores[2u * score_stride + (size_t) jj] * inv_s[2]));
            __m256d w3 = _mm256_set1_pd((double)(scores[3u * score_stride + (size_t) jj] * inv_s[3]));
            __m256d w4 = _mm256_set1_pd((double)(scores[4u * score_stride + (size_t) jj] * inv_s[4]));
            __m256d w5 = _mm256_set1_pd((double)(scores[5u * score_stride + (size_t) jj] * inv_s[5]));
            __m256d w6 = _mm256_set1_pd((double)(scores[6u * score_stride + (size_t) jj] * inv_s[6]));
            __m256d w7 = _mm256_set1_pd((double)(scores[7u * score_stride + (size_t) jj] * inv_s[7]));
            c00 = _mm256_fmadd_pd(vd0, w0, c00); c01 = _mm256_fmadd_pd(vd1, w0, c01);
            c10 = _mm256_fmadd_pd(vd0, w1, c10); c11 = _mm256_fmadd_pd(vd1, w1, c11);
            c20 = _mm256_fmadd_pd(vd0, w2, c20); c21 = _mm256_fmadd_pd(vd1, w2, c21);
            c30 = _mm256_fmadd_pd(vd0, w3, c30); c31 = _mm256_fmadd_pd(vd1, w3, c31);
            c40 = _mm256_fmadd_pd(vd0, w4, c40); c41 = _mm256_fmadd_pd(vd1, w4, c41);
            c50 = _mm256_fmadd_pd(vd0, w5, c50); c51 = _mm256_fmadd_pd(vd1, w5, c51);
            c60 = _mm256_fmadd_pd(vd0, w6, c60); c61 = _mm256_fmadd_pd(vd1, w6, c61);
            c70 = _mm256_fmadd_pd(vd0, w7, c70); c71 = _mm256_fmadd_pd(vd1, w7, c71);
        }
        _mm256_storeu_pd(acc8[0] + d, c00); _mm256_storeu_pd(acc8[0] + d + 4, c01);
        _mm256_storeu_pd(acc8[1] + d, c10); _mm256_storeu_pd(acc8[1] + d + 4, c11);
        _mm256_storeu_pd(acc8[2] + d, c20); _mm256_storeu_pd(acc8[2] + d + 4, c21);
        _mm256_storeu_pd(acc8[3] + d, c30); _mm256_storeu_pd(acc8[3] + d + 4, c31);
        _mm256_storeu_pd(acc8[4] + d, c40); _mm256_storeu_pd(acc8[4] + d + 4, c41);
        _mm256_storeu_pd(acc8[5] + d, c50); _mm256_storeu_pd(acc8[5] + d + 4, c51);
        _mm256_storeu_pd(acc8[6] + d, c60); _mm256_storeu_pd(acc8[6] + d + 4, c61);
        _mm256_storeu_pd(acc8[7] + d, c70); _mm256_storeu_pd(acc8[7] + d + 4, c71);
    }
}

static LAYERS_AVX2 inline void qsa_acc1_v_f64_x86(double *acc, const uint16_t *v, double weight) {
    __m256d wv = _mm256_set1_pd(weight);
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + d)));
        __m256d vd0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vf));
        __m256d vd1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1));
        _mm256_storeu_pd(acc + d + 0, _mm256_fmadd_pd(vd0, wv, _mm256_loadu_pd(acc + d + 0)));
        _mm256_storeu_pd(acc + d + 4, _mm256_fmadd_pd(vd1, wv, _mm256_loadu_pd(acc + d + 4)));
    }
}
#endif

#ifdef __ARM_FEATURE_SVE
/* The CIX P1 A720 has a 128-bit SVE VL. Keep the scalar path for wider-vector
 * hosts; the optimized path is layout-specific to the GDN head dimension. */
static inline float gdn_scale_dot_cow_128(float *dst_row, const float *src_row,
                                          const float *other, float scale) {
    if (svcntb() != 16) {
        float dot = 0.0f;
        for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
            float v = src_row[i] * scale;
            dst_row[i] = v;
            dot += v * other[i];
        }
        return dot;
    }
    const svbool_t pg = svptrue_b32();
    svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
    svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
    svfloat32_t a4 = svdup_f32(0.0f), a5 = svdup_f32(0.0f);
    svfloat32_t a6 = svdup_f32(0.0f), a7 = svdup_f32(0.0f);
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
#define GDN_SCALE_DOT(LANE, OFF) do { \
        svfloat32_t v = svmul_n_f32_x(pg, svld1_f32(pg, src_row + i + OFF), scale); \
        svst1_f32(pg, dst_row + i + OFF, v); \
        a##LANE = svmla_f32_x(pg, a##LANE, v, svld1_f32(pg, other + i + OFF)); \
    } while (0)
        GDN_SCALE_DOT(0, 0);  GDN_SCALE_DOT(1, 4);
        GDN_SCALE_DOT(2, 8);  GDN_SCALE_DOT(3, 12);
        GDN_SCALE_DOT(4, 16); GDN_SCALE_DOT(5, 20);
        GDN_SCALE_DOT(6, 24); GDN_SCALE_DOT(7, 28);
#undef GDN_SCALE_DOT
    }
    a0 = svadd_f32_x(pg, a0, a1); a2 = svadd_f32_x(pg, a2, a3);
    a4 = svadd_f32_x(pg, a4, a5); a6 = svadd_f32_x(pg, a6, a7);
    return svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a2),
                                             svadd_f32_x(pg, a4, a6)));
}

static inline float gdn_mad_dot_128(float *row, const float *other, float scale,
                                    const float *query) {
    if (svcntb() != 16) {
        float dot = 0.0f;
        for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
            row[i] += scale * other[i];
            dot += row[i] * query[i];
        }
        return dot;
    }
    const svbool_t pg = svptrue_b32();
    svfloat32_t a0 = svdup_f32(0.0f), a1 = svdup_f32(0.0f);
    svfloat32_t a2 = svdup_f32(0.0f), a3 = svdup_f32(0.0f);
    svfloat32_t a4 = svdup_f32(0.0f), a5 = svdup_f32(0.0f);
    svfloat32_t a6 = svdup_f32(0.0f), a7 = svdup_f32(0.0f);
    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i += 32) {
#define GDN_MAD_DOT(LANE, OFF) do { \
        svfloat32_t v = svmla_n_f32_x(pg, svld1_f32(pg, row + i + OFF), \
                                     svld1_f32(pg, other + i + OFF), scale); \
        svst1_f32(pg, row + i + OFF, v); \
        a##LANE = svmla_f32_x(pg, a##LANE, v, svld1_f32(pg, query + i + OFF)); \
    } while (0)
        GDN_MAD_DOT(0, 0);  GDN_MAD_DOT(1, 4);
        GDN_MAD_DOT(2, 8);  GDN_MAD_DOT(3, 12);
        GDN_MAD_DOT(4, 16); GDN_MAD_DOT(5, 20);
        GDN_MAD_DOT(6, 24); GDN_MAD_DOT(7, 28);
#undef GDN_MAD_DOT
    }
    a0 = svadd_f32_x(pg, a0, a1); a2 = svadd_f32_x(pg, a2, a3);
    a4 = svadd_f32_x(pg, a4, a5); a6 = svadd_f32_x(pg, a6, a7);
    return svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a2),
                                             svadd_f32_x(pg, a4, a6)));
}
#endif

/* Process-shared Q8_0 / shared-expert scratch arena (~9 MiB at T=1024, MADV_HUGEPAGE):
 * eliminates ~280 glibc >128 KiB `mmap`/`munmap` kernel zero-page faults + 12-core IPI TLB
 * shootdowns per 1,024-token prefill chunk across `ssm_in_q8`, `a_q8`, `qsa_in_q8`, and `shared_expert`! */
static int      g_layers_tmp_busy = 0;
static size_t   g_layers_tmp_cap  = 0;
static uint8_t *g_layers_tmp_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void layers_tmp_ws_dtor(void) {
    free(g_layers_tmp_buf);
    g_layers_tmp_buf = NULL;
    g_layers_tmp_cap = 0;
}
#endif

static uint8_t *layers_acquire_tmp_ws(size_t bytes, int *out_claimed) {
    *out_claimed = 0;
    if (__atomic_exchange_n(&g_layers_tmp_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (bytes > g_layers_tmp_cap) {
            size_t ncap = bytes < (12u << 20) ? (12u << 20) : bytes;
            uint8_t *nb = realloc(g_layers_tmp_buf, ncap);
            if (nb) {
                qwen4_advise_huge(nb, ncap);
                g_layers_tmp_buf = nb;
                g_layers_tmp_cap = ncap;
            }
        }
        if (g_layers_tmp_cap >= bytes && g_layers_tmp_buf) {
            *out_claimed = 1;
            return g_layers_tmp_buf;
        }
        __atomic_store_n(&g_layers_tmp_busy, 0, __ATOMIC_RELEASE);
    }
    return malloc(bytes);
}

static void layers_release_tmp_ws(void *ptr, int claimed) {
    if (claimed) __atomic_store_n(&g_layers_tmp_busy, 0, __ATOMIC_RELEASE);
    else free(ptr);
}

#if defined(QWEN4_HAVE_XE)
static size_t xe_dense_min_rows(void) {
    const char *s = getenv("QWEN4_XE_DENSE_MIN_ROWS");
    if (!s || !*s) return 128u;
    long v = strtol(s, NULL, 10);
    if (v <= 0) return SIZE_MAX;
    return v < 4 ? 4u : (size_t) v;
}

static size_t xe_dense_pct(const char *env_name, size_t def_pct) {
    const char *s = getenv(env_name);
    if (!s || !*s) return def_pct;
    long v = strtol(s, NULL, 10);
    if (v <= 0) return 0u;
    if (v >= 100) return 100u;
    return (size_t) v;
}

typedef struct {
    const float   *a_f32;
    const uint8_t *w_q8;
    float         *c;
    size_t         m, n, k, col_beg;
} xe_q8_ncol_job;

static int xe_q8_ncol_cb(void *opaque) {
    xe_q8_ncol_job *j = (xe_q8_ncol_job *) opaque;
    if (j->col_beg >= j->n) return 0;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->w_q8, j->c, j->m, j->n, j->k, j->col_beg, j->n);
}

static int run_xe_coop_q8_0_f32(const float *in_mat, const uint8_t *w_q8, float *out_mat,
                                size_t M, size_t N, size_t K,
                                const char *pct_env, size_t def_pct) {
    if (!qwen4_xe_is_enabled() || M < xe_dense_min_rows() || (N & 3u) != 0 || (K & 63u) != 0)
        return 1;
    const size_t eff_def = (M >= 384u) ? 16u : (def_pct > 22u ? 22u : def_pct);
    const size_t pct = xe_dense_pct(pct_env, eff_def);
    if (pct == 0u) return 1;

    /* Hybrid L3-aware split: `xe_dense_q8_0_f32_*_coop` packs ONLY Iris Xe's rows via AVX2
     * before `vkQueueSubmit` so GPU launches immediately while CPU quantises & computes its slab! */
    if (M <= 256u) {
        size_t xe_n = (pct >= 100u) ? N : (((N * pct / 100u + 3u) / 4u) * 4u);
        if (xe_n < 64u || xe_n > N) xe_n = N;
        xe_q8_ncol_job tail = {
            .a_f32 = in_mat, .w_q8 = w_q8, .c = out_mat,
            .m = M, .n = N, .k = K, .col_beg = xe_n,
        };
        return qwen4_xe_dense_q8_0_f32_ncol_coop(in_mat, w_q8, out_mat, M, xe_n, N, K,
                                                 xe_n < N ? xe_q8_ncol_cb : NULL, &tail);
    }
    size_t xe_m = (pct >= 100u) ? M : (((M * pct / 100u + 3u) / 4u) * 4u);
    if (xe_m < 4u || xe_m > M) xe_m = M;
    xe_q8_ncol_job rtail = {
        .a_f32 = in_mat + xe_m * K, .w_q8 = w_q8, .c = out_mat + xe_m * N,
        .m = M - xe_m, .n = N, .k = K, .col_beg = 0u,
    };
    return qwen4_xe_dense_q8_0_f32_coop(in_mat, w_q8, out_mat, xe_m, N, K,
                                        rtail.m > 0 ? xe_q8_ncol_cb : NULL, &rtail);
}

typedef struct {
    const float    *input;
    const uint16_t *ba_weight;
    const uint8_t  *owned_ba_q8;
    const uint8_t  *qkv_weight;
    float          *ba_out;
    float          *qkv_out;
    size_t          seq_len;
    size_t          xe_m;
    size_t          xe_n;
} xe_ssm_qkv_job;

static int xe_ssm_qkv_cb(void *opaque) {
    xe_ssm_qkv_job *j = (xe_ssm_qkv_job *) opaque;
    const size_t rb = (2048u / 32u) * 34u;
    int claimed = 0;
    uint8_t *in_q8 = layers_acquire_tmp_ws(j->seq_len * rb, &claimed);
    if (!in_q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && j->seq_len >= 16u)
#endif
    for (size_t r = 0; r < j->seq_len; r++) {
        q8_0_quant_row(j->input + r * 2048u, in_q8 + r * rb, 2048u);
    }
    int rc = 0;
    if (j->owned_ba_q8) {
        if (matmul_q8_0_prequant_cpu(in_q8, j->owned_ba_q8, j->ba_out, j->seq_len, 64u, 2048u) != 0)
            rc = -1;
    } else {
        if (matmul_bf16_f32(j->input, j->ba_weight, j->ba_out, j->seq_len, 64u, 2048u) != 0)
            rc = -1;
    }
    if (rc == 0) {
        if (j->xe_m > 0u) {
            if (j->xe_m < j->seq_len &&
                matmul_q8_0_prequant_cpu(in_q8 + j->xe_m * rb, j->qkv_weight,
                                         j->qkv_out + j->xe_m * 12288u,
                                         j->seq_len - j->xe_m, 12288u, 2048u) != 0)
                rc = -1;
        } else if (j->xe_n < 12288u) {
            if (matmul_q8_0_prequant_cols_cpu(in_q8, j->qkv_weight + j->xe_n * rb,
                                              j->qkv_out + j->xe_n, j->seq_len,
                                              12288u - j->xe_n, 12288u, 2048u) != 0)
                rc = -1;
        }
    }
    layers_release_tmp_ws(in_q8, claimed);
    return rc;
}

typedef struct {
    const float    *input;
    const uint8_t  *in_q8;
    const uint8_t  *k_weight;
    const uint8_t  *v_weight;
    const uint8_t  *q_weight;
    const uint16_t *idx_q_proj;
    const uint16_t *idx_k_proj;
    const uint8_t  *owned_idx_q_q8;
    const uint8_t  *owned_idx_k_q8;
    float          *knew;
    float          *vnew;
    float          *iq;
    float          *ik;
    float          *qfull;
    size_t          seq_len;
    size_t          qn;
    size_t          xe_m;
    size_t          xe_n;
} xe_qsa_proj_job;

static int xe_qsa_proj_cb(void *opaque) {
    xe_qsa_proj_job *j = (xe_qsa_proj_job *) opaque;
    const size_t q8_row = (2048u / 32u) * 34u;
    if (j->owned_idx_q_q8 && j->owned_idx_k_q8) {
        const uint8_t *b_list[4] = {
            j->k_weight, j->v_weight, j->owned_idx_q_q8, j->owned_idx_k_q8
        };
        const size_t n_list[4] = { 512u, 512u, 512u, QWEN4_INDEXER_DIM };
        float *c_list[4] = { j->knew, j->vnew, j->iq, j->ik };
        if (matmul_multi_q8_0_prequant_cpu(j->in_q8, 4u, b_list, n_list, c_list,
                                           j->seq_len, 2048u) != 0)
            return -1;
    } else {
        if (matmul_q8_0_prequant_cpu(j->in_q8, j->k_weight, j->knew, j->seq_len, 512u, 2048u) != 0 ||
            matmul_q8_0_prequant_cpu(j->in_q8, j->v_weight, j->vnew, j->seq_len, 512u, 2048u) != 0 ||
            matmul_bf16_f32(j->input, j->idx_q_proj, j->iq, j->seq_len, 512u, 2048u) != 0 ||
            matmul_bf16_f32(j->input, j->idx_k_proj, j->ik, j->seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            return -1;
        }
    }
    if (j->xe_m > 0u) {
        if (j->xe_m < j->seq_len &&
            matmul_q8_0_prequant_cpu(j->in_q8 + j->xe_m * q8_row, j->q_weight,
                                     j->qfull + j->xe_m * j->qn,
                                     j->seq_len - j->xe_m, j->qn, 2048u) != 0)
            return -1;
    } else if (j->xe_n < j->qn) {
        if (matmul_q8_0_prequant_cols_cpu(j->in_q8, j->q_weight + j->xe_n * q8_row,
                                          j->qfull + j->xe_n, j->seq_len,
                                          j->qn - j->xe_n, j->qn, 2048u) != 0)
            return -1;
    }
    return 0;
}
#endif

static int hc_linear(struct prefill_ctx *npu, int npu_slot,
                     const float *x, const void *w, uint32_t w_type,
                     float *y, size_t M, size_t N, size_t K) {
    if (w_type == GGML_T_Q8_0) {
        /* Only offload full-width (`N >= 576`, all 12 TECs active!) large-batch (`M >= 192`, `K >= 2048`)
         * projections to `/dev/aipu`; narrow `N=260` (`ng=6`, 50% TEC idle) and `K=256` run faster on SVE2! */
        if (npu && npu->ready && npu_slot >= 0 && M >= 192u && N >= 576u && K >= 2048u &&
            npu_run_dense_q8_0(npu, npu_slot, x, (const uint8_t *) w, y, M, N, K) == 0) {
            return 0;
        }
#if defined(QWEN4_HAVE_XE)
        if ((!npu || !npu->ready) && (N & 3u) == 0 && N >= 576u && K >= 2048u) {
            int xrc = run_xe_coop_q8_0_f32(x, (const uint8_t *) w, y, M, N, K,
                                           "QWEN4_XE_HC_PCT", 50u);
            if (xrc <= 0) return xrc;
        }
#endif
        return matmul_q8_0_f32(x, (const uint8_t *) w, y, M, N, K);
    }
    if (w_type == GGML_T_BF16) {
        return matmul_bf16_f32(x, (const uint16_t *) w, y, M, N, K);
    }
    if (w_type == GGML_T_F32) {
        return matmul_f32(x, (const float *) w, y, M, N, K);
    }
    return -1;
}

/* ============================================================================
 * 1. Hyper-Connections (`qwen4exp.cpp` build_hc_mix / build_hc_combine)
 * ============================================================================ */

static const void *require_hc_matrix(const gguf_model_set *set, const char *name,
                                     uint64_t d0, uint64_t d1, uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != 2 || t->dims[0] != d0 || t->dims[1] != d1) {
        fprintf(stderr, "hc: invalid or missing tensor '%s'\n", name);
        return NULL;
    }
    if (t->type != GGML_T_Q8_0 && t->type != GGML_T_BF16 && t->type != GGML_T_F32) {
        fprintf(stderr, "hc: unsupported quant type %u (%s) on '%s'\n",
                t->type, ggml_type_name(t->type), name);
        return NULL;
    }
    *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static const void *require_linear_any(const gguf_model_set *set, const char *name,
                                      uint32_t ndim, const uint64_t *dims,
                                      uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != ndim || !ggml_is_supported_linear_type(t->type)) return NULL;
    for (uint32_t d = 0; d < ndim; d++) if (t->dims[d] != dims[d]) return NULL;
    if (out_type) *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static const float *require_hc_norm(const gguf_model_set *set, const char *name) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->type != GGML_T_F32) {
        fprintf(stderr, "hc: missing F32 norm '%s'\n", name);
        return NULL;
    }
    /* Stored either as [8192] 1D or [2048, 4] 2D F32 */
    uint64_t numel = 0;
    if (gguf_tensor_numel(t, &numel) != 0 || numel != QWEN4_HC_DIM) {
        fprintf(stderr, "hc: unexpected element count on '%s'\n", name);
        return NULL;
    }
    return (const float *) gguf_tensor_ptr(shard, t);
}

static int hc_compact_matrix_bf16_to_q8(const uint16_t *src_bf16, size_t rows, size_t cols,
                                        uint8_t **out_owned_q8, const void **io_ptr, uint32_t *io_type) {
    if (!src_bf16 || !out_owned_q8 || !io_ptr || !io_type || (cols % 32u) != 0) return -1;
    const size_t q8_stride = (cols / 32u) * 34u;
    uint8_t *q8 = qwen4_alloc_huge(rows * q8_stride);
    if (!q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows >= 64u)
#endif
    for (size_t r = 0; r < rows; r++) {
        float rf32[QWEN4_HC_DIM];
        const uint16_t *sr = src_bf16 + r * cols;
        for (size_t k = 0; k < cols; k++) rf32[k] = bf16_to_f32_fast(sr[k]);
        q8_0_quant_row(rf32, q8 + r * q8_stride, cols);
    }
#if defined(__linux__)
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    if (pg > 0) {
        const size_t raw_bytes = rows * cols * sizeof(uint16_t);
        uintptr_t beg = ((uintptr_t) src_bf16 + pg - 1u) & ~(uintptr_t)(pg - 1u);
        uintptr_t end = ((uintptr_t) src_bf16 + raw_bytes) & ~(uintptr_t)(pg - 1u);
        if (end > beg) (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
    }
#endif
    *out_owned_q8 = q8;
    *io_ptr       = q8;
    *io_type      = GGML_T_Q8_0;
    return 0;
}

static uint8_t *compact_bf16_copy_q8(const uint16_t *src_bf16, size_t rows, size_t cols) {
    if (!src_bf16 || rows == 0 || cols == 0 || (cols % 32u) != 0 || cols > QWEN4_HC_DIM) return NULL;
    const size_t q8_stride = (cols / 32u) * 34u;
    uint8_t *q8 = qwen4_alloc_huge(rows * q8_stride);
    if (!q8) return NULL;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows >= 64u)
#endif
    for (size_t r = 0; r < rows; r++) {
        float rf32[QWEN4_HC_DIM];
        const uint16_t *sr = src_bf16 + r * cols;
        for (size_t k = 0; k < cols; k++) rf32[k] = bf16_to_f32_fast(sr[k]);
        q8_0_quant_row(rf32, q8 + r * q8_stride, cols);
    }
    return q8;
}

int hc_bind_stage(hc_ctx *ctx, const gguf_model_set *set, int block_idx, int is_ffn, float rms_eps) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    const char *kind = is_ffn ? "ffn" : "attn";
    char n_norm[64], n_up[64], n_di[64];
    snprintf(n_norm, sizeof(n_norm), "blk.%d.hc_%s_norm.weight", block_idx, kind);
    snprintf(n_up,   sizeof(n_up),   "blk.%d.hc_%s_up.weight",   block_idx, kind);
    snprintf(n_di,   sizeof(n_di),   "blk.%d.hc_%s_down_inject.weight", block_idx, kind);

    ctx->norm = require_hc_norm(set, n_norm);
    ctx->up = require_hc_matrix(set, n_up, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, n_di, QWEN4_HC_DIM,
                                         QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS, &ctx->down_type);
    ctx->has_inject = 1;
    ctx->rms_eps = rms_eps;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;

    const int compact_all = qwen4_compact_hc_enabled();
    const size_t di_rows = QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS;
    if ((is_ffn && !getenv("QWEN4_HC_FFN_BF16")) || compact_all) {
        if (ctx->down_type == GGML_T_BF16) {
            if (hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, di_rows, QWEN4_HC_DIM,
                                             &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
                hc_cleanup(ctx);
                return -1;
            }
        }
    }
    if (compact_all && ctx->up_type == GGML_T_BF16) {
        if (hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx);
            return -1;
        }
    } else if (is_ffn && !getenv("QWEN4_HC_FFN_BF16") && ctx->up_type == GGML_T_BF16 && getenv("QWEN4_HC_FFN_UP_Q8")) {
        size_t up_bytes = QWEN4_HC_DIM * (QWEN4_HC_LOW_RANK / 32u) * 34u;
        ctx->owned_up_q8  = malloc(up_bytes);
        ctx->up_col_scale = malloc(QWEN4_HC_LOW_RANK * sizeof(float));
        if (!ctx->owned_up_q8 || !ctx->up_col_scale ||
            bf16_SmoothQuant_to_q8_0((const uint16_t *) ctx->up, ctx->owned_up_q8,
                                     ctx->up_col_scale, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK, 0.65f) != 0) {
            hc_cleanup(ctx);
            return -1;
        }
        ctx->up      = ctx->owned_up_q8;
        ctx->up_type = GGML_T_Q8_0;
    }

    if (!is_ffn && block_idx <= 40) {
        ctx->npu_slot_down = (ctx->down_type == GGML_T_Q8_0) ? (84 + block_idx * 2 + 0) : -1;
        ctx->npu_slot_up   = (ctx->up_type   == GGML_T_Q8_0) ? (84 + block_idx * 2 + 1) : -1;
    } else if (is_ffn && block_idx <= 40) {
        ctx->npu_slot_down = (ctx->down_type == GGML_T_Q8_0) ? (168 + block_idx * 2 + 0) : -1;
        ctx->npu_slot_up   = (ctx->up_type   == GGML_T_Q8_0) ? (168 + block_idx * 2 + 1) : -1;
    } else {
        ctx->npu_slot_down = -1;
        ctx->npu_slot_up   = -1;
    }
    return 0;
}

int hc_bind_head(hc_ctx *ctx, const gguf_model_set *set, float rms_eps) {
    if (!ctx || !set || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->norm = require_hc_norm(set, "output_hc_norm.weight");
    ctx->up = require_hc_matrix(set, "output_hc_up.weight",
                                QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, "output_hc_down.weight",
                                         QWEN4_HC_DIM, QWEN4_HC_LOW_RANK, &ctx->down_type);
    ctx->has_inject = 0;
    ctx->rms_eps = rms_eps;
    ctx->npu_slot_down = -1;
    ctx->npu_slot_up   = -1;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;
    if (qwen4_compact_hc_enabled()) {
        if (ctx->down_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM,
                                         &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
        if (ctx->up_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
    }
    return 0;
}

int hc_bind_mtp_head(hc_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    char n_norm[64], n_up[64], n_down[64];
    snprintf(n_norm, sizeof(n_norm), "blk.%d.nextn.hc_head_norm.weight", block_idx);
    snprintf(n_up,   sizeof(n_up),   "blk.%d.nextn.hc_head_up.weight",   block_idx);
    snprintf(n_down, sizeof(n_down), "blk.%d.nextn.hc_head_down.weight", block_idx);
    ctx->norm = require_hc_norm(set, n_norm);
    ctx->up = require_hc_matrix(set, n_up, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, n_down, QWEN4_HC_DIM,
                                         QWEN4_HC_LOW_RANK, &ctx->down_type);
    ctx->has_inject = 0;
    ctx->rms_eps = rms_eps;
    ctx->npu_slot_down = -1;
    ctx->npu_slot_up   = -1;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;
    if (qwen4_compact_hc_enabled()) {
        if (ctx->down_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM,
                                         &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
        if (ctx->up_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
    }
    return 0;
}

static int hc_ensure_scratch(hc_ctx *ctx, size_t n_tokens) {
    if (n_tokens <= ctx->scratch_capacity) return 0;
    const size_t di_cols = ctx->has_inject ? QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS
                                          : QWEN4_HC_LOW_RANK;
    if (n_tokens > SIZE_MAX / QWEN4_HC_DIM / sizeof(float) ||
        n_tokens > SIZE_MAX / QWEN4_HC_LOW_RANK / sizeof(float) ||
        n_tokens > SIZE_MAX / di_cols / sizeof(float)) return -1;
    float *xn = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float *di = malloc(n_tokens * di_cols * sizeof(float));
    float *lo = malloc(n_tokens * QWEN4_HC_LOW_RANK * sizeof(float));
    float *gate = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    if (!xn || !di || !lo || !gate) {
        free(xn); free(di); free(lo); free(gate);
        return -1;
    }
    free(ctx->scratch_xn); free(ctx->scratch_di);
    free(ctx->scratch_lo); free(ctx->scratch_gate);
    ctx->scratch_xn = xn; ctx->scratch_di = di;
    ctx->scratch_lo = lo; ctx->scratch_gate = gate;
    ctx->scratch_capacity = n_tokens;
    return 0;
}

int hc_mix(hc_ctx *ctx, const float *streams, size_t n_tokens,
           float *mixed, float *inject) {
    if (!ctx || !ctx->norm || !ctx->up || !ctx->down_inject || !streams || !mixed || n_tokens == 0)
        return -1;
    if (ctx->has_inject && !inject) return -1;

    const size_t di_cols = ctx->has_inject ? (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) : QWEN4_HC_LOW_RANK;

#if defined(__x86_64__)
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
#elif defined(__ARM_FEATURE_SVE)
    if (ctx->down_type == GGML_T_Q8_0 && ctx->up_type == GGML_T_Q8_0 &&
        svcntb() == 16
#ifdef _OPENMP
        && !omp_in_parallel()
#endif
       ) {
        const size_t nb_dn    = QWEN4_HC_DIM / 32u;      /* 256 */
        const size_t rb_dn    = nb_dn * 34u;             /* 8704 */
        const size_t nb_up    = QWEN4_HC_LOW_RANK / 32u; /* 8 */
        const size_t rb_up    = nb_up * 34u;             /* 272 */
        const size_t di_quads = di_cols / 4u;            /* 64 or 65 */
        const size_t di_pairs = di_cols / 2u;            /* 128 or 130 */
        const float  inv_hc   = 1.0f / (float) QWEN4_HC_STREAMS;
        const uint8_t *w_dn   = (const uint8_t *) ctx->down_inject;
        const uint8_t *w_up   = (const uint8_t *) ctx->up;
        const int    fast_hc  = qwen4_compact_hc_enabled();

        if (n_tokens <= 4u) {
            /* Decode / speculative verify (T = 1..4) on Cortex-A720 SVE2+I8MM:
             * Single OpenMP team, 0 heap bytes, 4-col I8MM/SVE2 + NEON silu/sigmoid! */
            float   xn_stk[4u * QWEN4_HC_DIM];
            float   di_stk[4u * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS)];
            uint8_t xn_q8[4u * 256u * 34u];
#ifdef __ARM_FEATURE_MATMUL_INT8
            cix_q8_pack2_blk xn_pk[2u * 256u];
#endif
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
                    float sum_sq = fast_hc ? cix_dot2048_neon(st, st) : 0.0f;
                    if (!fast_hc) {
                        for (int i = 0; i < QWEN4_N_EMBD; i++) sum_sq += st[i] * st[i];
                    }
                    float inv_rms = 1.0f / sqrtf(sum_sq / (float) QWEN4_N_EMBD + ctx->rms_eps);
                    float *dst = xn_stk + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                    for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
                        vst1q_f32(dst + i, vmulq_f32(vmulq_n_f32(vld1q_f32(st + i), inv_rms),
                                                     vld1q_f32(gm + i)));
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
                        cix_q8_pack_mx4_i8mm(xn_pk, nb_dn, n_tokens,
                                             w_dn + (nn + 0u) * rb_dn, w_dn + (nn + 1u) * rb_dn,
                                             w_dn + (nn + 2u) * rb_dn, w_dn + (nn + 3u) * rb_dn,
                                             nb_dn, &di_stk[nn], di_cols);
                    }
                } else
#endif
                if (fast_hc && n_tokens == 1u) {
                    size_t dq_beg = 0, dq_end = di_quads;
                    qwen4_omp_range(di_quads, tid, nth, &dq_beg, &dq_end);
                    for (size_t q = dq_beg; q < dq_end; q++) {
                        const size_t nn = 4u * q;
                        q8_0_q8_0_dot_quad_sve128(xn_q8,
                                                  w_dn + (nn + 0u) * rb_dn, w_dn + (nn + 1u) * rb_dn,
                                                  w_dn + (nn + 2u) * rb_dn, w_dn + (nn + 3u) * rb_dn,
                                                  nb_dn, &di_stk[nn]);
                    }
                } else {
                    size_t dp_beg = 0, dp_end = di_pairs;
                    qwen4_omp_range(di_pairs, tid, nth, &dp_beg, &dp_end);
                    for (size_t p = dp_beg; p < dp_end; p++) {
                        const size_t nn = 2u * p;
                        const uint8_t *b0 = w_dn + (nn + 0u) * rb_dn;
                        const uint8_t *b1 = w_dn + (nn + 1u) * rb_dn;
                        if (n_tokens == 4u) {
                            q8_0_q8_0_dot_4x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn,
                                                     &di_stk[0u * di_cols + nn], &di_stk[1u * di_cols + nn],
                                                     &di_stk[2u * di_cols + nn], &di_stk[3u * di_cols + nn], 1u);
                        } else if (n_tokens == 3u) {
                            q8_0_q8_0_dot_3x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn,
                                                     &di_stk[0u * di_cols + nn], &di_stk[1u * di_cols + nn],
                                                     &di_stk[2u * di_cols + nn], 1u);
                        } else if (n_tokens == 2u) {
                            q8_0_q8_0_dot_2x2_sve128(xn_q8, rb_dn, b0, b1, nb_dn,
                                                     &di_stk[0u * di_cols + nn], &di_stk[1u * di_cols + nn], 1u);
                        } else {
                            q8_0_q8_0_dot_pair_sve128(xn_q8, b0, b1, nb_dn,
                                                      &di_stk[nn + 0u], &di_stk[nn + 1u]);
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
                                    vst1q_f32(lo_row + i, vmulq_f32(vld1q_f32(lo_row + i), vld1q_f32(ctx->up_col_scale + i)));
                            }
                        } else if (ctx->up_col_scale) {
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++)
                                lo_row[i] = silu_f32(row[i] * inv_hc) * ctx->up_col_scale[i];
                        } else {
                            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++)
                                lo_row[i] = silu_f32(row[i] * inv_hc);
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
                        float32x4_t acc_v[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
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
                                q8_0_q8_0_dot_4x2_sve128(lo_q8, rb_up, u0, u1, nb_up, &g4[0][0], &g4[1][0], &g4[2][0], &g4[3][0], 1u);
                                q8_0_q8_0_dot_4x2_sve128(lo_q8, rb_up, u2, u3, nb_up, &g4[0][2], &g4[1][2], &g4[2][2], &g4[3][2], 1u);
                            } else if (n_tokens == 3u) {
                                q8_0_q8_0_dot_3x2_sve128(lo_q8, rb_up, u0, u1, nb_up, &g4[0][0], &g4[1][0], &g4[2][0], 1u);
                                q8_0_q8_0_dot_3x2_sve128(lo_q8, rb_up, u2, u3, nb_up, &g4[0][2], &g4[1][2], &g4[2][2], 1u);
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
                            for (int k = 0; k < 4; k++) if (!isfinite(o4[k])) nonfinite = 1;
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
            static int     g_cix_hc_busy = 0;
            static uint8_t *g_cix_hc_buf = NULL;
            const size_t n_m2_cap = CIX_HC_STRIP_T / 2u;
            const size_t ws_bytes =
                n_m2_cap * nb_dn * sizeof(cix_q8_pack2_blk) +
                n_m2_cap * nb_up * sizeof(cix_q8_pack2_blk) +
                CIX_HC_STRIP_T * QWEN4_HC_DIM * sizeof(float) +
                CIX_HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float) +
                CIX_HC_STRIP_T * rb_dn +
                CIX_HC_STRIP_T * rb_up + 256u;

            uint8_t *ws_raw = NULL;
            int claimed_cix = 0;
            if (__atomic_exchange_n(&g_cix_hc_busy, 1, __ATOMIC_ACQ_REL) == 0) {
                if (!g_cix_hc_buf) g_cix_hc_buf = malloc(ws_bytes);
                if (g_cix_hc_buf) { ws_raw = g_cix_hc_buf; claimed_cix = 1; }
                else __atomic_store_n(&g_cix_hc_busy, 0, __ATOMIC_RELEASE);
            }
            if (!ws_raw) {
                ws_raw = malloc(ws_bytes);
                if (!ws_raw) return -1;
            }

            uint8_t *p = ws_raw;
            cix_q8_pack2_blk *xn_pk = (cix_q8_pack2_blk *) p; p += n_m2_cap * nb_dn * sizeof(cix_q8_pack2_blk);
            cix_q8_pack2_blk *lo_pk = (cix_q8_pack2_blk *) p; p += n_m2_cap * nb_up * sizeof(cix_q8_pack2_blk);
            float   *xn_st = (float *) p; p += CIX_HC_STRIP_T * QWEN4_HC_DIM * sizeof(float);
            float   *di_st = (float *) p; p += CIX_HC_STRIP_T * (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) * sizeof(float);
            uint8_t *xn_q8 = p; p += CIX_HC_STRIP_T * rb_dn;
            uint8_t *lo_q8 = p;

            const size_t ch_quads = QWEN4_N_EMBD / 4u;
            int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite)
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
                    const size_t bt   = (t0 + CIX_HC_STRIP_T <= n_tokens) ? CIX_HC_STRIP_T : (n_tokens - t0);
                    const size_t n_mp = (bt + 1u) / 2u;

                    /* 1. Fused RMSNorm + SmoothQuant + Q8_0 quantize + I8MM `cix_q8_pack2` in L1d */
                    for (size_t mp = (size_t) tid; mp < n_mp; mp += (size_t) nth) {
                        const size_t rm = 2u * mp;
                        const size_t vm = (rm + 2u <= bt) ? 2u : 1u;
                        for (size_t dr = 0; dr < vm; dr++) {
                            const size_t r = rm + dr;
                            for (size_t s = 0; s < QWEN4_HC_STREAMS; s++) {
                                const float *st = streams + (t0 + r) * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
                                const float *gm = ctx->norm + s * QWEN4_N_EMBD;
                                float inv_rms = 1.0f / sqrtf(cix_dot2048_neon(st, st) * (1.0f / (float) QWEN4_N_EMBD) + ctx->rms_eps);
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
                            cix_q8_pack_mx4_i8mm(xn_pk + (m / 2u) * nb_dn, nb_dn, 8u,
                                                 b0, b1, b2, b3, nb_dn, &di_st[m * di_cols + nn], di_cols);
                        }
                        if (m < bt) {
                            cix_q8_pack_mx4_i8mm(xn_pk + (m / 2u) * nb_dn, nb_dn, bt - m,
                                                 b0, b1, b2, b3, nb_dn, &di_st[m * di_cols + nn], di_cols);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                    /* 3. Fused SiLU * up_col_scale + inject + Q8_0 quantize + I8MM `cix_q8_pack2` in L1d */
                    for (size_t mp = (size_t) tid; mp < n_mp; mp += (size_t) nth) {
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
                                    vst1q_f32(lo_row + i, vmulq_f32(vld1q_f32(lo_row + i), vld1q_f32(ctx->up_col_scale + i)));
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
                                cix_q8_pack_mx4_i8mm(lo_pk + (m / 2u) * nb_up, nb_up, 8u,
                                                     u0, u1, u2, u3, nb_up, g_buf + m * 4u, 4u);
                            }
                            if (m < bt) {
                                cix_q8_pack_mx4_i8mm(lo_pk + (m / 2u) * nb_up, nb_up, bt - m,
                                                     u0, u1, u2, u3, nb_up, g_buf + m * 4u, 4u);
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
                            for (int k = 0; k < 4; k++) if (!isfinite(o4[k])) nonfinite = 1;
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
                }
            }
            if (claimed_cix) __atomic_store_n(&g_cix_hc_busy, 0, __ATOMIC_RELEASE);
            else free(ws_raw);
            #undef CIX_HC_STRIP_T
            return nonfinite ? -1 : 0;
        }
#endif
    }
#endif

    /* Share one fallback workspace across all 81 sequential `hc_mix` stages (saves ~7.1 GiB at T=1344!). */
    static int    g_hc_fb_busy = 0;
    static size_t g_hc_fb_cap  = 0;
    static float *g_hc_fb_xn   = NULL;
    static float *g_hc_fb_di   = NULL;
    static float *g_hc_fb_lo   = NULL;
    static float *g_hc_fb_gate = NULL;
    int claimed_fb = 0;
    float *xn = NULL, *di = NULL, *lo = NULL, *gate = NULL;
    const size_t max_di_cols = QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS;
    if (n_tokens > SIZE_MAX / QWEN4_HC_DIM / sizeof(float)) return -1;
    if (__atomic_exchange_n(&g_hc_fb_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (n_tokens > g_hc_fb_cap) {
            float *nxn = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
            float *ndi = malloc(n_tokens * max_di_cols * sizeof(float));
            float *nlo = malloc(n_tokens * QWEN4_HC_LOW_RANK * sizeof(float));
            float *ngt = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
            if (nxn && ndi && nlo && ngt) {
                free(g_hc_fb_xn); free(g_hc_fb_di); free(g_hc_fb_lo); free(g_hc_fb_gate);
                g_hc_fb_xn = nxn; g_hc_fb_di = ndi; g_hc_fb_lo = nlo; g_hc_fb_gate = ngt;
                g_hc_fb_cap = n_tokens;
            } else {
                free(nxn); free(ndi); free(nlo); free(ngt);
            }
        }
        if (n_tokens <= g_hc_fb_cap) {
            xn = g_hc_fb_xn; di = g_hc_fb_di; lo = g_hc_fb_lo; gate = g_hc_fb_gate;
            claimed_fb = 1;
        } else {
            __atomic_store_n(&g_hc_fb_busy, 0, __ATOMIC_RELEASE);
        }
    }
    if (!claimed_fb) {
        if (hc_ensure_scratch(ctx, n_tokens) != 0) return -1;
        xn = ctx->scratch_xn; di = ctx->scratch_di;
        lo = ctx->scratch_lo; gate = ctx->scratch_gate;
    }

    /* 1. Grouped RMSNorm per 2048-wide stream, scaled by [2048, 4] gamma */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 4)
#endif
    for (size_t ts = 0; ts < n_tokens * QWEN4_HC_STREAMS; ts++) {
        size_t t = ts / QWEN4_HC_STREAMS;
        size_t s = ts % QWEN4_HC_STREAMS;
        const float *st = streams + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
        const float *gm = ctx->norm + s * QWEN4_N_EMBD;
        float sum_sq = 0.0f;
        for (int i = 0; i < QWEN4_N_EMBD; i++) sum_sq += st[i] * st[i];
        float inv_rms = 1.0f / sqrtf(sum_sq / (float) QWEN4_N_EMBD + ctx->rms_eps);
        float *dst = xn + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
#if defined(__x86_64__)
        if (qwen4_x86_get_kernels()->has_avx2) {
            rms_scale_2048_x86(st, gm, inv_rms, dst);
            continue;
        }
#elif defined(__aarch64__)
        for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vmulq_n_f32(vld1q_f32(st + i), inv_rms),
                                         vld1q_f32(gm + i)));
        }
        continue;
#endif
        for (int i = 0; i < QWEN4_N_EMBD; i++) dst[i] = (st[i] * inv_rms) * gm[i];
    }

    /* 2. Down (+ inject) projection scaled by 1/4, split into [256] SiLU low-rank + [4] inject */
    int rc;
    if (ctx->owned_norm) {
        /* Apply SmoothQuant input scale `owned_norm` into temporary `gate` buffer (`[n_tokens, 8192]`)
         * while keeping `xn` untouched for Step 4's residual stream average! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 1)
#endif
        for (size_t t = 0; t < n_tokens; t++) {
            const float *src_x = xn + t * QWEN4_HC_DIM;
            float *dst_x       = gate + t * QWEN4_HC_DIM;
            for (int i = 0; i < QWEN4_HC_DIM; i++) dst_x[i] = src_x[i] * ctx->owned_norm[i];
        }
        rc = hc_linear(ctx->npu, ctx->npu_slot_down,
                       gate, ctx->down_inject, ctx->down_type, di, n_tokens, di_cols, QWEN4_HC_DIM);
    } else {
        rc = hc_linear(ctx->npu, ctx->npu_slot_down,
                       xn, ctx->down_inject, ctx->down_type, di, n_tokens, di_cols, QWEN4_HC_DIM);
    }
    if (rc != 0) goto out;

    const float inv_hc = 1.0f / (float) QWEN4_HC_STREAMS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 8)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        const float *row = di + t * di_cols;
        float *lo_row = lo + t * QWEN4_HC_LOW_RANK;
        if (ctx->up_col_scale) {
            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) {
                lo_row[i] = silu_f32(row[i] * inv_hc) * ctx->up_col_scale[i];
            }
        } else {
            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) {
                lo_row[i] = silu_f32(row[i] * inv_hc);
            }
        }
        if (ctx->has_inject && inject) {
            float *inj_row = inject + t * QWEN4_HC_STREAMS;
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                inj_row[s] = row[QWEN4_HC_LOW_RANK + s] * inv_hc;
            }
        }
    }

    /* 3. Up projection [256 -> 8192] + sigmoid gate + mean across 4 streams -> [2048] */
    rc = hc_linear(ctx->npu, ctx->npu_slot_up,
                   lo, ctx->up, ctx->up_type, gate, n_tokens, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK);
    if (rc != 0) goto out;

    {
        int nonfinite = 0;
        const size_t n_chunks = n_tokens * 8u; /* 8 * 256 = 2048 */
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && n_tokens >= 2)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t tc_beg = 0, tc_end = n_chunks;
            qwen4_omp_range(n_chunks, tid, nth, &tc_beg, &tc_end);
            for (size_t tc = tc_beg; tc < tc_end; tc++) {
                const size_t t = tc / 8u;
                const int i0 = (int)((tc % 8u) * 256u);
                const int i1 = i0 + 256;
                const float *tok_xn = xn + t * QWEN4_HC_DIM;
                const float *tok_gt = gate + t * QWEN4_HC_DIM;
                float *tok_mx = mixed + t * QWEN4_N_EMBD;
                for (int i = i0; i < i1; i++) tok_mx[i] = 0.0f;
                for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                    const float *x_s = tok_xn + s * QWEN4_N_EMBD;
                    const float *g_s = tok_gt + s * QWEN4_N_EMBD;
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->sigmoid_vec) {
                        float sig_buf[256];
                        qwen4_x86_get_kernels()->sigmoid_vec(sig_buf, g_s + i0, 256u);
                        for (int k = 0; k < 256; k++) tok_mx[i0 + k] += x_s[i0 + k] * sig_buf[k];
                    } else
#elif defined(__aarch64__)
                    if (qwen4_compact_hc_enabled()) {
                        float sig_buf[256];
                        cix_sigmoid_vec_neon(sig_buf, g_s + i0, 256u);
                        for (int k = 0; k < 256; k += 4) {
                            vst1q_f32(tok_mx + i0 + k,
                                      vfmaq_f32(vld1q_f32(tok_mx + i0 + k),
                                                vld1q_f32(x_s + i0 + k), vld1q_f32(sig_buf + k)));
                        }
                    } else
#endif
                    {
                        for (int i = i0; i < i1; i++) {
                            tok_mx[i] += x_s[i] * sigmoid_f32(g_s[i]);
                        }
                    }
                }
                for (int i = i0; i < i1; i++) {
                    tok_mx[i] *= inv_hc;
                    if (!isfinite(tok_mx[i])) nonfinite = 1;
                }
            }
        }
        if (nonfinite) rc = -1;
    }

out:
    if (claimed_fb) __atomic_store_n(&g_hc_fb_busy, 0, __ATOMIC_RELEASE);
    return rc;
}

void hc_cleanup(hc_ctx *ctx) {
    if (!ctx) return;
    free(ctx->scratch_xn); free(ctx->scratch_di);
    free(ctx->scratch_lo); free(ctx->scratch_gate);
    free(ctx->owned_norm); free(ctx->up_col_scale);
    free(ctx->owned_up_q8); free(ctx->owned_down_q8);
    ctx->scratch_xn = ctx->scratch_di = NULL;
    ctx->scratch_lo = ctx->scratch_gate = NULL;
    ctx->owned_norm = ctx->up_col_scale = NULL;
    ctx->owned_up_q8 = ctx->owned_down_q8 = NULL;
    ctx->scratch_capacity = 0;
}

int hc_combine(const float *block_out, const float *inject, size_t n_tokens, float *streams) {
    if (!block_out || !inject || !streams || n_tokens == 0) return -1;
    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && n_tokens >= 4)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        const float *b = block_out + t * QWEN4_N_EMBD;
        const float *inj = inject + t * QWEN4_HC_STREAMS;
        float *tok_st = streams + t * QWEN4_HC_DIM;
        float w4[QWEN4_HC_STREAMS];
        int w_bad = 0;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            w4[s] = 2.0f * sigmoid_f32(inj[s]);
            if (!isfinite(w4[s])) w_bad = 1;
        }
        if (w_bad) { bad = 1; continue; }
#if defined(__x86_64__)
        if (qwen4_x86_get_kernels()->has_avx2) {
            bad |= hc_combine_tok_x86(b, w4, tok_st);
            continue;
        }
#elif defined(__aarch64__)
        for (int i = 0; i < QWEN4_N_EMBD; i++) {
            if (!isfinite(b[i])) { bad = 1; break; }
        }
        if (bad) continue;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            float w = w4[s];
            float *st = tok_st + s * QWEN4_N_EMBD;
            for (int i = 0; i < QWEN4_N_EMBD; i += 4) {
                vst1q_f32(st + i, vfmaq_n_f32(vld1q_f32(st + i), vld1q_f32(b + i), w));
            }
        }
        continue;
#endif
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            float w = w4[s];
            float *st = tok_st + s * QWEN4_N_EMBD;
            for (int i = 0; i < QWEN4_N_EMBD; i++) {
                if (!isfinite(b[i])) { bad = 1; break; }
                st[i] += w * b[i];
            }
            if (bad) break;
        }
    }
    return bad ? -1 : 0;
}

/* ============================================================================
 * Shared persistent-state primitives
 * ============================================================================ */

static void rms_norm_inplace(float *x, const float *gamma, size_t n, float eps) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; i++) sum_sq += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float) (sum_sq / (double) n) + eps);
    for (size_t i = 0; i < n; i++) x[i] = x[i] * inv * gamma[i];
}

static int ssm_cow_claim_slab(qwen4_recurrent_state *st) {
    for (int i = 0; i < QWEN4_SSM_COW_SLABS; i++) {
        if (st->refcnt[i] == 0) {
            if (!st->slabs[i]) {
                void *p = NULL;
                if (posix_memalign(&p, 64u, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float)) != 0 || !p) {
                    p = malloc((size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
                }
                st->slabs[i] = (float *) p;
                if (!st->slabs[i]) return -1;
            }
            st->refcnt[i] = 1;
            return i;
        }
    }
    return -1;
}

static void ssm_cow_release_slab(qwen4_recurrent_state *st, int slab) {
    if (st && slab >= 0 && slab < QWEN4_SSM_COW_SLABS && st->refcnt[slab] > 0) {
        st->refcnt[slab]--;
    }
}

void ssm_cow_snap_release(qwen4_ssm_snapshot *snap) {
    if (!snap) return;
    if (snap->owner && snap->slab_idx >= 0) {
        ssm_cow_release_slab(snap->owner, snap->slab_idx);
    }
    snap->owner = NULL;
    snap->slab_idx = -1;
}

void ssm_cow_snap_retain(qwen4_recurrent_state *st, qwen4_ssm_snapshot *snap) {
    if (!st || !snap) return;
    ssm_cow_snap_release(snap);
    snap->owner = st;
    snap->slab_idx = st->active_slab;
    st->refcnt[st->active_slab]++;
}

int ssm_cow_restore_from_snap(qwen4_recurrent_state *st, const qwen4_ssm_snapshot *snap) {
    if (!st || !snap || snap->owner != st ||
        snap->slab_idx < 0 || snap->slab_idx >= QWEN4_SSM_COW_SLABS ||
        !st->slabs[snap->slab_idx]) {
        return -1;
    }
    if (st->active_slab != snap->slab_idx) {
        st->refcnt[snap->slab_idx]++;
        ssm_cow_release_slab(st, st->active_slab);
        st->active_slab = snap->slab_idx;
    }
    return 0;
}

void *qwen4_recurrent_state_create(void) {
    qwen4_recurrent_state *st = calloc(1, sizeof(qwen4_recurrent_state));
    if (!st) return NULL;
    st->slabs[0] = (float *) qwen4_alloc_huge((size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    if (!st->slabs[0]) {
        free(st);
        return NULL;
    }
    memset(st->slabs[0], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    st->refcnt[0] = 1;
    st->active_slab = 0;
    return st;
}

void qwen4_recurrent_state_reset(void *state_cache) {
    if (!state_cache) return;
    qwen4_recurrent_state *st = (qwen4_recurrent_state *) state_cache;
    memset(st->conv_history, 0, sizeof(st->conv_history));
    memset(st->ple_conv_history, 0, sizeof(st->ple_conv_history));
    memset(st->ple_prev_tokens, 0, sizeof(st->ple_prev_tokens));
    st->ple_prev_count = 0;
    if (st->refcnt[st->active_slab] == 1 && st->slabs[st->active_slab]) {
        memset(st->slabs[st->active_slab], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    } else {
        int ns = ssm_cow_claim_slab(st);
        if (ns >= 0) {
            ssm_cow_release_slab(st, st->active_slab);
            st->active_slab = ns;
            memset(st->slabs[ns], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
        }
    }
}

void qwen4_recurrent_state_free(void *state_cache) {
    if (!state_cache) return;
    qwen4_recurrent_state *st = (qwen4_recurrent_state *) state_cache;
    for (int i = 0; i < QWEN4_SSM_COW_SLABS; i++) {
        free(st->slabs[i]);
    }
    free(st);
}

/* ============================================================================
 * 2. Per-Layer Embedding (PLE, block 1)
 * ============================================================================ */

#if defined(__linux__)
static void ple_advise_span(const gguf_file *shard, const gguf_tensor_info *t, int drop_pages) {
    if (!shard || !t || !shard->base || shard->base == MAP_FAILED) return;
    uint64_t nbytes = 0;
    if (gguf_tensor_nbytes(t, &nbytes) != 0 || nbytes == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    size_t page = (size_t) ps;
    uintptr_t p0 = (uintptr_t) gguf_tensor_ptr(shard, t);
    uintptr_t p1 = p0 + (uintptr_t) nbytes;
    uintptr_t a0 = (p0 + page - 1u) & ~(uintptr_t)(page - 1u);
    uintptr_t a1 = p1 & ~(uintptr_t)(page - 1u);
    if (a1 <= a0) return;
    (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_RANDOM);
#ifdef MADV_NOHUGEPAGE
    (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_NOHUGEPAGE);
#endif
    if (drop_pages) {
        (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (shard->fd >= 0) {
            off_t foff = (off_t)(a0 - (uintptr_t) shard->base);
            (void) posix_fadvise(shard->fd, foff, (off_t)(a1 - a0), POSIX_FADV_DONTNEED);
        }
    }
}
#endif

static size_t linux_mem_available_mib(void) {
#if defined(__linux__)
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return SIZE_MAX;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return SIZE_MAX;
    buf[n] = '\0';
    const char *p = strstr(buf, "MemAvailable:");
    if (!p) return SIZE_MAX;
    p += strlen("MemAvailable:");
    while (*p == ' ' || *p == '\t') p++;
    unsigned long long kb = strtoull(p, NULL, 10);
    return kb > 0 ? (size_t)(kb / 1024ULL) : SIZE_MAX;
#else
    return SIZE_MAX;
#endif
}

void ple_reclaim_external_pages(ple_ctx *ctx) {
    if (!ctx || !ctx->enabled || !ctx->owned_ple_file) return;
    if (ctx->engram_misses - ctx->last_reclaim_misses < 8192u) return;
    /* Only reclaim cold 41 GB --ple OS page cache when host MemAvailable drops below 4.5 GiB! */
    if (linux_mem_available_mib() >= 4608u) return;
    ctx->last_reclaim_misses = ctx->engram_misses;
#if defined(__linux__)
    const gguf_file *f = ctx->owned_ple_file;
    if (!f->base || f->base == MAP_FAILED || f->file_size < (2ULL << 30)) return;
    const gguf_tensor_info *ov = gguf_find_tensor(f, "per_layer_token_embd.weight");
    if (!ov) return;
    uint64_t nbytes = 0;
    if (gguf_tensor_nbytes(ov, &nbytes) != 0 || nbytes == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 0) ? (size_t) ps : 4096u;
    uintptr_t a0 = ((uintptr_t) gguf_tensor_ptr(f, ov) + page - 1u) & ~(uintptr_t)(page - 1u);
    uintptr_t a1 = ((uintptr_t) gguf_tensor_ptr(f, ov) + (uintptr_t) nbytes) & ~(uintptr_t)(page - 1u);
    if (a1 > a0) {
        (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (f->fd >= 0) (void) posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
}

int ple_init(ple_ctx *ctx, const gguf_model_set *set, int block_idx) {
    if (!ctx || !set) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    char name[96];
    snprintf(name, sizeof(name), "blk.%d.ple_key.weight", block_idx);
    if (!gguf_set_find_tensor(set, name, NULL)) return 0;

    uint32_t ngram = 0, heads_per = 0, conv_kernel = 0, eos = 0, head_dim = 0;
    if (gguf_set_get_u32(set, "qwen4exp.ple.ngram_size", &ngram) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.heads_per_ngram", &heads_per) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.conv_kernel", &conv_kernel) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.eos_token_id", &eos) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.embedding_length_per_layer_input", &head_dim) != 0) {
        return -1;
    }
    if (ngram < 2 || ngram > QWEN4_PLE_MAX_NGRAM || heads_per == 0 ||
        conv_kernel != 4 || head_dim != 128) return -1;

    ctx->enabled = 1;
    ctx->ngram_size = (int) ngram;
    ctx->heads_per_ngram = (int) heads_per;
    ctx->n_heads = (int) ((ngram - 1) * heads_per);
    ctx->head_dim = (int) head_dim;
    ctx->conv_kernel = (int) conv_kernel;
    ctx->eos_token_id = (int) eos;
    ctx->rms_eps = 1.0e-6f;
    {
        float eps = 0.0f;
        if (gguf_set_get_f32(set, "qwen4exp.attention.layer_norm_rms_epsilon", &eps) == 0 && eps > 0.0f)
            ctx->rms_eps = eps;
    }

    size_t n_mul = 0, n_off = 0, n_vocab = 0;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.layer_multipliers",
                             ctx->multipliers, QWEN4_PLE_MAX_NGRAM, &n_mul) == 0 && n_mul >= ngram) break;
    }
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.head_offsets",
                             ctx->head_offsets, 128, &n_off) == 0 && n_off >= (size_t) ctx->n_heads) break;
    }
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.head_vocab_sizes",
                             ctx->head_vocab_sizes, 128, &n_vocab) == 0 && n_vocab >= (size_t) ctx->n_heads) break;
    }
    if (n_mul < ngram || n_off < (size_t) ctx->n_heads || n_vocab < (size_t) ctx->n_heads) return -1;

    uint64_t min_rows_needed = 0;
    for (int h = 0; h < ctx->n_heads; h++) {
        if (ctx->head_vocab_sizes[h] == 0 ||
            ctx->head_offsets[h] > UINT64_MAX - ctx->head_vocab_sizes[h]) return -1;
        uint64_t end_row = ctx->head_offsets[h] + ctx->head_vocab_sizes[h];
        if (end_row > min_rows_needed) min_rows_needed = end_row;
    }

    const gguf_file *shard = NULL;
    const gguf_tensor_info *table = gguf_set_find_tensor(set, "per_layer_token_embd.weight", &shard);
    const char *ple_override = getenv("QWEN4_PLE_PATH");
    if (ple_override && ple_override[0]) {
        ctx->owned_ple_file = calloc(1, sizeof(gguf_file));
        if (!ctx->owned_ple_file) return -1;
        if (gguf_open_random_ro(ctx->owned_ple_file, ple_override) != 0) {
            fprintf(stderr, "ple: failed to open --ple override '%s'\n", ple_override);
            free(ctx->owned_ple_file);
            ctx->owned_ple_file = NULL;
            return -1;
        }
        const gguf_tensor_info *ov = gguf_find_tensor(ctx->owned_ple_file, "per_layer_token_embd.weight");
        if (!ov || ov->ndim != 2 || ov->dims[0] != (uint64_t) ctx->head_dim ||
            ov->dims[1] < min_rows_needed ||
            ggml_weight_row_bytes(ov->type, (size_t) ctx->head_dim) == 0) {
            fprintf(stderr, "ple: invalid per_layer_token_embd.weight in '%s'\n", ple_override);
            gguf_close(ctx->owned_ple_file);
            free(ctx->owned_ple_file);
            ctx->owned_ple_file = NULL;
            return -1;
        }
        ctx->table_iq4nl     = gguf_tensor_ptr(ctx->owned_ple_file, ov);
        ctx->table_type      = ov->type;
        ctx->table_row_bytes = ggml_weight_row_bytes(ov->type, (size_t) ctx->head_dim);
        ctx->table_rows      = (size_t) ov->dims[1];
#if defined(__linux__)
        if (shard && table) ple_advise_span(shard, table, 1);
#endif
        fprintf(stderr, "ple: using external table '%s' (ggml_type=%u, row_bytes=%zu, rows=%zu)\n",
                ple_override, ctx->table_type, ctx->table_row_bytes, ctx->table_rows);
    } else {
        if (!table || !shard || table->ndim != 2 ||
            table->dims[0] != (uint64_t) ctx->head_dim ||
            table->dims[1] < min_rows_needed ||
            ggml_weight_row_bytes(table->type, (size_t) ctx->head_dim) == 0) return -1;
        ctx->table_iq4nl     = gguf_tensor_ptr(shard, table);
        ctx->table_type      = table->type;
        ctx->table_row_bytes = ggml_weight_row_bytes(table->type, (size_t) ctx->head_dim);
        ctx->table_rows      = (size_t) table->dims[1];
#if defined(__linux__)
        ple_advise_span(shard, table, 0);
#endif
    }

    const uint64_t key_dims[2] = {2048, QWEN4_HC_DIM};
    const uint64_t val_dims[2] = {2048, 2048};
    const uint64_t norm_dims[1] = {QWEN4_HC_DIM};
    const uint64_t conv_dims[2] = {4, QWEN4_HC_DIM};

    snprintf(name, sizeof(name), "blk.%d.ple_key.weight", block_idx);
    ctx->ple_key = require_linear_any(set, name, 2, key_dims, &ctx->ple_key_type);
    snprintf(name, sizeof(name), "blk.%d.ple_value.weight", block_idx);
    ctx->ple_value = require_linear_any(set, name, 2, val_dims, &ctx->ple_value_type);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_key.weight", block_idx);
    ctx->norm_key = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_query.weight", block_idx);
    ctx->norm_query = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_conv.weight", block_idx);
    ctx->norm_conv = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_conv1d.weight", block_idx);
    ctx->conv1d = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, conv_dims, NULL);
    if (!(ctx->table_iq4nl && ctx->ple_key && ctx->ple_value && ctx->norm_key &&
          ctx->norm_query && ctx->norm_conv && ctx->conv1d)) {
        ple_cleanup(ctx);
        return -1;
    }
    uint32_t esets = QWEN4_PLE_ENGRAM_SETS;
    {
        const char *es = getenv("QWEN4_ENGRAM_SETS");
        if (es && *es) {
            long v = strtol(es, NULL, 10);
            if (v >= 64 && v <= 16384) {
                uint32_t p2 = 64u;
                while (p2 < (uint32_t) v && p2 < 16384u) p2 <<= 1;
                esets = p2;
            }
        }
    }
    ctx->engram_sets = esets;
    ctx->engram_cache = calloc((size_t) esets * QWEN4_PLE_ENGRAM_WAYS,
                               sizeof(ple_engram_entry));
    if (!ctx->engram_cache) {
        ple_cleanup(ctx);
        return -1;
    }
    ctx->owned_conv_t = malloc((size_t) ctx->conv_kernel * QWEN4_HC_DIM * sizeof(float));
    if (ctx->owned_conv_t) {
        for (int c = 0; c < QWEN4_HC_DIM; c++) {
            for (int k = 0; k < ctx->conv_kernel; k++) {
                ctx->owned_conv_t[(size_t) k * QWEN4_HC_DIM + (size_t) c] =
                    bf16_to_f32(ctx->conv1d[c * ctx->conv_kernel + k]);
            }
        }
    }
    return 0;
}

static uint32_t ple_hash_context(const int *context, int ngram_size, uint32_t sets_mask) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < ngram_size; i++) {
        h ^= (uint64_t) (uint32_t) context[i];
        h *= 1099511628211ULL;
    }
    return (uint32_t) ((h ^ (h >> 32)) & sets_mask);
}

static const ple_engram_entry *ple_engram_lookup(ple_ctx *ctx, const int *context) {
    if (!ctx->engram_cache || !ctx->engram_sets) return NULL;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            ways[w].stamp = ++ctx->engram_clock;
            ctx->engram_hits++;
            return &ways[w];
        }
    }
    ctx->engram_misses++;
    return NULL;
}

static void ple_engram_insert(ple_ctx *ctx, const int *context,
                              const float *key_normed, const float *value) {
    if (!ctx->engram_cache || !ctx->engram_sets) return;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    size_t victim = 0;
    int matched = 0;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            victim = w;
            matched = 1;
            break;
        }
    }
    if (!matched) {
        for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
            if (!ways[w].valid) { victim = w; break; }
            if (ways[w].stamp < ways[victim].stamp) victim = w;
        }
    }
    ways[victim].valid = 1;
    ways[victim].stamp = ++ctx->engram_clock;
    memset(ways[victim].context, 0, sizeof(ways[victim].context));
    memcpy(ways[victim].context, context, (size_t) ctx->ngram_size * sizeof(int));
    memcpy(ways[victim].key_normed, key_normed, QWEN4_HC_DIM * sizeof(float));
    memcpy(ways[victim].value, value, QWEN4_N_EMBD * sizeof(float));
}

static int ple_engram_has_hit_ro(const ple_ctx *ctx, const int *context) {
    if (!ctx->engram_cache || !ctx->engram_sets) return 0;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    const ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            return 1;
        }
    }
    return 0;
}

void ple_prefetch_async(const ple_ctx *ctx, const int *tokens, size_t n_tokens,
                        const void *conv_state, int tree_fork) {
#if defined(__linux__)
    if (!ctx || !ctx->enabled || !tokens || !conv_state || n_tokens == 0 || n_tokens > 4096u)
        return;
    if (ctx->ngram_size < 2 || ctx->ngram_size > QWEN4_PLE_MAX_NGRAM || ctx->n_heads <= 0)
        return;
    const qwen4_recurrent_state *state = (const qwen4_recurrent_state *) conv_state;
    int base_prev[QWEN4_PLE_MAX_NGRAM - 1], sim_prev[QWEN4_PLE_MAX_NGRAM - 1];
    memcpy(base_prev, state->ple_prev_tokens, sizeof(base_prev));
    memcpy(sim_prev,  state->ple_prev_tokens, sizeof(sim_prev));
    int base_cnt = state->ple_prev_count;
    int sim_cnt  = state->ple_prev_count;
    int post_t0_prev[QWEN4_PLE_MAX_NGRAM - 1];
    int post_t0_cnt = 0;

    uintptr_t pages_stk[16 * 128];
    const size_t max_pg = n_tokens * (size_t) ctx->n_heads;
    uintptr_t *pages = (n_tokens <= 16u && max_pg <= 16u * 128u) ? pages_stk
                     : malloc(max_pg * sizeof(uintptr_t));
    if (!pages) return;
    size_t n_pages = 0;
    const uint8_t *tab = (const uint8_t *) ctx->table_iq4nl;
    const size_t rb = ctx->table_row_bytes;

    for (size_t t = 0; t < n_tokens; t++) {
        if (tree_fork && t == 2u) {
            memcpy(sim_prev, post_t0_prev, sizeof(sim_prev));
            sim_cnt = post_t0_cnt;
        }
        int context[QWEN4_PLE_MAX_NGRAM] = {0};
        int tok = tokens[t];
        context[0] = tok;
        int cut = 0;
        for (int j = 1; j < ctx->ngram_size; j++) {
            int have_idx = sim_cnt - j;
            int prev = have_idx >= 0 ? sim_prev[have_idx] : -1;
            if (cut || prev < 0 || prev == ctx->eos_token_id) {
                cut = 1;
                context[j] = ctx->eos_token_id;
            } else {
                context[j] = prev;
            }
        }
        if (sim_cnt < ctx->ngram_size - 1) {
            sim_prev[sim_cnt++] = tok;
        } else {
            if (ctx->ngram_size > 2)
                memmove(sim_prev, sim_prev + 1, (size_t)(ctx->ngram_size - 2) * sizeof(int));
            sim_prev[ctx->ngram_size - 2] = tok;
        }
        if (tree_fork && t == 0u) {
            memcpy(post_t0_prev, sim_prev, sizeof(post_t0_prev));
            post_t0_cnt = sim_cnt;
        }
        (void) base_prev; (void) base_cnt;
        if (ple_engram_has_hit_ro(ctx, context)) continue;

        for (int n = 2; n <= ctx->ngram_size; n++) {
            uint64_t mixed = (uint64_t) context[0] * ctx->multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t) context[j] * ctx->multipliers[j];
            int base = (n - 2) * ctx->heads_per_ngram;
            for (int h = 0; h < ctx->heads_per_ngram; h++) {
                int head = base + h;
                uint64_t vocab = ctx->head_vocab_sizes[head];
                uint64_t offset = ctx->head_offsets[head];
                if (vocab == 0 || offset > ctx->table_rows || vocab > ctx->table_rows - offset)
                    continue;
                uint64_t row = (mixed % vocab) + offset;
                uintptr_t pg = ((uintptr_t)(tab + (size_t) row * rb)) & ~(uintptr_t) 4095u;
                pages[n_pages++] = pg;
            }
        }
    }
    if (n_pages > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (!omp_in_parallel() && n_pages >= 8u)
#endif
        for (size_t i = 0; i < n_pages; i++) {
            (void) madvise((void *) pages[i], 4096u, MADV_WILLNEED);
        }
    }
    if (pages != pages_stk) free(pages);
#else
    (void) ctx; (void) tokens; (void) n_tokens; (void) conv_state; (void) tree_fork;
#endif
}

void ple_engram_cache_clear(ple_ctx *ctx) {
    if (!ctx || !ctx->engram_cache || !ctx->engram_sets) return;
    memset(ctx->engram_cache, 0,
           (size_t) ctx->engram_sets * QWEN4_PLE_ENGRAM_WAYS * sizeof(ple_engram_entry));
    ctx->engram_clock = 0;
    ctx->engram_hits = 0;
    ctx->engram_misses = 0;
}

int ple_run_multi_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
                     float *streams, int n_snaps, const int *snap_indices,
                     qwen4_ple_snapshot *const *out_snaps) {
    if (!ctx || !tokens || !streams || !conv_state || n_tokens == 0) return -1;
    if (!ctx->enabled) return 0;
    const int ngram_size = ctx->ngram_size;
    if (ngram_size < 2 || ngram_size > QWEN4_PLE_MAX_NGRAM) return -1;
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_snaps)) return -1;

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    float conv_out[QWEN4_HC_DIM];
    const size_t ple_row_bytes = ctx->table_row_bytes;

    /* Zero-malloc stack fast path for `n_tokens <= 8` (100% of decode, tree2, & speculative verify!) */
    int    contexts_stk[8][QWEN4_PLE_MAX_NGRAM];
    float  keys_stk[8 * QWEN4_HC_DIM];
    float  vals_stk[8 * QWEN4_N_EMBD];
    float  gated_stk[8 * QWEN4_HC_DIM];
    float  norm_stk[8 * QWEN4_HC_DIM];
    size_t miss_idx_stk[8];
    int    miss_src_stk[8];
    float  miss_emb_stk[8 * 2048u];
    int    batch_ht_stk[64];

    const int use_stk = (n_tokens <= 8u);
    int (*contexts)[QWEN4_PLE_MAX_NGRAM] = use_stk ? contexts_stk : calloc(n_tokens, sizeof(*contexts));
    float  *keys_all  = use_stk ? keys_stk     : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float  *vals_all  = use_stk ? vals_stk     : malloc(n_tokens * QWEN4_N_EMBD * sizeof(float));
    float  *gated_all = use_stk ? gated_stk    : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float  *norm_all  = use_stk ? norm_stk     : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    size_t *miss_idx  = use_stk ? miss_idx_stk : malloc(n_tokens * sizeof(size_t));
    int    *miss_src  = use_stk ? miss_src_stk : malloc(n_tokens * sizeof(int));
    float  *miss_emb  = use_stk ? miss_emb_stk : malloc(n_tokens * 2048u * sizeof(float));
    size_t hcap = 64u;
    while (hcap < n_tokens * 2u) hcap *= 2u;
    int *batch_ht = use_stk ? batch_ht_stk : malloc(hcap * sizeof(int));
    int rc = -1;
    if (!contexts || !keys_all || !vals_all || !gated_all || !norm_all ||
        !miss_idx || !miss_src || !miss_emb || !batch_ht) goto batch_out;
    if (use_stk) memset(contexts_stk, 0, n_tokens * sizeof(*contexts));
    for (size_t i = 0; i < hcap; i++) batch_ht[i] = -1;

    int sim_prev[QWEN4_PLE_MAX_NGRAM - 1];
    memcpy(sim_prev, state->ple_prev_tokens, sizeof(sim_prev));
    int sim_count = state->ple_prev_count;
    size_t n_miss = 0;

    for (size_t t = 0; t < n_tokens; t++) {
        miss_src[t] = -1;
        int token = tokens[t];
        contexts[t][0] = token;
        int cut = 0;
        for (int j = 1; j < ngram_size; j++) {
            int have_idx = sim_count - j;
            int prev = have_idx >= 0 ? sim_prev[have_idx] : -1;
            if (cut || prev < 0 || prev == ctx->eos_token_id) {
                cut = 1;
                contexts[t][j] = ctx->eos_token_id;
            } else {
                contexts[t][j] = prev;
            }
        }
        if (sim_count < ngram_size - 1) {
            sim_prev[sim_count++] = token;
        } else {
            if (ngram_size > 2) {
                memmove(sim_prev, sim_prev + 1, (size_t) (ngram_size - 2) * sizeof(int));
            }
            sim_prev[ngram_size - 2] = token;
        }

        /* Check if an identical n-gram already missed earlier in THIS batch */
        uint32_t bh = ple_hash_context(contexts[t], ctx->ngram_size, (uint32_t)(hcap - 1u));
        int dup_m = -1;
        while (batch_ht[bh] >= 0) {
            int m_cand = batch_ht[bh];
            size_t t_cand = miss_idx[m_cand];
            if (memcmp(contexts[t_cand], contexts[t], (size_t) ctx->ngram_size * sizeof(int)) == 0) {
                dup_m = m_cand;
                break;
            }
            bh = (bh + 1u) & (uint32_t)(hcap - 1u);
        }
        if (dup_m >= 0) {
            miss_src[t] = dup_m;
            ctx->engram_hits++;
            continue;
        }

        const ple_engram_entry *hit = ple_engram_lookup(ctx, contexts[t]);
        if (hit) {
            memcpy(keys_all + t * QWEN4_HC_DIM, hit->key_normed, QWEN4_HC_DIM * sizeof(float));
            memcpy(vals_all + t * QWEN4_N_EMBD, hit->value, QWEN4_N_EMBD * sizeof(float));
        } else {
            batch_ht[bh] = (int) n_miss;
            miss_idx[n_miss++] = t;
        }
    }

    if (n_miss > 0) {
        /* Gather & dequantize all `n_miss * n_heads` PLE rows in parallel across 12 threads (`QD = 12` NVMe!) */
        int gather_fail = 0;
        const size_t total_heads = n_miss * (size_t) ctx->n_heads;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:gather_fail) if (!omp_in_parallel() && total_heads >= 4u)
#endif
        for (size_t mh = 0; mh < total_heads; mh++) {
            const size_t m = mh / (size_t) ctx->n_heads;
            const int head = (int)(mh % (size_t) ctx->n_heads);
            const size_t t = miss_idx[m];
            const int n = 2 + (head / ctx->heads_per_ngram);
            uint64_t mixed = (uint64_t) contexts[t][0] * ctx->multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t) contexts[t][j] * ctx->multipliers[j];
            uint64_t vocab = ctx->head_vocab_sizes[head];
            uint64_t offset = ctx->head_offsets[head];
            if (vocab == 0 || offset > ctx->table_rows || vocab > ctx->table_rows - offset) {
                gather_fail = 1;
                continue;
            }
            uint64_t row = (mixed % vocab) + offset;
            const uint8_t *src = (const uint8_t *) ctx->table_iq4nl + (size_t) row * ple_row_bytes;
            if (ggml_dequant_row_f32(ctx->table_type, src,
                                     miss_emb + m * 2048u + (size_t) head * (size_t) ctx->head_dim,
                                     (size_t) ctx->head_dim) != 0) {
                gather_fail = 1;
            }
        }
        if (gather_fail) goto batch_out;

        float miss_keys_stk[8 * QWEN4_HC_DIM];
        float miss_vals_stk[8 * QWEN4_N_EMBD];
        float *miss_keys = n_miss <= 8u ? miss_keys_stk : malloc(n_miss * QWEN4_HC_DIM * sizeof(float));
        float *miss_vals = n_miss <= 8u ? miss_vals_stk : malloc(n_miss * QWEN4_N_EMBD * sizeof(float));
        if (!miss_keys || !miss_vals) {
            if (miss_keys != miss_keys_stk) free(miss_keys);
            if (miss_vals != miss_vals_stk) free(miss_vals);
            goto batch_out;
        }
        int proj_ok = 0;
        if (ctx->ple_key_type == GGML_T_Q8_0 && ctx->ple_value_type == GGML_T_Q8_0) {
            const size_t q8_rb = (2048u / 32u) * 34u;
            uint8_t emb_q8_stk[8 * (2048u / 32u) * 34u];
            uint8_t *emb_q8 = n_miss <= 8u ? emb_q8_stk : malloc(n_miss * q8_rb);
            if (emb_q8) {
                for (size_t m = 0; m < n_miss; m++) {
                    q8_0_quant_row(miss_emb + m * 2048u, emb_q8 + m * q8_rb, 2048u);
                }
                const uint8_t *b_list[2] = {
                    (const uint8_t *) ctx->ple_key,
                    (const uint8_t *) ctx->ple_value,
                };
                const size_t n_list[2] = { QWEN4_HC_DIM, QWEN4_N_EMBD };
                float *c_list[2] = { miss_keys, miss_vals };
                proj_ok = (matmul_multi_q8_0_prequant_cpu(emb_q8, 2u, b_list, n_list, c_list,
                                                          n_miss, 2048u) == 0);
                if (emb_q8 != emb_q8_stk) free(emb_q8);
            }
        } else {
            proj_ok = (matmul_any_f32(miss_emb, ctx->ple_key, ctx->ple_key_type, miss_keys,
                                      n_miss, QWEN4_HC_DIM, 2048) == 0 &&
                       matmul_any_f32(miss_emb, ctx->ple_value, ctx->ple_value_type, miss_vals,
                                      n_miss, QWEN4_N_EMBD, 2048) == 0);
        }
        if (!proj_ok) {
            if (miss_keys != miss_keys_stk) free(miss_keys);
            if (miss_vals != miss_vals_stk) free(miss_vals);
            goto batch_out;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_miss >= 2)
#endif
        for (size_t m = 0; m < n_miss; m++) {
            float *mk = miss_keys + m * QWEN4_HC_DIM;
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                rms_norm_inplace(mk + (size_t) s * QWEN4_N_EMBD,
                                 ctx->norm_key + (size_t) s * QWEN4_N_EMBD,
                                 QWEN4_N_EMBD, ctx->rms_eps);
            }
            size_t t = miss_idx[m];
            memcpy(keys_all + t * QWEN4_HC_DIM, mk, QWEN4_HC_DIM * sizeof(float));
            memcpy(vals_all + t * QWEN4_N_EMBD, miss_vals + m * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
        }
        for (size_t m = 0; m < n_miss; m++) {
            size_t t = miss_idx[m];
            ple_engram_insert(ctx, contexts[t], keys_all + t * QWEN4_HC_DIM, vals_all + t * QWEN4_N_EMBD);
        }
        for (size_t t = 0; t < n_tokens; t++) {
            if (miss_src[t] >= 0) {
                size_t t0 = miss_idx[(size_t) miss_src[t]];
                memcpy(keys_all + t * QWEN4_HC_DIM, keys_all + t0 * QWEN4_HC_DIM, QWEN4_HC_DIM * sizeof(float));
                memcpy(vals_all + t * QWEN4_N_EMBD, vals_all + t0 * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
                (void) ple_engram_lookup(ctx, contexts[t]);
                ctx->engram_hits--; /* already counted when matched in batch_ht */
            }
        }
        if (miss_keys != miss_keys_stk) free(miss_keys);
        if (miss_vals != miss_vals_stk) free(miss_vals);
    }

    /* Compute per-token query norm, gated_value, and conv norm */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 2)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        float q_loc[QWEN4_HC_DIM];
        const float *key_t = keys_all + t * QWEN4_HC_DIM;
        const float *val_t = vals_all + t * QWEN4_N_EMBD;
        const float *tok_streams = streams + t * QWEN4_HC_DIM;
        float *gv_t = gated_all + t * QWEN4_HC_DIM;
        float *nm_t = norm_all  + t * QWEN4_HC_DIM;

        memcpy(q_loc, tok_streams, QWEN4_HC_DIM * sizeof(float));
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            rms_norm_inplace(q_loc + (size_t) s * QWEN4_N_EMBD,
                             ctx->norm_query + (size_t) s * QWEN4_N_EMBD,
                             QWEN4_N_EMBD, ctx->rms_eps);
            double dot = 0.0;
            for (int d = 0; d < QWEN4_N_EMBD; d++)
                dot += (double) key_t[s * QWEN4_N_EMBD + d] * (double) q_loc[s * QWEN4_N_EMBD + d];
            float score = (float) (dot / sqrt((double) QWEN4_N_EMBD));
            float gate = sigmoid_f32(copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
            float *stream = gv_t + (size_t) s * QWEN4_N_EMBD;
            for (int d = 0; d < QWEN4_N_EMBD; d++) stream[d] = val_t[d] * gate;
        }
        memcpy(nm_t, gv_t, QWEN4_HC_DIM * sizeof(float));
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            rms_norm_inplace(nm_t + (size_t) s * QWEN4_N_EMBD,
                             ctx->norm_conv + (size_t) s * QWEN4_N_EMBD,
                             QWEN4_N_EMBD, ctx->rms_eps);
        }
    }

    if (n_snaps > 0 && out_snaps[0] && snap_indices[0] == 0 && n_tokens > 2u && n_tokens <= 128u) {
        if (n_tokens > ctx->verify_cap) {
            float *nh = realloc(ctx->verify_norm_hist, n_tokens * QWEN4_HC_DIM * sizeof(float));
            if (!nh) goto batch_out;
            ctx->verify_norm_hist = nh;
            ctx->verify_cap = n_tokens;
        }
        memcpy(ctx->verify_norm_hist, norm_all, n_tokens * QWEN4_HC_DIM * sizeof(float));
    }

    /* Fast parallel AVX2 conv1d + residual add + O(1)-shift PLE history (handles all n_snaps!) */
    if (ctx->conv_kernel == 4 && ctx->owned_conv_t) {
        int conv_bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:conv_bad) if (!omp_in_parallel())
#endif
        for (size_t t = 0; t < n_tokens; t++) {
            float *tok_streams = streams + t * QWEN4_HC_DIM;
            const float *gv_t  = gated_all + t * QWEN4_HC_DIM;
            const float *s_rows[4];
            for (int k = 0; k < 4; k++) {
                size_t age = (size_t)(3 - k) * (size_t) ctx->ngram_size;
                if (t >= age) {
                    s_rows[k] = norm_all + (t - age) * QWEN4_HC_DIM;
                } else {
                    size_t back = age - t;
                    s_rows[k] = state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - back) * QWEN4_HC_DIM;
                }
            }
            float co_loc[QWEN4_HC_DIM];
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) {
                ple_conv1d_8192_x86(co_loc, s_rows[0], s_rows[1], s_rows[2], s_rows[3],
                                    ctx->owned_conv_t + 0u * QWEN4_HC_DIM,
                                    ctx->owned_conv_t + 1u * QWEN4_HC_DIM,
                                    ctx->owned_conv_t + 2u * QWEN4_HC_DIM,
                                    ctx->owned_conv_t + 3u * QWEN4_HC_DIM);
                qwen4_x86_get_kernels()->silu_vec(co_loc, co_loc, QWEN4_HC_DIM);
            } else
#elif defined(__aarch64__)
            if (qwen4_compact_hc_enabled()) {
                cix_ple_conv1d_8192_neon(co_loc, s_rows[0], s_rows[1], s_rows[2], s_rows[3],
                                         ctx->owned_conv_t + 0u * QWEN4_HC_DIM,
                                         ctx->owned_conv_t + 1u * QWEN4_HC_DIM,
                                         ctx->owned_conv_t + 2u * QWEN4_HC_DIM,
                                         ctx->owned_conv_t + 3u * QWEN4_HC_DIM);
                cix_silu_vec_neon(co_loc, co_loc, QWEN4_HC_DIM);
            } else
#endif
            {
                for (int c = 0; c < QWEN4_HC_DIM; c++) {
                    float sum = ctx->owned_conv_t[0u * QWEN4_HC_DIM + c] * s_rows[0][c] +
                                ctx->owned_conv_t[1u * QWEN4_HC_DIM + c] * s_rows[1][c] +
                                ctx->owned_conv_t[2u * QWEN4_HC_DIM + c] * s_rows[2][c] +
                                ctx->owned_conv_t[3u * QWEN4_HC_DIM + c] * s_rows[3][c];
                    co_loc[c] = silu_f32(sum);
                }
            }
            for (int d = 0; d < QWEN4_HC_DIM; d++) {
                if (!isfinite(co_loc[d])) { conv_bad = 1; break; }
                tok_streams[d] += gv_t[d] + co_loc[d];
            }
        }
        if (conv_bad) goto batch_out;

        /* Export any requested snapshots directly from `state->ple_conv_history` + `norm_all` */
        for (int s = 0; s < n_snaps; s++) {
            if (!out_snaps[s] || snap_indices[s] < 0 || (size_t) snap_indices[s] >= n_tokens)
                continue;
            const size_t cnt_s = (size_t) snap_indices[s] + 1u;
            if (cnt_s >= QWEN4_PLE_CONV_HISTORY) {
                memcpy(out_snaps[s]->ple_conv_history,
                       norm_all + (cnt_s - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
                       QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
            } else {
                const size_t keep_s = QWEN4_PLE_CONV_HISTORY - cnt_s;
                memcpy(out_snaps[s]->ple_conv_history,
                       state->ple_conv_history + cnt_s * QWEN4_HC_DIM,
                       keep_s * QWEN4_HC_DIM * sizeof(float));
                memcpy(out_snaps[s]->ple_conv_history + keep_s * QWEN4_HC_DIM,
                       norm_all, cnt_s * QWEN4_HC_DIM * sizeof(float));
            }
            int sp_toks[QWEN4_PLE_MAX_NGRAM - 1];
            memcpy(sp_toks, state->ple_prev_tokens, sizeof(sp_toks));
            int sp_cnt = state->ple_prev_count;
            for (size_t ti = 0; ti < cnt_s; ti++) {
                if (sp_cnt < ctx->ngram_size - 1) {
                    sp_toks[sp_cnt++] = tokens[ti];
                } else {
                    memmove(sp_toks, sp_toks + 1, (size_t)(ctx->ngram_size - 2) * sizeof(int));
                    sp_toks[ctx->ngram_size - 2] = tokens[ti];
                }
            }
            memcpy(out_snaps[s]->ple_prev_tokens, sp_toks, sizeof(sp_toks));
            out_snaps[s]->ple_prev_count = sp_cnt;
        }

        if (n_tokens >= QWEN4_PLE_CONV_HISTORY) {
            memcpy(state->ple_conv_history,
                   norm_all + (n_tokens - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
                   QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
        } else {
            const size_t keep = QWEN4_PLE_CONV_HISTORY - n_tokens;
            memmove(state->ple_conv_history,
                    state->ple_conv_history + n_tokens * QWEN4_HC_DIM,
                    keep * QWEN4_HC_DIM * sizeof(float));
            memcpy(state->ple_conv_history + keep * QWEN4_HC_DIM,
                   norm_all, n_tokens * QWEN4_HC_DIM * sizeof(float));
        }
        for (size_t t = 0; t < n_tokens; t++) {
            int token = tokens[t];
            if (state->ple_prev_count < ctx->ngram_size - 1) {
                state->ple_prev_tokens[state->ple_prev_count++] = token;
            } else {
                memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                        (size_t) (ctx->ngram_size - 2) * sizeof(int));
                state->ple_prev_tokens[ctx->ngram_size - 2] = token;
            }
        }
        rc = 0;
        goto batch_out;
    }

    for (size_t t = 0; t < n_tokens; t++) {
        int token = tokens[t];
        float *tok_streams = streams + t * QWEN4_HC_DIM;
        const float *gv_t = gated_all + t * QWEN4_HC_DIM;
        const float *nm_t = norm_all  + t * QWEN4_HC_DIM;

        for (int c = 0; c < QWEN4_HC_DIM; c++) {
            float sum = 0.0f;
            for (int k = 0; k < ctx->conv_kernel; k++) {
                int age = (ctx->conv_kernel - 1 - k) * ctx->ngram_size;
                float sample = age == 0 ? nm_t[c] :
                    state->ple_conv_history[(size_t) (QWEN4_PLE_CONV_HISTORY - age) * QWEN4_HC_DIM + c];
                sum += bf16_to_f32(ctx->conv1d[c * ctx->conv_kernel + k]) * sample;
            }
            conv_out[c] = silu_f32(sum);
            if (!isfinite(conv_out[c])) goto batch_out;
        }

        for (int d = 0; d < QWEN4_HC_DIM; d++) tok_streams[d] += gv_t[d] + conv_out[d];

        memmove(state->ple_conv_history,
                state->ple_conv_history + QWEN4_HC_DIM,
                (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM * sizeof(float));
        memcpy(state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM,
               nm_t, QWEN4_HC_DIM * sizeof(float));

        if (state->ple_prev_count < ctx->ngram_size - 1) {
            state->ple_prev_tokens[state->ple_prev_count++] = token;
        } else {
            memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                    (size_t) (ctx->ngram_size - 2) * sizeof(int));
            state->ple_prev_tokens[ctx->ngram_size - 2] = token;
        }

        for (int s = 0; s < n_snaps; s++) {
            if (out_snaps[s] && snap_indices[s] >= 0 && t == (size_t) snap_indices[s]) {
                memcpy(out_snaps[s]->ple_conv_history, state->ple_conv_history,
                       sizeof(state->ple_conv_history));
                memcpy(out_snaps[s]->ple_prev_tokens, state->ple_prev_tokens,
                       sizeof(state->ple_prev_tokens));
                out_snaps[s]->ple_prev_count = state->ple_prev_count;
            }
        }
    }
    rc = 0;

batch_out:
    if (!use_stk) {
        free(contexts);
        free(keys_all);
        free(vals_all);
        free(gated_all);
        free(norm_all);
        free(miss_idx);
        free(miss_src);
        free(miss_emb);
        free(batch_ht);
    }
    return rc;
}

int ple_run_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
               float *streams, int snap_idx, qwen4_ple_snapshot *out_snap) {
    if (out_snap && snap_idx >= 0) {
        return ple_run_multi_ex(ctx, tokens, n_tokens, conv_state, streams, 1, &snap_idx, &out_snap);
    }
    return ple_run_multi_ex(ctx, tokens, n_tokens, conv_state, streams, 0, NULL, NULL);
}

int ple_run_tree2_ex(ple_ctx *ctx, const int tokens[3], void *conv_state,
                     float *streams, qwen4_ple_snapshot *out_snap0) {
    if (!ctx || !tokens || !conv_state || !streams || !out_snap0) return -1;
    if (!ctx->enabled) return 0;
    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    const int s0 = 0;
    if (ple_run_multi_ex(ctx, &tokens[0], 1u, conv_state, streams + 0u * QWEN4_HC_DIM,
                         1, &s0, &out_snap0) != 0)
        return -1;
    if (ple_run_multi_ex(ctx, &tokens[1], 1u, conv_state, streams + 1u * QWEN4_HC_DIM,
                         0, NULL, NULL) != 0)
        return -1;
    qwen4_ple_snapshot snap_t1;
    memcpy(snap_t1.ple_conv_history, state->ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(snap_t1.ple_prev_tokens,  state->ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    snap_t1.ple_prev_count = state->ple_prev_count;

    memcpy(state->ple_conv_history, out_snap0->ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(state->ple_prev_tokens,  out_snap0->ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    state->ple_prev_count = out_snap0->ple_prev_count;
    if (ple_run_multi_ex(ctx, &tokens[2], 1u, conv_state, streams + 2u * QWEN4_HC_DIM,
                         0, NULL, NULL) != 0)
        return -1;

    if (ctx->verify_cap < 3u) {
        float *vn = realloc(ctx->verify_norm_hist, 4u * QWEN4_HC_DIM * sizeof(float));
        if (!vn) return -1;
        ctx->verify_norm_hist = vn;
        ctx->verify_cap = 4u;
    }
    memcpy(ctx->verify_norm_hist + 2u * QWEN4_HC_DIM,
           state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM,
           QWEN4_HC_DIM * sizeof(float));

    memcpy(state->ple_conv_history, snap_t1.ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(state->ple_prev_tokens,  snap_t1.ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    state->ple_prev_count = snap_t1.ple_prev_count;
    return 0;
}

static int ple_fast_forward_from(const ple_ctx *ctx, void *conv_state,
                                 const int *tokens, size_t start_step, size_t count) {
    if (!ctx || !conv_state) return -1;
    if (!ctx->enabled || count == 0) return 0;
    if (!tokens || !ctx->verify_norm_hist || start_step + count > ctx->verify_cap) return -1;

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    const float *src_rows = ctx->verify_norm_hist + start_step * QWEN4_HC_DIM;
    if (count >= QWEN4_PLE_CONV_HISTORY) {
        memcpy(state->ple_conv_history,
               src_rows + (count - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
               QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
    } else {
        const size_t keep = QWEN4_PLE_CONV_HISTORY - count;
        memmove(state->ple_conv_history,
                state->ple_conv_history + count * QWEN4_HC_DIM,
                keep * QWEN4_HC_DIM * sizeof(float));
        memcpy(state->ple_conv_history + keep * QWEN4_HC_DIM,
               src_rows, count * QWEN4_HC_DIM * sizeof(float));
    }
    for (size_t i = 0; i < count; i++) {
        int token = tokens[i];
        if (state->ple_prev_count < ctx->ngram_size - 1) {
            state->ple_prev_tokens[state->ple_prev_count++] = token;
        } else {
            memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                    (size_t) (ctx->ngram_size - 2) * sizeof(int));
            state->ple_prev_tokens[ctx->ngram_size - 2] = token;
        }
    }
    return 0;
}

int ple_fast_forward(const ple_ctx *ctx, void *conv_state,
                     const int *tokens_after_t0, size_t count) {
    return ple_fast_forward_from(ctx, conv_state, tokens_after_t0, 1u, count);
}

int ple_run(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state, float *streams) {
    return ple_run_ex(ctx, tokens, n_tokens, conv_state, streams, -1, NULL);
}

void ple_cleanup(ple_ctx *ctx) {
    if (!ctx) return;
    if (ctx->owned_ple_file) {
        gguf_close(ctx->owned_ple_file);
        free(ctx->owned_ple_file);
    }
    free(ctx->engram_cache);
    free(ctx->verify_norm_hist);
    free(ctx->owned_conv_t);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 3. Recurrent Gated Delta-Net Mixer (30 blocks)
 * ============================================================================ */

int ssm_init(ssm_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || qwen4_is_qsa_block(block_idx)) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    ctx->rms_eps = rms_eps;

    const uint64_t qkvz_dims[2] = {2048, 12288};
    const uint64_t conv_dims[2] = {4, 8192};
    const uint64_t d32_dims[1]  = {32};
    const uint64_t ba_dims[2]   = {2048, 64};
    const uint64_t norm_dims[1] = {128};
    const uint64_t out_dims[2]  = {4096, 2048};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.attn_qkv_gate.weight", block_idx);
    ctx->qkv_gate_weight = require_linear_any(set, name, 2, qkvz_dims, &ctx->qkv_gate_type);
    snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", block_idx);
    ctx->conv1d_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 2, conv_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_a", block_idx);
    ctx->ssm_a = gguf_set_require_tensor(set, name, GGML_T_F32, 1, d32_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_beta_alpha.weight", block_idx);
    ctx->beta_alpha_weight = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, ba_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_dt.bias", block_idx);
    ctx->dt_bias = gguf_set_require_tensor(set, name, GGML_T_F32, 1, d32_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_norm.weight", block_idx);
    ctx->norm_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_out.weight", block_idx);
    ctx->out_weight = require_linear_any(set, name, 2, out_dims, &ctx->out_type);

    if (!(ctx->qkv_gate_weight && ctx->conv1d_weight && ctx->ssm_a &&
          ctx->beta_alpha_weight && ctx->dt_bias && ctx->norm_weight && ctx->out_weight)) {
        return -1;
    }
    ctx->owned_conv_t = malloc(4u * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
    if (ctx->owned_conv_t) {
        for (int c = 0; c < QWEN4_SSM_CONV_CHANNELS; c++) {
            const float *w = ctx->conv1d_weight + (size_t) c * 4u;
            ctx->owned_conv_t[0u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[0];
            ctx->owned_conv_t[1u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[1];
            ctx->owned_conv_t[2u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[2];
            ctx->owned_conv_t[3u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[3];
        }
    }
    if (qwen4_compact_hc_enabled()) {
        ctx->owned_ba_q8 = compact_bf16_copy_q8((const uint16_t *) ctx->beta_alpha_weight, 64u, 2048u);
    }
    return 0;
}

static size_t npu_env_pct(const char *name, size_t def_pct) {
    const char *s = getenv(name);
    if (!s || !*s) return def_pct;
    long v = strtol(s, NULL, 10);
    if (v < 0) return 0u;
    if (v > 100) return 100u;
    return (size_t) v;
}

static int run_coop_out_q8_0(struct prefill_ctx *npu, int use_npu, int slot_id,
                             const float *in_mat, const uint8_t *w_q8, float *out_mat,
                             size_t M, size_t N, size_t K) {
    if (!use_npu || !npu || !npu->ready || M < NPU_DENSE_MIN_ROWS) {
#if defined(QWEN4_HAVE_XE)
        int xrc = run_xe_coop_q8_0_f32(in_mat, w_q8, out_mat, M, N, K,
                                       "QWEN4_XE_OUT_PCT", 45u);
        if (xrc <= 0) return xrc;
#endif
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    const size_t pct = npu_env_pct("QWEN4_NPU_OUT_PCT", 75u);
    if (pct == 0u) return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    if (pct >= 100u) {
        if (npu_run_dense_q8_0(npu, slot_id, in_mat, w_q8, out_mat, M, N, K) == 0) return 0;
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    size_t want = ((M * pct / 100u + 11u) / 12u) * 12u;
    if (want < NPU_DENSE_MIN_ROWS || want >= M) {
        if (npu_run_dense_q8_0(npu, slot_id, in_mat, w_q8, out_mat, M, N, K) == 0) return 0;
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    if (npu_submit_dense_q8_0_async(npu, slot_id, in_mat, w_q8, out_mat, want, N, K) != 0) {
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    int cpu_rc = matmul_q8_0_f32(in_mat + want * K, w_q8, out_mat + want * N, M - want, N, K);
    if (npu_wait_async(npu) != 0) {
        if (matmul_q8_0_f32(in_mat, w_q8, out_mat, want, N, K) != 0) return -1;
    }
    return cpu_rc;
}

/* Process-shared GDN workspace: eliminates 30 x 96 MiB = 2.88 GB/pass of `mmap`/`munmap`
 * kernel zero-page faults + IPI TLB shootdowns across prefill passes while keeping steady-state
 * scratch at 1x instead of 30x! */
static int    g_ssm_ws_busy = 0;
static size_t g_ssm_ws_cap  = 0;
static float *g_ssm_ws_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void ssm_shared_ws_dtor(void) {
    free(g_ssm_ws_buf);
    g_ssm_ws_buf = NULL;
    g_ssm_ws_cap = 0;
}
#endif

static int ssm_run_impl(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                        int seq_len, int tree_fork, int n_snaps, const int *snap_indices,
                        qwen4_ssm_snapshot *const *out_snaps) {
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_snaps)) return -1;
    if (!ctx || !input || !output || !state_cache || seq_len <= 0) return -1;
    if (tree_fork && (seq_len != 3 || n_snaps < 1 || snap_indices[0] != 0 || !out_snaps[0])) return -1;
    qwen4_recurrent_state *state = (qwen4_recurrent_state *) state_cache;
    float qkvz_stack[4 * 12288];
    float ba_stack[4 * 64];
    float conv_stack[4 * QWEN4_SSM_CONV_CHANNELS];
    float core_stack[4 * 4096];
    float gates_stack[4 * QWEN4_SSM_V_HEADS];
    float betas_stack[4 * QWEN4_SSM_V_HEADS];

    const size_t per_tok_f = 12288u + 64u + QWEN4_SSM_CONV_CHANNELS + 4096u + 2u * QWEN4_SSM_V_HEADS;
    int   claimed_ws = 0;
    float *heap_ws   = NULL;
    float *qkvz  = qkvz_stack;
    float *ba    = ba_stack;
    float *conv  = conv_stack;
    float *core  = core_stack;
    float *gates = gates_stack;
    float *betas = betas_stack;

    if (seq_len > 4) {
        size_t need_r = (size_t) seq_len;
        float *base = NULL;
        if (__atomic_exchange_n(&g_ssm_ws_busy, 1, __ATOMIC_ACQ_REL) == 0) {
            if (need_r > g_ssm_ws_cap) {
                size_t ncap = need_r < 512u ? 512u : need_r;
                float *nb = realloc(g_ssm_ws_buf, ncap * per_tok_f * sizeof(float));
                if (nb) {
                    g_ssm_ws_buf = nb;
                    g_ssm_ws_cap = ncap;
                }
            }
            if (g_ssm_ws_cap >= need_r && g_ssm_ws_buf) {
                base = g_ssm_ws_buf;
                claimed_ws = 1;
            } else {
                __atomic_store_n(&g_ssm_ws_busy, 0, __ATOMIC_RELEASE);
            }
        }
        if (!base) {
            heap_ws = malloc(need_r * per_tok_f * sizeof(float));
            if (!heap_ws) return -1;
            base = heap_ws;
        }
        qkvz  = base;
        ba    = qkvz  + need_r * 12288u;
        conv  = ba    + need_r * 64u;
        core  = conv  + need_r * QWEN4_SSM_CONV_CHANNELS;
        gates = core  + need_r * 4096u;
        betas = gates + need_r * QWEN4_SSM_V_HEADS;
    }
    int rc = -1;
    const int use_npu_ssm = (ctx->qkv_gate_type == GGML_T_Q8_0 &&
                             ctx->npu != NULL && ctx->npu->ready &&
                             ctx->block_idx >= 0 && ctx->block_idx < 40 &&
                             seq_len >= (int) NPU_DENSE_MIN_ROWS);
    size_t npu_rows = 0;
    int npu_qkv_pending = 0;
    if (use_npu_ssm) {
        /* Dynamic multi-row-block NPU q8f (`up to 336 rows/launch`) handles ~pct% of rows
         * in 1-2 hardware launches while the 8 A720 cores handle beta_alpha + tail! */
        const size_t pct = npu_env_pct("QWEN4_NPU_DENSE_PCT", 80u);
        size_t want = pct == 0u ? 0u : ((((size_t) seq_len * pct / 100u + 23u) / 24u) * 24u);
        if (pct > 0u && (want < NPU_DENSE_MIN_ROWS || want > (size_t) seq_len)) want = (size_t) seq_len;
        if (want >= NPU_DENSE_MIN_ROWS &&
            npu_submit_dense_q8_0_async(ctx->npu, ctx->block_idx * 2 + 0,
                                        input, (const uint8_t *) ctx->qkv_gate_weight,
                                        qkvz, want, 12288u, 2048u) == 0) {
            npu_rows = want;
            npu_qkv_pending = 1;
        }
    }

    /* Cooperative NPU/Xe + CPU execution: while accelerator computes rows/cols,
     * the CPU cores compute beta_alpha AND the remaining columns/rows! */
    int ba_rc = 0, cpu_tail_rc = 0;
    int xe_qkv_done = 0;
    const int ssm_q8 = (!use_npu_ssm && ctx->qkv_gate_type == GGML_T_Q8_0);
#if defined(QWEN4_HAVE_XE)
    if (ssm_q8 && qwen4_xe_is_enabled() && (size_t) seq_len >= xe_dense_min_rows()) {
        const size_t def_p = (size_t) seq_len >= 384u ? 16u : 22u;
        const size_t pct = xe_dense_pct("QWEN4_XE_DENSE_PCT", def_p);
        if (pct > 0u) {
            if ((size_t) seq_len <= 256u) {
                size_t xe_n = (pct >= 100u) ? 12288u : (((12288u * pct / 100u + 3u) / 4u) * 4u);
                if (xe_n < 64u || xe_n > 12288u) xe_n = 12288u;
                xe_ssm_qkv_job job = {
                    .input = input,
                    .ba_weight = (const uint16_t *) ctx->beta_alpha_weight,
                    .owned_ba_q8 = ctx->owned_ba_q8,
                    .qkv_weight = (const uint8_t *) ctx->qkv_gate_weight,
                    .ba_out = ba, .qkv_out = qkvz, .seq_len = (size_t) seq_len,
                    .xe_m = 0u, .xe_n = xe_n,
                };
                if (qwen4_xe_dense_q8_0_f32_ncol_coop(input, (const uint8_t *) ctx->qkv_gate_weight,
                                                      qkvz, (size_t) seq_len, xe_n, 12288u, 2048u,
                                                      xe_ssm_qkv_cb, &job) == 0)
                    xe_qkv_done = 1;
            } else {
                size_t xe_m = (pct >= 100u) ? (size_t) seq_len
                            : ((((size_t) seq_len * pct / 100u + 3u) / 4u) * 4u);
                if (xe_m < 4u || xe_m > (size_t) seq_len) xe_m = (size_t) seq_len;
                xe_ssm_qkv_job job = {
                    .input = input,
                    .ba_weight = (const uint16_t *) ctx->beta_alpha_weight,
                    .owned_ba_q8 = ctx->owned_ba_q8,
                    .qkv_weight = (const uint8_t *) ctx->qkv_gate_weight,
                    .ba_out = ba, .qkv_out = qkvz, .seq_len = (size_t) seq_len,
                    .xe_m = xe_m, .xe_n = 0u,
                };
                if (qwen4_xe_dense_q8_0_f32_coop(input, (const uint8_t *) ctx->qkv_gate_weight,
                                                 qkvz, xe_m, 12288u, 2048u,
                                                 xe_ssm_qkv_cb, &job) == 0)
                    xe_qkv_done = 1;
            }
        }
    }
#endif
    if (!xe_qkv_done) {
        if (npu_rows == 0u && ssm_q8 && ctx->owned_ba_q8) {
            const size_t ssm_in_q8_rb = (2048u / 32u) * 34u;
            uint8_t ssm_in_q8_stk[16 * (2048u / 32u) * 34u];
            int claimed_ssm_q8 = 0;
            uint8_t *ssm_in_q8 = (size_t) seq_len <= 16u ? ssm_in_q8_stk
                               : layers_acquire_tmp_ws((size_t) seq_len * ssm_in_q8_rb, &claimed_ssm_q8);
            if (!ssm_in_q8) goto out;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 16)
#endif
            for (int t = 0; t < seq_len; t++) {
                q8_0_quant_row(input + (size_t) t * 2048u, ssm_in_q8 + (size_t) t * ssm_in_q8_rb, 2048u);
            }
            const uint8_t *b_list[2] = { ctx->owned_ba_q8, (const uint8_t *) ctx->qkv_gate_weight };
            const size_t   n_list[2] = { 64u, 12288u };
            float         *c_list[2] = { ba, qkvz };
            int mrc = matmul_multi_q8_0_prequant_cpu(ssm_in_q8, 2u, b_list, n_list, c_list,
                                                     (size_t) seq_len, 2048u);
            if (ssm_in_q8 != ssm_in_q8_stk) layers_release_tmp_ws(ssm_in_q8, claimed_ssm_q8);
            if (mrc != 0) goto out;
        } else {
            ba_rc = matmul_bf16_f32(input, (const uint16_t *) ctx->beta_alpha_weight, ba,
                                    (size_t) seq_len, 64, 2048);
            if ((size_t) seq_len > npu_rows) {
                size_t tail_m = (size_t) seq_len - npu_rows;
                cpu_tail_rc = matmul_any_f32(input + npu_rows * 2048u,
                                             ctx->qkv_gate_weight, ctx->qkv_gate_type,
                                             qkvz + npu_rows * 12288u,
                                             tail_m, 12288u, 2048u);
            }
            if (npu_qkv_pending) {
                if (npu_wait_async(ctx->npu) != 0) {
                    if (matmul_any_f32(input, ctx->qkv_gate_weight, ctx->qkv_gate_type,
                                       qkvz, npu_rows, 12288u, 2048u) != 0) goto out;
                }
            }
            if (ba_rc != 0 || cpu_tail_rc != 0) goto out;
        }
    }

    float prev_hist[QWEN4_SSM_CONV_HISTORY * QWEN4_SSM_CONV_CHANNELS];
    memcpy(prev_hist, state->conv_history, sizeof(prev_hist));

#if defined(__x86_64__)
    const int fast_recurrence = gdn_fast_recurrence_x86();
#endif
    const int use_wy_gdn = (seq_len >= 32 && !getenv("QWEN4_DISABLE_WY_GDN"));
    const int need_verify_conv = (n_snaps > 0 && out_snaps[0] && snap_indices[0] == 0 &&
                                  seq_len > 2 && seq_len <= 128);
    const int fuse_conv_wy = (use_wy_gdn && !need_verify_conv);

    if (!fuse_conv_wy && use_wy_gdn) {
        const size_t n_groups = (size_t) seq_len * 64u; /* 64 * 128 = 8192 */
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && seq_len >= 1)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            for (int t = tid; t < seq_len; t += nth) {
                const float *ba_t = ba + (size_t) t * 64u;
                float *gates_t = gates + (size_t) t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + (size_t) t * QWEN4_SSM_V_HEADS;
                for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
                    betas_t[h] = sigmoid_f32(ba_t[h]);
                    float x = ba_t[QWEN4_SSM_V_HEADS + h] + ctx->dt_bias[h];
                    float softplus = x > 20.0f ? x : log1pf(expf(x));
                    gates_t[h] = expf(ctx->ssm_a[h] * softplus);
                }
            }
            size_t g_beg = 0, g_end = n_groups;
            qwen4_omp_range(n_groups, tid, nth, &g_beg, &g_end);
            for (size_t tg = g_beg; tg < g_end; tg++) {
                int t = (int)(tg / 64u);
                int g = (int)(tg % 64u);
                int c0 = g * QWEN4_SSM_STATE_DIM;
                int hist_t = (tree_fork && t == 2) ? 1 : t;
                const float *s0 = (hist_t - 3 < 0) ? (prev_hist + (size_t)(hist_t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 3) * 12288u);
                const float *s1 = (hist_t - 2 < 0) ? (prev_hist + (size_t)(hist_t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 2) * 12288u);
                const float *s2 = (hist_t - 1 < 0) ? (prev_hist + (size_t)(hist_t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 1) * 12288u);
                const float *s3 = qkvz + (size_t) t * 12288u;
                float *dst = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS + c0;
#if defined(__x86_64__)
                if (ctx->owned_conv_t && qwen4_x86_get_kernels()->has_avx2) {
                    const float *ct = ctx->owned_conv_t;
                    ssm_conv1d_128_x86(dst, s0 + c0, s1 + c0, s2 + c0, s3 + c0,
                                       ct + 0u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 1u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 2u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 3u * QWEN4_SSM_CONV_CHANNELS + c0);
                } else
#endif
                {
                    for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) {
                        int c = c0 + d;
                        const float *w = ctx->conv1d_weight + (size_t) c * 4u;
                        dst[d] = w[0] * s0[c] + w[1] * s1[c] + w[2] * s2[c] + w[3] * s3[c];
                    }
                }
#if defined(__x86_64__)
                if (qwen4_x86_get_kernels()->silu_vec) {
                    qwen4_x86_get_kernels()->silu_vec(dst, dst, QWEN4_SSM_STATE_DIM);
                } else
#endif
                {
                    for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) dst[d] = silu_f32(dst[d]);
                }
                if (g < 2 * QWEN4_SSM_K_HEADS) {
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->silu_vec) {
                        ssm_l2norm_128_x86(dst, ctx->rms_eps);
                    } else
#endif
                    {
                        float ss = 0.0f;
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) ss += dst[d] * dst[d];
                        float inv = 1.0f / sqrtf(ss + ctx->rms_eps);
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) dst[d] *= inv;
                    }
                }
            }
        }
    }

    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (out_snaps[s] && sidx >= 0 && sidx < seq_len) {
            for (int k = 0; k < 3; k++) {
                int src_t = sidx - 2 + k;
                const float *row = (src_t < 0)
                    ? (prev_hist + (size_t)(src_t + 3) * QWEN4_SSM_CONV_CHANNELS)
                    : (qkvz + (size_t) src_t * 12288u);
                memcpy(out_snaps[s]->conv_history + (size_t) k * QWEN4_SSM_CONV_CHANNELS,
                       row, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            }
        }
    }
    {
        const int end_t = tree_fork ? 1 : (seq_len - 1);
        for (int k = 0; k < 3; k++) {
            int src_t = end_t - 2 + k;
            const float *row = (src_t < 0)
                ? (prev_hist + (size_t)(src_t + 3) * QWEN4_SSM_CONV_CHANNELS)
                : (qkvz + (size_t) src_t * 12288u);
            memcpy(state->conv_history + (size_t) k * QWEN4_SSM_CONV_CHANNELS,
                   row, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        }
    }

    /* Phase 2: CoW-slab + L1-row-pinned recurrent update with multi-offset in-pass export
     * (`vllm#75424` dual/multi-checkpoint export directly from the live FP32 accumulator):
     *   - Updates `work_slab` (reused in-place when `refcnt == 1`!) across `0 .. seq_len - 1`.
     *   - Exports any intra-chunk snapshot `snap_indices[s] < seq_len - 1` straight from L1
     *     `work_row` (`512 B`) into its own CoW slab, and retains `work_slab` by O(1) refcount
     *     when `snap_indices[s] == seq_len - 1`! */
    const int old_slab = state->active_slab;
    int work_slab = old_slab;
    int snap_slabs[QWEN4_MAX_INLINE_SNAPS];
    float *snap_bases[QWEN4_MAX_INLINE_SNAPS];
    for (int s = 0; s < QWEN4_MAX_INLINE_SNAPS; s++) {
        snap_slabs[s] = -1;
        snap_bases[s] = NULL;
    }

    if (state->refcnt[old_slab] > 1) {
        work_slab = ssm_cow_claim_slab(state);
        if (work_slab < 0) goto out;
    }
    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (out_snaps[s] && sidx >= 0 && sidx < seq_len - 1) {
            int sl = ssm_cow_claim_slab(state);
            if (sl < 0) {
                for (int prev = 0; prev < s; prev++) {
                    if (snap_slabs[prev] >= 0) ssm_cow_release_slab(state, snap_slabs[prev]);
                }
                if (work_slab != old_slab) ssm_cow_release_slab(state, work_slab);
                goto out;
            }
            snap_slabs[s] = sl;
            snap_bases[s] = state->slabs[sl];
        }
    }

    const float *init_base = state->slabs[old_slab];
    float *work_base       = state->slabs[work_slab];

    const size_t head_elems = (size_t) QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM;
    const float inv_sqrt_dim = 1.0f / sqrtf((float) QWEN4_SSM_STATE_DIM);
    int fuse_core_q8 = (!use_wy_gdn && seq_len <= 16 && ctx->out_type == GGML_T_Q8_0 && !use_npu_ssm);
#if defined(QWEN4_HAVE_XE)
    if (fuse_core_q8 && qwen4_xe_is_enabled() && (size_t) seq_len >= xe_dense_min_rows())
        fuse_core_q8 = 0;
#endif
    uint8_t core_q8[16u * (4096u / 32u) * 34u];

    if (fuse_conv_wy) {
        /* Fused `(kh, kh + 16)` K-head-paired causal conv1d + WY Chunked GDN:
         *   - Zero `32 MiB` `conv` DRAM writes/reads (conv1d runs directly into L1/L2 `Q_blk/K_blk/V_blk`).
         *   - Computes `Q_blk`, `K_blk`, `KK_mat`, and `KQ_mat` ONCE per `kh` and shares them across
         *     both V-heads `h = kh` and `h = kh + 16` (-50% Q/K conv1d & dot products!). */
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t t_beg = 0, t_end = (size_t) seq_len;
            qwen4_omp_range((size_t) seq_len, tid, nth, &t_beg, &t_end);
            for (size_t t = t_beg; t < t_end; t++) {
                const float *ba_t = ba + t * 64u;
                float *gates_t = gates + t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + t * QWEN4_SSM_V_HEADS;
#if defined(__x86_64__)
                if (qwen4_x86_get_kernels()->sigmoid_vec) {
                    ssm_gates_betas_32_x86(ba_t, ctx->dt_bias, ctx->ssm_a,
                                           betas_t, gates_t, qwen4_x86_get_kernels()->sigmoid_vec);
                } else
#endif
                {
                    for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
                        betas_t[h] = sigmoid_f32(ba_t[h]);
                        float x = ba_t[QWEN4_SSM_V_HEADS + h] + ctx->dt_bias[h];
                        float softplus = x > 20.0f ? x : log1pf(expf(x));
                        gates_t[h] = expf(ctx->ssm_a[h] * softplus);
                    }
                }
            }
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(dynamic, 1) nowait
#endif
            for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) {
                float Q_blk[64][128], K_blk[64][128], V_blk[64][128];
                float KK_mat[64][64], KQ_mat[64][64];
                float Delta[64][128], P_mat[64][128], U_mat[64][128], L_mat[64][64], D_mat[64][64];
                double gamma[64];
#if defined(__x86_64__)
                float gamma_f[64];
#endif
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
#if defined(__x86_64__)
                            if (ctx->owned_conv_t && qwen4_x86_get_kernels()->has_avx2) {
                                const float *ct = ctx->owned_conv_t;
                                ssm_conv1d_128_x86(dst, s0 + ch0, s1 + ch0, s2 + ch0, s3 + ch0,
                                                   ct + 0u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                   ct + 1u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                   ct + 2u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                   ct + 3u * QWEN4_SSM_CONV_CHANNELS + ch0);
                            } else
#elif defined(__aarch64__)
                            if (ctx->owned_conv_t && qwen4_compact_hc_enabled()) {
                                const float *ct = ctx->owned_conv_t;
                                cix_ssm_conv1d_128_neon(dst, s0 + ch0, s1 + ch0, s2 + ch0, s3 + ch0,
                                                        ct + 0u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                        ct + 1u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                        ct + 2u * QWEN4_SSM_CONV_CHANNELS + ch0,
                                                        ct + 3u * QWEN4_SSM_CONV_CHANNELS + ch0);
                            } else
#endif
                            {
                                for (int d = 0; d < 128; d++) {
                                    int c = ch0 + d;
                                    const float *w = ctx->conv1d_weight + (size_t) c * 4u;
                                    dst[d] = w[0]*s0[c] + w[1]*s1[c] + w[2]*s2[c] + w[3]*s3[c];
                                }
                            }
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->silu_vec) {
                                qwen4_x86_get_kernels()->silu_vec(dst, dst, 128);
                                ssm_l2norm_128_x86(dst, ctx->rms_eps);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                cix_silu_vec_neon(dst, dst, 128);
                                float ss = 0.0f;
                                for (int d = 0; d < 128; d++) ss += dst[d] * dst[d];
                                float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss + ctx->rms_eps));
                                for (int d = 0; d < 128; d += 4) vst1q_f32(dst + d, vmulq_f32(vld1q_f32(dst + d), vinv));
                            } else
#endif
                            {
                                float ss = 0.0f;
                                for (int d = 0; d < 128; d++) { dst[d] = silu_f32(dst[d]); ss += dst[d] * dst[d]; }
                                float inv = 1.0f / sqrtf(ss + ctx->rms_eps);
                                for (int d = 0; d < 128; d++) dst[d] *= inv;
                            }
                        }
                    }

                    /* 2. Precompute `KK_mat` & `KQ_mat` ONCE for both V-heads `kh` and `kh + 16`! */
                    if (B >= 16 && !has_interior_snap) {
#if defined(__x86_64__)
                        if (qwen4_x86_get_kernels()->silu_vec) {
                            /* 4x4 register-tiled lower-triangular KK & KQ (4x fewer loads, zero microcoded vhaddps) */
                            for (int b = 0; b < B; b += 4) {
                                if (b + 3 < B) {
                                    int r = 0;
                                    for (; r + 3 < b; r += 4) {
                                        wy_gemm_4x4_x86(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                        K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                        &KK_mat[b+0][r], &KK_mat[b+1][r], &KK_mat[b+2][r], &KK_mat[b+3][r]);
                                        wy_gemm_4x4_x86(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                        Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                        &KQ_mat[b+0][r], &KQ_mat[b+1][r], &KQ_mat[b+2][r], &KQ_mat[b+3][r]);
                                    }
                                    for (int db = 0; db < 4; db++) {
                                        int bb = b + db;
                                        for (int rr = r; rr < bb; rr++)  KK_mat[bb][rr] = dot128_f32_x86(K_blk[rr], K_blk[bb]);
                                        for (int rr = r; rr <= bb; rr++) KQ_mat[bb][rr] = dot128_f32_x86(K_blk[rr], Q_blk[bb]);
                                    }
                                } else {
                                    for (int bb = b; bb < B; bb++) {
                                        for (int rr = 0; rr < bb; rr++)  KK_mat[bb][rr] = dot128_f32_x86(K_blk[rr], K_blk[bb]);
                                        for (int rr = 0; rr <= bb; rr++) KQ_mat[bb][rr] = dot128_f32_x86(K_blk[rr], Q_blk[bb]);
                                    }
                                }
                            }
                        } else
#elif defined(__aarch64__)
                        if (1) {
                            for (int b = 0; b < B; b += 4) {
                                if (b + 3 < B) {
                                    int r = 0;
                                    for (; r + 3 < b; r += 4) {
                                        wy_gemm_4x4_neon(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                         K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                         &KK_mat[b+0][r], &KK_mat[b+1][r], &KK_mat[b+2][r], &KK_mat[b+3][r]);
                                        wy_gemm_4x4_neon(K_blk[r+0], K_blk[r+1], K_blk[r+2], K_blk[r+3],
                                                         Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                         &KQ_mat[b+0][r], &KQ_mat[b+1][r], &KQ_mat[b+2][r], &KQ_mat[b+3][r]);
                                    }
                                    for (int db = 0; db < 4; db++) {
                                        int bb = b + db;
                                        for (int rr = r; rr < bb; rr++)  KK_mat[bb][rr] = dot128_f32_neon(K_blk[rr], K_blk[bb]);
                                        for (int rr = r; rr <= bb; rr++) KQ_mat[bb][rr] = dot128_f32_neon(K_blk[rr], Q_blk[bb]);
                                    }
                                } else {
                                    for (int bb = b; bb < B; bb++) {
                                        for (int rr = 0; rr < bb; rr++)  KK_mat[bb][rr] = dot128_f32_neon(K_blk[rr], K_blk[bb]);
                                        for (int rr = 0; rr <= bb; rr++) KQ_mat[bb][rr] = dot128_f32_neon(K_blk[rr], Q_blk[bb]);
                                    }
                                }
                            }
                        } else
#endif
                        for (int b = 0; b < B; b++) {
                            for (int r = 0; r < b; r++) {
#if defined(__aarch64__)
                                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                                for (int i = 0; i < 128; i += 8) {
                                    a0 = vfmaq_f32(a0, vld1q_f32(K_blk[r] + i),     vld1q_f32(K_blk[b] + i));
                                    a1 = vfmaq_f32(a1, vld1q_f32(K_blk[r] + i + 4), vld1q_f32(K_blk[b] + i + 4));
                                }
                                KK_mat[b][r] = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__x86_64__)
                                if (qwen4_x86_get_kernels()->has_avx2) KK_mat[b][r] = dot128_f32_x86(K_blk[r], K_blk[b]);
                                else { float s = 0.0f; for (int i = 0; i < 128; i++) s += K_blk[r][i] * K_blk[b][i]; KK_mat[b][r] = s; }
#else
                                float s = 0.0f; for (int i = 0; i < 128; i++) s += K_blk[r][i] * K_blk[b][i]; KK_mat[b][r] = s;
#endif
                            }
                            for (int r = 0; r <= b; r++) {
#if defined(__aarch64__)
                                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                                for (int i = 0; i < 128; i += 8) {
                                    a0 = vfmaq_f32(a0, vld1q_f32(K_blk[r] + i),     vld1q_f32(Q_blk[b] + i));
                                    a1 = vfmaq_f32(a1, vld1q_f32(K_blk[r] + i + 4), vld1q_f32(Q_blk[b] + i + 4));
                                }
                                KQ_mat[b][r] = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__x86_64__)
                                if (qwen4_x86_get_kernels()->has_avx2) KQ_mat[b][r] = dot128_f32_x86(K_blk[r], Q_blk[b]);
                                else { float s = 0.0f; for (int i = 0; i < 128; i++) s += K_blk[r][i] * Q_blk[b][i]; KQ_mat[b][r] = s; }
#else
                                float s = 0.0f; for (int i = 0; i < 128; i++) s += K_blk[r][i] * Q_blk[b][i]; KQ_mat[b][r] = s;
#endif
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
#if defined(__x86_64__)
                            if (ctx->owned_conv_t && qwen4_x86_get_kernels()->has_avx2) {
                                const float *ct = ctx->owned_conv_t;
                                ssm_conv1d_128_x86(dst, s0 + v_ch0, s1 + v_ch0, s2 + v_ch0, s3 + v_ch0,
                                                   ct + 0u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                   ct + 1u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                   ct + 2u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                   ct + 3u * QWEN4_SSM_CONV_CHANNELS + v_ch0);
                            } else
#elif defined(__aarch64__)
                            if (ctx->owned_conv_t && qwen4_compact_hc_enabled()) {
                                const float *ct = ctx->owned_conv_t;
                                cix_ssm_conv1d_128_neon(dst, s0 + v_ch0, s1 + v_ch0, s2 + v_ch0, s3 + v_ch0,
                                                        ct + 0u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                        ct + 1u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                        ct + 2u * QWEN4_SSM_CONV_CHANNELS + v_ch0,
                                                        ct + 3u * QWEN4_SSM_CONV_CHANNELS + v_ch0);
                            } else
#endif
                            {
                                for (int d = 0; d < 128; d++) {
                                    int c = v_ch0 + d;
                                    const float *w = ctx->conv1d_weight + (size_t) c * 4u;
                                    dst[d] = w[0]*s0[c] + w[1]*s1[c] + w[2]*s2[c] + w[3]*s3[c];
                                }
                            }
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->silu_vec) {
                                qwen4_x86_get_kernels()->silu_vec(dst, dst, 128);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                cix_silu_vec_neon(dst, dst, 128);
                            } else
#endif
                            {
                                for (int d = 0; d < 128; d++) dst[d] = silu_f32(dst[d]);
                            }
                        }

                        if (B < 16 || has_interior_snap) {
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
                                    float dot = 0.0f, delta, attn = 0.0f;
#ifdef __ARM_FEATURE_SVE
                                    dot = gdn_scale_dot_cow_128(dst_row, src_row, k, gate_ht);
                                    delta = (vj - dot) * beta_ht;
                                    attn = gdn_mad_dot_128(dst_row, k, delta, q);
#elif defined(__x86_64__)
                                    if (fast_recurrence) {
                                        dot = gdn_scale_dot_cow_x86(dst_row, src_row, k, gate_ht);
                                        delta = (vj - dot) * beta_ht;
                                        attn = gdn_mad_dot_x86(dst_row, k, delta, q);
                                    } else
#endif
#ifndef __ARM_FEATURE_SVE
                                    {
                                        for (int i = 0; i < 128; i++) { float v = src_row[i] * gate_ht; dst_row[i] = v; dot += v * k[i]; }
                                        delta = (vj - dot) * beta_ht;
                                        for (int i = 0; i < 128; i++) dst_row[i] += delta * k[i];
                                        for (int i = 0; i < 128; i++) attn += dst_row[i] * q[i];
                                    }
#endif
                                    core[(size_t) t * 4096u + h * 128 + j] = attn * inv_sqrt_dim;
                                    for (int s = 0; s < n_snaps; s++) {
                                        if (snap_bases[s] && snap_indices[s] == t) {
                                            memcpy(snap_bases[s] + (size_t) h * head_elems + r_off, dst_row, 128u * sizeof(float));
                                        }
                                    }
                                }
                            }
                            for (int t = c0; t < c_end; t++) {
                                const float *z = qkvz + (size_t) t * 12288u + 8192u;
                                float *core_ht = core + (size_t) t * 4096u + h * 128;
                                rms_norm_inplace(core_ht, ctx->norm_weight, 128, ctx->rms_eps);
#if defined(__x86_64__)
                                if (qwen4_x86_get_kernels()->sigmoid_vec) {
                                    float sig_z[128];
                                    qwen4_x86_get_kernels()->sigmoid_vec(sig_z, z + h * 128, 128);
                                    for (int d = 0; d < 128; d++) core_ht[d] *= sig_z[d];
                                } else
#endif
                                {
                                    for (int d = 0; d < 128; d++) core_ht[d] *= sigmoid_f32(z[h * 128 + d]);
                                }
                            }
                            continue;
                        }

                        double g_acc = 0.0;
                        for (int b = 0; b < B; b++) {
                            const int t = c0 + b;
                            float g_t = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            beta_c[b] = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            g_acc += (g_t > 0.0f) ? (double) logf(g_t) : -1000.0;
                            gamma[b]   = g_acc;
#if defined(__x86_64__)
                            gamma_f[b] = (float) g_acc;
#endif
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
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_avx2) {
                                for (; b + 3 < B; b += 4) {
                                    wy_gemm_4x4_x86(s0, s1, s2, s3, K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                    &P_mat[b+0][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j]);
                                    wy_gemm_4x4_x86(s0, s1, s2, s3, Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                    &U_mat[b+0][j], &U_mat[b+1][j], &U_mat[b+2][j], &U_mat[b+3][j]);
                                }
                            }
#elif defined(__aarch64__)
                            for (; b + 3 < B; b += 4) {
                                wy_gemm_4x4_neon(s0, s1, s2, s3, K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                                 &P_mat[b+0][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j]);
                                wy_gemm_4x4_neon(s0, s1, s2, s3, Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                                 &U_mat[b+0][j], &U_mat[b+1][j], &U_mat[b+2][j], &U_mat[b+3][j]);
                            }
#endif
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

                        for (int b = 0; b < B; b++) {
                            const float bt = beta_c[b];
                            const float eg = egamma[b];
                            D_mat[b][b] = 1.0f;
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->silu_vec && gamma[b] > -80.0) {
                                wy_decay_l_row_x86(D_mat[b], L_mat[b], gamma_f, KK_mat[b], b, bt, gamma_f[b]);
                            } else
#endif
                            for (int r = 0; r < b; r++) {
                                float decay = (inv_egamma[r] != 0.0f && gamma[b] > -80.0)
                                            ? (eg * inv_egamma[r])
                                            : ((gamma[b] - gamma[r] < -88.0) ? 0.0f : expf((float)(gamma[b] - gamma[r])));
                                D_mat[b][r] = decay;
                                L_mat[b][r] = bt * decay * KK_mat[b][r];
                            }
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_avx2) {
                                wy_delta_row_x86(Delta, V_blk[b], P_mat[b], L_mat[b], b, bt, eg);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                float32x4_t vbt = vdupq_n_f32(bt), veg = vdupq_n_f32(eg);
                                for (int j = 0; j < 128; j += 16) {
                                    float32x4_t d0 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  0), veg, vld1q_f32(P_mat[b] + j +  0)));
                                    float32x4_t d1 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  4), veg, vld1q_f32(P_mat[b] + j +  4)));
                                    float32x4_t d2 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  8), veg, vld1q_f32(P_mat[b] + j +  8)));
                                    float32x4_t d3 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j + 12), veg, vld1q_f32(P_mat[b] + j + 12)));
                                    for (int r = 0; r < b; r++) {
                                        float lr = L_mat[b][r];
                                        d0 = vfmsq_n_f32(d0, vld1q_f32(Delta[r] + j +  0), lr);
                                        d1 = vfmsq_n_f32(d1, vld1q_f32(Delta[r] + j +  4), lr);
                                        d2 = vfmsq_n_f32(d2, vld1q_f32(Delta[r] + j +  8), lr);
                                        d3 = vfmsq_n_f32(d3, vld1q_f32(Delta[r] + j + 12), lr);
                                    }
                                    vst1q_f32(Delta[b] + j +  0, d0); vst1q_f32(Delta[b] + j +  4, d1);
                                    vst1q_f32(Delta[b] + j +  8, d2); vst1q_f32(Delta[b] + j + 12, d3);
                                }
                            } else
#endif
                            {
                                for (int j = 0; j < 128; j++) {
                                    float dj = bt * (V_blk[b][j] - eg * P_mat[b][j]);
                                    for (int r = 0; r < b; r++) dj -= L_mat[b][r] * Delta[r][j];
                                    Delta[b][j] = dj;
                                }
                            }
                        }

                        for (int b = 0; b < B; b++) {
                            float *core_ht = core + (size_t)(c0 + b) * 4096u + h * 128;
                            const float eg = egamma[b];
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_avx2) {
                                wy_kq_l_row_x86(L_mat[b], D_mat[b], KQ_mat[b], b);
                                wy_core_row_x86(core_ht, U_mat[b], Delta, L_mat[b], b, eg, inv_sqrt_dim);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                int r0 = 0;
                                for (; r0 + 4 <= b + 1; r0 += 4)
                                    vst1q_f32(L_mat[b] + r0, vmulq_f32(vld1q_f32(D_mat[b] + r0), vld1q_f32(KQ_mat[b] + r0)));
                                for (; r0 <= b; r0++) L_mat[b][r0] = D_mat[b][r0] * KQ_mat[b][r0];

                                float32x4_t veg = vdupq_n_f32(eg), vis = vdupq_n_f32(inv_sqrt_dim);
                                for (int j = 0; j < 128; j += 16) {
                                    float32x4_t o0 = vmulq_f32(veg, vld1q_f32(U_mat[b] + j +  0));
                                    float32x4_t o1 = vmulq_f32(veg, vld1q_f32(U_mat[b] + j +  4));
                                    float32x4_t o2 = vmulq_f32(veg, vld1q_f32(U_mat[b] + j +  8));
                                    float32x4_t o3 = vmulq_f32(veg, vld1q_f32(U_mat[b] + j + 12));
                                    for (int r = 0; r <= b; r++) {
                                        float mr = L_mat[b][r];
                                        o0 = vfmaq_n_f32(o0, vld1q_f32(Delta[r] + j +  0), mr);
                                        o1 = vfmaq_n_f32(o1, vld1q_f32(Delta[r] + j +  4), mr);
                                        o2 = vfmaq_n_f32(o2, vld1q_f32(Delta[r] + j +  8), mr);
                                        o3 = vfmaq_n_f32(o3, vld1q_f32(Delta[r] + j + 12), mr);
                                    }
                                    vst1q_f32(core_ht + j +  0, vmulq_f32(o0, vis));
                                    vst1q_f32(core_ht + j +  4, vmulq_f32(o1, vis));
                                    vst1q_f32(core_ht + j +  8, vmulq_f32(o2, vis));
                                    vst1q_f32(core_ht + j + 12, vmulq_f32(o3, vis));
                                }
                            } else
#endif
                            {
                                for (int r = 0; r <= b; r++) L_mat[b][r] = D_mat[b][r] * KQ_mat[b][r];
                                for (int j = 0; j < 128; j++) {
                                    float oj = eg * U_mat[b][j];
                                    for (int r = 0; r <= b; r++) oj += L_mat[b][r] * Delta[r][j];
                                    core_ht[j] = oj * inv_sqrt_dim;
                                }
                            }
                            const float *z = qkvz + (size_t)(c0 + b) * 12288u + 8192u;
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->sigmoid_vec) {
                                gdn_rmsnorm128_sigmoid_x86(core_ht, ctx->norm_weight, z + h * 128, ctx->rms_eps);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                cix_rms_norm_inplace_neon(core_ht, ctx->norm_weight, 128u, ctx->rms_eps);
                                float sig_z[128];
                                cix_sigmoid_vec_neon(sig_z, z + h * 128, 128u);
                                for (int d = 0; d < 128; d += 4)
                                    vst1q_f32(core_ht + d, vmulq_f32(vld1q_f32(core_ht + d), vld1q_f32(sig_z + d)));
                            } else
#endif
                            {
                                rms_norm_inplace(core_ht, ctx->norm_weight, 128, ctx->rms_eps);
                                for (int d = 0; d < 128; d++) core_ht[d] *= sigmoid_f32(z[h * 128 + d]);
                            }
                        }

                        for (int r = 0; r < B - 1; r++) {
                            float ds = D_mat[B - 1][r];
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_avx2) {
                                wy_scale_delta_128_x86(Delta[r], ds);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                for (int j = 0; j < 128; j += 4)
                                    vst1q_f32(Delta[r] + j, vmulq_n_f32(vld1q_f32(Delta[r] + j), ds));
                            } else
#endif
                            {
                                for (int j = 0; j < 128; j++) Delta[r][j] *= ds;
                            }
                        }
                        const float eg_end = egamma[B - 1];
                        for (int j = 0; j < 128; j += 4) {
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_avx2) {
                                wy_rank_b_update_x86(h_work, s_prev, K_blk, Delta, B, j, eg_end);
                            } else
#elif defined(__aarch64__)
                            if (qwen4_compact_hc_enabled()) {
                                float32x4_t veg = vdupq_n_f32(eg_end);
                                for (int i = 0; i < 128; i += 16) {
                                    float32x4_t s00 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  0));
                                    float32x4_t s01 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  4));
                                    float32x4_t s02 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  8));
                                    float32x4_t s03 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i + 12));
                                    float32x4_t s10 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  0));
                                    float32x4_t s11 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  4));
                                    float32x4_t s12 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  8));
                                    float32x4_t s13 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i + 12));
                                    float32x4_t s20 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  0));
                                    float32x4_t s21 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  4));
                                    float32x4_t s22 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  8));
                                    float32x4_t s23 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i + 12));
                                    float32x4_t s30 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  0));
                                    float32x4_t s31 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  4));
                                    float32x4_t s32 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  8));
                                    float32x4_t s33 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i + 12));
                                    for (int r = 0; r < B; r++) {
                                        float32x4_t k0 = vld1q_f32(K_blk[r] + i +  0), k1 = vld1q_f32(K_blk[r] + i +  4);
                                        float32x4_t k2 = vld1q_f32(K_blk[r] + i +  8), k3 = vld1q_f32(K_blk[r] + i + 12);
                                        float d0 = Delta[r][j + 0], d1 = Delta[r][j + 1];
                                        float d2 = Delta[r][j + 2], d3 = Delta[r][j + 3];
                                        s00 = vfmaq_n_f32(s00, k0, d0); s01 = vfmaq_n_f32(s01, k1, d0); s02 = vfmaq_n_f32(s02, k2, d0); s03 = vfmaq_n_f32(s03, k3, d0);
                                        s10 = vfmaq_n_f32(s10, k0, d1); s11 = vfmaq_n_f32(s11, k1, d1); s12 = vfmaq_n_f32(s12, k2, d1); s13 = vfmaq_n_f32(s13, k3, d1);
                                        s20 = vfmaq_n_f32(s20, k0, d2); s21 = vfmaq_n_f32(s21, k1, d2); s22 = vfmaq_n_f32(s22, k2, d2); s23 = vfmaq_n_f32(s23, k3, d2);
                                        s30 = vfmaq_n_f32(s30, k0, d3); s31 = vfmaq_n_f32(s31, k1, d3); s32 = vfmaq_n_f32(s32, k2, d3); s33 = vfmaq_n_f32(s33, k3, d3);
                                    }
                                    vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  0, s00); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  4, s01);
                                    vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  8, s02); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i + 12, s03);
                                    vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  0, s10); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  4, s11);
                                    vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  8, s12); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i + 12, s13);
                                    vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  0, s20); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  4, s21);
                                    vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  8, s22); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i + 12, s23);
                                    vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  0, s30); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  4, s31);
                                    vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  8, s32); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i + 12, s33);
                                }
                            } else
#endif
                            {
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
                        }

                        for (int s = 0; s < n_snaps; s++) {
                            if (snap_bases[s] && snap_indices[s] == c_end - 1) {
                                memcpy(snap_bases[s] + (size_t) h * head_elems, h_work, head_elems * sizeof(float));
                            }
                        }
                    }
                }
            }
        }
    } else if (use_wy_gdn) {
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t h_beg = 0, h_end = (size_t) QWEN4_SSM_V_HEADS;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS, tid, nth, &h_beg, &h_end);
            for (size_t h_u = h_beg; h_u < h_end; h_u++) {
                int h = (int) h_u;
                int kh = h % QWEN4_SSM_K_HEADS;
                const float *h_init = init_base + (size_t) h * head_elems;
                float *h_work       = work_base + (size_t) h * head_elems;

                /* [G5] WY Chunked Gated Delta-Net (`BT = 64`) */
                float Q_blk[64][128], K_blk[64][128], V_blk[64][128];
                float Delta[64][128], P_mat[64][128], L_mat[64][64], D_mat[64][64];
                double gamma[64];
                float egamma[64], inv_egamma[64], beta_c[64];

            for (int c0 = 0; c0 < seq_len; c0 += 64) {
                const int B = (c0 + 64 <= seq_len) ? 64 : (seq_len - c0);
                const int c_end = c0 + B;
                const float *s_prev = (c0 == 0) ? h_init : h_work;

                int has_interior_snap = 0;
                for (int s = 0; s < n_snaps; s++) {
                    int sidx = snap_indices[s];
                    if (snap_bases[s] && sidx >= c0 && sidx < c_end - 1) {
                        has_interior_snap = 1;
                        break;
                    }
                }

                if (B < 16 || has_interior_snap) {
                    /* Short tail or single chunk containing a non-64-aligned fine snapshot */
                    for (int j = 0; j < QWEN4_SSM_STATE_DIM; j++) {
                        const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                        float *dst_row = h_work + r_off;
                        for (int t = c0; t < c_end; t++) {
                            const float *src_row = (t == 0) ? (h_init + r_off) : dst_row;
                            const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                            const float gate_ht = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            const float beta_ht = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            const float *q = conv_t + kh * QWEN4_SSM_STATE_DIM;
                            const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                            const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
#ifdef __ARM_FEATURE_SVE
                            float dot = gdn_scale_dot_cow_128(dst_row, src_row, k, gate_ht);
                            float delta = (vj - dot) * beta_ht;
                            float attn = gdn_mad_dot_128(dst_row, k, delta, q);
#else
                            float dot = 0.0f, delta, attn = 0.0f;
#if defined(__x86_64__)
                            if (fast_recurrence) {
                                dot = gdn_scale_dot_cow_x86(dst_row, src_row, k, gate_ht);
                                delta = (vj - dot) * beta_ht;
                                attn = gdn_mad_dot_x86(dst_row, k, delta, q);
                            } else
#endif
                            {
                                for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
                                    float v = src_row[i] * gate_ht;
                                    dst_row[i] = v;
                                    dot += v * k[i];
                                }
                                delta = (vj - dot) * beta_ht;
                                for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) dst_row[i] += delta * k[i];
                                for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) attn += dst_row[i] * q[i];
                            }
#endif
                            core[(size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM + j] = attn * inv_sqrt_dim;
                            for (int s = 0; s < n_snaps; s++) {
                                if (snap_bases[s] && snap_indices[s] == t) {
                                    memcpy(snap_bases[s] + (size_t) h * head_elems + r_off,
                                           dst_row, QWEN4_SSM_STATE_DIM * sizeof(float));
                                }
                            }
                        }
                    }
                    for (int t = c0; t < c_end; t++) {
                        const float *z = qkvz + (size_t) t * 12288u + 8192u;
                        float *core_ht = core + (size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM;
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
#if defined(__x86_64__)
                        if (qwen4_x86_get_kernels()->sigmoid_vec) {
                            float sig_z[QWEN4_SSM_STATE_DIM];
                            qwen4_x86_get_kernels()->sigmoid_vec(sig_z, z + h * QWEN4_SSM_STATE_DIM, QWEN4_SSM_STATE_DIM);
                            for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) core_ht[d] *= sig_z[d];
                        } else
#endif
                        {
                            for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++)
                                core_ht[d] *= sigmoid_f32(z[h * QWEN4_SSM_STATE_DIM + d]);
                        }
                    }
                    continue;
                }

                /* 1. Gather contiguous [B x 128] Q, K, V tiles & cumulative log-decay ONCE into L1 */
                double g_acc = 0.0;
                for (int b = 0; b < B; b++) {
                    const int t = c0 + b;
                    const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                    memcpy(Q_blk[b], conv_t + kh * 128, 128u * sizeof(float));
                    memcpy(K_blk[b], conv_t + (QWEN4_SSM_K_HEADS + kh) * 128, 128u * sizeof(float));
                    memcpy(V_blk[b], conv_t + (2 * QWEN4_SSM_K_HEADS + h) * 128, 128u * sizeof(float));
                    float g_t = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                    beta_c[b] = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                    g_acc += (g_t > 0.0f) ? (double) logf(g_t) : -1000.0;
                    gamma[b]  = g_acc;
                    egamma[b] = (g_acc < -88.0) ? 0.0f : expf((float) g_acc);
                    inv_egamma[b] = (g_acc > -80.0) ? (1.0f / egamma[b]) : 0.0f;
                }

                /* 2. Compute P_mat[b][j] = (S_prev * K_blk[b]^T)_j via 4x4 NEON dot-GEMM */
                for (int j = 0; j < 128; j += 4) {
                    const float *s0 = s_prev + (size_t)(j + 0) * 128u;
                    const float *s1 = s_prev + (size_t)(j + 1) * 128u;
                    const float *s2 = s_prev + (size_t)(j + 2) * 128u;
                    const float *s3 = s_prev + (size_t)(j + 3) * 128u;
#if !defined(__aarch64__) && !defined(__x86_64__)
                    (void) s0; (void) s1; (void) s2; (void) s3;
#endif
                    int b = 0;
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_avx2) {
                        for (; b + 3 < B; b += 4) {
                            wy_gemm_4x4_x86(s0, s1, s2, s3, K_blk[b+0], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                            &P_mat[b+0][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j]);
                        }
                    }
#endif
#if defined(__aarch64__)
                    for (; b + 3 < B; b += 4) {
                        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < 128; i += 4) {
                            float32x4_t sv0 = vld1q_f32(s0 + i), sv1 = vld1q_f32(s1 + i);
                            float32x4_t sv2 = vld1q_f32(s2 + i), sv3 = vld1q_f32(s3 + i);
                            float32x4_t kv0 = vld1q_f32(K_blk[b + 0] + i), kv1 = vld1q_f32(K_blk[b + 1] + i);
                            float32x4_t kv2 = vld1q_f32(K_blk[b + 2] + i), kv3 = vld1q_f32(K_blk[b + 3] + i);
                            c00 = vfmaq_f32(c00, sv0, kv0); c01 = vfmaq_f32(c01, sv1, kv0); c02 = vfmaq_f32(c02, sv2, kv0); c03 = vfmaq_f32(c03, sv3, kv0);
                            c10 = vfmaq_f32(c10, sv0, kv1); c11 = vfmaq_f32(c11, sv1, kv1); c12 = vfmaq_f32(c12, sv2, kv1); c13 = vfmaq_f32(c13, sv3, kv1);
                            c20 = vfmaq_f32(c20, sv0, kv2); c21 = vfmaq_f32(c21, sv1, kv2); c22 = vfmaq_f32(c22, sv2, kv2); c23 = vfmaq_f32(c23, sv3, kv2);
                            c30 = vfmaq_f32(c30, sv0, kv3); c31 = vfmaq_f32(c31, sv1, kv3); c32 = vfmaq_f32(c32, sv2, kv3); c33 = vfmaq_f32(c33, sv3, kv3);
                        }
                        P_mat[b + 0][j + 0] = vaddvq_f32(c00); P_mat[b + 0][j + 1] = vaddvq_f32(c01);
                        P_mat[b + 0][j + 2] = vaddvq_f32(c02); P_mat[b + 0][j + 3] = vaddvq_f32(c03);
                        P_mat[b + 1][j + 0] = vaddvq_f32(c10); P_mat[b + 1][j + 1] = vaddvq_f32(c11);
                        P_mat[b + 1][j + 2] = vaddvq_f32(c12); P_mat[b + 1][j + 3] = vaddvq_f32(c13);
                        P_mat[b + 2][j + 0] = vaddvq_f32(c20); P_mat[b + 2][j + 1] = vaddvq_f32(c21);
                        P_mat[b + 2][j + 2] = vaddvq_f32(c22); P_mat[b + 2][j + 3] = vaddvq_f32(c23);
                        P_mat[b + 3][j + 0] = vaddvq_f32(c30); P_mat[b + 3][j + 1] = vaddvq_f32(c31);
                        P_mat[b + 3][j + 2] = vaddvq_f32(c32); P_mat[b + 3][j + 3] = vaddvq_f32(c33);
                    }
#endif
                    for (; b < B; b++) {
                        for (int dj = 0; dj < 4; dj++) {
                            const float *sr = s_prev + (size_t)(j + dj) * 128u;
                            float sum = 0.0f;
                            for (int i = 0; i < 128; i++) sum += sr[i] * K_blk[b][i];
                            P_mat[b][j + dj] = sum;
                        }
                    }
                }

                /* 3. Strictly lower-triangular L_mat[b][r] = beta_b * exp(gamma_b - gamma_r) * (K_r . K_b)
                 *    and forward substitution for Delta[b][0..127] */
                for (int b = 0; b < B; b++) {
                    const float bt = beta_c[b];
                    const float eg = egamma[b];
                    D_mat[b][b] = 1.0f;
                    for (int r = 0; r < b; r++) {
                        float decay;
                        if (inv_egamma[r] != 0.0f && gamma[b] > -80.0) {
                            decay = eg * inv_egamma[r];
                        } else {
                            double dg = gamma[b] - gamma[r];
                            decay = (dg < -88.0) ? 0.0f : expf((float) dg);
                        }
                        D_mat[b][r] = decay;
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < 128; i += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(K_blk[r] + i),     vld1q_f32(K_blk[b] + i));
                            a1 = vfmaq_f32(a1, vld1q_f32(K_blk[r] + i + 4), vld1q_f32(K_blk[b] + i + 4));
                        }
                        float kk = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__x86_64__)
                        float kk = 0.0f;
                        if (qwen4_x86_get_kernels()->has_avx2) kk = dot128_f32_x86(K_blk[r], K_blk[b]);
                        else for (int i = 0; i < 128; i++) kk += K_blk[r][i] * K_blk[b][i];
#else
                        float kk = 0.0f;
                        for (int i = 0; i < 128; i++) kk += K_blk[r][i] * K_blk[b][i];
#endif
                        L_mat[b][r] = bt * decay * kk;
                    }
#if defined(__aarch64__)
                    float32x4_t vbt = vdupq_n_f32(bt), veg = vdupq_n_f32(eg);
                    for (int j = 0; j < 128; j += 16) {
                        float32x4_t d0 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  0), veg, vld1q_f32(P_mat[b] + j +  0)));
                        float32x4_t d1 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  4), veg, vld1q_f32(P_mat[b] + j +  4)));
                        float32x4_t d2 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j +  8), veg, vld1q_f32(P_mat[b] + j +  8)));
                        float32x4_t d3 = vmulq_f32(vbt, vfmsq_f32(vld1q_f32(V_blk[b] + j + 12), veg, vld1q_f32(P_mat[b] + j + 12)));
                        for (int r = 0; r < b; r++) {
                            float lr = L_mat[b][r];
                            d0 = vfmsq_n_f32(d0, vld1q_f32(Delta[r] + j +  0), lr);
                            d1 = vfmsq_n_f32(d1, vld1q_f32(Delta[r] + j +  4), lr);
                            d2 = vfmsq_n_f32(d2, vld1q_f32(Delta[r] + j +  8), lr);
                            d3 = vfmsq_n_f32(d3, vld1q_f32(Delta[r] + j + 12), lr);
                        }
                        vst1q_f32(Delta[b] + j +  0, d0);
                        vst1q_f32(Delta[b] + j +  4, d1);
                        vst1q_f32(Delta[b] + j +  8, d2);
                        vst1q_f32(Delta[b] + j + 12, d3);
                    }
#elif defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_avx2) {
                        wy_delta_row_x86(Delta, V_blk[b], P_mat[b], L_mat[b], b, bt, eg);
                    } else {
                        for (int j = 0; j < 128; j++) {
                            float dj = bt * (V_blk[b][j] - eg * P_mat[b][j]);
                            for (int r = 0; r < b; r++) dj -= L_mat[b][r] * Delta[r][j];
                            Delta[b][j] = dj;
                        }
                    }
#else
                    for (int j = 0; j < 128; j++) {
                        float dj = bt * (V_blk[b][j] - eg * P_mat[b][j]);
                        for (int r = 0; r < b; r++) dj -= L_mat[b][r] * Delta[r][j];
                        Delta[b][j] = dj;
                    }
#endif
                }

                /* 4. Compute U_mat[b][j] = (S_prev * Q_blk[b]^T)_j into P_mat & causal M_mat into L_mat */
                for (int j = 0; j < 128; j += 4) {
                    const float *s0 = s_prev + (size_t)(j + 0) * 128u;
                    const float *s1 = s_prev + (size_t)(j + 1) * 128u;
                    const float *s2 = s_prev + (size_t)(j + 2) * 128u;
                    const float *s3 = s_prev + (size_t)(j + 3) * 128u;
#if !defined(__aarch64__) && !defined(__x86_64__)
                    (void) s0; (void) s1; (void) s2; (void) s3;
#endif
                    int b = 0;
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_avx2) {
                        for (; b + 3 < B; b += 4) {
                            wy_gemm_4x4_x86(s0, s1, s2, s3, Q_blk[b+0], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                            &P_mat[b+0][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j]);
                        }
                    }
#endif
#if defined(__aarch64__)
                    for (; b + 3 < B; b += 4) {
                        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < 128; i += 4) {
                            float32x4_t sv0 = vld1q_f32(s0 + i), sv1 = vld1q_f32(s1 + i);
                            float32x4_t sv2 = vld1q_f32(s2 + i), sv3 = vld1q_f32(s3 + i);
                            float32x4_t qv0 = vld1q_f32(Q_blk[b + 0] + i), qv1 = vld1q_f32(Q_blk[b + 1] + i);
                            float32x4_t qv2 = vld1q_f32(Q_blk[b + 2] + i), qv3 = vld1q_f32(Q_blk[b + 3] + i);
                            c00 = vfmaq_f32(c00, sv0, qv0); c01 = vfmaq_f32(c01, sv1, qv0); c02 = vfmaq_f32(c02, sv2, qv0); c03 = vfmaq_f32(c03, sv3, qv0);
                            c10 = vfmaq_f32(c10, sv0, qv1); c11 = vfmaq_f32(c11, sv1, qv1); c12 = vfmaq_f32(c12, sv2, qv1); c13 = vfmaq_f32(c13, sv3, qv1);
                            c20 = vfmaq_f32(c20, sv0, qv2); c21 = vfmaq_f32(c21, sv1, qv2); c22 = vfmaq_f32(c22, sv2, qv2); c23 = vfmaq_f32(c23, sv3, qv2);
                            c30 = vfmaq_f32(c30, sv0, qv3); c31 = vfmaq_f32(c31, sv1, qv3); c32 = vfmaq_f32(c32, sv2, qv3); c33 = vfmaq_f32(c33, sv3, qv3);
                        }
                        P_mat[b + 0][j + 0] = vaddvq_f32(c00); P_mat[b + 0][j + 1] = vaddvq_f32(c01);
                        P_mat[b + 0][j + 2] = vaddvq_f32(c02); P_mat[b + 0][j + 3] = vaddvq_f32(c03);
                        P_mat[b + 1][j + 0] = vaddvq_f32(c10); P_mat[b + 1][j + 1] = vaddvq_f32(c11);
                        P_mat[b + 1][j + 2] = vaddvq_f32(c12); P_mat[b + 1][j + 3] = vaddvq_f32(c13);
                        P_mat[b + 2][j + 0] = vaddvq_f32(c20); P_mat[b + 2][j + 1] = vaddvq_f32(c21);
                        P_mat[b + 2][j + 2] = vaddvq_f32(c22); P_mat[b + 2][j + 3] = vaddvq_f32(c23);
                        P_mat[b + 3][j + 0] = vaddvq_f32(c30); P_mat[b + 3][j + 1] = vaddvq_f32(c31);
                        P_mat[b + 3][j + 2] = vaddvq_f32(c32); P_mat[b + 3][j + 3] = vaddvq_f32(c33);
                    }
#endif
                    for (; b < B; b++) {
                        for (int dj = 0; dj < 4; dj++) {
                            const float *sr = s_prev + (size_t)(j + dj) * 128u;
                            float sum = 0.0f;
                            for (int i = 0; i < 128; i++) sum += sr[i] * Q_blk[b][i];
                            P_mat[b][j + dj] = sum;
                        }
                    }
                }

                for (int b = 0; b < B; b++) {
                    float *core_ht = core + (size_t)(c0 + b) * 4096u + h * 128;
                    const float eg = egamma[b];
                    for (int r = 0; r <= b; r++) {
                        float decay = D_mat[b][r];
#if defined(__aarch64__)
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < 128; i += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(K_blk[r] + i),     vld1q_f32(Q_blk[b] + i));
                            a1 = vfmaq_f32(a1, vld1q_f32(K_blk[r] + i + 4), vld1q_f32(Q_blk[b] + i + 4));
                        }
                        float kq = vaddvq_f32(vaddq_f32(a0, a1));
#elif defined(__x86_64__)
                        float kq = 0.0f;
                        if (qwen4_x86_get_kernels()->has_avx2) kq = dot128_f32_x86(K_blk[r], Q_blk[b]);
                        else for (int i = 0; i < 128; i++) kq += K_blk[r][i] * Q_blk[b][i];
#else
                        float kq = 0.0f;
                        for (int i = 0; i < 128; i++) kq += K_blk[r][i] * Q_blk[b][i];
#endif
                        L_mat[b][r] = decay * kq;
                    }
#if defined(__aarch64__)
                    float32x4_t veg = vdupq_n_f32(eg), vis = vdupq_n_f32(inv_sqrt_dim);
                    for (int j = 0; j < 128; j += 16) {
                        float32x4_t o0 = vmulq_f32(veg, vld1q_f32(P_mat[b] + j +  0));
                        float32x4_t o1 = vmulq_f32(veg, vld1q_f32(P_mat[b] + j +  4));
                        float32x4_t o2 = vmulq_f32(veg, vld1q_f32(P_mat[b] + j +  8));
                        float32x4_t o3 = vmulq_f32(veg, vld1q_f32(P_mat[b] + j + 12));
                        for (int r = 0; r <= b; r++) {
                            float mr = L_mat[b][r];
                            o0 = vfmaq_n_f32(o0, vld1q_f32(Delta[r] + j +  0), mr);
                            o1 = vfmaq_n_f32(o1, vld1q_f32(Delta[r] + j +  4), mr);
                            o2 = vfmaq_n_f32(o2, vld1q_f32(Delta[r] + j +  8), mr);
                            o3 = vfmaq_n_f32(o3, vld1q_f32(Delta[r] + j + 12), mr);
                        }
                        vst1q_f32(core_ht + j +  0, vmulq_f32(o0, vis));
                        vst1q_f32(core_ht + j +  4, vmulq_f32(o1, vis));
                        vst1q_f32(core_ht + j +  8, vmulq_f32(o2, vis));
                        vst1q_f32(core_ht + j + 12, vmulq_f32(o3, vis));
                    }
#elif defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_avx2) {
                        wy_core_row_x86(core_ht, P_mat[b], Delta, L_mat[b], b, eg, inv_sqrt_dim);
                    } else {
                        for (int j = 0; j < 128; j++) {
                            float oj = eg * P_mat[b][j];
                            for (int r = 0; r <= b; r++) oj += L_mat[b][r] * Delta[r][j];
                            core_ht[j] = oj * inv_sqrt_dim;
                        }
                    }
#else
                    for (int j = 0; j < 128; j++) {
                        float oj = eg * P_mat[b][j];
                        for (int r = 0; r <= b; r++) oj += L_mat[b][r] * Delta[r][j];
                        core_ht[j] = oj * inv_sqrt_dim;
                    }
#endif
                    /* Fuse RMSNorm + sigmoid(z) while `core_ht` [128] is hot in L1d cache! */
                    {
                        const float *z = qkvz + (size_t)(c0 + b) * 12288u + 8192u;
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
#if defined(__x86_64__)
                        if (qwen4_x86_get_kernels()->sigmoid_vec) {
                            float sig_z[QWEN4_SSM_STATE_DIM];
                            qwen4_x86_get_kernels()->sigmoid_vec(sig_z, z + h * QWEN4_SSM_STATE_DIM, QWEN4_SSM_STATE_DIM);
                            for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) core_ht[d] *= sig_z[d];
                        } else
#endif
                        {
                            for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++)
                                core_ht[d] *= sigmoid_f32(z[h * QWEN4_SSM_STATE_DIM + d]);
                        }
                    }
                }

                /* 5. Rank-B end-of-chunk state update: h_work = exp(gamma_{B-1}) * s_prev + Delta_scaled^T * K_blk */
                for (int r = 0; r < B - 1; r++) {
                    double dg = gamma[B - 1] - gamma[r];
                    float ds = (dg < -88.0) ? 0.0f : expf((float) dg);
                    for (int j = 0; j < 128; j++) Delta[r][j] *= ds;
                }
                const float eg_end = egamma[B - 1];
                for (int j = 0; j < 128; j += 4) {
#if defined(__aarch64__)
                    float32x4_t veg = vdupq_n_f32(eg_end);
                    for (int i = 0; i < 128; i += 16) {
                        float32x4_t s00 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  0));
                        float32x4_t s01 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  4));
                        float32x4_t s02 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i +  8));
                        float32x4_t s03 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 0) * 128u + i + 12));
                        float32x4_t s10 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  0));
                        float32x4_t s11 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  4));
                        float32x4_t s12 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i +  8));
                        float32x4_t s13 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 1) * 128u + i + 12));
                        float32x4_t s20 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  0));
                        float32x4_t s21 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  4));
                        float32x4_t s22 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i +  8));
                        float32x4_t s23 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 2) * 128u + i + 12));
                        float32x4_t s30 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  0));
                        float32x4_t s31 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  4));
                        float32x4_t s32 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i +  8));
                        float32x4_t s33 = vmulq_f32(veg, vld1q_f32(s_prev + (size_t)(j + 3) * 128u + i + 12));
                        for (int r = 0; r < B; r++) {
                            float32x4_t k0 = vld1q_f32(K_blk[r] + i +  0), k1 = vld1q_f32(K_blk[r] + i +  4);
                            float32x4_t k2 = vld1q_f32(K_blk[r] + i +  8), k3 = vld1q_f32(K_blk[r] + i + 12);
                            float d0 = Delta[r][j + 0], d1 = Delta[r][j + 1];
                            float d2 = Delta[r][j + 2], d3 = Delta[r][j + 3];
                            s00 = vfmaq_n_f32(s00, k0, d0); s01 = vfmaq_n_f32(s01, k1, d0); s02 = vfmaq_n_f32(s02, k2, d0); s03 = vfmaq_n_f32(s03, k3, d0);
                            s10 = vfmaq_n_f32(s10, k0, d1); s11 = vfmaq_n_f32(s11, k1, d1); s12 = vfmaq_n_f32(s12, k2, d1); s13 = vfmaq_n_f32(s13, k3, d1);
                            s20 = vfmaq_n_f32(s20, k0, d2); s21 = vfmaq_n_f32(s21, k1, d2); s22 = vfmaq_n_f32(s22, k2, d2); s23 = vfmaq_n_f32(s23, k3, d2);
                            s30 = vfmaq_n_f32(s30, k0, d3); s31 = vfmaq_n_f32(s31, k1, d3); s32 = vfmaq_n_f32(s32, k2, d3); s33 = vfmaq_n_f32(s33, k3, d3);
                        }
                        vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  0, s00); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  4, s01);
                        vst1q_f32(h_work + (size_t)(j + 0) * 128u + i +  8, s02); vst1q_f32(h_work + (size_t)(j + 0) * 128u + i + 12, s03);
                        vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  0, s10); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  4, s11);
                        vst1q_f32(h_work + (size_t)(j + 1) * 128u + i +  8, s12); vst1q_f32(h_work + (size_t)(j + 1) * 128u + i + 12, s13);
                        vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  0, s20); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  4, s21);
                        vst1q_f32(h_work + (size_t)(j + 2) * 128u + i +  8, s22); vst1q_f32(h_work + (size_t)(j + 2) * 128u + i + 12, s23);
                        vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  0, s30); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  4, s31);
                        vst1q_f32(h_work + (size_t)(j + 3) * 128u + i +  8, s32); vst1q_f32(h_work + (size_t)(j + 3) * 128u + i + 12, s33);
                    }
#elif defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_avx2) {
                        wy_rank_b_update_x86(h_work, s_prev, K_blk, Delta, B, j, eg_end);
                    } else {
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
#else
                    for (int dj = 0; dj < 4; dj++) {
                        float *dr = h_work + (size_t)(j + dj) * 128u;
                        const float *sr = s_prev + (size_t)(j + dj) * 128u;
                        for (int i = 0; i < 128; i++) dr[i] = eg_end * sr[i];
                        for (int r = 0; r < B; r++) {
                            float d_rj = Delta[r][j + dj];
                            for (int i = 0; i < 128; i++) dr[i] += d_rj * K_blk[r][i];
                        }
                    }
#endif
                }

                /* Export any chunk-boundary `vllm#75424` snapshots (`63, 127, 191, 255, ...`) */
                for (int s = 0; s < n_snaps; s++) {
                    if (snap_bases[s] && snap_indices[s] == c_end - 1) {
                        memcpy(snap_bases[s] + (size_t) h * head_elems,
                               h_work, head_elems * sizeof(float));
                    }
                }
            }
            }
        }
    } else {
        /* Short-batch decode & speculative verify (`T = 1..31`):
         * Single OpenMP team fuses Phase 1 (`ba -> gates/betas + conv1d + L2norm`),
         * Phase 2 (`128` 32-row L1d-pinned recurrence tiles + non-temporal CoW slab stores),
         * and Phase 3 (`RMSNorm * sigmoid(z) + core_q8`), eliminating 30 fork-joins/pass
         * and 60 MiB of cold CoW-slab RFO DRAM reads! */
        const size_t n_groups = (size_t) seq_len * 64u;
#if defined(__x86_64__)
        const int stream_work = (work_base != init_base);
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            for (int t = tid; t < seq_len; t += nth) {
                const float *ba_t = ba + (size_t) t * 64u;
                float *gates_t = gates + (size_t) t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + (size_t) t * QWEN4_SSM_V_HEADS;
                for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
                    betas_t[h] = sigmoid_f32(ba_t[h]);
                    float x = ba_t[QWEN4_SSM_V_HEADS + h] + ctx->dt_bias[h];
                    float softplus = x > 20.0f ? x : log1pf(expf(x));
                    gates_t[h] = expf(ctx->ssm_a[h] * softplus);
                }
            }
            size_t g_beg = 0, g_end = n_groups;
            qwen4_omp_range(n_groups, tid, nth, &g_beg, &g_end);
            for (size_t tg = g_beg; tg < g_end; tg++) {
                int t = (int)(tg / 64u);
                int g = (int)(tg % 64u);
                int c0 = g * QWEN4_SSM_STATE_DIM;
                int hist_t = (tree_fork && t == 2) ? 1 : t;
                const float *s0 = (hist_t - 3 < 0) ? (prev_hist + (size_t)(hist_t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 3) * 12288u);
                const float *s1 = (hist_t - 2 < 0) ? (prev_hist + (size_t)(hist_t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 2) * 12288u);
                const float *s2 = (hist_t - 1 < 0) ? (prev_hist + (size_t)(hist_t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 1) * 12288u);
                const float *s3 = qkvz + (size_t) t * 12288u;
                float *dst = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS + c0;
#if defined(__x86_64__)
                if (ctx->owned_conv_t && qwen4_x86_get_kernels()->has_avx2) {
                    const float *ct = ctx->owned_conv_t;
                    ssm_conv1d_128_x86(dst, s0 + c0, s1 + c0, s2 + c0, s3 + c0,
                                       ct + 0u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 1u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 2u * QWEN4_SSM_CONV_CHANNELS + c0,
                                       ct + 3u * QWEN4_SSM_CONV_CHANNELS + c0);
                } else
#elif defined(__aarch64__)
                if (ctx->owned_conv_t && qwen4_compact_hc_enabled()) {
                    const float *ct = ctx->owned_conv_t;
                    cix_ssm_conv1d_128_neon(dst, s0 + c0, s1 + c0, s2 + c0, s3 + c0,
                                            ct + 0u * QWEN4_SSM_CONV_CHANNELS + c0,
                                            ct + 1u * QWEN4_SSM_CONV_CHANNELS + c0,
                                            ct + 2u * QWEN4_SSM_CONV_CHANNELS + c0,
                                            ct + 3u * QWEN4_SSM_CONV_CHANNELS + c0);
                } else
#endif
                {
                    for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) {
                        int c = c0 + d;
                        const float *w = ctx->conv1d_weight + (size_t) c * 4u;
                        dst[d] = w[0] * s0[c] + w[1] * s1[c] + w[2] * s2[c] + w[3] * s3[c];
                    }
                }
#if defined(__x86_64__)
                if (qwen4_x86_get_kernels()->silu_vec) {
                    qwen4_x86_get_kernels()->silu_vec(dst, dst, QWEN4_SSM_STATE_DIM);
                } else
#elif defined(__aarch64__)
                if (qwen4_compact_hc_enabled()) {
                    cix_silu_vec_neon(dst, dst, QWEN4_SSM_STATE_DIM);
                } else
#endif
                {
                    for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) dst[d] = silu_f32(dst[d]);
                }
                if (g < 2 * QWEN4_SSM_K_HEADS) {
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->silu_vec) {
                        ssm_l2norm_128_x86(dst, ctx->rms_eps);
                    } else
#endif
                    {
                        float ss = 0.0f;
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) ss += dst[d] * dst[d];
                        float inv = 1.0f / sqrtf(ss + ctx->rms_eps);
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) dst[d] *= inv;
                    }
                }
            }
#ifdef _OPENMP
#pragma omp barrier
#endif
            size_t tile_beg = 0, tile_end = (size_t) QWEN4_SSM_V_HEADS * 4u;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS * 4u, tid, nth, &tile_beg, &tile_end);
            for (size_t tile = tile_beg; tile < tile_end; tile++) {
                const int h  = (int)(tile / 4u);
                const int kh = h % QWEN4_SSM_K_HEADS;
                const int j0 = (int)(tile % 4u) * 32;
                const int j1 = j0 + 32;
                const float *h_init = init_base + (size_t) h * head_elems;
                float *h_work       = work_base + (size_t) h * head_elems;

                for (int j = j0; j < j1; j++) {
                    const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                    float *dst_row = h_work + r_off;
                    float row_l1[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                    float branch2_row[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                    int next_s = 0;
                    while (next_s < n_snaps && snap_indices[next_s] < 0) next_s++;

                    for (int t = 0; t < seq_len; t++) {
                        const float *src_row = (t == 0) ? (h_init + r_off)
                                             : ((tree_fork && t == 2)
                                                ? (snap_bases[0] + (size_t) h * head_elems + r_off)
                                                : row_l1);
                        float *cur_dst = (tree_fork && t == 2) ? branch2_row : row_l1;
                        const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                        const float gate_ht = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                        const float beta_ht = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                        const float *q = conv_t + kh * QWEN4_SSM_STATE_DIM;
                        const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                        const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
#ifdef __ARM_FEATURE_SVE
                        float dot = gdn_scale_dot_cow_128(cur_dst, src_row, k, gate_ht);
                        float delta = (vj - dot) * beta_ht;
                        float attn = gdn_mad_dot_128(cur_dst, k, delta, q);
#else
                        float dot = 0.0f, delta, attn = 0.0f;
#if defined(__x86_64__)
                        if (fast_recurrence) {
                            dot = gdn_scale_dot_cow_x86(cur_dst, src_row, k, gate_ht);
                            delta = (vj - dot) * beta_ht;
                            attn = gdn_mad_dot_x86(cur_dst, k, delta, q);
                        } else
#endif
                        {
                            for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
                                float v = src_row[i] * gate_ht;
                                cur_dst[i] = v;
                                dot += v * k[i];
                            }
                            delta = (vj - dot) * beta_ht;
                            for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) cur_dst[i] += delta * k[i];
                            for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) attn += cur_dst[i] * q[i];
                        }
#endif
                        core[(size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM + j] = attn * inv_sqrt_dim;

                        while (next_s < n_snaps && snap_indices[next_s] == t) {
                            if (snap_bases[next_s]) {
                                float *s_dst = snap_bases[next_s] + (size_t) h * head_elems + r_off;
#if defined(__x86_64__)
                                if (qwen4_x86_get_kernels()->has_avx2 && (((uintptr_t) s_dst & 31u) == 0)) {
                                    gdn_stream128_x86(s_dst, cur_dst);
                                } else
#endif
                                {
                                    memcpy(s_dst, cur_dst, QWEN4_SSM_STATE_DIM * sizeof(float));
                                }
                            }
                            next_s++;
                        }
                    }
#if defined(__x86_64__)
                    if (stream_work && qwen4_x86_get_kernels()->has_avx2 && (((uintptr_t) dst_row & 31u) == 0)) {
                        gdn_stream128_x86(dst_row, row_l1);
                    } else
#endif
                    {
                        memcpy(dst_row, row_l1, QWEN4_SSM_STATE_DIM * sizeof(float));
                    }
                }
            }
#if defined(__x86_64__)
            if ((n_snaps > 0 || stream_work) && qwen4_x86_get_kernels()->has_avx2) _mm_sfence();
#endif
#ifdef _OPENMP
#pragma omp barrier
#endif
            size_t h_beg = 0, h_end = (size_t) QWEN4_SSM_V_HEADS;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS, tid, nth, &h_beg, &h_end);
            for (size_t h_u = h_beg; h_u < h_end; h_u++) {
                int h = (int) h_u;
                for (int t = 0; t < seq_len; t++) {
                    const float *z = qkvz + (size_t) t * 12288u + 8192u;
                    float *core_ht = core + (size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM;
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->sigmoid_vec) {
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
                        float sig_z[QWEN4_SSM_STATE_DIM];
                        qwen4_x86_get_kernels()->sigmoid_vec(sig_z, z + h * QWEN4_SSM_STATE_DIM, QWEN4_SSM_STATE_DIM);
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++) core_ht[d] *= sig_z[d];
                    } else
#elif defined(__aarch64__)
                    if (qwen4_compact_hc_enabled()) {
                        cix_rms_norm_inplace_neon(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
                        float sig_z[QWEN4_SSM_STATE_DIM];
                        cix_sigmoid_vec_neon(sig_z, z + h * QWEN4_SSM_STATE_DIM, QWEN4_SSM_STATE_DIM);
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d += 4)
                            vst1q_f32(core_ht + d, vmulq_f32(vld1q_f32(core_ht + d), vld1q_f32(sig_z + d)));
                    } else
#endif
                    {
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
                        for (int d = 0; d < QWEN4_SSM_STATE_DIM; d++)
                            core_ht[d] *= sigmoid_f32(z[h * QWEN4_SSM_STATE_DIM + d]);
                    }
                    if (fuse_core_q8) {
                        q8_0_quant_row(core_ht,
                                       core_q8 + (size_t) t * (128u * 34u) + (size_t) h * (4u * 34u),
                                       128u);
                    }
                }
            }
        }
    }

    if (work_slab != old_slab) {
        ssm_cow_release_slab(state, old_slab);
    }
    state->active_slab = work_slab;
    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (!out_snaps[s] || sidx < 0 || sidx >= seq_len) continue;
        ssm_cow_snap_release(out_snaps[s]);
        if (snap_slabs[s] >= 0) {
            out_snaps[s]->owner    = state;
            out_snaps[s]->slab_idx = snap_slabs[s];
        } else {
            ssm_cow_snap_retain(state, out_snaps[s]);
        }
    }

    if (need_verify_conv) {
        size_t need = (size_t) seq_len;
        if (need > ctx->verify_cap) {
            float *vq = realloc(ctx->verify_qkv,   need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            float *vc = realloc(ctx->verify_conv,  need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            float *vg = realloc(ctx->verify_gates, need * QWEN4_SSM_V_HEADS * sizeof(float));
            float *vb = realloc(ctx->verify_betas, need * QWEN4_SSM_V_HEADS * sizeof(float));
            if (vq) ctx->verify_qkv   = vq;
            if (vc) ctx->verify_conv  = vc;
            if (vg) ctx->verify_gates = vg;
            if (vb) ctx->verify_betas = vb;
            if (!vq || !vc || !vg || !vb) goto out;
            ctx->verify_cap = need;
        }
        for (int t = 0; t < seq_len; t++) {
            memcpy(ctx->verify_qkv + (size_t) t * QWEN4_SSM_CONV_CHANNELS,
                   qkvz + (size_t) t * 12288u,
                   QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        }
        memcpy(ctx->verify_conv,  conv,  need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(ctx->verify_gates, gates, need * QWEN4_SSM_V_HEADS * sizeof(float));
        memcpy(ctx->verify_betas, betas, need * QWEN4_SSM_V_HEADS * sizeof(float));
        ctx->verify_len = need;
    }

    if (ctx->out_type == GGML_T_Q8_0) {
        if (fuse_core_q8) {
            if (matmul_q8_0_prequant_cpu(core_q8, (const uint8_t *) ctx->out_weight,
                                         output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
        } else {
            if (run_coop_out_q8_0(ctx->npu, use_npu_ssm, ctx->block_idx * 2 + 1,
                                  core, (const uint8_t *) ctx->out_weight,
                                  output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
        }
    } else if (matmul_any_f32(core, ctx->out_weight, ctx->out_type, output,
                              (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    rc = 0;
out:
    if (claimed_ws) __atomic_store_n(&g_ssm_ws_busy, 0, __ATOMIC_RELEASE);
    free(heap_ws);
    return rc;
}

int ssm_run_multi_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                     int seq_len, int n_snaps, const int *snap_indices,
                     qwen4_ssm_snapshot *const *out_snaps) {
    return ssm_run_impl(ctx, input, output, state_cache, seq_len, 0, n_snaps, snap_indices, out_snaps);
}

int ssm_run_tree2_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                     qwen4_ssm_snapshot *out_snap0) {
    const int s0 = 0;
    return ssm_run_impl(ctx, input, output, state_cache, 3, 1, 1, &s0, &out_snap0);
}

static int ssm_fast_forward_from(const ssm_ctx *ctx, void *state_cache, int start_step, int count) {
    if (!ctx || !state_cache || start_step < 0 || count < 0) return -1;
    if (count == 0) return 0;
    if (!ctx->verify_qkv || !ctx->verify_conv || !ctx->verify_gates || !ctx->verify_betas ||
        (size_t) (start_step + count) > ctx->verify_len) {
        return -1;
    }

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) state_cache;
    for (int step = start_step; step < start_step + count; step++) {
        const float *qkv = ctx->verify_qkv + (size_t) step * QWEN4_SSM_CONV_CHANNELS;
        memmove(state->conv_history,
                state->conv_history + QWEN4_SSM_CONV_CHANNELS,
                2u * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(state->conv_history + 2u * QWEN4_SSM_CONV_CHANNELS,
               qkv, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
    }

    const int old_slab = state->active_slab;
    int dst_slab = old_slab;
    if (state->refcnt[old_slab] > 1) {
        dst_slab = ssm_cow_claim_slab(state);
        if (dst_slab < 0) return -1;
    }
    const float *src_base = state->slabs[old_slab];
    float *dst_base       = state->slabs[dst_slab];
#if defined(__x86_64__)
    const int fast_recurrence = gdn_fast_recurrence_x86();
    const int stream_ff       = (dst_base != src_base);
#endif

    const size_t head_elems = (size_t) QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t t_beg = 0, t_end = (size_t) QWEN4_SSM_V_HEADS * 4u;
        qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS * 4u, tid, nth, &t_beg, &t_end);
        for (size_t tile = t_beg; tile < t_end; tile++) {
            int h  = (int)(tile / 4u);
            int kh = h % QWEN4_SSM_K_HEADS;
            int j0 = (int)(tile % 4u) * 32;
            const float *m_src = src_base + (size_t) h * head_elems;
            float *m_dst       = dst_base + (size_t) h * head_elems;
            for (int j = j0; j < j0 + 32; j++) {
                const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                float *dst_row = m_dst + r_off;
                float row_l1[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                for (int step = start_step; step < start_step + count; step++) {
                    const float *src_row = (step == start_step) ? (m_src + r_off) : row_l1;
                    const float *conv_t = ctx->verify_conv + (size_t) step * QWEN4_SSM_CONV_CHANNELS;
                    const float gate_ht = ctx->verify_gates[(size_t) step * QWEN4_SSM_V_HEADS + h];
                    const float beta_ht = ctx->verify_betas[(size_t) step * QWEN4_SSM_V_HEADS + h];
                    const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                    const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
#ifdef __ARM_FEATURE_SVE
                    float dot = gdn_scale_dot_cow_128(row_l1, src_row, k, gate_ht);
                    float delta = (vj - dot) * beta_ht;
                    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) row_l1[i] += delta * k[i];
#elif defined(__x86_64__)
                    if (fast_recurrence) {
                        float dot = gdn_scale_dot_cow_x86(row_l1, src_row, k, gate_ht);
                        float delta = (vj - dot) * beta_ht;
                        gdn_mad_only_x86(row_l1, k, delta);
                    } else {
                        float dot = 0.0f;
                        for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
                            float v = src_row[i] * gate_ht;
                            row_l1[i] = v;
                            dot += v * k[i];
                        }
                        float delta = (vj - dot) * beta_ht;
                        for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) row_l1[i] += delta * k[i];
                    }
#else
                    float dot = 0.0f;
                    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) {
                        float v = src_row[i] * gate_ht;
                        row_l1[i] = v;
                        dot += v * k[i];
                    }
                    float delta = (vj - dot) * beta_ht;
                    for (int i = 0; i < QWEN4_SSM_STATE_DIM; i++) row_l1[i] += delta * k[i];
#endif
                }
#if defined(__x86_64__)
                if (stream_ff && qwen4_x86_get_kernels()->has_avx2 && (((uintptr_t) dst_row & 31u) == 0)) {
                    gdn_stream128_x86(dst_row, row_l1);
                } else
#endif
                {
                    memcpy(dst_row, row_l1, QWEN4_SSM_STATE_DIM * sizeof(float));
                }
            }
        }
#if defined(__x86_64__)
        if (stream_ff && qwen4_x86_get_kernels()->has_avx2) _mm_sfence();
#endif
    }
    if (dst_slab != old_slab) {
        ssm_cow_release_slab(state, old_slab);
        state->active_slab = dst_slab;
    }
    return 0;
}

int ssm_fast_forward(const ssm_ctx *ctx, void *state_cache, int count) {
    return ssm_fast_forward_from(ctx, state_cache, 1, count);
}

int ssm_run_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
               int seq_len, int snap_idx, qwen4_ssm_snapshot *out_snap) {
    if (out_snap && snap_idx >= 0) {
        return ssm_run_multi_ex(ctx, input, output, state_cache, seq_len, 1, &snap_idx, &out_snap);
    }
    return ssm_run_multi_ex(ctx, input, output, state_cache, seq_len, 0, NULL, NULL);
}

int ssm_run(ssm_ctx *ctx, const float *input, float *output, void *state_cache, int seq_len) {
    return ssm_run_ex(ctx, input, output, state_cache, seq_len, -1, NULL);
}

void ssm_cleanup(ssm_ctx *ctx) {
    if (!ctx) return;
    free(ctx->verify_qkv);
    free(ctx->verify_conv);
    free(ctx->verify_gates);
    free(ctx->verify_betas);
    free(ctx->owned_conv_t);
    free(ctx->owned_ba_q8);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 4. Causal Gated QSA + Indexer Mixer (10 blocks: 3, 7, ..., 39)
 * ============================================================================ */

int attention_init(attention_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || (!qwen4_is_qsa_block(block_idx) && block_idx != QWEN4_N_BLOCKS)) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    ctx->rms_eps = rms_eps;

    const uint64_t q_dims[2]  = {2048, 8192};
    const uint64_t kv_dims[2] = {2048, 512};
    const uint64_t nm_dims[1] = {256};
    const uint64_t wo_dims[2] = {4096, 2048};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.attn_q.weight", block_idx);
    ctx->q_weight = require_linear_any(set, name, 2, q_dims, &ctx->q_type);
    snprintf(name, sizeof(name), "blk.%d.attn_k.weight", block_idx);
    ctx->k_weight = require_linear_any(set, name, 2, kv_dims, &ctx->k_type);
    snprintf(name, sizeof(name), "blk.%d.attn_v.weight", block_idx);
    ctx->v_weight = require_linear_any(set, name, 2, kv_dims, &ctx->v_type);
    snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", block_idx);
    ctx->q_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, nm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", block_idx);
    ctx->k_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, nm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.attn_output.weight", block_idx);
    ctx->output_weight = require_linear_any(set, name, 2, wo_dims, &ctx->output_type);

    const uint64_t iq_dims[2] = {2048, 512};
    const uint64_t ik_dims[2] = {2048, 128};
    const uint64_t in_dims[1] = {128};
    snprintf(name, sizeof(name), "blk.%d.indexer.q_proj.weight", block_idx);
    ctx->idx_q_proj = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, iq_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.k_proj.weight", block_idx);
    ctx->idx_k_proj = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, ik_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.q_norm.weight", block_idx);
    ctx->idx_q_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, in_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.k_norm.weight", block_idx);
    ctx->idx_k_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, in_dims, NULL);

    uint32_t base_bits = 0, topk = 0, ratio = 0;
    float base = 0.0f;
    uint32_t sections[4] = {0};
    size_t nsections = 0;
    size_t nratios = 0;
    uint32_t ratios[QWEN4_N_BLOCKS + 8] = {0};
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_f32(f, "qwen4exp.rope.freq_base", &base) == 0) break;
    }
    (void) base_bits;
    ctx->rope_base = base > 0.0f ? base : 10000000.0f;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u32_arr(f, "qwen4exp.rope.dimension_sections", sections, 4, &nsections) == 0) break;
    }
    if (nsections < 4) return -1;
    memcpy(ctx->rope_sections, sections, sizeof(sections));
    if (gguf_set_get_u32(set, "qwen4exp.attention.indexer.top_k", &topk) != 0) return -1;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u32_arr(f, "qwen4exp.attention.compress_ratios",
                             ratios, QWEN4_N_BLOCKS + 8, &nratios) == 0) break;
    }
    if (nratios < (size_t) (block_idx + 1) || ratios[block_idx] == 0) return -1;
    ratio = ratios[block_idx];
    /* KV checkpoint offsets and pooled state allocation assume four-token pools.
     * At most 2048 selected tokens plus three unpooled tail tokens fit. */
    if (ratio != 4u || topk < ratio || topk > 2048u) return -1;
    ctx->indexer_top_k = (int) topk;
    ctx->indexer_heads = QWEN4_INDEXER_HEADS;
    ctx->indexer_dim = QWEN4_INDEXER_DIM;
    ctx->indexer_kpool = (int) ratio;

    if (!ctx->q_weight || !ctx->k_weight || !ctx->v_weight ||
        !ctx->q_norm || !ctx->k_norm || !ctx->output_weight ||
        !ctx->idx_q_proj || !ctx->idx_k_proj || !ctx->idx_q_norm || !ctx->idx_k_norm ||
        ctx->indexer_top_k <= 0 || ctx->indexer_kpool <= 0) return -1;

    const double scale = pow((double) ctx->rope_base, -2.0 / (double) QWEN4_ROPE_DIM);
    for (int i = 0; i < QWEN4_ROPE_DIM / 2; i++) {
        ctx->rope_inv_freq[i] = pow(scale, i);
    }
    if (qwen4_compact_hc_enabled()) {
        ctx->owned_idx_q_q8 = compact_bf16_copy_q8((const uint16_t *) ctx->idx_q_proj, 512u, 2048u);
        ctx->owned_idx_k_q8 = compact_bf16_copy_q8((const uint16_t *) ctx->idx_k_proj, 128u, 2048u);
    }
    return 0;
}

void *qwen4_attention_state_create(size_t capacity) {
    if (capacity == 0) capacity = QWEN4_DEFAULT_CONTEXT;
    if (capacity > SIZE_MAX / (QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t))) return NULL;
    qwen4_attention_state *st = calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->capacity = capacity;
    size_t pool_capacity = (capacity + 3u) / 4u + 1u;
#if defined(__linux__)
    if (capacity >= 4096u) {
        size_t kb = capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t);
        size_t rb = capacity * QWEN4_INDEXER_DIM * sizeof(float);
        size_t pb = pool_capacity * QWEN4_INDEXER_DIM * sizeof(float);
        void *mk  = mmap(NULL, kb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mv  = mmap(NULL, kb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mir = mmap(NULL, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mip = mmap(NULL, pb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mk != MAP_FAILED && mv != MAP_FAILED && mir != MAP_FAILED && mip != MAP_FAILED) {
            /* Demand-paged anonymous mappings (no MADV_HUGEPAGE): untouched context pages
             * consume 0 B of physical RAM instead of faulting 6.4 GiB upfront at 128K! */
            st->k = (uint16_t *) mk;
            st->v = (uint16_t *) mv;
            st->index_raw = (float *) mir;
            st->index_pooled = (float *) mip;
            st->used_mmap = 1;
            return st;
        }
        if (mk  != MAP_FAILED) munmap(mk,  kb);
        if (mv  != MAP_FAILED) munmap(mv,  kb);
        if (mir != MAP_FAILED) munmap(mir, rb);
        if (mip != MAP_FAILED) munmap(mip, pb);
    }
#endif
    st->k = calloc(capacity * QWEN4_ATTN_KV_WIDTH, sizeof(uint16_t));
    st->v = calloc(capacity * QWEN4_ATTN_KV_WIDTH, sizeof(uint16_t));
    st->index_raw = calloc(capacity * QWEN4_INDEXER_DIM, sizeof(float));
    st->index_pooled = calloc(pool_capacity * QWEN4_INDEXER_DIM, sizeof(float));
    if (!st->k || !st->v || !st->index_raw || !st->index_pooled) {
        qwen4_attention_state_free(st);
        return NULL;
    }
    return st;
}

void qwen4_attention_state_reset(void *cache) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st) return;
    size_t touched = st->max_touched > st->n_tokens ? st->max_touched : st->n_tokens;
    if (touched > st->capacity) touched = st->capacity;
    st->n_tokens = 0;
    st->max_touched = 0;
    st->mrope_end = 0;
    st->rope_delta = 0;
    if (touched > 0) {
        size_t p_cap = (st->capacity + 3u) / 4u + 1u;
        size_t p_touched = touched / 4u + 2u;
        if (p_touched > p_cap) p_touched = p_cap;
#if defined(__linux__)
        if (st->used_mmap && touched >= 2048u) {
            size_t kb = touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t);
            size_t rb = touched * QWEN4_INDEXER_DIM * sizeof(float);
            size_t pb = p_touched * QWEN4_INDEXER_DIM * sizeof(float);
            (void) madvise(st->k, kb, MADV_DONTNEED);
            (void) madvise(st->v, kb, MADV_DONTNEED);
            (void) madvise(st->index_raw, rb, MADV_DONTNEED);
            (void) madvise(st->index_pooled, pb, MADV_DONTNEED);
            return;
        }
#endif
        if (st->k) memset(st->k, 0, touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->v) memset(st->v, 0, touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->index_raw) memset(st->index_raw, 0, touched * QWEN4_INDEXER_DIM * sizeof(float));
        if (st->index_pooled) memset(st->index_pooled, 0, p_touched * QWEN4_INDEXER_DIM * sizeof(float));
    }
}

void qwen4_attention_clear_mrope_from(void *cache, size_t from_pos) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || !st->mrope_pos) return;
    if (from_pos == 0) {
        st->mrope_end = 0;
        st->rope_delta = 0;
        return;
    }
    if (from_pos < st->mrope_end) {
        st->mrope_end = from_pos;
    }
    if (from_pos <= st->capacity) {
        int32_t prev_t = st->mrope_pos[(from_pos - 1u) * 3u + 0u];
        int32_t prev_h = st->mrope_pos[(from_pos - 1u) * 3u + 1u];
        int32_t prev_w = st->mrope_pos[(from_pos - 1u) * 3u + 2u];
        int32_t pmax = prev_t;
        if (prev_h > pmax) pmax = prev_h;
        if (prev_w > pmax) pmax = prev_w;
        st->rope_delta = (pmax + 1) - (int32_t) from_pos;
    }
}

int qwen4_attention_state_truncate(void *cache, size_t new_n_tokens) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || new_n_tokens > st->n_tokens || new_n_tokens > st->capacity) return -1;
    st->n_tokens = new_n_tokens;
    if (st->mrope_pos && new_n_tokens < st->mrope_end) {
        qwen4_attention_clear_mrope_from(st, new_n_tokens);
    }
    return 0;
}

int qwen4_attention_set_mrope_span(void *cache, int kv_start, int nx, int ny) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || kv_start < 0 || nx <= 0 || ny <= 0) return -1;
    size_t n_vis = (size_t) nx * (size_t) ny;
    if ((size_t) kv_start + n_vis > st->capacity) return -1;
    if (!st->mrope_pos) {
        st->mrope_pos = calloc(st->capacity * 3u, sizeof(int32_t));
        if (!st->mrope_pos) return -1;
    }
    for (size_t j = st->mrope_end; j < (size_t) kv_start; j++) {
        int32_t rp = (int32_t) j + st->rope_delta;
        st->mrope_pos[j * 3u + 0u] = rp;
        st->mrope_pos[j * 3u + 1u] = rp;
        st->mrope_pos[j * 3u + 2u] = rp;
    }
    int32_t p0 = kv_start + st->rope_delta;
    for (size_t i = 0; i < n_vis; i++) {
        size_t slot = (size_t) kv_start + i;
        st->mrope_pos[slot * 3u + 0u] = p0;
        st->mrope_pos[slot * 3u + 1u] = p0 + (int32_t)(i / (size_t) nx);
        st->mrope_pos[slot * 3u + 2u] = p0 + (int32_t)(i % (size_t) nx);
    }
    st->mrope_end = (size_t) kv_start + n_vis;
    int max_side = nx > ny ? nx : ny;
    st->rope_delta += max_side - (nx * ny);
    return 0;
}

void qwen4_attention_state_free(void *cache) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st) return;
#if defined(__linux__)
    if (st->used_mmap) {
        size_t pool_capacity = (st->capacity + 3u) / 4u + 1u;
        if (st->k) munmap(st->k, st->capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->v) munmap(st->v, st->capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->index_raw) munmap(st->index_raw, st->capacity * QWEN4_INDEXER_DIM * sizeof(float));
        if (st->index_pooled) munmap(st->index_pooled, pool_capacity * QWEN4_INDEXER_DIM * sizeof(float));
        free(st->mrope_pos);
        free(st);
        return;
    }
#endif
    free(st->k);
    free(st->v);
    free(st->index_raw);
    free(st->index_pooled);
    free(st->mrope_pos);
    free(st);
}

static inline void rope_build_tables_32(size_t pos, float base,
                                        float cos_tab[32], float sin_tab[32]) {
    const double scale = pow((double) base, -2.0 / (double) QWEN4_ROPE_DIM);
    for (int i = 0; i < 32; i++) {
        double theta = (double) pos * pow(scale, i);
        cos_tab[i] = cosf((float) theta);
        sin_tab[i] = sinf((float) theta);
    }
}

/* Interleaved 3D Multimodal RoPE (`GGML_ROPE_TYPE_IMROPE`, sections = [11, 11, 10, 0]). */
static inline void rope_build_imrope_32(int32_t pt, int32_t ph, int32_t pw,
                                        const uint32_t sections[4], float base,
                                        float cos_tab[32], float sin_tab[32]) {
    if (pt == ph && ph == pw && pt >= 0) {
        rope_build_tables_32((size_t) pt, base, cos_tab, sin_tab);
        return;
    }
    const double scale = pow((double) base, -2.0 / (double) QWEN4_ROPE_DIM);
    const int s0 = (int) sections[0], s1 = (int) sections[1], s2 = (int) sections[2];
    for (int i = 0; i < 32; i++) {
        int32_t p = pt;
        if ((i % 3) == 1 && i < 3 * s1)      p = ph;
        else if ((i % 3) == 2 && i < 3 * s2) p = pw;
        else if ((i % 3) == 0 && i < 3 * s0) p = pt;
        double theta = (double) p * pow(scale, i);
        cos_tab[i] = cosf((float) theta);
        sin_tab[i] = sinf((float) theta);
    }
}

static inline void rope_build_for_slot_32(qwen4_attention_state *st, size_t kv_slot,
                                          size_t logical_slot, const uint32_t sections[4],
                                          float base, float cos_tab[32], float sin_tab[32]) {
    if (!st->mrope_pos || (st->mrope_end == 0 && st->rope_delta == 0)) {
        rope_build_tables_32(logical_slot, base, cos_tab, sin_tab);
        return;
    }
    if (logical_slot < st->mrope_end) {
        const int32_t *mp = st->mrope_pos + logical_slot * 3u;
        rope_build_imrope_32(mp[0], mp[1], mp[2], sections, base, cos_tab, sin_tab);
        return;
    }
    int32_t rp = (int32_t) logical_slot + st->rope_delta;
    if (kv_slot < st->capacity) {
        st->mrope_pos[kv_slot * 3u + 0u] = rp;
        st->mrope_pos[kv_slot * 3u + 1u] = rp;
        st->mrope_pos[kv_slot * 3u + 2u] = rp;
    }
    rope_build_imrope_32(rp, rp, rp, sections, base, cos_tab, sin_tab);
}

static inline void rope_apply_tables_32(float *x, int head_dim,
                                        const float cos_tab[32], const float sin_tab[32]) {
    if (head_dim < QWEN4_ROPE_DIM) return;
#if defined(__aarch64__)
    for (int i = 0; i < 32; i += 4) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + 32 + i);
        float32x4_t vc = vld1q_f32(cos_tab + i);
        float32x4_t vs = vld1q_f32(sin_tab + i);
        vst1q_f32(x + i,      vsubq_f32(vmulq_f32(x0, vc), vmulq_f32(x1, vs)));
        vst1q_f32(x + 32 + i, vaddq_f32(vmulq_f32(x0, vs), vmulq_f32(x1, vc)));
    }
#elif defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_avx2) {
        rope_apply_tables_32_x86(x, cos_tab, sin_tab);
        return;
    }
    for (int i = 0; i < 32; i++) {
        float x0 = x[i], x1 = x[32 + i];
        x[i]      = x0 * cos_tab[i] - x1 * sin_tab[i];
        x[32 + i] = x0 * sin_tab[i] + x1 * cos_tab[i];
    }
#else
    for (int i = 0; i < 32; i++) {
        float x0 = x[i], x1 = x[32 + i];
        x[i]      = x0 * cos_tab[i] - x1 * sin_tab[i];
        x[32 + i] = x0 * sin_tab[i] + x1 * cos_tab[i];
    }
#endif
}

typedef struct {
    float score;
    int   id;
} idx_pool_cand_t;

static inline int idx_cand_better(idx_pool_cand_t a, idx_pool_cand_t b) {
    return (a.score > b.score) || (a.score == b.score && a.id < b.id);
}

/* O(N) quickselect partitioning top `k` pool candidates into `arr[0..k-1]` */
static void idx_quickselect_topk(idx_pool_cand_t *arr, int n, int k) {
    int left = 0, right = n - 1;
    while (left < right) {
        int mid = left + ((right - left) >> 1);
        idx_pool_cand_t pivot = arr[mid];
        arr[mid] = arr[right];
        arr[right] = pivot;
        int store = left;
        for (int i = left; i < right; i++) {
            if (idx_cand_better(arr[i], pivot)) {
                idx_pool_cand_t tmp = arr[store];
                arr[store] = arr[i];
                arr[i] = tmp;
                store++;
            }
        }
        arr[right] = arr[store];
        arr[store] = pivot;
        if (store == k) break;
        if (store < k) left = store + 1;
        else right = store - 1;
    }
}

/* Zero-memset O(n_pool) Qwen4 sparse pool selector: returns ascending pool IDs in `out_pools`. */
static int attention_indexer_select_pools(const attention_ctx *ctx, qwen4_attention_state *st,
                                          size_t pos, const float *index_q_normed,
                                          int *out_pools, int *out_npools) {
    const int ratio = ctx->indexer_kpool;
    const size_t n_pool = (pos + 1u) / (size_t) ratio;
    const int max_pools = ctx->indexer_top_k / ratio;

    if (n_pool <= (size_t) max_pools) {
        for (size_t p = 0; p < n_pool; p++) out_pools[p] = (int) p;
        *out_npools = (int) n_pool;
        return 0;
    }

    const int n_pick = max_pools;
    idx_pool_cand_t cands_stack[2048];
    idx_pool_cand_t *cands = n_pool <= 2048u ? cands_stack
                           : malloc(n_pool * sizeof(idx_pool_cand_t));
    if (!cands) return -1;

    const float inv_sqrt_idx = 1.0f / sqrtf((float) QWEN4_INDEXER_DIM);
    size_t p = 0;
#if defined(__x86_64__)
    const int use_avx2 = qwen4_x86_get_kernels()->has_avx2;
    if (ctx->indexer_heads == 4 && use_avx2
#ifdef _OPENMP
        && (omp_in_parallel() || n_pool < 256u)
#endif
        ) {
        const float *q0 = index_q_normed + 0 * QWEN4_INDEXER_DIM;
        const float *q1 = index_q_normed + 1 * QWEN4_INDEXER_DIM;
        const float *q2 = index_q_normed + 2 * QWEN4_INDEXER_DIM;
        const float *q3 = index_q_normed + 3 * QWEN4_INDEXER_DIM;
        for (; p + 3u < n_pool; p += 4u) {
            const float *k0 = st->index_pooled + (p + 0u) * QWEN4_INDEXER_DIM;
            const float *k1 = st->index_pooled + (p + 1u) * QWEN4_INDEXER_DIM;
            const float *k2 = st->index_pooled + (p + 2u) * QWEN4_INDEXER_DIM;
            const float *k3 = st->index_pooled + (p + 3u) * QWEN4_INDEXER_DIM;
            float d0[4], d1[4], d2[4], d3[4];
            wy_gemm_4x4_x86(q0, q1, q2, q3, k0, k1, k2, k3, d0, d1, d2, d3);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int h = 0; h < 4; h++) {
                if (d0[h] > 0.0f) s0 += d0[h] * inv_sqrt_idx;
                if (d1[h] > 0.0f) s1 += d1[h] * inv_sqrt_idx;
                if (d2[h] > 0.0f) s2 += d2[h] * inv_sqrt_idx;
                if (d3[h] > 0.0f) s3 += d3[h] * inv_sqrt_idx;
            }
            cands[p + 0u] = (idx_pool_cand_t){ s0, (int)(p + 0u) };
            cands[p + 1u] = (idx_pool_cand_t){ s1, (int)(p + 1u) };
            cands[p + 2u] = (idx_pool_cand_t){ s2, (int)(p + 2u) };
            cands[p + 3u] = (idx_pool_cand_t){ s3, (int)(p + 3u) };
        }
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && p == 0u && n_pool >= 256u)
#endif
    for (size_t pi = p; pi < n_pool; pi++) {
        float score = 0.0f;
        const float *k = st->index_pooled + pi * QWEN4_INDEXER_DIM;
        for (int h = 0; h < ctx->indexer_heads; h++) {
            const float *q = index_q_normed + h * QWEN4_INDEXER_DIM;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int d = 0; d < QWEN4_INDEXER_DIM; d += 16) {
                a0 = vfmaq_f32(a0, vld1q_f32(q + d +  0), vld1q_f32(k + d +  0));
                a1 = vfmaq_f32(a1, vld1q_f32(q + d +  4), vld1q_f32(k + d +  4));
                a2 = vfmaq_f32(a2, vld1q_f32(q + d +  8), vld1q_f32(k + d +  8));
                a3 = vfmaq_f32(a3, vld1q_f32(q + d + 12), vld1q_f32(k + d + 12));
            }
            float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__x86_64__)
            float dot = 0.0f;
            if (use_avx2) dot = dot128_f32_x86(q, k);
            else for (int d = 0; d < QWEN4_INDEXER_DIM; d++) dot += q[d] * k[d];
#else
            float dot = 0.0f;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) dot += q[d] * k[d];
#endif
            if (dot > 0.0f) score += dot * inv_sqrt_idx;
        }
        cands[pi].score = score;
        cands[pi].id    = (int) pi;
    }

    idx_quickselect_topk(cands, (int) n_pool, n_pick);
    /* Emit the selected IDs in causal order without insertion-sorting 512 IDs.
     * One bit per pool, 4 KiB for 128K tokens. */
    const size_t words = (n_pool + 63u) / 64u;
    uint64_t local[512];
    uint64_t *bits = words <= 512 ? local : malloc(words * sizeof(*bits));
    if (!bits) {
        if (cands != cands_stack) free(cands);
        return -1;
    }
    memset(bits, 0, words * sizeof(*bits));
    for (int i = 0; i < n_pick; i++) {
        unsigned id = (unsigned) cands[i].id;
        bits[id >> 6] |= UINT64_C(1) << (id & 63);
    }
    int next = 0;
    for (size_t w = 0; w < words; w++) {
        for (uint64_t mask = bits[w]; mask; mask &= mask - 1)
            out_pools[next++] = (int)(64u * w) + __builtin_ctzll(mask);
    }
    if (bits != local) free(bits);
    *out_npools = n_pick;
    if (cands != cands_stack) free(cands);
    return 0;
}

static int attention_indexer_select(const attention_ctx *ctx, qwen4_attention_state *st,
                                    size_t pos, const float *index_q_normed,
                                    int *selected, int *out_nsel) {
    const int ratio = ctx->indexer_kpool;
    if (ratio != 4 || ctx->indexer_top_k < ratio || ctx->indexer_top_k > 2048) return -1;
    const size_t n_pool = (pos + 1u) / (size_t) ratio;
    const size_t tail_start = n_pool * (size_t) ratio;
    const int max_pools = ctx->indexer_top_k / ratio;

    if (n_pool <= (size_t) max_pools) {
        const int total_sel = (int)(pos + 1u);
        for (int i = 0; i < total_sel; i++) selected[i] = i;
        *out_nsel = total_sel;
        return 0;
    }

    int pools[512];
    int npools = 0;
    if (attention_indexer_select_pools(ctx, st, pos, index_q_normed, pools, &npools) != 0) {
        return -1;
    }
    int ns = 0;
    for (int i = 0; i < npools; i++) {
        size_t base_cell = (size_t) pools[i] * (size_t) ratio;
        for (int k = 0; k < ratio; k++) {
            size_t cell = base_cell + (size_t) k;
            if (cell <= pos) selected[ns++] = (int) cell;
        }
    }
    for (size_t cell = tail_start; cell <= pos; cell++) selected[ns++] = (int) cell;
    *out_nsel = ns;
    return 0;
}

static inline void kv_store_f32_to_f16_512(uint16_t *dst, const float *src) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    for (int d = 0; d < QWEN4_ATTN_KV_WIDTH; d += 8) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + d + 0));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + d + 4));
        vst1q_u16(dst + d, vreinterpretq_u16_f16(vcombine_f16(lo, hi)));
    }
#elif defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_f16c) { kv_store_512_x86(dst, src); return; }
    for (int d = 0; d < QWEN4_ATTN_KV_WIDTH; d++) dst[d] = q4k_f32_to_f16(src[d]);
#else
    for (int d = 0; d < QWEN4_ATTN_KV_WIDTH; d++) dst[d] = q4k_f32_to_f16(src[d]);
#endif
}

static inline float qsa_dot_256_f16(const float *q, const uint16_t *k, int use_f16c) {
    (void) use_f16c;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 16) {
        float16x8_t kh0 = vreinterpretq_f16_u16(vld1q_u16(k + d + 0));
        float16x8_t kh1 = vreinterpretq_f16_u16(vld1q_u16(k + d + 8));
        a0 = vfmaq_f32(a0, vld1q_f32(q + d +  0), vcvt_f32_f16(vget_low_f16(kh0)));
        a1 = vfmaq_f32(a1, vld1q_f32(q + d +  4), vcvt_f32_f16(vget_high_f16(kh0)));
        a2 = vfmaq_f32(a2, vld1q_f32(q + d +  8), vcvt_f32_f16(vget_low_f16(kh1)));
        a3 = vfmaq_f32(a3, vld1q_f32(q + d + 12), vcvt_f32_f16(vget_high_f16(kh1)));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#elif defined(__x86_64__)
    if (use_f16c) return qsa_dot_256_f16_x86(q, k);
    float dot = 0.0f;
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) dot += q[d] * f16_to_f32_fast(k[d]);
    return dot;
#else
    float dot = 0.0f;
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) dot += q[d] * f16_to_f32_fast(k[d]);
    return dot;
#endif
}

/* Compute all 8 GQA query-head dots against a single FP16 K head (`k[0..255]`, 512 B) in ONE pass! */
static inline void qsa_dot8_256_f16(const float *q_group_base, const uint16_t *k,
                                    float scale, float out8[8], int use_f16c) {
    (void) use_f16c;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    float32x4_t s4 = vdupq_n_f32(0.0f), s5 = vdupq_n_f32(0.0f);
    float32x4_t s6 = vdupq_n_f32(0.0f), s7 = vdupq_n_f32(0.0f);
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        float16x8_t kh = vreinterpretq_f16_u16(vld1q_u16(k + d));
        float32x4_t kv0 = vcvt_f32_f16(vget_low_f16(kh));
        float32x4_t kv1 = vcvt_f32_f16(vget_high_f16(kh));
        s0 = vfmaq_f32(vfmaq_f32(s0, vld1q_f32(q_group_base + 0 * 512 + d), kv0), vld1q_f32(q_group_base + 0 * 512 + d + 4), kv1);
        s1 = vfmaq_f32(vfmaq_f32(s1, vld1q_f32(q_group_base + 1 * 512 + d), kv0), vld1q_f32(q_group_base + 1 * 512 + d + 4), kv1);
        s2 = vfmaq_f32(vfmaq_f32(s2, vld1q_f32(q_group_base + 2 * 512 + d), kv0), vld1q_f32(q_group_base + 2 * 512 + d + 4), kv1);
        s3 = vfmaq_f32(vfmaq_f32(s3, vld1q_f32(q_group_base + 3 * 512 + d), kv0), vld1q_f32(q_group_base + 3 * 512 + d + 4), kv1);
        s4 = vfmaq_f32(vfmaq_f32(s4, vld1q_f32(q_group_base + 4 * 512 + d), kv0), vld1q_f32(q_group_base + 4 * 512 + d + 4), kv1);
        s5 = vfmaq_f32(vfmaq_f32(s5, vld1q_f32(q_group_base + 5 * 512 + d), kv0), vld1q_f32(q_group_base + 5 * 512 + d + 4), kv1);
        s6 = vfmaq_f32(vfmaq_f32(s6, vld1q_f32(q_group_base + 6 * 512 + d), kv0), vld1q_f32(q_group_base + 6 * 512 + d + 4), kv1);
        s7 = vfmaq_f32(vfmaq_f32(s7, vld1q_f32(q_group_base + 7 * 512 + d), kv0), vld1q_f32(q_group_base + 7 * 512 + d + 4), kv1);
    }
    out8[0] = vaddvq_f32(s0) * scale; out8[1] = vaddvq_f32(s1) * scale;
    out8[2] = vaddvq_f32(s2) * scale; out8[3] = vaddvq_f32(s3) * scale;
    out8[4] = vaddvq_f32(s4) * scale; out8[5] = vaddvq_f32(s5) * scale;
    out8[6] = vaddvq_f32(s6) * scale; out8[7] = vaddvq_f32(s7) * scale;
#elif defined(__x86_64__)
    if (use_f16c) { qsa_dot8_256_f16_x86(q_group_base, k, scale, out8); return; }
    for (int g = 0; g < 8; g++) out8[g] = qsa_dot_256_f16(q_group_base + g * 512, k, use_f16c) * scale;
#else
    for (int g = 0; g < 8; g++) out8[g] = qsa_dot_256_f16(q_group_base + g * 512, k, use_f16c) * scale;
#endif
}

/* Register-tiled 8-head FP16->FP32 V accumulation: 1x 16-byte load (`8` FP16s) per `jj`! */
static inline void qsa_acc8_v_256_f16(const uint16_t *v_base, const int *sel, int j_len,
                                      int kh, const float *scores, size_t score_stride,
                                      float out_acc[8][QWEN4_ATTN_HEAD_DIM]) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    const size_t kh_off = (size_t) kh * QWEN4_ATTN_HEAD_DIM;
    const float *sc0 = scores + 0u * score_stride, *sc1 = scores + 1u * score_stride;
    const float *sc2 = scores + 2u * score_stride, *sc3 = scores + 3u * score_stride;
    const float *sc4 = scores + 4u * score_stride, *sc5 = scores + 5u * score_stride;
    const float *sc6 = scores + 6u * score_stride, *sc7 = scores + 7u * score_stride;
    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 8) {
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);
        float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f);
        float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f);
        float32x4_t c40 = vdupq_n_f32(0.0f), c41 = vdupq_n_f32(0.0f);
        float32x4_t c50 = vdupq_n_f32(0.0f), c51 = vdupq_n_f32(0.0f);
        float32x4_t c60 = vdupq_n_f32(0.0f), c61 = vdupq_n_f32(0.0f);
        float32x4_t c70 = vdupq_n_f32(0.0f), c71 = vdupq_n_f32(0.0f);
        for (int jj = 0; jj < j_len; jj++) {
            const uint16_t *vp = v_base + (size_t) sel[jj] * QWEN4_ATTN_KV_WIDTH + kh_off + d;
            float16x8_t vh = vreinterpretq_f16_u16(vld1q_u16(vp));
            float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh));
            float32x4_t v1 = vcvt_f32_f16(vget_high_f16(vh));
            float w0 = sc0[jj], w1 = sc1[jj], w2 = sc2[jj], w3 = sc3[jj];
            float w4 = sc4[jj], w5 = sc5[jj], w6 = sc6[jj], w7 = sc7[jj];
            c00 = vfmaq_n_f32(c00, v0, w0); c01 = vfmaq_n_f32(c01, v1, w0);
            c10 = vfmaq_n_f32(c10, v0, w1); c11 = vfmaq_n_f32(c11, v1, w1);
            c20 = vfmaq_n_f32(c20, v0, w2); c21 = vfmaq_n_f32(c21, v1, w2);
            c30 = vfmaq_n_f32(c30, v0, w3); c31 = vfmaq_n_f32(c31, v1, w3);
            c40 = vfmaq_n_f32(c40, v0, w4); c41 = vfmaq_n_f32(c41, v1, w4);
            c50 = vfmaq_n_f32(c50, v0, w5); c51 = vfmaq_n_f32(c51, v1, w5);
            c60 = vfmaq_n_f32(c60, v0, w6); c61 = vfmaq_n_f32(c61, v1, w6);
            c70 = vfmaq_n_f32(c70, v0, w7); c71 = vfmaq_n_f32(c71, v1, w7);
        }
        vst1q_f32(out_acc[0] + d, c00); vst1q_f32(out_acc[0] + d + 4, c01);
        vst1q_f32(out_acc[1] + d, c10); vst1q_f32(out_acc[1] + d + 4, c11);
        vst1q_f32(out_acc[2] + d, c20); vst1q_f32(out_acc[2] + d + 4, c21);
        vst1q_f32(out_acc[3] + d, c30); vst1q_f32(out_acc[3] + d + 4, c31);
        vst1q_f32(out_acc[4] + d, c40); vst1q_f32(out_acc[4] + d + 4, c41);
        vst1q_f32(out_acc[5] + d, c50); vst1q_f32(out_acc[5] + d + 4, c51);
        vst1q_f32(out_acc[6] + d, c60); vst1q_f32(out_acc[6] + d + 4, c61);
        vst1q_f32(out_acc[7] + d, c70); vst1q_f32(out_acc[7] + d + 4, c71);
    }
#elif defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_f16c) {
        qsa_acc8_v_256_f16_x86(v_base, sel, j_len, kh, scores, score_stride, out_acc);
        return;
    }
    for (int g = 0; g < 8; g++) memset(out_acc[g], 0, QWEN4_ATTN_HEAD_DIM * sizeof(float));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *v = v_base + (size_t) sel[jj] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
        for (int g = 0; g < 8; g++) {
            float weight = scores[(size_t) g * score_stride + (size_t) jj];
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) out_acc[g][d] += weight * f16_to_f32_fast(v[d]);
        }
    }
#else
    for (int g = 0; g < 8; g++) memset(out_acc[g], 0, QWEN4_ATTN_HEAD_DIM * sizeof(float));
    for (int jj = 0; jj < j_len; jj++) {
        const uint16_t *v = v_base + (size_t) sel[jj] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
        for (int g = 0; g < 8; g++) {
            float weight = scores[(size_t) g * score_stride + (size_t) jj];
            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) out_acc[g][d] += weight * f16_to_f32_fast(v[d]);
        }
    }
#endif
}

static int attention_ensure_scratch(attention_ctx *ctx, size_t seq_len) {
    if (!ctx->scratch_part_acc) {
        ctx->scratch_part_acc = malloc(8u * 8u * 8u * QWEN4_ATTN_HEAD_DIM * sizeof(float));
        if (!ctx->scratch_part_acc) return -1;
    }
    if (seq_len > ctx->scratch_seq_cap) {
        size_t cap = ctx->scratch_seq_cap ? ctx->scratch_seq_cap * 2u : 16u;
        while (cap < seq_len) cap *= 2u;
        float *qf = realloc(ctx->scratch_qfull,    cap * 8192u * sizeof(float));
        float *kn = realloc(ctx->scratch_knew,     cap * 512u  * sizeof(float));
        float *vn = realloc(ctx->scratch_vnew,     cap * 512u  * sizeof(float));
        float *iq = realloc(ctx->scratch_iq,       cap * 512u  * sizeof(float));
        float *ik = realloc(ctx->scratch_ik,       cap * QWEN4_INDEXER_DIM * sizeof(float));
        float *af = realloc(ctx->scratch_attnflat, cap * 4096u * sizeof(float));
        if (qf) ctx->scratch_qfull    = qf;
        if (kn) ctx->scratch_knew     = kn;
        if (vn) ctx->scratch_vnew     = vn;
        if (iq) ctx->scratch_iq       = iq;
        if (ik) ctx->scratch_ik       = ik;
        if (af) ctx->scratch_attnflat = af;
        if (!qf || !kn || !vn || !iq || !ik || !af) return -1;
        ctx->scratch_seq_cap = cap;
    }
    if (seq_len >= 8u) {
#ifdef _OPENMP
        int nth = omp_get_max_threads();
        if (nth < 1) nth = 1;
#else
        int nth = 1;
#endif
        if (nth > ctx->scratch_pnth) {
            float *pg = realloc(ctx->scratch_pscores, (size_t) nth * 8u * 2052u * sizeof(float));
            if (!pg) return -1;
            ctx->scratch_pscores = pg;
            ctx->scratch_pnth = nth;
        }
    }
    return 0;
}

/* Exact KV + Indexer cache population ONLY (used by MTP `blk.40` catchup on committed
 * prompt & verified tokens — skips `q_weight`, `idx_q_proj`, attention softmax, and `output_weight`
 * while producing 100% bit-for-bit identical `st->k`, `st->v`, `st->index_raw`, `st->index_pooled`!). */
int attention_populate_kv(attention_ctx *ctx, const float *input,
                          void *kv_cache, int pos_offset, int seq_len) {
    if (!ctx || !input || !kv_cache || pos_offset < 0 || seq_len <= 0) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    if (st->n_tokens != (size_t) pos_offset ||
        (size_t) pos_offset + (size_t) seq_len > st->capacity) return -1;

    const size_t kn = 512u;
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
    if (attention_ensure_scratch(ctx, (size_t) seq_len) != 0) return -1;
    float *knew = ctx->scratch_knew;
    float *vnew = ctx->scratch_vnew;
    float *ik   = ctx->scratch_ik;

    const int kv_both_q8 = (ctx->k_type == GGML_T_Q8_0 && ctx->v_type == GGML_T_Q8_0);
    const size_t in_q8_row = (2048u / 32u) * 34u;
    uint8_t in_q8_stack[8 * (2048u / 32u) * 34u];
    uint8_t *in_q8 = NULL;
    int claimed_pkv_q8 = 0;
    if (kv_both_q8) {
        in_q8 = (size_t) seq_len <= 8u ? in_q8_stack
              : layers_acquire_tmp_ws((size_t) seq_len * in_q8_row, &claimed_pkv_q8);
        if (!in_q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 8)
#endif
        for (int t = 0; t < seq_len; t++) {
            q8_0_quant_row(input + (size_t) t * 2048u, in_q8 + (size_t) t * in_q8_row, 2048u);
        }
    }

    int rc = 0;
    if (kv_both_q8) {
        if (ctx->owned_idx_k_q8) {
            const uint8_t *b_list[3] = {
                (const uint8_t *) ctx->k_weight,
                (const uint8_t *) ctx->v_weight,
                ctx->owned_idx_k_q8,
            };
            const size_t n_list[3] = { kn, kn, QWEN4_INDEXER_DIM };
            float *c_list[3] = { knew, vnew, ik };
            if (matmul_multi_q8_0_prequant_cpu(in_q8, 3u, b_list, n_list, c_list,
                                               (size_t) seq_len, 2048u) != 0)
                rc = -1;
        } else if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->k_weight, knew,
                                        (size_t) seq_len, kn, 2048u) != 0 ||
                   matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->v_weight, vnew,
                                        (size_t) seq_len, kn, 2048u) != 0 ||
                   matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                   (size_t) seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            rc = -1;
        }
    } else {
        if (matmul_any_f32(input, ctx->k_weight, ctx->k_type, knew,
                           (size_t) seq_len, kn, 2048u) != 0 ||
            matmul_any_f32(input, ctx->v_weight, ctx->v_type, vnew,
                           (size_t) seq_len, kn, 2048u) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                            (size_t) seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            rc = -1;
        }
    }
    if (in_q8 && in_q8 != in_q8_stack) layers_release_tmp_ws(in_q8, claimed_pkv_q8);
    if (rc != 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 2)
#endif
    for (int t = 0; t < seq_len; t++) {
        size_t pos = (size_t) pos_offset + (size_t) t;
        float *krow  = knew + (size_t) t * kn;
        float *vrow  = vnew + (size_t) t * kn;
        float *ikrow = ik   + (size_t) t * QWEN4_INDEXER_DIM;
        float cos_t[32], sin_t[32];
        rope_build_for_slot_32(st, pos, pos, ctx->rope_sections, ctx->rope_base, cos_t, sin_t);

        for (int h = 0; h < QWEN4_ATTN_KV_HEADS; h++) {
            float *k = krow + h * QWEN4_ATTN_HEAD_DIM;
            rms_norm_inplace(k, ctx->k_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            rope_apply_tables_32(k, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        kv_store_f32_to_f16_512(st->k + pos * QWEN4_ATTN_KV_WIDTH, krow);
        kv_store_f32_to_f16_512(st->v + pos * QWEN4_ATTN_KV_WIDTH, vrow);
        memcpy(st->index_raw + pos * QWEN4_INDEXER_DIM, ikrow, QWEN4_INDEXER_DIM * sizeof(float));
    }

    const size_t pool_start = (size_t) pos_offset / (size_t) ctx->indexer_kpool;
    const size_t pool_end   = end_tokens / (size_t) ctx->indexer_kpool;
    for (size_t p = pool_start; p < pool_end; p++) {
        size_t last_member = (p + 1u) * (size_t) ctx->indexer_kpool - 1u;
        if (last_member < (size_t) pos_offset) continue;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first_m = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first_m, first_m, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    st->n_tokens = end_tokens;
    if (end_tokens > st->max_touched) st->max_touched = end_tokens;
    return 0;
}

static int attention_mix(attention_ctx *ctx, qwen4_attention_state *st,
                         int pos_offset, int seq_len, int tree_fork);

static int attention_run_impl(attention_ctx *ctx, const float *input, float *output,
                              void *kv_cache, int pos_offset, int seq_len, int tree_fork) {
    if (!ctx || !input || !output || !kv_cache || pos_offset < 0 || seq_len <= 0) return -1;
    if (tree_fork && seq_len != 3) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    if (st->n_tokens != (size_t) pos_offset ||
        (size_t) pos_offset + (size_t) seq_len > st->capacity) return -1;

    const size_t qn = 8192, kn = 512, iqn = 512;
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
    if (attention_ensure_scratch(ctx, (size_t) seq_len) != 0) return -1;
    float *qfull    = ctx->scratch_qfull;
    float *knew     = ctx->scratch_knew;
    float *vnew     = ctx->scratch_vnew;
    float *iq       = ctx->scratch_iq;
    float *ik       = ctx->scratch_ik;
    float *attnflat = ctx->scratch_attnflat;
    int rc = -1;

    const int use_npu_qsa = (ctx->q_type == GGML_T_Q8_0 &&
                             ctx->npu != NULL && ctx->npu->ready &&
                             ctx->block_idx >= 0 && ctx->block_idx <= 40 &&
                             seq_len >= (int) NPU_DENSE_MIN_ROWS);
    size_t npu_q_rows = 0;
    int npu_q_pending = 0;
    if (use_npu_qsa) {
        const size_t pct = npu_env_pct("QWEN4_NPU_DENSE_PCT", 80u);
        size_t want = pct == 0u ? 0u : ((((size_t) seq_len * pct / 100u + 23u) / 24u) * 24u);
        if (pct > 0u && (want < NPU_DENSE_MIN_ROWS || want > (size_t) seq_len)) want = (size_t) seq_len;
        if (want >= NPU_DENSE_MIN_ROWS &&
            npu_submit_dense_q8_0_async(ctx->npu, ctx->block_idx * 2 + 0,
                                        input, (const uint8_t *) ctx->q_weight,
                                        qfull, want, qn, 2048u) == 0) {
            npu_q_rows = want;
            npu_q_pending = 1;
        }
    }

    const int qkv_all_q8 = (ctx->q_type == GGML_T_Q8_0 &&
                            ctx->k_type == GGML_T_Q8_0 &&
                            ctx->v_type == GGML_T_Q8_0);
    const size_t in_q8_row = (2048u / 32u) * 34u;
    uint8_t in_q8_stack[8 * (2048u / 32u) * 34u];
    uint8_t *in_q8 = NULL;
    int claimed_qsa_q8 = 0;
    if (qkv_all_q8) {
        in_q8 = (size_t) seq_len <= 8u ? in_q8_stack
              : layers_acquire_tmp_ws((size_t) seq_len * in_q8_row, &claimed_qsa_q8);
        if (!in_q8) {
            if (npu_q_pending) (void) npu_wait_async(ctx->npu);
            goto out;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 16)
#endif
        for (int t = 0; t < seq_len; t++) {
            q8_0_quant_row(input + (size_t) t * 2048u, in_q8 + (size_t) t * in_q8_row, 2048u);
        }
    }

    /* Cooperative NPU/Xe + CPU execution: accelerator runs Q[0..acc_rows) while CPU runs K/V/Indexer + Q tail! */
    int kv_rc = 0;
    int xe_qsa_done = 0;
#if defined(QWEN4_HAVE_XE)
    if (!use_npu_qsa && qkv_all_q8 &&
        qwen4_xe_is_enabled() && (size_t) seq_len >= xe_dense_min_rows()) {
        const size_t def_qp = (size_t) seq_len >= 384u ? 20u : 26u;
        const size_t pct = xe_dense_pct("QWEN4_XE_QSA_PCT", def_qp);
        if (pct > 0u) {
            if ((size_t) seq_len <= 256u) {
                size_t xe_n = (pct >= 100u) ? qn : (((qn * pct / 100u + 3u) / 4u) * 4u);
                if (xe_n < 64u || xe_n > qn) xe_n = qn;
                xe_qsa_proj_job job = {
                    .input = input, .in_q8 = in_q8,
                    .k_weight = (const uint8_t *) ctx->k_weight,
                    .v_weight = (const uint8_t *) ctx->v_weight,
                    .q_weight = (const uint8_t *) ctx->q_weight,
                    .idx_q_proj = (const uint16_t *) ctx->idx_q_proj,
                    .idx_k_proj = (const uint16_t *) ctx->idx_k_proj,
                    .owned_idx_q_q8 = ctx->owned_idx_q_q8,
                    .owned_idx_k_q8 = ctx->owned_idx_k_q8,
                    .knew = knew, .vnew = vnew, .iq = iq, .ik = ik, .qfull = qfull,
                    .seq_len = (size_t) seq_len, .qn = qn, .xe_m = 0u, .xe_n = xe_n,
                };
                if (qwen4_xe_dense_q8_0_ncol_coop(in_q8, (const uint8_t *) ctx->q_weight,
                                                  qfull, (size_t) seq_len, xe_n, qn, 2048u,
                                                  xe_qsa_proj_cb, &job) == 0)
                    xe_qsa_done = 1;
            } else {
                size_t xe_m = (pct >= 100u) ? (size_t) seq_len
                            : ((((size_t) seq_len * pct / 100u + 3u) / 4u) * 4u);
                if (xe_m < 4u || xe_m > (size_t) seq_len) xe_m = (size_t) seq_len;
                xe_qsa_proj_job job = {
                    .input = input, .in_q8 = in_q8,
                    .k_weight = (const uint8_t *) ctx->k_weight,
                    .v_weight = (const uint8_t *) ctx->v_weight,
                    .q_weight = (const uint8_t *) ctx->q_weight,
                    .idx_q_proj = (const uint16_t *) ctx->idx_q_proj,
                    .idx_k_proj = (const uint16_t *) ctx->idx_k_proj,
                    .owned_idx_q_q8 = ctx->owned_idx_q_q8,
                    .owned_idx_k_q8 = ctx->owned_idx_k_q8,
                    .knew = knew, .vnew = vnew, .iq = iq, .ik = ik, .qfull = qfull,
                    .seq_len = (size_t) seq_len, .qn = qn, .xe_m = xe_m, .xe_n = 0u,
                };
                if (qwen4_xe_dense_q8_0_coop(in_q8, (const uint8_t *) ctx->q_weight,
                                             qfull, xe_m, qn, 2048u,
                                             xe_qsa_proj_cb, &job) == 0)
                    xe_qsa_done = 1;
            }
        }
    }
#endif
    if (!xe_qsa_done && qkv_all_q8) {
        if (npu_q_rows == 0u && !npu_q_pending) {
            if (ctx->owned_idx_q_q8 && ctx->owned_idx_k_q8) {
                const uint8_t *b_list[5] = {
                    (const uint8_t *) ctx->q_weight,
                    (const uint8_t *) ctx->k_weight,
                    (const uint8_t *) ctx->v_weight,
                    ctx->owned_idx_q_q8,
                    ctx->owned_idx_k_q8,
                };
                const size_t n_list[5] = { qn, kn, kn, iqn, QWEN4_INDEXER_DIM };
                float *c_list[5] = { qfull, knew, vnew, iq, ik };
                if (matmul_multi_q8_0_prequant_cpu(in_q8, 5u, b_list, n_list, c_list,
                                                   (size_t) seq_len, 2048u) != 0) {
                    kv_rc = -1;
                }
            } else {
                const uint8_t *b_list[3] = {
                    (const uint8_t *) ctx->q_weight,
                    (const uint8_t *) ctx->k_weight,
                    (const uint8_t *) ctx->v_weight,
                };
                const size_t n_list[3] = { qn, kn, kn };
                float *c_list[3] = { qfull, knew, vnew };
                if (matmul_multi_q8_0_prequant_cpu(in_q8, 3u, b_list, n_list, c_list,
                                                   (size_t) seq_len, 2048u) != 0 ||
                    matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                                    (size_t) seq_len, iqn, 2048) != 0 ||
                    matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                    (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
                    kv_rc = -1;
                }
            }
        } else {
            if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->k_weight, knew,
                                     (size_t) seq_len, kn, 2048) != 0 ||
                matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->v_weight, vnew,
                                     (size_t) seq_len, kn, 2048) != 0 ||
                matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                                (size_t) seq_len, iqn, 2048) != 0 ||
                matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
                kv_rc = -1;
            }
            if ((size_t) seq_len > npu_q_rows) {
                if (matmul_q8_0_prequant(in_q8 + npu_q_rows * in_q8_row,
                                         (const uint8_t *) ctx->q_weight,
                                         qfull + npu_q_rows * qn,
                                         (size_t) seq_len - npu_q_rows, qn, 2048) != 0) {
                    kv_rc = -1;
                }
            }
            if (npu_q_pending) {
                if (npu_wait_async(ctx->npu) != 0) {
                    if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->q_weight, qfull,
                                             npu_q_rows, qn, 2048) != 0) kv_rc = -1;
                }
            }
        }
    } else if (!xe_qsa_done) {
        if (matmul_any_f32(input, ctx->k_weight, ctx->k_type, knew,
                           (size_t) seq_len, kn, 2048) != 0 ||
            matmul_any_f32(input, ctx->v_weight, ctx->v_type, vnew,
                           (size_t) seq_len, kn, 2048) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                            (size_t) seq_len, iqn, 2048) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                            (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
            kv_rc = -1;
        }
        if ((size_t) seq_len > npu_q_rows) {
            if (matmul_any_f32(input + npu_q_rows * 2048u,
                               ctx->q_weight, ctx->q_type,
                               qfull + npu_q_rows * qn,
                               (size_t) seq_len - npu_q_rows, qn, 2048) != 0) {
                kv_rc = -1;
            }
        }
        if (npu_q_pending) {
            if (npu_wait_async(ctx->npu) != 0) {
                if (matmul_any_f32(input, ctx->q_weight, ctx->q_type, qfull,
                                   npu_q_rows, qn, 2048) != 0) kv_rc = -1;
            }
        }
    }
    if (in_q8 && in_q8 != in_q8_stack) layers_release_tmp_ws(in_q8, claimed_qsa_q8);
    if (kv_rc != 0) goto out;

    /* Populate Q/K/Indexer norms + precomputed RoPE (1 cos/sin table per token!) and KV cache */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 2)
#endif
    for (int t = 0; t < seq_len; t++) {
        size_t kv_slot  = (size_t) pos_offset + (size_t) t;
        size_t rope_pos = (tree_fork && t == 2) ? ((size_t) pos_offset + 1u) : kv_slot;
        float *qrow = qfull + (size_t) t * qn;
        float *krow = knew + (size_t) t * kn;
        float *vrow = vnew + (size_t) t * kn;
        float *iqrow = iq + (size_t) t * iqn;
        float *ikrow = ik + (size_t) t * QWEN4_INDEXER_DIM;
        float cos_t[32], sin_t[32];
        rope_build_for_slot_32(st, kv_slot, rope_pos, ctx->rope_sections, ctx->rope_base, cos_t, sin_t);

        for (int h = 0; h < QWEN4_ATTN_Q_HEADS; h++) {
            float *q = qrow + h * 512; /* gate remains untouched in q[256..511]! */
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) rms_norm_256_x86(q, ctx->q_norm, ctx->rms_eps);
            else
#elif defined(__aarch64__)
            if (qwen4_compact_hc_enabled()) cix_rms_norm_inplace_neon(q, ctx->q_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            else
#endif
            rms_norm_inplace(q, ctx->q_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            rope_apply_tables_32(q, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        for (int h = 0; h < QWEN4_ATTN_KV_HEADS; h++) {
            float *k = krow + h * QWEN4_ATTN_HEAD_DIM;
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) rms_norm_256_x86(k, ctx->k_norm, ctx->rms_eps);
            else
#elif defined(__aarch64__)
            if (qwen4_compact_hc_enabled()) cix_rms_norm_inplace_neon(k, ctx->k_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            else
#endif
            rms_norm_inplace(k, ctx->k_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            rope_apply_tables_32(k, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        for (int h = 0; h < QWEN4_INDEXER_HEADS; h++) {
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) rms_norm_128_x86(iqrow + h * QWEN4_INDEXER_DIM, ctx->idx_q_norm, ctx->rms_eps);
            else
#elif defined(__aarch64__)
            if (qwen4_compact_hc_enabled()) cix_rms_norm_inplace_neon(iqrow + h * QWEN4_INDEXER_DIM, ctx->idx_q_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
            else
#endif
            rms_norm_inplace(iqrow + h * QWEN4_INDEXER_DIM, ctx->idx_q_norm,
                             QWEN4_INDEXER_DIM, ctx->rms_eps);
            rope_apply_tables_32(iqrow + h * QWEN4_INDEXER_DIM, QWEN4_INDEXER_DIM, cos_t, sin_t);
        }
        kv_store_f32_to_f16_512(st->k + kv_slot * QWEN4_ATTN_KV_WIDTH, krow);
        kv_store_f32_to_f16_512(st->v + kv_slot * QWEN4_ATTN_KV_WIDTH, vrow);
        memcpy(st->index_raw + kv_slot * QWEN4_INDEXER_DIM, ikrow, QWEN4_INDEXER_DIM * sizeof(float));
    }

    const size_t live_end   = tree_fork ? ((size_t) pos_offset + 2u) : end_tokens;
    const size_t pool_start = (size_t) pos_offset / (size_t) ctx->indexer_kpool;
    const size_t pool_end   = live_end / (size_t) ctx->indexer_kpool;
    for (size_t p = pool_start; p < pool_end; p++) {
        size_t last_member = (p + 1u) * (size_t) ctx->indexer_kpool - 1u;
        if (last_member < (size_t) pos_offset) continue;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first_m = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first_m, first_m, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    if (end_tokens > st->max_touched) st->max_touched = end_tokens;

    if (attention_mix(ctx, st, pos_offset, seq_len, tree_fork) != 0) goto out;

    if (ctx->output_type == GGML_T_Q8_0) {
        if (run_coop_out_q8_0(ctx->npu, use_npu_qsa, ctx->block_idx * 2 + 1,
                              attnflat, (const uint8_t *) ctx->output_weight,
                              output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    } else if (matmul_any_f32(attnflat, ctx->output_weight, ctx->output_type,
                              output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    st->n_tokens = live_end;
    rc = 0;
out:
    return rc;
}

/* Score the projected queries separately from the weight projections so the
 * exact prefill, decode and tree paths can be checked with synthetic KV. */
static int attention_mix(attention_ctx *ctx, qwen4_attention_state *st,
                         int pos_offset, int seq_len, int tree_fork) {
    const size_t qn = 8192, iqn = 512, nout = 4096;
#if defined(__x86_64__) || (defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE))
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
#endif
    const float *qfull = ctx->scratch_qfull, *iq = ctx->scratch_iq;
    float *attnflat = ctx->scratch_attnflat;
    const float attn_scale = 1.0f / sqrtf((float) QWEN4_ATTN_HEAD_DIM);
    int attn_fail = 0;

#if defined(__x86_64__)
    const qwen4_x86_kernels *xk_attn = qwen4_x86_get_kernels();
    const int use_f16c = xk_attn->has_f16c;
#else
    const int use_f16c = 0;
#endif
    if (seq_len >= 8) {
#if defined(__x86_64__)
        /* At 2052 tokens pool 513 is complete and one pool must be dropped. */
        if (!tree_fork && end_tokens / (size_t) ctx->indexer_kpool <=
            (size_t)(ctx->indexer_top_k / ctx->indexer_kpool) &&
            xk_attn->silu_vec != NULL && xk_attn->has_f16c) {
            /* 8-query-token (64-head) x 16-key online-softmax Flash-GQA (`pos < 2,048`) */
            const int n_t8 = (seq_len + 7) / 8;
            const int n_tasks = n_t8 * QWEN4_ATTN_KV_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && n_tasks >= 2)
#endif
            for (int task = 0; task < n_tasks; task++) {
                const int tb = task / QWEN4_ATTN_KV_HEADS;
                const int kh = task % QWEN4_ATTN_KV_HEADS;
                const int t0 = tb * 8;
                const int nt = (t0 + 8 <= seq_len) ? 8 : (seq_len - t0);
                qsa_flash8_gqa_x86(qfull, qn, st->k, st->v, attnflat, nout,
                                   pos_offset, t0, nt, kh, attn_scale, xk_attn->sigmoid_vec);
            }
        } else
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        if (!tree_fork && end_tokens / (size_t) ctx->indexer_kpool <=
            (size_t)(ctx->indexer_top_k / ctx->indexer_kpool) &&
            qwen4_compact_hc_enabled()) {
            const int n_t8 = (seq_len + 7) / 8;
            const int n_tasks = n_t8 * QWEN4_ATTN_KV_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && n_tasks >= 2)
#endif
            for (int task = 0; task < n_tasks; task++) {
                const int tb = task / QWEN4_ATTN_KV_HEADS;
                const int kh = task % QWEN4_ATTN_KV_HEADS;
                const int t0 = tb * 8;
                const int nt = (t0 + 8 <= seq_len) ? 8 : (seq_len - t0);
                qsa_flash8_gqa_neon(qfull, qn, st->k, st->v, attnflat, nout,
                                    pos_offset, t0, nt, kh, attn_scale);
            }
        } else
#endif
        {
        /* Prefill / wide verify: KV-head-outer GQA reads each K and V cell ONCE across all 8 GQA query heads! */
#ifdef _OPENMP
#pragma omp parallel reduction(|:attn_fail) if (!omp_in_parallel())
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            if (tid >= ctx->scratch_pnth) {
                attn_fail = 1;
            } else {
                int t_sel[2052];
                float (*gqa_scores)[2052] = (float (*)[2052])(ctx->scratch_pscores + (size_t) tid * 8u * 2052u);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int t = 0; t < seq_len; t++) {
                    size_t pos = (size_t) pos_offset + (size_t) t;
                    const float *qrow = qfull + (size_t) t * qn;
                    const float *iqrow = iq + (size_t) t * iqn;
                    int nsel = 0;
                    if (attention_indexer_select(ctx, st, pos, iqrow, t_sel, &nsel) != 0 || nsel == 0) {
                        attn_fail = 1;
                        continue;
                    }
                    float *out_flat = attnflat + (size_t) t * nout;
                    const int score_n = nsel;

                    for (int kh = 0; kh < QWEN4_ATTN_KV_HEADS; kh++) {
                        float max_s[8];
                        for (int g = 0; g < 8; g++) max_s[g] = -INFINITY;
                        if (score_n >= 64) {
                            const float *q_grp = qrow + kh * 8 * 512;
                            for (int j = 0; j < score_n; j++) {
                                const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                                float d8[8];
                                qsa_dot8_256_f16(q_grp, k, attn_scale, d8, use_f16c);
                                for (int g = 0; g < 8; g++) {
                                    gqa_scores[g][j] = d8[g];
                                    if (d8[g] > max_s[g]) max_s[g] = d8[g];
                                }
                            }
                        } else {
                            for (int j = 0; j < score_n; j++) {
                                const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                                for (int g = 0; g < 8; g++) {
                                    const float *q = qrow + (kh * 8 + g) * 512;
                                    float sc = qsa_dot_256_f16(q, k, use_f16c) * attn_scale;
                                    gqa_scores[g][j] = sc;
                                    if (sc > max_s[g]) max_s[g] = sc;
                                }
                            }
                        }
                        float inv_s[8];
                        for (int g = 0; g < 8; g++) {
                            float denom = 0.0f;
#if defined(__x86_64__)
                            if (xk_attn->silu_vec != NULL) {
                                denom = qsa_exp_sum_scale_x86(gqa_scores[g], score_n, max_s[g]);
                            } else
#endif
                            {
                                for (int j = 0; j < score_n; j++) {
                                    gqa_scores[g][j] = expf(gqa_scores[g][j] - max_s[g]);
                                    denom += gqa_scores[g][j];
                                }
                            }
                            inv_s[g] = denom > 0.0f ? 1.0f / denom : 0.0f;
                        }
                        if (score_n >= 256) {
                            for (int g = 0; g < 8; g++) {
                                float inv = inv_s[g];
                                for (int j = 0; j < score_n; j++) gqa_scores[g][j] *= inv;
                            }
                            float acc8f[8][QWEN4_ATTN_HEAD_DIM];
                            qsa_acc8_v_256_f16(st->v, t_sel, score_n, kh, &gqa_scores[0][0], 2052u, acc8f);
                            for (int g = 0; g < 8; g++) {
                                int h = kh * 8 + g;
                                const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
#if defined(__x86_64__)
                                if (xk_attn->sigmoid_vec) {
                                    float sig_g[QWEN4_ATTN_HEAD_DIM];
                                    xk_attn->sigmoid_vec(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
                                    qsa_mul256_x86(out_flat + h * QWEN4_ATTN_HEAD_DIM, acc8f[g], sig_g);
                                } else
#endif
                                {
                                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                                        out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = acc8f[g][d] * sigmoid_f32(gate[d]);
                                    }
                                }
                            }
                        } else {
                            double acc8[8][QWEN4_ATTN_HEAD_DIM];
#if defined(__x86_64__)
                            if (qwen4_x86_get_kernels()->has_f16c) {
                                qsa_acc8_v_f64_x86(st->v, t_sel, score_n, kh, &gqa_scores[0][0], 2052u, inv_s, acc8);
                            } else
#endif
                            {
                                memset(acc8, 0, sizeof(acc8));
                                for (int j = 0; j < score_n; j++) {
                                    const uint16_t *v = st->v + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                                    for (int g = 0; g < 8; g++) {
                                        double weight = (double)(gqa_scores[g][j] * inv_s[g]);
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                                        float64x2_t wv = vdupq_n_f64(weight);
                                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                                            float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + d)));
                                            vst1q_f64(acc8[g] + d + 0, vaddq_f64(vld1q_f64(acc8[g] + d + 0), vmulq_f64(vcvt_f64_f32(vget_low_f32(vf)),  wv)));
                                            vst1q_f64(acc8[g] + d + 2, vaddq_f64(vld1q_f64(acc8[g] + d + 2), vmulq_f64(vcvt_f64_f32(vget_high_f32(vf)), wv)));
                                        }
#else
                                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) acc8[g][d] += weight * (double) f16_to_f32_fast(v[d]);
#endif
                                    }
                                }
                            }
                            for (int g = 0; g < 8; g++) {
                                int h = kh * 8 + g;
                                const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
                                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                                    out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc8[g][d] * sigmoid_f32(gate[d]);
                                }
                            }
                        }
                    }
                }
            }
        }
        }
    } else {
        /* Decode / MTP1 (seq_len < 8):
         *   - Select indices per token first, then:
         *   - When `score_n >= 64`: 8-thread parallel KV-split GQA (2 KV heads x 4 KV-chunks = 8 threads,
         *     reading each K and V cell ONCE across all 8 query heads — 8x less KV bandwidth!).
         *   - When `score_n < 64`: single OpenMP parallel loop across all `seq_len * 16` (t, h) pairs! */
        int max_scores = 0;
        int sel_small[8][2052];
        int score_ns[8] = {0};
        for (int t = 0; t < seq_len; t++) {
            const int is_b2 = (tree_fork && t == 2);
            size_t pos = is_b2 ? ((size_t) pos_offset + 1u) : ((size_t) pos_offset + (size_t) t);
            const float *iqrow = iq + (size_t) t * iqn;
            float saved_pool[QWEN4_INDEXER_DIM];
            int swapped_pool = 0;
            size_t p_b2 = 0;
            if (is_b2 && ((pos + 1u) % (size_t) ctx->indexer_kpool) == 0u &&
                ((pos + 1u) / (size_t) ctx->indexer_kpool) > (size_t)(ctx->indexer_top_k / ctx->indexer_kpool)) {
                p_b2 = pos / (size_t) ctx->indexer_kpool;
                float *pooled = st->index_pooled + p_b2 * QWEN4_INDEXER_DIM;
                memcpy(saved_pool, pooled, sizeof(saved_pool));
                memset(pooled, 0, sizeof(saved_pool));
                for (int m = 0; m < ctx->indexer_kpool; m++) {
                    size_t ms = p_b2 * (size_t) ctx->indexer_kpool + (size_t) m;
                    if (ms == pos) ms = (size_t) pos_offset + 2u;
                    const float *member = st->index_raw + ms * QWEN4_INDEXER_DIM;
                    for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
                }
                for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
                rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
                float cos_p[32], sin_p[32];
                size_t first = p_b2 * (size_t) ctx->indexer_kpool;
                rope_build_for_slot_32(st, first, first, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
                rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
                swapped_pool = 1;
            }
            int nsel = 0;
            int sel_rc = attention_indexer_select(ctx, st, pos, iqrow, sel_small[t], &nsel);
            if (swapped_pool) {
                memcpy(st->index_pooled + p_b2 * QWEN4_INDEXER_DIM, saved_pool, sizeof(saved_pool));
            }
            if (sel_rc != 0 || nsel == 0) {
                attn_fail = 1;
                break;
            }
            score_ns[t] = nsel;
            if (nsel > max_scores) max_scores = nsel;
            if (is_b2) {
                const int p1 = pos_offset + 1, p2 = pos_offset + 2;
                for (int j = 0; j < nsel; j++) {
                    if (sel_small[t][j] == p1) sel_small[t][j] = p2;
                }
            }
        }

        if (!attn_fail) {
            if (max_scores >= 256) {
                /* Single-barrier `(t, w)` parallel register-tiled FP32 NEON KV-split GQA! */
                float part_max[8][8][8];
                float part_sum[8][8][8];
                float (*part_acc)[8][8][QWEN4_ATTN_HEAD_DIM] =
                    (float (*)[8][8][QWEN4_ATTN_HEAD_DIM]) ctx->scratch_part_acc;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
                for (int tw = 0; tw < seq_len * 8; tw++) {
                    int t = tw / 8;
                    int w = tw % 8;
                    const float *qrow = qfull + (size_t) t * qn;
                    const int score_n = score_ns[t];
                    const int *t_sel  = sel_small[t];
                    int kh = w / 4;
                    int chunk = w % 4;
                    int j_beg = (score_n * chunk) / 4;
                    int j_end = (score_n * (chunk + 1)) / 4;
                    int j_len = j_end - j_beg;

                    for (int g = 0; g < 8; g++) {
                        part_max[t][w][g] = -INFINITY;
                        part_sum[t][w][g] = 0.0f;
                    }
                    if (j_len <= 0) {
                        memset(part_acc[t][w], 0, sizeof(part_acc[t][w]));
                        continue;
                    }

                    float loc_sc[8][516];
                    const float *q_grp = qrow + kh * 8 * 512;
                    for (int jj = 0; jj < j_len; jj++) {
                        const uint16_t *k = st->k + (size_t) t_sel[j_beg + jj] * QWEN4_ATTN_KV_WIDTH +
                                            kh * QWEN4_ATTN_HEAD_DIM;
                        float d8[8];
                        qsa_dot8_256_f16(q_grp, k, attn_scale, d8, use_f16c);
                        for (int g = 0; g < 8; g++) {
                            loc_sc[g][jj] = d8[g];
                            if (d8[g] > part_max[t][w][g]) part_max[t][w][g] = d8[g];
                        }
                    }
                    for (int g = 0; g < 8; g++) {
                        float dsum = 0.0f;
                        float m_g = part_max[t][w][g];
                        for (int jj = 0; jj < j_len; jj++) {
                            float es = expf(loc_sc[g][jj] - m_g);
                            loc_sc[g][jj] = es;
                            dsum += es;
                        }
                        part_sum[t][w][g] = dsum;
                    }
                    qsa_acc8_v_256_f16(st->v, t_sel + j_beg, j_len, kh, &loc_sc[0][0], 516u, part_acc[t][w]);
                }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int th = 0; th < seq_len * QWEN4_ATTN_Q_HEADS; th++) {
                    int t  = th / QWEN4_ATTN_Q_HEADS;
                    int h  = th % QWEN4_ATTN_Q_HEADS;
                    int kh = h / 8;
                    int g  = h % 8;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat   = attnflat + (size_t) t * nout;

                    float g_max = -INFINITY;
                    for (int c = 0; c < 4; c++) {
                        float pm = part_max[t][kh * 4 + c][g];
                        if (pm > g_max) g_max = pm;
                    }
                    float g_sum = 0.0f;
                    float g_acc[QWEN4_ATTN_HEAD_DIM];
                    memset(g_acc, 0, sizeof(g_acc));
                    for (int c = 0; c < 4; c++) {
                        int w = kh * 4 + c;
                        if (part_sum[t][w][g] <= 0.0f) continue;
                        float scale_c = expf(part_max[t][w][g] - g_max);
                        g_sum += part_sum[t][w][g] * scale_c;
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                            g_acc[d] += part_acc[t][w][g][d] * scale_c;
                        }
                    }
                    float inv = g_sum > 0.0f ? (1.0f / g_sum) : 0.0f;
                    const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
#if defined(__aarch64__)
                    if (qwen4_compact_hc_enabled()) {
                        float sig_g[QWEN4_ATTN_HEAD_DIM];
                        cix_sigmoid_vec_neon(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4)
                            vst1q_f32(out_flat + h * QWEN4_ATTN_HEAD_DIM + d,
                                      vmulq_f32(vmulq_n_f32(vld1q_f32(g_acc + d), inv), vld1q_f32(sig_g + d)));
                    } else
#endif
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                        out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (g_acc[d] * inv) * sigmoid_f32(gate[d]);
                    }
                }
            } else if (score_ns[0] >= 64) {
                /* Medium-context decode/verify (`64 <= score_n < 256`): KV-head-outer GQA
                 * reads each K and V cell ONCE across all 8 query heads while keeping FP64 V accum! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int tk = 0; tk < seq_len * QWEN4_ATTN_KV_HEADS; tk++) {
                    int t  = tk / QWEN4_ATTN_KV_HEADS;
                    int kh = tk % QWEN4_ATTN_KV_HEADS;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat   = attnflat + (size_t) t * nout;
                    const int score_n = score_ns[t];
                    const int *t_sel  = sel_small[t];

                    float gqa_sc[8][256];
                    float max_s[8];
                    for (int g = 0; g < 8; g++) max_s[g] = -INFINITY;
                    if (score_n >= 64) {
                        const float *q_grp = qrow + kh * 8 * 512;
                        for (int j = 0; j < score_n; j++) {
                            const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                            float d8[8];
                            qsa_dot8_256_f16(q_grp, k, attn_scale, d8, use_f16c);
                            for (int g = 0; g < 8; g++) {
                                gqa_sc[g][j] = d8[g];
                                if (d8[g] > max_s[g]) max_s[g] = d8[g];
                            }
                        }
                    } else {
                        for (int j = 0; j < score_n; j++) {
                            const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                            for (int g = 0; g < 8; g++) {
                                const float *q = qrow + (kh * 8 + g) * 512;
                                float sc = qsa_dot_256_f16(q, k, use_f16c) * attn_scale;
                                gqa_sc[g][j] = sc;
                                if (sc > max_s[g]) max_s[g] = sc;
                            }
                        }
                    }
                    float inv_s[8];
                    for (int g = 0; g < 8; g++) {
                        float denom = 0.0f;
                        for (int j = 0; j < score_n; j++) {
                            gqa_sc[g][j] = expf(gqa_sc[g][j] - max_s[g]);
                            denom += gqa_sc[g][j];
                        }
                        inv_s[g] = denom > 0.0f ? 1.0f / denom : 0.0f;
                    }
                    double acc8[8][QWEN4_ATTN_HEAD_DIM];
#if defined(__x86_64__)
                    if (qwen4_x86_get_kernels()->has_f16c) {
                        qsa_acc8_v_f64_x86(st->v, t_sel, score_n, kh, &gqa_sc[0][0], 256u, inv_s, acc8);
                    } else
#endif
                    {
                        memset(acc8, 0, sizeof(acc8));
                        for (int j = 0; j < score_n; j++) {
                            const uint16_t *v = st->v + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                            for (int g = 0; g < 8; g++) {
                                double weight = (double)(gqa_sc[g][j] * inv_s[g]);
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                                float64x2_t wv = vdupq_n_f64(weight);
                                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                                    float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + d)));
                                    vst1q_f64(acc8[g] + d + 0, vaddq_f64(vld1q_f64(acc8[g] + d + 0), vmulq_f64(vcvt_f64_f32(vget_low_f32(vf)),  wv)));
                                    vst1q_f64(acc8[g] + d + 2, vaddq_f64(vld1q_f64(acc8[g] + d + 2), vmulq_f64(vcvt_f64_f32(vget_high_f32(vf)), wv)));
                                }
#else
                                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) acc8[g][d] += weight * (double) f16_to_f32_fast(v[d]);
#endif
                            }
                        }
                    }
                    for (int g = 0; g < 8; g++) {
                        int h = kh * 8 + g;
                        const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
#if defined(__aarch64__)
                        if (qwen4_compact_hc_enabled()) {
                            float sig_g[QWEN4_ATTN_HEAD_DIM];
                            cix_sigmoid_vec_neon(sig_g, gate, QWEN4_ATTN_HEAD_DIM);
                            for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++)
                                out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc8[g][d] * sig_g[d];
                        } else
#endif
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                            out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc8[g][d] * sigmoid_f32(gate[d]);
                        }
                    }
                }
            } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int th = 0; th < seq_len * QWEN4_ATTN_Q_HEADS; th++) {
                    int t = th / QWEN4_ATTN_Q_HEADS;
                    int h = th % QWEN4_ATTN_Q_HEADS;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat = attnflat + (size_t) t * nout;
                    const int score_n = score_ns[t];
                    const int *selected = sel_small[t];

                    const float *q = qrow + h * 512;
                    const float *g = q + QWEN4_ATTN_HEAD_DIM;
                    int kh = h / (QWEN4_ATTN_Q_HEADS / QWEN4_ATTN_KV_HEADS);
                    float max_score = -INFINITY;
                    float score_scratch[256];
                    for (int j = 0; j < score_n; j++) {
                        const uint16_t *k = st->k + (size_t) selected[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                        score_scratch[j] = qsa_dot_256_f16(q, k, use_f16c) * attn_scale;
                        if (score_scratch[j] > max_score) max_score = score_scratch[j];
                    }
                    float denom = 0.0f;
                    for (int j = 0; j < score_n; j++) {
                        score_scratch[j] = expf(score_scratch[j] - max_score);
                        denom += score_scratch[j];
                    }
                    float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
                    double acc[QWEN4_ATTN_HEAD_DIM];
                    memset(acc, 0, sizeof(acc));
                    for (int j = 0; j < score_n; j++) {
                        const uint16_t *v = st->v + (size_t) selected[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                        double weight = (double)(score_scratch[j] * inv);
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                        float64x2_t wv = vdupq_n_f64(weight);
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d += 4) {
                            float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + d)));
                            vst1q_f64(acc + d + 0, vaddq_f64(vld1q_f64(acc + d + 0), vmulq_f64(vcvt_f64_f32(vget_low_f32(vf)),  wv)));
                            vst1q_f64(acc + d + 2, vaddq_f64(vld1q_f64(acc + d + 2), vmulq_f64(vcvt_f64_f32(vget_high_f32(vf)), wv)));
                        }
#elif defined(__x86_64__)
                        if (use_f16c) qsa_acc1_v_f64_x86(acc, v, weight);
                        else for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) acc[d] += weight * (double) f16_to_f32_fast(v[d]);
#else
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) acc[d] += weight * (double) f16_to_f32_fast(v[d]);
#endif
                    }
#if defined(__aarch64__)
                    if (qwen4_compact_hc_enabled()) {
                        float sig_g[QWEN4_ATTN_HEAD_DIM];
                        cix_sigmoid_vec_neon(sig_g, g, QWEN4_ATTN_HEAD_DIM);
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++)
                            out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc[d] * sig_g[d];
                    } else
#endif
                    for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                        out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc[d] * sigmoid_f32(g[d]);
                    }
                }
            }
        }
    }
    return attn_fail ? -1 : 0;
}

int attention_run(attention_ctx *ctx, const float *input, float *output,
                  void *kv_cache, int pos_offset, int seq_len) {
    return attention_run_impl(ctx, input, output, kv_cache, pos_offset, seq_len, 0);
}

int attention_run_tree2(attention_ctx *ctx, const float *input, float *output,
                        void *kv_cache, int pos_offset) {
    return attention_run_impl(ctx, input, output, kv_cache, pos_offset, 3, 1);
}

int attention_commit_tree2_branch2(const attention_ctx *ctx, void *kv_cache, int pos_t0) {
    if (!ctx || !kv_cache || pos_t0 < 0) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    const size_t p1 = (size_t) pos_t0 + 1u;
    const size_t p2 = (size_t) pos_t0 + 2u;
    if (p2 >= st->capacity) return -1;
    memcpy(st->k + p1 * QWEN4_ATTN_KV_WIDTH, st->k + p2 * QWEN4_ATTN_KV_WIDTH,
           QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
    memcpy(st->v + p1 * QWEN4_ATTN_KV_WIDTH, st->v + p2 * QWEN4_ATTN_KV_WIDTH,
           QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
    memcpy(st->index_raw + p1 * QWEN4_INDEXER_DIM, st->index_raw + p2 * QWEN4_INDEXER_DIM,
           QWEN4_INDEXER_DIM * sizeof(float));
    if (((p1 + 1u) % (size_t) ctx->indexer_kpool) == 0u) {
        size_t p = p1 / (size_t) ctx->indexer_kpool;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first, first, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    st->n_tokens = p1 + 1u;
    return 0;
}

void attention_cleanup(attention_ctx *ctx) {
    if (!ctx) return;
    free(ctx->scratch_qfull);
    free(ctx->scratch_knew);
    free(ctx->scratch_vnew);
    free(ctx->scratch_iq);
    free(ctx->scratch_ik);
    free(ctx->scratch_attnflat);
    free(ctx->scratch_part_acc);
    free(ctx->scratch_pscores);
    free(ctx->owned_idx_q_q8);
    free(ctx->owned_idx_k_q8);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 5. Top-8 Softmax Expert Router
 * ============================================================================ */

int expert_router_init(expert_router_ctx *ctx, const float *gate_inp_f32,
                       int block_idx, float weights_scale) {
    if (!ctx || !gate_inp_f32 || block_idx < 0 || block_idx > QWEN4_N_BLOCKS ||
        !isfinite(weights_scale) || weights_scale <= 0.0f) {
        return -1;
    }
    ctx->gate_inp_weight = gate_inp_f32;
    ctx->block_idx = block_idx;
    ctx->num_experts = QWEN4_N_EXPERTS;
    ctx->top_k = QWEN4_TOP_K;
    ctx->weights_scale = weights_scale;
    return 0;
}

int expert_router_select_rows(const expert_router_ctx *ctx, const float *input, size_t n_rows,
                              float *scores, int *selected_indices, float *selected_weights) {
    if (!ctx || !ctx->gate_inp_weight || !input || !scores ||
        !selected_indices || !selected_weights || n_rows == 0) {
        return -1;
    }
    const size_t E = (size_t) ctx->num_experts;
    const int K = ctx->top_k;
    if (E != QWEN4_N_EXPERTS || K <= 0 || (size_t) K > E) return -1;

    if (matmul_f32(input, ctx->gate_inp_weight, scores, n_rows, E, QWEN4_N_EMBD) != 0) {
        return -1;
    }

    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && n_rows >= 8u)
#endif
    for (size_t t = 0; t < n_rows; t++) {
        const float *row_scores = scores + t * E;
        int   *tok_idx = selected_indices + t * (size_t) K;
        float *tok_w   = selected_weights + t * (size_t) K;

        for (size_t e = 0; e < E; e++) {
            if (!isfinite(row_scores[e])) { bad = 1; break; }
        }
        if (bad) continue;

        /* Single-pass descending top-K insertion sort (8x fewer scans than K=8 linear passes;
         * strict '>' preserves lowest expert ID on exact ties). */
        int used = 0;
        for (int e = 0; e < (int) E; e++) {
            float v = row_scores[e];
            if (used < K) {
                int p = used++;
                while (p > 0 && v > tok_w[p - 1]) {
                    tok_w[p]   = tok_w[p - 1];
                    tok_idx[p] = tok_idx[p - 1];
                    p--;
                }
                tok_w[p]   = v;
                tok_idx[p] = e;
            } else if (v > tok_w[K - 1]) {
                int p = K - 1;
                while (p > 0 && v > tok_w[p - 1]) {
                    tok_w[p]   = tok_w[p - 1];
                    tok_idx[p] = tok_idx[p - 1];
                    p--;
                }
                tok_w[p]   = v;
                tok_idx[p] = e;
            }
        }

        float max_s = tok_w[0];
        float sum_exp = 0.0f;
        for (int k = 0; k < K; k++) {
            tok_w[k] = expf(tok_w[k] - max_s);
            sum_exp += tok_w[k];
        }
        if (!(sum_exp > 0.0f) || !isfinite(sum_exp)) { bad = 1; continue; }
        float scale = ctx->weights_scale / sum_exp;
        for (int k = 0; k < K; k++) {
            tok_w[k] *= scale;
            if (!isfinite(tok_w[k])) bad = 1;
        }
    }
    return bad ? -1 : 0;
}

int expert_router_select(const expert_router_ctx *ctx, const float *input,
                         float *scores, int *selected_indices, float *selected_weights) {
    return expert_router_select_rows(ctx, input, 1, scores, selected_indices, selected_weights);
}

int expert_router_aggregate_rows(const expert_router_ctx *ctx, const float *const *expert_outputs,
                                 const float *weights, size_t n_rows, float *output) {
    if (!ctx || !expert_outputs || !weights || !output || n_rows == 0) return -1;
    const int K = ctx->top_k;
    memset(output, 0, n_rows * QWEN4_N_EMBD * sizeof(float));

    for (size_t t = 0; t < n_rows; t++) {
        float *dst = output + t * QWEN4_N_EMBD;
        for (int k = 0; k < K; k++) {
            if (!expert_outputs[k]) return -1;
            const float *src = expert_outputs[k] + t * QWEN4_N_EMBD;
            float w = weights[t * (size_t) K + (size_t) k];
            if (!isfinite(w)) return -1;
            for (int d = 0; d < QWEN4_N_EMBD; d++) {
                if (!isfinite(src[d])) return -1;
                dst[d] += w * src[d];
            }
        }
    }
    return 0;
}

void expert_router_cleanup(expert_router_ctx *ctx) {
    (void) ctx;
}

/* ============================================================================
 * 6. Sigmoid-Gated Shared Expert (Q8_0 SwiGLU + F32 scalar gate)
 * ============================================================================ */

int shared_expert_init_set(shared_expert_ctx *ctx, const gguf_model_set *set, int block_idx) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;

    const uint64_t gu_dims[2] = {QWEN4_N_EMBD, QWEN4_FFN_EXP};
    const uint64_t dn_dims[2] = {QWEN4_FFN_EXP, QWEN4_N_EMBD};
    const uint64_t gi_dims[1] = {QWEN4_N_EMBD};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_shexp.weight", block_idx);
    ctx->gate_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, gu_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_up_shexp.weight", block_idx);
    ctx->up_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, gu_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_down_shexp.weight", block_idx);
    ctx->down_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, dn_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp_shexp.weight", block_idx);
    ctx->gate_inp_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 1, gi_dims, NULL);

    return (ctx->gate_weight && ctx->up_weight && ctx->down_weight && ctx->gate_inp_weight) ? 0 : -1;
}

int shared_expert_run_rows(const shared_expert_ctx *ctx, const float *input,
                           size_t n_rows, float *output) {
    if (!ctx || !ctx->gate_weight || !ctx->up_weight || !ctx->down_weight ||
        !ctx->gate_inp_weight || !input || !output || n_rows == 0) {
        return -1;
    }

    const size_t in_q8_row = (QWEN4_N_EMBD / 32u) * 34u;
#if defined(__x86_64__)
    {
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        int fuse_all = (n_rows <= 4u && xk->has_avx2 && xk->q8_mx4 && xk->q8_prep && xk->silu_vec);
#ifdef _OPENMP
        if (omp_in_parallel()) fuse_all = 0;
#endif
        if (fuse_all) {
            /* Single-team fused shared expert: gate + up + SwiGLU + Q8_0 quant + down + sigmoid gate! */
            const size_t nb_in  = QWEN4_N_EMBD / 32u;   /* 64 */
            const size_t nb_act = QWEN4_FFN_EXP / 32u;  /* 16 */
            const size_t rb_act = nb_act * 34u;         /* 544 */
            const uint8_t *w_gate = (const uint8_t *) ctx->gate_weight;
            const uint8_t *w_up   = (const uint8_t *) ctx->up_weight;
            const uint8_t *w_down = (const uint8_t *) ctx->down_weight;

            uint8_t x_q8[4u * 64u * 34u];
            float   x_ad[4u * 64u];
            int32_t x_as[4u * 64u];
            float   act_s[4u * QWEN4_FFN_EXP];
            uint8_t act_q8[4u * 16u * 34u];
            float   act_ad[4u * 16u];
            int32_t act_as[4u * 16u];
            float   sgate[4];
            int nonfinite = 0;

            for (size_t t = 0; t < n_rows; t++) {
                q8_0_quant_row(input + t * QWEN4_N_EMBD, x_q8 + t * in_q8_row, QWEN4_N_EMBD);
            }
            xk->q8_prep(x_q8, in_q8_row, n_rows, nb_in, x_ad, x_as);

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
                const size_t gu_quads = QWEN4_FFN_EXP / 4u; /* 128 */
                size_t q_beg = 0, q_end = gu_quads;
                qwen4_omp_range(gu_quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t r0 = 4u * q;
                    float g4[4][4], u4[4][4], sg4[16];
                    xk->q8_mx4(x_q8, in_q8_row, x_ad, x_as,
                               w_gate + (r0 + 0u) * in_q8_row, w_gate + (r0 + 1u) * in_q8_row,
                               w_gate + (r0 + 2u) * in_q8_row, w_gate + (r0 + 3u) * in_q8_row,
                               nb_in, n_rows,
                               g4[0], n_rows > 1u ? g4[1] : NULL,
                               n_rows > 2u ? g4[2] : NULL, n_rows > 3u ? g4[3] : NULL);
                    xk->q8_mx4(x_q8, in_q8_row, x_ad, x_as,
                               w_up + (r0 + 0u) * in_q8_row, w_up + (r0 + 1u) * in_q8_row,
                               w_up + (r0 + 2u) * in_q8_row, w_up + (r0 + 3u) * in_q8_row,
                               nb_in, n_rows,
                               u4[0], n_rows > 1u ? u4[1] : NULL,
                               n_rows > 2u ? u4[2] : NULL, n_rows > 3u ? u4[3] : NULL);
                    xk->silu_vec(sg4, &g4[0][0], n_rows * 4u);
                    for (size_t t = 0; t < n_rows; t++) {
                        float *da = act_s + t * QWEN4_FFN_EXP + r0;
                        const float *gs = sg4 + t * 4u;
                        for (size_t k = 0; k < 4u; k++) da[k] = gs[k] * u4[t][k];
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (tid == 0) {
                    for (size_t t = 0; t < n_rows; t++) {
                        q8_0_quant_row(act_s + t * QWEN4_FFN_EXP, act_q8 + t * rb_act, QWEN4_FFN_EXP);
                        float dot = dot2048_f32_x86(input + t * QWEN4_N_EMBD, ctx->gate_inp_weight);
                        sgate[t] = sigmoid_f32(dot);
                        if (!isfinite(sgate[t])) nonfinite = 1;
                    }
                    xk->q8_prep(act_q8, rb_act, n_rows, nb_act, act_ad, act_as);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                const size_t dn_quads = QWEN4_N_EMBD / 4u; /* 512 */
                size_t d_beg = 0, d_end = dn_quads;
                qwen4_omp_range(dn_quads, tid, nth, &d_beg, &d_end);
                for (size_t q = d_beg; q < d_end; q++) {
                    const size_t d0 = 4u * q;
                    float d4[4][4];
                    xk->q8_mx4(act_q8, rb_act, act_ad, act_as,
                               w_down + (d0 + 0u) * rb_act, w_down + (d0 + 1u) * rb_act,
                               w_down + (d0 + 2u) * rb_act, w_down + (d0 + 3u) * rb_act,
                               nb_act, n_rows,
                               d4[0], n_rows > 1u ? d4[1] : NULL,
                               n_rows > 2u ? d4[2] : NULL, n_rows > 3u ? d4[3] : NULL);
                    for (size_t t = 0; t < n_rows; t++) {
                        float *yo = output + t * QWEN4_N_EMBD + d0;
                        float sg = sgate[t];
                        for (size_t k = 0; k < 4u; k++) {
                            float v = d4[t][k] * sg;
                            yo[k] = v;
                            if (!isfinite(v)) nonfinite = 1;
                        }
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
#endif

    const size_t act_q8_row = (QWEN4_FFN_EXP / 32u) * 34u;
    float gate_stack[4 * QWEN4_FFN_EXP];
    float up_stack[4 * QWEN4_FFN_EXP];
    float act_stack[4 * QWEN4_FFN_EXP];
    uint8_t q8_stack[4 * (QWEN4_N_EMBD / 32u) * 34u];
    uint8_t aq8_stack[4 * (QWEN4_FFN_EXP / 32u) * 34u];

    int claimed_sh_ws = 0;
    uint8_t *sh_ws = NULL;
    float   *gate_out = gate_stack;
    float   *up_out   = up_stack;
    float   *act      = act_stack;
    uint8_t *in_q8    = q8_stack;
    uint8_t *act_q8   = aq8_stack;
    if (n_rows > 4u) {
        const size_t g_sz  = ((n_rows * QWEN4_FFN_EXP * sizeof(float)) + 63u) & ~63ULL;
        const size_t iq_sz = ((n_rows * in_q8_row) + 63u) & ~63ULL;
        const size_t aq_sz = ((n_rows * act_q8_row) + 63u) & ~63ULL;
        sh_ws = layers_acquire_tmp_ws(3u * g_sz + iq_sz + aq_sz, &claimed_sh_ws);
        if (!sh_ws) return -1;
        gate_out = (float *) sh_ws;
        up_out   = (float *)(sh_ws + g_sz);
        act      = (float *)(sh_ws + 2u * g_sz);
        in_q8    = sh_ws + 3u * g_sz;
        act_q8   = sh_ws + 3u * g_sz + iq_sz;
    }
    int rc = -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8u)
#endif
    for (size_t t = 0; t < n_rows; t++) {
        q8_0_quant_row(input + t * QWEN4_N_EMBD, in_q8 + t * in_q8_row, QWEN4_N_EMBD);
    }

#ifdef _OPENMP
    const int can_fuse_shexp = (n_rows <= 8u && !omp_in_parallel());
#else
    const int can_fuse_shexp = (n_rows <= 8u);
#endif
    if (can_fuse_shexp) {
        /* Fused single-barrier gate + up + SwiGLU partitioned across all P+E cores! */
        const size_t quads = QWEN4_FFN_EXP / 4u; /* 128 4-row groups */
        const size_t q8_w_row = (QWEN4_N_EMBD / 32u) * 34u;
        int sh_fail = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:sh_fail)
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
            const size_t r0 = q_beg * 4u;
            const size_t slice_n = (q_end - q_beg) * 4u;
            if (slice_n > 0) {
                float gs[8 * QWEN4_FFN_EXP], us[8 * QWEN4_FFN_EXP];
                if (matmul_q8_0_prequant_cpu(in_q8, (const uint8_t *) ctx->gate_weight + r0 * q8_w_row,
                                             gs, n_rows, slice_n, QWEN4_N_EMBD) != 0 ||
                    matmul_q8_0_prequant_cpu(in_q8, (const uint8_t *) ctx->up_weight + r0 * q8_w_row,
                                             us, n_rows, slice_n, QWEN4_N_EMBD) != 0) {
                    sh_fail = 1;
                } else {
                    for (size_t r = 0; r < n_rows; r++) {
                        float *dst_a = act + r * QWEN4_FFN_EXP + r0;
#if defined(__x86_64__)
                        if (qwen4_x86_get_kernels()->silu_vec) {
                            qwen4_x86_get_kernels()->silu_vec(dst_a, gs + r * slice_n, slice_n);
                            for (size_t i = 0; i < slice_n; i++) dst_a[i] *= us[r * slice_n + i];
                        } else
#endif
                        {
                            for (size_t i = 0; i < slice_n; i++) {
                                dst_a[i] = silu_f32(gs[r * slice_n + i]) * us[r * slice_n + i];
                            }
                        }
                    }
                }
            }
        }
        if (sh_fail) goto cleanup;
        for (size_t r = 0; r < n_rows; r++) {
            q8_0_quant_row(act + r * QWEN4_FFN_EXP, act_q8 + r * act_q8_row, QWEN4_FFN_EXP);
        }
    } else {
        const uint8_t *b_list[2] = { ctx->gate_weight, ctx->up_weight };
        const size_t   n_list[2] = { QWEN4_FFN_EXP, QWEN4_FFN_EXP };
        float         *c_list[2] = { gate_out, up_out };
        if (matmul_multi_q8_0_prequant_cpu(in_q8, 2u, b_list, n_list, c_list, n_rows, QWEN4_N_EMBD) != 0)
            goto cleanup;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8u)
#endif
        for (size_t r = 0; r < n_rows; r++) {
            float *ar = act + r * QWEN4_FFN_EXP;
            const float *gr = gate_out + r * QWEN4_FFN_EXP;
            const float *ur = up_out   + r * QWEN4_FFN_EXP;
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) {
                qwen4_x86_get_kernels()->silu_vec(ar, gr, QWEN4_FFN_EXP);
                mul512_inplace_x86(ar, ur);
            } else
#endif
            {
                for (size_t i = 0; i < QWEN4_FFN_EXP; i++) ar[i] = silu_f32(gr[i]) * ur[i];
            }
            q8_0_quant_row(ar, act_q8 + r * act_q8_row, QWEN4_FFN_EXP);
        }
    }

    if (matmul_q8_0_prequant(act_q8, ctx->down_weight, output, n_rows, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0)
        goto cleanup;

    /* Parallel AVX2 shared-expert sigmoid gate: ffn_shexp *= sigmoid(dot(input, ffn_gate_inp_shexp)) */
    {
        int gate_bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:gate_bad) if (!omp_in_parallel() && n_rows >= 8u)
#endif
        for (size_t t = 0; t < n_rows; t++) {
            const float *x = input + t * QWEN4_N_EMBD;
            float dot = 0.0f;
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->silu_vec) {
                dot = dot2048_f32_x86(x, ctx->gate_inp_weight);
            } else
#endif
            {
                for (int d = 0; d < QWEN4_N_EMBD; d++) dot += x[d] * ctx->gate_inp_weight[d];
            }
            float g = sigmoid_f32(dot);
            if (!isfinite(g)) { gate_bad = 1; continue; }
            float *y = output + t * QWEN4_N_EMBD;
#if defined(__x86_64__)
            if (qwen4_x86_get_kernels()->has_avx2) {
                if (scale_check_2048_x86(y, g) != 0) gate_bad = 1;
            } else
#endif
            {
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    y[d] *= g;
                    if (!isfinite(y[d])) { gate_bad = 1; break; }
                }
            }
        }
        if (gate_bad) goto cleanup;
    }
    rc = 0;

cleanup:
    if (sh_ws) layers_release_tmp_ws(sh_ws, claimed_sh_ws);
    return rc;
}

int shared_expert_run(const shared_expert_ctx *ctx, const float *input, float *output) {
    return shared_expert_run_rows(ctx, input, 1, output);
}

void shared_expert_cleanup(shared_expert_ctx *ctx) {
    (void) ctx;
}

/* ============================================================================
 * 7. Bounded Routed Expert Projection Cache
 * ============================================================================ */

static inline int expert_cache_key(int block_idx, int expert_id, int component) {
    return (block_idx * QWEN4_N_EXPERTS + expert_id) * 3 + component;
}

static inline size_t ptr_hash_idx(uintptr_t ptr, size_t mask) {
    uint64_t x = (uint64_t) ptr;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t) x & mask;
}

static void ptr_map_put(expert_cache_t *cache, const void *ptr, int32_t slot) {
    if (!cache->ptr_keys || !ptr) return;
    size_t mask = cache->ptr_cap - 1u;
    size_t h = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[h] != 0 && cache->ptr_keys[h] != (uintptr_t) ptr) {
        h = (h + 1u) & mask;
    }
    cache->ptr_keys[h] = (uintptr_t) ptr;
    cache->ptr_vals[h] = slot;
}

static int32_t ptr_map_get(const expert_cache_t *cache, const void *ptr) {
    if (!cache->ptr_keys || !ptr) return -1;
    size_t mask = cache->ptr_cap - 1u;
    size_t h = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[h] != 0) {
        if (cache->ptr_keys[h] == (uintptr_t) ptr) return cache->ptr_vals[h];
        h = (h + 1u) & mask;
    }
    return -1;
}

static void ptr_map_del(expert_cache_t *cache, const void *ptr) {
    if (!cache->ptr_keys || !ptr) return;
    size_t mask = cache->ptr_cap - 1u;
    size_t i = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[i] != 0) {
        if (cache->ptr_keys[i] == (uintptr_t) ptr) break;
        i = (i + 1u) & mask;
    }
    if (cache->ptr_keys[i] == 0) return;

    size_t j = i;
    for (;;) {
        j = (j + 1u) & mask;
        if (cache->ptr_keys[j] == 0) break;
        size_t r = ptr_hash_idx(cache->ptr_keys[j], mask);
        if ((i <= j) ? (i < r && r <= j) : (i < r || r <= j)) continue;
        cache->ptr_keys[i] = cache->ptr_keys[j];
        cache->ptr_vals[i] = cache->ptr_vals[j];
        i = j;
    }
    cache->ptr_keys[i] = 0;
    cache->ptr_vals[i] = -1;
}

static void lru_unlink(expert_cache_t *cache, int32_t idx) {
    cached_expert_t *e = &cache->entries[idx];
    if (e->lru_kind == 0) return;
    int32_t *head = (e->lru_kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (e->lru_kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    if (e->lru_prev >= 0) cache->entries[e->lru_prev].lru_next = e->lru_next;
    else *head = e->lru_next;
    if (e->lru_next >= 0) cache->entries[e->lru_next].lru_prev = e->lru_prev;
    else *tail = e->lru_prev;
    e->lru_prev = -1;
    e->lru_next = -1;
    e->lru_kind = 0;
}

static void lru_push_tail(expert_cache_t *cache, int32_t idx) {
    cached_expert_t *e = &cache->entries[idx];
    int8_t kind = e->is_hot ? 2 : 1;
    int32_t *head = (kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    e->lru_kind = kind;
    e->lru_prev = *tail;
    e->lru_next = -1;
    if (*tail >= 0) cache->entries[*tail].lru_next = idx;
    else *head = idx;
    *tail = idx;
}

static void lru_relocate(expert_cache_t *cache, int32_t old_idx, int32_t new_idx) {
    cached_expert_t *e = &cache->entries[new_idx];
    if (e->lru_kind == 0) return;
    int32_t *head = (e->lru_kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (e->lru_kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    if (e->lru_prev >= 0) cache->entries[e->lru_prev].lru_next = new_idx;
    else if (*head == old_idx) *head = new_idx;
    if (e->lru_next >= 0) cache->entries[e->lru_next].lru_prev = new_idx;
    else if (*tail == old_idx) *tail = new_idx;
}

int expert_cache_init(expert_cache_t *cache, size_t max_entries, size_t max_bytes) {
    if (!cache || max_entries == 0 || max_bytes == 0 ||
        max_entries > SIZE_MAX / sizeof(cached_expert_t)) {
        return -1;
    }
    memset(cache, 0, sizeof(*cache));
    size_t pcap = 64u;
    while (pcap < max_entries * 4u) {
        if (pcap > SIZE_MAX / 2u) return -1;
        pcap *= 2u;
    }
    cache->entries    = calloc(max_entries, sizeof(cached_expert_t));
    cache->slot_index = malloc((size_t) QWEN4_EXPERT_KEY_SPACE * sizeof(int32_t));
    cache->ptr_keys   = calloc(pcap, sizeof(uintptr_t));
    cache->ptr_vals   = malloc(pcap * sizeof(int32_t));
    if (!cache->entries || !cache->slot_index || !cache->ptr_keys || !cache->ptr_vals) {
        expert_cache_cleanup(cache);
        return -1;
    }
    for (size_t i = 0; i < (size_t) QWEN4_EXPERT_KEY_SPACE; i++) cache->slot_index[i] = -1;
    for (size_t i = 0; i < pcap; i++) cache->ptr_vals[i] = -1;
    cache->ptr_cap   = pcap;
    cache->cold_head = -1;
    cache->cold_tail = -1;
    cache->hot_head  = -1;
    cache->hot_tail  = -1;
    cache->max_entries = max_entries;
    cache->max_bytes = max_bytes;
    return 0;
}

static int validate_expert_request(int block_idx, int expert_id, int component,
                                   size_t source_size, uint32_t tensor_type,
                                   size_t *out_blocks, size_t *out_elems) {
    if (block_idx < 0 || block_idx >= QWEN4_N_BLOCKS) return -1;
    if (expert_id < 0 || expert_id >= QWEN4_N_EXPERTS) return -1;
    if (component < EXPERT_COMP_GATE || component > EXPERT_COMP_DOWN || source_size == 0) return -1;
    if (!ggml_is_q8k_type(tensor_type)) return -1;
    size_t one_block = ggml_weight_row_bytes(tensor_type, 256u);
    if (one_block == 0 || (source_size % one_block) != 0) return -1;
    *out_blocks = source_size / one_block;
    if (*out_blocks > SIZE_MAX / (256 * sizeof(float))) return -1;
    *out_elems = (*out_blocks) * 256;
    return 0;
}

size_t expert_cache_evict_lru(expert_cache_t *cache) {
    if (!cache || cache->num_cached == 0) return 0;

    int32_t v = -1;
    /* Pass 1: oldest unpinned cold entry in O(1) */
    for (int32_t cur = cache->cold_head; cur >= 0; cur = cache->entries[cur].lru_next) {
        if (cache->entries[cur].pin_count == 0) { v = cur; break; }
    }
    /* Pass 2: oldest unpinned hot entry in O(1) */
    if (v < 0) {
        for (int32_t cur = cache->hot_head; cur >= 0; cur = cache->entries[cur].lru_next) {
            if (cache->entries[cur].pin_count == 0) { v = cur; break; }
        }
    }
    if (v < 0) return 0; /* All entries currently pinned */

    size_t victim = (size_t) v;
    lru_unlink(cache, v);
    cached_expert_t *ve = &cache->entries[victim];
    int vkey = expert_cache_key(ve->block_idx, ve->expert_id, ve->component);
    cache->slot_index[vkey] = -1;
    ptr_map_del(cache, ve->data_ptr);

    if (!ve->borrowed) free(ve->data_ptr);
    if (cache->used_bytes >= ve->data_bytes) cache->used_bytes -= ve->data_bytes;
    else cache->used_bytes = 0;

    size_t last = cache->num_cached - 1u;
    if (victim != last) {
        cache->entries[victim] = cache->entries[last];
        lru_relocate(cache, (int32_t) last, (int32_t) victim);
        cached_expert_t *me = &cache->entries[victim];
        int mkey = expert_cache_key(me->block_idx, me->expert_id, me->component);
        cache->slot_index[mkey] = (int32_t) victim;
        ptr_map_put(cache, me->data_ptr, (int32_t) victim);
    }
    memset(&cache->entries[last], 0, sizeof(cached_expert_t));
    cache->num_cached--;
    cache->evictions++;
    return 1;
}

const float *expert_cache_acquire(expert_cache_t *cache, int block_idx, int expert_id,
                                  int component, const uint8_t *source_data,
                                  size_t source_size, uint32_t tensor_type) {
    size_t n_blocks = 0, n_elems = 0;
    if (!cache || !source_data || !cache->slot_index) return NULL;
    if (validate_expert_request(block_idx, expert_id, component, source_size,
                                tensor_type, &n_blocks, &n_elems) != 0) {
        return NULL;
    }
    size_t need_bytes = n_elems * sizeof(float);
    if (need_bytes > cache->max_bytes) return NULL;

    cache->access_counter++;
    const int key = expert_cache_key(block_idx, expert_id, component);
    const int32_t hit_idx = cache->slot_index[key];
    if (hit_idx >= 0) {
        cached_expert_t *e = &cache->entries[hit_idx];
        if (e->tensor_type != tensor_type || e->num_elements != n_elems) return NULL;
        lru_unlink(cache, hit_idx);
        e->last_access = cache->access_counter;
        e->access_count++;
        if (e->access_count >= 2) e->is_hot = 1;
        e->pin_count++;
        lru_push_tail(cache, hit_idx);
        cache->cache_hits++;
        return e->data_ptr;
    }

    cache->cache_misses++;
    while (cache->num_cached >= cache->max_entries ||
           cache->used_bytes + need_bytes > cache->max_bytes) {
        if (expert_cache_evict_lru(cache) == 0) return NULL;
    }

    float *buf = malloc(need_bytes);
    if (!buf) return NULL;

    if (ggml_dequant_row_f32(tensor_type, source_data, buf, n_elems) != 0) {
        free(buf);
        return NULL;
    }

    size_t idx = cache->num_cached;
    cached_expert_t *slot = &cache->entries[idx];
    memset(slot, 0, sizeof(*slot));
    slot->block_idx = block_idx;
    slot->expert_id = expert_id;
    slot->component = component;
    slot->tensor_type = tensor_type;
    slot->last_access = cache->access_counter;
    slot->access_count = 1;
    slot->is_hot = 0;     /* Admit cold; promoted to hot on second hit */
    slot->pin_count = 1;  /* Pinned until caller invokes expert_cache_release */
    slot->data_ptr = buf;
    slot->data_bytes = need_bytes;
    slot->num_elements = n_elems;
    slot->lru_prev = -1;
    slot->lru_next = -1;

    cache->slot_index[key] = (int32_t) idx;
    ptr_map_put(cache, buf, (int32_t) idx);
    cache->num_cached++;
    cache->used_bytes += need_bytes;
    lru_push_tail(cache, (int32_t) idx);
    return buf;
}

const uint8_t *expert_cache_acquire_raw(expert_cache_t *cache, int block_idx, int expert_id,
                                        int component, const uint8_t *source_data,
                                        size_t source_size, uint32_t tensor_type) {
    size_t dummy_blocks = 0, dummy_elems = 0;
    if (!cache || !source_data || !cache->slot_index ||
        validate_expert_request(block_idx, expert_id, component,
                                source_size, tensor_type,
                                &dummy_blocks, &dummy_elems) != 0 ||
        source_size > cache->max_bytes) return NULL;
    cache->access_counter++;
    const int key = expert_cache_key(block_idx, expert_id, component);
    const int32_t hit_idx = cache->slot_index[key];
    if (hit_idx >= 0) {
        cached_expert_t *e = &cache->entries[hit_idx];
        if (e->tensor_type != tensor_type || e->data_bytes != source_size) return NULL;
        lru_unlink(cache, hit_idx);
        e->last_access = cache->access_counter;
        e->access_count++;
        e->pin_count++;
        if (e->access_count >= 2) e->is_hot = 1;
        lru_push_tail(cache, hit_idx);
        cache->cache_hits++;
        return (const uint8_t *) e->data_ptr;
    }

    cache->cache_misses++;
    while (cache->num_cached >= cache->max_entries || cache->used_bytes + source_size > cache->max_bytes) {
        if (expert_cache_evict_lru(cache) == 0) return NULL;
    }
    uint8_t *buf = (uint8_t *) source_data;
    size_t idx = cache->num_cached;
    cached_expert_t *e = &cache->entries[idx];
    memset(e, 0, sizeof(*e));
    e->block_idx = block_idx; e->expert_id = expert_id; e->component = component;
    e->tensor_type = tensor_type; e->last_access = cache->access_counter;
    e->access_count = 1; e->pin_count = 1; e->data_ptr = (float *) buf;
    e->data_bytes = source_size; e->num_elements = source_size; e->borrowed = 1;
    e->lru_prev = -1; e->lru_next = -1;

    cache->slot_index[key] = (int32_t) idx;
    ptr_map_put(cache, buf, (int32_t) idx);
    cache->num_cached++;
    cache->used_bytes += source_size;
    lru_push_tail(cache, (int32_t) idx);
    return buf;
}

int expert_cache_release_key(expert_cache_t *cache, int block_idx, int expert_id, int component) {
    if (!cache || !cache->slot_index || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS ||
        expert_id < 0 || expert_id >= QWEN4_N_EXPERTS || component < 0 || component >= 3) {
        return -1;
    }
    int32_t idx = cache->slot_index[expert_cache_key(block_idx, expert_id, component)];
    if (idx < 0 || (size_t) idx >= cache->num_cached || cache->entries[idx].pin_count <= 0)
        return -1;
    cache->entries[idx].pin_count--;
    return 0;
}

int expert_cache_release(expert_cache_t *cache, const void *data_ptr) {
    if (!cache || !data_ptr) return -1;
    int32_t idx = ptr_map_get(cache, data_ptr);
    if (idx < 0 || (size_t) idx >= cache->num_cached ||
        (const void *) cache->entries[idx].data_ptr != data_ptr ||
        cache->entries[idx].pin_count <= 0) {
        return -1;
    }
    cache->entries[idx].pin_count--;
    return 0;
}

void expert_cache_print_stats(const expert_cache_t *cache) {
    if (!cache) return;
    uint64_t total = cache->cache_hits + cache->cache_misses;
    double rate = total > 0 ? 100.0 * (double) cache->cache_hits / (double) total : 0.0;
    fprintf(stderr, "expert_cache: %zu/%zu entries, %zu/%zu MiB, hits=%llu misses=%llu evictions=%llu (%.1f%%)\n",
            cache->num_cached, cache->max_entries,
            cache->used_bytes / (1024 * 1024), cache->max_bytes / (1024 * 1024),
            (unsigned long long) cache->cache_hits,
            (unsigned long long) cache->cache_misses,
            (unsigned long long) cache->evictions, rate);
}

void expert_cache_cleanup(expert_cache_t *cache) {
    if (!cache) return;
    if (cache->entries) {
        for (size_t i = 0; i < cache->num_cached; i++) {
            if (!cache->entries[i].borrowed) free(cache->entries[i].data_ptr);
        }
    }
    free(cache->entries);
    free(cache->slot_index);
    free(cache->ptr_keys);
    free(cache->ptr_vals);
    memset(cache, 0, sizeof(*cache));
}
