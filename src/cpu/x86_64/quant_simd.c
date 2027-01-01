#include "quant_simd.h"
#if defined(__x86_64__)
#include "quant.h"
#include <cpuid.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#define SIMD_CAN_OMP(N, K) (!omp_in_parallel() && ((N) >= 64u) && ((N) * (K) >= 262144u))
#endif

#define AVX2_ATTR __attribute__((target("avx2,f16c,fma")))
#define VNNI_ATTR __attribute__((target("avx2,f16c,fma,avxvnni")))

static inline uint16_t read16(const uint8_t *p) { uint16_t x; memcpy(&x, p, 2); return x; }
static inline uint32_t read32(const uint8_t *p) { uint32_t x; memcpy(&x, p, 4); return x; }
static inline float read_f32(const uint8_t *p) { float x; memcpy(&x, p, 4); return x; }
static inline int16_t read_i16(const uint8_t *p) { int16_t x; memcpy(&x, p, 2); return x; }

static AVX2_ATTR inline __m256i load32(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }

static AVX2_ATTR inline float f16_one(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

static AVX2_ATTR inline __m128 f16_four(uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3) {
    uint64_t pk = (uint64_t)h0 | ((uint64_t)h1 << 16) | ((uint64_t)h2 << 32) | ((uint64_t)h3 << 48);
    return _mm_cvtph_ps(_mm_cvtsi64_si128((long long)pk));
}

static AVX2_ATTR inline int sum4(__m128i x) {
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}

static AVX2_ATTR inline int sum8(__m256i x) {
    return sum4(_mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
}

/* Single-uop `vpunpck*` + `vpaddd` 4-way lane reduction (replaces 3x microcoded `vphaddd`
 * Port-5 bottlenecks on Golden Cove + Gracemont while producing identical 8-lane layout!). */
static AVX2_ATTR inline __m256i hsum8_4x_epi32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    __m256i s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(v0, v1), _mm256_unpackhi_epi32(v0, v1));
    __m256i s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(v2, v3), _mm256_unpackhi_epi32(v2, v3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(s01, s23), _mm256_unpackhi_epi64(s01, s23));
}

static AVX2_ATTR inline __m128i hsum4_epi32(__m256i v0, __m256i v1, __m256i v2, __m256i v3) {
    __m256i a03 = hsum8_4x_epi32(v0, v1, v2, v3);
    return _mm_add_epi32(_mm256_castsi256_si128(a03), _mm256_extracti128_si256(a03, 1));
}

static AVX2_ATTR inline __m256i dot_avx2(__m256i u, __m256i s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}

static VNNI_ATTR inline __m256i dot_vnni(__m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
}

static AVX2_ATTR inline __m256i signed_vec_avx2(__m256i a, __m256i b) {
    __m256i lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)),
                                   _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b)));
    __m256i hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1)),
                                   _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1)));
    return _mm256_add_epi32(lo, hi);
}

static AVX2_ATTR inline int signed_avx2(__m256i a, __m256i b) {
    return sum8(signed_vec_avx2(a, b));
}

static VNNI_ATTR inline int signed_vnni(__m256i a, __m256i b) {
    __m256i bias = _mm256_set1_epi8(-128);
    __m256i ax = _mm256_xor_si256(a, bias);
    __m256i corrected = _mm256_sub_epi32(dot_vnni(ax, b), dot_vnni(bias, b));
    return sum8(corrected);
}

/* Vectorized Q8_0 row quantizer matching scalar roundf (round-half-away-from-zero). */
static AVX2_ATTR void q8_quant_avx2(const float *src, uint8_t *qrow, size_t K) {
    const size_t nb = K / 32u;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    /* 0.5f - 2^-25 (0x3effffff): exact IEEE-754 roundf(x) via floor(|x| + c) for all |x| <= 128. */
    const __m256 half_pred = _mm256_castsi256_ps(_mm256_set1_epi32(0x3effffff));
    for (size_t b = 0; b < nb; b++) {
        const float *x = src + b * 32u;
        __m256 s0 = _mm256_loadu_ps(x +  0), s1 = _mm256_loadu_ps(x +  8);
        __m256 s2 = _mm256_loadu_ps(x + 16), s3 = _mm256_loadu_ps(x + 24);
        __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, s0), _mm256_andnot_ps(sign_mask, s1));
        __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, s2), _mm256_andnot_ps(sign_mask, s3));
        __m256 mv = _mm256_max_ps(m0, m1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = q4k_f32_to_f16(d);
        memcpy(qrow + b * 34u, &dh, 2);
        __m256 vid = _mm256_set1_ps(id);
#define ROUND_AWAY_8(SV) ({ \
            __m256 sv_ = _mm256_mul_ps((SV), vid); \
            __m256 av_ = _mm256_andnot_ps(sign_mask, sv_); \
            __m256 rv_ = _mm256_or_ps(_mm256_floor_ps(_mm256_add_ps(av_, half_pred)), _mm256_and_ps(sv_, sign_mask)); \
            _mm256_cvttps_epi32(rv_); \
        })
        __m256i i0 = ROUND_AWAY_8(s0), i1 = ROUND_AWAY_8(s1);
        __m256i i2 = ROUND_AWAY_8(s2), i3 = ROUND_AWAY_8(s3);
#undef ROUND_AWAY_8
        __m128i q0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i q1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i q2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i q3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_storeu_si128((__m128i *)(qrow + b * 34u +  2u), _mm_packs_epi16(q0, q1));
        _mm_storeu_si128((__m128i *)(qrow + b * 34u + 18u), _mm_packs_epi16(q2, q3));
    }
}

/* Vectorized Q8_K row quantizer matching scalar nearbyintf (round-to-nearest-even) & first-max sign. */
static AVX2_ATTR void q8k_quant_avx2(const float *x, uint8_t *out, size_t K) {
    const size_t nb = K / 256u;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m128i bias8    = _mm_set1_epi8(-128);
    const __m128i zero128  = _mm_setzero_si128();
    for (size_t b = 0; b < nb; b++) {
        const float *in = x + b * 256u;
        uint8_t *blk = out + b * 292u;
        __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
        __m256 m2 = _mm256_setzero_ps(), m3 = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 32) {
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(in + j +  0)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(in + j +  8)));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(in + j + 16)));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(in + j + 24)));
        }
        __m256 mv = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        if (amax == 0.0f) {
            memset(blk, 0, 292u);
            continue;
        }
        float vmax = 0.0f;
        __m256 vamax = _mm256_set1_ps(amax);
        for (int j = 0; j < 256; j += 8) {
            __m256 sv = _mm256_loadu_ps(in + j);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, sv), vamax, _CMP_EQ_OQ));
            if (mask) {
                vmax = in[j + __builtin_ctz((unsigned) mask)];
                break;
            }
        }
        float iscale = -127.0f / vmax;
        float d = 1.0f / iscale;
        memcpy(blk, &d, 4u);
        int8_t  *qs    = (int8_t *)(blk + 4u);
        int16_t *bsums = (int16_t *)(blk + 260u);
        __m256 vis = _mm256_set1_ps(iscale);
        for (int g = 0; g < 16; g++) {
            __m256 r0 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(in + g * 16 + 0), vis),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256 r1 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(in + g * 16 + 8), vis),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i i0 = _mm256_cvtps_epi32(r0);
            __m256i i1 = _mm256_cvtps_epi32(r1);
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i q16 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128((__m128i *)(qs + g * 16), q16);
            __m128i sad = _mm_sad_epu8(_mm_xor_si128(q16, bias8), zero128);
            int sum = _mm_cvtsi128_si32(sad) + _mm_extract_epi32(sad, 2) - 2048;
            bsums[g] = (int16_t) sum;
        }
    }
}

/* Precompute per-block FP32 scale and 128*sum(qs) bias once per activation row. */
static AVX2_ATTR void q8_prep_avx2(const uint8_t *aq, size_t row_bytes, size_t m_rows, size_t nb,
                                   float *ad_out, int32_t *asum128_out) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i ones8  = _mm_set1_epi8(1);
    for (size_t m = 0; m < m_rows; m++) {
        const uint8_t *arow = aq + m * row_bytes;
        float   *ad = ad_out      + m * nb;
        int32_t *as = asum128_out + m * nb;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *ab = arow + b * 34u;
            ad[b] = f16_one(read16(ab));
            __m128i lo = _mm_maddubs_epi16(ones8, _mm_loadu_si128((const __m128i *)(ab +  2u)));
            __m128i hi = _mm_maddubs_epi16(ones8, _mm_loadu_si128((const __m128i *)(ab + 18u)));
            __m256i s16 = _mm256_set_m128i(hi, lo);
            as[b] = sum8(_mm256_madd_epi16(s16, ones16)) * 128;
        }
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
/* Each scaled block rounds to FP32 before accumulation. GCC otherwise
 * contracts even explicit add(mul(...)) intrinsics on FMA-capable targets.
 * Apply the same rule to the separately defined 4x8 packed kernel below. */
#define Q8_SINGLE_KERNEL(SUFFIX, ATTR) \
static ATTR float q8_##SUFFIX(const uint8_t *a, const uint8_t *b, size_t nb) { \
    __m128 acc = _mm_setzero_ps(); \
    for (size_t i = 0; i < nb; i++, a += 34, b += 34) { \
        int q = signed_##SUFFIX(load32(a + 2), load32(b + 2)); \
        __m128 d2 = f16_four(read16(a), read16(b), 0, 0); \
        __m128 sc = _mm_mul_ss(d2, _mm_shuffle_ps(d2, d2, 1)); \
        acc = _mm_add_ss(acc, _mm_mul_ss(sc, _mm_cvtsi32_ss(_mm_setzero_ps(), q))); \
    } \
    return _mm_cvtss_f32(acc); \
}

Q8_SINGLE_KERNEL(avx2, AVX2_ATTR)
Q8_SINGLE_KERNEL(vnni, VNNI_ATTR)

static VNNI_ATTR void q8_mx2_vnni(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, size_t nb, size_t m_rows,
                                  float *c0, float *c1, float *c2, float *c3, size_t c_col1_off) {
    const __m256i bias = _mm256_set1_epi8(-128);
    if (b1 && m_rows == 4) {
        const uint8_t *a0 = aq, *a1 = aq + row_bytes, *a2 = aq + 2*row_bytes, *a3 = aq + 3*row_bytes;
        const float   *d0 = ad, *d1 = ad + nb,        *d2 = ad + 2*nb,        *d3 = ad + 3*nb;
        const int32_t *s0 = asum128, *s1 = asum128 + nb, *s2 = asum128 + 2*nb, *s3 = asum128 + 3*nb;
        __m128 acc01 = _mm_setzero_ps(), acc23 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            __m256i u0 = _mm256_xor_si256(load32(wb0 + 2), bias);
            __m256i u1 = _mm256_xor_si256(load32(wb1 + 2), bias);
            __m256i qa0 = load32(a0 + i * 34u + 2), qa1 = load32(a1 + i * 34u + 2);
            __m256i qa2 = load32(a2 + i * 34u + 2), qa3 = load32(a3 + i * 34u + 2);
            __m128i q01 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa0), dot_vnni(u1, qa0),
                                                    dot_vnni(u0, qa1), dot_vnni(u1, qa1)),
                                        _mm_set_epi32(s1[i], s1[i], s0[i], s0[i]));
            __m128i q23 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa2), dot_vnni(u1, qa2),
                                                    dot_vnni(u0, qa3), dot_vnni(u1, qa3)),
                                        _mm_set_epi32(s3[i], s3[i], s2[i], s2[i]));
            uint16_t h0 = read16(wb0), h1 = read16(wb1);
            __m128 bdv = f16_four(h0, h1, h0, h1);
            __m128 sc01 = _mm_mul_ps(_mm_set_ps(d1[i], d1[i], d0[i], d0[i]), bdv);
            __m128 sc23 = _mm_mul_ps(_mm_set_ps(d3[i], d3[i], d2[i], d2[i]), bdv);
            acc01 = _mm_add_ps(acc01, _mm_mul_ps(sc01, _mm_cvtepi32_ps(q01)));
            acc23 = _mm_add_ps(acc23, _mm_mul_ps(sc23, _mm_cvtepi32_ps(q23)));
        }
        float r01[4], r23[4];
        _mm_storeu_ps(r01, acc01);
        _mm_storeu_ps(r23, acc23);
        c0[0] = r01[0]; c0[c_col1_off] = r01[1];
        c1[0] = r01[2]; c1[c_col1_off] = r01[3];
        c2[0] = r23[0]; c2[c_col1_off] = r23[1];
        c3[0] = r23[2]; c3[c_col1_off] = r23[3];
        return;
    }
    if (b1 && (m_rows == 2 || m_rows == 3)) {
        const uint8_t *a0 = aq, *a1 = aq + row_bytes, *a2 = m_rows == 3 ? aq + 2*row_bytes : a0;
        const float   *d0 = ad, *d1 = ad + nb,        *d2 = m_rows == 3 ? ad + 2*nb : d0;
        const int32_t *s0 = asum128, *s1 = asum128 + nb, *s2 = m_rows == 3 ? asum128 + 2*nb : s0;
        __m128 acc01 = _mm_setzero_ps(), acc2 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            __m256i u0 = _mm256_xor_si256(load32(wb0 + 2), bias);
            __m256i u1 = _mm256_xor_si256(load32(wb1 + 2), bias);
            __m256i qa0 = load32(a0 + i * 34u + 2), qa1 = load32(a1 + i * 34u + 2);
            __m128i q01 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa0), dot_vnni(u1, qa0),
                                                    dot_vnni(u0, qa1), dot_vnni(u1, qa1)),
                                        _mm_set_epi32(s1[i], s1[i], s0[i], s0[i]));
            uint16_t h0 = read16(wb0), h1 = read16(wb1);
            __m128 bdv = f16_four(h0, h1, h0, h1);
            __m128 sc01 = _mm_mul_ps(_mm_set_ps(d1[i], d1[i], d0[i], d0[i]), bdv);
            acc01 = _mm_add_ps(acc01, _mm_mul_ps(sc01, _mm_cvtepi32_ps(q01)));
            if (m_rows == 3) {
                __m256i qa2 = load32(a2 + i * 34u + 2);
                __m256i z = _mm256_setzero_si256();
                __m128i q2 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa2), dot_vnni(u1, qa2), z, z),
                                           _mm_set_epi32(0, 0, s2[i], s2[i]));
                __m128 sc2 = _mm_mul_ps(_mm_set_ps(0.0f, 0.0f, d2[i], d2[i]), bdv);
                acc2 = _mm_add_ps(acc2, _mm_mul_ps(sc2, _mm_cvtepi32_ps(q2)));
            }
        }
        float r01[4]; _mm_storeu_ps(r01, acc01);
        c0[0] = r01[0]; c0[c_col1_off] = r01[1];
        c1[0] = r01[2]; c1[c_col1_off] = r01[3];
        if (m_rows == 3) {
            float r2[4]; _mm_storeu_ps(r2, acc2);
            c2[0] = r2[0]; c2[c_col1_off] = r2[1];
        }
        return;
    }
    if (b1 && m_rows == 1) {
        __m128 acc = _mm_setzero_ps();
        const __m256i z = _mm256_setzero_si256();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            __m256i u0 = _mm256_xor_si256(load32(wb0 + 2), bias);
            __m256i u1 = _mm256_xor_si256(load32(wb1 + 2), bias);
            __m256i qa = load32(aq + i * 34u + 2);
            __m128i qv = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa), dot_vnni(u1, qa), z, z),
                                       _mm_set_epi32(0, 0, asum128[i], asum128[i]));
            __m128 bdv = f16_four(read16(wb0), read16(wb1), 0, 0);
            __m128 sc = _mm_mul_ps(_mm_set_ps(0.0f, 0.0f, ad[i], ad[i]), bdv);
            acc = _mm_add_ps(acc, _mm_mul_ps(sc, _mm_cvtepi32_ps(qv)));
        }
        float r[4]; _mm_storeu_ps(r, acc);
        c0[0] = r[0]; c0[c_col1_off] = r[1];
        return;
    }
    float *cs[4] = {c0, c1, c2, c3};
    for (size_t m = 0; m < m_rows; m++) {
        cs[m][0] = q8_vnni(aq + m * row_bytes, b0, nb);
        if (b1) cs[m][c_col1_off] = q8_vnni(aq + m * row_bytes, b1, nb);
    }
}

static AVX2_ATTR void q8_mx2_avx2(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, size_t nb, size_t m_rows,
                                  float *c0, float *c1, float *c2, float *c3, size_t c_col1_off) {
    (void)asum128;
    if (b1 && m_rows == 4) {
        const uint8_t *a0 = aq, *a1 = aq + row_bytes, *a2 = aq + 2*row_bytes, *a3 = aq + 3*row_bytes;
        const float   *d0 = ad, *d1 = ad + nb,        *d2 = ad + 2*nb,        *d3 = ad + 3*nb;
        __m128 acc01 = _mm_setzero_ps(), acc23 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            __m256i v0 = load32(wb0 + 2), v1 = load32(wb1 + 2);
            __m256i qa0 = load32(a0 + i * 34u + 2), qa1 = load32(a1 + i * 34u + 2);
            __m256i qa2 = load32(a2 + i * 34u + 2), qa3 = load32(a3 + i * 34u + 2);
            __m128i q01 = hsum4_epi32(signed_vec_avx2(qa0, v0), signed_vec_avx2(qa0, v1),
                                      signed_vec_avx2(qa1, v0), signed_vec_avx2(qa1, v1));
            __m128i q23 = hsum4_epi32(signed_vec_avx2(qa2, v0), signed_vec_avx2(qa2, v1),
                                      signed_vec_avx2(qa3, v0), signed_vec_avx2(qa3, v1));
            uint16_t h0 = read16(wb0), h1 = read16(wb1);
            __m128 bdv = f16_four(h0, h1, h0, h1);
            __m128 sc01 = _mm_mul_ps(_mm_set_ps(d1[i], d1[i], d0[i], d0[i]), bdv);
            __m128 sc23 = _mm_mul_ps(_mm_set_ps(d3[i], d3[i], d2[i], d2[i]), bdv);
            acc01 = _mm_add_ps(acc01, _mm_mul_ps(sc01, _mm_cvtepi32_ps(q01)));
            acc23 = _mm_add_ps(acc23, _mm_mul_ps(sc23, _mm_cvtepi32_ps(q23)));
        }
        float r01[4], r23[4];
        _mm_storeu_ps(r01, acc01); _mm_storeu_ps(r23, acc23);
        c0[0] = r01[0]; c0[c_col1_off] = r01[1];
        c1[0] = r01[2]; c1[c_col1_off] = r01[3];
        c2[0] = r23[0]; c2[c_col1_off] = r23[1];
        c3[0] = r23[2]; c3[c_col1_off] = r23[3];
        return;
    }
    if (b1 && m_rows == 1) {
        __m128 acc = _mm_setzero_ps();
        const __m256i z = _mm256_setzero_si256();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            __m256i qa = load32(aq + i * 34u + 2);
            __m128i qv = hsum4_epi32(signed_vec_avx2(qa, load32(wb0 + 2)),
                                     signed_vec_avx2(qa, load32(wb1 + 2)), z, z);
            __m128 bdv = f16_four(read16(wb0), read16(wb1), 0, 0);
            __m128 sc = _mm_mul_ps(_mm_set_ps(0.0f, 0.0f, ad[i], ad[i]), bdv);
            acc = _mm_add_ps(acc, _mm_mul_ps(sc, _mm_cvtepi32_ps(qv)));
        }
        float r[4]; _mm_storeu_ps(r, acc);
        c0[0] = r[0]; c0[c_col1_off] = r[1];
        return;
    }
    float *cs[4] = {c0, c1, c2, c3};
    for (size_t m = 0; m < m_rows; m++) {
        cs[m][0] = q8_avx2(aq + m * row_bytes, b0, nb);
        if (b1) cs[m][c_col1_off] = q8_avx2(aq + m * row_bytes, b1, nb);
    }
}

/* 4-column (`b0..b3`) Q8_0 Mx4 kernels: 100% 4-lane hsum4_epi32 & f16_four utilization at M=1..4! */
static VNNI_ATTR void q8_mx4_vnni(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                  size_t nb, size_t m_rows, float *c0, float *c1, float *c2, float *c3) {
    const __m256i bias = _mm256_set1_epi8(-128);
    if (m_rows == 1) {
        __m128 acc0 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            const uint8_t *wb2 = b2 + i * 34u, *wb3 = b3 + i * 34u;
            __m256i qa0 = load32(aq + i * 34u + 2u);
            __m256i u0 = _mm256_xor_si256(load32(wb0 + 2u), bias);
            __m256i u1 = _mm256_xor_si256(load32(wb1 + 2u), bias);
            __m256i u2 = _mm256_xor_si256(load32(wb2 + 2u), bias);
            __m256i u3 = _mm256_xor_si256(load32(wb3 + 2u), bias);
            __m128i q0 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa0), dot_vnni(u1, qa0),
                                                   dot_vnni(u2, qa0), dot_vnni(u3, qa0)),
                                       _mm_set1_epi32(asum128[i]));
            __m128 bdv = f16_four(read16(wb0), read16(wb1), read16(wb2), read16(wb3));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(ad[i]), bdv), _mm_cvtepi32_ps(q0)));
        }
        _mm_storeu_ps(c0, acc0);
        return;
    }
    if (m_rows == 2) {
        const uint8_t *a0 = aq, *a1 = aq + row_bytes;
        const float   *d0 = ad, *d1 = ad + nb;
        const int32_t *s0 = asum128, *s1 = asum128 + nb;
        __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            const uint8_t *wb2 = b2 + i * 34u, *wb3 = b3 + i * 34u;
            __m256i u0 = _mm256_xor_si256(load32(wb0 + 2u), bias);
            __m256i u1 = _mm256_xor_si256(load32(wb1 + 2u), bias);
            __m256i u2 = _mm256_xor_si256(load32(wb2 + 2u), bias);
            __m256i u3 = _mm256_xor_si256(load32(wb3 + 2u), bias);
            __m256i qa0 = load32(a0 + i * 34u + 2u), qa1 = load32(a1 + i * 34u + 2u);
            __m128i q0 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa0), dot_vnni(u1, qa0),
                                                   dot_vnni(u2, qa0), dot_vnni(u3, qa0)),
                                       _mm_set1_epi32(s0[i]));
            __m128i q1 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa1), dot_vnni(u1, qa1),
                                                   dot_vnni(u2, qa1), dot_vnni(u3, qa1)),
                                       _mm_set1_epi32(s1[i]));
            __m128 bdv = f16_four(read16(wb0), read16(wb1), read16(wb2), read16(wb3));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d0[i]), bdv), _mm_cvtepi32_ps(q0)));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d1[i]), bdv), _mm_cvtepi32_ps(q1)));
        }
        _mm_storeu_ps(c0, acc0);
        _mm_storeu_ps(c1, acc1);
        return;
    }
    const uint8_t *a0 = aq, *a1 = aq + row_bytes, *a2 = aq + 2*row_bytes;
    const uint8_t *a3 = m_rows == 4 ? aq + 3*row_bytes : a0;
    const float   *d0 = ad, *d1 = ad + nb, *d2 = ad + 2*nb, *d3 = m_rows == 4 ? ad + 3*nb : d0;
    const int32_t *s0 = asum128, *s1 = asum128 + nb, *s2 = asum128 + 2*nb, *s3 = m_rows == 4 ? asum128 + 3*nb : s0;
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
        const uint8_t *wb2 = b2 + i * 34u, *wb3 = b3 + i * 34u;
        __m256i u0 = _mm256_xor_si256(load32(wb0 + 2u), bias);
        __m256i u1 = _mm256_xor_si256(load32(wb1 + 2u), bias);
        __m256i u2 = _mm256_xor_si256(load32(wb2 + 2u), bias);
        __m256i u3 = _mm256_xor_si256(load32(wb3 + 2u), bias);
        __m128 bdv = f16_four(read16(wb0), read16(wb1), read16(wb2), read16(wb3));
        __m256i qa0 = load32(a0 + i * 34u + 2u), qa1 = load32(a1 + i * 34u + 2u);
        __m256i qa2 = load32(a2 + i * 34u + 2u);
        __m128i q0 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa0), dot_vnni(u1, qa0), dot_vnni(u2, qa0), dot_vnni(u3, qa0)), _mm_set1_epi32(s0[i]));
        __m128i q1 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa1), dot_vnni(u1, qa1), dot_vnni(u2, qa1), dot_vnni(u3, qa1)), _mm_set1_epi32(s1[i]));
        __m128i q2 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa2), dot_vnni(u1, qa2), dot_vnni(u2, qa2), dot_vnni(u3, qa2)), _mm_set1_epi32(s2[i]));
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d0[i]), bdv), _mm_cvtepi32_ps(q0)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d1[i]), bdv), _mm_cvtepi32_ps(q1)));
        acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d2[i]), bdv), _mm_cvtepi32_ps(q2)));
        if (m_rows == 4) {
            __m256i qa3 = load32(a3 + i * 34u + 2u);
            __m128i q3 = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa3), dot_vnni(u1, qa3), dot_vnni(u2, qa3), dot_vnni(u3, qa3)), _mm_set1_epi32(s3[i]));
            acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(d3[i]), bdv), _mm_cvtepi32_ps(q3)));
        }
    }
    _mm_storeu_ps(c0, acc0);
    _mm_storeu_ps(c1, acc1);
    _mm_storeu_ps(c2, acc2);
    if (m_rows == 4) _mm_storeu_ps(c3, acc3);
}

static VNNI_ATTR void q8_mx8_vnni(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                  size_t nb, float *c_base, size_t ldc) {
    const __m256i bias = _mm256_set1_epi8(-128);
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    __m128 acc2 = _mm_setzero_ps(), acc3 = _mm_setzero_ps();
    __m128 acc4 = _mm_setzero_ps(), acc5 = _mm_setzero_ps();
    __m128 acc6 = _mm_setzero_ps(), acc7 = _mm_setzero_ps();

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
        const uint8_t *wb2 = b2 + i * 34u, *wb3 = b3 + i * 34u;
        __m256i u0 = _mm256_xor_si256(load32(wb0 + 2u), bias);
        __m256i u1 = _mm256_xor_si256(load32(wb1 + 2u), bias);
        __m256i u2 = _mm256_xor_si256(load32(wb2 + 2u), bias);
        __m256i u3 = _mm256_xor_si256(load32(wb3 + 2u), bias);
        __m128 bdv = f16_four(read16(wb0), read16(wb1), read16(wb2), read16(wb3));
        const size_t aoff = i * 34u + 2u;

#define Q8_MX8_STEP(R, ACC) do { \
            __m256i qa_ = load32(aq + (size_t)(R) * row_bytes + aoff); \
            __m128i qi_ = _mm_sub_epi32(hsum4_epi32(dot_vnni(u0, qa_), dot_vnni(u1, qa_), \
                                                    dot_vnni(u2, qa_), dot_vnni(u3, qa_)), \
                                        _mm_set1_epi32(asum128[(size_t)(R) * nb + i])); \
            (ACC) = _mm_add_ps((ACC), _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(ad[(size_t)(R) * nb + i]), bdv), \
                                                 _mm_cvtepi32_ps(qi_))); \
        } while (0)
        Q8_MX8_STEP(0, acc0); Q8_MX8_STEP(1, acc1); Q8_MX8_STEP(2, acc2); Q8_MX8_STEP(3, acc3);
        Q8_MX8_STEP(4, acc4); Q8_MX8_STEP(5, acc5); Q8_MX8_STEP(6, acc6); Q8_MX8_STEP(7, acc7);
#undef Q8_MX8_STEP
    }
    _mm_storeu_ps(c_base + 0u * ldc, acc0);
    _mm_storeu_ps(c_base + 1u * ldc, acc1);
    _mm_storeu_ps(c_base + 2u * ldc, acc2);
    _mm_storeu_ps(c_base + 3u * ldc, acc3);
    _mm_storeu_ps(c_base + 4u * ldc, acc4);
    _mm_storeu_ps(c_base + 5u * ldc, acc5);
    _mm_storeu_ps(c_base + 6u * ldc, acc6);
    _mm_storeu_ps(c_base + 7u * ldc, acc7);
}

static AVX2_ATTR void q8_mx4_avx2(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                  size_t nb, size_t m_rows, float *c0, float *c1, float *c2, float *c3) {
    (void)asum128;
    if (m_rows == 1) {
        __m128 acc0 = _mm_setzero_ps();
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb0 = b0 + i * 34u, *wb1 = b1 + i * 34u;
            const uint8_t *wb2 = b2 + i * 34u, *wb3 = b3 + i * 34u;
            __m256i qa0 = load32(aq + i * 34u + 2u);
            __m128i q0 = hsum4_epi32(signed_vec_avx2(qa0, load32(wb0 + 2u)),
                                     signed_vec_avx2(qa0, load32(wb1 + 2u)),
                                     signed_vec_avx2(qa0, load32(wb2 + 2u)),
                                     signed_vec_avx2(qa0, load32(wb3 + 2u)));
            __m128 bdv = f16_four(read16(wb0), read16(wb1), read16(wb2), read16(wb3));
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(ad[i]), bdv), _mm_cvtepi32_ps(q0)));
        }
        _mm_storeu_ps(c0, acc0);
        return;
    }
    float *cs[4] = {c0, c1, c2, c3};
    for (size_t m = 0; m < m_rows; m++) {
        q8_mx2_avx2(aq + m * row_bytes, row_bytes, ad + m * nb, NULL, b0, b1, nb, 1u, &cs[m][0], NULL, NULL, NULL, 1u);
        q8_mx2_avx2(aq + m * row_bytes, row_bytes, ad + m * nb, NULL, b2, b3, nb, 1u, &cs[m][2], NULL, NULL, NULL, 1u);
    }
}

static AVX2_ATTR void q8_mx8_avx2(const uint8_t *aq, size_t row_bytes, const float *ad, const int32_t *asum128,
                                  const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, const uint8_t *b3,
                                  size_t nb, float *c_base, size_t ldc) {
    q8_mx4_avx2(aq, row_bytes, ad, asum128, b0, b1, b2, b3, nb, 4u,
                c_base + 0u * ldc, c_base + 1u * ldc, c_base + 2u * ldc, c_base + 3u * ldc);
    q8_mx4_avx2(aq + 4u * row_bytes, row_bytes, ad + 4u * nb, asum128 ? (asum128 + 4u * nb) : NULL,
                b0, b1, b2, b3, nb, 4u,
                c_base + 4u * ldc, c_base + 5u * ldc, c_base + 6u * ldc, c_base + 7u * ldc);
}

/* Interleave `m_rows` (multiple of 8) of Q8_0 activations into 8-lane VNNI int32x4 groups
 * so `vpdpbusd` accumulates 8 output rows in parallel with ZERO horizontal reductions! */
static AVX2_ATTR void q8_pack8_avx2(const uint8_t *aq, size_t row_bytes, size_t m_rows,
                                    size_t nb, qwen4_q8_pack8_blk *dst) {
    const size_t n_m8 = m_rows / 8u;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones8  = _mm256_set1_epi8(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_m8 * nb >= 256u)
#endif
    for (size_t mb = 0; mb < n_m8; mb++) {
        const size_t m0 = mb * 8u;
        for (size_t b = 0; b < nb; b++) {
            qwen4_q8_pack8_blk *out = &dst[mb * nb + b];
            for (size_t r = 0; r < 8u; r++) {
                const uint8_t *src = aq + (m0 + r) * row_bytes + b * 34u;
                out->ad[r] = f16_one(read16(src));
                __m256i qv = load32(src + 2u);
                __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, qv), ones16);
                out->asum128[r] = 128 * sum8(s32);
                memcpy(&out->qs[0][r], src +  2u, 4);
                memcpy(&out->qs[1][r], src +  6u, 4);
                memcpy(&out->qs[2][r], src + 10u, 4);
                memcpy(&out->qs[3][r], src + 14u, 4);
                memcpy(&out->qs[4][r], src + 18u, 4);
                memcpy(&out->qs[5][r], src + 22u, 4);
                memcpy(&out->qs[6][r], src + 26u, 4);
                memcpy(&out->qs[7][r], src + 30u, 4);
            }
        }
    }
}

/* L1-weight-prepacked 8-row x 8-col VNNI Q8_0 micro-kernel (`nb <= 256`, 100% bit-exact!). */
static VNNI_ATTR void q8_pack8x8_vnni(const qwen4_q8_pack8_blk *ap, size_t n_m8,
                                      const uint8_t *b_cols, size_t nb, float *c_col0, size_t ldc) {
    const size_t row_bytes = nb * 34u;
    const __m256i bias = _mm256_set1_epi8(-128);
    int32_t wu_l1[256][8][8] __attribute__((aligned(32)));
    float   bd_l1[256][8]    __attribute__((aligned(32)));

    for (size_t c = 0; c < 8u; c++) {
        const uint8_t *wcol = b_cols + c * row_bytes;
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb = wcol + i * 34u;
            bd_l1[i][c] = f16_one(read16(wb));
            __m256i ux = _mm256_xor_si256(load32(wb + 2u), bias);
            _mm256_store_si256((__m256i *)wu_l1[i][c], ux);
        }
    }

    for (size_t mb = 0; mb < n_m8; mb++) {
        const qwen4_q8_pack8_blk *p = ap + mb * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

        for (size_t i = 0; i < nb; i++) {
            __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
            __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
            __m256i is4 = _mm256_setzero_si256(), is5 = _mm256_setzero_si256();
            __m256i is6 = _mm256_setzero_si256(), is7 = _mm256_setzero_si256();
            for (int g = 0; g < 8; g++) {
                __m256i qa = load32(p[i].qs[g]);
                is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(wu_l1[i][0][g]), qa);
                is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(wu_l1[i][1][g]), qa);
                is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(wu_l1[i][2][g]), qa);
                is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(wu_l1[i][3][g]), qa);
                is4 = _mm256_dpbusd_avx_epi32(is4, _mm256_set1_epi32(wu_l1[i][4][g]), qa);
                is5 = _mm256_dpbusd_avx_epi32(is5, _mm256_set1_epi32(wu_l1[i][5][g]), qa);
                is6 = _mm256_dpbusd_avx_epi32(is6, _mm256_set1_epi32(wu_l1[i][6][g]), qa);
                is7 = _mm256_dpbusd_avx_epi32(is7, _mm256_set1_epi32(wu_l1[i][7][g]), qa);
            }
            __m256  vad = _mm256_loadu_ps(p[i].ad);
            __m256i vas = load32(p[i].asum128);
#define Q8_P8_COL(C_IDX, IS, ACC) do { \
                __m256i d_ = _mm256_sub_epi32((IS), vas); \
                (ACC) = _mm256_add_ps((ACC), _mm256_mul_ps(_mm256_mul_ps(vad, _mm256_set1_ps(bd_l1[i][C_IDX])), \
                                                           _mm256_cvtepi32_ps(d_))); \
            } while (0)
            Q8_P8_COL(0, is0, acc0); Q8_P8_COL(1, is1, acc1); Q8_P8_COL(2, is2, acc2); Q8_P8_COL(3, is3, acc3);
            Q8_P8_COL(4, is4, acc4); Q8_P8_COL(5, is5, acc5); Q8_P8_COL(6, is6, acc6); Q8_P8_COL(7, is7, acc7);
#undef Q8_P8_COL
        }

        __m256 t0 = _mm256_unpacklo_ps(acc0, acc1), t1 = _mm256_unpackhi_ps(acc0, acc1);
        __m256 t2 = _mm256_unpacklo_ps(acc2, acc3), t3 = _mm256_unpackhi_ps(acc2, acc3);
        __m256 t4 = _mm256_unpacklo_ps(acc4, acc5), t5 = _mm256_unpackhi_ps(acc4, acc5);
        __m256 t6 = _mm256_unpacklo_ps(acc6, acc7), t7 = _mm256_unpackhi_ps(acc6, acc7);
        __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        const size_t m0 = mb * 8u;
        _mm256_storeu_ps(c_col0 + (m0 + 0u) * ldc, _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_storeu_ps(c_col0 + (m0 + 1u) * ldc, _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_storeu_ps(c_col0 + (m0 + 2u) * ldc, _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_storeu_ps(c_col0 + (m0 + 3u) * ldc, _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_storeu_ps(c_col0 + (m0 + 4u) * ldc, _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_storeu_ps(c_col0 + (m0 + 5u) * ldc, _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_storeu_ps(c_col0 + (m0 + 6u) * ldc, _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_storeu_ps(c_col0 + (m0 + 7u) * ldc, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
}

static VNNI_ATTR void q8_pack8x4_vnni(const qwen4_q8_pack8_blk *ap, size_t n_m8,
                                      const uint8_t *b_cols, size_t nb, float *c_col0, size_t ldc) {
    const size_t row_bytes = nb * 34u;
    const __m256i bias = _mm256_set1_epi8(-128);
    int32_t wu_l1[256][4][8] __attribute__((aligned(32)));
    float   bd_l1[256][4]    __attribute__((aligned(32)));

    for (size_t c = 0; c < 4u; c++) {
        const uint8_t *wcol = b_cols + c * row_bytes;
        for (size_t i = 0; i < nb; i++) {
            const uint8_t *wb = wcol + i * 34u;
            bd_l1[i][c] = f16_one(read16(wb));
            __m256i ux = _mm256_xor_si256(load32(wb + 2u), bias);
            _mm256_store_si256((__m256i *)wu_l1[i][c], ux);
        }
    }

    for (size_t mb = 0; mb < n_m8; mb++) {
        const qwen4_q8_pack8_blk *p = ap + mb * nb;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

        for (size_t i = 0; i < nb; i++) {
            __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
            __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
            for (int g = 0; g < 8; g++) {
                __m256i qa = load32(p[i].qs[g]);
                is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(wu_l1[i][0][g]), qa);
                is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(wu_l1[i][1][g]), qa);
                is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(wu_l1[i][2][g]), qa);
                is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(wu_l1[i][3][g]), qa);
            }
            __m256  vad = _mm256_loadu_ps(p[i].ad);
            __m256i vas = load32(p[i].asum128);
#define Q8_P4_COL(C_IDX, IS, ACC) do { \
                __m256i d_ = _mm256_sub_epi32((IS), vas); \
                (ACC) = _mm256_add_ps((ACC), _mm256_mul_ps(_mm256_mul_ps(vad, _mm256_set1_ps(bd_l1[i][C_IDX])), \
                                                           _mm256_cvtepi32_ps(d_))); \
            } while (0)
            Q8_P4_COL(0, is0, acc0); Q8_P4_COL(1, is1, acc1); Q8_P4_COL(2, is2, acc2); Q8_P4_COL(3, is3, acc3);
#undef Q8_P4_COL
        }

        __m256 t0 = _mm256_unpacklo_ps(acc0, acc1), t1 = _mm256_unpackhi_ps(acc0, acc1);
        __m256 t2 = _mm256_unpacklo_ps(acc2, acc3), t3 = _mm256_unpackhi_ps(acc2, acc3);
        __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const size_t m0 = mb * 8u;
        _mm_storeu_ps(c_col0 + (m0 + 0u) * ldc, _mm256_castps256_ps128(s0));
        _mm_storeu_ps(c_col0 + (m0 + 1u) * ldc, _mm256_castps256_ps128(s1));
        _mm_storeu_ps(c_col0 + (m0 + 2u) * ldc, _mm256_castps256_ps128(s2));
        _mm_storeu_ps(c_col0 + (m0 + 3u) * ldc, _mm256_castps256_ps128(s3));
        _mm_storeu_ps(c_col0 + (m0 + 4u) * ldc, _mm256_extractf128_ps(s0, 1));
        _mm_storeu_ps(c_col0 + (m0 + 5u) * ldc, _mm256_extractf128_ps(s1, 1));
        _mm_storeu_ps(c_col0 + (m0 + 6u) * ldc, _mm256_extractf128_ps(s2, 1));
        _mm_storeu_ps(c_col0 + (m0 + 7u) * ldc, _mm256_extractf128_ps(s3, 1));
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

static AVX2_ATTR inline __m256i q2k_scales_8(const uint8_t *ws) {
    uint64_t raw8 = (uint64_t)read32(ws) | ((uint64_t)read32(ws + 4) << 32);
    __m128i vb = _mm_and_si128(_mm_cvtsi64_si128((long long)raw8), _mm_set1_epi8(15));
    __m128i vp = _mm_shuffle_epi8(vb, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1));
    return _mm256_cvtepu8_epi32(vp);
}

static AVX2_ATTR inline int q2k_hsum8_weighted(__m256i p0, __m256i p1, __m256i p2, __m256i p3, __m256i vsc) {
    return sum8(_mm256_mullo_epi32(hsum8_4x_epi32(p0, p1, p2, p3), vsc));
}

static AVX2_ATTR inline void q4k_unpack_sm8(const uint8_t *sc, uint32_t *s_lo_out, uint32_t *s_hi_out, __m256i *vm8_out) {
    uint32_t u0 = read32(sc + 0), u1 = read32(sc + 4), u2 = read32(sc + 8);
    *s_lo_out = u0 & 0x3f3f3f3fu;
    *s_hi_out = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    uint64_t m64 = (uint64_t)(u1 & 0x3f3f3f3fu) |
                   ((uint64_t)(((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u)) << 32);
    *vm8_out = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)m64));
}

static AVX2_ATTR inline __m256d q4k_dscale4_pd(float d, uint32_t s4) {
    __m128 fs = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)s4)));
    return _mm256_cvtps_pd(_mm_mul_ps(_mm_set1_ps(d), fs));
}

/* Compact 2-bit coarse draft head (`q2h`, 20 B per 64 weights): processes 2 vocab rows at once. */
#define Q2H_PAIR_KERNEL(SUFFIX, ATTR) \
static ATTR void q2h_pair_##SUFFIX(const uint8_t *aq, const float *a2, const float *abias, \
                                   const uint8_t *r0, const uint8_t *r1, size_t npairs, \
                                   float *out0, float *out1) { \
    const __m256i mask3 = _mm256_set1_epi8(3); \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (size_t p = 0; p < npairs; p++) { \
        const uint8_t *dp0 = r0 + p * 20u; \
        const uint8_t *dp1 = r1 + p * 20u; \
        __m256i va0 = load32(aq + (2u * p + 0u) * 34u + 2u); \
        __m256i va1 = load32(aq + (2u * p + 1u) * 34u + 2u); \
        __m128i c0 = _mm_loadu_si128((const __m128i *)(dp0 + 4u)); \
        __m128i c1 = _mm_loadu_si128((const __m128i *)(dp1 + 4u)); \
        __m256i u00 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c0, 2), c0), mask3); \
        __m256i u01 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c0, 6), _mm_srli_epi16(c0, 4)), mask3); \
        __m256i u10 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c1, 2), c1), mask3); \
        __m256i u11 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c1, 6), _mm_srli_epi16(c1, 4)), mask3); \
        __m128i sv = hsum4_epi32(dot_##SUFFIX(u00, va0), dot_##SUFFIX(u01, va1), \
                                 dot_##SUFFIX(u10, va0), dot_##SUFFIX(u11, va1)); \
        __m128 sf = _mm_cvtepi32_ps(sv); \
        __m128 dv = _mm_cvtph_ps(_mm_cvtsi64_si128((long long)((uint64_t)read32(dp0) | ((uint64_t)read32(dp1) << 32)))); \
        float svals[4], dvals[4]; \
        _mm_storeu_ps(svals, sf); \
        _mm_storeu_ps(dvals, dv); \
        float a2_0 = a2[2u * p + 0u], a2_1 = a2[2u * p + 1u]; \
        float ab_0 = abias[2u * p + 0u], ab_1 = abias[2u * p + 1u]; \
        acc0 += (a2_0 * svals[0] + ab_0) * dvals[0]; \
        acc0 += (a2_1 * svals[1] + ab_1) * dvals[1]; \
        acc1 += (a2_0 * svals[2] + ab_0) * dvals[2]; \
        acc1 += (a2_1 * svals[3] + ab_1) * dvals[3]; \
    } \
    *out0 = acc0; \
    *out1 = acc1; \
} \
static ATTR void q2h_quad_##SUFFIX(const uint8_t *aq, const float *a2, const float *abias, \
                                   const uint8_t *r0, const uint8_t *r1, \
                                   const uint8_t *r2, const uint8_t *r3, \
                                   size_t npairs, float out4[4]) { \
    const __m256i mask3 = _mm256_set1_epi8(3); \
    __m256 vacc = _mm256_setzero_ps(); \
    for (size_t p = 0; p < npairs; p++) { \
        const uint8_t *dp0 = r0 + p * 20u; \
        const uint8_t *dp1 = r1 + p * 20u; \
        const uint8_t *dp2 = r2 + p * 20u; \
        const uint8_t *dp3 = r3 + p * 20u; \
        __m256i va0 = load32(aq + (2u * p + 0u) * 34u + 2u); \
        __m256i va1 = load32(aq + (2u * p + 1u) * 34u + 2u); \
        __m128i c0 = _mm_loadu_si128((const __m128i *)(dp0 + 4u)); \
        __m128i c1 = _mm_loadu_si128((const __m128i *)(dp1 + 4u)); \
        __m128i c2 = _mm_loadu_si128((const __m128i *)(dp2 + 4u)); \
        __m128i c3 = _mm_loadu_si128((const __m128i *)(dp3 + 4u)); \
        __m256i u00 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c0, 2), c0), mask3); \
        __m256i u01 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c0, 6), _mm_srli_epi16(c0, 4)), mask3); \
        __m256i u10 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c1, 2), c1), mask3); \
        __m256i u11 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c1, 6), _mm_srli_epi16(c1, 4)), mask3); \
        __m256i u20 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c2, 2), c2), mask3); \
        __m256i u21 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c2, 6), _mm_srli_epi16(c2, 4)), mask3); \
        __m256i u30 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c3, 2), c3), mask3); \
        __m256i u31 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c3, 6), _mm_srli_epi16(c3, 4)), mask3); \
        __m128i sv01 = hsum4_epi32(dot_##SUFFIX(u00, va0), dot_##SUFFIX(u01, va1), \
                                   dot_##SUFFIX(u10, va0), dot_##SUFFIX(u11, va1)); \
        __m128i sv23 = hsum4_epi32(dot_##SUFFIX(u20, va0), dot_##SUFFIX(u21, va1), \
                                   dot_##SUFFIX(u30, va0), dot_##SUFFIX(u31, va1)); \
        __m256 vsf = _mm256_cvtepi32_ps(_mm256_set_m128i(sv23, sv01)); \
        __m128i dh8 = _mm_setr_epi32((int)read32(dp0), (int)read32(dp1), (int)read32(dp2), (int)read32(dp3)); \
        __m256 vdv = _mm256_cvtph_ps(dh8); \
        double a2_pair, ab_pair; \
        memcpy(&a2_pair, a2 + 2u * p, sizeof(double)); \
        memcpy(&ab_pair, abias + 2u * p, sizeof(double)); \
        __m256 va2 = _mm256_castpd_ps(_mm256_set1_pd(a2_pair)); \
        __m256 vab = _mm256_castpd_ps(_mm256_set1_pd(ab_pair)); \
        vacc = _mm256_fmadd_ps(_mm256_fmadd_ps(va2, vsf, vab), vdv, vacc); \
    } \
    __m256 h = _mm256_hadd_ps(vacc, vacc); \
    __m128 lo = _mm256_castps256_ps128(h); \
    __m128 hi = _mm256_extractf128_ps(h, 1); \
    _mm_storeu_ps(out4, _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(lo), _mm_castps_pd(hi)))); \
}

Q2H_PAIR_KERNEL(avx2, AVX2_ATTR)
Q2H_PAIR_KERNEL(vnni, VNNI_ATTR)

/* Q2_K and Q4_K single, 1x2 row-pair, and Mx1 multi-token kernels. */
#define K_KERNELS(SUFFIX, ATTR) \
static ATTR float q2k_##SUFFIX(const uint8_t *w, const uint8_t *q, size_t nb) { \
    double sum = 0; \
    const __m256i mask = _mm256_set1_epi8(3); \
    const __m128i m15  = _mm_set1_epi8(15); \
    for (size_t ib = 0; ib < nb; ib++, w += 84, q += 292) { \
        __m128i wsc = _mm_loadu_si128((const __m128i *)w); \
        __m256i wm = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(wsc, 4), m15)); \
        int im = sum8(_mm256_madd_epi16(wm, load32(q + 260))); \
        int ip = 0; \
        for (int h = 0; h < 2; h++) { \
            __m256i u = load32(w + 16 + h * 32); \
            __m256i p0 = dot_##SUFFIX(_mm256_and_si256(u, mask),                    load32(q + 4 + 128 * h +  0)); \
            __m256i p1 = dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u, 2), mask), load32(q + 4 + 128 * h + 32)); \
            __m256i p2 = dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u, 4), mask), load32(q + 4 + 128 * h + 64)); \
            __m256i p3 = dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u, 6), mask), load32(q + 4 + 128 * h + 96)); \
            ip += q2k_hsum8_weighted(p0, p1, p2, p3, q2k_scales_8(w + h * 8)); \
        } \
        double d = read_f32(q); \
        __m128 wd = f16_four(read16(w + 80), read16(w + 82), 0, 0); \
        float wd2[4]; _mm_storeu_ps(wd2, wd); \
        sum += d * (double)wd2[0] * ip - d * (double)wd2[1] * im; \
    } \
    return (float)sum; \
} \
static ATTR void q2k_pair_##SUFFIX(const uint8_t *w0, const uint8_t *w1, const uint8_t *q, \
                                   size_t nb, float *out0, float *out1) { \
    double sum0 = 0, sum1 = 0; \
    const __m256i mask = _mm256_set1_epi8(3); \
    const __m128i m15  = _mm_set1_epi8(15); \
    for (size_t ib = 0; ib < nb; ib++, w0 += 84, w1 += 84, q += 292) { \
        __m256i qbs = load32(q + 260); \
        __m256i wm0 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w0), 4), m15)); \
        __m256i wm1 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w1), 4), m15)); \
        int im0 = sum8(_mm256_madd_epi16(wm0, qbs)); \
        int im1 = sum8(_mm256_madd_epi16(wm1, qbs)); \
        int ip0 = 0, ip1 = 0; \
        for (int h = 0; h < 2; h++) { \
            __m256i u0 = load32(w0 + 16 + h * 32), u1 = load32(w1 + 16 + h * 32); \
            __m256i qv0 = load32(q + 4 + 128 * h +  0), qv1 = load32(q + 4 + 128 * h + 32); \
            __m256i qv2 = load32(q + 4 + 128 * h + 64), qv3 = load32(q + 4 + 128 * h + 96); \
            ip0 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u0, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 6), mask), qv3), \
                q2k_scales_8(w0 + h * 8)); \
            ip1 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u1, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 6), mask), qv3), \
                q2k_scales_8(w1 + h * 8)); \
        } \
        double d = read_f32(q); \
        __m128 wd = f16_four(read16(w0 + 80), read16(w0 + 82), read16(w1 + 80), read16(w1 + 82)); \
        float wd4[4]; _mm_storeu_ps(wd4, wd); \
        sum0 += d * (double)wd4[0] * ip0 - d * (double)wd4[1] * im0; \
        sum1 += d * (double)wd4[2] * ip1 - d * (double)wd4[3] * im1; \
    } \
    *out0 = (float)sum0; \
    *out1 = (float)sum1; \
} \
static ATTR void q2k_quad_##SUFFIX(const uint8_t *w0, const uint8_t *w1, \
                                   const uint8_t *w2, const uint8_t *w3, \
                                   const uint8_t *q, size_t nb, float *out4) { \
    double sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0; \
    const __m256i mask = _mm256_set1_epi8(3); \
    const __m128i m15  = _mm_set1_epi8(15); \
    for (size_t ib = 0; ib < nb; ib++, w0 += 84, w1 += 84, w2 += 84, w3 += 84, q += 292) { \
        __m256i qbs = load32(q + 260); \
        __m256i wm0 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w0), 4), m15)); \
        __m256i wm1 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w1), 4), m15)); \
        __m256i wm2 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w2), 4), m15)); \
        __m256i wm3 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)w3), 4), m15)); \
        __m128i im4 = hsum4_epi32(_mm256_madd_epi16(wm0, qbs), _mm256_madd_epi16(wm1, qbs), \
                                  _mm256_madd_epi16(wm2, qbs), _mm256_madd_epi16(wm3, qbs)); \
        int ip0 = 0, ip1 = 0, ip2 = 0, ip3 = 0; \
        for (int h = 0; h < 2; h++) { \
            __m256i qv0 = load32(q + 4 + 128 * h +  0), qv1 = load32(q + 4 + 128 * h + 32); \
            __m256i qv2 = load32(q + 4 + 128 * h + 64), qv3 = load32(q + 4 + 128 * h + 96); \
            __m256i u0 = load32(w0 + 16 + h * 32), u1 = load32(w1 + 16 + h * 32); \
            __m256i u2 = load32(w2 + 16 + h * 32), u3 = load32(w3 + 16 + h * 32); \
            ip0 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u0, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u0, 6), mask), qv3), \
                q2k_scales_8(w0 + h * 8)); \
            ip1 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u1, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u1, 6), mask), qv3), \
                q2k_scales_8(w1 + h * 8)); \
            ip2 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u2, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u2, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u2, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u2, 6), mask), qv3), \
                q2k_scales_8(w2 + h * 8)); \
            ip3 += q2k_hsum8_weighted( \
                dot_##SUFFIX(_mm256_and_si256(u3, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u3, 2), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u3, 4), mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(u3, 6), mask), qv3), \
                q2k_scales_8(w3 + h * 8)); \
        } \
        double d = read_f32(q); \
        float wd8f[8]; \
        int im4v[4]; \
        _mm256_storeu_ps(wd8f, _mm256_cvtph_ps(_mm_setr_epi32( \
            (int)read32(w0 + 80), (int)read32(w1 + 80), (int)read32(w2 + 80), (int)read32(w3 + 80)))); \
        _mm_storeu_si128((__m128i *)im4v, im4); \
        sum0 += d * (double)wd8f[0] * ip0 - d * (double)wd8f[1] * im4v[0]; \
        sum1 += d * (double)wd8f[2] * ip1 - d * (double)wd8f[3] * im4v[1]; \
        sum2 += d * (double)wd8f[4] * ip2 - d * (double)wd8f[5] * im4v[2]; \
        sum3 += d * (double)wd8f[6] * ip3 - d * (double)wd8f[7] * im4v[3]; \
    } \
    out4[0] = (float)sum0; out4[1] = (float)sum1; \
    out4[2] = (float)sum2; out4[3] = (float)sum3; \
} \
static ATTR void q2k_mx1_##SUFFIX(const uint8_t *w, const uint8_t *const *qp, size_t m_rows, \
                                  size_t nb, float *out_m) { \
    if (m_rows == 1) { out_m[0] = q2k_##SUFFIX(w, qp[0], nb); return; } \
    double sum[4] = {0}; \
    const __m256i mask = _mm256_set1_epi8(3); \
    const __m128i m15  = _mm_set1_epi8(15); \
    for (size_t ib = 0; ib < nb; ib++, w += 84) { \
        __m128i wsc = _mm_loadu_si128((const __m128i *)w); \
        __m256i wm = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(wsc, 4), m15)); \
        __m128 wd = f16_four(read16(w + 80), read16(w + 82), 0, 0); \
        float wd2[4]; _mm_storeu_ps(wd2, wd); \
        int ip[4] = {0}, im[4] = {0}; \
        for (size_t m = 0; m < m_rows; m++) { \
            im[m] = sum8(_mm256_madd_epi16(wm, load32(qp[m] + ib * 292u + 260u))); \
        } \
        for (int h = 0; h < 2; h++) { \
            __m256i u = load32(w + 16 + h * 32); \
            __m256i wu0 = _mm256_and_si256(u, mask); \
            __m256i wu1 = _mm256_and_si256(_mm256_srli_epi16(u, 2), mask); \
            __m256i wu2 = _mm256_and_si256(_mm256_srli_epi16(u, 4), mask); \
            __m256i wu3 = _mm256_and_si256(_mm256_srli_epi16(u, 6), mask); \
            __m256i vsc = q2k_scales_8(w + h * 8); \
            const size_t qbase = ib * 292u + 4u + 128u * (size_t)h; \
            for (size_t m = 0; m < m_rows; m++) { \
                const uint8_t *qm = qp[m] + qbase; \
                ip[m] += q2k_hsum8_weighted( \
                    dot_##SUFFIX(wu0, load32(qm +  0)), \
                    dot_##SUFFIX(wu1, load32(qm + 32)), \
                    dot_##SUFFIX(wu2, load32(qm + 64)), \
                    dot_##SUFFIX(wu3, load32(qm + 96)), vsc); \
            } \
        } \
        for (size_t m = 0; m < m_rows; m++) { \
            double d = read_f32(qp[m] + ib * 292u); \
            sum[m] += d * (double)wd2[0] * ip[m] - d * (double)wd2[1] * im[m]; \
        } \
    } \
    for (size_t m = 0; m < m_rows; m++) out_m[m] = (float)sum[m]; \
} \
static ATTR float q4k_##SUFFIX(const uint8_t *w, const uint8_t *q, size_t nb) { \
    __m256d s_lo = _mm256_setzero_pd(), s_hi = _mm256_setzero_pd(); \
    double sub = 0.0; \
    const __m256i mask = _mm256_set1_epi8(15); \
    const __m256i ones16 = _mm256_set1_epi16(1); \
    for (size_t ib = 0; ib < nb; ib++, w += 144, q += 292) { \
        double yd = (double)read_f32(q); \
        __m256d vyd = _mm256_set1_pd(yd); \
        __m128 wd = f16_four(read16(w), read16(w + 2), 0, 0); \
        float wd2[4]; _mm_storeu_ps(wd2, wd); \
        uint32_t s4_lo, s4_hi; __m256i vm8; \
        q4k_unpack_sm8(w + 4, &s4_lo, &s4_hi, &vm8); \
        __m256i vqs8 = _mm256_madd_epi16(load32(q + 260), ones16); \
        sub -= (double)wd2[1] * yd * (double)sum8(_mm256_mullo_epi32(vm8, vqs8)); \
        for (int half = 0; half < 2; half++) { \
            __m256i pk0 = load32(w + 16 + 64 * half +  0); \
            __m256i pk1 = load32(w + 16 + 64 * half + 32); \
            __m128i dv = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(pk0, mask), load32(q + 4 + 128 * half +  0)), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask), load32(q + 4 + 128 * half + 32)), \
                dot_##SUFFIX(_mm256_and_si256(pk1, mask), load32(q + 4 + 128 * half + 64)), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask), load32(q + 4 + 128 * half + 96))); \
            __m256d term = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd2[0], half == 0 ? s4_lo : s4_hi)), \
                                         _mm256_cvtepi32_pd(dv)); \
            if (half == 0) s_lo = _mm256_add_pd(s_lo, term); \
            else           s_hi = _mm256_add_pd(s_hi, term); \
        } \
    } \
    double sums[8]; \
    _mm256_storeu_pd(&sums[0], s_lo); _mm256_storeu_pd(&sums[4], s_hi); \
    for (int j = 0; j < 8; j++) sub += sums[j]; \
    return (float)sub; \
} \
static ATTR void q4k_pair_##SUFFIX(const uint8_t *w0, const uint8_t *w1, const uint8_t *q, \
                                   size_t nb, float *out0, float *out1) { \
    __m256d s0_lo = _mm256_setzero_pd(), s0_hi = _mm256_setzero_pd(); \
    __m256d s1_lo = _mm256_setzero_pd(), s1_hi = _mm256_setzero_pd(); \
    double sub0 = 0.0, sub1 = 0.0; \
    const __m256i mask = _mm256_set1_epi8(15); \
    const __m256i ones16 = _mm256_set1_epi16(1); \
    for (size_t ib = 0; ib < nb; ib++, w0 += 144, w1 += 144, q += 292) { \
        double yd = (double)read_f32(q); \
        __m256d vyd = _mm256_set1_pd(yd); \
        __m128 wd = f16_four(read16(w0), read16(w0 + 2), read16(w1), read16(w1 + 2)); \
        float wd4[4]; _mm_storeu_ps(wd4, wd); \
        uint32_t s0_a, s0_b, s1_a, s1_b; __m256i vm0, vm1; \
        q4k_unpack_sm8(w0 + 4, &s0_a, &s0_b, &vm0); \
        q4k_unpack_sm8(w1 + 4, &s1_a, &s1_b, &vm1); \
        __m256i vqs8 = _mm256_madd_epi16(load32(q + 260), ones16); \
        sub0 -= (double)wd4[1] * yd * (double)sum8(_mm256_mullo_epi32(vm0, vqs8)); \
        sub1 -= (double)wd4[3] * yd * (double)sum8(_mm256_mullo_epi32(vm1, vqs8)); \
        for (int half = 0; half < 2; half++) { \
            __m256i qv0 = load32(q + 4 + 128 * half +  0), qv1 = load32(q + 4 + 128 * half + 32); \
            __m256i qv2 = load32(q + 4 + 128 * half + 64), qv3 = load32(q + 4 + 128 * half + 96); \
            __m256i a0 = load32(w0 + 16 + 64 * half + 0), a1 = load32(w0 + 16 + 64 * half + 32); \
            __m256i b0 = load32(w1 + 16 + 64 * half + 0), b1 = load32(w1 + 16 + 64 * half + 32); \
            __m128i d0v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(a0, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(a0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(a1, mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(a1, 4), mask), qv3)); \
            __m128i d1v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(b0, mask), qv0), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(b0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(b1, mask), qv2), \
                dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(b1, 4), mask), qv3)); \
            __m256d t0 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd4[0], half == 0 ? s0_a : s0_b)), _mm256_cvtepi32_pd(d0v)); \
            __m256d t1 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd4[2], half == 0 ? s1_a : s1_b)), _mm256_cvtepi32_pd(d1v)); \
            if (half == 0) { s0_lo = _mm256_add_pd(s0_lo, t0); s1_lo = _mm256_add_pd(s1_lo, t1); } \
            else           { s0_hi = _mm256_add_pd(s0_hi, t0); s1_hi = _mm256_add_pd(s1_hi, t1); } \
        } \
    } \
    double sm0[8], sm1[8]; \
    _mm256_storeu_pd(&sm0[0], s0_lo); _mm256_storeu_pd(&sm0[4], s0_hi); \
    _mm256_storeu_pd(&sm1[0], s1_lo); _mm256_storeu_pd(&sm1[4], s1_hi); \
    for (int j = 0; j < 8; j++) { sub0 += sm0[j]; sub1 += sm1[j]; } \
    *out0 = (float)sub0; \
    *out1 = (float)sub1; \
} \
static ATTR void q4k_quad_##SUFFIX(const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3, \
                                   const uint8_t *q, size_t nb, float *out4) { \
    __m256d s0_lo = _mm256_setzero_pd(), s0_hi = _mm256_setzero_pd(); \
    __m256d s1_lo = _mm256_setzero_pd(), s1_hi = _mm256_setzero_pd(); \
    __m256d s2_lo = _mm256_setzero_pd(), s2_hi = _mm256_setzero_pd(); \
    __m256d s3_lo = _mm256_setzero_pd(), s3_hi = _mm256_setzero_pd(); \
    double sub0 = 0.0, sub1 = 0.0, sub2 = 0.0, sub3 = 0.0; \
    const __m256i mask = _mm256_set1_epi8(15); \
    const __m256i ones16 = _mm256_set1_epi16(1); \
    for (size_t ib = 0; ib < nb; ib++, w0 += 144, w1 += 144, w2 += 144, w3 += 144, q += 292) { \
        double yd = (double)read_f32(q); \
        __m256d vyd = _mm256_set1_pd(yd); \
        __m128 wda = f16_four(read16(w0), read16(w0 + 2), read16(w1), read16(w1 + 2)); \
        __m128 wdb = f16_four(read16(w2), read16(w2 + 2), read16(w3), read16(w3 + 2)); \
        float wd01[4], wd23[4]; _mm_storeu_ps(wd01, wda); _mm_storeu_ps(wd23, wdb); \
        uint32_t s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b; \
        __m256i vm0, vm1, vm2, vm3; \
        q4k_unpack_sm8(w0 + 4, &s0a, &s0b, &vm0); q4k_unpack_sm8(w1 + 4, &s1a, &s1b, &vm1); \
        q4k_unpack_sm8(w2 + 4, &s2a, &s2b, &vm2); q4k_unpack_sm8(w3 + 4, &s3a, &s3b, &vm3); \
        __m256i vqs8 = _mm256_madd_epi16(load32(q + 260), ones16); \
        sub0 -= (double)wd01[1] * yd * (double)sum8(_mm256_mullo_epi32(vm0, vqs8)); \
        sub1 -= (double)wd01[3] * yd * (double)sum8(_mm256_mullo_epi32(vm1, vqs8)); \
        sub2 -= (double)wd23[1] * yd * (double)sum8(_mm256_mullo_epi32(vm2, vqs8)); \
        sub3 -= (double)wd23[3] * yd * (double)sum8(_mm256_mullo_epi32(vm3, vqs8)); \
        for (int half = 0; half < 2; half++) { \
            __m256i qv0 = load32(q + 4 + 128 * half +  0), qv1 = load32(q + 4 + 128 * half + 32); \
            __m256i qv2 = load32(q + 4 + 128 * half + 64), qv3 = load32(q + 4 + 128 * half + 96); \
            __m256i a0 = load32(w0 + 16 + 64 * half + 0), a1 = load32(w0 + 16 + 64 * half + 32); \
            __m256i b0 = load32(w1 + 16 + 64 * half + 0), b1 = load32(w1 + 16 + 64 * half + 32); \
            __m256i c0 = load32(w2 + 16 + 64 * half + 0), c1 = load32(w2 + 16 + 64 * half + 32); \
            __m256i d0 = load32(w3 + 16 + 64 * half + 0), d1 = load32(w3 + 16 + 64 * half + 32); \
            __m128i d0v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(a0, mask), qv0), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(a0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(a1, mask), qv2), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(a1, 4), mask), qv3)); \
            __m128i d1v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(b0, mask), qv0), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(b0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(b1, mask), qv2), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(b1, 4), mask), qv3)); \
            __m128i d2v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(c0, mask), qv0), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(c0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(c1, mask), qv2), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(c1, 4), mask), qv3)); \
            __m128i d3v = hsum4_epi32( \
                dot_##SUFFIX(_mm256_and_si256(d0, mask), qv0), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(d0, 4), mask), qv1), \
                dot_##SUFFIX(_mm256_and_si256(d1, mask), qv2), dot_##SUFFIX(_mm256_and_si256(_mm256_srli_epi16(d1, 4), mask), qv3)); \
            __m256d t0 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd01[0], half == 0 ? s0a : s0b)), _mm256_cvtepi32_pd(d0v)); \
            __m256d t1 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd01[2], half == 0 ? s1a : s1b)), _mm256_cvtepi32_pd(d1v)); \
            __m256d t2 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd23[0], half == 0 ? s2a : s2b)), _mm256_cvtepi32_pd(d2v)); \
            __m256d t3 = _mm256_mul_pd(_mm256_mul_pd(vyd, q4k_dscale4_pd(wd23[2], half == 0 ? s3a : s3b)), _mm256_cvtepi32_pd(d3v)); \
            if (half == 0) { \
                s0_lo = _mm256_add_pd(s0_lo, t0); s1_lo = _mm256_add_pd(s1_lo, t1); \
                s2_lo = _mm256_add_pd(s2_lo, t2); s3_lo = _mm256_add_pd(s3_lo, t3); \
            } else { \
                s0_hi = _mm256_add_pd(s0_hi, t0); s1_hi = _mm256_add_pd(s1_hi, t1); \
                s2_hi = _mm256_add_pd(s2_hi, t2); s3_hi = _mm256_add_pd(s3_hi, t3); \
            } \
        } \
    } \
    double sm0[8], sm1[8], sm2[8], sm3[8]; \
    _mm256_storeu_pd(&sm0[0], s0_lo); _mm256_storeu_pd(&sm0[4], s0_hi); \
    _mm256_storeu_pd(&sm1[0], s1_lo); _mm256_storeu_pd(&sm1[4], s1_hi); \
    _mm256_storeu_pd(&sm2[0], s2_lo); _mm256_storeu_pd(&sm2[4], s2_hi); \
    _mm256_storeu_pd(&sm3[0], s3_lo); _mm256_storeu_pd(&sm3[4], s3_hi); \
    for (int j = 0; j < 8; j++) { sub0 += sm0[j]; sub1 += sm1[j]; sub2 += sm2[j]; sub3 += sm3[j]; } \
    out4[0] = (float)sub0; out4[1] = (float)sub1; out4[2] = (float)sub2; out4[3] = (float)sub3; \
} \
static ATTR void q4k_mx1_##SUFFIX(const uint8_t *w, const uint8_t *const *qp, size_t m_rows, \
                                  size_t nb, float *out_m) { \
    if (m_rows == 1) { out_m[0] = q4k_##SUFFIX(w, qp[0], nb); return; } \
    __m256d s_lo[4], s_hi[4]; \
    double sub[4] = {0}; \
    for (size_t m = 0; m < m_rows; m++) { s_lo[m] = _mm256_setzero_pd(); s_hi[m] = _mm256_setzero_pd(); } \
    const __m256i mask = _mm256_set1_epi8(15); \
    const __m256i ones16 = _mm256_set1_epi16(1); \
    for (size_t ib = 0; ib < nb; ib++, w += 144) { \
        __m128 wd = f16_four(read16(w), read16(w + 2), 0, 0); \
        float wd2[4]; _mm_storeu_ps(wd2, wd); \
        uint32_t s4_lo, s4_hi; __m256i vm8; \
        q4k_unpack_sm8(w + 4, &s4_lo, &s4_hi, &vm8); \
        double yds[4]; \
        for (size_t m = 0; m < m_rows; m++) { \
            yds[m] = (double)read_f32(qp[m] + ib * 292u); \
            __m256i vqs8 = _mm256_madd_epi16(load32(qp[m] + ib * 292u + 260u), ones16); \
            sub[m] -= (double)wd2[1] * yds[m] * (double)sum8(_mm256_mullo_epi32(vm8, vqs8)); \
        } \
        for (int half = 0; half < 2; half++) { \
            __m256i pk0 = load32(w + 16 + 64 * half +  0); \
            __m256i pk1 = load32(w + 16 + 64 * half + 32); \
            __m256i u0 = _mm256_and_si256(pk0, mask); \
            __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask); \
            __m256i u2 = _mm256_and_si256(pk1, mask); \
            __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask); \
            __m256d vds = q4k_dscale4_pd(wd2[0], half == 0 ? s4_lo : s4_hi); \
            const size_t qbase = ib * 292u + 4u + 128u * (size_t)half; \
            for (size_t m = 0; m < m_rows; m++) { \
                const uint8_t *qm = qp[m]; \
                __m128i dv = hsum4_epi32( \
                    dot_##SUFFIX(u0, load32(qm + qbase +  0)), \
                    dot_##SUFFIX(u1, load32(qm + qbase + 32)), \
                    dot_##SUFFIX(u2, load32(qm + qbase + 64)), \
                    dot_##SUFFIX(u3, load32(qm + qbase + 96))); \
                __m256d term = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(yds[m]), vds), _mm256_cvtepi32_pd(dv)); \
                if (half == 0) s_lo[m] = _mm256_add_pd(s_lo[m], term); \
                else           s_hi[m] = _mm256_add_pd(s_hi[m], term); \
            } \
        } \
    } \
    for (size_t m = 0; m < m_rows; m++) { \
        double sm[8]; \
        _mm256_storeu_pd(&sm[0], s_lo[m]); _mm256_storeu_pd(&sm[4], s_hi[m]); \
        for (int j = 0; j < 8; j++) sub[m] += sm[j]; \
        out_m[m] = (float)sub[m]; \
    } \
}

K_KERNELS(avx2, AVX2_ATTR)
K_KERNELS(vnni, VNNI_ATTR)

/* L2-blocked 4x8 AVX2 BF16 matmul with bit-exact sequential k-accumulation. */
static AVX2_ATTR inline __m256 bf16x8_to_f32(const uint16_t *p) {
    __m128i h = _mm_loadu_si128((const __m128i *)p);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

static AVX2_ATTR inline __m256 bf16_bcast_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return _mm256_set1_ps(f);
}

static AVX2_ATTR int bf16_mm_avx2(const uint16_t *abf, const uint16_t *B_bf16, float *C,
                                  size_t M, size_t N, size_t K) {
    const size_t bm_step  = 64u;
    const size_t n_blocks = N / 8u;
    const size_t n_mstrip = (M + bm_step - 1u) / bm_step;
    const size_t n_tiles  = n_blocks * n_mstrip;
    if (n_tiles > 0) {
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && (N >= 8u) && (M * N * K >= 262144u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t t_beg = 0, t_end = n_tiles;
            qwen4_omp_range(n_tiles, tid, nth, &t_beg, &t_end);
            for (size_t tl = t_beg; tl < t_end; tl++) {
                const size_t nbk   = tl / n_mstrip;
                const size_t ms    = tl % n_mstrip;
                const size_t m0    = ms * bm_step;
                const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
                const size_t n     = 8u * nbk;
                const uint16_t *b0 = B_bf16 + (n + 0u) * K, *b1 = B_bf16 + (n + 1u) * K;
                const uint16_t *b2 = B_bf16 + (n + 2u) * K, *b3 = B_bf16 + (n + 3u) * K;
                const uint16_t *b4 = B_bf16 + (n + 4u) * K, *b5 = B_bf16 + (n + 5u) * K;
                const uint16_t *b6 = B_bf16 + (n + 6u) * K, *b7 = B_bf16 + (n + 7u) * K;
                size_t m = m0;
                for (; m + 3u < m_end; m += 4u) {
                    const uint16_t *a0 = abf + (m + 0u) * K, *a1 = abf + (m + 1u) * K;
                    const uint16_t *a2 = abf + (m + 2u) * K, *a3 = abf + (m + 3u) * K;
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 r0 = bf16x8_to_f32(b0 + k), r1 = bf16x8_to_f32(b1 + k);
                        __m256 r2 = bf16x8_to_f32(b2 + k), r3 = bf16x8_to_f32(b3 + k);
                        __m256 r4 = bf16x8_to_f32(b4 + k), r5 = bf16x8_to_f32(b5 + k);
                        __m256 r6 = bf16x8_to_f32(b6 + k), r7 = bf16x8_to_f32(b7 + k);
                        __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
                        __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
                        __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
                        __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
                        __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                        __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                        __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                        __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                        __m256 w[8] = {
                            _mm256_permute2f128_ps(s0, s4, 0x20), _mm256_permute2f128_ps(s1, s5, 0x20),
                            _mm256_permute2f128_ps(s2, s6, 0x20), _mm256_permute2f128_ps(s3, s7, 0x20),
                            _mm256_permute2f128_ps(s0, s4, 0x31), _mm256_permute2f128_ps(s1, s5, 0x31),
                            _mm256_permute2f128_ps(s2, s6, 0x31), _mm256_permute2f128_ps(s3, s7, 0x31),
                        };
                        for (int j = 0; j < 8; j++) {
                            c0 = _mm256_add_ps(c0, _mm256_mul_ps(bf16_bcast_f32(a0[k + (size_t)j]), w[j]));
                            c1 = _mm256_add_ps(c1, _mm256_mul_ps(bf16_bcast_f32(a1[k + (size_t)j]), w[j]));
                            c2 = _mm256_add_ps(c2, _mm256_mul_ps(bf16_bcast_f32(a2[k + (size_t)j]), w[j]));
                            c3 = _mm256_add_ps(c3, _mm256_mul_ps(bf16_bcast_f32(a3[k + (size_t)j]), w[j]));
                        }
                    }
                    for (; k < K; k++) {
                        __m256 wk = _mm256_set_ps(bf16_to_f32_fast(b7[k]), bf16_to_f32_fast(b6[k]),
                                                  bf16_to_f32_fast(b5[k]), bf16_to_f32_fast(b4[k]),
                                                  bf16_to_f32_fast(b3[k]), bf16_to_f32_fast(b2[k]),
                                                  bf16_to_f32_fast(b1[k]), bf16_to_f32_fast(b0[k]));
                        c0 = _mm256_add_ps(c0, _mm256_mul_ps(bf16_bcast_f32(a0[k]), wk));
                        c1 = _mm256_add_ps(c1, _mm256_mul_ps(bf16_bcast_f32(a1[k]), wk));
                        c2 = _mm256_add_ps(c2, _mm256_mul_ps(bf16_bcast_f32(a2[k]), wk));
                        c3 = _mm256_add_ps(c3, _mm256_mul_ps(bf16_bcast_f32(a3[k]), wk));
                    }
                    _mm256_storeu_ps(&C[(m + 0u) * N + n], c0);
                    _mm256_storeu_ps(&C[(m + 1u) * N + n], c1);
                    _mm256_storeu_ps(&C[(m + 2u) * N + n], c2);
                    _mm256_storeu_ps(&C[(m + 3u) * N + n], c3);
                }
                if (m < m_end) {
                    const size_t rem = m_end - m;
                    const uint16_t *a0 = abf + (m + 0u) * K;
                    const uint16_t *a1 = rem > 1u ? abf + (m + 1u) * K : a0;
                    const uint16_t *a2 = rem > 2u ? abf + (m + 2u) * K : a0;
                    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 r0 = bf16x8_to_f32(b0 + k), r1 = bf16x8_to_f32(b1 + k);
                        __m256 r2 = bf16x8_to_f32(b2 + k), r3 = bf16x8_to_f32(b3 + k);
                        __m256 r4 = bf16x8_to_f32(b4 + k), r5 = bf16x8_to_f32(b5 + k);
                        __m256 r6 = bf16x8_to_f32(b6 + k), r7 = bf16x8_to_f32(b7 + k);
                        __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
                        __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
                        __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
                        __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
                        __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
                        __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
                        __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
                        __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
                        __m256 w[8] = {
                            _mm256_permute2f128_ps(s0, s4, 0x20), _mm256_permute2f128_ps(s1, s5, 0x20),
                            _mm256_permute2f128_ps(s2, s6, 0x20), _mm256_permute2f128_ps(s3, s7, 0x20),
                            _mm256_permute2f128_ps(s0, s4, 0x31), _mm256_permute2f128_ps(s1, s5, 0x31),
                            _mm256_permute2f128_ps(s2, s6, 0x31), _mm256_permute2f128_ps(s3, s7, 0x31),
                        };
                        for (int j = 0; j < 8; j++) {
                            c0 = _mm256_add_ps(c0, _mm256_mul_ps(bf16_bcast_f32(a0[k + (size_t)j]), w[j]));
                            if (rem > 1u) c1 = _mm256_add_ps(c1, _mm256_mul_ps(bf16_bcast_f32(a1[k + (size_t)j]), w[j]));
                            if (rem > 2u) c2 = _mm256_add_ps(c2, _mm256_mul_ps(bf16_bcast_f32(a2[k + (size_t)j]), w[j]));
                        }
                    }
                    for (; k < K; k++) {
                        __m256 wk = _mm256_set_ps(bf16_to_f32_fast(b7[k]), bf16_to_f32_fast(b6[k]),
                                                  bf16_to_f32_fast(b5[k]), bf16_to_f32_fast(b4[k]),
                                                  bf16_to_f32_fast(b3[k]), bf16_to_f32_fast(b2[k]),
                                                  bf16_to_f32_fast(b1[k]), bf16_to_f32_fast(b0[k]));
                        c0 = _mm256_add_ps(c0, _mm256_mul_ps(bf16_bcast_f32(a0[k]), wk));
                        if (rem > 1u) c1 = _mm256_add_ps(c1, _mm256_mul_ps(bf16_bcast_f32(a1[k]), wk));
                        if (rem > 2u) c2 = _mm256_add_ps(c2, _mm256_mul_ps(bf16_bcast_f32(a2[k]), wk));
                    }
                    _mm256_storeu_ps(&C[(m + 0u) * N + n], c0);
                    if (rem > 1u) _mm256_storeu_ps(&C[(m + 1u) * N + n], c1);
                    if (rem > 2u) _mm256_storeu_ps(&C[(m + 2u) * N + n], c2);
                }
            }
        }
    }
    for (size_t n = n_blocks * 8u; n < N; n++) {
        const uint16_t *brow = B_bf16 + n * K;
        for (size_t m = 0; m < M; m++) {
            const uint16_t *arow = abf + m * K;
            __m128 sum = _mm_setzero_ps();
            for (size_t k = 0; k < K; k++) {
                __m128 xv = _mm_set_ss(bf16_to_f32_fast(arow[k]));
                __m128 yv = _mm_set_ss(bf16_to_f32_fast(brow[k]));
                sum = _mm_add_ss(sum, _mm_mul_ss(xv, yv));
            }
            C[m * N + n] = _mm_cvtss_f32(sum);
        }
    }
    return 0;
}

/* Fast AVX2+F16C+FMA FP16 weight matmul: C[M, N] = A[M, K] * B_f16[N, K]^T (L2-blocked 4x4). */
static AVX2_ATTR inline __m128 hsum4_ps(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m256 h01 = _mm256_hadd_ps(s0, s1), h23 = _mm256_hadd_ps(s2, s3);
    __m256 hall = _mm256_hadd_ps(h01, h23);
    return _mm_add_ps(_mm256_castps256_ps128(hall), _mm256_extractf128_ps(hall, 1));
}

static AVX2_ATTR int f16_mm_avx2(const float *A, const uint16_t *B_f16, float *C,
                                 size_t M, size_t N, size_t K) {
    const size_t n4 = N / 4u;
    const size_t m_blk = 64u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && (M * N * K >= 262144u))
#endif
    {
        size_t p_beg = 0, p_end = n4;
#ifdef _OPENMP
        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
        qwen4_omp_range(n4, tid, nth, &p_beg, &p_end);
#endif
        for (size_t m0 = 0; m0 < M; m0 += m_blk) {
            const size_t m_end = (m0 + m_blk <= M) ? (m0 + m_blk) : M;
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = p * 4u;
                const uint16_t *b0 = B_f16 + (n + 0u) * K;
                const uint16_t *b1 = B_f16 + (n + 1u) * K;
                const uint16_t *b2 = B_f16 + (n + 2u) * K;
                const uint16_t *b3 = B_f16 + (n + 3u) * K;
                size_t m = m0;
                for (; m + 4u <= m_end; m += 4u) {
                    const float *a0 = A + (m + 0u) * K, *a1 = A + (m + 1u) * K;
                    const float *a2 = A + (m + 2u) * K, *a3 = A + (m + 3u) * K;
                    __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps(), s02 = _mm256_setzero_ps(), s03 = _mm256_setzero_ps();
                    __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps(), s13 = _mm256_setzero_ps();
                    __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps(), s22 = _mm256_setzero_ps(), s23 = _mm256_setzero_ps();
                    __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps(), s32 = _mm256_setzero_ps(), s33 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 vb0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b0 + k)));
                        __m256 vb1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b1 + k)));
                        __m256 vb2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b2 + k)));
                        __m256 vb3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b3 + k)));
                        __m256 va0 = _mm256_loadu_ps(a0 + k), va1 = _mm256_loadu_ps(a1 + k);
                        __m256 va2 = _mm256_loadu_ps(a2 + k), va3 = _mm256_loadu_ps(a3 + k);
                        s00 = _mm256_fmadd_ps(va0, vb0, s00); s01 = _mm256_fmadd_ps(va0, vb1, s01);
                        s02 = _mm256_fmadd_ps(va0, vb2, s02); s03 = _mm256_fmadd_ps(va0, vb3, s03);
                        s10 = _mm256_fmadd_ps(va1, vb0, s10); s11 = _mm256_fmadd_ps(va1, vb1, s11);
                        s12 = _mm256_fmadd_ps(va1, vb2, s12); s13 = _mm256_fmadd_ps(va1, vb3, s13);
                        s20 = _mm256_fmadd_ps(va2, vb0, s20); s21 = _mm256_fmadd_ps(va2, vb1, s21);
                        s22 = _mm256_fmadd_ps(va2, vb2, s22); s23 = _mm256_fmadd_ps(va2, vb3, s23);
                        s30 = _mm256_fmadd_ps(va3, vb0, s30); s31 = _mm256_fmadd_ps(va3, vb1, s31);
                        s32 = _mm256_fmadd_ps(va3, vb2, s32); s33 = _mm256_fmadd_ps(va3, vb3, s33);
                    }
                    float t0[4], t1[4], t2[4], t3[4];
                    _mm_storeu_ps(t0, hsum4_ps(s00, s01, s02, s03));
                    _mm_storeu_ps(t1, hsum4_ps(s10, s11, s12, s13));
                    _mm_storeu_ps(t2, hsum4_ps(s20, s21, s22, s23));
                    _mm_storeu_ps(t3, hsum4_ps(s30, s31, s32, s33));
                    for (; k < K; k++) {
                        float wf[4]; _mm_storeu_ps(wf, f16_four(b0[k], b1[k], b2[k], b3[k]));
                        float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                        for (int c = 0; c < 4; c++) {
                            t0[c] += x0 * wf[c]; t1[c] += x1 * wf[c];
                            t2[c] += x2 * wf[c]; t3[c] += x3 * wf[c];
                        }
                    }
                    _mm_storeu_ps(&C[(m + 0u) * N + n], _mm_loadu_ps(t0));
                    _mm_storeu_ps(&C[(m + 1u) * N + n], _mm_loadu_ps(t1));
                    _mm_storeu_ps(&C[(m + 2u) * N + n], _mm_loadu_ps(t2));
                    _mm_storeu_ps(&C[(m + 3u) * N + n], _mm_loadu_ps(t3));
                }
                for (; m < m_end; m++) {
                    const float *a0 = A + m * K;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 va = _mm256_loadu_ps(a0 + k);
                        s0 = _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b0 + k))), s0);
                        s1 = _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b1 + k))), s1);
                        s2 = _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b2 + k))), s2);
                        s3 = _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(b3 + k))), s3);
                    }
                    float t0[4]; _mm_storeu_ps(t0, hsum4_ps(s0, s1, s2, s3));
                    for (; k < K; k++) {
                        float wf[4]; _mm_storeu_ps(wf, f16_four(b0[k], b1[k], b2[k], b3[k]));
                        float x0 = a0[k];
                        for (int c = 0; c < 4; c++) t0[c] += x0 * wf[c];
                    }
                    _mm_storeu_ps(&C[m * N + n], _mm_loadu_ps(t0));
                }
            }
        }
#ifdef _OPENMP
#pragma omp single nowait
#endif
        {
            for (size_t n = n4 * 4u; n < N; n++) {
                const uint16_t *brow = B_f16 + n * K;
                for (size_t m = 0; m < M; m++) {
                    const float *arow = A + m * K;
                    __m256 sv = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u)
                        sv = _mm256_fmadd_ps(_mm256_loadu_ps(arow + k),
                                             _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(brow + k))), sv);
                    __m128 h = _mm_add_ps(_mm256_castps256_ps128(sv), _mm256_extractf128_ps(sv, 1));
                    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
                    float s = _mm_cvtss_f32(h);
                    for (; k < K; k++) {
                        float wf[4]; _mm_storeu_ps(wf, f16_four(brow[k], 0, 0, 0));
                        s += arow[k] * wf[0];
                    }
                    C[m * N + n] = s;
                }
            }
        }
    }
    return 0;
}

static AVX2_ATTR int f32_mm_avx2(const float *A, const float *B, float *C,
                                 size_t M, size_t N, size_t K) {
    const size_t n4 = N / 4u;
    const size_t bm_step = 64u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && (N >= 64u) && (N * K >= 131072u))
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t q_beg = 0, q_end = n4;
        qwen4_omp_range(n4, tid, nth, &q_beg, &q_end);
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = q * 4u;
                const float *b0 = B + (n + 0u) * K, *b1 = B + (n + 1u) * K;
                const float *b2 = B + (n + 2u) * K, *b3 = B + (n + 3u) * K;
                size_t m = m0;
                for (; m + 3u < m_end; m += 4u) {
                    const float *a0 = A + (m + 0u) * K, *a1 = A + (m + 1u) * K;
                    const float *a2 = A + (m + 2u) * K, *a3 = A + (m + 3u) * K;
                    __m256 s00 = _mm256_setzero_ps(), s01 = _mm256_setzero_ps();
                    __m256 s02 = _mm256_setzero_ps(), s03 = _mm256_setzero_ps();
                    __m256 s10 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps();
                    __m256 s12 = _mm256_setzero_ps(), s13 = _mm256_setzero_ps();
                    __m256 s20 = _mm256_setzero_ps(), s21 = _mm256_setzero_ps();
                    __m256 s22 = _mm256_setzero_ps(), s23 = _mm256_setzero_ps();
                    __m256 s30 = _mm256_setzero_ps(), s31 = _mm256_setzero_ps();
                    __m256 s32 = _mm256_setzero_ps(), s33 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 vb0 = _mm256_loadu_ps(b0 + k), vb1 = _mm256_loadu_ps(b1 + k);
                        __m256 vb2 = _mm256_loadu_ps(b2 + k), vb3 = _mm256_loadu_ps(b3 + k);
                        __m256 va0 = _mm256_loadu_ps(a0 + k), va1 = _mm256_loadu_ps(a1 + k);
                        __m256 va2 = _mm256_loadu_ps(a2 + k), va3 = _mm256_loadu_ps(a3 + k);
                        s00 = _mm256_fmadd_ps(va0, vb0, s00); s01 = _mm256_fmadd_ps(va0, vb1, s01);
                        s02 = _mm256_fmadd_ps(va0, vb2, s02); s03 = _mm256_fmadd_ps(va0, vb3, s03);
                        s10 = _mm256_fmadd_ps(va1, vb0, s10); s11 = _mm256_fmadd_ps(va1, vb1, s11);
                        s12 = _mm256_fmadd_ps(va1, vb2, s12); s13 = _mm256_fmadd_ps(va1, vb3, s13);
                        s20 = _mm256_fmadd_ps(va2, vb0, s20); s21 = _mm256_fmadd_ps(va2, vb1, s21);
                        s22 = _mm256_fmadd_ps(va2, vb2, s22); s23 = _mm256_fmadd_ps(va2, vb3, s23);
                        s30 = _mm256_fmadd_ps(va3, vb0, s30); s31 = _mm256_fmadd_ps(va3, vb1, s31);
                        s32 = _mm256_fmadd_ps(va3, vb2, s32); s33 = _mm256_fmadd_ps(va3, vb3, s33);
                    }
                    float t0[4], t1[4], t2[4], t3[4];
                    _mm_storeu_ps(t0, hsum4_ps(s00, s01, s02, s03));
                    _mm_storeu_ps(t1, hsum4_ps(s10, s11, s12, s13));
                    _mm_storeu_ps(t2, hsum4_ps(s20, s21, s22, s23));
                    _mm_storeu_ps(t3, hsum4_ps(s30, s31, s32, s33));
                    for (; k < K; k++) {
                        float wf[4] = { b0[k], b1[k], b2[k], b3[k] };
                        float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                        for (int c = 0; c < 4; c++) {
                            t0[c] += x0 * wf[c]; t1[c] += x1 * wf[c];
                            t2[c] += x2 * wf[c]; t3[c] += x3 * wf[c];
                        }
                    }
                    _mm_storeu_ps(&C[(m + 0u) * N + n], _mm_loadu_ps(t0));
                    _mm_storeu_ps(&C[(m + 1u) * N + n], _mm_loadu_ps(t1));
                    _mm_storeu_ps(&C[(m + 2u) * N + n], _mm_loadu_ps(t2));
                    _mm_storeu_ps(&C[(m + 3u) * N + n], _mm_loadu_ps(t3));
                }
                for (; m < m_end; m++) {
                    const float *a0 = A + m * K;
                    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u) {
                        __m256 va = _mm256_loadu_ps(a0 + k);
                        s0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + k), s0);
                        s1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + k), s1);
                        s2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + k), s2);
                        s3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + k), s3);
                    }
                    float t0[4]; _mm_storeu_ps(t0, hsum4_ps(s0, s1, s2, s3));
                    for (; k < K; k++) {
                        float x0 = a0[k];
                        t0[0] += x0 * b0[k]; t0[1] += x0 * b1[k];
                        t0[2] += x0 * b2[k]; t0[3] += x0 * b3[k];
                    }
                    _mm_storeu_ps(&C[m * N + n], _mm_loadu_ps(t0));
                }
            }
        }
#ifdef _OPENMP
#pragma omp single nowait
#endif
        {
            for (size_t n = n4 * 4u; n < N; n++) {
                const float *brow = B + n * K;
                for (size_t m = 0; m < M; m++) {
                    const float *arow = A + m * K;
                    __m256 sv = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 8u <= K; k += 8u)
                        sv = _mm256_fmadd_ps(_mm256_loadu_ps(arow + k), _mm256_loadu_ps(brow + k), sv);
                    __m128 h = _mm_add_ps(_mm256_castps256_ps128(sv), _mm256_extractf128_ps(sv, 1));
                    h = _mm_hadd_ps(h, h); h = _mm_hadd_ps(h, h);
                    float s = _mm_cvtss_f32(h);
                    for (; k < K; k++) s += arow[k] * brow[k];
                    C[m * N + n] = s;
                }
            }
        }
    }
    return 0;
}

/* Cody-Waite range-reduced degree-5 minimax exp256_ps (<1.2 ULP across [-87, 87]). */
static AVX2_ATTR inline __m256 exp256_ps(__m256 x) {
    const __m256 x_hi   = _mm256_set1_ps(88.3762626647949f);
    const __m256 x_lo   = _mm256_set1_ps(-87.336544750402f);
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1     = _mm256_set1_ps(0.693359375f);
    const __m256 c2     = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p5     = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p4     = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p3     = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p2     = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p1     = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p0     = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one    = _mm256_set1_ps(1.0f);

    __m256 orig = x;
    x = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, c1, x);
    r = _mm256_fnmadd_ps(fx, c2, r);

    __m256 y = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));

    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    y = _mm256_mul_ps(y, pow2n);
    return _mm256_andnot_ps(_mm256_cmp_ps(orig, x_lo, _CMP_LT_OQ), y);
}

static AVX2_ATTR void silu_vec_avx2(float *dst, const float *src, size_t n) {
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 nzero = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 vx = _mm256_loadu_ps(src + i);
        __m256 e  = exp256_ps(_mm256_xor_ps(vx, nzero));
        _mm256_storeu_ps(dst + i, _mm256_div_ps(vx, _mm256_add_ps(one, e)));
    }
    for (; i < n; i++) {
        float x = src[i];
        dst[i] = x / (1.0f + expf(-x));
    }
}

static AVX2_ATTR void sigmoid_vec_avx2(float *dst, const float *src, size_t n) {
    const __m256 one  = _mm256_set1_ps(1.0f);
    const __m256 nzero = _mm256_set1_ps(-0.0f);
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        __m256 vx = _mm256_loadu_ps(src + i);
        __m256 e  = exp256_ps(_mm256_xor_ps(vx, nzero));
        _mm256_storeu_ps(dst + i, _mm256_div_ps(one, _mm256_add_ps(one, e)));
    }
    for (; i < n; i++) {
        float x = src[i];
        dst[i] = 1.0f / (1.0f + expf(-x));
    }
}

/* ============================================================================
 * L1-unpacked 8-row x 4-col VNNI Q4_K & Q2_K multi-row expert GEMM (`--compact-hc`)
 * ============================================================================ */

typedef struct {
    int32_t qs[64][8];
    int16_t bsums16[16][8];
    int16_t bsums32[8][8];
    float   ad[8];
} q8k_pack8_super_t;

static AVX2_ATTR void q8k_pack8_strip(const uint8_t *a_q8k, size_t cnt, size_t nb,
                                      q8k_pack8_super_t *out) {
    const size_t rb = nb * 292u;
    const size_t n_m8 = (cnt + 7u) / 8u;
    for (size_t mb = 0; mb < n_m8; mb++) {
        for (size_t b = 0; b < nb; b++) {
            q8k_pack8_super_t *dst = &out[mb * nb + b];
            for (size_t r = 0; r < 8u; r++) {
                size_t mr = (mb * 8u + r < cnt) ? (mb * 8u + r) : (cnt - 1u);
                const uint8_t *blk = a_q8k + mr * rb + b * 292u;
                memcpy(&dst->ad[r], blk, 4);
                const uint8_t *qs = blk + 4u;
                const int16_t *bs = (const int16_t *)(blk + 260u);
                for (int g = 0; g < 64; g++) memcpy(&dst->qs[g][r], qs + g * 4, 4);
                for (int p = 0; p < 16; p++) dst->bsums16[p][r] = bs[p];
                for (int is = 0; is < 8; is++) dst->bsums32[is][r] = (int16_t)(bs[2*is] + bs[2*is + 1]);
            }
        }
    }
}

static AVX2_ATTR inline void q4k_unpack_l1_row(const uint8_t *w_q4k, size_t nb,
                                               uint8_t *q_out, float *d_out, float *m_out) {
    const __m128i m15 = _mm_set1_epi8(0x0F);
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = w_q4k + b * 144u;
        float d  = f16_one(read16(blk));
        float dm = f16_one(read16(blk + 2u));
        const uint8_t *sc = blk + 4u;
        const uint8_t *qs = blk + 16u;
        for (int is = 0; is < 8; is++) {
            uint8_t s, m;
            if (is < 4) { s = sc[is] & 63u; m = sc[is + 4] & 63u; }
            else { s = (uint8_t)((sc[is + 4] & 0xFu) | ((sc[is - 4] >> 6) << 4));
                   m = (uint8_t)((sc[is + 4] >> 4)   | ((sc[is]     >> 6) << 4)); }
            d_out[b * 8u + (size_t)is] = d * (float)s;
            m_out[b * 8u + (size_t)is] = dm * (float)m;
        }
        for (int j = 0; j < 4; j++) {
            const uint8_t *q = qs + j * 32;
            uint8_t *dst0 = q_out + b * 256u + (size_t)j * 64u;
            uint8_t *dst1 = dst0 + 32u;
            __m128i v0 = _mm_loadu_si128((const __m128i *)(q +  0));
            __m128i v1 = _mm_loadu_si128((const __m128i *)(q + 16));
            _mm_storeu_si128((__m128i *)(dst0 +  0), _mm_and_si128(v0, m15));
            _mm_storeu_si128((__m128i *)(dst0 + 16), _mm_and_si128(v1, m15));
            _mm_storeu_si128((__m128i *)(dst1 +  0), _mm_and_si128(_mm_srli_epi16(v0, 4), m15));
            _mm_storeu_si128((__m128i *)(dst1 + 16), _mm_and_si128(_mm_srli_epi16(v1, 4), m15));
        }
    }
}

static AVX2_ATTR inline void store_transpose8x8_ps(float *C, size_t ldc,
                                                   __m256 a0, __m256 a1, __m256 a2, __m256 a3,
                                                   __m256 a4, __m256 a5, __m256 a6, __m256 a7) {
    __m256 t0 = _mm256_unpacklo_ps(a0, a1), t1 = _mm256_unpackhi_ps(a0, a1);
    __m256 t2 = _mm256_unpacklo_ps(a2, a3), t3 = _mm256_unpackhi_ps(a2, a3);
    __m256 t4 = _mm256_unpacklo_ps(a4, a5), t5 = _mm256_unpackhi_ps(a4, a5);
    __m256 t6 = _mm256_unpacklo_ps(a6, a7), t7 = _mm256_unpackhi_ps(a6, a7);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
    __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
    __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
    __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
    _mm256_storeu_ps(C + 0u * ldc, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(C + 1u * ldc, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(C + 2u * ldc, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(C + 3u * ldc, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(C + 4u * ldc, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(C + 5u * ldc, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(C + 6u * ldc, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(C + 7u * ldc, _mm256_permute2f128_ps(s3, s7, 0x31));
}

static VNNI_ATTR int q4k_mm_dual_vnni_fast(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                           float *C0, float *C1, size_t M, size_t N, size_t nb) {
    if (M < 2u || (N & 3u) != 0 || nb == 0 || nb > 8u) return -1;
    const size_t rb_a = nb * 292u;
    const size_t rb_b = nb * 144u;
    const size_t m_strip = 64u;
    const int use_8col = ((N & 7u) == 0u);
    const size_t ng = use_8col ? (N / 8u) : (N / 4u);
    const size_t n_mat = (B1 && C1) ? 2u : 1u;
    const size_t tot_g = ng * n_mat;

    for (size_t ms0 = 0; ms0 < M; ms0 += m_strip) {
        const size_t cnt  = (ms0 + m_strip <= M) ? m_strip : (M - ms0);
        const size_t n_m8 = (cnt + 7u) / 8u;
        q8k_pack8_super_t sp_buf[8 * 8] __attribute__((aligned(32)));
        q8k_pack8_strip(A_q8k + ms0 * rb_a, cnt, nb, sp_buf);

#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && (N * n_mat * nb >= 256u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot_g;
            qwen4_omp_range(tot_g, tid, nth, &g_beg, &g_end);
            uint8_t wq[8][8 * 256] __attribute__((aligned(32)));
            float   wd[8][8 * 8]   __attribute__((aligned(32)));
            float   wm[8][8 * 8]   __attribute__((aligned(32)));

            if (use_8col) {
                for (size_t gq = g_beg; gq < g_end; gq++) {
                    const uint8_t *B_q4k = (gq < ng) ? B0 : B1;
                    float *C = (gq < ng) ? C0 : C1;
                    const size_t q = (gq < ng) ? gq : (gq - ng);
                    const size_t n0 = q * 8u;
                    for (size_t c = 0; c < 8u; c++)
                        q4k_unpack_l1_row(B_q4k + (n0 + c) * rb_b, nb, wq[c], wd[c], wm[c]);

                    for (size_t mb = 0; mb < n_m8; mb++) {
                        const size_t m0 = mb * 8u;
                        const size_t mr = (m0 + 8u <= cnt) ? 8u : (cnt - m0);
                        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
                        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

                        for (size_t b = 0; b < nb; b++) {
                            const q8k_pack8_super_t *sp = &sp_buf[mb * nb + b];
                            __m256 vad = _mm256_loadu_ps(sp->ad);
                            for (size_t is = 0; is < 8u; is++) {
                                const size_t sidx = b * 8u + is;
                                __m256 vbs = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                                                 _mm_loadu_si128((const __m128i *)sp->bsums32[is])));
                                __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
                                __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
                                __m256i is4 = _mm256_setzero_si256(), is5 = _mm256_setzero_si256();
                                __m256i is6 = _mm256_setzero_si256(), is7 = _mm256_setzero_si256();
                                const int32_t *w0 = (const int32_t *)(wq[0] + sidx * 32u);
                                const int32_t *w1 = (const int32_t *)(wq[1] + sidx * 32u);
                                const int32_t *w2 = (const int32_t *)(wq[2] + sidx * 32u);
                                const int32_t *w3 = (const int32_t *)(wq[3] + sidx * 32u);
                                const int32_t *w4 = (const int32_t *)(wq[4] + sidx * 32u);
                                const int32_t *w5 = (const int32_t *)(wq[5] + sidx * 32u);
                                const int32_t *w6 = (const int32_t *)(wq[6] + sidx * 32u);
                                const int32_t *w7 = (const int32_t *)(wq[7] + sidx * 32u);
                                const size_t gbase = is * 8u;
                                for (size_t g = 0; g < 8u; g++) {
                                    __m256i qa = load32(sp->qs[gbase + g]);
                                    is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(w0[g]), qa);
                                    is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(w1[g]), qa);
                                    is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(w2[g]), qa);
                                    is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(w3[g]), qa);
                                    is4 = _mm256_dpbusd_avx_epi32(is4, _mm256_set1_epi32(w4[g]), qa);
                                    is5 = _mm256_dpbusd_avx_epi32(is5, _mm256_set1_epi32(w5[g]), qa);
                                    is6 = _mm256_dpbusd_avx_epi32(is6, _mm256_set1_epi32(w6[g]), qa);
                                    is7 = _mm256_dpbusd_avx_epi32(is7, _mm256_set1_epi32(w7[g]), qa);
                                }
#define Q4K_P8_ACC(CI, ISUM, ACC) do { \
                                    __m256 t_ = _mm256_fnmadd_ps(_mm256_set1_ps(wm[CI][sidx]), vbs, \
                                                _mm256_mul_ps(_mm256_set1_ps(wd[CI][sidx]), _mm256_cvtepi32_ps(ISUM))); \
                                    (ACC) = _mm256_fmadd_ps(vad, t_, (ACC)); \
                                } while (0)
                                Q4K_P8_ACC(0, is0, acc0); Q4K_P8_ACC(1, is1, acc1);
                                Q4K_P8_ACC(2, is2, acc2); Q4K_P8_ACC(3, is3, acc3);
                                Q4K_P8_ACC(4, is4, acc4); Q4K_P8_ACC(5, is5, acc5);
                                Q4K_P8_ACC(6, is6, acc6); Q4K_P8_ACC(7, is7, acc7);
#undef Q4K_P8_ACC
                            }
                        }
                        if (mr == 8u) {
                            store_transpose8x8_ps(&C[(ms0 + m0) * N + n0], N,
                                                  acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                        } else {
                            float rr[8][8];
                            _mm256_storeu_ps(rr[0], acc0); _mm256_storeu_ps(rr[1], acc1);
                            _mm256_storeu_ps(rr[2], acc2); _mm256_storeu_ps(rr[3], acc3);
                            _mm256_storeu_ps(rr[4], acc4); _mm256_storeu_ps(rr[5], acc5);
                            _mm256_storeu_ps(rr[6], acc6); _mm256_storeu_ps(rr[7], acc7);
                            for (size_t r = 0; r < mr; r++)
                                for (size_t c = 0; c < 8u; c++) C[(ms0 + m0 + r) * N + n0 + c] = rr[c][r];
                        }
                    }
                }
            } else {
                for (size_t gq = g_beg; gq < g_end; gq++) {
                    const uint8_t *B_q4k = (gq < ng) ? B0 : B1;
                    float *C = (gq < ng) ? C0 : C1;
                    const size_t q = (gq < ng) ? gq : (gq - ng);
                    const size_t n0 = q * 4u;
                    for (size_t c = 0; c < 4u; c++)
                        q4k_unpack_l1_row(B_q4k + (n0 + c) * rb_b, nb, wq[c], wd[c], wm[c]);

                    for (size_t mb = 0; mb < n_m8; mb++) {
                        const size_t m0 = mb * 8u;
                        const size_t mr = (m0 + 8u <= cnt) ? 8u : (cnt - m0);
                        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

                        for (size_t b = 0; b < nb; b++) {
                            const q8k_pack8_super_t *sp = &sp_buf[mb * nb + b];
                            __m256 vad = _mm256_loadu_ps(sp->ad);
                            for (size_t is = 0; is < 8u; is++) {
                                const size_t sidx = b * 8u + is;
                                __m256 vbs = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                                                 _mm_loadu_si128((const __m128i *)sp->bsums32[is])));
                                __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
                                __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
                                const int32_t *w0 = (const int32_t *)(wq[0] + sidx * 32u);
                                const int32_t *w1 = (const int32_t *)(wq[1] + sidx * 32u);
                                const int32_t *w2 = (const int32_t *)(wq[2] + sidx * 32u);
                                const int32_t *w3 = (const int32_t *)(wq[3] + sidx * 32u);
                                const size_t gbase = is * 8u;
                                for (size_t g = 0; g < 8u; g++) {
                                    __m256i qa = load32(sp->qs[gbase + g]);
                                    is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(w0[g]), qa);
                                    is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(w1[g]), qa);
                                    is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(w2[g]), qa);
                                    is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(w3[g]), qa);
                                }
#define Q4K_P4_ACC(CI, ISUM, ACC) do { \
                                    __m256 t_ = _mm256_fnmadd_ps(_mm256_set1_ps(wm[CI][sidx]), vbs, \
                                                _mm256_mul_ps(_mm256_set1_ps(wd[CI][sidx]), _mm256_cvtepi32_ps(ISUM))); \
                                    (ACC) = _mm256_fmadd_ps(vad, t_, (ACC)); \
                                } while (0)
                                Q4K_P4_ACC(0, is0, acc0); Q4K_P4_ACC(1, is1, acc1);
                                Q4K_P4_ACC(2, is2, acc2); Q4K_P4_ACC(3, is3, acc3);
#undef Q4K_P4_ACC
                            }
                        }
                        float rr[4][8];
                        _mm256_storeu_ps(rr[0], acc0); _mm256_storeu_ps(rr[1], acc1);
                        _mm256_storeu_ps(rr[2], acc2); _mm256_storeu_ps(rr[3], acc3);
                        for (size_t r = 0; r < mr; r++)
                            for (size_t c = 0; c < 4u; c++) C[(ms0 + m0 + r) * N + n0 + c] = rr[c][r];
                    }
                }
            }
        }
    }
    return 0;
}

static VNNI_ATTR int q4k_mm_vnni_fast(const uint8_t *A_q8k, const uint8_t *B_q4k, float *C,
                                      size_t M, size_t N, size_t nb) {
    return q4k_mm_dual_vnni_fast(A_q8k, B_q4k, NULL, C, NULL, M, N, nb);
}

static AVX2_ATTR inline void q2k_unpack_l1_row(const uint8_t *w_q2k, size_t nb,
                                               uint8_t *wu_out, uint8_t *wm_out,
                                               float *wd_out, float *wdm_out) {
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i one8  = _mm256_set1_epi8(1);
    const __m256i zero8 = _mm256_setzero_si256();
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *w = w_q2k + b * 84u;
        wd_out[b]  = f16_one(read16(w + 80u));
        wdm_out[b] = f16_one(read16(w + 82u));
        for (int p = 0; p < 16; p++) wm_out[b * 16u + (size_t)p] = (uint8_t)(w[p] >> 4);
        for (int h = 0; h < 2; h++) {
            __m256i u = load32(w + 16u + (size_t)h * 32u);
            for (int s = 0; s < 4; s++) {
                uint8_t sc0 = (uint8_t)(w[8*h + 2*s + 0] & 15u);
                uint8_t sc1 = (uint8_t)(w[8*h + 2*s + 1] & 15u);
                __m256i vsc = _mm256_set_m128i(_mm_set1_epi8((char)sc1), _mm_set1_epi8((char)sc0));
                __m256i cr  = _mm256_and_si256(_mm256_srli_epi16(u, 2 * s), mask3);
                __m256i p_b0 = _mm256_and_si256(vsc, _mm256_cmpgt_epi8(_mm256_and_si256(cr, one8), zero8));
                __m256i p_b1 = _mm256_and_si256(_mm256_add_epi8(vsc, vsc), _mm256_cmpgt_epi8(cr, one8));
                _mm256_storeu_si256((__m256i *)(wu_out + b * 256u + (size_t)h * 128u + (size_t)s * 32u),
                                    _mm256_add_epi8(p_b0, p_b1));
            }
        }
    }
}

static VNNI_ATTR __attribute__((noinline)) void q2k_dot8_vnni(const q8k_pack8_super_t *sp,
                                                              const uint8_t wu[8][8 * 256],
                                                              size_t b, __m256i out[8]) {
    __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
    __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
    __m256i is4 = _mm256_setzero_si256(), is5 = _mm256_setzero_si256();
    __m256i is6 = _mm256_setzero_si256(), is7 = _mm256_setzero_si256();
    const size_t off = b * 256u;
    const int32_t *w0 = (const int32_t *)(wu[0] + off);
    const int32_t *w1 = (const int32_t *)(wu[1] + off);
    const int32_t *w2 = (const int32_t *)(wu[2] + off);
    const int32_t *w3 = (const int32_t *)(wu[3] + off);
    const int32_t *w4 = (const int32_t *)(wu[4] + off);
    const int32_t *w5 = (const int32_t *)(wu[5] + off);
    const int32_t *w6 = (const int32_t *)(wu[6] + off);
    const int32_t *w7 = (const int32_t *)(wu[7] + off);
    for (int g = 0; g < 64; g++) {
        __m256i qa = load32(sp->qs[g]);
        is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(w0[g]), qa);
        is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(w1[g]), qa);
        is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(w2[g]), qa);
        is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(w3[g]), qa);
        is4 = _mm256_dpbusd_avx_epi32(is4, _mm256_set1_epi32(w4[g]), qa);
        is5 = _mm256_dpbusd_avx_epi32(is5, _mm256_set1_epi32(w5[g]), qa);
        is6 = _mm256_dpbusd_avx_epi32(is6, _mm256_set1_epi32(w6[g]), qa);
        is7 = _mm256_dpbusd_avx_epi32(is7, _mm256_set1_epi32(w7[g]), qa);
#if defined(__GNUC__)
        /* Keep all eight integer accumulators resident in YMM registers across the 64-step loop. */
        __asm__("" : "+x"(is0), "+x"(is1), "+x"(is2), "+x"(is3),
                     "+x"(is4), "+x"(is5), "+x"(is6), "+x"(is7));
#endif
    }
    out[0] = is0; out[1] = is1; out[2] = is2; out[3] = is3;
    out[4] = is4; out[5] = is5; out[6] = is6; out[7] = is7;
}

static VNNI_ATTR int q2k_mm_dual_vnni_fast(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                           float *C0, float *C1, size_t M, size_t N, size_t nb) {
    if (M < 2u || (N & 3u) != 0 || nb == 0 || nb > 8u) return -1;
    const size_t rb_a = nb * 292u;
    const size_t rb_b = nb * 84u;
    const size_t m_strip = 64u;
    const int use_8col = ((N & 7u) == 0u);
    const size_t ng = use_8col ? (N / 8u) : (N / 4u);
    const size_t n_mat = (B1 && C1) ? 2u : 1u;
    const size_t tot_g = ng * n_mat;

    for (size_t ms0 = 0; ms0 < M; ms0 += m_strip) {
        const size_t cnt  = (ms0 + m_strip <= M) ? m_strip : (M - ms0);
        const size_t n_m8 = (cnt + 7u) / 8u;
        q8k_pack8_super_t sp_buf[8 * 8] __attribute__((aligned(32)));
        q8k_pack8_strip(A_q8k + ms0 * rb_a, cnt, nb, sp_buf);

#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && (N * n_mat * nb >= 256u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot_g;
            qwen4_omp_range(tot_g, tid, nth, &g_beg, &g_end);
            uint8_t wu[8][8 * 256] __attribute__((aligned(32)));
            uint8_t wm[8][8 * 16]  __attribute__((aligned(32)));
            float   wd[8][8], wdm[8][8];

            if (use_8col) {
                for (size_t gq = g_beg; gq < g_end; gq++) {
                    const uint8_t *B_q2k = (gq < ng) ? B0 : B1;
                    float *C = (gq < ng) ? C0 : C1;
                    const size_t q = (gq < ng) ? gq : (gq - ng);
                    const size_t n0 = q * 8u;
                    for (size_t c = 0; c < 8u; c++)
                        q2k_unpack_l1_row(B_q2k + (n0 + c) * rb_b, nb, wu[c], wm[c], wd[c], wdm[c]);

                    for (size_t mb = 0; mb < n_m8; mb++) {
                        const size_t m0 = mb * 8u;
                        const size_t mr = (m0 + 8u <= cnt) ? 8u : (cnt - m0);
                        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
                        __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
                        __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();

                        for (size_t b = 0; b < nb; b++) {
                            const q8k_pack8_super_t *sp = &sp_buf[mb * nb + b];
                            __m256i is_v[8];
                            q2k_dot8_vnni(sp, wu, b, is_v);
                            __m256 vad = _mm256_loadu_ps(sp->ad);
                            __m256i is0 = is_v[0], is1 = is_v[1], is2 = is_v[2], is3 = is_v[3];
                            __m256i is4 = is_v[4], is5 = is_v[5], is6 = is_v[6], is7 = is_v[7];
                            __m256i im0 = _mm256_setzero_si256(), im1 = _mm256_setzero_si256();
                            __m256i im2 = _mm256_setzero_si256(), im3 = _mm256_setzero_si256();
                            __m256i im4 = _mm256_setzero_si256(), im5 = _mm256_setzero_si256();
                            __m256i im6 = _mm256_setzero_si256(), im7 = _mm256_setzero_si256();
                            for (int p = 0; p < 16; p += 2) {
                                __m128i b0 = _mm_loadu_si128((const __m128i *)sp->bsums16[p + 0]);
                                __m128i b1 = _mm_loadu_si128((const __m128i *)sp->bsums16[p + 1]);
                                __m256i bsp = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1),
                                                               _mm_unpacklo_epi16(b0, b1));
                                #define Q2K_IM_PAIR(CI, IMV) do { \
                                    int mp_ = (int)wm[CI][b*16u + (size_t)p] | \
                                              ((int)wm[CI][b*16u + (size_t)p + 1u] << 16); \
                                    (IMV) = _mm256_add_epi32((IMV), _mm256_madd_epi16(bsp, _mm256_set1_epi32(mp_))); \
                                } while (0)
                                Q2K_IM_PAIR(0, im0); Q2K_IM_PAIR(1, im1);
                                Q2K_IM_PAIR(2, im2); Q2K_IM_PAIR(3, im3);
                                Q2K_IM_PAIR(4, im4); Q2K_IM_PAIR(5, im5);
                                Q2K_IM_PAIR(6, im6); Q2K_IM_PAIR(7, im7);
                                #undef Q2K_IM_PAIR
                            }
                            #define Q2K_P8_ACC(CI, IS, IM, ACC) do { \
                                __m256 t_ = _mm256_fnmadd_ps(_mm256_set1_ps(wdm[CI][b]), _mm256_cvtepi32_ps(IM), \
                                            _mm256_mul_ps(_mm256_set1_ps(wd[CI][b]), _mm256_cvtepi32_ps(IS))); \
                                (ACC) = _mm256_fmadd_ps(vad, t_, (ACC)); \
                            } while (0)
                            Q2K_P8_ACC(0, is0, im0, acc0); Q2K_P8_ACC(1, is1, im1, acc1);
                            Q2K_P8_ACC(2, is2, im2, acc2); Q2K_P8_ACC(3, is3, im3, acc3);
                            Q2K_P8_ACC(4, is4, im4, acc4); Q2K_P8_ACC(5, is5, im5, acc5);
                            Q2K_P8_ACC(6, is6, im6, acc6); Q2K_P8_ACC(7, is7, im7, acc7);
                            #undef Q2K_P8_ACC
                        }
                        if (mr == 8u) {
                            store_transpose8x8_ps(&C[(ms0 + m0) * N + n0], N,
                                                  acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                        } else {
                            float rr[8][8];
                            _mm256_storeu_ps(rr[0], acc0); _mm256_storeu_ps(rr[1], acc1);
                            _mm256_storeu_ps(rr[2], acc2); _mm256_storeu_ps(rr[3], acc3);
                            _mm256_storeu_ps(rr[4], acc4); _mm256_storeu_ps(rr[5], acc5);
                            _mm256_storeu_ps(rr[6], acc6); _mm256_storeu_ps(rr[7], acc7);
                            for (size_t r = 0; r < mr; r++)
                                for (size_t c = 0; c < 8u; c++) C[(ms0 + m0 + r) * N + n0 + c] = rr[c][r];
                        }
                    }
                }
            } else {
                for (size_t gq = g_beg; gq < g_end; gq++) {
                    const uint8_t *B_q2k = (gq < ng) ? B0 : B1;
                    float *C = (gq < ng) ? C0 : C1;
                    const size_t q = (gq < ng) ? gq : (gq - ng);
                    const size_t n0 = q * 4u;
                    for (size_t c = 0; c < 4u; c++)
                        q2k_unpack_l1_row(B_q2k + (n0 + c) * rb_b, nb, wu[c], wm[c], wd[c], wdm[c]);

                    for (size_t mb = 0; mb < n_m8; mb++) {
                        const size_t m0 = mb * 8u;
                        const size_t mr = (m0 + 8u <= cnt) ? 8u : (cnt - m0);
                        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
                        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

                        for (size_t b = 0; b < nb; b++) {
                            const q8k_pack8_super_t *sp = &sp_buf[mb * nb + b];
                            __m256 vad = _mm256_loadu_ps(sp->ad);
                            __m256i is0 = _mm256_setzero_si256(), is1 = _mm256_setzero_si256();
                            __m256i is2 = _mm256_setzero_si256(), is3 = _mm256_setzero_si256();
                            const int32_t *w0 = (const int32_t *)(wu[0] + b * 256u);
                            const int32_t *w1 = (const int32_t *)(wu[1] + b * 256u);
                            const int32_t *w2 = (const int32_t *)(wu[2] + b * 256u);
                            const int32_t *w3 = (const int32_t *)(wu[3] + b * 256u);
                            for (int g = 0; g < 64; g++) {
                                __m256i qa = load32(sp->qs[g]);
                                is0 = _mm256_dpbusd_avx_epi32(is0, _mm256_set1_epi32(w0[g]), qa);
                                is1 = _mm256_dpbusd_avx_epi32(is1, _mm256_set1_epi32(w1[g]), qa);
                                is2 = _mm256_dpbusd_avx_epi32(is2, _mm256_set1_epi32(w2[g]), qa);
                                is3 = _mm256_dpbusd_avx_epi32(is3, _mm256_set1_epi32(w3[g]), qa);
                            }
                            __m256i im0 = _mm256_setzero_si256(), im1 = _mm256_setzero_si256();
                            __m256i im2 = _mm256_setzero_si256(), im3 = _mm256_setzero_si256();
                            for (int p = 0; p < 16; p += 2) {
                                __m128i b0 = _mm_loadu_si128((const __m128i *)sp->bsums16[p + 0]);
                                __m128i b1 = _mm_loadu_si128((const __m128i *)sp->bsums16[p + 1]);
                                __m256i bsp = _mm256_set_m128i(_mm_unpackhi_epi16(b0, b1),
                                                               _mm_unpacklo_epi16(b0, b1));
                                #define Q2K_IM4(CI, IMV) do { \
                                    int mp_ = (int)wm[CI][b*16u + (size_t)p] | \
                                              ((int)wm[CI][b*16u + (size_t)p + 1u] << 16); \
                                    (IMV) = _mm256_add_epi32((IMV), _mm256_madd_epi16(bsp, _mm256_set1_epi32(mp_))); \
                                } while (0)
                                Q2K_IM4(0, im0); Q2K_IM4(1, im1);
                                Q2K_IM4(2, im2); Q2K_IM4(3, im3);
                                #undef Q2K_IM4
                            }
                            #define Q2K_P4_ACC(CI, IS, IM, ACC) do { \
                                __m256 t_ = _mm256_fnmadd_ps(_mm256_set1_ps(wdm[CI][b]), _mm256_cvtepi32_ps(IM), \
                                            _mm256_mul_ps(_mm256_set1_ps(wd[CI][b]), _mm256_cvtepi32_ps(IS))); \
                                (ACC) = _mm256_fmadd_ps(vad, t_, (ACC)); \
                            } while (0)
                            Q2K_P4_ACC(0, is0, im0, acc0); Q2K_P4_ACC(1, is1, im1, acc1);
                            Q2K_P4_ACC(2, is2, im2, acc2); Q2K_P4_ACC(3, is3, im3, acc3);
                            #undef Q2K_P4_ACC
                        }
                        float rr[4][8];
                        _mm256_storeu_ps(rr[0], acc0); _mm256_storeu_ps(rr[1], acc1);
                        _mm256_storeu_ps(rr[2], acc2); _mm256_storeu_ps(rr[3], acc3);
                        for (size_t r = 0; r < mr; r++)
                            for (size_t c = 0; c < 4u; c++) C[(ms0 + m0 + r) * N + n0 + c] = rr[c][r];
                    }
                }
            }
        }
    }
    return 0;
}

static VNNI_ATTR int q2k_mm_vnni_fast(const uint8_t *A_q8k, const uint8_t *B_q2k, float *C,
                                      size_t M, size_t N, size_t nb) {
    return q2k_mm_dual_vnni_fast(A_q8k, B_q2k, NULL, C, NULL, M, N, nb);
}

/* ============================================================================
 * Decode-oriented multi-column VNNI kernels:
 *   - q8_pack4_avx2 + q8_pack4x8_vnni: 0-hsum, 100% bit-exact 4x8 Q8_0 for M = 3..7
 *   - q2h_oct_vnni: 8-row coarse draft head with 0 inner-loop horizontal reductions
 *   - q2k_1x4_vnni_fast, q2k_mx4_vnni_fast, q4k_mx4_vnni_fast: 1-cycle madd_epi16
 *     weighted sub-blocks + 8-lane FP32 accumulation for M = 1..4 decode experts
 * ============================================================================ */

static AVX2_ATTR void q8_pack4_avx2(const uint8_t *aq, size_t rb, size_t valid_m,
                                    size_t nb, qwen4_q8_pack4_blk *out) {
    const uint8_t *r0 = aq + 0u * rb;
    const uint8_t *r1 = valid_m > 1u ? (aq + 1u * rb) : NULL;
    const uint8_t *r2 = valid_m > 2u ? (aq + 2u * rb) : NULL;
    const uint8_t *r3 = valid_m > 3u ? (aq + 3u * rb) : NULL;

    for (size_t i = 0; i < nb; i++) {
        __m128i v0a = _mm_loadu_si128((const __m128i *)(r0 + i * 34u +  2u));
        __m128i v0b = _mm_loadu_si128((const __m128i *)(r0 + i * 34u + 18u));
        __m128i v1a = r1 ? _mm_loadu_si128((const __m128i *)(r1 + i * 34u +  2u)) : _mm_setzero_si128();
        __m128i v1b = r1 ? _mm_loadu_si128((const __m128i *)(r1 + i * 34u + 18u)) : _mm_setzero_si128();
        __m128i v2a = r2 ? _mm_loadu_si128((const __m128i *)(r2 + i * 34u +  2u)) : _mm_setzero_si128();
        __m128i v2b = r2 ? _mm_loadu_si128((const __m128i *)(r2 + i * 34u + 18u)) : _mm_setzero_si128();
        __m128i v3a = r3 ? _mm_loadu_si128((const __m128i *)(r3 + i * 34u +  2u)) : _mm_setzero_si128();
        __m128i v3b = r3 ? _mm_loadu_si128((const __m128i *)(r3 + i * 34u + 18u)) : _mm_setzero_si128();

        __m128i t0 = _mm_unpacklo_epi32(v0a, v1a), t1 = _mm_unpackhi_epi32(v0a, v1a);
        __m128i t2 = _mm_unpacklo_epi32(v2a, v3a), t3 = _mm_unpackhi_epi32(v2a, v3a);
        __m128i g0 = _mm_unpacklo_epi64(t0, t2), g1 = _mm_unpackhi_epi64(t0, t2);
        __m128i g2 = _mm_unpacklo_epi64(t1, t3), g3 = _mm_unpackhi_epi64(t1, t3);
        _mm256_storeu_si256((__m256i *)out[i].qs[0], _mm256_set_m128i(g0, g0));
        _mm256_storeu_si256((__m256i *)out[i].qs[1], _mm256_set_m128i(g1, g1));
        _mm256_storeu_si256((__m256i *)out[i].qs[2], _mm256_set_m128i(g2, g2));
        _mm256_storeu_si256((__m256i *)out[i].qs[3], _mm256_set_m128i(g3, g3));

        __m128i u0 = _mm_unpacklo_epi32(v0b, v1b), u1 = _mm_unpackhi_epi32(v0b, v1b);
        __m128i u2 = _mm_unpacklo_epi32(v2b, v3b), u3 = _mm_unpackhi_epi32(v2b, v3b);
        __m128i g4 = _mm_unpacklo_epi64(u0, u2), g5 = _mm_unpackhi_epi64(u0, u2);
        __m128i g6 = _mm_unpacklo_epi64(u1, u3), g7 = _mm_unpackhi_epi64(u1, u3);
        _mm256_storeu_si256((__m256i *)out[i].qs[4], _mm256_set_m128i(g4, g4));
        _mm256_storeu_si256((__m256i *)out[i].qs[5], _mm256_set_m128i(g5, g5));
        _mm256_storeu_si256((__m256i *)out[i].qs[6], _mm256_set_m128i(g6, g6));
        _mm256_storeu_si256((__m256i *)out[i].qs[7], _mm256_set_m128i(g7, g7));

        uint16_t d0 = read16(r0 + i * 34u);
        uint16_t d1 = r1 ? read16(r1 + i * 34u) : 0;
        uint16_t d2 = r2 ? read16(r2 + i * 34u) : 0;
        uint16_t d3 = r3 ? read16(r3 + i * 34u) : 0;
        __m128 df = _mm_cvtph_ps(_mm_setr_epi16((short)d0, (short)d1, (short)d2, (short)d3, 0, 0, 0, 0));
        _mm256_storeu_ps(out[i].ad, _mm256_set_m128(df, df));

        const uint8_t *rs[4] = { r0, r1, r2, r3 };
        for (size_t m = 0; m < 4u; m++) {
            int s = 0;
            if (rs[m]) {
                const int8_t *q = (const int8_t *)(rs[m] + i * 34u + 2u);
                for (int k = 0; k < 32; k++) s += q[k];
            }
            out[i].asum128[m] = s * 128;
            out[i].asum128[m + 4] = s * 128;
        }
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
static VNNI_ATTR void q8_pack4x8_vnni(const qwen4_q8_pack4_blk *p, size_t valid_m,
                                      const uint8_t *w_cols, size_t rb, size_t nb,
                                      float *C, size_t ldc) {
    const __m256i bias = _mm256_set1_epi8(-128);
    __m256 acc01 = _mm256_setzero_ps(), acc23 = _mm256_setzero_ps();
    __m256 acc45 = _mm256_setzero_ps(), acc67 = _mm256_setzero_ps();

    for (size_t i = 0; i < nb; i++) {
        __m256i qa0 = load32(p[i].qs[0]), qa1 = load32(p[i].qs[1]);
        __m256i qa2 = load32(p[i].qs[2]), qa3 = load32(p[i].qs[3]);
        __m256i qa4 = load32(p[i].qs[4]), qa5 = load32(p[i].qs[5]);
        __m256i qa6 = load32(p[i].qs[6]), qa7 = load32(p[i].qs[7]);
        __m256  vad = _mm256_loadu_ps(p[i].ad);
        /* Seed all four integer dots with the same -128*sum(a). Each
         * 32-byte block fits in int32; the float rounding order is unchanged.
         * Load matching weight halves directly into the two 128-bit lanes. */
        __m256i offset = _mm256_sub_epi32(_mm256_setzero_si256(), load32(p[i].asum128));

        #define Q8_P4X8_PAIR(C0, C1, ACC) do { \
            const uint8_t *wb0 = w_cols + (C0) * rb + i * 34u; \
            const uint8_t *wb1 = w_cols + (C1) * rb + i * 34u; \
            __m256i lo01 = _mm256_xor_si256(bias, _mm256_loadu2_m128i( \
                (const __m128i *)(wb1 + 2u), (const __m128i *)(wb0 + 2u))); \
            __m256i hi01 = _mm256_xor_si256(bias, _mm256_loadu2_m128i( \
                (const __m128i *)(wb1 + 18u), (const __m128i *)(wb0 + 18u))); \
            __m256i isum = offset; \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(lo01, 0x00), qa0); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(lo01, 0x55), qa1); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(lo01, 0xAA), qa2); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(lo01, 0xFF), qa3); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(hi01, 0x00), qa4); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(hi01, 0x55), qa5); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(hi01, 0xAA), qa6); \
            isum = _mm256_dpbusd_avx_epi32(isum, _mm256_shuffle_epi32(hi01, 0xFF), qa7); \
            __m128 bd2 = _mm_cvtph_ps(_mm_setr_epi16((short)read16(wb0), (short)read16(wb1), 0,0,0,0,0,0)); \
            __m256 vbd = _mm256_set_m128(_mm_shuffle_ps(bd2, bd2, 0x55), _mm_shuffle_ps(bd2, bd2, 0x00)); \
            (ACC) = _mm256_add_ps((ACC), _mm256_mul_ps(_mm256_mul_ps(vad, vbd), _mm256_cvtepi32_ps(isum))); \
        } while (0)
        Q8_P4X8_PAIR(0, 1, acc01);
        Q8_P4X8_PAIR(2, 3, acc23);
        Q8_P4X8_PAIR(4, 5, acc45);
        Q8_P4X8_PAIR(6, 7, acc67);
        #undef Q8_P4X8_PAIR
    }

    float r01[8], r23[8], r45[8], r67[8];
    _mm256_storeu_ps(r01, acc01); _mm256_storeu_ps(r23, acc23);
    _mm256_storeu_ps(r45, acc45); _mm256_storeu_ps(r67, acc67);
    for (size_t m = 0; m < valid_m; m++) {
        float *dst = C + m * ldc;
        dst[0] = r01[m]; dst[1] = r01[m + 4];
        dst[2] = r23[m]; dst[3] = r23[m + 4];
        dst[4] = r45[m]; dst[5] = r45[m + 4];
        dst[6] = r67[m]; dst[7] = r67[m + 4];
    }
}

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

static AVX2_ATTR inline __m128 hsum4_ps_128(__m256 a, __m256 b, __m256 c, __m256 d) {
    __m256 t0 = _mm256_hadd_ps(a, b);
    __m256 t1 = _mm256_hadd_ps(c, d);
    __m256 t2 = _mm256_hadd_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
}

static VNNI_ATTR void q2h_oct_vnni(const uint8_t *aq, const float *a2, const float *abias,
                                   const uint8_t *rows, size_t stride, size_t npairs, float out8[8]) {
    const __m256i mask3 = _mm256_set1_epi8(3);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps(), acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps(), acc7 = _mm256_setzero_ps();
    __m256 vbias0 = _mm256_setzero_ps(), vbias1 = _mm256_setzero_ps();

    for (size_t p = 0; p < npairs; p++) {
        __m256i va0 = load32(aq + (2u * p + 0u) * 34u + 2u);
        __m256i va1 = load32(aq + (2u * p + 1u) * 34u + 2u);
        const float a2_0 = a2[2u * p + 0u], a2_1 = a2[2u * p + 1u];
        double ab_pair;
        memcpy(&ab_pair, abias + 2u * p, sizeof(double));
        __m256 vab = _mm256_castpd_ps(_mm256_set1_pd(ab_pair));

        const uint8_t *d0 = rows + 0u * stride + p * 20u;
        const uint8_t *d1 = rows + 1u * stride + p * 20u;
        const uint8_t *d2 = rows + 2u * stride + p * 20u;
        const uint8_t *d3 = rows + 3u * stride + p * 20u;
        const uint8_t *d4 = rows + 4u * stride + p * 20u;
        const uint8_t *d5 = rows + 5u * stride + p * 20u;
        const uint8_t *d6 = rows + 6u * stride + p * 20u;
        const uint8_t *d7 = rows + 7u * stride + p * 20u;

        __m256 dv03 = _mm256_cvtph_ps(_mm_setr_epi32((int)read32(d0), (int)read32(d1), (int)read32(d2), (int)read32(d3)));
        __m256 dv47 = _mm256_cvtph_ps(_mm_setr_epi32((int)read32(d4), (int)read32(d5), (int)read32(d6), (int)read32(d7)));
        vbias0 = _mm256_fmadd_ps(vab, dv03, vbias0);
        vbias1 = _mm256_fmadd_ps(vab, dv47, vbias1);
        float sc03[8], sc47[8];
        _mm256_storeu_ps(sc03, dv03);
        _mm256_storeu_ps(sc47, dv47);

        #define Q2H_OCT_STEP(DP, D0F, D1F, ACC) do { \
            __m128i c_ = _mm_loadu_si128((const __m128i *)((DP) + 4u)); \
            __m256i u0_ = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c_, 2), c_), mask3); \
            __m256i u1_ = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c_, 6), _mm_srli_epi16(c_, 4)), mask3); \
            __m256i p0_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0_, va0); \
            __m256i p1_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u1_, va1); \
            (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(a2_0 * (D0F)), _mm256_cvtepi32_ps(p0_), (ACC)); \
            (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(a2_1 * (D1F)), _mm256_cvtepi32_ps(p1_), (ACC)); \
        } while (0)
        Q2H_OCT_STEP(d0, sc03[0], sc03[1], acc0);
        Q2H_OCT_STEP(d1, sc03[2], sc03[3], acc1);
        Q2H_OCT_STEP(d2, sc03[4], sc03[5], acc2);
        Q2H_OCT_STEP(d3, sc03[6], sc03[7], acc3);
        Q2H_OCT_STEP(d4, sc47[0], sc47[1], acc4);
        Q2H_OCT_STEP(d5, sc47[2], sc47[3], acc5);
        Q2H_OCT_STEP(d6, sc47[4], sc47[5], acc6);
        Q2H_OCT_STEP(d7, sc47[6], sc47[7], acc7);
        #undef Q2H_OCT_STEP
    }
    __m256 bh0 = _mm256_hadd_ps(vbias0, vbias0);
    __m128 b03 = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(_mm256_castps256_ps128(bh0)),
                                               _mm_castps_pd(_mm256_extractf128_ps(bh0, 1))));
    __m256 bh1 = _mm256_hadd_ps(vbias1, vbias1);
    __m128 b47 = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(_mm256_castps256_ps128(bh1)),
                                               _mm_castps_pd(_mm256_extractf128_ps(bh1, 1))));
    _mm_storeu_ps(out8 + 0, _mm_add_ps(hsum4_ps_128(acc0, acc1, acc2, acc3), b03));
    _mm_storeu_ps(out8 + 4, _mm_add_ps(hsum4_ps_128(acc4, acc5, acc6, acc7), b47));
}

/* Multi-row (`M = 2..4`) x 4-vocab-row VNNI `q2h` kernel: unpacks 2-bit crumbs + FP16 scales
 * ONCE per 4 vocab rows and shares them across all M input rows (cutting T=2..4 head to ~4.5 ms!). */
static VNNI_ATTR void q2h_mx4_vnni(const uint8_t *aq, size_t aq_stride,
                                   const float *a2, size_t a_stride, const float *abias,
                                   size_t M, const uint8_t *rows, size_t w_stride,
                                   size_t npairs, float *out_m4) {
    const __m256i mask3 = _mm256_set1_epi8(3);
    for (size_t m0 = 0; m0 < M; m0 += 2u) {
        const int has_m1 = (m0 + 1u < M);
        __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
        __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
        __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
        __m256 vb0 = _mm256_setzero_ps(), vb1 = _mm256_setzero_ps();
        const uint8_t *aq0 = aq + (m0 + 0u) * aq_stride;
        const uint8_t *aq1 = has_m1 ? (aq + (m0 + 1u) * aq_stride) : aq0;
        const float   *a20 = a2 + (m0 + 0u) * a_stride;
        const float   *a21 = has_m1 ? (a2 + (m0 + 1u) * a_stride) : a20;
        const float   *ab0 = abias + (m0 + 0u) * a_stride;
        const float   *ab1 = has_m1 ? (abias + (m0 + 1u) * a_stride) : ab0;

        for (size_t p = 0; p < npairs; p++) {
            const uint8_t *d0 = rows + 0u * w_stride + p * 20u;
            const uint8_t *d1 = rows + 1u * w_stride + p * 20u;
            const uint8_t *d2 = rows + 2u * w_stride + p * 20u;
            const uint8_t *d3 = rows + 3u * w_stride + p * 20u;
            __m256 dv = _mm256_cvtph_ps(_mm_setr_epi32((int)read32(d0), (int)read32(d1),
                                                       (int)read32(d2), (int)read32(d3)));
            float sc[8];
            _mm256_storeu_ps(sc, dv);

            double abp0;
            memcpy(&abp0, ab0 + 2u * p, sizeof(double));
            vb0 = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_set1_pd(abp0)), dv, vb0);
            if (has_m1) {
                double abp1;
                memcpy(&abp1, ab1 + 2u * p, sizeof(double));
                vb1 = _mm256_fmadd_ps(_mm256_castpd_ps(_mm256_set1_pd(abp1)), dv, vb1);
            }

            __m256i q0a = load32(aq0 + (2u * p + 0u) * 34u + 2u);
            __m256i q0b = load32(aq0 + (2u * p + 1u) * 34u + 2u);
            __m256i q1a = has_m1 ? load32(aq1 + (2u * p + 0u) * 34u + 2u) : q0a;
            __m256i q1b = has_m1 ? load32(aq1 + (2u * p + 1u) * 34u + 2u) : q0b;
            const float s0a = a20[2u * p + 0u], s0b = a20[2u * p + 1u];
            const float s1a = a21[2u * p + 0u], s1b = a21[2u * p + 1u];

            #define Q2H_MX4_COL(DP, D0F, D1F, AC0, AC1) do { \
                __m128i c_  = _mm_loadu_si128((const __m128i *)((DP) + 4u)); \
                __m256i u0_ = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c_, 2), c_), mask3); \
                __m256i u1_ = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(c_, 6), _mm_srli_epi16(c_, 4)), mask3); \
                __m256i p00_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0_, q0a); \
                __m256i p01_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u1_, q0b); \
                (AC0) = _mm256_fmadd_ps(_mm256_set1_ps(s0a * (D0F)), _mm256_cvtepi32_ps(p00_), (AC0)); \
                (AC0) = _mm256_fmadd_ps(_mm256_set1_ps(s0b * (D1F)), _mm256_cvtepi32_ps(p01_), (AC0)); \
                if (has_m1) { \
                    __m256i p10_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0_, q1a); \
                    __m256i p11_ = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u1_, q1b); \
                    (AC1) = _mm256_fmadd_ps(_mm256_set1_ps(s1a * (D0F)), _mm256_cvtepi32_ps(p10_), (AC1)); \
                    (AC1) = _mm256_fmadd_ps(_mm256_set1_ps(s1b * (D1F)), _mm256_cvtepi32_ps(p11_), (AC1)); \
                } \
            } while (0)
            Q2H_MX4_COL(d0, sc[0], sc[1], a00, a10);
            Q2H_MX4_COL(d1, sc[2], sc[3], a01, a11);
            Q2H_MX4_COL(d2, sc[4], sc[5], a02, a12);
            Q2H_MX4_COL(d3, sc[6], sc[7], a03, a13);
            #undef Q2H_MX4_COL
        }

        __m256 bh0 = _mm256_hadd_ps(vb0, vb0);
        __m128 b0  = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(_mm256_castps256_ps128(bh0)),
                                                   _mm_castps_pd(_mm256_extractf128_ps(bh0, 1))));
        _mm_storeu_ps(out_m4 + (m0 + 0u) * 4u, _mm_add_ps(hsum4_ps_128(a00, a01, a02, a03), b0));
        if (has_m1) {
            __m256 bh1 = _mm256_hadd_ps(vb1, vb1);
            __m128 b1  = _mm_castpd_ps(_mm_unpacklo_pd(_mm_castps_pd(_mm256_castps256_ps128(bh1)),
                                                       _mm_castps_pd(_mm256_extractf128_ps(bh1, 1))));
            _mm_storeu_ps(out_m4 + (m0 + 1u) * 4u, _mm_add_ps(hsum4_ps_128(a10, a11, a12, a13), b1));
        }
    }
}

static AVX2_ATTR inline __m256i q2k_vsc_pair(const uint8_t *scb, int idx0) {
    int lo = (int)(scb[idx0 + 0] & 15) | ((int)(scb[idx0 + 2] & 15) << 16);
    int hi = (int)(scb[idx0 + 1] & 15) | ((int)(scb[idx0 + 3] & 15) << 16);
    return _mm256_set_m128i(_mm_set1_epi32(hi), _mm_set1_epi32(lo));
}

static VNNI_ATTR void q2k_quad_vnni_fast(const uint8_t *w0, const uint8_t *w1,
                                         const uint8_t *w2, const uint8_t *w3,
                                         const uint8_t *q, size_t nb, float *out4) {
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m128i m15   = _mm_set1_epi8(15);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (size_t ib = 0; ib < nb; ib++, w0 += 84, w1 += 84, w2 += 84, w3 += 84, q += 292) {
        __m256i vip0 = _mm256_setzero_si256(), vip1 = _mm256_setzero_si256();
        __m256i vip2 = _mm256_setzero_si256(), vip3 = _mm256_setzero_si256();
        for (int h = 0; h < 2; h++) {
            __m256i qv0 = load32(q + 4 + 128 * h +  0), qv1 = load32(q + 4 + 128 * h + 32);
            __m256i qv2 = load32(q + 4 + 128 * h + 64), qv3 = load32(q + 4 + 128 * h + 96);
            #define Q2K_QF_HALF(W, VIP) do { \
                __m256i u_ = load32((W) + 16 + h * 32); \
                __m256i p0_ = dot_vnni(_mm256_and_si256(u_, mask3), qv0); \
                __m256i p1_ = dot_vnni(_mm256_and_si256(_mm256_srli_epi16(u_, 2), mask3), qv1); \
                __m256i p2_ = dot_vnni(_mm256_and_si256(_mm256_srli_epi16(u_, 4), mask3), qv2); \
                __m256i p3_ = dot_vnni(_mm256_and_si256(_mm256_srli_epi16(u_, 6), mask3), qv3); \
                __m256i pk01_ = _mm256_blend_epi16(p0_, _mm256_slli_epi32(p1_, 16), 0xAA); \
                __m256i pk23_ = _mm256_blend_epi16(p2_, _mm256_slli_epi32(p3_, 16), 0xAA); \
                (VIP) = _mm256_add_epi32((VIP), _mm256_add_epi32( \
                    _mm256_madd_epi16(pk01_, q2k_vsc_pair((W) + h * 8, 0)), \
                    _mm256_madd_epi16(pk23_, q2k_vsc_pair((W) + h * 8, 4)))); \
            } while (0)
            Q2K_QF_HALF(w0, vip0); Q2K_QF_HALF(w1, vip1);
            Q2K_QF_HALF(w2, vip2); Q2K_QF_HALF(w3, vip3);
            #undef Q2K_QF_HALF
        }
        float ad = read_f32(q);
        __m256i qbs = load32(q + 260);
        float df[8];
        _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
            (int)read32(w0 + 80), (int)read32(w1 + 80), (int)read32(w2 + 80), (int)read32(w3 + 80))));
        #define Q2K_QF_END(W, IDX, VIP, ACC) do { \
            __m256i wm_ = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)(W)), 4), m15)); \
            __m256i vim_ = _mm256_madd_epi16(wm_, qbs); \
            (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(ad * df[2*(IDX)+0]), _mm256_cvtepi32_ps(VIP), (ACC)); \
            (ACC) = _mm256_fnmadd_ps(_mm256_set1_ps(ad * df[2*(IDX)+1]), _mm256_cvtepi32_ps(vim_), (ACC)); \
        } while (0)
        Q2K_QF_END(w0, 0, vip0, acc0); Q2K_QF_END(w1, 1, vip1, acc1);
        Q2K_QF_END(w2, 2, vip2, acc2); Q2K_QF_END(w3, 3, vip3, acc3);
        #undef Q2K_QF_END
    }
    _mm_storeu_ps(out4, hsum4_ps_128(acc0, acc1, acc2, acc3));
}

static VNNI_ATTR void q2k_mx4_vnni_fast(const uint8_t *aq, size_t rba, size_t M,
                                        const uint8_t *w0, const uint8_t *w1,
                                        const uint8_t *w2, const uint8_t *w3,
                                        size_t nb, float *C, size_t ldc) {
    if (M == 1u) { q2k_quad_vnni_fast(w0, w1, w2, w3, aq, nb, C); return; }
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m128i m15   = _mm_set1_epi8(15);
    if (M == 2u) {
        __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
        __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
        __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
        __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
        for (size_t ib = 0; ib < nb; ib++, w0 += 84, w1 += 84, w2 += 84, w3 += 84) {
            const uint8_t *ws[4] = { w0, w1, w2, w3 };
            float df[8];
            _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
                (int)read32(w0 + 80), (int)read32(w1 + 80), (int)read32(w2 + 80), (int)read32(w3 + 80))));
            __m256i wm[4];
            for (int c = 0; c < 4; c++) {
                wm[c] = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)ws[c]), 4), m15));
            }
            __m256i vip0[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            __m256i vip1[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int h = 0; h < 2; h++) {
                const uint8_t *qm0 = aq + ib * 292u + 4u + 128u * (size_t)h;
                const uint8_t *qm1 = qm0 + rba;
                __m256i q00 = load32(qm0 + 0), q01 = load32(qm0 + 32), q02 = load32(qm0 + 64), q03 = load32(qm0 + 96);
                __m256i q10 = load32(qm1 + 0), q11 = load32(qm1 + 32), q12 = load32(qm1 + 64), q13 = load32(qm1 + 96);
                for (int c = 0; c < 4; c++) {
                    __m256i vsc01 = q2k_vsc_pair(ws[c] + h * 8, 0);
                    __m256i vsc23 = q2k_vsc_pair(ws[c] + h * 8, 4);
                    __m256i u = load32(ws[c] + 16 + h * 32);
                    __m256i wu0 = _mm256_and_si256(u, mask3);
                    __m256i wu1 = _mm256_and_si256(_mm256_srli_epi16(u, 2), mask3);
                    __m256i wu2 = _mm256_and_si256(_mm256_srli_epi16(u, 4), mask3);
                    __m256i wu3 = _mm256_and_si256(_mm256_srli_epi16(u, 6), mask3);
                    __m256i a01 = _mm256_blend_epi16(dot_vnni(wu0, q00), _mm256_slli_epi32(dot_vnni(wu1, q01), 16), 0xAA);
                    __m256i a23 = _mm256_blend_epi16(dot_vnni(wu2, q02), _mm256_slli_epi32(dot_vnni(wu3, q03), 16), 0xAA);
                    vip0[c] = _mm256_add_epi32(vip0[c], _mm256_add_epi32(_mm256_madd_epi16(a01, vsc01), _mm256_madd_epi16(a23, vsc23)));
                    __m256i b01 = _mm256_blend_epi16(dot_vnni(wu0, q10), _mm256_slli_epi32(dot_vnni(wu1, q11), 16), 0xAA);
                    __m256i b23 = _mm256_blend_epi16(dot_vnni(wu2, q12), _mm256_slli_epi32(dot_vnni(wu3, q13), 16), 0xAA);
                    vip1[c] = _mm256_add_epi32(vip1[c], _mm256_add_epi32(_mm256_madd_epi16(b01, vsc01), _mm256_madd_epi16(b23, vsc23)));
                }
            }
            float ad0 = read_f32(aq + ib * 292u), ad1 = read_f32(aq + rba + ib * 292u);
            __m256i qbs0 = load32(aq + ib * 292u + 260u), qbs1 = load32(aq + rba + ib * 292u + 260u);
            #define Q2K_M2_END(CI, A0, A1) do { \
                __m256i vim0 = _mm256_madd_epi16(wm[CI], qbs0); \
                __m256i vim1 = _mm256_madd_epi16(wm[CI], qbs1); \
                (A0) = _mm256_fmadd_ps(_mm256_set1_ps(ad0 * df[2*(CI)+0]), _mm256_cvtepi32_ps(vip0[CI]), (A0)); \
                (A0) = _mm256_fnmadd_ps(_mm256_set1_ps(ad0 * df[2*(CI)+1]), _mm256_cvtepi32_ps(vim0), (A0)); \
                (A1) = _mm256_fmadd_ps(_mm256_set1_ps(ad1 * df[2*(CI)+0]), _mm256_cvtepi32_ps(vip1[CI]), (A1)); \
                (A1) = _mm256_fnmadd_ps(_mm256_set1_ps(ad1 * df[2*(CI)+1]), _mm256_cvtepi32_ps(vim1), (A1)); \
            } while (0)
            Q2K_M2_END(0, acc00, acc10); Q2K_M2_END(1, acc01, acc11);
            Q2K_M2_END(2, acc02, acc12); Q2K_M2_END(3, acc03, acc13);
            #undef Q2K_M2_END
        }
        _mm_storeu_ps(&C[0 * ldc], hsum4_ps_128(acc00, acc01, acc02, acc03));
        _mm_storeu_ps(&C[1 * ldc], hsum4_ps_128(acc10, acc11, acc12, acc13));
        return;
    }
    __m256 acc[4][4];
    for (size_t m = 0; m < M; m++)
        for (int c = 0; c < 4; c++) acc[m][c] = _mm256_setzero_ps();

    for (size_t ib = 0; ib < nb; ib++, w0 += 84, w1 += 84, w2 += 84, w3 += 84) {
        const uint8_t *ws[4] = { w0, w1, w2, w3 };
        float df[8];
        _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
            (int)read32(w0 + 80), (int)read32(w1 + 80), (int)read32(w2 + 80), (int)read32(w3 + 80))));
        __m256i wm[4];
        for (int c = 0; c < 4; c++) {
            wm[c] = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i *)ws[c]), 4), m15));
        }
        __m256i vip[4][4];
        for (size_t m = 0; m < M; m++)
            for (int c = 0; c < 4; c++) vip[m][c] = _mm256_setzero_si256();

        for (int h = 0; h < 2; h++) {
            for (int c = 0; c < 4; c++) {
                __m256i vsc01 = q2k_vsc_pair(ws[c] + h * 8, 0);
                __m256i vsc23 = q2k_vsc_pair(ws[c] + h * 8, 4);
                __m256i u = load32(ws[c] + 16 + h * 32);
                __m256i wu0 = _mm256_and_si256(u, mask3);
                __m256i wu1 = _mm256_and_si256(_mm256_srli_epi16(u, 2), mask3);
                __m256i wu2 = _mm256_and_si256(_mm256_srli_epi16(u, 4), mask3);
                __m256i wu3 = _mm256_and_si256(_mm256_srli_epi16(u, 6), mask3);
                for (size_t m = 0; m < M; m++) {
                    const uint8_t *qm = aq + m * rba + ib * 292u + 4u + 128u * (size_t)h;
                    __m256i p0 = dot_vnni(wu0, load32(qm +  0)), p1 = dot_vnni(wu1, load32(qm + 32));
                    __m256i p2 = dot_vnni(wu2, load32(qm + 64)), p3 = dot_vnni(wu3, load32(qm + 96));
                    __m256i pk01 = _mm256_blend_epi16(p0, _mm256_slli_epi32(p1, 16), 0xAA);
                    __m256i pk23 = _mm256_blend_epi16(p2, _mm256_slli_epi32(p3, 16), 0xAA);
                    vip[m][c] = _mm256_add_epi32(vip[m][c],
                                _mm256_add_epi32(_mm256_madd_epi16(pk01, vsc01),
                                                 _mm256_madd_epi16(pk23, vsc23)));
                }
            }
        }
        for (size_t m = 0; m < M; m++) {
            float ad = read_f32(aq + m * rba + ib * 292u);
            __m256i qbs = load32(aq + m * rba + ib * 292u + 260u);
            for (int c = 0; c < 4; c++) {
                __m256i vim = _mm256_madd_epi16(wm[c], qbs);
                acc[m][c] = _mm256_fmadd_ps(_mm256_set1_ps(ad * df[2*c+0]), _mm256_cvtepi32_ps(vip[m][c]), acc[m][c]);
                acc[m][c] = _mm256_fnmadd_ps(_mm256_set1_ps(ad * df[2*c+1]), _mm256_cvtepi32_ps(vim), acc[m][c]);
            }
        }
    }
    for (size_t m = 0; m < M; m++) {
        _mm_storeu_ps(&C[m * ldc], hsum4_ps_128(acc[m][0], acc[m][1], acc[m][2], acc[m][3]));
    }
}

static inline void q4k_unpack_sm64(const uint8_t *sc, uint32_t *s_lo, uint32_t *s_hi, uint64_t *m64) {
    uint32_t u0 = read32(sc + 0), u1 = read32(sc + 4), u2 = read32(sc + 8);
    *s_lo = u0 & 0x3f3f3f3fu;
    *s_hi = (u2 & 0x0f0f0f0fu) | ((u0 >> 2) & 0x30303030u);
    *m64  = (uint64_t)(u1 & 0x3f3f3f3fu) |
            ((uint64_t)(((u2 >> 4) & 0x0f0f0f0fu) | ((u1 >> 2) & 0x30303030u)) << 32);
}

static AVX2_ATTR inline __m256i q4k_vsc01(uint32_t s4) {
    return _mm256_set1_epi32((int)((s4 & 0xffu) | ((s4 & 0xff00u) << 8)));
}

static AVX2_ATTR inline __m256i q4k_vsc23(uint32_t s4) {
    s4 >>= 16;
    return _mm256_set1_epi32((int)((s4 & 0xffu) | ((s4 & 0xff00u) << 8)));
}

static VNNI_ATTR void q4k_quad_vnni_fast(const uint8_t *w0, const uint8_t *w1,
                                         const uint8_t *w2, const uint8_t *w3,
                                         const uint8_t *q, size_t nb, float *out4) {
    const __m256i mask15 = _mm256_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (size_t ib = 0; ib < nb; ib++, w0 += 144, w1 += 144, w2 += 144, w3 += 144, q += 292) {
        uint32_t slo0, shi0, slo1, shi1, slo2, shi2, slo3, shi3;
        uint64_t mn0, mn1, mn2, mn3;
        q4k_unpack_sm64(w0 + 4, &slo0, &shi0, &mn0);
        q4k_unpack_sm64(w1 + 4, &slo1, &shi1, &mn1);
        q4k_unpack_sm64(w2 + 4, &slo2, &shi2, &mn2);
        q4k_unpack_sm64(w3 + 4, &slo3, &shi3, &mn3);

        __m256i vip0 = _mm256_setzero_si256(), vip1 = _mm256_setzero_si256();
        __m256i vip2 = _mm256_setzero_si256(), vip3 = _mm256_setzero_si256();
        for (int half = 0; half < 2; half++) {
            __m256i qv0 = load32(q + 4 + 128 * half +  0), qv1 = load32(q + 4 + 128 * half + 32);
            __m256i qv2 = load32(q + 4 + 128 * half + 64), qv3 = load32(q + 4 + 128 * half + 96);
            uint32_t s0 = half ? shi0 : slo0, s1 = half ? shi1 : slo1;
            uint32_t s2 = half ? shi2 : slo2, s3 = half ? shi3 : slo3;
            #define Q4K_QF_HALF(W, S4, VIP) do { \
                __m256i pk0_ = load32((W) + 16 + 64 * half +  0); \
                __m256i pk1_ = load32((W) + 16 + 64 * half + 32); \
                __m256i p0_ = dot_vnni(_mm256_and_si256(pk0_, mask15), qv0); \
                __m256i p1_ = dot_vnni(_mm256_and_si256(_mm256_srli_epi16(pk0_, 4), mask15), qv1); \
                __m256i p2_ = dot_vnni(_mm256_and_si256(pk1_, mask15), qv2); \
                __m256i p3_ = dot_vnni(_mm256_and_si256(_mm256_srli_epi16(pk1_, 4), mask15), qv3); \
                __m256i pk01_ = _mm256_blend_epi16(p0_, _mm256_slli_epi32(p1_, 16), 0xAA); \
                __m256i pk23_ = _mm256_blend_epi16(p2_, _mm256_slli_epi32(p3_, 16), 0xAA); \
                (VIP) = _mm256_add_epi32((VIP), _mm256_add_epi32( \
                    _mm256_madd_epi16(pk01_, q4k_vsc01(S4)), \
                    _mm256_madd_epi16(pk23_, q4k_vsc23(S4)))); \
            } while (0)
            Q4K_QF_HALF(w0, s0, vip0); Q4K_QF_HALF(w1, s1, vip1);
            Q4K_QF_HALF(w2, s2, vip2); Q4K_QF_HALF(w3, s3, vip3);
            #undef Q4K_QF_HALF
        }
        float ad = read_f32(q);
        __m256i qbs32 = _mm256_madd_epi16(load32(q + 260), ones16);
        __m128i qbs16 = _mm_packs_epi32(_mm256_castsi256_si128(qbs32), _mm256_extracti128_si256(qbs32, 1));
        float df[8];
        _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
            (int)read32(w0), (int)read32(w1), (int)read32(w2), (int)read32(w3))));
        #define Q4K_QF_END(MN, IDX, VIP, ACC) do { \
            __m128i vmn16_ = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)(MN))); \
            __m256i vim256_ = _mm256_zextsi128_si256(_mm_madd_epi16(vmn16_, qbs16)); \
            (ACC) = _mm256_fmadd_ps(_mm256_set1_ps(ad * df[2*(IDX)+0]), _mm256_cvtepi32_ps(VIP), (ACC)); \
            (ACC) = _mm256_fnmadd_ps(_mm256_set1_ps(ad * df[2*(IDX)+1]), _mm256_cvtepi32_ps(vim256_), (ACC)); \
        } while (0)
        Q4K_QF_END(mn0, 0, vip0, acc0); Q4K_QF_END(mn1, 1, vip1, acc1);
        Q4K_QF_END(mn2, 2, vip2, acc2); Q4K_QF_END(mn3, 3, vip3, acc3);
        #undef Q4K_QF_END
    }
    _mm_storeu_ps(out4, hsum4_ps_128(acc0, acc1, acc2, acc3));
}

static VNNI_ATTR void q4k_mx4_vnni_fast(const uint8_t *aq, size_t rba, size_t M,
                                        const uint8_t *w0, const uint8_t *w1,
                                        const uint8_t *w2, const uint8_t *w3,
                                        size_t nb, float *C, size_t ldc) {
    if (M == 1u) { q4k_quad_vnni_fast(w0, w1, w2, w3, aq, nb, C); return; }
    const __m256i mask15 = _mm256_set1_epi8(15);
    const __m256i ones16 = _mm256_set1_epi16(1);
    if (M == 2u) {
        __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
        __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
        __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
        __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
        for (size_t ib = 0; ib < nb; ib++, w0 += 144, w1 += 144, w2 += 144, w3 += 144) {
            const uint8_t *ws[4] = { w0, w1, w2, w3 };
            float df[8];
            _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
                (int)read32(w0), (int)read32(w1), (int)read32(w2), (int)read32(w3))));
            uint32_t slo[4], shi[4];
            uint64_t mn64[4];
            for (int c = 0; c < 4; c++) q4k_unpack_sm64(ws[c] + 4, &slo[c], &shi[c], &mn64[c]);
            __m256i vip0[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            __m256i vip1[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            for (int half = 0; half < 2; half++) {
                const uint8_t *qm0 = aq + ib * 292u + 4u + 128u * (size_t)half;
                const uint8_t *qm1 = qm0 + rba;
                __m256i q00 = load32(qm0 + 0), q01 = load32(qm0 + 32), q02 = load32(qm0 + 64), q03 = load32(qm0 + 96);
                __m256i q10 = load32(qm1 + 0), q11 = load32(qm1 + 32), q12 = load32(qm1 + 64), q13 = load32(qm1 + 96);
                for (int c = 0; c < 4; c++) {
                    uint32_t s4 = half ? shi[c] : slo[c];
                    __m256i vsc01 = q4k_vsc01(s4), vsc23 = q4k_vsc23(s4);
                    __m256i pk0 = load32(ws[c] + 16 + 64 * half +  0);
                    __m256i pk1 = load32(ws[c] + 16 + 64 * half + 32);
                    __m256i u0 = _mm256_and_si256(pk0, mask15);
                    __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask15);
                    __m256i u2 = _mm256_and_si256(pk1, mask15);
                    __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask15);
                    __m256i a01 = _mm256_blend_epi16(dot_vnni(u0, q00), _mm256_slli_epi32(dot_vnni(u1, q01), 16), 0xAA);
                    __m256i a23 = _mm256_blend_epi16(dot_vnni(u2, q02), _mm256_slli_epi32(dot_vnni(u3, q03), 16), 0xAA);
                    vip0[c] = _mm256_add_epi32(vip0[c], _mm256_add_epi32(_mm256_madd_epi16(a01, vsc01), _mm256_madd_epi16(a23, vsc23)));
                    __m256i b01 = _mm256_blend_epi16(dot_vnni(u0, q10), _mm256_slli_epi32(dot_vnni(u1, q11), 16), 0xAA);
                    __m256i b23 = _mm256_blend_epi16(dot_vnni(u2, q12), _mm256_slli_epi32(dot_vnni(u3, q13), 16), 0xAA);
                    vip1[c] = _mm256_add_epi32(vip1[c], _mm256_add_epi32(_mm256_madd_epi16(b01, vsc01), _mm256_madd_epi16(b23, vsc23)));
                }
            }
            float ad0 = read_f32(aq + ib * 292u), ad1 = read_f32(aq + rba + ib * 292u);
            __m256i qbs32_0 = _mm256_madd_epi16(load32(aq + ib * 292u + 260u), ones16);
            __m128i qbs16_0 = _mm_packs_epi32(_mm256_castsi256_si128(qbs32_0), _mm256_extracti128_si256(qbs32_0, 1));
            __m256i qbs32_1 = _mm256_madd_epi16(load32(aq + rba + ib * 292u + 260u), ones16);
            __m128i qbs16_1 = _mm_packs_epi32(_mm256_castsi256_si128(qbs32_1), _mm256_extracti128_si256(qbs32_1, 1));
            #define Q4K_M2_END(CI, A0, A1) do { \
                __m128i vmn16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mn64[CI])); \
                __m256i vim0 = _mm256_zextsi128_si256(_mm_madd_epi16(vmn16, qbs16_0)); \
                __m256i vim1 = _mm256_zextsi128_si256(_mm_madd_epi16(vmn16, qbs16_1)); \
                (A0) = _mm256_fmadd_ps(_mm256_set1_ps(ad0 * df[2*(CI)+0]), _mm256_cvtepi32_ps(vip0[CI]), (A0)); \
                (A0) = _mm256_fnmadd_ps(_mm256_set1_ps(ad0 * df[2*(CI)+1]), _mm256_cvtepi32_ps(vim0), (A0)); \
                (A1) = _mm256_fmadd_ps(_mm256_set1_ps(ad1 * df[2*(CI)+0]), _mm256_cvtepi32_ps(vip1[CI]), (A1)); \
                (A1) = _mm256_fnmadd_ps(_mm256_set1_ps(ad1 * df[2*(CI)+1]), _mm256_cvtepi32_ps(vim1), (A1)); \
            } while (0)
            Q4K_M2_END(0, acc00, acc10); Q4K_M2_END(1, acc01, acc11);
            Q4K_M2_END(2, acc02, acc12); Q4K_M2_END(3, acc03, acc13);
            #undef Q4K_M2_END
        }
        _mm_storeu_ps(&C[0 * ldc], hsum4_ps_128(acc00, acc01, acc02, acc03));
        _mm_storeu_ps(&C[1 * ldc], hsum4_ps_128(acc10, acc11, acc12, acc13));
        return;
    }
    __m256 acc[4][4];
    for (size_t m = 0; m < M; m++)
        for (int c = 0; c < 4; c++) acc[m][c] = _mm256_setzero_ps();

    for (size_t ib = 0; ib < nb; ib++, w0 += 144, w1 += 144, w2 += 144, w3 += 144) {
        const uint8_t *ws[4] = { w0, w1, w2, w3 };
        float df[8];
        _mm256_storeu_ps(df, _mm256_cvtph_ps(_mm_setr_epi32(
            (int)read32(w0), (int)read32(w1), (int)read32(w2), (int)read32(w3))));
        uint32_t slo[4], shi[4];
        uint64_t mn64[4];
        for (int c = 0; c < 4; c++) q4k_unpack_sm64(ws[c] + 4, &slo[c], &shi[c], &mn64[c]);
        __m256i vip[4][4];
        for (size_t m = 0; m < M; m++)
            for (int c = 0; c < 4; c++) vip[m][c] = _mm256_setzero_si256();

        for (int half = 0; half < 2; half++) {
            for (int c = 0; c < 4; c++) {
                uint32_t s4 = half ? shi[c] : slo[c];
                __m256i vsc01 = q4k_vsc01(s4);
                __m256i vsc23 = q4k_vsc23(s4);
                __m256i pk0 = load32(ws[c] + 16 + 64 * half +  0);
                __m256i pk1 = load32(ws[c] + 16 + 64 * half + 32);
                __m256i u0 = _mm256_and_si256(pk0, mask15);
                __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(pk0, 4), mask15);
                __m256i u2 = _mm256_and_si256(pk1, mask15);
                __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(pk1, 4), mask15);
                for (size_t m = 0; m < M; m++) {
                    const uint8_t *qm = aq + m * rba + ib * 292u + 4u + 128u * (size_t)half;
                    __m256i p0 = dot_vnni(u0, load32(qm +  0)), p1 = dot_vnni(u1, load32(qm + 32));
                    __m256i p2 = dot_vnni(u2, load32(qm + 64)), p3 = dot_vnni(u3, load32(qm + 96));
                    __m256i pk01 = _mm256_blend_epi16(p0, _mm256_slli_epi32(p1, 16), 0xAA);
                    __m256i pk23 = _mm256_blend_epi16(p2, _mm256_slli_epi32(p3, 16), 0xAA);
                    vip[m][c] = _mm256_add_epi32(vip[m][c],
                                _mm256_add_epi32(_mm256_madd_epi16(pk01, vsc01),
                                                 _mm256_madd_epi16(pk23, vsc23)));
                }
            }
        }
        for (size_t m = 0; m < M; m++) {
            float ad = read_f32(aq + m * rba + ib * 292u);
            __m256i qbs32 = _mm256_madd_epi16(load32(aq + m * rba + ib * 292u + 260u), ones16);
            __m128i qbs16 = _mm_packs_epi32(_mm256_castsi256_si128(qbs32), _mm256_extracti128_si256(qbs32, 1));
            for (int c = 0; c < 4; c++) {
                __m128i vmn16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mn64[c]));
                __m256i vim256 = _mm256_zextsi128_si256(_mm_madd_epi16(vmn16, qbs16));
                acc[m][c] = _mm256_fmadd_ps(_mm256_set1_ps(ad * df[2*c+0]), _mm256_cvtepi32_ps(vip[m][c]), acc[m][c]);
                acc[m][c] = _mm256_fnmadd_ps(_mm256_set1_ps(ad * df[2*c+1]), _mm256_cvtepi32_ps(vim256), acc[m][c]);
            }
        }
    }
    for (size_t m = 0; m < M; m++) {
        _mm_storeu_ps(&C[m * ldc], hsum4_ps_128(acc[m][0], acc[m][1], acc[m][2], acc[m][3]));
    }
}

static const qwen4_x86_kernels avx2_kernels = {
    "avx2", 1, 1, 1,
    q8_avx2, q2k_avx2, q4k_avx2,
    q2k_pair_avx2, q4k_pair_avx2, q2k_quad_avx2, q4k_quad_avx2,
    q2k_mx1_avx2, q4k_mx1_avx2, NULL, NULL,
    q8_prep_avx2, q8_mx2_avx2, q8_mx4_avx2, q8_mx8_avx2, NULL, NULL, NULL, NULL, NULL,
    q2h_pair_avx2, q2h_quad_avx2, NULL, NULL, bf16_mm_avx2, f16_mm_avx2, NULL, NULL, NULL, NULL, NULL, q8_quant_avx2, q8k_quant_avx2,
    NULL, NULL
};
static const qwen4_x86_kernels vnni_kernels = {
    "avx-vnni", 1, 1, 1,
    q8_vnni, q2k_vnni, q4k_vnni,
    q2k_pair_vnni, q4k_pair_vnni, q2k_quad_vnni, q4k_quad_vnni,
    q2k_mx1_vnni, q4k_mx1_vnni, NULL, NULL,
    q8_prep_avx2, q8_mx2_vnni, q8_mx4_vnni, q8_mx8_vnni, q8_pack8_avx2, q8_pack8x8_vnni, q8_pack8x4_vnni, q8_pack4_avx2, q8_pack4x8_vnni,
    q2h_pair_vnni, q2h_quad_vnni, NULL, NULL, bf16_mm_avx2, f16_mm_avx2, NULL, NULL, NULL, NULL, NULL, q8_quant_avx2, q8k_quant_avx2,
    NULL, NULL
};
static const qwen4_x86_kernels avx2_fast_kernels = {
    "avx2", 1, 1, 1,
    q8_avx2, q2k_avx2, q4k_avx2,
    q2k_pair_avx2, q4k_pair_avx2, q2k_quad_avx2, q4k_quad_avx2,
    q2k_mx1_avx2, q4k_mx1_avx2, NULL, NULL,
    q8_prep_avx2, q8_mx2_avx2, q8_mx4_avx2, q8_mx8_avx2, NULL, NULL, NULL, NULL, NULL,
    q2h_pair_avx2, q2h_quad_avx2, NULL, NULL, bf16_mm_avx2, f16_mm_avx2, f32_mm_avx2, NULL, NULL, NULL, NULL, q8_quant_avx2, q8k_quant_avx2,
    silu_vec_avx2, sigmoid_vec_avx2
};
static const qwen4_x86_kernels vnni_fast_kernels = {
    "avx-vnni", 1, 1, 1,
    q8_vnni, q2k_vnni, q4k_vnni,
    q2k_pair_vnni, q4k_pair_vnni, q2k_quad_vnni, q4k_quad_vnni,
    q2k_mx1_vnni, q4k_mx1_vnni, q2k_mx4_vnni_fast, q4k_mx4_vnni_fast,
    q8_prep_avx2, q8_mx2_vnni, q8_mx4_vnni, q8_mx8_vnni, q8_pack8_avx2, q8_pack8x8_vnni, q8_pack8x4_vnni, q8_pack4_avx2, q8_pack4x8_vnni,
    q2h_pair_vnni, q2h_quad_vnni, q2h_oct_vnni, q2h_mx4_vnni, bf16_mm_avx2, f16_mm_avx2, f32_mm_avx2, q2k_mm_vnni_fast, q4k_mm_vnni_fast, q2k_mm_dual_vnni_fast, q4k_mm_dual_vnni_fast, q8_quant_avx2, q8k_quant_avx2,
    silu_vec_avx2, sigmoid_vec_avx2
};
static const qwen4_x86_kernels scalar_kernels = { .name = "scalar" };
static const qwen4_x86_kernels *chosen = &scalar_kernels;
static const qwen4_x86_kernels *chosen_fast = &scalar_kernels;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void select_kernels(void) {
    const char *mode = getenv("QWEN4_X86_SIMD");
    if ((mode && strcmp(mode, "auto") && strcmp(mode, "avx-vnni") && strcmp(mode, "avx2")) ||
        !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("f16c") ||
        !__builtin_cpu_supports("fma")) return;
    unsigned int eax, ebx, ecx, edx;
    const int has_vnni = __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) && (eax & (1u << 4));
    if (!mode || !strcmp(mode, "auto") || !strcmp(mode, "avx-vnni")) {
        if (has_vnni) { chosen = &vnni_kernels; chosen_fast = &vnni_fast_kernels; return; }
    }
    if (!mode || strcmp(mode, "avx-vnni")) { chosen = &avx2_kernels; chosen_fast = &avx2_fast_kernels; }
}

const qwen4_x86_kernels *qwen4_x86_get_kernels(void) {
    pthread_once(&once, select_kernels);
    if (qwen4_compact_hc_enabled())
        return chosen_fast;
    return chosen;
}
#endif
