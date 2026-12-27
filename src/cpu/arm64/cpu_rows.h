/* Private arm64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    if (qwen4_compact_hc_enabled() && (N & 3u) == 0u && (K & 3u) == 0u) {
        return cix_f32_mm_neon(A, B, C, M, N, K);
    }
    return 1;
}

static inline float cpu_dot_f32(const float *arow, const float *brow, size_t K) {
#ifdef __ARM_FEATURE_SVE
    svfloat32_t acc = svdup_f32(0.0f);
    for (size_t k = 0; k < K; k += svcntw()) {
        svbool_t p = svwhilelt_b32((uint64_t)k, (uint64_t)K);
        svfloat32_t av = svld1_f32(p, arow + k);
        svfloat32_t bv = svld1_f32(p, brow + k);
        acc = svmla_f32_x(p, acc, av, bv);
    }
    return svaddv_f32(svptrue_b32(), acc);
#else
    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) sum += arow[k] * brow[k];
    return sum;
#endif
}

static inline int cpu_quant_q8(const float *arow, uint8_t *qrow, size_t K) {
    size_t nb = K / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *x = arow + b * 32;
        float32x4_t s0 = vld1q_f32(x + 0), s1 = vld1q_f32(x + 4);
        float32x4_t s2 = vld1q_f32(x + 8), s3 = vld1q_f32(x + 12);
        float32x4_t s4 = vld1q_f32(x + 16), s5 = vld1q_f32(x + 20);
        float32x4_t s6 = vld1q_f32(x + 24), s7 = vld1q_f32(x + 28);
        float32x4_t m0 =
            vmaxq_f32(vmaxq_f32(vabsq_f32(s0), vabsq_f32(s1)), vmaxq_f32(vabsq_f32(s2), vabsq_f32(s3)));
        float32x4_t m1 =
            vmaxq_f32(vmaxq_f32(vabsq_f32(s4), vabsq_f32(s5)), vmaxq_f32(vabsq_f32(s6), vabsq_f32(s7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_f16_fast(d);
        memcpy(qrow + b * 34, &dh, 2);
        int8_t *qs = (int8_t *)(qrow + b * 34 + 2);
        int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s0, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s1, id))));
        int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s2, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s3, id))));
        int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s4, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s5, id))));
        int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s6, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s7, id))));
        vst1q_s8(qs, vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
        vst1q_s8(qs + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
    }
    return 1;
}

static inline int cpu_quant_q8k(const float *x, uint8_t *out, size_t K) {
    if (qwen4_compact_hc_enabled()) {
        for (size_t b = 0; b < K / 256u; b++) {
            const float *in = x + b * 256u;
            uint8_t *blk = out + b * 292u;
            float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
            float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
            for (int j = 0; j < 256; j += 16) {
                m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(in + j + 0)));
                m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(in + j + 4)));
                m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(in + j + 8)));
                m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(in + j + 12)));
            }
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            if (amax == 0.0f) {
                memset(blk, 0, 292u);
                continue;
            }
            /* Preserve exact first-occurrence tie-break of `if (fabsf(in[j]) > amax)` */
            float vmax = 0.0f;
            float32x4_t vamax = vdupq_n_f32(amax);
            for (int j = 0; j < 256; j += 4) {
                uint32x4_t eq = vceqq_f32(vabsq_f32(vld1q_f32(in + j)), vamax);
                if (vmaxvq_u32(eq) != 0u) {
                    for (int l = 0; l < 4; l++) {
                        if (fabsf(in[j + l]) == amax) {
                            vmax = in[j + l];
                            break;
                        }
                    }
                    break;
                }
            }
            float iscale = -127.0f / vmax;
            float d = 1.0f / iscale;
            memcpy(blk, &d, 4u);
            int8_t *qs = (int8_t *)(blk + 4u);
            int16_t *bsums = (int16_t *)(blk + 260u);
            float32x4_t vis = vdupq_n_f32(iscale);
            for (int g = 0; g < 16; g++) {
                const float *p = in + g * 16;
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 0), vis));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 4), vis));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 8), vis));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vis));
                int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                int8x16_t b8 = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
                vst1q_s8(qs + g * 16, b8);
                bsums[g] = vaddlvq_s8(b8);
            }
        }
        return 1;
    }
    return 0;
}

static inline int cpu_q2k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        *out = q2k_q8k_dot_sve128(a, b, nb);
        return 1;
    }
#endif
    return 0;
}

static inline int cpu_q4k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        *out = q4k_q8k_dot_sve128(a, b, nb);
        return 1;
    }
#endif
    return 0;
}

static inline int cpu_q8_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        *out = q8_0_q8_0_dot_sve128(a, b, nb);
        return 1;
    }
#endif
    return 0;
}
