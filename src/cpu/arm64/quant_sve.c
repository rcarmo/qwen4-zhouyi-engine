#include "quant.h"
#include "quant_sve.h"

#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint16_t sve_rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

float q2k_q8k_dot_sve128(const uint8_t *q2_all, const uint8_t *q8_all, size_t nb) {
    if (svcntb() != 16) return -1.0f;
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svint32_t vzero = svdup_n_s32(0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    svfloat32_t acc = svdup_n_f32(0.0f);
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q2_all + i * 84;
        const uint8_t *y = q8_all + i * 292;
        float yd; memcpy(&yd, y, 4);
        float xd = f16_to_f32_fast(sve_rd16(x + 80));
        float xm = f16_to_f32_fast(sve_rd16(x + 82));
        svfloat32_t db = svdup_n_f32(yd * xd);
        svfloat32_t dmb = svdup_n_f32(-yd * xm);
        const uint8_t *sc = x;
        const int16_t *bs = (const int16_t *) (y + 260);

        svuint32_t sm = svld1ub_u32(p32, sc);
        svint32_t min1 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, sm, 4));
        sm = svld1ub_u32(p32, sc + 4);
        svint32_t min2 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, sm, 4));
        svint32_t bs1 = svld1sh_s32(p32, bs), bs2 = svld1sh_s32(p32, bs + 4);
        svint32_t s0 = svadd_s32_x(p32, svmul_s32_x(p32, min1, bs1), svmul_s32_x(p32, min2, bs2));
        sm = svld1ub_u32(p32, sc + 8);
        svint32_t min3 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, sm, 4));
        sm = svld1ub_u32(p32, sc + 12);
        svint32_t min4 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, sm, 4));
        bs1 = svld1sh_s32(p32, bs + 8); bs2 = svld1sh_s32(p32, bs + 12);
        svint32_t s1 = svadd_s32_x(p32, svmul_s32_x(p32, min3, bs1), svmul_s32_x(p32, min4, bs2));
        acc = svmla_f32_m(p32, acc, svcvt_f32_s32_x(p32, svadd_s32_x(p32, s0, s1)), dmb);

        const uint8_t *q2 = x + 16;
        const int8_t *q8 = (const int8_t *) (y + 4);
        svint32_t sum0 = svdup_n_s32(0), sum1 = svdup_n_s32(0);
        svint32_t sum2 = svdup_n_s32(0), sum3 = svdup_n_s32(0);
        for (int half = 0; half < 2; half++) {
            const uint8_t *hsc = sc + half * 8;
            svuint8_t bits0 = svld1_u8(p8, q2);
            svuint8_t bits1 = svld1_u8(p8, q2 + 16);

            svint8_t u0 = svreinterpret_s8_u8(svand_u8_x(p8, bits0, m3s));
            svint8_t u1 = svreinterpret_s8_u8(svand_u8_x(p8, bits1, m3s));
            svint8_t u2 = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, bits0, 2), m3s));
            svint8_t u3 = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, bits1, 2), m3s));
            sum0 = svmla_n_s32_x(p32, sum0, svdot_s32(vzero, u0, svld1_s8(p8, q8 +   0)), (int32_t)(hsc[0] & 0xF));
            sum1 = svmla_n_s32_x(p32, sum1, svdot_s32(vzero, u1, svld1_s8(p8, q8 +  16)), (int32_t)(hsc[1] & 0xF));
            sum2 = svmla_n_s32_x(p32, sum2, svdot_s32(vzero, u2, svld1_s8(p8, q8 +  32)), (int32_t)(hsc[2] & 0xF));
            sum3 = svmla_n_s32_x(p32, sum3, svdot_s32(vzero, u3, svld1_s8(p8, q8 +  48)), (int32_t)(hsc[3] & 0xF));

            svint8_t u4 = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, bits0, 4), m3s));
            svint8_t u5 = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, bits1, 4), m3s));
            svint8_t u6 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, bits0, 6));
            svint8_t u7 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, bits1, 6));
            sum0 = svmla_n_s32_x(p32, sum0, svdot_s32(vzero, u4, svld1_s8(p8, q8 +  64)), (int32_t)(hsc[4] & 0xF));
            sum1 = svmla_n_s32_x(p32, sum1, svdot_s32(vzero, u5, svld1_s8(p8, q8 +  80)), (int32_t)(hsc[5] & 0xF));
            sum2 = svmla_n_s32_x(p32, sum2, svdot_s32(vzero, u6, svld1_s8(p8, q8 +  96)), (int32_t)(hsc[6] & 0xF));
            sum3 = svmla_n_s32_x(p32, sum3, svdot_s32(vzero, u7, svld1_s8(p8, q8 + 112)), (int32_t)(hsc[7] & 0xF));

            q8 += 128;
            q2 += 32;
        }
        svint32_t sumi = svadd_s32_x(p32, svadd_s32_x(p32, sum0, sum1), svadd_s32_x(p32, sum2, sum3));
        acc = svmla_f32_m(p32, acc, svcvt_f32_s32_x(p32, sumi), db);
    }
    return svaddv_f32(p32, acc);
}

/* 1x4 `Q2_K` dot (`M == 1`): loads `A_q8k` ONCE across 4 weight rows (`w0..w3`) with pre-scaled
 * `0..45` uint8 crumbs (`SDOT` without inner scale multiplies)! */
void q2k_q8k_dot_quad_sve128(const uint8_t *w0, const uint8_t *w1,
                             const uint8_t *w2, const uint8_t *w3,
                             const uint8_t *q8_all, size_t nb, float out4[4]) {
    const uint8x16_t m3s = vdupq_n_u8(0x03u);
    const int32x4_t  z0  = vdupq_n_s32(0);
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
    float ms_acc0 = 0.0f, ms_acc1 = 0.0f, ms_acc2 = 0.0f, ms_acc3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x0 = w0 + i * 84u, *x1 = w1 + i * 84u;
        const uint8_t *x2 = w2 + i * 84u, *x3 = w3 + i * 84u;
        const uint8_t *y  = q8_all + i * 292u;
        float yd; memcpy(&yd, y, 4u);
        int16x8_t bs_lo = vld1q_s16((const int16_t *)(y + 260u));
        int16x8_t bs_hi = vld1q_s16((const int16_t *)(y + 276u));

#define Q2K_QUAD_MIN(XPTR, MSACC) do { \
            uint8x16_t scv = vld1q_u8(XPTR); \
            int16x8_t ml = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(scv, 4)))); \
            int16x8_t mh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(scv, 4)))); \
            int32_t mdot = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs_lo), vget_low_s16(ml)), \
                                                          vmull_s16(vget_high_s16(bs_lo), vget_high_s16(ml))), \
                                                vaddq_s32(vmull_s16(vget_low_s16(bs_hi), vget_low_s16(mh)), \
                                                          vmull_s16(vget_high_s16(bs_hi), vget_high_s16(mh))))); \
            (MSACC) -= yd * f16_to_f32_fast(sve_rd16((XPTR) + 82u)) * (float) mdot; \
        } while (0)
        Q2K_QUAD_MIN(x0, ms_acc0); Q2K_QUAD_MIN(x1, ms_acc1);
        Q2K_QUAD_MIN(x2, ms_acc2); Q2K_QUAD_MIN(x3, ms_acc3);
#undef Q2K_QUAD_MIN

        int32x4_t s0 = z0, s1 = z0, s2 = z0, s3 = z0;
        const int8_t *q8 = (const int8_t *)(y + 4u);
        for (int half = 0; half < 2; half++) {
            int8x16_t a0 = vld1q_s8(q8 +   0), a1 = vld1q_s8(q8 +  16);
            int8x16_t a2 = vld1q_s8(q8 +  32), a3 = vld1q_s8(q8 +  48);
            int8x16_t a4 = vld1q_s8(q8 +  64), a5 = vld1q_s8(q8 +  80);
            int8x16_t a6 = vld1q_s8(q8 +  96), a7 = vld1q_s8(q8 + 112);

#define Q2K_QUAD_HALF(XPTR, SACC) do { \
                const uint8_t *sc = (XPTR) + half * 8; \
                const uint8_t *q2 = (XPTR) + 16 + half * 32; \
                uint8x16_t b0 = vld1q_u8(q2 + 0), b1 = vld1q_u8(q2 + 16); \
                (SACC) = vdotq_s32((SACC), a0, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(b0, m3s),               vdupq_n_u8((uint8_t)(sc[0] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a1, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(b1, m3s),               vdupq_n_u8((uint8_t)(sc[1] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a2, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(b0, 2), m3s), vdupq_n_u8((uint8_t)(sc[2] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a3, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(b1, 2), m3s), vdupq_n_u8((uint8_t)(sc[3] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a4, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(b0, 4), m3s), vdupq_n_u8((uint8_t)(sc[4] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a5, vreinterpretq_s8_u8(vmulq_u8(vandq_u8(vshrq_n_u8(b1, 4), m3s), vdupq_n_u8((uint8_t)(sc[5] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a6, vreinterpretq_s8_u8(vmulq_u8(vshrq_n_u8(b0, 6),               vdupq_n_u8((uint8_t)(sc[6] & 0x0Fu))))); \
                (SACC) = vdotq_s32((SACC), a7, vreinterpretq_s8_u8(vmulq_u8(vshrq_n_u8(b1, 6),               vdupq_n_u8((uint8_t)(sc[7] & 0x0Fu))))); \
            } while (0)
            Q2K_QUAD_HALF(x0, s0); Q2K_QUAD_HALF(x1, s1);
            Q2K_QUAD_HALF(x2, s2); Q2K_QUAD_HALF(x3, s3);
#undef Q2K_QUAD_HALF
            q8 += 128;
        }
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), yd * f16_to_f32_fast(sve_rd16(x0 + 80u)));
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), yd * f16_to_f32_fast(sve_rd16(x1 + 80u)));
        acc2 = vfmaq_n_f32(acc2, vcvtq_f32_s32(s2), yd * f16_to_f32_fast(sve_rd16(x2 + 80u)));
        acc3 = vfmaq_n_f32(acc3, vcvtq_f32_s32(s3), yd * f16_to_f32_fast(sve_rd16(x3 + 80u)));
    }
    out4[0] = vaddvq_f32(acc0) + ms_acc0;
    out4[1] = vaddvq_f32(acc1) + ms_acc1;
    out4[2] = vaddvq_f32(acc2) + ms_acc2;
    out4[3] = vaddvq_f32(acc3) + ms_acc3;
}

void q2k_q8k_dot_pair_sve128(const uint8_t *q2_0_all, const uint8_t *q2_1_all,
                             const uint8_t *q8_all, size_t nb, float *out0, float *out1) {
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svint32_t vzero = svdup_n_s32(0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
    (void) m3s;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x0 = q2_0_all + i * 84;
        const uint8_t *x1 = q2_1_all + i * 84;
        const uint8_t *y  = q8_all   + i * 292;
        float yd; memcpy(&yd, y, 4);
        float xd0 = f16_to_f32_fast(sve_rd16(x0 + 80)), xm0 = f16_to_f32_fast(sve_rd16(x0 + 82));
        float xd1 = f16_to_f32_fast(sve_rd16(x1 + 80)), xm1 = f16_to_f32_fast(sve_rd16(x1 + 82));

        const int16_t *bs = (const int16_t *)(y + 260);
        svint32_t bs0 = svld1sh_s32(p32, bs + 0), bs1 = svld1sh_s32(p32, bs + 4);
        svint32_t bs2 = svld1sh_s32(p32, bs + 8), bs3 = svld1sh_s32(p32, bs + 12);

        svint32_t m00 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x0 +  0), 4));
        svint32_t m01 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x0 +  4), 4));
        svint32_t m02 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x0 +  8), 4));
        svint32_t m03 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x0 + 12), 4));
        svint32_t ms0 = svadd_s32_x(p32, svadd_s32_x(p32, svmul_s32_x(p32, m00, bs0), svmul_s32_x(p32, m01, bs1)),
                                         svadd_s32_x(p32, svmul_s32_x(p32, m02, bs2), svmul_s32_x(p32, m03, bs3)));
        acc0 = svmla_n_f32_x(p32, acc0, svcvt_f32_s32_x(p32, ms0), -yd * xm0);

        svint32_t m10 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x1 +  0), 4));
        svint32_t m11 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x1 +  4), 4));
        svint32_t m12 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x1 +  8), 4));
        svint32_t m13 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, x1 + 12), 4));
        svint32_t ms1 = svadd_s32_x(p32, svadd_s32_x(p32, svmul_s32_x(p32, m10, bs0), svmul_s32_x(p32, m11, bs1)),
                                         svadd_s32_x(p32, svmul_s32_x(p32, m12, bs2), svmul_s32_x(p32, m13, bs3)));
        acc1 = svmla_n_f32_x(p32, acc1, svcvt_f32_s32_x(p32, ms1), -yd * xm1);

        const uint8_t *q20 = x0 + 16, *q21 = x1 + 16;
        const int8_t  *q8  = (const int8_t *)(y + 4);
        svint32_t a0 = svdup_n_s32(0), b0 = svdup_n_s32(0);
        svint32_t a1 = svdup_n_s32(0), b1 = svdup_n_s32(0);

        for (int half = 0; half < 2; half++) {
            const uint8_t *sc0 = x0 + half * 8, *sc1 = x1 + half * 8;
            svuint8_t p00 = svld1_u8(p8, q20), p01 = svld1_u8(p8, q20 + 16);
            svuint8_t p10 = svld1_u8(p8, q21), p11 = svld1_u8(p8, q21 + 16);

            svint8_t z0 = svld1_s8(p8, q8 +  0), z1 = svld1_s8(p8, q8 + 16);
            svint8_t z2 = svld1_s8(p8, q8 + 32), z3 = svld1_s8(p8, q8 + 48);
            a0 = svmla_n_s32_x(p32, a0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, p00, 3)), z0), (int32_t)(sc0[0] & 0xF));
            b0 = svmla_n_s32_x(p32, b0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, p01, 3)), z1), (int32_t)(sc0[1] & 0xF));
            a1 = svmla_n_s32_x(p32, a1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, p10, 3)), z0), (int32_t)(sc1[0] & 0xF));
            b1 = svmla_n_s32_x(p32, b1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, p11, 3)), z1), (int32_t)(sc1[1] & 0xF));

            a0 = svmla_n_s32_x(p32, a0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p00, 2), 3)), z2), (int32_t)(sc0[2] & 0xF));
            b0 = svmla_n_s32_x(p32, b0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p01, 2), 3)), z3), (int32_t)(sc0[3] & 0xF));
            a1 = svmla_n_s32_x(p32, a1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p10, 2), 3)), z2), (int32_t)(sc1[2] & 0xF));
            b1 = svmla_n_s32_x(p32, b1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p11, 2), 3)), z3), (int32_t)(sc1[3] & 0xF));

            svint8_t z4 = svld1_s8(p8, q8 + 64), z5 = svld1_s8(p8, q8 +  80);
            svint8_t z6 = svld1_s8(p8, q8 + 96), z7 = svld1_s8(p8, q8 + 112);
            a0 = svmla_n_s32_x(p32, a0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p00, 4), 3)), z4), (int32_t)(sc0[4] & 0xF));
            b0 = svmla_n_s32_x(p32, b0, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p01, 4), 3)), z5), (int32_t)(sc0[5] & 0xF));
            a1 = svmla_n_s32_x(p32, a1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p10, 4), 3)), z4), (int32_t)(sc1[4] & 0xF));
            b1 = svmla_n_s32_x(p32, b1, svdot_s32(vzero, svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, p11, 4), 3)), z5), (int32_t)(sc1[5] & 0xF));

            a0 = svmla_n_s32_x(p32, a0, svdot_s32(vzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, p00, 6)), z6), (int32_t)(sc0[6] & 0xF));
            b0 = svmla_n_s32_x(p32, b0, svdot_s32(vzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, p01, 6)), z7), (int32_t)(sc0[7] & 0xF));
            a1 = svmla_n_s32_x(p32, a1, svdot_s32(vzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, p10, 6)), z6), (int32_t)(sc1[6] & 0xF));
            b1 = svmla_n_s32_x(p32, b1, svdot_s32(vzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, p11, 6)), z7), (int32_t)(sc1[7] & 0xF));

            q8 += 128;
            q20 += 32; q21 += 32;
        }
        acc0 = svmla_n_f32_x(p32, acc0, svcvt_f32_s32_x(p32, svadd_s32_x(p32, a0, b0)), yd * xd0);
        acc1 = svmla_n_f32_x(p32, acc1, svcvt_f32_s32_x(p32, svadd_s32_x(p32, a1, b1)), yd * xd1);
    }
    *out0 = svaddv_f32(p32, acc0);
    *out1 = svaddv_f32(p32, acc1);
}

void q2k_q8k_dot_4ptrs_sve128(const uint8_t *q2_all,
                              const uint8_t *r0_base, const uint8_t *r1_base,
                              const uint8_t *r2_base, const uint8_t *r3_base,
                              size_t nb, float *out4) {
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svuint32_t m4s = svdup_n_u32(0xF);
    const svint32_t vzero = svdup_n_s32(0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);
    svfloat32_t acc2 = svdup_n_f32(0.0f), acc3 = svdup_n_f32(0.0f);

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q2_all + i * 84;
        const uint8_t *y0 = r0_base + i * 292;
        const uint8_t *y1 = r1_base + i * 292;
        const uint8_t *y2 = r2_base + i * 292;
        const uint8_t *y3 = r3_base + i * 292;
        float yd0, yd1, yd2, yd3;
        memcpy(&yd0, y0, 4); memcpy(&yd1, y1, 4);
        memcpy(&yd2, y2, 4); memcpy(&yd3, y3, 4);
        float xd = f16_to_f32_fast(sve_rd16(x + 80));
        float xm = f16_to_f32_fast(sve_rd16(x + 82));

        const uint8_t *sc = x;
        svint32_t min1 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 0), 4));
        svint32_t min2 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 4), 4));
        svint32_t min3 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 8), 4));
        svint32_t min4 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 12), 4));

#define Q2_MIN_TERM(ACC, YPTR, YD) do { \
        const int16_t *bs = (const int16_t *) ((YPTR) + 260); \
        svint32_t s0 = svadd_s32_x(p32, svmul_s32_x(p32, min1, svld1sh_s32(p32, bs + 0)), \
                                        svmul_s32_x(p32, min2, svld1sh_s32(p32, bs + 4))); \
        svint32_t s1 = svadd_s32_x(p32, svmul_s32_x(p32, min3, svld1sh_s32(p32, bs + 8)), \
                                        svmul_s32_x(p32, min4, svld1sh_s32(p32, bs + 12))); \
        ACC = svmla_f32_m(p32, ACC, svcvt_f32_s32_x(p32, svadd_s32_x(p32, s0, s1)), \
                          svdup_n_f32(-(YD) * xm)); \
    } while (0)
        Q2_MIN_TERM(acc0, y0, yd0);
        Q2_MIN_TERM(acc1, y1, yd1);
        Q2_MIN_TERM(acc2, y2, yd2);
        Q2_MIN_TERM(acc3, y3, yd3);
#undef Q2_MIN_TERM

        const uint8_t *q2 = x + 16;
        const int8_t *q80 = (const int8_t *) (y0 + 4);
        const int8_t *q81 = (const int8_t *) (y1 + 4);
        const int8_t *q82 = (const int8_t *) (y2 + 4);
        const int8_t *q83 = (const int8_t *) (y3 + 4);
        svint32_t sumi0 = svdup_n_s32(0), sumi1 = svdup_n_s32(0);
        svint32_t sumi2 = svdup_n_s32(0), sumi3 = svdup_n_s32(0);

        for (int half = 0; half < 2; half++) {
            svint32_t scale0 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + half * 8), m4s));
            svint32_t scale1 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + 4 + half * 8), m4s));
            svuint8_t bits0 = svld1_u8(p8, q2);
            svuint8_t bits1 = svld1_u8(p8, q2 + 16);
            for (int op = 0; op < 8; op++) {
                svuint8_t src = (op & 1) ? bits1 : bits0;
                int shift = (op / 2) * 2;
                /* Unpack 2-bit weights ONCE and reuse across 4 activation rows! */
                svint8_t u = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, src, shift), m3s));
                svint32_t sc_lane = svdup_lane_s32(op < 4 ? scale0 : scale1, op % 4);
                sumi0 = svmla_s32_m(p32, sumi0, svdot_s32(vzero, u, svld1_s8(p8, q80)), sc_lane);
                sumi1 = svmla_s32_m(p32, sumi1, svdot_s32(vzero, u, svld1_s8(p8, q81)), sc_lane);
                sumi2 = svmla_s32_m(p32, sumi2, svdot_s32(vzero, u, svld1_s8(p8, q82)), sc_lane);
                sumi3 = svmla_s32_m(p32, sumi3, svdot_s32(vzero, u, svld1_s8(p8, q83)), sc_lane);
                q80 += 16; q81 += 16; q82 += 16; q83 += 16;
            }
            q2 += 32;
        }
        acc0 = svmla_f32_m(p32, acc0, svcvt_f32_s32_x(p32, sumi0), svdup_n_f32(yd0 * xd));
        acc1 = svmla_f32_m(p32, acc1, svcvt_f32_s32_x(p32, sumi1), svdup_n_f32(yd1 * xd));
        acc2 = svmla_f32_m(p32, acc2, svcvt_f32_s32_x(p32, sumi2), svdup_n_f32(yd2 * xd));
        acc3 = svmla_f32_m(p32, acc3, svcvt_f32_s32_x(p32, sumi3), svdup_n_f32(yd3 * xd));
    }
    out4[0] = svaddv_f32(p32, acc0);
    out4[1] = svaddv_f32(p32, acc1);
    out4[2] = svaddv_f32(p32, acc2);
    out4[3] = svaddv_f32(p32, acc3);
}

void q2k_q8k_dot_4x1_sve128(const uint8_t *q2_all, const uint8_t *q8_base,
                            size_t q8_stride, size_t nb, float *out4) {
    q2k_q8k_dot_4ptrs_sve128(q2_all,
                             q8_base + 0 * q8_stride, q8_base + 1 * q8_stride,
                             q8_base + 2 * q8_stride, q8_base + 3 * q8_stride,
                             nb, out4);
}

void q2k_q8k_dot_2ptrs_sve128(const uint8_t *q2_all,
                              const uint8_t *r0_base, const uint8_t *r1_base,
                              size_t nb, float *out2) {
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svuint32_t m4s = svdup_n_u32(0xF);
    const svint32_t vzero = svdup_n_s32(0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    svfloat32_t acc0 = svdup_n_f32(0.0f), acc1 = svdup_n_f32(0.0f);

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q2_all + i * 84;
        const uint8_t *y0 = r0_base + i * 292;
        const uint8_t *y1 = r1_base + i * 292;
        float yd0, yd1;
        memcpy(&yd0, y0, 4); memcpy(&yd1, y1, 4);
        float xd = f16_to_f32_fast(sve_rd16(x + 80));
        float xm = f16_to_f32_fast(sve_rd16(x + 82));

        const uint8_t *sc = x;
        svint32_t min1 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 0), 4));
        svint32_t min2 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 4), 4));
        svint32_t min3 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 8), 4));
        svint32_t min4 = svreinterpret_s32_u32(svlsr_n_u32_x(p32, svld1ub_u32(p32, sc + 12), 4));

        const int16_t *bs0 = (const int16_t *) (y0 + 260);
        const int16_t *bs1 = (const int16_t *) (y1 + 260);
        svint32_t s00 = svadd_s32_x(p32, svmul_s32_x(p32, min1, svld1sh_s32(p32, bs0 + 0)),
                                         svmul_s32_x(p32, min2, svld1sh_s32(p32, bs0 + 4)));
        svint32_t s01 = svadd_s32_x(p32, svmul_s32_x(p32, min3, svld1sh_s32(p32, bs0 + 8)),
                                         svmul_s32_x(p32, min4, svld1sh_s32(p32, bs0 + 12)));
        acc0 = svmla_f32_m(p32, acc0, svcvt_f32_s32_x(p32, svadd_s32_x(p32, s00, s01)),
                           svdup_n_f32(-yd0 * xm));
        svint32_t s10 = svadd_s32_x(p32, svmul_s32_x(p32, min1, svld1sh_s32(p32, bs1 + 0)),
                                         svmul_s32_x(p32, min2, svld1sh_s32(p32, bs1 + 4)));
        svint32_t s11 = svadd_s32_x(p32, svmul_s32_x(p32, min3, svld1sh_s32(p32, bs1 + 8)),
                                         svmul_s32_x(p32, min4, svld1sh_s32(p32, bs1 + 12)));
        acc1 = svmla_f32_m(p32, acc1, svcvt_f32_s32_x(p32, svadd_s32_x(p32, s10, s11)),
                           svdup_n_f32(-yd1 * xm));

        const uint8_t *q2 = x + 16;
        const int8_t *q80 = (const int8_t *) (y0 + 4);
        const int8_t *q81 = (const int8_t *) (y1 + 4);
        svint32_t sumi0 = svdup_n_s32(0), sumi1 = svdup_n_s32(0);

        for (int half = 0; half < 2; half++) {
            svint32_t scale0 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + half * 8), m4s));
            svint32_t scale1 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + 4 + half * 8), m4s));
            svuint8_t bits0 = svld1_u8(p8, q2);
            svuint8_t bits1 = svld1_u8(p8, q2 + 16);
            for (int op = 0; op < 8; op++) {
                svuint8_t src = (op & 1) ? bits1 : bits0;
                int shift = (op / 2) * 2;
                svint8_t u = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, src, shift), m3s));
                svint32_t sc_lane = svdup_lane_s32(op < 4 ? scale0 : scale1, op % 4);
                sumi0 = svmla_s32_m(p32, sumi0, svdot_s32(vzero, u, svld1_s8(p8, q80)), sc_lane);
                sumi1 = svmla_s32_m(p32, sumi1, svdot_s32(vzero, u, svld1_s8(p8, q81)), sc_lane);
                q80 += 16; q81 += 16;
            }
            q2 += 32;
        }
        acc0 = svmla_f32_m(p32, acc0, svcvt_f32_s32_x(p32, sumi0), svdup_n_f32(yd0 * xd));
        acc1 = svmla_f32_m(p32, acc1, svcvt_f32_s32_x(p32, sumi1), svdup_n_f32(yd1 * xd));
    }
    out2[0] = svaddv_f32(p32, acc0);
    out2[1] = svaddv_f32(p32, acc1);
}

void q2k_q8k_dot_2x1_sve128(const uint8_t *q2_all, const uint8_t *q8_base,
                            size_t q8_stride, size_t nb, float *out2) {
    q2k_q8k_dot_2ptrs_sve128(q2_all, q8_base, q8_base + q8_stride, nb, out2);
}

float q8_0_q8_0_dot_sve128(const uint8_t *aq_all, const uint8_t *bq_all, size_t nb) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    svfloat32_t acc = svdup_n_f32(0.0f);
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *a = aq_all + b * 34, *c = bq_all + b * 34;
        svint8_t av0 = svld1_s8(p8, (const int8_t *) (a + 2));
        svint8_t av1 = svld1_s8(p8, (const int8_t *) (a + 18));
        svint8_t bv0 = svld1_s8(p8, (const int8_t *) (c + 2));
        svint8_t bv1 = svld1_s8(p8, (const int8_t *) (c + 18));
        svint32_t d = svadd_s32_x(p32, svdot_s32(svdup_n_s32(0), av0, bv0),
                                      svdot_s32(svdup_n_s32(0), av1, bv1));
        float scale = f16_to_f32_fast(sve_rd16(a)) * f16_to_f32_fast(sve_rd16(c));
        acc = svmla_n_f32_x(p32, acc, svcvt_f32_s32_x(p32, d), scale);
    }
    return svaddv_f32(p32, acc);
}

/* 1x4 `Q8_0` dot (`M == 1`): loads `aq` ONCE per block across 4 weight rows with 4 independent
 * SVE FP32 accumulators (bit-identical to `q8_0_q8_0_dot_sve128`!). */
void q8_0_q8_0_dot_quad_sve128(const uint8_t *aq_all,
                               const uint8_t *bq0_all, const uint8_t *bq1_all,
                               const uint8_t *bq2_all, const uint8_t *bq3_all,
                               size_t nb, float out4[4]) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    const svint32_t z0 = svdup_n_s32(0);
    svfloat32_t v0 = svdup_n_f32(0.0f), v1 = svdup_n_f32(0.0f);
    svfloat32_t v2 = svdup_n_f32(0.0f), v3 = svdup_n_f32(0.0f);

    for (size_t b = 0; b < nb; b++) {
        size_t off = b * 34u;
        if ((b & 7u) == 0u && b + 8u < nb) {
            size_t poff = (b + 8u) * 34u;
            __builtin_prefetch(bq0_all + poff, 0, 1);
            __builtin_prefetch(bq1_all + poff, 0, 1);
            __builtin_prefetch(bq2_all + poff, 0, 1);
            __builtin_prefetch(bq3_all + poff, 0, 1);
        }
        const uint8_t *a  = aq_all  + off;
        const uint8_t *c0 = bq0_all + off, *c1 = bq1_all + off;
        const uint8_t *c2 = bq2_all + off, *c3 = bq3_all + off;
        svint8_t av0 = svld1_s8(p8, (const int8_t *)(a + 2));
        svint8_t av1 = svld1_s8(p8, (const int8_t *)(a + 18));
        float ad = f16_to_f32_fast(sve_rd16(a));

        svint32_t d0 = svadd_s32_x(p32, svdot_s32(z0, av0, svld1_s8(p8, (const int8_t *)(c0 + 2))),
                                        svdot_s32(z0, av1, svld1_s8(p8, (const int8_t *)(c0 + 18))));
        svint32_t d1 = svadd_s32_x(p32, svdot_s32(z0, av0, svld1_s8(p8, (const int8_t *)(c1 + 2))),
                                        svdot_s32(z0, av1, svld1_s8(p8, (const int8_t *)(c1 + 18))));
        svint32_t d2 = svadd_s32_x(p32, svdot_s32(z0, av0, svld1_s8(p8, (const int8_t *)(c2 + 2))),
                                        svdot_s32(z0, av1, svld1_s8(p8, (const int8_t *)(c2 + 18))));
        svint32_t d3 = svadd_s32_x(p32, svdot_s32(z0, av0, svld1_s8(p8, (const int8_t *)(c3 + 2))),
                                        svdot_s32(z0, av1, svld1_s8(p8, (const int8_t *)(c3 + 18))));

        v0 = svmla_n_f32_x(p32, v0, svcvt_f32_s32_x(p32, d0), ad * f16_to_f32_fast(sve_rd16(c0)));
        v1 = svmla_n_f32_x(p32, v1, svcvt_f32_s32_x(p32, d1), ad * f16_to_f32_fast(sve_rd16(c1)));
        v2 = svmla_n_f32_x(p32, v2, svcvt_f32_s32_x(p32, d2), ad * f16_to_f32_fast(sve_rd16(c2)));
        v3 = svmla_n_f32_x(p32, v3, svcvt_f32_s32_x(p32, d3), ad * f16_to_f32_fast(sve_rd16(c3)));
    }
    out4[0] = svaddv_f32(p32, v0);
    out4[1] = svaddv_f32(p32, v1);
    out4[2] = svaddv_f32(p32, v2);
    out4[3] = svaddv_f32(p32, v3);
}

void q8_0_q8_0_dot_pair_sve128(const uint8_t *aq_all, const uint8_t *bq0_all,
                               const uint8_t *bq1_all, size_t nb, float *out0, float *out1) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    svfloat32_t v0 = svdup_n_f32(0.0f), v1 = svdup_n_f32(0.0f);
    size_t b = 0;
    for (; b + 1 < nb; b += 2) {
        for (int j = 0; j < 2; j++) {
            const uint8_t *a = aq_all + (b + j) * 34;
            const uint8_t *c0 = bq0_all + (b + j) * 34, *c1 = bq1_all + (b + j) * 34;
            svint8_t av0 = svld1_s8(p8, (const int8_t *) (a + 2));
            svint8_t av1 = svld1_s8(p8, (const int8_t *) (a + 18));
            svint8_t b0v0 = svld1_s8(p8, (const int8_t *) (c0 + 2));
            svint8_t b0v1 = svld1_s8(p8, (const int8_t *) (c0 + 18));
            svint8_t b1v0 = svld1_s8(p8, (const int8_t *) (c1 + 2));
            svint8_t b1v1 = svld1_s8(p8, (const int8_t *) (c1 + 18));
            svint32_t d0 = svadd_s32_x(p32, svdot_s32(svdup_n_s32(0), av0, b0v0),
                                          svdot_s32(svdup_n_s32(0), av1, b0v1));
            svint32_t d1 = svadd_s32_x(p32, svdot_s32(svdup_n_s32(0), av0, b1v0),
                                          svdot_s32(svdup_n_s32(0), av1, b1v1));
            float ad = f16_to_f32_fast(sve_rd16(a));
            float s0 = ad * f16_to_f32_fast(sve_rd16(c0));
            float s1 = ad * f16_to_f32_fast(sve_rd16(c1));
            v0 = svmla_n_f32_x(p32, v0, svcvt_f32_s32_x(p32, d0), s0);
            v1 = svmla_n_f32_x(p32, v1, svcvt_f32_s32_x(p32, d1), s1);
        }
    }
    float sum0 = svaddv_f32(p32, v0), sum1 = svaddv_f32(p32, v1);
    if (b < nb) {
        const uint8_t *a = aq_all + b * 34, *c0 = bq0_all + b * 34, *c1 = bq1_all + b * 34;
        sum0 += q8_0_q8_0_dot_sve128(a, c0, 1);
        sum1 += q8_0_q8_0_dot_sve128(a, c1, 1);
    }
    *out0 = sum0; *out1 = sum1;
}

void q8_0_q8_0_dot_3x2_sve128(const uint8_t *aq_base, size_t aq_stride,
                              const uint8_t *bq0_all, const uint8_t *bq1_all,
                              size_t nb, float *c0, float *c1, float *c2,
                              size_t c_col1_off) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    const svint32_t z0 = svdup_n_s32(0);
    svfloat32_t v00 = svdup_n_f32(0.0f), v01 = svdup_n_f32(0.0f);
    svfloat32_t v10 = svdup_n_f32(0.0f), v11 = svdup_n_f32(0.0f);
    svfloat32_t v20 = svdup_n_f32(0.0f), v21 = svdup_n_f32(0.0f);
    const uint8_t *aq0 = aq_base + 0u * aq_stride;
    const uint8_t *aq1 = aq_base + 1u * aq_stride;
    const uint8_t *aq2 = aq_base + 2u * aq_stride;

    size_t b = 0;
    for (; b + 1u < nb; b += 2u) {
        for (int j = 0; j < 2; j++) {
            size_t off = (b + (size_t) j) * 34u;
            const uint8_t *w0 = bq0_all + off, *w1 = bq1_all + off;
            svint8_t b0v0 = svld1_s8(p8, (const int8_t *)(w0 + 2));
            svint8_t b0v1 = svld1_s8(p8, (const int8_t *)(w0 + 18));
            svint8_t b1v0 = svld1_s8(p8, (const int8_t *)(w1 + 2));
            svint8_t b1v1 = svld1_s8(p8, (const int8_t *)(w1 + 18));
            float wd0 = f16_to_f32_fast(sve_rd16(w0));
            float wd1 = f16_to_f32_fast(sve_rd16(w1));

#define Q8_ACC3_ROW(APTR, V0, V1) do { \
                const uint8_t *a = (APTR) + off; \
                svint8_t av0 = svld1_s8(p8, (const int8_t *)(a + 2)); \
                svint8_t av1 = svld1_s8(p8, (const int8_t *)(a + 18)); \
                float ad = f16_to_f32_fast(sve_rd16(a)); \
                svint32_t d0 = svadd_s32_x(p32, svdot_s32(z0, av0, b0v0), svdot_s32(z0, av1, b0v1)); \
                svint32_t d1 = svadd_s32_x(p32, svdot_s32(z0, av0, b1v0), svdot_s32(z0, av1, b1v1)); \
                V0 = svmla_n_f32_x(p32, V0, svcvt_f32_s32_x(p32, d0), ad * wd0); \
                V1 = svmla_n_f32_x(p32, V1, svcvt_f32_s32_x(p32, d1), ad * wd1); \
            } while (0)
            Q8_ACC3_ROW(aq0, v00, v01);
            Q8_ACC3_ROW(aq1, v10, v11);
            Q8_ACC3_ROW(aq2, v20, v21);
#undef Q8_ACC3_ROW
        }
    }
    float s00 = svaddv_f32(p32, v00), s01 = svaddv_f32(p32, v01);
    float s10 = svaddv_f32(p32, v10), s11 = svaddv_f32(p32, v11);
    float s20 = svaddv_f32(p32, v20), s21 = svaddv_f32(p32, v21);
    if (b < nb) {
        size_t off = b * 34u;
        s00 += q8_0_q8_0_dot_sve128(aq0 + off, bq0_all + off, 1);
        s01 += q8_0_q8_0_dot_sve128(aq0 + off, bq1_all + off, 1);
        s10 += q8_0_q8_0_dot_sve128(aq1 + off, bq0_all + off, 1);
        s11 += q8_0_q8_0_dot_sve128(aq1 + off, bq1_all + off, 1);
        s20 += q8_0_q8_0_dot_sve128(aq2 + off, bq0_all + off, 1);
        s21 += q8_0_q8_0_dot_sve128(aq2 + off, bq1_all + off, 1);
    }
    c0[0] = s00; c0[c_col1_off] = s01;
    c1[0] = s10; c1[c_col1_off] = s11;
    c2[0] = s20; c2[c_col1_off] = s21;
}

void q8_0_q8_0_dot_4x2_sve128(const uint8_t *aq_base, size_t aq_stride,
                              const uint8_t *bq0_all, const uint8_t *bq1_all,
                              size_t nb, float *c0, float *c1, float *c2, float *c3,
                              size_t c_col1_off) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    const svint32_t z0 = svdup_n_s32(0);
    svfloat32_t v00 = svdup_n_f32(0.0f), v01 = svdup_n_f32(0.0f);
    svfloat32_t v10 = svdup_n_f32(0.0f), v11 = svdup_n_f32(0.0f);
    svfloat32_t v20 = svdup_n_f32(0.0f), v21 = svdup_n_f32(0.0f);
    svfloat32_t v30 = svdup_n_f32(0.0f), v31 = svdup_n_f32(0.0f);
    const uint8_t *aq0 = aq_base + 0 * aq_stride;
    const uint8_t *aq1 = aq_base + 1 * aq_stride;
    const uint8_t *aq2 = aq_base + 2 * aq_stride;
    const uint8_t *aq3 = aq_base + 3 * aq_stride;

    size_t b = 0;
    for (; b + 1 < nb; b += 2) {
        for (int j = 0; j < 2; j++) {
            size_t off = (b + (size_t) j) * 34u;
            const uint8_t *w0 = bq0_all + off, *w1 = bq1_all + off;
            svint8_t b0v0 = svld1_s8(p8, (const int8_t *) (w0 + 2));
            svint8_t b0v1 = svld1_s8(p8, (const int8_t *) (w0 + 18));
            svint8_t b1v0 = svld1_s8(p8, (const int8_t *) (w1 + 2));
            svint8_t b1v1 = svld1_s8(p8, (const int8_t *) (w1 + 18));
            float wd0 = f16_to_f32_fast(sve_rd16(w0));
            float wd1 = f16_to_f32_fast(sve_rd16(w1));

#define Q8_ACC_ROW(APTR, V0, V1) do { \
                const uint8_t *a = (APTR) + off; \
                svint8_t av0 = svld1_s8(p8, (const int8_t *) (a + 2)); \
                svint8_t av1 = svld1_s8(p8, (const int8_t *) (a + 18)); \
                float ad = f16_to_f32_fast(sve_rd16(a)); \
                svint32_t d0 = svadd_s32_x(p32, svdot_s32(z0, av0, b0v0), svdot_s32(z0, av1, b0v1)); \
                svint32_t d1 = svadd_s32_x(p32, svdot_s32(z0, av0, b1v0), svdot_s32(z0, av1, b1v1)); \
                V0 = svmla_n_f32_x(p32, V0, svcvt_f32_s32_x(p32, d0), ad * wd0); \
                V1 = svmla_n_f32_x(p32, V1, svcvt_f32_s32_x(p32, d1), ad * wd1); \
            } while (0)
            Q8_ACC_ROW(aq0, v00, v01);
            Q8_ACC_ROW(aq1, v10, v11);
            Q8_ACC_ROW(aq2, v20, v21);
            Q8_ACC_ROW(aq3, v30, v31);
#undef Q8_ACC_ROW
        }
    }

    float s00 = svaddv_f32(p32, v00), s01 = svaddv_f32(p32, v01);
    float s10 = svaddv_f32(p32, v10), s11 = svaddv_f32(p32, v11);
    float s20 = svaddv_f32(p32, v20), s21 = svaddv_f32(p32, v21);
    float s30 = svaddv_f32(p32, v30), s31 = svaddv_f32(p32, v31);
    if (b < nb) {
        size_t off = b * 34u;
        s00 += q8_0_q8_0_dot_sve128(aq0 + off, bq0_all + off, 1);
        s01 += q8_0_q8_0_dot_sve128(aq0 + off, bq1_all + off, 1);
        s10 += q8_0_q8_0_dot_sve128(aq1 + off, bq0_all + off, 1);
        s11 += q8_0_q8_0_dot_sve128(aq1 + off, bq1_all + off, 1);
        s20 += q8_0_q8_0_dot_sve128(aq2 + off, bq0_all + off, 1);
        s21 += q8_0_q8_0_dot_sve128(aq2 + off, bq1_all + off, 1);
        s30 += q8_0_q8_0_dot_sve128(aq3 + off, bq0_all + off, 1);
        s31 += q8_0_q8_0_dot_sve128(aq3 + off, bq1_all + off, 1);
    }
    c0[0] = s00; c0[c_col1_off] = s01;
    c1[0] = s10; c1[c_col1_off] = s11;
    c2[0] = s20; c2[c_col1_off] = s21;
    c3[0] = s30; c3[c_col1_off] = s31;
}

void q8_0_q8_0_dot_2x2_sve128(const uint8_t *aq_base, size_t aq_stride,
                              const uint8_t *bq0_all, const uint8_t *bq1_all,
                              size_t nb, float *c0, float *c1, size_t c_col1_off) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    const svint32_t z0 = svdup_n_s32(0);
    svfloat32_t v00 = svdup_n_f32(0.0f), v01 = svdup_n_f32(0.0f);
    svfloat32_t v10 = svdup_n_f32(0.0f), v11 = svdup_n_f32(0.0f);
    const uint8_t *aq0 = aq_base;
    const uint8_t *aq1 = aq_base + aq_stride;

    size_t b = 0;
    for (; b + 1 < nb; b += 2) {
        size_t off0 = b * 34u, off1 = (b + 1u) * 34u;
        const uint8_t *w0_0 = bq0_all + off0, *w1_0 = bq1_all + off0;
        const uint8_t *w0_1 = bq0_all + off1, *w1_1 = bq1_all + off1;
        const uint8_t *a0_0 = aq0 + off0,     *a1_0 = aq1 + off0;
        const uint8_t *a0_1 = aq0 + off1,     *a1_1 = aq1 + off1;

        svint8_t b00 = svld1_s8(p8, (const int8_t *)(w0_0 + 2)),  b01 = svld1_s8(p8, (const int8_t *)(w0_0 + 18));
        svint8_t b10 = svld1_s8(p8, (const int8_t *)(w1_0 + 2)),  b11 = svld1_s8(p8, (const int8_t *)(w1_0 + 18));
        svint8_t x00 = svld1_s8(p8, (const int8_t *)(a0_0 + 2)),  x01 = svld1_s8(p8, (const int8_t *)(a0_0 + 18));
        svint8_t x10 = svld1_s8(p8, (const int8_t *)(a1_0 + 2)),  x11 = svld1_s8(p8, (const int8_t *)(a1_0 + 18));
        float wd0_0 = f16_to_f32_fast(sve_rd16(w0_0)), wd1_0 = f16_to_f32_fast(sve_rd16(w1_0));
        float ad0_0 = f16_to_f32_fast(sve_rd16(a0_0)), ad1_0 = f16_to_f32_fast(sve_rd16(a1_0));

        svfloat32_t f00_0 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, x00, b00), svdot_s32(z0, x01, b01)));
        svfloat32_t f01_0 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, x00, b10), svdot_s32(z0, x01, b11)));
        svfloat32_t f10_0 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, x10, b00), svdot_s32(z0, x11, b01)));
        svfloat32_t f11_0 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, x10, b10), svdot_s32(z0, x11, b11)));

        svint8_t c00 = svld1_s8(p8, (const int8_t *)(w0_1 + 2)),  c01 = svld1_s8(p8, (const int8_t *)(w0_1 + 18));
        svint8_t c10 = svld1_s8(p8, (const int8_t *)(w1_1 + 2)),  c11 = svld1_s8(p8, (const int8_t *)(w1_1 + 18));
        svint8_t y00 = svld1_s8(p8, (const int8_t *)(a0_1 + 2)),  y01 = svld1_s8(p8, (const int8_t *)(a0_1 + 18));
        svint8_t y10 = svld1_s8(p8, (const int8_t *)(a1_1 + 2)),  y11 = svld1_s8(p8, (const int8_t *)(a1_1 + 18));
        float wd0_1 = f16_to_f32_fast(sve_rd16(w0_1)), wd1_1 = f16_to_f32_fast(sve_rd16(w1_1));
        float ad0_1 = f16_to_f32_fast(sve_rd16(a0_1)), ad1_1 = f16_to_f32_fast(sve_rd16(a1_1));

        v00 = svmla_n_f32_x(p32, v00, f00_0, ad0_0 * wd0_0);
        v01 = svmla_n_f32_x(p32, v01, f01_0, ad0_0 * wd1_0);
        v10 = svmla_n_f32_x(p32, v10, f10_0, ad1_0 * wd0_0);
        v11 = svmla_n_f32_x(p32, v11, f11_0, ad1_0 * wd1_0);

        svfloat32_t f00_1 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, y00, c00), svdot_s32(z0, y01, c01)));
        svfloat32_t f01_1 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, y00, c10), svdot_s32(z0, y01, c11)));
        svfloat32_t f10_1 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, y10, c00), svdot_s32(z0, y11, c01)));
        svfloat32_t f11_1 = svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, y10, c10), svdot_s32(z0, y11, c11)));

        v00 = svmla_n_f32_x(p32, v00, f00_1, ad0_1 * wd0_1);
        v01 = svmla_n_f32_x(p32, v01, f01_1, ad0_1 * wd1_1);
        v10 = svmla_n_f32_x(p32, v10, f10_1, ad1_1 * wd0_1);
        v11 = svmla_n_f32_x(p32, v11, f11_1, ad1_1 * wd1_1);
    }
    float s00 = svaddv_f32(p32, v00), s01 = svaddv_f32(p32, v01);
    float s10 = svaddv_f32(p32, v10), s11 = svaddv_f32(p32, v11);
    if (b < nb) {
        size_t off = b * 34u;
        s00 += q8_0_q8_0_dot_sve128(aq0 + off, bq0_all + off, 1);
        s01 += q8_0_q8_0_dot_sve128(aq0 + off, bq1_all + off, 1);
        s10 += q8_0_q8_0_dot_sve128(aq1 + off, bq0_all + off, 1);
        s11 += q8_0_q8_0_dot_sve128(aq1 + off, bq1_all + off, 1);
    }
    c0[0] = s00; c0[c_col1_off] = s01;
    c1[0] = s10; c1[c_col1_off] = s11;
}

float q4k_q8k_dot_sve128(const uint8_t *q4_all, const uint8_t *q8_all, size_t nb) {
    if (svcntb() != 16) return -1.0f;
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const svuint8_t m4b = svdup_n_u8(0x0F);
    const svint32_t mzero = svdup_n_s32(0);
    float sumf = 0.0f;
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q4_all + i * 144;
        const uint8_t *y = q8_all + i * 292;
        float yd; memcpy(&yd, y, 4);
        float d = yd * f16_to_f32_fast(sve_rd16(x));
        float dmin = yd * f16_to_f32_fast(sve_rd16(x + 2));

        const int16x8_t q8s = vpaddq_s16(vld1q_s16((const int16_t *) (y + 260)),
                                          vld1q_s16((const int16_t *) (y + 276)));
        uint32_t u[4]; memcpy(u, x + 4, 12);
        uint32x2_t mins8 = {0, 0};
        mins8 = vset_lane_u32(u[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4), mins8, 1);
        u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
        u[0] &= kmask1;
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));
        int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8s), vget_low_s16(mins)),
                                   vmull_s16(vget_high_s16(q8s), vget_high_s16(mins)));
        sumf -= dmin * vaddvq_s32(prod);
        const uint8_t *scales = (const uint8_t *) u;
        const uint8_t *q4 = x + 16;
        const int8_t *q8 = (const int8_t *) (y + 4);
        svint32_t lo1 = svdup_n_s32(0), lo2 = svdup_n_s32(0);
        svint32_t hi1 = svdup_n_s32(0), hi2 = svdup_n_s32(0);
        for (int j = 0; j < 4; j++) {
            svint8_t low = svreinterpret_s8_u8(svand_u8_x(p8, svld1_u8(p8, q4), m4b));
            svint8_t z = svld1_s8(p8, q8); q8 += 16;
            lo1 = svmla_n_s32_x(p32, lo1, svdot_s32(mzero, low, z), scales[2*j]);
            low = svreinterpret_s8_u8(svand_u8_x(p8, svld1_u8(p8, q4 + 16), m4b));
            z = svld1_s8(p8, q8); q8 += 16;
            lo2 = svmla_n_s32_x(p32, lo2, svdot_s32(mzero, low, z), scales[2*j]);
            svint8_t high = svreinterpret_s8_u8(svlsr_n_u8_x(p8, svld1_u8(p8, q4), 4));
            z = svld1_s8(p8, q8); q8 += 16;
            hi1 = svmla_n_s32_x(p32, hi1, svdot_s32(mzero, high, z), scales[2*j+1]);
            high = svreinterpret_s8_u8(svlsr_n_u8_x(p8, svld1_u8(p8, q4 + 16), 4));
            z = svld1_s8(p8, q8); q8 += 16;
            hi2 = svmla_n_s32_x(p32, hi2, svdot_s32(mzero, high, z), scales[2*j+1]);
            q4 += 32;
        }
        svint32_t score = svadd_s32_x(p32, svadd_s32_x(p32, lo1, lo2), svadd_s32_x(p32, hi1, hi2));
        sumf += d * (float) svaddv_s32(p32, score);
    }
    return sumf;
}

void q4k_q8k_dot_pair_sve128(const uint8_t *q4_0_all, const uint8_t *q4_1_all,
                             const uint8_t *q8_all, size_t nb, float *out0, float *out1) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const svuint8_t m4b = svdup_n_u8(0x0F);
    const svint32_t mzero = svdup_n_s32(0);
    float sumf0 = 0.0f, sumf1 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x0 = q4_0_all + i * 144;
        const uint8_t *x1 = q4_1_all + i * 144;
        const uint8_t *y  = q8_all   + i * 292;
        float yd; memcpy(&yd, y, 4);
        float d0 = yd * f16_to_f32_fast(sve_rd16(x0)), dmin0 = yd * f16_to_f32_fast(sve_rd16(x0 + 2));
        float d1 = yd * f16_to_f32_fast(sve_rd16(x1)), dmin1 = yd * f16_to_f32_fast(sve_rd16(x1 + 2));

        const int16x8_t q8s = vpaddq_s16(vld1q_s16((const int16_t *)(y + 260)),
                                          vld1q_s16((const int16_t *)(y + 276)));
        uint32_t u0[4], u1[4];
        memcpy(u0, x0 + 4, 12); memcpy(u1, x1 + 4, 12);
        uint32x2_t m0_8 = {0, 0}, m1_8 = {0, 0};
        m0_8 = vset_lane_u32(u0[1] & kmask1, m0_8, 0);
        m0_8 = vset_lane_u32(((u0[2] >> 4) & kmask2) | (((u0[1] >> 6) & kmask3) << 4), m0_8, 1);
        u0[1] = (u0[2] & kmask2) | (((u0[0] >> 6) & kmask3) << 4);
        u0[0] &= kmask1;
        m1_8 = vset_lane_u32(u1[1] & kmask1, m1_8, 0);
        m1_8 = vset_lane_u32(((u1[2] >> 4) & kmask2) | (((u1[1] >> 6) & kmask3) << 4), m1_8, 1);
        u1[1] = (u1[2] & kmask2) | (((u1[0] >> 6) & kmask3) << 4);
        u1[0] &= kmask1;

        const int16x8_t mins0 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m0_8)));
        const int16x8_t mins1 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m1_8)));
        sumf0 -= dmin0 * vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s), vget_low_s16(mins0)),
                                              vmull_s16(vget_high_s16(q8s), vget_high_s16(mins0))));
        sumf1 -= dmin1 * vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s), vget_low_s16(mins1)),
                                              vmull_s16(vget_high_s16(q8s), vget_high_s16(mins1))));

        const uint8_t *sc0 = (const uint8_t *) u0, *sc1 = (const uint8_t *) u1;
        const uint8_t *q40 = x0 + 16, *q41 = x1 + 16;
        const int8_t  *q8  = (const int8_t *)(y + 4);
        svint32_t lo1_0 = svdup_n_s32(0), hi1_0 = svdup_n_s32(0);
        svint32_t lo1_1 = svdup_n_s32(0), hi1_1 = svdup_n_s32(0);

        for (int j = 0; j < 4; j++) {
            svint8_t z0 = svld1_s8(p8, q8 +  0), z1 = svld1_s8(p8, q8 + 16);
            svint8_t z2 = svld1_s8(p8, q8 + 32), z3 = svld1_s8(p8, q8 + 48);
            svuint8_t r00 = svld1_u8(p8, q40), r01 = svld1_u8(p8, q40 + 16);
            svuint8_t r10 = svld1_u8(p8, q41), r11 = svld1_u8(p8, q41 + 16);

            lo1_0 = svmla_n_s32_x(p32, lo1_0, svadd_s32_x(p32,
                        svdot_s32(mzero, svreinterpret_s8_u8(svand_u8_x(p8, r00, m4b)), z0),
                        svdot_s32(mzero, svreinterpret_s8_u8(svand_u8_x(p8, r01, m4b)), z1)), (int32_t) sc0[2 * j]);
            hi1_0 = svmla_n_s32_x(p32, hi1_0, svadd_s32_x(p32,
                        svdot_s32(mzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, r00, 4)), z2),
                        svdot_s32(mzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, r01, 4)), z3)), (int32_t) sc0[2 * j + 1]);

            lo1_1 = svmla_n_s32_x(p32, lo1_1, svadd_s32_x(p32,
                        svdot_s32(mzero, svreinterpret_s8_u8(svand_u8_x(p8, r10, m4b)), z0),
                        svdot_s32(mzero, svreinterpret_s8_u8(svand_u8_x(p8, r11, m4b)), z1)), (int32_t) sc1[2 * j]);
            hi1_1 = svmla_n_s32_x(p32, hi1_1, svadd_s32_x(p32,
                        svdot_s32(mzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, r10, 4)), z2),
                        svdot_s32(mzero, svreinterpret_s8_u8(svlsr_n_u8_x(p8, r11, 4)), z3)), (int32_t) sc1[2 * j + 1]);

            q8  += 64;
            q40 += 32; q41 += 32;
        }
        sumf0 += d0 * (float) svaddv_s32(p32, svadd_s32_x(p32, lo1_0, hi1_0));
        sumf1 += d1 * (float) svaddv_s32(p32, svadd_s32_x(p32, lo1_1, hi1_1));
    }
    *out0 = sumf0;
    *out1 = sumf1;
}

/* 1x4 `Q4_K` dot (`M == 1`): loads `A_q8k` + `bsums` ONCE across 4 `ffn_down_exps` weight rows! */
void q4k_q8k_dot_quad_sve128(const uint8_t *w0, const uint8_t *w1,
                             const uint8_t *w2, const uint8_t *w3,
                             const uint8_t *q8_all, size_t nb, float out4[4]) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const uint8x16_t m4b = vdupq_n_u8(0x0Fu);
    const int32x4_t  z0  = vdupq_n_s32(0);
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x0 = w0 + i * 144u, *x1 = w1 + i * 144u;
        const uint8_t *x2 = w2 + i * 144u, *x3 = w3 + i * 144u;
        const uint8_t *y  = q8_all + i * 292u;
        float yd; memcpy(&yd, y, 4u);
        const int16x8_t q8s = vpaddq_s16(vld1q_s16((const int16_t *)(y + 260u)),
                                         vld1q_s16((const int16_t *)(y + 276u)));

        uint32_t u0[4], u1[4], u2[4], u3[4];
#define Q4K_QUAD_UNPACK(XPTR, UARR, SUMF) do { \
            memcpy((UARR), (XPTR) + 4u, 12u); \
            uint32x2_t m_8 = {0, 0}; \
            m_8 = vset_lane_u32((UARR)[1] & kmask1, m_8, 0); \
            m_8 = vset_lane_u32((((UARR)[2] >> 4) & kmask2) | ((((UARR)[1] >> 6) & kmask3) << 4), m_8, 1); \
            (UARR)[1] = ((UARR)[2] & kmask2) | ((((UARR)[0] >> 6) & kmask3) << 4); \
            (UARR)[0] &= kmask1; \
            int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m_8))); \
            float dmin = yd * f16_to_f32_fast(sve_rd16((XPTR) + 2u)); \
            (SUMF) -= dmin * (float) vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s), vget_low_s16(mins)), \
                                                          vmull_s16(vget_high_s16(q8s), vget_high_s16(mins)))); \
        } while (0)
        Q4K_QUAD_UNPACK(x0, u0, sum0); Q4K_QUAD_UNPACK(x1, u1, sum1);
        Q4K_QUAD_UNPACK(x2, u2, sum2); Q4K_QUAD_UNPACK(x3, u3, sum3);
#undef Q4K_QUAD_UNPACK

        const uint8_t *sc0 = (const uint8_t *) u0, *sc1 = (const uint8_t *) u1;
        const uint8_t *sc2 = (const uint8_t *) u2, *sc3 = (const uint8_t *) u3;
        const uint8_t *q40 = x0 + 16u, *q41 = x1 + 16u, *q42 = x2 + 16u, *q43 = x3 + 16u;
        const int8_t  *q8  = (const int8_t *)(y + 4u);
        int32x4_t acc0 = z0, acc1 = z0, acc2 = z0, acc3 = z0;

        for (int j = 0; j < 4; j++) {
            int8x16_t a0 = vld1q_s8(q8 +  0), a1 = vld1q_s8(q8 + 16);
            int8x16_t a2 = vld1q_s8(q8 + 32), a3 = vld1q_s8(q8 + 48);
#define Q4K_QUAD_SUB(QPTR, SCPTR, ACC) do { \
                uint8x16_t r0 = vld1q_u8((QPTR) + 0), r1 = vld1q_u8((QPTR) + 16); \
                int32x4_t dl = vaddq_s32(vdotq_s32(z0, a0, vreinterpretq_s8_u8(vandq_u8(r0, m4b))), \
                                         vdotq_s32(z0, a1, vreinterpretq_s8_u8(vandq_u8(r1, m4b)))); \
                int32x4_t dh = vaddq_s32(vdotq_s32(z0, a2, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4))), \
                                         vdotq_s32(z0, a3, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)))); \
                (ACC) = vmlaq_n_s32((ACC), dl, (int32_t)(SCPTR)[2 * j + 0]); \
                (ACC) = vmlaq_n_s32((ACC), dh, (int32_t)(SCPTR)[2 * j + 1]); \
            } while (0)
            Q4K_QUAD_SUB(q40, sc0, acc0); Q4K_QUAD_SUB(q41, sc1, acc1);
            Q4K_QUAD_SUB(q42, sc2, acc2); Q4K_QUAD_SUB(q43, sc3, acc3);
#undef Q4K_QUAD_SUB
            q8 += 64; q40 += 32u; q41 += 32u; q42 += 32u; q43 += 32u;
        }
        sum0 += yd * f16_to_f32_fast(sve_rd16(x0)) * (float) vaddvq_s32(acc0);
        sum1 += yd * f16_to_f32_fast(sve_rd16(x1)) * (float) vaddvq_s32(acc1);
        sum2 += yd * f16_to_f32_fast(sve_rd16(x2)) * (float) vaddvq_s32(acc2);
        sum3 += yd * f16_to_f32_fast(sve_rd16(x3)) * (float) vaddvq_s32(acc3);
    }
    out4[0] = sum0; out4[1] = sum1; out4[2] = sum2; out4[3] = sum3;
}

void q4k_q8k_dot_4x1_sve128(const uint8_t *q4_all, const uint8_t *q8_base,
                            size_t q8_stride, size_t nb, float *out4) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const svuint8_t m4b = svdup_n_u8(0x0F);
    const svint32_t mzero = svdup_n_s32(0);
    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q4_all + i * 144;
        const uint8_t *y0 = q8_base + 0 * q8_stride + i * 292;
        const uint8_t *y1 = q8_base + 1 * q8_stride + i * 292;
        const uint8_t *y2 = q8_base + 2 * q8_stride + i * 292;
        const uint8_t *y3 = q8_base + 3 * q8_stride + i * 292;
        float yd0, yd1, yd2, yd3;
        memcpy(&yd0, y0, 4); memcpy(&yd1, y1, 4);
        memcpy(&yd2, y2, 4); memcpy(&yd3, y3, 4);
        float xd = f16_to_f32_fast(sve_rd16(x));
        float xm = f16_to_f32_fast(sve_rd16(x + 2));

        uint32_t u[4]; memcpy(u, x + 4, 12);
        uint32x2_t mins8 = {0, 0};
        mins8 = vset_lane_u32(u[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4), mins8, 1);
        u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
        u[0] &= kmask1;
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));

#define Q4_MIN_ROW(SUMF, YPTR, YD) do { \
            const int16x8_t q8s = vpaddq_s16(vld1q_s16((const int16_t *) ((YPTR) + 260)), \
                                             vld1q_s16((const int16_t *) ((YPTR) + 276))); \
            int32x4_t prod = vaddq_s32(vmull_s16(vget_low_s16(q8s), vget_low_s16(mins)), \
                                       vmull_s16(vget_high_s16(q8s), vget_high_s16(mins))); \
            SUMF -= (YD) * xm * vaddvq_s32(prod); \
        } while (0)
        Q4_MIN_ROW(sumf0, y0, yd0);
        Q4_MIN_ROW(sumf1, y1, yd1);
        Q4_MIN_ROW(sumf2, y2, yd2);
        Q4_MIN_ROW(sumf3, y3, yd3);
#undef Q4_MIN_ROW

        const uint8_t *scales = (const uint8_t *) u;
        const uint8_t *q4 = x + 16;
        const int8_t *q80 = (const int8_t *) (y0 + 4);
        const int8_t *q81 = (const int8_t *) (y1 + 4);
        const int8_t *q82 = (const int8_t *) (y2 + 4);
        const int8_t *q83 = (const int8_t *) (y3 + 4);

        svint32_t lo1_0 = svdup_n_s32(0), lo2_0 = svdup_n_s32(0), hi1_0 = svdup_n_s32(0), hi2_0 = svdup_n_s32(0);
        svint32_t lo1_1 = svdup_n_s32(0), lo2_1 = svdup_n_s32(0), hi1_1 = svdup_n_s32(0), hi2_1 = svdup_n_s32(0);
        svint32_t lo1_2 = svdup_n_s32(0), lo2_2 = svdup_n_s32(0), hi1_2 = svdup_n_s32(0), hi2_2 = svdup_n_s32(0);
        svint32_t lo1_3 = svdup_n_s32(0), lo2_3 = svdup_n_s32(0), hi1_3 = svdup_n_s32(0), hi2_3 = svdup_n_s32(0);

        for (int j = 0; j < 4; j++) {
            svuint8_t raw0 = svld1_u8(p8, q4);
            svuint8_t raw1 = svld1_u8(p8, q4 + 16);
            svint8_t low0  = svreinterpret_s8_u8(svand_u8_x(p8, raw0, m4b));
            svint8_t low1  = svreinterpret_s8_u8(svand_u8_x(p8, raw1, m4b));
            svint8_t high0 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, raw0, 4));
            svint8_t high1 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, raw1, 4));
            int32_t sc_lo = scales[2 * j], sc_hi = scales[2 * j + 1];

#define Q4_ACC_ROW(Q8P, LO1, LO2, HI1, HI2) do { \
                LO1 = svmla_n_s32_x(p32, LO1, svdot_s32(mzero, low0,  svld1_s8(p8, (Q8P) +  0)), sc_lo); \
                LO2 = svmla_n_s32_x(p32, LO2, svdot_s32(mzero, low1,  svld1_s8(p8, (Q8P) + 16)), sc_lo); \
                HI1 = svmla_n_s32_x(p32, HI1, svdot_s32(mzero, high0, svld1_s8(p8, (Q8P) + 32)), sc_hi); \
                HI2 = svmla_n_s32_x(p32, HI2, svdot_s32(mzero, high1, svld1_s8(p8, (Q8P) + 48)), sc_hi); \
                (Q8P) += 64; \
            } while (0)
            Q4_ACC_ROW(q80, lo1_0, lo2_0, hi1_0, hi2_0);
            Q4_ACC_ROW(q81, lo1_1, lo2_1, hi1_1, hi2_1);
            Q4_ACC_ROW(q82, lo1_2, lo2_2, hi1_2, hi2_2);
            Q4_ACC_ROW(q83, lo1_3, lo2_3, hi1_3, hi2_3);
#undef Q4_ACC_ROW
            q4 += 32;
        }
        sumf0 += yd0 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_0, lo2_0), svadd_s32_x(p32, hi1_0, hi2_0)));
        sumf1 += yd1 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_1, lo2_1), svadd_s32_x(p32, hi1_1, hi2_1)));
        sumf2 += yd2 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_2, lo2_2), svadd_s32_x(p32, hi1_2, hi2_2)));
        sumf3 += yd3 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_3, lo2_3), svadd_s32_x(p32, hi1_3, hi2_3)));
    }
    out4[0] = sumf0;
    out4[1] = sumf1;
    out4[2] = sumf2;
    out4[3] = sumf3;
}

void q4k_q8k_dot_2x1_sve128(const uint8_t *q4_all, const uint8_t *q8_base,
                            size_t q8_stride, size_t nb, float *out2) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const svuint8_t m4b = svdup_n_u8(0x0F);
    const svint32_t mzero = svdup_n_s32(0);
    float sumf0 = 0.0f, sumf1 = 0.0f;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q4_all + i * 144;
        const uint8_t *y0 = q8_base + 0 * q8_stride + i * 292;
        const uint8_t *y1 = q8_base + 1 * q8_stride + i * 292;
        float yd0, yd1;
        memcpy(&yd0, y0, 4); memcpy(&yd1, y1, 4);
        float xd = f16_to_f32_fast(sve_rd16(x));
        float xm = f16_to_f32_fast(sve_rd16(x + 2));

        uint32_t u[4]; memcpy(u, x + 4, 12);
        uint32x2_t mins8 = {0, 0};
        mins8 = vset_lane_u32(u[1] & kmask1, mins8, 0);
        mins8 = vset_lane_u32(((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4), mins8, 1);
        u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
        u[0] &= kmask1;
        const int16x8_t mins = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(mins8)));

        const int16x8_t q8s0 = vpaddq_s16(vld1q_s16((const int16_t *) (y0 + 260)),
                                          vld1q_s16((const int16_t *) (y0 + 276)));
        int32x4_t prod0 = vaddq_s32(vmull_s16(vget_low_s16(q8s0), vget_low_s16(mins)),
                                    vmull_s16(vget_high_s16(q8s0), vget_high_s16(mins)));
        sumf0 -= yd0 * xm * vaddvq_s32(prod0);

        const int16x8_t q8s1 = vpaddq_s16(vld1q_s16((const int16_t *) (y1 + 260)),
                                          vld1q_s16((const int16_t *) (y1 + 276)));
        int32x4_t prod1 = vaddq_s32(vmull_s16(vget_low_s16(q8s1), vget_low_s16(mins)),
                                    vmull_s16(vget_high_s16(q8s1), vget_high_s16(mins)));
        sumf1 -= yd1 * xm * vaddvq_s32(prod1);

        const uint8_t *scales = (const uint8_t *) u;
        const uint8_t *q4 = x + 16;
        const int8_t *q80 = (const int8_t *) (y0 + 4);
        const int8_t *q81 = (const int8_t *) (y1 + 4);

        svint32_t lo1_0 = svdup_n_s32(0), lo2_0 = svdup_n_s32(0), hi1_0 = svdup_n_s32(0), hi2_0 = svdup_n_s32(0);
        svint32_t lo1_1 = svdup_n_s32(0), lo2_1 = svdup_n_s32(0), hi1_1 = svdup_n_s32(0), hi2_1 = svdup_n_s32(0);

        for (int j = 0; j < 4; j++) {
            svuint8_t raw0 = svld1_u8(p8, q4);
            svuint8_t raw1 = svld1_u8(p8, q4 + 16);
            svint8_t low0  = svreinterpret_s8_u8(svand_u8_x(p8, raw0, m4b));
            svint8_t low1  = svreinterpret_s8_u8(svand_u8_x(p8, raw1, m4b));
            svint8_t high0 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, raw0, 4));
            svint8_t high1 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, raw1, 4));
            int32_t sc_lo = scales[2 * j], sc_hi = scales[2 * j + 1];

            lo1_0 = svmla_n_s32_x(p32, lo1_0, svdot_s32(mzero, low0,  svld1_s8(p8, q80 +  0)), sc_lo);
            lo2_0 = svmla_n_s32_x(p32, lo2_0, svdot_s32(mzero, low1,  svld1_s8(p8, q80 + 16)), sc_lo);
            hi1_0 = svmla_n_s32_x(p32, hi1_0, svdot_s32(mzero, high0, svld1_s8(p8, q80 + 32)), sc_hi);
            hi2_0 = svmla_n_s32_x(p32, hi2_0, svdot_s32(mzero, high1, svld1_s8(p8, q80 + 48)), sc_hi);
            q80 += 64;

            lo1_1 = svmla_n_s32_x(p32, lo1_1, svdot_s32(mzero, low0,  svld1_s8(p8, q81 +  0)), sc_lo);
            lo2_1 = svmla_n_s32_x(p32, lo2_1, svdot_s32(mzero, low1,  svld1_s8(p8, q81 + 16)), sc_lo);
            hi1_1 = svmla_n_s32_x(p32, hi1_1, svdot_s32(mzero, high0, svld1_s8(p8, q81 + 32)), sc_hi);
            hi2_1 = svmla_n_s32_x(p32, hi2_1, svdot_s32(mzero, high1, svld1_s8(p8, q81 + 48)), sc_hi);
            q81 += 64;
            q4 += 32;
        }
        sumf0 += yd0 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_0, lo2_0), svadd_s32_x(p32, hi1_0, hi2_0)));
        sumf1 += yd1 * xd * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, lo1_1, lo2_1), svadd_s32_x(p32, hi1_1, hi2_1)));
    }
    out2[0] = sumf0;
    out2[1] = sumf1;
}

void q2h_dot_pair_sve128(const uint8_t *aq, const float *a2, const float *abias,
                         const uint8_t *r0, const uint8_t *r1, size_t npairs,
                         float *out0, float *out1) {
    const svbool_t p8 = svptrue_pat_b8(SV_VL16), p32 = svptrue_pat_b32(SV_VL4);
    const svint32_t z0 = svdup_n_s32(0);
    svfloat32_t v0 = svdup_n_f32(0.0f), v1 = svdup_n_f32(0.0f);
    float bias0 = 0.0f, bias1 = 0.0f;

    for (size_t p = 0; p < npairs; p++) {
        const uint8_t *ab0 = aq + (2u * p + 0u) * 34u;
        const uint8_t *ab1 = aq + (2u * p + 1u) * 34u;
        svint8_t a00 = svld1_s8(p8, (const int8_t *)(ab0 + 2));
        svint8_t a01 = svld1_s8(p8, (const int8_t *)(ab0 + 18));
        svint8_t a10 = svld1_s8(p8, (const int8_t *)(ab1 + 2));
        svint8_t a11 = svld1_s8(p8, (const int8_t *)(ab1 + 18));

        const uint8_t *p0 = r0 + p * 20u;
        const uint8_t *p1 = r1 + p * 20u;
        float d00 = f16_to_f32_fast(sve_rd16(p0 + 0)), d01 = f16_to_f32_fast(sve_rd16(p0 + 2));
        float d10 = f16_to_f32_fast(sve_rd16(p1 + 0)), d11 = f16_to_f32_fast(sve_rd16(p1 + 2));

        svuint8_t u0 = svld1_u8(p8, p0 + 4);
        svint8_t x00 = svreinterpret_s8_u8(svand_n_u8_x(p8, u0, 3));
        svint8_t x01 = svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, u0, 2), 3));
        svint8_t x10 = svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, u0, 4), 3));
        svint8_t x11 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, u0, 6));

        svuint8_t u1 = svld1_u8(p8, p1 + 4);
        svint8_t y00 = svreinterpret_s8_u8(svand_n_u8_x(p8, u1, 3));
        svint8_t y01 = svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, u1, 2), 3));
        svint8_t y10 = svreinterpret_s8_u8(svand_n_u8_x(p8, svlsr_n_u8_x(p8, u1, 4), 3));
        svint8_t y11 = svreinterpret_s8_u8(svlsr_n_u8_x(p8, u1, 6));

        float s_a0 = a2[2u * p + 0u], s_a1 = a2[2u * p + 1u];
        float b_a0 = abias[2u * p + 0u], b_a1 = abias[2u * p + 1u];

        v0 = svmla_n_f32_x(p32, v0, svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, a00, x00), svdot_s32(z0, a01, x01))), s_a0 * d00);
        v0 = svmla_n_f32_x(p32, v0, svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, a10, x10), svdot_s32(z0, a11, x11))), s_a1 * d01);
        bias0 += b_a0 * d00 + b_a1 * d01;

        v1 = svmla_n_f32_x(p32, v1, svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, a00, y00), svdot_s32(z0, a01, y01))), s_a0 * d10);
        v1 = svmla_n_f32_x(p32, v1, svcvt_f32_s32_x(p32, svadd_s32_x(p32, svdot_s32(z0, a10, y10), svdot_s32(z0, a11, y11))), s_a1 * d11);
        bias1 += b_a0 * d10 + b_a1 * d11;
    }
    *out0 = svaddv_f32(p32, v0) + bias0;
    *out1 = svaddv_f32(p32, v1) + bias1;
}

/* 1x4 `q2h` vocab-quad dot: loads `aq` ONCE per 64-element pair across 4 vocab rows. */
void q2h_quad_sve128(const uint8_t *aq, const float *a2, const float *abias,
                     const uint8_t *w4, size_t q2h_stride, size_t npairs,
                     float out4[4]) {
    const uint8x16_t m3 = vdupq_n_u8(3u);
    const int32x4_t z0  = vdupq_n_s32(0);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;
    const uint8_t *r0 = w4 + 0u * q2h_stride;
    const uint8_t *r1 = w4 + 1u * q2h_stride;
    const uint8_t *r2 = w4 + 2u * q2h_stride;
    const uint8_t *r3 = w4 + 3u * q2h_stride;

    for (size_t p = 0; p < npairs; p++) {
        const uint8_t *ab0 = aq + (2u * p + 0u) * 34u;
        const uint8_t *ab1 = aq + (2u * p + 1u) * 34u;
        int8x16_t a00 = vld1q_s8((const int8_t *)(ab0 + 2));
        int8x16_t a01 = vld1q_s8((const int8_t *)(ab0 + 18));
        int8x16_t a10 = vld1q_s8((const int8_t *)(ab1 + 2));
        int8x16_t a11 = vld1q_s8((const int8_t *)(ab1 + 18));
        float s_a0 = a2[2u * p + 0u], s_a1 = a2[2u * p + 1u];
        float b_a0 = abias[2u * p + 0u], b_a1 = abias[2u * p + 1u];

#define Q2H_QUAD_ROW(RPTR, VACC, BIAS) do { \
            const uint8_t *pr = (RPTR) + p * 20u; \
            float d0 = f16_to_f32_fast(sve_rd16(pr + 0)), d1 = f16_to_f32_fast(sve_rd16(pr + 2)); \
            uint8x16_t u = vld1q_u8(pr + 4); \
            int8x16_t x00 = vreinterpretq_s8_u8(vandq_u8(u, m3)); \
            int8x16_t x01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u, 2), m3)); \
            int8x16_t x10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u, 4), m3)); \
            int8x16_t x11 = vreinterpretq_s8_u8(vshrq_n_u8(u, 6)); \
            int32x4_t s0 = vaddq_s32(vdotq_s32(z0, a00, x00), vdotq_s32(z0, a01, x01)); \
            int32x4_t s1 = vaddq_s32(vdotq_s32(z0, a10, x10), vdotq_s32(z0, a11, x11)); \
            (VACC) = vfmaq_n_f32((VACC), vcvtq_f32_s32(s0), s_a0 * d0); \
            (VACC) = vfmaq_n_f32((VACC), vcvtq_f32_s32(s1), s_a1 * d1); \
            (BIAS) += b_a0 * d0 + b_a1 * d1; \
        } while (0)
        Q2H_QUAD_ROW(r0, v0, bias0);
        Q2H_QUAD_ROW(r1, v1, bias1);
        Q2H_QUAD_ROW(r2, v2, bias2);
        Q2H_QUAD_ROW(r3, v3, bias3);
#undef Q2H_QUAD_ROW
    }
    out4[0] = vaddvq_f32(v0) + bias0;
    out4[1] = vaddvq_f32(v1) + bias1;
    out4[2] = vaddvq_f32(v2) + bias2;
    out4[3] = vaddvq_f32(v3) + bias3;
}

/* 1x8 `q2h` coarse head (`M == 1`): loads `aq` ONCE across 8 vocab rows! */
void q2h_oct_sve128(const uint8_t *aq, const float *a2, const float *abias,
                    const uint8_t *w8, size_t q2h_stride, size_t npairs,
                    float out8[8]) {
    const uint8x16_t m3 = vdupq_n_u8(3u);
    const int32x4_t z0  = vdupq_n_s32(0);
    float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
    float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
    float32x4_t v4 = vdupq_n_f32(0.0f), v5 = vdupq_n_f32(0.0f);
    float32x4_t v6 = vdupq_n_f32(0.0f), v7 = vdupq_n_f32(0.0f);
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    const uint8_t *r0 = w8 + 0u * q2h_stride, *r1 = w8 + 1u * q2h_stride;
    const uint8_t *r2 = w8 + 2u * q2h_stride, *r3 = w8 + 3u * q2h_stride;
    const uint8_t *r4 = w8 + 4u * q2h_stride, *r5 = w8 + 5u * q2h_stride;
    const uint8_t *r6 = w8 + 6u * q2h_stride, *r7 = w8 + 7u * q2h_stride;

    for (size_t p = 0; p < npairs; p++) {
        if ((p & 3u) == 0u && p + 8u < npairs) {
            size_t poff = (p + 8u) * 20u;
            __builtin_prefetch(r0 + poff, 0, 1); __builtin_prefetch(r1 + poff, 0, 1);
            __builtin_prefetch(r2 + poff, 0, 1); __builtin_prefetch(r3 + poff, 0, 1);
            __builtin_prefetch(r4 + poff, 0, 1); __builtin_prefetch(r5 + poff, 0, 1);
            __builtin_prefetch(r6 + poff, 0, 1); __builtin_prefetch(r7 + poff, 0, 1);
        }
        const uint8_t *ab0 = aq + (2u * p + 0u) * 34u;
        const uint8_t *ab1 = aq + (2u * p + 1u) * 34u;
        int8x16_t a00 = vld1q_s8((const int8_t *)(ab0 + 2));
        int8x16_t a01 = vld1q_s8((const int8_t *)(ab0 + 18));
        int8x16_t a10 = vld1q_s8((const int8_t *)(ab1 + 2));
        int8x16_t a11 = vld1q_s8((const int8_t *)(ab1 + 18));
        float s_a0 = a2[2u * p + 0u], s_a1 = a2[2u * p + 1u];
        float b_a0 = abias[2u * p + 0u], b_a1 = abias[2u * p + 1u];

#define Q2H_OCT_ROW(RPTR, VACC, BIAS) do { \
            const uint8_t *pr = (RPTR) + p * 20u; \
            float d0 = f16_to_f32_fast(sve_rd16(pr + 0)), d1 = f16_to_f32_fast(sve_rd16(pr + 2)); \
            uint8x16_t u = vld1q_u8(pr + 4); \
            int8x16_t x00 = vreinterpretq_s8_u8(vandq_u8(u, m3)); \
            int8x16_t x01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u, 2), m3)); \
            int8x16_t x10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u, 4), m3)); \
            int8x16_t x11 = vreinterpretq_s8_u8(vshrq_n_u8(u, 6)); \
            int32x4_t s0 = vaddq_s32(vdotq_s32(z0, a00, x00), vdotq_s32(z0, a01, x01)); \
            int32x4_t s1 = vaddq_s32(vdotq_s32(z0, a10, x10), vdotq_s32(z0, a11, x11)); \
            (VACC) = vfmaq_n_f32((VACC), vcvtq_f32_s32(s0), s_a0 * d0); \
            (VACC) = vfmaq_n_f32((VACC), vcvtq_f32_s32(s1), s_a1 * d1); \
            (BIAS) += b_a0 * d0 + b_a1 * d1; \
        } while (0)
        Q2H_OCT_ROW(r0, v0, b0); Q2H_OCT_ROW(r1, v1, b1);
        Q2H_OCT_ROW(r2, v2, b2); Q2H_OCT_ROW(r3, v3, b3);
        Q2H_OCT_ROW(r4, v4, b4); Q2H_OCT_ROW(r5, v5, b5);
        Q2H_OCT_ROW(r6, v6, b6); Q2H_OCT_ROW(r7, v7, b7);
#undef Q2H_OCT_ROW
    }
    out8[0] = vaddvq_f32(v0) + b0; out8[1] = vaddvq_f32(v1) + b1;
    out8[2] = vaddvq_f32(v2) + b2; out8[3] = vaddvq_f32(v3) + b3;
    out8[4] = vaddvq_f32(v4) + b4; out8[5] = vaddvq_f32(v5) + b5;
    out8[6] = vaddvq_f32(v6) + b6; out8[7] = vaddvq_f32(v7) + b7;
}

/* Mx4 `q2h` multi-row head (`M = 1..8`): unpacks 4 vocab rows ONCE in registers across all `M` tokens! */
void q2h_mx4_sve128(const uint8_t *aq_base, size_t aq_stride,
                    const float *a2_base, size_t a_stride, const float *abias_base,
                    size_t M, const uint8_t *w4, size_t q2h_stride, size_t npairs,
                    float *out_m4) {
    const uint8x16_t m3 = vdupq_n_u8(3u);
    const int32x4_t z0  = vdupq_n_s32(0);
    float32x4_t acc[8][4];
    float bias[8][4];
    for (size_t m = 0; m < M; m++) {
        for (size_t d = 0; d < 4u; d++) {
            acc[m][d]  = vdupq_n_f32(0.0f);
            bias[m][d] = 0.0f;
        }
    }

    const uint8_t *r0 = w4 + 0u * q2h_stride;
    const uint8_t *r1 = w4 + 1u * q2h_stride;
    const uint8_t *r2 = w4 + 2u * q2h_stride;
    const uint8_t *r3 = w4 + 3u * q2h_stride;

    for (size_t p = 0; p < npairs; p++) {
        const uint8_t *p0 = r0 + p * 20u, *p1 = r1 + p * 20u;
        const uint8_t *p2 = r2 + p * 20u, *p3 = r3 + p * 20u;
        float d00 = f16_to_f32_fast(sve_rd16(p0 + 0)), d01 = f16_to_f32_fast(sve_rd16(p0 + 2));
        float d10 = f16_to_f32_fast(sve_rd16(p1 + 0)), d11 = f16_to_f32_fast(sve_rd16(p1 + 2));
        float d20 = f16_to_f32_fast(sve_rd16(p2 + 0)), d21 = f16_to_f32_fast(sve_rd16(p2 + 2));
        float d30 = f16_to_f32_fast(sve_rd16(p3 + 0)), d31 = f16_to_f32_fast(sve_rd16(p3 + 2));

        uint8x16_t u0 = vld1q_u8(p0 + 4), u1 = vld1q_u8(p1 + 4);
        uint8x16_t u2 = vld1q_u8(p2 + 4), u3 = vld1q_u8(p3 + 4);
        int8x16_t x0_00 = vreinterpretq_s8_u8(vandq_u8(u0, m3)), x0_01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u0, 2), m3));
        int8x16_t x0_10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u0, 4), m3)), x0_11 = vreinterpretq_s8_u8(vshrq_n_u8(u0, 6));
        int8x16_t x1_00 = vreinterpretq_s8_u8(vandq_u8(u1, m3)), x1_01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u1, 2), m3));
        int8x16_t x1_10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u1, 4), m3)), x1_11 = vreinterpretq_s8_u8(vshrq_n_u8(u1, 6));
        int8x16_t x2_00 = vreinterpretq_s8_u8(vandq_u8(u2, m3)), x2_01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u2, 2), m3));
        int8x16_t x2_10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u2, 4), m3)), x2_11 = vreinterpretq_s8_u8(vshrq_n_u8(u2, 6));
        int8x16_t x3_00 = vreinterpretq_s8_u8(vandq_u8(u3, m3)), x3_01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u3, 2), m3));
        int8x16_t x3_10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(u3, 4), m3)), x3_11 = vreinterpretq_s8_u8(vshrq_n_u8(u3, 6));

        for (size_t m = 0; m < M; m++) {
            const uint8_t *aq = aq_base + m * aq_stride;
            const uint8_t *ab0 = aq + (2u * p + 0u) * 34u;
            const uint8_t *ab1 = aq + (2u * p + 1u) * 34u;
            int8x16_t a00 = vld1q_s8((const int8_t *)(ab0 + 2));
            int8x16_t a01 = vld1q_s8((const int8_t *)(ab0 + 18));
            int8x16_t a10 = vld1q_s8((const int8_t *)(ab1 + 2));
            int8x16_t a11 = vld1q_s8((const int8_t *)(ab1 + 18));
            float s_a0 = a2_base[m * a_stride + 2u * p + 0u];
            float s_a1 = a2_base[m * a_stride + 2u * p + 1u];
            float b_a0 = abias_base[m * a_stride + 2u * p + 0u];
            float b_a1 = abias_base[m * a_stride + 2u * p + 1u];

            acc[m][0] = vfmaq_n_f32(acc[m][0], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a00, x0_00), vdotq_s32(z0, a01, x0_01))), s_a0 * d00);
            acc[m][0] = vfmaq_n_f32(acc[m][0], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a10, x0_10), vdotq_s32(z0, a11, x0_11))), s_a1 * d01);
            bias[m][0] += b_a0 * d00 + b_a1 * d01;

            acc[m][1] = vfmaq_n_f32(acc[m][1], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a00, x1_00), vdotq_s32(z0, a01, x1_01))), s_a0 * d10);
            acc[m][1] = vfmaq_n_f32(acc[m][1], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a10, x1_10), vdotq_s32(z0, a11, x1_11))), s_a1 * d11);
            bias[m][1] += b_a0 * d10 + b_a1 * d11;

            acc[m][2] = vfmaq_n_f32(acc[m][2], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a00, x2_00), vdotq_s32(z0, a01, x2_01))), s_a0 * d20);
            acc[m][2] = vfmaq_n_f32(acc[m][2], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a10, x2_10), vdotq_s32(z0, a11, x2_11))), s_a1 * d21);
            bias[m][2] += b_a0 * d20 + b_a1 * d21;

            acc[m][3] = vfmaq_n_f32(acc[m][3], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a00, x3_00), vdotq_s32(z0, a01, x3_01))), s_a0 * d30);
            acc[m][3] = vfmaq_n_f32(acc[m][3], vcvtq_f32_s32(vaddq_s32(vdotq_s32(z0, a10, x3_10), vdotq_s32(z0, a11, x3_11))), s_a1 * d31);
            bias[m][3] += b_a0 * d30 + b_a1 * d31;
        }
    }

    for (size_t m = 0; m < M; m++) {
        for (size_t d = 0; d < 4u; d++) {
            out_m4[m * 4u + d] = vaddvq_f32(acc[m][d]) + bias[m][d];
        }
    }
}
#endif /* __ARM_FEATURE_SVE */

#ifdef __ARM_FEATURE_MATMUL_INT8
static inline uint16_t i8mm_rd16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

void cix_q8_pack2(const uint8_t *aq, size_t aq_stride, size_t valid_m, size_t nb,
                  cix_q8_pack2_blk *out) {
    const int64x2_t z64 = vdupq_n_s64(0);
    const size_t n_grp = (valid_m + 1u) / 2u;
    for (size_t g = 0; g < n_grp; g++) {
        const size_t m0 = 2u * g;
        const uint8_t *r0 = aq + m0 * aq_stride;
        const uint8_t *r1 = (m0 + 1u < valid_m) ? (r0 + aq_stride) : NULL;
        cix_q8_pack2_blk *dst = out + g * nb;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *p0 = r0 + b * 34u;
            dst[b].d0 = f16_to_f32_fast(i8mm_rd16(p0));
            int64x2_t a0_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 2)));
            int64x2_t a0_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 18)));
            int64x2_t a1_lo = z64, a1_hi = z64;
            if (r1) {
                const uint8_t *p1 = r1 + b * 34u;
                dst[b].d1 = f16_to_f32_fast(i8mm_rd16(p1));
                a1_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 2)));
                a1_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 18)));
            } else {
                dst[b].d1 = 0.0f;
            }
            vst1q_s8(dst[b].qs[0], vreinterpretq_s8_s64(vzip1q_s64(a0_lo, a1_lo)));
            vst1q_s8(dst[b].qs[1], vreinterpretq_s8_s64(vzip2q_s64(a0_lo, a1_lo)));
            vst1q_s8(dst[b].qs[2], vreinterpretq_s8_s64(vzip1q_s64(a0_hi, a1_hi)));
            vst1q_s8(dst[b].qs[3], vreinterpretq_s8_s64(vzip2q_s64(a0_hi, a1_hi)));
        }
    }
}

/* Armv8.6 I8MM `vmmlaq_s32` (`M = 1..8` x `N = 4` Q8_0 columns, 32 int8 MACs/instruction,
 * zero horizontal reductions across `nb` blocks!). */
void cix_q8_pack_mx4_i8mm(const cix_q8_pack2_blk *pk, size_t nb_stride,
                          size_t valid_m,
                          const uint8_t *b0, const uint8_t *b1,
                          const uint8_t *b2, const uint8_t *b3,
                          size_t nb, float *out_c, size_t ldc) {
    const size_t n_grp = (valid_m + 1u) / 2u;
    float32x4_t f01[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    float32x4_t f23[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    const int32x4_t z32 = vdupq_n_s32(0);

    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p0 = b0 + b * 34u, *p1 = b1 + b * 34u;
        const uint8_t *p2 = b2 + b * 34u, *p3 = b3 + b * 34u;
        float bd0 = f16_to_f32_fast(i8mm_rd16(p0)), bd1 = f16_to_f32_fast(i8mm_rd16(p1));
        float bd2 = f16_to_f32_fast(i8mm_rd16(p2)), bd3 = f16_to_f32_fast(i8mm_rd16(p3));
        float32x4_t vbd01 = { bd0, bd1, bd0, bd1 };
        float32x4_t vbd23 = { bd2, bd3, bd2, bd3 };

        int64x2_t b0_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 2)));
        int64x2_t b0_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 18)));
        int64x2_t b1_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 2)));
        int64x2_t b1_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 18)));
        int8x16_t w01_0 = vreinterpretq_s8_s64(vzip1q_s64(b0_lo, b1_lo));
        int8x16_t w01_1 = vreinterpretq_s8_s64(vzip2q_s64(b0_lo, b1_lo));
        int8x16_t w01_2 = vreinterpretq_s8_s64(vzip1q_s64(b0_hi, b1_hi));
        int8x16_t w01_3 = vreinterpretq_s8_s64(vzip2q_s64(b0_hi, b1_hi));

        int64x2_t b2_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p2 + 2)));
        int64x2_t b2_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p2 + 18)));
        int64x2_t b3_lo = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p3 + 2)));
        int64x2_t b3_hi = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p3 + 18)));
        int8x16_t w23_0 = vreinterpretq_s8_s64(vzip1q_s64(b2_lo, b3_lo));
        int8x16_t w23_1 = vreinterpretq_s8_s64(vzip2q_s64(b2_lo, b3_lo));
        int8x16_t w23_2 = vreinterpretq_s8_s64(vzip1q_s64(b2_hi, b3_hi));
        int8x16_t w23_3 = vreinterpretq_s8_s64(vzip2q_s64(b2_hi, b3_hi));

        for (size_t g = 0; g < n_grp; g++) {
            const cix_q8_pack2_blk *ab = pk + g * nb_stride + b;
            int8x16_t a0 = vld1q_s8(ab->qs[0]), a1 = vld1q_s8(ab->qs[1]);
            int8x16_t a2 = vld1q_s8(ab->qs[2]), a3 = vld1q_s8(ab->qs[3]);
            int32x4_t s01 = vmmlaq_s32(z32, a0, w01_0);
            s01 = vmmlaq_s32(s01, a1, w01_1);
            s01 = vmmlaq_s32(s01, a2, w01_2);
            s01 = vmmlaq_s32(s01, a3, w01_3);
            int32x4_t s23 = vmmlaq_s32(z32, a0, w23_0);
            s23 = vmmlaq_s32(s23, a1, w23_1);
            s23 = vmmlaq_s32(s23, a2, w23_2);
            s23 = vmmlaq_s32(s23, a3, w23_3);

            float32x4_t vad = { ab->d0, ab->d0, ab->d1, ab->d1 };
            f01[g] = vfmaq_f32(f01[g], vcvtq_f32_s32(s01), vmulq_f32(vad, vbd01));
            f23[g] = vfmaq_f32(f23[g], vcvtq_f32_s32(s23), vmulq_f32(vad, vbd23));
        }
    }

    for (size_t g = 0; g < n_grp; g++) {
        size_t m0 = 2u * g;
        float t01[4], t23[4];
        vst1q_f32(t01, f01[g]);
        vst1q_f32(t23, f23[g]);
        out_c[m0 * ldc + 0u] = t01[0];
        out_c[m0 * ldc + 1u] = t01[1];
        out_c[m0 * ldc + 2u] = t23[0];
        out_c[m0 * ldc + 3u] = t23[1];
        if (m0 + 1u < valid_m) {
            out_c[(m0 + 1u) * ldc + 0u] = t01[2];
            out_c[(m0 + 1u) * ldc + 1u] = t01[3];
            out_c[(m0 + 1u) * ldc + 2u] = t23[2];
            out_c[(m0 + 1u) * ldc + 3u] = t23[3];
        }
    }
}

typedef struct {
    float   yd0, yd1;
    int16_t bsums0[16];
    int16_t bsums1[16];
    int8_t  qs[32][16]; /* 32 x [m0(8B) | m1(8B)] = 256 elements x 2 rows */
} cix_q8k_pack2_blk;

static inline void cix_pack_q8k_pair(const uint8_t *y0, const uint8_t *y1,
                                     size_t nb, cix_q8k_pack2_blk *dst) {
    const int64x2_t z64 = vdupq_n_s64(0);
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *p0 = y0 + b * 292u;
        memcpy(&dst[b].yd0, p0, 4u);
        memcpy(dst[b].bsums0, p0 + 260u, 32u);
        if (y1) {
            const uint8_t *p1 = y1 + b * 292u;
            memcpy(&dst[b].yd1, p1, 4u);
            memcpy(dst[b].bsums1, p1 + 260u, 32u);
        } else {
            dst[b].yd1 = 0.0f;
            memset(dst[b].bsums1, 0, 32u);
        }
        const int8_t *q0 = (const int8_t *)(p0 + 4u);
        const int8_t *q1 = y1 ? (const int8_t *)(y1 + b * 292u + 4u) : NULL;
        for (int c = 0; c < 16; c++) {
            int64x2_t v0 = vreinterpretq_s64_s8(vld1q_s8(q0 + c * 16));
            int64x2_t v1 = q1 ? vreinterpretq_s64_s8(vld1q_s8(q1 + c * 16)) : z64;
            vst1q_s8(dst[b].qs[2 * c + 0], vreinterpretq_s8_s64(vzip1q_s64(v0, v1)));
            vst1q_s8(dst[b].qs[2 * c + 1], vreinterpretq_s8_s64(vzip2q_s64(v0, v1)));
        }
    }
}

/* Four verification rows by two vocabulary columns. Interleave the compressed
 * bytes first; both activation pairs then reuse the same unpacked weights.
 * Keep the two block FMAs and the bias FMAs in the original order. */
static inline void q2h_four_by_two(const cix_q8_pack2_blk *pk, size_t stride,
                                   const float *a2, const float *bias, size_t as,
                                   const uint8_t *w, size_t ws, size_t pairs,
                                   size_t rows, float *out) {
    float32x4_t sum[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
    float32x4_t offset[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
    const uint8x16_t mask = vdupq_n_u8(3);
    for (size_t p = 0; p < pairs; ++p, w += 20) {
        uint64x2_t x = vreinterpretq_u64_u8(vld1q_u8(w + 4));
        uint64x2_t y = vreinterpretq_u64_u8(vld1q_u8(w + ws + 4));
        uint8x16_t lo = vreinterpretq_u8_u64(vzip1q_u64(x, y));
        uint8x16_t hi = vreinterpretq_u8_u64(vzip2q_u64(x, y));
        for (size_t h = 0; h < 2; ++h) {
            const size_t b = 2*p + h;
            float d0 = f16_to_f32_fast(i8mm_rd16(w + 2*h));
            float d1 = f16_to_f32_fast(i8mm_rd16(w + ws + 2*h));
            float32x4_t wd = {d0, d0, d1, d1};
            uint8x16_t q0 = vandq_u8(lo, mask), q1 = vandq_u8(hi, mask);
            uint8x16_t q2 = vandq_u8(vshrq_n_u8(lo, 2), mask), q3 = vandq_u8(vshrq_n_u8(hi, 2), mask);
            for (size_t g = 0; g < 2; ++g) {
                const cix_q8_pack2_blk *a = pk + g*stride + b;
                int32x4_t s = vusmmlaq_s32(vdupq_n_s32(0), q0, vld1q_s8(a->qs[0]));
                s = vusmmlaq_s32(s, q1, vld1q_s8(a->qs[1]));
                s = vusmmlaq_s32(s, q2, vld1q_s8(a->qs[2]));
                s = vusmmlaq_s32(s, q3, vld1q_s8(a->qs[3]));
                const size_t i = 2*g*as + b, j = (2*g+1 < rows) ? i+as : i;
                float32x4_t ad = {a2[i], a2[j], a2[i], a2[j]};
                float32x4_t ab = {bias[i], bias[j], bias[i], bias[j]};
                sum[g] = vfmaq_f32(sum[g], vcvtq_f32_s32(s), vmulq_f32(wd, ad));
                offset[g] = vfmaq_f32(offset[g], wd, ab);
            }
            lo = vshrq_n_u8(lo, 4);
            hi = vshrq_n_u8(hi, 4);
        }
    }
    for (size_t g = 0; g < 2; ++g) {
        float32x4_t v = vaddq_f32(sum[g], offset[g]);
        float32x2x2_t t = vzip_f32(vget_low_f32(v), vget_high_f32(v));
        vst1_f32(out + g*8, t.val[0]);
        if (2*g+1 < rows) vst1_f32(out + g*8 + 4, t.val[1]);
    }
}

/* Armv8.6 I8MM coarse head for one to eight rows. */
void cix_q2h_mx4_i8mm(const cix_q8_pack2_blk *pk, size_t nb_stride,
                      const float *a2_base, size_t a_stride, const float *abias_base,
                      size_t valid_m, const uint8_t *w4, size_t q2h_stride, size_t npairs,
                      float *out_m4) {
    const uint8x16_t m3  = vdupq_n_u8(3u);
    const int32x4_t  z32 = vdupq_n_s32(0);
    const uint8_t *r0 = w4 + 0u * q2h_stride, *r1 = w4 + 1u * q2h_stride;
    const uint8_t *r2 = w4 + 2u * q2h_stride, *r3 = w4 + 3u * q2h_stride;

    if (valid_m <= 2u) {
        /* Hot path (`M == 2` MTP verify): 100% in 2 FP32x4 + 2 bias FP32x4 registers! */
        float32x4_t acc01 = vdupq_n_f32(0.0f), acc23 = vdupq_n_f32(0.0f);
        float32x4_t bi01  = vdupq_n_f32(0.0f), bi23  = vdupq_n_f32(0.0f);
        const float *a2_0 = a2_base, *a2_1 = (valid_m > 1u) ? (a2_base + a_stride) : a2_base;
        const float *ab_0 = abias_base, *ab_1 = (valid_m > 1u) ? (abias_base + a_stride) : abias_base;

        for (size_t p = 0; p < npairs; p++) {
            const uint8_t *p0 = r0 + p * 20u, *p1 = r1 + p * 20u;
            const uint8_t *p2 = r2 + p * 20u, *p3 = r3 + p * 20u;
            float d00 = f16_to_f32_fast(i8mm_rd16(p0 + 0)), d01 = f16_to_f32_fast(i8mm_rd16(p0 + 2));
            float d10 = f16_to_f32_fast(i8mm_rd16(p1 + 0)), d11 = f16_to_f32_fast(i8mm_rd16(p1 + 2));
            float d20 = f16_to_f32_fast(i8mm_rd16(p2 + 0)), d21 = f16_to_f32_fast(i8mm_rd16(p2 + 2));
            float d30 = f16_to_f32_fast(i8mm_rd16(p3 + 0)), d31 = f16_to_f32_fast(i8mm_rd16(p3 + 2));

            uint8x16_t u0 = vld1q_u8(p0 + 4), u1 = vld1q_u8(p1 + 4);
            uint8x16_t u2 = vld1q_u8(p2 + 4), u3 = vld1q_u8(p3 + 4);
            const cix_q8_pack2_blk *ap0 = &pk[2u * p + 0u];
            const cix_q8_pack2_blk *ap1 = &pk[2u * p + 1u];
            int8x16_t a0_0 = vld1q_s8(ap0->qs[0]), a0_1 = vld1q_s8(ap0->qs[1]);
            int8x16_t a0_2 = vld1q_s8(ap0->qs[2]), a0_3 = vld1q_s8(ap0->qs[3]);
            int8x16_t a1_0 = vld1q_s8(ap1->qs[0]), a1_1 = vld1q_s8(ap1->qs[1]);
            int8x16_t a1_2 = vld1q_s8(ap1->qs[2]), a1_3 = vld1q_s8(ap1->qs[3]);

            float32x4_t va2_s0 = { a2_0[2u * p + 0u], a2_1[2u * p + 0u], a2_0[2u * p + 0u], a2_1[2u * p + 0u] };
            float32x4_t va2_s1 = { a2_0[2u * p + 1u], a2_1[2u * p + 1u], a2_0[2u * p + 1u], a2_1[2u * p + 1u] };
            float32x4_t vab_s0 = { ab_0[2u * p + 0u], ab_1[2u * p + 0u], ab_0[2u * p + 0u], ab_1[2u * p + 0u] };
            float32x4_t vab_s1 = { ab_0[2u * p + 1u], ab_1[2u * p + 1u], ab_0[2u * p + 1u], ab_1[2u * p + 1u] };

#define Q2H_PAIR_STEP(UA, UB, DA0, DB0, DA1, DB1, ACC, BI) do { \
                uint64x2_t x00a = vreinterpretq_u64_u8(vandq_u8((UA), m3)),               x00b = vreinterpretq_u64_u8(vandq_u8((UB), m3)); \
                uint64x2_t x01a = vreinterpretq_u64_u8(vandq_u8(vshrq_n_u8((UA), 2), m3)), x01b = vreinterpretq_u64_u8(vandq_u8(vshrq_n_u8((UB), 2), m3)); \
                uint64x2_t x10a = vreinterpretq_u64_u8(vandq_u8(vshrq_n_u8((UA), 4), m3)), x10b = vreinterpretq_u64_u8(vandq_u8(vshrq_n_u8((UB), 4), m3)); \
                uint64x2_t x11a = vreinterpretq_u64_u8(vshrq_n_u8((UA), 6)),               x11b = vreinterpretq_u64_u8(vshrq_n_u8((UB), 6)); \
                int32x4_t s0 = vusmmlaq_s32(z32, vreinterpretq_u8_u64(vzip1q_u64(x00a, x00b)), a0_0); \
                s0 = vusmmlaq_s32(s0, vreinterpretq_u8_u64(vzip2q_u64(x00a, x00b)), a0_1); \
                s0 = vusmmlaq_s32(s0, vreinterpretq_u8_u64(vzip1q_u64(x01a, x01b)), a0_2); \
                s0 = vusmmlaq_s32(s0, vreinterpretq_u8_u64(vzip2q_u64(x01a, x01b)), a0_3); \
                int32x4_t s1 = vusmmlaq_s32(z32, vreinterpretq_u8_u64(vzip1q_u64(x10a, x10b)), a1_0); \
                s1 = vusmmlaq_s32(s1, vreinterpretq_u8_u64(vzip2q_u64(x10a, x10b)), a1_1); \
                s1 = vusmmlaq_s32(s1, vreinterpretq_u8_u64(vzip1q_u64(x11a, x11b)), a1_2); \
                s1 = vusmmlaq_s32(s1, vreinterpretq_u8_u64(vzip2q_u64(x11a, x11b)), a1_3); \
                float32x4_t vd0 = { (DA0), (DA0), (DB0), (DB0) }; \
                float32x4_t vd1 = { (DA1), (DA1), (DB1), (DB1) }; \
                (ACC) = vfmaq_f32((ACC), vcvtq_f32_s32(s0), vmulq_f32(vd0, va2_s0)); \
                (ACC) = vfmaq_f32((ACC), vcvtq_f32_s32(s1), vmulq_f32(vd1, va2_s1)); \
                (BI)  = vfmaq_f32((BI), vd0, vab_s0); \
                (BI)  = vfmaq_f32((BI), vd1, vab_s1); \
            } while (0)
            Q2H_PAIR_STEP(u0, u1, d00, d10, d01, d11, acc01, bi01);
            Q2H_PAIR_STEP(u2, u3, d20, d30, d21, d31, acc23, bi23);
        }
        float o01[4], o23[4];
        vst1q_f32(o01, vaddq_f32(acc01, bi01));
        vst1q_f32(o23, vaddq_f32(acc23, bi23));
        /* Layout: [r0.m0, r0.m1, r1.m0, r1.m1] */
        out_m4[0] = o01[0]; out_m4[1] = o01[2]; out_m4[2] = o23[0]; out_m4[3] = o23[2];
        if (valid_m > 1u) {
            out_m4[4] = o01[1]; out_m4[5] = o01[3]; out_m4[6] = o23[1]; out_m4[7] = o23[3];
        }
        return;
    }

    const size_t rows = valid_m < 4 ? valid_m : 4;
    for (size_t c = 0; c < 4; c += 2)
        q2h_four_by_two(pk, nb_stride, a2_base, abias_base, a_stride, w4 + c*q2h_stride,
                        q2h_stride, npairs, rows, out_m4 + c);
    if (valid_m > 4)
        cix_q2h_mx4_i8mm(pk + 2*nb_stride, nb_stride, a2_base + 4*a_stride, a_stride,
                         abias_base + 4*a_stride, valid_m - 4, w4, q2h_stride, npairs, out_m4 + 16);
#undef Q2H_PAIR_STEP
}

/* Armv8.6 `vusmmlaq_s32` (`M >= 2`, even `N`, `nb <= 8`): unpacks each Q4_K weight pair ONCE across
 * up to 64 input rows and multiplies unsigned 4-bit nibbles by signed Q8_K activations at 32 MACs/insn! */
int cix_q4k_mm_i8mm_ex(const uint8_t *A_q8k, const size_t *row_indices, const uint8_t *B_q4k,
                       float *C, size_t M, size_t N, size_t ldc, size_t nb) {
    if (!A_q8k || !B_q4k || !C || M < 2u || (N & 1u) != 0u || nb == 0 || nb > 8u) return -1;
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const size_t rba = nb * 292u;
    const size_t rbb = nb * 144u;
    const size_t n_pairs = N / 2u;
    const size_t m_strip = 64u;
    cix_q8k_pack2_blk apk_stk[32 * 8]; /* 32 row-pairs x 8 superblocks = 149 KiB */
    int nonfinite = 0;

    for (size_t m0 = 0; m0 < M; m0 += m_strip) {
        const size_t m_len = (m0 + m_strip <= M) ? m_strip : (M - m0);
        const size_t n_mp  = (m_len + 1u) / 2u;
        for (size_t mp = 0; mp < n_mp; mp++) {
            const size_t rm = m0 + 2u * mp;
            const size_t idx0 = row_indices ? row_indices[rm] : rm;
            const uint8_t *y0 = A_q8k + idx0 * rba;
            const uint8_t *y1 = NULL;
            if (rm + 1u < m0 + m_len) {
                const size_t idx1 = row_indices ? row_indices[rm + 1u] : (rm + 1u);
                y1 = A_q8k + idx1 * rba;
            }
            cix_pack_q8k_pair(y0, y1, nb, apk_stk + mp * nb);
        }

#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && (N * m_len * nb * 256u >= 131072u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = n_pairs;
            qwen4_omp_range(n_pairs, tid, nth, &p_beg, &p_end);
            const uint8x16_t m4b = vdupq_n_u8(0x0Fu);
            const int32x4_t  z32 = vdupq_n_s32(0);

            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                const uint8_t *x0_all = B_q4k + (n + 0u) * rbb;
                const uint8_t *x1_all = B_q4k + (n + 1u) * rbb;
                float sumf[32][4];
                memset(sumf, 0, n_mp * sizeof(sumf[0]));

                for (size_t b = 0; b < nb; b++) {
                    const uint8_t *x0 = x0_all + b * 144u;
                    const uint8_t *x1 = x1_all + b * 144u;
                    float xd0 = f16_to_f32_fast(i8mm_rd16(x0)), xm0 = f16_to_f32_fast(i8mm_rd16(x0 + 2));
                    float xd1 = f16_to_f32_fast(i8mm_rd16(x1)), xm1 = f16_to_f32_fast(i8mm_rd16(x1 + 2));

                    uint32_t u0[4], u1[4];
                    memcpy(u0, x0 + 4, 12); memcpy(u1, x1 + 4, 12);
                    uint32x2_t m0_8 = {0, 0}, m1_8 = {0, 0};
                    m0_8 = vset_lane_u32(u0[1] & kmask1, m0_8, 0);
                    m0_8 = vset_lane_u32(((u0[2] >> 4) & kmask2) | (((u0[1] >> 6) & kmask3) << 4), m0_8, 1);
                    u0[1] = (u0[2] & kmask2) | (((u0[0] >> 6) & kmask3) << 4);
                    u0[0] &= kmask1;
                    m1_8 = vset_lane_u32(u1[1] & kmask1, m1_8, 0);
                    m1_8 = vset_lane_u32(((u1[2] >> 4) & kmask2) | (((u1[1] >> 6) & kmask3) << 4), m1_8, 1);
                    u1[1] = (u1[2] & kmask2) | (((u1[0] >> 6) & kmask3) << 4);
                    u1[0] &= kmask1;

                    const int16x8_t mins0 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m0_8)));
                    const int16x8_t mins1 = vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(m1_8)));
                    const uint8_t *sc0 = (const uint8_t *) u0, *sc1 = (const uint8_t *) u1;

                    /* Unpack & 64-bit-zip `(x0, x1)` nibbles ONCE across all `n_mp` activation pairs! */
                    uint8x16_t wt_zip[32];
                    const uint8_t *q40 = x0 + 16u, *q41 = x1 + 16u;
                    for (int j = 0; j < 4; j++) {
                        uint8x16_t r00 = vld1q_u8(q40 + 0), r01 = vld1q_u8(q40 + 16);
                        uint8x16_t r10 = vld1q_u8(q41 + 0), r11 = vld1q_u8(q41 + 16);
                        uint64x2_t l00 = vreinterpretq_u64_u8(vandq_u8(r00, m4b));
                        uint64x2_t l10 = vreinterpretq_u64_u8(vandq_u8(r10, m4b));
                        uint64x2_t l01 = vreinterpretq_u64_u8(vandq_u8(r01, m4b));
                        uint64x2_t l11 = vreinterpretq_u64_u8(vandq_u8(r11, m4b));
                        uint64x2_t h00 = vreinterpretq_u64_u8(vshrq_n_u8(r00, 4));
                        uint64x2_t h10 = vreinterpretq_u64_u8(vshrq_n_u8(r10, 4));
                        uint64x2_t h01 = vreinterpretq_u64_u8(vshrq_n_u8(r01, 4));
                        uint64x2_t h11 = vreinterpretq_u64_u8(vshrq_n_u8(r11, 4));
                        wt_zip[j * 8 + 0] = vreinterpretq_u8_u64(vzip1q_u64(l00, l10));
                        wt_zip[j * 8 + 1] = vreinterpretq_u8_u64(vzip2q_u64(l00, l10));
                        wt_zip[j * 8 + 2] = vreinterpretq_u8_u64(vzip1q_u64(l01, l11));
                        wt_zip[j * 8 + 3] = vreinterpretq_u8_u64(vzip2q_u64(l01, l11));
                        wt_zip[j * 8 + 4] = vreinterpretq_u8_u64(vzip1q_u64(h00, h10));
                        wt_zip[j * 8 + 5] = vreinterpretq_u8_u64(vzip2q_u64(h00, h10));
                        wt_zip[j * 8 + 6] = vreinterpretq_u8_u64(vzip1q_u64(h01, h11));
                        wt_zip[j * 8 + 7] = vreinterpretq_u8_u64(vzip2q_u64(h01, h11));
                        q40 += 32u; q41 += 32u;
                    }

                    for (size_t mp = 0; mp < n_mp; mp++) {
                        const cix_q8k_pack2_blk *ab = &apk_stk[mp * nb + b];
                        const int16x8_t q8s0 = vpaddq_s16(vld1q_s16(ab->bsums0), vld1q_s16(ab->bsums0 + 8));
                        const int16x8_t q8s1 = vpaddq_s16(vld1q_s16(ab->bsums1), vld1q_s16(ab->bsums1 + 8));
                        int32_t mdot00 = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s0), vget_low_s16(mins0)),
                                                              vmull_s16(vget_high_s16(q8s0), vget_high_s16(mins0))));
                        int32_t mdot01 = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s1), vget_low_s16(mins0)),
                                                              vmull_s16(vget_high_s16(q8s1), vget_high_s16(mins0))));
                        int32_t mdot10 = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s0), vget_low_s16(mins1)),
                                                              vmull_s16(vget_high_s16(q8s0), vget_high_s16(mins1))));
                        int32_t mdot11 = vaddvq_s32(vaddq_s32(vmull_s16(vget_low_s16(q8s1), vget_low_s16(mins1)),
                                                              vmull_s16(vget_high_s16(q8s1), vget_high_s16(mins1))));

                        int32x4_t tot = z32;
                        for (int sb = 0; sb < 8; sb++) {
                            int32x4_t sub = vusmmlaq_s32(z32, wt_zip[sb * 4 + 0], vld1q_s8(ab->qs[sb * 4 + 0]));
                            sub = vusmmlaq_s32(sub, wt_zip[sb * 4 + 1], vld1q_s8(ab->qs[sb * 4 + 1]));
                            sub = vusmmlaq_s32(sub, wt_zip[sb * 4 + 2], vld1q_s8(ab->qs[sb * 4 + 2]));
                            sub = vusmmlaq_s32(sub, wt_zip[sb * 4 + 3], vld1q_s8(ab->qs[sb * 4 + 3]));
                            int32x4_t vsc = { (int32_t) sc0[sb], (int32_t) sc0[sb], (int32_t) sc1[sb], (int32_t) sc1[sb] };
                            tot = vmlaq_s32(tot, sub, vsc);
                        }
                        int32_t t4[4];
                        vst1q_s32(t4, tot);
                        /* `tot` layout: [w0.a0, w0.a1, w1.a0, w1.a1] */
                        sumf[mp][0] += ab->yd0 * (xd0 * (float) t4[0] - xm0 * (float) mdot00);
                        sumf[mp][1] += ab->yd0 * (xd1 * (float) t4[2] - xm1 * (float) mdot10);
                        sumf[mp][2] += ab->yd1 * (xd0 * (float) t4[1] - xm0 * (float) mdot01);
                        sumf[mp][3] += ab->yd1 * (xd1 * (float) t4[3] - xm1 * (float) mdot11);
                    }
                }

                for (size_t mp = 0; mp < n_mp; mp++) {
                    size_t rm = m0 + 2u * mp;
                    float v00 = sumf[mp][0], v01 = sumf[mp][1];
                    C[rm * ldc + n + 0u] = v00;
                    C[rm * ldc + n + 1u] = v01;
                    if (!isfinite(v00) || !isfinite(v01)) nonfinite = 1;
                    if (rm + 1u < m0 + m_len) {
                        float v10 = sumf[mp][2], v11 = sumf[mp][3];
                        C[(rm + 1u) * ldc + n + 0u] = v10;
                        C[(rm + 1u) * ldc + n + 1u] = v11;
                        if (!isfinite(v10) || !isfinite(v11)) nonfinite = 1;
                    }
                }
            }
        }
    }
    return nonfinite ? -1 : 0;
}

int cix_q4k_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B_q4k,
                    float *C, size_t M, size_t N, size_t ldc, size_t nb) {
    return cix_q4k_mm_i8mm_ex(A_q8k, NULL, B_q4k, C, M, N, ldc, nb);
}

/* Armv8.6 `vusmmlaq_s32` Q2_K GEMM: pre-scales `0..3` crumbs by `0..15` sub-block scales into
 * `0..45` uint8 weights ONCE across `m_strip`, executing an entire 256-element 2x2 superblock in
 * 32 `vusmmlaq_s32` instructions with ZERO inner scale multiplies or horizontal reductions! */
int cix_q2k_mm_i8mm_ex(const uint8_t *A_q8k, const size_t *row_indices, const uint8_t *B_q2k,
                       float *C, size_t M, size_t N, size_t ldc, size_t nb) {
    if (!A_q8k || !B_q2k || !C || M < 2u || (N & 1u) != 0u || nb == 0 || nb > 8u) return -1;
    const size_t rba = nb * 292u;
    const size_t rbb = nb * 84u;
    const size_t n_pairs = N / 2u;
    const size_t m_strip = 64u;
    cix_q8k_pack2_blk apk_stk[32 * 8];
    int nonfinite = 0;

    for (size_t m0 = 0; m0 < M; m0 += m_strip) {
        const size_t m_len = (m0 + m_strip <= M) ? m_strip : (M - m0);
        const size_t n_mp  = (m_len + 1u) / 2u;
        for (size_t mp = 0; mp < n_mp; mp++) {
            const size_t rm = m0 + 2u * mp;
            const size_t idx0 = row_indices ? row_indices[rm] : rm;
            const uint8_t *y0 = A_q8k + idx0 * rba;
            const uint8_t *y1 = NULL;
            if (rm + 1u < m0 + m_len) {
                const size_t idx1 = row_indices ? row_indices[rm + 1u] : (rm + 1u);
                y1 = A_q8k + idx1 * rba;
            }
            cix_pack_q8k_pair(y0, y1, nb, apk_stk + mp * nb);
        }

#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && (N * m_len * nb * 256u >= 131072u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = n_pairs;
            qwen4_omp_range(n_pairs, tid, nth, &p_beg, &p_end);
            const uint8x16_t m3s = vdupq_n_u8(0x03u);
            const int32x4_t  z32 = vdupq_n_s32(0);

            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                const uint8_t *x0_all = B_q2k + (n + 0u) * rbb;
                const uint8_t *x1_all = B_q2k + (n + 1u) * rbb;
                float sumf[32][4];
                memset(sumf, 0, n_mp * sizeof(sumf[0]));

                for (size_t b = 0; b < nb; b++) {
                    const uint8_t *x0 = x0_all + b * 84u;
                    const uint8_t *x1 = x1_all + b * 84u;
                    float xd0 = f16_to_f32_fast(i8mm_rd16(x0 + 80)), xm0 = f16_to_f32_fast(i8mm_rd16(x0 + 82));
                    float xd1 = f16_to_f32_fast(i8mm_rd16(x1 + 80)), xm1 = f16_to_f32_fast(i8mm_rd16(x1 + 82));

                    uint8x16_t scv0 = vld1q_u8(x0), scv1 = vld1q_u8(x1);
                    int16x8_t min0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(scv0, 4))));
                    int16x8_t min0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(scv0, 4))));
                    int16x8_t min1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(scv1, 4))));
                    int16x8_t min1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(scv1, 4))));

                    uint8x16_t wt_zip[32];
                    for (int half = 0; half < 2; half++) {
                        const uint8_t *hsc0 = x0 + half * 8, *hsc1 = x1 + half * 8;
                        const uint8_t *q20  = x0 + 16 + half * 32, *q21 = x1 + 16 + half * 32;
                        uint8x16_t b00 = vld1q_u8(q20 + 0), b01 = vld1q_u8(q20 + 16);
                        uint8x16_t b10 = vld1q_u8(q21 + 0), b11 = vld1q_u8(q21 + 16);

#define Q2K_ZIP_SB(IDX, U0, U1, SC0, SC1) do { \
                            uint64x2_t w0 = vreinterpretq_u64_u8(vmulq_u8((U0), vdupq_n_u8((uint8_t)((SC0) & 0x0Fu)))); \
                            uint64x2_t w1 = vreinterpretq_u64_u8(vmulq_u8((U1), vdupq_n_u8((uint8_t)((SC1) & 0x0Fu)))); \
                            wt_zip[(IDX) + 0] = vreinterpretq_u8_u64(vzip1q_u64(w0, w1)); \
                            wt_zip[(IDX) + 1] = vreinterpretq_u8_u64(vzip2q_u64(w0, w1)); \
                        } while (0)
                        int base = half * 16;
                        Q2K_ZIP_SB(base +  0, vandq_u8(b00, m3s),               vandq_u8(b10, m3s),               hsc0[0], hsc1[0]);
                        Q2K_ZIP_SB(base +  2, vandq_u8(b01, m3s),               vandq_u8(b11, m3s),               hsc0[1], hsc1[1]);
                        Q2K_ZIP_SB(base +  4, vandq_u8(vshrq_n_u8(b00, 2), m3s), vandq_u8(vshrq_n_u8(b10, 2), m3s), hsc0[2], hsc1[2]);
                        Q2K_ZIP_SB(base +  6, vandq_u8(vshrq_n_u8(b01, 2), m3s), vandq_u8(vshrq_n_u8(b11, 2), m3s), hsc0[3], hsc1[3]);
                        Q2K_ZIP_SB(base +  8, vandq_u8(vshrq_n_u8(b00, 4), m3s), vandq_u8(vshrq_n_u8(b10, 4), m3s), hsc0[4], hsc1[4]);
                        Q2K_ZIP_SB(base + 10, vandq_u8(vshrq_n_u8(b01, 4), m3s), vandq_u8(vshrq_n_u8(b11, 4), m3s), hsc0[5], hsc1[5]);
                        Q2K_ZIP_SB(base + 12, vshrq_n_u8(b00, 6),               vshrq_n_u8(b10, 6),               hsc0[6], hsc1[6]);
                        Q2K_ZIP_SB(base + 14, vshrq_n_u8(b01, 6),               vshrq_n_u8(b11, 6),               hsc0[7], hsc1[7]);
#undef Q2K_ZIP_SB
                    }

                    for (size_t mp = 0; mp < n_mp; mp++) {
                        const cix_q8k_pack2_blk *ab = &apk_stk[mp * nb + b];
                        int16x8_t bs0_lo = vld1q_s16(ab->bsums0), bs0_hi = vld1q_s16(ab->bsums0 + 8);
                        int16x8_t bs1_lo = vld1q_s16(ab->bsums1), bs1_hi = vld1q_s16(ab->bsums1 + 8);
                        int32_t mdot00 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs0_lo), vget_low_s16(min0_lo)),
                                                                        vmull_s16(vget_high_s16(bs0_lo), vget_high_s16(min0_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs0_hi), vget_low_s16(min0_hi)),
                                                                        vmull_s16(vget_high_s16(bs0_hi), vget_high_s16(min0_hi)))));
                        int32_t mdot01 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs1_lo), vget_low_s16(min0_lo)),
                                                                        vmull_s16(vget_high_s16(bs1_lo), vget_high_s16(min0_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs1_hi), vget_low_s16(min0_hi)),
                                                                        vmull_s16(vget_high_s16(bs1_hi), vget_high_s16(min0_hi)))));
                        int32_t mdot10 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs0_lo), vget_low_s16(min1_lo)),
                                                                        vmull_s16(vget_high_s16(bs0_lo), vget_high_s16(min1_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs0_hi), vget_low_s16(min1_hi)),
                                                                        vmull_s16(vget_high_s16(bs0_hi), vget_high_s16(min1_hi)))));
                        int32_t mdot11 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs1_lo), vget_low_s16(min1_lo)),
                                                                        vmull_s16(vget_high_s16(bs1_lo), vget_high_s16(min1_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs1_hi), vget_low_s16(min1_hi)),
                                                                        vmull_s16(vget_high_s16(bs1_hi), vget_high_s16(min1_hi)))));

                        int32x4_t tot = z32;
                        for (int k = 0; k < 32; k++) {
                            tot = vusmmlaq_s32(tot, wt_zip[k], vld1q_s8(ab->qs[k]));
                        }
                        int32_t t4[4];
                        vst1q_s32(t4, tot);
                        sumf[mp][0] += ab->yd0 * (xd0 * (float) t4[0] - xm0 * (float) mdot00);
                        sumf[mp][1] += ab->yd0 * (xd1 * (float) t4[2] - xm1 * (float) mdot10);
                        sumf[mp][2] += ab->yd1 * (xd0 * (float) t4[1] - xm0 * (float) mdot01);
                        sumf[mp][3] += ab->yd1 * (xd1 * (float) t4[3] - xm1 * (float) mdot11);
                    }
                }

                for (size_t mp = 0; mp < n_mp; mp++) {
                    size_t rm = m0 + 2u * mp;
                    float v00 = sumf[mp][0], v01 = sumf[mp][1];
                    C[rm * ldc + n + 0u] = v00;
                    C[rm * ldc + n + 1u] = v01;
                    if (!isfinite(v00) || !isfinite(v01)) nonfinite = 1;
                    if (rm + 1u < m0 + m_len) {
                        float v10 = sumf[mp][2], v11 = sumf[mp][3];
                        C[(rm + 1u) * ldc + n + 0u] = v10;
                        C[(rm + 1u) * ldc + n + 1u] = v11;
                        if (!isfinite(v10) || !isfinite(v11)) nonfinite = 1;
                    }
                }
            }
        }
    }
    return nonfinite ? -1 : 0;
}

int cix_q2k_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B_q2k,
                    float *C, size_t M, size_t N, size_t ldc, size_t nb) {
    return cix_q2k_mm_i8mm_ex(A_q8k, NULL, B_q2k, C, M, N, ldc, nb);
}

/* Single-pack dual `gate + up` I8MM (`M >= 2`): packs `A_q8k` ONCE instead of twice! */
int cix_q2k_dual_mm_i8mm(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                         float *C0, float *C1, size_t M, size_t N, size_t nb) {
    if (!A_q8k || !B0 || !B1 || !C0 || !C1 || M < 2u || (N & 1u) != 0u || nb == 0 || nb > 8u) return -1;
    const size_t rba = nb * 292u, rbb = nb * 84u;
    const size_t np  = N / 2u, tot = np * 2u, m_strip = 64u;
    cix_q8k_pack2_blk apk_stk[32 * 8];
    int nonfinite = 0;

    for (size_t m0 = 0; m0 < M; m0 += m_strip) {
        const size_t m_len = (m0 + m_strip <= M) ? m_strip : (M - m0);
        const size_t n_mp  = (m_len + 1u) / 2u;
        for (size_t mp = 0; mp < n_mp; mp++) {
            const size_t rm = m0 + 2u * mp;
            const uint8_t *y0 = A_q8k + rm * rba;
            const uint8_t *y1 = (rm + 1u < m0 + m_len) ? (y0 + rba) : NULL;
            cix_pack_q8k_pair(y0, y1, nb, apk_stk + mp * nb);
        }
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && (tot * 2u * m_len * nb * 256u >= 131072u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            const uint8x16_t m3s = vdupq_n_u8(0x03u);
            const int32x4_t  z32 = vdupq_n_s32(0);

            for (size_t gp = g_beg; gp < g_end; gp++) {
                const uint8_t *Bm = (gp < np) ? B0 : B1;
                float *Cm = (gp < np) ? C0 : C1;
                const size_t n = 2u * ((gp < np) ? gp : (gp - np));
                const uint8_t *x0_all = Bm + (n + 0u) * rbb, *x1_all = Bm + (n + 1u) * rbb;
                float sumf[32][4];
                memset(sumf, 0, n_mp * sizeof(sumf[0]));

                for (size_t b = 0; b < nb; b++) {
                    const uint8_t *x0 = x0_all + b * 84u, *x1 = x1_all + b * 84u;
                    float xd0 = f16_to_f32_fast(i8mm_rd16(x0 + 80)), xm0 = f16_to_f32_fast(i8mm_rd16(x0 + 82));
                    float xd1 = f16_to_f32_fast(i8mm_rd16(x1 + 80)), xm1 = f16_to_f32_fast(i8mm_rd16(x1 + 82));
                    uint8x16_t scv0 = vld1q_u8(x0), scv1 = vld1q_u8(x1);
                    int16x8_t min0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(scv0, 4))));
                    int16x8_t min0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(scv0, 4))));
                    int16x8_t min1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(scv1, 4))));
                    int16x8_t min1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(scv1, 4))));

                    uint8x16_t wt_zip[32];
                    for (int half = 0; half < 2; half++) {
                        const uint8_t *hsc0 = x0 + half * 8, *hsc1 = x1 + half * 8;
                        const uint8_t *q20  = x0 + 16 + half * 32, *q21 = x1 + 16 + half * 32;
                        uint8x16_t b00 = vld1q_u8(q20 + 0), b01 = vld1q_u8(q20 + 16);
                        uint8x16_t b10 = vld1q_u8(q21 + 0), b11 = vld1q_u8(q21 + 16);
#define Q2KD_ZIP(IDX, U0, U1, SC0, SC1) do { \
                            uint64x2_t w0 = vreinterpretq_u64_u8(vmulq_u8((U0), vdupq_n_u8((uint8_t)((SC0) & 0x0Fu)))); \
                            uint64x2_t w1 = vreinterpretq_u64_u8(vmulq_u8((U1), vdupq_n_u8((uint8_t)((SC1) & 0x0Fu)))); \
                            wt_zip[(IDX) + 0] = vreinterpretq_u8_u64(vzip1q_u64(w0, w1)); \
                            wt_zip[(IDX) + 1] = vreinterpretq_u8_u64(vzip2q_u64(w0, w1)); \
                        } while (0)
                        int base = half * 16;
                        Q2KD_ZIP(base +  0, vandq_u8(b00, m3s),               vandq_u8(b10, m3s),               hsc0[0], hsc1[0]);
                        Q2KD_ZIP(base +  2, vandq_u8(b01, m3s),               vandq_u8(b11, m3s),               hsc0[1], hsc1[1]);
                        Q2KD_ZIP(base +  4, vandq_u8(vshrq_n_u8(b00, 2), m3s), vandq_u8(vshrq_n_u8(b10, 2), m3s), hsc0[2], hsc1[2]);
                        Q2KD_ZIP(base +  6, vandq_u8(vshrq_n_u8(b01, 2), m3s), vandq_u8(vshrq_n_u8(b11, 2), m3s), hsc0[3], hsc1[3]);
                        Q2KD_ZIP(base +  8, vandq_u8(vshrq_n_u8(b00, 4), m3s), vandq_u8(vshrq_n_u8(b10, 4), m3s), hsc0[4], hsc1[4]);
                        Q2KD_ZIP(base + 10, vandq_u8(vshrq_n_u8(b01, 4), m3s), vandq_u8(vshrq_n_u8(b11, 4), m3s), hsc0[5], hsc1[5]);
                        Q2KD_ZIP(base + 12, vshrq_n_u8(b00, 6),               vshrq_n_u8(b10, 6),               hsc0[6], hsc1[6]);
                        Q2KD_ZIP(base + 14, vshrq_n_u8(b01, 6),               vshrq_n_u8(b11, 6),               hsc0[7], hsc1[7]);
#undef Q2KD_ZIP
                    }
                    for (size_t mp = 0; mp < n_mp; mp++) {
                        const cix_q8k_pack2_blk *ab = &apk_stk[mp * nb + b];
                        int16x8_t bs0_lo = vld1q_s16(ab->bsums0), bs0_hi = vld1q_s16(ab->bsums0 + 8);
                        int16x8_t bs1_lo = vld1q_s16(ab->bsums1), bs1_hi = vld1q_s16(ab->bsums1 + 8);
                        int32_t mdot00 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs0_lo), vget_low_s16(min0_lo)),
                                                                        vmull_s16(vget_high_s16(bs0_lo), vget_high_s16(min0_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs0_hi), vget_low_s16(min0_hi)),
                                                                        vmull_s16(vget_high_s16(bs0_hi), vget_high_s16(min0_hi)))));
                        int32_t mdot01 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs1_lo), vget_low_s16(min0_lo)),
                                                                        vmull_s16(vget_high_s16(bs1_lo), vget_high_s16(min0_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs1_hi), vget_low_s16(min0_hi)),
                                                                        vmull_s16(vget_high_s16(bs1_hi), vget_high_s16(min0_hi)))));
                        int32_t mdot10 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs0_lo), vget_low_s16(min1_lo)),
                                                                        vmull_s16(vget_high_s16(bs0_lo), vget_high_s16(min1_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs0_hi), vget_low_s16(min1_hi)),
                                                                        vmull_s16(vget_high_s16(bs0_hi), vget_high_s16(min1_hi)))));
                        int32_t mdot11 = vaddvq_s32(vaddq_s32(vaddq_s32(vmull_s16(vget_low_s16(bs1_lo), vget_low_s16(min1_lo)),
                                                                        vmull_s16(vget_high_s16(bs1_lo), vget_high_s16(min1_lo))),
                                                              vaddq_s32(vmull_s16(vget_low_s16(bs1_hi), vget_low_s16(min1_hi)),
                                                                        vmull_s16(vget_high_s16(bs1_hi), vget_high_s16(min1_hi)))));
                        int32x4_t tot_i = z32;
                        for (int k = 0; k < 32; k++) tot_i = vusmmlaq_s32(tot_i, wt_zip[k], vld1q_s8(ab->qs[k]));
                        int32_t t4[4];
                        vst1q_s32(t4, tot_i);
                        sumf[mp][0] += ab->yd0 * (xd0 * (float) t4[0] - xm0 * (float) mdot00);
                        sumf[mp][1] += ab->yd0 * (xd1 * (float) t4[2] - xm1 * (float) mdot10);
                        sumf[mp][2] += ab->yd1 * (xd0 * (float) t4[1] - xm0 * (float) mdot01);
                        sumf[mp][3] += ab->yd1 * (xd1 * (float) t4[3] - xm1 * (float) mdot11);
                    }
                }
                for (size_t mp = 0; mp < n_mp; mp++) {
                    size_t rm = m0 + 2u * mp;
                    float v00 = sumf[mp][0], v01 = sumf[mp][1];
                    Cm[rm * N + n + 0u] = v00; Cm[rm * N + n + 1u] = v01;
                    if (!isfinite(v00) || !isfinite(v01)) nonfinite = 1;
                    if (rm + 1u < m0 + m_len) {
                        float v10 = sumf[mp][2], v11 = sumf[mp][3];
                        Cm[(rm + 1u) * N + n + 0u] = v10; Cm[(rm + 1u) * N + n + 1u] = v11;
                        if (!isfinite(v10) || !isfinite(v11)) nonfinite = 1;
                    }
                }
            }
        }
    }
    return nonfinite ? -1 : 0;
}
#endif /* __ARM_FEATURE_MATMUL_INT8 */

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
/* Single-team 2D-tiled Armv8.6 `+bf16` (`vbfmmlaq_f32`: 8 BF16 MACs/instruction, zero `vshll` unpacks). */
int cix_bf16_mm_2d(const uint16_t *A_bf16, const uint16_t *B_bf16,
                   float *C, size_t M, size_t N, size_t K) {
    if (!A_bf16 || !B_bf16 || !C || M < 2u || (N & 1u) != 0u || (K & 7u) != 0u) return -1;
    const size_t n_mp = (M + 1u) / 2u;
    const size_t n_np = N / 2u;
    const size_t k8   = K / 8u;
    if (n_mp > SIZE_MAX / (2u * K * sizeof(uint16_t))) return -1;

    uint16_t stk_ap[32 * 2048];
    const size_t ap_elems = n_mp * 2u * K;
    uint16_t *ap = ap_elems <= (sizeof(stk_ap) / sizeof(stk_ap[0]))
                 ? stk_ap : malloc(ap_elems * sizeof(uint16_t));
    if (!ap) return -1;

    const size_t m_tile_p = 4u; /* up to 8 rows per tile */
    const size_t n_mtiles = (n_mp + m_tile_p - 1u) / m_tile_p;
    const size_t n_tasks  = n_mtiles * n_np;
    int nonfinite = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && (M * N * K >= 65536u))
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        const uint64x2_t z64 = vdupq_n_u64(0);
        for (size_t mp = (size_t) tid; mp < n_mp; mp += (size_t) nth) {
            const size_t m0 = 2u * mp;
            const uint16_t *r0 = A_bf16 + m0 * K;
            const uint16_t *r1 = (m0 + 1u < M) ? (r0 + K) : NULL;
            uint16_t *dst = ap + mp * 2u * K;
            for (size_t b = 0; b < k8; b++) {
                uint64x2_t v0 = vreinterpretq_u64_u16(vld1q_u16(r0 + b * 8u));
                uint64x2_t v1 = r1 ? vreinterpretq_u64_u16(vld1q_u16(r1 + b * 8u)) : z64;
                vst1q_u16(dst + b * 16u + 0u, vreinterpretq_u16_u64(vzip1q_u64(v0, v1)));
                vst1q_u16(dst + b * 16u + 8u, vreinterpretq_u16_u64(vzip2q_u64(v0, v1)));
            }
        }
#ifdef _OPENMP
#pragma omp barrier
#endif
        size_t t_beg = 0, t_end = n_tasks;
        qwen4_omp_range(n_tasks, tid, nth, &t_beg, &t_end);
        for (size_t task = t_beg; task < t_end; task++) {
            const size_t mt = task / n_np;
            const size_t np = task % n_np;
            const size_t mp0 = mt * m_tile_p;
            const size_t gcnt = (mp0 + m_tile_p <= n_mp) ? m_tile_p : (n_mp - mp0);
            const size_t n0 = 2u * np;
            const uint16_t *b0 = B_bf16 + (n0 + 0u) * K;
            const uint16_t *b1 = B_bf16 + (n0 + 1u) * K;

            float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                                   vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
            for (size_t b = 0; b < k8; b++) {
                uint64x2_t w0 = vreinterpretq_u64_u16(vld1q_u16(b0 + b * 8u));
                uint64x2_t w1 = vreinterpretq_u64_u16(vld1q_u16(b1 + b * 8u));
                bfloat16x8_t wz0 = vreinterpretq_bf16_u64(vzip1q_u64(w0, w1));
                bfloat16x8_t wz1 = vreinterpretq_bf16_u64(vzip2q_u64(w0, w1));
                for (size_t g = 0; g < gcnt; g++) {
                    const uint16_t *ag = ap + (mp0 + g) * 2u * K + b * 16u;
                    bfloat16x8_t az0 = vreinterpretq_bf16_u16(vld1q_u16(ag + 0u));
                    bfloat16x8_t az1 = vreinterpretq_bf16_u16(vld1q_u16(ag + 8u));
                    acc[g] = vbfmmlaq_f32(acc[g], az0, wz0);
                    acc[g] = vbfmmlaq_f32(acc[g], az1, wz1);
                }
            }
            for (size_t g = 0; g < gcnt; g++) {
                const size_t m = 2u * (mp0 + g);
                float t4[4];
                vst1q_f32(t4, acc[g]);
                C[m * N + n0 + 0u] = t4[0];
                C[m * N + n0 + 1u] = t4[1];
                if (!isfinite(t4[0]) || !isfinite(t4[1])) nonfinite = 1;
                if (m + 1u < M) {
                    C[(m + 1u) * N + n0 + 0u] = t4[2];
                    C[(m + 1u) * N + n0 + 1u] = t4[3];
                    if (!isfinite(t4[2]) || !isfinite(t4[3])) nonfinite = 1;
                }
            }
        }
    }

    if (ap != stk_ap) free(ap);
    return nonfinite ? -1 : 0;
}
#endif /* __ARM_FEATURE_BF16_VECTOR_ARITHMETIC */

#if defined(__aarch64__)
/* Register-blocked 4x4 + 1x4 NEON FP32 GEMM (`C = A @ B^T`): accelerates all 40 MoE router
 * gates (`[M, 2048] @ [256, 2048]^T`) by ~6-8x over single-accumulator SVE `svwhilelt`. */
int cix_f32_mm_neon(const float *A, const float *B, float *C,
                    size_t M, size_t N, size_t K) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0 || (N & 3u) != 0u || (K & 3u) != 0u)
        return -1;
    const size_t n_quads = N / 4u;
    const size_t m_strip = 64u;
    int nonfinite = 0;

    for (size_t m0 = 0; m0 < M; m0 += m_strip) {
        const size_t m_end = (m0 + m_strip <= M) ? (m0 + m_strip) : M;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && (N * K >= 262144u))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = n_quads;
            qwen4_omp_range(n_quads, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n0 = 4u * q;
                const float *b0 = B + (n0 + 0u) * K, *b1 = B + (n0 + 1u) * K;
                const float *b2 = B + (n0 + 2u) * K, *b3 = B + (n0 + 3u) * K;
                size_t m = m0;
                for (; m + 3u < m_end; m += 4u) {
                    const float *a0 = A + (m + 0u) * K, *a1 = A + (m + 1u) * K;
                    const float *a2 = A + (m + 2u) * K, *a3 = A + (m + 3u) * K;
                    float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
                    float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
                    float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
                    float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
                    for (size_t k = 0; k < K; k += 4u) {
                        float32x4_t vb0 = vld1q_f32(b0 + k), vb1 = vld1q_f32(b1 + k);
                        float32x4_t vb2 = vld1q_f32(b2 + k), vb3 = vld1q_f32(b3 + k);
                        float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k);
                        float32x4_t va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                        c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1); c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
                        c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1); c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
                        c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1); c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
                        c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1); c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
                    }
                    float o[4][4] = {
                        { vaddvq_f32(c00), vaddvq_f32(c01), vaddvq_f32(c02), vaddvq_f32(c03) },
                        { vaddvq_f32(c10), vaddvq_f32(c11), vaddvq_f32(c12), vaddvq_f32(c13) },
                        { vaddvq_f32(c20), vaddvq_f32(c21), vaddvq_f32(c22), vaddvq_f32(c23) },
                        { vaddvq_f32(c30), vaddvq_f32(c31), vaddvq_f32(c32), vaddvq_f32(c33) },
                    };
                    for (size_t r = 0; r < 4u; r++) {
                        vst1q_f32(&C[(m + r) * N + n0], vld1q_f32(o[r]));
                        for (size_t d = 0; d < 4u; d++) if (!isfinite(o[r][d])) nonfinite = 1;
                    }
                }
                for (; m < m_end; m++) {
                    const float *am = A + m * K;
                    float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
                    float32x4_t c2 = vdupq_n_f32(0.0f), c3 = vdupq_n_f32(0.0f);
                    for (size_t k = 0; k < K; k += 4u) {
                        float32x4_t va = vld1q_f32(am + k);
                        c0 = vfmaq_f32(c0, va, vld1q_f32(b0 + k));
                        c1 = vfmaq_f32(c1, va, vld1q_f32(b1 + k));
                        c2 = vfmaq_f32(c2, va, vld1q_f32(b2 + k));
                        c3 = vfmaq_f32(c3, va, vld1q_f32(b3 + k));
                    }
                    float o4[4] = { vaddvq_f32(c0), vaddvq_f32(c1), vaddvq_f32(c2), vaddvq_f32(c3) };
                    vst1q_f32(&C[m * N + n0], vld1q_f32(o4));
                    for (size_t d = 0; d < 4u; d++) if (!isfinite(o4[d])) nonfinite = 1;
                }
            }
        }
    }
    return nonfinite ? -1 : 0;
}
#endif /* __aarch64__ */

