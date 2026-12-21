#include "quant.h"

#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#include <arm_neon.h>
#include <string.h>

float q2k_q8k_dot_sve128(const uint8_t *q2_all, const uint8_t *q8_all, size_t nb) {
    if (svcntb() != 16) return -1.0f;
    const svuint8_t m3s = svdup_n_u8(0x3);
    const svuint32_t m4s = svdup_n_u32(0xF);
    const svint32_t vzero = svdup_n_s32(0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    svfloat32_t acc = svdup_n_f32(0.0f);
    for (size_t i = 0; i < nb; i++) {
        const uint8_t *x = q2_all + i * 84;
        const uint8_t *y = q8_all + i * 292;
        float yd; memcpy(&yd, y, 4);
        svfloat32_t db = svdup_n_f32(yd * q4k_f16_to_f32((uint16_t) (x[80] | ((uint16_t) x[81] << 8))));
        svfloat32_t dmb = svdup_n_f32(-yd * q4k_f16_to_f32((uint16_t) (x[82] | ((uint16_t) x[83] << 8))));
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
        svint32_t sumi = svdup_n_s32(0);
        for (int half = 0; half < 2; half++) {
            svint32_t scale0 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + half*8), m4s));
            svint32_t scale1 = svreinterpret_s32_u32(svand_u32_m(p32,
                                      svld1ub_u32(p32, sc + 4 + half*8), m4s));
            svuint8_t bits0 = svld1_u8(p8, q2);
            svuint8_t bits1 = svld1_u8(p8, q2 + 16);
            for (int op = 0; op < 8; op++) {
                svuint8_t src = (op & 1) ? bits1 : bits0;
                int shift = (op / 2) * 2;
                svint8_t u = svreinterpret_s8_u8(svand_u8_x(p8, svlsr_n_u8_x(p8, src, shift), m3s));
                svint8_t z = svld1_s8(p8, q8); q8 += 16;
                sumi = svmla_s32_m(p32, sumi, svdot_s32(vzero, u, z),
                                   svdup_lane_s32(op < 4 ? scale0 : scale1, op % 4));
            }
            q2 += 32;
        }
        acc = svmla_f32_m(p32, acc, svcvt_f32_s32_x(p32, sumi), db);
    }
    return svaddv_f32(p32, acc);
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
        float scale = q4k_f16_to_f32((uint16_t) (a[0] | ((uint16_t) a[1] << 8))) *
                      q4k_f16_to_f32((uint16_t) (c[0] | ((uint16_t) c[1] << 8)));
        acc = svmla_n_f32_x(p32, acc, svcvt_f32_s32_x(p32, d), scale);
    }
    return svaddv_f32(p32, acc);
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
            float ad = q4k_f16_to_f32((uint16_t) (a[0] | ((uint16_t) a[1] << 8)));
            float s0 = ad * q4k_f16_to_f32((uint16_t) (c0[0] | ((uint16_t) c0[1] << 8)));
            float s1 = ad * q4k_f16_to_f32((uint16_t) (c1[0] | ((uint16_t) c1[1] << 8)));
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
        float d = yd * q4k_f16_to_f32((uint16_t) (x[0] | ((uint16_t) x[1] << 8)));
        float dmin = yd * q4k_f16_to_f32((uint16_t) (x[2] | ((uint16_t) x[3] << 8)));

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
#endif
