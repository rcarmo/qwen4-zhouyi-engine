#include "quant.h"

#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#include <arm_neon.h>
#include <string.h>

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
#endif
