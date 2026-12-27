/* Private arm64 implementation; included by the shared module. */
#pragma once

typedef struct {
    cix_q8_pack2_blk pairs[4 * 128];
} cpu_head_pack;

static inline void cpu_head_prepare(cpu_head_pack *pk, const uint8_t aq[8][128 * 34], size_t M, size_t nb) {
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (M >= 2u) {
        cix_q8_pack2(&aq[0][0], sizeof(aq[0]), M, nb, pk->pairs);
    }
#endif
}

static inline size_t cpu_scan_one(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *B_q2h, size_t q2h_stride, size_t npairs, size_t rp, size_t p_end, float *my_v, int *my_i, int *count) {
    int used = *count;
#if defined(__ARM_FEATURE_SVE)
        if (svcntb() == 16) {
            for (; rp + 3u < p_end; rp += 4u) {
                size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out8[8];
                q2h_oct_sve128(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                for (size_t d = 0; d < 8u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out8[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out8[d], (int)(n0 + d));
                }
            }
            for (; rp + 1u < p_end; rp += 2u) {
                size_t n0 = 2u * rp;
                float out4[4];
                q2h_quad_sve128(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out4);
                for (size_t d = 0; d < 4u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out4[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out4[d], (int)(n0 + d));
                }
            }
        }
#endif
    *count = used;
    return rp;
}

static inline size_t cpu_scan_batch(const cpu_head_pack *pk, const uint8_t aq[8][128 * 34], const float a2[8][128], const float abias[8][128], size_t M, const uint8_t *B_q2h, size_t q2h_stride, size_t npairs, size_t N, size_t rp, size_t p_end, float *out_logits, float my_v[8][Q2H_LOCAL_TOPK], int my_i[8][Q2H_LOCAL_TOPK], int used[8]) {
#if defined(__ARM_FEATURE_SVE)
        if (svcntb() == 16) {
            if (M >= 2u) {
                for (; rp + 1u < p_end; rp += 2u) {
                    const size_t n0 = 2u * rp;
                    if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                    float out_m4[8 * 4];
#ifdef __ARM_FEATURE_MATMUL_INT8
                    cix_q2h_mx4_i8mm(pk->pairs, 2u * npairs, &a2[0][0], 128u, &abias[0][0],
                                     M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
#else
                    q2h_mx4_sve128(&aq[0][0], sizeof(aq[0]), &a2[0][0], 128u, &abias[0][0],
                                   M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
#endif
                    for (size_t m = 0; m < M; m++) {
                        const float *om = out_m4 + m * 4u;
                        if (out_logits) memcpy(out_logits + m * N + n0, om, 4u * sizeof(float));
                        for (size_t d = 0; d < 4u; d++) {
                            if (used[m] < Q2H_LOCAL_TOPK || om[d] > my_v[m][0])
                                q2h_heap_push(my_v[m], my_i[m], &used[m], om[d], (int)(n0 + d));
                        }
                    }
                }
            } else {
                for (; rp + 3u < p_end; rp += 4u) {
                    const size_t n0 = 2u * rp;
                    if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                    float out8[8];
                    q2h_oct_sve128(aq[0], a2[0], abias[0], B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                    if (out_logits) memcpy(out_logits + n0, out8, 8u * sizeof(float));
                    for (size_t d = 0; d < 8u; d++) {
                        if (used[0] < Q2H_LOCAL_TOPK || out8[d] > my_v[0][0])
                            q2h_heap_push(my_v[0], my_i[0], &used[0], out8[d], (int)(n0 + d));
                    }
                }
                for (; rp + 1u < p_end; rp += 2u) {
                    const size_t n0 = 2u * rp;
                    float out4[4];
                    q2h_quad_sve128(aq[0], a2[0], abias[0], B_q2h + n0 * q2h_stride, q2h_stride, npairs, out4);
                    if (out_logits) memcpy(out_logits + n0, out4, 4u * sizeof(float));
                    for (size_t d = 0; d < 4u; d++) {
                        if (used[0] < Q2H_LOCAL_TOPK || out4[d] > my_v[0][0])
                            q2h_heap_push(my_v[0], my_i[0], &used[0], out4[d], (int)(n0 + d));
                    }
                }
            }
        }
#endif
    return rp;
}

static inline int cpu_head_pair(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *r0, const uint8_t *r1, size_t npairs, float *v0, float *v1) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) { q2h_dot_pair_sve128(aq,a2,abias,r0,r1,npairs,v0,v1); return 1; }
#endif
    return 0;
}
