/* Private x86_64 implementation; included by the shared module. */
#pragma once

typedef struct {
    char unused;
} cpu_head_pack;

static inline void cpu_head_prepare(cpu_head_pack *pk, const uint8_t aq[8][128 * 34], size_t M, size_t nb) {
    (void) pk; (void) aq; (void) M; (void) nb;
}

static inline size_t cpu_scan_one(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *B_q2h, size_t q2h_stride, size_t npairs, size_t rp, size_t p_end, float *my_v, int *my_i, int *count) {
    int used = *count;
        qwen4_q2h_oct_fn q2h_ofn = qwen4_x86_get_kernels()->q2h_oct;
        if (q2h_ofn) {
            for (; rp + 3u < p_end; rp += 4u) {
                size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out8[8];
                q2h_ofn(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                for (size_t d = 0; d < 8u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out8[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out8[d], (int)(n0 + d));
                }
            }
        }
        qwen4_q2h_quad_fn q2h_qfn = qwen4_x86_get_kernels()->q2h_quad;
        if (q2h_qfn) {
            for (; rp + 1u < p_end; rp += 2u) {
                size_t n0 = 2u * rp;
                if (rp + 4u < p_end) __builtin_prefetch(B_q2h + (n0 + 8u) * q2h_stride, 0, 0);
                float out4[4];
                q2h_qfn(aq, a2, abias,
                        B_q2h + (n0 + 0u) * q2h_stride,
                        B_q2h + (n0 + 1u) * q2h_stride,
                        B_q2h + (n0 + 2u) * q2h_stride,
                        B_q2h + (n0 + 3u) * q2h_stride,
                        npairs, out4);
                for (size_t d = 0; d < 4u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out4[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out4[d], (int)(n0 + d));
                }
            }
        }
    *count = used;
    return rp;
}

static inline size_t cpu_scan_batch(const cpu_head_pack *pk, const uint8_t aq[8][128 * 34], const float a2[8][128], const float abias[8][128], size_t M, const uint8_t *B_q2h, size_t q2h_stride, size_t npairs, size_t N, size_t rp, size_t p_end, float *out_logits, float my_v[8][Q2H_LOCAL_TOPK], int my_i[8][Q2H_LOCAL_TOPK], int used[8]) {
    (void) pk;
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        if (M >= 2u && xk->q2h_mx4) {
            for (; rp + 1u < p_end; rp += 2u) {
                const size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out_m4[8 * 4];
                xk->q2h_mx4(&aq[0][0], sizeof(aq[0]), &a2[0][0], 128u, &abias[0][0],
                            M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
                for (size_t m = 0; m < M; m++) {
                    const float *om = out_m4 + m * 4u;
                    if (out_logits) memcpy(out_logits + m * N + n0, om, 4u * sizeof(float));
                    for (size_t d = 0; d < 4u; d++) {
                        if (used[m] < Q2H_LOCAL_TOPK || om[d] > my_v[m][0])
                            q2h_heap_push(my_v[m], my_i[m], &used[m], om[d], (int)(n0 + d));
                    }
                }
            }
        } else if (xk->q2h_oct) {
            for (; rp + 3u < p_end; rp += 4u) {
                const size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                const uint8_t *w8 = B_q2h + n0 * q2h_stride;
                /* 8 q2h vocab rows = 5.0 KiB -> stays hot in L1d across all M = 1..8 rows! */
                for (size_t m = 0; m < M; m++) {
                    float out8[8];
                    xk->q2h_oct(aq[m], a2[m], abias[m], w8, q2h_stride, npairs, out8);
                    if (out_logits) memcpy(out_logits + m * N + n0, out8, 8u * sizeof(float));
                    for (size_t d = 0; d < 8u; d++) {
                        if (used[m] < Q2H_LOCAL_TOPK || out8[d] > my_v[m][0])
                            q2h_heap_push(my_v[m], my_i[m], &used[m], out8[d], (int)(n0 + d));
                    }
                }
            }
        }
    return rp;
}

static inline int cpu_head_pair(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *r0, const uint8_t *r1, size_t npairs, float *v0, float *v1) {
    qwen4_q2h_pair_fn pair = qwen4_x86_get_kernels()->q2h_pair;
    if (pair) { pair(aq,a2,abias,r0,r1,npairs,v0,v1); return 1; }
    return 0;
}
