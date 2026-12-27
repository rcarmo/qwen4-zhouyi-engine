/* Private generic implementation; included by the shared module. */
#pragma once

typedef struct {
    char unused;
} cpu_head_pack;

static inline void cpu_head_prepare(cpu_head_pack *pk, const uint8_t aq[8][128 * 34], size_t M, size_t nb) {
    (void)pk;
    (void)aq;
    (void)M;
    (void)nb;
}

static inline size_t cpu_scan_one(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *B_q2h,
                                  size_t q2h_stride, size_t npairs, size_t rp, size_t p_end, float *my_v,
                                  int *my_i, int *count) {
    (void)aq;
    (void)a2;
    (void)abias;
    (void)B_q2h;
    (void)q2h_stride;
    (void)npairs;
    (void)p_end;
    (void)my_v;
    (void)my_i;
    int used = *count;
    *count = used;
    return rp;
}

static inline size_t cpu_scan_batch(const cpu_head_pack *pk, const uint8_t aq[8][128 * 34], const float a2[8][128],
                                    const float abias[8][128], size_t M, const uint8_t *B_q2h, size_t q2h_stride,
                                    size_t npairs, size_t N, size_t rp, size_t p_end, float *out_logits,
                                    float my_v[8][Q2H_LOCAL_TOPK], int my_i[8][Q2H_LOCAL_TOPK], int used[8]) {
    (void)pk;
    (void)aq;
    (void)a2;
    (void)abias;
    (void)M;
    (void)B_q2h;
    (void)q2h_stride;
    (void)npairs;
    (void)N;
    (void)p_end;
    (void)out_logits;
    (void)my_v;
    (void)my_i;
    (void)used;
    return rp;
}

static inline int cpu_head_pair(const uint8_t *aq, const float *a2, const float *abias, const uint8_t *r0,
                                const uint8_t *r1, size_t npairs, float *v0, float *v1) {
    (void)aq;
    (void)a2;
    (void)abias;
    (void)r0;
    (void)r1;
    (void)npairs;
    (void)v0;
    (void)v1;
    return 0;
}
