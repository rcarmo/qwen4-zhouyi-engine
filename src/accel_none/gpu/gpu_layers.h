#pragma once

static inline int gpu_hc(const float *x, const void *w, float *y, size_t M, size_t N, size_t K) {
    (void)x;
    (void)w;
    (void)y;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline int gpu_out(const float *in_mat, const uint8_t *w_q8, float *out_mat, size_t M, size_t N, size_t K) {
    (void)in_mat;
    (void)w_q8;
    (void)out_mat;
    (void)M;
    (void)N;
    (void)K;
    return 1;
}

static inline int gpu_ssm(ssm_ctx *ctx, const float *input, float *ba, float *qkvz, int seq_len) {
    (void)ctx;
    (void)input;
    (void)ba;
    (void)qkvz;
    (void)seq_len;
    return 0;
}

static inline int gpu_qsa(attention_ctx *ctx, const float *input, const uint8_t *in_q8, float *qfull, float *knew,
                          float *vnew, float *iq, float *ik, int seq_len, size_t qn) {
    (void)ctx;
    (void)input;
    (void)in_q8;
    (void)qfull;
    (void)knew;
    (void)vnew;
    (void)iq;
    (void)ik;
    (void)seq_len;
    (void)qn;
    return 0;
}

static inline int gpu_wants_dense(size_t rows) {
    (void)rows;
    return 0;
}
