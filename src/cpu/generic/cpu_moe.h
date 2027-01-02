/* Private generic implementation; included by the shared module. */
#pragma once

static inline int check_finite_f32_buf(const float *buf, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline void moe_swiglu_apply(float *dst, const float *gs, const float *us, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}
static inline int moe_madd_check_2048(float *dst, const float *eo, float w) {
    return cpu_madd_check_2048(dst, eo, w);
}

static inline int moe_madd8_check_2048(float *dst, const float *const eo[8], const float w[8]) {
    for (int k = 0; k < 8; k++) {
        if (cpu_madd_check_2048(dst, eo[k], w[k]) != 0) return -1;
    }
    return 0;
}

static inline int cpu_fuse_shared(size_t n) {
    (void)n;
    return 0;
}

typedef struct {
    uint8_t sh_xq8[4u * 64u * 34u], sh_aq8[4u * 16u * 34u];
    float sh_act[4u * QWEN4_FFN_EXP], sh_sg[4];
} cpu_shared_ws;

static inline void cpu_shared_init(cpu_shared_ws *ws, const float *ffn_in, size_t n_rows) {
    (void)ws;
    (void)ffn_in;
    (void)n_rows;
}

static inline void cpu_shared_gate_up(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid,
                                      int nth, int stable) {
    (void)stable;
    (void)ws;
    (void)blk;
    (void)n_rows;
    (void)tid;
    (void)nth;
}

static inline int cpu_shared_mid(cpu_shared_ws *ws, const qwen4_block_ctx *blk, const float *ffn_in,
                                 size_t n_rows) {
    (void)ws;
    (void)blk;
    (void)ffn_in;
    (void)n_rows;
    int fail_s = 0;
    return fail_s;
}

static inline int cpu_shared_down(cpu_shared_ws *ws, const qwen4_block_ctx *blk, size_t n_rows, int tid, int nth,
                                  float *ffn_out) {
    (void)ws;
    (void)blk;
    (void)n_rows;
    (void)tid;
    (void)nth;
    (void)ffn_out;
    int fail_s = 0;
    return fail_s;
}
