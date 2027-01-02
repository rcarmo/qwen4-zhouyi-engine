/* Offline: real routing/callback, generic SwiGLU, marker kernels and synchronous
 * mock dispatch. Section GC drops unrelated graph code. No Vulkan linkage. */
#include "engine.c"
#include "trace.c"
#include <assert.h>

enum { T = 96, D = QWEN4_N_EMBD, F = QWEN4_FFN_EXP, CPU = 416 };
static enum { OK, REJECT, SHARED_FAIL, ROUTED_FAIL, WAIT_FAIL } mode;
static float parts[CPU * D + 1];
static uint8_t weights[QWEN4_N_EXPERTS];

int qwen4_xe_balance_enabled(void) { return 0; }
int qwen4_xe_last_coop_timing(qwen4_xe_coop_timing *t) { (void)t; abort(); }
int shared_expert_run_rows(const shared_expert_ctx *s, const float *x, size_t m, float *out) {
    (void)s;
    memcpy(out, x, m * D * sizeof(float));
    return mode == SHARED_FAIL ? -1 : 0;
}
void q8k_quant_row(const float *x, uint8_t *out, size_t k) {
    memset(out, (int)x[0], k / 256 * 292);
}
int ggml_is_q8k_type(uint32_t type) { return type == GGML_T_Q4_K; }
int matmul_dual_q2k_q8k_prequant(const uint8_t *x, const uint8_t *g, const uint8_t *u,
                                 float *gate, float *up, size_t m, size_t n, size_t k) {
    assert(g == u && k == D && n == F);
    for (size_t r = 0; r < m; ++r) {
        for (size_t i = 0; i < n; ++i) {
            gate[r*n+i] = 32.f;
            up[r*n+i] = x[r * (D/256*292)] / 32.f;
        }
    }
    return 0;
}
int matmul_dual_q4k_q8k_prequant(const uint8_t *x, const uint8_t *g, const uint8_t *u,
                                 float *gate, float *up, size_t m, size_t n, size_t k) {
    return matmul_dual_q2k_q8k_prequant(x, g, u, gate, up, m, n, k);
}
int matmul_q8k_any_prequant(const uint8_t *x, const void *b, uint32_t type,
                            float *out, size_t m, size_t n, size_t k) {
    assert(type == GGML_T_Q4_K && n == D && k == F);
    for (size_t r = 0; r < m; ++r)
        for (size_t i = 0; i < n; ++i)
            out[r*n+i] = x[r * (F/256*292)] + 256 * *(const uint8_t *)b;
    if (mode == ROUTED_FAIL) out[0] = NAN;
    return 0;
}
int matmul_any_f32(const float *x, const void *b, uint32_t type, float *out, size_t m, size_t n, size_t k) {
    (void)x; (void)b; (void)type; (void)out; (void)m; (void)n; (void)k;
    abort();
}

static int mock_submit(int (*work)(void *), void *arg) {
    fputs("lock\n", stderr);
    int rc = mode == REJECT ? 1 : work(arg);
    assert((rc != 0) == (mode == REJECT || mode == SHARED_FAIL || mode == ROUTED_FAIL));
    fputs("unlock\n", stderr);
    return mode == WAIT_FAIL ? -1 : rc;
}
int qwen4_xe_moe_coop_reduce_ex(const uint8_t *x, size_t rows, const uint8_t *const w[3], size_t ne,
                                const qwen4_xe_route *route, size_t gpu, int q4, const float *p,
                                const size_t *slots, const float *mix, float *out, int (*work)(void *), void *arg) {
    (void)x; (void)w; (void)ne; (void)q4; (void)slots; (void)mix; (void)out;
    assert(rows == T && gpu == T * 8 - CPU && p == parts);
    parts[CPU * D] = -1;
    int rc = mock_submit(work, arg);
    if (!rc) {
        for (size_t r = 0; r < CPU; ++r) {
            qwen4_xe_route a = route[gpu + r];
            for (size_t i = 0; i < D; ++i) assert(parts[r*D+i] == a.token + 256 * a.expert);
        }
    }
    assert(parts[CPU * D] == -1);
    return rc;
}
int qwen4_xe_moe_block_ex(const uint8_t *x, size_t rows, const uint8_t *const *w, size_t ne,
                          const qwen4_xe_route *route, size_t count, int q4, const size_t *slots,
                          const float *mix, float *out, float *p, qwen4_xe_moe_timing *timing,
                          int (*work)(void *), void *arg) {
    (void)x; (void)w; (void)ne; (void)route; (void)q4; (void)slots; (void)mix;
    (void)out; (void)p; (void)timing;
    assert(rows == T / 2 && count == rows * 8);
    return mock_submit(work, arg);
}

static int mock_xe_enabled;
int qwen4_xe_is_enabled(void) { return mock_xe_enabled; }

static void check_verify_dispatch(void) {
    unsetenv("QWEN4_XE_Q8_DECODE");
    unsetenv("QWEN4_XE_HEAD_MIN_ROWS");
    mock_xe_enabled = 1;
    assert(gpu_allows_stable_verify());
    setenv("QWEN4_XE_Q8_DECODE", "1", 1);
    assert(!gpu_allows_stable_verify());
    unsetenv("QWEN4_XE_Q8_DECODE");
    setenv("QWEN4_XE_HEAD_MIN_ROWS", "1", 1);
    assert(!gpu_allows_stable_verify());
    mock_xe_enabled = 0;
    assert(gpu_allows_stable_verify());
    unsetenv("QWEN4_XE_HEAD_MIN_ROWS");
}

int main(void) {
    check_verify_dispatch();
    static forward_pass_ctx ctx;
    static uint8_t aq[2*T * (D/256*292)];
    static float in[2*T*D], out[2*T*D], mix[2*T*8];
    int ids[2*T*8];
    const int counts[] = {96,96,96,64, 64,64,64,64,40,33,32,24,16,8,4,2,1};
    size_t i = 0;
    for (size_t e = 0; e < sizeof(counts)/sizeof(*counts); ++e) {
        weights[e] = e;
        for (int j = 0; j < counts[e]; ++j, ++i) ids[(i%T)*8 + i/T] = e;
    }
    assert(i == T*8);
    memcpy(ids + T*8, ids, sizeof(ids)/2);
    for (size_t r = 0; r < 2*T; ++r) in[r*D] = r%T;
    ctx.moe_all_q8k = aq;
    ctx.moe_all_exp_out = parts;
    qwen4_block_ctx blk = {.gate_exps = weights, .up_exps = weights, .down_exps = weights,
        .gate_exp_stride = 1, .up_exp_stride = 1, .down_exp_stride = 1,
        .gate_exp_type = GGML_T_Q2_K, .up_exp_type = GGML_T_Q2_K, .down_exp_type = GGML_T_Q4_K};
    setenv("QWEN4_XE_MOE_MAX_CHUNK", "96", 1);
    setenv("QWEN4_XE_MOE_GPU_PCT", "46", 1);
    qwen4_trace_set_pass(2*T);
    qwen4_trace_set_layer(3);
    qwen4_trace_set_phase("moe");
    assert(xe_run_moe_chunks(&ctx, &blk, in, 2*T, ids, mix, out) == 0);
    assert(!memcmp(in, out, sizeof(in)));
    assert(xe_run_moe_chunks(&ctx, &blk, in, T/2, ids, mix, out) == 0);
    for (mode = REJECT; mode <= WAIT_FAIL; mode++)
        assert(xe_run_moe_chunks(&ctx, &blk, in, T, ids, mix, out) == 1);
    return 0;
}
