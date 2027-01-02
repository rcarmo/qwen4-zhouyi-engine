/* Synthetic CPU-only tests of the private greedy target dispatch. No GGUF or device. */
#include "engine.c"

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "stable verify:%d: %s\n", __LINE__, #expr); return 1; \
} } while (0)

enum { D = QWEN4_N_EMBD, F = QWEN4_FFN_EXP, R = QWEN4_TOP_K, ROWS = 13,
       UP_BYTES = F * (D / 32) * 34, DOWN_BYTES = D * (F / 32) * 34,
       G_CAP = F * (D / 256) * 144, D_CAP = D * (F / 256) * 144 };
static uint8_t shared_gate[UP_BYTES], shared_up[UP_BYTES], shared_down[DOWN_BYTES];
static uint8_t routed_gate[R * G_CAP], routed_up[R * G_CAP], routed_down[R * D_CAP];
static float input[ROWS * D], ref[ROWS * D], result[ROWS * D];
static float router[QWEN4_N_EXPERTS * D], shared_selector[D], row[QWEN4_HC_DIM];
static forward_pass_ctx engine;
static uint32_t seed = 1729;

static float sample(void) {
    seed = seed * 1664525u + 1013904223u;
    return ((int)(seed >> 8) - 8388608) * 0x1p-23f;
}

static void quant_weights(uint8_t *dst, size_t rows, size_t cols) {
    const size_t bytes = cols / 32u * 34u;
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) row[j] = sample() * .06f;
        q8_0_quant_row(row, dst + i * bytes, cols);
    }
}

static int test_moe_types(qwen4_block_ctx *b, uint32_t gate_type, uint32_t down_type) {
    b->down_exp_type = down_type;
    const size_t down_stride = D * ggml_weight_row_bytes(down_type, F);
    b->down_exp_stride = down_stride;
    CHECK(down_stride > 0 && down_stride <= D_CAP);
    int (*requant_down)(const uint8_t *, uint8_t *, size_t, size_t) = down_type == GGML_T_Q4_K
        ? q8_0_requant_q4k : q8_0_requant_q2k;
    CHECK(requant_down(shared_down, routed_down, D, F) == 0);
    for (size_t i = 1; i < R; i++)
        memcpy(routed_down + i * down_stride, routed_down, down_stride);

    b->gate_exp_type = b->up_exp_type = gate_type;
    size_t stride = F * ggml_weight_row_bytes(gate_type, D);
    b->gate_exp_stride = b->up_exp_stride = stride;
    CHECK(stride > 0 && stride <= G_CAP);
    int (*requant)(const uint8_t *, uint8_t *, size_t, size_t) = gate_type == GGML_T_Q4_K
        ? q8_0_requant_q4k : q8_0_requant_q2k;
    CHECK(requant(shared_gate, routed_gate, F, D) == 0);
    CHECK(requant(shared_up, routed_up, F, D) == 0);
    for (size_t i = 1; i < R; i++) {
        memcpy(routed_gate + i * stride, routed_gate, stride);
        memcpy(routed_up + i * stride, routed_up, stride);
    }
    for (size_t mib = 32; mib <= 64; mib *= 2) {
        CHECK(expert_cache_init(&engine.expert_cache, 1024, mib << 20) == 0);
        for (size_t t = 0; t < ROWS; t++)
            CHECK(engine_run_block_moe(&engine, 0, input + t * D, 1, ref + t * D) == 0);
        CHECK(engine_run_block_moe(&engine, 0, input, ROWS, result) == 0);
        CHECK(memcmp(ref, result, sizeof(ref)) != 0); /* Negative control. */
        if (down_type == GGML_T_Q2_K && mib == 64) {
            /* Reproduce the old verification tile, with stable shared SiLU.
             * Each of the same eight experts gets n rows, so its 512x512
             * down tiles take the multi-row Q2_K kernel rather than M=1. */
            for (size_t n = 2; n <= 3; n++) {
                CHECK(small_moe_fits(&engine, b, n));
                CHECK(engine_run_block_moe_mode(&engine, 0, input, n, result, 0, 1, 1) == 0);
                CHECK(memcmp(ref, result, n * D * sizeof(float)) != 0);
            }
        }
        const size_t widths[] = {1, 2, 3, 4, 5, 9, ROWS};
        for (size_t m = 0; m < sizeof(widths) / sizeof(widths[0]); m++) {
            const size_t n = widths[m];
            CHECK(verify_moe(&engine, 0, input, n, result, 0) == 0);
            CHECK(memcmp(ref, result, n * D * sizeof(float)) == 0);
        }
        expert_cache_cleanup(&engine.expert_cache);
    }
    return 0;
}

static int test_moe(void) {
    quant_weights(shared_gate, F, D);
    quant_weights(shared_up, F, D);
    quant_weights(shared_down, D, F);
    for (size_t i = 0; i < D; i++) shared_selector[i] = sample() * .06f;
    for (size_t i = 0; i < ROWS * D; i++) input[i] = sample();
    for (size_t i = 0; i < ROWS; i++) input[i * D] = 1.0f;
    /* The same eight experts are selected by every row; the ordinary wide
     * path has enough assignments per expert to enter the packed kernel. */
    for (size_t i = 0; i < R; i++) {
        router[i * D] = 1.0f + (float)i * .012f;
        for (size_t j = 1; j < D; j++) router[i * D + j] = sample() * .003f;
    }
    qwen4_block_ctx *b = &engine.blocks[0];
    CHECK(expert_router_init(&b->router, router, 0, 1) == 0);
    b->shared_expert = (shared_expert_ctx){shared_gate, shared_up, shared_down, shared_selector, 0};
    b->gate_exps = routed_gate;
    b->up_exps = routed_up;
    b->down_exps = routed_down;
    const uint32_t types[] = {GGML_T_Q2_K, GGML_T_Q4_K};
    for (size_t d = 0; d < sizeof(types) / sizeof(types[0]); d++)
        for (size_t g = 0; g < sizeof(types) / sizeof(types[0]); g++)
            CHECK(test_moe_types(b, types[g], types[d]) == 0);
    forward_pass_cleanup(&engine);
    return 0;
}

static int test_hc(void) {
    enum { H = QWEN4_HC_DIM, LR = QWEN4_HC_LOW_RANK, S = QWEN4_HC_STREAMS, N = 9 };
    static float streams[N * H], norm[H], ref_inject[N * S], inject[N * S];
    static uint8_t hc_up[H * (LR / 32) * 34], hc_down[(LR + S) * (H / 32) * 34];
    quant_weights(hc_up, H, LR);
    quant_weights(hc_down, LR + S, H);
    for (size_t i = 0; i < N * H; i++) streams[i] = sample();
    for (size_t i = 0; i < H; i++) norm[i] = 1.0f + sample() * .125f;
    for (int has_inject = 0; has_inject <= 1; has_inject++) {
        hc_ctx hc = { .up = hc_up, .up_type = GGML_T_Q8_0, .down_inject = hc_down,
                      .down_type = GGML_T_Q8_0, .norm = norm, .rms_eps = 1e-6f,
                      .has_inject = has_inject, .npu_slot_down = -1, .npu_slot_up = -1 };
        for (size_t t = 0; t < N; t++)
            CHECK(hc_mix(&hc, streams + t * H, 1, ref + t * D,
                         has_inject ? ref_inject + t * S : NULL) == 0);
        CHECK(pass_hc(&hc, streams, N, result, has_inject ? inject : NULL, 0) == 0);
        CHECK(memcmp(ref + 8 * D, result + 8 * D, D * sizeof(float)) != 0);
        for (size_t n = 1; n <= N; n++) {
            CHECK(pass_hc(&hc, streams, n, result, has_inject ? inject : NULL, 1) == 0);
            CHECK(memcmp(ref, result, n * D * sizeof(float)) == 0);
            CHECK(!has_inject || memcmp(ref_inject, inject, n * S * sizeof(float)) == 0);
        }
        hc_cleanup(&hc);
    }
    return 0;
}

int main(void) {
    CHECK(setenv("QWEN4_COMPACT_HC", "1", 1) == 0);
    (void)qwen4_refresh_compact_hc();
    if (!cpu_stable_verify()) {
        puts("SKIP [stable verify] no AVX-VNNI backend");
        return 0;
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(12);
    CHECK(test_moe() == 0 && test_hc() == 0);
    puts("PASS [stable verify] Q2_K/Q4_K down and HC match serial; wide and short Q2_K grouped controls differ");
#else
    (void)test_moe;
    (void)test_hc;
    puts("SKIP [stable verify] no OpenMP");
#endif
    return 0;
}
