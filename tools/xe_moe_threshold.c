/* One block, no forward_pass_init, KV, PLE or MTP. As in check_xe_safety,
 * include the backend so the fixture can reject silent CPU fallback. */
#include "xe_backend.c"
#include "engine.h"
#include "quant.h"

#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return -1; \
} } while (0)

static int bind_block(forward_pass_ctx *ctx, const gguf_model_set *set, int layer) {
    qwen4_block_ctx *b = &ctx->blocks[layer];
    const uint64_t dims[] = {QWEN4_N_EMBD, QWEN4_N_EXPERTS};
    const uint64_t emb[] = {QWEN4_N_EMBD, QWEN4_VOCAB_SIZE};
    ctx->vocab_size = QWEN4_VOCAB_SIZE;
    ctx->hidden_dim = QWEN4_N_EMBD;
    ctx->token_embd_type = GGML_T_Q8_0;
    ctx->token_embd_weight = gguf_set_require_tensor(set, "token_embd.weight", GGML_T_Q8_0, 2, emb, NULL);
    REQUIRE(ctx->token_embd_weight);
    char name[64];
    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp.weight", layer);
    const float *router = gguf_set_require_tensor(set, name, GGML_T_F32, 2, dims, NULL);
    float scale = 1.0f;
    if (gguf_set_get_f32(set, "qwen4exp.expert_weights_scale", &scale) != 0 || scale <= 0) scale = 1.0f;
    REQUIRE(router && !expert_router_init(&b->router, router, layer, scale));
    REQUIRE(!shared_expert_init_set(&b->shared_expert, set, layer));
    const void *g, *u, *d;
    size_t gs, us, ds;
    REQUIRE(!layer_load_experts_set_ex(set, layer, &g, &gs, &b->gate_exp_type,
                                       &u, &us, &b->up_exp_type, &d, &ds, &b->down_exp_type));
    REQUIRE((b->gate_exp_type == GGML_T_Q2_K || b->gate_exp_type == GGML_T_Q4_K) &&
            b->up_exp_type == b->gate_exp_type && b->down_exp_type == GGML_T_Q4_K);
    const size_t k = QWEN4_N_EMBD * QWEN4_FFN_EXP;
    b->gate_exp_stride = b->up_exp_stride = ggml_weight_row_bytes(b->gate_exp_type, k);
    b->down_exp_stride = ggml_weight_row_bytes(b->down_exp_type, k);
    REQUIRE(gs && ds && gs == us && gs == QWEN4_N_EXPERTS * b->gate_exp_stride &&
            ds == QWEN4_N_EXPERTS * b->down_exp_stride);
    REQUIRE(!expert_cache_init(&ctx->expert_cache, 3 * QWEN4_N_EXPERTS, gs + us + ds));
    REQUIRE(!qwen4_xe_setup_moe_arena(g, gs, u, us, d, ds, &b->gate_exps, &b->up_exps, &b->down_exps));
    fprintf(stderr, "layer=%d gate=%s arena_bytes=%zu threads=%d perf_threads=%d\n", layer,
            b->gate_exp_type == GGML_T_Q2_K ? "Q2_K" : "Q4_K", gs + us + ds,
            omp_get_max_threads(), qwen4_omp_perf_threads());
    return 0;
}

static int run_one(forward_pass_ctx *ctx, int layer, size_t rows, const float *in,
                   float *out, int lower, double *elapsed) {
    REQUIRE(!setenv("QWEN4_XE_MOE_MIN_ROWS", lower ? "64" : "128", 1));
    const size_t expected = g_moe_attempts + (rows >= (lower ? 64u : 128u));
    for (size_t i = 0; i < rows * QWEN4_N_EMBD; i++) out[i] = NAN;
    double start = xe_now_ms();
    int rc = engine_run_block_moe(ctx, layer, in, rows, out);
    *elapsed = xe_now_ms() - start;
    REQUIRE(!rc && g_moe_attempts == expected && g_moe_successes == expected &&
            g_moe_arena_hits == expected && !g_moe_map_skips && !g_moe_failures);
    return 0;
}

/* Let each path settle after switching devices. Keep the final buffer for
 * element-wise comparison, checking dispatch counters on all six calls. */
static int series(forward_pass_ctx *ctx, int layer, size_t rows, const float *in,
                  float *out, int arm, int steady, double *elapsed) {
    if (!steady) return run_one(ctx, layer, rows, in, out, arm, elapsed);
    double sum = 0;
    for (int i = 0; i < 6; i++) {
        double t;
        REQUIRE(!run_one(ctx, layer, rows, in, out, arm, &t));
        if (i >= 3) sum += t;
    }
    *elapsed = sum / 3;
    return 0;
}

static int compare(forward_pass_ctx *ctx, int layer, int steady) {
    static const size_t sizes[] = {63, 64, 80, 95, 96, 112, 127, 128};
    static float in[128 * QWEN4_N_EMBD], out[2][128 * QWEN4_N_EMBD];
    const int count = sizeof(sizes) / sizeof(sizes[0]);
    /* Warm every size, then rotate sizes and reverse the first arm each round. */
    puts("layer,rows,pair,first,ms128,ms64,max_abs");
    for (int p = steady ? 1 : 0; p <= (steady ? 4 : 8); p++) {
        /* In steady mode each held-out input is tested in both orders. */
        int seed = steady ? 9 + (p - 1) / 2 : p;
        for (int j = 0; j < count; j++) {
            int idx = (j + 3 * p) % count;
            size_t rows = sizes[idx];
            for (size_t i = 0; i < rows; i++)
                REQUIRE(!engine_embed_token(ctx, 42 + 1024 * seed + (int)i, in + i * QWEN4_N_EMBD));
            int first = (p + idx) & 1;
            double ms[2];
            for (int i = 0; i < 2; i++) {
                int arm = first ^ i;
                REQUIRE(!series(ctx, layer, rows, in, out[arm], arm, steady, &ms[arm]));
            }
            float err = 0;
            for (size_t i = 0; i < rows * QWEN4_N_EMBD; i++) {
                REQUIRE(isfinite(out[0][i]) && isfinite(out[1][i]));
                err = fmaxf(err, fabsf(out[0][i] - out[1][i]));
            }
            REQUIRE(err < 3e-5f);
            if (p) printf("%d,%zu,%d,%d,%.6f,%.6f,%.9g\n", layer, rows, p, first ? 64 : 128,
                          ms[0], ms[1], (double)err);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    int steady = argc == 6 && !strcmp(argv[5], "--steady");
    if (argc != 5 && !steady) {
        fprintf(stderr, "Usage: %s LAYER SHARD1 SHARD2 SHARD3 [--steady]\n", argv[0]);
        return 2;
    }
    char *end;
    long layer = strtol(argv[1], &end, 10);
    if (end == argv[1] || *end || layer < 0 || layer >= QWEN4_N_BLOCKS) return 2;
    qwen4_setup_omp_topology(argv, "300000");
    if (setenv("QWEN4_XE_MOE_GPU_PCT", "46", 1) || unsetenv("QWEN4_XE_MOE_MAX_CHUNK") ||
        unsetenv("QWEN4_XE_REFLINK_DIR") || qwen4_xe_enable()) return 1;
    const char *files[] = {argv[2], argv[3], argv[4]};
    gguf_model_set set;
    if (gguf_set_open(&set, files, 3)) return 1;
    forward_pass_ctx *ctx = calloc(1, sizeof(*ctx));
    int failed = !ctx || set.total_tensors != 882 || bind_block(ctx, &set, (int)layer) ||
                 compare(ctx, (int)layer, steady);
    forward_pass_cleanup(ctx);
    free(ctx);
    gguf_set_close(&set);
    return failed;
}
