/* Compare a full MoE block on the original CIX weights; keep the prototype out of inference. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "engine.h"
#include "quant.h"
#include "xe_backend.h"

#define MAX_ROWS 128u
#define INPUT_BYTES (QWEN4_N_EMBD / 256u * 292u)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
}

typedef struct { const qwen4_block_ctx *blk; const float *in; size_t rows; float *out; } shared_job;
static int shared_work(void *opaque) {
    shared_job *s = opaque;
    return shared_expert_run_rows(&s->blk->shared_expert, s->in, s->rows, s->out);
}

static int gpu_block(const qwen4_block_ctx *blk, const float *input, size_t rows,
                     float *out, float *parts, qwen4_xe_moe_timing *timing, size_t *submits) {
    (void)parts;
    float scores[MAX_ROWS * QWEN4_N_EXPERTS], route_weights[MAX_ROWS * QWEN4_TOP_K];
    int ids[MAX_ROWS * QWEN4_TOP_K];
    uint8_t q8[MAX_ROWS * INPUT_BYTES];
    if (expert_router_select_rows(&blk->router, input, rows, scores, ids, route_weights)) return -1;
    for (size_t t = 0; t < rows; ++t) q8k_quant_row(input + t*QWEN4_N_EMBD, q8 + t*INPUT_BYTES, QWEN4_N_EMBD);

    qwen4_xe_route route[MAX_ROWS * QWEN4_TOP_K];
    size_t slots[MAX_ROWS * QWEN4_TOP_K];
    size_t n = 0;
    unsigned max = 0;
    for (unsigned e = 0; e < QWEN4_N_EXPERTS; ++e) {
        for (size_t i = 0; i < rows * QWEN4_TOP_K; ++i) if ((unsigned)ids[i] == e) {
            route[n] = (qwen4_xe_route){(uint32_t)(i / QWEN4_TOP_K), e};
            slots[n++] = i;
            max = e;
        }
    }
    if (n != rows * QWEN4_TOP_K) return -1;
    const uint8_t *weights[] = {blk->gate_exps, blk->up_exps, blk->down_exps};
    shared_job job = {blk, input, rows, out};
    ++*submits;
    return qwen4_xe_moe_block(q8, rows, weights, max + 1, route, n, slots, route_weights,
                              out, NULL, timing, shared_work, &job);
}

static int measure(forward_pass_ctx *ctx, int layer, size_t rows) {
    size_t n = rows * QWEN4_N_EMBD;
    float *input = malloc(n*sizeof(float)), *cpu = malloc(n*sizeof(float)), *gpu = malloc(n*sizeof(float));
    float *parts = malloc(n*QWEN4_TOP_K*sizeof(float));
    int rc = -1;
    if (!input || !cpu || !gpu || !parts) goto done;
    /* The existing MoE fixture also uses token embeddings as input. */
    for (size_t t = 0; t < rows; ++t)
        if (engine_embed_token(ctx, 42 + (int)t, input+t*QWEN4_N_EMBD) != 0) goto done;
    qwen4_xe_moe_timing timing = {0};
    size_t submits = 0;
    if (engine_run_block_moe(ctx, layer, input, rows, cpu) != 0 ||
        gpu_block(&ctx->blocks[layer], input, rows, gpu, parts, &timing, &submits) != 0) {
        fprintf(stderr, "MoE warmup failed layer=%d rows=%zu submissions=%zu\n", layer, rows, submits);
        goto done;
    }
    /* Check every output after each pair. The fixed tolerance is the existing
     * split-layer MoE fixture's absolute tolerance. */
    for (unsigned pair = 0; pair < 3; ++pair) {
        double cpu_ms = 0, gpu_ms = 0;
        timing = (qwen4_xe_moe_timing){0};
        submits = 0;
        for (unsigned i = 0; i < 2; ++i) {
            double t = now_ms();
            if ((pair+i)%2 == 0) {
                if (engine_run_block_moe(ctx, layer, input, rows, cpu) != 0) goto done;
                cpu_ms = now_ms()-t;
            } else {
                if (gpu_block(&ctx->blocks[layer], input, rows, gpu, parts, &timing, &submits) != 0) goto done;
                gpu_ms = now_ms()-t;
            }
        }
        float err = 0;
        for (size_t j = 0; j < n; ++j) {
            if (!isfinite(cpu[j]) || !isfinite(gpu[j])) goto done;
            err = fmaxf(err, fabsf(cpu[j]-gpu[j]));
        }
        printf("%s layer=%d rows=%zu pair=%u cpu_ms=%.3f gpu_ms=%.3f import_ms=%.3f submit_wait_ms=%.3f device_ms=%.3f submits=%zu max_abs=%.8g\n",
               err < 3e-5f ? "PASS" : "FAIL", layer, rows, pair+1, cpu_ms, gpu_ms, timing.import_ms, timing.submit_ms, timing.device_ms, submits, (double)err);
        fflush(stdout);
        if (err >= 3e-5f) goto done;
    }
    rc = 0;
done:
    free(input); free(cpu); free(gpu); free(parts);
    return rc;
}

static int measure_q4k_gu_parity(forward_pass_ctx *ctx) {
    /* Verify PHASE=3 (Q4_K gate+up SwiGLU) against CPU Q4_K MoE using arena-resident Q4_K blocks. */
    const size_t rows = 32u, n = rows * QWEN4_N_EMBD;
    float *input = malloc(n * sizeof(float));
    float *cpu   = malloc(n * sizeof(float));
    float *gpu   = malloc(n * sizeof(float));
    int rc = -1;
    if (!input || !cpu || !gpu) goto done;
    for (size_t t = 0; t < rows; ++t)
        if (engine_embed_token(ctx, 100 + (int)t, input + t * QWEN4_N_EMBD) != 0) goto done;

    qwen4_block_ctx saved = ctx->blocks[1];
    ctx->blocks[1].gate_exps       = saved.down_exps;
    ctx->blocks[1].up_exps         = ctx->blocks[36].down_exps;
    ctx->blocks[1].gate_exp_type   = GGML_T_Q4_K;
    ctx->blocks[1].up_exp_type     = GGML_T_Q4_K;
    ctx->blocks[1].gate_exp_stride = 512u * (QWEN4_N_EMBD / 256u) * 144u;
    ctx->blocks[1].up_exp_stride   = 512u * (QWEN4_N_EMBD / 256u) * 144u;

    int cpu_rc = engine_run_block_moe(ctx, 1, input, rows, cpu);
    const qwen4_block_ctx q4blk = ctx->blocks[1];
    ctx->blocks[1] = saved;
    if (cpu_rc != 0) goto done;

    float scores[32u * QWEN4_N_EXPERTS], route_weights[32u * QWEN4_TOP_K];
    int ids[32u * QWEN4_TOP_K];
    uint8_t q8[32u * INPUT_BYTES];
    if (expert_router_select_rows(&q4blk.router, input, rows, scores, ids, route_weights)) goto done;
    for (size_t t = 0; t < rows; ++t) q8k_quant_row(input + t * QWEN4_N_EMBD, q8 + t * INPUT_BYTES, QWEN4_N_EMBD);

    qwen4_xe_route route[32u * QWEN4_TOP_K];
    size_t slots[32u * QWEN4_TOP_K];
    size_t cnt = 0;
    unsigned max_e = 0;
    for (unsigned e = 0; e < QWEN4_N_EXPERTS; ++e) {
        for (size_t i = 0; i < rows * QWEN4_TOP_K; ++i) if ((unsigned)ids[i] == e) {
            route[cnt] = (qwen4_xe_route){(uint32_t)(i / QWEN4_TOP_K), e};
            slots[cnt++] = i;
            max_e = e;
        }
    }
    const uint8_t *weights[3] = { q4blk.gate_exps, q4blk.up_exps, q4blk.down_exps };
    shared_job job = { &q4blk, input, rows, gpu };
    qwen4_xe_moe_timing timing = {0};
    if (qwen4_xe_moe_block_ex(q8, rows, weights, max_e + 1u, route, cnt, 1, slots, route_weights,
                              gpu, NULL, &timing, shared_work, &job) != 0) goto done;

    float err = 0.0f;
    for (size_t j = 0; j < n; ++j) {
        if (!isfinite(cpu[j]) || !isfinite(gpu[j])) goto done;
        err = fmaxf(err, fabsf(cpu[j] - gpu[j]));
    }
    printf("%s q4k_gu_phase3 rows=%zu device_ms=%.3f max_abs=%.8g\n",
           err < 3e-5f ? "PASS" : "FAIL", rows, timing.device_ms, (double) err);
    if (err < 3e-5f) rc = 0;
done:
    free(input); free(cpu); free(gpu);
    return rc;
}

int main(int argc, char **argv) {
    setenv("QWEN4_XE_MOE_MIN_ROWS", "0", 1);
    if (argc != 4 || qwen4_xe_enable() != 0) {
        fprintf(stderr, "Usage: %s <shard1.gguf> <shard2.gguf> <shard3.gguf>\n", argv[0]);
        return 2;
    }
    gguf_model_set set;
    const char *paths[] = {argv[1], argv[2], argv[3]};
    if (gguf_set_open(&set, paths, 3) != 0) return 2;
    forward_pass_ctx *ctx = calloc(1, sizeof(*ctx));
    int rc = 1;
    if (!ctx || set.total_tensors != 882 || forward_pass_init(ctx, &set, 0, 0) != 0) goto done;
    const int layers[] = {0, 36};
    for (unsigned i = 0; i < sizeof(layers)/sizeof(*layers); ++i) {
        const qwen4_block_ctx *b = &ctx->blocks[layers[i]];
        if (b->gate_exp_type != GGML_T_Q2_K || b->up_exp_type != GGML_T_Q2_K || b->down_exp_type != GGML_T_Q4_K) goto cleanup;
        for (size_t rows = 16; rows <= MAX_ROWS; rows *= 2)
            if (measure(ctx, layers[i], rows) != 0) goto cleanup;
    }
    if (measure_q4k_gu_parity(ctx) != 0) goto cleanup;
    rc = 0;
cleanup:
    forward_pass_cleanup(ctx);
done:
    free(ctx);
    gguf_set_close(&set);
    return rc;
}
