/* Synthetic, CPU-only integration of the real per-row MoE block path. */
#define _GNU_SOURCE
#include "engine.h"
#include "verify_metrics.h"
#include "quant.h"
#include "hw_caps.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int qwen4_test_verify_reuse_block(forward_pass_ctx *, int, const float *, size_t,
                                         float *, int, size_t [3]);
extern int qwen4_test_verify_fp_mode(void);
static int audit_calls;
static int observe(int b, size_t n, const float *in, const int *ids, const float *w, void *u) {
    (void)u; if (b != 0 || (n != 4 && n != 15) || !in || !ids || !w) return -1;
    audit_calls++; return 0;
}
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "verify reuse fixture failed at line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
    const size_t D = QWEN4_N_EMBD, F = QWEN4_FFN_EXP, E = QWEN4_N_EXPERTS;
    const size_t gr = (D / 256) * 84, dr = (F / 256) * 144;
    const size_t gs = F * gr, ds = D * dr, per = 2 * gs + ds;
    const size_t q8g = F * (D / 32) * 34, q8d = D * (F / 32) * 34;
    forward_pass_ctx *ctx = calloc(1, sizeof(*ctx));
    float *router = calloc(E * D, sizeof(float)), *shared_gate = calloc(D, sizeof(float));
    float *row = malloc(D * sizeof(float)), *input = calloc(4 * D, sizeof(float));
    float *base = calloc(4 * D, sizeof(float)), *out = calloc(4 * D, sizeof(float));
    uint8_t *sg = malloc(q8g), *su = malloc(q8g), *sd = malloc(q8d);
    uint8_t *gw = calloc(E, gs), *uw = calloc(E, gs), *dw = calloc(E, ds);
    CHECK(ctx && router && shared_gate && row && input && base && out && sg && su && sd && gw && uw && dw);
    for (size_t i = 0; i < D; i++) row[i] = ((int)(i % 17) - 8) * 0.002f;
    for (size_t r = 0; r < F; r++) {
        q8_0_quant_row(row, sg + r * (D / 32) * 34, D);
        q8_0_quant_row(row, su + r * (D / 32) * 34, D);
    }
    for (size_t r = 0; r < D; r++) q8_0_quant_row(row, sd + r * (F / 32) * 34, F);
    CHECK(q8_0_requant_q2k(sg, gw, F, D) == 0);
    CHECK(q8_0_requant_q2k(su, uw, F, D) == 0);
    CHECK(q8_0_requant_q4k(sd, dw, D, F) == 0);
    for (size_t e = 1; e < 16; e++) {
        memcpy(gw + e * gs, gw, gs); memcpy(uw + e * gs, uw, gs); memcpy(dw + e * ds, dw, ds);
        /* Distinct valid Q2_K scales, so expert IDs bind different weights. */
        for (size_t off = 0; off < gs; off += 84) {
            uint16_t scale; memcpy(&scale, gw + e * gs + off + 80, sizeof(scale));
            scale = (uint16_t)(scale + e * 8); memcpy(gw + e * gs + off + 80, &scale, sizeof(scale));
        }
    }
    for (size_t e = 0; e < 16; e++) router[e * D] = e < 8 ? 1.0f : -1.0f;
    qwen4_block_ctx *blk = &ctx->blocks[0];
    CHECK(expert_router_init(&blk->router, router, 0, 1.0f) == 0);
    blk->shared_expert = (shared_expert_ctx){sg, su, sd, shared_gate, 0};
    blk->gate_exps = gw; blk->up_exps = uw; blk->down_exps = dw;
    blk->gate_exp_type = blk->up_exp_type = GGML_T_Q2_K; blk->down_exp_type = GGML_T_Q4_K;
    blk->gate_exp_stride = blk->up_exp_stride = gs; blk->down_exp_stride = ds;
    CHECK(expert_cache_init(&ctx->expert_cache, 24, 8 * per) == 0);
    input[0] = input[D] = input[3 * D] = 1.0f; input[2 * D] = -1.0f;
    input[3 * D + 1] = 0.5f; /* same expert IDs as row 0, different kernel bytes */
    ctx->pos = 37;
    float *scores = calloc(4 * E, sizeof(float)), route_w[4 * QWEN4_TOP_K];
    int route_ids[4 * QWEN4_TOP_K];
    uint8_t q0[(QWEN4_N_EMBD / 256) * 292], q3[(QWEN4_N_EMBD / 256) * 292];
    CHECK(scores && expert_router_select_rows(&blk->router, input, 4, scores, route_ids, route_w) == 0);
    CHECK(memcmp(route_ids, route_ids + 3 * QWEN4_TOP_K, QWEN4_TOP_K * sizeof(int)) == 0);
    CHECK(memcmp(route_ids, route_ids + 2 * QWEN4_TOP_K, QWEN4_TOP_K * sizeof(int)) != 0);
    q8k_quant_row(input, q0, D); q8k_quant_row(input + 3 * D, q3, D);
    CHECK(memcmp(q0, q3, sizeof(q0)) != 0); free(scores);
    size_t st[3];
    CHECK(qwen4_test_verify_fp_mode() == 0);
    qwen4_verify_observe(observe, NULL); qwen4_verify_metrics_reset();
    unsetenv("QWEN4_VERIFY_EXPERT_REUSE");
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, base, 1, st) == 0);
    CHECK(st[0] == 0 && st[1] == 0 && st[2] == 0);
    qwen4_verify_metrics metrics = qwen4_verify_metrics_read();
    CHECK(audit_calls == 1 && metrics.blocks == 1 && metrics.per_row_blocks == 1 && metrics.per_row_executed == 32 && !metrics.skipped && metrics.unique_sum == 16);
    qwen4_verify_metrics_reset();
    CHECK(setenv("QWEN4_VERIFY_EXPERT_REUSE", "1", 1) == 0);
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, out, 1, st) == 0);
    CHECK(st[0] == 32 && st[1] == 24 && st[2] == 8);
    metrics = qwen4_verify_metrics_read();
    CHECK(audit_calls == 2 && metrics.blocks == 1 && metrics.per_row_blocks == 1 && metrics.per_row_executed == 24 && metrics.skipped == 8);
    CHECK(memcmp(base, out, 4 * D * sizeof(float)) == 0);
    CHECK(memcmp(base, base + 3 * D, D * sizeof(float)) != 0);
    CHECK(ctx->pos == 37);
    for (size_t i = 0; i < ctx->expert_cache.num_cached; i++) CHECK(ctx->expert_cache.entries[i].pin_count == 0);
    /* Verify opt-in has no effect outside checkpoint/tree verify. */
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, out, 0, st) == 0);
    CHECK(st[0] == 0 && memcmp(base, out, 4 * D * sizeof(float)) == 0);
    /* A new invocation must not reuse an earlier block's results. */
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, out, 1, st) == 0);
    CHECK(st[0] == 32 && st[1] == 24 && st[2] == 8 && memcmp(base, out, 4 * D * sizeof(float)) == 0);
    /* With one missing slot the last component cannot be pinned. Abort
     * without executing, leaking scratch or retaining any earlier pins. */
    expert_cache_cleanup(&ctx->expert_cache);
    CHECK(expert_cache_init(&ctx->expert_cache, 23, 8 * per) == 0);
    qwen4_verify_metrics_reset();
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, out, 1, st) != 0);
    metrics = qwen4_verify_metrics_read();
    CHECK(!st[0] && !metrics.skipped && !metrics.per_row_executed && metrics.eligible_blocks == 1);
    CHECK(ctx->expert_cache.num_cached == 23 && ctx->pos == 37);
    for (size_t i = 0; i < ctx->expert_cache.num_cached; i++) CHECK(ctx->expert_cache.entries[i].pin_count == 0);
    /* Grouped kernels are never reshaped or reused by the option. */
    expert_cache_cleanup(&ctx->expert_cache);
    CHECK(expert_cache_init(&ctx->expert_cache, 96, 32 * per) == 0);
    unsetenv("QWEN4_VERIFY_EXPERT_REUSE");
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, base, 1, st) == 0 && st[0] == 0);
    CHECK(setenv("QWEN4_VERIFY_EXPERT_REUSE", "1", 1) == 0);
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, input, 4, out, 1, st) == 0 && st[0] == 0);
    CHECK(memcmp(base, out, 4 * D * sizeof(float)) == 0 && ctx->pos == 37);
    /* The largest eligible width fits the smallest unoverridden cache. Test
     * actual grouped dispatch, not just the arithmetic used for sizing. */
    unsetenv("QWEN4_CACHE_MB");
    const size_t floor = 256u * 1024u * 1024u, width = 15, slots = qwen4_default_cache_slots(floor);
    CHECK(qwen4_default_cache_bytes() >= floor && slots >= 3 * width * QWEN4_TOP_K);
    CHECK(width * QWEN4_TOP_K * per <= floor && width * QWEN4_TOP_K * 3 * ds <= floor);
    expert_cache_cleanup(&ctx->expert_cache);
    CHECK(expert_cache_init(&ctx->expert_cache, slots, floor) == 0);
    float *wide = malloc(width * D * sizeof(float)), *result = malloc(width * D * sizeof(float));
    CHECK(wide && result);
    for (size_t i = 0; i < width; i++) memcpy(wide + i * D, input + (i % 4) * D, D * sizeof(float));
    qwen4_verify_metrics_reset();
    CHECK(qwen4_test_verify_reuse_block(ctx, 0, wide, width, result, 1, st) == 0);
    metrics = qwen4_verify_metrics_read();
    CHECK(st[0] == 0 && metrics.small_group_blocks == 1 && metrics.eligible_blocks == 0 &&
          metrics.group_assignments == width * QWEN4_TOP_K && !metrics.skipped);
    free(wide); free(result);
    puts("PASS verify dispatch: 15 Q2_K/Q4_K rows grouped, zero reuse eligibility at default cache floor");
    unsetenv("QWEN4_VERIFY_EXPERT_REUSE");
    qwen4_verify_observe(NULL,NULL);
    forward_pass_cleanup(ctx); free(ctx); free(router); free(shared_gate); free(row); free(input); free(base); free(out);
    free(sg); free(su); free(sd); free(gw); free(uw); free(dw);
    puts("PASS verify reuse: exact block outputs; 8/32 real expert calls skipped, negative activation, routes, state and default");
    return 0;
}
