/* Offline CPU fixture: project synthetic inputs with linker wraps, then run the
 * actual fused WY mixer. No model or accelerator provider is needed.
 * Link CPU-only layers, quant, quant_generic, CPU SIMD and gguf; compile with
 * -ffunction-sections and link with --gc-sections (no trace.o; this file
 * supplies the trace sink) and wraps for matmul_bf16_f32 and matmul_any_f32.
 * Run builds with QWEN4_TRACE_WY_WORKERS=0 and =1. */
#define _POSIX_C_SOURCE 200809L
#include "layers.h"
#include "quant.h"
#include "trace.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "WY fixture:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

static int sink_open = 1, fail_output;
static struct {
    unsigned seen;
    int summaries, nth;
    double stamp, total;
    struct { int tid; double ready, start, finish; } head[QWEN4_SSM_K_HEADS];
} capture;

int qwen4_trace_enabled(void) { return sink_open; }

double qwen4_trace_now_ms(void) {
    struct timespec ts;
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

/* Capture the real event call arguments without trace-file I/O. */
void qwen4_trace_event(const char *event, double stamp, const char *fields, ...) {
#ifdef _OPENMP
    CHECK(!omp_in_parallel());
#endif
    char line[256];
    va_list ap;
    va_start(ap, fields);
    int len = vsnprintf(line, sizeof(line), fields, ap);
    va_end(ap);
    CHECK(len > 0 && (size_t)len < sizeof(line));
    if (!strcmp(event, "wy_heads")) {
        int pairs;
        CHECK(capture.summaries++ == 0 && capture.seen == 0);
        CHECK(sscanf(line, "\"total_ms\":%lf,\"nth\":%d,\"pairs\":%d", &capture.total, &capture.nth, &pairs) == 3);
        CHECK(pairs == QWEN4_SSM_K_HEADS && capture.nth > 0 && capture.total >= 0);
        capture.stamp = stamp;
    } else {
        int kh, tid;
        double ready, start, finish;
        CHECK(!strcmp(event, "wy_head") && capture.summaries == 1 && stamp == capture.stamp);
        CHECK(sscanf(line, "\"kh\":%d,\"tid\":%d,\"ready_ms\":%lf,\"start_ms\":%lf,\"finish_ms\":%lf",
                     &kh, &tid, &ready, &start, &finish) == 5);
        CHECK(kh >= 0 && kh < QWEN4_SSM_K_HEADS && tid >= 0 && tid < capture.nth);
        CHECK(!(capture.seen & (1u << kh)));
        CHECK(0 <= ready && ready <= start && start <= finish && finish <= capture.total);
        capture.seen |= 1u << kh;
        capture.head[kh].tid = tid;
        capture.head[kh].ready = ready;
        capture.head[kh].start = start;
        capture.head[kh].finish = finish;
    }
}

int __wrap_matmul_bf16_f32(const float *a, const uint16_t *b, float *c, size_t m, size_t n, size_t k) {
    CHECK(b && n == 64 && k == QWEN4_N_EMBD);
    for (size_t t = 0; t < m; t++)
        for (size_t d = 0; d < n; d++)
            c[t * n + d] = a[t * k] + (float)((int)((t + d) % 17) - 8) * 0.03125f;
    return 0;
}

int __wrap_matmul_any_f32(const float *a, const void *b, uint32_t type, float *c, size_t m, size_t n, size_t k) {
    CHECK(b && type == GGML_T_F32);
    if (n == 12288 && k == QWEN4_N_EMBD) {
        for (size_t t = 0; t < m; t++)
            for (size_t d = 0; d < n; d++)
                c[t * n + d] = a[t * k] + (float)((int)((d * 31 + d / 128 + t * 17) % 97) - 48) * 0.00390625f;
    } else {
        CHECK(n == QWEN4_N_EMBD && k == 4096);
        if (fail_output) return -1;
        for (size_t t = 0; t < m; t++)
            for (size_t d = 0; d < n; d++)
                c[t * n + d] = a[t * k + d] + a[t * k + n + d] * 0.125f;
    }
    return 0;
}

enum { ROWS = 129, SNAPS = 3 };
static const size_t slab_bytes = (size_t)QWEN4_SSM_DELTA_FLOATS * sizeof(float);
static const size_t out_bytes = ROWS * (size_t)QWEN4_N_EMBD * sizeof(float);

typedef struct {
    qwen4_recurrent_state *state;
    qwen4_ssm_snapshot *snap;
    float *out;
} result;

static result run(ssm_ctx *ctx, const float *input, int rows, int prefill, const char *env, int expect_trace) {
    const int indices[SNAPS] = {31, 127, 128}; /* interior, tile boundary, final CoW */
    result r = {qwen4_recurrent_state_create(), calloc(SNAPS, sizeof(*r.snap)), malloc(out_bytes)};
    CHECK(r.state && r.snap && r.out);
    qwen4_ssm_snapshot *snaps[SNAPS];
    for (int s = 0; s < SNAPS; s++) snaps[s] = r.snap + s;
    CHECK((env ? setenv("QWEN4_TRACE_WY_WORKERS", env, 1) : unsetenv("QWEN4_TRACE_WY_WORKERS")) == 0);
    memset(&capture, 0, sizeof(capture));
    int n = rows == ROWS ? SNAPS : 0;
    int rc = prefill ? ssm_run_prefill_multi_ex(ctx, input, r.out, r.state, rows, n, indices, snaps)
                     : ssm_run_multi_ex(ctx, input, r.out, r.state, rows, n, indices, snaps);
    CHECK(rc == (fail_output ? -1 : 0));
    if (expect_trace) {
        CHECK(capture.summaries == 1 && capture.seen == (1u << QWEN4_SSM_K_HEADS) - 1);
        for (int i = 0; i < QWEN4_SSM_K_HEADS; i++)
            for (int j = i + 1; j < QWEN4_SSM_K_HEADS; j++)
                if (capture.head[i].tid == capture.head[j].tid) {
                    CHECK(capture.head[i].ready == capture.head[j].ready);
                    CHECK(capture.head[i].finish <= capture.head[j].start || capture.head[j].finish <= capture.head[i].start);
                }
    } else CHECK(capture.summaries == 0 && capture.seen == 0);
    return r;
}

static void release(result r) {
    for (int s = 0; s < SNAPS; s++) ssm_cow_snap_release(r.snap + s);
    qwen4_recurrent_state_free(r.state);
    free(r.snap);
    free(r.out);
}

static void same(result a, result b) {
    CHECK(!memcmp(a.out, b.out, out_bytes));
    CHECK(!memcmp(a.state->conv_history, b.state->conv_history, sizeof(a.state->conv_history)));
    CHECK(!memcmp(a.state->slabs[a.state->active_slab], b.state->slabs[b.state->active_slab], slab_bytes));
    for (int s = 0; s < SNAPS; s++) {
        CHECK(a.snap[s].owner == a.state && b.snap[s].owner == b.state);
        CHECK(!memcmp(a.snap[s].conv_history, b.snap[s].conv_history, sizeof(a.snap[s].conv_history)));
        CHECK(!memcmp(a.state->slabs[a.snap[s].slab_idx], b.state->slabs[b.snap[s].slab_idx], slab_bytes));
    }
    float max_abs = 0;
    for (size_t i = 0; i < out_bytes / sizeof(float); i++) {
        CHECK(isfinite(a.out[i]));
        max_abs = fmaxf(max_abs, fabsf(a.out[i]));
    }
    CHECK(max_abs > 0.01f);
}

int main(void) {
    static float input[ROWS * QWEN4_N_EMBD], conv[4 * QWEN4_SSM_CONV_CHANNELS], a[32], dt[32], norm[128];
    static const uint16_t dummy = 0;
    for (int t = 0; t < ROWS; t++) input[t * QWEN4_N_EMBD] = (float)(t % 9 - 4) * 0.015625f;
    for (size_t d = 0; d < sizeof(conv) / sizeof(*conv); d++) conv[d] = (float)(1 + d % 13) * 0.03125f;
    for (int d = 0; d < 32; d++) a[d] = -0.5f - (float)d * 0.015625f;
    for (int d = 0; d < 128; d++) norm[d] = 1.0f;
    ssm_ctx ctx = {.qkv_gate_weight = &dummy, .beta_alpha_weight = &dummy, .out_weight = &dummy,
                   .ssm_a = a, .dt_bias = dt, .norm_weight = norm, .owned_conv_t = conv, .rms_eps = 1e-5f};
    CHECK(unsetenv("QWEN4_PROFILE_GDN") == 0 && unsetenv("QWEN4_DISABLE_WY_GDN") == 0);
    CHECK(setenv("QWEN4_COMPACT_HC", "1", 1) == 0);
    (void)qwen4_refresh_compact_hc();
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
    const int compiled = 1;
#else
    const int compiled = 0;
#endif
    const int teams[] = {1, 4, 20};
    for (size_t i = 0; i < sizeof(teams) / sizeof(*teams); i++) {
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(teams[i]);
#endif
        result off = run(&ctx, input, ROWS, 1, NULL, 0);
        result on = run(&ctx, input, ROWS, 1, "1", compiled);
#ifdef _OPENMP
        if (compiled) CHECK(capture.nth == teams[i]);
#else
        if (compiled) CHECK(capture.nth == 1);
#endif
        same(off, on);
        release(off);
        release(on);
    }
    release(run(&ctx, input, ROWS, 0, "1", 0));
    release(run(&ctx, input, 8, 1, "1", 0));
    release(run(&ctx, input, ROWS, 1, "0", 0));
    sink_open = 0;
    release(run(&ctx, input, ROWS, 1, "1", 0));
    sink_open = 1;
    fail_output = 1;
    release(run(&ctx, input, ROWS, 1, "1", 0));
    puts("PASS: WY trace scope, head coverage and timing, bitwise synthetic output and CoW state");
    return 0;
}
