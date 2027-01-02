/* Offline CPU fixture: project synthetic inputs with linker wraps, then run the
 * actual fused WY mixer. No model or accelerator provider is needed.
 * Link CPU-only layers, quant, quant_generic, CPU SIMD and gguf; compile with
 * -ffunction-sections and link with --gc-sections (no trace.o; this file
 * supplies the trace sink) and wraps for matmul_bf16_f32 and matmul_any_f32.
 * Run builds with QWEN4_TRACE_WY_WORKERS=0 and =1. For the crossover,
 * use a private build with QWEN4_WY_CROSSOVER=1 and
 * QWEN4_WY_CROSSOVER_TEST=1 (mock x86 probe) or =2 (generic stub).
 * For gate risk, use a separate build with QWEN4_WY_RISK=1 and
 * QWEN4_WY_CROSSOVER_TEST=1 (same mock provider, but no crossover). */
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
#include "wy_crossover.h"
#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
#define TEST_WY_CROSSOVER 1
#endif
#if WY_GATE_RISK
#define TEST_WY_RISK 1
#include <fenv.h>
#include "wy_gate_risk.h"
#endif
#if QWEN4_WY_CROSSOVER_TEST == 1 && (defined(TEST_WY_CROSSOVER) || defined(TEST_WY_RISK))
#include "cpu/x86_64/wy_crossover_probe.h"
#endif
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "WY fixture:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

static int sink_open = 1, fail_output, decay_case, verify_fixture;
#ifdef TEST_WY_CROSSOVER
static struct {
    unsigned workers;
    int events, nth, hot, p, e, applied, valid, hot_p;
    int kh[WY_XOVER_TEAM], pre_cpu[WY_XOVER_TEAM], post_cpu[WY_XOVER_TEAM];
    int pre_ok[WY_XOVER_TEAM], post_ok[WY_XOVER_TEAM];
    int visit[QWEN4_SSM_K_HEADS], owner[QWEN4_SSM_K_HEADS];
} cross_capture;

void qwen4_test_wy_xover_pair(int kh, int tid) {
    CHECK(kh >= 0 && kh < QWEN4_SSM_K_HEADS);
    CHECK(__atomic_fetch_add(&cross_capture.visit[kh], 1, __ATOMIC_RELAXED) == 0);
    cross_capture.owner[kh] = tid;
}
#endif

#if defined(QWEN4_WY_CROSSOVER_TEST) && QWEN4_WY_CROSSOVER_TEST == 1 && (defined(TEST_WY_CROSSOVER) || defined(TEST_WY_RISK))
static const int cross_cpu[] = {11, 6, 0, 9, 13, 8, 2, 12, 10, 4, 14, 15};
enum { CROSS_OK, CROSS_AFFINITY, CROSS_NO_CPUID, CROSS_VENDOR, CROSS_LEAF, CROSS_TYPE,
       CROSS_UNEXPECTED_CPU, CROSS_DUPLICATE, CROSS_FP, CROSS_UNIFORM_FP, CROSS_POST };
static int cross_case;

wy_xover_probe_data qwen4_test_wy_xover_probe(int tid, int after) {
    const int cpu = cross_cpu[tid];
    wy_xover_probe_data d = {.singleton_cpu = cpu, .before_cpu = cpu, .after_cpu = cpu,
                            .cpuid_allowed = 1, .intel = 1, .hybrid = 1, .max_leaf = 0x1a,
                            .native_type = cpu < 8 ? 0x40 : 0x20, .mxcsr = 0x1f80u | (after ? 0x30u : 0)};
    if (after && cpu == 6 && cross_case == CROSS_POST) d.after_cpu = 11;
    if (cross_case == CROSS_UNIFORM_FP) d.mxcsr |= 1u << 15;
    if (!after && cpu == 6) {
        switch (cross_case) {
        case CROSS_AFFINITY: d.singleton_cpu = -1; break;
        case CROSS_NO_CPUID: d.cpuid_allowed = 0; break;
        case CROSS_VENDOR: d.intel = 0; break;
        case CROSS_LEAF: d.max_leaf = 7; break;
        case CROSS_TYPE: d.native_type = 0; break;
        case CROSS_UNEXPECTED_CPU: d.singleton_cpu = d.before_cpu = d.after_cpu = 1; break;
        case CROSS_DUPLICATE: d.singleton_cpu = d.before_cpu = d.after_cpu = 0; break;
        case CROSS_FP: d.mxcsr ^= 1u << 13; break;
        }
    }
    return d;
}
#endif
#ifdef TEST_WY_RISK
static struct {
    unsigned workers, stable, features;
    int events, nth, valid, timing, full, interior;
} risk_capture;
#endif
static struct {
    unsigned seen;
    uint32_t v_timing, v_counts;
    int summaries, nth, block;
    double stamp, total;
    struct { int tid; double ready, start, finish; } head[QWEN4_SSM_K_HEADS];
    struct { size_t rows, terms, nonzero_d, eg, l_decay, l_core, delta, scaled; } counts[QWEN4_SSM_V_HEADS];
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
    char line[640];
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
#ifdef TEST_WY_CROSSOVER
    } else if (!strcmp(event, "wy_crossover")) {
        char mode;
        CHECK(cross_capture.events++ == 0);
        CHECK(sscanf(line, "\"mode\":\"hot-%c\",\"nth\":%d,\"hot_kh\":%d,\"p_tid\":%d,\"e_tid\":%d,\"applied\":%d,\"valid\":%d",
                     &mode, &cross_capture.nth, &cross_capture.hot, &cross_capture.p, &cross_capture.e,
                     &cross_capture.applied, &cross_capture.valid) == 7);
        CHECK(mode == 'p' || mode == 'e');
        cross_capture.hot_p = mode == 'p';
    } else if (!strcmp(event, "wy_crossover_worker")) {
        int tid, kh, cpu, kind, ok, post_cpu, post_kind, post_ok;
        unsigned fp, post_fp;
        CHECK(sscanf(line, "\"tid\":%d,\"reserved_kh\":%d,\"pre_cpu\":%d,\"pre_kind\":%d,\"pre_fp\":%u,\"pre_ok\":%d,"
                     "\"post_cpu\":%d,\"post_kind\":%d,\"post_fp\":%u,\"post_ok\":%d",
                     &tid, &kh, &cpu, &kind, &fp, &ok, &post_cpu, &post_kind, &post_fp, &post_ok) == 10);
        CHECK(tid >= 0 && tid < WY_XOVER_TEAM && !(cross_capture.workers & (1u << tid)));
        cross_capture.workers |= 1u << tid;
        cross_capture.kh[tid] = kh;
        cross_capture.pre_cpu[tid] = cpu;
        cross_capture.post_cpu[tid] = post_cpu;
        cross_capture.pre_ok[tid] = ok;
        cross_capture.post_ok[tid] = post_ok;
        if (kh >= 0) CHECK(ok && (cpu == 6 || cpu == 8) && fp == 0x1f80 && post_fp == fp);
        else CHECK(post_cpu == -1 && post_ok == 0);
#endif
#ifdef TEST_WY_RISK
    } else if (!strcmp(event, "wy_risk")) {
        char mode[16];
        int schema;
        CHECK(capture.summaries == 1 && stamp == capture.stamp && risk_capture.events++ == 0);
        CHECK(sscanf(line, "\"mode\":\"%15[^\"]\",\"nth\":%d,\"mapping_valid\":%d,\"schema\":%d",
                     mode, &risk_capture.nth, &risk_capture.valid, &schema) == 4 && schema == 1);
        CHECK(!strcmp(mode, "features") || !strcmp(mode, "timing"));
        risk_capture.timing = !strcmp(mode, "timing");
        CHECK(risk_capture.nth == capture.nth);
    } else if (!strcmp(event, "wy_risk_worker")) {
        int tid, stable, p_cpu, p_type, p_ok, a_cpu, a_type, a_ok;
        unsigned p_fp, a_fp;
        CHECK(stamp == capture.stamp);
        CHECK(sscanf(line, "\"tid\":%d,\"stable\":%d,\"pre_cpu\":%d,\"pre_kind\":%d,\"pre_fp\":%u,\"pre_ok\":%d,"
                     "\"post_cpu\":%d,\"post_kind\":%d,\"post_fp\":%u,\"post_ok\":%d",
                     &tid,&stable,&p_cpu,&p_type,&p_fp,&p_ok,&a_cpu,&a_type,&a_fp,&a_ok) == 10);
        CHECK(tid >= 0 && tid < WY_XOVER_TEAM && !(risk_capture.workers & (1u << tid)));
        risk_capture.workers |= 1u << tid;
#if QWEN4_WY_CROSSOVER_TEST == 1
        CHECK(p_cpu == cross_cpu[tid] && a_cpu == p_cpu && p_ok && p_fp == 0x1f80 && a_fp == p_fp);
        CHECK(p_type == (p_cpu < 8 ? WY_XOVER_P : WY_XOVER_E));
        if (stable) CHECK(a_ok && a_type == p_type);
#else
        CHECK(!p_ok && !a_ok && !stable);
#endif
        if (stable) risk_capture.stable |= 1u << tid;
    } else if (!strcmp(event, "wy_gate_risk")) {
        int kh;
        unsigned full, partial, small, interior, unknown[2], bins[4][WY_RISK_BINS];
        unsigned long long scan;
        CHECK(stamp == capture.stamp && !risk_capture.timing);
        CHECK(sscanf(line, "\"kh\":%d,\"scan_ns\":%llu,\"full\":%u,\"partial\":%u,\"short\":%u,\"interior\":%u,"
                     "\"unknown\":[%u,%u],\"suffix0\":[%u,%u,%u,%u,%u,%u,%u,%u],\"end0\":[%u,%u,%u,%u,%u,%u,%u,%u],"
                     "\"suffix1\":[%u,%u,%u,%u,%u,%u,%u,%u],\"end1\":[%u,%u,%u,%u,%u,%u,%u,%u]",
                     &kh,&scan,&full,&partial,&small,&interior,&unknown[0],&unknown[1],
#define WY_TEST_BINS(row) &bins[row][0],&bins[row][1],&bins[row][2],&bins[row][3],&bins[row][4],&bins[row][5],&bins[row][6],&bins[row][7]
                     WY_TEST_BINS(0), WY_TEST_BINS(1), WY_TEST_BINS(2), WY_TEST_BINS(3)) == 40);
#undef WY_TEST_BINS
        CHECK(kh >= 0 && kh < QWEN4_SSM_K_HEADS && !(risk_capture.features & (1u << kh)));
        CHECK(scan > 0 && !partial && !small && !unknown[0] && !unknown[1]);
        for (int i = 0; i < 4; i++) {
            unsigned sum = 0;
            for (int j = 0; j < WY_RISK_BINS; j++) sum += bins[i][j];
            CHECK(sum == (i % 2 ? full : full * 63));
        }
        if (risk_capture.features) CHECK(risk_capture.full == (int)full && risk_capture.interior == (int)interior);
        risk_capture.full = (int)full;
        risk_capture.interior = (int)interior;
        risk_capture.features |= 1u << kh;
#endif
    } else if (!strcmp(event, "wy_head")) {
        int kh, tid;
        double ready, start, finish;
        CHECK(capture.summaries == 1 && stamp == capture.stamp);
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
    } else {
        int kh, h, tid, used = 0;
        size_t wy_tiles, recur_tiles;
        CHECK(sscanf(line, "\"kh\":%d,\"h\":%d,\"tid\":%d,\"wy_tiles\":%zu,\"recur_tiles\":%zu,%n",
                     &kh, &h, &tid, &wy_tiles, &recur_tiles, &used) == 5 && used > 0);
        int hot = capture.block == 4 ? 9 : capture.block == 34 ? 4 : -1;
        CHECK(hot > 0 && (kh == 0 || kh == hot) && (h == kh || h == kh + QWEN4_SSM_K_HEADS));
        CHECK(tid >= 0 && wy_tiles == 1 && recur_tiles == 2);
        if (capture.summaries) CHECK(stamp == capture.stamp && tid == capture.head[kh].tid);
        const uint32_t bit = UINT32_C(1) << h;
        if (!strcmp(event, "wy_v_timing")) {
            int valid;
            double wall[5], cpu[5];
            CHECK(!(capture.v_timing & bit));
            CHECK(sscanf(line + used, "\"cpu_valid\":%d,\"prep_ms\":[%lf,%lf],\"decay_delta_ms\":[%lf,%lf],"
                         "\"core_ms\":[%lf,%lf],\"rank_ms\":[%lf,%lf],\"recur_ms\":[%lf,%lf]",
                         &valid, &wall[0], &cpu[0], &wall[1], &cpu[1], &wall[2], &cpu[2],
                         &wall[3], &cpu[3], &wall[4], &cpu[4]) == 11 && valid == 1);
            for (int i = 0; i < 5; i++) CHECK(isfinite(wall[i]) && isfinite(cpu[i]) && wall[i] > 0 && cpu[i] > 0);
            capture.v_timing |= bit;
        } else {
            CHECK(!strcmp(event, "wy_v_counts") && !(capture.v_counts & bit));
            CHECK(sscanf(line + used, "\"forced_scalar_rows\":%zu,\"forced_scalar_terms\":%zu,\"forced_scalar_nonzero_d\":%zu,"
                         "\"sub_egamma\":%zu,\"sub_l_decay\":%zu,\"sub_l_core\":%zu,\"sub_delta\":%zu,\"sub_delta_scaled\":%zu",
                         &capture.counts[h].rows, &capture.counts[h].terms, &capture.counts[h].nonzero_d,
                         &capture.counts[h].eg, &capture.counts[h].l_decay, &capture.counts[h].l_core,
                         &capture.counts[h].delta, &capture.counts[h].scaled) == 8);
            capture.v_counts |= bit;
        }
    }
}

int __wrap_matmul_bf16_f32(const float *a, const uint16_t *b, float *c, size_t m, size_t n, size_t k) {
    CHECK(b && n == 64 && k == QWEN4_N_EMBD);
    for (size_t t = 0; t < m; t++)
        for (size_t d = 0; d < n; d++) {
            size_t id = verify_fixture ? (size_t)a[t * k + 1] : t;
            float v = a[t * k] + (float)((int)((id + d) % 17) - 8) * 0.03125f;
            if (decay_case && (d == 36 || d == 41)) v = 32.0f;
            if (decay_case && (d == 4 || d == 9)) v = -4.0f;
            c[t * n + d] = v;
        }
    return 0;
}

int __wrap_matmul_any_f32(const float *a, const void *b, uint32_t type, float *c, size_t m, size_t n, size_t k) {
    CHECK(b && type == GGML_T_F32);
    if (n == 12288 && k == QWEN4_N_EMBD) {
        for (size_t t = 0; t < m; t++) {
            size_t id = verify_fixture ? (size_t)a[t * k + 1] : t;
            for (size_t d = 0; d < n; d++)
                c[t * n + d] = a[t * k] + (float)((int)((d * 31 + d / 128 + id * 17) % 97) - 48) * 0.00390625f;
        }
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

typedef struct {
    qwen4_recurrent_state *state;
    qwen4_ssm_snapshot *snap;
    float *out;
    int rows;
} result;

static result run(ssm_ctx *ctx, const float *input, int rows, int prefill, const char *env, int expect_trace) {
    const int default_indices[SNAPS] = {31, 127, 128}; /* interior, tile boundary, final CoW */
    const int cross_indices[SNAPS] = {255, 447, 511}; /* X17 full-tile checkpoints */
    const int risk_indices[SNAPS] = {100, 959, 1023}; /* one interior snapshot */
    const int *indices = rows == 1024 ? risk_indices : rows == 512 ? cross_indices : default_indices;
    result r = {qwen4_recurrent_state_create(), calloc(SNAPS, sizeof(*r.snap)),
                malloc((size_t)rows * QWEN4_N_EMBD * sizeof(float)), rows};
    CHECK(r.state && r.snap && r.out);
    qwen4_ssm_snapshot *snaps[SNAPS];
    for (int s = 0; s < SNAPS; s++) snaps[s] = r.snap + s;
    CHECK((env ? setenv("QWEN4_TRACE_WY_WORKERS", env, 1) : unsetenv("QWEN4_TRACE_WY_WORKERS")) == 0);
    memset(&capture, 0, sizeof(capture));
#ifdef TEST_WY_CROSSOVER
    memset(&cross_capture, 0, sizeof(cross_capture));
#endif
#ifdef TEST_WY_RISK
    memset(&risk_capture, 0, sizeof(risk_capture));
#endif
    capture.block = ctx->block_idx;
    int n = (rows == ROWS || rows == 512 || rows == 1024) ? SNAPS : 0;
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
    CHECK(a.rows == b.rows);
    const size_t out_bytes = (size_t)a.rows * QWEN4_N_EMBD * sizeof(float);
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

#ifdef TEST_WY_CROSSOVER
static void check_cross(int nth, int hot, int applied, int valid, int hot_p) {
    CHECK(cross_capture.events == 1 && cross_capture.nth == nth && cross_capture.hot == hot);
    CHECK(cross_capture.applied == applied && cross_capture.valid == valid && cross_capture.hot_p == hot_p);
    CHECK(cross_capture.workers == (nth == WY_XOVER_TEAM ? (1u << WY_XOVER_TEAM) - 1 : 0));
    for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) CHECK(cross_capture.visit[kh] == 1);
    if (!applied) {
        CHECK(cross_capture.p == -1 && cross_capture.e == -1);
        for (int i = 0; i < nth; i++) CHECK(cross_capture.workers == 0 || cross_capture.kh[i] == -1);
        return;
    }
    const int p = cross_capture.p, e = cross_capture.e;
    CHECK(p == 1 && e == 5); /* Deliberately shuffled, not P-first. */
    CHECK(cross_capture.pre_cpu[p] == 6 && cross_capture.pre_cpu[e] == 8);
    CHECK(cross_capture.post_cpu[p] == 6 && cross_capture.post_cpu[e] == 8);
    CHECK(cross_capture.post_ok[p] == valid && cross_capture.post_ok[e]);
    CHECK(cross_capture.kh[p] == (hot_p ? hot : 0) && cross_capture.kh[e] == (hot_p ? 0 : hot));
    CHECK(cross_capture.owner[hot] == (hot_p ? p : e) && cross_capture.owner[0] == (hot_p ? e : p));
    for (int i = 0; i < nth; i++) if (i != p && i != e) CHECK(cross_capture.kh[i] == -1);
}

static void check_no_cross(void) {
    CHECK(cross_capture.events == 0 && cross_capture.workers == 0);
    for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) CHECK(cross_capture.visit[kh] == 0);
}

static void crossover_fixture(ssm_ctx *ctx, int trace) {
    static float input[512 * QWEN4_N_EMBD];
    for (int t = 0; t < 512; t++) input[t * QWEN4_N_EMBD] = (float)(t % 9 - 4) * 0.015625f;
    CHECK(unsetenv("QWEN4_TRACE_WY_DETAIL") == 0);
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(WY_XOVER_TEAM);
#endif
    const char *heads = trace ? "1" : NULL;
    for (int block = 4; block <= 34; block += 30) {
        ctx->block_idx = block;
        int hot = block == 4 ? 9 : 4;
        CHECK(unsetenv("QWEN4_WY_CROSSOVER") == 0);
        result off = run(ctx, input, 512, 1, heads, trace);
        check_no_cross();
        for (int mode = 0; mode < 2; mode++) {
            CHECK(setenv("QWEN4_WY_CROSSOVER", mode ? "hot-p" : "hot-e", 1) == 0);
            result r = run(ctx, input, 512, 1, heads, trace);
#if QWEN4_WY_CROSSOVER_TEST == 1
            check_cross(WY_XOVER_TEAM, hot, 1, 1, mode);
#else
            check_cross(WY_XOVER_TEAM, hot, 0, 0, mode); /* generic provider stub */
#endif
            same(off, r);
            release(r);
        }
#if QWEN4_WY_CROSSOVER_TEST == 1
        if (block == 4) {
            for (cross_case = CROSS_AFFINITY; cross_case <= CROSS_POST; cross_case++) {
                result r = run(ctx, input, 512, 1, heads, trace);
                check_cross(WY_XOVER_TEAM, hot, cross_case == CROSS_POST, 0, 1);
                same(off, r);
                release(r);
            }
            cross_case = CROSS_OK;
#ifdef _OPENMP
            omp_set_num_threads(4);
            result wrong_team = run(ctx, input, 512, 1, heads, trace);
            check_cross(4, hot, 0, 0, 1);
            same(off, wrong_team);
            release(wrong_team);
            omp_set_num_threads(WY_XOVER_TEAM);
#endif
        }
#endif
        release(off);
    }
    release(run(ctx, input, ROWS, 1, heads, trace));
    check_no_cross();
    release(run(ctx, input, 512, 0, heads, 0));
    check_no_cross();
    ctx->block_idx = 2;
    release(run(ctx, input, 512, 1, heads, trace));
    check_no_cross();
    ctx->block_idx = 4;
    sink_open = 0;
    release(run(ctx, input, 512, 1, heads, 0));
    check_no_cross();
    sink_open = 1;
    fail_output = 1;
    release(run(ctx, input, 512, 1, heads, 0));
    CHECK(cross_capture.events == 0 && cross_capture.workers == 0);
    for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) CHECK(cross_capture.visit[kh] == 1);
    fail_output = 0;
    puts("PASS: WY crossover exact state/snapshots, once-only owners, verified-plan fallbacks");
}
#endif

#ifdef TEST_WY_RISK
static void risk_unit(void) {
    const int fp_before = fetestexcept(FE_ALL_EXCEPT);
    const float p16 = 0x1p-16f, p14 = 0x1p-14f, p2 = 0x1p-2f;
    wy_gate_decay d = {0};
    for (int i = 0; i < 6; i++) wy_gate_decay_add(&d, &p16);
    CHECK(d.lo == 96 * 256 && d.hi == d.lo && wy_gate_decay_bin(d) == WY_RISK_LT112);
    wy_gate_decay_add(&d, &p16);
    CHECK(wy_gate_decay_bin(d) == WY_RISK_LT126);
    wy_gate_decay_add(&d, &p14);
    CHECK(wy_gate_decay_bin(d) == WY_RISK_NEAR);
    wy_gate_decay_add(&d, &p2);
    CHECK(wy_gate_decay_bin(d) == WY_RISK_CUTOFF);
    CHECK(wy_gate_decay_bin((wy_gate_decay){.lo = 32501, .hi = 32501}) == WY_RISK_NEAR);
    CHECK(wy_gate_decay_bin((wy_gate_decay){.lo = 32502, .hi = 32502}) == WY_RISK_CUTOFF);
    CHECK(wy_gate_decay_bin((wy_gate_decay){.lo = 32501, .hi = 32502}) == WY_RISK_AMBIG);
    const uint32_t near_quarter = UINT32_C(0x3e800001);
    float g;
    memcpy(&g, &near_quarter, sizeof(g));
    d = (wy_gate_decay){0};
    for (int i = 0; i < 63; i++) wy_gate_decay_add(&d, &g);
    CHECK(d.lo < 126 * 256 && d.hi == 126 * 256 && wy_gate_decay_bin(d) == WY_RISK_AMBIG);
    const uint32_t invalid[] = {UINT32_C(0xbf800000), UINT32_C(0x3f800001), UINT32_C(0x7f800001), UINT32_C(1)};
    const unsigned flags[] = {WY_RISK_NEG, WY_RISK_GT1, WY_RISK_NONFINITE, WY_RISK_SUBGATE};
    for (int i = 0; i < 4; i++) {
        memcpy(&g, invalid+i, sizeof(g));
        d = (wy_gate_decay){0};
        wy_gate_decay_add(&d, &g);
        CHECK(d.unknown == flags[i] && wy_gate_decay_bin(d) == WY_RISK_UNKNOWN);
    }

    enum { RISK_ROWS = 147 };
    static float gates[RISK_ROWS * QWEN4_SSM_V_HEADS];
    for (int i = 0; i < RISK_ROWS * QWEN4_SSM_V_HEADS; i++) gates[i] = 1.0f;
    gates[0] = -0.0f; /* first gate is in end, but not any scaled-row suffix */
    memcpy(&gates[63 * QWEN4_SSM_V_HEADS + QWEN4_SSM_K_HEADS], invalid+2, sizeof(float));
    const int indices[] = {63, 70}; /* tile end and active interior snapshot */
    float *bases[] = {gates, gates};
    wy_gate_pair_risk pair = {0};
    wy_gate_risk_scan(&pair, gates, RISK_ROWS, 0, 2, indices, bases);
    CHECK(pair.full == 1 && pair.partial == 1 && pair.interior == 1 && pair.short_tiles == 0);
    CHECK(pair.v[0].end[WY_RISK_ZERO] == 1 && pair.v[0].end[WY_RISK_LT96] == 1);
    CHECK(pair.v[0].suffix[WY_RISK_ZERO] == 0 && pair.v[0].suffix[WY_RISK_LT96] == 81);
    CHECK(pair.v[1].end[WY_RISK_UNKNOWN] == 1 && pair.v[1].suffix[WY_RISK_UNKNOWN] == 63);
    CHECK(pair.v[1].unknown == WY_RISK_NONFINITE && pair.v[1].suffix[WY_RISK_LT96] == 18);
    gates[0] = 1.0f;
    gates[63 * QWEN4_SSM_V_HEADS] = 0.0f;
    bases[1] = NULL; /* Inactive snapshot must not suppress the second full tile. */
    pair = (wy_gate_pair_risk){0};
    wy_gate_risk_scan(&pair, gates, 137, 0, 2, indices, bases);
    CHECK(pair.full == 2 && pair.short_tiles == 1 && pair.partial == 0 && pair.interior == 0);
    CHECK(pair.v[0].suffix[WY_RISK_ZERO] == 63 && pair.v[0].suffix[WY_RISK_LT96] == 63);
    CHECK(fetestexcept(FE_ALL_EXCEPT) == fp_before);
}

static void risk_fixture(ssm_ctx *ctx) {
    static float input[1024 * QWEN4_N_EMBD];
    for (int t = 0; t < 1024; t++) input[t * QWEN4_N_EMBD] = (float)(t % 9 - 4) * 0.015625f;
    CHECK(unsetenv("QWEN4_TRACE_WY_DETAIL") == 0);
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(WY_XOVER_TEAM);
#endif
    const unsigned map_mask = (1u << WY_XOVER_TEAM) - 1;
#if QWEN4_WY_CROSSOVER_TEST == 1
    const int mapping_ok = 1;
#else
    const int mapping_ok = 0;
#endif
    risk_unit();
    for (int rows = 512; rows <= 1024; rows *= 2) {
        ctx->block_idx = rows == 512 ? 4 : 38; /* span the fused scope, not only X17 blocks */
        CHECK(unsetenv("QWEN4_WY_RISK") == 0);
        result off = run(ctx, input, rows, 1, NULL, 0);
        CHECK(!risk_capture.events && !risk_capture.workers && !risk_capture.features);
        /* Block 4 would otherwise emit the detailed timing/count events. */
        CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "timing", 1) == 0);
        CHECK(setenv("QWEN4_WY_RISK", "timing", 1) == 0);
        result timing = run(ctx, input, rows, 1, NULL, 1);
        CHECK(risk_capture.events == 1 && risk_capture.timing && risk_capture.valid == mapping_ok);
        CHECK(risk_capture.workers == map_mask && risk_capture.stable == (mapping_ok ? map_mask : 0));
        CHECK(risk_capture.features == 0 && !capture.v_timing && !capture.v_counts);
        CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "counts", 1) == 0);
        CHECK(setenv("QWEN4_WY_RISK", "features", 1) == 0);
        result features = run(ctx, input, rows, 1, NULL, 1);
        CHECK(risk_capture.events == 1 && !risk_capture.timing && risk_capture.valid == mapping_ok);
        CHECK(!capture.v_timing && !capture.v_counts);
        CHECK(unsetenv("QWEN4_TRACE_WY_DETAIL") == 0);
        CHECK(risk_capture.workers == map_mask && risk_capture.features == (1u << QWEN4_SSM_K_HEADS) - 1);
        CHECK(risk_capture.full == (rows == 512 ? 8 : 15) && risk_capture.interior == (rows == 1024));
        same(off, timing);
        same(off, features);
        release(timing);
        release(features);
#if QWEN4_WY_CROSSOVER_TEST == 1
        if (rows == 512) {
            cross_case = CROSS_POST;
            result invalid = run(ctx, input, rows, 1, NULL, 1);
            CHECK(risk_capture.events == 1 && !risk_capture.valid && risk_capture.stable == (map_mask ^ (1u << 1)));
            CHECK(risk_capture.features == (1u << QWEN4_SSM_K_HEADS) - 1);
            same(off, invalid);
            release(invalid);
            cross_case = CROSS_OK;
        }
#endif
#ifdef _OPENMP
        if (rows == 512) {
            omp_set_num_threads(4);
            CHECK(setenv("QWEN4_WY_RISK", "timing", 1) == 0);
            result small_team = run(ctx, input, rows, 1, NULL, 1);
            CHECK(risk_capture.events == 1 && risk_capture.nth == 4 && !risk_capture.valid);
            CHECK(!risk_capture.workers && !risk_capture.features);
            same(off, small_team);
            release(small_team);
            omp_set_num_threads(WY_XOVER_TEAM);
        }
#endif
        release(off);
    }
    release(run(ctx, input, ROWS, 1, NULL, 0));
    CHECK(!risk_capture.events && !risk_capture.features);
    release(run(ctx, input, 512, 0, NULL, 0));
    CHECK(!risk_capture.events && !risk_capture.features);
    sink_open = 0;
    release(run(ctx, input, 512, 1, NULL, 0));
    CHECK(!risk_capture.events && !risk_capture.features);
    sink_open = 1;
    fail_output = 1;
    release(run(ctx, input, 512, 1, NULL, 0));
    CHECK(!risk_capture.events && !risk_capture.features);
    fail_output = 0;
    puts("PASS: WY risk hand bins/coverage, whole-team mapping, unique records, and byte-exact state");
}
#endif

/* Use position-stable projection mocks; verify the actual recurrence and
 * the state retained after rejecting all or part of a long draft. */
static void check_stable_verify(ssm_ctx *ctx) {
    enum { N = 33, D = QWEN4_N_EMBD };
    static float input[N * D], batch[N * D], serial[D];
    const int lengths[] = {1, 8, N};
    verify_fixture = 1;
    for (int t = 0; t < N; t++) {
        input[t * D] = .015625f * (float)(t % 9 - 4);
        input[t * D + 1] = (float)t;
    }
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        int keep = lengths[i];
        qwen4_recurrent_state *wide = qwen4_recurrent_state_create();
        qwen4_recurrent_state *one = qwen4_recurrent_state_create();
        qwen4_ssm_snapshot snap = {0};
        CHECK(wide && one);
        CHECK(ssm_run_verify(ctx, input, batch, wide, N, 0, &snap) == 0);
        memcpy(wide->conv_history, snap.conv_history, sizeof(wide->conv_history));
        CHECK(ssm_cow_restore_from_snap(wide, &snap) == 0);
        CHECK(ssm_fast_forward(ctx, wide, keep - 1) == 0);
        for (int t = 0; t < keep; t++) {
            CHECK(ssm_run(ctx, input + t * D, serial, one, 1) == 0);
            CHECK(memcmp(serial, batch + t * D, sizeof(serial)) == 0);
        }
        CHECK(memcmp(wide->conv_history, one->conv_history, sizeof(one->conv_history)) == 0);
        CHECK(memcmp(wide->slabs[wide->active_slab], one->slabs[one->active_slab], slab_bytes) == 0);
        ssm_cow_snap_release(&snap);
        qwen4_recurrent_state_free(wide);
        qwen4_recurrent_state_free(one);
    }
    for (int branch = 0; branch <= 2; branch++) {
        qwen4_recurrent_state *wide = qwen4_recurrent_state_create();
        qwen4_recurrent_state *one = qwen4_recurrent_state_create();
        qwen4_ssm_snapshot snap = {0};
        CHECK(wide && one);
        CHECK(ssm_run_verify(ctx, input, batch, wide, 3, 1, &snap) == 0);
        CHECK(ssm_run(ctx, input, serial, one, 1) == 0);
        CHECK(memcmp(serial, batch, sizeof(serial)) == 0);
        if (branch) {
            CHECK(ssm_run(ctx, input + branch * D, serial, one, 1) == 0);
            CHECK(memcmp(serial, batch + branch * D, sizeof(serial)) == 0);
        }
        if (branch == 2) {
            /* Commit path substitutes the sibling data before replaying it. */
            const size_t c = QWEN4_SSM_CONV_CHANNELS, h = QWEN4_SSM_V_HEADS;
            memcpy(ctx->verify_qkv + c, ctx->verify_qkv + 2*c, c * sizeof(float));
            memcpy(ctx->verify_conv + c, ctx->verify_conv + 2*c, c * sizeof(float));
            memcpy(ctx->verify_gates + h, ctx->verify_gates + 2*h, h * sizeof(float));
            memcpy(ctx->verify_betas + h, ctx->verify_betas + 2*h, h * sizeof(float));
        }
        if (branch != 1) { /* The primary is already the active slab. */
            memcpy(wide->conv_history, snap.conv_history, sizeof(wide->conv_history));
            CHECK(ssm_cow_restore_from_snap(wide, &snap) == 0);
            CHECK(ssm_fast_forward(ctx, wide, branch != 0) == 0);
        }
        CHECK(memcmp(wide->conv_history, one->conv_history, sizeof(one->conv_history)) == 0);
        CHECK(memcmp(wide->slabs[wide->active_slab], one->slabs[one->active_slab], slab_bytes) == 0);
        ssm_cow_snap_release(&snap);
        qwen4_recurrent_state_free(wide);
        qwen4_recurrent_state_free(one);
    }
    verify_fixture = 0;
    puts("PASS [GDN verify] exact linear and tree outputs, commit and rollback state");
}

int main(void) {
    static float input[ROWS * QWEN4_N_EMBD], conv[4 * QWEN4_SSM_CONV_CHANNELS], a[32], dt[32], norm[128];
    static float conv_original[4 * QWEN4_SSM_CONV_CHANNELS];
    static const uint16_t dummy = 0;
    for (int t = 0; t < ROWS; t++) input[t * QWEN4_N_EMBD] = (float)(t % 9 - 4) * 0.015625f;
    for (int k = 0; k < 4; k++) for (int c = 0; c < QWEN4_SSM_CONV_CHANNELS; c++) {
        const int d = k * QWEN4_SSM_CONV_CHANNELS + c;
        conv_original[c * 4 + k] = conv[d] = (float)(1 + d % 13) * 0.03125f;
    }
    for (int d = 0; d < 32; d++) a[d] = -0.5f - (float)d * 0.015625f;
    for (int d = 0; d < 128; d++) norm[d] = 1.0f;
    ssm_ctx ctx = {.qkv_gate_weight = &dummy, .beta_alpha_weight = &dummy, .out_weight = &dummy,
                   .ssm_a = a, .dt_bias = dt, .norm_weight = norm, .conv1d_weight = conv_original,
                   .owned_conv_t = conv, .rms_eps = 1e-5f};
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
    fail_output = 0;

#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    check_stable_verify(&ctx);
    decay_case = 1;
    a[4] = a[9] = -1.37f / 32.0f; /* 64-row gamma: -87.68 at the last row, then reset. */
    for (int i = 0; i < 2; i++) {
        ctx.block_idx = i ? 34 : 4;
        const int hot = i ? 4 : 9;
        const uint32_t selected = UINT32_C(1) | (UINT32_C(1) << hot);
        const uint32_t mask = selected | (selected << QWEN4_SSM_K_HEADS);
        CHECK(unsetenv("QWEN4_TRACE_WY_DETAIL") == 0);
        result off = run(&ctx, input, ROWS, 1, NULL, 0);
        CHECK(capture.v_timing == 0 && capture.v_counts == 0);
        CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "timing", 1) == 0);
        result timing = run(&ctx, input, ROWS, 1, "1", compiled);
        CHECK(capture.v_timing == (compiled ? mask : 0) && capture.v_counts == 0);
        same(off, timing);
        CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "counts", 1) == 0);
        result counts = run(&ctx, input, ROWS, 1, NULL, 0);
        CHECK(capture.v_timing == 0 && capture.v_counts == (compiled ? mask : 0));
        same(off, counts);
        if (compiled) {
            CHECK(capture.counts[hot].rows == 6 && capture.counts[hot].terms == 363);
            CHECK(capture.counts[hot].nonzero_d == 363 && capture.counts[hot].eg == 1);
            CHECK(capture.counts[hot].l_decay > 0 && capture.counts[hot].scaled > 0);
            CHECK(capture.counts[0].rows == 0 && capture.counts[0].terms == 0 && capture.counts[0].eg == 0);
            CHECK(capture.counts[hot + 16].rows == 0 && capture.counts[hot + 16].eg == 0);
        }
        release(off);
        release(timing);
        release(counts);
    }
    /* At slope -2.1, rows 38..63 are forced-scalar; each has at most 41
     * nonzero relative-decay terms. Absolute gamma jumps past the subnormal window. */
    a[4] = -2.1f / 32.0f;
    CHECK(unsetenv("QWEN4_TRACE_WY_DETAIL") == 0);
    result zero_off = run(&ctx, input, ROWS, 1, NULL, 0);
    CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "counts", 1) == 0);
    result zero_on = run(&ctx, input, ROWS, 1, NULL, 0);
    same(zero_off, zero_on);
    if (compiled) {
        CHECK(capture.counts[4].rows == 26 && capture.counts[4].terms == 1313);
        CHECK(capture.counts[4].nonzero_d == 1060 && capture.counts[4].eg == 0);
    }
    release(zero_off);
    release(zero_on);
    release(run(&ctx, input, ROWS, 0, "1", 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    release(run(&ctx, input, 8, 1, NULL, 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    sink_open = 0;
    release(run(&ctx, input, ROWS, 1, NULL, 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    sink_open = 1;
    fail_output = 1;
    release(run(&ctx, input, ROWS, 1, NULL, 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    fail_output = 0;
    CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "invalid", 1) == 0);
    release(run(&ctx, input, ROWS, 1, NULL, 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    CHECK(setenv("QWEN4_TRACE_WY_DETAIL", "counts", 1) == 0);
    ctx.block_idx = 2;
    release(run(&ctx, input, ROWS, 1, NULL, 0));
    CHECK(capture.v_timing == 0 && capture.v_counts == 0);
    puts("PASS: WY trace scope, per-V-head timing/counts, bitwise synthetic output and CoW state");
#ifdef TEST_WY_CROSSOVER
    crossover_fixture(&ctx, compiled);
#endif
#ifdef TEST_WY_RISK
    risk_fixture(&ctx);
#endif
    ctx.owned_conv_t = NULL; /* The fixture borrows the static transposed weights. */
    ssm_cleanup(&ctx);
    return 0;
}
