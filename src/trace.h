#pragma once

#include <stddef.h>

/* Per-inference-thread context for opt-in JSONL timing traces. Shape notes
 * apply to one provider operation, even when it is rejected before submit. */
typedef struct {
    size_t pass_rows, full_m, full_n;
    int block;
    const char *phase;
} qwen4_trace_context;
extern _Thread_local qwen4_trace_context qwen4_trace;
int qwen4_trace_enabled(void);
double qwen4_trace_now_ms(void);
void qwen4_trace_event(const char *event, double start, const char *fields, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

/* Diagnostic builds only: wrap the synchronous dispatch after trace_shape.
 * Workers fill disjoint slots. Only the caller emits, after provider unlock. */
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
typedef struct {
    _Alignas(64) double start;
    double finish;
    int cpu_start, cpu_finish;
    size_t tiles8, tiles4, tail_quads;
} qwen4_q8_worker;
typedef struct qwen4_q8_chunk {
    struct qwen4_q8_chunk *next;
    size_t m0, rows, cols;
    double pack, gemm, end;
    int nth, capacity;
    qwen4_q8_worker workers[];
} qwen4_q8_chunk;
_Static_assert(_Alignof(qwen4_q8_worker) == 64 && sizeof(qwen4_q8_worker) == 64,
               "each worker must own a complete cache line");
_Static_assert(_Alignof(qwen4_q8_chunk) == 64 && sizeof(qwen4_q8_chunk) % 64 == 0 &&
               offsetof(qwen4_q8_chunk, workers) % 64 == 0, "misaligned worker array");
int qwen4_trace_q8_workers_enabled(void);
void qwen4_trace_q8_begin(void);
void qwen4_trace_q8_end(void);
int qwen4_trace_cpu_id(void);
extern _Thread_local size_t qwen4_trace_q8_ldc;
qwen4_q8_chunk *qwen4_trace_q8_chunk(size_t m0, size_t rows, size_t cols, int capacity);
#else
static inline int qwen4_trace_q8_workers_enabled(void) { return 0; }
static inline void qwen4_trace_q8_begin(void) {}
static inline void qwen4_trace_q8_end(void) {}
#endif

static inline void qwen4_trace_set_pass(size_t rows) {
    qwen4_trace = (qwen4_trace_context){.pass_rows = rows, .block = -1,
                                        .phase = rows ? "pass" : "other"};
}
static inline void qwen4_trace_set_layer(int block) { qwen4_trace.block = block; }
static inline void qwen4_trace_set_phase(const char *phase) { qwen4_trace.phase = phase; }
static inline void qwen4_trace_shape(size_t m, size_t n) {
    if (!qwen4_trace_enabled()) return;
    qwen4_trace.full_m = m;
    qwen4_trace.full_n = n;
}
static inline void qwen4_trace_layer_event(double start, const char *mixer, double ple,
                                           double attn, double mix, double ffn, double moe,
                                           double total) {
    qwen4_trace_set_phase("layer");
    qwen4_trace_event("layer", start,
                      "\"mixer\":\"%s\",\"ple_ms\":%.6f,\"hc_attn_ms\":%.6f,"
                      "\"mixer_ms\":%.6f,\"hc_ffn_ms\":%.6f,\"moe_ms\":%.6f,\"total_ms\":%.6f",
                      mixer, ple, attn, mix, ffn, moe, total);
}
static inline void qwen4_trace_head_event(double start, size_t rows, double total, int rc) {
    qwen4_trace_event("head", start, "\"rows\":%zu,\"total_ms\":%.6f,\"rc\":%d", rows, total, rc);
}
static inline void qwen4_trace_pass_event(double start, double head, double total, int rc) {
    qwen4_trace_set_layer(-1);
    qwen4_trace_set_phase("pass");
    qwen4_trace_event("pass", start, "\"head_ms\":%.6f,\"total_ms\":%.6f,\"rc\":%d",
                      head, total, rc);
    qwen4_trace_set_pass(0);
}
