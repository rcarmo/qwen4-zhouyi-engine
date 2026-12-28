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
