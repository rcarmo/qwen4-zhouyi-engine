#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "trace.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static pthread_once_t trace_once = PTHREAD_ONCE_INIT;
static FILE *trace_file;
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
#include <stdint.h>
#ifdef __linux__
#include <sched.h>
#endif
static int trace_q8_workers;
#endif
_Thread_local qwen4_trace_context qwen4_trace = {.block = -1, .phase = "other"};

static void trace_init(void) {
    const char *path = getenv("QWEN4_TRACE");
    if (!path) path = getenv("QWEN4_XE_TRACE");
    if (!path || !*path || !strcmp(path, "0")) return;
#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
    const char *workers = getenv("QWEN4_TRACE_Q8_WORKERS");
    trace_q8_workers = workers && !strcmp(workers, "1");
#endif
    if (!strcmp(path, "1") || !strcmp(path, "stderr")) {
        trace_file = stderr;
    } else {
        trace_file = fopen(path, "a");
        if (trace_file) setvbuf(trace_file, NULL, _IOLBF, 0);
        else perror("QWEN4_TRACE");
    }
}

int qwen4_trace_enabled(void) {
    pthread_once(&trace_once, trace_init);
    return trace_file != NULL;
}

double qwen4_trace_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* All event names and phases are internal literals. Emit outside provider locks. */
void qwen4_trace_event(const char *event, double start, const char *fields, ...) {
    if (!qwen4_trace_enabled()) return;
    FILE *f = trace_file;
    va_list ap;
    flockfile(f);
    fprintf(f, "{\"event\":\"%s\",\"ts_ms\":%.6f,\"pass_rows\":%zu,\"block\":%d,\"phase\":\"%s\",",
            event, start, qwen4_trace.pass_rows, qwen4_trace.block, qwen4_trace.phase);
    va_start(ap, fields);
    vfprintf(f, fields, ap);
    va_end(ap);
    fputs("}\n", f);
    funlockfile(f);
}

#if defined(QWEN4_TRACE_Q8_WORKERS) && QWEN4_TRACE_Q8_WORKERS
_Thread_local size_t qwen4_trace_q8_ldc;
static _Thread_local qwen4_q8_chunk *first_chunk, *last_chunk;
static _Thread_local size_t scope_depth, outer_ldc;

int qwen4_trace_q8_workers_enabled(void) {
    return qwen4_trace_enabled() && trace_q8_workers;
}

int qwen4_trace_cpu_id(void) {
#ifdef __linux__
    return sched_getcpu();
#else
    return -1;
#endif
}

void qwen4_trace_q8_begin(void) {
    /* The provider consumes/clears the shape before entering the callback. */
    if (scope_depth++ == 0) outer_ldc = qwen4_trace.full_n;
    /* Suppress nested callbacks: never flush an outer buffer under a lock. */
    qwen4_trace_q8_ldc = scope_depth == 1 ? outer_ldc : 0;
}

qwen4_q8_chunk *qwen4_trace_q8_chunk(size_t m0, size_t rows, size_t cols, int capacity) {
    if (!qwen4_trace_q8_ldc || capacity < 1 ||
        (size_t)capacity > (SIZE_MAX - sizeof(qwen4_q8_chunk)) / sizeof(qwen4_q8_worker))
        return NULL;
    const size_t bytes = sizeof(qwen4_q8_chunk) + (size_t)capacity * sizeof(qwen4_q8_worker);
    qwen4_q8_chunk *c = aligned_alloc(_Alignof(qwen4_q8_chunk), bytes);
    if (!c) return NULL; /* Never reject a projection for lack of trace storage. */
    *c = (qwen4_q8_chunk){.m0 = m0, .rows = rows, .cols = cols, .capacity = capacity};
    if (last_chunk) last_chunk->next = c;
    else first_chunk = c;
    last_chunk = c;
    c->pack = qwen4_trace_now_ms();
    return c;
}

void qwen4_trace_q8_end(void) {
    if (!scope_depth) return;
    if (--scope_depth) {
        if (scope_depth == 1) qwen4_trace_q8_ldc = outer_ldc;
        return;
    }
    const size_t ldc = outer_ldc;
    qwen4_q8_chunk *pending = first_chunk;
    first_chunk = last_chunk = NULL;
    qwen4_trace_q8_ldc = outer_ldc = 0;
    while (pending) {
        qwen4_q8_chunk *c = pending;
        pending = c->next;
        qwen4_trace_event("cpu_q8_gemm", c->gemm,
                          "\"k\":2048,\"ldc\":%zu,\"m0\":%zu,\"rows\":%zu,\"cols\":%zu,\"nth\":%d,"
                          "\"pack_ms\":%.6f,\"gemm_ms\":%.6f",
                          ldc, c->m0, c->rows, c->cols, c->nth,
                          c->gemm - c->pack, c->end - c->gemm);
        for (int i = 0; i < c->nth && i < c->capacity; i++) {
            const qwen4_q8_worker *w = &c->workers[i];
            qwen4_trace_event("cpu_q8_worker", w->start,
                              "\"gemm_ts_ms\":%.6f,\"tid\":%d,\"cpu_start\":%d,\"cpu_finish\":%d,"
                              "\"start_ms\":%.6f,\"finish_ms\":%.6f,\"tiles8\":%zu,\"tiles4\":%zu,\"tail_quads\":%zu",
                              c->gemm, i, w->cpu_start, w->cpu_finish, w->start - c->gemm,
                              w->finish - c->gemm, w->tiles8, w->tiles4, w->tail_quads);
        }
        free(c);
    }
}
#endif
