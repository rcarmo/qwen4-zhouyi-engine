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
_Thread_local qwen4_trace_context qwen4_trace = {.block = -1, .phase = "other"};

static void trace_init(void) {
    const char *path = getenv("QWEN4_TRACE");
    if (!path) path = getenv("QWEN4_XE_TRACE");
    if (!path || !*path || !strcmp(path, "0")) return;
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
