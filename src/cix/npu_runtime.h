#pragma once
#include "npu_prefill.h"
#include <stdlib.h>
#include <unistd.h>

typedef struct {
    zhouyi_dev dev;
    prefill_ctx prefill;
    int opened, initialized;
} npu_session;

static inline int npu_default_enabled(void) {
#ifdef QWEN4_REAL_AIPU_UAPI
    return !getenv("QWEN4_NO_NPU") && access("/dev/aipu", R_OK | W_OK) == 0;
#else
    return 0;
#endif
}

static inline prefill_ctx *npu_start(npu_session *s) {
    if (zhouyi_open(&s->dev, "/dev/aipu") != 0) return NULL;
    s->opened = 1;
    if (prefill_init(&s->prefill, &s->dev, 0, "assets/q4m_24x512x2048") != 0) return NULL;
    s->initialized = 1;
    return &s->prefill;
}

static inline int npu_stop(npu_session *s) {
    if (s->initialized) prefill_cleanup(&s->prefill);
    return s->opened ? zhouyi_close(&s->dev) : 0;
}

static inline npu_stats npu_counters(const prefill_ctx *p) {
    if (!p) return (npu_stats){0};
    return (npu_stats){p->completed_jobs, p->completed_dense_jobs,
                       p->completed_gate_jobs + p->completed_up_jobs + p->completed_down_jobs, p->routed_npu_rows,
                       p->routed_cpu_rows};
}

static inline int npu_available(const prefill_ctx *p) {
    return p && p->ready && !p->dev->quarantined && !p->dev->unknown_jobs;
}
static inline int npu_can_dense(const prefill_ctx *p, size_t rows) {
    return npu_available(p) && rows >= NPU_DENSE_MIN_ROWS;
}
static inline size_t npu_chunk_size(void) {
    return 1344u;
}
static inline int npu_vision_slot(int layer, int output) {
    return 256 + 2 * layer + output;
}
static inline int npu_mtp_slot(void) {
    return 82;
}
static inline size_t npu_tile_bytes(size_t assignments) {
    return (assignments / 4u + 256u) * sizeof(npu_moe_tile);
}
static inline void npu_count_cpu(prefill_ctx *p, size_t rows) {
    if (p) p->routed_cpu_rows += rows;
}
