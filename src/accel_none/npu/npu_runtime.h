#pragma once
#include <errno.h>

typedef struct {
    char unused;
} npu_session;
static inline int npu_default_enabled(void) {
    return 0;
}
static inline prefill_ctx *npu_start(npu_session *s) {
    (void)s;
    errno = ENOSYS;
    return NULL;
}
static inline int npu_stop(npu_session *s) {
    (void)s;
    return 0;
}
static inline npu_stats npu_counters(const prefill_ctx *p) {
    (void)p;
    return (npu_stats){0};
}
static inline int npu_available(const prefill_ctx *p) {
    (void)p;
    return 0;
}
static inline int npu_can_dense(const prefill_ctx *p, size_t rows) {
    (void)p;
    (void)rows;
    return 0;
}
static inline size_t npu_chunk_size(void) {
    return 256u;
}
static inline int npu_vision_slot(int layer, int output) {
    (void)layer;
    (void)output;
    return -1;
}
static inline int npu_mtp_slot(void) {
    return -1;
}
static inline size_t npu_tile_bytes(size_t assignments) {
    (void)assignments;
    return 0;
}
static inline void npu_count_cpu(prefill_ctx *p, size_t rows) {
    (void)p;
    (void)rows;
}
static inline int npu_wait_async(prefill_ctx *p) {
    (void)p;
    return -1;
}
static inline int npu_run_dense_q8_0(prefill_ctx *p, int slot, const float *a, const uint8_t *w, float *y,
                                     size_t m, size_t n, size_t k) {
    (void)p;
    (void)slot;
    (void)a;
    (void)w;
    (void)y;
    (void)m;
    (void)n;
    (void)k;
    return -1;
}
