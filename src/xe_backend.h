#ifndef QWEN4_XE_BACKEND_H
#define QWEN4_XE_BACKEND_H
#include <stddef.h>
#include <stdint.h>

#if defined(QWEN4_HAVE_XE)
/* Call once, before opening models or starting inference threads. */
int qwen4_xe_enable(void);
/* Explicit reflink opt-in, independent of dispatch so CPU controls can use the same mappings. */
const char *qwen4_xe_shared_gguf_dir(void);
void qwen4_xe_track_mapping(const void *base, size_t size, size_t shared_bytes);
/* Returns nonzero if GPU ownership is uncertain and munmap must be skipped. */
int qwen4_xe_untrack_mapping(const void *base);
/* Returns zero only after a successful device completion. */
int qwen4_xe_global_q8_0_prequant(const uint8_t *a, const uint8_t *b,
                                 float *c, size_t m, size_t n, size_t k);
/* Experimental CIX grouped prefill; no automatic production dispatch. */
#define QWEN4_XE_MOE_MAX_EXPERTS 128u
typedef struct { uint32_t token, expert; } qwen4_xe_route;
typedef struct { double import_ms, submit_ms, device_ms; } qwen4_xe_moe_timing;
int qwen4_xe_moe_group(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                       size_t experts, const qwen4_xe_route *route, size_t count,
                       float *out, qwen4_xe_moe_timing *timing);
#else
static inline int qwen4_xe_enable(void) { return -1; }
#endif
#endif
