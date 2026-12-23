#ifndef QWEN4_XE_BACKEND_H
#define QWEN4_XE_BACKEND_H
#include <stddef.h>
#include <stdint.h>

#if defined(QWEN4_HAVE_XE)
/* Call once, before opening models or starting inference threads. */
int qwen4_xe_enable(void);
/* Explicit reflink opt-in, independent of dispatch so CPU controls can use the same mappings. */
const char *qwen4_xe_shared_gguf_dir(void);
void qwen4_xe_track_mapping(const void *base, size_t size, int shared_reflink);
/* Returns nonzero if GPU ownership is uncertain and munmap must be skipped. */
int qwen4_xe_untrack_mapping(const void *base);
/* Returns zero only after a successful device completion. */
int qwen4_xe_global_q8_0_prequant(const uint8_t *a, const uint8_t *b,
                                 float *c, size_t m, size_t n, size_t k);
#else
static inline int qwen4_xe_enable(void) { return -1; }
#endif
#endif
