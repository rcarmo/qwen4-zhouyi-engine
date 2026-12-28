#ifndef QWEN4_XE_BACKEND_H
#define QWEN4_XE_BACKEND_H
#include <stddef.h>
#include <stdint.h>

#if defined(QWEN4_HAVE_XE)
/* Call once, before opening models or starting inference threads. */
int qwen4_xe_enable(void);
int qwen4_xe_is_enabled(void);
/* Opt-in QWEN4_XE_BALANCE=1 adaptive CPU/Xe prefill split feedback. */
int qwen4_xe_balance_enabled(void);
typedef struct {
    double cpu_ms, wait_ms, device_ms, total_ms;
    int rc;
} qwen4_xe_coop_timing;
/* Timing from the calling thread's most recent cooperative Xe operation.
 * device_ms measures only the interval between on-device timestamps (-1 if
 * unavailable), not time from host submit to completion. wait_ms measures the
 * host fence call after cpu_ms and includes synchronization overhead. */
int qwen4_xe_last_coop_timing(qwen4_xe_coop_timing *out);
/* Explicit reflink opt-in, independent of dispatch so CPU controls can use the same mappings. */
const char *qwen4_xe_shared_gguf_dir(void);
void qwen4_xe_track_mapping(const void *base, size_t size, size_t shared_bytes);
/* Returns nonzero if GPU ownership is uncertain and munmap must be skipped. */
int qwen4_xe_untrack_mapping(const void *base);
/* Returns zero only after a successful device completion. */
int qwen4_xe_global_q8_0_prequant(const uint8_t *a, const uint8_t *b,
                                 float *c, size_t m, size_t n, size_t k);

/* Persistent unified-RAM MoE weight arena (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED):
 * populated once at model init; zero userptr pins or dirty-page marks during inference. */
int qwen4_xe_setup_moe_arena(const uint8_t *src_gate, size_t gate_bytes,
                             const uint8_t *src_up,   size_t up_bytes,
                             const uint8_t *src_down, size_t down_bytes,
                             const uint8_t **out_gate, const uint8_t **out_up, const uint8_t **out_down);
int qwen4_xe_setup_dense_spans(size_t count, const uint8_t *const *srcs,
                               const size_t *span_bytes, const uint8_t **outs);
void qwen4_xe_release_arena_containing(const void *ptr);
void qwen4_xe_release_moe_arenas(void);

/* Batched Q8_0 GEMM [m, n, k] on Iris Xe with optional overlapped CPU callback. */
int qwen4_xe_dense_q8_0_coop(const uint8_t *a_q8, const uint8_t *b_q8, float *c,
                             size_t m, size_t n, size_t k,
                             int (*work)(void *), void *arg);
int qwen4_xe_dense_q8_0_f32_coop(const float *a_f32, const uint8_t *b_q8, float *c,
                                 size_t m, size_t n, size_t k,
                                 int (*work)(void *), void *arg);
/* N-column split cooperative Q8_0 GEMM: Xe computes cols [0..xe_n) into c[r * ldc + 0..xe_n)
 * while CPU callback computes cols [xe_n..ldc) — reads each weight byte ONCE across LPDDR5! */
int qwen4_xe_dense_q8_0_ncol_coop(const uint8_t *a_q8, const uint8_t *b_q8, float *c,
                                  size_t m, size_t xe_n, size_t ldc, size_t k,
                                  int (*work)(void *), void *arg);
int qwen4_xe_dense_q8_0_f32_ncol_coop(const float *a_f32, const uint8_t *b_q8, float *c,
                                      size_t m, size_t xe_n, size_t ldc, size_t k,
                                      int (*work)(void *), void *arg);
/* N-column split cooperative Q8_0 argmax: Xe computes cols [0..xe_n) into scratch and reduces
 * (best_val, best_id) per row while CPU callback scores [xe_n..N) in parallel. */
int qwen4_xe_argmax_q8_0_f32_coop(const float *a_f32, const uint8_t *b_q8,
                                  size_t m, size_t xe_n, size_t k,
                                  float *out_vals, int *out_ids,
                                  int (*work)(void *), void *arg);

/* Grouped CIX MoE prefill with overlapped CPU shared-expert callback. */
#define QWEN4_XE_MOE_MAX_EXPERTS 256u
#define QWEN4_XE_MOE_MAX_ROWS    1024u
typedef struct { uint32_t token, expert; } qwen4_xe_route;
typedef struct { double import_ms, submit_ms, device_ms; } qwen4_xe_moe_timing;
int qwen4_xe_moe_group(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                       size_t experts, const qwen4_xe_route *route, size_t count,
                       float *out, qwen4_xe_moe_timing *timing);
int qwen4_xe_moe_group_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                          size_t experts, const qwen4_xe_route *route, size_t count,
                          int q4k_gu, float *out, qwen4_xe_moe_timing *timing);
int qwen4_xe_moe_group_coop_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                               size_t experts, const qwen4_xe_route *route, size_t count,
                               int q4k_gu, float *out, qwen4_xe_moe_timing *timing,
                               int (*work)(void *), void *arg);
int qwen4_xe_moe_coop_reduce_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                                size_t experts, const qwen4_xe_route *route, size_t gpu_count,
                                int q4k_gu, const float *cpu_parts, const size_t *slot_to_p,
                                const float *mix, float *out, int (*work)(void *), void *arg);
int qwen4_xe_moe_block(const uint8_t *input, size_t rows, const uint8_t *const *weights,
                       size_t experts, const qwen4_xe_route *route, size_t count,
                       const size_t *slots, const float *mix, float *out, float *parts,
                       qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg);
int qwen4_xe_moe_block_ex(const uint8_t *input, size_t rows, const uint8_t *const *weights,
                          size_t experts, const qwen4_xe_route *route, size_t count,
                          int q4k_gu, const size_t *slots, const float *mix, float *out, float *parts,
                          qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg);
#else
static inline int qwen4_xe_enable(void) { return -1; }
static inline int qwen4_xe_is_enabled(void) { return 0; }
#endif
#endif
