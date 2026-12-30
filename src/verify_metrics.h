#pragma once
#include <stddef.h>

/* Opt-in offline verifier observation; caller resets between passes. Counts
 * apply only to checkpoint/tree verify calls, not ordinary decode/prefill. */
typedef struct {
    size_t blocks, assignments, unique_sum, small_group_blocks, other_group_blocks, group_assignments;
    size_t per_row_blocks, eligible_blocks, per_row_assignments, per_row_executed, skipped, scratch_failures;
} qwen4_verify_metrics;
typedef int (*qwen4_verify_audit_fn)(int, size_t, const float *, const int *, const float *, void *);
void qwen4_verify_observe(qwen4_verify_audit_fn fn, void *user);
void qwen4_verify_metrics_reset(void);
qwen4_verify_metrics qwen4_verify_metrics_read(void);
