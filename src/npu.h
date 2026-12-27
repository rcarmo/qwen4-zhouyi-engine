#pragma once
#include <stddef.h>
#include <stdint.h>

/* A session owns the device and any resident weights. Graph contexts only
 * borrow its prefill pointer. A NULL pointer means CPU/GPU fallback. */
typedef struct prefill_ctx prefill_ctx;
typedef struct {
    uint64_t jobs, dense, moe, routed, cpu;
} npu_stats;

#include "npu_runtime.h"
