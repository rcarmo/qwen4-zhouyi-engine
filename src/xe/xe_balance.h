#pragma once

#include <float.h>
#include <math.h>
#include <stddef.h>

/* Per-shape CPU/Iris Xe split heuristic. Device execution duration and CPU
 * callback duration have different start points; neither tells us when the
 * other side finished. Missing timestamps must not train the policy. */
enum { XE_BALANCE_BUCKETS = 5 };
typedef struct {
    unsigned pct;
    double imbalance;
} xe_balance_policy;

static inline unsigned xe_balance_bucket(size_t rows) {
    /* The split axis changes at 257 rows and the fixed defaults at 384. */
    return rows <= 192u ? 0u : rows <= 256u ? 1u : rows < 384u ? 2u : rows <= 768u ? 3u : 4u;
}

static inline unsigned xe_balance_share(const xe_balance_policy *p, unsigned def_pct) {
    return p->pct ? p->pct : def_pct;
}

static inline void xe_balance_observe(xe_balance_policy *p, unsigned def_pct, unsigned lo, unsigned hi,
                                      double cpu_ms, double gpu_ms) {
    if (!p || !lo || lo > hi || hi > 100u || !isfinite(cpu_ms) || !isfinite(gpu_ms) ||
        cpu_ms <= 0.0 || gpu_ms <= 0.0) return;
    unsigned pct = xe_balance_share(p, def_pct);
    if (pct < lo) p->pct = pct = lo;
    if (pct > hi) p->pct = pct = hi;
    if (cpu_ms > DBL_MAX / 2 || gpu_ms > DBL_MAX / 2) {
        cpu_ms *= 0.5;
        gpu_ms *= 0.5;
    }
    const double delta = (gpu_ms - cpu_ms) / (gpu_ms + cpu_ms);
    p->imbalance = 0.6 * p->imbalance + 0.4 * delta;
    if (p->imbalance > 0.05) {
        pct = pct - lo < 2u ? lo : pct - 2u;
    } else if (p->imbalance < -0.10) {
        pct = hi - pct < 2u ? hi : pct + 2u;
    } else {
        return;
    }
    p->pct = pct;
    p->imbalance = 0.0;
}
