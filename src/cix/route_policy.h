#pragma once
#include <stddef.h>

/* One controller per device, isolated by prefill size. Do not learn from
 * failed jobs, decode, or a batch where residency limited the assignment. */
typedef struct { unsigned pct; double imbalance; } cix_route_policy;
static inline unsigned cix_route_share(const cix_route_policy *p) { return p->pct ? p->pct : 24; }
static inline unsigned cix_route_bucket(size_t rows) { return rows < 512 ? 0 : rows < 1024 ? 1 : 2; }
static inline void cix_route_observe(cix_route_policy *p, size_t assignments, size_t sent,
                                     double host_ms, double device_ms) {
    unsigned pct = cix_route_share(p);
    if (!sent || !assignments || host_ms <= 0 || device_ms <= 0) return;
    double delta = (device_ms - host_ms) / (device_ms + host_ms);
    p->imbalance = 0.6 * p->imbalance + 0.4 * delta;
    if (p->imbalance > 0.05) {
        if (pct > 16) pct -= 2;
    } else if (p->imbalance < -0.10 && pct < 40 && sent * 125 >= assignments * pct) {
        pct += 2;
    } else return;
    p->pct = pct;
    p->imbalance = 0;
}
