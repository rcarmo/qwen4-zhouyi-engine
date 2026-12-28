/* Pure, deterministic controller checks: no Vulkan device or model required. */
#include "xe/xe_balance.h"

#include <float.h>
#include <math.h>
#include <stdio.h>

static int failures;
#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; \
} } while (0)

static int close_to(double a, double b) { return fabs(a - b) < 1e-12; }

int main(void) {
    static const struct { size_t rows; unsigned bucket; } buckets[] = {
        {0, 0}, {192, 0}, {193, 1}, {256, 1}, {257, 2},
        {383, 2}, {384, 3}, {768, 3}, {769, 4}, {(size_t)-1, 4}
    };
    for (size_t i = 0; i < sizeof(buckets) / sizeof(buckets[0]); ++i)
        CHECK(xe_balance_bucket(buckets[i].rows) == buckets[i].bucket);

    xe_balance_policy p = {0};
    CHECK(xe_balance_share(&p, 22) == 22);
    p.pct = 31;
    CHECK(xe_balance_share(&p, 22) == 31);

    /* GPU slower reduces its share; CPU slower increases it. */
    p = (xe_balance_policy){0};
    xe_balance_observe(&p, 22, 8, 48, 1, 3);
    CHECK(p.pct == 20 && p.imbalance == 0.0);
    p = (xe_balance_policy){0};
    xe_balance_observe(&p, 22, 8, 48, 3, 1);
    CHECK(p.pct == 24 && p.imbalance == 0.0);

    /* Sub-threshold samples accumulate with EMA weight 0.4, then reset on move. */
    p = (xe_balance_policy){0};
    xe_balance_observe(&p, 22, 8, 48, 9, 11);
    CHECK(p.pct == 0 && close_to(p.imbalance, 0.04));
    xe_balance_observe(&p, 22, 8, 48, 9, 11);
    CHECK(p.pct == 20 && p.imbalance == 0.0);
    p = (xe_balance_policy){0};
    xe_balance_observe(&p, 22, 8, 48, 11, 9);
    CHECK(p.pct == 0 && close_to(p.imbalance, -0.04));
    xe_balance_observe(&p, 22, 8, 48, 11, 9);
    CHECK(p.pct == 0 && close_to(p.imbalance, -0.064));
    xe_balance_observe(&p, 22, 8, 48, 10, 10);
    CHECK(p.pct == 0 && close_to(p.imbalance, -0.0384));

    /* Repeated extreme samples stay bounded, including odd or narrow limits. */
    static const unsigned limits[][2] = {{8, 48}, {9, 48}, {8, 47}, {8, 9}};
    for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); ++i) {
        unsigned lo = limits[i][0], hi = limits[i][1];
        p = (xe_balance_policy){.pct = hi};
        for (int j = 0; j < 32; ++j) {
            xe_balance_observe(&p, hi, lo, hi, 1, 100);
            if (p.pct < lo || p.pct > hi) {
                fprintf(stderr, "FAIL decreasing: bounds %u..%u produced %u\n", lo, hi, p.pct);
                ++failures; break;
            }
        }
        p = (xe_balance_policy){.pct = lo};
        for (int j = 0; j < 32; ++j) {
            xe_balance_observe(&p, lo, lo, hi, 100, 1);
            if (p.pct < lo || p.pct > hi) {
                fprintf(stderr, "FAIL increasing: bounds %u..%u produced %u\n", lo, hi, p.pct);
                ++failures; break;
            }
        }
    }

    /* Invalid elapsed durations must not poison future adaptive samples. */
    const double invalid[] = {0.0, -1.0, NAN, INFINITY, -INFINITY};
    xe_balance_observe(NULL, 22, 8, 48, 1, 1);
    for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        for (int side = 0; side < 2; ++side) {
            p = (xe_balance_policy){.pct = 22, .imbalance = 0.02};
            xe_balance_observe(&p, 22, 8, 48,
                               side ? 1 : invalid[i], side ? invalid[i] : 1);
            CHECK(p.pct == 22 && close_to(p.imbalance, 0.02));
        }
    }
    p = (xe_balance_policy){.pct = 22};
    xe_balance_observe(&p, 22, 8, 48, DBL_MAX, DBL_MAX);
    CHECK(p.pct == 22 && isfinite(p.imbalance) && close_to(p.imbalance, 0.0));

    if (failures) {
        fprintf(stderr, "xe balance: %d failures\n", failures);
        return 1;
    }
    puts("PASS xe balance controller (offline)");
    return 0;
}
