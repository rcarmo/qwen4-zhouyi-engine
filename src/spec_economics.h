#pragma once
/* Per-request, opt-in policy only. It never samples tokens or touches model
 * state. Durations include draft, verify, rollback and MTP catchup. */
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { SPEC_ECON_PLAIN = 0, SPEC_ECON_NGRAM = 1, SPEC_ECON_MTP = 2 };
typedef struct {
    double cost;
    int parked, remaining, interval, losses;
} spec_econ_arm;
typedef struct {
    double plain;
    int plain_samples, steps, depth, max_depth, depth_wins, depth_losses;
    spec_econ_arm arm[3];
} spec_economics;
typedef struct { int force_plain, ngram, mtp; } spec_econ_choice;

static inline void spec_econ_init(spec_economics *s, int max_depth) {
    memset(s, 0, sizeof(*s));
    s->max_depth = max_depth > 0 ? max_depth : 1;
    s->depth = 1;
    s->arm[SPEC_ECON_NGRAM].interval = s->arm[SPEC_ECON_MTP].interval = 12;
}
static inline double spec_econ_update(double old, double elapsed_us, int tokens) {
    if (!(elapsed_us > 0.0) || !isfinite(elapsed_us) || tokens <= 0) return old;
    const double v = elapsed_us / (double)tokens;
    double w = 1.0 - pow(0.9, (double)tokens);
    return old > 0.0 ? old + w * (v - old) : v;
}
/* Tick once per target pass. Baseline samples are forced initially and
 * periodically; a due MTP probe has priority over n-gram proposals. */
static inline spec_econ_choice spec_econ_begin(spec_economics *s) {
    spec_econ_choice c = {0, 0, 0};
    s->steps++;
    for (int i = 1; i <= 2; ++i)
        if (s->arm[i].parked && s->arm[i].remaining > 0) s->arm[i].remaining--;
    if (s->plain_samples < 4 || (s->steps % 32) == 0) { c.force_plain = 1; return c; }
    c.ngram = !s->arm[1].parked || s->arm[1].remaining == 0;
    c.mtp = !s->arm[2].parked || s->arm[2].remaining == 0;
    if (s->arm[2].parked && s->arm[2].remaining == 0) c.ngram = 0;
    return c;
}
/* A due probe that cannot produce a draft must not monopolize scheduling. */
static inline void spec_econ_miss(spec_economics *s, int kind) {
    if (kind != SPEC_ECON_NGRAM && kind != SPEC_ECON_MTP) return;
    spec_econ_arm *a = &s->arm[kind];
    if (!a->parked || a->remaining != 0) return;
    if (a->interval < 256) { a->interval *= 2; if (a->interval > 256) a->interval = 256; }
    a->remaining = a->interval;
}
static inline void spec_econ_observe(spec_economics *s, int kind, int baseline,
                                     double elapsed_us, int committed, int offered, int accepted) {
    if (!(elapsed_us > 0.0) || !isfinite(elapsed_us) || committed <= 0) return;
    if (kind == SPEC_ECON_PLAIN) {
        if (baseline) { s->plain = spec_econ_update(s->plain, elapsed_us, committed); s->plain_samples++; }
        return;
    }
    if (kind != SPEC_ECON_NGRAM && kind != SPEC_ECON_MTP) return;
    spec_econ_arm *a = &s->arm[kind];
    const double sample = elapsed_us / (double)committed;
    a->cost = spec_econ_update(a->cost, elapsed_us, committed);
    if (a->parked) {
        if (s->plain > 0.0 && sample < s->plain * 0.95) {
            a->parked = a->losses = a->remaining = 0; a->interval = 12; a->cost = sample;
        } else {
            if (a->interval < 256) { a->interval *= 2; if (a->interval > 256) a->interval = 256; }
            a->remaining = a->interval;
        }
    } else if (s->plain > 0.0 && a->cost > s->plain * 1.10) {
        if (++a->losses >= 3) { a->parked = 1; a->remaining = a->interval; a->losses = 0; }
    } else a->losses = 0;
    if (kind == SPEC_ECON_MTP && offered > 0) {
        if (accepted >= offered && s->plain > 0.0 && sample < s->plain * 0.95) {
            s->depth_losses = 0;
            if (++s->depth_wins >= 3) { if (s->depth < s->max_depth) s->depth++; s->depth_wins = 0; }
        } else if (accepted < offered || (s->plain > 0.0 && sample > s->plain * 1.10)) {
            s->depth_wins = 0;
            if (++s->depth_losses >= 3) { if (s->depth > 1) s->depth--; s->depth_losses = 0; }
        } else s->depth_wins = s->depth_losses = 0;
    }
}
