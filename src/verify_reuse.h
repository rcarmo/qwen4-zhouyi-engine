/* Private to the separately compiled exact-verifier engine object. */
#pragma once
#include "verify_metrics.h"
#include <fenv.h>
#include <stdatomic.h>

static _Thread_local qwen4_verify_metrics g_verify_metrics;
static _Thread_local qwen4_verify_audit_fn g_verify_audit;
static _Thread_local void *g_verify_audit_user;
void qwen4_verify_observe(qwen4_verify_audit_fn fn, void *user) {
    g_verify_audit = fn; g_verify_audit_user = user;
}
void qwen4_verify_metrics_reset(void) { memset(&g_verify_metrics, 0, sizeof(g_verify_metrics)); }
qwen4_verify_metrics qwen4_verify_metrics_read(void) { return g_verify_metrics; }

/* Scratch exists only for one bounded block call. A hit copies the raw expert
 * output, before route weighting; normal ordered accumulation remains unchanged. */
#define REUSE_Q8_BYTES ((QWEN4_N_EMBD / 256u) * 292u)
/* OpenMP may retire workers between regions. A pthread_t from a retired
 * worker cannot safely be compared, and the runtime can recycle it. */
static uint64_t verify_worker_id(void) {
    static _Atomic uint64_t sequence;
    static _Thread_local uint64_t id;
    if (!id) id = atomic_fetch_add_explicit(&sequence, 1, memory_order_relaxed) + 1;
    return id;
}
typedef struct {
    uint64_t thread;
    fenv_t env;
    int valid;
} verify_reuse_worker;

static int verify_worker_equal(const verify_reuse_worker *a, const verify_reuse_worker *b) {
    return a->valid && b->valid && a->thread && a->thread == b->thread &&
           memcmp(&a->env, &b->env, sizeof(a->env)) == 0;
}
/* Model-free regression of the real worker/FP identity predicate. */
int qwen4_test_verify_fp_mode(void) {
    verify_reuse_worker a = {0}, b = {0};
    a.thread = verify_worker_id();
    if (fegetenv(&a.env)) return -1;
    a.valid = 1; memcpy(&b, &a, sizeof(a));
    b.thread++;
    if (verify_worker_equal(&a, &b)) return -1;
    b.thread = verify_worker_id();
    int other = fegetround() == FE_DOWNWARD ? FE_UPWARD : FE_DOWNWARD;
    if (!verify_worker_equal(&a, &b) || fesetround(other)) return -1;
    memset(&b.env, 0, sizeof(b.env));
    int ok = fegetenv(&b.env) == 0 && !verify_worker_equal(&a, &b);
    if (fesetenv(&a.env)) return -1;
    return ok ? 0 : -1;
}

typedef struct {
    int eid;
    verify_reuse_worker worker;
    const uint8_t *gw, *uw, *dw;
    uint32_t gt, ut, dt;
    uint8_t input[REUSE_Q8_BYTES];
    float output[QWEN4_N_EMBD];
} verify_reuse_entry;

static void verify_run_row(const qwen4_block_ctx *blk, const int *ids, const uint8_t *x_q8k,
                           const uint8_t **gw, const uint8_t **uw, const uint8_t **dw,
                           float exp_out[][QWEN4_N_EMBD], int *expert_fail,
                           verify_reuse_entry *reuse, size_t *reuse_n, int observe) {
    int hit[QWEN4_TOP_K] = {0};
    verify_reuse_worker workers[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < QWEN4_TOP_K; k++) {
        verify_reuse_worker *w = &workers[k];
        /* Check the worker that would execute this expert, not the
         * caller's thread. Unknown or changed FP state fails closed. */
        memset(&w->env, 0, sizeof(w->env));
        if (fegetenv(&w->env) == 0) {
            w->valid = 1;
            w->thread = verify_worker_id();
            int eid = ids[k];
            for (size_t j = 0; j < *reuse_n; j++) {
                const verify_reuse_entry *e = &reuse[j];
                if (e->eid == eid && e->gw == gw[k] && e->uw == uw[k] && e->dw == dw[k] &&
                    e->gt == blk->gate_exp_type && e->ut == blk->up_exp_type && e->dt == blk->down_exp_type &&
                    verify_worker_equal(&e->worker, w) &&
                    memcmp(e->input, x_q8k, sizeof(e->input)) == 0) {
                    memcpy(exp_out[k], e->output, sizeof(e->output));
                    hit[k] = 1;
                    break;
                }
            }
        }
        if (hit[k]) continue;
        expert_fail[k] = run_packed_expert(x_q8k, gw[k], blk->gate_exp_type, uw[k], blk->up_exp_type, dw[k], blk->down_exp_type, exp_out[k]);
        if (w->valid) {
            fenv_t after;
            memset(&after, 0, sizeof(after));
            /* Don't skip a later invocation if this call had observable
             * FP-state effects (including exception flags). */
            w->valid = fegetenv(&after) == 0 && memcmp(&after, &w->env, sizeof(after)) == 0;
        }
    }
    if (observe) for (int k = 0; k < QWEN4_TOP_K; k++) {
        if (hit[k]) g_verify_metrics.skipped++;
        else g_verify_metrics.per_row_executed++;
    }
    for (int k = 0; k < QWEN4_TOP_K; k++) {
        g_moe_prof.reuse_candidates++;
        if (hit[k]) { g_moe_prof.reuse_skipped++; continue; }
        g_moe_prof.reuse_executed++;
        if (expert_fail[k] || !workers[k].valid) continue;
        verify_reuse_entry *e = &reuse[(*reuse_n)++];
        e->eid = ids[k];
        memcpy(&e->worker, &workers[k], sizeof(e->worker));
        e->gw = gw[k]; e->uw = uw[k]; e->dw = dw[k];
        e->gt = blk->gate_exp_type; e->ut = blk->up_exp_type; e->dt = blk->down_exp_type;
        memcpy(e->input, x_q8k, sizeof(e->input));
        memcpy(e->output, exp_out[k], sizeof(e->output));
    }
}
