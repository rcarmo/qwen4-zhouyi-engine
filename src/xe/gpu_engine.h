#pragma once

#include "xe_backend.h"
#include "xe_balance.h"
#include "trace.h"

static _Thread_local xe_balance_policy g_xe_moe_balance[XE_BALANCE_BUCKETS];

typedef struct {
    const qwen4_block_ctx *blk;
    const float *in;
    size_t rows;
    float *out;
    const uint8_t *c_q8k;
    const qwen4_xe_route *cpu_route;
    size_t cpu_count;
    float *cpu_parts;
#if QWEN4_TRACE_MOE_WORKERS
    qwen4_moe_trace *trace;
#endif
} xe_shared_job;

static int xe_shared_cb(void *opaque) {
    xe_shared_job *s = (xe_shared_job *)opaque;
#if QWEN4_TRACE_MOE_WORKERS
    qwen4_moe_trace *t = s->trace;
    if (t) {
        t->called = 1;
        t->start = qwen4_trace_now_ms();
    }
#endif
    if (shared_expert_run_rows(&s->blk->shared_expert, s->in, s->rows, s->out) != 0) return -1;
#if QWEN4_TRACE_MOE_WORKERS
    if (t) {
        t->shared_end = t->routed_start = t->end = qwen4_trace_now_ms();
        t->success = s->cpu_count == 0;
    }
#endif
    if (s->cpu_count == 0 || !s->cpu_route || !s->cpu_parts) return 0;

    /* Run sparse tail experts across all 12 CPU cores concurrently while Iris Xe
     * executes the dense multi-token experts on the GPU! */
    const size_t q8k_in_row = (QWEN4_N_EMBD / 256u) * 292u;
    size_t span_off[QWEN4_N_EXPERTS + 1];
    size_t n_spans = 0;
    span_off[0] = 0;
    for (size_t i = 0; i < s->cpu_count;) {
        size_t j = i + 1;
        while (j < s->cpu_count && s->cpu_route[j].expert == s->cpu_route[i].expert) j++;
        span_off[++n_spans] = j;
#if QWEN4_TRACE_MOE_WORKERS
        if (t) {
            size_t n = j - i;
            t->hist[n == 1 ? 0 : n <= 4 ? 1 : n <= 8 ? 2 : n <= 16 ? 3 : n <= 24 ? 4 : n <= 32 ? 5 : 6]++;
        }
#endif
        i = j;
    }
#if QWEN4_TRACE_MOE_WORKERS
    if (t) {
        t->spans = n_spans;
        t->routed_start = qwen4_trace_now_ms();
    }
#endif

    int fail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(| : fail)
#endif
    for (size_t sp = 0; sp < n_spans; sp++) {
        const size_t b0 = span_off[sp];
        const size_t cnt = span_off[sp + 1] - b0;
        const unsigned eid = s->cpu_route[b0].expert;
#if QWEN4_TRACE_MOE_WORKERS
        qwen4_moe_worker *worker = NULL;
        double begin = 0;
        if (t) {
            int tid = 0, nth = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num();
            nth = omp_get_num_threads();
#endif
            if (sp == 0) t->nth = nth; /* single writer; read after join */
            if (nth <= QWEN4_MOE_TRACE_CAP) {
                worker = &t->workers[tid];
                begin = qwen4_trace_now_ms();
                if (!worker->spans) {
                    worker->first = begin;
                    worker->cpu_first = qwen4_trace_cpu_id();
                }
                worker->spans++;
                worker->rows += cnt;
                /* Route geometry only, not a count of executed VNNI instructions. */
                if (cnt == 1) worker->singles++;
                else worker->multi_groups8 += (cnt + 7) / 8;
            }
        }
#endif
        uint8_t q8k_stk[32u * (QWEN4_N_EMBD / 256u) * 292u];
        uint8_t *gq = cnt <= 32u ? q8k_stk : malloc(cnt * q8k_in_row);
        if (!gq) {
            fail = 1;
            continue;
        }
#if QWEN4_TRACE_MOE_WORKERS
        double gather = worker ? qwen4_trace_now_ms() : 0;
#endif
        for (size_t r = 0; r < cnt; r++) {
            memcpy(gq + r * q8k_in_row, s->c_q8k + (size_t)s->cpu_route[b0 + r].token * q8k_in_row, q8k_in_row);
        }
#if QWEN4_TRACE_MOE_WORKERS
        if (worker) qwen4_moe_elapsed(&worker->gather_ms, &gather);
#endif
        const uint8_t *gw = s->blk->gate_exps + (size_t)eid * s->blk->gate_exp_stride;
        const uint8_t *uw = s->blk->up_exps + (size_t)eid * s->blk->up_exp_stride;
        const uint8_t *dw = s->blk->down_exps + (size_t)eid * s->blk->down_exp_stride;
        if (run_packed_expert_rows(gq, cnt, gw, s->blk->gate_exp_type, uw, s->blk->up_exp_type, dw,
                                   s->blk->down_exp_type, s->cpu_parts + b0 * QWEN4_N_EMBD MOE_TRACE_ARG(worker)) != 0) {
            fail = 1;
        }
        if (gq != q8k_stk) free(gq);
#if QWEN4_TRACE_MOE_WORKERS
        if (worker) {
            /* Dynamic scheduling: sample each span end, retain the last only.
             * Matching endpoints do not rule out intermediate migration. */
            worker->cpu_last = qwen4_trace_cpu_id();
            worker->last = qwen4_trace_now_ms();
            worker->span_ms += worker->last - begin;
        }
#endif
    }
#if QWEN4_TRACE_MOE_WORKERS
    if (t) {
        t->end = qwen4_trace_now_ms();
        t->success = !fail;
    }
#endif
    return fail ? -1 : 0;
}

static int xe_run_moe_chunks(forward_pass_ctx *ctx, const qwen4_block_ctx *blk, const float *ffn_in, size_t n_rows,
                             const int *sel_ids, const float *sel_w, float *ffn_out) {
    size_t max_r = QWEN4_XE_MOE_MAX_ROWS;
    const char *emxr = getenv("QWEN4_XE_MOE_MAX_CHUNK");
    if (emxr && *emxr) {
        long v = strtol(emxr, NULL, 10);
        if (v >= 16 && (size_t)v <= QWEN4_XE_MOE_MAX_ROWS) max_r = (size_t)v;
    }
    size_t gpu_pct = 46u;
    const char *egp = getenv("QWEN4_XE_MOE_GPU_PCT");
    const int explicit_pct = egp && *egp;
    if (explicit_pct) {
        long v = strtol(egp, NULL, 10);
        if (v >= 10 && v <= 100) gpu_pct = (size_t)v;
    }

    const size_t n_chunks = (n_rows + max_r - 1u) / max_r;
    const size_t q8k_in_row = (QWEN4_N_EMBD / 256u) * 292u;
    const uint8_t *weights[3] = {blk->gate_exps, blk->up_exps, blk->down_exps};
    qwen4_xe_route route_stk[1024u * QWEN4_TOP_K];
    size_t slots_stk[1024u * QWEN4_TOP_K];
    size_t slot_to_p_stk[1024u * QWEN4_TOP_K];
    qwen4_xe_route *route = max_r <= 1024u ? route_stk : malloc(max_r * QWEN4_TOP_K * sizeof(*route));
    size_t *slots = max_r <= 1024u ? slots_stk : malloc(max_r * QWEN4_TOP_K * sizeof(*slots));
    size_t *slot_to_p = max_r <= 1024u ? slot_to_p_stk : malloc(max_r * QWEN4_TOP_K * sizeof(*slot_to_p));
    if (!route || !slots || !slot_to_p) {
        if (route != route_stk) free(route);
        if (slots != slots_stk) free(slots);
        if (slot_to_p != slot_to_p_stk) free(slot_to_p);
        return 1;
    }
    int rc = 0;
    size_t r0 = 0;
    for (size_t ci = 0; ci < n_chunks; ci++) {
        const size_t rem_rows = n_rows - r0;
        const size_t rem_chunks = n_chunks - ci;
        const size_t chunk = (rem_rows + rem_chunks - 1u) / rem_chunks;
        if (chunk < 2u || chunk > max_r) {
            rc = 1;
            break;
        }

        const float *c_in = ffn_in + r0 * QWEN4_N_EMBD;
        float *c_out = ffn_out + r0 * QWEN4_N_EMBD;
        const int *c_ids = sel_ids + r0 * QWEN4_TOP_K;
        const float *c_w = sel_w + r0 * QWEN4_TOP_K;
        uint8_t *c_q8k = ctx->moe_all_q8k + r0 * q8k_in_row;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && chunk >= 8u)
#endif
        for (size_t t = 0; t < chunk; t++) {
            q8k_quant_row(c_in + t * QWEN4_N_EMBD, c_q8k + t * q8k_in_row, QWEN4_N_EMBD);
        }

        size_t cnt_e[QWEN4_N_EXPERTS];
        memset(cnt_e, 0, sizeof(cnt_e));
        const size_t tot = chunk * QWEN4_TOP_K;
        unsigned max_e = 0;
        int bad_id = 0;
        for (size_t i = 0; i < tot; i++) {
            unsigned e = (unsigned)c_ids[i];
            if (e >= QWEN4_N_EXPERTS) {
                bad_id = 1;
                break;
            }
            cnt_e[e]++;
            if (e > max_e) max_e = e;
        }
        if (bad_id) {
            rc = -1;
            break;
        }

        const int q4k_gu = (blk->gate_exp_type == GGML_T_Q4_K) ? 1 : 0;
        int chunk_adaptive = 0;
        size_t chunk_gpu_pct = gpu_pct;
        if (!explicit_pct && qwen4_xe_balance_enabled()) {
            chunk_adaptive = 1;
            chunk_gpu_pct = xe_balance_share(&g_xe_moe_balance[xe_balance_bucket(chunk)], 46u);
        }
        const int use_coop_split = (chunk >= 96u && chunk_gpu_pct < 100u && ctx->moe_all_exp_out != NULL);

#if QWEN4_TRACE_MOE_WORKERS
        qwen4_moe_trace sample;
        qwen4_moe_trace *trace = qwen4_trace_moe_workers_enabled() ? &sample : NULL;
        if (trace) *trace = (qwen4_moe_trace){0};
#endif
        if (!use_coop_split) {
            size_t off_e[QWEN4_N_EXPERTS];
            size_t acc = 0;
            for (unsigned e = 0; e <= max_e; e++) {
                off_e[e] = acc;
                acc += cnt_e[e];
            }
            for (size_t i = 0; i < tot; i++) {
                unsigned e = (unsigned)c_ids[i];
                size_t p = off_e[e]++;
                route[p] = (qwen4_xe_route){(uint32_t)(i / QWEN4_TOP_K), e};
                slots[p] = i;
            }
#if QWEN4_TRACE_MOE_WORKERS
            xe_shared_job job = {.blk = blk, .in = c_in, .rows = chunk, .out = c_out, .trace = trace};
            if (trace) trace->dispatch = qwen4_trace_now_ms();
            int result = qwen4_xe_moe_block_ex(c_q8k, chunk, weights, max_e + 1u, route, tot, q4k_gu, slots, c_w,
                                               c_out, NULL, NULL, xe_shared_cb, &job);
            if (trace) qwen4_trace_moe_emit(trace, r0, chunk, 0, result);
            if (result != 0) {
#else
            xe_shared_job job = {blk, c_in, chunk, c_out, NULL, NULL, 0, NULL};
            if (qwen4_xe_moe_block_ex(c_q8k, chunk, weights, max_e + 1u, route, tot, q4k_gu, slots, c_w, c_out,
                                      NULL, NULL, xe_shared_cb, &job) != 0) {
#endif
                rc = 1;
                break;
            }
            r0 += chunk;
            continue;
        }

        /* Sort active experts by DESCENDING token count so Iris Xe (`TILE_M = 4`) executes
         * the densest multi-token experts while 12 AVX-VNNI CPU cores handle `shared_expert`
         * plus the sparse 1..3-row tail concurrently during `vkWaitForFences`! */
        unsigned order[QWEN4_N_EXPERTS];
        size_t n_act = 0;
        for (unsigned e = 0; e <= max_e; e++) {
            if (cnt_e[e] > 0) order[n_act++] = e;
        }
        for (size_t i = 1; i < n_act; i++) {
            unsigned ke = order[i];
            size_t kc = cnt_e[ke];
            size_t j = i;
            while (j > 0 && cnt_e[order[j - 1]] < kc) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = ke;
        }

        size_t off_e[QWEN4_N_EXPERTS];
        size_t acc = 0;
        size_t target_gpu = (tot * chunk_gpu_pct) / 100u;
        size_t gpu_count = 0;
        for (size_t u = 0; u < n_act; u++) {
            unsigned e = order[u];
            off_e[e] = acc;
            acc += cnt_e[e];
            if (gpu_count == 0 || (acc <= target_gpu && cnt_e[e] >= 3u)) {
                gpu_count = acc;
            }
        }
        if (gpu_count == 0 || gpu_count > tot) gpu_count = tot;
        unsigned max_gpu_e = 0;
        {
            size_t seen = 0;
            for (size_t u = 0; u < n_act && seen < gpu_count; u++) {
                if (order[u] > max_gpu_e) max_gpu_e = order[u];
                seen += cnt_e[order[u]];
            }
        }

        for (size_t i = 0; i < tot; i++) {
            unsigned e = (unsigned)c_ids[i];
            size_t p = off_e[e]++;
            route[p] = (qwen4_xe_route){(uint32_t)(i / QWEN4_TOP_K), e};
            slot_to_p[i] = p;
        }

        float *cpu_parts_buf = ctx->moe_all_exp_out;
        xe_shared_job job = {
            .blk = blk,
            .in = c_in,
            .rows = chunk,
            .out = c_out,
            .c_q8k = c_q8k,
            .cpu_route = route + gpu_count,
            .cpu_count = tot - gpu_count,
            .cpu_parts = cpu_parts_buf,
        };
#if QWEN4_TRACE_MOE_WORKERS
        job.trace = trace;
        if (trace) trace->dispatch = qwen4_trace_now_ms();
        int result = qwen4_xe_moe_coop_reduce_ex(c_q8k, chunk, weights, max_gpu_e + 1u, route, gpu_count, q4k_gu,
                                                cpu_parts_buf, slot_to_p, c_w, c_out, xe_shared_cb, &job);
        if (trace) qwen4_trace_moe_emit(trace, r0, chunk, job.cpu_count, result);
        if (result != 0) {
#else
        if (qwen4_xe_moe_coop_reduce_ex(c_q8k, chunk, weights, max_gpu_e + 1u, route, gpu_count, q4k_gu,
                                        cpu_parts_buf, slot_to_p, c_w, c_out, xe_shared_cb, &job) != 0) {
#endif
            rc = 1;
            break;
        }
        if (chunk_adaptive) {
            qwen4_xe_coop_timing t;
            if (qwen4_xe_last_coop_timing(&t) == 0) {
                xe_balance_observe(&g_xe_moe_balance[xe_balance_bucket(chunk)], 46u, 24u, 64u,
                                   t.cpu_ms, t.device_ms);
            }
        }
        r0 += chunk;
    }
    if (route != route_stk) free(route);
    if (slots != slots_stk) free(slots);
    if (slot_to_p != slot_to_p_stk) free(slot_to_p);
    return rc;
}
typedef struct {
    const float *a_f32;
    const uint8_t *b_q8;
    float *c;
    float *cpu_vals;
    int *cpu_ids;
    size_t m, n, k, col_beg;
} xe_head_cpu_job;

static int xe_head_argmax_cb(void *opaque) {
    xe_head_cpu_job *j = (xe_head_cpu_job *)opaque;
    return matmul_q8_0_argmax_cols_cpu(j->a_f32, j->b_q8, j->m, j->k, j->col_beg, j->n, j->cpu_vals, j->cpu_ids);
}

static int xe_head_logits_cb(void *opaque) {
    xe_head_cpu_job *j = (xe_head_cpu_job *)opaque;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->b_q8, j->c, j->m, j->n, j->k, j->col_beg, j->n);
}
static inline int gpu_try_moe(forward_pass_ctx *ctx, const qwen4_block_ctx *blk, const float *ffn_in,
                              size_t n_rows, const int *sel_ids, const float *sel_w, float *ffn_out) {
    if (n_rows >= 5u && qwen4_xe_is_enabled() && !ctx->npu_prefill &&
        ((blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) ||
         (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K)) &&
        blk->down_exp_type == GGML_T_Q4_K) {
        size_t xe_min_rows = 128u;
        const char *emr = getenv("QWEN4_XE_MOE_MIN_ROWS");
        if (emr && *emr) {
            long v = strtol(emr, NULL, 10);
            if (v <= 0)
                xe_min_rows = SIZE_MAX;
            else if (v >= 2)
                xe_min_rows = (size_t)v;
        }
        if (n_rows >= xe_min_rows && xe_run_moe_chunks(ctx, blk, ffn_in, n_rows, sel_ids, sel_w, ffn_out) == 0) {
            return 0;
        }
    }
    return 1;
}

static inline long xe_head_min_rows(void) {
    const char *value = getenv("QWEN4_XE_HEAD_MIN_ROWS");
    return value && *value ? strtol(value, NULL, 10) : 32;
}

static inline int gpu_allows_stable_verify(void) {
    if (!qwen4_xe_is_enabled()) return 1;
    /* Stable verification mirrors CPU width-one decode. Keep the existing
     * path if the operator explicitly enables either Xe decode dispatch. */
    const char *decode = getenv("QWEN4_XE_Q8_DECODE");
    return !(decode && !strcmp(decode, "1")) && xe_head_min_rows() != 1;
}

static inline int gpu_head(forward_pass_ctx *ctx, const float *last_norm, size_t logit_rows, float *output_logits,
                           int *out_argmax_ids) {
    int head_done = 0;
    if (qwen4_xe_is_enabled() && !ctx->npu_prefill && ctx->output_type == GGML_T_Q8_0 && ctx->vocab_size > 62080) {
        long h_min = xe_head_min_rows();
        const size_t xe_n = 62080u; /* 25% of 248,320 (<= 65,535 uint16 shader limit, 64-aligned) */
        if (h_min > 0 && logit_rows >= (size_t)h_min) {
            if (!output_logits && out_argmax_ids) {
                float gpu_v_stk[32], cpu_v_stk[32];
                int gpu_i_stk[32], cpu_i_stk[32];
                float *gpu_v = logit_rows <= 32u ? gpu_v_stk : malloc(logit_rows * sizeof(float));
                float *cpu_v = logit_rows <= 32u ? cpu_v_stk : malloc(logit_rows * sizeof(float));
                int *gpu_i = logit_rows <= 32u ? gpu_i_stk : malloc(logit_rows * sizeof(int));
                int *cpu_i = logit_rows <= 32u ? cpu_i_stk : malloc(logit_rows * sizeof(int));
                if (gpu_v && cpu_v && gpu_i && cpu_i) {
                    xe_head_cpu_job hj = {
                        .a_f32 = last_norm,
                        .b_q8 = ctx->output_weight,
                        .c = NULL,
                        .cpu_vals = cpu_v,
                        .cpu_ids = cpu_i,
                        .m = logit_rows,
                        .n = (size_t)ctx->vocab_size,
                        .k = QWEN4_N_EMBD,
                        .col_beg = xe_n,
                    };
                    qwen4_trace_shape(logit_rows, (size_t)ctx->vocab_size);
                    if (qwen4_xe_argmax_q8_0_f32_coop(last_norm, ctx->output_weight, logit_rows, xe_n,
                                                      QWEN4_N_EMBD, gpu_v, gpu_i, xe_head_argmax_cb, &hj) == 0) {
                        for (size_t r = 0; r < logit_rows; r++) {
                            /* gpu_i[r] < xe_n <= cpu_i[r]: strict '>' preserves lowest-ID tie rule! */
                            out_argmax_ids[r] = (cpu_v[r] > gpu_v[r]) ? cpu_i[r] : gpu_i[r];
                        }
                        head_done = 1;
                    }
                }
                if (gpu_v != gpu_v_stk) free(gpu_v);
                if (cpu_v != cpu_v_stk) free(cpu_v);
                if (gpu_i != gpu_i_stk) free(gpu_i);
                if (cpu_i != cpu_i_stk) free(cpu_i);
            } else if (output_logits) {
                xe_head_cpu_job hj = {
                    .a_f32 = last_norm,
                    .b_q8 = ctx->output_weight,
                    .c = output_logits,
                    .cpu_vals = NULL,
                    .cpu_ids = NULL,
                    .m = logit_rows,
                    .n = (size_t)ctx->vocab_size,
                    .k = QWEN4_N_EMBD,
                    .col_beg = xe_n,
                };
                qwen4_trace_shape(logit_rows, (size_t)ctx->vocab_size);
                if (qwen4_xe_dense_q8_0_f32_ncol_coop(last_norm, ctx->output_weight, output_logits, logit_rows,
                                                      xe_n, (size_t)ctx->vocab_size, QWEN4_N_EMBD,
                                                      xe_head_logits_cb, &hj) == 0) {
                    if (check_finite_f32_buf(output_logits, logit_rows * (size_t)ctx->vocab_size) != 0) return -1;
                    if (out_argmax_ids) {
                        for (size_t r = 0; r < logit_rows; r++) {
                            const float *row = output_logits + r * (size_t)ctx->vocab_size;
                            int best = 0;
                            float best_v = row[0];
                            for (int v = 1; v < ctx->vocab_size; v++) {
                                if (row[v] > best_v) {
                                    best_v = row[v];
                                    best = v;
                                }
                            }
                            out_argmax_ids[r] = best;
                        }
                    }
                    head_done = 1;
                }
            }
        }
    }
    return head_done;
}
