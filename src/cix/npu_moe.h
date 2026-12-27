#pragma once

static inline int npu_adapt_routes(size_t rows) {
    const char *auto_mode = getenv("QWEN4_NPU_MOE_AUTO");
    return rows >= 256 && auto_mode && !strcmp(auto_mode, "1") && !getenv("QWEN4_NPU_MOE_PCT");
}

static inline unsigned npu_route_feedback(prefill_ctx *p, size_t rows, size_t sent, double start, double host_end) {
    if (!npu_adapt_routes(rows)) return 0;
    cix_route_policy *policy = &p->route_policy[cix_route_bucket(rows)];
    cix_route_observe(policy, rows * QWEN4_TOP_K, sent, host_end - start, p->route_done_ms - start);
    return cix_route_share(policy);
}

static inline int npu_submit_moe(forward_pass_ctx *ctx, const qwen4_block_ctx *blk, int block_idx,
                                 const float *ffn_in, size_t n_rows, const float *sel_w, size_t n_active,
                                 const int *active_eids, const size_t *exp_offs, const size_t *assign_tok,
                                 const int *assign_slot, size_t *cpu_start, size_t *cpu_cnt) {
    size_t n_npu_tiles = 0;
    int npu_submitted = 0;

    if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K &&
        blk->down_exp_type == GGML_T_Q4_K && n_rows >= NPU_MOE_MIN_BATCH_ROWS && ctx->npu_prefill &&
        ctx->npu_prefill->ready && !ctx->npu_prefill->dev->quarantined &&
        ctx->npu_prefill->dev->unknown_jobs == 0) {
        /* Order candidate experts by descending row count so the fullest 24-row experts
         * claim the layer's zero-copy ASID0 resident slots and NPU launches first! */
        size_t moe_min_rows = NPU_MOE_MIN_TILE_ROWS;
        const char *emr = getenv("QWEN4_NPU_MOE_MIN_ROWS");
        if (emr && *emr) {
            long v = strtol(emr, NULL, 10);
            if (v >= 4 && v <= 24) moe_min_rows = (size_t)v;
        }
        size_t max_npu_tiles = 192u;
        const char *emt = getenv("QWEN4_NPU_MAX_TILES");
        if (emt && *emt) {
            long v = strtol(emt, NULL, 10);
            if (v >= 0 && v <= 1024) max_npu_tiles = (size_t)v;
        }

        /* Bound offload by the current routing load, in full four-tile launch
         * groups. A partially filled tile can only reduce the assigned share. */
        const char *budget = getenv("QWEN4_NPU_MOE_PCT");
        if (npu_adapt_routes(n_rows)) {
            unsigned pct = cix_route_share(&ctx->npu_prefill->route_policy[cix_route_bucket(n_rows)]);
            size_t bundles = exp_offs[n_active] * pct / (100u * 24u * 4u);
            if (4u * bundles < max_npu_tiles) max_npu_tiles = 4u * bundles;
        } else if (budget && *budget) {
            char *end;
            long pct = strtol(budget, &end, 10);
            if (!*end && pct >= 0 && pct <= 100) {
                size_t bundles = exp_offs[n_active] * (size_t)pct / (100u * 24u * 4u);
                if (4u * bundles < max_npu_tiles) max_npu_tiles = 4u * bundles;
            }
        }
        if (max_npu_tiles < 4u) return 0;

        size_t u_order[QWEN4_N_EXPERTS];
        size_t n_cand = 0;
        for (size_t u = 0; u < n_active; u++) {
            cpu_start[u] = exp_offs[u];
            cpu_cnt[u] = exp_offs[u + 1] - exp_offs[u];
            if (cpu_cnt[u] >= moe_min_rows) u_order[n_cand++] = u;
        }
        for (size_t i = 1; i < n_cand; i++) {
            size_t key = u_order[i];
            size_t kc = cpu_cnt[key];
            size_t j = i;
            while (j > 0 && cpu_cnt[u_order[j - 1]] < kc) {
                u_order[j] = u_order[j - 1];
                j--;
            }
            u_order[j] = key;
        }

        npu_moe_tile *tiles = ctx->moe_accel_tiles;
        for (size_t ci = 0; ci < n_cand && n_npu_tiles < max_npu_tiles; ci++) {
            size_t u = u_order[ci];
            size_t cnt_tot = cpu_cnt[u];
            size_t cur = 0;
            int aslot =
                prefill_ensure_expert_bundle(ctx->npu_prefill, block_idx, active_eids[u], blk->gate_exps,
                                             blk->up_exps, blk->down_exps, n_rows >= NPU_MOE_COLD_MIN_ROWS);
            if (aslot >= 0) {
                while (cnt_tot - cur >= moe_min_rows && n_npu_tiles < max_npu_tiles) {
                    size_t take = (cnt_tot - cur >= 24u) ? 24u : (cnt_tot - cur);
                    npu_moe_tile *tl = &tiles[n_npu_tiles++];
                    tl->expert_id = active_eids[u];
                    tl->arena_slot = aslot;
                    tl->count = (int)take;
                    for (size_t r = 0; r < take; r++) {
                        size_t p = exp_offs[u] + cur + r;
                        size_t tok = assign_tok[p];
                        tl->rows[r] = (int)tok;
                        tl->weights[r] = sel_w[tok * QWEN4_TOP_K + (size_t)assign_slot[p]];
                    }
                    cur += take;
                }
                cpu_start[u] = exp_offs[u] + cur;
                cpu_cnt[u] = cnt_tot - cur;
            }
        }
        if (n_npu_tiles >= 4u && prefill_submit_routed_tiles_async(
                                     ctx->npu_prefill, block_idx, ffn_in, n_rows, tiles, n_npu_tiles,
                                     blk->gate_exps, blk->up_exps, blk->down_exps, ctx->moe_npu_accum) == 0) {
            npu_submitted = 1;
        }
    }
    return npu_submitted;
}
