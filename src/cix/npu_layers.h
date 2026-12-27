#pragma once

static size_t npu_env_pct(const char *name, size_t def_pct) {
    const char *s = getenv(name);
    if (!s || !*s) return def_pct;
    long v = strtol(s, NULL, 10);
    if (v < 0) return 0u;
    if (v > 100) return 100u;
    return (size_t)v;
}

static inline size_t npu_submit_input(prefill_ctx *npu, int block, const float *input, const uint8_t *weights,
                                      float *output, size_t rows, size_t cols) {
    const size_t pct = npu_env_pct("QWEN4_NPU_DENSE_PCT", 80u);
    if (!pct || !npu_can_dense(npu, rows)) return 0;
    size_t want = ((rows * pct / 100u + 23u) / 24u) * 24u;
    if (want < NPU_DENSE_MIN_ROWS || want > rows) want = rows;
    if (npu_submit_dense_q8_0_async(npu, block * 2, input, weights, output, want, cols, QWEN4_N_EMBD) != 0)
        return 0;
    return want;
}

static inline int npu_try_hc(prefill_ctx *npu, int npu_slot, const float *x, const void *w, float *y, size_t M,
                             size_t N, size_t K) {
    /* Only offload full-width (`N >= 576`, all 12 TECs active!) large-batch (`M >= 192`, `K >= 2048`)
     * projections to `/dev/aipu`; narrow `N=260` (`ng=6`, 50% TEC idle) and `K=256` run faster on SVE2! */
    if (npu_available(npu) && npu_slot >= 0 && M >= 192u && N >= 576u && K >= 2048u &&
        npu_run_dense_q8_0(npu, npu_slot, x, (const uint8_t *)w, y, M, N, K) == 0) {
        return 0;
    }
    return 1;
}

static inline void npu_hc_slots(hc_ctx *ctx, int block_idx, int is_ffn) {
    if (!is_ffn && block_idx <= 40) {
        ctx->npu_slot_down = (ctx->down_type == GGML_T_Q8_0) ? (84 + block_idx * 2 + 0) : -1;
        ctx->npu_slot_up = (ctx->up_type == GGML_T_Q8_0) ? (84 + block_idx * 2 + 1) : -1;
    } else if (is_ffn && block_idx <= 40) {
        ctx->npu_slot_down = (ctx->down_type == GGML_T_Q8_0) ? (168 + block_idx * 2 + 0) : -1;
        ctx->npu_slot_up = (ctx->up_type == GGML_T_Q8_0) ? (168 + block_idx * 2 + 1) : -1;
    } else {
        ctx->npu_slot_down = -1;
        ctx->npu_slot_up = -1;
    }
}

static int npu_try_out(struct prefill_ctx *npu, int slot_id, const float *in_mat, const uint8_t *w_q8,
                       float *out_mat, size_t M, size_t N, size_t K) {
    if (!npu_can_dense(npu, M)) return 1;
    const size_t pct = npu_env_pct("QWEN4_NPU_OUT_PCT", 75u);
    if (pct == 0u) return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    if (pct >= 100u) {
        if (npu_run_dense_q8_0(npu, slot_id, in_mat, w_q8, out_mat, M, N, K) == 0) return 0;
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    size_t want = ((M * pct / 100u + 11u) / 12u) * 12u;
    if (want < NPU_DENSE_MIN_ROWS || want >= M) {
        if (npu_run_dense_q8_0(npu, slot_id, in_mat, w_q8, out_mat, M, N, K) == 0) return 0;
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    if (npu_submit_dense_q8_0_async(npu, slot_id, in_mat, w_q8, out_mat, want, N, K) != 0) {
        return matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K);
    }
    int cpu_rc = matmul_q8_0_f32(in_mat + want * K, w_q8, out_mat + want * N, M - want, N, K);
    if (npu_wait_async(npu) != 0) {
        if (matmul_q8_0_f32(in_mat, w_q8, out_mat, want, N, K) != 0) return -1;
    }
    return cpu_rc;
}
