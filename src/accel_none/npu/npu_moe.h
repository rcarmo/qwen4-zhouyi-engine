#pragma once
static inline int npu_adapt_routes(size_t rows) { (void)rows; return 0; }
static inline unsigned npu_route_feedback(prefill_ctx *p, size_t rows, size_t sent, double start, double host_end) {
    (void)p; (void)rows; (void)sent; (void)start; (void)host_end; return 0;
}

static inline int npu_submit_moe(forward_pass_ctx *ctx, const qwen4_block_ctx *blk, int block_idx,
                                 const float *ffn_in, size_t n_rows, const float *sel_w, size_t n_active,
                                 const int *active_eids, const size_t *exp_offs, const size_t *assign_tok,
                                 const int *assign_slot, size_t *cpu_start, size_t *cpu_cnt) {
    (void)ctx;
    (void)blk;
    (void)block_idx;
    (void)ffn_in;
    (void)n_rows;
    (void)sel_w;
    (void)n_active;
    (void)active_eids;
    (void)exp_offs;
    (void)assign_tok;
    (void)assign_slot;
    (void)cpu_start;
    (void)cpu_cnt;
    return 0;
}
