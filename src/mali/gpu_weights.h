#pragma once
#include "pack.h"

static inline void gpu_bind_block(qwen4_block_ctx *blk, const gguf_model_set *set, const void *gd, size_t gs,
                                  const void *ud, size_t us, const void *dd, size_t ds) {
    (void)set; (void)gd; (void)gs; (void)ud; (void)us; (void)dd; (void)ds;
    if (!qwen4_xe_is_enabled() || !qwen4_compact_hc_enabled()) return;
    if ((blk->is_qsa ? blk->qsa.q_type : blk->ssm.qkv_gate_type) != GGML_T_Q8_0) return;
    const char *opt = getenv("QWEN4_MALI_COLS");
    long cols = opt ? strtol(opt, NULL, 10) : 1024;
    /* At most 180 MiB of mirrors for 40 layers. */
    if (cols < 64 || cols > 2048 || cols % 64) return;
    gpu_input_panel *p = blk->is_qsa ? &blk->qsa.gpu_input : &blk->ssm.gpu_input;
    const void *w = blk->is_qsa ? blk->qsa.q_weight : blk->ssm.qkv_gate_weight;
    p->weights = mali_pack_input_weights(w, (size_t)cols);
    if (p->weights) p->columns = (size_t)cols;
}
static inline void gpu_bind_head(forward_pass_ctx *ctx, const gguf_model_set *set) {
    (void)ctx; (void)set;
}
static inline void gpu_release_weights(void) { qwen4_xe_release_moe_arenas(); }
