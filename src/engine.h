#ifndef ZHOUYI_ENGINE_H
#define ZHOUYI_ENGINE_H

/*
 * Top-level Qwen4-35B-A3B (`qwen4exp`) engine context and 40-block forward pass.
 *
 * Replaces `src/engine/forward_pass.{h,c}` with:
 *   - Validated multi-shard binding across all 3 GGUF shards (882 tensors)
 *   - 4-stream [4 x 2048 = 8192] hyper-connection residual state
 *   - Mutually exclusive mixer per block (30 Gated Delta-Net, 10 QSA) + Block 1 PLE
 *   - Cached top-8 routed MoE (Q2_K gate/up + Q4_K down) + Q8_0 sigmoid-gated shared expert
 *   - Output HC + Q8_0 LM head producing all 248,320 vocabulary logits
 */

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "layers.h"

struct prefill_ctx;

#define QWEN4_VOCAB_SIZE          248320
#define QWEN4_N_SSM_BLOCKS        30
#define QWEN4_DEFAULT_RMS_EPS     1e-6f
/* Fallback constants when sysconf(_SC_PHYS_PAGES) is unavailable; runtime default scales
 * dynamically via `qwen4_default_cache_bytes()` (~12.5% of host physical RAM). */
#define QWEN4_DEFAULT_CACHE_SLOTS 7000u
#define QWEN4_DEFAULT_CACHE_BYTES (2048ULL * 1024ULL * 1024ULL)

typedef struct qwen4_block_ctx {
    int               is_qsa;  /* 1 on blocks 3,7,...,39; 0 on recurrent blocks */
    ple_ctx           ple;
    hc_ctx            hc_attn;
    hc_ctx            hc_ffn;
    attention_ctx     qsa;
    ssm_ctx           ssm;
    expert_router_ctx router;
    shared_expert_ctx shared_expert;

    const uint8_t *gate_exps;
    const uint8_t *up_exps;
    const uint8_t *down_exps;
    uint32_t       gate_exp_type;
    uint32_t       up_exp_type;
    uint32_t       down_exp_type;
    size_t         gate_exp_stride;
    size_t         up_exp_stride;
    size_t         down_exp_stride;
} qwen4_block_ctx;

typedef struct {
    int          kv_start;   /* starting KV index of this visual token span */
    int          nx;         /* merged horizontal grid width */
    int          ny;         /* merged vertical grid height (n_tokens = nx * ny) */
    const float *embd;       /* [nx * ny, 2048] FP32 embeddings from qwen4_vision_encode */
} qwen4_vis_span_t;

typedef struct forward_pass_ctx {
    int   num_blocks;        /* 40 */
    int   hidden_dim;        /* 2048 */
    int   intermediate_dim;  /* 512 */
    int   vocab_size;        /* 248320 */
    int   num_experts;       /* 256 */
    float rms_eps;
    float expert_weights_scale;
    int   pos;               /* Current sequence position for stateful decode */
    size_t context_len;      /* Configured KV/session context window (default 32768) */

    const uint8_t *token_embd_weight; /* [2048, 248320], quantized polymorphically */
    const uint8_t *output_weight;     /* [2048, 248320], quantized polymorphically */
    const uint8_t *output_q2h;        /* [2048, 248320] 2-bit coarse head (151.5 MiB, shared with MTP) */
    uint8_t       *owned_output_q2h;
    uint32_t       token_embd_type;
    uint32_t       output_type;
    hc_ctx         output_hc;

    qwen4_block_ctx blocks[QWEN4_N_BLOCKS];
    expert_cache_t  expert_cache;

    /* Persistent recurrent (conv + delta-net), PLE conv, and QSA KV/indexer caches.
     * forward_pass_reset clears them; capacity is allocated at init and checked on every call. */
    void *kv_cache[QWEN4_N_BLOCKS];
    void *ssm_state[QWEN4_N_BLOCKS];

    /* Borrowed NPU session handle. NULL or quarantine selects CPU fallback. */
    struct prefill_ctx *npu_prefill;

    /* Persistent high-water workspaces (eliminates ~287 heap malloc/free calls per pass!) */
    size_t   ws_seq_cap;
    size_t   ws_logit_cap;
    float   *ws_streams;
    float   *ws_mixed;
    float   *ws_inject;
    float   *ws_blk_out;
    float   *ws_last_norm;

    size_t        moe_ws_cap;
    float        *moe_scores;
    int          *moe_sel_ids;
    float        *moe_sel_w;
    float        *moe_sh_out;
    float        *moe_npu_accum;
    uint8_t      *moe_all_q8k;
    float        *moe_act_all;
    uint8_t      *moe_act_q8k;
    size_t       *moe_assign_tok;
    int          *moe_assign_slot;
    float        *moe_all_exp_out;
    size_t        moe_accel_bytes;
    void         *moe_accel_tiles;

    /* Optional multimodal visual spans active for the current prefill request */
    const qwen4_vis_span_t *vis_spans;
    int                     n_vis_spans;

    /* Optional intra-pass prefill progress & early-cancel hook (`return != 0` aborts pass) */
    int                   (*on_block_step)(int blocks_done, int total_blocks, void *user);
    void                   *block_step_user;
} forward_pass_ctx;

/* Zero-copy CoW hybrid state checkpoint (~3.3 MiB base: O(1) refcounted GDN slabs + PLE + MTP h,
 * plus lazy divergent-branch QSA/MTP KV tail `[kv_tail_from .. pos)` materialized ONLY when a
 * sibling branch overwrites live KV above `kv_tail_from` — 0 B while on the active trunk!). */
typedef struct {
    int                valid;
    int                pos;
    int                priority;      /* 0: deprioritized, 1: normal LRU, 2: pinned tool-loop base */
    int                role;          /* 0: block/fallback, 1: prompt state, 2: output state */
    int                in_live_kv;    /* 1 while live QSA/MTP KV [0..pos) holds this checkpoint */
    int                kv_tail_from;  /* start pos of saved divergent KV tail when in_live_kv == 0 */
    int                kv_has_mtp;
    size_t             kv_tail_floats;
    float             *kv_tail_blob;
    int               *tokens;        /* exact prefix token IDs [0 .. pos-1] */
    size_t             tokens_cap;
    qwen4_ssm_snapshot ssm[QWEN4_N_SSM_BLOCKS];
    qwen4_ple_snapshot ple;
    float              mtp_pending_h[QWEN4_HC_DIM];
    int                has_head_streams; /* in-pass final streams, also valid without MTP */
} qwen4_state_checkpoint;

int  forward_pass_init(forward_pass_ctx *ctx, const gguf_model_set *set,
                       size_t cache_slots, size_t cache_bytes);
void forward_pass_reset(forward_pass_ctx *ctx);
int  forward_pass_truncate_kv(forward_pass_ctx *ctx, int new_pos);
void qwen4_checkpoint_release(qwen4_state_checkpoint *ckpt);
int forward_pass_score_checkpoint(forward_pass_ctx *ctx, const qwen4_state_checkpoint *ckpt,
                                  float *logits, int *argmax);
int  qwen4_checkpoint_save(const forward_pass_ctx *ctx, const float *mtp_pending_h,
                           qwen4_state_checkpoint *ckpt);
int  qwen4_checkpoint_restore(forward_pass_ctx *ctx, float *mtp_pending_h_out,
                              const qwen4_state_checkpoint *ckpt);
int  forward_pass_fast_forward_accepted(forward_pass_ctx *ctx,
                                        const qwen4_state_checkpoint *post_t0_ckpt,
                                        const int *draft_tokens, int accepted);
void forward_pass_engram_stats(const forward_pass_ctx *ctx, uint64_t *hits, uint64_t *misses);
void forward_pass_cleanup(forward_pass_ctx *ctx);

/* Production helpers exposed for deterministic offline unit/integration testing in check_cpu */
int engine_embed_token(const forward_pass_ctx *ctx, int token_id, float *out_embd_2048);
int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out);

/* Full 40-block forward pass -> writes `vocab_size` (248,320) finite logits for the final token. */
int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits);

/* Extended forward pass supporting head-free prefill/catchup, batched speculative verification
 * (`logits_all=1`), pre-head 4-stream `h_nextn` export for MTP, and an optional in-pass snapshot
 * right after token `snap_idx` (`0 <= snap_idx < seq_len`, e.g. `0` for zero-replay speculative
 * rejection or `seq_len - 2` for single-pass prompt prefix checkpointing). */
int forward_pass_run_ex(forward_pass_ctx *ctx, const int *input_tokens,
                        int seq_len, int logits_all, float *output_logits,
                        float *out_h_nextn, int snap_idx,
                        qwen4_state_checkpoint *out_ckpt);

int forward_pass_run_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                              int seq_len, int logits_all, float *output_logits,
                              float *out_h_nextn, int n_snaps, const int *snap_indices,
                              qwen4_state_checkpoint *const *out_ckpts);

/* Prompt-prefill entry points. Only these permit opt-in Mali mixers; decode,
 * MTP, tree2 and batched verification always stay on the CPU for GPU paths. */
int forward_pass_run_prefill(forward_pass_ctx *ctx, const int *input_tokens,
                             int seq_len, float *output_logits);
int forward_pass_run_prefill_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                      int seq_len, int logits_all, float *output_logits,
                                      float *out_h_nextn, int n_snaps, const int *snap_indices,
                                      qwen4_state_checkpoint *const *out_ckpts);

/* Fused greedy variant: computes exact argmax ID(s) directly inside the 8-thread Q8_0 LM head
 * without materializing or scanning 248,320-float logit rows! */
int forward_pass_run_greedy_ex(forward_pass_ctx *ctx, const int *input_tokens,
                               int seq_len, int argmax_all, int *out_argmax_ids,
                               float *out_h_nextn, int snap_idx,
                               qwen4_state_checkpoint *out_ckpt);

int forward_pass_run_greedy_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                     int seq_len, int argmax_all, int *out_argmax_ids,
                                     float *out_h_nextn, int n_snaps, const int *snap_indices,
                                     qwen4_state_checkpoint *const *out_ckpts);
int forward_pass_run_prefill_greedy_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                             int seq_len, int argmax_all, int *out_argmax_ids,
                                             float *out_h_nextn, int n_snaps, const int *snap_indices,
                                             qwen4_state_checkpoint *const *out_ckpts);

/* 2-branch MTP1 tree verification (`[id_last, top1, top2]`, `seq_len == 3`, `top1` & `top2`
 * evaluated independently at shared RoPE position `ctx->pos + 1` with live state left at `post_t1`). */
int forward_pass_run_tree2_greedy(forward_pass_ctx *ctx, const int tokens[3],
                                  int out_argmax_ids[3], float *out_h_nextn,
                                  qwen4_state_checkpoint *out_ckpt0);
int forward_pass_run_tree2_ex(forward_pass_ctx *ctx, const int tokens[3],
                              float *output_logits, float *out_h_nextn,
                              qwen4_state_checkpoint *out_ckpt0);
int forward_pass_select_tree2_branch2(forward_pass_ctx *ctx,
                                      const qwen4_state_checkpoint *post_t0_ckpt,
                                      int alt_tok0);

#endif /* ZHOUYI_ENGINE_H */
