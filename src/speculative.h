#ifndef ZHOUYI_SPECULATIVE_H
#define ZHOUYI_SPECULATIVE_H

/*
 * Standalone Qwen4-35B-A3B (`qwen4exp`) Speculative Decoding & Prefix Cache Engine:
 *   1. MTP (`blk.40` NextN QSA + MoE + HC head) draft engine (`qwen4_mtp_ctx`),
 *      sharing trunk embedding/LM-head pages when byte-equal and skipping the
 *      248,320-row LM head during prompt & verification catch-up.
 *   2. Ranked + Adaptive N-Gram Simple drafter (`qwen4_ngram_ctx`), matching
 *      `common/ngram-map.cpp` (`--spec-ngram-simple-rank`) and
 *      `common/ngram-adaptive.h` (`8 / 12 / 31 / 63 / 127` width controller).
 *   3. Unified Stateful Session (`qwen4_session`) with multi-checkpoint hybrid
 *      prefix caching (QSA KV + 30x GDN recurrent + blk.1 PLE/Engram + MTP KV)
 *      and post-t=0 zero-replay speculative rollback.
 */

#include <stddef.h>
#include <stdint.h>
#include "engine.h"

#define QWEN4_MTP_BLOCK_IDX        40
#define QWEN4_NGRAM_MAX_DRAFT      127
#define QWEN4_SPEC_MAX_DRAFT       127
#define QWEN4_MAX_CHECKPOINTS      24
#define QWEN4_CHECKPOINT_STRIDE    256
#define QWEN4_PREFIX_MATCH_UNIT    64

/* Reasoning-aware prefix-cache eviction modes (`vllm#75697` / RFC #75847):
 *   - AUTO / ALWAYS: refresh prompt state, keep output state in normal LRU.
 *   - WITHIN_TOOL_LOOP: pin/refresh first prompt state of tool loop; keep tool-call output
 *     states in normal LRU, deprioritize intermediate prompt & final-answer output states.
 *   - NEVER: refresh prompt state, deprioritize output state immediately. */
typedef enum {
    QWEN4_REASONING_REUSE_AUTO             = 0,
    QWEN4_REASONING_REUSE_ALWAYS           = 1,
    QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP = 2,
    QWEN4_REASONING_REUSE_NEVER            = 3
} qwen4_reasoning_reuse;

/* ============================================================================
 * 1. MTP (`blk.40` NextN) Draft Context
 * ============================================================================ */
typedef struct qwen4_mtp_ctx {
    int               ready;
    int               owns_set;
    gguf_model_set    own_set;
    float             rms_eps;
    float             expert_weights_scale;
    int               pos;

    const uint8_t    *token_embd_weight; /* [2048, 248320] Q8_0 (shared with trunk when identical) */
    const uint8_t    *output_weight;     /* [2048, 248320] Q8_0 (shared with trunk when identical) */
    uint8_t          *output_q2h;        /* [2048, 248320] 2-bit coarse head (151.5 MiB, top-256 Q8_0 rescored) */
    int               owns_output_q2h;
    int               shares_embd;
    int               shares_output;

    const float      *enorm;             /* blk.40.nextn.enorm.weight   [2048] F32 */
    const float      *hnorm;             /* blk.40.nextn.hnorm.weight   [8192] F32 */
    const void       *eh_proj;           /* blk.40.nextn.eh_proj.weight [4096, 2048] Q8_0/BF16/F32 */
    uint32_t          eh_proj_type;
    uint8_t          *owned_eh_e;        /* split W_eh[:, 0:2048]    [2048, 2048] Q8_0 (4.46 MiB) */
    uint8_t          *owned_eh_h;        /* split W_eh[:, 2048:4096] [2048, 2048] Q8_0 (4.46 MiB) */

    hc_ctx            hc_attn;
    attention_ctx     qsa;
    void             *kv_cache;
    hc_ctx            hc_ffn;
    expert_router_ctx router;
    shared_expert_ctx shared_expert;

    const uint8_t    *gate_exps;
    const uint8_t    *up_exps;
    const uint8_t    *down_exps;
    uint8_t          *owned_gate_exps;
    uint8_t          *owned_up_exps;
    uint8_t          *owned_down_exps;
    uint32_t          gate_exp_type;
    uint32_t          up_exp_type;
    uint32_t          down_exp_type;
    size_t            gate_exp_stride;
    size_t            up_exp_stride;
    size_t            down_exp_stride;

    hc_ctx            hc_head;           /* blk.40.nextn.hc_head_{norm,down,up}.weight */
    float             pending_h[QWEN4_HC_DIM];
    float            *logits_scratch;    /* persistent [248320] when p_min > 0 */

    /* Zero-redundancy KV retention & deferred multi-token (`<= 4`) fusion state */
    int               has_spec_kv0;
    int               spec_kv0_tok;
    float             spec_kv0_h[QWEN4_HC_DIM];
#define QWEN4_MTP_MAX_DEFERRED 4
    int               n_deferred;
    int               deferred_toks[QWEN4_MTP_MAX_DEFERRED];
    float             deferred_h_in[QWEN4_MTP_MAX_DEFERRED * QWEN4_HC_DIM];

    const qwen4_vis_span_t *vis_spans;
    int                     n_vis_spans;
} qwen4_mtp_ctx;

int  qwen4_mtp_init(qwen4_mtp_ctx *mtp, const forward_pass_ctx *trunk,
                    const gguf_model_set *trunk_set, const char *mtp_gguf_path);
void qwen4_mtp_reset(qwen4_mtp_ctx *mtp);
int  qwen4_mtp_truncate(qwen4_mtp_ctx *mtp, int new_pos);
void qwen4_mtp_cleanup(qwen4_mtp_ctx *mtp);

/* Catch up MTP KV cache on `n_tokens` committed tokens (`tokens[0..n_tokens-1]`), where
 * `h_after_rows` (`[n_tokens, 8192]`) holds the trunk pre-head residuals produced by those
 * tokens (`tokens[0]` pairs with `mtp->pending_h`, `tokens[k]` pairs with `h_after_rows[k-1]`,
 * and `mtp->pending_h` becomes `h_after_rows[n_tokens - 1]`). Skips the 248,320-row LM head. */
int  qwen4_mtp_catchup(qwen4_mtp_ctx *mtp, const int *tokens,
                       const float *h_after_rows, size_t n_tokens);

/* Draft up to `n_max` tokens starting from `id_last` at `mtp->pos`, then restore `mtp->pos`
 * so the speculative KV region is clean before target verification. */
int  qwen4_mtp_draft(qwen4_mtp_ctx *mtp, int id_last, int n_max, float p_min,
                     int *out_draft, int *out_count);
int  qwen4_mtp_draft_top2(qwen4_mtp_ctx *mtp, int id_last, int n_max, float p_min,
                          int *out_draft, int *out_count,
                          int *out_alt_tok0, float *out_top1_prob, float *out_top2_prob);

/* ============================================================================
 * 2. Ranked + Adaptive N-Gram Simple Drafter (`common/ngram-map.cpp` + `ngram-adaptive.h`)
 * ============================================================================ */
typedef struct {
    uint16_t size_ngram; /* default 6 */
    uint16_t size_mgram; /* default 127 (adaptive) or 8/12 (fixed) */
    int      adaptive;   /* 1: 8/12/31/63/127 adaptive width controller */
    int      rank;       /* 1: rank up to 16 recent matches within 4096 tokens by backwards span */
    int      retry;      /* 0 by production default (`qwen4-suffix-mtp-20261211.md`) */
    int      wide_alone; /* 1 when single active sequence (enables 63 & 127 rungs) */
} qwen4_ngram_config;

typedef struct {
    double rates[5];
    int    retried[5];
    int    level;
    int    strong_copies;
    int    retry_pending;
    int    fallback;
    int    last_match;
    int    last_ceiling;
} qwen4_ngram_adaptive_state;

void   qwen4_ngram_config_default(qwen4_ngram_config *cfg);
void   qwen4_ngram_adaptive_reset(qwen4_ngram_adaptive_state *st);
size_t qwen4_ngram_simple_draft(uint16_t size_ngram, uint16_t size_mgram,
                                const int *tokens, size_t n_tokens, int sampled,
                                int *out_draft, int *out_matched, int rank);
size_t qwen4_ngram_propose(const qwen4_ngram_config *cfg,
                           qwen4_ngram_adaptive_state *st,
                           const int *history, size_t n_history,
                           int id_last, int max_draft, int *out_draft);
void   qwen4_ngram_observe(const qwen4_ngram_config *cfg,
                           qwen4_ngram_adaptive_state *st,
                           int offered, int accepted, int64_t elapsed_us);

/* ============================================================================
 * 3. Unified Speculative + Prefix-Cached Session (`qwen4_session`)
 * ============================================================================ */
typedef struct {
    int      max_tokens;
    int      eos_id;
    int      eos_id_alt;        /* secondary EOS (e.g. 248044 <|endoftext|>), -1 if unused */
    int      stop_on_eos;
    float    temperature;       /* <= 0.0f -> greedy argmax (after penalties when active) */
    int      top_k;             /* <= 0 -> disabled */
    float    top_p;             /* >= 1.0f or <= 0.0f -> disabled */
    float    min_p;             /* <= 0.0f -> disabled */
    float    repeat_penalty;    /* 1.0f -> disabled (>1 penalises repeated tokens multiplicatively) */
    float    frequency_penalty; /* 0.0f -> disabled (subtracts frequency_penalty * count) */
    float    presence_penalty;  /* 0.0f -> disabled (subtracts presence_penalty if count > 0) */
    int      penalty_last_n;    /* window for repeat/frequency/presence penalties (default 64) */
    float    dry_multiplier;    /* 0.0f -> disabled (subtracts dry_multiplier * dry_base^(L - allowed)) */
    float    dry_base;          /* default 1.75f */
    int      dry_allowed_length;/* default 2 */
    int      dry_penalty_last_n;/* default 2048 */
    /* Optional token-ID bitmap: nonzero for any decoded piece containing a
     * sequence breaker or a structural marker. Owned by the caller and valid
     * for the entire generation. -1 is always a synthetic hard boundary. */
    const uint8_t *dry_breakers;
    size_t   dry_breaker_count;
    int      penalize_prompt;   /* 1: include prompt in penalty/DRY window; 0: generated output only */
    int      think_loop_break;  /* 1: auto-inject think_end_id when generated <think> span loops */
    int      output_loop_break; /* stop repeated visible output, including greedy replies */
    int      allow_loop_recovery; /* permit a sampled alternative in free text */
    int      thinking_budget;   /* reasoning tokens per reply, negative disables */
    int      think_start_id;    /* <think> token ID (248068) or -1 */
    int      think_end_id;      /* </think> token ID (248069) or -1 */
    int      starts_in_think;   /* 1 when prompt ends inside an open <think> block */
    int      end_think_on_eos;  /* opt-in: one EOS -> </think>; caller must exclude tools, stops,
                                 * prior visible output/tool calls and inline reasoning */
    /* Separate distinct assistant/reasoning/tool spans with synthetic -1;
     * never put this sentinel into the actual model input. */
    const int *prior_assistant_tokens;   /* optional rolling tail of prior assistant body/tool tokens */
    size_t     n_prior_assistant_tokens; /* >0 enables cross-turn assistant/tool-call DRY & n-gram guard */
    const int *same_turn_tokens;         /* assistant prose + succeeded tool calls already emitted in THIS user turn */
    size_t     n_same_turn_tokens;       /* penalised with allowed=4 DRY + repeat/freq/presence + n-gram block! */
    uint64_t seed;

    int      enable_ngram;      /* 1: try ranked/adaptive n-gram drafter first */
    int      enable_mtp;        /* 1: fall back to MTP drafter when ready */
    int      mtp_draft_max;     /* default 2 (confidence-gated 2-step MTP2) */
    float    mtp_p_min;         /* default 0.0f */
    int      use_prefix_cache;  /* 1: reuse QSA KV + GDN/PLE checkpoints across calls */
    qwen4_reasoning_reuse reasoning_reuse;
    int      tool_call_end_ids[4];
    int      n_tool_call_end_ids; /* -1: forced tool call (always tool call), 0: no tools, >0: end markers */
    qwen4_ngram_config ngram;
} qwen4_generate_params;

typedef struct {
    size_t   prompt_tokens;
    size_t   cached_tokens;
    size_t   evaluated_prompt_tokens;
    size_t   prefix_common_tokens;  /* longest match with the previous live tokens */
    int      generated_tokens;
    int      stopped_eos;
    int      reasoning_eos_redirected; /* initial EOS replaced by </think> once */
    int      stopped_loop;
    int      loop_redirects;
    int      stopped_callback;
    double   prefill_ms;
    double   prefill_cpu_ms;   /* host process CPU time spent during prefill */
    double   decode_ms;        /* post-prefill wall time for tokens 2..generated_tokens */
    double   decode_cpu_ms;    /* host process CPU time spent during decode */
    int      decode_tokens;    /* max(0, generated_tokens - 1) */

    uint64_t target_passes;
    uint64_t ngram_drafts;
    uint64_t ngram_offered;
    uint64_t ngram_accepted;
    uint64_t mtp_drafts;
    uint64_t mtp_offered;
    uint64_t mtp_accepted;
    /* Subset of mtp_* supplied by the history suffix, not the neural draft. */
    uint64_t mtp_ext_offered;
    uint64_t mtp_ext_accepted;
    uint64_t zero_replay_rejects;
    uint64_t tail_replays;
    uint64_t think_loop_breaks;
    uint64_t engram_hits_delta;
    uint64_t engram_misses_delta;
    uint64_t npu_dense_jobs_delta;
    uint64_t npu_moe_jobs_delta;
    uint64_t npu_routed_rows_delta;
    uint64_t cpu_routed_rows_delta;
} qwen4_generate_result;

/* Return 0 to continue generation, nonzero to stop cleanly (e.g. stop string or SSE disconnect). */
typedef int (*qwen4_token_cb)(int token_id, int index, void *user_data);
typedef void (*qwen4_prefill_cb)(size_t total_tokens, size_t cached_tokens,
                                 size_t processed_tokens, double elapsed_ms,
                                 void *user_data);

#define QWEN4_NGRAM_HASH_BUCKETS 4096u

typedef struct {
    forward_pass_ctx       *engine;
    qwen4_mtp_ctx          *mtp;        /* optional (may be NULL or !mtp->ready) */

    int                    *tokens;     /* [capacity] materialized token IDs (0..n_cached-1) */
    size_t                  capacity;
    size_t                  n_cached;
    int32_t                *ngram_prev; /* [capacity] O(1) bigram hash-chain links */
    size_t                  ngram_indexed;
    int32_t                 ngram_head[QWEN4_NGRAM_HASH_BUCKETS];

    /* Lazily allocated pool of multi-branch CoW hybrid checkpoints (`vllm#75424` + `vllm#75697`). */
    qwen4_state_checkpoint *ckpts[QWEN4_MAX_CHECKPOINTS];
    uint64_t                ckpt_stamp[QWEN4_MAX_CHECKPOINTS];
    uint64_t                ckpt_clock;
    int                     lineage_base_slot;     /* pinned first prompt state of active tool loop */
    int                     lineage_prev_out_slot; /* previous step's output state in active tool loop */
    int                    *lineage_full_tokens;   /* [capacity] previous request's prompt + output */
    size_t                  lineage_full_len;
    qwen4_state_checkpoint *step_ckpt;  /* reusable post-t=0 zero-replay buffer */
    float                  *logits_scratch;
    size_t                  logits_scratch_rows;
    float                  *h_scratch;
    size_t                  h_scratch_rows;

    /* Live in-flight prefill & batch-synchronized decode telemetry for SSE streaming. */
    qwen4_prefill_cb on_prefill_progress;
    void            *prefill_cb_user;
    size_t           live_cached_tokens;
    size_t           live_prompt_tokens;
    double           live_prefill_ms;
    int              live_generated;
    int              live_decode_tokens;
    double           live_decode_ms;
    int              live_batch_rem;
    uint64_t         live_draft_offered;
    uint64_t         live_draft_accepted;
    volatile int     force_end_think;
    volatile int     cancel_requested;
    int              end_think_id;

    /* Cumulative session telemetry (exposed on /slots). */
    uint64_t total_requests;
    uint64_t total_prompt_tokens;
    uint64_t total_cached_tokens;
    uint64_t total_generated_tokens;
    uint64_t total_ngram_offered;
    uint64_t total_ngram_accepted;
    uint64_t total_mtp_offered;
    uint64_t total_mtp_accepted;

    int      last_use_mtp; /* target-only and draft-enabled states are not interchangeable */
    uint64_t last_vis_hash;
} qwen4_session;

void qwen4_generate_params_default(qwen4_generate_params *params, int eos_id);
int  qwen4_params_has_penalties(const qwen4_generate_params *params);
void qwen4_apply_sampling_penalties(float *logits, int vocab_size,
                                    const int *history, size_t n_history,
                                    const qwen4_generate_params *params);
int  qwen4_detect_token_loop(const int *tokens, size_t n_tokens);
int  qwen4_session_init(qwen4_session *sess, forward_pass_ctx *engine, qwen4_mtp_ctx *mtp);
void qwen4_session_reset(qwen4_session *sess);
void qwen4_session_cleanup(qwen4_session *sess);
size_t qwen4_session_longest_prefix_hit(const qwen4_session *sess,
                                        const int *prompt_tokens, size_t n_prompt);

int  qwen4_session_generate(qwen4_session *sess,
                            const int *prompt_tokens, size_t n_prompt,
                            const qwen4_generate_params *params,
                            int *out_tokens, int out_cap,
                            qwen4_token_cb on_token, void *cb_user,
                            qwen4_generate_result *result);

int  qwen4_session_generate_multimodal(qwen4_session *sess,
                                       const int *prompt_tokens, size_t n_prompt,
                                       const qwen4_vis_span_t *vis_spans, int n_vis_spans,
                                       uint64_t vis_hash,
                                       const qwen4_generate_params *params,
                                       int *out_tokens, int out_cap,
                                       qwen4_token_cb on_token, void *cb_user,
                                       qwen4_generate_result *result);

#endif /* ZHOUYI_SPECULATIVE_H */
