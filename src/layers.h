#ifndef ZHOUYI_LAYERS_H
#define ZHOUYI_LAYERS_H

/*
 * Consolidated Qwen4-35B-A3B (`qwen4exp`) block components:
 *   1. Hyper-Connections (`hc_ctx`): 4 parallel 2048-wide streams (8192 total),
 *      grouped RMSNorm + 1/4 low-rank (256) & inject (4) mix + 2*sigmoid scatter.
 *   2. Per-Layer Embeddings (`ple_ctx`): Block 1 n-gram hash into IQ4_NL table + dilated conv.
 *   3. Recurrent Gated Delta-Net (`ssm_ctx`): 30 blocks ((b + 1) % 4 != 0).
 *   4. Causal Gated QSA + Indexer (`attention_ctx`): 10 blocks (3, 7, ..., 39).
 *   5. Top-8 Softmax Router (`expert_router_ctx`): [2048, 256] F32.
 *   6. Sigmoid-Gated Shared Expert (`shared_expert_ctx`): Q8_0 SwiGLU + F32 scalar gate.
 *   7. Bounded Routed Expert Cache (`expert_cache_t`): pinned acquire/release + byte cap.
 *
 * Reference oracle: /home/me/llama-cpp/src/models/qwen4exp.cpp
 */

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

struct prefill_ctx;

/* Optional resident column prefix of a mixer input matrix. CPU and NPU
 * continue to read the original GGUF rows, never an uncached GPU mapping. */
typedef struct {
    const uint8_t *weights;
    size_t columns;
} gpu_input_panel;

#define QWEN4_N_BLOCKS    40
#define QWEN4_N_EMBD      2048
#define QWEN4_HC_STREAMS  4
#define QWEN4_HC_DIM      (QWEN4_N_EMBD * QWEN4_HC_STREAMS)  /* 8192 */
#define QWEN4_HC_LOW_RANK 256
#define QWEN4_FFN_EXP     512
#define QWEN4_N_EXPERTS   256
#define QWEN4_TOP_K       8

static inline int qwen4_is_qsa_block(int block_idx) {
    return (block_idx >= 0 && block_idx < QWEN4_N_BLOCKS) && (((block_idx + 1) % 4) == 0);
}

/* ============================================================================
 * 1. Hyper-Connection Stage (attn HC, ffn HC, or output head HC)
 * ============================================================================ */
typedef struct hc_ctx {
    const float *norm;        /* [2048, 4] F32 folded gamma (1 + w) */
    const void  *up;          /* [256, 8192] Q8_0 (attn) or BF16 (ffn / head) */
    uint32_t     up_type;
    const void  *down_inject; /* [8192, 260] for block stages, or [8192, 256] for head */
    uint32_t     down_type;
    int          has_inject;  /* 1 for block stages (260 rows), 0 for output head (256 rows) */
    float        rms_eps;
    size_t       scratch_capacity;
    float       *scratch_xn;
    float       *scratch_di;
    float       *scratch_lo;
    float       *scratch_gate;
    float       *owned_norm;    /* optional column-equilibrated norm [8192] */
    float       *up_col_scale;  /* optional column-equilibrated scale [256] */
    uint8_t     *owned_up_q8;   /* optional equilibrated BF16->Q8_0 up projection */
    uint8_t     *owned_down_q8; /* optional equilibrated BF16->Q8_0 down_inject projection */
    struct prefill_ctx *npu;
    int          npu_slot_down; /* >=0 for Q8_0 hc_attn_down_inject on Zhouyi NPU */
    int          npu_slot_up;   /* >=0 for Q8_0 hc_attn_up on Zhouyi NPU */
} hc_ctx;

int hc_bind_stage(hc_ctx *ctx, const gguf_model_set *set, int block_idx, int is_ffn, float rms_eps);
int hc_bind_head(hc_ctx *ctx, const gguf_model_set *set, float rms_eps);
int hc_bind_mtp_head(hc_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps);

/* Mix `streams` [n_tokens, 4, 2048] -> `mixed` [n_tokens, 2048] and optional `inject` [n_tokens, 4]. */
int hc_mix(hc_ctx *ctx, const float *streams, size_t n_tokens,
           float *mixed, float *inject);
void hc_cleanup(hc_ctx *ctx);

/* Scatter `block_out` [n_tokens, 2048] into `streams` [n_tokens, 4, 2048] scaled by 2*sigmoid(inject). */
int hc_combine(const float *block_out, const float *inject, size_t n_tokens, float *streams);

#define QWEN4_SSM_STATE_DIM       128
#define QWEN4_SSM_K_HEADS         16
#define QWEN4_SSM_V_HEADS         32
#define QWEN4_SSM_CONV_CHANNELS   8192
#define QWEN4_SSM_CONV_HISTORY    3
#define QWEN4_PLE_MAX_NGRAM       8
#define QWEN4_PLE_CONV_HISTORY    9
#define QWEN4_PLE_ENGRAM_SETS     2048u
#define QWEN4_PLE_ENGRAM_WAYS     4u
#define QWEN4_SSM_COW_SLABS       40
#define QWEN4_MAX_INLINE_SNAPS    8
#define QWEN4_SSM_DELTA_FLOATS    (QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM * QWEN4_SSM_V_HEADS)

typedef struct qwen4_recurrent_state qwen4_recurrent_state;

/* Bounded 4-way set-associative Engram (PLE n-gram -> normed key + value) cache (~40 MiB). */
typedef struct {
    uint64_t stamp;
    int      valid;
    int      context[QWEN4_PLE_MAX_NGRAM];
    float    key_normed[QWEN4_HC_DIM];
    float    value[QWEN4_N_EMBD];
} ple_engram_entry;

typedef struct {
    float ple_conv_history[QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM];
    int   ple_prev_tokens[QWEN4_PLE_MAX_NGRAM - 1];
    int   ple_prev_count;
} qwen4_ple_snapshot;

/* Zero-copy CoW reference to an arena-managed 2 MiB delta_state slab (0 B memcpy!). */
typedef struct {
    float                  conv_history[QWEN4_SSM_CONV_HISTORY * QWEN4_SSM_CONV_CHANNELS];
    qwen4_recurrent_state *owner;
    int                    slab_idx;
} qwen4_ssm_snapshot;

/* ============================================================================
 * 2. Per-Layer Embedding / Engram (PLE, active on block 1 in Qwen4-35B-A3B)
 * ============================================================================ */
typedef struct {
    int enabled;
    int block_idx;
    const void  *table_iq4nl; /* per_layer_token_embd.weight [ple_head_dim, n_rows] */
    const void  *table_iq4nl_scale;
    uint32_t     table_type;
    size_t       table_row_bytes;
    size_t       table_rows;
    const void  *ple_key;     /* blk.1.ple_key.weight   [2048, 8192] */
    const void  *ple_value;   /* blk.1.ple_value.weight [2048, 2048] */
    uint32_t     ple_key_type;
    uint32_t     ple_value_type;
    const float *norm_key;    /* blk.1.ple_norm_key.weight   [2048, 4] F32 */
    const float *norm_query;  /* blk.1.ple_norm_query.weight [2048, 4] F32 */
    const float *norm_conv;   /* blk.1.ple_norm_conv.weight  [2048, 4] F32 */
    const uint16_t *conv1d;   /* blk.1.ple_conv1d.weight     [4, 8192] BF16 */
    float        rms_eps;
    int          ngram_size;
    int          heads_per_ngram;
    int          n_heads;
    int          head_dim;
    int          conv_kernel;
    int          eos_token_id;
    uint64_t     multipliers[32];
    uint64_t     head_offsets[128];
    uint64_t     head_vocab_sizes[128];
    ple_engram_entry *engram_cache; /* [engram_sets * QWEN4_PLE_ENGRAM_WAYS] */
    uint32_t     engram_sets;
    uint64_t     engram_clock;
    uint64_t     engram_hits;
    uint64_t     engram_misses;
    uint64_t     last_reclaim_misses;
    size_t       verify_cap;
    float       *verify_norm_hist; /* [verify_cap * QWEN4_HC_DIM] for matmul-free partial rollback */
    float       *owned_conv_t;     /* [4, QWEN4_HC_DIM] pre-transposed F32 ple_conv1d weights */
    gguf_file   *owned_ple_file;   /* optional --ple / QWEN4_PLE_PATH sidecar GGUF */
} ple_ctx;

int  ple_init(ple_ctx *ctx, const gguf_model_set *set, int block_idx);
int  ple_run(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state, float *streams);
int  ple_run_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
                float *streams, int snap_idx, qwen4_ple_snapshot *out_snap);
void ple_reclaim_external_pages(ple_ctx *ctx);
int  ple_run_multi_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
                      float *streams, int n_snaps, const int *snap_indices,
                      qwen4_ple_snapshot *const *out_snaps);
int  ple_run_tree2_ex(ple_ctx *ctx, const int tokens[3], void *conv_state,
                      float *streams, qwen4_ple_snapshot *out_snap0);
int  ple_fast_forward(const ple_ctx *ctx, void *conv_state,
                      const int *tokens_after_t0, size_t count);
void ple_prefetch_async(const ple_ctx *ctx, const int *tokens, size_t n_tokens,
                        const void *conv_state, int tree_fork);
void ple_engram_cache_clear(ple_ctx *ctx);
void ple_cleanup(ple_ctx *ctx);

/* ============================================================================
 * 3. Recurrent Gated Delta-Net Mixer (30 blocks: (block_idx + 1) % 4 != 0)
 * ============================================================================ */
typedef struct ssm_ctx {
    int block_idx;
    gpu_input_panel gpu_input;
    const void  *qkv_gate_weight;   /* blk.N.attn_qkv_gate.weight  [2048, 12288] */
    uint32_t     qkv_gate_type;
    const float *conv1d_weight;     /* blk.N.ssm_conv1d.weight     [4, 8192] F32 */
    const float *ssm_a;             /* blk.N.ssm_a                 [32] F32 */
    const void  *beta_alpha_weight; /* blk.N.ssm_beta_alpha.weight [2048, 64] BF16 */
    const float *dt_bias;           /* blk.N.ssm_dt.bias           [32] F32 */
    const float *norm_weight;       /* blk.N.ssm_norm.weight       [128] F32 */
    const void  *out_weight;        /* blk.N.ssm_out.weight        [4096, 2048] */
    uint32_t     out_type;
    float        rms_eps;
    size_t       verify_cap;
    size_t       verify_len;
    float       *verify_qkv;        /* [verify_cap * 8192] */
    float       *verify_conv;       /* [verify_cap * 8192] */
    float       *verify_gates;      /* [verify_cap * 32] */
    float       *verify_betas;      /* [verify_cap * 32] */
    float       *owned_conv_t;      /* [4, 8192] pre-transposed ssm_conv1d weights for SIMD */
    uint8_t     *owned_ba_q8;       /* optional --compact-hc Q8_0 [64, 2048] */
    struct prefill_ctx *npu;
} ssm_ctx;

struct qwen4_recurrent_state {
    float   *slabs[QWEN4_SSM_COW_SLABS]; /* lazily allocated 2 MiB CoW delta_state slabs */
    uint32_t refcnt[QWEN4_SSM_COW_SLABS];
    int      active_slab;
    float    conv_history[QWEN4_SSM_CONV_HISTORY * QWEN4_SSM_CONV_CHANNELS];
    float    ple_conv_history[QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM];
    int      ple_prev_tokens[QWEN4_PLE_MAX_NGRAM - 1];
    int      ple_prev_count;
};

void *qwen4_recurrent_state_create(void);
void  qwen4_recurrent_state_reset(void *state_cache);
void  qwen4_recurrent_state_free(void *state_cache);
void  ssm_cow_snap_retain(qwen4_recurrent_state *st, qwen4_ssm_snapshot *snap);
void  ssm_cow_snap_release(qwen4_ssm_snapshot *snap);
int   ssm_cow_restore_from_snap(qwen4_recurrent_state *st, const qwen4_ssm_snapshot *snap);

int  ssm_init(ssm_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps);
int  ssm_run(ssm_ctx *ctx, const float *input, float *output, void *state_cache, int seq_len);
int  ssm_run_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                int seq_len, int snap_idx, qwen4_ssm_snapshot *out_snap);
int  ssm_run_verify(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                    int seq_len, int tree_fork, qwen4_ssm_snapshot *snap);
int  ssm_run_multi_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                      int seq_len, int n_snaps, const int *snap_indices,
                      qwen4_ssm_snapshot *const *out_snaps);
/* Prompt-prefill variant: the only entry point that may use opt-in GPU mixers. */
void ssm_profile_reset(void);
void ssm_profile_report(int seq_len, double total_ms);

int  ssm_run_prefill_multi_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                              int seq_len, int n_snaps, const int *snap_indices,
                              qwen4_ssm_snapshot *const *out_snaps);
int  ssm_run_tree2_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                      qwen4_ssm_snapshot *out_snap0);
int  ssm_fast_forward(const ssm_ctx *ctx, void *state_cache, int count);
void ssm_cleanup(ssm_ctx *ctx);

/* ============================================================================
 * 4. Causal Gated QSA + Indexer Mixer (10 blocks: 3, 7, 11, ..., 39)
 * ============================================================================ */
typedef struct attention_ctx {
    int block_idx;
    gpu_input_panel gpu_input;
    const void  *q_weight;      /* blk.N.attn_q.weight      [2048, 8192] (interleaved q|gate) */
    const void  *k_weight;      /* blk.N.attn_k.weight      [2048, 512] */
    const void  *v_weight;      /* blk.N.attn_v.weight      [2048, 512] */
    uint32_t     q_type;
    uint32_t     k_type;
    uint32_t     v_type;
    const float *q_norm;        /* blk.N.attn_q_norm.weight [256] F32 */
    const float *k_norm;        /* blk.N.attn_k_norm.weight [256] F32 */
    const void  *output_weight; /* blk.N.attn_output.weight [4096, 2048] */
    uint32_t     output_type;
    const void  *idx_q_proj;    /* blk.N.indexer.q_proj.weight */
    const void  *idx_k_proj;    /* blk.N.indexer.k_proj.weight */
    const float *idx_q_norm;    /* blk.N.indexer.q_norm.weight */
    const float *idx_k_norm;    /* blk.N.indexer.k_norm.weight */
    uint8_t     *owned_idx_q_q8;/* optional --compact-hc Q8_0 [512, 2048] */
    uint8_t     *owned_idx_k_q8;/* optional --compact-hc Q8_0 [128, 2048] */
    float        rms_eps;
    float        rope_base;
    double       rope_inv_freq[32];
    uint32_t     rope_sections[4];
    int          indexer_top_k;
    int          indexer_heads;
    int          indexer_dim;
    int          indexer_kpool;
    struct prefill_ctx *npu;

    /* Persistent scratch buffers (zero heap allocations during decode & MTP!) */
    size_t   scratch_seq_cap;
    float   *scratch_qfull;
    float   *scratch_knew;
    float   *scratch_vnew;
    float   *scratch_iq;
    float   *scratch_ik;
    float   *scratch_attnflat;
    float   *scratch_part_acc;
    int      scratch_pnth;
    float   *scratch_pscores;
} attention_ctx;

#define QWEN4_ATTN_Q_HEADS        16
#define QWEN4_ATTN_KV_HEADS       2
#define QWEN4_ATTN_HEAD_DIM       256
#define QWEN4_ATTN_KV_WIDTH       (QWEN4_ATTN_KV_HEADS * QWEN4_ATTN_HEAD_DIM)
#define QWEN4_INDEXER_DIM         128
#define QWEN4_INDEXER_HEADS       4
#define QWEN4_INDEXER_Q_WIDTH     (QWEN4_INDEXER_HEADS * QWEN4_INDEXER_DIM)
#define QWEN4_DEFAULT_CONTEXT     32768
#define QWEN4_ROPE_DIM            64

typedef struct {
    size_t    capacity;
    size_t    n_tokens;
    size_t    max_touched;
    uint16_t *k;            /* [capacity, 2, 256] IEEE FP16 (halves KV RAM & scattered DRAM gathers!) */
    uint16_t *v;            /* [capacity, 2, 256] IEEE FP16 */
    float    *index_raw;    /* [capacity, 128] */
    float    *index_pooled; /* [pool_capacity, 128] */
    int32_t  *mrope_pos;    /* [capacity * 3] optional (pt, ph, pw) 3D IMRoPE coordinates */
    size_t    mrope_end;    /* exclusive end KV index of explicitly assigned 3D IMRoPE slots */
    int32_t   rope_delta;   /* 1D RoPE offset (sum of max(nx,ny) - nx*ny across prior image spans) */
    int       used_mmap;    /* 1 when k/v/index_raw/index_pooled are demand-paged mmap regions */
} qwen4_attention_state;

void *qwen4_attention_state_create(size_t capacity);
void  qwen4_attention_state_reset(void *cache);
int   qwen4_attention_state_truncate(void *cache, size_t new_n_tokens);
int   qwen4_attention_set_mrope_span(void *cache, int kv_start, int nx, int ny);
void  qwen4_attention_clear_mrope_from(void *cache, size_t from_pos);
void  qwen4_attention_state_free(void *cache);

int  attention_init(attention_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps);
int  attention_run_verify(attention_ctx *ctx, const float *input, float *output,
                          void *kv_cache, int pos_offset, int seq_len, int tree_fork);
int  attention_run(attention_ctx *ctx, const float *input, float *output,
                   void *kv_cache, int pos_offset, int seq_len);
/* Prompt-prefill variant: the only entry point that may use opt-in GPU sparse attention. */
int  attention_run_prefill(attention_ctx *ctx, const float *input, float *output,
                           void *kv_cache, int pos_offset, int seq_len);
int  attention_run_tree2(attention_ctx *ctx, const float *input, float *output,
                         void *kv_cache, int pos_offset);
int  attention_commit_tree2_branch2(const attention_ctx *ctx, void *kv_cache, int pos_t0);
int  attention_populate_kv(attention_ctx *ctx, const float *input,
                           void *kv_cache, int pos_offset, int seq_len);
void attention_cleanup(attention_ctx *ctx);

/* ============================================================================
 * 5. Top-8 Softmax Expert Router
 * ============================================================================ */
typedef struct {
    const float *gate_inp_weight;  /* [2048, 256] F32 */
    int          block_idx;
    int          num_experts;      /* 256 */
    int          top_k;            /* 8 */
    float        weights_scale;    /* model expert_weights_scale (default 1.0f) */
} expert_router_ctx;

int  expert_router_init(expert_router_ctx *ctx, const float *gate_inp_f32,
                        int block_idx, float weights_scale);
int  expert_router_select_rows(const expert_router_ctx *ctx, const float *input, size_t n_rows,
                               float *scores, int *selected_indices, float *selected_weights);
int  expert_router_select(const expert_router_ctx *ctx, const float *input,
                          float *scores, int *selected_indices, float *selected_weights);
int  expert_router_aggregate_rows(const expert_router_ctx *ctx, const float *const *expert_outputs,
                                  const float *weights, size_t n_rows, float *output);
void expert_router_cleanup(expert_router_ctx *ctx);

/* ============================================================================
 * 6. Sigmoid-Gated Shared Expert (Q8_0 SwiGLU + F32 scalar gate)
 * ============================================================================ */
typedef struct shared_expert_ctx {
    const uint8_t *gate_weight;      /* [2048, 512] Q8_0 */
    const uint8_t *up_weight;        /* [2048, 512] Q8_0 */
    const uint8_t *down_weight;      /* [512, 2048] Q8_0 */
    const float   *gate_inp_weight;  /* [2048] F32 -> sigmoid(dot(x, gate_inp)) */
    int            block_idx;
} shared_expert_ctx;

int  shared_expert_init_set(shared_expert_ctx *ctx, const gguf_model_set *set, int block_idx);
int  shared_expert_run_rows(const shared_expert_ctx *ctx, const float *input,
                            size_t n_rows, float *output);
int  shared_expert_run(const shared_expert_ctx *ctx, const float *input, float *output);
void shared_expert_cleanup(shared_expert_ctx *ctx);

/* ============================================================================
 * 7. Bounded Routed Expert Projection Cache (CPU F32 dequantized panels)
 * ============================================================================ */
enum {
    EXPERT_COMP_GATE = 0,  /* Q2_K [2048, 512] = 344064 B -> 4 MiB F32 */
    EXPERT_COMP_UP   = 1,  /* Q2_K [2048, 512] = 344064 B -> 4 MiB F32 */
    EXPERT_COMP_DOWN = 2,  /* Q4_K [512, 2048] = 589824 B -> 4 MiB F32 */
};

typedef struct {
    int      block_idx;
    int      expert_id;
    int      component;
    uint32_t tensor_type;
    uint64_t last_access;
    uint32_t access_count;
    int      is_hot;
    int      pin_count;     /* >0 while actively referenced; never evicted */
    float   *data_ptr;
    size_t   data_bytes;
    size_t   num_elements;
    int      borrowed;       /* 1 when data_ptr is an mmap-backed source, not heap-owned */
    int32_t  lru_prev;
    int32_t  lru_next;
    int8_t   lru_kind;       /* 0 = unlinked, 1 = cold list, 2 = hot list */
    uint8_t  raw_decode_seen; /* diagnostic: touched by profiled ordinary decode */
    uint8_t  raw_guard;       /* diagnostic: member of current scan-start set */
} cached_expert_t;

/* Counts raw pointer-metadata operations, not weight loads or page residency. */
typedef struct {
    uint64_t hits, misses, admissions, evictions, bypasses;
    size_t protected_before, protected_after, entries_before, entries_after;
    size_t logical_bytes_before, logical_bytes_after;
} expert_raw_report;

#define QWEN4_EXPERT_KEY_SPACE (QWEN4_N_BLOCKS * QWEN4_N_EXPERTS * 3)

typedef struct qwen4_expert_cache {
    size_t           max_entries;
    size_t           max_bytes;
    size_t           num_cached;
    size_t           used_bytes;
    uint64_t         access_counter;
    cached_expert_t *entries;
    int32_t         *slot_index;    /* [QWEN4_EXPERT_KEY_SPACE] -> index in entries or -1 */
    uintptr_t       *ptr_keys;      /* [ptr_cap] open-addressed data_ptr -> slot map */
    int32_t         *ptr_vals;      /* [ptr_cap] */
    size_t           ptr_cap;
    int32_t          cold_head;
    int32_t          cold_tail;
    int32_t          hot_head;
    int32_t          hot_tail;
    uint64_t         cache_hits;
    uint64_t         cache_misses;
    uint64_t         evictions;
    /* Owned dequantization only; raw pointer metadata hits do not imply I/O savings. */
    uint64_t         materializations;
    uint64_t         materialized_bytes;
    uint64_t         materialized_hits;
    uint64_t         timed_materializations;
    double           materialize_ms;
    int              measure_materialize; /* opt-in CLOCK_MONOTONIC instrumentation */
    int              raw_profile_active;
    int              raw_profile_scan;
    expert_raw_report raw_report;
} expert_cache_t;

int          expert_cache_init(expert_cache_t *cache, size_t max_entries, size_t max_bytes);
const float *expert_cache_acquire(expert_cache_t *cache, int block_idx, int expert_id,
                                  int component, const uint8_t *source_data,
                                  size_t source_size, uint32_t tensor_type);
const uint8_t *expert_cache_acquire_raw(expert_cache_t *cache, int block_idx, int expert_id,
                                        int component, const uint8_t *source_data,
                                        size_t source_size, uint32_t tensor_type);
/* Validated borrowed source without cache admission or pin ownership. */
const uint8_t *expert_cache_borrow_raw(const expert_cache_t *cache, int block_idx, int expert_id,
                                       int component, const uint8_t *source_data,
                                       size_t source_size, uint32_t tensor_type);
/* Same production acquire selector for normal and bypass paths. */
const uint8_t *expert_cache_acquire_raw_mode(expert_cache_t *cache, int bypass,
                                            int block_idx, int expert_id, int component,
                                            const uint8_t *source_data, size_t source_size,
                                            uint32_t tensor_type);
/* Optional externally serialized pass boundaries. Scan-start protection means
 * raw hot entries touched in a profiled ordinary decode since their admission.
 * Begin/end never change admission or pin ownership. */
int expert_raw_profile_begin(expert_cache_t *cache, int scan);
int expert_raw_profile_end(expert_cache_t *cache, expert_raw_report *report);
int          expert_cache_release(expert_cache_t *cache, const void *data_ptr);
int          expert_cache_release_key(expert_cache_t *cache, int block_idx, int expert_id, int component);
size_t       expert_cache_evict_lru(expert_cache_t *cache);
void         expert_cache_print_stats(const expert_cache_t *cache);
void         expert_cache_cleanup(expert_cache_t *cache);

/* Experimental owned-F32 cost-aware admission policy (#4). Use an exclusively
 * owned, initially empty cache; never mix with raw/legacy acquisition. Access
 * is externally serialized and source spans must remain immutable. */
typedef uint64_t (*expert_cost_clock_fn)(void *ctx);
typedef struct expert_cost_history expert_cost_history;
typedef struct {
    expert_cache_t *cache;
    expert_cost_history *history;
    uint64_t min_materialize_ns;
    uint32_t min_uses; /* observed non-scan successful materializations, >= 2 */
    expert_cost_clock_fn clock;
    void *clock_ctx;
    uint64_t materializations, materialize_ns, admissions, transients, hits;
} expert_cost_policy;
typedef struct {
    const float *data;
    int cached; /* 1: cache pin, 0: caller-owned transient allocation */
} expert_cost_result;

int expert_cost_init(expert_cost_policy *p, expert_cache_t *cache,
                     uint64_t min_materialize_ns, uint32_t min_uses,
                     expert_cost_clock_fn clock, void *clock_ctx);
int expert_cost_acquire(expert_cost_policy *p, int block_idx, int expert_id,
                        int component, const uint8_t *source, size_t source_size,
                        uint32_t tensor_type, int scan, expert_cost_result *result);
int expert_cost_release(expert_cost_policy *p, expert_cost_result *result);
void expert_cost_cleanup(expert_cost_policy *p);

#endif /* ZHOUYI_LAYERS_H */
