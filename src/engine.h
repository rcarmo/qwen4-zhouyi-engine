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
#include "npu_prefill.h"

#define QWEN4_VOCAB_SIZE          248320
#define QWEN4_DEFAULT_RMS_EPS     1e-6f
/* Decode cache: packed Q2_K/Q4_K panels for 40 blocks x 8 active experts x 3 projections
 * (960 panels, ~1.22 GiB). Retain a bounded 8 GiB window for multi-token continuation hot sets
 * while leaving >26 GiB host headroom for mmap/model and NPU backing on this 62 GiB host. */
#define QWEN4_DEFAULT_CACHE_SLOTS 7000u
#define QWEN4_DEFAULT_CACHE_BYTES (8192ULL * 1024ULL * 1024ULL)

typedef struct {
    int               is_qsa;  /* 1 on blocks 3,7,...,39; 0 on recurrent blocks */
    ple_ctx           ple;
    hc_ctx            hc_attn;
    hc_ctx            hc_ffn;
    attention_ctx     qsa;
    ssm_ctx           ssm;
    expert_router_ctx router;
    shared_expert_ctx shared_expert;

    const uint8_t *gate_exps;  /* [2048, 512, 256] Q2_K (344064 B / expert) */
    const uint8_t *up_exps;    /* [2048, 512, 256] Q2_K (344064 B / expert) */
    const uint8_t *down_exps;  /* [512, 2048, 256] Q4_K (589824 B / expert) */
} qwen4_block_ctx;

typedef struct {
    int   num_blocks;        /* 40 */
    int   hidden_dim;        /* 2048 */
    int   intermediate_dim;  /* 512 */
    int   vocab_size;        /* 248320 */
    int   num_experts;       /* 256 */
    float rms_eps;
    float expert_weights_scale;
    int   pos;               /* Current sequence position for stateful decode */

    const uint8_t *token_embd_weight; /* [2048, 248320] Q8_0 (2176 B / row) */
    const uint8_t *output_weight;     /* [2048, 248320] Q8_0 */
    hc_ctx         output_hc;

    qwen4_block_ctx blocks[QWEN4_N_BLOCKS];
    expert_cache_t  expert_cache;

    /* TODO(C1): Allocate persistent recurrent (conv + [128,128,32] delta-net), PLE conv,
     * and QSA KV + k-pool indexer caches with explicit sequence reset and context bounds. */
    void *kv_cache[QWEN4_N_BLOCKS];
    void *ssm_state[QWEN4_N_BLOCKS];

    /* Optional Zhouyi NPU handle for prefill offload (NULL or quarantined -> CPU fallback) */
    zhouyi_dev  *npu_dev;
    prefill_ctx *npu_prefill;
} forward_pass_ctx;

int  forward_pass_init(forward_pass_ctx *ctx, const gguf_model_set *set,
                       size_t cache_slots, size_t cache_bytes);
void forward_pass_reset(forward_pass_ctx *ctx);
void forward_pass_cleanup(forward_pass_ctx *ctx);

/* Production helpers exposed for deterministic offline unit/integration testing in check_cpu */
int engine_embed_token(const forward_pass_ctx *ctx, int token_id, float *out_embd_2048);
int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out);

/* Full 40-block forward pass -> writes `vocab_size` (248,320) finite logits for the final token. */
int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits);

#endif /* ZHOUYI_ENGINE_H */
