#ifndef ZHOUYI_NPU_PREFILL_H
#define ZHOUYI_NPU_PREFILL_H

/*
 * Consolidated Zhouyi NPU prefill & multi-row offload engine (100% pure C).
 *
 * Operators executed on `/dev/aipu` (12 active TECs + 1 barrier task, 4/4/4/1):
 *   1. Native 2-bit GGUF Q2_K (`ZHOUYI_KERN_Q2K`) for routed `gate` & `up`
 *      (`[2048 -> 512]`, `540,672 B` per expert — 3.88x smaller than FP16).
 *   2. Pinned 4-bit GGUF Q4_K (`q4m`) for routed `down` (`[512 -> 2048]`,
 *      `660,480 B` per expert, `assets/q4m_24x512x2048`).
 *   3. Resident dense GGUF Q8_0 (`ZHOUYI_KERN_Q8F`) for prefill & wide verify
 *      (`30x attn_qkv_gate [2048->12288]`, `10x attn_q [2048->8192]`,
 *       `30x ssm_out [4096->2048]`, `10x attn_output [4096->2048]`).
 *   4. Persistent worker `pthread` for true concurrent NPU + CPU execution
 *      (NPU crunches dense Q8_0 / >=12-row MoE tiles while CPU runs
 *       beta_alpha, K/V/indexer, shared expert, and sparse remainders).
 */

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "zhouyi.h"
#include "zhouyi_tec.h"
#include "route_policy.h"

#define NPU_Q4M_NTASKS         13u
#define NPU_Q4M_ACTIVE_TASKS   12u
#define NPU_Q4M_NGROUPS        4u
#define NPU_Q4M_STACK_BYTES    (8u * 1024u)
#define NPU_Q4M_PARAM_BYTES    (4u * 1024u)
#define NPU_Q4M_PRIV_BYTES     (4u * 1024u)
#define NPU_Q4M_DEFAULT_ASSETS "assets/q4m_24x512x2048"
#define NPU_F16_DEFAULT_ASSETS "assets/gemm_f16_24x2048x512"

/* Validated 24-row x 4-expert Q4_K down-projection logical buffer sizes */
#define NPU_Q4M_DOWN_ROWS      24u
#define NPU_Q4M_DOWN_HEADS     4u
#define NPU_Q4M_DOWN_K         512u
#define NPU_Q4M_DOWN_N         2048u
#define NPU_Q4M_DOWN_NS        3u
#define NPU_Q4M_DOWN_A_BYTES   98304u    /* 4 heads * 4 slices * 6144 B */
#define NPU_Q4M_DOWN_B_BYTES   2641920u  /* 4 heads * 43 groups * 15360 B */
#define NPU_Q4M_DOWN_C_BYTES   792576u   /* 4 heads * 43 groups * 4608 B */

/* Legacy FP16 constants retained for offline plan test compatibility */
#define NPU_F16_ROWS            24u
#define NPU_F16_HEADS           4u
#define NPU_F16_K               2048u
#define NPU_F16_N               512u
#define NPU_F16_NS              3u
#define NPU_F16_NGROUPS         11u
#define NPU_F16_A_BYTES         393216u
#define NPU_F16_B_BYTES         8650752u
#define NPU_F16_C_BYTES         202752u

/* Native 2-bit Q2_K gate/up logical buffer sizes (3.88x smaller than FP16!) */
#define NPU_Q2K_EXPERT_BYTES    540672u  /* 11 groups * 16 slices * 3072 B */
#define NPU_Q2K_B_BYTES         (4u * NPU_Q2K_EXPERT_BYTES) /* 2,162,688 B */

/* Resident dense Q8_0 (q8f) prefill constants (dynamic nrb = 2..28 -> up to 336 rows/launch!) */
#define NPU_DENSE_SLOTS         384u     /* ID table capacity, not the number of reachable residents */
#define NPU_DENSE_MAX_NRB       28u      /* 28 * 12 = 336 rows per single hardware launch! */
#define NPU_DENSE_MAX_ROWS      (NPU_DENSE_MAX_NRB * 12u)
#define NPU_DENSE_MAX_K         8192u
#define NPU_DENSE_MAX_N         12288u
#define NPU_DENSE_MAX_NGROUPS   256u     /* 12288 / 48 */
#define NPU_DENSE_A_BYTES       (64u * NPU_DENSE_MAX_NRB * 3072u) /* 5,505,024 B (5.25 MiB) */
#define NPU_DENSE_C_BYTES       (NPU_DENSE_MAX_NGROUPS * NPU_DENSE_MAX_NRB * 2304u) /* 16,515,072 B */
#define NPU_DENSE_MIN_ROWS      16u
#define NPU_DENSE_COLD_MIN_ROWS 64u
#define NPU_DENSE_MIN_N         256u
#define NPU_MOE_MIN_BATCH_ROWS  16u
#define NPU_MOE_COLD_MIN_ROWS   64u
#define NPU_MOE_MIN_TILE_ROWS   12u

/* Zero-copy ASID0 routed expert bundle layout (gate_q2k + up_q2k + down_q4k, 4 KB aligned) */
#define NPU_BUNDLE_GATE_OFF     0u
#define NPU_BUNDLE_UP_OFF       540672u
#define NPU_BUNDLE_DOWN_OFF     1081344u
#define NPU_BUNDLE_RAW_BYTES    (540672u + 540672u + 660480u) /* 1,741,824 B */
#define NPU_BUNDLE_STRIDE       1744896u                      /* 4096-aligned (1.664 MiB) */
#define NPU_ARENA_MAX_BUNDLES   720u                          /* ~1.17 GiB in ASID0 */
#define NPU_ARENA_PER_LAYER     18u                           /* 40 layers * 18 = 720 bundles */
#define NPU_ARENA_HASH_SIZE     2048u

typedef struct {
    uint32_t words[NPU_Q4M_NTASKS][9];
    uint32_t group_widths[NPU_Q4M_NGROUPS];
    uint32_t group_deps[NPU_Q4M_NGROUPS];
    size_t   a_need_bytes;
    size_t   b_need_bytes;
    size_t   c_need_bytes;
} npu_q4m_plan;

int npu_build_q4m_down_plan(npu_q4m_plan *plan,
                            uint32_t a_base, size_t a_cap,
                            uint32_t b_base, size_t b_cap,
                            uint32_t c_base, size_t c_cap,
                            uint32_t desc_addr);
int npu_build_f16_gu_plan(npu_q4m_plan *plan,
                          uint32_t a_base, size_t a_cap,
                          uint32_t b_base, size_t b_cap,
                          uint32_t c_base, size_t c_cap,
                          uint32_t desc_addr);
int npu_build_q2k_gu_plan(npu_q4m_plan *plan,
                          uint32_t a_base, size_t a_cap,
                          uint32_t b_base, size_t b_cap,
                          uint32_t c_base, size_t c_cap,
                          uint32_t desc_addr);
int npu_build_q8f_dense_plan(npu_q4m_plan *plan,
                             size_t N, size_t K, uint32_t nrb,
                             uint32_t a_base, size_t a_cap,
                             uint32_t b_base, size_t b_cap,
                             uint32_t c_base, size_t c_cap,
                             uint32_t desc_addr);

typedef struct {
    zhouyi_dev *dev;
    zhouyi_buf stacks[NPU_Q4M_NTASKS];
    zhouyi_buf params[NPU_Q4M_NTASKS];
    zhouyi_buf privs[NPU_Q4M_NTASKS];
    zhouyi_buf tcbs;
    zhouyi_buf text_buf;
    zhouyi_buf cnst_buf;
    zhouyi_buf desc_buf;
    int        kernel_loaded;
} npu_job_ctx;

int  npu_job_init(npu_job_ctx *ctx, zhouyi_dev *dev);
void npu_job_cleanup(npu_job_ctx *ctx);
int  npu_job_load_pinned_q4m(npu_job_ctx *ctx, const char *asset_dir);
int  npu_job_load_generated(npu_job_ctx *ctx, zhouyi_kern_kind kind);

int npu_job_run_q4m_down(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf);
int npu_job_run_f16_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf);
int npu_job_run_q2k_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf);

/* Keyed (layer, expert, component) panel cache with O(1) hash table */
typedef struct {
    int      layer_idx;
    int      expert_id;
    int      component; /* 0=gate Q2_K, 1=up Q2_K, 2=down Q4_K */
    uint64_t last_access;
    uint8_t *bytes;
    size_t   nbytes;
} prefill_panel_entry;

#define PREFILL_PANEL_CACHE_ENTRIES 1024u
#define PREFILL_PANEL_HASH_SIZE     2048u
#define PREFILL_PANEL_CACHE_BYTES   (512ULL * 1024ULL * 1024ULL)
#define NPU_DENSE_DEFAULT_BUDGET    (1792ULL * 1024ULL * 1024ULL)

typedef struct {
    int   expert_id;
    int   arena_slot; /* >= 0: zero-copy ASID0 bundle slot; < 0: stage via b_gu_buf/b_down_buf */
    int   count;
    int   rows[24];
    float weights[24];
} npu_moe_tile;

typedef struct {
    int layer_idx;
    int expert_id;
    int valid;
} npu_bundle_meta;

typedef struct prefill_ctx prefill_ctx;

struct prefill_ctx {
    zhouyi_dev *dev;
    npu_job_ctx job;       /* pinned 4-bit q4m down kernel */
    npu_job_ctx gu_job;    /* pure-C native 2-bit q2k gate/up kernel */
    npu_job_ctx dense_job; /* pure-C native q8f dense Q8_0 kernel */

    /* Device buffers for 2-bit Q2_K 2048->512 gate/up operator */
    zhouyi_buf a_gu_buf;
    zhouyi_buf b_gu_buf;
    zhouyi_buf c_gu_buf;

    /* Device buffers for 4-bit Q4_K 512->2048 down operator */
    zhouyi_buf a_buf;
    zhouyi_buf b_down_buf;
    zhouyi_buf c_buf;

    /* Zero-copy ASID0 arena holding up to `arena_cap_bundles` complete (gate, up, down) experts */
    zhouyi_buf      expert_arena_buf;
    uint32_t        expert_arena_base;
    size_t          arena_cap_bundles;
    size_t          arena_used_bundles;
    int             arena_alloc_failed;
    uint16_t        arena_layer_used[40];
    npu_bundle_meta arena_meta[NPU_ARENA_MAX_BUNDLES];
    int             arena_hash[NPU_ARENA_HASH_SIZE]; /* -1 empty, >=0 bundle slot */
    uint8_t        *bundle_stage_scratch;

    /* Device buffers + lazy resident weight slots for dense Q8_0 prefill */
    zhouyi_buf a_dense_buf;
    zhouyi_buf c_dense_buf;
    zhouyi_buf dense_q8_bufs[NPU_DENSE_SLOTS];
    uint8_t    dense_q8_failed[NPU_DENSE_SLOTS];
    size_t     dense_q8_bytes;
    size_t     dense_q8_budget;

    /* Reusable host staging scratch (zero intermediate c_host_scratch / gu_inputs memcpy!) */
    float     *gate_out_scratch;
    float     *up_out_scratch;
    float     *act_scratch;
    float     *down_out_scratch;
    float     *dense_a_scratch;

    int layer_idx;
    int ready;
    uint64_t completed_jobs;
    uint64_t completed_gate_jobs;
    uint64_t completed_up_jobs;
    uint64_t completed_down_jobs;
    uint64_t completed_dense_jobs;
    uint64_t routed_npu_rows;
    uint64_t routed_cpu_rows;

    prefill_panel_entry panels[PREFILL_PANEL_CACHE_ENTRIES];
    int      panel_hash[PREFILL_PANEL_HASH_SIZE]; /* -1 empty, -2 tombstone, >=0 slot */
    uint64_t panel_access;
    size_t   panel_bytes;

    /* Persistent async worker pthread for NPU/CPU concurrent overlap */
    pthread_t       worker_thread;
    pthread_mutex_t worker_mu;
    pthread_cond_t  worker_cv_req;
    pthread_cond_t  worker_cv_done;
    int             worker_alive;
    int             worker_stop;
    int             worker_cmd; /* worker_mu-protected: idle, preparing, dispatched or unread result */
    int             worker_rc;
    double          route_done_ms;
    cix_route_policy route_policy[3];

    /* Async job arguments */
    int             async_slot_id;
    const float    *async_A;
    const uint8_t  *async_B_q8;
    float          *async_C;
    size_t          async_M, async_N, async_K;

    int                 async_layer_idx;
    const float        *async_moe_in;
    size_t              async_moe_rows;
    const npu_moe_tile *async_tiles;
    size_t              async_n_tiles;
    const uint8_t      *async_gate_q2k;
    const uint8_t      *async_up_q2k;
    const uint8_t      *async_down_q4k;
    float              *async_moe_accum;
};

int  prefill_init(prefill_ctx *ctx, zhouyi_dev *dev, int layer_idx, const char *asset_dir);
void prefill_cleanup(prefill_ctx *ctx);

int prefill_stage_down_experts(prefill_ctx *ctx, const uint8_t *down_exps_q4k,
                               size_t down_exps_bytes, const int expert_ids[4]);

/* Exact 24-row mixed 2-bit Q2_K + 4-bit Q4_K NPU routed MoE (`make hw-prefill`). */
int prefill_run_routed_moe(prefill_ctx *ctx,
                           const float *input, size_t n_rows,
                           const int *selected_ids, const float *selected_weights,
                           const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                           const uint8_t *down_exps_q4k, float *routed_output);

/* Lookup or admit a complete (gate_q2k, up_q2k, down_q4k) expert bundle into the
 * zero-copy ASID0 arena. Returns slot >= 0 if resident, or -1 once arena budget is full
 * (never evicts/thrashes; caller leaves -1 experts on CPU SVE2 MUL_MAT_ID). */
int prefill_ensure_expert_bundle(prefill_ctx *ctx, int layer_idx, int expert_id,
                                 const uint8_t *gate_exps_q2k,
                                 const uint8_t *up_exps_q2k,
                                 const uint8_t *down_exps_q4k,
                                 int allow_cold_pack);

/* Execute an array of <=24-row routed tiles (using Q8_K->FP16 activation matching)
 * synchronously or via the persistent async worker pthread. */
int prefill_run_routed_tiles(prefill_ctx *ctx, int layer_idx,
                             const float *input, size_t n_rows,
                             const npu_moe_tile *tiles, size_t n_tiles,
                             const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                             const uint8_t *down_exps_q4k, float *routed_accum);

/* Async submit reserves the single slot through result consumption. A successful
 * submit must be followed by exactly one matching wait; concurrent submits return
 * EBUSY. Callers serialize context lifetime and other synchronous device users. */
int prefill_submit_routed_tiles_async(prefill_ctx *ctx, int layer_idx,
                                      const float *input, size_t n_rows,
                                      const npu_moe_tile *tiles, size_t n_tiles,
                                      const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                                      const uint8_t *down_exps_q4k, float *routed_accum);

/* Resident dense Q8_0 (`q8f`) NPU execution (synchronous & async worker overlap). */
int npu_run_dense_q8_0(prefill_ctx *ctx, int slot_id,
                       const float *A, const uint8_t *B_q8, float *C,
                       size_t M, size_t N, size_t K);
int npu_submit_dense_q8_0_async(prefill_ctx *ctx, int slot_id,
                                const float *A, const uint8_t *B_q8, float *C,
                                size_t M, size_t N, size_t K);
int npu_wait_async(prefill_ctx *ctx);

#endif /* ZHOUYI_NPU_PREFILL_H */
