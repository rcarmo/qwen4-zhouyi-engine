#ifndef ZHOUYI_NPU_PREFILL_H
#define ZHOUYI_NPU_PREFILL_H

/*
 * Consolidated Zhouyi NPU prefill job planner and operator context.
 *
 * Replaces fragmented `src/runtime/npu_job.{h,c}` and `src/runtime/prefill.{h,c}`.
 * Pinned q4m kernel assets live in `assets/q4m_24x512x2048/{blob.bin,desc.bin}`
 * (no dependency on `/tmp/llama-cpp/runs/...`).
 */

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "zhouyi.h"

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

#define NPU_F16_ROWS            24u
#define NPU_F16_HEADS           4u
#define NPU_F16_K               2048u
#define NPU_F16_N               512u
#define NPU_F16_NS              3u
#define NPU_F16_NGROUPS         11u
#define NPU_F16_A_BYTES         393216u
#define NPU_F16_B_BYTES         8650752u
#define NPU_F16_C_BYTES         202752u

typedef struct {
    uint32_t words[NPU_Q4M_NTASKS][9];
    uint32_t group_widths[NPU_Q4M_NGROUPS];
    uint32_t group_deps[NPU_Q4M_NGROUPS];
    size_t   a_need_bytes;
    size_t   b_need_bytes;
    size_t   c_need_bytes;
} npu_q4m_plan;

/* Pure offline planner: builds all 13 x 9 task parameter words and 4/4/4/1 topology
 * for a 24-row x 4-expert q4m GEMM (verifiable offline against M2 param0..12.bin). */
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

/* Load pinned `<II` v3 blob (`blob.bin`) + DMA descriptor (`desc.bin`) from `asset_dir`. */
int npu_job_load_pinned_q4m(npu_job_ctx *ctx, const char *asset_dir);

/* Validate ranges, write 13 task param buffers, build 4/4/4/1 TCB chain, submit 64-bit PA, wait. */
int npu_job_run_q4m_down(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf);
int npu_job_run_f16_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf);

typedef struct {
    int expert_id;
    int component; /* 0=gate Q2_K, 1=up Q2_K, 2=down Q4_K */
    uint64_t last_access;
    uint8_t *bytes;
    size_t nbytes;
} prefill_panel_entry;

#define PREFILL_PANEL_CACHE_ENTRIES 64u
#define PREFILL_PANEL_CACHE_BYTES   (256u * 1024u * 1024u)

typedef struct {
    zhouyi_dev *dev;
    npu_job_ctx job;
    npu_job_ctx gu_job;

    /* Device buffers for the validated FP16 2048->512 gate/up operator */
    zhouyi_buf a_gu_buf;
    zhouyi_buf b_gu_buf;
    zhouyi_buf c_gu_buf;

    /* Device buffers for the validated 24-row x 4-expert Q4_K down operator */
    zhouyi_buf a_buf;
    zhouyi_buf b_down_buf;
    zhouyi_buf c_buf;

    int layer_idx;
    int ready;
    uint64_t completed_jobs;
    uint64_t completed_gate_jobs;
    uint64_t completed_up_jobs;
    uint64_t completed_down_jobs;

    prefill_panel_entry panels[PREFILL_PANEL_CACHE_ENTRIES];
    uint64_t panel_access;
    size_t panel_bytes;
} prefill_ctx;

int  prefill_init(prefill_ctx *ctx, zhouyi_dev *dev, int layer_idx, const char *asset_dir);
void prefill_cleanup(prefill_ctx *ctx);

/* Pack 4 selected Q4_K down experts [512 -> 2048] from a validated layer into `b_down_buf`. */
int prefill_stage_down_experts(prefill_ctx *ctx, const uint8_t *down_exps_q4k,
                               size_t down_exps_bytes, const int expert_ids[4]);

/* Device offload for routed outputs. `selected_ids` and `selected_weights` are [n_rows, 8].
 * Each CPU fallback candidate is left for the caller; this function returns ENOSYS/EBUSY/ERANGE
 * without touching output unless all selected experts complete on the NPU. */
int prefill_run_routed_moe(prefill_ctx *ctx,
                           const float *input, size_t n_rows,
                           const int *selected_ids, const float *selected_weights,
                           const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                           const uint8_t *down_exps_q4k, float *routed_output);

#endif /* ZHOUYI_NPU_PREFILL_H */
