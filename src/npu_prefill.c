#include "npu_prefill.h"
#include "quant.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GSRAM_BASE     0xF8000000u
#define GSRAM_TEC_STEP 0x00010000u

static uint32_t rd_u32_le(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static int read_whole_file(const char *path, uint8_t **out_data, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *buf = malloc((size_t) sz);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t) sz, f) != (size_t) sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out_data = buf;
    *out_len = (size_t) sz;
    return 0;
}

int npu_build_q4m_down_plan(npu_q4m_plan *plan,
                            uint32_t a_base, size_t a_cap,
                            uint32_t b_base, size_t b_cap,
                            uint32_t c_base, size_t c_cap,
                            uint32_t desc_addr) {
    if (!plan) {
        errno = EINVAL;
        return -1;
    }
    memset(plan, 0, sizeof(*plan));

    /* Exact GemmGSRunner._prepare parameters for M=24, K=512, N=2048, ns=3, heads=4 */
    const uint32_t nslices = NPU_Q4M_DOWN_K / 128u;        /* 4 */
    const uint32_t nrb     = NPU_Q4M_DOWN_ROWS / 12u;      /* 2 */
    const uint32_t a_slice = nrb * 32u * 96u;              /* 6144 */
    const uint32_t a_head_bytes = nslices * a_slice;       /* 24576 = 0x6000 */
    const uint32_t b_grp_bytes  = nslices * (48u * 80u);   /* 15360 = 0x3C00 */
    const uint32_t c_grp_bytes  = NPU_Q4M_DOWN_ROWS * 48u * sizeof(float); /* 4608 = 0x1200 */
    const uint32_t ng_piece[3]  = {15u, 14u, 14u};         /* 43 groups / head */

    plan->a_need_bytes = NPU_Q4M_DOWN_A_BYTES;
    plan->b_need_bytes = NPU_Q4M_DOWN_B_BYTES;
    plan->c_need_bytes = NPU_Q4M_DOWN_C_BYTES;

    if (a_cap < plan->a_need_bytes || b_cap < plan->b_need_bytes || c_cap < plan->c_need_bytes) {
        errno = ENOSPC;
        return -1;
    }
    if ((uint64_t) a_base + plan->a_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) b_base + plan->b_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) c_base + plan->c_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) desc_addr + 160u > ZHOUYI_ASID0_LIMIT) {
        errno = ERANGE;
        return -1;
    }

    plan->group_widths[0] = 4; plan->group_deps[0] = 0;
    plan->group_widths[1] = 4; plan->group_deps[1] = 0;
    plan->group_widths[2] = 4; plan->group_deps[2] = 0;
    plan->group_widths[3] = 1; plan->group_deps[3] = ZHOUYI_DEP_PRE_ALL;

    uint32_t grp_prefix = 0;
    for (uint32_t i = 0; i < NPU_Q4M_ACTIVE_TASKS; i++) {
        uint32_t head  = i / 3u;
        uint32_t piece = i % 3u;
        uint32_t tec   = i % 4u;  /* Assigned by TEC lane within the 4-wide TCB group */
        uint32_t ng    = ng_piece[piece];

        plan->words[i][0] = a_base + head * a_head_bytes;
        plan->words[i][1] = b_base + grp_prefix * b_grp_bytes;
        plan->words[i][2] = c_base + grp_prefix * c_grp_bytes;
        plan->words[i][3] = desc_addr;
        plan->words[i][4] = nslices;
        plan->words[i][5] = nrb;
        plan->words[i][6] = a_slice;
        plan->words[i][7] = GSRAM_BASE + tec * GSRAM_TEC_STEP;
        plan->words[i][8] = ng;

        grp_prefix += ng;
    }

    /* Task 12: dependent drain/barrier task in group 3 (width 1, dep = DEP_PRE_ALL) */
    plan->words[12][0] = a_base;
    plan->words[12][1] = b_base;
    plan->words[12][2] = c_base;
    plan->words[12][3] = desc_addr;
    plan->words[12][4] = 0;
    plan->words[12][5] = nrb;
    plan->words[12][6] = a_slice;
    plan->words[12][7] = GSRAM_BASE;
    plan->words[12][8] = 0;

    return 0;
}

int npu_job_init(npu_job_ctx *ctx, zhouyi_dev *dev) {
    if (!ctx || !dev) {
        errno = EINVAL;
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->dev = dev;

    for (uint32_t i = 0; i < NPU_Q4M_NTASKS; i++) {
        if (zhouyi_req_buf(dev, &ctx->stacks[i], NPU_Q4M_STACK_BYTES, AIPU_MM_DATA_TYPE_STACK) != 0 ||
            zhouyi_req_buf(dev, &ctx->params[i], NPU_Q4M_PARAM_BYTES, AIPU_MM_DATA_TYPE_RODATA) != 0 ||
            zhouyi_req_buf(dev, &ctx->privs[i],  NPU_Q4M_PRIV_BYTES,  AIPU_MM_DATA_TYPE_REUSE) != 0) {
            npu_job_cleanup(ctx);
            return -1;
        }
    }
    size_t tcb_bytes = (ZHOUYI_HEAD_TCBS + NPU_Q4M_NTASKS) * ZHOUYI_TCB_LEN;
    if (zhouyi_req_buf(dev, &ctx->tcbs, tcb_bytes, AIPU_MM_DATA_TYPE_TCB) != 0) {
        npu_job_cleanup(ctx);
        return -1;
    }
    return 0;
}

void npu_job_cleanup(npu_job_ctx *ctx) {
    if (!ctx || !ctx->dev) return;
    zhouyi_dev *dev = ctx->dev;
    /* Note: zhouyi_free_buf refuses to unmap/free if a job is in-flight or UNKNOWN. */
    for (uint32_t i = 0; i < NPU_Q4M_NTASKS; i++) {
        zhouyi_free_buf(dev, &ctx->stacks[i]);
        zhouyi_free_buf(dev, &ctx->params[i]);
        zhouyi_free_buf(dev, &ctx->privs[i]);
    }
    zhouyi_free_buf(dev, &ctx->tcbs);
    zhouyi_free_buf(dev, &ctx->text_buf);
    zhouyi_free_buf(dev, &ctx->cnst_buf);
    zhouyi_free_buf(dev, &ctx->desc_buf);
    ctx->kernel_loaded = 0;
    if (dev->in_flight_jobs == 0 && dev->unknown_jobs == 0) {
        ctx->dev = NULL;
    }
}

int npu_job_load_pinned_q4m(npu_job_ctx *ctx, const char *asset_dir) {
    if (!ctx || !ctx->dev) {
        errno = EINVAL;
        return -1;
    }
    const char *dir = asset_dir ? asset_dir : NPU_Q4M_DEFAULT_ASSETS;
    char blob_path[512], desc_path[512];
    if (snprintf(blob_path, sizeof(blob_path), "%s/blob.bin", dir) >= (int) sizeof(blob_path) ||
        snprintf(desc_path, sizeof(desc_path), "%s/desc.bin", dir) >= (int) sizeof(desc_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }

    uint8_t *blob = NULL, *desc = NULL;
    size_t blob_len = 0, desc_len = 0;
    if (read_whole_file(blob_path, &blob, &blob_len) != 0 ||
        read_whole_file(desc_path, &desc, &desc_len) != 0) {
        free(blob); free(desc);
        return -1;
    }

    int rc = -1;
    if (blob_len < 8 || desc_len < 160) {
        errno = EINVAL;
        goto out;
    }
    uint32_t text_len   = rd_u32_le(blob);
    uint32_t rodata_len = rd_u32_le(blob + 4);
    if (text_len == 0 || rodata_len < 4096 || (size_t) 8 + text_len + rodata_len != blob_len) {
        errno = EINVAL;
        goto out;
    }

    /* Free any previously loaded kernel buffers before re-allocating */
    if (zhouyi_free_buf(ctx->dev, &ctx->text_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->cnst_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->desc_buf) != 0) {
        goto out;
    }

    /* Match M2 memory types: TEXT for machine code, STATIC for constant pool, REUSE/RODATA for desc */
    if (zhouyi_req_buf(ctx->dev, &ctx->text_buf, text_len,   AIPU_MM_DATA_TYPE_TEXT) != 0 ||
        zhouyi_req_buf(ctx->dev, &ctx->cnst_buf, rodata_len, AIPU_MM_DATA_TYPE_STATIC) != 0 ||
        zhouyi_req_buf(ctx->dev, &ctx->desc_buf, desc_len,   AIPU_MM_DATA_TYPE_REUSE) != 0) {
        zhouyi_free_buf(ctx->dev, &ctx->text_buf);
        zhouyi_free_buf(ctx->dev, &ctx->cnst_buf);
        zhouyi_free_buf(ctx->dev, &ctx->desc_buf);
        goto out;
    }

    memcpy(ctx->text_buf.va, blob + 8, text_len);
    memcpy(ctx->cnst_buf.va, blob + 8 + text_len, rodata_len);
    memcpy(ctx->desc_buf.va, desc, desc_len);
    ctx->kernel_loaded = 1;
    rc = 0;

out:
    free(blob);
    free(desc);
    return rc;
}

int npu_job_run_q4m_down(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    if (!ctx || !ctx->dev || !ctx->kernel_loaded || !a_buf || !b_buf || !c_buf) {
        errno = EINVAL;
        return -1;
    }
    zhouyi_dev *dev = ctx->dev;
    uint32_t a_addr = 0, b_addr = 0, c_addr = 0, desc_addr = 0, spc = 0, cp = 0;
    if (zhouyi_dev_addr_checked(dev, a_buf, &a_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, b_buf, &b_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, c_buf, &c_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->desc_buf, &desc_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->text_buf, &spc) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->cnst_buf, &cp) != 0) {
        return -1;
    }

    npu_q4m_plan plan;
    if (npu_build_q4m_down_plan(&plan,
                                a_addr, (size_t) a_buf->nbytes,
                                b_addr, (size_t) b_buf->nbytes,
                                c_addr, (size_t) c_buf->nbytes,
                                desc_addr) != 0) {
        return -1;
    }

    zhouyi_task_slot slots[NPU_Q4M_NTASKS];
    for (uint32_t i = 0; i < NPU_Q4M_NTASKS; i++) {
        uint32_t stack_base = 0, pp = 0, dp = 0;
        if (zhouyi_dev_addr_checked(dev, &ctx->stacks[i], &stack_base) != 0 ||
            zhouyi_dev_addr_checked(dev, &ctx->params[i], &pp) != 0 ||
            zhouyi_dev_addr_checked(dev, &ctx->privs[i],  &dp) != 0) {
            return -1;
        }
        memset(ctx->params[i].va, 0, (size_t) ctx->params[i].nbytes);
        memcpy(ctx->params[i].va, plan.words[i], sizeof(plan.words[i]));

        /* Stack grows downward: SP must start at stack TOP (base + nbytes). */
        slots[i].sp = stack_base + (uint32_t) ctx->stacks[i].nbytes;
        slots[i].pp = pp;
        slots[i].dp = dp;
    }

    zhouyi_group groups[NPU_Q4M_NGROUPS];
    uint32_t task_off = 0;
    for (uint32_t g = 0; g < NPU_Q4M_NGROUPS; g++) {
        groups[g].spc = spc;
        groups[g].cp = cp;
        groups[g].tasks = &slots[task_off];
        groups[g].ntasks = plan.group_widths[g];
        groups[g].dep = plan.group_deps[g];
        task_off += plan.group_widths[g];
    }

    if (zhouyi_build_tcbs(dev, &ctx->tcbs, (uint32_t) dev->grid_id, groups, NPU_Q4M_NGROUPS) != 0) {
        return -1;
    }

    /* Poison logical C output before launch so stale or partial writes are caught. */
    uint32_t *c_words = (uint32_t *) c_buf->va;
    for (size_t i = 0; i < NPU_Q4M_DOWN_C_BYTES / sizeof(uint32_t); i++) {
        c_words[i] = 0x7FC0BEEFu;
    }

    /* Pin every buffer touched by this job so timeout/unknown holds all DMA pages. */
    if (zhouyi_pin_job_buf(dev, a_buf) != 0 ||
        zhouyi_pin_job_buf(dev, b_buf) != 0 ||
        zhouyi_pin_job_buf(dev, c_buf) != 0 ||
        zhouyi_pin_job_buf(dev, &ctx->text_buf) != 0 ||
        zhouyi_pin_job_buf(dev, &ctx->cnst_buf) != 0 ||
        zhouyi_pin_job_buf(dev, &ctx->desc_buf) != 0) {
        zhouyi_unpin_all_if_idle(dev);
        return -1;
    }
    for (uint32_t i = 0; i < NPU_Q4M_NTASKS; i++) {
        if (zhouyi_pin_job_buf(dev, &ctx->stacks[i]) != 0 ||
            zhouyi_pin_job_buf(dev, &ctx->params[i]) != 0 ||
            zhouyi_pin_job_buf(dev, &ctx->privs[i]) != 0) {
            zhouyi_unpin_all_if_idle(dev);
            return -1;
        }
    }

    zhouyi_job job;
    if (zhouyi_submit_tcbs(dev, &job, &ctx->tcbs, NPU_Q4M_NTASKS) != 0) {
        return -1;
    }
    return zhouyi_wait(dev, &job, 5.0);
}

int prefill_init(prefill_ctx *ctx, zhouyi_dev *dev, int layer_idx, const char *asset_dir) {
    if (!ctx || !dev || layer_idx < 0 || layer_idx >= 40) {
        errno = EINVAL;
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->dev = dev;
    ctx->layer_idx = layer_idx;

    if (npu_job_init(&ctx->job, dev) != 0) return -1;
    if (npu_job_load_pinned_q4m(&ctx->job, asset_dir) != 0) {
        prefill_cleanup(ctx);
        return -1;
    }
    if (zhouyi_req_buf(dev, &ctx->a_buf,      NPU_Q4M_DOWN_A_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->b_down_buf, NPU_Q4M_DOWN_B_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->c_buf,      NPU_Q4M_DOWN_C_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0) {
        prefill_cleanup(ctx);
        return -1;
    }
    ctx->ready = 1;
    return 0;
}

void prefill_cleanup(prefill_ctx *ctx) {
    if (!ctx || !ctx->dev) return;
    zhouyi_dev *dev = ctx->dev;
    zhouyi_free_buf(dev, &ctx->a_buf);
    zhouyi_free_buf(dev, &ctx->b_down_buf);
    zhouyi_free_buf(dev, &ctx->c_buf);
    npu_job_cleanup(&ctx->job);
    ctx->ready = 0;
    if (dev->in_flight_jobs == 0 && dev->unknown_jobs == 0) {
        ctx->dev = NULL;
    }
}

int prefill_stage_down_experts(prefill_ctx *ctx, const uint8_t *down_exps_q4k,
                               size_t down_exps_bytes, const int expert_ids[4]) {
    if (!ctx || !ctx->ready || !down_exps_q4k || !expert_ids) {
        errno = EINVAL;
        return -1;
    }
    const size_t raw_expert_bytes = (NPU_Q4M_DOWN_N * NPU_Q4M_DOWN_K / 256u) * 144u; /* 589824 B */
    const size_t packed_expert_bytes = q4k_pack_expert_bytes(NPU_Q4M_DOWN_N, NPU_Q4M_DOWN_K, NPU_Q4M_DOWN_NS);
    if (down_exps_bytes < 256u * raw_expert_bytes ||
        packed_expert_bytes * 4u != NPU_Q4M_DOWN_B_BYTES) {
        errno = EINVAL;
        return -1;
    }

    uint8_t *dst = (uint8_t *) ctx->b_down_buf.va;
    for (int h = 0; h < 4; h++) {
        int eid = expert_ids[h];
        if (eid < 0 || eid >= 256) {
            errno = ERANGE;
            return -1;
        }
        const uint8_t *src = down_exps_q4k + (size_t) eid * raw_expert_bytes;
        size_t got = q4k_pack_expert(src, NPU_Q4M_DOWN_N, NPU_Q4M_DOWN_K, NPU_Q4M_DOWN_NS,
                                     dst + (size_t) h * packed_expert_bytes);
        if (got != packed_expert_bytes) {
            errno = EIO;
            return -1;
        }
    }
    return 0;
}

int prefill_run_routed_moe(prefill_ctx *ctx, const float *input, size_t n_rows, float *output) {
    (void) ctx;
    (void) input;
    (void) n_rows;
    (void) output;
    /* TODO(A3): Complete real routed MoE prefill after A2 hardware gate passes:
     *   1. Pack gathered FP16 input activations `A` into gemm_gs tile layout (98304 B for 4x24x512)
     *      and unpack padded 2064-column `C` (792576 B) to logical [4, 24, 2048] with finiteness check.
     *   2. Implement NPU execution path for Q2_K gate/up [2048 -> 512] (FP16 gemm_gs blob or Q2_K kernel;
     *      NEVER reinterpret Q2_K bytes as Q4_K q4m!) + SwiGLU + Q4_K down (`npu_job_run_q4m_down`).
     *   3. Handle uneven expert batch sizes / short remainders and fall back cleanly to the verified
     *      CPU MoE graph when `ctx == NULL`, `dev == NULL`, or `dev->quarantined != 0`. */
    errno = ENOSYS;
    fprintf(stderr, "prefill_run_routed_moe: TODO(A3) NPU gate/up + A/C tile pack/unpack not yet wired\n");
    return -1;
}
