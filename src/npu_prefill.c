#include "npu_prefill.h"
#include "quant.h"

#include <errno.h>
#include <math.h>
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

int npu_build_f16_gu_plan(npu_q4m_plan *plan,
                          uint32_t a_base, size_t a_cap,
                          uint32_t b_base, size_t b_cap,
                          uint32_t c_base, size_t c_cap,
                          uint32_t desc_addr) {
    if (!plan) { errno = EINVAL; return -1; }
    memset(plan, 0, sizeof(*plan));
    plan->a_need_bytes = NPU_F16_A_BYTES;
    plan->b_need_bytes = NPU_F16_B_BYTES;
    plan->c_need_bytes = NPU_F16_C_BYTES;
    if (a_cap < plan->a_need_bytes || b_cap < plan->b_need_bytes || c_cap < plan->c_need_bytes) {
        errno = ENOSPC; return -1;
    }
    if ((uint64_t) a_base + plan->a_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) b_base + plan->b_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) c_base + plan->c_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) desc_addr + 96u > ZHOUYI_ASID0_LIMIT) { errno = ERANGE; return -1; }

    plan->group_widths[0] = 4; plan->group_widths[1] = 4;
    plan->group_widths[2] = 4; plan->group_widths[3] = 1;
    plan->group_deps[0] = plan->group_deps[1] = plan->group_deps[2] = 0;
    plan->group_deps[3] = ZHOUYI_DEP_PRE_ALL;

    const uint32_t nslices = NPU_F16_K / 128u;       /* 16 */
    const uint32_t nrbh = 2;                         /* M=24, two 12-row pieces */
    const uint32_t a_slice = 2u * 32u * 96u;         /* 6144 B */
    const uint32_t a_head = NPU_F16_A_BYTES / NPU_F16_HEADS;
    const uint32_t b_group = nslices * NPU_F16_NS * 32u * 128u; /* FP16 panel group */
    const uint32_t c_group = 2u * NPU_F16_NS * 768u;
    const uint32_t ng_piece[3] = {4u, 4u, 3u};
    uint32_t b_head = NPU_F16_B_BYTES / NPU_F16_HEADS;
    uint32_t c_head = NPU_F16_C_BYTES / NPU_F16_HEADS;
    (void) a_slice;

    for (uint32_t i = 0; i < 12; i++) {
        uint32_t h = i / 3u, pc = i % 3u, g0 = 0;
        for (uint32_t p = 0; p < pc; p++) g0 += ng_piece[p];
        plan->words[i][0] = a_base + h * a_head;
        plan->words[i][1] = b_base + h * b_head + g0 * b_group;
        plan->words[i][2] = c_base + h * c_head + g0 * c_group;
        plan->words[i][3] = desc_addr;
        plan->words[i][4] = nslices;
        plan->words[i][5] = nrbh;
        plan->words[i][6] = a_slice;
        plan->words[i][7] = GSRAM_BASE + (i % 4u) * GSRAM_TEC_STEP;
        plan->words[i][8] = ng_piece[pc];
    }
    plan->words[12][0] = a_base;
    plan->words[12][1] = b_base;
    plan->words[12][2] = c_base;
    plan->words[12][3] = desc_addr;
    plan->words[12][4] = 0;
    plan->words[12][5] = nrbh;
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
    if ((read_whole_file(blob_path, &blob, &blob_len) != 0 ||
         read_whole_file(desc_path, &desc, &desc_len) != 0) &&
        dir[0] != '/') {
        free(blob); free(desc); blob = desc = NULL;
        if (snprintf(blob_path, sizeof(blob_path), "/home/me/projects/qwen4-zhouyi-engine/%s/blob.bin", dir) < (int) sizeof(blob_path) &&
            snprintf(desc_path, sizeof(desc_path), "/home/me/projects/qwen4-zhouyi-engine/%s/desc.bin", dir) < (int) sizeof(desc_path)) {
            if (read_whole_file(blob_path, &blob, &blob_len) != 0 ||
                read_whole_file(desc_path, &desc, &desc_len) != 0) {
                free(blob); free(desc);
                return -1;
            }
        } else {
            return -1;
        }
    } else if (!blob || !desc) {
        free(blob); free(desc);
        return -1;
    }

    int rc = -1;
    if (blob_len < 8 || desc_len < 96) {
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

static int npu_job_run_plan(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf,
                             zhouyi_buf *c_buf, int generic_f16) {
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
    int plan_rc = generic_f16
        ? npu_build_f16_gu_plan(&plan, a_addr, (size_t) a_buf->nbytes,
                                b_addr, (size_t) b_buf->nbytes,
                                c_addr, (size_t) c_buf->nbytes, desc_addr)
        : npu_build_q4m_down_plan(&plan, a_addr, (size_t) a_buf->nbytes,
                                  b_addr, (size_t) b_buf->nbytes,
                                  c_addr, (size_t) c_buf->nbytes, desc_addr);
    if (plan_rc != 0) return -1;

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
    size_t poison_words = (generic_f16 ? NPU_F16_C_BYTES : NPU_Q4M_DOWN_C_BYTES) / sizeof(uint32_t);
    for (size_t i = 0; i < poison_words; i++) c_words[i] = 0x7FC0BEEFu;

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

int npu_job_run_q4m_down(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    return npu_job_run_plan(ctx, a_buf, b_buf, c_buf, 0);
}

int npu_job_run_f16_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    return npu_job_run_plan(ctx, a_buf, b_buf, c_buf, 1);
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
    if (npu_job_init(&ctx->gu_job, dev) != 0) { prefill_cleanup(ctx); return -1; }
    if (npu_job_load_pinned_q4m(&ctx->job, asset_dir) != 0 ||
        npu_job_load_pinned_q4m(&ctx->gu_job, NPU_F16_DEFAULT_ASSETS) != 0) {
        prefill_cleanup(ctx);
        return -1;
    }
    if (zhouyi_req_buf(dev, &ctx->a_gu_buf,   NPU_F16_A_BYTES,      AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->b_gu_buf,   NPU_F16_B_BYTES,      AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->c_gu_buf,   NPU_F16_C_BYTES,      AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->a_buf,      NPU_Q4M_DOWN_A_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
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
    zhouyi_free_buf(dev, &ctx->a_gu_buf);
    zhouyi_free_buf(dev, &ctx->b_gu_buf);
    zhouyi_free_buf(dev, &ctx->c_gu_buf);
    zhouyi_free_buf(dev, &ctx->a_buf);
    zhouyi_free_buf(dev, &ctx->b_down_buf);
    zhouyi_free_buf(dev, &ctx->c_buf);
    npu_job_cleanup(&ctx->gu_job);
    npu_job_cleanup(&ctx->job);
    for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
        free(ctx->panels[i].bytes);
        memset(&ctx->panels[i], 0, sizeof(ctx->panels[i]));
    }
    ctx->panel_bytes = 0;
    ctx->ready = 0;
    if (dev->in_flight_jobs == 0 && dev->unknown_jobs == 0) {
        ctx->dev = NULL;
    }
}

static void pack_a_slices_f32(const float *input, size_t rows, size_t K,
                              uint16_t *packed, size_t head) {
    const size_t rb = 2, ks = 32, nslices = K / 128;
    memset(packed + head * nslices * rb * ks * 3 * 4 * 4, 0,
           nslices * rb * ks * 3 * 4 * 4 * sizeof(uint16_t));
    for (size_t slice = 0; slice < nslices; slice++) {
        for (size_t rblk = 0; rblk < rb; rblk++) {
            for (size_t kk = 0; kk < ks; kk++) {
                for (size_t i = 0; i < 3; i++) {
                    for (size_t r = 0; r < 4; r++) {
                        size_t row = rblk * 12 + i * 4 + r;
                        for (size_t k = 0; k < 4; k++) {
                            size_t out = (((slice * rb + rblk) * ks + kk) * 3 * 4 * 4) +
                                         ((i * 4 + r) * 4 + k);
                            float v = row < rows ? input[row * K + slice * 128 + kk * 4 + k] : 0.0f;
                            packed[head * nslices * rb * ks * 3 * 4 * 4 + out] = q4k_f32_to_f16(v);
                        }
                    }
                }
            }
        }
    }
}

static void pack_f16_expert_panel(const float *weights, size_t N, size_t K,
                                  size_t ns, uint16_t *packed) {
    size_t ng = (N + 16 * ns - 1) / (16 * ns);
    size_t nslices = K / 128;
    size_t per_group = nslices * ns * 32 * 4 * 4 * 4;
    memset(packed, 0, ng * per_group * sizeof(uint16_t));
    for (size_t g = 0; g < ng; g++) {
        size_t r0 = g * 16 * ns;
        for (size_t sl = 0; sl < nslices; sl++) {
            for (size_t s = 0; s < ns; s++) {
                for (size_t kk = 0; kk < 32; kk++) {
                    for (size_t j = 0; j < 4; j++) {
                        for (size_t n = 0; n < 4; n++) {
                            size_t row = r0 + s * 16 + j * 4 + n;
                            for (size_t k = 0; k < 4; k++) {
                                size_t o = ((g * nslices + sl) * ns * 32 * 4 * 4 * 4) +
                                           ((((s * 32 + kk) * 4 + j) * 4 + n) * 4 + k);
                                float v = row < N ? weights[row * K + sl * 128 + kk * 4 + k] : 0.0f;
                                packed[o] = q4k_f32_to_f16(v);
                            }
                        }
                    }
                }
            }
        }
    }
}

static void unpack_c_tiles(const float *raw, size_t n_groups, size_t nrb,
                           size_t ns, size_t logical_N, float *out) {
    for (size_t h = 0; h < 1; h++) {
        (void) h;
        for (size_t rb = 0; rb < nrb; rb++) {
            for (size_t i = 0; i < 3; i++) {
                for (size_t r = 0; r < 4; r++) {
                    size_t row = rb * 12 + i * 4 + r;
                    for (size_t g = 0; g < n_groups; g++) {
                        for (size_t s = 0; s < ns; s++) {
                            for (size_t j = 0; j < 4; j++) {
                                for (size_t k = 0; k < 4; k++) {
                                    size_t col = g * ns * 16 + s * 16 + j * 4 + k;
                                    if (col >= logical_N || row >= 24) continue;
                                    size_t raw_off = (((g * nrb + rb) * ns + s) * 3 * 4 * 4 * 4) +
                                                     (((i * 4 + j) * 4 + r) * 4 + k);
                                    out[row * logical_N + col] = raw[raw_off];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

static prefill_panel_entry *panel_find(prefill_ctx *ctx, int expert_id, int component) {
    for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
        prefill_panel_entry *p = &ctx->panels[i];
        if (p->bytes && p->expert_id == expert_id && p->component == component) {
            p->last_access = ++ctx->panel_access;
            return p;
        }
    }
    return NULL;
}

static prefill_panel_entry *panel_insert(prefill_ctx *ctx, int expert_id, int component, size_t nbytes) {
    prefill_panel_entry *victim = NULL;
    for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
        if (!ctx->panels[i].bytes) { victim = &ctx->panels[i]; break; }
        if (!victim || ctx->panels[i].last_access < victim->last_access) victim = &ctx->panels[i];
    }
    while (ctx->panel_bytes + nbytes > PREFILL_PANEL_CACHE_BYTES) {
        prefill_panel_entry *old = NULL;
        for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++)
            if (ctx->panels[i].bytes && (!old || ctx->panels[i].last_access < old->last_access)) old = &ctx->panels[i];
        if (!old) break;
        ctx->panel_bytes -= old->nbytes;
        free(old->bytes); memset(old, 0, sizeof(*old));
        if (!victim || victim->bytes) victim = old;
    }
    if (!victim || nbytes > PREFILL_PANEL_CACHE_BYTES) { errno = ENOMEM; return NULL; }
    if (victim->bytes) { ctx->panel_bytes -= victim->nbytes; free(victim->bytes); }
    memset(victim, 0, sizeof(*victim));
    victim->bytes = malloc(nbytes);
    if (!victim->bytes) return NULL;
    victim->expert_id = expert_id;
    victim->component = component;
    victim->nbytes = nbytes;
    victim->last_access = ++ctx->panel_access;
    ctx->panel_bytes += nbytes;
    return victim;
}

static int prefill_stage_q2k_experts(prefill_ctx *ctx, const uint8_t *raw_all,
                                    size_t all_bytes, const int expert_ids[4], int component) {
    const size_t raw_expert = (2048u * 512u / 256u) * 84u;
    const size_t per_expert = NPU_F16_B_BYTES / NPU_F16_HEADS;
    if (!ctx || !raw_all || all_bytes != 256u * raw_expert || (component != 0 && component != 1)) return -1;
    float *weights = malloc(2048u * 512u * sizeof(float));
    if (!weights) return -1;
    for (int h = 0; h < 4; h++) {
        int eid = expert_ids[h];
        if (eid < 0 || eid >= 256) { free(weights); errno = EINVAL; return -1; }
        prefill_panel_entry *panel = panel_find(ctx, eid, component);
        if (!panel) {
            panel = panel_insert(ctx, eid, component, per_expert);
            if (!panel || q2k_dequant_to_f32(raw_all + (size_t) eid * raw_expert, 4096, weights) != 4096) {
                free(weights); errno = EINVAL; return -1;
            }
            pack_f16_expert_panel(weights, 512, 2048, NPU_F16_NS, (uint16_t *) panel->bytes);
        }
        memcpy((uint8_t *) ctx->b_gu_buf.va + (size_t) h * per_expert, panel->bytes, per_expert);
    }
    free(weights);
    return 0;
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
        prefill_panel_entry *panel = panel_find(ctx, eid, 2);
        if (!panel) {
            panel = panel_insert(ctx, eid, 2, packed_expert_bytes);
            if (!panel) return -1;
            const uint8_t *src = down_exps_q4k + (size_t) eid * raw_expert_bytes;
            if (q4k_pack_expert(src, NPU_Q4M_DOWN_N, NPU_Q4M_DOWN_K, NPU_Q4M_DOWN_NS,
                                panel->bytes) != packed_expert_bytes) {
                errno = EIO; return -1;
            }
        }
        memcpy(dst + (size_t) h * packed_expert_bytes, panel->bytes, packed_expert_bytes);
    }
    return 0;
}

int prefill_run_routed_moe(prefill_ctx *ctx,
                           const float *input, size_t n_rows,
                           const int *selected_ids, const float *selected_weights,
                           const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                           const uint8_t *down_exps_q4k, float *routed_output) {
    if (!ctx || !ctx->dev || !ctx->ready || !input || !selected_ids || !selected_weights ||
        !gate_exps_q2k || !up_exps_q2k || !down_exps_q4k || !routed_output) {
        errno = EINVAL; return -1;
    }
    if (ctx->dev->quarantined || ctx->dev->unknown_jobs > 0 || n_rows != 24) {
        errno = ENOSYS; return -1;
    }

    const size_t raw_gu = (2048u * 512u / 256u) * 84u;
    const size_t raw_down = (512u * 2048u / 256u) * 144u;
    (void) raw_down;
    int rows_by_expert[256][24];
    float weights_by_expert[256][24];
    uint8_t row_count[256];
    memset(row_count, 0, sizeof(row_count));
    for (size_t t = 0; t < n_rows; t++) {
        for (int k = 0; k < 8; k++) {
            int eid = selected_ids[t * 8u + (size_t) k];
            float w = selected_weights[t * 8u + (size_t) k];
            if (eid < 0 || eid >= 256 || !isfinite(w)) { errno = EINVAL; return -1; }
            if (row_count[eid] >= n_rows) { errno = ERANGE; return -1; }
            rows_by_expert[eid][row_count[eid]] = (int) t;
            weights_by_expert[eid][row_count[eid]] = w;
            row_count[eid]++;
        }
    }

    int used[256], n_used = 0;
    for (int e = 0; e < 256; e++) if (row_count[e]) {
        /* Width-1/short route remainder stays on the already-verified CPU graph. */
        if (row_count[e] != 24) { errno = ENOSYS; return -1; }
        used[n_used++] = e;
    }
    float *tmp = calloc(n_rows * 2048u, sizeof(float));
    float *gu_inputs = malloc(4u * 24u * 2048u * sizeof(float));
    float *gate_out = malloc(4u * 24u * 512u * sizeof(float));
    float *up_out = malloc(4u * 24u * 512u * sizeof(float));
    float *activated = malloc(4u * 24u * 512u * sizeof(float));
    float *down_out = malloc(4u * 24u * 2048u * sizeof(float));
    if (!tmp || !gu_inputs || !gate_out || !up_out || !activated || !down_out) {
        free(tmp); free(gu_inputs); free(gate_out); free(up_out); free(activated); free(down_out);
        return -1;
    }
    int rc = -1;

    for (int gbase = 0; gbase < n_used; gbase += 4) {
        int expert_ids[4], counts[4];
        memset(gu_inputs, 0, 4u * 24u * 2048u * sizeof(float));
        for (int h = 0; h < 4; h++) {
            int idx = gbase + h;
            expert_ids[h] = idx < n_used ? used[idx] : 0;
            counts[h] = idx < n_used ? row_count[used[idx]] : 0;
            for (int r = 0; r < counts[h]; r++) {
                int src_row = rows_by_expert[expert_ids[h]][r];
                memcpy(gu_inputs + ((size_t) h * 24u + (size_t) r) * 2048u,
                       input + (size_t) src_row * 2048u, 2048u * sizeof(float));
            }
        }

        for (int h = 0; h < 4; h++)
            pack_a_slices_f32(gu_inputs + (size_t) h * 24u * 2048u, 24, 2048,
                              (uint16_t *) ctx->a_gu_buf.va, (size_t) h);

        if (prefill_stage_q2k_experts(ctx, gate_exps_q2k, 256u * raw_gu, expert_ids, 0) != 0 ||
            npu_job_run_f16_gu(&ctx->gu_job, &ctx->a_gu_buf, &ctx->b_gu_buf, &ctx->c_gu_buf) != 0)
            goto out;
        ctx->completed_gate_jobs++; ctx->completed_jobs++;
        for (int h = 0; h < 4; h++) {
            unpack_c_tiles((const float *) ctx->c_gu_buf.va + (size_t) h * (NPU_F16_C_BYTES / 4 / 4),
                           NPU_F16_NGROUPS, 2, NPU_F16_NS, 512,
                           gate_out + (size_t) h * 24u * 512u);
        }

        if (prefill_stage_q2k_experts(ctx, up_exps_q2k, 256u * raw_gu, expert_ids, 1) != 0 ||
            npu_job_run_f16_gu(&ctx->gu_job, &ctx->a_gu_buf, &ctx->b_gu_buf, &ctx->c_gu_buf) != 0)
            goto out;
        ctx->completed_up_jobs++; ctx->completed_jobs++;
        for (int h = 0; h < 4; h++) {
            unpack_c_tiles((const float *) ctx->c_gu_buf.va + (size_t) h * (NPU_F16_C_BYTES / 4 / 4),
                           NPU_F16_NGROUPS, 2, NPU_F16_NS, 512,
                           up_out + (size_t) h * 24u * 512u);
        }

        for (int h = 0; h < 4; h++) {
            for (int r = 0; r < 24; r++) {
                for (int i = 0; i < 512; i++) {
                    size_t oi = ((size_t) h * 24u + (size_t) r) * 512u + (size_t) i;
                    float g = gate_out[oi], u = up_out[oi];
                    float v = (g / (1.0f + expf(-g))) * u;
                    if (!isfinite(v)) { errno = EDOM; goto out; }
                    activated[oi] = v;
                }
            }
        }

        for (int h = 0; h < 4; h++)
            pack_a_slices_f32(activated + (size_t) h * 24u * 512u, 24, 512,
                              (uint16_t *) ctx->a_buf.va, (size_t) h);
        if (prefill_stage_down_experts(ctx, down_exps_q4k, 256u * raw_down, expert_ids) != 0 ||
            npu_job_run_q4m_down(&ctx->job, &ctx->a_buf, &ctx->b_down_buf, &ctx->c_buf) != 0)
            goto out;
        ctx->completed_down_jobs++; ctx->completed_jobs++;
        for (int h = 0; h < 4; h++) {
            unpack_c_tiles((const float *) ctx->c_buf.va + (size_t) h * (NPU_Q4M_DOWN_C_BYTES / 4 / 4),
                           43, 2, NPU_Q4M_DOWN_NS, 2048,
                           down_out + (size_t) h * 24u * 2048u);
        }

        for (int h = 0; h < 4; h++) {
            if (h + gbase >= n_used) break;
            int eid = expert_ids[h];
            for (int r = 0; r < counts[h]; r++) {
                int token_row = rows_by_expert[eid][r];
                float weight = weights_by_expert[eid][r];
                float *dst = tmp + (size_t) token_row * 2048u;
                const float *src = down_out + ((size_t) h * 24u + (size_t) r) * 2048u;
                for (int d = 0; d < 2048; d++) {
                    if (!isfinite(src[d])) { errno = EDOM; goto out; }
                    dst[d] += weight * src[d];
                }
            }
        }
    }

    memcpy(routed_output, tmp, n_rows * 2048u * sizeof(float));
    rc = 0;
out:
    free(tmp); free(gu_inputs); free(gate_out); free(up_out); free(activated); free(down_out);
    return rc;
}
