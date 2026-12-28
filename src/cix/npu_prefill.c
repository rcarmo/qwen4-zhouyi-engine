#include "npu_prefill.h"
#include <time.h>
#include "quant.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static void fast_copy_from_uncached(void *dst, const void *src, size_t nbytes) {
#if defined(__aarch64__)
    uint8_t *d = (uint8_t *) dst;
    const uint8_t *s = (const uint8_t *) src;
    size_t i = 0;
    for (; i + 64u <= nbytes; i += 64u) {
        uint8x16x4_t v = vld1q_u8_x4(s + i);
        vst1q_u8_x4(d + i, v);
    }
    if (i < nbytes) memcpy(d + i, s + i, nbytes - i);
#else
    memcpy(dst, src, nbytes);
#endif
}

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

/* ============================================================================
 * 1. Pure offline 13-task launch planners (4/4/4/1 TCB topology)
 * ============================================================================ */

int npu_build_q4m_down_plan(npu_q4m_plan *plan,
                            uint32_t a_base, size_t a_cap,
                            uint32_t b_base, size_t b_cap,
                            uint32_t c_base, size_t c_cap,
                            uint32_t desc_addr) {
    if (!plan) { errno = EINVAL; return -1; }
    memset(plan, 0, sizeof(*plan));

    const uint32_t nslices = NPU_Q4M_DOWN_K / 128u;        /* 4 */
    const uint32_t nrb     = NPU_Q4M_DOWN_ROWS / 12u;      /* 2 */
    const uint32_t a_slice = nrb * 32u * 96u;              /* 6144 */
    const uint32_t a_head_bytes = nslices * a_slice;       /* 24576 */
    const uint32_t b_grp_bytes  = nslices * (48u * 80u);   /* 15360 */
    const uint32_t c_grp_bytes  = NPU_Q4M_DOWN_ROWS * 48u * sizeof(float); /* 4608 */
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
        uint32_t tec   = i % 4u;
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

    const uint32_t nslices = NPU_F16_K / 128u;
    const uint32_t nrbh = 2;
    const uint32_t a_slice = 2u * 32u * 96u;
    const uint32_t a_head = NPU_F16_A_BYTES / NPU_F16_HEADS;
    const uint32_t b_group = nslices * NPU_F16_NS * 32u * 128u;
    const uint32_t c_group = 2u * NPU_F16_NS * 768u;
    const uint32_t ng_piece[3] = {4u, 4u, 3u};
    uint32_t b_head = NPU_F16_B_BYTES / NPU_F16_HEADS;
    uint32_t c_head = NPU_F16_C_BYTES / NPU_F16_HEADS;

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

int npu_build_q2k_gu_plan(npu_q4m_plan *plan,
                          uint32_t a_base, size_t a_cap,
                          uint32_t b_base, size_t b_cap,
                          uint32_t c_base, size_t c_cap,
                          uint32_t desc_addr) {
    if (!plan) { errno = EINVAL; return -1; }
    memset(plan, 0, sizeof(*plan));
    plan->a_need_bytes = NPU_F16_A_BYTES;
    plan->b_need_bytes = NPU_Q2K_B_BYTES; /* 2,162,688 B vs 8,650,752 B FP16 */
    plan->c_need_bytes = NPU_F16_C_BYTES;
    if (a_cap < plan->a_need_bytes || b_cap < plan->b_need_bytes || c_cap < plan->c_need_bytes) {
        errno = ENOSPC; return -1;
    }
    if ((uint64_t) a_base + plan->a_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) b_base + plan->b_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) c_base + plan->c_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) desc_addr + 160u > ZHOUYI_ASID0_LIMIT) { errno = ERANGE; return -1; }

    plan->group_widths[0] = 4; plan->group_widths[1] = 4;
    plan->group_widths[2] = 4; plan->group_widths[3] = 1;
    plan->group_deps[0] = plan->group_deps[1] = plan->group_deps[2] = 0;
    plan->group_deps[3] = ZHOUYI_DEP_PRE_ALL;

    const uint32_t nslices = NPU_F16_K / 128u; /* 16 */
    const uint32_t nrbh = 2;
    const uint32_t a_slice = 2u * 32u * 96u;   /* 6144 B */
    const uint32_t a_head = NPU_F16_A_BYTES / NPU_F16_HEADS;
    const uint32_t b_group = nslices * ZHOUYI_Q2K_SLICE_BYTES; /* 16 * 3072 = 49,152 B */
    const uint32_t c_group = 2u * NPU_F16_NS * 768u;           /* 4,608 B */
    const uint32_t ng_piece[3] = {4u, 4u, 3u};
    uint32_t b_head = NPU_Q2K_EXPERT_BYTES;
    uint32_t c_head = NPU_F16_C_BYTES / NPU_F16_HEADS;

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

int npu_build_q8f_dense_plan(npu_q4m_plan *plan,
                             size_t N, size_t K, uint32_t nrb,
                             uint32_t a_base, size_t a_cap,
                             uint32_t b_base, size_t b_cap,
                             uint32_t c_base, size_t c_cap,
                             uint32_t desc_addr) {
    if (!plan || N == 0 || K == 0 || (K % 128u) != 0 ||
        nrb < 2u || (nrb & 1u) != 0u || nrb > NPU_DENSE_MAX_NRB) {
        errno = EINVAL;
        return -1;
    }
    memset(plan, 0, sizeof(*plan));

    const uint32_t nslices = (uint32_t)(K / 128u);
    const uint32_t ng_total = (uint32_t)((N + 47u) / 48u);
    const uint32_t nrbh = nrb;
    const uint32_t a_slice = nrbh * 32u * 96u; /* nrbh * 3072 B */
    const uint32_t b_group = nslices * ZHOUYI_Q8F_SLICE_BYTES;
    const uint32_t c_group = nrbh * 2304u;

    plan->a_need_bytes = (size_t) nslices * a_slice;
    plan->b_need_bytes = (size_t) ng_total * b_group;
    plan->c_need_bytes = (size_t) ng_total * c_group;

    if (a_cap < plan->a_need_bytes || b_cap < plan->b_need_bytes || c_cap < plan->c_need_bytes) {
        errno = ENOSPC; return -1;
    }
    if ((uint64_t) a_base + plan->a_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) b_base + plan->b_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) c_base + plan->c_need_bytes > ZHOUYI_ASID0_LIMIT ||
        (uint64_t) desc_addr + 160u > ZHOUYI_ASID0_LIMIT) { errno = ERANGE; return -1; }

    plan->group_widths[0] = 4; plan->group_widths[1] = 4;
    plan->group_widths[2] = 4; plan->group_widths[3] = 1;
    plan->group_deps[0] = plan->group_deps[1] = plan->group_deps[2] = 0;
    plan->group_deps[3] = ZHOUYI_DEP_PRE_ALL;

    /* Split ng_total evenly across all 12 TECs sharing the same A tile */
    uint32_t g0 = 0;
    for (uint32_t i = 0; i < 12u; i++) {
        uint32_t ng = ng_total / 12u + (i < (ng_total % 12u) ? 1u : 0u);
        plan->words[i][0] = a_base;
        plan->words[i][1] = b_base + g0 * b_group;
        plan->words[i][2] = c_base + g0 * c_group;
        plan->words[i][3] = desc_addr;
        plan->words[i][4] = ng > 0 ? nslices : 0u;
        plan->words[i][5] = nrbh;
        plan->words[i][6] = a_slice;
        plan->words[i][7] = GSRAM_BASE + (i % 4u) * GSRAM_TEC_STEP;
        plan->words[i][8] = ng;
        g0 += ng;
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

/* ============================================================================
 * 2. Job context lifecycle & kernel loading (pinned q4m + pure-C q2k/q8f)
 * ============================================================================ */

int npu_job_init(npu_job_ctx *ctx, zhouyi_dev *dev) {
    if (!ctx || !dev) { errno = EINVAL; return -1; }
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
    if (!ctx || !ctx->dev) { errno = EINVAL; return -1; }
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
    if (blob_len < 8 || desc_len < 96) { errno = EINVAL; goto out; }
    uint32_t text_len   = rd_u32_le(blob);
    uint32_t rodata_len = rd_u32_le(blob + 4);
    if (text_len == 0 || rodata_len < 4096 || (size_t) 8 + text_len + rodata_len != blob_len) {
        errno = EINVAL;
        goto out;
    }

    if (zhouyi_free_buf(ctx->dev, &ctx->text_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->cnst_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->desc_buf) != 0) {
        goto out;
    }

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

int npu_job_load_generated(npu_job_ctx *ctx, zhouyi_kern_kind kind) {
    if (!ctx || !ctx->dev) { errno = EINVAL; return -1; }
    uint8_t *text = NULL;
    size_t text_len = 0, desc_len = 0;
    uint8_t desc[ZHOUYI_DESC_MAX_BYTES];
    uint32_t c_stride = (kind == ZHOUYI_KERN_Q8F) ? 0u : 4608u;
    if (zhouyi_tec_build_gemm_gs(kind, c_stride, &text, &text_len, desc, &desc_len) != 0) {
        return -1;
    }

    int rc = -1;
    if (zhouyi_free_buf(ctx->dev, &ctx->text_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->cnst_buf) != 0 ||
        zhouyi_free_buf(ctx->dev, &ctx->desc_buf) != 0) {
        goto out;
    }

    if (zhouyi_req_buf(ctx->dev, &ctx->text_buf, text_len,            AIPU_MM_DATA_TYPE_TEXT) != 0 ||
        zhouyi_req_buf(ctx->dev, &ctx->cnst_buf, ZHOUYI_RODATA_BYTES, AIPU_MM_DATA_TYPE_STATIC) != 0 ||
        zhouyi_req_buf(ctx->dev, &ctx->desc_buf, desc_len,            AIPU_MM_DATA_TYPE_REUSE) != 0) {
        zhouyi_free_buf(ctx->dev, &ctx->text_buf);
        zhouyi_free_buf(ctx->dev, &ctx->cnst_buf);
        zhouyi_free_buf(ctx->dev, &ctx->desc_buf);
        goto out;
    }

    memcpy(ctx->text_buf.va, text, text_len);
    memset(ctx->cnst_buf.va, 0, ZHOUYI_RODATA_BYTES);
    memcpy(ctx->desc_buf.va, desc, desc_len);
    ctx->kernel_loaded = 1;
    rc = 0;

out:
    free(text);
    return rc;
}

static int npu_job_exec_prepared(npu_job_ctx *ctx, const npu_q4m_plan *plan,
                                 zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    zhouyi_dev *dev = ctx->dev;
    /* Do not rewrite TCBs, parameters or output in a quarantined/in-flight
     * context: those mappings may still be owned by an unresolved job. */
    if (dev->quarantined) { errno = ESHUTDOWN; return -1; }
    if (dev->in_flight_jobs || dev->unknown_jobs) { errno = EBUSY; return -1; }
    uint32_t spc = 0, cp = 0;
    if (zhouyi_dev_addr_checked(dev, &ctx->text_buf, &spc) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->cnst_buf, &cp) != 0) {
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
        memcpy(ctx->params[i].va, plan->words[i], sizeof(plan->words[i]));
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
        groups[g].ntasks = plan->group_widths[g];
        groups[g].dep = plan->group_deps[g];
        task_off += plan->group_widths[g];
    }

    if (zhouyi_build_tcbs(dev, &ctx->tcbs, (uint32_t) dev->grid_id, groups, NPU_Q4M_NGROUPS) != 0) {
        return -1;
    }

    /* Poison logical C output strips before launch so stale or partial writes are caught
     * without writing 1.18 MB to non-cached Device memory on every 24-row tile! */
    uint32_t *c_words = (uint32_t *) c_buf->va;
    size_t n_strips = plan->c_need_bytes / 768u;
    for (size_t s = 0; s < n_strips; s++) {
        c_words[s * 192u]        = 0x7FC0BEEFu;
        c_words[s * 192u + 191u] = 0x7FC0BEEFu;
    }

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
    int wrc = zhouyi_wait(dev, &job, 5.0);
    if (wrc != 0) return wrc;
    if (zhouyi_cache_invalidate(dev, c_buf) != 0) {
        /* The job retired, but output visibility is not established. Do not
         * consume it or submit more work on this device. */
        dev->quarantined = 1;
        return -1;
    }
    return 0;
}

static int npu_job_run_mode(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf,
                            zhouyi_buf *c_buf, int mode) {
    if (!ctx || !ctx->dev || !ctx->kernel_loaded || !a_buf || !b_buf || !c_buf) {
        errno = EINVAL;
        return -1;
    }
    zhouyi_dev *dev = ctx->dev;
    uint32_t a_addr = 0, b_addr = 0, c_addr = 0, desc_addr = 0;
    if (zhouyi_dev_addr_checked(dev, a_buf, &a_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, b_buf, &b_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, c_buf, &c_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->desc_buf, &desc_addr) != 0) {
        return -1;
    }

    npu_q4m_plan plan;
    int plan_rc = -1;
    if (mode == 0) {
        plan_rc = npu_build_q4m_down_plan(&plan, a_addr, (size_t) a_buf->nbytes,
                                          b_addr, (size_t) b_buf->nbytes,
                                          c_addr, (size_t) c_buf->nbytes, desc_addr);
    } else if (mode == 1) {
        plan_rc = npu_build_f16_gu_plan(&plan, a_addr, (size_t) a_buf->nbytes,
                                        b_addr, (size_t) b_buf->nbytes,
                                        c_addr, (size_t) c_buf->nbytes, desc_addr);
    } else if (mode == 2) {
        plan_rc = npu_build_q2k_gu_plan(&plan, a_addr, (size_t) a_buf->nbytes,
                                        b_addr, (size_t) b_buf->nbytes,
                                        c_addr, (size_t) c_buf->nbytes, desc_addr);
    }
    if (plan_rc != 0) return -1;
    return npu_job_exec_prepared(ctx, &plan, a_buf, b_buf, c_buf);
}

int npu_job_run_q4m_down(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    return npu_job_run_mode(ctx, a_buf, b_buf, c_buf, 0);
}

int npu_job_run_f16_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    return npu_job_run_mode(ctx, a_buf, b_buf, c_buf, 1);
}

int npu_job_run_q2k_gu(npu_job_ctx *ctx, zhouyi_buf *a_buf, zhouyi_buf *b_buf, zhouyi_buf *c_buf) {
    return npu_job_run_mode(ctx, a_buf, b_buf, c_buf, 2);
}

/* ============================================================================
 * 3. Fast NEON A-packing, Q8_K/Q8_0 activation reconstruction & C-unpacking
 * ============================================================================ */

static void pack_a_slices_f32_nrb(const float *input, size_t rows, size_t K,
                                  size_t rb, uint16_t *packed_base, size_t head) {
    const size_t ks = 32u, nslices = K / 128u;
    uint16_t *dst = packed_base + head * nslices * rb * ks * 48u;
    for (size_t slice = 0; slice < nslices; slice++) {
        const size_t k_base = slice * 128u;
        for (size_t rblk = 0; rblk < rb; rblk++) {
            const size_t row_base = rblk * 12u;
            for (size_t kk = 0; kk < ks; kk++) {
                const size_t k_off = k_base + kk * 4u;
                for (size_t r = 0; r < 12u; r++) {
                    size_t row = row_base + r;
                    if (row < rows) {
                        const float *src = input + row * K + k_off;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                        float16x4_t h4 = vcvt_f16_f32(vld1q_f32(src));
                        vst1_u16(dst, vreinterpret_u16_f16(h4));
#else
                        for (size_t k = 0; k < 4u; k++) dst[k] = q4k_f32_to_f16(src[k]);
#endif
                    } else {
                        uint64_t z = 0;
                        memcpy(dst, &z, 8u);
                    }
                    dst += 4u;
                }
            }
        }
    }
}

static void pack_a_slices_f32_fast(const float *input, size_t rows, size_t K,
                                   uint16_t *packed_base, size_t head) {
    pack_a_slices_f32_nrb(input, rows, K, 2u, packed_base, head);
}

/* Reconstruct row from Q8_K (`d * qs[i]`) so NPU FP16 MMA matches CPU Q2_K/Q4_K Q8_K dots to <0.09% */
static void recon_rows_q8k(const float *src, float *dst, size_t rows, size_t K) {
    const size_t nsb = K / 256u;
    uint8_t q8k_row[16 * 292]; /* up to K=4096 */
    for (size_t r = 0; r < rows; r++) {
        q8k_quant_row(src + r * K, q8k_row, K);
        float *out = dst + r * K;
        for (size_t b = 0; b < nsb; b++) {
            const uint8_t *blk = q8k_row + b * 292u;
            float d;
            memcpy(&d, blk, sizeof(float));
            const int8_t *qs = (const int8_t *)(blk + 4u);
#if defined(__aarch64__)
            float32x4_t vd = vdupq_n_f32(d);
            for (size_t i = 0; i < 256u; i += 16u) {
                int8x16_t q16 = vld1q_s8(qs + i);
                int16x8_t lo8 = vmovl_s8(vget_low_s8(q16));
                int16x8_t hi8 = vmovl_s8(vget_high_s8(q16));
                vst1q_f32(out + b * 256u + i + 0u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo8))),  vd));
                vst1q_f32(out + b * 256u + i + 4u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo8))), vd));
                vst1q_f32(out + b * 256u + i + 8u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi8))),  vd));
                vst1q_f32(out + b * 256u + i + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi8))), vd));
            }
#else
            for (size_t i = 0; i < 256u; i++) out[b * 256u + i] = d * (float) qs[i];
#endif
        }
    }
}

/* Reconstruct rows from Q8_0 (`d * qs[i]`) so NPU q8f matches CPU matmul_q8_0_f32 */
static void recon_rows_q8_0(const float *src, float *dst, size_t rows, size_t K) {
    const size_t nb = K / 32u;
    uint8_t q8_row[(NPU_DENSE_MAX_K / 32u) * 34u];
    for (size_t r = 0; r < rows; r++) {
        q8_0_quant_row(src + r * K, q8_row, K);
        float *out = dst + r * K;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *blk = q8_row + b * 34u;
            uint16_t dh;
            memcpy(&dh, blk, 2u);
            float d = f16_to_f32_fast(dh);
            const int8_t *qs = (const int8_t *)(blk + 2u);
#if defined(__aarch64__)
            float32x4_t vd = vdupq_n_f32(d);
            int8x16_t q0 = vld1q_s8(qs);
            int8x16_t q1 = vld1q_s8(qs + 16);
            int16x8_t l0 = vmovl_s8(vget_low_s8(q0));
            int16x8_t h0 = vmovl_s8(vget_high_s8(q0));
            int16x8_t l1 = vmovl_s8(vget_low_s8(q1));
            int16x8_t h1 = vmovl_s8(vget_high_s8(q1));
            vst1q_f32(out + b * 32u + 0u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vd));
            vst1q_f32(out + b * 32u + 4u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vd));
            vst1q_f32(out + b * 32u + 8u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vd));
            vst1q_f32(out + b * 32u + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vd));
            vst1q_f32(out + b * 32u + 16u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vd));
            vst1q_f32(out + b * 32u + 20u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vd));
            vst1q_f32(out + b * 32u + 24u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vd));
            vst1q_f32(out + b * 32u + 28u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vd));
#else
            for (size_t i = 0; i < 32u; i++) out[b * 32u + i] = d * (float) qs[i];
#endif
        }
    }
}

/* Direct L2-group C unpacker: streams each complete `(max_rb * ns * 768 B)` group (<= 64.5 KiB)
 * in ONE unbroken 64-B AXI4 burst from uncached `/dev/aipu` memory into stack `grp_buf`,
 * then scatters from L1/L2 cache straight into `out` (zero heap staging!). */
static void unpack_c_tiles_direct(const float *raw_uncached, size_t n_groups, size_t nrb,
                                  size_t ns, size_t valid_rows, size_t logical_N, float *out) {
    float grp_buf[NPU_DENSE_MAX_NRB * 3u * 192u];
    const size_t active_nrb = (valid_rows + 11u) / 12u;
    const size_t max_rb = active_nrb < nrb ? active_nrb : nrb;
    const size_t copy_bytes = max_rb * ns * 768u;
    for (size_t g = 0; g < n_groups; g++) {
        const float *g_src = raw_uncached + g * nrb * ns * 192u;
        fast_copy_from_uncached(grp_buf, g_src, copy_bytes);
        for (size_t rb = 0; rb < max_rb; rb++) {
            for (size_t s = 0; s < ns; s++) {
                const float *strip = grp_buf + (rb * ns + s) * 192u;
                for (size_t i = 0; i < 3u; i++) {
                    for (size_t j = 0; j < 4u; j++) {
                        const size_t col = (g * ns + s) * 16u + j * 4u;
                        if (col >= logical_N) continue;
                        const size_t n_copy = (col + 4u <= logical_N) ? 4u : (logical_N - col);
                        for (size_t r = 0; r < 4u; r++) {
                            size_t row = rb * 12u + i * 4u + r;
                            if (row >= valid_rows) continue;
                            const float *src4 = strip + ((i * 4u + j) * 4u + r) * 4u;
                            memcpy(out + row * logical_N + col, src4, n_copy * sizeof(float));
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * 4. Keyed O(1) (layer_idx, expert_id, component) NPU panel cache
 * ============================================================================ */

static uint32_t panel_hash_key(int layer_idx, int expert_id, int component) {
    uint32_t k = ((uint32_t) layer_idx << 10) ^ ((uint32_t) expert_id << 2) ^ (uint32_t) component;
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    return k & (PREFILL_PANEL_HASH_SIZE - 1u);
}

static void panel_hash_insert_slot(prefill_ctx *ctx, int slot) {
    prefill_panel_entry *p = &ctx->panels[slot];
    uint32_t h = panel_hash_key(p->layer_idx, p->expert_id, p->component);
    int first_tomb = -1;
    for (size_t step = 0; step < PREFILL_PANEL_HASH_SIZE; step++) {
        uint32_t idx = (h + (uint32_t) step) & (PREFILL_PANEL_HASH_SIZE - 1u);
        int cur = ctx->panel_hash[idx];
        if (cur == -1) {
            ctx->panel_hash[first_tomb >= 0 ? (uint32_t) first_tomb : idx] = slot;
            return;
        }
        if (cur == -2 && first_tomb < 0) first_tomb = (int) idx;
    }
    if (first_tomb >= 0) ctx->panel_hash[first_tomb] = slot;
}

static void panel_hash_remove_slot(prefill_ctx *ctx, int slot) {
    prefill_panel_entry *p = &ctx->panels[slot];
    uint32_t h = panel_hash_key(p->layer_idx, p->expert_id, p->component);
    for (size_t step = 0; step < PREFILL_PANEL_HASH_SIZE; step++) {
        uint32_t idx = (h + (uint32_t) step) & (PREFILL_PANEL_HASH_SIZE - 1u);
        int cur = ctx->panel_hash[idx];
        if (cur == -1) return;
        if (cur == slot) {
            ctx->panel_hash[idx] = -2;
            return;
        }
    }
}

static prefill_panel_entry *panel_find(prefill_ctx *ctx, int layer_idx, int expert_id, int component) {
    uint32_t h = panel_hash_key(layer_idx, expert_id, component);
    for (size_t step = 0; step < PREFILL_PANEL_HASH_SIZE; step++) {
        uint32_t idx = (h + (uint32_t) step) & (PREFILL_PANEL_HASH_SIZE - 1u);
        int slot = ctx->panel_hash[idx];
        if (slot == -1) return NULL;
        if (slot >= 0) {
            prefill_panel_entry *p = &ctx->panels[slot];
            if (p->bytes && p->layer_idx == layer_idx &&
                p->expert_id == expert_id && p->component == component) {
                p->last_access = ++ctx->panel_access;
                return p;
            }
        }
    }
    return NULL;
}

static prefill_panel_entry *panel_insert(prefill_ctx *ctx, int layer_idx, int expert_id,
                                         int component, size_t nbytes) {
    if (nbytes > PREFILL_PANEL_CACHE_BYTES) { errno = ENOMEM; return NULL; }
    while (ctx->panel_bytes + nbytes > PREFILL_PANEL_CACHE_BYTES) {
        int old_slot = -1;
        for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
            if (ctx->panels[i].bytes &&
                (old_slot < 0 || ctx->panels[i].last_access < ctx->panels[old_slot].last_access)) {
                old_slot = (int) i;
            }
        }
        if (old_slot < 0) break;
        panel_hash_remove_slot(ctx, old_slot);
        ctx->panel_bytes -= ctx->panels[old_slot].nbytes;
        free(ctx->panels[old_slot].bytes);
        memset(&ctx->panels[old_slot], 0, sizeof(ctx->panels[old_slot]));
    }

    int victim = -1;
    for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
        if (!ctx->panels[i].bytes) { victim = (int) i; break; }
        if (victim < 0 || ctx->panels[i].last_access < ctx->panels[victim].last_access) {
            victim = (int) i;
        }
    }
    if (victim < 0) { errno = ENOMEM; return NULL; }
    if (ctx->panels[victim].bytes) {
        panel_hash_remove_slot(ctx, victim);
        ctx->panel_bytes -= ctx->panels[victim].nbytes;
        free(ctx->panels[victim].bytes);
        memset(&ctx->panels[victim], 0, sizeof(ctx->panels[victim]));
    }

    uint8_t *buf = malloc(nbytes);
    if (!buf) return NULL;
    prefill_panel_entry *p = &ctx->panels[victim];
    p->layer_idx = layer_idx;
    p->expert_id = expert_id;
    p->component = component;
    p->bytes = buf;
    p->nbytes = nbytes;
    p->last_access = ++ctx->panel_access;
    ctx->panel_bytes += nbytes;
    panel_hash_insert_slot(ctx, victim);
    return p;
}

static int prefill_stage_q2k_experts_layer(prefill_ctx *ctx, int layer_idx,
                                           const uint8_t *raw_all, size_t all_bytes,
                                           const int expert_ids[4], int component) {
    const size_t raw_expert = (2048u * 512u / 256u) * 84u; /* 344,064 B */
    const size_t per_expert = NPU_Q2K_EXPERT_BYTES;        /* 540,672 B */
    if (!ctx || !raw_all || all_bytes != 256u * raw_expert || (component != 0 && component != 1)) {
        errno = EINVAL;
        return -1;
    }
    uint8_t *dst = (uint8_t *) ctx->b_gu_buf.va;
    for (int h = 0; h < 4; h++) {
        int eid = expert_ids[h];
        if (eid < 0 || eid >= 256) { errno = EINVAL; return -1; }
        prefill_panel_entry *panel = panel_find(ctx, layer_idx, eid, component);
        if (!panel) {
            panel = panel_insert(ctx, layer_idx, eid, component, per_expert);
            if (!panel) return -1;
            if (q2k_pack_expert(raw_all + (size_t) eid * raw_expert,
                                512u, 2048u, NPU_F16_NS, panel->bytes) != per_expert) {
                errno = EIO;
                return -1;
            }
        }
        memcpy(dst + (size_t) h * per_expert, panel->bytes, per_expert);
    }
    return 0;
}

static int prefill_stage_down_experts_layer(prefill_ctx *ctx, int layer_idx,
                                            const uint8_t *down_exps_q4k,
                                            size_t down_exps_bytes, const int expert_ids[4]) {
    if (!ctx || !ctx->ready || !down_exps_q4k || !expert_ids) {
        errno = EINVAL;
        return -1;
    }
    const size_t raw_expert_bytes = (NPU_Q4M_DOWN_N * NPU_Q4M_DOWN_K / 256u) * 144u;
    const size_t packed_expert_bytes = q4k_pack_expert_bytes(NPU_Q4M_DOWN_N, NPU_Q4M_DOWN_K, NPU_Q4M_DOWN_NS);
    if (down_exps_bytes < 256u * raw_expert_bytes ||
        packed_expert_bytes * 4u != NPU_Q4M_DOWN_B_BYTES) {
        errno = EINVAL;
        return -1;
    }

    uint8_t *dst = (uint8_t *) ctx->b_down_buf.va;
    for (int h = 0; h < 4; h++) {
        int eid = expert_ids[h];
        if (eid < 0 || eid >= 256) { errno = ERANGE; return -1; }
        prefill_panel_entry *panel = panel_find(ctx, layer_idx, eid, 2);
        if (!panel) {
            panel = panel_insert(ctx, layer_idx, eid, 2, packed_expert_bytes);
            if (!panel) return -1;
            const uint8_t *src = down_exps_q4k + (size_t) eid * raw_expert_bytes;
            if (q4k_pack_expert(src, NPU_Q4M_DOWN_N, NPU_Q4M_DOWN_K, NPU_Q4M_DOWN_NS,
                                panel->bytes) != packed_expert_bytes) {
                errno = EIO;
                return -1;
            }
        }
        memcpy(dst + (size_t) h * packed_expert_bytes, panel->bytes, packed_expert_bytes);
    }
    return 0;
}

int prefill_stage_down_experts(prefill_ctx *ctx, const uint8_t *down_exps_q4k,
                               size_t down_exps_bytes, const int expert_ids[4]) {
    return prefill_stage_down_experts_layer(ctx, ctx ? ctx->layer_idx : 0,
                                            down_exps_q4k, down_exps_bytes, expert_ids);
}

/* ============================================================================
 * 4b. Zero-copy ASID0 Resident Expert Bundle Arena (0 B memcpy on cache hits!)
 * ============================================================================ */

static uint32_t arena_hash_key(int layer_idx, int expert_id) {
    uint32_t k = ((uint32_t) layer_idx << 8) ^ (uint32_t) expert_id;
    k ^= k >> 11;
    k *= 0x85ebca6bu;
    k ^= k >> 13;
    return k & (NPU_ARENA_HASH_SIZE - 1u);
}

static int ensure_expert_arena_alloc(prefill_ctx *ctx) {
    if (ctx->expert_arena_buf.va != NULL) return 0;
    if (ctx->arena_alloc_failed || ctx->arena_cap_bundles == 0) return -1;
    size_t total_bytes = ctx->arena_cap_bundles * NPU_BUNDLE_STRIDE;
    if (zhouyi_req_buf(ctx->dev, &ctx->expert_arena_buf, total_bytes, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_dev_addr_checked(ctx->dev, &ctx->expert_arena_buf, &ctx->expert_arena_base) != 0) {
        zhouyi_free_buf(ctx->dev, &ctx->expert_arena_buf);
        ctx->arena_alloc_failed = 1;
        return -1;
    }
    return 0;
}

int prefill_ensure_expert_bundle(prefill_ctx *ctx, int layer_idx, int expert_id,
                                 const uint8_t *gate_exps_q2k,
                                 const uint8_t *up_exps_q2k,
                                 const uint8_t *down_exps_q4k,
                                 int allow_cold_pack) {
    if (!ctx || !ctx->ready || layer_idx < 0 || layer_idx >= 40 ||
        expert_id < 0 || expert_id >= 256 ||
        !gate_exps_q2k || !up_exps_q2k || !down_exps_q4k) {
        return -1;
    }
    uint32_t h = arena_hash_key(layer_idx, expert_id);
    for (size_t step = 0; step < NPU_ARENA_HASH_SIZE; step++) {
        uint32_t idx = (h + (uint32_t) step) & (NPU_ARENA_HASH_SIZE - 1u);
        int slot = ctx->arena_hash[idx];
        if (slot == -1) break;
        if (ctx->arena_meta[slot].valid &&
            ctx->arena_meta[slot].layer_idx == layer_idx &&
            ctx->arena_meta[slot].expert_id == expert_id) {
            return slot;
        }
    }

    if (!allow_cold_pack) return -1;

    /* Balanced per-layer quota so all 40 layers get their top-18 hottest experts resident! */
    if (ctx->arena_used_bundles >= ctx->arena_cap_bundles ||
        ctx->arena_layer_used[layer_idx] >= NPU_ARENA_PER_LAYER) {
        return -1;
    }
    if (ensure_expert_arena_alloc(ctx) != 0) return -1;

    const size_t raw_gu   = (2048u * 512u / 256u) * 84u;
    const size_t raw_down = (512u * 2048u / 256u) * 144u;
    uint8_t *stage = ctx->bundle_stage_scratch;
    if (q2k_pack_expert(gate_exps_q2k + (size_t) expert_id * raw_gu,
                        512u, 2048u, 3u, stage + NPU_BUNDLE_GATE_OFF) != 540672u ||
        q2k_pack_expert(up_exps_q2k + (size_t) expert_id * raw_gu,
                        512u, 2048u, 3u, stage + NPU_BUNDLE_UP_OFF) != 540672u ||
        q4k_pack_expert(down_exps_q4k + (size_t) expert_id * raw_down,
                        2048u, 512u, 3u, stage + NPU_BUNDLE_DOWN_OFF) != 660480u) {
        return -1;
    }

    int slot = (int) ctx->arena_used_bundles++;
    memcpy((uint8_t *) ctx->expert_arena_buf.va + (size_t) slot * NPU_BUNDLE_STRIDE,
           stage, NPU_BUNDLE_RAW_BYTES);
    ctx->arena_meta[slot].layer_idx = layer_idx;
    ctx->arena_meta[slot].expert_id = expert_id;
    ctx->arena_meta[slot].valid = 1;
    ctx->arena_layer_used[layer_idx]++;

    for (size_t step = 0; step < NPU_ARENA_HASH_SIZE; step++) {
        uint32_t idx = (h + (uint32_t) step) & (NPU_ARENA_HASH_SIZE - 1u);
        if (ctx->arena_hash[idx] == -1) {
            ctx->arena_hash[idx] = slot;
            break;
        }
    }
    return slot;
}

static int run_q2k_gu_fused_arena(prefill_ctx *ctx, const uint32_t g_heads[4]) {
    zhouyi_dev *dev = ctx->dev;
    uint32_t a_addr = 0, c_addr = 0, desc_addr = 0;
    if (ctx->c_gu_buf.nbytes < 2u * NPU_F16_C_BYTES ||
        zhouyi_dev_addr_checked(dev, &ctx->a_gu_buf, &a_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->c_gu_buf, &c_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->gu_job.desc_buf, &desc_addr) != 0) {
        return -1;
    }
    if ((uint64_t) c_addr + 2u * NPU_F16_C_BYTES > ZHOUYI_ASID0_LIMIT) {
        errno = ERANGE;
        return -1;
    }
    for (int h = 0; h < 4; h++) {
        if ((uint64_t) g_heads[h] + 2u * NPU_Q2K_EXPERT_BYTES > ZHOUYI_ASID0_LIMIT) {
            errno = ERANGE;
            return -1;
        }
    }
    npu_q4m_plan plan;
    if (npu_build_q2k_gu_plan(&plan, a_addr, (size_t) ctx->a_gu_buf.nbytes,
                              g_heads[0], NPU_Q2K_B_BYTES,
                              c_addr, (size_t) ctx->c_gu_buf.nbytes, desc_addr) != 0) {
        return -1;
    }
    plan.c_need_bytes = 2u * NPU_F16_C_BYTES;
    /* Concatenate 11 gate N-groups + 11 up N-groups = 22 contiguous groups ({8, 7, 7} across 3 TECs/head)! */
    const uint32_t b_group      = 16u * ZHOUYI_Q2K_SLICE_BYTES;
    const uint32_t c_group      = 2u * NPU_F16_NS * 768u;
    const uint32_t c_fused_head = 22u * c_group;
    const uint32_t ng_piece[3]  = {8u, 7u, 7u};
    for (uint32_t i = 0; i < 12u; i++) {
        uint32_t h = i / 3u, pc = i % 3u, g0 = 0;
        for (uint32_t p = 0; p < pc; p++) g0 += ng_piece[p];
        plan.words[i][1] = g_heads[h] + g0 * b_group;
        plan.words[i][2] = c_addr + h * c_fused_head + g0 * c_group;
        plan.words[i][8] = ng_piece[pc];
    }
    plan.words[12][1] = g_heads[0];
    return npu_job_exec_prepared(&ctx->gu_job, &plan,
                                 &ctx->a_gu_buf, &ctx->expert_arena_buf, &ctx->c_gu_buf);
}

static int run_q4m_down_arena(prefill_ctx *ctx, const uint32_t b_heads[4]) {
    zhouyi_dev *dev = ctx->dev;
    uint32_t a_addr = 0, c_addr = 0, desc_addr = 0;
    if (zhouyi_dev_addr_checked(dev, &ctx->a_buf, &a_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->c_buf, &c_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->job.desc_buf, &desc_addr) != 0) {
        return -1;
    }
    npu_q4m_plan plan;
    if (npu_build_q4m_down_plan(&plan, a_addr, (size_t) ctx->a_buf.nbytes,
                                b_heads[0], NPU_Q4M_DOWN_B_BYTES,
                                c_addr, (size_t) ctx->c_buf.nbytes, desc_addr) != 0) {
        return -1;
    }
    const uint32_t b_grp_bytes = 15360u;
    const uint32_t ng_piece[3] = {15u, 14u, 14u};
    for (uint32_t i = 0; i < 12u; i++) {
        uint32_t h = i / 3u, pc = i % 3u, g0 = 0;
        for (uint32_t p = 0; p < pc; p++) g0 += ng_piece[p];
        plan.words[i][1] = b_heads[h] + g0 * b_grp_bytes;
    }
    plan.words[12][1] = b_heads[0];
    return npu_job_exec_prepared(&ctx->job, &plan,
                                 &ctx->a_buf, &ctx->expert_arena_buf, &ctx->c_buf);
}

/* ============================================================================
 * 5. Routed MoE & Resident Dense Q8_0 NPU Execution + Persistent Worker Thread
 * ============================================================================ */

/* Pack gathered row pointers `row_ptrs[0..rows-1]` directly into A DMA slice layout (zero gu_inputs memcpy!) */
static void pack_a_slices_ptrs(const float *const *row_ptrs, size_t rows, size_t K,
                               int use_q8k_recon, uint16_t *packed_base, size_t head) {
    float recon_buf[24 * 2048];
    const float *eff_ptrs[24];
    for (size_t r = 0; r < rows; r++) {
        if (use_q8k_recon) {
            recon_rows_q8k(row_ptrs[r], recon_buf + r * K, 1u, K);
            eff_ptrs[r] = recon_buf + r * K;
        } else {
            eff_ptrs[r] = row_ptrs[r];
        }
    }
    const size_t rb = 2u, ks = 32u, nslices = K / 128u;
    uint16_t *dst = packed_base + head * nslices * rb * ks * 48u;
    for (size_t slice = 0; slice < nslices; slice++) {
        const size_t k_base = slice * 128u;
        for (size_t rblk = 0; rblk < rb; rblk++) {
            const size_t row_base = rblk * 12u;
            for (size_t kk = 0; kk < ks; kk++) {
                const size_t k_off = k_base + kk * 4u;
                for (size_t r = 0; r < 12u; r++) {
                    size_t row = row_base + r;
                    if (row < rows) {
                        const float *src = eff_ptrs[row] + k_off;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                        float16x4_t h4 = vcvt_f16_f32(vld1q_f32(src));
                        vst1_u16(dst, vreinterpret_u16_f16(h4));
#else
                        for (size_t k = 0; k < 4u; k++) dst[k] = q4k_f32_to_f16(src[k]);
#endif
                    } else {
                        uint64_t z = 0;
                        memcpy(dst, &z, 8u);
                    }
                    dst += 4u;
                }
            }
        }
    }
}

static int run_routed_tiles_internal(prefill_ctx *ctx, int layer_idx,
                                     const float *input, size_t n_rows,
                                     const npu_moe_tile *tiles, size_t n_tiles,
                                     const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                                     const uint8_t *down_exps_q4k, float *routed_accum,
                                     int use_q8k_recon) {
    if (!ctx || !ctx->dev || !ctx->ready || !input || !tiles || !routed_accum ||
        !gate_exps_q2k || !up_exps_q2k || !down_exps_q4k) {
        errno = EINVAL;
        return -1;
    }
    if (ctx->dev->quarantined || ctx->dev->unknown_jobs > 0) {
        errno = EBUSY;
        return -1;
    }
    /* Validate the entire batch before touching output or starting a job. */
    if (n_rows > SIZE_MAX / (2048u * sizeof(float))) { errno = ERANGE; return -1; }
    for (size_t i = 0; i < n_tiles; i++) {
        const npu_moe_tile *t = &tiles[i];
        if (t->count < 1 || t->count > 24 || t->expert_id < 0 || t->expert_id >= 256 ||
            (t->arena_slot >= 0 && (size_t) t->arena_slot >= ctx->arena_used_bundles)) {
            errno = EINVAL;
            return -1;
        }
        for (int r = 0; r < t->count; r++) {
            if (t->rows[r] < 0 || (size_t) t->rows[r] >= n_rows || !isfinite(t->weights[r])) {
                errno = EINVAL;
                return -1;
            }
        }
    }
    memset(routed_accum, 0, n_rows * 2048u * sizeof(float));
    if (n_tiles == 0) return 0;

    const size_t raw_gu   = (2048u * 512u / 256u) * 84u;
    const size_t raw_down = (512u * 2048u / 256u) * 144u;
    float *gate_out  = ctx->gate_out_scratch;
    float *up_out    = ctx->up_out_scratch;
    float *activated = ctx->act_scratch;
    float *down_out  = ctx->down_out_scratch;

    for (size_t gbase = 0; gbase < n_tiles; gbase += 4u) {
        int expert_ids[4], arena_slots[4], counts[4];
        size_t active_heads = (n_tiles - gbase >= 4u) ? 4u : (n_tiles - gbase);
        int all_in_arena = 1;

        for (int h = 0; h < 4; h++) {
            if ((size_t) h < active_heads) {
                const npu_moe_tile *tl = &tiles[gbase + (size_t) h];
                expert_ids[h] = tl->expert_id;
                arena_slots[h] = tl->arena_slot;
                if (arena_slots[h] < 0) all_in_arena = 0;
                counts[h] = tl->count;
                const float *row_ptrs[24];
                for (int r = 0; r < counts[h]; r++) {
                    row_ptrs[r] = input + (size_t) tl->rows[r] * 2048u;
                }
                pack_a_slices_ptrs(row_ptrs, (size_t) counts[h], 2048u, use_q8k_recon,
                                   (uint16_t *) ctx->a_gu_buf.va, (size_t) h);
            } else {
                expert_ids[h] = expert_ids[0];
                arena_slots[h] = arena_slots[0];
                counts[h] = 0;
                pack_a_slices_ptrs(NULL, 0u, 2048u, 0,
                                   (uint16_t *) ctx->a_gu_buf.va, (size_t) h);
            }
        }

        const float *c_gu_va = (const float *) ctx->c_gu_buf.va;
        const float *c_dn_va = (const float *) ctx->c_buf.va;

        if (all_in_arena) {
            uint32_t g_addrs[4], d_addrs[4];
            for (int h = 0; h < 4; h++) {
                uint32_t base_a = ctx->expert_arena_base + (uint32_t) arena_slots[h] * NPU_BUNDLE_STRIDE;
                g_addrs[h] = base_a + NPU_BUNDLE_GATE_OFF;
                d_addrs[h] = base_a + NPU_BUNDLE_DOWN_OFF;
            }
            if (run_q2k_gu_fused_arena(ctx, g_addrs) != 0) return -1;
            ctx->completed_gate_jobs++;
            ctx->completed_up_jobs++;
            ctx->completed_jobs++;
            const size_t c_half_floats = NPU_F16_C_BYTES / 16u;
            for (size_t h = 0; h < active_heads; h++) {
                const float *ch = c_gu_va + h * (2u * c_half_floats);
                unpack_c_tiles_direct(ch,                 NPU_F16_NGROUPS, 2u, NPU_F16_NS,
                                      (size_t) counts[h], 512u, gate_out + h * 24u * 512u);
                unpack_c_tiles_direct(ch + c_half_floats, NPU_F16_NGROUPS, 2u, NPU_F16_NS,
                                      (size_t) counts[h], 512u, up_out   + h * 24u * 512u);
            }

            for (int h = 0; h < 4; h++) {
                float *h_act = activated + (size_t) h * 24u * 512u;
                if ((size_t) h < active_heads) {
                    for (int r = 0; r < counts[h]; r++) {
                        size_t base = ((size_t) h * 24u + (size_t) r) * 512u;
                        for (int i = 0; i < 512; i++) {
                            float g = gate_out[base + (size_t) i];
                            float u = up_out[base + (size_t) i];
                            float v = (g / (1.0f + expf(-g))) * u;
                            if (!isfinite(v)) { errno = EDOM; return -1; }
                            h_act[(size_t) r * 512u + (size_t) i] = v;
                        }
                    }
                    if (use_q8k_recon && counts[h] > 0) {
                        recon_rows_q8k(h_act, h_act, (size_t) counts[h], 512u);
                    }
                    pack_a_slices_f32_fast(h_act, (size_t) counts[h], 512u,
                                           (uint16_t *) ctx->a_buf.va, (size_t) h);
                } else {
                    pack_a_slices_f32_fast(h_act, 0u, 512u,
                                           (uint16_t *) ctx->a_buf.va, (size_t) h);
                }
            }

            if (run_q4m_down_arena(ctx, d_addrs) != 0) return -1;
            ctx->completed_down_jobs++; ctx->completed_jobs++;
        } else {
            if (prefill_stage_q2k_experts_layer(ctx, layer_idx, gate_exps_q2k,
                                                256u * raw_gu, expert_ids, 0) != 0 ||
                npu_job_run_q2k_gu(&ctx->gu_job, &ctx->a_gu_buf, &ctx->b_gu_buf, &ctx->c_gu_buf) != 0) {
                return -1;
            }
            ctx->completed_gate_jobs++; ctx->completed_jobs++;
            for (size_t h = 0; h < active_heads; h++) {
                unpack_c_tiles_direct(c_gu_va + h * (NPU_F16_C_BYTES / 16u),
                                      NPU_F16_NGROUPS, 2u, NPU_F16_NS,
                                      (size_t) counts[h], 512u,
                                      gate_out + h * 24u * 512u);
            }

            if (prefill_stage_q2k_experts_layer(ctx, layer_idx, up_exps_q2k,
                                                256u * raw_gu, expert_ids, 1) != 0 ||
                npu_job_run_q2k_gu(&ctx->gu_job, &ctx->a_gu_buf, &ctx->b_gu_buf, &ctx->c_gu_buf) != 0) {
                return -1;
            }
            ctx->completed_up_jobs++; ctx->completed_jobs++;
            for (size_t h = 0; h < active_heads; h++) {
                unpack_c_tiles_direct(c_gu_va + h * (NPU_F16_C_BYTES / 16u),
                                      NPU_F16_NGROUPS, 2u, NPU_F16_NS,
                                      (size_t) counts[h], 512u,
                                      up_out + h * 24u * 512u);
            }

            for (int h = 0; h < 4; h++) {
                float *h_act = activated + (size_t) h * 24u * 512u;
                if ((size_t) h < active_heads) {
                    for (int r = 0; r < counts[h]; r++) {
                        size_t base = ((size_t) h * 24u + (size_t) r) * 512u;
                        for (int i = 0; i < 512; i++) {
                            float g = gate_out[base + (size_t) i];
                            float u = up_out[base + (size_t) i];
                            float v = (g / (1.0f + expf(-g))) * u;
                            if (!isfinite(v)) { errno = EDOM; return -1; }
                            h_act[(size_t) r * 512u + (size_t) i] = v;
                        }
                    }
                    if (use_q8k_recon && counts[h] > 0) {
                        recon_rows_q8k(h_act, h_act, (size_t) counts[h], 512u);
                    }
                    pack_a_slices_f32_fast(h_act, (size_t) counts[h], 512u,
                                           (uint16_t *) ctx->a_buf.va, (size_t) h);
                } else {
                    pack_a_slices_f32_fast(h_act, 0u, 512u,
                                           (uint16_t *) ctx->a_buf.va, (size_t) h);
                }
            }

            if (prefill_stage_down_experts_layer(ctx, layer_idx, down_exps_q4k,
                                                 256u * raw_down, expert_ids) != 0 ||
                npu_job_run_q4m_down(&ctx->job, &ctx->a_buf, &ctx->b_down_buf, &ctx->c_buf) != 0) {
                return -1;
            }
            ctx->completed_down_jobs++; ctx->completed_jobs++;
        }
        for (size_t h = 0; h < active_heads; h++) {
            unpack_c_tiles_direct(c_dn_va + h * (NPU_Q4M_DOWN_C_BYTES / 16u),
                                  43u, 2u, NPU_Q4M_DOWN_NS,
                                  (size_t) counts[h], 2048u,
                                  down_out + h * 24u * 2048u);
        }

        for (size_t h = 0; h < active_heads; h++) {
            const npu_moe_tile *tl = &tiles[gbase + h];
            for (int r = 0; r < counts[h]; r++) {
                float *dst = routed_accum + (size_t) tl->rows[r] * 2048u;
                const float *src = down_out + (h * 24u + (size_t) r) * 2048u;
                float weight = tl->weights[r];
                for (int d = 0; d < 2048; d++) {
                    if (!isfinite(src[d])) { errno = EDOM; return -1; }
                    dst[d] += weight * src[d];
                }
            }
            ctx->routed_npu_rows += (uint64_t) counts[h];
        }
    }
    return 0;
}

int prefill_run_routed_tiles(prefill_ctx *ctx, int layer_idx,
                             const float *input, size_t n_rows,
                             const npu_moe_tile *tiles, size_t n_tiles,
                             const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                             const uint8_t *down_exps_q4k, float *routed_accum) {
    return run_routed_tiles_internal(ctx, layer_idx, input, n_rows, tiles, n_tiles,
                                     gate_exps_q2k, up_exps_q2k, down_exps_q4k,
                                     routed_accum, 1);
}

int prefill_run_routed_moe(prefill_ctx *ctx,
                           const float *input, size_t n_rows,
                           const int *selected_ids, const float *selected_weights,
                           const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                           const uint8_t *down_exps_q4k, float *routed_output) {
    if (!ctx || !ctx->dev || !ctx->ready || !input || !selected_ids || !selected_weights ||
        !gate_exps_q2k || !up_exps_q2k || !down_exps_q4k || !routed_output) {
        errno = EINVAL;
        return -1;
    }
    if (ctx->dev->quarantined || ctx->dev->unknown_jobs > 0 || n_rows != 24u) {
        errno = ENOSYS;
        return -1;
    }

    int rows_by_expert[256][24];
    float weights_by_expert[256][24];
    uint8_t row_count[256];
    memset(row_count, 0, sizeof(row_count));
    for (size_t t = 0; t < n_rows; t++) {
        for (int k = 0; k < 8; k++) {
            int eid = selected_ids[t * 8u + (size_t) k];
            float w = selected_weights[t * 8u + (size_t) k];
            if (eid < 0 || eid >= 256 || !isfinite(w)) { errno = EINVAL; return -1; }
            if (row_count[eid] >= 24u) { errno = ERANGE; return -1; }
            rows_by_expert[eid][row_count[eid]] = (int) t;
            weights_by_expert[eid][row_count[eid]] = w;
            row_count[eid]++;
        }
    }

    npu_moe_tile tiles[256];
    size_t n_tiles = 0;
    for (int e = 0; e < 256; e++) {
        if (row_count[e]) {
            if (row_count[e] != 24u) { errno = ENOSYS; return -1; }
            tiles[n_tiles].expert_id = e;
            tiles[n_tiles].arena_slot = prefill_ensure_expert_bundle(ctx, ctx->layer_idx, e,
                                                                     gate_exps_q2k, up_exps_q2k,
                                                                     down_exps_q4k, 1);
            tiles[n_tiles].count = 24;
            memcpy(tiles[n_tiles].rows, rows_by_expert[e], 24u * sizeof(int));
            memcpy(tiles[n_tiles].weights, weights_by_expert[e], 24u * sizeof(float));
            n_tiles++;
        }
    }

    float *tmp = calloc(n_rows * 2048u, sizeof(float));
    if (!tmp) return -1;
    int rc = run_routed_tiles_internal(ctx, ctx->layer_idx, input, n_rows, tiles, n_tiles,
                                       gate_exps_q2k, up_exps_q2k, down_exps_q4k,
                                       tmp, 0);
    if (rc == 0) {
        memcpy(routed_output, tmp, n_rows * 2048u * sizeof(float));
    }
    free(tmp);
    return rc;
}

/* Ensure resident dense Q8_0 panel is packed in ASID0 on main thread before async submit */
static int ensure_dense_q8_resident(prefill_ctx *ctx, int slot_id,
                                    const uint8_t *B_q8, size_t N, size_t K,
                                    int allow_cold_pack) {
    if (!ctx || !ctx->dev || !ctx->ready || slot_id < 0 || slot_id >= (int) NPU_DENSE_SLOTS ||
        !B_q8 || N == 0 || K == 0 || K > NPU_DENSE_MAX_K || N > NPU_DENSE_MAX_N || (K % 128u) != 0) {
        errno = EINVAL;
        return -1;
    }
    if (ctx->dev->quarantined || ctx->dev->unknown_jobs > 0 || ctx->dense_q8_failed[slot_id]) {
        errno = EBUSY;
        return -1;
    }
    zhouyi_buf *wb = &ctx->dense_q8_bufs[slot_id];
    size_t need = q8_0_pack_q8f_bytes(N, K, 3u);
    if (wb->va != NULL) {
        return wb->nbytes >= need ? 0 : -1;
    }
    if (!allow_cold_pack) {
        errno = EAGAIN;
        return -1;
    }
    if (ctx->dense_q8_bytes + need > ctx->dense_q8_budget) {
        ctx->dense_q8_failed[slot_id] = 1;
        errno = ENOSPC;
        return -1;
    }
    if (zhouyi_req_buf(ctx->dev, wb, need, AIPU_MM_DATA_TYPE_REUSE) != 0) {
        ctx->dense_q8_failed[slot_id] = 1;
        return -1;
    }
    /* Pack into cached host buffer first, then burst-copy into write-combine DMA memory */
    uint8_t *stage = malloc(need);
    if (!stage) {
        zhouyi_free_buf(ctx->dev, wb);
        ctx->dense_q8_failed[slot_id] = 1;
        return -1;
    }
    if (q8_0_pack_q8f_matrix(B_q8, N, K, 3u, stage) != need) {
        free(stage);
        zhouyi_free_buf(ctx->dev, wb);
        ctx->dense_q8_failed[slot_id] = 1;
        return -1;
    }
    memcpy(wb->va, stage, need);
    free(stage);
    ctx->dense_q8_bytes += need;
    return 0;
}

static int run_dense_q8_0_prepared(prefill_ctx *ctx, int slot_id,
                                   const float *A, float *C,
                                   size_t M, size_t N, size_t K,
                                   int allow_omp) {
    zhouyi_dev *dev = ctx->dev;
    zhouyi_buf *b_buf = &ctx->dense_q8_bufs[slot_id];
    uint32_t a_addr = 0, b_addr = 0, c_addr = 0, desc_addr = 0;
    if (zhouyi_dev_addr_checked(dev, &ctx->a_dense_buf, &a_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, b_buf, &b_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->c_dense_buf, &c_addr) != 0 ||
        zhouyi_dev_addr_checked(dev, &ctx->dense_job.desc_buf, &desc_addr) != 0) {
        return -1;
    }

    const size_t ng_total = (N + 47u) / 48u;
    float *a_recon = ctx->dense_a_scratch; /* NPU_DENSE_MAX_ROWS * NPU_DENSE_MAX_K floats */

    size_t r0 = 0;
    while (r0 < M) {
        size_t rem = M - r0;
        size_t chunk_m = rem;
        if (chunk_m > NPU_DENSE_MAX_ROWS) {
            size_t half_even = (((rem + 1u) / 2u + 23u) / 24u) * 24u;
            chunk_m = (half_even <= NPU_DENSE_MAX_ROWS) ? half_even : NPU_DENSE_MAX_ROWS;
        }
        uint32_t nrb = (uint32_t)(((chunk_m + 23u) / 24u) * 2u);
        if (nrb < 2u) nrb = 2u;

        npu_q4m_plan plan;
        if (npu_build_q8f_dense_plan(&plan, N, K, nrb,
                                     a_addr, (size_t) ctx->a_dense_buf.nbytes,
                                     b_addr, (size_t) b_buf->nbytes,
                                     c_addr, (size_t) ctx->c_dense_buf.nbytes,
                                     desc_addr) != 0) {
            return -1;
        }

        if (allow_omp && chunk_m >= 48u) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
            for (size_t r = 0; r < chunk_m; r++) {
                recon_rows_q8_0(A + (r0 + r) * K, a_recon + r * K, 1u, K);
            }
        } else {
            recon_rows_q8_0(A + r0 * K, a_recon, chunk_m, K);
        }
        pack_a_slices_f32_nrb(a_recon, chunk_m, K, (size_t) nrb,
                              (uint16_t *) ctx->a_dense_buf.va, 0u);

        if (npu_job_exec_prepared(&ctx->dense_job, &plan,
                                  &ctx->a_dense_buf, b_buf, &ctx->c_dense_buf) != 0) {
            return -1;
        }
        ctx->completed_dense_jobs++;
        ctx->completed_jobs++;

        float *c_dst = C + r0 * N;
        const size_t active_nrb = (chunk_m + 11u) / 12u;
        const size_t max_rb = active_nrb < (size_t) nrb ? active_nrb : (size_t) nrb;
        if (allow_omp && ng_total >= 8u) {
            int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel())
#endif
            for (size_t g = 0; g < ng_total; g++) {
                float grp_buf[NPU_DENSE_MAX_NRB * 3u * 192u];
                const uint8_t *g_src = (const uint8_t *) ctx->c_dense_buf.va + g * (size_t) nrb * 2304u;
                fast_copy_from_uncached(grp_buf, g_src, max_rb * 2304u);
                for (size_t rb = 0; rb < max_rb; rb++) {
                    for (size_t s = 0; s < 3u; s++) {
                        const float *strip = grp_buf + (rb * 3u + s) * 192u;
                        for (size_t i = 0; i < 3u; i++) {
                            for (size_t j = 0; j < 4u; j++) {
                                size_t col = (g * 3u + s) * 16u + j * 4u;
                                if (col >= N) continue;
                                size_t n_copy = (col + 4u <= N) ? 4u : (N - col);
                                for (size_t r = 0; r < 4u; r++) {
                                    size_t row = rb * 12u + i * 4u + r;
                                    if (row >= chunk_m) continue;
                                    const float *src4 = strip + ((i * 4u + j) * 4u + r) * 4u;
                                    for (size_t k = 0; k < n_copy; k++) {
                                        if (!isfinite(src4[k])) bad = 1;
                                        c_dst[row * N + col + k] = src4[k];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (bad) { errno = EDOM; return -1; }
        } else {
            unpack_c_tiles_direct((const float *) ctx->c_dense_buf.va,
                                  ng_total, (size_t) nrb, 3u, chunk_m, N, c_dst);
            for (size_t i = 0; i < chunk_m * N; i++) {
                if (!isfinite(c_dst[i])) { errno = EDOM; return -1; }
            }
        }
        r0 += chunk_m;
    }
    return 0;
}

int npu_run_dense_q8_0(prefill_ctx *ctx, int slot_id,
                       const float *A, const uint8_t *B_q8, float *C,
                       size_t M, size_t N, size_t K) {
    if (M < NPU_DENSE_MIN_ROWS || N < NPU_DENSE_MIN_N) { errno = ENOSYS; return -1; }
    if (ensure_dense_q8_resident(ctx, slot_id, B_q8, N, K, M >= NPU_DENSE_COLD_MIN_ROWS) != 0) return -1;
    return run_dense_q8_0_prepared(ctx, slot_id, A, C, M, N, K, 1);
}

/* One slot, from reservation through result consumption. Protected by worker_mu.
 * The successful submitter owns the matching wait. As with the synchronous paths,
 * callers must serialize context lifetime and must not mix in other device users. */
enum npu_async_state {
    NPU_ASYNC_IDLE,
    NPU_ASYNC_DENSE,
    NPU_ASYNC_ROUTED,
    NPU_ASYNC_PREPARING,
    NPU_ASYNC_DONE,
};

static int npu_async_dispatched(int state) {
    return state == NPU_ASYNC_DENSE || state == NPU_ASYNC_ROUTED;
}

static int npu_async_pending(int state) {
    return state == NPU_ASYNC_PREPARING || npu_async_dispatched(state);
}

static void *npu_worker_main(void *arg) {
    prefill_ctx *ctx = (prefill_ctx *) arg;
    pthread_mutex_lock(&ctx->worker_mu);
    while (!ctx->worker_stop) {
        while (!npu_async_dispatched(ctx->worker_cmd) && !ctx->worker_stop) {
            pthread_cond_wait(&ctx->worker_cv_req, &ctx->worker_mu);
        }
        if (ctx->worker_stop) break;
        int cmd = ctx->worker_cmd;
        pthread_mutex_unlock(&ctx->worker_mu);

        int rc = -1;
        if (cmd == NPU_ASYNC_DENSE) {
            rc = run_dense_q8_0_prepared(ctx, ctx->async_slot_id,
                                         ctx->async_A, ctx->async_C,
                                         ctx->async_M, ctx->async_N, ctx->async_K, 0);
        } else if (cmd == NPU_ASYNC_ROUTED) {
            rc = prefill_run_routed_tiles(ctx, ctx->async_layer_idx,
                                          ctx->async_moe_in, ctx->async_moe_rows,
                                          ctx->async_tiles, ctx->async_n_tiles,
                                          ctx->async_gate_q2k, ctx->async_up_q2k,
                                          ctx->async_down_q4k, ctx->async_moe_accum);
        }

        pthread_mutex_lock(&ctx->worker_mu);
        if (cmd == NPU_ASYNC_ROUTED) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            ctx->route_done_ms = ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
        }
        ctx->worker_rc = rc;
        ctx->worker_cmd = NPU_ASYNC_DONE;
        pthread_cond_broadcast(&ctx->worker_cv_done);
    }
    pthread_mutex_unlock(&ctx->worker_mu);
    return NULL;
}

int npu_submit_dense_q8_0_async(prefill_ctx *ctx, int slot_id,
                                const float *A, const uint8_t *B_q8, float *C,
                                size_t M, size_t N, size_t K) {
    if (!ctx || !ctx->worker_alive) { errno = ENOSYS; return -1; }
    pthread_mutex_lock(&ctx->worker_mu);
    if (ctx->worker_cmd != NPU_ASYNC_IDLE) {
        pthread_mutex_unlock(&ctx->worker_mu);
        errno = EBUSY;
        return -1;
    }
    if (M < NPU_DENSE_MIN_ROWS || N < NPU_DENSE_MIN_N) {
        pthread_mutex_unlock(&ctx->worker_mu);
        errno = ENOSYS;
        return -1;
    }
    /* Reserve before reading device state or touching residency. Do not hold
     * worker_mu across allocation, packing or copies; concurrent submits fail fast. */
    ctx->worker_cmd = NPU_ASYNC_PREPARING;
    pthread_mutex_unlock(&ctx->worker_mu);
    int rc = ensure_dense_q8_resident(ctx, slot_id, B_q8, N, K, M >= NPU_DENSE_COLD_MIN_ROWS);
    pthread_mutex_lock(&ctx->worker_mu);
    if (rc != 0) {
        ctx->worker_cmd = NPU_ASYNC_IDLE;
        pthread_cond_broadcast(&ctx->worker_cv_done);
        pthread_mutex_unlock(&ctx->worker_mu);
        return -1;
    }
    ctx->async_slot_id = slot_id;
    ctx->async_A = A;
    ctx->async_B_q8 = B_q8;
    ctx->async_C = C;
    ctx->async_M = M;
    ctx->async_N = N;
    ctx->async_K = K;
    ctx->worker_cmd = NPU_ASYNC_DENSE;
    pthread_cond_signal(&ctx->worker_cv_req);
    pthread_mutex_unlock(&ctx->worker_mu);
    return 0;
}

int prefill_submit_routed_tiles_async(prefill_ctx *ctx, int layer_idx,
                                      const float *input, size_t n_rows,
                                      const npu_moe_tile *tiles, size_t n_tiles,
                                      const uint8_t *gate_exps_q2k, const uint8_t *up_exps_q2k,
                                      const uint8_t *down_exps_q4k, float *routed_accum) {
    if (!ctx || !ctx->worker_alive) { errno = ENOSYS; return -1; }
    pthread_mutex_lock(&ctx->worker_mu);
    if (ctx->worker_cmd != NPU_ASYNC_IDLE) {
        pthread_mutex_unlock(&ctx->worker_mu);
        errno = EBUSY;
        return -1;
    }
    if (!ctx->ready || !ctx->dev || ctx->dev->quarantined ||
        ctx->dev->unknown_jobs > 0 || n_tiles == 0) {
        pthread_mutex_unlock(&ctx->worker_mu);
        errno = ENOSYS;
        return -1;
    }
    ctx->async_layer_idx = layer_idx;
    ctx->async_moe_in = input;
    ctx->async_moe_rows = n_rows;
    ctx->async_tiles = tiles;
    ctx->async_n_tiles = n_tiles;
    ctx->async_gate_q2k = gate_exps_q2k;
    ctx->async_up_q2k = up_exps_q2k;
    ctx->async_down_q4k = down_exps_q4k;
    ctx->async_moe_accum = routed_accum;
    ctx->worker_cmd = NPU_ASYNC_ROUTED;
    pthread_cond_signal(&ctx->worker_cv_req);
    pthread_mutex_unlock(&ctx->worker_mu);
    return 0;
}

int npu_wait_async(prefill_ctx *ctx) {
    if (!ctx || !ctx->worker_alive) { errno = EINVAL; return -1; }
    pthread_mutex_lock(&ctx->worker_mu);
    while (npu_async_pending(ctx->worker_cmd)) {
        pthread_cond_wait(&ctx->worker_cv_done, &ctx->worker_mu);
    }
    if (ctx->worker_cmd != NPU_ASYNC_DONE) {
        pthread_mutex_unlock(&ctx->worker_mu);
        errno = EINVAL;
        return -1;
    }
    int rc = ctx->worker_rc;
    ctx->worker_cmd = NPU_ASYNC_IDLE;
    pthread_mutex_unlock(&ctx->worker_mu);
    return rc;
}

int prefill_init(prefill_ctx *ctx, zhouyi_dev *dev, int layer_idx, const char *asset_dir) {
    if (!ctx || !dev || layer_idx < 0 || layer_idx >= 40) {
        errno = EINVAL;
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->dev = dev;
    ctx->layer_idx = layer_idx;
    for (size_t i = 0; i < PREFILL_PANEL_HASH_SIZE; i++) ctx->panel_hash[i] = -1;
    for (size_t i = 0; i < NPU_ARENA_HASH_SIZE; i++)     ctx->arena_hash[i] = -1;

    ctx->arena_cap_bundles = NPU_ARENA_MAX_BUNDLES;
    const char *env_exp_mb = getenv("QWEN4_NPU_EXPERT_MB");
    if (env_exp_mb && env_exp_mb[0]) {
        long mb = strtol(env_exp_mb, NULL, 10);
        if (mb <= 0) ctx->arena_cap_bundles = 0;
        else {
            size_t cap = ((size_t) mb * 1024ULL * 1024ULL) / NPU_BUNDLE_STRIDE;
            ctx->arena_cap_bundles = cap > NPU_ARENA_MAX_BUNDLES ? NPU_ARENA_MAX_BUNDLES : cap;
        }
    }

    ctx->dense_q8_budget = NPU_DENSE_DEFAULT_BUDGET;
    const char *env_mb = getenv("QWEN4_NPU_DENSE_MB");
    if (env_mb && env_mb[0]) {
        long mb = strtol(env_mb, NULL, 10);
        if (mb >= 0) ctx->dense_q8_budget = (size_t) mb * 1024ULL * 1024ULL;
    }

    if (npu_job_init(&ctx->job, dev) != 0) return -1;
    if (npu_job_init(&ctx->gu_job, dev) != 0)    { prefill_cleanup(ctx); return -1; }
    if (npu_job_init(&ctx->dense_job, dev) != 0) { prefill_cleanup(ctx); return -1; }

    if (npu_job_load_pinned_q4m(&ctx->job, asset_dir) != 0 ||
        npu_job_load_generated(&ctx->gu_job, ZHOUYI_KERN_Q2K) != 0 ||
        npu_job_load_generated(&ctx->dense_job, ZHOUYI_KERN_Q8F) != 0) {
        prefill_cleanup(ctx);
        return -1;
    }

    if (zhouyi_req_buf(dev, &ctx->a_gu_buf,    NPU_F16_A_BYTES,      AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->b_gu_buf,    NPU_Q2K_B_BYTES,      AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->c_gu_buf,    2u * NPU_F16_C_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->a_buf,       NPU_Q4M_DOWN_A_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->b_down_buf,  NPU_Q4M_DOWN_B_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->c_buf,       NPU_Q4M_DOWN_C_BYTES, AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->a_dense_buf, NPU_DENSE_A_BYTES,    AIPU_MM_DATA_TYPE_REUSE) != 0 ||
        zhouyi_req_buf(dev, &ctx->c_dense_buf, NPU_DENSE_C_BYTES,    AIPU_MM_DATA_TYPE_REUSE) != 0) {
        prefill_cleanup(ctx);
        return -1;
    }

    /* Allocate persistent host staging scratch (max of MoE 4*24*2048 and Dense 24*4096 / C 1.18 MB) */
    ctx->gate_out_scratch     = malloc(4u * 24u * 512u  * sizeof(float));
    ctx->up_out_scratch       = malloc(4u * 24u * 512u  * sizeof(float));
    ctx->act_scratch          = malloc(4u * 24u * 512u  * sizeof(float));
    ctx->down_out_scratch     = malloc(4u * 24u * 2048u * sizeof(float));
    ctx->dense_a_scratch      = malloc(NPU_DENSE_MAX_ROWS * NPU_DENSE_MAX_K * sizeof(float));
    ctx->bundle_stage_scratch = malloc(NPU_BUNDLE_RAW_BYTES);
    if (!ctx->gate_out_scratch || !ctx->up_out_scratch ||
        !ctx->act_scratch || !ctx->down_out_scratch || !ctx->dense_a_scratch ||
        !ctx->bundle_stage_scratch) {
        prefill_cleanup(ctx);
        return -1;
    }

    pthread_mutex_init(&ctx->worker_mu, NULL);
    pthread_cond_init(&ctx->worker_cv_req, NULL);
    pthread_cond_init(&ctx->worker_cv_done, NULL);
    if (pthread_create(&ctx->worker_thread, NULL, npu_worker_main, ctx) != 0) {
        pthread_mutex_destroy(&ctx->worker_mu);
        pthread_cond_destroy(&ctx->worker_cv_req);
        pthread_cond_destroy(&ctx->worker_cv_done);
        prefill_cleanup(ctx);
        return -1;
    }
    ctx->worker_alive = 1;
    ctx->ready = 1;
    return 0;
}

void prefill_cleanup(prefill_ctx *ctx) {
    if (!ctx || !ctx->dev) return;
    if (ctx->worker_alive) {
        pthread_mutex_lock(&ctx->worker_mu);
        /* Drain work, not the unread result. The driver still owns any UNKNOWN
         * job's pins; joining the host worker is not a hardware retirement fence. */
        while (npu_async_pending(ctx->worker_cmd)) {
            pthread_cond_wait(&ctx->worker_cv_done, &ctx->worker_mu);
        }
        ctx->worker_stop = 1;
        pthread_cond_signal(&ctx->worker_cv_req);
        pthread_mutex_unlock(&ctx->worker_mu);
        pthread_join(ctx->worker_thread, NULL);
        pthread_mutex_destroy(&ctx->worker_mu);
        pthread_cond_destroy(&ctx->worker_cv_req);
        pthread_cond_destroy(&ctx->worker_cv_done);
        ctx->worker_alive = 0;
    }

    zhouyi_dev *dev = ctx->dev;
    zhouyi_free_buf(dev, &ctx->expert_arena_buf);
    for (size_t i = 0; i < NPU_DENSE_SLOTS; i++) {
        zhouyi_free_buf(dev, &ctx->dense_q8_bufs[i]);
    }
    ctx->dense_q8_bytes = 0;
    zhouyi_free_buf(dev, &ctx->a_dense_buf);
    zhouyi_free_buf(dev, &ctx->c_dense_buf);
    zhouyi_free_buf(dev, &ctx->a_gu_buf);
    zhouyi_free_buf(dev, &ctx->b_gu_buf);
    zhouyi_free_buf(dev, &ctx->c_gu_buf);
    zhouyi_free_buf(dev, &ctx->a_buf);
    zhouyi_free_buf(dev, &ctx->b_down_buf);
    zhouyi_free_buf(dev, &ctx->c_buf);
    npu_job_cleanup(&ctx->dense_job);
    npu_job_cleanup(&ctx->gu_job);
    npu_job_cleanup(&ctx->job);
    for (size_t i = 0; i < PREFILL_PANEL_CACHE_ENTRIES; i++) {
        free(ctx->panels[i].bytes);
        memset(&ctx->panels[i], 0, sizeof(ctx->panels[i]));
    }
    free(ctx->gate_out_scratch);     ctx->gate_out_scratch     = NULL;
    free(ctx->up_out_scratch);       ctx->up_out_scratch       = NULL;
    free(ctx->act_scratch);          ctx->act_scratch          = NULL;
    free(ctx->down_out_scratch);     ctx->down_out_scratch     = NULL;
    free(ctx->dense_a_scratch);      ctx->dense_a_scratch      = NULL;
    free(ctx->bundle_stage_scratch); ctx->bundle_stage_scratch = NULL;
    ctx->panel_bytes = 0;
    ctx->ready = 0;
    if (dev->in_flight_jobs == 0 && dev->unknown_jobs == 0) {
        ctx->dev = NULL;
    }
}
