#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "layers.h"
#include "hw_caps.h"
#include "npu.h"
#include "quant.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#if (defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS) || (defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER)
#include "trace.h"
#endif
#include "wy_crossover.h"
#if WY_GATE_RISK
#include "wy_gate_risk.h"
#endif

typedef struct {
    double proj_ms, conv_ms, rec_ms, snap_ms, stream_ms, out_ms;
    size_t calls, rows, snap_slabs, snap_bytes, active_bytes;
    int active;
} ssm_profile_state;
static _Thread_local ssm_profile_state g_ssm_prof;

static double ssm_prof_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

void ssm_profile_reset(void) {
    memset(&g_ssm_prof, 0, sizeof(g_ssm_prof));
    g_ssm_prof.active = getenv("QWEN4_PROFILE_GDN") != NULL;
}

void ssm_profile_report(int seq_len, double total_ms) {
    if (!g_ssm_prof.active || g_ssm_prof.calls == 0) return;
    fprintf(stderr,
            "profile gdn(T=%d): total=%.3fms proj=%.3fms conv=%.3fms rec=%.3fms snap=%.3fms stream=%.3fms out=%.3fms calls=%zu rows=%zu snap_slabs=%zu snap_mb=%.2f active_mb=%.2f\n",
            seq_len, total_ms, g_ssm_prof.proj_ms, g_ssm_prof.conv_ms, g_ssm_prof.rec_ms,
            g_ssm_prof.snap_ms, g_ssm_prof.stream_ms, g_ssm_prof.out_ms,
            g_ssm_prof.calls, g_ssm_prof.rows, g_ssm_prof.snap_slabs,
            g_ssm_prof.snap_bytes / (1024.0 * 1024.0), g_ssm_prof.active_bytes / (1024.0 * 1024.0));
}

static float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

#include "cpu_layers.h"
#include "cpu_hc.h"

/* Process-shared Q8_0 / shared-expert scratch arena (~9 MiB at T=1024, MADV_HUGEPAGE):
 * eliminates ~280 glibc >128 KiB `mmap`/`munmap` kernel zero-page faults + 12-core IPI TLB
 * shootdowns per 1,024-token prefill chunk across `ssm_in_q8`, `a_q8`, `qsa_in_q8`, and `shared_expert`! */
static int      g_layers_tmp_busy = 0;
static size_t   g_layers_tmp_cap  = 0;
static uint8_t *g_layers_tmp_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void layers_tmp_ws_dtor(void) {
    free(g_layers_tmp_buf);
    g_layers_tmp_buf = NULL;
    g_layers_tmp_cap = 0;
}
#endif

static uint8_t *layers_acquire_tmp_ws(size_t bytes, int *out_claimed) {
    *out_claimed = 0;
    if (__atomic_exchange_n(&g_layers_tmp_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (bytes > g_layers_tmp_cap) {
            size_t ncap = bytes < (12u << 20) ? (12u << 20) : bytes;
            uint8_t *nb = realloc(g_layers_tmp_buf, ncap);
            if (nb) {
                qwen4_advise_huge(nb, ncap);
                g_layers_tmp_buf = nb;
                g_layers_tmp_cap = ncap;
            }
        }
        if (g_layers_tmp_cap >= bytes && g_layers_tmp_buf) {
            *out_claimed = 1;
            return g_layers_tmp_buf;
        }
        __atomic_store_n(&g_layers_tmp_busy, 0, __ATOMIC_RELEASE);
    }
    return malloc(bytes);
}

static void layers_release_tmp_ws(void *ptr, int claimed) {
    if (claimed) __atomic_store_n(&g_layers_tmp_busy, 0, __ATOMIC_RELEASE);
    else free(ptr);
}

#include "gpu_layers.h"
#include "gpu_mixers.h"
#include "gpu_tail.h"
#include "npu_layers.h"

static int hc_linear(struct prefill_ctx *npu, int npu_slot,
                     const float *x, const void *w, uint32_t w_type,
                     float *y, size_t M, size_t N, size_t K) {
    if (w_type == GGML_T_Q8_0) {
        if (npu_try_hc(npu, npu_slot, x, w, y, M, N, K) == 0) return 0;
        if (!npu_available(npu)) {
            int rc = gpu_hc(x, w, y, M, N, K);
            if (rc <= 0) return rc;
        }
        return matmul_q8_0_f32(x, (const uint8_t *) w, y, M, N, K);
    }
    if (w_type == GGML_T_BF16) {
        return matmul_bf16_f32(x, (const uint16_t *) w, y, M, N, K);
    }
    if (w_type == GGML_T_F32) {
        return matmul_f32(x, (const float *) w, y, M, N, K);
    }
    return -1;
}

/* ============================================================================
 * 1. Hyper-Connections (`qwen4exp.cpp` build_hc_mix / build_hc_combine)
 * ============================================================================ */

static const void *require_hc_matrix(const gguf_model_set *set, const char *name,
                                     uint64_t d0, uint64_t d1, uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != 2 || t->dims[0] != d0 || t->dims[1] != d1) {
        fprintf(stderr, "hc: invalid or missing tensor '%s'\n", name);
        return NULL;
    }
    if (t->type != GGML_T_Q8_0 && t->type != GGML_T_BF16 && t->type != GGML_T_F32) {
        fprintf(stderr, "hc: unsupported quant type %u (%s) on '%s'\n",
                t->type, ggml_type_name(t->type), name);
        return NULL;
    }
    *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static const void *require_linear_any(const gguf_model_set *set, const char *name,
                                      uint32_t ndim, const uint64_t *dims,
                                      uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != ndim || !ggml_is_supported_linear_type(t->type)) return NULL;
    for (uint32_t d = 0; d < ndim; d++) if (t->dims[d] != dims[d]) return NULL;
    if (out_type) *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static const float *require_hc_norm(const gguf_model_set *set, const char *name) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->type != GGML_T_F32) {
        fprintf(stderr, "hc: missing F32 norm '%s'\n", name);
        return NULL;
    }
    /* Stored either as [8192] 1D or [2048, 4] 2D F32 */
    uint64_t numel = 0;
    if (gguf_tensor_numel(t, &numel) != 0 || numel != QWEN4_HC_DIM) {
        fprintf(stderr, "hc: unexpected element count on '%s'\n", name);
        return NULL;
    }
    return (const float *) gguf_tensor_ptr(shard, t);
}

static int hc_compact_matrix_bf16_to_q8(const uint16_t *src_bf16, size_t rows, size_t cols,
                                        uint8_t **out_owned_q8, const void **io_ptr, uint32_t *io_type) {
    if (!src_bf16 || !out_owned_q8 || !io_ptr || !io_type || (cols % 32u) != 0) return -1;
    const size_t q8_stride = (cols / 32u) * 34u;
    uint8_t *q8 = qwen4_alloc_huge(rows * q8_stride);
    if (!q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows >= 64u)
#endif
    for (size_t r = 0; r < rows; r++) {
        float rf32[QWEN4_HC_DIM];
        const uint16_t *sr = src_bf16 + r * cols;
        for (size_t k = 0; k < cols; k++) rf32[k] = bf16_to_f32_fast(sr[k]);
        q8_0_quant_row(rf32, q8 + r * q8_stride, cols);
    }
#if defined(__linux__)
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    if (pg > 0) {
        const size_t raw_bytes = rows * cols * sizeof(uint16_t);
        uintptr_t beg = ((uintptr_t) src_bf16 + pg - 1u) & ~(uintptr_t)(pg - 1u);
        uintptr_t end = ((uintptr_t) src_bf16 + raw_bytes) & ~(uintptr_t)(pg - 1u);
        if (end > beg) (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
    }
#endif
    *out_owned_q8 = q8;
    *io_ptr       = q8;
    *io_type      = GGML_T_Q8_0;
    return 0;
}

static uint8_t *compact_bf16_copy_q8(const uint16_t *src_bf16, size_t rows, size_t cols) {
    if (!src_bf16 || rows == 0 || cols == 0 || (cols % 32u) != 0 || cols > QWEN4_HC_DIM) return NULL;
    const size_t q8_stride = (cols / 32u) * 34u;
    uint8_t *q8 = qwen4_alloc_huge(rows * q8_stride);
    if (!q8) return NULL;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows >= 64u)
#endif
    for (size_t r = 0; r < rows; r++) {
        float rf32[QWEN4_HC_DIM];
        const uint16_t *sr = src_bf16 + r * cols;
        for (size_t k = 0; k < cols; k++) rf32[k] = bf16_to_f32_fast(sr[k]);
        q8_0_quant_row(rf32, q8 + r * q8_stride, cols);
    }
    return q8;
}

int hc_bind_stage(hc_ctx *ctx, const gguf_model_set *set, int block_idx, int is_ffn, float rms_eps) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    const char *kind = is_ffn ? "ffn" : "attn";
    char n_norm[64], n_up[64], n_di[64];
    snprintf(n_norm, sizeof(n_norm), "blk.%d.hc_%s_norm.weight", block_idx, kind);
    snprintf(n_up,   sizeof(n_up),   "blk.%d.hc_%s_up.weight",   block_idx, kind);
    snprintf(n_di,   sizeof(n_di),   "blk.%d.hc_%s_down_inject.weight", block_idx, kind);

    ctx->norm = require_hc_norm(set, n_norm);
    ctx->up = require_hc_matrix(set, n_up, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, n_di, QWEN4_HC_DIM,
                                         QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS, &ctx->down_type);
    ctx->has_inject = 1;
    ctx->rms_eps = rms_eps;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;

    const int compact_all = qwen4_compact_hc_enabled();
    const size_t di_rows = QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS;
    if ((is_ffn && !getenv("QWEN4_HC_FFN_BF16")) || compact_all) {
        if (ctx->down_type == GGML_T_BF16) {
            if (hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, di_rows, QWEN4_HC_DIM,
                                             &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
                hc_cleanup(ctx);
                return -1;
            }
        }
    }
    if (compact_all && ctx->up_type == GGML_T_BF16) {
        if (hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx);
            return -1;
        }
    } else if (is_ffn && !getenv("QWEN4_HC_FFN_BF16") && ctx->up_type == GGML_T_BF16 && getenv("QWEN4_HC_FFN_UP_Q8")) {
        size_t up_bytes = QWEN4_HC_DIM * (QWEN4_HC_LOW_RANK / 32u) * 34u;
        ctx->owned_up_q8  = malloc(up_bytes);
        ctx->up_col_scale = malloc(QWEN4_HC_LOW_RANK * sizeof(float));
        if (!ctx->owned_up_q8 || !ctx->up_col_scale ||
            bf16_SmoothQuant_to_q8_0((const uint16_t *) ctx->up, ctx->owned_up_q8,
                                     ctx->up_col_scale, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK, 0.65f) != 0) {
            hc_cleanup(ctx);
            return -1;
        }
        ctx->up      = ctx->owned_up_q8;
        ctx->up_type = GGML_T_Q8_0;
    }

    npu_hc_slots(ctx, block_idx, is_ffn);
    return 0;
}

int hc_bind_head(hc_ctx *ctx, const gguf_model_set *set, float rms_eps) {
    if (!ctx || !set || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->norm = require_hc_norm(set, "output_hc_norm.weight");
    ctx->up = require_hc_matrix(set, "output_hc_up.weight",
                                QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, "output_hc_down.weight",
                                         QWEN4_HC_DIM, QWEN4_HC_LOW_RANK, &ctx->down_type);
    ctx->has_inject = 0;
    ctx->rms_eps = rms_eps;
    ctx->npu_slot_down = -1;
    ctx->npu_slot_up   = -1;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;
    if (qwen4_compact_hc_enabled()) {
        if (ctx->down_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM,
                                         &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
        if (ctx->up_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
    }
    return 0;
}

int hc_bind_mtp_head(hc_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS || rms_eps <= 0.0f) return -1;
    memset(ctx, 0, sizeof(*ctx));
    char n_norm[64], n_up[64], n_down[64];
    snprintf(n_norm, sizeof(n_norm), "blk.%d.nextn.hc_head_norm.weight", block_idx);
    snprintf(n_up,   sizeof(n_up),   "blk.%d.nextn.hc_head_up.weight",   block_idx);
    snprintf(n_down, sizeof(n_down), "blk.%d.nextn.hc_head_down.weight", block_idx);
    ctx->norm = require_hc_norm(set, n_norm);
    ctx->up = require_hc_matrix(set, n_up, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM, &ctx->up_type);
    ctx->down_inject = require_hc_matrix(set, n_down, QWEN4_HC_DIM,
                                         QWEN4_HC_LOW_RANK, &ctx->down_type);
    ctx->has_inject = 0;
    ctx->rms_eps = rms_eps;
    ctx->npu_slot_down = -1;
    ctx->npu_slot_up   = -1;
    if (!ctx->norm || !ctx->up || !ctx->down_inject) return -1;
    if (qwen4_compact_hc_enabled()) {
        if (ctx->down_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->down_inject, QWEN4_HC_LOW_RANK, QWEN4_HC_DIM,
                                         &ctx->owned_down_q8, &ctx->down_inject, &ctx->down_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
        if (ctx->up_type == GGML_T_BF16 &&
            hc_compact_matrix_bf16_to_q8((const uint16_t *) ctx->up, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK,
                                         &ctx->owned_up_q8, &ctx->up, &ctx->up_type) != 0) {
            hc_cleanup(ctx); return -1;
        }
    }
    return 0;
}

static int hc_ensure_scratch(hc_ctx *ctx, size_t n_tokens) {
    if (n_tokens <= ctx->scratch_capacity) return 0;
    const size_t di_cols = ctx->has_inject ? QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS
                                          : QWEN4_HC_LOW_RANK;
    if (n_tokens > SIZE_MAX / QWEN4_HC_DIM / sizeof(float) ||
        n_tokens > SIZE_MAX / QWEN4_HC_LOW_RANK / sizeof(float) ||
        n_tokens > SIZE_MAX / di_cols / sizeof(float)) return -1;
    float *xn = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float *di = malloc(n_tokens * di_cols * sizeof(float));
    float *lo = malloc(n_tokens * QWEN4_HC_LOW_RANK * sizeof(float));
    float *gate = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    if (!xn || !di || !lo || !gate) {
        free(xn); free(di); free(lo); free(gate);
        return -1;
    }
    free(ctx->scratch_xn); free(ctx->scratch_di);
    free(ctx->scratch_lo); free(ctx->scratch_gate);
    ctx->scratch_xn = xn; ctx->scratch_di = di;
    ctx->scratch_lo = lo; ctx->scratch_gate = gate;
    ctx->scratch_capacity = n_tokens;
    return 0;
}

int hc_mix(hc_ctx *ctx, const float *streams, size_t n_tokens,
           float *mixed, float *inject) {
    if (!ctx || !ctx->norm || !ctx->up || !ctx->down_inject || !streams || !mixed || n_tokens == 0)
        return -1;
    if (ctx->has_inject && !inject) return -1;

    const size_t di_cols = ctx->has_inject ? (QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS) : QWEN4_HC_LOW_RANK;

    int fast_rc = cpu_try_hc(ctx, streams, n_tokens, mixed, inject, di_cols);
    if (fast_rc != 1) return fast_rc;

    /* Share one fallback workspace across all 81 sequential `hc_mix` stages (saves ~7.1 GiB at T=1344!). */
    static int    g_hc_fb_busy = 0;
    static size_t g_hc_fb_cap  = 0;
    static float *g_hc_fb_xn   = NULL;
    static float *g_hc_fb_di   = NULL;
    static float *g_hc_fb_lo   = NULL;
    static float *g_hc_fb_gate = NULL;
    int claimed_fb = 0;
    float *xn = NULL, *di = NULL, *lo = NULL, *gate = NULL;
    const size_t max_di_cols = QWEN4_HC_LOW_RANK + QWEN4_HC_STREAMS;
    if (n_tokens > SIZE_MAX / QWEN4_HC_DIM / sizeof(float)) return -1;
    if (__atomic_exchange_n(&g_hc_fb_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (n_tokens > g_hc_fb_cap) {
            float *nxn = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
            float *ndi = malloc(n_tokens * max_di_cols * sizeof(float));
            float *nlo = malloc(n_tokens * QWEN4_HC_LOW_RANK * sizeof(float));
            float *ngt = malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
            if (nxn && ndi && nlo && ngt) {
                free(g_hc_fb_xn); free(g_hc_fb_di); free(g_hc_fb_lo); free(g_hc_fb_gate);
                g_hc_fb_xn = nxn; g_hc_fb_di = ndi; g_hc_fb_lo = nlo; g_hc_fb_gate = ngt;
                g_hc_fb_cap = n_tokens;
            } else {
                free(nxn); free(ndi); free(nlo); free(ngt);
            }
        }
        if (n_tokens <= g_hc_fb_cap) {
            xn = g_hc_fb_xn; di = g_hc_fb_di; lo = g_hc_fb_lo; gate = g_hc_fb_gate;
            claimed_fb = 1;
        } else {
            __atomic_store_n(&g_hc_fb_busy, 0, __ATOMIC_RELEASE);
        }
    }
    if (!claimed_fb) {
        if (hc_ensure_scratch(ctx, n_tokens) != 0) return -1;
        xn = ctx->scratch_xn; di = ctx->scratch_di;
        lo = ctx->scratch_lo; gate = ctx->scratch_gate;
    }

    /* 1. Grouped RMSNorm per 2048-wide stream, scaled by [2048, 4] gamma */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 4)
#endif
    for (size_t ts = 0; ts < n_tokens * QWEN4_HC_STREAMS; ts++) {
        size_t t = ts / QWEN4_HC_STREAMS;
        size_t s = ts % QWEN4_HC_STREAMS;
        const float *st = streams + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
        const float *gm = ctx->norm + s * QWEN4_N_EMBD;
        float sum_sq = 0.0f;
        for (int i = 0; i < QWEN4_N_EMBD; i++) sum_sq += st[i] * st[i];
        float inv_rms = 1.0f / sqrtf(sum_sq / (float) QWEN4_N_EMBD + ctx->rms_eps);
        float *dst = xn + t * QWEN4_HC_DIM + s * QWEN4_N_EMBD;
        cpu_rms_scale_2048(st, gm, inv_rms, dst);
    }

    /* 2. Down (+ inject) projection scaled by 1/4, split into [256] SiLU low-rank + [4] inject */
    int rc;
    if (ctx->owned_norm) {
        /* Apply SmoothQuant input scale `owned_norm` into temporary `gate` buffer (`[n_tokens, 8192]`)
         * while keeping `xn` untouched for Step 4's residual stream average! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 1)
#endif
        for (size_t t = 0; t < n_tokens; t++) {
            const float *src_x = xn + t * QWEN4_HC_DIM;
            float *dst_x       = gate + t * QWEN4_HC_DIM;
            for (int i = 0; i < QWEN4_HC_DIM; i++) dst_x[i] = src_x[i] * ctx->owned_norm[i];
        }
        rc = hc_linear(ctx->npu, ctx->npu_slot_down,
                       gate, ctx->down_inject, ctx->down_type, di, n_tokens, di_cols, QWEN4_HC_DIM);
    } else {
        rc = hc_linear(ctx->npu, ctx->npu_slot_down,
                       xn, ctx->down_inject, ctx->down_type, di, n_tokens, di_cols, QWEN4_HC_DIM);
    }
    if (rc != 0) goto out;

    const float inv_hc = 1.0f / (float) QWEN4_HC_STREAMS;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 8)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        const float *row = di + t * di_cols;
        float *lo_row = lo + t * QWEN4_HC_LOW_RANK;
        if (ctx->up_col_scale) {
            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) {
                lo_row[i] = silu_f32(row[i] * inv_hc) * ctx->up_col_scale[i];
            }
        } else {
            for (int i = 0; i < QWEN4_HC_LOW_RANK; i++) {
                lo_row[i] = silu_f32(row[i] * inv_hc);
            }
        }
        if (ctx->has_inject && inject) {
            float *inj_row = inject + t * QWEN4_HC_STREAMS;
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                inj_row[s] = row[QWEN4_HC_LOW_RANK + s] * inv_hc;
            }
        }
    }

    /* 3. Up projection [256 -> 8192] + sigmoid gate + mean across 4 streams -> [2048] */
    rc = hc_linear(ctx->npu, ctx->npu_slot_up,
                   lo, ctx->up, ctx->up_type, gate, n_tokens, QWEN4_HC_DIM, QWEN4_HC_LOW_RANK);
    if (rc != 0) goto out;

    {
        int nonfinite = 0;
        const size_t n_chunks = n_tokens * 8u; /* 8 * 256 = 2048 */
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && n_tokens >= 2)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t tc_beg = 0, tc_end = n_chunks;
            qwen4_omp_range(n_chunks, tid, nth, &tc_beg, &tc_end);
            for (size_t tc = tc_beg; tc < tc_end; tc++) {
                const size_t t = tc / 8u;
                const int i0 = (int)((tc % 8u) * 256u);
                const int i1 = i0 + 256;
                const float *tok_xn = xn + t * QWEN4_HC_DIM;
                const float *tok_gt = gate + t * QWEN4_HC_DIM;
                float *tok_mx = mixed + t * QWEN4_N_EMBD;
                for (int i = i0; i < i1; i++) tok_mx[i] = 0.0f;
                for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                    const float *x_s = tok_xn + s * QWEN4_N_EMBD;
                    const float *g_s = tok_gt + s * QWEN4_N_EMBD;
                    float sig[256];
                    cpu_sigmoid_vec(sig, g_s + i0, 256, qwen4_compact_hc_enabled());
                    for (int i = i0; i < i1; ++i) tok_mx[i] += x_s[i] * sig[i - i0];
                }
                for (int i = i0; i < i1; i++) {
                    tok_mx[i] *= inv_hc;
                    if (!isfinite(tok_mx[i])) nonfinite = 1;
                }
            }
        }
        if (nonfinite) rc = -1;
    }

out:
    if (claimed_fb) __atomic_store_n(&g_hc_fb_busy, 0, __ATOMIC_RELEASE);
    return rc;
}

void hc_cleanup(hc_ctx *ctx) {
    if (!ctx) return;
    free(ctx->scratch_xn); free(ctx->scratch_di);
    free(ctx->scratch_lo); free(ctx->scratch_gate);
    free(ctx->owned_norm); free(ctx->up_col_scale);
    free(ctx->owned_up_q8); free(ctx->owned_down_q8);
    ctx->scratch_xn = ctx->scratch_di = NULL;
    ctx->scratch_lo = ctx->scratch_gate = NULL;
    ctx->owned_norm = ctx->up_col_scale = NULL;
    ctx->owned_up_q8 = ctx->owned_down_q8 = NULL;
    ctx->scratch_capacity = 0;
}

int hc_combine(const float *block_out, const float *inject, size_t n_tokens, float *streams) {
    if (!block_out || !inject || !streams || n_tokens == 0) return -1;
    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && n_tokens >= 4)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        const float *b = block_out + t * QWEN4_N_EMBD;
        const float *inj = inject + t * QWEN4_HC_STREAMS;
        float *tok_st = streams + t * QWEN4_HC_DIM;
        float w4[QWEN4_HC_STREAMS];
        int w_bad = 0;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            w4[s] = 2.0f * sigmoid_f32(inj[s]);
            if (!isfinite(w4[s])) w_bad = 1;
        }
        if (w_bad) { bad = 1; continue; }
        bad |= cpu_hc_combine_tok(b, w4, tok_st);
    }
    return bad ? -1 : 0;
}

/* ============================================================================
 * Shared persistent-state primitives
 * ============================================================================ */

static void rms_norm_inplace(float *x, const float *gamma, size_t n, float eps) {
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; i++) sum_sq += (double) x[i] * (double) x[i];
    float inv = 1.0f / sqrtf((float) (sum_sq / (double) n) + eps);
    for (size_t i = 0; i < n; i++) x[i] = x[i] * inv * gamma[i];
}

static int ssm_cow_claim_slab(qwen4_recurrent_state *st) {
    for (int i = 0; i < QWEN4_SSM_COW_SLABS; i++) {
        if (st->refcnt[i] == 0) {
            if (!st->slabs[i]) {
                void *p = NULL;
                if (posix_memalign(&p, 64u, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float)) != 0 || !p) {
                    p = malloc((size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
                }
                st->slabs[i] = (float *) p;
                if (!st->slabs[i]) return -1;
            }
            st->refcnt[i] = 1;
            return i;
        }
    }
    return -1;
}

static void ssm_cow_release_slab(qwen4_recurrent_state *st, int slab) {
    if (st && slab >= 0 && slab < QWEN4_SSM_COW_SLABS && st->refcnt[slab] > 0) {
        st->refcnt[slab]--;
    }
}

void ssm_cow_snap_release(qwen4_ssm_snapshot *snap) {
    if (!snap) return;
    if (snap->owner && snap->slab_idx >= 0) {
        ssm_cow_release_slab(snap->owner, snap->slab_idx);
    }
    snap->owner = NULL;
    snap->slab_idx = -1;
}

void ssm_cow_snap_retain(qwen4_recurrent_state *st, qwen4_ssm_snapshot *snap) {
    if (!st || !snap) return;
    ssm_cow_snap_release(snap);
    snap->owner = st;
    snap->slab_idx = st->active_slab;
    st->refcnt[st->active_slab]++;
}

int ssm_cow_restore_from_snap(qwen4_recurrent_state *st, const qwen4_ssm_snapshot *snap) {
    if (!st || !snap || snap->owner != st ||
        snap->slab_idx < 0 || snap->slab_idx >= QWEN4_SSM_COW_SLABS ||
        !st->slabs[snap->slab_idx]) {
        return -1;
    }
    if (st->active_slab != snap->slab_idx) {
        st->refcnt[snap->slab_idx]++;
        ssm_cow_release_slab(st, st->active_slab);
        st->active_slab = snap->slab_idx;
    }
    return 0;
}

void *qwen4_recurrent_state_create(void) {
    qwen4_recurrent_state *st = calloc(1, sizeof(qwen4_recurrent_state));
    if (!st) return NULL;
    st->slabs[0] = (float *) qwen4_alloc_huge((size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    if (!st->slabs[0]) {
        free(st);
        return NULL;
    }
    memset(st->slabs[0], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    st->refcnt[0] = 1;
    st->active_slab = 0;
    return st;
}

void qwen4_recurrent_state_reset(void *state_cache) {
    if (!state_cache) return;
    qwen4_recurrent_state *st = (qwen4_recurrent_state *) state_cache;
    memset(st->conv_history, 0, sizeof(st->conv_history));
    memset(st->ple_conv_history, 0, sizeof(st->ple_conv_history));
    memset(st->ple_prev_tokens, 0, sizeof(st->ple_prev_tokens));
    st->ple_prev_count = 0;
    if (st->refcnt[st->active_slab] == 1 && st->slabs[st->active_slab]) {
        memset(st->slabs[st->active_slab], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
    } else {
        int ns = ssm_cow_claim_slab(st);
        if (ns >= 0) {
            ssm_cow_release_slab(st, st->active_slab);
            st->active_slab = ns;
            memset(st->slabs[ns], 0, (size_t) QWEN4_SSM_DELTA_FLOATS * sizeof(float));
        }
    }
}

void qwen4_recurrent_state_free(void *state_cache) {
    if (!state_cache) return;
    qwen4_recurrent_state *st = (qwen4_recurrent_state *) state_cache;
    for (int i = 0; i < QWEN4_SSM_COW_SLABS; i++) {
        free(st->slabs[i]);
    }
    free(st);
}

/* ============================================================================
 * 2. Per-Layer Embedding (PLE, block 1)
 * ============================================================================ */

#if defined(__linux__)
static void ple_advise_span(const gguf_file *shard, const gguf_tensor_info *t, int drop_pages) {
    if (!shard || !t || !shard->base || shard->base == MAP_FAILED) return;
    uint64_t nbytes = 0;
    if (gguf_tensor_nbytes(t, &nbytes) != 0 || nbytes == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) ps = 4096;
    size_t page = (size_t) ps;
    uintptr_t p0 = (uintptr_t) gguf_tensor_ptr(shard, t);
    uintptr_t p1 = p0 + (uintptr_t) nbytes;
    uintptr_t a0 = (p0 + page - 1u) & ~(uintptr_t)(page - 1u);
    uintptr_t a1 = p1 & ~(uintptr_t)(page - 1u);
    if (a1 <= a0) return;
    (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_RANDOM);
#ifdef MADV_NOHUGEPAGE
    (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_NOHUGEPAGE);
#endif
    if (drop_pages) {
        (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (shard->fd >= 0) {
            off_t foff = (off_t)(a0 - (uintptr_t) shard->base);
            (void) posix_fadvise(shard->fd, foff, (off_t)(a1 - a0), POSIX_FADV_DONTNEED);
        }
    }
}
#endif

static size_t linux_mem_available_mib(void) {
#if defined(__linux__)
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return SIZE_MAX;
    char buf[1024];
    ssize_t n = read(fd, buf, sizeof(buf) - 1u);
    close(fd);
    if (n <= 0) return SIZE_MAX;
    buf[n] = '\0';
    const char *p = strstr(buf, "MemAvailable:");
    if (!p) return SIZE_MAX;
    p += strlen("MemAvailable:");
    while (*p == ' ' || *p == '\t') p++;
    unsigned long long kb = strtoull(p, NULL, 10);
    return kb > 0 ? (size_t)(kb / 1024ULL) : SIZE_MAX;
#else
    return SIZE_MAX;
#endif
}

void ple_reclaim_external_pages(ple_ctx *ctx) {
    if (!ctx || !ctx->enabled || !ctx->owned_ple_file) return;
    if (ctx->engram_misses - ctx->last_reclaim_misses < 8192u) return;
    /* Only reclaim cold 41 GB --ple OS page cache when host MemAvailable drops below 4.5 GiB! */
    if (linux_mem_available_mib() >= 4608u) return;
    ctx->last_reclaim_misses = ctx->engram_misses;
#if defined(__linux__)
    const gguf_file *f = ctx->owned_ple_file;
    if (!f->base || f->base == MAP_FAILED || f->file_size < (2ULL << 30)) return;
    const gguf_tensor_info *ov = gguf_find_tensor(f, "per_layer_token_embd.weight");
    if (!ov) return;
    uint64_t nbytes = 0;
    if (gguf_tensor_nbytes(ov, &nbytes) != 0 || nbytes == 0) return;
    long ps = sysconf(_SC_PAGESIZE);
    size_t page = (ps > 0) ? (size_t) ps : 4096u;
    uintptr_t a0 = ((uintptr_t) gguf_tensor_ptr(f, ov) + page - 1u) & ~(uintptr_t)(page - 1u);
    uintptr_t a1 = ((uintptr_t) gguf_tensor_ptr(f, ov) + (uintptr_t) nbytes) & ~(uintptr_t)(page - 1u);
    if (a1 > a0) {
        (void) madvise((void *) a0, (size_t)(a1 - a0), MADV_DONTNEED);
        if (f->fd >= 0) (void) posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#endif
}

int ple_init(ple_ctx *ctx, const gguf_model_set *set, int block_idx) {
    if (!ctx || !set) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    char name[96];
    snprintf(name, sizeof(name), "blk.%d.ple_key.weight", block_idx);
    if (!gguf_set_find_tensor(set, name, NULL)) return 0;

    uint32_t ngram = 0, heads_per = 0, conv_kernel = 0, eos = 0, head_dim = 0;
    if (gguf_set_get_u32(set, "qwen4exp.ple.ngram_size", &ngram) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.heads_per_ngram", &heads_per) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.conv_kernel", &conv_kernel) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.ple.eos_token_id", &eos) != 0 ||
        gguf_set_get_u32(set, "qwen4exp.embedding_length_per_layer_input", &head_dim) != 0) {
        return -1;
    }
    if (ngram < 2 || ngram > QWEN4_PLE_MAX_NGRAM || heads_per == 0 ||
        conv_kernel != 4 || head_dim != 128) return -1;

    ctx->enabled = 1;
    ctx->ngram_size = (int) ngram;
    ctx->heads_per_ngram = (int) heads_per;
    ctx->n_heads = (int) ((ngram - 1) * heads_per);
    ctx->head_dim = (int) head_dim;
    ctx->conv_kernel = (int) conv_kernel;
    ctx->eos_token_id = (int) eos;
    ctx->rms_eps = 1.0e-6f;
    {
        float eps = 0.0f;
        if (gguf_set_get_f32(set, "qwen4exp.attention.layer_norm_rms_epsilon", &eps) == 0 && eps > 0.0f)
            ctx->rms_eps = eps;
    }

    size_t n_mul = 0, n_off = 0, n_vocab = 0;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.layer_multipliers",
                             ctx->multipliers, QWEN4_PLE_MAX_NGRAM, &n_mul) == 0 && n_mul >= ngram) break;
    }
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.head_offsets",
                             ctx->head_offsets, 128, &n_off) == 0 && n_off >= (size_t) ctx->n_heads) break;
    }
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u64_arr(f, "qwen4exp.ple.head_vocab_sizes",
                             ctx->head_vocab_sizes, 128, &n_vocab) == 0 && n_vocab >= (size_t) ctx->n_heads) break;
    }
    if (n_mul < ngram || n_off < (size_t) ctx->n_heads || n_vocab < (size_t) ctx->n_heads) return -1;

    uint64_t min_rows_needed = 0;
    for (int h = 0; h < ctx->n_heads; h++) {
        if (ctx->head_vocab_sizes[h] == 0 ||
            ctx->head_offsets[h] > UINT64_MAX - ctx->head_vocab_sizes[h]) return -1;
        uint64_t end_row = ctx->head_offsets[h] + ctx->head_vocab_sizes[h];
        if (end_row > min_rows_needed) min_rows_needed = end_row;
    }

    const gguf_file *shard = NULL;
    const gguf_tensor_info *table = gguf_set_find_tensor(set, "per_layer_token_embd.weight", &shard);
    const char *ple_override = getenv("QWEN4_PLE_PATH");
    if (ple_override && ple_override[0]) {
        ctx->owned_ple_file = calloc(1, sizeof(gguf_file));
        if (!ctx->owned_ple_file) return -1;
        if (gguf_open_random_ro(ctx->owned_ple_file, ple_override) != 0) {
            fprintf(stderr, "ple: failed to open --ple override '%s'\n", ple_override);
            free(ctx->owned_ple_file);
            ctx->owned_ple_file = NULL;
            return -1;
        }
        const gguf_tensor_info *ov = gguf_find_tensor(ctx->owned_ple_file, "per_layer_token_embd.weight");
        if (!ov || ov->ndim != 2 || ov->dims[0] != (uint64_t) ctx->head_dim ||
            ov->dims[1] < min_rows_needed ||
            ggml_weight_row_bytes(ov->type, (size_t) ctx->head_dim) == 0) {
            fprintf(stderr, "ple: invalid per_layer_token_embd.weight in '%s'\n", ple_override);
            gguf_close(ctx->owned_ple_file);
            free(ctx->owned_ple_file);
            ctx->owned_ple_file = NULL;
            return -1;
        }
        ctx->table_iq4nl     = gguf_tensor_ptr(ctx->owned_ple_file, ov);
        ctx->table_type      = ov->type;
        ctx->table_row_bytes = ggml_weight_row_bytes(ov->type, (size_t) ctx->head_dim);
        ctx->table_rows      = (size_t) ov->dims[1];
#if defined(__linux__)
        if (shard && table) ple_advise_span(shard, table, 1);
#endif
        fprintf(stderr, "ple: using external table '%s' (ggml_type=%u, row_bytes=%zu, rows=%zu)\n",
                ple_override, ctx->table_type, ctx->table_row_bytes, ctx->table_rows);
    } else {
        if (!table || !shard || table->ndim != 2 ||
            table->dims[0] != (uint64_t) ctx->head_dim ||
            table->dims[1] < min_rows_needed ||
            ggml_weight_row_bytes(table->type, (size_t) ctx->head_dim) == 0) return -1;
        ctx->table_iq4nl     = gguf_tensor_ptr(shard, table);
        ctx->table_type      = table->type;
        ctx->table_row_bytes = ggml_weight_row_bytes(table->type, (size_t) ctx->head_dim);
        ctx->table_rows      = (size_t) table->dims[1];
#if defined(__linux__)
        ple_advise_span(shard, table, 0);
#endif
    }

    const uint64_t key_dims[2] = {2048, QWEN4_HC_DIM};
    const uint64_t val_dims[2] = {2048, 2048};
    const uint64_t norm_dims[1] = {QWEN4_HC_DIM};
    const uint64_t conv_dims[2] = {4, QWEN4_HC_DIM};

    snprintf(name, sizeof(name), "blk.%d.ple_key.weight", block_idx);
    ctx->ple_key = require_linear_any(set, name, 2, key_dims, &ctx->ple_key_type);
    snprintf(name, sizeof(name), "blk.%d.ple_value.weight", block_idx);
    ctx->ple_value = require_linear_any(set, name, 2, val_dims, &ctx->ple_value_type);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_key.weight", block_idx);
    ctx->norm_key = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_query.weight", block_idx);
    ctx->norm_query = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_norm_conv.weight", block_idx);
    ctx->norm_conv = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ple_conv1d.weight", block_idx);
    ctx->conv1d = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, conv_dims, NULL);
    if (!(ctx->table_iq4nl && ctx->ple_key && ctx->ple_value && ctx->norm_key &&
          ctx->norm_query && ctx->norm_conv && ctx->conv1d)) {
        ple_cleanup(ctx);
        return -1;
    }
    uint32_t esets = QWEN4_PLE_ENGRAM_SETS;
    {
        const char *es = getenv("QWEN4_ENGRAM_SETS");
        if (es && *es) {
            long v = strtol(es, NULL, 10);
            if (v >= 64 && v <= 16384) {
                uint32_t p2 = 64u;
                while (p2 < (uint32_t) v && p2 < 16384u) p2 <<= 1;
                esets = p2;
            }
        }
    }
    ctx->engram_sets = esets;
    ctx->engram_cache = calloc((size_t) esets * QWEN4_PLE_ENGRAM_WAYS,
                               sizeof(ple_engram_entry));
    if (!ctx->engram_cache) {
        ple_cleanup(ctx);
        return -1;
    }
    ctx->owned_conv_t = malloc((size_t) ctx->conv_kernel * QWEN4_HC_DIM * sizeof(float));
    if (ctx->owned_conv_t) {
        for (int c = 0; c < QWEN4_HC_DIM; c++) {
            for (int k = 0; k < ctx->conv_kernel; k++) {
                ctx->owned_conv_t[(size_t) k * QWEN4_HC_DIM + (size_t) c] =
                    bf16_to_f32(ctx->conv1d[c * ctx->conv_kernel + k]);
            }
        }
    }
    return 0;
}

static uint32_t ple_hash_context(const int *context, int ngram_size, uint32_t sets_mask) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < ngram_size; i++) {
        h ^= (uint64_t) (uint32_t) context[i];
        h *= 1099511628211ULL;
    }
    return (uint32_t) ((h ^ (h >> 32)) & sets_mask);
}

static const ple_engram_entry *ple_engram_lookup(ple_ctx *ctx, const int *context) {
    if (!ctx->engram_cache || !ctx->engram_sets) return NULL;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            ways[w].stamp = ++ctx->engram_clock;
            ctx->engram_hits++;
            return &ways[w];
        }
    }
    ctx->engram_misses++;
    return NULL;
}

static void ple_engram_insert(ple_ctx *ctx, const int *context,
                              const float *key_normed, const float *value) {
    if (!ctx->engram_cache || !ctx->engram_sets) return;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    size_t victim = 0;
    int matched = 0;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            victim = w;
            matched = 1;
            break;
        }
    }
    if (!matched) {
        for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
            if (!ways[w].valid) { victim = w; break; }
            if (ways[w].stamp < ways[victim].stamp) victim = w;
        }
    }
    ways[victim].valid = 1;
    ways[victim].stamp = ++ctx->engram_clock;
    memset(ways[victim].context, 0, sizeof(ways[victim].context));
    memcpy(ways[victim].context, context, (size_t) ctx->ngram_size * sizeof(int));
    memcpy(ways[victim].key_normed, key_normed, QWEN4_HC_DIM * sizeof(float));
    memcpy(ways[victim].value, value, QWEN4_N_EMBD * sizeof(float));
}

static int ple_engram_has_hit_ro(const ple_ctx *ctx, const int *context) {
    if (!ctx->engram_cache || !ctx->engram_sets) return 0;
    uint32_t set_idx = ple_hash_context(context, ctx->ngram_size, ctx->engram_sets - 1u);
    const ple_engram_entry *ways = ctx->engram_cache + (size_t) set_idx * QWEN4_PLE_ENGRAM_WAYS;
    for (size_t w = 0; w < QWEN4_PLE_ENGRAM_WAYS; w++) {
        if (ways[w].valid &&
            memcmp(ways[w].context, context, (size_t) ctx->ngram_size * sizeof(int)) == 0) {
            return 1;
        }
    }
    return 0;
}

void ple_prefetch_async(const ple_ctx *ctx, const int *tokens, size_t n_tokens,
                        const void *conv_state, int tree_fork) {
#if defined(__linux__)
    if (!ctx || !ctx->enabled || !tokens || !conv_state || n_tokens == 0 || n_tokens > 4096u)
        return;
    if (ctx->ngram_size < 2 || ctx->ngram_size > QWEN4_PLE_MAX_NGRAM || ctx->n_heads <= 0)
        return;
    const qwen4_recurrent_state *state = (const qwen4_recurrent_state *) conv_state;
    int base_prev[QWEN4_PLE_MAX_NGRAM - 1], sim_prev[QWEN4_PLE_MAX_NGRAM - 1];
    memcpy(base_prev, state->ple_prev_tokens, sizeof(base_prev));
    memcpy(sim_prev,  state->ple_prev_tokens, sizeof(sim_prev));
    int base_cnt = state->ple_prev_count;
    int sim_cnt  = state->ple_prev_count;
    int post_t0_prev[QWEN4_PLE_MAX_NGRAM - 1];
    int post_t0_cnt = 0;

    uintptr_t pages_stk[16 * 128];
    const size_t max_pg = n_tokens * (size_t) ctx->n_heads;
    uintptr_t *pages = (n_tokens <= 16u && max_pg <= 16u * 128u) ? pages_stk
                     : malloc(max_pg * sizeof(uintptr_t));
    if (!pages) return;
    size_t n_pages = 0;
    const uint8_t *tab = (const uint8_t *) ctx->table_iq4nl;
    const size_t rb = ctx->table_row_bytes;

    for (size_t t = 0; t < n_tokens; t++) {
        if (tree_fork && t == 2u) {
            memcpy(sim_prev, post_t0_prev, sizeof(sim_prev));
            sim_cnt = post_t0_cnt;
        }
        int context[QWEN4_PLE_MAX_NGRAM] = {0};
        int tok = tokens[t];
        context[0] = tok;
        int cut = 0;
        for (int j = 1; j < ctx->ngram_size; j++) {
            int have_idx = sim_cnt - j;
            int prev = have_idx >= 0 ? sim_prev[have_idx] : -1;
            if (cut || prev < 0 || prev == ctx->eos_token_id) {
                cut = 1;
                context[j] = ctx->eos_token_id;
            } else {
                context[j] = prev;
            }
        }
        if (sim_cnt < ctx->ngram_size - 1) {
            sim_prev[sim_cnt++] = tok;
        } else {
            if (ctx->ngram_size > 2)
                memmove(sim_prev, sim_prev + 1, (size_t)(ctx->ngram_size - 2) * sizeof(int));
            sim_prev[ctx->ngram_size - 2] = tok;
        }
        if (tree_fork && t == 0u) {
            memcpy(post_t0_prev, sim_prev, sizeof(post_t0_prev));
            post_t0_cnt = sim_cnt;
        }
        (void) base_prev; (void) base_cnt;
        if (ple_engram_has_hit_ro(ctx, context)) continue;

        for (int n = 2; n <= ctx->ngram_size; n++) {
            uint64_t mixed = (uint64_t) context[0] * ctx->multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t) context[j] * ctx->multipliers[j];
            int base = (n - 2) * ctx->heads_per_ngram;
            for (int h = 0; h < ctx->heads_per_ngram; h++) {
                int head = base + h;
                uint64_t vocab = ctx->head_vocab_sizes[head];
                uint64_t offset = ctx->head_offsets[head];
                if (vocab == 0 || offset > ctx->table_rows || vocab > ctx->table_rows - offset)
                    continue;
                uint64_t row = (mixed % vocab) + offset;
                uintptr_t pg = ((uintptr_t)(tab + (size_t) row * rb)) & ~(uintptr_t) 4095u;
                pages[n_pages++] = pg;
            }
        }
    }
    if (n_pages > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (!omp_in_parallel() && n_pages >= 8u)
#endif
        for (size_t i = 0; i < n_pages; i++) {
            (void) madvise((void *) pages[i], 4096u, MADV_WILLNEED);
        }
    }
    if (pages != pages_stk) free(pages);
#else
    (void) ctx; (void) tokens; (void) n_tokens; (void) conv_state; (void) tree_fork;
#endif
}

void ple_engram_cache_clear(ple_ctx *ctx) {
    if (!ctx || !ctx->engram_cache || !ctx->engram_sets) return;
    memset(ctx->engram_cache, 0,
           (size_t) ctx->engram_sets * QWEN4_PLE_ENGRAM_WAYS * sizeof(ple_engram_entry));
    ctx->engram_clock = 0;
    ctx->engram_hits = 0;
    ctx->engram_misses = 0;
}

int ple_run_multi_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
                     float *streams, int n_snaps, const int *snap_indices,
                     qwen4_ple_snapshot *const *out_snaps) {
    if (!ctx || !tokens || !streams || !conv_state || n_tokens == 0) return -1;
    if (!ctx->enabled) return 0;
    const int ngram_size = ctx->ngram_size;
    if (ngram_size < 2 || ngram_size > QWEN4_PLE_MAX_NGRAM) return -1;
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_snaps)) return -1;

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    float conv_out[QWEN4_HC_DIM];
    const size_t ple_row_bytes = ctx->table_row_bytes;

    /* Zero-malloc stack fast path for `n_tokens <= 8` (100% of decode, tree2, & speculative verify!) */
    int    contexts_stk[8][QWEN4_PLE_MAX_NGRAM];
    float  keys_stk[8 * QWEN4_HC_DIM];
    float  vals_stk[8 * QWEN4_N_EMBD];
    float  gated_stk[8 * QWEN4_HC_DIM];
    float  norm_stk[8 * QWEN4_HC_DIM];
    size_t miss_idx_stk[8];
    int    miss_src_stk[8];
    float  miss_emb_stk[8 * 2048u];
    int    batch_ht_stk[64];

    const int use_stk = (n_tokens <= 8u);
    int (*contexts)[QWEN4_PLE_MAX_NGRAM] = use_stk ? contexts_stk : calloc(n_tokens, sizeof(*contexts));
    float  *keys_all  = use_stk ? keys_stk     : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float  *vals_all  = use_stk ? vals_stk     : malloc(n_tokens * QWEN4_N_EMBD * sizeof(float));
    float  *gated_all = use_stk ? gated_stk    : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    float  *norm_all  = use_stk ? norm_stk     : malloc(n_tokens * QWEN4_HC_DIM * sizeof(float));
    size_t *miss_idx  = use_stk ? miss_idx_stk : malloc(n_tokens * sizeof(size_t));
    int    *miss_src  = use_stk ? miss_src_stk : malloc(n_tokens * sizeof(int));
    float  *miss_emb  = use_stk ? miss_emb_stk : malloc(n_tokens * 2048u * sizeof(float));
    size_t hcap = 64u;
    while (hcap < n_tokens * 2u) hcap *= 2u;
    int *batch_ht = use_stk ? batch_ht_stk : malloc(hcap * sizeof(int));
    int rc = -1;
    if (!contexts || !keys_all || !vals_all || !gated_all || !norm_all ||
        !miss_idx || !miss_src || !miss_emb || !batch_ht) goto batch_out;
    if (use_stk) memset(contexts_stk, 0, n_tokens * sizeof(*contexts));
    for (size_t i = 0; i < hcap; i++) batch_ht[i] = -1;

    int sim_prev[QWEN4_PLE_MAX_NGRAM - 1];
    memcpy(sim_prev, state->ple_prev_tokens, sizeof(sim_prev));
    int sim_count = state->ple_prev_count;
    size_t n_miss = 0;

    for (size_t t = 0; t < n_tokens; t++) {
        miss_src[t] = -1;
        int token = tokens[t];
        contexts[t][0] = token;
        int cut = 0;
        for (int j = 1; j < ngram_size; j++) {
            int have_idx = sim_count - j;
            int prev = have_idx >= 0 ? sim_prev[have_idx] : -1;
            if (cut || prev < 0 || prev == ctx->eos_token_id) {
                cut = 1;
                contexts[t][j] = ctx->eos_token_id;
            } else {
                contexts[t][j] = prev;
            }
        }
        if (sim_count < ngram_size - 1) {
            sim_prev[sim_count++] = token;
        } else {
            if (ngram_size > 2) {
                memmove(sim_prev, sim_prev + 1, (size_t) (ngram_size - 2) * sizeof(int));
            }
            sim_prev[ngram_size - 2] = token;
        }

        /* Check if an identical n-gram already missed earlier in THIS batch */
        uint32_t bh = ple_hash_context(contexts[t], ctx->ngram_size, (uint32_t)(hcap - 1u));
        int dup_m = -1;
        while (batch_ht[bh] >= 0) {
            int m_cand = batch_ht[bh];
            size_t t_cand = miss_idx[m_cand];
            if (memcmp(contexts[t_cand], contexts[t], (size_t) ctx->ngram_size * sizeof(int)) == 0) {
                dup_m = m_cand;
                break;
            }
            bh = (bh + 1u) & (uint32_t)(hcap - 1u);
        }
        if (dup_m >= 0) {
            miss_src[t] = dup_m;
            ctx->engram_hits++;
            continue;
        }

        const ple_engram_entry *hit = ple_engram_lookup(ctx, contexts[t]);
        if (hit) {
            memcpy(keys_all + t * QWEN4_HC_DIM, hit->key_normed, QWEN4_HC_DIM * sizeof(float));
            memcpy(vals_all + t * QWEN4_N_EMBD, hit->value, QWEN4_N_EMBD * sizeof(float));
        } else {
            batch_ht[bh] = (int) n_miss;
            miss_idx[n_miss++] = t;
        }
    }

    if (n_miss > 0) {
        /* Gather & dequantize all `n_miss * n_heads` PLE rows in parallel across 12 threads (`QD = 12` NVMe!) */
        int gather_fail = 0;
        const size_t total_heads = n_miss * (size_t) ctx->n_heads;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:gather_fail) if (!omp_in_parallel() && total_heads >= 4u)
#endif
        for (size_t mh = 0; mh < total_heads; mh++) {
            const size_t m = mh / (size_t) ctx->n_heads;
            const int head = (int)(mh % (size_t) ctx->n_heads);
            const size_t t = miss_idx[m];
            const int n = 2 + (head / ctx->heads_per_ngram);
            uint64_t mixed = (uint64_t) contexts[t][0] * ctx->multipliers[0];
            for (int j = 1; j < n; j++) mixed ^= (uint64_t) contexts[t][j] * ctx->multipliers[j];
            uint64_t vocab = ctx->head_vocab_sizes[head];
            uint64_t offset = ctx->head_offsets[head];
            if (vocab == 0 || offset > ctx->table_rows || vocab > ctx->table_rows - offset) {
                gather_fail = 1;
                continue;
            }
            uint64_t row = (mixed % vocab) + offset;
            const uint8_t *src = (const uint8_t *) ctx->table_iq4nl + (size_t) row * ple_row_bytes;
            if (ggml_dequant_row_f32(ctx->table_type, src,
                                     miss_emb + m * 2048u + (size_t) head * (size_t) ctx->head_dim,
                                     (size_t) ctx->head_dim) != 0) {
                gather_fail = 1;
            }
        }
        if (gather_fail) goto batch_out;

        float miss_keys_stk[8 * QWEN4_HC_DIM];
        float miss_vals_stk[8 * QWEN4_N_EMBD];
        float *miss_keys = n_miss <= 8u ? miss_keys_stk : malloc(n_miss * QWEN4_HC_DIM * sizeof(float));
        float *miss_vals = n_miss <= 8u ? miss_vals_stk : malloc(n_miss * QWEN4_N_EMBD * sizeof(float));
        if (!miss_keys || !miss_vals) {
            if (miss_keys != miss_keys_stk) free(miss_keys);
            if (miss_vals != miss_vals_stk) free(miss_vals);
            goto batch_out;
        }
        int proj_ok = 0;
        if (ctx->ple_key_type == GGML_T_Q8_0 && ctx->ple_value_type == GGML_T_Q8_0) {
            const size_t q8_rb = (2048u / 32u) * 34u;
            uint8_t emb_q8_stk[8 * (2048u / 32u) * 34u];
            uint8_t *emb_q8 = n_miss <= 8u ? emb_q8_stk : malloc(n_miss * q8_rb);
            if (emb_q8) {
                for (size_t m = 0; m < n_miss; m++) {
                    q8_0_quant_row(miss_emb + m * 2048u, emb_q8 + m * q8_rb, 2048u);
                }
                const uint8_t *b_list[2] = {
                    (const uint8_t *) ctx->ple_key,
                    (const uint8_t *) ctx->ple_value,
                };
                const size_t n_list[2] = { QWEN4_HC_DIM, QWEN4_N_EMBD };
                float *c_list[2] = { miss_keys, miss_vals };
                proj_ok = (matmul_multi_q8_0_prequant_cpu(emb_q8, 2u, b_list, n_list, c_list,
                                                          n_miss, 2048u) == 0);
                if (emb_q8 != emb_q8_stk) free(emb_q8);
            }
        } else {
            proj_ok = (matmul_any_f32(miss_emb, ctx->ple_key, ctx->ple_key_type, miss_keys,
                                      n_miss, QWEN4_HC_DIM, 2048) == 0 &&
                       matmul_any_f32(miss_emb, ctx->ple_value, ctx->ple_value_type, miss_vals,
                                      n_miss, QWEN4_N_EMBD, 2048) == 0);
        }
        if (!proj_ok) {
            if (miss_keys != miss_keys_stk) free(miss_keys);
            if (miss_vals != miss_vals_stk) free(miss_vals);
            goto batch_out;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_miss >= 2)
#endif
        for (size_t m = 0; m < n_miss; m++) {
            float *mk = miss_keys + m * QWEN4_HC_DIM;
            for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
                rms_norm_inplace(mk + (size_t) s * QWEN4_N_EMBD,
                                 ctx->norm_key + (size_t) s * QWEN4_N_EMBD,
                                 QWEN4_N_EMBD, ctx->rms_eps);
            }
            size_t t = miss_idx[m];
            memcpy(keys_all + t * QWEN4_HC_DIM, mk, QWEN4_HC_DIM * sizeof(float));
            memcpy(vals_all + t * QWEN4_N_EMBD, miss_vals + m * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
        }
        for (size_t m = 0; m < n_miss; m++) {
            size_t t = miss_idx[m];
            ple_engram_insert(ctx, contexts[t], keys_all + t * QWEN4_HC_DIM, vals_all + t * QWEN4_N_EMBD);
        }
        for (size_t t = 0; t < n_tokens; t++) {
            if (miss_src[t] >= 0) {
                size_t t0 = miss_idx[(size_t) miss_src[t]];
                memcpy(keys_all + t * QWEN4_HC_DIM, keys_all + t0 * QWEN4_HC_DIM, QWEN4_HC_DIM * sizeof(float));
                memcpy(vals_all + t * QWEN4_N_EMBD, vals_all + t0 * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
                (void) ple_engram_lookup(ctx, contexts[t]);
                ctx->engram_hits--; /* already counted when matched in batch_ht */
            }
        }
        if (miss_keys != miss_keys_stk) free(miss_keys);
        if (miss_vals != miss_vals_stk) free(miss_vals);
    }

    /* Compute per-token query norm, gated_value, and conv norm */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_tokens >= 2)
#endif
    for (size_t t = 0; t < n_tokens; t++) {
        float q_loc[QWEN4_HC_DIM];
        const float *key_t = keys_all + t * QWEN4_HC_DIM;
        const float *val_t = vals_all + t * QWEN4_N_EMBD;
        const float *tok_streams = streams + t * QWEN4_HC_DIM;
        float *gv_t = gated_all + t * QWEN4_HC_DIM;
        float *nm_t = norm_all  + t * QWEN4_HC_DIM;

        memcpy(q_loc, tok_streams, QWEN4_HC_DIM * sizeof(float));
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            rms_norm_inplace(q_loc + (size_t) s * QWEN4_N_EMBD,
                             ctx->norm_query + (size_t) s * QWEN4_N_EMBD,
                             QWEN4_N_EMBD, ctx->rms_eps);
            double dot = 0.0;
            for (int d = 0; d < QWEN4_N_EMBD; d++)
                dot += (double) key_t[s * QWEN4_N_EMBD + d] * (double) q_loc[s * QWEN4_N_EMBD + d];
            float score = (float) (dot / sqrt((double) QWEN4_N_EMBD));
            float gate = sigmoid_f32(copysignf(sqrtf(fmaxf(fabsf(score), 1e-6f)), score));
            float *stream = gv_t + (size_t) s * QWEN4_N_EMBD;
            for (int d = 0; d < QWEN4_N_EMBD; d++) stream[d] = val_t[d] * gate;
        }
        memcpy(nm_t, gv_t, QWEN4_HC_DIM * sizeof(float));
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            rms_norm_inplace(nm_t + (size_t) s * QWEN4_N_EMBD,
                             ctx->norm_conv + (size_t) s * QWEN4_N_EMBD,
                             QWEN4_N_EMBD, ctx->rms_eps);
        }
    }

    if (n_snaps > 0 && out_snaps[0] && snap_indices[0] == 0 && n_tokens > 2u && n_tokens <= 128u) {
        if (n_tokens > ctx->verify_cap) {
            float *nh = realloc(ctx->verify_norm_hist, n_tokens * QWEN4_HC_DIM * sizeof(float));
            if (!nh) goto batch_out;
            ctx->verify_norm_hist = nh;
            ctx->verify_cap = n_tokens;
        }
        memcpy(ctx->verify_norm_hist, norm_all, n_tokens * QWEN4_HC_DIM * sizeof(float));
    }

    /* Fast parallel AVX2 conv1d + residual add + O(1)-shift PLE history (handles all n_snaps!) */
    if (ctx->conv_kernel == 4 && ctx->owned_conv_t) {
        int conv_bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:conv_bad) if (!omp_in_parallel())
#endif
        for (size_t t = 0; t < n_tokens; t++) {
            float *tok_streams = streams + t * QWEN4_HC_DIM;
            const float *gv_t  = gated_all + t * QWEN4_HC_DIM;
            const float *s_rows[4];
            for (int k = 0; k < 4; k++) {
                size_t age = (size_t)(3 - k) * (size_t) ctx->ngram_size;
                if (t >= age) {
                    s_rows[k] = norm_all + (t - age) * QWEN4_HC_DIM;
                } else {
                    size_t back = age - t;
                    s_rows[k] = state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - back) * QWEN4_HC_DIM;
                }
            }
            float co_loc[QWEN4_HC_DIM];
            cpu_ple_conv(co_loc, s_rows[0], s_rows[1], s_rows[2], s_rows[3], ctx->owned_conv_t);
            for (int d = 0; d < QWEN4_HC_DIM; d++) {
                if (!isfinite(co_loc[d])) { conv_bad = 1; break; }
                tok_streams[d] += gv_t[d] + co_loc[d];
            }
        }
        if (conv_bad) goto batch_out;

        /* Export any requested snapshots directly from `state->ple_conv_history` + `norm_all` */
        for (int s = 0; s < n_snaps; s++) {
            if (!out_snaps[s] || snap_indices[s] < 0 || (size_t) snap_indices[s] >= n_tokens)
                continue;
            const size_t cnt_s = (size_t) snap_indices[s] + 1u;
            if (cnt_s >= QWEN4_PLE_CONV_HISTORY) {
                memcpy(out_snaps[s]->ple_conv_history,
                       norm_all + (cnt_s - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
                       QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
            } else {
                const size_t keep_s = QWEN4_PLE_CONV_HISTORY - cnt_s;
                memcpy(out_snaps[s]->ple_conv_history,
                       state->ple_conv_history + cnt_s * QWEN4_HC_DIM,
                       keep_s * QWEN4_HC_DIM * sizeof(float));
                memcpy(out_snaps[s]->ple_conv_history + keep_s * QWEN4_HC_DIM,
                       norm_all, cnt_s * QWEN4_HC_DIM * sizeof(float));
            }
            int sp_toks[QWEN4_PLE_MAX_NGRAM - 1];
            memcpy(sp_toks, state->ple_prev_tokens, sizeof(sp_toks));
            int sp_cnt = state->ple_prev_count;
            for (size_t ti = 0; ti < cnt_s; ti++) {
                if (sp_cnt < ctx->ngram_size - 1) {
                    sp_toks[sp_cnt++] = tokens[ti];
                } else {
                    memmove(sp_toks, sp_toks + 1, (size_t)(ctx->ngram_size - 2) * sizeof(int));
                    sp_toks[ctx->ngram_size - 2] = tokens[ti];
                }
            }
            memcpy(out_snaps[s]->ple_prev_tokens, sp_toks, sizeof(sp_toks));
            out_snaps[s]->ple_prev_count = sp_cnt;
        }

        if (n_tokens >= QWEN4_PLE_CONV_HISTORY) {
            memcpy(state->ple_conv_history,
                   norm_all + (n_tokens - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
                   QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
        } else {
            const size_t keep = QWEN4_PLE_CONV_HISTORY - n_tokens;
            memmove(state->ple_conv_history,
                    state->ple_conv_history + n_tokens * QWEN4_HC_DIM,
                    keep * QWEN4_HC_DIM * sizeof(float));
            memcpy(state->ple_conv_history + keep * QWEN4_HC_DIM,
                   norm_all, n_tokens * QWEN4_HC_DIM * sizeof(float));
        }
        for (size_t t = 0; t < n_tokens; t++) {
            int token = tokens[t];
            if (state->ple_prev_count < ctx->ngram_size - 1) {
                state->ple_prev_tokens[state->ple_prev_count++] = token;
            } else {
                memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                        (size_t) (ctx->ngram_size - 2) * sizeof(int));
                state->ple_prev_tokens[ctx->ngram_size - 2] = token;
            }
        }
        rc = 0;
        goto batch_out;
    }

    for (size_t t = 0; t < n_tokens; t++) {
        int token = tokens[t];
        float *tok_streams = streams + t * QWEN4_HC_DIM;
        const float *gv_t = gated_all + t * QWEN4_HC_DIM;
        const float *nm_t = norm_all  + t * QWEN4_HC_DIM;

        for (int c = 0; c < QWEN4_HC_DIM; c++) {
            float sum = 0.0f;
            for (int k = 0; k < ctx->conv_kernel; k++) {
                int age = (ctx->conv_kernel - 1 - k) * ctx->ngram_size;
                float sample = age == 0 ? nm_t[c] :
                    state->ple_conv_history[(size_t) (QWEN4_PLE_CONV_HISTORY - age) * QWEN4_HC_DIM + c];
                sum += bf16_to_f32(ctx->conv1d[c * ctx->conv_kernel + k]) * sample;
            }
            conv_out[c] = silu_f32(sum);
            if (!isfinite(conv_out[c])) goto batch_out;
        }

        for (int d = 0; d < QWEN4_HC_DIM; d++) tok_streams[d] += gv_t[d] + conv_out[d];

        memmove(state->ple_conv_history,
                state->ple_conv_history + QWEN4_HC_DIM,
                (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM * sizeof(float));
        memcpy(state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM,
               nm_t, QWEN4_HC_DIM * sizeof(float));

        if (state->ple_prev_count < ctx->ngram_size - 1) {
            state->ple_prev_tokens[state->ple_prev_count++] = token;
        } else {
            memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                    (size_t) (ctx->ngram_size - 2) * sizeof(int));
            state->ple_prev_tokens[ctx->ngram_size - 2] = token;
        }

        for (int s = 0; s < n_snaps; s++) {
            if (out_snaps[s] && snap_indices[s] >= 0 && t == (size_t) snap_indices[s]) {
                memcpy(out_snaps[s]->ple_conv_history, state->ple_conv_history,
                       sizeof(state->ple_conv_history));
                memcpy(out_snaps[s]->ple_prev_tokens, state->ple_prev_tokens,
                       sizeof(state->ple_prev_tokens));
                out_snaps[s]->ple_prev_count = state->ple_prev_count;
            }
        }
    }
    rc = 0;

batch_out:
    if (!use_stk) {
        free(contexts);
        free(keys_all);
        free(vals_all);
        free(gated_all);
        free(norm_all);
        free(miss_idx);
        free(miss_src);
        free(miss_emb);
        free(batch_ht);
    }
    return rc;
}

int ple_run_ex(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state,
               float *streams, int snap_idx, qwen4_ple_snapshot *out_snap) {
    if (out_snap && snap_idx >= 0) {
        return ple_run_multi_ex(ctx, tokens, n_tokens, conv_state, streams, 1, &snap_idx, &out_snap);
    }
    return ple_run_multi_ex(ctx, tokens, n_tokens, conv_state, streams, 0, NULL, NULL);
}

int ple_run_tree2_ex(ple_ctx *ctx, const int tokens[3], void *conv_state,
                     float *streams, qwen4_ple_snapshot *out_snap0) {
    if (!ctx || !tokens || !conv_state || !streams || !out_snap0) return -1;
    if (!ctx->enabled) return 0;
    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    const int s0 = 0;
    if (ple_run_multi_ex(ctx, &tokens[0], 1u, conv_state, streams + 0u * QWEN4_HC_DIM,
                         1, &s0, &out_snap0) != 0)
        return -1;
    if (ple_run_multi_ex(ctx, &tokens[1], 1u, conv_state, streams + 1u * QWEN4_HC_DIM,
                         0, NULL, NULL) != 0)
        return -1;
    qwen4_ple_snapshot snap_t1;
    memcpy(snap_t1.ple_conv_history, state->ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(snap_t1.ple_prev_tokens,  state->ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    snap_t1.ple_prev_count = state->ple_prev_count;

    memcpy(state->ple_conv_history, out_snap0->ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(state->ple_prev_tokens,  out_snap0->ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    state->ple_prev_count = out_snap0->ple_prev_count;
    if (ple_run_multi_ex(ctx, &tokens[2], 1u, conv_state, streams + 2u * QWEN4_HC_DIM,
                         0, NULL, NULL) != 0)
        return -1;

    if (ctx->verify_cap < 3u) {
        float *vn = realloc(ctx->verify_norm_hist, 4u * QWEN4_HC_DIM * sizeof(float));
        if (!vn) return -1;
        ctx->verify_norm_hist = vn;
        ctx->verify_cap = 4u;
    }
    memcpy(ctx->verify_norm_hist + 2u * QWEN4_HC_DIM,
           state->ple_conv_history + (QWEN4_PLE_CONV_HISTORY - 1) * QWEN4_HC_DIM,
           QWEN4_HC_DIM * sizeof(float));

    memcpy(state->ple_conv_history, snap_t1.ple_conv_history, sizeof(state->ple_conv_history));
    memcpy(state->ple_prev_tokens,  snap_t1.ple_prev_tokens,  sizeof(state->ple_prev_tokens));
    state->ple_prev_count = snap_t1.ple_prev_count;
    return 0;
}

static int ple_fast_forward_from(const ple_ctx *ctx, void *conv_state,
                                 const int *tokens, size_t start_step, size_t count) {
    if (!ctx || !conv_state) return -1;
    if (!ctx->enabled || count == 0) return 0;
    if (!tokens || !ctx->verify_norm_hist || start_step + count > ctx->verify_cap) return -1;

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) conv_state;
    const float *src_rows = ctx->verify_norm_hist + start_step * QWEN4_HC_DIM;
    if (count >= QWEN4_PLE_CONV_HISTORY) {
        memcpy(state->ple_conv_history,
               src_rows + (count - QWEN4_PLE_CONV_HISTORY) * QWEN4_HC_DIM,
               QWEN4_PLE_CONV_HISTORY * QWEN4_HC_DIM * sizeof(float));
    } else {
        const size_t keep = QWEN4_PLE_CONV_HISTORY - count;
        memmove(state->ple_conv_history,
                state->ple_conv_history + count * QWEN4_HC_DIM,
                keep * QWEN4_HC_DIM * sizeof(float));
        memcpy(state->ple_conv_history + keep * QWEN4_HC_DIM,
               src_rows, count * QWEN4_HC_DIM * sizeof(float));
    }
    for (size_t i = 0; i < count; i++) {
        int token = tokens[i];
        if (state->ple_prev_count < ctx->ngram_size - 1) {
            state->ple_prev_tokens[state->ple_prev_count++] = token;
        } else {
            memmove(state->ple_prev_tokens, state->ple_prev_tokens + 1,
                    (size_t) (ctx->ngram_size - 2) * sizeof(int));
            state->ple_prev_tokens[ctx->ngram_size - 2] = token;
        }
    }
    return 0;
}

int ple_fast_forward(const ple_ctx *ctx, void *conv_state,
                     const int *tokens_after_t0, size_t count) {
    return ple_fast_forward_from(ctx, conv_state, tokens_after_t0, 1u, count);
}

int ple_run(ple_ctx *ctx, const int *tokens, size_t n_tokens, void *conv_state, float *streams) {
    return ple_run_ex(ctx, tokens, n_tokens, conv_state, streams, -1, NULL);
}

void ple_cleanup(ple_ctx *ctx) {
    if (!ctx) return;
    if (ctx->owned_ple_file) {
        gguf_close(ctx->owned_ple_file);
        free(ctx->owned_ple_file);
    }
    free(ctx->engram_cache);
    free(ctx->verify_norm_hist);
    free(ctx->owned_conv_t);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 3. Recurrent Gated Delta-Net Mixer (30 blocks)
 * ============================================================================ */

int ssm_init(ssm_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || qwen4_is_qsa_block(block_idx)) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    ctx->rms_eps = rms_eps;

    const uint64_t qkvz_dims[2] = {2048, 12288};
    const uint64_t conv_dims[2] = {4, 8192};
    const uint64_t d32_dims[1]  = {32};
    const uint64_t ba_dims[2]   = {2048, 64};
    const uint64_t norm_dims[1] = {128};
    const uint64_t out_dims[2]  = {4096, 2048};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.attn_qkv_gate.weight", block_idx);
    ctx->qkv_gate_weight = require_linear_any(set, name, 2, qkvz_dims, &ctx->qkv_gate_type);
    snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", block_idx);
    ctx->conv1d_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 2, conv_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_a", block_idx);
    ctx->ssm_a = gguf_set_require_tensor(set, name, GGML_T_F32, 1, d32_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_beta_alpha.weight", block_idx);
    ctx->beta_alpha_weight = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, ba_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_dt.bias", block_idx);
    ctx->dt_bias = gguf_set_require_tensor(set, name, GGML_T_F32, 1, d32_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_norm.weight", block_idx);
    ctx->norm_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 1, norm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ssm_out.weight", block_idx);
    ctx->out_weight = require_linear_any(set, name, 2, out_dims, &ctx->out_type);

    if (!(ctx->qkv_gate_weight && ctx->conv1d_weight && ctx->ssm_a &&
          ctx->beta_alpha_weight && ctx->dt_bias && ctx->norm_weight && ctx->out_weight)) {
        return -1;
    }
    ctx->owned_conv_t = malloc(4u * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
    if (ctx->owned_conv_t) {
        for (int c = 0; c < QWEN4_SSM_CONV_CHANNELS; c++) {
            const float *w = ctx->conv1d_weight + (size_t) c * 4u;
            ctx->owned_conv_t[0u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[0];
            ctx->owned_conv_t[1u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[1];
            ctx->owned_conv_t[2u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[2];
            ctx->owned_conv_t[3u * QWEN4_SSM_CONV_CHANNELS + (size_t) c] = w[3];
        }
    }
    return 0;
}

static int run_coop_out_q8_0(struct prefill_ctx *npu, int use_npu, int slot_id,
                             const float *in_mat, const uint8_t *w_q8, float *out_mat,
                             size_t M, size_t N, size_t K) {
    int rc = use_npu ? npu_try_out(npu, slot_id, in_mat, w_q8, out_mat, M, N, K)
                     : gpu_out(in_mat, w_q8, out_mat, M, N, K);
    return rc == 1 ? matmul_q8_0_f32(in_mat, w_q8, out_mat, M, N, K) : rc;
}

/* Process-shared GDN workspace: eliminates 30 x 96 MiB = 2.88 GB/pass of `mmap`/`munmap`
 * kernel zero-page faults + IPI TLB shootdowns across prefill passes while keeping steady-state
 * scratch at 1x instead of 30x! */
static int    g_ssm_ws_busy = 0;
static size_t g_ssm_ws_cap  = 0;
static float *g_ssm_ws_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void ssm_shared_ws_dtor(void) {
    free(g_ssm_ws_buf);
    g_ssm_ws_buf = NULL;
    g_ssm_ws_cap = 0;
}
#endif

#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
/* One slot per head pair, not per thread: each iteration owns a cache line,
 * and no assumed team size or shared counters affect the dynamic schedule. */
typedef struct {
    _Alignas(64) double ready;
    double start, finish;
    int tid, nth;
} wy_head_sample;
_Static_assert(sizeof(wy_head_sample) == 64, "WY samples must not share cache lines");

static void wy_trace_emit(const wy_head_sample *heads, double begin, double end) {
    qwen4_trace_event("wy_heads", begin, "\"total_ms\":%.6f,\"nth\":%d,\"pairs\":%d",
                     end - begin, heads[0].nth, QWEN4_SSM_K_HEADS);
    for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) {
        const wy_head_sample *h = &heads[kh];
        qwen4_trace_event("wy_head", begin,
                         "\"kh\":%d,\"tid\":%d,\"ready_ms\":%.6f,\"start_ms\":%.6f,\"finish_ms\":%.6f",
                         kh, h->tid, h->ready - begin, h->start - begin, h->finish - begin);
    }
}

/* The two selected pairs in a block are each owned by one existing kh task.
 * Separate counting from timing: extra matrix reads must not charge a stage. */
enum { WY_DETAIL_TIMING = 1, WY_DETAIL_COUNTS = 2 };
enum { WY_PREP, WY_DECAY_DELTA, WY_CORE, WY_RANK, WY_RECUR, WY_STAGE_COUNT };
typedef struct { double wall, cpu; } wy_clock;
typedef struct {
    _Alignas(64) wy_clock stage[WY_STAGE_COUNT];
    size_t wy_tiles, recur_tiles, forced_scalar_rows, forced_scalar_terms, forced_scalar_nonzero_d;
    size_t sub_egamma, sub_l_decay, sub_l_core, sub_delta, sub_delta_scaled;
    int tid, cpu_clock_failed;
} wy_v_sample;

static wy_clock wy_detail_now(void) {
    struct timespec ts;
    const double wall = qwen4_trace_now_ms();
    const double cpu = clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0
                         ? ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6 : -1.0;
    return (wy_clock){wall, cpu};
}

static void wy_detail_mark(wy_v_sample *sample, int stage, wy_clock *start) {
    wy_clock end = wy_detail_now();
    sample->stage[stage].wall += end.wall - start->wall;
    if (start->cpu < 0.0 || end.cpu < 0.0) sample->cpu_clock_failed = 1;
    else sample->stage[stage].cpu += end.cpu - start->cpu;
    *start = end;
}

/* Inspect IEEE binary32 bits without FP compares/conversions (including sNaN). */
static uint32_t wy_abs_bits(const float *p) {
    uint32_t bits;
    memcpy(&bits, p, sizeof(bits));
    return bits & UINT32_C(0x7fffffff);
}

static size_t wy_subnormal_count(const float *p, int n) {
    size_t count = 0;
    for (int i = 0; i < n; i++) {
        uint32_t bits = wy_abs_bits(p + i);
        count += bits != 0 && bits < UINT32_C(0x00800000);
    }
    return count;
}

static void wy_detail_count_decay(wy_v_sample *sample, int B, const double *gamma,
                                  const float *egamma, const float D[64][64], const float L[64][64],
                                  const float Delta[64][128]) {
    sample->sub_egamma += wy_subnormal_count(egamma, B);
    for (int b = 0; b < B; b++) {
        /* All CPU providers use scalar relative decay here. This does not
         * count ISA-specific scalar tails on rows above the threshold. */
        if (gamma[b] <= -80.0) {
            sample->forced_scalar_rows++;
            sample->forced_scalar_terms += (size_t)b;
            for (int r = 0; r < b; r++) sample->forced_scalar_nonzero_d += wy_abs_bits(&D[b][r]) != 0;
        }
        sample->sub_l_decay += wy_subnormal_count(L[b], b);
        sample->sub_delta += wy_subnormal_count(Delta[b], 128);
    }
}

static void wy_detail_emit(const wy_v_sample samples[2][2], int hot_kh, int mode, double begin) {
    for (int pair = 0; pair < 2; pair++) {
        const int kh = pair ? hot_kh : 0;
        for (int vp = 0; vp < 2; vp++) {
            const wy_v_sample *s = &samples[pair][vp];
            const int h = kh + vp * QWEN4_SSM_K_HEADS;
            if (mode == WY_DETAIL_TIMING) {
                qwen4_trace_event("wy_v_timing", begin,
                    "\"kh\":%d,\"h\":%d,\"tid\":%d,\"wy_tiles\":%zu,\"recur_tiles\":%zu,\"cpu_valid\":%d,"
                    "\"prep_ms\":[%.6f,%.6f],\"decay_delta_ms\":[%.6f,%.6f],\"core_ms\":[%.6f,%.6f],"
                    "\"rank_ms\":[%.6f,%.6f],\"recur_ms\":[%.6f,%.6f]",
                    kh, h, s->tid, s->wy_tiles, s->recur_tiles, !s->cpu_clock_failed,
                    s->stage[WY_PREP].wall, s->stage[WY_PREP].cpu,
                    s->stage[WY_DECAY_DELTA].wall, s->stage[WY_DECAY_DELTA].cpu,
                    s->stage[WY_CORE].wall, s->stage[WY_CORE].cpu,
                    s->stage[WY_RANK].wall, s->stage[WY_RANK].cpu,
                    s->stage[WY_RECUR].wall, s->stage[WY_RECUR].cpu);
            } else {
                qwen4_trace_event("wy_v_counts", begin,
                    "\"kh\":%d,\"h\":%d,\"tid\":%d,\"wy_tiles\":%zu,\"recur_tiles\":%zu,"
                    "\"forced_scalar_rows\":%zu,\"forced_scalar_terms\":%zu,\"forced_scalar_nonzero_d\":%zu,"
                    "\"sub_egamma\":%zu,\"sub_l_decay\":%zu,\"sub_l_core\":%zu,\"sub_delta\":%zu,\"sub_delta_scaled\":%zu",
                    kh, h, s->tid, s->wy_tiles, s->recur_tiles, s->forced_scalar_rows,
                    s->forced_scalar_terms, s->forced_scalar_nonzero_d, s->sub_egamma,
                    s->sub_l_decay, s->sub_l_core, s->sub_delta, s->sub_delta_scaled);
            }
        }
    }
}
#endif

#if (defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER) || WY_GATE_RISK
#ifndef CPU_WY_XOVER_PROBE
static inline wy_xover_slot cpu_wy_xover_probe(int tid, int after) {
    (void)tid;
    (void)after;
    return (wy_xover_slot){.cpu = -1};
}
#endif

/* The gate barrier publishes immutable slots; all threads see the same plan. */
static int wy_xover_owners(const wy_xover_slot *pre, int nth, int *p_tid, int *e_tid) {
    if (nth != WY_XOVER_TEAM) return 0;
    unsigned seen = 0;
    int p = -1, e = -1, n_p = 0, n_e = 0;
    for (int i = 0; i < nth; i++) {
        const wy_xover_slot s = pre[i];
        if (!s.ok || s.cpu < 0 || s.cpu >= 16 || s.fp_control != pre[0].fp_control ||
            (seen & (1u << s.cpu))) return 0;
        seen |= 1u << s.cpu;
        n_p += s.kind == WY_XOVER_P;
        n_e += s.kind == WY_XOVER_E;
        if (s.cpu == 6 && s.kind == WY_XOVER_P) p = i;
        if (s.cpu == 8 && s.kind == WY_XOVER_E) e = i;
    }
    if (p < 0 || e < 0 || n_p != 4 || n_e != 8) return 0;
    *p_tid = p;
    *e_tid = e;
    return 1;
}

static int wy_xover_unchanged(wy_xover_slot a, wy_xover_slot b) {
    return a.ok && b.ok && a.cpu == b.cpu && a.kind == b.kind && a.fp_control == b.fp_control;
}
#endif

#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
enum { WY_HOT_P = 1, WY_HOT_E = 2 };
typedef struct {
    wy_xover_slot pre[WY_XOVER_TEAM], post[WY_XOVER_TEAM];
    int mode, hot_kh, nth, p_tid, e_tid;
    double start;
} wy_xover;

/* Correlate crossover and WY events within the same forward pass and block,
 * not by timestamp equality. Post samples exist only for the two owners. */
static void wy_xover_emit(const wy_xover *x) {
    const int applied = x->p_tid >= 0;
    const int valid = applied && wy_xover_unchanged(x->pre[x->p_tid], x->post[x->p_tid]) &&
                      wy_xover_unchanged(x->pre[x->e_tid], x->post[x->e_tid]);
    qwen4_trace_event("wy_crossover", x->start,
                     "\"mode\":\"%s\",\"nth\":%d,\"hot_kh\":%d,\"p_tid\":%d,\"e_tid\":%d,\"applied\":%d,\"valid\":%d",
                     x->mode == WY_HOT_P ? "hot-p" : "hot-e", x->nth, x->hot_kh, x->p_tid, x->e_tid, applied, valid);
    if (x->nth != WY_XOVER_TEAM) return;
    for (int i = 0; i < x->nth; i++) {
        const int owner = applied && (i == x->p_tid || i == x->e_tid);
        const int kh = !owner ? -1 : ((i == x->p_tid) == (x->mode == WY_HOT_P) ? x->hot_kh : 0);
        const wy_xover_slot a = x->pre[i], b = owner ? x->post[i] : (wy_xover_slot){.cpu = -1};
        qwen4_trace_event("wy_crossover_worker", x->start,
                         "\"tid\":%d,\"reserved_kh\":%d,\"pre_cpu\":%d,\"pre_kind\":%d,\"pre_fp\":%u,\"pre_ok\":%d,"
                         "\"post_cpu\":%d,\"post_kind\":%d,\"post_fp\":%u,\"post_ok\":%d",
                         i, kh, a.cpu, a.kind, a.fp_control, a.ok, b.cpu, b.kind, b.fp_control, b.ok);
    }
}
#endif

#if WY_GATE_RISK
enum { WY_RISK_TIMING = 1, WY_RISK_FEATURES = 2 };
typedef struct {
    wy_xover_slot pre[WY_XOVER_TEAM], post[WY_XOVER_TEAM];
    wy_gate_pair_risk pair[QWEN4_SSM_K_HEADS];
    int mode, nth;
} wy_risk_trace;

static uint64_t wy_risk_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static void wy_risk_emit(const wy_risk_trace *risk, double start) {
    int p = -1, e = -1;
    int valid = wy_xover_owners(risk->pre, risk->nth, &p, &e);
    for (int i = 0; valid && i < risk->nth; i++) valid = wy_xover_unchanged(risk->pre[i], risk->post[i]);
    qwen4_trace_event("wy_risk", start, "\"mode\":\"%s\",\"nth\":%d,\"mapping_valid\":%d,\"schema\":1",
                     risk->mode == WY_RISK_FEATURES ? "features" : "timing", risk->nth, valid);
    if (risk->nth == WY_XOVER_TEAM) for (int i = 0; i < risk->nth; i++) {
        const wy_xover_slot a = risk->pre[i], b = risk->post[i];
        qwen4_trace_event("wy_risk_worker", start,
                         "\"tid\":%d,\"stable\":%d,\"pre_cpu\":%d,\"pre_kind\":%d,\"pre_fp\":%u,\"pre_ok\":%d,"
                         "\"post_cpu\":%d,\"post_kind\":%d,\"post_fp\":%u,\"post_ok\":%d",
                         i, wy_xover_unchanged(a,b), a.cpu, a.kind, a.fp_control, a.ok, b.cpu, b.kind, b.fp_control, b.ok);
    }
    if (risk->mode != WY_RISK_FEATURES) return;
    for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) {
        const wy_gate_pair_risk *pair = &risk->pair[kh];
        const wy_gate_v_risk *v0 = &pair->v[0], *v1 = &pair->v[1];
        /* Schema 1 bins: <96, [96,112), [112,126), near, cutoff, zero, ambiguous, unknown. */
#define WY_BINS(v) (v)[0], (v)[1], (v)[2], (v)[3], (v)[4], (v)[5], (v)[6], (v)[7]
        qwen4_trace_event("wy_gate_risk", start,
                         "\"kh\":%d,\"scan_ns\":%llu,\"full\":%u,\"partial\":%u,\"short\":%u,\"interior\":%u,"
                         "\"unknown\":[%u,%u],\"suffix0\":[%u,%u,%u,%u,%u,%u,%u,%u],\"end0\":[%u,%u,%u,%u,%u,%u,%u,%u],"
                         "\"suffix1\":[%u,%u,%u,%u,%u,%u,%u,%u],\"end1\":[%u,%u,%u,%u,%u,%u,%u,%u]",
                         kh, (unsigned long long)pair->scan_ns, pair->full, pair->partial, pair->short_tiles, pair->interior,
                         v0->unknown, v1->unknown, WY_BINS(v0->suffix), WY_BINS(v0->end),
                         WY_BINS(v1->suffix), WY_BINS(v1->end));
#undef WY_BINS
    }
}
#endif

static int ssm_run_impl(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                        int seq_len, int tree_fork, int prefill, int stable, int n_snaps,
                        const int *snap_indices, qwen4_ssm_snapshot *const *out_snaps) {
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_snaps)) return -1;
    if (!ctx || !input || !output || !state_cache || seq_len <= 0) return -1;
    if (tree_fork && (seq_len != 3 || n_snaps < 1 || snap_indices[0] != 0 || !out_snaps[0])) return -1;
    qwen4_recurrent_state *state = (qwen4_recurrent_state *) state_cache;
    const int prof = getenv("QWEN4_PROFILE_GDN") != NULL;
    /* The owning inference thread's state is shared explicitly with its OpenMP
     * workers; concurrent sessions retain independent accounting. */
    ssm_profile_state *prof_state = &g_ssm_prof;
    double t_prof = prof ? ssm_prof_now_ms() : 0.0;
    float qkvz_stack[4 * 12288];
    float ba_stack[4 * 64];
    float conv_stack[4 * QWEN4_SSM_CONV_CHANNELS];
    float core_stack[4 * 4096];
    float gates_stack[4 * QWEN4_SSM_V_HEADS];
    float betas_stack[4 * QWEN4_SSM_V_HEADS];

    const size_t per_tok_f = 12288u + 64u + QWEN4_SSM_CONV_CHANNELS + 4096u + 2u * QWEN4_SSM_V_HEADS;
    int   claimed_ws = 0;
    float *heap_ws   = NULL;
    float *qkvz  = qkvz_stack;
    float *ba    = ba_stack;
    float *conv  = conv_stack;
    float *core  = core_stack;
    float *gates = gates_stack;
    float *betas = betas_stack;

    if (seq_len > 4) {
        size_t need_r = (size_t) seq_len;
        float *base = NULL;
        if (__atomic_exchange_n(&g_ssm_ws_busy, 1, __ATOMIC_ACQ_REL) == 0) {
            if (need_r > g_ssm_ws_cap) {
                size_t ncap = need_r < 512u ? 512u : need_r;
                float *nb = realloc(g_ssm_ws_buf, ncap * per_tok_f * sizeof(float));
                if (nb) {
                    g_ssm_ws_buf = nb;
                    g_ssm_ws_cap = ncap;
                }
            }
            if (g_ssm_ws_cap >= need_r && g_ssm_ws_buf) {
                base = g_ssm_ws_buf;
                claimed_ws = 1;
            } else {
                __atomic_store_n(&g_ssm_ws_busy, 0, __ATOMIC_RELEASE);
            }
        }
        if (!base) {
            heap_ws = malloc(need_r * per_tok_f * sizeof(float));
            if (!heap_ws) return -1;
            base = heap_ws;
        }
        qkvz  = base;
        ba    = qkvz  + need_r * 12288u;
        conv  = ba    + need_r * 64u;
        core  = conv  + need_r * QWEN4_SSM_CONV_CHANNELS;
        gates = core  + need_r * 4096u;
        betas = gates + need_r * QWEN4_SSM_V_HEADS;
    }
    int rc = -1;
    const int use_npu_ssm = !stable && ctx->qkv_gate_type == GGML_T_Q8_0 && npu_can_dense(ctx->npu, seq_len) &&
                             ctx->block_idx >= 0 && ctx->block_idx < QWEN4_N_BLOCKS;
    const size_t npu_rows = use_npu_ssm
        ? npu_submit_input(ctx->npu, ctx->block_idx, input, ctx->qkv_gate_weight, qkvz, seq_len, 12288u) : 0;
    const int npu_qkv_pending = npu_rows != 0;

    /* Cooperative NPU/Xe + CPU execution: while accelerator computes rows/cols,
     * the CPU cores compute beta_alpha AND the remaining columns/rows! */
    int ba_rc = 0, cpu_tail_rc = 0;
    int gpu_qkv_done = 0;
    const int ssm_q8 = (!use_npu_ssm && ctx->qkv_gate_type == GGML_T_Q8_0);
    if (ssm_q8 && !stable) gpu_qkv_done = gpu_ssm(ctx, input, ba, qkvz, seq_len);
    if (!gpu_qkv_done) {
        if (npu_rows == 0u && ssm_q8 && ctx->owned_ba_q8) {
            const size_t ssm_in_q8_rb = (2048u / 32u) * 34u;
            uint8_t ssm_in_q8_stk[16 * (2048u / 32u) * 34u];
            int claimed_ssm_q8 = 0;
            uint8_t *ssm_in_q8 = (size_t) seq_len <= 16u ? ssm_in_q8_stk
                               : layers_acquire_tmp_ws((size_t) seq_len * ssm_in_q8_rb, &claimed_ssm_q8);
            if (!ssm_in_q8) goto out;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 16)
#endif
            for (int t = 0; t < seq_len; t++) {
                q8_0_quant_row(input + (size_t) t * 2048u, ssm_in_q8 + (size_t) t * ssm_in_q8_rb, 2048u);
            }
            const uint8_t *b_list[2] = { ctx->owned_ba_q8, (const uint8_t *) ctx->qkv_gate_weight };
            const size_t   n_list[2] = { 64u, 12288u };
            float         *c_list[2] = { ba, qkvz };
            int mrc = matmul_multi_q8_0_prequant_cpu(ssm_in_q8, 2u, b_list, n_list, c_list,
                                                     (size_t) seq_len, 2048u);
            if (ssm_in_q8 != ssm_in_q8_stk) layers_release_tmp_ws(ssm_in_q8, claimed_ssm_q8);
            if (mrc != 0) goto out;
        } else {
            ba_rc = matmul_bf16_f32(input, (const uint16_t *) ctx->beta_alpha_weight, ba,
                                    (size_t) seq_len, 64, 2048);
            if ((size_t) seq_len > npu_rows) {
                size_t tail_m = (size_t) seq_len - npu_rows;
                const float *x = input + npu_rows * 2048u;
                float *y = qkvz + npu_rows * 12288u;
                if (!npu_qkv_pending || gpu_try_input_tail(&ctx->gpu_input, x, NULL,
                        ctx->qkv_gate_weight, y, tail_m, 12288u, prefill) != 0) {
                    cpu_tail_rc = matmul_any_f32(x, ctx->qkv_gate_weight, ctx->qkv_gate_type,
                                                  y, tail_m, 12288u, 2048u);
                }
            }
            if (npu_qkv_pending) {
                if (npu_wait_async(ctx->npu) != 0) {
                    if (matmul_any_f32(input, ctx->qkv_gate_weight, ctx->qkv_gate_type,
                                       qkvz, npu_rows, 12288u, 2048u) != 0) goto out;
                }
            }
            if (ba_rc != 0 || cpu_tail_rc != 0) goto out;
        }
    }

    if (prof) {
        double t = ssm_prof_now_ms();
        prof_state->proj_ms += t - t_prof;
        prof_state->calls++;
        prof_state->rows += (size_t) seq_len;
        t_prof = t;
    }
    float prev_hist[QWEN4_SSM_CONV_HISTORY * QWEN4_SSM_CONV_CHANNELS];
    memcpy(prev_hist, state->conv_history, sizeof(prev_hist));

    const int fast_recurrence = qwen4_compact_hc_enabled();
    const int use_wy_gdn = (!stable && seq_len >= 32 && !getenv("QWEN4_DISABLE_WY_GDN"));
    const int need_verify_conv = (n_snaps > 0 && out_snaps[0] && snap_indices[0] == 0 &&
                                  seq_len > 2 && seq_len <= 128);
    const int try_gpu_gdn = use_wy_gdn && !tree_fork && !need_verify_conv &&
                            gpu_wants_gdn(seq_len, prefill);
    const int fuse_conv_wy = (use_wy_gdn && !need_verify_conv && !try_gpu_gdn);

    if (!fuse_conv_wy && use_wy_gdn) {
        double t_conv = prof ? ssm_prof_now_ms() : 0.0;
        const size_t n_groups = (size_t) seq_len * 64u; /* 64 * 128 = 8192 */
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && seq_len >= 1)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            for (int t = tid; t < seq_len; t += nth) {
                const float *ba_t = ba + (size_t) t * 64u;
                float *gates_t = gates + (size_t) t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + (size_t) t * QWEN4_SSM_V_HEADS;
                for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
                    betas_t[h] = sigmoid_f32(ba_t[h]);
                    float x = ba_t[QWEN4_SSM_V_HEADS + h] + ctx->dt_bias[h];
                    float softplus = x > 20.0f ? x : log1pf(expf(x));
                    gates_t[h] = expf(ctx->ssm_a[h] * softplus);
                }
            }
            size_t g_beg = 0, g_end = n_groups;
            qwen4_omp_range(n_groups, tid, nth, &g_beg, &g_end);
            for (size_t tg = g_beg; tg < g_end; tg++) {
                int t = (int)(tg / 64u);
                int g = (int)(tg % 64u);
                int c0 = g * QWEN4_SSM_STATE_DIM;
                int hist_t = (tree_fork && t == 2) ? 1 : t;
                const float *s0 = (hist_t - 3 < 0) ? (prev_hist + (size_t)(hist_t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 3) * 12288u);
                const float *s1 = (hist_t - 2 < 0) ? (prev_hist + (size_t)(hist_t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 2) * 12288u);
                const float *s2 = (hist_t - 1 < 0) ? (prev_hist + (size_t)(hist_t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 1) * 12288u);
                const float *s3 = qkvz + (size_t) t * 12288u;
                float *dst = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS + c0;
                cpu_ssm_conv1d_128(dst, s0, s1, s2, s3, ctx->owned_conv_t, ctx->conv1d_weight, c0, fast_recurrence);
                cpu_silu_vec(dst, dst, 128, fast_recurrence);
                if (g < 2 * QWEN4_SSM_K_HEADS) cpu_ssm_l2norm_128(dst, ctx->rms_eps, fast_recurrence);
            }
        }
        if (prof) {
            double t = ssm_prof_now_ms();
            prof_state->conv_ms += t - t_conv;
            t_prof = t;
        }
    }

    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (out_snaps[s] && sidx >= 0 && sidx < seq_len) {
            for (int k = 0; k < 3; k++) {
                int src_t = sidx - 2 + k;
                const float *row = (src_t < 0)
                    ? (prev_hist + (size_t)(src_t + 3) * QWEN4_SSM_CONV_CHANNELS)
                    : (qkvz + (size_t) src_t * 12288u);
                memcpy(out_snaps[s]->conv_history + (size_t) k * QWEN4_SSM_CONV_CHANNELS,
                       row, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            }
        }
    }
    {
        const int end_t = tree_fork ? 1 : (seq_len - 1);
        for (int k = 0; k < 3; k++) {
            int src_t = end_t - 2 + k;
            const float *row = (src_t < 0)
                ? (prev_hist + (size_t)(src_t + 3) * QWEN4_SSM_CONV_CHANNELS)
                : (qkvz + (size_t) src_t * 12288u);
            memcpy(state->conv_history + (size_t) k * QWEN4_SSM_CONV_CHANNELS,
                   row, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        }
    }

    /* Phase 2: CoW-slab + L1-row-pinned recurrent update with multi-offset in-pass export
     * (`vllm#75424` dual/multi-checkpoint export directly from the live FP32 accumulator):
     *   - Updates `work_slab` (reused in-place when `refcnt == 1`!) across `0 .. seq_len - 1`.
     *   - Exports any intra-chunk snapshot `snap_indices[s] < seq_len - 1` straight from L1
     *     `work_row` (`512 B`) into its own CoW slab, and retains `work_slab` by O(1) refcount
     *     when `snap_indices[s] == seq_len - 1`! */
    const int old_slab = state->active_slab;
    int work_slab = old_slab;
    int snap_slabs[QWEN4_MAX_INLINE_SNAPS];
    float *snap_bases[QWEN4_MAX_INLINE_SNAPS];
    for (int s = 0; s < QWEN4_MAX_INLINE_SNAPS; s++) {
        snap_slabs[s] = -1;
        snap_bases[s] = NULL;
    }

    if (state->refcnt[old_slab] > 1) {
        work_slab = ssm_cow_claim_slab(state);
        if (work_slab < 0) goto out;
    }
    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (out_snaps[s] && sidx >= 0 && sidx < seq_len - 1) {
            int sl = ssm_cow_claim_slab(state);
            if (sl < 0) {
                for (int prev = 0; prev < s; prev++) {
                    if (snap_slabs[prev] >= 0) ssm_cow_release_slab(state, snap_slabs[prev]);
                }
                if (work_slab != old_slab) ssm_cow_release_slab(state, work_slab);
                goto out;
            }
            snap_slabs[s] = sl;
            snap_bases[s] = state->slabs[sl];
        }
    }

    const float *init_base = state->slabs[old_slab];
    float *work_base       = state->slabs[work_slab];

    const size_t head_elems = (size_t) QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM;
    if (prof) {
        for (int s = 0; s < n_snaps; s++) {
            if (snap_bases[s]) {
                prof_state->snap_slabs++;
                prof_state->snap_bytes += (size_t) QWEN4_SSM_V_HEADS * head_elems * sizeof(float);
            }
        }
        prof_state->active_bytes += (size_t) QWEN4_SSM_V_HEADS * head_elems * sizeof(float);
    }
    const float inv_sqrt_dim = 1.0f / sqrtf((float) QWEN4_SSM_STATE_DIM);
    double t_rec = prof ? ssm_prof_now_ms() : 0.0;
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
    wy_head_sample wy_heads[QWEN4_SSM_K_HEADS];
    wy_v_sample wy_detail[2][2];
    int trace_wy = 0, detail_mode = 0, hot_kh = 0;
    double wy_begin = 0.0, wy_end = 0.0;
#endif
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
    wy_xover xover;
    xover.mode = 0;
#endif
#if WY_GATE_RISK
    wy_risk_trace risk;
    risk.mode = 0;
#endif
    int fuse_core_q8 = (!use_wy_gdn && seq_len <= 16 && ctx->out_type == GGML_T_Q8_0 && !use_npu_ssm);
    if (!stable && gpu_wants_dense(seq_len)) fuse_core_q8 = 0;
    uint8_t core_q8[16u * (4096u / 32u) * 34u];

    if (try_gpu_gdn && !gpu_gdn(conv, gates, betas, init_base, work_base, core, seq_len,
                                n_snaps, snap_indices, snap_bases)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
        for (int th = 0; th < seq_len * QWEN4_SSM_V_HEADS; ++th) {
            const float *z = qkvz + (size_t)(th / 32) * 12288u + 8192u + (size_t)(th % 32) * 128u;
            cpu_gdn_rmsnorm128_sigmoid(core + (size_t)th * 128u, ctx->norm_weight, z, ctx->rms_eps, fast_recurrence);
        }
    } else if (fuse_conv_wy) {
        /* Fused `(kh, kh + 16)` K-head-paired causal conv1d + WY Chunked GDN:
         *   - Zero `32 MiB` `conv` DRAM writes/reads (conv1d runs directly into L1/L2 `Q_blk/K_blk/V_blk`).
         *   - Computes `Q_blk`, `K_blk`, `KK_mat`, and `KQ_mat` ONCE per `kh` and shares them across
         *     both V-heads `h = kh` and `h = kh + 16` (-50% Q/K conv1d & dot products!). */
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
        const char *wy_env = prefill ? getenv("QWEN4_TRACE_WY_WORKERS") : NULL;
        trace_wy = wy_env && !strcmp(wy_env, "1") && qwen4_trace_enabled();
        hot_kh = ctx->block_idx == 4 ? 9 : ctx->block_idx == 34 ? 4 : 0;
        const char *detail_env = prefill && hot_kh ? getenv("QWEN4_TRACE_WY_DETAIL") : NULL;
        if (detail_env && qwen4_trace_enabled()) {
            if (!strcmp(detail_env, "timing")) detail_mode = WY_DETAIL_TIMING;
            if (!strcmp(detail_env, "counts")) detail_mode = WY_DETAIL_COUNTS;
            if (detail_mode) memset(wy_detail, 0, sizeof(wy_detail));
        }
#if WY_GATE_RISK
        const char *risk_env = prefill && (seq_len == 512 || seq_len == 1024) ? getenv("QWEN4_WY_RISK") : NULL;
        if (risk_env && qwen4_trace_enabled()) {
            if (!strcmp(risk_env, "timing")) risk.mode = WY_RISK_TIMING;
            if (!strcmp(risk_env, "features")) risk.mode = WY_RISK_FEATURES;
            if (risk.mode) {
                trace_wy = 1;
                detail_mode = 0;
            }
        }
#endif
        if (trace_wy || detail_mode) wy_begin = qwen4_trace_now_ms();
#endif
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
        const int xover_kh = ctx->block_idx == 4 ? 9 : ctx->block_idx == 34 ? 4 : 0;
        const char *xover_env = prefill && seq_len == 512 && xover_kh ? getenv("QWEN4_WY_CROSSOVER") : NULL;
        if (xover_env && qwen4_trace_enabled()) {
            if (!strcmp(xover_env, "hot-p")) xover.mode = WY_HOT_P;
            if (!strcmp(xover_env, "hot-e")) xover.mode = WY_HOT_E;
            if (xover.mode) {
                xover.hot_kh = xover_kh;
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
                xover.start = (trace_wy || detail_mode) ? wy_begin : qwen4_trace_now_ms();
#else
                xover.start = qwen4_trace_now_ms();
#endif
            }
        }
#endif
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t t_beg = 0, t_end = (size_t) seq_len;
            qwen4_omp_range((size_t) seq_len, tid, nth, &t_beg, &t_end);
            for (size_t t = t_beg; t < t_end; t++) {
                const float *ba_t = ba + t * 64u;
                float *gates_t = gates + t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + t * QWEN4_SSM_V_HEADS;
                cpu_ssm_gates_betas_32(ba_t, ctx->dt_bias, ctx->ssm_a, betas_t, gates_t, fast_recurrence);
            }
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
            if (xover.mode && nth == WY_XOVER_TEAM) xover.pre[tid] = cpu_wy_xover_probe(tid, 0);
#endif
#if WY_GATE_RISK
            if (risk.mode) {
                if (tid == 0) risk.nth = nth;
                if (nth == WY_XOVER_TEAM) risk.pre[tid] = cpu_wy_xover_probe(tid, 0);
            }
#endif
#ifdef _OPENMP
#pragma omp barrier
#endif
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
            const double wy_ready = trace_wy ? qwen4_trace_now_ms() : 0.0;
#endif
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
            int p_tid = -1, e_tid = -1;
            const int reserved = xover.mode && wy_xover_owners(xover.pre, nth, &p_tid, &e_tid);
            if (xover.mode && tid == 0) {
                xover.nth = nth;
                xover.p_tid = p_tid;
                xover.e_tid = e_tid;
            }
            if (reserved && (tid == p_tid || tid == e_tid)) {
                const int kh = ((tid == p_tid) == (xover.mode == WY_HOT_P)) ? xover_kh : 0;
                {
#include "wy_head_pair.inc"
                }
                /* Loss of placement invalidates the sample only. The pair already wrote state. */
                xover.post[tid] = cpu_wy_xover_probe(tid, 1);
            }
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
            for (int kh = 0; kh < QWEN4_SSM_K_HEADS; kh++) {
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
                if (reserved && (kh == 0 || kh == xover_kh)) continue;
#endif
#if WY_GATE_RISK
                if (risk.mode == WY_RISK_FEATURES) {
                    const uint64_t scan = wy_risk_now_ns();
                    wy_gate_pair_risk *p = &risk.pair[kh];
                    *p = (wy_gate_pair_risk){0};
                    wy_gate_risk_scan(p, gates, seq_len, kh, n_snaps, snap_indices, snap_bases);
                    const uint64_t end = wy_risk_now_ns();
                    p->scan_ns = scan && end >= scan ? end - scan : 0;
                }
#endif
#include "wy_head_pair.inc"
            }
#if WY_GATE_RISK
            if (risk.mode && nth == WY_XOVER_TEAM) risk.post[tid] = cpu_wy_xover_probe(tid, 1);
#endif
        }
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
        if (trace_wy) wy_end = qwen4_trace_now_ms();
#endif
    } else if (use_wy_gdn) {
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t h_beg = 0, h_end = (size_t) QWEN4_SSM_V_HEADS;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS, tid, nth, &h_beg, &h_end);
            for (size_t h_u = h_beg; h_u < h_end; h_u++) {
                int h = (int) h_u;
                int kh = h % QWEN4_SSM_K_HEADS;
                const float *h_init = init_base + (size_t) h * head_elems;
                float *h_work       = work_base + (size_t) h * head_elems;

                /* [G5] WY Chunked Gated Delta-Net (`BT = 64`) */
                float Q_blk[64][128], K_blk[64][128], V_blk[64][128];
                float Delta[64][128], P_mat[64][128], L_mat[64][64], D_mat[64][64];
                double gamma[64];
                float egamma[64], inv_egamma[64], beta_c[64];

            for (int c0 = 0; c0 < seq_len; c0 += 64) {
                const int B = (c0 + 64 <= seq_len) ? 64 : (seq_len - c0);
                const int c_end = c0 + B;
                const float *s_prev = (c0 == 0) ? h_init : h_work;

                int has_interior_snap = 0;
                for (int s = 0; s < n_snaps; s++) {
                    int sidx = snap_indices[s];
                    if (snap_bases[s] && sidx >= c0 && sidx < c_end - 1) {
                        has_interior_snap = 1;
                        break;
                    }
                }

                if (B < 16 || has_interior_snap) {
                    /* Short tail or single chunk containing a non-64-aligned fine snapshot */
                    for (int j = 0; j < QWEN4_SSM_STATE_DIM; j++) {
                        const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                        float *dst_row = h_work + r_off;
                        for (int t = c0; t < c_end; t++) {
                            const float *src_row = (t == 0) ? (h_init + r_off) : dst_row;
                            const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                            const float gate_ht = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            const float beta_ht = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                            const float *q = conv_t + kh * QWEN4_SSM_STATE_DIM;
                            const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                            const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
                            float dot = cpu_gdn_scale_dot_cow_128(dst_row, src_row, k, gate_ht, fast_recurrence);
                            float delta = (vj - dot) * beta_ht;
                            float attn = cpu_gdn_mad_dot_128(dst_row, k, delta, q, fast_recurrence);
                            core[(size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM + j] = attn * inv_sqrt_dim;
                            for (int s = 0; s < n_snaps; s++) {
                                if (snap_bases[s] && snap_indices[s] == t) {
                                    double ts = prof ? ssm_prof_now_ms() : 0.0;
                                    memcpy(snap_bases[s] + (size_t) h * head_elems + r_off,
                                           dst_row, QWEN4_SSM_STATE_DIM * sizeof(float));
                                    if (prof) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                                        prof_state->snap_ms += ssm_prof_now_ms() - ts;
                                    }
                                }
                            }
                        }
                    }
                    for (int t = c0; t < c_end; t++) {
                        const float *z = qkvz + (size_t) t * 12288u + 8192u;
                        float *core_ht = core + (size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM;
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
                        cpu_gate128(core_ht, z + h * 128);
                    }
                    continue;
                }

                /* 1. Gather contiguous [B x 128] Q, K, V tiles & cumulative log-decay ONCE into L1 */
                double g_acc = 0.0;
                for (int b = 0; b < B; b++) {
                    const int t = c0 + b;
                    const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                    memcpy(Q_blk[b], conv_t + kh * 128, 128u * sizeof(float));
                    memcpy(K_blk[b], conv_t + (QWEN4_SSM_K_HEADS + kh) * 128, 128u * sizeof(float));
                    memcpy(V_blk[b], conv_t + (2 * QWEN4_SSM_K_HEADS + h) * 128, 128u * sizeof(float));
                    float g_t = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                    beta_c[b] = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                    g_acc += (g_t > 0.0f) ? (double) logf(g_t) : -1000.0;
                    gamma[b]  = g_acc;
                    egamma[b] = (g_acc < -88.0) ? 0.0f : expf((float) g_acc);
                    inv_egamma[b] = (g_acc > -80.0) ? (1.0f / egamma[b]) : 0.0f;
                }

                /* 2. Compute P_mat[b][j] = (S_prev * K_blk[b]^T)_j via 4x4 NEON dot-GEMM */
                for (int j = 0; j < 128; j += 4) {
                    const float *s0 = s_prev + (size_t)(j + 0) * 128u;
                    const float *s1 = s_prev + (size_t)(j + 1) * 128u;
                    const float *s2 = s_prev + (size_t)(j + 2) * 128u;
                    const float *s3 = s_prev + (size_t)(j + 3) * 128u;
                    int b = 0;
                    for (; b + 3 < B; b += 4) {
                        cpu_wy_gemm_4x4(s0, s1, s2, s3, K_blk[b], K_blk[b+1], K_blk[b+2], K_blk[b+3],
                                        &P_mat[b][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j], fast_recurrence);
                    }
                    for (; b < B; b++) {
                        for (int dj = 0; dj < 4; dj++) {
                            const float *sr = s_prev + (size_t)(j + dj) * 128u;
                            float sum = 0.0f;
                            for (int i = 0; i < 128; i++) sum += sr[i] * K_blk[b][i];
                            P_mat[b][j + dj] = sum;
                        }
                    }
                }

                /* 3. Strictly lower-triangular L_mat[b][r] = beta_b * exp(gamma_b - gamma_r) * (K_r . K_b)
                 *    and forward substitution for Delta[b][0..127] */
                for (int b = 0; b < B; b++) {
                    const float bt = beta_c[b];
                    const float eg = egamma[b];
                    D_mat[b][b] = 1.0f;
                    for (int r = 0; r < b; r++) {
                        float decay;
                        if (inv_egamma[r] != 0.0f && gamma[b] > -80.0) {
                            decay = eg * inv_egamma[r];
                        } else {
                            double dg = gamma[b] - gamma[r];
                            decay = (dg < -88.0) ? 0.0f : expf((float) dg);
                        }
                        D_mat[b][r] = decay;
                        float kk = cpu_dot128_f32(K_blk[r], K_blk[b]);
                        L_mat[b][r] = bt * decay * kk;
                    }
                    cpu_wy_delta_row(Delta, V_blk[b], P_mat[b], L_mat[b], b, bt, eg, fast_recurrence);
                }

                /* 4. Compute U_mat[b][j] = (S_prev * Q_blk[b]^T)_j into P_mat & causal M_mat into L_mat */
                for (int j = 0; j < 128; j += 4) {
                    const float *s0 = s_prev + (size_t)(j + 0) * 128u;
                    const float *s1 = s_prev + (size_t)(j + 1) * 128u;
                    const float *s2 = s_prev + (size_t)(j + 2) * 128u;
                    const float *s3 = s_prev + (size_t)(j + 3) * 128u;
                    int b = 0;
                    for (; b + 3 < B; b += 4) {
                        cpu_wy_gemm_4x4(s0, s1, s2, s3, Q_blk[b], Q_blk[b+1], Q_blk[b+2], Q_blk[b+3],
                                        &P_mat[b][j], &P_mat[b+1][j], &P_mat[b+2][j], &P_mat[b+3][j], fast_recurrence);
                    }
                    for (; b < B; b++) {
                        for (int dj = 0; dj < 4; dj++) {
                            const float *sr = s_prev + (size_t)(j + dj) * 128u;
                            float sum = 0.0f;
                            for (int i = 0; i < 128; i++) sum += sr[i] * Q_blk[b][i];
                            P_mat[b][j + dj] = sum;
                        }
                    }
                }

                for (int b = 0; b < B; b++) {
                    float *core_ht = core + (size_t)(c0 + b) * 4096u + h * 128;
                    const float eg = egamma[b];
                    for (int r = 0; r <= b; r++) {
                        float decay = D_mat[b][r];
                        float kq = cpu_dot128_f32(K_blk[r], Q_blk[b]);
                        L_mat[b][r] = decay * kq;
                    }
                    cpu_wy_core_row(core_ht, P_mat[b], Delta, L_mat[b], b, eg, inv_sqrt_dim, fast_recurrence);
                    /* Fuse RMSNorm + sigmoid(z) while `core_ht` [128] is hot in L1d cache! */
                    {
                        const float *z = qkvz + (size_t)(c0 + b) * 12288u + 8192u;
                        rms_norm_inplace(core_ht, ctx->norm_weight, QWEN4_SSM_STATE_DIM, ctx->rms_eps);
                        cpu_gate128(core_ht, z + h * 128);
                    }
                }

                /* 5. Rank-B end-of-chunk state update: h_work = exp(gamma_{B-1}) * s_prev + Delta_scaled^T * K_blk */
                for (int r = 0; r < B - 1; r++) {
                    double dg = gamma[B - 1] - gamma[r];
                    float ds = (dg < -88.0) ? 0.0f : expf((float) dg);
                    for (int j = 0; j < 128; j++) Delta[r][j] *= ds;
                }
                const float eg_end = egamma[B - 1];
                for (int j = 0; j < 128; j += 4) {
                    cpu_wy_rank_b_update(h_work, s_prev, K_blk, Delta, B, j, eg_end, fast_recurrence);
                }

                /* Export any chunk-boundary `vllm#75424` snapshots (`63, 127, 191, 255, ...`) */
                for (int s = 0; s < n_snaps; s++) {
                    if (snap_bases[s] && snap_indices[s] == c_end - 1) {
                        double ts = prof ? ssm_prof_now_ms() : 0.0;
                        memcpy(snap_bases[s] + (size_t) h * head_elems,
                               h_work, head_elems * sizeof(float));
                        if (prof) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                            prof_state->snap_ms += ssm_prof_now_ms() - ts;
                        }
                    }
                }
            }
            }
        }
    } else {
        /* Short-batch decode & speculative verify (`T = 1..31`):
         * Single OpenMP team fuses Phase 1 (`ba -> gates/betas + conv1d + L2norm`),
         * Phase 2 (`128` 32-row L1d-pinned recurrence tiles + non-temporal CoW slab stores),
         * and Phase 3 (`RMSNorm * sigmoid(z) + core_q8`), eliminating 30 fork-joins/pass
         * and 60 MiB of cold CoW-slab RFO DRAM reads! */
        const size_t n_groups = (size_t) seq_len * 64u;
        const int stream_work = (work_base != init_base);
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            double th_snap_ms = 0.0, th_active_ms = 0.0;
            for (int t = tid; t < seq_len; t += nth) {
                const float *ba_t = ba + (size_t) t * 64u;
                float *gates_t = gates + (size_t) t * QWEN4_SSM_V_HEADS;
                float *betas_t = betas + (size_t) t * QWEN4_SSM_V_HEADS;
                for (int h = 0; h < QWEN4_SSM_V_HEADS; h++) {
                    betas_t[h] = sigmoid_f32(ba_t[h]);
                    float x = ba_t[QWEN4_SSM_V_HEADS + h] + ctx->dt_bias[h];
                    float softplus = x > 20.0f ? x : log1pf(expf(x));
                    gates_t[h] = expf(ctx->ssm_a[h] * softplus);
                }
            }
            size_t g_beg = 0, g_end = n_groups;
            qwen4_omp_range(n_groups, tid, nth, &g_beg, &g_end);
            for (size_t tg = g_beg; tg < g_end; tg++) {
                int t = (int)(tg / 64u);
                int g = (int)(tg % 64u);
                int c0 = g * QWEN4_SSM_STATE_DIM;
                int hist_t = (tree_fork && t == 2) ? 1 : t;
                const float *s0 = (hist_t - 3 < 0) ? (prev_hist + (size_t)(hist_t + 0) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 3) * 12288u);
                const float *s1 = (hist_t - 2 < 0) ? (prev_hist + (size_t)(hist_t + 1) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 2) * 12288u);
                const float *s2 = (hist_t - 1 < 0) ? (prev_hist + (size_t)(hist_t + 2) * QWEN4_SSM_CONV_CHANNELS)
                                                   : (qkvz + (size_t)(hist_t - 1) * 12288u);
                const float *s3 = qkvz + (size_t) t * 12288u;
                float *dst = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS + c0;
                cpu_ssm_conv1d_128(dst, s0, s1, s2, s3, ctx->owned_conv_t, ctx->conv1d_weight, c0, fast_recurrence);
                cpu_silu_vec(dst, dst, 128, fast_recurrence);
                if (g < 2 * QWEN4_SSM_K_HEADS) cpu_ssm_l2norm_128(dst, ctx->rms_eps, fast_recurrence);
            }
#ifdef _OPENMP
#pragma omp barrier
#endif
            size_t tile_beg = 0, tile_end = (size_t) QWEN4_SSM_V_HEADS * 4u;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS * 4u, tid, nth, &tile_beg, &tile_end);
            for (size_t tile = tile_beg; tile < tile_end; tile++) {
                const int h  = (int)(tile / 4u);
                const int kh = h % QWEN4_SSM_K_HEADS;
                const int j0 = (int)(tile % 4u) * 32;
                const int j1 = j0 + 32;
                const float *h_init = init_base + (size_t) h * head_elems;
                float *h_work       = work_base + (size_t) h * head_elems;

                for (int j = j0; j < j1; j++) {
                    const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                    float *dst_row = h_work + r_off;
                    float row_l1[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                    float branch2_row[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                    int next_s = 0;
                    while (next_s < n_snaps && snap_indices[next_s] < 0) next_s++;

                    for (int t = 0; t < seq_len; t++) {
                        const float *src_row = (t == 0) ? (h_init + r_off)
                                             : ((tree_fork && t == 2) ? branch2_row : row_l1);
                        float *cur_dst = (tree_fork && t == 2) ? branch2_row : row_l1;
                        const float *conv_t = conv + (size_t) t * QWEN4_SSM_CONV_CHANNELS;
                        const float gate_ht = gates[(size_t) t * QWEN4_SSM_V_HEADS + h];
                        const float beta_ht = betas[(size_t) t * QWEN4_SSM_V_HEADS + h];
                        const float *q = conv_t + kh * QWEN4_SSM_STATE_DIM;
                        const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                        const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
                        float dot = cpu_gdn_scale_dot_cow_128(cur_dst, src_row, k, gate_ht, fast_recurrence);
                        float delta = (vj - dot) * beta_ht;
                        float attn = cpu_gdn_mad_dot_128(cur_dst, k, delta, q, fast_recurrence);
                        core[(size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM + j] = attn * inv_sqrt_dim;

                        while (next_s < n_snaps && snap_indices[next_s] == t) {
                            if (snap_bases[next_s]) {
                                float *s_dst = snap_bases[next_s] + (size_t) h * head_elems + r_off;
                                if (prof) {
                                    double ts = ssm_prof_now_ms();
                                    cpu_gdn_stream128(s_dst, cur_dst, 1);
                                    th_snap_ms += ssm_prof_now_ms() - ts;
                                } else {
                                    cpu_gdn_stream128(s_dst, cur_dst, 1);
                                }
                            }
                            next_s++;
                        }
                        if (tree_fork && t == 0) {
                            memcpy(branch2_row, row_l1, sizeof(branch2_row));
                        }
                    }
                    if (prof) {
                        double ts = ssm_prof_now_ms();
                        cpu_gdn_stream128(dst_row, row_l1, stream_work);
                        th_active_ms += ssm_prof_now_ms() - ts;
                    } else {
                        cpu_gdn_stream128(dst_row, row_l1, stream_work);
                    }
                }
            }
            cpu_gdn_sfence(n_snaps > 0 || stream_work);
#ifdef _OPENMP
#pragma omp barrier
#endif
            size_t h_beg = 0, h_end = (size_t) QWEN4_SSM_V_HEADS;
            qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS, tid, nth, &h_beg, &h_end);
            for (size_t h_u = h_beg; h_u < h_end; h_u++) {
                int h = (int) h_u;
                for (int t = 0; t < seq_len; t++) {
                    const float *z = qkvz + (size_t) t * 12288u + 8192u;
                    float *core_ht = core + (size_t) t * 4096u + h * QWEN4_SSM_STATE_DIM;
                    cpu_gdn_rmsnorm128_sigmoid(core_ht, ctx->norm_weight, z + h * 128, ctx->rms_eps, fast_recurrence);
                    if (fuse_core_q8) {
                        q8_0_quant_row(core_ht,
                                       core_q8 + (size_t) t * (128u * 34u) + (size_t) h * (4u * 34u),
                                       128u);
                    }
                }
            }
            if (prof) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                prof_state->snap_ms += th_snap_ms;
#ifdef _OPENMP
#pragma omp atomic
#endif
                prof_state->stream_ms += th_active_ms;
            }
        }
    }

    if (prof) {
        double t = ssm_prof_now_ms();
        prof_state->rec_ms += t - t_rec;
        t_prof = t;
    }
    if (work_slab != old_slab) {
        ssm_cow_release_slab(state, old_slab);
    }
    state->active_slab = work_slab;
    for (int s = 0; s < n_snaps; s++) {
        int sidx = snap_indices[s];
        if (!out_snaps[s] || sidx < 0 || sidx >= seq_len) continue;
        ssm_cow_snap_release(out_snaps[s]);
        if (snap_slabs[s] >= 0) {
            out_snaps[s]->owner    = state;
            out_snaps[s]->slab_idx = snap_slabs[s];
        } else {
            ssm_cow_snap_retain(state, out_snaps[s]);
        }
    }

    if (need_verify_conv) {
        size_t need = (size_t) seq_len;
        if (need > ctx->verify_cap) {
            float *vq = realloc(ctx->verify_qkv,   need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            float *vc = realloc(ctx->verify_conv,  need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
            float *vg = realloc(ctx->verify_gates, need * QWEN4_SSM_V_HEADS * sizeof(float));
            float *vb = realloc(ctx->verify_betas, need * QWEN4_SSM_V_HEADS * sizeof(float));
            if (vq) ctx->verify_qkv   = vq;
            if (vc) ctx->verify_conv  = vc;
            if (vg) ctx->verify_gates = vg;
            if (vb) ctx->verify_betas = vb;
            if (!vq || !vc || !vg || !vb) goto out;
            ctx->verify_cap = need;
        }
        for (int t = 0; t < seq_len; t++) {
            memcpy(ctx->verify_qkv + (size_t) t * QWEN4_SSM_CONV_CHANNELS,
                   qkvz + (size_t) t * 12288u,
                   QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        }
        memcpy(ctx->verify_conv,  conv,  need * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(ctx->verify_gates, gates, need * QWEN4_SSM_V_HEADS * sizeof(float));
        memcpy(ctx->verify_betas, betas, need * QWEN4_SSM_V_HEADS * sizeof(float));
        ctx->verify_len = need;
    }

    double t_out = prof ? ssm_prof_now_ms() : 0.0;
    if (ctx->out_type == GGML_T_Q8_0) {
        if (fuse_core_q8) {
            if (matmul_q8_0_prequant_cpu(core_q8, (const uint8_t *) ctx->out_weight,
                                         output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
        } else if (stable) {
            if (matmul_q8_0_f32(core, ctx->out_weight, output, (size_t)seq_len,
                                QWEN4_N_EMBD, 4096u)) goto out;
        } else {
            if (run_coop_out_q8_0(ctx->npu, use_npu_ssm, ctx->block_idx * 2 + 1,
                                  core, (const uint8_t *) ctx->out_weight,
                                  output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
        }
    } else if (matmul_any_f32(core, ctx->out_weight, ctx->out_type, output,
                              (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    if (prof) prof_state->out_ms += ssm_prof_now_ms() - t_out;
#if defined(QWEN4_TRACE_WY_WORKERS) && QWEN4_TRACE_WY_WORKERS
    /* Emit only after workers join and output projection succeeds; keep I/O
     * out of the measured WY window and outside the Xe provider lock. */
    if (trace_wy) wy_trace_emit(wy_heads, wy_begin, wy_end);
    if (detail_mode) wy_detail_emit(wy_detail, hot_kh, detail_mode, wy_begin);
#if WY_GATE_RISK
    if (risk.mode) wy_risk_emit(&risk, wy_begin);
#endif
#endif
#if defined(QWEN4_WY_CROSSOVER) && QWEN4_WY_CROSSOVER
    if (xover.mode) wy_xover_emit(&xover);
#endif
    rc = 0;
out:
    if (claimed_ws) __atomic_store_n(&g_ssm_ws_busy, 0, __ATOMIC_RELEASE);
    free(heap_ws);
    return rc;
}

/* Keep recurrence and the saved fast-forward inputs in the same order
 * as width-one decode, even for a long n-gram verification. */
int ssm_run_verify(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                   int seq_len, int tree_fork, qwen4_ssm_snapshot *snap) {
    const int first = 0;
    if (tree_fork && seq_len != 3) return -1;
    return ssm_run_impl(ctx, input, output, state_cache, seq_len, tree_fork, 0, 1, 1, &first, &snap);
}

int ssm_run_multi_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                     int seq_len, int n_snaps, const int *snap_indices,
                     qwen4_ssm_snapshot *const *out_snaps) {
    return ssm_run_impl(ctx, input, output, state_cache, seq_len, 0, 0, 0,
                        n_snaps, snap_indices, out_snaps);
}

int ssm_run_prefill_multi_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                             int seq_len, int n_snaps, const int *snap_indices,
                             qwen4_ssm_snapshot *const *out_snaps) {
    return ssm_run_impl(ctx, input, output, state_cache, seq_len, 0, 1, 0,
                        n_snaps, snap_indices, out_snaps);
}

int ssm_run_tree2_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
                     qwen4_ssm_snapshot *out_snap0) {
    const int s0 = 0;
    return ssm_run_impl(ctx, input, output, state_cache, 3, 1, 0, 0, 1, &s0, &out_snap0);
}

static int ssm_fast_forward_from(const ssm_ctx *ctx, void *state_cache, int start_step, int count) {
    if (!ctx || !state_cache || start_step < 0 || count < 0) return -1;
    if (count == 0) return 0;
    if (!ctx->verify_qkv || !ctx->verify_conv || !ctx->verify_gates || !ctx->verify_betas ||
        (size_t) (start_step + count) > ctx->verify_len) {
        return -1;
    }

    qwen4_recurrent_state *state = (qwen4_recurrent_state *) state_cache;
    for (int step = start_step; step < start_step + count; step++) {
        const float *qkv = ctx->verify_qkv + (size_t) step * QWEN4_SSM_CONV_CHANNELS;
        memmove(state->conv_history,
                state->conv_history + QWEN4_SSM_CONV_CHANNELS,
                2u * QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(state->conv_history + 2u * QWEN4_SSM_CONV_CHANNELS,
               qkv, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
    }

    const int old_slab = state->active_slab;
    int dst_slab = old_slab;
    if (state->refcnt[old_slab] > 1) {
        dst_slab = ssm_cow_claim_slab(state);
        if (dst_slab < 0) return -1;
    }
    const float *src_base = state->slabs[old_slab];
    float *dst_base       = state->slabs[dst_slab];
    const int fast_recurrence = qwen4_compact_hc_enabled();
    const int stream_ff       = (dst_base != src_base);

    const size_t head_elems = (size_t) QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t t_beg = 0, t_end = (size_t) QWEN4_SSM_V_HEADS * 4u;
        qwen4_omp_range((size_t) QWEN4_SSM_V_HEADS * 4u, tid, nth, &t_beg, &t_end);
        for (size_t tile = t_beg; tile < t_end; tile++) {
            int h  = (int)(tile / 4u);
            int kh = h % QWEN4_SSM_K_HEADS;
            int j0 = (int)(tile % 4u) * 32;
            const float *m_src = src_base + (size_t) h * head_elems;
            float *m_dst       = dst_base + (size_t) h * head_elems;
            for (int j = j0; j < j0 + 32; j++) {
                const size_t r_off = (size_t) j * QWEN4_SSM_STATE_DIM;
                float *dst_row = m_dst + r_off;
                float row_l1[QWEN4_SSM_STATE_DIM] __attribute__((aligned(32)));
                for (int step = start_step; step < start_step + count; step++) {
                    const float *src_row = (step == start_step) ? (m_src + r_off) : row_l1;
                    const float *conv_t = ctx->verify_conv + (size_t) step * QWEN4_SSM_CONV_CHANNELS;
                    const float gate_ht = ctx->verify_gates[(size_t) step * QWEN4_SSM_V_HEADS + h];
                    const float beta_ht = ctx->verify_betas[(size_t) step * QWEN4_SSM_V_HEADS + h];
                    const float *k = conv_t + (QWEN4_SSM_K_HEADS + kh) * QWEN4_SSM_STATE_DIM;
                    const float vj = conv_t[(2 * QWEN4_SSM_K_HEADS + h) * QWEN4_SSM_STATE_DIM + j];
                    float dot = cpu_gdn_scale_dot_cow_128(row_l1, src_row, k, gate_ht, fast_recurrence);
                    float delta = (vj - dot) * beta_ht;
                    cpu_gdn_mad_only_128(row_l1, k, delta);
                }
                cpu_gdn_stream128(dst_row, row_l1, stream_ff);
            }
        }
        cpu_gdn_sfence(stream_ff);
    }
    if (dst_slab != old_slab) {
        ssm_cow_release_slab(state, old_slab);
        state->active_slab = dst_slab;
    }
    return 0;
}

int ssm_fast_forward(const ssm_ctx *ctx, void *state_cache, int count) {
    return ssm_fast_forward_from(ctx, state_cache, 1, count);
}

int ssm_run_ex(ssm_ctx *ctx, const float *input, float *output, void *state_cache,
               int seq_len, int snap_idx, qwen4_ssm_snapshot *out_snap) {
    if (out_snap && snap_idx >= 0) {
        return ssm_run_multi_ex(ctx, input, output, state_cache, seq_len, 1, &snap_idx, &out_snap);
    }
    return ssm_run_multi_ex(ctx, input, output, state_cache, seq_len, 0, NULL, NULL);
}

int ssm_run(ssm_ctx *ctx, const float *input, float *output, void *state_cache, int seq_len) {
    return ssm_run_ex(ctx, input, output, state_cache, seq_len, -1, NULL);
}

void ssm_cleanup(ssm_ctx *ctx) {
    if (!ctx) return;
    free(ctx->verify_qkv);
    free(ctx->verify_conv);
    free(ctx->verify_gates);
    free(ctx->verify_betas);
    free(ctx->owned_conv_t);
    free(ctx->owned_ba_q8);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 4. Causal Gated QSA + Indexer Mixer (10 blocks: 3, 7, ..., 39)
 * ============================================================================ */

int attention_init(attention_ctx *ctx, const gguf_model_set *set, int block_idx, float rms_eps) {
    if (!ctx || !set || (!qwen4_is_qsa_block(block_idx) && block_idx != QWEN4_N_BLOCKS)) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;
    ctx->rms_eps = rms_eps;

    const uint64_t q_dims[2]  = {2048, 8192};
    const uint64_t kv_dims[2] = {2048, 512};
    const uint64_t nm_dims[1] = {256};
    const uint64_t wo_dims[2] = {4096, 2048};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.attn_q.weight", block_idx);
    ctx->q_weight = require_linear_any(set, name, 2, q_dims, &ctx->q_type);
    snprintf(name, sizeof(name), "blk.%d.attn_k.weight", block_idx);
    ctx->k_weight = require_linear_any(set, name, 2, kv_dims, &ctx->k_type);
    snprintf(name, sizeof(name), "blk.%d.attn_v.weight", block_idx);
    ctx->v_weight = require_linear_any(set, name, 2, kv_dims, &ctx->v_type);
    snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", block_idx);
    ctx->q_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, nm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", block_idx);
    ctx->k_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, nm_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.attn_output.weight", block_idx);
    ctx->output_weight = require_linear_any(set, name, 2, wo_dims, &ctx->output_type);

    const uint64_t iq_dims[2] = {2048, 512};
    const uint64_t ik_dims[2] = {2048, 128};
    const uint64_t in_dims[1] = {128};
    snprintf(name, sizeof(name), "blk.%d.indexer.q_proj.weight", block_idx);
    ctx->idx_q_proj = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, iq_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.k_proj.weight", block_idx);
    ctx->idx_k_proj = gguf_set_require_tensor(set, name, GGML_T_BF16, 2, ik_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.q_norm.weight", block_idx);
    ctx->idx_q_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, in_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.indexer.k_norm.weight", block_idx);
    ctx->idx_k_norm = gguf_set_require_tensor(set, name, GGML_T_F32, 1, in_dims, NULL);

    uint32_t base_bits = 0, topk = 0, ratio = 0;
    float base = 0.0f;
    uint32_t sections[4] = {0};
    size_t nsections = 0;
    size_t nratios = 0;
    uint32_t ratios[QWEN4_N_BLOCKS + 8] = {0};
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_f32(f, "qwen4exp.rope.freq_base", &base) == 0) break;
    }
    (void) base_bits;
    ctx->rope_base = base > 0.0f ? base : 10000000.0f;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u32_arr(f, "qwen4exp.rope.dimension_sections", sections, 4, &nsections) == 0) break;
    }
    if (nsections < 4) return -1;
    memcpy(ctx->rope_sections, sections, sizeof(sections));
    if (gguf_set_get_u32(set, "qwen4exp.attention.indexer.top_k", &topk) != 0) return -1;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *f = &set->shards[s];
        if (gguf_get_u32_arr(f, "qwen4exp.attention.compress_ratios",
                             ratios, QWEN4_N_BLOCKS + 8, &nratios) == 0) break;
    }
    if (nratios < (size_t) (block_idx + 1) || ratios[block_idx] == 0) return -1;
    ratio = ratios[block_idx];
    /* KV checkpoint offsets and pooled state allocation assume four-token pools.
     * At most 2048 selected tokens plus three unpooled tail tokens fit. */
    if (ratio != 4u || topk < ratio || topk > 2048u) return -1;
    ctx->indexer_top_k = (int) topk;
    ctx->indexer_heads = QWEN4_INDEXER_HEADS;
    ctx->indexer_dim = QWEN4_INDEXER_DIM;
    ctx->indexer_kpool = (int) ratio;

    if (!ctx->q_weight || !ctx->k_weight || !ctx->v_weight ||
        !ctx->q_norm || !ctx->k_norm || !ctx->output_weight ||
        !ctx->idx_q_proj || !ctx->idx_k_proj || !ctx->idx_q_norm || !ctx->idx_k_norm ||
        ctx->indexer_top_k <= 0 || ctx->indexer_kpool <= 0) return -1;

    const double scale = pow((double) ctx->rope_base, -2.0 / (double) QWEN4_ROPE_DIM);
    for (int i = 0; i < QWEN4_ROPE_DIM / 2; i++) {
        ctx->rope_inv_freq[i] = pow(scale, i);
    }
    if (qwen4_compact_hc_enabled()) {
        ctx->owned_idx_q_q8 = compact_bf16_copy_q8((const uint16_t *) ctx->idx_q_proj, 512u, 2048u);
        ctx->owned_idx_k_q8 = compact_bf16_copy_q8((const uint16_t *) ctx->idx_k_proj, 128u, 2048u);
    }
    return 0;
}

void *qwen4_attention_state_create(size_t capacity) {
    if (capacity == 0) capacity = QWEN4_DEFAULT_CONTEXT;
    if (capacity > SIZE_MAX / (QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t))) return NULL;
    qwen4_attention_state *st = calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->capacity = capacity;
    size_t pool_capacity = (capacity + 3u) / 4u + 1u;
#if defined(__linux__)
    if (capacity >= 4096u) {
        size_t kb = capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t);
        size_t rb = capacity * QWEN4_INDEXER_DIM * sizeof(float);
        size_t pb = pool_capacity * QWEN4_INDEXER_DIM * sizeof(float);
        void *mk  = mmap(NULL, kb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mv  = mmap(NULL, kb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mir = mmap(NULL, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *mip = mmap(NULL, pb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mk != MAP_FAILED && mv != MAP_FAILED && mir != MAP_FAILED && mip != MAP_FAILED) {
            /* Demand-paged anonymous mappings (no MADV_HUGEPAGE): untouched context pages
             * consume 0 B of physical RAM instead of faulting 6.4 GiB upfront at 128K! */
            st->k = (uint16_t *) mk;
            st->v = (uint16_t *) mv;
            st->index_raw = (float *) mir;
            st->index_pooled = (float *) mip;
            st->used_mmap = 1;
            return st;
        }
        if (mk  != MAP_FAILED) munmap(mk,  kb);
        if (mv  != MAP_FAILED) munmap(mv,  kb);
        if (mir != MAP_FAILED) munmap(mir, rb);
        if (mip != MAP_FAILED) munmap(mip, pb);
    }
#endif
    st->k = calloc(capacity * QWEN4_ATTN_KV_WIDTH, sizeof(uint16_t));
    st->v = calloc(capacity * QWEN4_ATTN_KV_WIDTH, sizeof(uint16_t));
    st->index_raw = calloc(capacity * QWEN4_INDEXER_DIM, sizeof(float));
    st->index_pooled = calloc(pool_capacity * QWEN4_INDEXER_DIM, sizeof(float));
    if (!st->k || !st->v || !st->index_raw || !st->index_pooled) {
        qwen4_attention_state_free(st);
        return NULL;
    }
    return st;
}

void qwen4_attention_state_reset(void *cache) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st) return;
    size_t touched = st->max_touched > st->n_tokens ? st->max_touched : st->n_tokens;
    if (touched > st->capacity) touched = st->capacity;
    st->n_tokens = 0;
    st->max_touched = 0;
    st->mrope_end = 0;
    st->rope_delta = 0;
    if (touched > 0) {
        size_t p_cap = (st->capacity + 3u) / 4u + 1u;
        size_t p_touched = touched / 4u + 2u;
        if (p_touched > p_cap) p_touched = p_cap;
#if defined(__linux__)
        if (st->used_mmap && touched >= 2048u) {
            size_t kb = touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t);
            size_t rb = touched * QWEN4_INDEXER_DIM * sizeof(float);
            size_t pb = p_touched * QWEN4_INDEXER_DIM * sizeof(float);
            (void) madvise(st->k, kb, MADV_DONTNEED);
            (void) madvise(st->v, kb, MADV_DONTNEED);
            (void) madvise(st->index_raw, rb, MADV_DONTNEED);
            (void) madvise(st->index_pooled, pb, MADV_DONTNEED);
            return;
        }
#endif
        if (st->k) memset(st->k, 0, touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->v) memset(st->v, 0, touched * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->index_raw) memset(st->index_raw, 0, touched * QWEN4_INDEXER_DIM * sizeof(float));
        if (st->index_pooled) memset(st->index_pooled, 0, p_touched * QWEN4_INDEXER_DIM * sizeof(float));
    }
}

void qwen4_attention_clear_mrope_from(void *cache, size_t from_pos) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || !st->mrope_pos) return;
    if (from_pos == 0) {
        st->mrope_end = 0;
        st->rope_delta = 0;
        return;
    }
    if (from_pos < st->mrope_end) {
        st->mrope_end = from_pos;
    }
    if (from_pos <= st->capacity) {
        int32_t prev_t = st->mrope_pos[(from_pos - 1u) * 3u + 0u];
        int32_t prev_h = st->mrope_pos[(from_pos - 1u) * 3u + 1u];
        int32_t prev_w = st->mrope_pos[(from_pos - 1u) * 3u + 2u];
        int32_t pmax = prev_t;
        if (prev_h > pmax) pmax = prev_h;
        if (prev_w > pmax) pmax = prev_w;
        st->rope_delta = (pmax + 1) - (int32_t) from_pos;
    }
}

int qwen4_attention_state_truncate(void *cache, size_t new_n_tokens) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || new_n_tokens > st->n_tokens || new_n_tokens > st->capacity) return -1;
    st->n_tokens = new_n_tokens;
    if (st->mrope_pos && new_n_tokens < st->mrope_end) {
        qwen4_attention_clear_mrope_from(st, new_n_tokens);
    }
    return 0;
}

int qwen4_attention_set_mrope_span(void *cache, int kv_start, int nx, int ny) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st || kv_start < 0 || nx <= 0 || ny <= 0) return -1;
    size_t n_vis = (size_t) nx * (size_t) ny;
    if ((size_t) kv_start + n_vis > st->capacity) return -1;
    if (!st->mrope_pos) {
        st->mrope_pos = calloc(st->capacity * 3u, sizeof(int32_t));
        if (!st->mrope_pos) return -1;
    }
    for (size_t j = st->mrope_end; j < (size_t) kv_start; j++) {
        int32_t rp = (int32_t) j + st->rope_delta;
        st->mrope_pos[j * 3u + 0u] = rp;
        st->mrope_pos[j * 3u + 1u] = rp;
        st->mrope_pos[j * 3u + 2u] = rp;
    }
    int32_t p0 = kv_start + st->rope_delta;
    for (size_t i = 0; i < n_vis; i++) {
        size_t slot = (size_t) kv_start + i;
        st->mrope_pos[slot * 3u + 0u] = p0;
        st->mrope_pos[slot * 3u + 1u] = p0 + (int32_t)(i / (size_t) nx);
        st->mrope_pos[slot * 3u + 2u] = p0 + (int32_t)(i % (size_t) nx);
    }
    st->mrope_end = (size_t) kv_start + n_vis;
    int max_side = nx > ny ? nx : ny;
    st->rope_delta += max_side - (nx * ny);
    return 0;
}

void qwen4_attention_state_free(void *cache) {
    qwen4_attention_state *st = (qwen4_attention_state *) cache;
    if (!st) return;
#if defined(__linux__)
    if (st->used_mmap) {
        size_t pool_capacity = (st->capacity + 3u) / 4u + 1u;
        if (st->k) munmap(st->k, st->capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->v) munmap(st->v, st->capacity * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
        if (st->index_raw) munmap(st->index_raw, st->capacity * QWEN4_INDEXER_DIM * sizeof(float));
        if (st->index_pooled) munmap(st->index_pooled, pool_capacity * QWEN4_INDEXER_DIM * sizeof(float));
        free(st->mrope_pos);
        free(st);
        return;
    }
#endif
    free(st->k);
    free(st->v);
    free(st->index_raw);
    free(st->index_pooled);
    free(st->mrope_pos);
    free(st);
}

static inline void rope_build_tables_32(size_t pos, float base,
                                        float cos_tab[32], float sin_tab[32]) {
    const double scale = pow((double) base, -2.0 / (double) QWEN4_ROPE_DIM);
    for (int i = 0; i < 32; i++) {
        double theta = (double) pos * pow(scale, i);
        cos_tab[i] = cosf((float) theta);
        sin_tab[i] = sinf((float) theta);
    }
}

/* Interleaved 3D Multimodal RoPE (`GGML_ROPE_TYPE_IMROPE`, sections = [11, 11, 10, 0]). */
static inline void rope_build_imrope_32(int32_t pt, int32_t ph, int32_t pw,
                                        const uint32_t sections[4], float base,
                                        float cos_tab[32], float sin_tab[32]) {
    if (pt == ph && ph == pw && pt >= 0) {
        rope_build_tables_32((size_t) pt, base, cos_tab, sin_tab);
        return;
    }
    const double scale = pow((double) base, -2.0 / (double) QWEN4_ROPE_DIM);
    const int s0 = (int) sections[0], s1 = (int) sections[1], s2 = (int) sections[2];
    for (int i = 0; i < 32; i++) {
        int32_t p = pt;
        if ((i % 3) == 1 && i < 3 * s1)      p = ph;
        else if ((i % 3) == 2 && i < 3 * s2) p = pw;
        else if ((i % 3) == 0 && i < 3 * s0) p = pt;
        double theta = (double) p * pow(scale, i);
        cos_tab[i] = cosf((float) theta);
        sin_tab[i] = sinf((float) theta);
    }
}

static inline void rope_build_for_slot_32(qwen4_attention_state *st, size_t kv_slot,
                                          size_t logical_slot, const uint32_t sections[4],
                                          float base, float cos_tab[32], float sin_tab[32]) {
    if (!st->mrope_pos || (st->mrope_end == 0 && st->rope_delta == 0)) {
        rope_build_tables_32(logical_slot, base, cos_tab, sin_tab);
        return;
    }
    if (logical_slot < st->mrope_end) {
        const int32_t *mp = st->mrope_pos + logical_slot * 3u;
        rope_build_imrope_32(mp[0], mp[1], mp[2], sections, base, cos_tab, sin_tab);
        return;
    }
    int32_t rp = (int32_t) logical_slot + st->rope_delta;
    if (kv_slot < st->capacity) {
        st->mrope_pos[kv_slot * 3u + 0u] = rp;
        st->mrope_pos[kv_slot * 3u + 1u] = rp;
        st->mrope_pos[kv_slot * 3u + 2u] = rp;
    }
    rope_build_imrope_32(rp, rp, rp, sections, base, cos_tab, sin_tab);
}

static inline void rope_apply_tables_32(float *x, int head_dim,
                                        const float cos_tab[32], const float sin_tab[32]) {
    if (head_dim < QWEN4_ROPE_DIM) return;
    cpu_rope_apply_tables_32(x, cos_tab, sin_tab);
}

typedef struct {
    float score;
    int   id;
} idx_pool_cand_t;

static inline int idx_cand_better(idx_pool_cand_t a, idx_pool_cand_t b) {
    return (a.score > b.score) || (a.score == b.score && a.id < b.id);
}

/* O(N) quickselect partitioning top `k` pool candidates into `arr[0..k-1]` */
static void idx_quickselect_topk(idx_pool_cand_t *arr, int n, int k) {
    int left = 0, right = n - 1;
    while (left < right) {
        int mid = left + ((right - left) >> 1);
        idx_pool_cand_t pivot = arr[mid];
        arr[mid] = arr[right];
        arr[right] = pivot;
        int store = left;
        for (int i = left; i < right; i++) {
            if (idx_cand_better(arr[i], pivot)) {
                idx_pool_cand_t tmp = arr[store];
                arr[store] = arr[i];
                arr[i] = tmp;
                store++;
            }
        }
        arr[right] = arr[store];
        arr[store] = pivot;
        if (store == k) break;
        if (store < k) left = store + 1;
        else right = store - 1;
    }
}

/* Zero-memset O(n_pool) Qwen4 sparse pool selector: returns ascending pool IDs in `out_pools`. */
static int attention_indexer_select_pools(const attention_ctx *ctx, qwen4_attention_state *st,
                                          size_t pos, const float *index_q_normed,
                                          int *out_pools, int *out_npools) {
    const int ratio = ctx->indexer_kpool;
    const size_t n_pool = (pos + 1u) / (size_t) ratio;
    const int max_pools = ctx->indexer_top_k / ratio;

    if (n_pool <= (size_t) max_pools) {
        for (size_t p = 0; p < n_pool; p++) out_pools[p] = (int) p;
        *out_npools = (int) n_pool;
        return 0;
    }

    const int n_pick = max_pools;
    idx_pool_cand_t cands_stack[2048];
    idx_pool_cand_t *cands = n_pool <= 2048u ? cands_stack
                           : malloc(n_pool * sizeof(idx_pool_cand_t));
    if (!cands) return -1;

    const float inv_sqrt_idx = 1.0f / sqrtf((float) QWEN4_INDEXER_DIM);
    size_t p = 0;
    if (ctx->indexer_heads == 4 && cpu_batch_indexer()
#ifdef _OPENMP
        && (omp_in_parallel() || n_pool < 256u)
#endif
        ) {
        const float *q0 = index_q_normed + 0 * QWEN4_INDEXER_DIM;
        const float *q1 = index_q_normed + 1 * QWEN4_INDEXER_DIM;
        const float *q2 = index_q_normed + 2 * QWEN4_INDEXER_DIM;
        const float *q3 = index_q_normed + 3 * QWEN4_INDEXER_DIM;
        for (; p + 3u < n_pool; p += 4u) {
            const float *k0 = st->index_pooled + (p + 0u) * QWEN4_INDEXER_DIM;
            const float *k1 = st->index_pooled + (p + 1u) * QWEN4_INDEXER_DIM;
            const float *k2 = st->index_pooled + (p + 2u) * QWEN4_INDEXER_DIM;
            const float *k3 = st->index_pooled + (p + 3u) * QWEN4_INDEXER_DIM;
            float d0[4], d1[4], d2[4], d3[4];
            cpu_wy_gemm_4x4(q0, q1, q2, q3, k0, k1, k2, k3, d0, d1, d2, d3, qwen4_compact_hc_enabled());
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int h = 0; h < 4; h++) {
                if (d0[h] > 0.0f) s0 += d0[h] * inv_sqrt_idx;
                if (d1[h] > 0.0f) s1 += d1[h] * inv_sqrt_idx;
                if (d2[h] > 0.0f) s2 += d2[h] * inv_sqrt_idx;
                if (d3[h] > 0.0f) s3 += d3[h] * inv_sqrt_idx;
            }
            cands[p + 0u] = (idx_pool_cand_t){ s0, (int)(p + 0u) };
            cands[p + 1u] = (idx_pool_cand_t){ s1, (int)(p + 1u) };
            cands[p + 2u] = (idx_pool_cand_t){ s2, (int)(p + 2u) };
            cands[p + 3u] = (idx_pool_cand_t){ s3, (int)(p + 3u) };
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && p == 0u && n_pool >= 256u)
#endif
    for (size_t pi = p; pi < n_pool; pi++) {
        float score = 0.0f;
        const float *k = st->index_pooled + pi * QWEN4_INDEXER_DIM;
        for (int h = 0; h < ctx->indexer_heads; h++) {
            const float *q = index_q_normed + h * QWEN4_INDEXER_DIM;
            float dot = cpu_index_dot(q, k);
            if (dot > 0.0f) score += dot * inv_sqrt_idx;
        }
        cands[pi].score = score;
        cands[pi].id    = (int) pi;
    }

    idx_quickselect_topk(cands, (int) n_pool, n_pick);
    /* Emit the selected IDs in causal order without insertion-sorting 512 IDs.
     * One bit per pool, 4 KiB for 128K tokens. */
    const size_t words = (n_pool + 63u) / 64u;
    uint64_t local[512];
    uint64_t *bits = words <= 512 ? local : malloc(words * sizeof(*bits));
    if (!bits) {
        if (cands != cands_stack) free(cands);
        return -1;
    }
    memset(bits, 0, words * sizeof(*bits));
    for (int i = 0; i < n_pick; i++) {
        unsigned id = (unsigned) cands[i].id;
        bits[id >> 6] |= UINT64_C(1) << (id & 63);
    }
    int next = 0;
    for (size_t w = 0; w < words; w++) {
        for (uint64_t mask = bits[w]; mask; mask &= mask - 1)
            out_pools[next++] = (int)(64u * w) + __builtin_ctzll(mask);
    }
    if (bits != local) free(bits);
    *out_npools = n_pick;
    if (cands != cands_stack) free(cands);
    return 0;
}

static int attention_indexer_select(const attention_ctx *ctx, qwen4_attention_state *st,
                                    size_t pos, const float *index_q_normed,
                                    int *selected, int *out_nsel) {
    const int ratio = ctx->indexer_kpool;
    if (ratio != 4 || ctx->indexer_top_k < ratio || ctx->indexer_top_k > 2048) return -1;
    const size_t n_pool = (pos + 1u) / (size_t) ratio;
    const size_t tail_start = n_pool * (size_t) ratio;
    const int max_pools = ctx->indexer_top_k / ratio;

    if (n_pool <= (size_t) max_pools) {
        const int total_sel = (int)(pos + 1u);
        for (int i = 0; i < total_sel; i++) selected[i] = i;
        *out_nsel = total_sel;
        return 0;
    }

    int pools[512];
    int npools = 0;
    if (attention_indexer_select_pools(ctx, st, pos, index_q_normed, pools, &npools) != 0) {
        return -1;
    }
    int ns = 0;
    for (int i = 0; i < npools; i++) {
        size_t base_cell = (size_t) pools[i] * (size_t) ratio;
        for (int k = 0; k < ratio; k++) {
            size_t cell = base_cell + (size_t) k;
            if (cell <= pos) selected[ns++] = (int) cell;
        }
    }
    for (size_t cell = tail_start; cell <= pos; cell++) selected[ns++] = (int) cell;
    *out_nsel = ns;
    return 0;
}

static int attention_ensure_scratch(attention_ctx *ctx, size_t seq_len) {
    if (!ctx->scratch_part_acc) {
        ctx->scratch_part_acc = malloc(8u * 8u * 8u * QWEN4_ATTN_HEAD_DIM * sizeof(float));
        if (!ctx->scratch_part_acc) return -1;
    }
    if (seq_len > ctx->scratch_seq_cap) {
        size_t cap = ctx->scratch_seq_cap ? ctx->scratch_seq_cap * 2u : 16u;
        while (cap < seq_len) cap *= 2u;
        float *qf = realloc(ctx->scratch_qfull,    cap * 8192u * sizeof(float));
        float *kn = realloc(ctx->scratch_knew,     cap * 512u  * sizeof(float));
        float *vn = realloc(ctx->scratch_vnew,     cap * 512u  * sizeof(float));
        float *iq = realloc(ctx->scratch_iq,       cap * 512u  * sizeof(float));
        float *ik = realloc(ctx->scratch_ik,       cap * QWEN4_INDEXER_DIM * sizeof(float));
        float *af = realloc(ctx->scratch_attnflat, cap * 4096u * sizeof(float));
        if (qf) ctx->scratch_qfull    = qf;
        if (kn) ctx->scratch_knew     = kn;
        if (vn) ctx->scratch_vnew     = vn;
        if (iq) ctx->scratch_iq       = iq;
        if (ik) ctx->scratch_ik       = ik;
        if (af) ctx->scratch_attnflat = af;
        if (!qf || !kn || !vn || !iq || !ik || !af) return -1;
        ctx->scratch_seq_cap = cap;
    }
    if (seq_len >= 8u) {
#ifdef _OPENMP
        int nth = omp_get_max_threads();
        if (nth < 1) nth = 1;
#else
        int nth = 1;
#endif
        if (nth > ctx->scratch_pnth) {
            float *pg = realloc(ctx->scratch_pscores, (size_t) nth * 8u * 2052u * sizeof(float));
            if (!pg) return -1;
            ctx->scratch_pscores = pg;
            ctx->scratch_pnth = nth;
        }
    }
    return 0;
}

/* Exact KV + Indexer cache population ONLY (used by MTP `blk.40` catchup on committed
 * prompt & verified tokens — skips `q_weight`, `idx_q_proj`, attention softmax, and `output_weight`
 * while producing 100% bit-for-bit identical `st->k`, `st->v`, `st->index_raw`, `st->index_pooled`!). */
int attention_populate_kv(attention_ctx *ctx, const float *input,
                          void *kv_cache, int pos_offset, int seq_len) {
    if (!ctx || !input || !kv_cache || pos_offset < 0 || seq_len <= 0) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    if (st->n_tokens != (size_t) pos_offset ||
        (size_t) pos_offset + (size_t) seq_len > st->capacity) return -1;

    const size_t kn = 512u;
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
    if (attention_ensure_scratch(ctx, (size_t) seq_len) != 0) return -1;
    float *knew = ctx->scratch_knew;
    float *vnew = ctx->scratch_vnew;
    float *ik   = ctx->scratch_ik;

    const int kv_both_q8 = (ctx->k_type == GGML_T_Q8_0 && ctx->v_type == GGML_T_Q8_0);
    const size_t in_q8_row = (2048u / 32u) * 34u;
    uint8_t in_q8_stack[8 * (2048u / 32u) * 34u];
    uint8_t *in_q8 = NULL;
    int claimed_pkv_q8 = 0;
    if (kv_both_q8) {
        in_q8 = (size_t) seq_len <= 8u ? in_q8_stack
              : layers_acquire_tmp_ws((size_t) seq_len * in_q8_row, &claimed_pkv_q8);
        if (!in_q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 8)
#endif
        for (int t = 0; t < seq_len; t++) {
            q8_0_quant_row(input + (size_t) t * 2048u, in_q8 + (size_t) t * in_q8_row, 2048u);
        }
    }

    int rc = 0;
    if (kv_both_q8) {
        if (ctx->owned_idx_k_q8) {
            const uint8_t *b_list[3] = {
                (const uint8_t *) ctx->k_weight,
                (const uint8_t *) ctx->v_weight,
                ctx->owned_idx_k_q8,
            };
            const size_t n_list[3] = { kn, kn, QWEN4_INDEXER_DIM };
            float *c_list[3] = { knew, vnew, ik };
            if (matmul_multi_q8_0_prequant_cpu(in_q8, 3u, b_list, n_list, c_list,
                                               (size_t) seq_len, 2048u) != 0)
                rc = -1;
        } else if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->k_weight, knew,
                                        (size_t) seq_len, kn, 2048u) != 0 ||
                   matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->v_weight, vnew,
                                        (size_t) seq_len, kn, 2048u) != 0 ||
                   matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                   (size_t) seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            rc = -1;
        }
    } else {
        if (matmul_any_f32(input, ctx->k_weight, ctx->k_type, knew,
                           (size_t) seq_len, kn, 2048u) != 0 ||
            matmul_any_f32(input, ctx->v_weight, ctx->v_type, vnew,
                           (size_t) seq_len, kn, 2048u) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                            (size_t) seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            rc = -1;
        }
    }
    if (in_q8 && in_q8 != in_q8_stack) layers_release_tmp_ws(in_q8, claimed_pkv_q8);
    if (rc != 0) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 2)
#endif
    for (int t = 0; t < seq_len; t++) {
        size_t pos = (size_t) pos_offset + (size_t) t;
        float *krow  = knew + (size_t) t * kn;
        float *vrow  = vnew + (size_t) t * kn;
        float *ikrow = ik   + (size_t) t * QWEN4_INDEXER_DIM;
        float cos_t[32], sin_t[32];
        rope_build_for_slot_32(st, pos, pos, ctx->rope_sections, ctx->rope_base, cos_t, sin_t);

        for (int h = 0; h < QWEN4_ATTN_KV_HEADS; h++) {
            float *k = krow + h * QWEN4_ATTN_HEAD_DIM;
            rms_norm_inplace(k, ctx->k_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps);
            rope_apply_tables_32(k, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        cpu_kv_store_f32_to_f16_512(st->k + pos * QWEN4_ATTN_KV_WIDTH, krow, q4k_f32_to_f16);
        cpu_kv_store_f32_to_f16_512(st->v + pos * QWEN4_ATTN_KV_WIDTH, vrow, q4k_f32_to_f16);
        memcpy(st->index_raw + pos * QWEN4_INDEXER_DIM, ikrow, QWEN4_INDEXER_DIM * sizeof(float));
    }

    const size_t pool_start = (size_t) pos_offset / (size_t) ctx->indexer_kpool;
    const size_t pool_end   = end_tokens / (size_t) ctx->indexer_kpool;
    for (size_t p = pool_start; p < pool_end; p++) {
        size_t last_member = (p + 1u) * (size_t) ctx->indexer_kpool - 1u;
        if (last_member < (size_t) pos_offset) continue;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first_m = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first_m, first_m, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    st->n_tokens = end_tokens;
    if (end_tokens > st->max_touched) st->max_touched = end_tokens;
    return 0;
}

static int attention_mix(attention_ctx *ctx, qwen4_attention_state *st,
                         int pos_offset, int seq_len, int tree_fork, int prefill);

static int attention_cpu_range(attention_ctx *ctx, qwen4_attention_state *st,
                               int pos_offset, int seq_len, int tree_fork, int first, int prefill, int stable);

static int attention_run_impl(attention_ctx *ctx, const float *input, float *output,
                              void *kv_cache, int pos_offset, int seq_len, int tree_fork,
                              int prefill, int stable) {
    if (!ctx || !input || !output || !kv_cache || pos_offset < 0 || seq_len <= 0) return -1;
    if (tree_fork && seq_len != 3) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    if (st->n_tokens != (size_t) pos_offset ||
        (size_t) pos_offset + (size_t) seq_len > st->capacity) return -1;

    const size_t qn = 8192, kn = 512, iqn = 512;
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
    if (attention_ensure_scratch(ctx, (size_t) seq_len) != 0) return -1;
    float *qfull    = ctx->scratch_qfull;
    float *knew     = ctx->scratch_knew;
    float *vnew     = ctx->scratch_vnew;
    float *iq       = ctx->scratch_iq;
    float *ik       = ctx->scratch_ik;
    float *attnflat = ctx->scratch_attnflat;
    int rc = -1;

    const int use_npu_qsa = !stable && ctx->q_type == GGML_T_Q8_0 && npu_can_dense(ctx->npu, seq_len) &&
                             ctx->block_idx >= 0 && ctx->block_idx <= QWEN4_N_BLOCKS;
    const size_t npu_q_rows = use_npu_qsa
        ? npu_submit_input(ctx->npu, ctx->block_idx, input, ctx->q_weight, qfull, seq_len, qn) : 0;
    const int npu_q_pending = npu_q_rows != 0;

    const int qkv_all_q8 = (ctx->q_type == GGML_T_Q8_0 &&
                            ctx->k_type == GGML_T_Q8_0 &&
                            ctx->v_type == GGML_T_Q8_0);
    const size_t in_q8_row = (2048u / 32u) * 34u;
    uint8_t in_q8_stack[8 * (2048u / 32u) * 34u];
    uint8_t *in_q8 = NULL;
    int claimed_qsa_q8 = 0;
    if (qkv_all_q8) {
        in_q8 = (size_t) seq_len <= 8u ? in_q8_stack
              : layers_acquire_tmp_ws((size_t) seq_len * in_q8_row, &claimed_qsa_q8);
        if (!in_q8) {
            if (npu_q_pending) (void) npu_wait_async(ctx->npu);
            goto out;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 16)
#endif
        for (int t = 0; t < seq_len; t++) {
            q8_0_quant_row(input + (size_t) t * 2048u, in_q8 + (size_t) t * in_q8_row, 2048u);
        }
    }

    /* Cooperative NPU/Xe + CPU execution: accelerator runs Q[0..acc_rows) while CPU runs K/V/Indexer + Q tail! */
    int kv_rc = 0;
    int gpu_qsa_done = 0;
    if (!stable && !use_npu_qsa && qkv_all_q8)
        gpu_qsa_done = gpu_qsa(ctx, input, in_q8, qfull, knew, vnew, iq, ik, seq_len, qn);
    if (!gpu_qsa_done && qkv_all_q8) {
        if (npu_q_rows == 0u && !npu_q_pending) {
            if (ctx->owned_idx_q_q8 && ctx->owned_idx_k_q8) {
                const uint8_t *b_list[5] = {
                    (const uint8_t *) ctx->q_weight,
                    (const uint8_t *) ctx->k_weight,
                    (const uint8_t *) ctx->v_weight,
                    ctx->owned_idx_q_q8,
                    ctx->owned_idx_k_q8,
                };
                const size_t n_list[5] = { qn, kn, kn, iqn, QWEN4_INDEXER_DIM };
                float *c_list[5] = { qfull, knew, vnew, iq, ik };
                if (matmul_multi_q8_0_prequant_cpu(in_q8, 5u, b_list, n_list, c_list,
                                                   (size_t) seq_len, 2048u) != 0) {
                    kv_rc = -1;
                }
            } else {
                const uint8_t *b_list[3] = {
                    (const uint8_t *) ctx->q_weight,
                    (const uint8_t *) ctx->k_weight,
                    (const uint8_t *) ctx->v_weight,
                };
                const size_t n_list[3] = { qn, kn, kn };
                float *c_list[3] = { qfull, knew, vnew };
                if (matmul_multi_q8_0_prequant_cpu(in_q8, 3u, b_list, n_list, c_list,
                                                   (size_t) seq_len, 2048u) != 0 ||
                    matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                                    (size_t) seq_len, iqn, 2048) != 0 ||
                    matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                    (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
                    kv_rc = -1;
                }
            }
        } else {
            if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->k_weight, knew,
                                     (size_t) seq_len, kn, 2048) != 0 ||
                matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->v_weight, vnew,
                                     (size_t) seq_len, kn, 2048) != 0 ||
                matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                                (size_t) seq_len, iqn, 2048) != 0 ||
                matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                                (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
                kv_rc = -1;
            }
            if ((size_t) seq_len > npu_q_rows) {
                const uint8_t *x = in_q8 + npu_q_rows * in_q8_row;
                float *y = qfull + npu_q_rows * qn;
                size_t rows = (size_t)seq_len - npu_q_rows;
                if (gpu_try_input_tail(&ctx->gpu_input, NULL, x, ctx->q_weight, y, rows, qn,
                                       prefill) != 0 &&
                    matmul_q8_0_prequant(x, ctx->q_weight, y, rows, qn, 2048) != 0) {
                    kv_rc = -1;
                }
            }
            if (npu_q_pending) {
                if (npu_wait_async(ctx->npu) != 0) {
                    if (matmul_q8_0_prequant(in_q8, (const uint8_t *) ctx->q_weight, qfull,
                                             npu_q_rows, qn, 2048) != 0) kv_rc = -1;
                }
            }
        }
    } else if (!gpu_qsa_done) {
        if (matmul_any_f32(input, ctx->k_weight, ctx->k_type, knew,
                           (size_t) seq_len, kn, 2048) != 0 ||
            matmul_any_f32(input, ctx->v_weight, ctx->v_type, vnew,
                           (size_t) seq_len, kn, 2048) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_q_proj, iq,
                            (size_t) seq_len, iqn, 2048) != 0 ||
            matmul_bf16_f32(input, (const uint16_t *) ctx->idx_k_proj, ik,
                            (size_t) seq_len, QWEN4_INDEXER_DIM, 2048) != 0) {
            kv_rc = -1;
        }
        if ((size_t) seq_len > npu_q_rows) {
            if (matmul_any_f32(input + npu_q_rows * 2048u,
                               ctx->q_weight, ctx->q_type,
                               qfull + npu_q_rows * qn,
                               (size_t) seq_len - npu_q_rows, qn, 2048) != 0) {
                kv_rc = -1;
            }
        }
        if (npu_q_pending) {
            if (npu_wait_async(ctx->npu) != 0) {
                if (matmul_any_f32(input, ctx->q_weight, ctx->q_type, qfull,
                                   npu_q_rows, qn, 2048) != 0) kv_rc = -1;
            }
        }
    }
    if (in_q8 && in_q8 != in_q8_stack) layers_release_tmp_ws(in_q8, claimed_qsa_q8);
    if (kv_rc != 0) goto out;

    /* Populate Q/K/Indexer norms + precomputed RoPE (1 cos/sin table per token!) and KV cache */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && seq_len >= 2)
#endif
    for (int t = 0; t < seq_len; t++) {
        size_t kv_slot  = (size_t) pos_offset + (size_t) t;
        size_t rope_pos = (tree_fork && t == 2) ? ((size_t) pos_offset + 1u) : kv_slot;
        float *qrow = qfull + (size_t) t * qn;
        float *krow = knew + (size_t) t * kn;
        float *vrow = vnew + (size_t) t * kn;
        float *iqrow = iq + (size_t) t * iqn;
        float *ikrow = ik + (size_t) t * QWEN4_INDEXER_DIM;
        float cos_t[32], sin_t[32];
        rope_build_for_slot_32(st, kv_slot, rope_pos, ctx->rope_sections, ctx->rope_base, cos_t, sin_t);

        for (int h = 0; h < QWEN4_ATTN_Q_HEADS; h++) {
            float *q = qrow + h * 512; /* gate remains untouched in q[256..511]! */
            cpu_rms_norm_inplace(q, ctx->q_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps, qwen4_compact_hc_enabled());
            rope_apply_tables_32(q, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        for (int h = 0; h < QWEN4_ATTN_KV_HEADS; h++) {
            float *k = krow + h * QWEN4_ATTN_HEAD_DIM;
            cpu_rms_norm_inplace(k, ctx->k_norm, QWEN4_ATTN_HEAD_DIM, ctx->rms_eps, qwen4_compact_hc_enabled());
            rope_apply_tables_32(k, QWEN4_ATTN_HEAD_DIM, cos_t, sin_t);
        }
        for (int h = 0; h < QWEN4_INDEXER_HEADS; h++) {
            cpu_rms_norm_inplace(iqrow + h * QWEN4_INDEXER_DIM, ctx->idx_q_norm,
                             QWEN4_INDEXER_DIM, ctx->rms_eps, qwen4_compact_hc_enabled());
            rope_apply_tables_32(iqrow + h * QWEN4_INDEXER_DIM, QWEN4_INDEXER_DIM, cos_t, sin_t);
        }
        cpu_kv_store_f32_to_f16_512(st->k + kv_slot * QWEN4_ATTN_KV_WIDTH, krow, q4k_f32_to_f16);
        cpu_kv_store_f32_to_f16_512(st->v + kv_slot * QWEN4_ATTN_KV_WIDTH, vrow, q4k_f32_to_f16);
        memcpy(st->index_raw + kv_slot * QWEN4_INDEXER_DIM, ikrow, QWEN4_INDEXER_DIM * sizeof(float));
    }

    const size_t live_end   = tree_fork ? ((size_t) pos_offset + 2u) : end_tokens;
    const size_t pool_start = (size_t) pos_offset / (size_t) ctx->indexer_kpool;
    const size_t pool_end   = live_end / (size_t) ctx->indexer_kpool;
    for (size_t p = pool_start; p < pool_end; p++) {
        size_t last_member = (p + 1u) * (size_t) ctx->indexer_kpool - 1u;
        if (last_member < (size_t) pos_offset) continue;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first_m = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first_m, first_m, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    if (end_tokens > st->max_touched) st->max_touched = end_tokens;

    if (stable) {
        if (attention_cpu_range(ctx, st, pos_offset, seq_len, tree_fork, 0, 0, 1)) goto out;
    } else if (attention_mix(ctx, st, pos_offset, seq_len, tree_fork, prefill) != 0) goto out;

    if (ctx->output_type == GGML_T_Q8_0 && !stable) {
        if (run_coop_out_q8_0(ctx->npu, use_npu_qsa, ctx->block_idx * 2 + 1,
                              attnflat, (const uint8_t *) ctx->output_weight,
                              output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    } else if (matmul_any_f32(attnflat, ctx->output_weight, ctx->output_type,
                              output, (size_t) seq_len, QWEN4_N_EMBD, 4096u) != 0) goto out;
    st->n_tokens = live_end;
    rc = 0;
out:
    return rc;
}

typedef struct {
    attention_ctx *ctx;
    qwen4_attention_state *st;
    int offset, rows, first;
} attention_tail;

static int attention_cpu_tail(void *arg) {
    attention_tail *job = arg;
    return attention_cpu_range(job->ctx, job->st, job->offset, job->rows, 0, job->first, 1, 0);
}

/* Keep selection on the CPU so ties, causal tails and the four-token pools
 * remain identical. Send only the sparse suffix when a chunk crosses the
 * first dropped pool. The CPU scores the earlier rows concurrently. */
static int attention_mix(attention_ctx *ctx, qwen4_attention_state *st,
                         int pos_offset, int seq_len, int tree_fork, int prefill) {
    int count = tree_fork ? 0 : gpu_sparse_rows(pos_offset, seq_len, prefill);
    if (count && ctx->indexer_top_k == 2048 && ctx->indexer_kpool == 4) {
        int first = seq_len - count;
        int *selection = calloc((size_t)count * 2052u, sizeof(int));
        if (selection) {
            int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(|:bad) schedule(static) if (!omp_in_parallel())
#endif
            for (int t = 0; t < count; ++t) {
                int *row = selection + (size_t)t * 2052u;
                if (attention_indexer_select(ctx, st, (size_t)pos_offset + first + t,
                                             ctx->scratch_iq + (size_t)(first + t) * 512u, row+1, row) ||
                    *row < 1 || *row > 2051) bad = 1;
            }
            attention_tail tail = {ctx, st, pos_offset, first, 0};
            int rc = bad ? 1 : gpu_sparse(ctx->scratch_qfull + (size_t)first * 8192u,
                                         st->k, st->v, selection, count, (size_t)pos_offset + seq_len,
                                         ctx->scratch_attnflat + (size_t)first * 4096u,
                                         first ? attention_cpu_tail : NULL, &tail);
            free(selection);
            if (!rc) return 0;
        }
    }
    return attention_cpu_range(ctx, st, pos_offset, seq_len, tree_fork, 0, prefill, 0);
}

static int attention_cpu_range(attention_ctx *ctx, qwen4_attention_state *st,
                               int pos_offset, int seq_len, int tree_fork, int first, int prefill, int stable) {
    const size_t qn = 8192, iqn = 512, nout = 4096;
    const size_t end_tokens = (size_t) pos_offset + (size_t) seq_len;
    const float *qfull = ctx->scratch_qfull, *iq = ctx->scratch_iq;
    float *attnflat = ctx->scratch_attnflat;
    const float attn_scale = 1.0f / sqrtf((float) QWEN4_ATTN_HEAD_DIM);
    int attn_fail = 0;

    if (seq_len >= 8) {
        if (!tree_fork && end_tokens / (size_t)ctx->indexer_kpool <=
            (size_t)(ctx->indexer_top_k / ctx->indexer_kpool) && cpu_flash_available()) {
            const int n_tasks = ((seq_len + 7) / 8) * QWEN4_ATTN_KV_HEADS;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && n_tasks >= 2)
#endif
            for (int task = 0; task < n_tasks; task++) {
                const int t0 = (task / QWEN4_ATTN_KV_HEADS) * 8;
                const int nt = seq_len - t0 < 8 ? seq_len - t0 : 8;
                cpu_flash_tile(qfull, qn, st->k, st->v, attnflat, nout, pos_offset,
                               t0, nt, task % QWEN4_ATTN_KV_HEADS, attn_scale);
            }
        } else
        {
        /* Prefill / wide verify: KV-head-outer GQA reads each K and V cell ONCE across all 8 GQA query heads! */
#ifdef _OPENMP
#pragma omp parallel reduction(|:attn_fail) if (!omp_in_parallel())
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            if (tid >= ctx->scratch_pnth) {
                attn_fail = 1;
            } else {
                int t_sel[2052];
                float (*gqa_scores)[2052] = (float (*)[2052])(ctx->scratch_pscores + (size_t) tid * 8u * 2052u);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int t = first; t < seq_len; t++) {
                    size_t pos = (size_t) pos_offset + (size_t) t;
                    const float *qrow = qfull + (size_t) t * qn;
                    const float *iqrow = iq + (size_t) t * iqn;
                    int nsel = 0;
                    if (attention_indexer_select(ctx, st, pos, iqrow, t_sel, &nsel) != 0 || nsel == 0) {
                        attn_fail = 1;
                        continue;
                    }
                    float *out_flat = attnflat + (size_t) t * nout;
                    const int score_n = nsel;

                    for (int kh = 0; kh < QWEN4_ATTN_KV_HEADS; kh++) {
                        float max_s[8];
                        for (int g = 0; g < 8; g++) max_s[g] = -INFINITY;
                        if (score_n >= 64) {
                            const float *q_grp = qrow + kh * 8 * 512;
                            for (int j = 0; j < score_n; j++) {
                                const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                                float d8[8];
                                cpu_qsa_dot8_256_f16(q_grp, k, attn_scale, d8, f16_to_f32_fast);
                                for (int g = 0; g < 8; g++) {
                                    gqa_scores[g][j] = d8[g];
                                    if (d8[g] > max_s[g]) max_s[g] = d8[g];
                                }
                            }
                        } else {
                            for (int j = 0; j < score_n; j++) {
                                const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                                for (int g = 0; g < 8; g++) {
                                    const float *q = qrow + (kh * 8 + g) * 512;
                                    float sc = cpu_qsa_dot_256_f16(q, k, f16_to_f32_fast) * attn_scale;
                                    gqa_scores[g][j] = sc;
                                    if (sc > max_s[g]) max_s[g] = sc;
                                }
                            }
                        }
                        float inv_s[8];
                        for (int g = 0; g < 8; g++) {
                            float denom = cpu_exp_sum(gqa_scores[g], score_n, max_s[g]);
                            inv_s[g] = denom > 0.0f ? 1.0f / denom : 0.0f;
                        }
                        if (score_n >= 256) {
                            for (int g = 0; g < 8; g++) {
                                float inv = inv_s[g];
                                for (int j = 0; j < score_n; j++) gqa_scores[g][j] *= inv;
                            }
                            float acc8f[8][QWEN4_ATTN_HEAD_DIM];
                            cpu_qsa_acc8_v_256_f16(st->v, t_sel, score_n, kh, &gqa_scores[0][0], 2052u, acc8f, f16_to_f32_fast);
                            for (int g = 0; g < 8; g++) {
                                int h = kh * 8 + g;
                                const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
                                cpu_qsa_mul_sigmoid_256(out_flat + h * QWEN4_ATTN_HEAD_DIM, acc8f[g], 1.0f, gate, qwen4_compact_hc_enabled());
                            }
                        } else {
                            double acc8[8][QWEN4_ATTN_HEAD_DIM];
                            cpu_qsa_acc8_v_f64(st->v, t_sel, score_n, kh, &gqa_scores[0][0], 2052u, inv_s, acc8, f16_to_f32_fast);
                            for (int g = 0; g < 8; g++) {
                                int h = kh * 8 + g;
                                const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
                                for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                                    out_flat[h * QWEN4_ATTN_HEAD_DIM + d] = (float) acc8[g][d] * sigmoid_f32(gate[d]);
                                }
                            }
                        }
                    }
                }
            }
        }
        }
    } else {
        /* Short batches: select and remap before choosing split (>=256),
         * grouped (>=64) or single-head attention. */
        int max_scores = 0;
        int sel_small[8][2052];
        int score_ns[8] = {0};
        for (int t = 0; t < seq_len; t++) {
            const int is_b2 = (tree_fork && t == 2);
            size_t pos = is_b2 ? ((size_t) pos_offset + 1u) : ((size_t) pos_offset + (size_t) t);
            const float *iqrow = iq + (size_t) t * iqn;
            float saved_pool[QWEN4_INDEXER_DIM];
            int swapped_pool = 0;
            size_t p_b2 = 0;
            if (is_b2 && ((pos + 1u) % (size_t) ctx->indexer_kpool) == 0u &&
                ((pos + 1u) / (size_t) ctx->indexer_kpool) > (size_t)(ctx->indexer_top_k / ctx->indexer_kpool)) {
                p_b2 = pos / (size_t) ctx->indexer_kpool;
                float *pooled = st->index_pooled + p_b2 * QWEN4_INDEXER_DIM;
                memcpy(saved_pool, pooled, sizeof(saved_pool));
                memset(pooled, 0, sizeof(saved_pool));
                for (int m = 0; m < ctx->indexer_kpool; m++) {
                    size_t ms = p_b2 * (size_t) ctx->indexer_kpool + (size_t) m;
                    if (ms == pos) ms = (size_t) pos_offset + 2u;
                    const float *member = st->index_raw + ms * QWEN4_INDEXER_DIM;
                    for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
                }
                for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
                rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
                float cos_p[32], sin_p[32];
                size_t first = p_b2 * (size_t) ctx->indexer_kpool;
                rope_build_for_slot_32(st, first, first, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
                rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
                swapped_pool = 1;
            }
            int nsel = 0;
            int sel_rc = attention_indexer_select(ctx, st, pos, iqrow, sel_small[t], &nsel);
            if (swapped_pool) {
                memcpy(st->index_pooled + p_b2 * QWEN4_INDEXER_DIM, saved_pool, sizeof(saved_pool));
            }
            if (sel_rc != 0 || nsel == 0) {
                attn_fail = 1;
                break;
            }
            score_ns[t] = nsel;
            if (nsel > max_scores) max_scores = nsel;
            if (is_b2) {
                const int p1 = pos_offset + 1, p2 = pos_offset + 2;
                for (int j = 0; j < nsel; j++) {
                    if (sel_small[t][j] == p1) sel_small[t][j] = p2;
                }
            }
        }

        if (!attn_fail) {
            /* Candidate: only mixed short CPU decode/verify batches. Keep
             * each row's full serial path (including V accumulation), not
             * just its dot product. The two loops own disjoint rows. */
            const int align256 = stable && max_scores >= 256 && score_ns[0] < 256;
            int align64 = stable && max_scores >= 64 && score_ns[0] < 64;
#ifdef QWEN4_CPU_QSA_ALIGN_64
            if (!stable && !prefill && seq_len > 1 && max_scores >= 64 && max_scores < 256) {
                for (int t = 0; t < seq_len; t++) {
                    if (score_ns[t] >= 64) continue;
                    const char *opt = getenv("QWEN4_QSA_ALIGN_64");
                    align64 = opt && !strcmp(opt, "1");
#ifdef QWEN4_PARITY_ALIGN_PROBE
                    /* Private diagnostic only. Observe actual selected-key
                     * dispatch, not the requested flag or proposed width. */
                    if (ctx->block_idx == 3 && pos_offset == 62 && score_ns[0] == 63 && score_ns[1] == 64)
                        QWEN4_PARITY_ALIGN_PROBE(align64);
#endif
                    break;
                }
            }
#else
            (void)prefill;
#endif
            if (max_scores >= 256) {
                /* Single-barrier `(t, w)` parallel register-tiled FP32 NEON KV-split GQA! */
                float part_max[8][8][8];
                float part_sum[8][8][8];
                float (*part_acc)[8][8][QWEN4_ATTN_HEAD_DIM] =
                    (float (*)[8][8][QWEN4_ATTN_HEAD_DIM]) ctx->scratch_part_acc;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel())
#endif
                for (int tw = 0; tw < seq_len * 8; tw++) {
                    int t = tw / 8;
                    if (align256 && score_ns[t] < 256) continue;
                    int w = tw % 8;
                    const float *qrow = qfull + (size_t) t * qn;
                    const int score_n = score_ns[t];
                    const int *t_sel  = sel_small[t];
                    int kh = w / 4;
                    int chunk = w % 4;
                    int j_beg = (score_n * chunk) / 4;
                    int j_end = (score_n * (chunk + 1)) / 4;
                    int j_len = j_end - j_beg;

                    for (int g = 0; g < 8; g++) {
                        part_max[t][w][g] = -INFINITY;
                        part_sum[t][w][g] = 0.0f;
                    }
                    if (j_len <= 0) {
                        memset(part_acc[t][w], 0, sizeof(part_acc[t][w]));
                        continue;
                    }

                    float loc_sc[8][516];
                    const float *q_grp = qrow + kh * 8 * 512;
                    for (int jj = 0; jj < j_len; jj++) {
                        const uint16_t *k = st->k + (size_t) t_sel[j_beg + jj] * QWEN4_ATTN_KV_WIDTH +
                                            kh * QWEN4_ATTN_HEAD_DIM;
                        float d8[8];
                        cpu_qsa_dot8_256_f16(q_grp, k, attn_scale, d8, f16_to_f32_fast);
                        for (int g = 0; g < 8; g++) {
                            loc_sc[g][jj] = d8[g];
                            if (d8[g] > part_max[t][w][g]) part_max[t][w][g] = d8[g];
                        }
                    }
                    for (int g = 0; g < 8; g++) {
                        float dsum = 0.0f;
                        float m_g = part_max[t][w][g];
                        for (int jj = 0; jj < j_len; jj++) {
                            float es = expf(loc_sc[g][jj] - m_g);
                            loc_sc[g][jj] = es;
                            dsum += es;
                        }
                        part_sum[t][w][g] = dsum;
                    }
                    cpu_qsa_acc8_v_256_f16(st->v, t_sel + j_beg, j_len, kh, &loc_sc[0][0], 516u, part_acc[t][w], f16_to_f32_fast);
                }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int th = 0; th < seq_len * QWEN4_ATTN_Q_HEADS; th++) {
                    int t  = th / QWEN4_ATTN_Q_HEADS;
                    if (align256 && score_ns[t] < 256) continue;
                    int h  = th % QWEN4_ATTN_Q_HEADS;
                    int kh = h / 8;
                    int g  = h % 8;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat   = attnflat + (size_t) t * nout;

                    float g_max = -INFINITY;
                    for (int c = 0; c < 4; c++) {
                        float pm = part_max[t][kh * 4 + c][g];
                        if (pm > g_max) g_max = pm;
                    }
                    float g_sum = 0.0f;
                    float g_acc[QWEN4_ATTN_HEAD_DIM];
                    memset(g_acc, 0, sizeof(g_acc));
                    for (int c = 0; c < 4; c++) {
                        int w = kh * 4 + c;
                        if (part_sum[t][w][g] <= 0.0f) continue;
                        float scale_c = expf(part_max[t][w][g] - g_max);
                        g_sum += part_sum[t][w][g] * scale_c;
                        for (int d = 0; d < QWEN4_ATTN_HEAD_DIM; d++) {
                            g_acc[d] += part_acc[t][w][g][d] * scale_c;
                        }
                    }
                    float inv = g_sum > 0.0f ? (1.0f / g_sum) : 0.0f;
                    const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
                    cpu_qsa_mul_sigmoid_256(out_flat + h * QWEN4_ATTN_HEAD_DIM, g_acc, inv, gate, qwen4_compact_hc_enabled());
                }
            }
            if ((max_scores < 256 || align256) && (score_ns[0] >= 64 || align64)) {
                /* Medium-context decode/verify (`64 <= score_n < 256`): KV-head-outer GQA
                 * reads each K and V cell ONCE across all 8 query heads while keeping FP64 V accum! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int tk = 0; tk < seq_len * QWEN4_ATTN_KV_HEADS; tk++) {
                    int t  = tk / QWEN4_ATTN_KV_HEADS;
                    if (align64 && score_ns[t] < 64) continue;
                    if (align256 && score_ns[t] >= 256) continue;
                    int kh = tk % QWEN4_ATTN_KV_HEADS;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat   = attnflat + (size_t) t * nout;
                    const int score_n = score_ns[t];
                    const int *t_sel  = sel_small[t];

                    float gqa_sc[8][256];
                    float max_s[8];
                    for (int g = 0; g < 8; g++) max_s[g] = -INFINITY;
                    if (score_n >= 64) {
                        const float *q_grp = qrow + kh * 8 * 512;
                        for (int j = 0; j < score_n; j++) {
                            const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                            float d8[8];
                            cpu_qsa_dot8_256_f16(q_grp, k, attn_scale, d8, f16_to_f32_fast);
                            for (int g = 0; g < 8; g++) {
                                gqa_sc[g][j] = d8[g];
                                if (d8[g] > max_s[g]) max_s[g] = d8[g];
                            }
                        }
                    } else {
                        for (int j = 0; j < score_n; j++) {
                            const uint16_t *k = st->k + (size_t) t_sel[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                            for (int g = 0; g < 8; g++) {
                                const float *q = qrow + (kh * 8 + g) * 512;
                                float sc = cpu_qsa_dot_256_f16(q, k, f16_to_f32_fast) * attn_scale;
                                gqa_sc[g][j] = sc;
                                if (sc > max_s[g]) max_s[g] = sc;
                            }
                        }
                    }
                    float inv_s[8];
                    for (int g = 0; g < 8; g++) {
                        float denom = 0.0f;
                        for (int j = 0; j < score_n; j++) {
                            gqa_sc[g][j] = expf(gqa_sc[g][j] - max_s[g]);
                            denom += gqa_sc[g][j];
                        }
                        inv_s[g] = denom > 0.0f ? 1.0f / denom : 0.0f;
                    }
                    double acc8[8][QWEN4_ATTN_HEAD_DIM];
                    cpu_qsa_acc8_v_f64(st->v, t_sel, score_n, kh, &gqa_sc[0][0], 256u, inv_s, acc8, f16_to_f32_fast);
                    for (int g = 0; g < 8; g++) {
                        int h = kh * 8 + g;
                        const float *gate = qrow + h * 512 + QWEN4_ATTN_HEAD_DIM;
                        cpu_qsa_f64_mul_sigmoid_256(out_flat + h * QWEN4_ATTN_HEAD_DIM, acc8[g], gate, qwen4_compact_hc_enabled());
                    }
                }
            }
            if (max_scores < 256 && (score_ns[0] < 64 || align64)) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
                for (int th = 0; th < seq_len * QWEN4_ATTN_Q_HEADS; th++) {
                    int t = th / QWEN4_ATTN_Q_HEADS;
                    if (align64 && score_ns[t] >= 64) continue;
                    int h = th % QWEN4_ATTN_Q_HEADS;
                    const float *qrow = qfull + (size_t) t * qn;
                    float *out_flat = attnflat + (size_t) t * nout;
                    const int score_n = score_ns[t];
                    const int *selected = sel_small[t];

                    const float *q = qrow + h * 512;
                    const float *g = q + QWEN4_ATTN_HEAD_DIM;
                    int kh = h / (QWEN4_ATTN_Q_HEADS / QWEN4_ATTN_KV_HEADS);
                    float max_score = -INFINITY;
                    float score_scratch[256];
                    for (int j = 0; j < score_n; j++) {
                        const uint16_t *k = st->k + (size_t) selected[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                        score_scratch[j] = cpu_qsa_dot_256_f16(q, k, f16_to_f32_fast) * attn_scale;
                        if (score_scratch[j] > max_score) max_score = score_scratch[j];
                    }
                    float denom = 0.0f;
                    for (int j = 0; j < score_n; j++) {
                        score_scratch[j] = expf(score_scratch[j] - max_score);
                        denom += score_scratch[j];
                    }
                    float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
                    double acc[QWEN4_ATTN_HEAD_DIM];
                    memset(acc, 0, sizeof(acc));
                    for (int j = 0; j < score_n; j++) {
                        const uint16_t *v = st->v + (size_t) selected[j] * QWEN4_ATTN_KV_WIDTH + kh * QWEN4_ATTN_HEAD_DIM;
                        double weight = (double)(score_scratch[j] * inv);
                        cpu_qsa_acc1_v_f64(acc, v, weight, f16_to_f32_fast);
                    }
                    cpu_qsa_f64_mul_sigmoid_256(out_flat + h * QWEN4_ATTN_HEAD_DIM, acc, g, qwen4_compact_hc_enabled());
                }
            }
        }
    }
    return attn_fail ? -1 : 0;
}

/* Wide flash and split-KV attention differ in reduction order. Retain
 * full causal KV, but keep each verification tile in the short mixer. */
enum { QSA_VERIFY_TILE = 7 };
int attention_run_verify(attention_ctx *ctx, const float *input, float *output,
                         void *kv_cache, int pos_offset, int seq_len, int tree_fork) {
    if (!ctx || !input || !output || !kv_cache || pos_offset < 0 || seq_len <= 0 ||
        seq_len > INT_MAX - pos_offset || (tree_fork && seq_len != 3)) return -1;
    const qwen4_attention_state *st = (const qwen4_attention_state *)kv_cache;
    if (st->n_tokens != (size_t)pos_offset || (size_t)(pos_offset + seq_len) > st->capacity) return -1;
    for (int t = 0; t < seq_len;) {
        int n = seq_len - t < QSA_VERIFY_TILE ? seq_len - t : QSA_VERIFY_TILE;
        size_t off = (size_t)t * QWEN4_N_EMBD;
        if (attention_run_impl(ctx, input + off, output + off, kv_cache,
                               pos_offset + t, n, tree_fork, 0, 1)) return -1;
        t += n;
    }
    return 0;
}

int attention_run(attention_ctx *ctx, const float *input, float *output,
                  void *kv_cache, int pos_offset, int seq_len) {
    return attention_run_impl(ctx, input, output, kv_cache, pos_offset, seq_len, 0, 0, 0);
}

int attention_run_prefill(attention_ctx *ctx, const float *input, float *output,
                          void *kv_cache, int pos_offset, int seq_len) {
    return attention_run_impl(ctx, input, output, kv_cache, pos_offset, seq_len, 0, 1, 0);
}

int attention_run_tree2(attention_ctx *ctx, const float *input, float *output,
                        void *kv_cache, int pos_offset) {
    return attention_run_impl(ctx, input, output, kv_cache, pos_offset, 3, 1, 0, 0);
}

int attention_commit_tree2_branch2(const attention_ctx *ctx, void *kv_cache, int pos_t0) {
    if (!ctx || !kv_cache || pos_t0 < 0) return -1;
    qwen4_attention_state *st = (qwen4_attention_state *) kv_cache;
    const size_t p1 = (size_t) pos_t0 + 1u;
    const size_t p2 = (size_t) pos_t0 + 2u;
    if (p2 >= st->capacity) return -1;
    memcpy(st->k + p1 * QWEN4_ATTN_KV_WIDTH, st->k + p2 * QWEN4_ATTN_KV_WIDTH,
           QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
    memcpy(st->v + p1 * QWEN4_ATTN_KV_WIDTH, st->v + p2 * QWEN4_ATTN_KV_WIDTH,
           QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t));
    memcpy(st->index_raw + p1 * QWEN4_INDEXER_DIM, st->index_raw + p2 * QWEN4_INDEXER_DIM,
           QWEN4_INDEXER_DIM * sizeof(float));
    if (((p1 + 1u) % (size_t) ctx->indexer_kpool) == 0u) {
        size_t p = p1 / (size_t) ctx->indexer_kpool;
        float *pooled = st->index_pooled + p * QWEN4_INDEXER_DIM;
        memset(pooled, 0, QWEN4_INDEXER_DIM * sizeof(float));
        for (int m = 0; m < ctx->indexer_kpool; m++) {
            const float *member = st->index_raw + (p * (size_t) ctx->indexer_kpool + (size_t) m) * QWEN4_INDEXER_DIM;
            for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] += member[d];
        }
        for (int d = 0; d < QWEN4_INDEXER_DIM; d++) pooled[d] /= (float) ctx->indexer_kpool;
        rms_norm_inplace(pooled, ctx->idx_k_norm, QWEN4_INDEXER_DIM, ctx->rms_eps);
        float cos_p[32], sin_p[32];
        size_t first = p * (size_t) ctx->indexer_kpool;
        rope_build_for_slot_32(st, first, first, ctx->rope_sections, ctx->rope_base, cos_p, sin_p);
        rope_apply_tables_32(pooled, QWEN4_INDEXER_DIM, cos_p, sin_p);
    }
    st->n_tokens = p1 + 1u;
    return 0;
}

void attention_cleanup(attention_ctx *ctx) {
    if (!ctx) return;
    free(ctx->scratch_qfull);
    free(ctx->scratch_knew);
    free(ctx->scratch_vnew);
    free(ctx->scratch_iq);
    free(ctx->scratch_ik);
    free(ctx->scratch_attnflat);
    free(ctx->scratch_part_acc);
    free(ctx->scratch_pscores);
    free(ctx->owned_idx_q_q8);
    free(ctx->owned_idx_k_q8);
    memset(ctx, 0, sizeof(*ctx));
}

/* ============================================================================
 * 5. Top-8 Softmax Expert Router
 * ============================================================================ */

int expert_router_init(expert_router_ctx *ctx, const float *gate_inp_f32,
                       int block_idx, float weights_scale) {
    if (!ctx || !gate_inp_f32 || block_idx < 0 || block_idx > QWEN4_N_BLOCKS ||
        !isfinite(weights_scale) || weights_scale <= 0.0f) {
        return -1;
    }
    ctx->gate_inp_weight = gate_inp_f32;
    ctx->block_idx = block_idx;
    ctx->num_experts = QWEN4_N_EXPERTS;
    ctx->top_k = QWEN4_TOP_K;
    ctx->weights_scale = weights_scale;
    return 0;
}

int expert_router_select_rows(const expert_router_ctx *ctx, const float *input, size_t n_rows,
                              float *scores, int *selected_indices, float *selected_weights) {
    if (!ctx || !ctx->gate_inp_weight || !input || !scores ||
        !selected_indices || !selected_weights || n_rows == 0) {
        return -1;
    }
    const size_t E = (size_t) ctx->num_experts;
    const int K = ctx->top_k;
    if (E != QWEN4_N_EXPERTS || K <= 0 || (size_t) K > E) return -1;

    if (matmul_f32(input, ctx->gate_inp_weight, scores, n_rows, E, QWEN4_N_EMBD) != 0) {
        return -1;
    }

    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && n_rows >= 8u)
#endif
    for (size_t t = 0; t < n_rows; t++) {
        const float *row_scores = scores + t * E;
        int   *tok_idx = selected_indices + t * (size_t) K;
        float *tok_w   = selected_weights + t * (size_t) K;

        for (size_t e = 0; e < E; e++) {
            if (!isfinite(row_scores[e])) { bad = 1; break; }
        }
        if (bad) continue;

        /* Single-pass descending top-K insertion sort (8x fewer scans than K=8 linear passes;
         * strict '>' preserves lowest expert ID on exact ties). */
        int used = 0;
        for (int e = 0; e < (int) E; e++) {
            float v = row_scores[e];
            if (used < K) {
                int p = used++;
                while (p > 0 && v > tok_w[p - 1]) {
                    tok_w[p]   = tok_w[p - 1];
                    tok_idx[p] = tok_idx[p - 1];
                    p--;
                }
                tok_w[p]   = v;
                tok_idx[p] = e;
            } else if (v > tok_w[K - 1]) {
                int p = K - 1;
                while (p > 0 && v > tok_w[p - 1]) {
                    tok_w[p]   = tok_w[p - 1];
                    tok_idx[p] = tok_idx[p - 1];
                    p--;
                }
                tok_w[p]   = v;
                tok_idx[p] = e;
            }
        }

        float max_s = tok_w[0];
        float sum_exp = 0.0f;
        for (int k = 0; k < K; k++) {
            tok_w[k] = expf(tok_w[k] - max_s);
            sum_exp += tok_w[k];
        }
        if (!(sum_exp > 0.0f) || !isfinite(sum_exp)) { bad = 1; continue; }
        float scale = ctx->weights_scale / sum_exp;
        for (int k = 0; k < K; k++) {
            tok_w[k] *= scale;
            if (!isfinite(tok_w[k])) bad = 1;
        }
    }
    return bad ? -1 : 0;
}

int expert_router_select(const expert_router_ctx *ctx, const float *input,
                         float *scores, int *selected_indices, float *selected_weights) {
    return expert_router_select_rows(ctx, input, 1, scores, selected_indices, selected_weights);
}

int expert_router_aggregate_rows(const expert_router_ctx *ctx, const float *const *expert_outputs,
                                 const float *weights, size_t n_rows, float *output) {
    if (!ctx || !expert_outputs || !weights || !output || n_rows == 0) return -1;
    const int K = ctx->top_k;
    memset(output, 0, n_rows * QWEN4_N_EMBD * sizeof(float));

    for (size_t t = 0; t < n_rows; t++) {
        float *dst = output + t * QWEN4_N_EMBD;
        for (int k = 0; k < K; k++) {
            if (!expert_outputs[k]) return -1;
            const float *src = expert_outputs[k] + t * QWEN4_N_EMBD;
            float w = weights[t * (size_t) K + (size_t) k];
            if (!isfinite(w)) return -1;
            for (int d = 0; d < QWEN4_N_EMBD; d++) {
                if (!isfinite(src[d])) return -1;
                dst[d] += w * src[d];
            }
        }
    }
    return 0;
}

void expert_router_cleanup(expert_router_ctx *ctx) {
    (void) ctx;
}

/* ============================================================================
 * 6. Sigmoid-Gated Shared Expert (Q8_0 SwiGLU + F32 scalar gate)
 * ============================================================================ */

int shared_expert_init_set(shared_expert_ctx *ctx, const gguf_model_set *set, int block_idx) {
    if (!ctx || !set || block_idx < 0 || block_idx > QWEN4_N_BLOCKS) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->block_idx = block_idx;

    const uint64_t gu_dims[2] = {QWEN4_N_EMBD, QWEN4_FFN_EXP};
    const uint64_t dn_dims[2] = {QWEN4_FFN_EXP, QWEN4_N_EMBD};
    const uint64_t gi_dims[1] = {QWEN4_N_EMBD};
    char name[64];

    snprintf(name, sizeof(name), "blk.%d.ffn_gate_shexp.weight", block_idx);
    ctx->gate_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, gu_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_up_shexp.weight", block_idx);
    ctx->up_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, gu_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_down_shexp.weight", block_idx);
    ctx->down_weight = gguf_set_require_tensor(set, name, GGML_T_Q8_0, 2, dn_dims, NULL);
    snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp_shexp.weight", block_idx);
    ctx->gate_inp_weight = gguf_set_require_tensor(set, name, GGML_T_F32, 1, gi_dims, NULL);

    return (ctx->gate_weight && ctx->up_weight && ctx->down_weight && ctx->gate_inp_weight) ? 0 : -1;
}

int shared_expert_run_rows(const shared_expert_ctx *ctx, const float *input,
                           size_t n_rows, float *output) {
    if (!ctx || !ctx->gate_weight || !ctx->up_weight || !ctx->down_weight ||
        !ctx->gate_inp_weight || !input || !output || n_rows == 0) {
        return -1;
    }

    const size_t in_q8_row = (QWEN4_N_EMBD / 32u) * 34u;
    int fast_rc = cpu_try_shared(ctx, input, output, n_rows, in_q8_row);
    if (fast_rc != 1) return fast_rc;

    const size_t act_q8_row = (QWEN4_FFN_EXP / 32u) * 34u;
    float gate_stack[4 * QWEN4_FFN_EXP];
    float up_stack[4 * QWEN4_FFN_EXP];
    float act_stack[4 * QWEN4_FFN_EXP];
    uint8_t q8_stack[4 * (QWEN4_N_EMBD / 32u) * 34u];
    uint8_t aq8_stack[4 * (QWEN4_FFN_EXP / 32u) * 34u];

    int claimed_sh_ws = 0;
    uint8_t *sh_ws = NULL;
    float   *gate_out = gate_stack;
    float   *up_out   = up_stack;
    float   *act      = act_stack;
    uint8_t *in_q8    = q8_stack;
    uint8_t *act_q8   = aq8_stack;
    if (n_rows > 4u) {
        const size_t g_sz  = ((n_rows * QWEN4_FFN_EXP * sizeof(float)) + 63u) & ~63ULL;
        const size_t iq_sz = ((n_rows * in_q8_row) + 63u) & ~63ULL;
        const size_t aq_sz = ((n_rows * act_q8_row) + 63u) & ~63ULL;
        sh_ws = layers_acquire_tmp_ws(3u * g_sz + iq_sz + aq_sz, &claimed_sh_ws);
        if (!sh_ws) return -1;
        gate_out = (float *) sh_ws;
        up_out   = (float *)(sh_ws + g_sz);
        act      = (float *)(sh_ws + 2u * g_sz);
        in_q8    = sh_ws + 3u * g_sz;
        act_q8   = sh_ws + 3u * g_sz + iq_sz;
    }
    int rc = -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8u)
#endif
    for (size_t t = 0; t < n_rows; t++) {
        q8_0_quant_row(input + t * QWEN4_N_EMBD, in_q8 + t * in_q8_row, QWEN4_N_EMBD);
    }

#ifdef _OPENMP
    const int can_fuse_shexp = (n_rows <= 8u && !omp_in_parallel());
#else
    const int can_fuse_shexp = (n_rows <= 8u);
#endif
    if (can_fuse_shexp) {
        /* Fused single-barrier gate + up + SwiGLU partitioned across all P+E cores! */
        const size_t quads = QWEN4_FFN_EXP / 4u; /* 128 4-row groups */
        const size_t q8_w_row = (QWEN4_N_EMBD / 32u) * 34u;
        int sh_fail = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:sh_fail)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = quads;
            qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
            const size_t r0 = q_beg * 4u;
            const size_t slice_n = (q_end - q_beg) * 4u;
            if (slice_n > 0) {
                float gs[8 * QWEN4_FFN_EXP], us[8 * QWEN4_FFN_EXP];
                if (matmul_q8_0_prequant_cpu(in_q8, (const uint8_t *) ctx->gate_weight + r0 * q8_w_row,
                                             gs, n_rows, slice_n, QWEN4_N_EMBD) != 0 ||
                    matmul_q8_0_prequant_cpu(in_q8, (const uint8_t *) ctx->up_weight + r0 * q8_w_row,
                                             us, n_rows, slice_n, QWEN4_N_EMBD) != 0) {
                    sh_fail = 1;
                } else {
                    for (size_t r = 0; r < n_rows; r++) {
                        float *dst_a = act + r * QWEN4_FFN_EXP + r0;
                        cpu_swiglu_apply(dst_a, gs + r * slice_n, us + r * slice_n, slice_n, qwen4_compact_hc_enabled());
                    }
                }
            }
        }
        if (sh_fail) goto cleanup;
        for (size_t r = 0; r < n_rows; r++) {
            q8_0_quant_row(act + r * QWEN4_FFN_EXP, act_q8 + r * act_q8_row, QWEN4_FFN_EXP);
        }
    } else {
        const uint8_t *b_list[2] = { ctx->gate_weight, ctx->up_weight };
        const size_t   n_list[2] = { QWEN4_FFN_EXP, QWEN4_FFN_EXP };
        float         *c_list[2] = { gate_out, up_out };
        if (matmul_multi_q8_0_prequant_cpu(in_q8, 2u, b_list, n_list, c_list, n_rows, QWEN4_N_EMBD) != 0)
            goto cleanup;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8u)
#endif
        for (size_t r = 0; r < n_rows; r++) {
            float *ar = act + r * QWEN4_FFN_EXP;
            const float *gr = gate_out + r * QWEN4_FFN_EXP;
            const float *ur = up_out   + r * QWEN4_FFN_EXP;
            cpu_swiglu_apply(ar, gr, ur, QWEN4_FFN_EXP, qwen4_compact_hc_enabled());
            q8_0_quant_row(ar, act_q8 + r * act_q8_row, QWEN4_FFN_EXP);
        }
    }

    if (matmul_q8_0_prequant(act_q8, ctx->down_weight, output, n_rows, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0)
        goto cleanup;

    /* Parallel AVX2 shared-expert sigmoid gate: ffn_shexp *= sigmoid(dot(input, ffn_gate_inp_shexp)) */
    {
        int gate_bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:gate_bad) if (!omp_in_parallel() && n_rows >= 8u)
#endif
        for (size_t t = 0; t < n_rows; t++) {
            const float *x = input + t * QWEN4_N_EMBD;
            float dot = cpu_dot2048_f32(x, ctx->gate_inp_weight, qwen4_compact_hc_enabled());
            float g = sigmoid_f32(dot);
            if (!isfinite(g)) { gate_bad = 1; continue; }
            float *y = output + t * QWEN4_N_EMBD;
            if (cpu_scale_check_2048(y, g)) gate_bad = 1;
        }
        if (gate_bad) goto cleanup;
    }
    rc = 0;

cleanup:
    if (sh_ws) layers_release_tmp_ws(sh_ws, claimed_sh_ws);
    return rc;
}

int shared_expert_run(const shared_expert_ctx *ctx, const float *input, float *output) {
    return shared_expert_run_rows(ctx, input, 1, output);
}

void shared_expert_cleanup(shared_expert_ctx *ctx) {
    (void) ctx;
}

/* ============================================================================
 * 7. Bounded Routed Expert Projection Cache
 * ============================================================================ */

static inline int expert_cache_key(int block_idx, int expert_id, int component) {
    return (block_idx * QWEN4_N_EXPERTS + expert_id) * 3 + component;
}

static inline size_t ptr_hash_idx(uintptr_t ptr, size_t mask) {
    uint64_t x = (uint64_t) ptr;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (size_t) x & mask;
}

static void ptr_map_put(expert_cache_t *cache, const void *ptr, int32_t slot) {
    if (!cache->ptr_keys || !ptr) return;
    size_t mask = cache->ptr_cap - 1u;
    size_t h = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[h] != 0 && cache->ptr_keys[h] != (uintptr_t) ptr) {
        h = (h + 1u) & mask;
    }
    cache->ptr_keys[h] = (uintptr_t) ptr;
    cache->ptr_vals[h] = slot;
}

static int32_t ptr_map_get(const expert_cache_t *cache, const void *ptr) {
    if (!cache->ptr_keys || !ptr) return -1;
    size_t mask = cache->ptr_cap - 1u;
    size_t h = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[h] != 0) {
        if (cache->ptr_keys[h] == (uintptr_t) ptr) return cache->ptr_vals[h];
        h = (h + 1u) & mask;
    }
    return -1;
}

static void ptr_map_del(expert_cache_t *cache, const void *ptr) {
    if (!cache->ptr_keys || !ptr) return;
    size_t mask = cache->ptr_cap - 1u;
    size_t i = ptr_hash_idx((uintptr_t) ptr, mask);
    while (cache->ptr_keys[i] != 0) {
        if (cache->ptr_keys[i] == (uintptr_t) ptr) break;
        i = (i + 1u) & mask;
    }
    if (cache->ptr_keys[i] == 0) return;

    size_t j = i;
    for (;;) {
        j = (j + 1u) & mask;
        if (cache->ptr_keys[j] == 0) break;
        size_t r = ptr_hash_idx(cache->ptr_keys[j], mask);
        if ((i <= j) ? (i < r && r <= j) : (i < r || r <= j)) continue;
        cache->ptr_keys[i] = cache->ptr_keys[j];
        cache->ptr_vals[i] = cache->ptr_vals[j];
        i = j;
    }
    cache->ptr_keys[i] = 0;
    cache->ptr_vals[i] = -1;
}

static void lru_unlink(expert_cache_t *cache, int32_t idx) {
    cached_expert_t *e = &cache->entries[idx];
    if (e->lru_kind == 0) return;
    int32_t *head = (e->lru_kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (e->lru_kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    if (e->lru_prev >= 0) cache->entries[e->lru_prev].lru_next = e->lru_next;
    else *head = e->lru_next;
    if (e->lru_next >= 0) cache->entries[e->lru_next].lru_prev = e->lru_prev;
    else *tail = e->lru_prev;
    e->lru_prev = -1;
    e->lru_next = -1;
    e->lru_kind = 0;
}

static void lru_push_tail(expert_cache_t *cache, int32_t idx) {
    cached_expert_t *e = &cache->entries[idx];
    int8_t kind = e->is_hot ? 2 : 1;
    int32_t *head = (kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    e->lru_kind = kind;
    e->lru_prev = *tail;
    e->lru_next = -1;
    if (*tail >= 0) cache->entries[*tail].lru_next = idx;
    else *head = idx;
    *tail = idx;
}

static void lru_relocate(expert_cache_t *cache, int32_t old_idx, int32_t new_idx) {
    cached_expert_t *e = &cache->entries[new_idx];
    if (e->lru_kind == 0) return;
    int32_t *head = (e->lru_kind == 2) ? &cache->hot_head : &cache->cold_head;
    int32_t *tail = (e->lru_kind == 2) ? &cache->hot_tail : &cache->cold_tail;
    if (e->lru_prev >= 0) cache->entries[e->lru_prev].lru_next = new_idx;
    else if (*head == old_idx) *head = new_idx;
    if (e->lru_next >= 0) cache->entries[e->lru_next].lru_prev = new_idx;
    else if (*tail == old_idx) *tail = new_idx;
}

int expert_cache_init(expert_cache_t *cache, size_t max_entries, size_t max_bytes) {
    if (!cache || max_entries == 0 || max_bytes == 0 ||
        max_entries > SIZE_MAX / sizeof(cached_expert_t)) {
        return -1;
    }
    memset(cache, 0, sizeof(*cache));
    size_t pcap = 64u;
    while (pcap < max_entries * 4u) {
        if (pcap > SIZE_MAX / 2u) return -1;
        pcap *= 2u;
    }
    cache->entries    = calloc(max_entries, sizeof(cached_expert_t));
    cache->slot_index = malloc((size_t) QWEN4_EXPERT_KEY_SPACE * sizeof(int32_t));
    cache->ptr_keys   = calloc(pcap, sizeof(uintptr_t));
    cache->ptr_vals   = malloc(pcap * sizeof(int32_t));
    if (!cache->entries || !cache->slot_index || !cache->ptr_keys || !cache->ptr_vals) {
        expert_cache_cleanup(cache);
        return -1;
    }
    for (size_t i = 0; i < (size_t) QWEN4_EXPERT_KEY_SPACE; i++) cache->slot_index[i] = -1;
    for (size_t i = 0; i < pcap; i++) cache->ptr_vals[i] = -1;
    cache->ptr_cap   = pcap;
    cache->cold_head = -1;
    cache->cold_tail = -1;
    cache->hot_head  = -1;
    cache->hot_tail  = -1;
    cache->max_entries = max_entries;
    cache->max_bytes = max_bytes;
    const char *profile = getenv("QWEN4_EXPERT_COST_PROFILE");
    cache->measure_materialize = profile && strcmp(profile, "1") == 0;
    return 0;
}

static int validate_expert_request(int block_idx, int expert_id, int component,
                                   size_t source_size, uint32_t tensor_type,
                                   size_t *out_blocks, size_t *out_elems) {
    if (block_idx < 0 || block_idx >= QWEN4_N_BLOCKS) return -1;
    if (expert_id < 0 || expert_id >= QWEN4_N_EXPERTS) return -1;
    if (component < EXPERT_COMP_GATE || component > EXPERT_COMP_DOWN || source_size == 0) return -1;
    if (!ggml_is_q8k_type(tensor_type)) return -1;
    size_t one_block = ggml_weight_row_bytes(tensor_type, 256u);
    if (one_block == 0 || (source_size % one_block) != 0) return -1;
    *out_blocks = source_size / one_block;
    if (*out_blocks > SIZE_MAX / (256 * sizeof(float))) return -1;
    *out_elems = (*out_blocks) * 256;
    return 0;
}

size_t expert_cache_evict_lru(expert_cache_t *cache) {
    if (!cache || cache->num_cached == 0) return 0;

    int32_t v = -1;
    /* Pass 1: oldest unpinned cold entry in O(1) */
    for (int32_t cur = cache->cold_head; cur >= 0; cur = cache->entries[cur].lru_next) {
        if (cache->entries[cur].pin_count == 0) { v = cur; break; }
    }
    /* Pass 2: oldest unpinned hot entry in O(1) */
    if (v < 0) {
        for (int32_t cur = cache->hot_head; cur >= 0; cur = cache->entries[cur].lru_next) {
            if (cache->entries[cur].pin_count == 0) { v = cur; break; }
        }
    }
    if (v < 0) return 0; /* All entries currently pinned */

    size_t victim = (size_t) v;
    lru_unlink(cache, v);
    cached_expert_t *ve = &cache->entries[victim];
    if (cache->raw_profile_active && ve->borrowed) cache->raw_report.evictions++;
    int vkey = expert_cache_key(ve->block_idx, ve->expert_id, ve->component);
    cache->slot_index[vkey] = -1;
    ptr_map_del(cache, ve->data_ptr);

    if (!ve->borrowed) free(ve->data_ptr);
    if (cache->used_bytes >= ve->data_bytes) cache->used_bytes -= ve->data_bytes;
    else cache->used_bytes = 0;

    size_t last = cache->num_cached - 1u;
    if (victim != last) {
        cache->entries[victim] = cache->entries[last];
        lru_relocate(cache, (int32_t) last, (int32_t) victim);
        cached_expert_t *me = &cache->entries[victim];
        int mkey = expert_cache_key(me->block_idx, me->expert_id, me->component);
        cache->slot_index[mkey] = (int32_t) victim;
        ptr_map_put(cache, me->data_ptr, (int32_t) victim);
    }
    memset(&cache->entries[last], 0, sizeof(cached_expert_t));
    cache->num_cached--;
    cache->evictions++;
    return 1;
}

const float *expert_cache_acquire(expert_cache_t *cache, int block_idx, int expert_id,
                                  int component, const uint8_t *source_data,
                                  size_t source_size, uint32_t tensor_type) {
    size_t n_blocks = 0, n_elems = 0;
    if (!cache || !source_data || !cache->slot_index) return NULL;
    if (validate_expert_request(block_idx, expert_id, component, source_size,
                                tensor_type, &n_blocks, &n_elems) != 0) {
        return NULL;
    }
    size_t need_bytes = n_elems * sizeof(float);
    if (need_bytes > cache->max_bytes) return NULL;

    cache->access_counter++;
    const int key = expert_cache_key(block_idx, expert_id, component);
    const int32_t hit_idx = cache->slot_index[key];
    if (hit_idx >= 0) {
        cached_expert_t *e = &cache->entries[hit_idx];
        if (e->borrowed || e->tensor_type != tensor_type || e->num_elements != n_elems) return NULL;
        lru_unlink(cache, hit_idx);
        e->last_access = cache->access_counter;
        e->access_count++;
        if (e->access_count >= 2) e->is_hot = 1;
        e->pin_count++;
        lru_push_tail(cache, hit_idx);
        cache->cache_hits++;
        if (!e->borrowed) cache->materialized_hits++;
        return e->data_ptr;
    }

    cache->cache_misses++;
    while (cache->num_cached >= cache->max_entries ||
           cache->used_bytes + need_bytes > cache->max_bytes) {
        if (expert_cache_evict_lru(cache) == 0) return NULL;
    }

    float *buf = malloc(need_bytes);
    if (!buf) return NULL;

    struct timespec before, after;
    int timed = cache->measure_materialize && clock_gettime(CLOCK_MONOTONIC, &before) == 0;
    if (ggml_dequant_row_f32(tensor_type, source_data, buf, n_elems) != 0) {
        free(buf);
        return NULL;
    }
    if (timed && clock_gettime(CLOCK_MONOTONIC, &after) == 0) {
        double elapsed = (double)(after.tv_sec - before.tv_sec) * 1000.0 +
                         (double)(after.tv_nsec - before.tv_nsec) * 1e-6;
        if (elapsed >= 0.0) {
            cache->timed_materializations++;
            cache->materialize_ms += elapsed;
        }
    }

    cache->materializations++;
    cache->materialized_bytes += need_bytes;
    size_t idx = cache->num_cached;
    cached_expert_t *slot = &cache->entries[idx];
    memset(slot, 0, sizeof(*slot));
    slot->block_idx = block_idx;
    slot->expert_id = expert_id;
    slot->component = component;
    slot->tensor_type = tensor_type;
    slot->last_access = cache->access_counter;
    slot->access_count = 1;
    slot->is_hot = 0;     /* Admit cold; promoted to hot on second hit */
    slot->pin_count = 1;  /* Pinned until caller invokes expert_cache_release */
    slot->data_ptr = buf;
    slot->data_bytes = need_bytes;
    slot->num_elements = n_elems;
    slot->lru_prev = -1;
    slot->lru_next = -1;

    cache->slot_index[key] = (int32_t) idx;
    ptr_map_put(cache, buf, (int32_t) idx);
    cache->num_cached++;
    cache->used_bytes += need_bytes;
    lru_push_tail(cache, (int32_t) idx);
    return buf;
}

/* A raw hit must still name this exact immutable mapping. Size alone can
 * alias both a different GGUF span and an owned dequantized allocation. */
static int raw_binding_matches(const cached_expert_t *entry, const uint8_t *source,
                               size_t bytes, uint32_t type) {
    return entry->borrowed && entry->tensor_type == type && entry->data_bytes == bytes &&
           (const uint8_t *)entry->data_ptr == source;
}

const uint8_t *expert_cache_borrow_raw(const expert_cache_t *cache, int block_idx, int expert_id,
                                       int component, const uint8_t *source_data,
                                       size_t source_size, uint32_t tensor_type) {
    size_t n_blocks = 0, n_elems = 0;
    if (!cache || !source_data || !cache->slot_index || source_size > cache->max_bytes ||
        validate_expert_request(block_idx, expert_id, component, source_size, tensor_type,
                                &n_blocks, &n_elems) != 0) return NULL;
    int32_t idx = cache->slot_index[expert_cache_key(block_idx, expert_id, component)];
    if (idx >= 0 && !raw_binding_matches(&cache->entries[idx], source_data, source_size, tensor_type)) return NULL;
    return source_data;
}

const uint8_t *expert_cache_acquire_raw(expert_cache_t *cache, int block_idx, int expert_id,
                                        int component, const uint8_t *source_data,
                                        size_t source_size, uint32_t tensor_type) {
    size_t dummy_blocks = 0, dummy_elems = 0;
    if (!cache || !source_data || !cache->slot_index ||
        validate_expert_request(block_idx, expert_id, component,
                                source_size, tensor_type,
                                &dummy_blocks, &dummy_elems) != 0 ||
        source_size > cache->max_bytes) return NULL;
    cache->access_counter++;
    const int key = expert_cache_key(block_idx, expert_id, component);
    const int32_t hit_idx = cache->slot_index[key];
    if (hit_idx >= 0) {
        cached_expert_t *e = &cache->entries[hit_idx];
        if (!raw_binding_matches(e, source_data, source_size, tensor_type)) return NULL;
        lru_unlink(cache, hit_idx);
        e->last_access = cache->access_counter;
        e->access_count++;
        e->pin_count++;
        if (e->access_count >= 2) e->is_hot = 1;
        lru_push_tail(cache, hit_idx);
        cache->cache_hits++;
        if (cache->raw_profile_active) {
            cache->raw_report.hits++;
            if (!cache->raw_profile_scan) e->raw_decode_seen = 1;
        }
        return (const uint8_t *) e->data_ptr;
    }

    cache->cache_misses++;
    if (cache->raw_profile_active) cache->raw_report.misses++;
    while (cache->num_cached >= cache->max_entries || cache->used_bytes + source_size > cache->max_bytes) {
        if (expert_cache_evict_lru(cache) == 0) return NULL;
    }
    uint8_t *buf = (uint8_t *) source_data;
    size_t idx = cache->num_cached;
    cached_expert_t *e = &cache->entries[idx];
    memset(e, 0, sizeof(*e));
    e->block_idx = block_idx; e->expert_id = expert_id; e->component = component;
    e->tensor_type = tensor_type; e->last_access = cache->access_counter;
    e->access_count = 1; e->pin_count = 1; e->data_ptr = (float *) buf;
    e->data_bytes = source_size; e->num_elements = source_size; e->borrowed = 1;
    e->lru_prev = -1; e->lru_next = -1;
    if (cache->raw_profile_active) {
        cache->raw_report.admissions++;
        if (!cache->raw_profile_scan) e->raw_decode_seen = 1;
    }

    cache->slot_index[key] = (int32_t) idx;
    ptr_map_put(cache, buf, (int32_t) idx);
    cache->num_cached++;
    cache->used_bytes += source_size;
    lru_push_tail(cache, (int32_t) idx);
    return buf;
}

const uint8_t *expert_cache_acquire_raw_mode(expert_cache_t *cache, int bypass,
                                            int block_idx, int expert_id, int component,
                                            const uint8_t *source_data, size_t source_size,
                                            uint32_t tensor_type) {
    if (!bypass) return expert_cache_acquire_raw(cache, block_idx, expert_id, component,
                                                source_data, source_size, tensor_type);
    const uint8_t *ptr = expert_cache_borrow_raw(cache, block_idx, expert_id, component,
                                                 source_data, source_size, tensor_type);
    if (ptr && cache->raw_profile_active) cache->raw_report.bypasses++;
    return ptr;
}

int expert_raw_profile_begin(expert_cache_t *cache, int scan) {
    if (!cache || !cache->slot_index || cache->raw_profile_active || (scan != 0 && scan != 1)) return -1;
    memset(&cache->raw_report, 0, sizeof(cache->raw_report));
    cache->raw_report.entries_before = cache->num_cached;
    cache->raw_report.logical_bytes_before = cache->used_bytes;
    cache->raw_profile_scan = scan;
    cache->raw_profile_active = 1;
    if (scan) for (size_t i = 0; i < cache->num_cached; i++) {
        cached_expert_t *e = &cache->entries[i];
        e->raw_guard = e->borrowed && e->is_hot && e->raw_decode_seen;
        cache->raw_report.protected_before += e->raw_guard;
    }
    return 0;
}

int expert_raw_profile_end(expert_cache_t *cache, expert_raw_report *report) {
    if (!cache || !report || !cache->raw_profile_active) return -1;
    cache->raw_report.entries_after = cache->num_cached;
    cache->raw_report.logical_bytes_after = cache->used_bytes;
    if (cache->raw_profile_scan) for (size_t i = 0; i < cache->num_cached; i++) {
        cached_expert_t *e = &cache->entries[i];
        cache->raw_report.protected_after += e->raw_guard;
        e->raw_guard = 0;
    }
    *report = cache->raw_report;
    cache->raw_profile_active = 0;
    return 0;
}

int expert_cache_release_key(expert_cache_t *cache, int block_idx, int expert_id, int component) {
    if (!cache || !cache->slot_index || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS ||
        expert_id < 0 || expert_id >= QWEN4_N_EXPERTS || component < 0 || component >= 3) {
        return -1;
    }
    int32_t idx = cache->slot_index[expert_cache_key(block_idx, expert_id, component)];
    if (idx < 0 || (size_t) idx >= cache->num_cached || cache->entries[idx].pin_count <= 0)
        return -1;
    cache->entries[idx].pin_count--;
    return 0;
}

int expert_cache_release(expert_cache_t *cache, const void *data_ptr) {
    if (!cache || !data_ptr) return -1;
    int32_t idx = ptr_map_get(cache, data_ptr);
    if (idx < 0 || (size_t) idx >= cache->num_cached ||
        (const void *) cache->entries[idx].data_ptr != data_ptr ||
        cache->entries[idx].pin_count <= 0) {
        return -1;
    }
    cache->entries[idx].pin_count--;
    return 0;
}

void expert_cache_print_stats(const expert_cache_t *cache) {
    if (!cache) return;
    uint64_t total = cache->cache_hits + cache->cache_misses;
    double rate = total > 0 ? 100.0 * (double) cache->cache_hits / (double) total : 0.0;
    fprintf(stderr, "expert_cache: %zu/%zu entries, %zu/%zu MiB, hits=%llu misses=%llu evictions=%llu (%.1f%%)\n",
            cache->num_cached, cache->max_entries,
            cache->used_bytes / (1024 * 1024), cache->max_bytes / (1024 * 1024),
            (unsigned long long) cache->cache_hits,
            (unsigned long long) cache->cache_misses,
            (unsigned long long) cache->evictions, rate);
    fprintf(stderr, "expert_cache: owned_dequant_calls=%llu owned_dequant_bytes=%llu owned_dequant_hits=%llu (raw hits are metadata only)\n",
            (unsigned long long) cache->materializations,
            (unsigned long long) cache->materialized_bytes,
            (unsigned long long) cache->materialized_hits);
    if (cache->measure_materialize)
        fprintf(stderr, "expert_cache: timed_owned_dequant_calls=%llu elapsed_ms=%.6f (not raw I/O)\n",
                (unsigned long long) cache->timed_materializations, cache->materialize_ms);
}

void expert_cache_cleanup(expert_cache_t *cache) {
    if (!cache) return;
    if (cache->entries) {
        for (size_t i = 0; i < cache->num_cached; i++) {
            if (!cache->entries[i].borrowed) free(cache->entries[i].data_ptr);
        }
    }
    free(cache->entries);
    free(cache->slot_index);
    free(cache->ptr_keys);
    free(cache->ptr_vals);
    memset(cache, 0, sizeof(*cache));
}

/* Opt-in owned dequant cost-aware admission policy (#4); separate from raw pointers. */
struct expert_cost_history {
    const uint8_t *source;
    size_t source_size;
    uint32_t tensor_type;
    uint32_t uses;
};

static uint64_t expert_cost_now(void *ctx) {
    struct timespec ts;
    (void) ctx;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0 || ts.tv_sec < 0 ||
        (uint64_t) ts.tv_sec > (UINT64_MAX - (uint64_t) ts.tv_nsec) / 1000000000ull)
        return 0;
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

int expert_cost_init(expert_cost_policy *p, expert_cache_t *cache,
                     uint64_t min_materialize_ns, uint32_t min_uses,
                     expert_cost_clock_fn clock, void *clock_ctx) {
    if (!p || !cache || !cache->slot_index || cache->num_cached || min_uses < 2) return -1;
    memset(p, 0, sizeof(*p));
    p->history = calloc(QWEN4_EXPERT_KEY_SPACE, sizeof(*p->history));
    if (!p->history) return -1;
    p->cache = cache;
    p->min_materialize_ns = min_materialize_ns;
    p->min_uses = min_uses;
    p->clock = clock ? clock : expert_cost_now;
    p->clock_ctx = clock_ctx;
    return 0;
}

int expert_cost_acquire(expert_cost_policy *p, int block_idx, int expert_id,
                        int component, const uint8_t *source, size_t source_size,
                        uint32_t tensor_type, int scan, expert_cost_result *result) {
    size_t blocks = 0, elems = 0;
    if (!p || !p->cache || !p->history || !result || result->data || !source ||
        (scan != 0 && scan != 1) ||
        validate_expert_request(block_idx, expert_id, component, source_size,
                                tensor_type, &blocks, &elems)) return -1;
    expert_cache_t *cache = p->cache;
    int key = expert_cache_key(block_idx, expert_id, component);
    expert_cost_history *h = &p->history[key];
    if (h->uses && (h->source != source || h->source_size != source_size ||
                    h->tensor_type != tensor_type)) return -1;
    int32_t idx = cache->slot_index[key];
    if (idx >= 0) {
        cached_expert_t *e = &cache->entries[idx];
        if (e->borrowed || e->tensor_type != tensor_type || e->num_elements != elems) return -1;
        if (!scan) {
            const float *ptr = expert_cache_acquire(cache, block_idx, expert_id, component,
                                                    source, source_size, tensor_type);
            if (!ptr) return -1;
            result->data = ptr; result->cached = 1; p->hits++;
            return 0;
        }
    }
    size_t bytes = elems * sizeof(float);
    uint64_t start = p->clock(p->clock_ctx);
    float *buf = malloc(bytes);
    if (!buf) return -1;
    if (ggml_dequant_row_f32(tensor_type, source, buf, elems) != 0) {
        free(buf); return -1;
    }
    uint64_t end = p->clock(p->clock_ctx);
    int valid_time = start != 0 && end >= start;
    uint64_t cost = valid_time ? end - start : 0;
    p->materializations++;
    p->materialize_ns = UINT64_MAX - p->materialize_ns < cost ? UINT64_MAX : p->materialize_ns + cost;
    cache->materializations++;
    cache->materialized_bytes += bytes;
    if (cache->measure_materialize && valid_time) {
        cache->timed_materializations++;
        cache->materialize_ms += (double) cost * 1e-6;
    }
    if (!scan) {
        if (!h->uses) { h->source = source; h->source_size = source_size; h->tensor_type = tensor_type; }
        if (h->uses < UINT32_MAX) h->uses++;
    }
    /* Preflight capacity before evicting: a fully pinned cache returns a
     * transient and never partially evicts resident entries on failure. */
    int admit = !scan && valid_time && cost >= p->min_materialize_ns &&
                h->uses >= p->min_uses && bytes <= cache->max_bytes;
    if (admit) {
        size_t freeable = 0, slots = 0;
        for (size_t i = 0; i < cache->num_cached; i++) {
            cached_expert_t *e = &cache->entries[i];
            if (!e->pin_count) { freeable += e->data_bytes; slots++; }
        }
        if ((cache->num_cached >= cache->max_entries && slots == 0) ||
            bytes > cache->max_bytes - (cache->used_bytes - freeable)) admit = 0;
    }
    if (admit) {
        while (cache->num_cached >= cache->max_entries ||
               bytes > cache->max_bytes - cache->used_bytes) {
            if (!expert_cache_evict_lru(cache)) { free(buf); return -1; }
        }
        idx = (int32_t) cache->num_cached;
        cached_expert_t *e = &cache->entries[idx];
        memset(e, 0, sizeof(*e));
        e->block_idx = block_idx; e->expert_id = expert_id; e->component = component;
        e->tensor_type = tensor_type; e->last_access = ++cache->access_counter;
        e->access_count = 1; e->pin_count = 1; e->data_ptr = buf;
        e->data_bytes = bytes; e->num_elements = elems;
        e->lru_prev = e->lru_next = -1;
        cache->slot_index[key] = idx;
        ptr_map_put(cache, buf, idx);
        cache->num_cached++; cache->used_bytes += bytes;
        lru_push_tail(cache, idx);
        result->cached = 1; p->admissions++;
    } else {
        result->cached = 0; p->transients++;
    }
    result->data = buf;
    return 0;
}

int expert_cost_release(expert_cost_policy *p, expert_cost_result *result) {
    if (!p || !p->cache || !result || !result->data) return -1;
    if (result->cached) {
        if (expert_cache_release(p->cache, result->data)) return -1;
    } else free((void *) result->data);
    result->data = NULL; result->cached = 0;
    return 0;
}

void expert_cost_cleanup(expert_cost_policy *p) {
    if (!p) return;
    free(p->history);
    memset(p, 0, sizeof(*p));
}
