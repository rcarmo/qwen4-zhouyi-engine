#pragma once

#include "xe_backend.h"
static size_t xe_dense_min_rows(void) {
    const char *s = getenv("QWEN4_XE_DENSE_MIN_ROWS");
    if (!s || !*s) return 128u;
    long v = strtol(s, NULL, 10);
    if (v <= 0) return SIZE_MAX;
    return v < 4 ? 4u : (size_t) v;
}

static size_t xe_dense_pct(const char *env_name, size_t def_pct) {
    const char *s = getenv(env_name);
    if (!s || !*s) return def_pct;
    long v = strtol(s, NULL, 10);
    if (v <= 0) return 0u;
    if (v >= 100) return 100u;
    return (size_t) v;
}

typedef struct {
    const float   *a_f32;
    const uint8_t *w_q8;
    float         *c;
    size_t         m, n, k, col_beg;
} xe_q8_ncol_job;

static int xe_q8_ncol_cb(void *opaque) {
    xe_q8_ncol_job *j = (xe_q8_ncol_job *) opaque;
    if (j->col_beg >= j->n) return 0;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->w_q8, j->c, j->m, j->n, j->k, j->col_beg, j->n);
}

static int run_xe_coop_q8_0_f32(const float *in_mat, const uint8_t *w_q8, float *out_mat,
                                size_t M, size_t N, size_t K,
                                const char *pct_env, size_t def_pct) {
    if (!qwen4_xe_is_enabled() || M < xe_dense_min_rows() || (N & 3u) != 0 || (K & 63u) != 0)
        return 1;
    const size_t eff_def = (M >= 384u) ? 16u : (def_pct > 22u ? 22u : def_pct);
    const size_t pct = xe_dense_pct(pct_env, eff_def);
    if (pct == 0u) return 1;

    /* Hybrid L3-aware split: `xe_dense_q8_0_f32_*_coop` packs ONLY Iris Xe's rows via AVX2
     * before `vkQueueSubmit` so GPU launches immediately while CPU quantises & computes its slab! */
    if (M <= 256u) {
        size_t xe_n = (pct >= 100u) ? N : (((N * pct / 100u + 3u) / 4u) * 4u);
        if (xe_n < 64u || xe_n > N) xe_n = N;
        xe_q8_ncol_job tail = {
            .a_f32 = in_mat, .w_q8 = w_q8, .c = out_mat,
            .m = M, .n = N, .k = K, .col_beg = xe_n,
        };
        return qwen4_xe_dense_q8_0_f32_ncol_coop(in_mat, w_q8, out_mat, M, xe_n, N, K,
                                                 xe_n < N ? xe_q8_ncol_cb : NULL, &tail);
    }
    size_t xe_m = (pct >= 100u) ? M : (((M * pct / 100u + 3u) / 4u) * 4u);
    if (xe_m < 4u || xe_m > M) xe_m = M;
    xe_q8_ncol_job rtail = {
        .a_f32 = in_mat + xe_m * K, .w_q8 = w_q8, .c = out_mat + xe_m * N,
        .m = M - xe_m, .n = N, .k = K, .col_beg = 0u,
    };
    return qwen4_xe_dense_q8_0_f32_coop(in_mat, w_q8, out_mat, xe_m, N, K,
                                        rtail.m > 0 ? xe_q8_ncol_cb : NULL, &rtail);
}

typedef struct {
    const float    *input;
    const uint16_t *ba_weight;
    const uint8_t  *owned_ba_q8;
    const uint8_t  *qkv_weight;
    float          *ba_out;
    float          *qkv_out;
    size_t          seq_len;
    size_t          xe_m;
    size_t          xe_n;
} xe_ssm_qkv_job;

static int xe_ssm_qkv_cb(void *opaque) {
    xe_ssm_qkv_job *j = (xe_ssm_qkv_job *) opaque;
    const size_t rb = (2048u / 32u) * 34u;
    int claimed = 0;
    uint8_t *in_q8 = layers_acquire_tmp_ws(j->seq_len * rb, &claimed);
    if (!in_q8) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && j->seq_len >= 16u)
#endif
    for (size_t r = 0; r < j->seq_len; r++) {
        q8_0_quant_row(j->input + r * 2048u, in_q8 + r * rb, 2048u);
    }
    int rc = 0;
    if (j->owned_ba_q8) {
        if (matmul_q8_0_prequant_cpu(in_q8, j->owned_ba_q8, j->ba_out, j->seq_len, 64u, 2048u) != 0)
            rc = -1;
    } else {
        if (matmul_bf16_f32(j->input, j->ba_weight, j->ba_out, j->seq_len, 64u, 2048u) != 0)
            rc = -1;
    }
    if (rc == 0) {
        if (j->xe_m > 0u) {
            if (j->xe_m < j->seq_len &&
                matmul_q8_0_prequant_cpu(in_q8 + j->xe_m * rb, j->qkv_weight,
                                         j->qkv_out + j->xe_m * 12288u,
                                         j->seq_len - j->xe_m, 12288u, 2048u) != 0)
                rc = -1;
        } else if (j->xe_n < 12288u) {
            if (matmul_q8_0_prequant_cols_cpu(in_q8, j->qkv_weight + j->xe_n * rb,
                                              j->qkv_out + j->xe_n, j->seq_len,
                                              12288u - j->xe_n, 12288u, 2048u) != 0)
                rc = -1;
        }
    }
    layers_release_tmp_ws(in_q8, claimed);
    return rc;
}

typedef struct {
    const float    *input;
    const uint8_t  *in_q8;
    const uint8_t  *k_weight;
    const uint8_t  *v_weight;
    const uint8_t  *q_weight;
    const uint16_t *idx_q_proj;
    const uint16_t *idx_k_proj;
    const uint8_t  *owned_idx_q_q8;
    const uint8_t  *owned_idx_k_q8;
    float          *knew;
    float          *vnew;
    float          *iq;
    float          *ik;
    float          *qfull;
    size_t          seq_len;
    size_t          qn;
    size_t          xe_m;
    size_t          xe_n;
} xe_qsa_proj_job;

static int xe_qsa_proj_cb(void *opaque) {
    xe_qsa_proj_job *j = (xe_qsa_proj_job *) opaque;
    const size_t q8_row = (2048u / 32u) * 34u;
    if (j->owned_idx_q_q8 && j->owned_idx_k_q8) {
        const uint8_t *b_list[4] = {
            j->k_weight, j->v_weight, j->owned_idx_q_q8, j->owned_idx_k_q8
        };
        const size_t n_list[4] = { 512u, 512u, 512u, QWEN4_INDEXER_DIM };
        float *c_list[4] = { j->knew, j->vnew, j->iq, j->ik };
        if (matmul_multi_q8_0_prequant_cpu(j->in_q8, 4u, b_list, n_list, c_list,
                                           j->seq_len, 2048u) != 0)
            return -1;
    } else {
        if (matmul_q8_0_prequant_cpu(j->in_q8, j->k_weight, j->knew, j->seq_len, 512u, 2048u) != 0 ||
            matmul_q8_0_prequant_cpu(j->in_q8, j->v_weight, j->vnew, j->seq_len, 512u, 2048u) != 0 ||
            matmul_bf16_f32(j->input, j->idx_q_proj, j->iq, j->seq_len, 512u, 2048u) != 0 ||
            matmul_bf16_f32(j->input, j->idx_k_proj, j->ik, j->seq_len, QWEN4_INDEXER_DIM, 2048u) != 0) {
            return -1;
        }
    }
    if (j->xe_m > 0u) {
        if (j->xe_m < j->seq_len &&
            matmul_q8_0_prequant_cpu(j->in_q8 + j->xe_m * q8_row, j->q_weight,
                                     j->qfull + j->xe_m * j->qn,
                                     j->seq_len - j->xe_m, j->qn, 2048u) != 0)
            return -1;
    } else if (j->xe_n < j->qn) {
        if (matmul_q8_0_prequant_cols_cpu(j->in_q8, j->q_weight + j->xe_n * q8_row,
                                          j->qfull + j->xe_n, j->seq_len,
                                          j->qn - j->xe_n, j->qn, 2048u) != 0)
            return -1;
    }
    return 0;
}
static inline int gpu_hc(const float *x, const void *w, float *y, size_t M, size_t N, size_t K) {
        if ((N & 3u) == 0 && N >= 576u && K >= 2048u) {
            int xrc = run_xe_coop_q8_0_f32(x, (const uint8_t *) w, y, M, N, K,
                                           "QWEN4_XE_HC_PCT", 50u);
            if (xrc <= 0) return xrc;
        }
    return 1;
}

static inline int gpu_out(const float *in_mat, const uint8_t *w_q8, float *out_mat, size_t M, size_t N, size_t K) {
        int xrc = run_xe_coop_q8_0_f32(in_mat, w_q8, out_mat, M, N, K,
                                       "QWEN4_XE_OUT_PCT", 45u);
        if (xrc <= 0) return xrc;
    return 1;
}

static inline int gpu_ssm(ssm_ctx *ctx, const float *input, float *ba, float *qkvz, int seq_len) {
    if (qwen4_xe_is_enabled() && (size_t) seq_len >= xe_dense_min_rows()) {
        const size_t def_p = (size_t) seq_len >= 384u ? 16u : 22u;
        const size_t pct = xe_dense_pct("QWEN4_XE_DENSE_PCT", def_p);
        if (pct > 0u) {
            if ((size_t) seq_len <= 256u) {
                size_t xe_n = (pct >= 100u) ? 12288u : (((12288u * pct / 100u + 3u) / 4u) * 4u);
                if (xe_n < 64u || xe_n > 12288u) xe_n = 12288u;
                xe_ssm_qkv_job job = {
                    .input = input,
                    .ba_weight = (const uint16_t *) ctx->beta_alpha_weight,
                    .owned_ba_q8 = ctx->owned_ba_q8,
                    .qkv_weight = (const uint8_t *) ctx->qkv_gate_weight,
                    .ba_out = ba, .qkv_out = qkvz, .seq_len = (size_t) seq_len,
                    .xe_m = 0u, .xe_n = xe_n,
                };
                if (qwen4_xe_dense_q8_0_f32_ncol_coop(input, (const uint8_t *) ctx->qkv_gate_weight,
                                                      qkvz, (size_t) seq_len, xe_n, 12288u, 2048u,
                                                      xe_ssm_qkv_cb, &job) == 0)
                    return 1;
            } else {
                size_t xe_m = (pct >= 100u) ? (size_t) seq_len
                            : ((((size_t) seq_len * pct / 100u + 3u) / 4u) * 4u);
                if (xe_m < 4u || xe_m > (size_t) seq_len) xe_m = (size_t) seq_len;
                xe_ssm_qkv_job job = {
                    .input = input,
                    .ba_weight = (const uint16_t *) ctx->beta_alpha_weight,
                    .owned_ba_q8 = ctx->owned_ba_q8,
                    .qkv_weight = (const uint8_t *) ctx->qkv_gate_weight,
                    .ba_out = ba, .qkv_out = qkvz, .seq_len = (size_t) seq_len,
                    .xe_m = xe_m, .xe_n = 0u,
                };
                if (qwen4_xe_dense_q8_0_f32_coop(input, (const uint8_t *) ctx->qkv_gate_weight,
                                                 qkvz, xe_m, 12288u, 2048u,
                                                 xe_ssm_qkv_cb, &job) == 0)
                    return 1;
            }
        }
    }
    return 0;
}

static inline int gpu_qsa(attention_ctx *ctx, const float *input, const uint8_t *in_q8, float *qfull, float *knew, float *vnew, float *iq, float *ik, int seq_len, size_t qn) {
    if (qwen4_xe_is_enabled() && (size_t) seq_len >= xe_dense_min_rows()) {
        const size_t def_qp = (size_t) seq_len >= 384u ? 20u : 26u;
        const size_t pct = xe_dense_pct("QWEN4_XE_QSA_PCT", def_qp);
        if (pct > 0u) {
            if ((size_t) seq_len <= 256u) {
                size_t xe_n = (pct >= 100u) ? qn : (((qn * pct / 100u + 3u) / 4u) * 4u);
                if (xe_n < 64u || xe_n > qn) xe_n = qn;
                xe_qsa_proj_job job = {
                    .input = input, .in_q8 = in_q8,
                    .k_weight = (const uint8_t *) ctx->k_weight,
                    .v_weight = (const uint8_t *) ctx->v_weight,
                    .q_weight = (const uint8_t *) ctx->q_weight,
                    .idx_q_proj = (const uint16_t *) ctx->idx_q_proj,
                    .idx_k_proj = (const uint16_t *) ctx->idx_k_proj,
                    .owned_idx_q_q8 = ctx->owned_idx_q_q8,
                    .owned_idx_k_q8 = ctx->owned_idx_k_q8,
                    .knew = knew, .vnew = vnew, .iq = iq, .ik = ik, .qfull = qfull,
                    .seq_len = (size_t) seq_len, .qn = qn, .xe_m = 0u, .xe_n = xe_n,
                };
                if (qwen4_xe_dense_q8_0_ncol_coop(in_q8, (const uint8_t *) ctx->q_weight,
                                                  qfull, (size_t) seq_len, xe_n, qn, 2048u,
                                                  xe_qsa_proj_cb, &job) == 0)
                    return 1;
            } else {
                size_t xe_m = (pct >= 100u) ? (size_t) seq_len
                            : ((((size_t) seq_len * pct / 100u + 3u) / 4u) * 4u);
                if (xe_m < 4u || xe_m > (size_t) seq_len) xe_m = (size_t) seq_len;
                xe_qsa_proj_job job = {
                    .input = input, .in_q8 = in_q8,
                    .k_weight = (const uint8_t *) ctx->k_weight,
                    .v_weight = (const uint8_t *) ctx->v_weight,
                    .q_weight = (const uint8_t *) ctx->q_weight,
                    .idx_q_proj = (const uint16_t *) ctx->idx_q_proj,
                    .idx_k_proj = (const uint16_t *) ctx->idx_k_proj,
                    .owned_idx_q_q8 = ctx->owned_idx_q_q8,
                    .owned_idx_k_q8 = ctx->owned_idx_k_q8,
                    .knew = knew, .vnew = vnew, .iq = iq, .ik = ik, .qfull = qfull,
                    .seq_len = (size_t) seq_len, .qn = qn, .xe_m = xe_m, .xe_n = 0u,
                };
                if (qwen4_xe_dense_q8_0_coop(in_q8, (const uint8_t *) ctx->q_weight,
                                             qfull, xe_m, qn, 2048u,
                                             xe_qsa_proj_cb, &job) == 0)
                    return 1;
            }
        }
    }
    return 0;
}

static inline int gpu_wants_dense(size_t rows) {
    return qwen4_xe_is_enabled() && rows >= xe_dense_min_rows();
}
