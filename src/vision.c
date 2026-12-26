#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vision.h"
#include "npu_prefill.h"
#include "quant.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#include "quant_sve.h"
#endif
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STBI_MAX_DIMENSIONS 32768
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_THREAD_LOCALS
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

static inline float gelu_tanh_f32(float x) {
    const float c_a = 0.044715f;
    const float s2p = 0.79788456080286535588f; /* sqrt(2 / pi) */
    return 0.5f * x * (1.0f + tanhf(s2p * x * (1.0f + c_a * x * x)));
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
static inline __m256 vis_exp256_ps(__m256 x) {
    const __m256 x_hi  = _mm256_set1_ps(88.3762626647949f);
    const __m256 x_lo  = _mm256_set1_ps(-87.336544750402f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1    = _mm256_set1_ps(0.693359375f);
    const __m256 c2    = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p5    = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p4    = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p3    = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p2    = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p1    = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p0    = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one   = _mm256_set1_ps(1.0f);
    __m256 orig = x;
    x = _mm256_min_ps(_mm256_max_ps(x, x_lo), x_hi);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, c2, _mm256_fnmadd_ps(fx, c1, x));
    __m256 y = _mm256_fmadd_ps(p5, r, p4);
    y = _mm256_fmadd_ps(y, r, p3);
    y = _mm256_fmadd_ps(y, r, p2);
    y = _mm256_fmadd_ps(y, r, p1);
    y = _mm256_fmadd_ps(y, r, p0);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, one));
    __m256i emm0 = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f));
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23)));
    return _mm256_andnot_ps(_mm256_cmp_ps(orig, x_lo, _CMP_LT_OQ), y);
}

static inline float hsum256_ps(__m256 v) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}
#endif

static void gelu_tanh_inplace(float *buf, size_t n) {
    const size_t n_blk = (n + 255u) / 256u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n >= 4096u)
#endif
    {
        size_t b_beg = 0, b_end = n_blk;
#ifdef _OPENMP
        qwen4_omp_range(n_blk, omp_get_thread_num(), omp_get_num_threads(), &b_beg, &b_end);
#endif
        for (size_t blk = b_beg; blk < b_end; blk++) {
            size_t i = blk * 256u;
            size_t end = (i + 256u <= n) ? (i + 256u) : n;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
            const __m256 vc_a  = _mm256_set1_ps(0.044715f);
            const __m256 vs2p2 = _mm256_set1_ps(-1.59576912160573071176f);
            const __m256 vone  = _mm256_set1_ps(1.0f);
            for (; i + 8u <= end; i += 8u) {
                __m256 vx = _mm256_loadu_ps(buf + i);
                __m256 x2 = _mm256_mul_ps(vx, vx);
                __m256 u2 = _mm256_mul_ps(vs2p2, _mm256_mul_ps(vx, _mm256_fmadd_ps(vc_a, x2, vone)));
                _mm256_storeu_ps(buf + i, _mm256_div_ps(vx, _mm256_add_ps(vone, vis_exp256_ps(u2))));
            }
#elif defined(__aarch64__)
            const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
            const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
            const float32x4_t vone  = vdupq_n_f32(1.0f);
            for (; i + 4u <= end; i += 4u) {
                float32x4_t vx = vld1q_f32(buf + i);
                float32x4_t x2 = vmulq_f32(vx, vx);
                float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
                vst1q_f32(buf + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
            }
#endif
            for (; i < end; i++) buf[i] = gelu_tanh_f32(buf[i]);
        }
    }
}

static void layernorm_rows(const float *src, float *dst,
                           const float *w, const float *b,
                           size_t n_rows, size_t dim, float eps) {
    if (dim == 0) return;
    const float inv_dim = 1.0f / (float) dim;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 8u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        for (size_t r = r_beg; r < r_end; r++) {
            const float *x = src + r * dim;
            float *y = dst + r * dim;
            double mean = 0.0;
            for (size_t i = 0; i < dim; i++) mean += (double) x[i];
            mean *= (double) inv_dim;
            double var = 0.0;
            for (size_t i = 0; i < dim; i++) {
                double d = (double) x[i] - mean;
                var += d * d;
            }
            float inv_std = 1.0f / sqrtf((float)(var * (double) inv_dim) + eps);
            float mf = (float) mean;
            for (size_t i = 0; i < dim; i++) {
                float v = (x[i] - mf) * inv_std;
                if (w) v *= w[i];
                if (b) v += b[i];
                y[i] = v;
            }
        }
    }
}

/* Fused single-pass LayerNorm + immediate L1 Q8_0 quantisation (saves full DRAM write+read). */
static void layernorm_to_q8_rows(const float *src, const float *w, const float *b,
                                 uint8_t *dst_q8, size_t n_rows, size_t dim, float eps) {
    const float inv_dim = 1.0f / (float) dim;
    const size_t q8_row = (dim / 32u) * 34u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 4u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        float row_l1[4608];
        for (size_t r = r_beg; r < r_end; r++) {
            const float *x = src + r * dim;
            double mean = 0.0;
            for (size_t i = 0; i < dim; i++) mean += (double) x[i];
            mean *= (double) inv_dim;
            double var = 0.0;
            for (size_t i = 0; i < dim; i++) {
                double d = (double) x[i] - mean;
                var += d * d;
            }
            float inv_std = 1.0f / sqrtf((float)(var * (double) inv_dim) + eps);
            float mf = (float) mean;
            for (size_t i = 0; i < dim; i++) {
                row_l1[i] = (x[i] - mf) * inv_std * w[i] + b[i];
            }
            q8_0_quant_row(row_l1, dst_q8 + r * q8_row, dim);
        }
    }
}

/* Fused Bias + AVX2 GELU + optional zero-pad + L1 Q8_0 quantisation in a single pass. */
static void bias_gelu_to_q8_padded_rows(const float *src, const float *bias,
                                        uint8_t *dst_q8, size_t n_rows,
                                        size_t k_src, size_t k_pad) {
    const size_t q8_row = (k_pad / 32u) * 34u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 4u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        float row_l1[4608];
        for (size_t r = r_beg; r < r_end; r++) {
            const float *x = src + r * k_src;
            size_t i = 0;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
            const __m256 vc_a  = _mm256_set1_ps(0.044715f);
            const __m256 vs2p2 = _mm256_set1_ps(-1.59576912160573071176f);
            const __m256 vone  = _mm256_set1_ps(1.0f);
            for (; i + 8u <= k_src; i += 8u) {
                __m256 vx = _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(bias + i));
                __m256 x2 = _mm256_mul_ps(vx, vx);
                __m256 u2 = _mm256_mul_ps(vs2p2, _mm256_mul_ps(vx, _mm256_fmadd_ps(vc_a, x2, vone)));
                _mm256_storeu_ps(row_l1 + i, _mm256_div_ps(vx, _mm256_add_ps(vone, vis_exp256_ps(u2))));
            }
#elif defined(__aarch64__)
            const float32x4_t vc_a  = vdupq_n_f32(0.044715f);
            const float32x4_t vs2p2 = vdupq_n_f32(-1.59576912160573071176f);
            const float32x4_t vone  = vdupq_n_f32(1.0f);
            for (; i + 4u <= k_src; i += 4u) {
                float32x4_t vx = vaddq_f32(vld1q_f32(x + i), vld1q_f32(bias + i));
                float32x4_t x2 = vmulq_f32(vx, vx);
                float32x4_t u2 = vmulq_f32(vs2p2, vmulq_f32(vx, vfmaq_f32(vone, vc_a, x2)));
                vst1q_f32(row_l1 + i, vdivq_f32(vx, vaddq_f32(vone, cix_exp_ps_neon(u2))));
            }
#endif
            for (; i < k_src; i++) row_l1[i] = gelu_tanh_f32(x[i] + bias[i]);
            for (; i < k_pad; i++) row_l1[i] = 0.0f;
            q8_0_quant_row(row_l1, dst_q8 + r * q8_row, k_pad);
        }
    }
}

static void quant_f32_to_q8_rows(const float *src, uint8_t *dst_q8, size_t n_rows, size_t dim) {
    const size_t q8_row = (dim / 32u) * 34u;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 8u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        for (size_t r = r_beg; r < r_end; r++) {
            q8_0_quant_row(src + r * dim, dst_q8 + r * q8_row, dim);
        }
    }
}

static void add_bias_rows(float *mat, const float *bias, size_t n_rows, size_t dim) {
    if (!bias) return;
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 8u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        for (size_t r = r_beg; r < r_end; r++) {
            float *row = mat + r * dim;
            for (size_t i = 0; i < dim; i++) row[i] += bias[i];
        }
    }
}

static void add_bias_residual_rows(float *hidden, const float *cur, const float *bias,
                                   size_t n_rows, size_t dim) {
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_rows >= 8u)
#endif
    {
        size_t r_beg = 0, r_end = n_rows;
#ifdef _OPENMP
        qwen4_omp_range(n_rows, omp_get_thread_num(), omp_get_num_threads(), &r_beg, &r_end);
#endif
        for (size_t r = r_beg; r < r_end; r++) {
            float *h = hidden + r * dim;
            const float *c = cur + r * dim;
            for (size_t i = 0; i < dim; i++) h[i] += c[i] + bias[i];
        }
    }
}

#if defined(QWEN4_HAVE_XE)
typedef struct {
    const uint8_t *aq8;
    const uint8_t *bq8;
    float         *c;
    size_t         m, n_total, k, xe_n;
} vis_xe_ncol_job;

static int vis_xe_ncol_cpu_cb(void *opaque) {
    vis_xe_ncol_job *j = (vis_xe_ncol_job *) opaque;
    if (j->xe_n >= j->n_total) return 0;
    const size_t q8_row = (j->k / 32u) * 34u;
    return matmul_q8_0_prequant_cols_cpu(j->aq8, j->bq8 + j->xe_n * q8_row,
                                         j->c + j->xe_n, j->m, j->n_total - j->xe_n,
                                         j->n_total, j->k);
}
#endif

/* Cooperative Iris Xe + 12-core CPU prequantised Q8_0 GEMM (reads each weight byte ONCE!). */
static int vis_q8_prequant_gemm(const uint8_t *aq8, const uint8_t *w_q8,
                                float *C, size_t M, size_t N, size_t K) {
#if defined(QWEN4_HAVE_XE)
    if (qwen4_xe_is_enabled() && M >= 64u && N >= 256u && (N & 3u) == 0u && (K & 63u) == 0u) {
        size_t pct = 40u; /* Measured minimum (2,633 ms vs 5,688 ms baseline) on 4P+8E + Iris Xe */
        const char *ep = getenv("QWEN4_XE_VIS_PCT");
        if (ep && *ep) {
            long v = strtol(ep, NULL, 10);
            if (v >= 0 && v <= 100) pct = (size_t) v;
        }
        if (pct > 0u) {
            size_t xe_n = (pct >= 100u) ? N : (((N * pct / 100u + 3u) / 4u) * 4u);
            if (xe_n >= 64u && xe_n <= N) {
                vis_xe_ncol_job job = {
                    .aq8 = aq8, .bq8 = w_q8, .c = C,
                    .m = M, .n_total = N, .k = K, .xe_n = xe_n
                };
                if (qwen4_xe_dense_q8_0_ncol_coop(aq8, w_q8, C, M, xe_n, N, K,
                                                  vis_xe_ncol_cpu_cb, &job) == 0) {
                    return 0;
                }
            }
        }
    }
#endif
    return matmul_q8_0_prequant_cpu(aq8, w_q8, C, M, N, K);
}

static int vis_linear_fallback(const float *A, const void *B, uint32_t w_type, size_t k_pad,
                               const float *bias, float *C, size_t M, size_t N, size_t K) {
    int rc;
    if (k_pad > K) {
        float *a_pad = calloc(M * k_pad, sizeof(float));
        if (!a_pad) return -1;
        for (size_t m = 0; m < M; m++) {
            memcpy(a_pad + m * k_pad, A + m * K, K * sizeof(float));
        }
        rc = matmul_any_f32(a_pad, B, w_type, C, M, N, k_pad);
        free(a_pad);
    } else {
        rc = matmul_any_f32(A, B, w_type, C, M, N, K);
    }
    if (rc != 0) return -1;
    add_bias_rows(C, bias, M, N);
    return 0;
}

static const void *require_vis_linear(const gguf_model_set *set, const char *name,
                                      uint64_t exp_k, uint64_t exp_n,
                                      uint32_t *out_type, size_t *out_k_pad) {
    const gguf_file *sh = NULL;
    const gguf_tensor_info *ti = gguf_set_find_tensor(set, name, &sh);
    if (!ti || !sh || ti->ndim != 2 || ti->dims[0] != exp_k || ti->dims[1] != exp_n)
        return NULL;
    if (!ggml_is_supported_linear_type(ti->type))
        return NULL;
    if (gguf_validate_tensor_span(sh, ti) != 0)
        return NULL;
    *out_type = ti->type;
    *out_k_pad = (size_t) exp_k;
    return gguf_tensor_ptr(sh, ti);
}

static size_t qk_padded_bytes(uint32_t dst_type, size_t N, size_t K) {
    size_t k_pad = (K + 255u) & ~255u;
    size_t blk_bytes = (dst_type == GGML_T_Q2_K) ? 84u : 144u;
    return N * (k_pad / 256u) * blk_bytes;
}

static int compact_matrix_to_qk(uint32_t dst_type, const void **io_w, uint32_t *io_type, size_t *io_k_pad,
                                size_t N, size_t K, uint8_t **slab_cursor) {
    const void *src = *io_w;
    uint32_t stype = *io_type;
    size_t k_pad = (K + 255u) & ~255u;
    size_t blk_bytes = (dst_type == GGML_T_Q2_K) ? 84u : 144u;
    size_t qk_row_bytes = (k_pad / 256u) * blk_bytes;
    size_t src_row_bytes = ggml_weight_row_bytes(stype, K);
    if (!src || src_row_bytes == 0) return -1;

    uint8_t *dst_base = *slab_cursor;
    int fail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:fail)
#endif
    for (size_t r = 0; r < N; r++) {
        float row_f32[4608];
        uint8_t row_q8[(4608 / 32) * 34];
        if (k_pad > 4608u) { fail = 1; continue; }
        memset(row_f32, 0, k_pad * sizeof(float));
        if (ggml_dequant_row_f32(stype, (const uint8_t *) src + r * src_row_bytes,
                                 row_f32, K) != 0) {
            fail = 1;
            continue;
        }
        q8_0_quant_row(row_f32, row_q8, k_pad);
        int qrc = (dst_type == GGML_T_Q2_K)
            ? q8_0_requant_q2k(row_q8, dst_base + r * qk_row_bytes, 1u, k_pad)
            : q8_0_requant_q4k(row_q8, dst_base + r * qk_row_bytes, 1u, k_pad);
        if (qrc != 0) fail = 1;
    }
    if (fail) return -1;
    *io_w = dst_base;
    *io_type = dst_type;
    *io_k_pad = k_pad;
    *slab_cursor = dst_base + N * qk_row_bytes;
    return 0;
}

void qwen4_vision_free(qwen4_vision_ctx *ctx) {
    if (!ctx) return;
#if defined(QWEN4_HAVE_XE)
    for (int i = 0; i < ctx->n_xe_arenas; i++) {
        if (ctx->xe_arena_anchors[i]) {
            qwen4_xe_release_arena_containing(ctx->xe_arena_anchors[i]);
        }
    }
#endif
    free(ctx->patch_w_sum);
    free(ctx->owned_q2k_slab);
    free(ctx->owned_ffn_down_q8);
    free(ctx->ws_patch_in);
    free(ctx->ws_hidden);
    free(ctx->ws_cur);
    free(ctx->ws_qkv);
    free(ctx->ws_attn_out);
    free(ctx->ws_ffn_buf);
    free(ctx->ws_kv_pack);
    free(ctx->ws_rope_cs);
    free(ctx->ws_aq8);
    gguf_set_close(&ctx->gguf_set);
    memset(ctx, 0, sizeof(*ctx));
}

int qwen4_vision_load(qwen4_vision_ctx *ctx, const char *mmproj_path, int compact_q2k) {
    if (!ctx || !mmproj_path || !*mmproj_path) return -1;
    memset(ctx, 0, sizeof(*ctx));

    const char *paths[1] = { mmproj_path };
    if (gguf_set_open(&ctx->gguf_set, paths, 1) != 0) {
        return -1;
    }
    const gguf_file *sh0 = &ctx->gguf_set.shards[0];
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (sh0->base && sh0->file_size >= (2u << 20))
        (void) madvise(sh0->base, sh0->file_size, MADV_HUGEPAGE);
#endif

    const char *proj_str = NULL;
    uint64_t proj_len = 0;
    if (gguf_get_str(sh0, "clip.projector_type", &proj_str, &proj_len) != 0 ||
        proj_len != strlen("qwen3vl_merger") ||
        memcmp(proj_str, "qwen3vl_merger", proj_len) != 0) {
        fprintf(stderr, "[vision] Unsupported clip.projector_type in %s\n", mmproj_path);
        goto fail;
    }

    uint32_t u = 0;
    if (gguf_get_u32(sh0, "clip.vision.block_count", &u) != 0 || u == 0 || u > QWEN4_VIS_MAX_BLOCKS) goto fail;
    ctx->n_blocks = (int) u;
    if (gguf_get_u32(sh0, "clip.vision.embedding_length", &u) != 0 || u != 1152u) goto fail;
    ctx->n_embd = (int) u;
    if (gguf_get_u32(sh0, "clip.vision.feed_forward_length", &u) != 0 || u == 0 || u > 4608u) goto fail;
    ctx->n_ffn = (int) u;
    if (gguf_get_u32(sh0, "clip.vision.attention.head_count", &u) != 0 || u == 0 || (ctx->n_embd % (int) u) != 0) goto fail;
    ctx->n_heads = (int) u;
    ctx->d_head = ctx->n_embd / ctx->n_heads;
    if ((ctx->d_head % 4) != 0) goto fail;
    if (gguf_get_u32(sh0, "clip.vision.patch_size", &u) != 0 || u != 16u) goto fail;
    ctx->patch_size = (int) u;
    if (gguf_get_u32(sh0, "clip.vision.spatial_merge_size", &u) != 0 || u != 2u) goto fail;
    ctx->n_merge = (int) u;
    if (gguf_get_u32(sh0, "clip.vision.projection_dim", &u) != 0 || u != 2048u) goto fail;
    ctx->proj_dim = (int) u;

    ctx->ln_eps = 1e-6f;
    (void) gguf_get_f32(sh0, "clip.vision.attention.layer_norm_epsilon", &ctx->ln_eps);

    for (int c = 0; c < 3; c++) {
        ctx->image_mean[c] = 0.5f;
        ctx->image_std[c]  = 0.5f;
    }
    {
        uint32_t at = 0; uint64_t an = 0; const uint8_t *ad = NULL;
        if (gguf_get_kv_array(sh0, "clip.vision.image_mean", &at, &an, &ad) == 0 && at == 6 && an == 3)
            memcpy(ctx->image_mean, ad, 3 * sizeof(float));
        if (gguf_get_kv_array(sh0, "clip.vision.image_std", &at, &an, &ad) == 0 && at == 6 && an == 3)
            memcpy(ctx->image_std, ad, 3 * sizeof(float));
    }

    const uint64_t patch_dims[4] = { 16, 16, 3, (uint64_t) ctx->n_embd };
    const uint64_t embd_1d[1]    = { (uint64_t) ctx->n_embd };
    const float *pw0 = gguf_set_require_tensor(&ctx->gguf_set, "v.patch_embd.weight", GGML_T_F32, 4, patch_dims, NULL);
    const float *pw1 = gguf_set_require_tensor(&ctx->gguf_set, "v.patch_embd.weight.1", GGML_T_F32, 4, patch_dims, NULL);
    ctx->patch_b     = gguf_set_require_tensor(&ctx->gguf_set, "v.patch_embd.bias", GGML_T_F32, 1, embd_1d, NULL);
    ctx->post_ln_w   = gguf_set_require_tensor(&ctx->gguf_set, "v.post_ln.weight", GGML_T_F32, 1, embd_1d, NULL);
    ctx->post_ln_b   = gguf_set_require_tensor(&ctx->gguf_set, "v.post_ln.bias", GGML_T_F32, 1, embd_1d, NULL);
    if (!pw0 || !pw1 || !ctx->patch_b || !ctx->post_ln_w || !ctx->post_ln_b) goto fail;

    {
        const gguf_file *psh = NULL;
        const gguf_tensor_info *pti = gguf_set_find_tensor(&ctx->gguf_set, "v.position_embd.weight", &psh);
        if (!pti || !psh || pti->type != GGML_T_F32 || pti->ndim != 2 || pti->dims[0] != (uint64_t) ctx->n_embd)
            goto fail;
        int grid = (int) nearbyint(sqrt((double) pti->dims[1]));
        if (grid <= 1 || (uint64_t)(grid * grid) != pti->dims[1]) goto fail;
        if (gguf_validate_tensor_span(psh, pti) != 0) goto fail;
        ctx->pos_grid = grid;
        ctx->pos_embd = (const float *) gguf_tensor_ptr(psh, pti);
    }

    const size_t patch_elems = (size_t) ctx->n_embd * 768u;
    ctx->patch_w_sum = malloc(patch_elems * sizeof(float));
    if (!ctx->patch_w_sum) goto fail;
    for (size_t i = 0; i < patch_elems; i++) ctx->patch_w_sum[i] = pw0[i] + pw1[i];

    const uint64_t qkv_1d[1] = { (uint64_t)(3 * ctx->n_embd) };
    const uint64_t ffn_1d[1] = { (uint64_t) ctx->n_ffn };
    for (int il = 0; il < ctx->n_blocks; il++) {
        qwen4_vis_block_t *b = &ctx->blocks[il];
        char name[64];
        snprintf(name, sizeof(name), "v.blk.%d.ln1.weight", il);
        b->ln1_w = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.ln1.bias", il);
        b->ln1_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.weight", il);
        b->qkv_w = require_vis_linear(&ctx->gguf_set, name, (uint64_t) ctx->n_embd,
                                      (uint64_t)(3 * ctx->n_embd), &b->qkv_type, &b->qkv_k_pad);
        snprintf(name, sizeof(name), "v.blk.%d.attn_qkv.bias", il);
        b->qkv_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, qkv_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.weight", il);
        b->out_w = require_vis_linear(&ctx->gguf_set, name, (uint64_t) ctx->n_embd,
                                      (uint64_t) ctx->n_embd, &b->out_type, &b->out_k_pad);
        snprintf(name, sizeof(name), "v.blk.%d.attn_out.bias", il);
        b->out_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);

        snprintf(name, sizeof(name), "v.blk.%d.ln2.weight", il);
        b->ln2_w = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.ln2.bias", il);
        b->ln2_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.weight", il);
        b->ffn_up_w = require_vis_linear(&ctx->gguf_set, name, (uint64_t) ctx->n_embd,
                                         (uint64_t) ctx->n_ffn, &b->ffn_up_type, &b->ffn_up_k_pad);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_up.bias", il);
        b->ffn_up_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, ffn_1d, NULL);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.weight", il);
        b->ffn_down_w = require_vis_linear(&ctx->gguf_set, name, (uint64_t) ctx->n_ffn,
                                           (uint64_t) ctx->n_embd, &b->ffn_down_type, &b->ffn_down_k_pad);
        snprintf(name, sizeof(name), "v.blk.%d.ffn_down.bias", il);
        b->ffn_down_b = gguf_set_require_tensor(&ctx->gguf_set, name, GGML_T_F32, 1, embd_1d, NULL);

        if (!b->ln1_w || !b->ln1_b || !b->qkv_w || !b->qkv_b || !b->out_w || !b->out_b ||
            !b->ln2_w || !b->ln2_b || !b->ffn_up_w || !b->ffn_up_b || !b->ffn_down_w || !b->ffn_down_b)
            goto fail;
    }

    const size_t merged_dim = (size_t)(ctx->n_embd * ctx->n_merge * ctx->n_merge); /* 4608 */
    const uint64_t mm0_1d[1] = { (uint64_t) merged_dim };
    const uint64_t mm2_1d[1] = { (uint64_t) ctx->proj_dim };
    ctx->mm0_w = require_vis_linear(&ctx->gguf_set, "mm.0.weight", merged_dim, merged_dim,
                                    &ctx->mm0_type, &ctx->mm0_k_pad);
    ctx->mm0_b = gguf_set_require_tensor(&ctx->gguf_set, "mm.0.bias", GGML_T_F32, 1, mm0_1d, NULL);
    ctx->mm2_w = require_vis_linear(&ctx->gguf_set, "mm.2.weight", merged_dim, (uint64_t) ctx->proj_dim,
                                    &ctx->mm2_type, &ctx->mm2_k_pad);
    ctx->mm2_b = gguf_set_require_tensor(&ctx->gguf_set, "mm.2.bias", GGML_T_F32, 1, mm2_1d, NULL);
    if (!ctx->mm0_w || !ctx->mm0_b || !ctx->mm2_w || !ctx->mm2_b) goto fail;

    if (!compact_q2k) {
        const char *env_c = getenv("QWEN4_COMPACT_MMPROJ");
        if (env_c && (*env_c == '1' || *env_c == 'y' || *env_c == 'Y' || *env_c == 't' || *env_c == 'T'))
            compact_q2k = 1;
    }

    if (compact_q2k) {
        uint32_t dt = (compact_q2k == 2) ? GGML_T_Q2_K : GGML_T_Q4_K;
        size_t per_blk = qk_padded_bytes(dt, (size_t)(3 * ctx->n_embd), (size_t) ctx->n_embd) +
                         qk_padded_bytes(dt, (size_t) ctx->n_embd, (size_t) ctx->n_embd) +
                         qk_padded_bytes(dt, (size_t) ctx->n_ffn, (size_t) ctx->n_embd) +
                         qk_padded_bytes(dt, (size_t) ctx->n_embd, (size_t) ctx->n_ffn);
        size_t total_qk = (size_t) ctx->n_blocks * per_blk +
                          qk_padded_bytes(dt, merged_dim, merged_dim) +
                          qk_padded_bytes(dt, (size_t) ctx->proj_dim, merged_dim);
        uint8_t *slab = NULL;
        if (posix_memalign((void **) &slab, 64u, total_qk) != 0 || !slab) goto fail;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void) madvise(slab, total_qk, MADV_HUGEPAGE);
#endif
        ctx->owned_q2k_slab = slab;
        ctx->owned_q2k_bytes = total_qk;
        uint8_t *cur = slab;
        for (int il = 0; il < ctx->n_blocks; il++) {
            qwen4_vis_block_t *b = &ctx->blocks[il];
            if (compact_matrix_to_qk(dt, &b->qkv_w, &b->qkv_type, &b->qkv_k_pad,
                                     (size_t)(3 * ctx->n_embd), (size_t) ctx->n_embd, &cur) != 0 ||
                compact_matrix_to_qk(dt, &b->out_w, &b->out_type, &b->out_k_pad,
                                     (size_t) ctx->n_embd, (size_t) ctx->n_embd, &cur) != 0 ||
                compact_matrix_to_qk(dt, &b->ffn_up_w, &b->ffn_up_type, &b->ffn_up_k_pad,
                                     (size_t) ctx->n_ffn, (size_t) ctx->n_embd, &cur) != 0 ||
                compact_matrix_to_qk(dt, &b->ffn_down_w, &b->ffn_down_type, &b->ffn_down_k_pad,
                                     (size_t) ctx->n_embd, (size_t) ctx->n_ffn, &cur) != 0)
                goto fail;
        }
        if (compact_matrix_to_qk(dt, &ctx->mm0_w, &ctx->mm0_type, &ctx->mm0_k_pad,
                                 merged_dim, merged_dim, &cur) != 0 ||
            compact_matrix_to_qk(dt, &ctx->mm2_w, &ctx->mm2_type, &ctx->mm2_k_pad,
                                 (size_t) ctx->proj_dim, merged_dim, &cur) != 0)
            goto fail;
        ctx->compact_q2k = compact_q2k;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
        if (sh0->fd >= 0 && sh0->file_size > 0)
            (void) posix_fadvise(sh0->fd, 0, (off_t) sh0->file_size, POSIX_FADV_DONTNEED);
#endif
    } else {
        /* Pad F16 `ffn_down.weight` ([4304, 1152]) to 64-aligned Q8_0 ([4352, 1152]):
         * saves ~123 MiB RAM (>0.99998 cosine) and unlocks both 52.8 GB/s `q8_mx4_vnni`
         * and cooperative Iris Xe `xe_q8_0.comp` execution across all 110 ViT+merger matrices! */
        const size_t k_src = (size_t) ctx->n_ffn;             /* 4304 */
        const size_t k_pad = (k_src + 63u) & ~63u;            /* 4352 */
        const size_t q8_row = (k_pad / 32u) * 34u;            /* 4624 B */
        const size_t per_blk_q8 = (size_t) ctx->n_embd * q8_row;
        uint8_t *fd_slab = NULL;
        if (posix_memalign((void **) &fd_slab, 64u, (size_t) ctx->n_blocks * per_blk_q8) != 0 || !fd_slab)
            goto fail;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void) madvise(fd_slab, (size_t) ctx->n_blocks * per_blk_q8, MADV_HUGEPAGE);
#endif
        ctx->owned_ffn_down_q8 = fd_slab;
        int fd_fail = 0;
        for (int il = 0; il < ctx->n_blocks; il++) {
            qwen4_vis_block_t *b = &ctx->blocks[il];
            if (b->ffn_down_type == GGML_T_Q8_0 && (b->ffn_down_k_pad & 63u) == 0u) continue;
            const size_t src_rb = ggml_weight_row_bytes(b->ffn_down_type, k_src);
            uint8_t *dst_blk = fd_slab + (size_t) il * per_blk_q8;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:fd_fail)
#endif
            for (int r = 0; r < ctx->n_embd; r++) {
                float row_f32[4608];
                memset(row_f32, 0, k_pad * sizeof(float));
                if (ggml_dequant_row_f32(b->ffn_down_type,
                                         (const uint8_t *) b->ffn_down_w + (size_t) r * src_rb,
                                         row_f32, k_src) != 0) {
                    fd_fail = 1;
                    continue;
                }
                q8_0_quant_row(row_f32, dst_blk + (size_t) r * q8_row, k_pad);
            }
            if (fd_fail) goto fail;
#if defined(__linux__) && defined(MADV_DONTNEED)
            {
                long pg = sysconf(_SC_PAGESIZE);
                if (pg > 0) {
                    uintptr_t p0 = ((uintptr_t) b->ffn_down_w + (size_t) pg - 1u) & ~((size_t) pg - 1u);
                    uintptr_t p1 = ((uintptr_t) b->ffn_down_w + (size_t) ctx->n_embd * src_rb) & ~((size_t) pg - 1u);
                    if (p1 > p0) (void) madvise((void *) p0, p1 - p0, MADV_DONTNEED);
                }
            }
#endif
            b->ffn_down_w     = dst_blk;
            b->ffn_down_type  = GGML_T_Q8_0;
            b->ffn_down_k_pad = k_pad;
        }

#if defined(QWEN4_HAVE_XE)
        /* Upload Q8_0 ViT + merger matrices into unified-RAM HOST_CACHED Iris Xe arenas
         * (default 40% Xe / 60% 12-core CPU split; set QWEN4_XE_VIS_PCT=0 to disable). */
        const char *evp = getenv("QWEN4_XE_VIS_PCT");
        if (qwen4_xe_is_enabled() && (!evp || !*evp || atoi(evp) > 0)) {
            int all_uploaded = 1;
            for (int b0 = 0; b0 < ctx->n_blocks; b0 += 9) {
                int b1 = (b0 + 9 <= ctx->n_blocks) ? (b0 + 9) : ctx->n_blocks;
                const uint8_t *srcs[36];
                size_t lens[36];
                const uint8_t *outs[36];
                size_t cnt = 0;
                for (int il = b0; il < b1; il++) {
                    qwen4_vis_block_t *b = &ctx->blocks[il];
                    srcs[cnt] = (const uint8_t *) b->qkv_w;
                    lens[cnt++] = (size_t)(3 * ctx->n_embd) * (b->qkv_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->out_w;
                    lens[cnt++] = (size_t) ctx->n_embd * (b->out_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->ffn_up_w;
                    lens[cnt++] = (size_t) ctx->n_ffn * (b->ffn_up_k_pad / 32u) * 34u;
                    srcs[cnt] = (const uint8_t *) b->ffn_down_w;
                    lens[cnt++] = (size_t) ctx->n_embd * (b->ffn_down_k_pad / 32u) * 34u;
                }
                if (qwen4_xe_setup_dense_spans(cnt, srcs, lens, outs) == 0) {
                    ctx->xe_arena_anchors[ctx->n_xe_arenas++] = outs[0];
                    size_t idx = 0;
                    for (int il = b0; il < b1; il++) {
                        qwen4_vis_block_t *b = &ctx->blocks[il];
                        b->qkv_w      = outs[idx++];
                        b->out_w      = outs[idx++];
                        b->ffn_up_w   = outs[idx++];
                        b->ffn_down_w = outs[idx++];
                    }
                } else {
                    all_uploaded = 0;
                }
            }
            {
                const uint8_t *msrcs[2] = {
                    (const uint8_t *) ctx->mm0_w,
                    (const uint8_t *) ctx->mm2_w
                };
                size_t mlens[2] = {
                    merged_dim * (ctx->mm0_k_pad / 32u) * 34u,
                    (size_t) ctx->proj_dim * (ctx->mm2_k_pad / 32u) * 34u
                };
                const uint8_t *mouts[2] = { NULL, NULL };
                if (qwen4_xe_setup_dense_spans(2u, msrcs, mlens, mouts) == 0) {
                    ctx->xe_arena_anchors[ctx->n_xe_arenas++] = mouts[0];
                    ctx->mm0_w = mouts[0];
                    ctx->mm2_w = mouts[1];
                } else {
                    all_uploaded = 0;
                }
            }
            if (all_uploaded) {
                /* `ffn_down_w` now lives inside unified HOST_CACHED Vulkan arenas; free heap copy
                 * and evict duplicate GGUF page cache (~575 MiB freed, leaving only ~11 MiB F32 norms/pos)! */
                free(ctx->owned_ffn_down_q8);
                ctx->owned_ffn_down_q8 = NULL;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                if (sh0->fd >= 0 && sh0->file_size > 0)
                    (void) posix_fadvise(sh0->fd, 0, (off_t) sh0->file_size, POSIX_FADV_DONTNEED);
#endif
            }
        }
#endif
    }

    ctx->loaded = 1;
    return 0;

fail:
    qwen4_vision_free(ctx);
    return -1;
}

void qwen4_vision_smart_resize(int width, int height, int factor,
                               int64_t min_pixels, int64_t max_pixels,
                               int *out_w, int *out_h) {
    if (factor <= 0) factor = 32;
    if (min_pixels <= 0) min_pixels = QWEN4_VIS_DEFAULT_MIN_PIXELS;
    if (max_pixels <= 0) max_pixels = QWEN4_VIS_DEFAULT_MAX_PIXELS;
    double h = (double) (height > 0 ? height : factor);
    double w = (double) (width  > 0 ? width  : factor);
    /* Grid rounding can collapse a narrow dimension to zero and trigger
     * upscaling instead of downscaling. Reserve at least one cell per axis. */
    double h_bar = fmax(1, nearbyint(h / factor)) * factor;
    double w_bar = fmax(1, nearbyint(w / factor)) * factor;
    if (h_bar * w_bar > max_pixels) {
        double beta = sqrt((h * w) / (double) max_pixels);
        h_bar = floor(h / beta / (double) factor) * factor;
        w_bar = floor(w / beta / (double) factor) * factor;
    } else if (h_bar * w_bar < min_pixels) {
        double beta = sqrt((double) min_pixels / (h * w));
        h_bar = ceil(h * beta / (double) factor) * factor;
        w_bar = ceil(w * beta / (double) factor) * factor;
    }
    if (w_bar < factor) w_bar = factor;
    if (h_bar < factor) h_bar = factor;
    if (w_bar * h_bar > max_pixels) {
        if (w_bar >= h_bar) w_bar = floor(max_pixels / h_bar / factor) * factor;
        else h_bar = floor(max_pixels / w_bar / factor) * factor;
    }
    *out_w = w_bar <= INT32_MAX ? (int)w_bar : 0;
    *out_h = h_bar <= INT32_MAX ? (int)h_bar : 0;
}

static inline double bicubic_kernel_pillow(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

static uint8_t *resize_rgb8_pillow_bicubic(const uint8_t *src, int sw, int sh, int dw, int dh) {
    uint8_t *dst = malloc((size_t) dw * (size_t) dh * 3u);
    if (!dst) return NULL;
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t) dw * (size_t) dh * 3u);
        return dst;
    }

    uint8_t *horiz = malloc((size_t) dw * (size_t) sh * 3u);
    if (!horiz) { free(dst); return NULL; }

    {
        double scale = (double) sw / (double) dw;
        double fscale = scale < 1.0 ? 1.0 : scale;
        double support = 2.0 * fscale;
        int kmax = (int) ceil(support) * 2 + 1;
        int32_t *kk = malloc((size_t) dw * (size_t) kmax * sizeof(int32_t));
        int *xmin_a = malloc((size_t) dw * sizeof(int));
        int *klen_a = malloc((size_t) dw * sizeof(int));
        if (!kk || !xmin_a || !klen_a) {
            free(kk); free(xmin_a); free(klen_a); free(horiz); free(dst);
            return NULL;
        }
        for (int xx = 0; xx < dw; xx++) {
            double center = ((double) xx + 0.5) * scale;
            int xmin = (int) floor(center - support + 0.5);
            int xmax = (int) floor(center + support + 0.5);
            if (xmin < 0) xmin = 0;
            if (xmax > sw) xmax = sw;
            int klen = xmax - xmin;
            double wsum = 0.0;
            double wtmp[256];
            double *wp = klen <= 256 ? wtmp : malloc((size_t) klen * sizeof(double));
            if (!wp) { free(kk); free(xmin_a); free(klen_a); free(horiz); free(dst); return NULL; }
            for (int k = 0; k < klen; k++) {
                wp[k] = bicubic_kernel_pillow(((double)(xmin + k) - center + 0.5) / fscale);
                wsum += wp[k];
            }
            for (int k = 0; k < klen; k++) {
                double wn = (wsum != 0.0) ? (wp[k] / wsum) : 0.0;
                kk[xx * kmax + k] = (int32_t) floor(wn * (double)(1 << 22) + (wn >= 0.0 ? 0.5 : -0.5));
            }
            if (wp != wtmp) free(wp);
            xmin_a[xx] = xmin;
            klen_a[xx] = klen;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && sh >= 32)
#endif
        for (int y = 0; y < sh; y++) {
            const uint8_t *srow = src + (size_t) y * (size_t) sw * 3u;
            uint8_t *drow = horiz + (size_t) y * (size_t) dw * 3u;
            for (int xx = 0; xx < dw; xx++) {
                const int xmin = xmin_a[xx], klen = klen_a[xx];
                const int32_t *kw = kk + xx * kmax;
                int32_t r = 1 << 21, g = 1 << 21, b = 1 << 21;
                for (int k = 0; k < klen; k++) {
                    const uint8_t *px = srow + (size_t)(xmin + k) * 3u;
                    int32_t w = kw[k];
                    r += (int32_t) px[0] * w;
                    g += (int32_t) px[1] * w;
                    b += (int32_t) px[2] * w;
                }
                r >>= 22; g >>= 22; b >>= 22;
                drow[xx * 3 + 0] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
                drow[xx * 3 + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
                drow[xx * 3 + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
            }
        }
        free(kk); free(xmin_a); free(klen_a);
    }

    {
        double scale = (double) sh / (double) dh;
        double fscale = scale < 1.0 ? 1.0 : scale;
        double support = 2.0 * fscale;
        int kmax = (int) ceil(support) * 2 + 1;
        int32_t *kk = malloc((size_t) dh * (size_t) kmax * sizeof(int32_t));
        int *ymin_a = malloc((size_t) dh * sizeof(int));
        int *klen_a = malloc((size_t) dh * sizeof(int));
        if (!kk || !ymin_a || !klen_a) {
            free(kk); free(ymin_a); free(klen_a); free(horiz); free(dst);
            return NULL;
        }
        for (int yy = 0; yy < dh; yy++) {
            double center = ((double) yy + 0.5) * scale;
            int ymin = (int) floor(center - support + 0.5);
            int ymax = (int) floor(center + support + 0.5);
            if (ymin < 0) ymin = 0;
            if (ymax > sh) ymax = sh;
            int klen = ymax - ymin;
            double wsum = 0.0;
            double wtmp[256];
            double *wp = klen <= 256 ? wtmp : malloc((size_t) klen * sizeof(double));
            if (!wp) { free(kk); free(ymin_a); free(klen_a); free(horiz); free(dst); return NULL; }
            for (int k = 0; k < klen; k++) {
                wp[k] = bicubic_kernel_pillow(((double)(ymin + k) - center + 0.5) / fscale);
                wsum += wp[k];
            }
            for (int k = 0; k < klen; k++) {
                double wn = (wsum != 0.0) ? (wp[k] / wsum) : 0.0;
                kk[yy * kmax + k] = (int32_t) floor(wn * (double)(1 << 22) + (wn >= 0.0 ? 0.5 : -0.5));
            }
            if (wp != wtmp) free(wp);
            ymin_a[yy] = ymin;
            klen_a[yy] = klen;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && dh >= 16)
#endif
        for (int yy = 0; yy < dh; yy++) {
            const int ymin = ymin_a[yy], klen = klen_a[yy];
            const int32_t *kw = kk + yy * kmax;
            uint8_t *drow = dst + (size_t) yy * (size_t) dw * 3u;
            for (int xx = 0; xx < dw * 3; xx++) {
                int32_t acc = 1 << 21;
                for (int k = 0; k < klen; k++) {
                    acc += (int32_t) horiz[(size_t)(ymin + k) * (size_t) dw * 3u + (size_t) xx] * kw[k];
                }
                acc >>= 22;
                drow[xx] = (uint8_t)(acc < 0 ? 0 : (acc > 255 ? 255 : acc));
            }
        }
        free(kk); free(ymin_a); free(klen_a);
    }

    free(horiz);
    return dst;
}

static int vis_ensure_ws(qwen4_vision_ctx *ctx, size_t n_pos) {
    if (n_pos <= ctx->ws_pos_cap) return 0;
    size_t cap = ctx->ws_pos_cap ? ctx->ws_pos_cap : 1024u;
    while (cap < n_pos) cap *= 2u;
    const size_t n_embd = (size_t) ctx->n_embd; /* 1152 */
    const size_t max_ff = (size_t) ctx->n_ffn > 4608u ? (size_t) ctx->n_ffn : 4608u;
    const size_t max_q8_row = (4608u / 32u) * 34u;

    float   *pi = realloc(ctx->ws_patch_in, cap * 768u * sizeof(float));
    float   *hi = realloc(ctx->ws_hidden,   cap * n_embd * sizeof(float));
    float   *cu = realloc(ctx->ws_cur,      cap * n_embd * sizeof(float));
    float   *qk = realloc(ctx->ws_qkv,      cap * 3u * n_embd * sizeof(float));
    float   *ao = realloc(ctx->ws_attn_out, cap * n_embd * sizeof(float));
    float   *ff = realloc(ctx->ws_ffn_buf,  cap * max_ff * sizeof(float));
    float   *kv = realloc(ctx->ws_kv_pack,  2u * cap * n_embd * sizeof(float));
    float   *rc = realloc(ctx->ws_rope_cs,  cap * (size_t) ctx->d_head * sizeof(float));
    uint8_t *aq = realloc(ctx->ws_aq8,      cap * max_q8_row);
    if (pi) ctx->ws_patch_in = pi;
    if (hi) ctx->ws_hidden   = hi;
    if (cu) ctx->ws_cur      = cu;
    if (qk) ctx->ws_qkv      = qk;
    if (ao) ctx->ws_attn_out = ao;
    if (ff) ctx->ws_ffn_buf  = ff;
    if (kv) ctx->ws_kv_pack  = kv;
    if (rc) ctx->ws_rope_cs  = rc;
    if (aq) ctx->ws_aq8      = aq;
    if (!pi || !hi || !cu || !qk || !ao || !ff || !kv || !rc || !aq) return -1;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (cap * 3u * n_embd * sizeof(float) >= (2u << 20))
        (void) madvise(ctx->ws_qkv, cap * 3u * n_embd * sizeof(float), MADV_HUGEPAGE);
    if (cap * max_ff * sizeof(float) >= (2u << 20))
        (void) madvise(ctx->ws_ffn_buf, cap * max_ff * sizeof(float), MADV_HUGEPAGE);
    if (2u * cap * n_embd * sizeof(float) >= (2u << 20))
        (void) madvise(ctx->ws_kv_pack, 2u * cap * n_embd * sizeof(float), MADV_HUGEPAGE);
#endif
    ctx->ws_pos_cap = cap;
    return 0;
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
static inline __m128 vis_hsum4_ps(__m256 s0, __m256 s1, __m256 s2, __m256 s3) {
    __m256 h01 = _mm256_hadd_ps(s0, s1), h23 = _mm256_hadd_ps(s2, s3);
    __m256 hall = _mm256_hadd_ps(h01, h23);
    return _mm_add_ps(_mm256_castps256_ps128(hall), _mm256_extractf128_ps(hall, 1));
}

static inline __m128 dot72_4q_f32(const float *q0, const float *q1,
                                  const float *q2, const float *q3,
                                  const float *kj, __m128 vscale) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int d = 0; d < 72; d += 8) {
        __m256 vk = _mm256_loadu_ps(kj + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
    }
    return _mm_mul_ps(vis_hsum4_ps(a0, a1, a2, a3), vscale);
}
#elif defined(__aarch64__)
static inline float32x4_t dot72_4q_neon(const float *q0, const float *q1,
                                        const float *q2, const float *q3,
                                        const float *kj, float32x4_t vscale) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 72; d += 4) {
        float32x4_t vk = vld1q_f32(kj + d);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d), vk);
        a1 = vfmaq_f32(a1, vld1q_f32(q1 + d), vk);
        a2 = vfmaq_f32(a2, vld1q_f32(q2 + d), vk);
        a3 = vfmaq_f32(a3, vld1q_f32(q3 + d), vk);
    }
    float32x4_t r = { vaddvq_f32(a0), vaddvq_f32(a1), vaddvq_f32(a2), vaddvq_f32(a3) };
    return vmulq_f32(r, vscale);
}
#endif

static inline float dot72_f32(const float *a, const float *b) {
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a +  0), _mm256_loadu_ps(b +  0),
                                _mm256_mul_ps(_mm256_loadu_ps(a +  8), _mm256_loadu_ps(b +  8)));
    __m256 s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24)));
    __m256 s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40)));
    __m256 s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48),
                                _mm256_mul_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56)));
    __m256 sa = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    sa = _mm256_fmadd_ps(_mm256_loadu_ps(a + 64), _mm256_loadu_ps(b + 64), sa);
    return hsum256_ps(sa);
#elif defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 72; d += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + d),     vld1q_f32(b + d));
        a1 = vfmaq_f32(a1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
#else
    float s = 0.0f;
    for (int d = 0; d < 72; d++) s += a[d] * b[d];
    return s;
#endif
}

/* L1-tiled 8x64 online-softmax FlashAttention partitioned across 4P+8E via qwen4_omp_range. */
static void vis_flash_attn(float *qkv, const float *rope_cs, float *kv_pack, float *attn_out,
                           size_t n_pos, size_t n_heads, size_t d_head, float kq_scale) {
    const size_t n_embd  = n_heads * d_head; /* 1152 */
    const size_t half_dh = d_head / 2u;      /* 36   */
    float *k_all = kv_pack;
    float *v_all = kv_pack + n_heads * n_pos * d_head;

    /* Pass 1: apply 2D Vision RoPE to Q & K and pack K_all / V_all into head-major [16, n_pos, 72] */
#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel() && n_pos >= 8u)
#endif
    {
        size_t p_beg = 0, p_end = n_pos;
#ifdef _OPENMP
        qwen4_omp_range(n_pos, omp_get_thread_num(), omp_get_num_threads(), &p_beg, &p_end);
#endif
        for (size_t p = p_beg; p < p_end; p++) {
            const float *cs_c = rope_cs + p * d_head;
            const float *cs_s = cs_c + half_dh;
            float *qp = qkv + p * 3u * n_embd;
            const float *kp = qp + n_embd;
            const float *vp = qp + 2u * n_embd;
            for (size_t h = 0; h < n_heads; h++) {
                float *qh = qp + h * d_head;
                const float *kh_src = kp + h * d_head;
                float *kh_dst = k_all + (h * n_pos + p) * d_head;
                float *vh_dst = v_all + (h * n_pos + p) * d_head;
                for (size_t i = 0; i < half_dh; i++) {
                    float c = cs_c[i], s = cs_s[i];
                    float q0 = qh[i], q1 = qh[i + half_dh];
                    float k0 = kh_src[i], k1 = kh_src[i + half_dh];
                    qh[i]              = q0 * c - q1 * s;
                    qh[i + half_dh]    = q0 * s + q1 * c;
                    kh_dst[i]          = k0 * c - k1 * s;
                    kh_dst[i + half_dh]= k0 * s + k1 * c;
                }
                memcpy(vh_dst, vp + h * d_head, d_head * sizeof(float));
            }
        }
    }

    /* Pass 2: 8x64 online-softmax FlashAttention across `16 * ceil(n_pos / 8)` fine tiles */
    const size_t q_blk_sz = 8u;
    const size_t k_blk_sz = 64u;
    const size_t n_qblks  = (n_pos + q_blk_sz - 1u) / q_blk_sz;
    const size_t n_tiles  = n_heads * n_qblks;

#ifdef _OPENMP
#pragma omp parallel if (!omp_in_parallel())
#endif
    {
        size_t t_beg = 0, t_end = n_tiles;
#ifdef _OPENMP
        qwen4_omp_range(n_tiles, omp_get_thread_num(), omp_get_num_threads(), &t_beg, &t_end);
#endif
        for (size_t tile = t_beg; tile < t_end; tile++) {
            const size_t h  = tile / n_qblks;
            const size_t qb = tile % n_qblks;
            const size_t p0 = qb * q_blk_sz;
            const size_t qn = (p0 + q_blk_sz <= n_pos) ? q_blk_sz : (n_pos - p0);
            const float *kh_base = k_all + h * n_pos * 72u;
            const float *vh_base = v_all + h * n_pos * 72u;

            float q_loc[8][72];
            float o_acc[8][72];
            float m_run[8], l_run[8];
            for (size_t r = 0; r < qn; r++) {
                memcpy(q_loc[r], qkv + (p0 + r) * 3u * n_embd + h * 72u, 72u * sizeof(float));
                memset(o_acc[r], 0, 72u * sizeof(float));
                m_run[r] = -INFINITY;
                l_run[r] = 0.0f;
            }

            for (size_t j0 = 0; j0 < n_pos; j0 += k_blk_sz) {
                const size_t bk = (j0 + k_blk_sz <= n_pos) ? k_blk_sz : (n_pos - j0);
                float s_blk[8][64];
                float b_max[8];
                for (size_t r = 0; r < qn; r++) b_max[r] = m_run[r];

                /* Compute S[qn, bk] against L1-resident K_blk (18 KiB) */
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
                if (qn == 8u) {
                    const __m128 vsc = _mm_set1_ps(kq_scale);
                    __m128 vm03 = _mm_loadu_ps(b_max + 0);
                    __m128 vm47 = _mm_loadu_ps(b_max + 4);
                    for (size_t j = 0; j < bk; j++) {
                        const float *kj = kh_base + (j0 + j) * 72u;
                        __m128 s03 = dot72_4q_f32(q_loc[0], q_loc[1], q_loc[2], q_loc[3], kj, vsc);
                        __m128 s47 = dot72_4q_f32(q_loc[4], q_loc[5], q_loc[6], q_loc[7], kj, vsc);
                        vm03 = _mm_max_ps(vm03, s03);
                        vm47 = _mm_max_ps(vm47, s47);
                        float t03[4], t47[4];
                        _mm_storeu_ps(t03, s03);
                        _mm_storeu_ps(t47, s47);
                        s_blk[0][j] = t03[0]; s_blk[1][j] = t03[1]; s_blk[2][j] = t03[2]; s_blk[3][j] = t03[3];
                        s_blk[4][j] = t47[0]; s_blk[5][j] = t47[1]; s_blk[6][j] = t47[2]; s_blk[7][j] = t47[3];
                    }
                    _mm_storeu_ps(b_max + 0, vm03);
                    _mm_storeu_ps(b_max + 4, vm47);
                } else
#elif defined(__aarch64__)
                if (qn == 8u) {
                    const float32x4_t vsc = vdupq_n_f32(kq_scale);
                    float32x4_t vm03 = vld1q_f32(b_max + 0);
                    float32x4_t vm47 = vld1q_f32(b_max + 4);
                    for (size_t j = 0; j < bk; j++) {
                        const float *kj = kh_base + (j0 + j) * 72u;
                        float32x4_t s03 = dot72_4q_neon(q_loc[0], q_loc[1], q_loc[2], q_loc[3], kj, vsc);
                        float32x4_t s47 = dot72_4q_neon(q_loc[4], q_loc[5], q_loc[6], q_loc[7], kj, vsc);
                        vm03 = vmaxnmq_f32(vm03, s03);
                        vm47 = vmaxnmq_f32(vm47, s47);
                        float t03[4], t47[4];
                        vst1q_f32(t03, s03);
                        vst1q_f32(t47, s47);
                        s_blk[0][j] = t03[0]; s_blk[1][j] = t03[1]; s_blk[2][j] = t03[2]; s_blk[3][j] = t03[3];
                        s_blk[4][j] = t47[0]; s_blk[5][j] = t47[1]; s_blk[6][j] = t47[2]; s_blk[7][j] = t47[3];
                    }
                    vst1q_f32(b_max + 0, vm03);
                    vst1q_f32(b_max + 4, vm47);
                } else
#endif
                {
                    for (size_t j = 0; j < bk; j++) {
                        const float *kj = kh_base + (j0 + j) * 72u;
                        for (size_t r = 0; r < qn; r++) {
                            float sc = dot72_f32(q_loc[r], kj) * kq_scale;
                            s_blk[r][j] = sc;
                            if (sc > b_max[r]) b_max[r] = sc;
                        }
                    }
                }

                /* Online-softmax rescale + V_blk accumulation */
                for (size_t r = 0; r < qn; r++) {
                    float m_new = b_max[r];
                    float alpha = isfinite(m_run[r]) ? expf(m_run[r] - m_new) : 0.0f;
                    m_run[r] = m_new;
                    float l_new = l_run[r] * alpha;

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
                    __m256 valpha = _mm256_set1_ps(alpha);
                    __m256 o0 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] +  0), valpha);
                    __m256 o1 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] +  8), valpha);
                    __m256 o2 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 16), valpha);
                    __m256 o3 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 24), valpha);
                    __m256 o4 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 32), valpha);
                    __m256 o5 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 40), valpha);
                    __m256 o6 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 48), valpha);
                    __m256 o7 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 56), valpha);
                    __m256 o8 = _mm256_mul_ps(_mm256_loadu_ps(o_acc[r] + 64), valpha);

                    __m256 vm = _mm256_set1_ps(m_new);
                    __m256 vlsum = _mm256_setzero_ps();
                    size_t j = 0;
                    for (; j + 8u <= bk; j += 8u) {
                        __m256 ve = vis_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(s_blk[r] + j), vm));
                        _mm256_storeu_ps(s_blk[r] + j, ve);
                        vlsum = _mm256_add_ps(vlsum, ve);
                    }
                    l_new += hsum256_ps(vlsum);
                    for (; j < bk; j++) {
                        float e = expf(s_blk[r][j] - m_new);
                        s_blk[r][j] = e;
                        l_new += e;
                    }
                    for (j = 0; j < bk; j++) {
                        __m256 vw = _mm256_set1_ps(s_blk[r][j]);
                        const float *vj = vh_base + (j0 + j) * 72u;
                        o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj +  0), o0);
                        o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj +  8), o1);
                        o2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 16), o2);
                        o3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 24), o3);
                        o4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 32), o4);
                        o5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 40), o5);
                        o6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 48), o6);
                        o7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 56), o7);
                        o8 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + 64), o8);
                    }
                    _mm256_storeu_ps(o_acc[r] +  0, o0); _mm256_storeu_ps(o_acc[r] +  8, o1);
                    _mm256_storeu_ps(o_acc[r] + 16, o2); _mm256_storeu_ps(o_acc[r] + 24, o3);
                    _mm256_storeu_ps(o_acc[r] + 32, o4); _mm256_storeu_ps(o_acc[r] + 40, o5);
                    _mm256_storeu_ps(o_acc[r] + 48, o6); _mm256_storeu_ps(o_acc[r] + 56, o7);
                    _mm256_storeu_ps(o_acc[r] + 64, o8);
#elif defined(__aarch64__)
                    float32x4_t valpha = vdupq_n_f32(alpha);
                    for (int d = 0; d < 72; d += 4) {
                        vst1q_f32(o_acc[r] + d, vmulq_f32(vld1q_f32(o_acc[r] + d), valpha));
                    }
                    float32x4_t vm = vdupq_n_f32(m_new);
                    float32x4_t vlsum = vdupq_n_f32(0.0f);
                    size_t j = 0;
                    for (; j + 4u <= bk; j += 4u) {
                        float32x4_t ve = cix_exp_ps_neon(vsubq_f32(vld1q_f32(s_blk[r] + j), vm));
                        vst1q_f32(s_blk[r] + j, ve);
                        vlsum = vaddq_f32(vlsum, ve);
                    }
                    l_new += vaddvq_f32(vlsum);
                    for (; j < bk; j++) {
                        float e = expf(s_blk[r][j] - m_new);
                        s_blk[r][j] = e;
                        l_new += e;
                    }
                    for (j = 0; j < bk; j++) {
                        float w = s_blk[r][j];
                        const float *vj = vh_base + (j0 + j) * 72u;
                        for (int d = 0; d < 72; d += 8) {
                            vst1q_f32(o_acc[r] + d + 0, vfmaq_n_f32(vld1q_f32(o_acc[r] + d + 0), vld1q_f32(vj + d + 0), w));
                            vst1q_f32(o_acc[r] + d + 4, vfmaq_n_f32(vld1q_f32(o_acc[r] + d + 4), vld1q_f32(vj + d + 4), w));
                        }
                    }
#else
                    for (int d = 0; d < 72; d++) o_acc[r][d] *= alpha;
                    for (size_t j = 0; j < bk; j++) {
                        float e = expf(s_blk[r][j] - m_new);
                        l_new += e;
                        const float *vj = vh_base + (j0 + j) * 72u;
                        for (int d = 0; d < 72; d++) o_acc[r][d] += e * vj[d];
                    }
#endif
                    l_run[r] = l_new;
                }
            }

            for (size_t r = 0; r < qn; r++) {
                float inv_l = l_run[r] > 0.0f ? (1.0f / l_run[r]) : 0.0f;
                float *dst_oh = attn_out + (p0 + r) * n_embd + h * 72u;
                for (int d = 0; d < 72; d++) dst_oh[d] = o_acc[r][d] * inv_l;
            }
        }
    }
}

int qwen4_vision_encode_rgb8(qwen4_vision_ctx *ctx,
                             const uint8_t *rgb, int width, int height,
                             int64_t min_pixels, int64_t max_pixels,
                             float **out_embd, int *out_nx, int *out_ny) {
    if (!ctx || !ctx->loaded || !rgb || width <= 0 || height <= 0 ||
        !out_embd || !out_nx || !out_ny) {
        return -1;
    }
    *out_embd = NULL;
    *out_nx = 0;
    *out_ny = 0;

    const int ps = ctx->patch_size; /* 16 */
    const int mr = ctx->n_merge;    /* 2  */
    int rw = 0, rh = 0;
    qwen4_vision_smart_resize(width, height, ps * mr, min_pixels, max_pixels, &rw, &rh);

    if (rw < ps * mr || rh < ps * mr) return -1;
    uint8_t *resized = resize_rgb8_pillow_bicubic(rgb, width, height, rw, rh);
    if (!resized) return -1;

    const int wp = rw / ps;
    const int hp = rh / ps;
    const int nx = wp / mr;
    const int ny = hp / mr;
    const size_t n_pos    = (size_t) wp * (size_t) hp;
    const size_t n_merged = (size_t) nx * (size_t) ny;
    const size_t n_embd   = (size_t) ctx->n_embd;   /* 1152 */
    const size_t n_ffn    = (size_t) ctx->n_ffn;    /* 4304 */
    const size_t n_heads  = (size_t) ctx->n_heads;  /* 16   */
    const size_t d_head   = (size_t) ctx->d_head;   /* 72   */

    if (vis_ensure_ws(ctx, n_pos) != 0) {
        free(resized);
        return -1;
    }
    float   *patch_in = ctx->ws_patch_in;
    float   *hidden   = ctx->ws_hidden;
    float   *cur      = ctx->ws_cur;
    float   *qkv      = ctx->ws_qkv;
    float   *attn_out = ctx->ws_attn_out;
    float   *ffn_buf  = ctx->ws_ffn_buf;
    float   *kv_pack  = ctx->ws_kv_pack;
    float   *rope_cs  = ctx->ws_rope_cs;
    uint8_t *aq8      = ctx->ws_aq8;

    float *result = malloc(n_merged * (size_t) ctx->proj_dim * sizeof(float));
    if (!result) {
        free(resized);
        return -1;
    }

    /* 1. Extract 16x16 RGB patches in 2x2 spatial-merge order + precompute 2D Vision RoPE */
    {
        float inv_freq[18];
        const double theta_scale = pow(10000.0, -2.0 / (double)(d_head / 2u));
        for (int k = 0; k < (int)(d_head / 4u); k++) inv_freq[k] = (float) pow(theta_scale, k);

        const float scale_rgb[3] = {
            1.0f / (255.0f * ctx->image_std[0]),
            1.0f / (255.0f * ctx->image_std[1]),
            1.0f / (255.0f * ctx->image_std[2]),
        };
        const float bias_rgb[3] = {
            -ctx->image_mean[0] / ctx->image_std[0],
            -ctx->image_mean[1] / ctx->image_std[1],
            -ctx->image_mean[2] / ctx->image_std[2],
        };

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_merged >= 8u)
#endif
        for (int m = 0; m < nx * ny; m++) {
            int ty = m / nx;
            int tx = m % nx;
            for (int dy = 0; dy < mr; dy++) {
                for (int dx = 0; dx < mr; dx++) {
                    size_t p = (size_t) m * 4u + (size_t)(dy * mr + dx);
                    int py = ty * mr + dy;
                    int px = tx * mr + dx;
                    float *dst_p = patch_in + p * 768u;
                    for (int c = 0; c < 3; c++) {
                        float sc = scale_rgb[c], bc = bias_rgb[c];
                        for (int iy = 0; iy < ps; iy++) {
                            const uint8_t *srow = resized + ((size_t)(py * ps + iy) * (size_t) rw + (size_t)(px * ps)) * 3u;
                            float *drow = dst_p + (size_t)(c * 256 + iy * 16);
                            for (int ix = 0; ix < ps; ix++) {
                                drow[ix] = (float) srow[ix * 3 + c] * sc + bc;
                            }
                        }
                    }

                    float *cs = rope_cs + p * d_head;
                    int quarter = (int)(d_head / 4u); /* 18 */
                    int half    = (int)(d_head / 2u); /* 36 */
                    for (int k = 0; k < quarter; k++) {
                        float ty_ang = (float) py * inv_freq[k];
                        float tx_ang = (float) px * inv_freq[k];
                        cs[k]                  = cosf(ty_ang);
                        cs[quarter + k]        = cosf(tx_ang);
                        cs[half + k]           = sinf(ty_ang);
                        cs[half + quarter + k] = sinf(tx_ang);
                    }
                }
            }
        }
    }
    free(resized);
    resized = NULL;

    /* 2. Patch linear projection + ALIGN_CORNERS bilinear 48x48 pos_embd */
    if (matmul_f32(patch_in, ctx->patch_w_sum, hidden, n_pos, n_embd, 768u) != 0)
        goto fail;

    {
        const int gs = ctx->pos_grid; /* 48 */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_merged >= 8u)
#endif
        for (int m = 0; m < nx * ny; m++) {
            int ty = m / nx;
            int tx = m % nx;
            for (int dy = 0; dy < mr; dy++) {
                for (int dx = 0; dx < mr; dx++) {
                    size_t p = (size_t) m * 4u + (size_t)(dy * mr + dx);
                    int py = ty * mr + dy;
                    int px = tx * mr + dx;
                    float fy = (hp > 1) ? ((float) py * (float)(gs - 1) / (float)(hp - 1)) : 0.0f;
                    float fx = (wp > 1) ? ((float) px * (float)(gs - 1) / (float)(wp - 1)) : 0.0f;
                    int y0 = (int) floorf(fy), x0 = (int) floorf(fx);
                    int y1 = (y0 + 1 < gs) ? (y0 + 1) : (gs - 1);
                    int x1 = (x0 + 1 < gs) ? (x0 + 1) : (gs - 1);
                    float wy = fy - (float) y0, wx = fx - (float) x0;
                    float w00 = (1.0f - wy) * (1.0f - wx);
                    float w01 = (1.0f - wy) * wx;
                    float w10 = wy * (1.0f - wx);
                    float w11 = wy * wx;
                    const float *p00 = ctx->pos_embd + (size_t)(y0 * gs + x0) * n_embd;
                    const float *p01 = ctx->pos_embd + (size_t)(y0 * gs + x1) * n_embd;
                    const float *p10 = ctx->pos_embd + (size_t)(y1 * gs + x0) * n_embd;
                    const float *p11 = ctx->pos_embd + (size_t)(y1 * gs + x1) * n_embd;
                    float *hrow = hidden + p * n_embd;
                    for (size_t c = 0; c < n_embd; c++) {
                        hrow[c] += ctx->patch_b[c] +
                                   w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                    }
                }
            }
        }
    }

    /* 3. 27 Vision Transformer layers */
    const float kq_scale = 1.0f / sqrtf((float) d_head);
    const int fast_q8_path = (!ctx->compact_q2k &&
                              ctx->blocks[0].qkv_type == GGML_T_Q8_0 &&
                              ctx->blocks[0].out_type == GGML_T_Q8_0 &&
                              ctx->blocks[0].ffn_up_type == GGML_T_Q8_0 &&
                              ctx->blocks[0].ffn_down_type == GGML_T_Q8_0);

    for (int il = 0; il < ctx->n_blocks; il++) {
        const qwen4_vis_block_t *blk = &ctx->blocks[il];

        if (fast_q8_path) {
            if (ctx->npu && ctx->npu->ready && n_pos >= NPU_DENSE_MIN_ROWS) {
                layernorm_rows(hidden, cur, blk->ln1_w, blk->ln1_b, n_pos, n_embd, ctx->ln_eps);
                if (npu_run_dense_q8_0(ctx->npu, 256 + il * 2 + 0, cur, (const uint8_t *) blk->qkv_w,
                                       qkv, n_pos, 3u * n_embd, n_embd) != 0) {
                    quant_f32_to_q8_rows(cur, aq8, n_pos, n_embd);
                    if (vis_q8_prequant_gemm(aq8, (const uint8_t *) blk->qkv_w, qkv,
                                             n_pos, 3u * n_embd, n_embd) != 0) goto fail;
                }
            } else {
                layernorm_to_q8_rows(hidden, blk->ln1_w, blk->ln1_b, aq8, n_pos, n_embd, ctx->ln_eps);
                if (vis_q8_prequant_gemm(aq8, (const uint8_t *) blk->qkv_w, qkv,
                                         n_pos, 3u * n_embd, n_embd) != 0)
                    goto fail;
            }
            add_bias_rows(qkv, blk->qkv_b, n_pos, 3u * n_embd);
        } else {
            layernorm_rows(hidden, cur, blk->ln1_w, blk->ln1_b, n_pos, n_embd, ctx->ln_eps);
            if (vis_linear_fallback(cur, blk->qkv_w, blk->qkv_type, blk->qkv_k_pad,
                                    blk->qkv_b, qkv, n_pos, 3u * n_embd, n_embd) != 0)
                goto fail;
        }

        vis_flash_attn(qkv, rope_cs, kv_pack, attn_out, n_pos, n_heads, d_head, kq_scale);

        if (fast_q8_path) {
            if (!(ctx->npu && ctx->npu->ready && n_pos >= NPU_DENSE_MIN_ROWS &&
                  npu_run_dense_q8_0(ctx->npu, 256 + il * 2 + 1, attn_out, (const uint8_t *) blk->out_w,
                                     cur, n_pos, n_embd, n_embd) == 0)) {
                quant_f32_to_q8_rows(attn_out, aq8, n_pos, n_embd);
                if (vis_q8_prequant_gemm(aq8, (const uint8_t *) blk->out_w, cur,
                                         n_pos, n_embd, n_embd) != 0)
                    goto fail;
            }
            add_bias_residual_rows(hidden, cur, blk->out_b, n_pos, n_embd);

            layernorm_to_q8_rows(hidden, blk->ln2_w, blk->ln2_b, aq8, n_pos, n_embd, ctx->ln_eps);
            if (vis_q8_prequant_gemm(aq8, (const uint8_t *) blk->ffn_up_w, ffn_buf,
                                     n_pos, n_ffn, n_embd) != 0)
                goto fail;
            bias_gelu_to_q8_padded_rows(ffn_buf, blk->ffn_up_b, aq8,
                                        n_pos, n_ffn, blk->ffn_down_k_pad);
            if (vis_q8_prequant_gemm(aq8, (const uint8_t *) blk->ffn_down_w, cur,
                                     n_pos, n_embd, blk->ffn_down_k_pad) != 0)
                goto fail;
            add_bias_residual_rows(hidden, cur, blk->ffn_down_b, n_pos, n_embd);
        } else {
            if (vis_linear_fallback(attn_out, blk->out_w, blk->out_type, blk->out_k_pad,
                                    blk->out_b, cur, n_pos, n_embd, n_embd) != 0)
                goto fail;
            for (size_t i = 0; i < n_pos * n_embd; i++) hidden[i] += cur[i];

            layernorm_rows(hidden, cur, blk->ln2_w, blk->ln2_b, n_pos, n_embd, ctx->ln_eps);
            if (vis_linear_fallback(cur, blk->ffn_up_w, blk->ffn_up_type, blk->ffn_up_k_pad,
                                    blk->ffn_up_b, ffn_buf, n_pos, n_ffn, n_embd) != 0)
                goto fail;
            gelu_tanh_inplace(ffn_buf, n_pos * n_ffn);
            if (vis_linear_fallback(ffn_buf, blk->ffn_down_w, blk->ffn_down_type, blk->ffn_down_k_pad,
                                    blk->ffn_down_b, cur, n_pos, n_embd, n_ffn) != 0)
                goto fail;
            for (size_t i = 0; i < n_pos * n_embd; i++) hidden[i] += cur[i];
        }
    }

    /* 4. Post-LayerNorm on [n_pos, 1152], then 2x2 merger [n_merged, 4608] -> GELU -> [n_merged, 2048] */
    {
        const size_t merged_dim = n_embd * 4u; /* 4608 */
        if (!ctx->compact_q2k && ctx->mm0_type == GGML_T_Q8_0 && ctx->mm2_type == GGML_T_Q8_0) {
            /* Each 2x2 block is 4 contiguous 1152-float rows in `cur` -> 4 * 36 = 144 contiguous Q8_0 blocks! */
            layernorm_to_q8_rows(hidden, ctx->post_ln_w, ctx->post_ln_b, aq8, n_pos, n_embd, ctx->ln_eps);
            if (vis_q8_prequant_gemm(aq8, (const uint8_t *) ctx->mm0_w, ffn_buf,
                                     n_merged, merged_dim, merged_dim) != 0)
                goto fail;
            bias_gelu_to_q8_padded_rows(ffn_buf, ctx->mm0_b, aq8,
                                        n_merged, merged_dim, merged_dim);
            if (vis_q8_prequant_gemm(aq8, (const uint8_t *) ctx->mm2_w, result,
                                     n_merged, (size_t) ctx->proj_dim, merged_dim) != 0)
                goto fail;
            add_bias_rows(result, ctx->mm2_b, n_merged, (size_t) ctx->proj_dim);
        } else {
            layernorm_rows(hidden, cur, ctx->post_ln_w, ctx->post_ln_b, n_pos, n_embd, ctx->ln_eps);
            if (vis_linear_fallback(cur, ctx->mm0_w, ctx->mm0_type, ctx->mm0_k_pad,
                                    ctx->mm0_b, ffn_buf, n_merged, merged_dim, merged_dim) != 0)
                goto fail;
            gelu_tanh_inplace(ffn_buf, n_merged * merged_dim);
            if (vis_linear_fallback(ffn_buf, ctx->mm2_w, ctx->mm2_type, ctx->mm2_k_pad,
                                    ctx->mm2_b, result, n_merged, (size_t) ctx->proj_dim, merged_dim) != 0)
                goto fail;
        }
    }

    *out_embd = result;
    *out_nx = nx;
    *out_ny = ny;
    return 0;

fail:
    free(resized);
    free(result);
    return -1;
}

int qwen4_vision_encode_memory(qwen4_vision_ctx *ctx,
                               const uint8_t *img_bytes, size_t img_len,
                               int64_t min_pixels, int64_t max_pixels,
                               float **out_embd, int *out_nx, int *out_ny) {
    if (!ctx || !img_bytes || img_len == 0 || img_len > (size_t) INT32_MAX) return -1;
    int w = 0, h = 0, comp = 0;
    /* Bound decoded image storage before allocating, independently of the
     * compressed HTTP body and the smaller transformer input budget. */
    if (!stbi_info_from_memory(img_bytes, (int)img_len, &w, &h, &comp) || w <= 0 || h <= 0 ||
        (int64_t)w * h > 64LL * 1024 * 1024) return -1;
    stbi_uc *rgb = stbi_load_from_memory(img_bytes, (int) img_len, &w, &h, &comp, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        return -1;
    }
    int rc = qwen4_vision_encode_rgb8(ctx, rgb, w, h, min_pixels, max_pixels, out_embd, out_nx, out_ny);
    stbi_image_free(rgb);
    return rc;
}

int qwen4_vision_encode_file(qwen4_vision_ctx *ctx,
                             const char *image_path,
                             int64_t min_pixels, int64_t max_pixels,
                             float **out_embd, int *out_nx, int *out_ny) {
    if (!ctx || !image_path || !*image_path) return -1;
    FILE *fp = fopen(image_path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (128L << 20) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
    uint8_t *buf = malloc((size_t) sz);
    if (!buf) { fclose(fp); return -1; }
    if (fread(buf, 1, (size_t) sz, fp) != (size_t) sz) {
        free(buf); fclose(fp); return -1;
    }
    fclose(fp);
    int rc = qwen4_vision_encode_memory(ctx, buf, (size_t) sz, min_pixels, max_pixels,
                                        out_embd, out_nx, out_ny);
    free(buf);
    return rc;
}
