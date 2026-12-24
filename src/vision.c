#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vision.h"
#include "quant.h"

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
#endif

static void gelu_tanh_inplace(float *buf, size_t n) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n >= 4096u)
#endif
    for (size_t blk = 0; blk < (n + 255u) / 256u; blk++) {
        size_t i = blk * 256u;
        size_t end = (i + 256u <= n) ? (i + 256u) : n;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
        const __m256 vc_a  = _mm256_set1_ps(0.044715f);
        const __m256 vs2p2 = _mm256_set1_ps(-1.59576912160573071176f); /* -2 * sqrt(2/pi) */
        const __m256 vone  = _mm256_set1_ps(1.0f);
        for (; i + 8u <= end; i += 8u) {
            __m256 vx = _mm256_loadu_ps(buf + i);
            __m256 x2 = _mm256_mul_ps(vx, vx);
            __m256 u2 = _mm256_mul_ps(vs2p2, _mm256_mul_ps(vx, _mm256_fmadd_ps(vc_a, x2, vone)));
            /* 0.5 * x * (1 + tanh(u)) == x / (1 + exp(-2*u)) */
            __m256 g  = _mm256_div_ps(vx, _mm256_add_ps(vone, vis_exp256_ps(u2)));
            _mm256_storeu_ps(buf + i, g);
        }
#endif
        for (; i < end; i++) buf[i] = gelu_tanh_f32(buf[i]);
    }
}

static void layernorm_rows(const float *src, float *dst,
                           const float *w, const float *b,
                           size_t n_rows, size_t dim, float eps) {
    if (dim == 0) return;
    const float inv_dim = 1.0f / (float) dim;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8u)
#endif
    for (size_t r = 0; r < n_rows; r++) {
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

static void add_bias_rows(float *mat, const float *bias, size_t n_rows, size_t dim) {
    if (!bias) return;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 16u)
#endif
    for (size_t r = 0; r < n_rows; r++) {
        float *row = mat + r * dim;
        for (size_t i = 0; i < dim; i++) row[i] += bias[i];
    }
}

static int vis_linear(const float *A, const void *B, uint32_t w_type, size_t k_pad,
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
    free(ctx->patch_w_sum);
    free(ctx->owned_q2k_slab);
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
        /* compact_q2k == 2 -> Q2_K (~148 MiB); compact_q2k == 1 -> Q4_K (~254 MiB, >0.99 cosine) */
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
    int h_bar = (int) nearbyint(h / (double) factor) * factor;
    int w_bar = (int) nearbyint(w / (double) factor) * factor;
    if ((int64_t) h_bar * (int64_t) w_bar > max_pixels) {
        double beta = sqrt((h * w) / (double) max_pixels);
        h_bar = (int) floor(h / beta / (double) factor) * factor;
        w_bar = (int) floor(w / beta / (double) factor) * factor;
    } else if ((int64_t) h_bar * (int64_t) w_bar < min_pixels) {
        double beta = sqrt((double) min_pixels / (h * w));
        h_bar = (int) ceil(h * beta / (double) factor) * factor;
        w_bar = (int) ceil(w * beta / (double) factor) * factor;
    }
    if (w_bar < factor) w_bar = factor;
    if (h_bar < factor) h_bar = factor;
    *out_w = w_bar;
    *out_h = h_bar;
}

static inline double bicubic_kernel_pillow(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

/* Pillow-compatible separable anti-aliased bicubic RGB8 resampler (22-bit fixed point). */
static uint8_t *resize_rgb8_pillow_bicubic(const uint8_t *src, int sw, int sh, int dw, int dh) {
    uint8_t *dst = malloc((size_t) dw * (size_t) dh * 3u);
    if (!dst) return NULL;
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t) dw * (size_t) dh * 3u);
        return dst;
    }

    uint8_t *horiz = malloc((size_t) dw * (size_t) sh * 3u);
    if (!horiz) { free(dst); return NULL; }

    /* Horizontal pass: sw -> dw */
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

    /* Vertical pass: sh -> dh */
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

int qwen4_vision_encode_rgb8(const qwen4_vision_ctx *ctx,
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

    uint8_t *resized = resize_rgb8_pillow_bicubic(rgb, width, height, rw, rh);
    if (!resized) return -1;

    const int wp = rw / ps;
    const int hp = rh / ps;
    const int nx = wp / mr;
    const int ny = hp / mr;
    const size_t n_pos = (size_t) wp * (size_t) hp;
    const size_t n_merged = (size_t) nx * (size_t) ny;
    const size_t n_embd = (size_t) ctx->n_embd;     /* 1152 */
    const size_t n_ffn  = (size_t) ctx->n_ffn;      /* 4304 */
    const size_t n_heads = (size_t) ctx->n_heads;   /* 16   */
    const size_t d_head  = (size_t) ctx->d_head;    /* 72   */

    float *patch_in = malloc(n_pos * 768u * sizeof(float));
    float *hidden   = malloc(n_pos * n_embd * sizeof(float));
    float *cur      = malloc(n_pos * n_embd * sizeof(float));
    float *qkv      = malloc(n_pos * 3u * n_embd * sizeof(float));
    float *attn_out = malloc(n_pos * n_embd * sizeof(float));
    float *ffn_buf  = malloc(n_pos * (n_ffn > 4608u ? n_ffn : 4608u) * sizeof(float));
    float *rope_cs  = malloc(n_pos * d_head * sizeof(float)); /* [n_pos, 36 cos + 36 sin] */
    float *result   = malloc(n_merged * (size_t) ctx->proj_dim * sizeof(float));

    int rc = -1;
    if (!patch_in || !hidden || !cur || !qkv || !attn_out || !ffn_buf || !rope_cs || !result) {
        goto cleanup;
    }

    /* 1. Extract 16x16 RGB patches directly in 2x2 spatial-merge order (ty, tx, dy, dx)
     *    and build 2D Vision RoPE tables (base = 10000.0, d_head/2 = 36 -> 18 y + 18 x). */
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
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_merged >= 16u)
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

                    /* Vision RoPE cache: [cos_y(0..17), cos_x(0..17), sin_y(0..17), sin_x(0..17)] */
                    float *cs = rope_cs + p * d_head;
                    int quarter = (int)(d_head / 4u); /* 18 */
                    int half    = (int)(d_head / 2u); /* 36 */
                    for (int k = 0; k < quarter; k++) {
                        float ty_ang = (float) py * inv_freq[k];
                        float tx_ang = (float) px * inv_freq[k];
                        cs[k]                   = cosf(ty_ang);
                        cs[quarter + k]         = cosf(tx_ang);
                        cs[half + k]            = sinf(ty_ang);
                        cs[half + quarter + k]  = sinf(tx_ang);
                    }
                }
            }
        }
    }
    free(resized);
    resized = NULL;

    /* 2. Patch linear projection [n_pos, 768] @ patch_w_sum^T + patch_b + ALIGN_CORNERS bilinear pos_embd */
    if (matmul_f32(patch_in, ctx->patch_w_sum, hidden, n_pos, n_embd, 768u) != 0)
        goto cleanup;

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
    const size_t half_dh = d_head / 2u; /* 36 */
    for (int il = 0; il < ctx->n_blocks; il++) {
        const qwen4_vis_block_t *blk = &ctx->blocks[il];

        layernorm_rows(hidden, cur, blk->ln1_w, blk->ln1_b, n_pos, n_embd, ctx->ln_eps);
        if (vis_linear(cur, blk->qkv_w, blk->qkv_type, blk->qkv_k_pad,
                       blk->qkv_b, qkv, n_pos, 3u * n_embd, n_embd) != 0)
            goto cleanup;

        /* Apply 2D Vision RoPE in-place on Q and K across all patches & heads */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_pos >= 16u)
#endif
        for (size_t p = 0; p < n_pos; p++) {
            const float *cs_c = rope_cs + p * d_head;
            const float *cs_s = cs_c + half_dh;
            float *qp = qkv + p * 3u * n_embd;
            float *kp = qp + n_embd;
            for (size_t h = 0; h < n_heads; h++) {
                float *qh = qp + h * d_head;
                float *kh = kp + h * d_head;
                for (size_t i = 0; i < half_dh; i++) {
                    float c = cs_c[i], s = cs_s[i];
                    float q0 = qh[i], q1 = qh[i + half_dh];
                    float k0 = kh[i], k1 = kh[i + half_dh];
                    qh[i]           = q0 * c - q1 * s;
                    qh[i + half_dh] = q0 * s + q1 * c;
                    kh[i]           = k0 * c - k1 * s;
                    kh[i + half_dh] = k0 * s + k1 * c;
                }
            }
        }

        /* Full bidirectional multi-head self-attention (L2-resident contiguous K_h & V_h per head) */
        {
            int attn_fail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:attn_fail)
#endif
            for (size_t h = 0; h < n_heads; h++) {
                float *kh_pack = malloc(n_pos * d_head * sizeof(float));
                float *vh_pack = malloc(n_pos * d_head * sizeof(float));
                float *scores  = malloc(n_pos * sizeof(float));
                if (!kh_pack || !vh_pack || !scores) {
                    free(kh_pack); free(vh_pack); free(scores);
                    attn_fail = 1;
                    continue;
                }
                for (size_t j = 0; j < n_pos; j++) {
                    memcpy(kh_pack + j * d_head, qkv + j * 3u * n_embd + n_embd + h * d_head,
                           d_head * sizeof(float));
                    memcpy(vh_pack + j * d_head, qkv + j * 3u * n_embd + 2u * n_embd + h * d_head,
                           d_head * sizeof(float));
                }
                for (size_t p = 0; p < n_pos; p++) {
                    const float *qh = qkv + p * 3u * n_embd + h * d_head;
                    float max_s = -INFINITY;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
                    __m256 q0 = _mm256_loadu_ps(qh +  0), q1 = _mm256_loadu_ps(qh +  8), q2 = _mm256_loadu_ps(qh + 16);
                    __m256 q3 = _mm256_loadu_ps(qh + 24), q4 = _mm256_loadu_ps(qh + 32), q5 = _mm256_loadu_ps(qh + 40);
                    __m256 q6 = _mm256_loadu_ps(qh + 48), q7 = _mm256_loadu_ps(qh + 56), q8 = _mm256_loadu_ps(qh + 64);
                    for (size_t j = 0; j < n_pos; j++) {
                        const float *kh = kh_pack + j * 72u;
                        __m256 s0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(kh +  0), _mm256_mul_ps(q1, _mm256_loadu_ps(kh +  8)));
                        __m256 s1 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kh + 16), _mm256_mul_ps(q3, _mm256_loadu_ps(kh + 24)));
                        __m256 s2 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(kh + 32), _mm256_mul_ps(q5, _mm256_loadu_ps(kh + 40)));
                        __m256 s3 = _mm256_fmadd_ps(q6, _mm256_loadu_ps(kh + 48), _mm256_mul_ps(q7, _mm256_loadu_ps(kh + 56)));
                        __m256 sa = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
                        sa = _mm256_fmadd_ps(q8, _mm256_loadu_ps(kh + 64), sa);
                        __m128 h128 = _mm_add_ps(_mm256_castps256_ps128(sa), _mm256_extractf128_ps(sa, 1));
                        h128 = _mm_hadd_ps(h128, h128); h128 = _mm_hadd_ps(h128, h128);
                        float sc = _mm_cvtss_f32(h128) * kq_scale;
                        scores[j] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    __m256 vmax = _mm256_set1_ps(max_s), vsum = _mm256_setzero_ps();
                    size_t j = 0;
                    for (; j + 8u <= n_pos; j += 8u) {
                        __m256 ve = vis_exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + j), vmax));
                        _mm256_storeu_ps(scores + j, ve);
                        vsum = _mm256_add_ps(vsum, ve);
                    }
                    __m128 hs = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
                    hs = _mm_hadd_ps(hs, hs); hs = _mm_hadd_ps(hs, hs);
                    float sum_e = _mm_cvtss_f32(hs);
                    for (; j < n_pos; j++) {
                        float e = expf(scores[j] - max_s);
                        scores[j] = e;
                        sum_e += e;
                    }
                    float inv_s = 1.0f / sum_e;
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps();
                    __m256 o3 = _mm256_setzero_ps(), o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                    __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps(), o8 = _mm256_setzero_ps();
                    for (j = 0; j < n_pos; j++) {
                        __m256 vw = _mm256_set1_ps(scores[j] * inv_s);
                        const float *vh = vh_pack + j * 72u;
                        o0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh +  0), o0);
                        o1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh +  8), o1);
                        o2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 16), o2);
                        o3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 24), o3);
                        o4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 32), o4);
                        o5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 40), o5);
                        o6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 48), o6);
                        o7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 56), o7);
                        o8 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vh + 64), o8);
                    }
                    float *oh = attn_out + p * n_embd + h * 72u;
                    _mm256_storeu_ps(oh +  0, o0); _mm256_storeu_ps(oh +  8, o1); _mm256_storeu_ps(oh + 16, o2);
                    _mm256_storeu_ps(oh + 24, o3); _mm256_storeu_ps(oh + 32, o4); _mm256_storeu_ps(oh + 40, o5);
                    _mm256_storeu_ps(oh + 48, o6); _mm256_storeu_ps(oh + 56, o7); _mm256_storeu_ps(oh + 64, o8);
#else
                    for (size_t j = 0; j < n_pos; j++) {
                        const float *kh = kh_pack + j * d_head;
                        float dot = 0.0f;
                        for (size_t d = 0; d < d_head; d++) dot += qh[d] * kh[d];
                        float sc = dot * kq_scale;
                        scores[j] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (size_t j = 0; j < n_pos; j++) {
                        float e = expf(scores[j] - max_s);
                        scores[j] = e;
                        sum_e += e;
                    }
                    float inv_s = 1.0f / sum_e;
                    float *oh = attn_out + p * n_embd + h * d_head;
                    for (size_t d = 0; d < d_head; d++) oh[d] = 0.0f;
                    for (size_t j = 0; j < n_pos; j++) {
                        float w = scores[j] * inv_s;
                        const float *vh = vh_pack + j * d_head;
                        for (size_t d = 0; d < d_head; d++) oh[d] += w * vh[d];
                    }
#endif
                }
                free(kh_pack);
                free(vh_pack);
                free(scores);
            }
            if (attn_fail) goto cleanup;
        }

        if (vis_linear(attn_out, blk->out_w, blk->out_type, blk->out_k_pad,
                       blk->out_b, cur, n_pos, n_embd, n_embd) != 0)
            goto cleanup;
        for (size_t i = 0; i < n_pos * n_embd; i++) hidden[i] += cur[i];

        layernorm_rows(hidden, cur, blk->ln2_w, blk->ln2_b, n_pos, n_embd, ctx->ln_eps);
        if (vis_linear(cur, blk->ffn_up_w, blk->ffn_up_type, blk->ffn_up_k_pad,
                       blk->ffn_up_b, ffn_buf, n_pos, n_ffn, n_embd) != 0)
            goto cleanup;
        gelu_tanh_inplace(ffn_buf, n_pos * n_ffn);
        if (vis_linear(ffn_buf, blk->ffn_down_w, blk->ffn_down_type, blk->ffn_down_k_pad,
                       blk->ffn_down_b, cur, n_pos, n_embd, n_ffn) != 0)
            goto cleanup;
        for (size_t i = 0; i < n_pos * n_embd; i++) hidden[i] += cur[i];
    }

    /* 4. Post-LayerNorm on [n_pos, 1152], then 2x2 merger [n_merged, 4608] -> GELU -> [n_merged, 2048] */
    layernorm_rows(hidden, cur, ctx->post_ln_w, ctx->post_ln_b, n_pos, n_embd, ctx->ln_eps);
    {
        const size_t merged_dim = n_embd * 4u; /* 4608: 4 patches per 2x2 block already contiguous in `cur`! */
        if (vis_linear(cur, ctx->mm0_w, ctx->mm0_type, ctx->mm0_k_pad,
                       ctx->mm0_b, ffn_buf, n_merged, merged_dim, merged_dim) != 0)
            goto cleanup;
        gelu_tanh_inplace(ffn_buf, n_merged * merged_dim);
        if (vis_linear(ffn_buf, ctx->mm2_w, ctx->mm2_type, ctx->mm2_k_pad,
                       ctx->mm2_b, result, n_merged, (size_t) ctx->proj_dim, merged_dim) != 0)
            goto cleanup;
    }

    *out_embd = result;
    *out_nx = nx;
    *out_ny = ny;
    result = NULL;
    rc = 0;

cleanup:
    free(resized);
    free(patch_in);
    free(hidden);
    free(cur);
    free(qkv);
    free(attn_out);
    free(ffn_buf);
    free(rope_cs);
    free(result);
    return rc;
}

int qwen4_vision_encode_memory(const qwen4_vision_ctx *ctx,
                               const uint8_t *img_bytes, size_t img_len,
                               int64_t min_pixels, int64_t max_pixels,
                               float **out_embd, int *out_nx, int *out_ny) {
    if (!ctx || !img_bytes || img_len == 0 || img_len > (size_t) INT32_MAX) return -1;
    int w = 0, h = 0, comp = 0;
    stbi_uc *rgb = stbi_load_from_memory(img_bytes, (int) img_len, &w, &h, &comp, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        return -1;
    }
    int rc = qwen4_vision_encode_rgb8(ctx, rgb, w, h, min_pixels, max_pixels, out_embd, out_nx, out_ny);
    stbi_image_free(rgb);
    return rc;
}

int qwen4_vision_encode_file(const qwen4_vision_ctx *ctx,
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
