#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "engine.h"
#include "npu_prefill.h"
#include "hw_caps.h"
#include "quant.h"
#include "quant_simd.h"
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif
#include "quant_sve.h"
static inline int moe_madd_check_2048_neon(float *dst, const float *eo, float w) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t bad = vdupq_n_u32(0u);
    float32x4_t vw = vdupq_n_f32(w);
    for (int d = 0; d < QWEN4_N_EMBD; d += 8) {
        float32x4_t v0 = vfmaq_f32(vld1q_f32(dst + d + 0), vld1q_f32(eo + d + 0), vw);
        float32x4_t v1 = vfmaq_f32(vld1q_f32(dst + d + 4), vld1q_f32(eo + d + 4), vw);
        vst1q_f32(dst + d + 0, v0);
        vst1q_f32(dst + d + 4, v1);
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask));
        bad = vorrq_u32(bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask));
    }
    return vmaxvq_u32(bad) != 0u ? -1 : 0;
}
#endif
#if defined(__x86_64__)
#include <immintrin.h>
#include "quant_simd.h"
#define ENGINE_AVX2 __attribute__((target("avx2")))
static ENGINE_AVX2 inline int moe_madd_check_2048_x86(float *dst, const float *eo, float w) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    __m256 vw = _mm256_set1_ps(w);
    for (int d = 0; d < QWEN4_N_EMBD; d += 16) {
        __m256 y0 = _mm256_add_ps(_mm256_loadu_ps(dst + d + 0), _mm256_mul_ps(vw, _mm256_loadu_ps(eo + d + 0)));
        __m256 y1 = _mm256_add_ps(_mm256_loadu_ps(dst + d + 8), _mm256_mul_ps(vw, _mm256_loadu_ps(eo + d + 8)));
        _mm256_storeu_ps(dst + d + 0, y0);
        _mm256_storeu_ps(dst + d + 8, y1);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(y1), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : -1;
}

static ENGINE_AVX2 inline int check_finite_f32_x86(const float *buf, size_t n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 15u < n; i += 16u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + i + 8u));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask));
    }
    if (!_mm256_testz_si256(bad, bad)) return -1;
    for (; i < n; i++) if (!isfinite(buf[i])) return -1;
    return 0;
}

static __attribute__((target("avx2,fma"))) inline float engine_dot2048_x86(const float *a, const float *b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 2048; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  0), _mm256_loadu_ps(b + i +  0), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i +  8), _mm256_loadu_ps(b + i +  8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 st = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 l = _mm_add_ps(_mm256_castps256_ps128(st), _mm256_extractf128_ps(st, 1));
    l = _mm_hadd_ps(l, l);
    l = _mm_hadd_ps(l, l);
    return _mm_cvtss_f32(l);
}
#endif
static inline int check_finite_f32_buf(const float *buf, size_t n) {
#if defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_avx2) return check_finite_f32_x86(buf, n);
#endif
    for (size_t i = 0; i < n; i++) if (!isfinite(buf[i])) return -1;
    return 0;
}

static inline void moe_swiglu_apply(float *dst, const float *gs, const float *us, size_t n) {
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->silu_vec) {
        xk->silu_vec(dst, gs, n);
        for (size_t i = 0; i < n; i++) dst[i] *= us[i];
        return;
    }
#elif defined(__aarch64__)
    if (qwen4_compact_hc_enabled()) {
        cix_silu_vec_neon(dst, gs, n);
        size_t i = 0;
        for (; i + 4u <= n; i += 4u) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), vld1q_f32(us + i)));
        }
        for (; i < n; i++) dst[i] *= us[i];
        return;
    }
#endif
    for (size_t i = 0; i < n; i++) {
        float g = gs[i];
        dst[i] = (g / (1.0f + expf(-g))) * us[i];
    }
}
#if !defined(__x86_64__)
#endif
static inline int moe_madd_check_2048(float *dst, const float *eo, float w) {
#if defined(__x86_64__)
    if (qwen4_x86_get_kernels()->has_avx2) return moe_madd_check_2048_x86(dst, eo, w);
#elif defined(__aarch64__)
    return moe_madd_check_2048_neon(dst, eo, w);
#endif
    for (int d = 0; d < QWEN4_N_EMBD; d++) {
        dst[d] += w * eo[d];
        if (!isfinite(dst[d])) return -1;
    }
    return 0;
}
#ifdef _OPENMP
#include <omp.h>
#endif

static const void *engine_require_matrix(const gguf_model_set *set, const char *name,
                                         uint32_t ndim, const uint64_t *dims,
                                         uint32_t *out_type) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard || t->ndim != ndim || !ggml_is_supported_linear_type(t->type)) return NULL;
    for (uint32_t d = 0; d < ndim; d++) if (t->dims[d] != dims[d]) return NULL;
    if (out_type) *out_type = t->type;
    return gguf_tensor_ptr(shard, t);
}

static double profile_now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

#if defined(QWEN4_HAVE_XE) && defined(__linux__)
static void xe_drop_gguf_span(const gguf_model_set *set, const void *ptr, size_t len) {
    long pg_l = sysconf(_SC_PAGESIZE);
    if (!set || !ptr || !len || pg_l <= 0) return;
    const size_t pg = (size_t) pg_l;
    const uintptr_t p = (uintptr_t) ptr;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_file *sh = &set->shards[s];
        const uintptr_t sb = (uintptr_t) sh->base;
        if (!sh->base || p < sb || p - sb >= sh->file_size) continue;
        uintptr_t beg = (p + pg - 1u) & ~(pg - 1u);
        uintptr_t end = (p + len) & ~(pg - 1u);
        if (end > beg) {
            /* Unmap PTEs first so folio_mapped() == 0, then evict clean file page cache. */
            (void) madvise((void *) beg, (size_t)(end - beg), MADV_DONTNEED);
            if (sh->fd >= 0) {
                (void) posix_fadvise(sh->fd, (off_t)(beg - sb), (off_t)(end - beg), POSIX_FADV_DONTNEED);
            }
        }
        break;
    }
}
#endif

int forward_pass_init(forward_pass_ctx *ctx, const gguf_model_set *set,
                      size_t cache_slots, size_t cache_bytes) {
    if (!ctx || !set || set->n_shards <= 0) return -1;
    memset(ctx, 0, sizeof(*ctx));

    ctx->num_blocks = QWEN4_N_BLOCKS;
    ctx->hidden_dim = QWEN4_N_EMBD;
    ctx->intermediate_dim = QWEN4_FFN_EXP;
    ctx->vocab_size = QWEN4_VOCAB_SIZE;
    ctx->num_experts = QWEN4_N_EXPERTS;
    ctx->rms_eps = QWEN4_DEFAULT_RMS_EPS;
    ctx->expert_weights_scale = 1.0f;

    /* Read checkpoint hparams when present in shard 0 KV section */
    float kv_eps = 0.0f, kv_scale = 0.0f;
    if (gguf_set_get_f32(set, "qwen4exp.attention.layer_norm_rms_epsilon", &kv_eps) == 0 && kv_eps > 0.0f) {
        ctx->rms_eps = kv_eps;
    }
    if (gguf_set_get_f32(set, "qwen4exp.expert_weights_scale", &kv_scale) == 0 && kv_scale > 0.0f) {
        ctx->expert_weights_scale = kv_scale;
    }

    const uint64_t embd_dims[2] = {QWEN4_N_EMBD, QWEN4_VOCAB_SIZE};
    ctx->token_embd_weight = (const uint8_t *) engine_require_matrix(set, "token_embd.weight",
                                                                      2, embd_dims, &ctx->token_embd_type);
    ctx->output_weight = (const uint8_t *) engine_require_matrix(set, "output.weight",
                                                                 2, embd_dims, &ctx->output_type);
    if (!ctx->token_embd_weight || !ctx->output_weight) goto fail;

    if (hc_bind_head(&ctx->output_hc, set, ctx->rms_eps) != 0) goto fail;

    if (cache_bytes == 0) cache_bytes = qwen4_default_cache_bytes();
    if (cache_slots == 0) cache_slots = qwen4_default_cache_slots(cache_bytes);
    if (expert_cache_init(&ctx->expert_cache, cache_slots, cache_bytes) != 0) goto fail;

    const uint64_t router_dims[2] = {QWEN4_N_EMBD, QWEN4_N_EXPERTS};
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        qwen4_block_ctx *blk = &ctx->blocks[b];
        blk->is_qsa = qwen4_is_qsa_block(b);

        if (ple_init(&blk->ple, set, b) != 0) goto fail;
        if (hc_bind_stage(&blk->hc_attn, set, b, 0, ctx->rms_eps) != 0) goto fail;
        if (hc_bind_stage(&blk->hc_ffn,  set, b, 1, ctx->rms_eps) != 0) goto fail;

        if (blk->is_qsa) {
            if (attention_init(&blk->qsa, set, b, ctx->rms_eps) != 0) goto fail;
        } else {
            if (ssm_init(&blk->ssm, set, b, ctx->rms_eps) != 0) goto fail;
        }

        char rname[64];
        snprintf(rname, sizeof(rname), "blk.%d.ffn_gate_inp.weight", b);
        const float *rw = gguf_set_require_tensor(set, rname, GGML_T_F32, 2, router_dims, NULL);
        if (!rw || expert_router_init(&blk->router, rw, b, ctx->expert_weights_scale) != 0) goto fail;

        if (shared_expert_init_set(&blk->shared_expert, set, b) != 0) goto fail;

        size_t gs = 0, us = 0, ds = 0;
        const void *gd = NULL, *ud = NULL, *dd = NULL;
        if (layer_load_experts_set_ex(set, b,
                                       &gd, &gs, &blk->gate_exp_type,
                                       &ud, &us, &blk->up_exp_type,
                                       &dd, &ds, &blk->down_exp_type) != 0) goto fail;
        blk->gate_exp_stride = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD * QWEN4_FFN_EXP);
        blk->up_exp_stride = ggml_weight_row_bytes(blk->up_exp_type, QWEN4_N_EMBD * QWEN4_FFN_EXP);
        blk->down_exp_stride = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP * QWEN4_N_EMBD);
        if (!blk->gate_exp_stride || !blk->up_exp_stride || !blk->down_exp_stride ||
            gs != QWEN4_N_EXPERTS * blk->gate_exp_stride ||
            us != QWEN4_N_EXPERTS * blk->up_exp_stride ||
            ds != QWEN4_N_EXPERTS * blk->down_exp_stride) goto fail;
        blk->gate_exps = (const uint8_t *) gd;
        blk->up_exps   = (const uint8_t *) ud;
        blk->down_exps = (const uint8_t *) dd;
#if defined(QWEN4_HAVE_XE)
        if (qwen4_xe_is_enabled() &&
            ((blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) ||
             (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K)) &&
            blk->down_exp_type == GGML_T_Q4_K) {
            const uint8_t *ag = NULL, *au = NULL, *ad = NULL;
            if (qwen4_xe_setup_moe_arena((const uint8_t *) gd, gs,
                                         (const uint8_t *) ud, us,
                                         (const uint8_t *) dd, ds,
                                         &ag, &au, &ad) == 0) {
                blk->gate_exps = ag;
                blk->up_exps   = au;
                blk->down_exps = ad;
#if defined(__linux__)
                xe_drop_gguf_span(set, gd, gs);
                xe_drop_gguf_span(set, ud, us);
                xe_drop_gguf_span(set, dd, ds);
#endif
            }
        }
        if (qwen4_xe_is_enabled()) {
            const uint8_t *d_srcs[2];
            size_t         d_lens[2];
            const uint8_t *d_outs[2];
            int            d_kinds[2];
            size_t         nd = 0;

            if (blk->is_qsa) {
                if (blk->qsa.q_type == GGML_T_Q8_0 && blk->qsa.q_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->qsa.q_weight;
                    d_lens[nd] = 8192u * (2048u / 32u) * 34u;
                    d_kinds[nd++] = 0;
                }
                if (blk->qsa.output_type == GGML_T_Q8_0 && blk->qsa.output_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->qsa.output_weight;
                    d_lens[nd] = 2048u * (4096u / 32u) * 34u;
                    d_kinds[nd++] = 1;
                }
            } else {
                if (blk->ssm.qkv_gate_type == GGML_T_Q8_0 && blk->ssm.qkv_gate_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->ssm.qkv_gate_weight;
                    d_lens[nd] = 12288u * (2048u / 32u) * 34u;
                    d_kinds[nd++] = 2;
                }
                if (blk->ssm.out_type == GGML_T_Q8_0 && blk->ssm.out_weight) {
                    d_srcs[nd] = (const uint8_t *) blk->ssm.out_weight;
                    d_lens[nd] = 2048u * (4096u / 32u) * 34u;
                    d_kinds[nd++] = 3;
                }
            }
            if (nd > 0 && qwen4_xe_setup_dense_spans(nd, d_srcs, d_lens, d_outs) == 0) {
                for (size_t di = 0; di < nd; di++) {
                    switch (d_kinds[di]) {
                        case 0: blk->qsa.q_weight        = d_outs[di]; break;
                        case 1: blk->qsa.output_weight   = d_outs[di]; break;
                        case 2: blk->ssm.qkv_gate_weight = d_outs[di]; break;
                        case 3: blk->ssm.out_weight      = d_outs[di]; break;
                    }
#if defined(__linux__)
                    xe_drop_gguf_span(set, d_srcs[di], d_lens[di]);
#endif
                }
            }
        }
#endif
    }

#if defined(QWEN4_HAVE_XE)
    if (qwen4_xe_is_enabled() && ctx->output_type == GGML_T_Q8_0 && ctx->output_weight) {
        const uint8_t *h_src = ctx->output_weight;
        const size_t   h_len = (size_t) ctx->vocab_size * (QWEN4_N_EMBD / 32u) * 34u;
        const uint8_t *h_out = NULL;
        if (qwen4_xe_setup_dense_spans(1u, &h_src, &h_len, &h_out) == 0 && h_out) {
            ctx->output_weight = h_out;
#if defined(__linux__)
            xe_drop_gguf_span(set, h_src, h_len);
#endif
        }
    }
#endif

    size_t ctx_cap = QWEN4_DEFAULT_CONTEXT;
    {
        const char *env_ctx = getenv("QWEN4_CTX_SIZE");
        if (env_ctx && *env_ctx) {
            long v = strtol(env_ctx, NULL, 10);
            if (v >= 512 && v <= 1048576) ctx_cap = (size_t) v;
        }
    }
    ctx->context_len = ctx_cap;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            ctx->kv_cache[b] = qwen4_attention_state_create(ctx_cap);
            if (!ctx->kv_cache[b]) goto fail;
        } else {
            ctx->ssm_state[b] = qwen4_recurrent_state_create();
            if (!ctx->ssm_state[b]) goto fail;
        }
    }

    /* Under `--compact-hc` (`QWEN4_COMPACT_HC=1`), pre-pack 2-bit `output_q2h` (`151.5 MiB`,
     * shared zero-copy with `qwen4_mtp_ctx`!) so trunk decode cuts `output.weight` LPDDR5
     * traffic by 3.57x (`540 -> 151.5 MiB`, saving ~7 ms/pass); `check-shards` stays bit-exact! */
    {
        if (qwen4_compact_hc_enabled() &&
            ctx->output_type == GGML_T_Q8_0 && ctx->vocab_size == QWEN4_VOCAB_SIZE &&
            !getenv("QWEN4_MTP_FULL_Q8_HEAD") && !getenv("QWEN4_TRUNK_FULL_Q8_HEAD")) {
            size_t q2h_bytes = (size_t) QWEN4_VOCAB_SIZE * q2h_row_bytes(QWEN4_N_EMBD);
            uint8_t *q2h = qwen4_alloc_huge(q2h_bytes);
            if (q2h) {
                if (q2h_pack_from_q8_0(ctx->output_weight, q2h, QWEN4_VOCAB_SIZE, QWEN4_N_EMBD) == 0) {
                    ctx->owned_output_q2h = q2h;
                    ctx->output_q2h = q2h;
                } else {
                    free(q2h);
                }
            }
        }
    }
    return 0;

fail:
    forward_pass_cleanup(ctx);
    return -1;
}

static inline int qwen4_ssm_slot(int b) {
    return b - (b / 4);
}

void forward_pass_reset(forward_pass_ctx *ctx) {
    if (!ctx) return;
    ctx->pos = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) qwen4_attention_state_reset(ctx->kv_cache[b]);
        else qwen4_recurrent_state_reset(ctx->ssm_state[b]);
    }
}

int forward_pass_truncate_kv(forward_pass_ctx *ctx, int new_pos) {
    if (!ctx || new_pos < 0 || new_pos > ctx->pos) return -1;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            if (qwen4_attention_state_truncate(ctx->kv_cache[b], (size_t) new_pos) != 0)
                return -1;
        }
    }
    ctx->pos = new_pos;
    return 0;
}

void qwen4_checkpoint_release(qwen4_state_checkpoint *ckpt) {
    if (!ckpt) return;
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        ssm_cow_snap_release(&ckpt->ssm[s]);
    }
    free(ckpt->kv_tail_blob);
    ckpt->kv_tail_blob   = NULL;
    ckpt->kv_tail_floats = 0;
    ckpt->in_live_kv     = 0;
    ckpt->kv_tail_from   = 0;
    ckpt->kv_has_mtp     = 0;
    ckpt->priority       = 0;
    ckpt->role           = 0;
    ckpt->valid          = 0;
}

int qwen4_checkpoint_save(const forward_pass_ctx *ctx, const float *mtp_pending_h,
                          qwen4_state_checkpoint *ckpt) {
    if (!ctx || !ckpt || ctx->pos < 0) return -1;
    qwen4_checkpoint_release(ckpt);
    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(ckpt->ssm[s].conv_history, st->conv_history, sizeof(st->conv_history));
        ssm_cow_snap_retain(st, &ckpt->ssm[s]);
    }
    memset(&ckpt->ple, 0, sizeof(ckpt->ple));
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            const qwen4_recurrent_state *st = (const qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(ckpt->ple.ple_conv_history, st->ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(ckpt->ple.ple_prev_tokens, st->ple_prev_tokens, sizeof(st->ple_prev_tokens));
            ckpt->ple.ple_prev_count = st->ple_prev_count;
            break;
        }
    }
    if (mtp_pending_h) {
        memcpy(ckpt->mtp_pending_h, mtp_pending_h, QWEN4_HC_DIM * sizeof(float));
    } else {
        memset(ckpt->mtp_pending_h, 0, sizeof(ckpt->mtp_pending_h));
    }
    ckpt->pos        = ctx->pos;
    ckpt->in_live_kv = 1;
    ckpt->priority   = 1;
    ckpt->valid      = 1;
    return 0;
}

int qwen4_checkpoint_restore(forward_pass_ctx *ctx, float *mtp_pending_h_out,
                             const qwen4_state_checkpoint *ckpt) {
    if (!ctx || !ckpt || !ckpt->valid || ckpt->pos < 0 || ckpt->pos > ctx->pos) return -1;
    if (forward_pass_truncate_kv(ctx, ckpt->pos) != 0) return -1;

    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &ckpt->ssm[s]) != 0) return -1;
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, ckpt->ple.ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens, ckpt->ple.ple_prev_tokens, sizeof(st->ple_prev_tokens));
            st->ple_prev_count = ckpt->ple.ple_prev_count;
            break;
        }
    }
    if (mtp_pending_h_out) {
        memcpy(mtp_pending_h_out, ckpt->mtp_pending_h, QWEN4_HC_DIM * sizeof(float));
    }
    return 0;
}

int forward_pass_fast_forward_accepted(forward_pass_ctx *ctx,
                                       const qwen4_state_checkpoint *post_t0_ckpt,
                                       const int *draft_tokens, int accepted) {
    if (!ctx || !post_t0_ckpt || !post_t0_ckpt->valid || !draft_tokens || accepted <= 0)
        return -1;
    const int target_pos = post_t0_ckpt->pos + accepted;
    if (post_t0_ckpt->pos < 0 || target_pos > ctx->pos) return -1;

    /* 1. Truncate QSA KV/indexer caches directly to `target_pos` (already computed causally!) */
    if (forward_pass_truncate_kv(ctx, target_pos) != 0) return -1;

    /* 2. Restore recurrent + PLE state to post-t=0 (`post_t0_ckpt->pos`), then fast-forward
     *    only the L2-resident GDN states + PLE history across `accepted` verified steps! */
    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, post_t0_ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &post_t0_ckpt->ssm[s]) != 0) return -1;
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, post_t0_ckpt->ple.ple_conv_history,
                   sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens, post_t0_ckpt->ple.ple_prev_tokens,
                   sizeof(st->ple_prev_tokens));
            st->ple_prev_count = post_t0_ckpt->ple.ple_prev_count;
            if (ple_fast_forward(&ctx->blocks[b].ple, st, draft_tokens, (size_t) accepted) != 0)
                return -1;
            break;
        }
    }
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        if (ssm_fast_forward(&ctx->blocks[b].ssm, ctx->ssm_state[b], accepted) != 0)
            return -1;
    }
    ctx->pos = target_pos;
    return 0;
}

int forward_pass_select_tree2_branch2(forward_pass_ctx *ctx,
                                      const qwen4_state_checkpoint *post_t0_ckpt,
                                      int alt_tok0) {
    if (!ctx || !post_t0_ckpt || !post_t0_ckpt->valid) return -1;
    const int pos_t0 = post_t0_ckpt->pos - 1;
    if (pos_t0 < 0) return -1;

    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].is_qsa) {
            if (attention_commit_tree2_branch2(&ctx->blocks[b].qsa, ctx->kv_cache[b], pos_t0) != 0)
                return -1;
        }
    }

    int ssm_blocks[QWEN4_N_SSM_BLOCKS];
    int n_ssm = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (!ctx->blocks[b].is_qsa) ssm_blocks[n_ssm++] = b;
    }
    if (n_ssm != QWEN4_N_SSM_BLOCKS) return -1;

    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        ssm_ctx *sc = &ctx->blocks[b].ssm;
        if (!sc->verify_qkv || !sc->verify_conv || !sc->verify_gates || !sc->verify_betas || sc->verify_len < 3u)
            return -1;
        memcpy(sc->verify_qkv   + 1u * QWEN4_SSM_CONV_CHANNELS, sc->verify_qkv   + 2u * QWEN4_SSM_CONV_CHANNELS, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(sc->verify_conv  + 1u * QWEN4_SSM_CONV_CHANNELS, sc->verify_conv  + 2u * QWEN4_SSM_CONV_CHANNELS, QWEN4_SSM_CONV_CHANNELS * sizeof(float));
        memcpy(sc->verify_gates + 1u * QWEN4_SSM_V_HEADS,       sc->verify_gates + 2u * QWEN4_SSM_V_HEADS,       QWEN4_SSM_V_HEADS * sizeof(float));
        memcpy(sc->verify_betas + 1u * QWEN4_SSM_V_HEADS,       sc->verify_betas + 2u * QWEN4_SSM_V_HEADS,       QWEN4_SSM_V_HEADS * sizeof(float));
        qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
        memcpy(st->conv_history, post_t0_ckpt->ssm[s].conv_history, sizeof(st->conv_history));
        if (ssm_cow_restore_from_snap(st, &post_t0_ckpt->ssm[s]) != 0) return -1;
    }
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (ctx->blocks[b].ple.enabled && ctx->ssm_state[b]) {
            ple_ctx *pc = &ctx->blocks[b].ple;
            if (!pc->verify_norm_hist || pc->verify_cap < 3u) return -1;
            memcpy(pc->verify_norm_hist + 1u * QWEN4_HC_DIM,
                   pc->verify_norm_hist + 2u * QWEN4_HC_DIM,
                   QWEN4_HC_DIM * sizeof(float));
            qwen4_recurrent_state *st = (qwen4_recurrent_state *) ctx->ssm_state[b];
            memcpy(st->ple_conv_history, post_t0_ckpt->ple.ple_conv_history, sizeof(st->ple_conv_history));
            memcpy(st->ple_prev_tokens,  post_t0_ckpt->ple.ple_prev_tokens,  sizeof(st->ple_prev_tokens));
            st->ple_prev_count = post_t0_ckpt->ple.ple_prev_count;
            if (ple_fast_forward(pc, st, &alt_tok0, 1u) != 0) return -1;
            break;
        }
    }
    for (int s = 0; s < QWEN4_N_SSM_BLOCKS; s++) {
        int b = ssm_blocks[s];
        if (ssm_fast_forward(&ctx->blocks[b].ssm, ctx->ssm_state[b], 1) != 0) return -1;
    }
    ctx->pos = post_t0_ckpt->pos + 1;
    return 0;
}

void forward_pass_engram_stats(const forward_pass_ctx *ctx, uint64_t *hits, uint64_t *misses) {
    uint64_t h = 0, m = 0;
    if (ctx) {
        for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
            if (ctx->blocks[b].ple.enabled) {
                h += ctx->blocks[b].ple.engram_hits;
                m += ctx->blocks[b].ple.engram_misses;
            }
        }
    }
    if (hits) *hits = h;
    if (misses) *misses = m;
}

void forward_pass_cleanup(forward_pass_ctx *ctx) {
    if (!ctx) return;
    hc_cleanup(&ctx->output_hc);
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        ple_cleanup(&ctx->blocks[b].ple);
        hc_cleanup(&ctx->blocks[b].hc_attn);
        hc_cleanup(&ctx->blocks[b].hc_ffn);
        attention_cleanup(&ctx->blocks[b].qsa);
        ssm_cleanup(&ctx->blocks[b].ssm);
        expert_router_cleanup(&ctx->blocks[b].router);
        shared_expert_cleanup(&ctx->blocks[b].shared_expert);
        qwen4_attention_state_free(ctx->kv_cache[b]);
        ctx->kv_cache[b] = NULL;
        qwen4_recurrent_state_free(ctx->ssm_state[b]);
        ctx->ssm_state[b] = NULL;
    }
    expert_cache_cleanup(&ctx->expert_cache);
#if defined(QWEN4_HAVE_XE)
    qwen4_xe_release_moe_arenas();
#endif

    free(ctx->owned_output_q2h);
    free(ctx->ws_streams);
    free(ctx->ws_mixed);
    free(ctx->ws_inject);
    free(ctx->ws_blk_out);
    free(ctx->ws_last_norm);
    free(ctx->moe_scores);
    free(ctx->moe_sel_ids);
    free(ctx->moe_sel_w);
    free(ctx->moe_sh_out);
    free(ctx->moe_npu_accum);
    free(ctx->moe_all_q8k);
    free(ctx->moe_act_all);
    free(ctx->moe_act_q8k);
    free(ctx->moe_assign_tok);
    free(ctx->moe_assign_slot);
    free(ctx->moe_all_exp_out);
    free(ctx->moe_accel_tiles);
    memset(ctx, 0, sizeof(*ctx));
}

static int engine_ensure_pass_ws(forward_pass_ctx *ctx, size_t T, size_t logit_rows) {
    if (T > ctx->ws_seq_cap) {
        size_t cap = ctx->ws_seq_cap ? ctx->ws_seq_cap * 2u : 64u;
        while (cap < T) cap *= 2u;
        float *s = realloc(ctx->ws_streams, cap * QWEN4_HC_DIM * sizeof(float));
        float *m = realloc(ctx->ws_mixed,   cap * QWEN4_N_EMBD * sizeof(float));
        float *i = realloc(ctx->ws_inject,  cap * QWEN4_HC_STREAMS * sizeof(float));
        float *b = realloc(ctx->ws_blk_out, cap * QWEN4_N_EMBD * sizeof(float));
        if (s) ctx->ws_streams = s;
        if (m) ctx->ws_mixed   = m;
        if (i) ctx->ws_inject  = i;
        if (b) ctx->ws_blk_out = b;
        if (!s || !m || !i || !b) return -1;
        qwen4_advise_huge(s, cap * QWEN4_HC_DIM * sizeof(float));
        qwen4_advise_huge(m, cap * QWEN4_N_EMBD * sizeof(float));
        qwen4_advise_huge(b, cap * QWEN4_N_EMBD * sizeof(float));
        ctx->ws_seq_cap = cap;
    }
    if (logit_rows > ctx->ws_logit_cap) {
        size_t lcap = ctx->ws_logit_cap ? ctx->ws_logit_cap * 2u : 8u;
        while (lcap < logit_rows) lcap *= 2u;
        float *ln = realloc(ctx->ws_last_norm, lcap * QWEN4_N_EMBD * sizeof(float));
        if (!ln) return -1;
        ctx->ws_last_norm = ln;
        ctx->ws_logit_cap = lcap;
    }
    return 0;
}

static int engine_ensure_moe_ws(forward_pass_ctx *ctx, size_t n_rows) {
    if (n_rows <= ctx->moe_ws_cap) return 0;
    size_t cap = ctx->moe_ws_cap ? ctx->moe_ws_cap * 2u : 64u;
    while (cap < n_rows) cap *= 2u;
    const size_t total_assign = cap * QWEN4_TOP_K;
    const size_t q8k_in_row   = (QWEN4_N_EMBD / 256u) * 292u;
    const size_t q8k_act_row  = (QWEN4_FFN_EXP / 256u) * 292u;
    const size_t max_tiles    = (total_assign / 4u) + 256u;

    float        *sc  = realloc(ctx->moe_scores,      cap * QWEN4_N_EXPERTS * sizeof(float));
    int          *sid = realloc(ctx->moe_sel_ids,     total_assign * sizeof(int));
    float        *sw  = realloc(ctx->moe_sel_w,       total_assign * sizeof(float));
    float        *sho = realloc(ctx->moe_sh_out,      cap * QWEN4_N_EMBD * sizeof(float));
    float        *npa = realloc(ctx->moe_npu_accum,   cap * QWEN4_N_EMBD * sizeof(float));
    uint8_t      *aq  = realloc(ctx->moe_all_q8k,     cap * q8k_in_row);
    float        *aa  = realloc(ctx->moe_act_all,     total_assign * QWEN4_FFN_EXP * sizeof(float));
    uint8_t      *acq = realloc(ctx->moe_act_q8k,     total_assign * q8k_act_row);
    size_t       *at  = realloc(ctx->moe_assign_tok,  total_assign * sizeof(size_t));
    int          *as  = realloc(ctx->moe_assign_slot, total_assign * sizeof(int));
    float        *aeo = realloc(ctx->moe_all_exp_out, total_assign * QWEN4_N_EMBD * sizeof(float));
    const size_t tile_bytes = max_tiles * sizeof(npu_moe_tile);
    void *ntl = tile_bytes > ctx->moe_accel_bytes
              ? realloc(ctx->moe_accel_tiles, tile_bytes) : ctx->moe_accel_tiles;

    if (sc)  ctx->moe_scores      = sc;
    if (sid) ctx->moe_sel_ids     = sid;
    if (sw)  ctx->moe_sel_w       = sw;
    if (sho) ctx->moe_sh_out      = sho;
    if (npa) ctx->moe_npu_accum   = npa;
    if (aq)  ctx->moe_all_q8k     = aq;
    if (aa)  ctx->moe_act_all     = aa;
    if (acq) ctx->moe_act_q8k     = acq;
    if (at)  ctx->moe_assign_tok  = at;
    if (as)  ctx->moe_assign_slot = as;
    if (aeo) ctx->moe_all_exp_out = aeo;
    if (ntl) {
        ctx->moe_accel_tiles = ntl;
        if (tile_bytes > ctx->moe_accel_bytes) ctx->moe_accel_bytes = tile_bytes;
    }
    if (!sc || !sid || !sw || !sho || !npa || !aq || !aa || !acq || !at || !as || !aeo || !ntl) {
        return -1;
    }
    qwen4_advise_huge(aa,  total_assign * QWEN4_FFN_EXP * sizeof(float));
    qwen4_advise_huge(acq, total_assign * q8k_act_row);
    qwen4_advise_huge(aeo, total_assign * QWEN4_N_EMBD * sizeof(float));
    ctx->moe_ws_cap = cap;
    return 0;
}

int engine_embed_token(const forward_pass_ctx *ctx, int token_id, float *out_embd_2048) {
    if (!ctx || !ctx->token_embd_weight || !out_embd_2048) return -1;
    if (token_id < 0 || token_id >= ctx->vocab_size) return -1;

    size_t row_bytes = ggml_weight_row_bytes(ctx->token_embd_type, (size_t) ctx->hidden_dim);
    if (row_bytes == 0) return -1;
    const uint8_t *row_ptr = ctx->token_embd_weight + (size_t) token_id * row_bytes;
    return ggml_dequant_row_f32(ctx->token_embd_type, row_ptr, out_embd_2048,
                                (size_t) ctx->hidden_dim);
}

static int run_packed_expert_rows(const uint8_t *x_q8k, size_t cnt,
                                  const uint8_t *gw, uint32_t gw_type,
                                  const uint8_t *uw, uint32_t uw_type,
                                  const uint8_t *dw, uint32_t dw_type, float *out_rows) {
    const size_t q8k_act_row = (QWEN4_FFN_EXP / 256u) * 292u;
    float gate_stack[32 * QWEN4_FFN_EXP];
    float up_stack[32 * QWEN4_FFN_EXP];
    float act_stack[32 * QWEN4_FFN_EXP];
    uint8_t aq8_stack[32 * (QWEN4_FFN_EXP / 256u) * 292u];
    float   *gate_out = cnt <= 32 ? gate_stack : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float   *up_out   = cnt <= 32 ? up_stack   : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    float   *act      = cnt <= 32 ? act_stack  : malloc(cnt * QWEN4_FFN_EXP * sizeof(float));
    uint8_t *act_q8k  = cnt <= 32 ? aq8_stack  : malloc(cnt * q8k_act_row);
    int rc = -1;
    if (!gw || !uw || !dw || !gate_out || !up_out || !act || !act_q8k) goto out;
    if (gw_type == uw_type && gw_type == GGML_T_Q2_K) {
        if (matmul_dual_q2k_q8k_prequant(x_q8k, gw, uw, gate_out, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            goto out;
    } else if (gw_type == uw_type && gw_type == GGML_T_Q4_K) {
        if (matmul_dual_q4k_q8k_prequant(x_q8k, gw, uw, gate_out, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0)
            goto out;
    } else if (matmul_q8k_any_prequant(x_q8k, gw, gw_type, gate_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0 ||
               matmul_q8k_any_prequant(x_q8k, uw, uw_type, up_out, cnt, QWEN4_FFN_EXP, QWEN4_N_EMBD) != 0) {
        goto out;
    }
#if defined(__x86_64__)
    if (qwen4_x86_get_kernels()->silu_vec) {
        qwen4_x86_get_kernels()->silu_vec(act, gate_out, cnt * QWEN4_FFN_EXP);
        for (size_t i = 0; i < cnt * QWEN4_FFN_EXP; i++) act[i] *= up_out[i];
    } else
#endif
    {
        for (size_t i = 0; i < cnt * QWEN4_FFN_EXP; i++) {
            float g = gate_out[i];
            act[i] = (g / (1.0f + expf(-g))) * up_out[i];
        }
    }
    if (ggml_is_q8k_type(dw_type)) {
        for (size_t r = 0; r < cnt; r++) {
            q8k_quant_row(act + r * QWEN4_FFN_EXP, act_q8k + r * q8k_act_row, QWEN4_FFN_EXP);
        }
        if (matmul_q8k_any_prequant(act_q8k, dw, dw_type, out_rows, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0)
            goto out;
    } else {
        if (matmul_any_f32(act, dw, dw_type, out_rows, cnt, QWEN4_N_EMBD, QWEN4_FFN_EXP) != 0) goto out;
    }
    for (size_t d = 0; d < cnt * QWEN4_N_EMBD; d++) if (!isfinite(out_rows[d])) goto out;
    rc = 0;
out:
    if (gate_out != gate_stack) free(gate_out);
    if (up_out   != up_stack)   free(up_out);
    if (act      != act_stack)  free(act);
    if (act_q8k  != aq8_stack)  free(act_q8k);
    return rc;
}

static int run_packed_expert(const uint8_t *x_q8k,
                             const uint8_t *gw, uint32_t gw_type,
                             const uint8_t *uw, uint32_t uw_type,
                             const uint8_t *dw, uint32_t dw_type, float *out_2048) {
    return run_packed_expert_rows(x_q8k, 1, gw, gw_type, uw, uw_type, dw, dw_type, out_2048);
}

#if defined(QWEN4_HAVE_XE)
typedef struct {
    const qwen4_block_ctx *blk;
    const float           *in;
    size_t                 rows;
    float                 *out;
    const uint8_t         *c_q8k;
    const qwen4_xe_route  *cpu_route;
    size_t                 cpu_count;
    float                 *cpu_parts;
} xe_shared_job;

static int xe_shared_cb(void *opaque) {
    xe_shared_job *s = (xe_shared_job *) opaque;
    if (shared_expert_run_rows(&s->blk->shared_expert, s->in, s->rows, s->out) != 0)
        return -1;
    if (s->cpu_count == 0 || !s->cpu_route || !s->cpu_parts)
        return 0;

    /* Run sparse tail experts across all 12 CPU cores concurrently while Iris Xe
     * executes the dense multi-token experts on the GPU! */
    const size_t q8k_in_row = (QWEN4_N_EMBD / 256u) * 292u;
    size_t span_off[QWEN4_N_EXPERTS + 1];
    size_t n_spans = 0;
    span_off[0] = 0;
    for (size_t i = 0; i < s->cpu_count;) {
        size_t j = i + 1;
        while (j < s->cpu_count && s->cpu_route[j].expert == s->cpu_route[i].expert) j++;
        span_off[++n_spans] = j;
        i = j;
    }

    int fail = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:fail)
#endif
    for (size_t sp = 0; sp < n_spans; sp++) {
        const size_t b0  = span_off[sp];
        const size_t cnt = span_off[sp + 1] - b0;
        const unsigned eid = s->cpu_route[b0].expert;
        uint8_t q8k_stk[32u * (QWEN4_N_EMBD / 256u) * 292u];
        uint8_t *gq = cnt <= 32u ? q8k_stk : malloc(cnt * q8k_in_row);
        if (!gq) { fail = 1; continue; }
        for (size_t r = 0; r < cnt; r++) {
            memcpy(gq + r * q8k_in_row,
                   s->c_q8k + (size_t) s->cpu_route[b0 + r].token * q8k_in_row,
                   q8k_in_row);
        }
        const uint8_t *gw = s->blk->gate_exps + (size_t) eid * s->blk->gate_exp_stride;
        const uint8_t *uw = s->blk->up_exps   + (size_t) eid * s->blk->up_exp_stride;
        const uint8_t *dw = s->blk->down_exps + (size_t) eid * s->blk->down_exp_stride;
        if (run_packed_expert_rows(gq, cnt, gw, s->blk->gate_exp_type,
                                   uw, s->blk->up_exp_type, dw, s->blk->down_exp_type,
                                   s->cpu_parts + b0 * QWEN4_N_EMBD) != 0) {
            fail = 1;
        }
        if (gq != q8k_stk) free(gq);
    }
    return fail ? -1 : 0;
}

static int xe_run_moe_chunks(forward_pass_ctx *ctx, const qwen4_block_ctx *blk,
                             const float *ffn_in, size_t n_rows,
                             const int *sel_ids, const float *sel_w, float *ffn_out) {
    size_t max_r = QWEN4_XE_MOE_MAX_ROWS;
    const char *emxr = getenv("QWEN4_XE_MOE_MAX_CHUNK");
    if (emxr && *emxr) {
        long v = strtol(emxr, NULL, 10);
        if (v >= 16 && (size_t) v <= QWEN4_XE_MOE_MAX_ROWS) max_r = (size_t) v;
    }
    size_t gpu_pct = 46u;
    const char *egp = getenv("QWEN4_XE_MOE_GPU_PCT");
    if (egp && *egp) {
        long v = strtol(egp, NULL, 10);
        if (v >= 10 && v <= 100) gpu_pct = (size_t) v;
    }

    const size_t n_chunks = (n_rows + max_r - 1u) / max_r;
    const size_t q8k_in_row = (QWEN4_N_EMBD / 256u) * 292u;
    const uint8_t *weights[3] = { blk->gate_exps, blk->up_exps, blk->down_exps };
    qwen4_xe_route route_stk[1024u * QWEN4_TOP_K];
    size_t         slots_stk[1024u * QWEN4_TOP_K];
    size_t         slot_to_p_stk[1024u * QWEN4_TOP_K];
    qwen4_xe_route *route     = max_r <= 1024u ? route_stk     : malloc(max_r * QWEN4_TOP_K * sizeof(*route));
    size_t         *slots     = max_r <= 1024u ? slots_stk     : malloc(max_r * QWEN4_TOP_K * sizeof(*slots));
    size_t         *slot_to_p = max_r <= 1024u ? slot_to_p_stk : malloc(max_r * QWEN4_TOP_K * sizeof(*slot_to_p));
    if (!route || !slots || !slot_to_p) {
        if (route     != route_stk)     free(route);
        if (slots     != slots_stk)     free(slots);
        if (slot_to_p != slot_to_p_stk) free(slot_to_p);
        return 1;
    }
    int rc = 0;
    size_t r0 = 0;
    for (size_t ci = 0; ci < n_chunks; ci++) {
        const size_t rem_rows = n_rows - r0;
        const size_t rem_chunks = n_chunks - ci;
        const size_t chunk = (rem_rows + rem_chunks - 1u) / rem_chunks;
        if (chunk < 2u || chunk > max_r) { rc = 1; break; }

        const float *c_in  = ffn_in  + r0 * QWEN4_N_EMBD;
        float       *c_out = ffn_out + r0 * QWEN4_N_EMBD;
        const int   *c_ids = sel_ids + r0 * QWEN4_TOP_K;
        const float *c_w   = sel_w   + r0 * QWEN4_TOP_K;
        uint8_t     *c_q8k = ctx->moe_all_q8k + r0 * q8k_in_row;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && chunk >= 8u)
#endif
        for (size_t t = 0; t < chunk; t++) {
            q8k_quant_row(c_in + t * QWEN4_N_EMBD, c_q8k + t * q8k_in_row, QWEN4_N_EMBD);
        }

        size_t cnt_e[QWEN4_N_EXPERTS];
        memset(cnt_e, 0, sizeof(cnt_e));
        const size_t tot = chunk * QWEN4_TOP_K;
        unsigned max_e = 0;
        int bad_id = 0;
        for (size_t i = 0; i < tot; i++) {
            unsigned e = (unsigned) c_ids[i];
            if (e >= QWEN4_N_EXPERTS) { bad_id = 1; break; }
            cnt_e[e]++;
            if (e > max_e) max_e = e;
        }
        if (bad_id) { rc = -1; break; }

        const int q4k_gu = (blk->gate_exp_type == GGML_T_Q4_K) ? 1 : 0;
        const int use_coop_split = (chunk >= 96u && gpu_pct < 100u && ctx->moe_all_exp_out != NULL);

        if (!use_coop_split) {
            size_t off_e[QWEN4_N_EXPERTS];
            size_t acc = 0;
            for (unsigned e = 0; e <= max_e; e++) {
                off_e[e] = acc;
                acc += cnt_e[e];
            }
            for (size_t i = 0; i < tot; i++) {
                unsigned e = (unsigned) c_ids[i];
                size_t p = off_e[e]++;
                route[p] = (qwen4_xe_route){ (uint32_t)(i / QWEN4_TOP_K), e };
                slots[p] = i;
            }
            xe_shared_job job = { blk, c_in, chunk, c_out, NULL, NULL, 0, NULL };
            if (qwen4_xe_moe_block_ex(c_q8k, chunk, weights, max_e + 1u, route, tot,
                                      q4k_gu, slots, c_w, c_out, NULL, NULL, xe_shared_cb, &job) != 0) {
                rc = 1;
                break;
            }
            r0 += chunk;
            continue;
        }

        /* Sort active experts by DESCENDING token count so Iris Xe (`TILE_M = 4`) executes
         * the densest multi-token experts while 12 AVX-VNNI CPU cores handle `shared_expert`
         * plus the sparse 1..3-row tail concurrently during `vkWaitForFences`! */
        unsigned order[QWEN4_N_EXPERTS];
        size_t n_act = 0;
        for (unsigned e = 0; e <= max_e; e++) {
            if (cnt_e[e] > 0) order[n_act++] = e;
        }
        for (size_t i = 1; i < n_act; i++) {
            unsigned ke = order[i];
            size_t kc = cnt_e[ke];
            size_t j = i;
            while (j > 0 && cnt_e[order[j - 1]] < kc) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = ke;
        }

        size_t off_e[QWEN4_N_EXPERTS];
        size_t acc = 0;
        size_t target_gpu = (tot * gpu_pct) / 100u;
        size_t gpu_count = 0;
        for (size_t u = 0; u < n_act; u++) {
            unsigned e = order[u];
            off_e[e] = acc;
            acc += cnt_e[e];
            if (gpu_count == 0 || (acc <= target_gpu && cnt_e[e] >= 3u)) {
                gpu_count = acc;
            }
        }
        if (gpu_count == 0 || gpu_count > tot) gpu_count = tot;
        unsigned max_gpu_e = 0;
        {
            size_t seen = 0;
            for (size_t u = 0; u < n_act && seen < gpu_count; u++) {
                if (order[u] > max_gpu_e) max_gpu_e = order[u];
                seen += cnt_e[order[u]];
            }
        }

        for (size_t i = 0; i < tot; i++) {
            unsigned e = (unsigned) c_ids[i];
            size_t p = off_e[e]++;
            route[p] = (qwen4_xe_route){ (uint32_t)(i / QWEN4_TOP_K), e };
            slot_to_p[i] = p;
        }

        float *cpu_parts_buf = ctx->moe_all_exp_out;
        xe_shared_job job = {
            .blk = blk, .in = c_in, .rows = chunk, .out = c_out,
            .c_q8k = c_q8k,
            .cpu_route = route + gpu_count,
            .cpu_count = tot - gpu_count,
            .cpu_parts = cpu_parts_buf,
        };
        if (qwen4_xe_moe_coop_reduce_ex(c_q8k, chunk, weights, max_gpu_e + 1u,
                                        route, gpu_count, q4k_gu, cpu_parts_buf,
                                        slot_to_p, c_w, c_out, xe_shared_cb, &job) != 0) {
            rc = 1;
            break;
        }
        r0 += chunk;
    }
    if (route     != route_stk)     free(route);
    if (slots     != slots_stk)     free(slots);
    if (slot_to_p != slot_to_p_stk) free(slot_to_p);
    return rc;
}
#endif

int engine_run_block_moe(forward_pass_ctx *ctx, int block_idx,
                         const float *ffn_in, size_t n_rows, float *ffn_out) {
    if (!ctx || block_idx < 0 || block_idx >= QWEN4_N_BLOCKS || !ffn_in || !ffn_out || n_rows == 0)
        return -1;

    const qwen4_block_ctx *blk = &ctx->blocks[block_idx];
    float scores_stack[QWEN4_N_EXPERTS];
    int   sel_ids_stack[QWEN4_TOP_K];
    float sel_w_stack[QWEN4_TOP_K];
    float sh_out_stack[QWEN4_N_EMBD];

    if (n_rows > 1 && engine_ensure_moe_ws(ctx, n_rows) != 0) return -1;

    float *scores  = n_rows == 1 ? scores_stack  : ctx->moe_scores;
    int   *sel_ids = n_rows == 1 ? sel_ids_stack : ctx->moe_sel_ids;
    float *sel_w   = n_rows == 1 ? sel_w_stack   : ctx->moe_sel_w;
    float *sh_out  = n_rows == 1 ? sh_out_stack  : ctx->moe_sh_out;

    if (expert_router_select_rows(&blk->router, ffn_in, n_rows, scores, sel_ids, sel_w) != 0)
        return -1;

    /* Single-token decode fast path: single OpenMP team fuses shared_expert + 8 routed experts */
    if (n_rows == 1) {
        float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
        const uint8_t *gw[QWEN4_TOP_K] = {0}, *uw[QWEN4_TOP_K] = {0}, *dw[QWEN4_TOP_K] = {0};

        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int eid = sel_ids[k];
            gw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
            uw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
            dw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
            if (!gw[k] || !uw[k] || !dw[k]) {
                for (int j = 0; j <= k; j++) {
                    int e = sel_ids[j];
                    if (gw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_GATE);
                    if (uw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_UP);
                    if (dw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_DOWN);
                }
                return -1;
            }
        }
        uint8_t x_q8k[(QWEN4_N_EMBD / 256) * 292];
        q8k_quant_row(ffn_in, x_q8k, QWEN4_N_EMBD);
        int any_exp_fail = 0;
#ifdef _OPENMP
        const int nth_moe = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
        const int nth_moe = 1;
#endif
        int fused_sh = 0;
#if defined(__x86_64__)
        const qwen4_x86_kernels *xk_m = qwen4_x86_get_kernels();
        if (nth_moe >= 8 && ggml_is_q8k_type(blk->down_exp_type) &&
            xk_m->has_avx2 && xk_m->q8_mx4 && xk_m->q8_prep && xk_m->silu_vec) {
            fused_sh = 1;
        }
#elif defined(__ARM_FEATURE_SVE)
        if (nth_moe >= 8 && ggml_is_q8k_type(blk->down_exp_type) && svcntb() == 16) {
            fused_sh = 1;
        }
#endif
        if (!fused_sh) {
            if (shared_expert_run_rows(&blk->shared_expert, ffn_in, 1, sh_out) != 0) any_exp_fail = 1;
            else memcpy(ffn_out, sh_out, QWEN4_N_EMBD * sizeof(float));
        }

        if (!any_exp_fail && nth_moe >= 8 && ggml_is_q8k_type(blk->down_exp_type)) {
            float act_all[QWEN4_TOP_K][QWEN4_FFN_EXP];
            uint8_t act_q8k[QWEN4_TOP_K][(QWEN4_FFN_EXP / 256) * 292];
            const size_t g_rb = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
            const size_t u_rb = ggml_weight_row_bytes(blk->up_exp_type,   QWEN4_N_EMBD);
            const size_t d_rb = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
#if defined(__x86_64__)
            uint8_t sh_xq8[64u * 34u], sh_aq8[16u * 34u];
            float   sh_xad[64u], sh_act[QWEN4_FFN_EXP], sh_aad[16u], sh_sg = 0.0f;
            int32_t sh_xas[64u], sh_aas[16u];
            if (fused_sh) {
                q8_0_quant_row(ffn_in, sh_xq8, QWEN4_N_EMBD);
                xk_m->q8_prep(sh_xq8, 64u * 34u, 1u, 64u, sh_xad, sh_xas);
            }
#elif defined(__ARM_FEATURE_SVE)
            uint8_t sh_xq8[64u * 34u], sh_aq8[16u * 34u];
            float   sh_act[QWEN4_FFN_EXP], sh_sg = 0.0f;
            const int fast_sh = qwen4_compact_hc_enabled();
            if (fused_sh) {
                q8_0_quant_row(ffn_in, sh_xq8, QWEN4_N_EMBD);
            }
#endif
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_exp_fail)
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
#if defined(__x86_64__)
                if (fused_sh) {
                    const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
                    const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
                    size_t qb = 0, qe = 128u;
                    qwen4_omp_range(128u, tid, nth, &qb, &qe);
                    for (size_t q = qb; q < qe; q++) {
                        size_t r0 = 4u * q;
                        float g4[4], u4[4], sg4[4];
                        xk_m->q8_mx4(sh_xq8, 64u * 34u, sh_xad, sh_xas,
                                     wg + (r0 + 0u) * (64u * 34u), wg + (r0 + 1u) * (64u * 34u),
                                     wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u),
                                     64u, 1u, g4, NULL, NULL, NULL);
                        xk_m->q8_mx4(sh_xq8, 64u * 34u, sh_xad, sh_xas,
                                     wu + (r0 + 0u) * (64u * 34u), wu + (r0 + 1u) * (64u * 34u),
                                     wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u),
                                     64u, 1u, u4, NULL, NULL, NULL);
                        xk_m->silu_vec(sg4, g4, 4u);
                        for (size_t c = 0; c < 4u; c++) sh_act[r0 + c] = sg4[c] * u4[c];
                    }
                }
#elif defined(__ARM_FEATURE_SVE)
                if (fused_sh && fast_sh) {
                    const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
                    const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
                    size_t qb = 0, qe = 128u;
                    qwen4_omp_range(128u, tid, nth, &qb, &qe);
                    for (size_t q = qb; q < qe; q++) {
                        size_t r0 = 4u * q;
                        float g4[4], u4[4];
                        q8_0_q8_0_dot_quad_sve128(sh_xq8,
                                                  wg + (r0 + 0u) * (64u * 34u), wg + (r0 + 1u) * (64u * 34u),
                                                  wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u),
                                                  64u, g4);
                        q8_0_q8_0_dot_quad_sve128(sh_xq8,
                                                  wu + (r0 + 0u) * (64u * 34u), wu + (r0 + 1u) * (64u * 34u),
                                                  wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u),
                                                  64u, u4);
                        moe_swiglu_apply(&sh_act[r0], g4, u4, 4u);
                    }
                } else if (fused_sh) {
                    const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
                    const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
                    size_t pb = 0, pe = 256u;
                    qwen4_omp_range(256u, tid, nth, &pb, &pe);
                    for (size_t p = pb; p < pe; p++) {
                        size_t r0 = 2u * p;
                        float g2[2], u2[2];
                        q8_0_q8_0_dot_pair_sve128(sh_xq8, wg + (r0 + 0u) * (64u * 34u),
                                                  wg + (r0 + 1u) * (64u * 34u), 64u, &g2[0], &g2[1]);
                        q8_0_q8_0_dot_pair_sve128(sh_xq8, wu + (r0 + 0u) * (64u * 34u),
                                                  wu + (r0 + 1u) * (64u * 34u), 64u, &u2[0], &u2[1]);
                        for (int c = 0; c < 2; c++) {
                            float gv = g2[c];
                            sh_act[r0 + (size_t) c] = (gv / (1.0f + expf(-gv))) * u2[c];
                        }
                    }
                }
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                for (size_t ktu = 0; ktu < (size_t) QWEN4_TOP_K * 4u; ktu++) {
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    size_t r0 = (size_t) s * 128u;
                    float gs[128], us[128];
                    int gu_rc;
                    if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) {
                        gu_rc = matmul_dual_q2k_q8k_prequant(x_q8k, gw[k] + r0 * g_rb, uw[k] + r0 * u_rb,
                                                             gs, us, 1u, 128u, QWEN4_N_EMBD);
                    } else if (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K) {
                        gu_rc = matmul_dual_q4k_q8k_prequant(x_q8k, gw[k] + r0 * g_rb, uw[k] + r0 * u_rb,
                                                             gs, us, 1u, 128u, QWEN4_N_EMBD);
                    } else {
                        gu_rc = (matmul_q8k_any_prequant(x_q8k, gw[k] + r0 * g_rb, blk->gate_exp_type, gs, 1, 128u, QWEN4_N_EMBD) != 0 ||
                                 matmul_q8k_any_prequant(x_q8k, uw[k] + r0 * u_rb, blk->up_exp_type,   us, 1, 128u, QWEN4_N_EMBD) != 0) ? -1 : 0;
                    }
                    if (gu_rc != 0) {
                        any_exp_fail = 1;
                    } else {
                        moe_swiglu_apply(&act_all[k][r0], gs, us, 128u);
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
#if defined(__x86_64__)
                if (fused_sh && tid == 0) {
                    q8_0_quant_row(sh_act, sh_aq8, QWEN4_FFN_EXP);
                    float dot = engine_dot2048_x86(ffn_in, blk->shared_expert.gate_inp_weight);
                    sh_sg = 1.0f / (1.0f + expf(-dot));
                    if (!isfinite(sh_sg)) any_exp_fail = 1;
                    xk_m->q8_prep(sh_aq8, 16u * 34u, 1u, 16u, sh_aad, sh_aas);
                }
#elif defined(__ARM_FEATURE_SVE)
                if (fused_sh && tid == 0) {
                    q8_0_quant_row(sh_act, sh_aq8, QWEN4_FFN_EXP);
                    float dot = 0.0f;
                    if (fast_sh) dot = cix_dot2048_neon(ffn_in, blk->shared_expert.gate_inp_weight);
                    else for (int d = 0; d < QWEN4_N_EMBD; d++) dot += ffn_in[d] * blk->shared_expert.gate_inp_weight[d];
                    sh_sg = 1.0f / (1.0f + expf(-dot));
                    if (!isfinite(sh_sg)) any_exp_fail = 1;
                }
#endif
                for (int k = tid; k < QWEN4_TOP_K; k += nth) {
                    if (!any_exp_fail) q8k_quant_row(act_all[k], act_q8k[k], QWEN4_FFN_EXP);
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
#if defined(__x86_64__)
                if (fused_sh && !any_exp_fail) {
                    const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
                    size_t db = 0, de = 512u;
                    qwen4_omp_range(512u, tid, nth, &db, &de);
                    for (size_t q = db; q < de; q++) {
                        size_t d0 = 4u * q;
                        float d4[4];
                        xk_m->q8_mx4(sh_aq8, 16u * 34u, sh_aad, sh_aas,
                                     wd + (d0 + 0u) * (16u * 34u), wd + (d0 + 1u) * (16u * 34u),
                                     wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u),
                                     16u, 1u, d4, NULL, NULL, NULL);
                        for (size_t c = 0; c < 4u; c++) {
                            float v = d4[c] * sh_sg;
                            ffn_out[d0 + c] = v;
                            if (!isfinite(v)) any_exp_fail = 1;
                        }
                    }
                }
#elif defined(__ARM_FEATURE_SVE)
                if (fused_sh && fast_sh && !any_exp_fail) {
                    const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
                    size_t qb = 0, qe = 512u;
                    qwen4_omp_range(512u, tid, nth, &qb, &qe);
                    for (size_t q = qb; q < qe; q++) {
                        size_t d0 = 4u * q;
                        float d4[4];
                        q8_0_q8_0_dot_quad_sve128(sh_aq8,
                                                  wd + (d0 + 0u) * (16u * 34u), wd + (d0 + 1u) * (16u * 34u),
                                                  wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u),
                                                  16u, d4);
                        for (size_t c = 0; c < 4u; c++) {
                            float v = d4[c] * sh_sg;
                            ffn_out[d0 + c] = v;
                            if (!isfinite(v)) any_exp_fail = 1;
                        }
                    }
                } else if (fused_sh && !any_exp_fail) {
                    const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
                    size_t pb = 0, pe = 1024u;
                    qwen4_omp_range(1024u, tid, nth, &pb, &pe);
                    for (size_t p = pb; p < pe; p++) {
                        size_t d0 = 2u * p;
                        float d2[2];
                        q8_0_q8_0_dot_pair_sve128(sh_aq8, wd + (d0 + 0u) * (16u * 34u),
                                                  wd + (d0 + 1u) * (16u * 34u), 16u, &d2[0], &d2[1]);
                        float v0 = d2[0] * sh_sg, v1 = d2[1] * sh_sg;
                        ffn_out[d0 + 0u] = v0;
                        ffn_out[d0 + 1u] = v1;
                        if (!isfinite(v0) || !isfinite(v1)) any_exp_fail = 1;
                    }
                }
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                for (size_t ktu = 0; ktu < (size_t) QWEN4_TOP_K * 4u; ktu++) {
                    if (any_exp_fail) continue;
                    int k = (int)(ktu / 4u), s = (int)(ktu % 4u);
                    size_t r0 = (size_t) s * 512u;
                    if (matmul_q8k_any_prequant(act_q8k[k], dw[k] + r0 * d_rb, blk->down_exp_type,
                                                exp_out[k] + r0, 1, 512u, QWEN4_FFN_EXP) != 0) {
                        any_exp_fail = 1;
                    }
                }
            }
        } else if (!any_exp_fail) {
            int expert_fail[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                expert_fail[k] = run_packed_expert(x_q8k, gw[k], blk->gate_exp_type, uw[k], blk->up_exp_type, dw[k], blk->down_exp_type, exp_out[k]);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) any_exp_fail |= (expert_fail[k] != 0);
        }
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int eid = sel_ids[k];
            expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN);
            expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP);
            expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE);
        }
        if (any_exp_fail) return -1;
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            if (moe_madd_check_2048(ffn_out, exp_out[k], sel_w[k]) != 0) return -1;
        }
        return 0;
    }

#if defined(QWEN4_HAVE_XE)
    if (n_rows >= 5u && qwen4_xe_is_enabled() && !ctx->npu_prefill &&
        ((blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) ||
         (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K)) &&
        blk->down_exp_type == GGML_T_Q4_K) {
        size_t xe_min_rows = 128u;
        const char *emr = getenv("QWEN4_XE_MOE_MIN_ROWS");
        if (emr && *emr) {
            long v = strtol(emr, NULL, 10);
            if (v <= 0) xe_min_rows = SIZE_MAX;
            else if (v >= 2) xe_min_rows = (size_t) v;
        }
        if (n_rows >= xe_min_rows &&
            xe_run_moe_chunks(ctx, blk, ffn_in, n_rows, sel_ids, sel_w, ffn_out) == 0) {
            return 0;
        }
    }
#endif

    /* Small/medium multi-row speculative verify fast path (T = 2..15, including N-Gram 9 & 13):
     * 1 OpenMP barrier per block, fusing gate + up + SwiGLU + q8k + down in L1 cache! */
    const size_t small_exp_bytes = blk->gate_exp_stride + blk->up_exp_stride + blk->down_exp_stride;
    if (n_rows >= 2u && n_rows <= 15u &&
        n_rows * QWEN4_TOP_K * 3u <= ctx->expert_cache.max_entries &&
        n_rows * QWEN4_TOP_K <= ctx->expert_cache.max_bytes / small_exp_bytes) {
        size_t counts_s[QWEN4_N_EXPERTS];
        memset(counts_s, 0, sizeof(counts_s));
        const size_t tot_s = n_rows * QWEN4_TOP_K;
        for (size_t i = 0; i < tot_s; i++) counts_s[sel_ids[i]]++;

        int act_eids[128];
        int map_u[QWEN4_N_EXPERTS];
        size_t offs_s[129];
        size_t n_act = 0;
        offs_s[0] = 0;
        for (int e = 0; e < QWEN4_N_EXPERTS; e++) {
            if (counts_s[e] > 0) {
                map_u[e] = (int) n_act;
                act_eids[n_act] = e;
                offs_s[n_act + 1] = offs_s[n_act] + counts_s[e];
                n_act++;
            } else {
                map_u[e] = -1;
            }
        }

        const size_t q8k_row = (QWEN4_N_EMBD / 256u) * 292u;
        uint8_t in_q8k[16 * (QWEN4_N_EMBD / 256u) * 292u];
        uint8_t grp_q8k[120 * (QWEN4_N_EMBD / 256u) * 292u];
        float   exp_res_stk[32 * QWEN4_N_EMBD];
        float   *exp_res = n_rows <= 4u ? exp_res_stk : ctx->moe_all_exp_out;
        size_t  slot_p[16][QWEN4_TOP_K];
        for (size_t t = 0; t < n_rows; t++) {
            q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, in_q8k + t * q8k_row, QWEN4_N_EMBD);
        }

        size_t cur_s[128];
        memcpy(cur_s, offs_s, n_act * sizeof(size_t));
        for (size_t t = 0; t < n_rows; t++) {
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int u = map_u[sel_ids[t * QWEN4_TOP_K + k]];
                size_t p = cur_s[u]++;
                slot_p[t][k] = p;
                memcpy(grp_q8k + p * q8k_row, in_q8k + t * q8k_row, q8k_row);
            }
        }

        const uint8_t *gw_s[128], *uw_s[128], *dw_s[128];
        memset(gw_s, 0, n_act * sizeof(gw_s[0]));
        memset(uw_s, 0, n_act * sizeof(uw_s[0]));
        memset(dw_s, 0, n_act * sizeof(dw_s[0]));
        int acq_ok = 1;
        for (size_t u = 0; u < n_act; u++) {
            int eid = act_eids[u];
            gw_s[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
            uw_s[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
            dw_s[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
            if (!gw_s[u] || !uw_s[u] || !dw_s[u]) { acq_ok = 0; break; }
        }

        int fail_s = !acq_ok;
        int fused_sh_s = 0;
        if (acq_ok) {
#ifdef _OPENMP
            const int nth_s = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
            const int nth_s = 1;
#endif
#if defined(__x86_64__)
            const qwen4_x86_kernels *xk_s = qwen4_x86_get_kernels();
            if (n_rows <= 4u && nth_s >= 8 && ggml_is_q8k_type(blk->down_exp_type) && n_act < 32u &&
                xk_s->has_avx2 && xk_s->q8_mx4 && xk_s->q8_prep && xk_s->silu_vec) {
                fused_sh_s = 1;
            }
#elif defined(__ARM_FEATURE_SVE)
            if (n_rows <= 4u && nth_s >= 8 && ggml_is_q8k_type(blk->down_exp_type) && n_act < 32u &&
                svcntb() == 16) {
                fused_sh_s = 1;
            }
#endif
            if (!fused_sh_s) {
                if (shared_expert_run_rows(&blk->shared_expert, ffn_in, n_rows, sh_out) != 0) fail_s = 1;
                else memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
            }
            if (!fail_s && nth_s >= 8 && ggml_is_q8k_type(blk->down_exp_type) && n_act < 32u) {
                /* Single OpenMP team fuses shared_expert + sub-tiled routed experts via static qwen4_omp_range! */
                float act_s_stk[32 * QWEN4_FFN_EXP];
                uint8_t act_qs_stk[32 * (QWEN4_FFN_EXP / 256u) * 292u];
                float   *act_s  = tot_s <= 32u ? act_s_stk  : ctx->moe_act_all;
                uint8_t *act_qs = tot_s <= 32u ? act_qs_stk : ctx->moe_act_q8k;
                const size_t q8k_act_rb = (QWEN4_FFN_EXP / 256u) * 292u;
                const size_t g_rb = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
                const size_t u_rb = ggml_weight_row_bytes(blk->up_exp_type,   QWEN4_N_EMBD);
                const size_t d_rb = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
#if defined(__x86_64__)
                uint8_t sh_xq8[4u * 64u * 34u], sh_aq8[4u * 16u * 34u];
                float   sh_xad[4u * 64u], sh_act[4u * QWEN4_FFN_EXP], sh_aad[4u * 16u], sh_sg[4];
                int32_t sh_xas[4u * 64u], sh_aas[4u * 16u];
                if (fused_sh_s) {
                    for (size_t t = 0; t < n_rows; t++) {
                        q8_0_quant_row(ffn_in + t * QWEN4_N_EMBD, sh_xq8 + t * (64u * 34u), QWEN4_N_EMBD);
                    }
                    xk_s->q8_prep(sh_xq8, 64u * 34u, n_rows, 64u, sh_xad, sh_xas);
                }
#elif defined(__ARM_FEATURE_SVE)
                uint8_t sh_xq8[4u * 64u * 34u], sh_aq8[4u * 16u * 34u];
                float   sh_act[4u * QWEN4_FFN_EXP], sh_sg[4];
                const int fast_sh_s = qwen4_compact_hc_enabled();
#ifdef __ARM_FEATURE_MATMUL_INT8
                cix_q8_pack2_blk sh_xpk[2u * 64u], sh_apk[2u * 16u];
#endif
                if (fused_sh_s) {
                    for (size_t t = 0; t < n_rows; t++) {
                        q8_0_quant_row(ffn_in + t * QWEN4_N_EMBD, sh_xq8 + t * (64u * 34u), QWEN4_N_EMBD);
                    }
#ifdef __ARM_FEATURE_MATMUL_INT8
                    if (fast_sh_s && n_rows >= 2u) cix_q8_pack2(sh_xq8, 64u * 34u, n_rows, 64u, sh_xpk);
#endif
                }
#endif
#ifdef _OPENMP
#pragma omp parallel reduction(|:fail_s)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
#if defined(__x86_64__)
                    if (fused_sh_s) {
                        const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
                        const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
                        size_t qb = 0, qe = 128u;
                        qwen4_omp_range(128u, tid, nth, &qb, &qe);
                        for (size_t q = qb; q < qe; q++) {
                            size_t r0 = 4u * q;
                            float g4[4][4], u4[4][4], sg4[16];
                            xk_s->q8_mx4(sh_xq8, 64u * 34u, sh_xad, sh_xas,
                                         wg + (r0 + 0u) * (64u * 34u), wg + (r0 + 1u) * (64u * 34u),
                                         wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u),
                                         64u, n_rows,
                                         g4[0], n_rows > 1u ? g4[1] : NULL,
                                         n_rows > 2u ? g4[2] : NULL, n_rows > 3u ? g4[3] : NULL);
                            xk_s->q8_mx4(sh_xq8, 64u * 34u, sh_xad, sh_xas,
                                         wu + (r0 + 0u) * (64u * 34u), wu + (r0 + 1u) * (64u * 34u),
                                         wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u),
                                         64u, n_rows,
                                         u4[0], n_rows > 1u ? u4[1] : NULL,
                                         n_rows > 2u ? u4[2] : NULL, n_rows > 3u ? u4[3] : NULL);
                            xk_s->silu_vec(sg4, &g4[0][0], n_rows * 4u);
                            for (size_t t = 0; t < n_rows; t++) {
                                float *da = sh_act + t * QWEN4_FFN_EXP + r0;
                                const float *gs4 = sg4 + t * 4u;
                                for (size_t c = 0; c < 4u; c++) da[c] = gs4[c] * u4[t][c];
                            }
                        }
                    }
#elif defined(__ARM_FEATURE_SVE)
                    if (fused_sh_s) {
                        const uint8_t *wg = (const uint8_t *) blk->shared_expert.gate_weight;
                        const uint8_t *wu = (const uint8_t *) blk->shared_expert.up_weight;
#ifdef __ARM_FEATURE_MATMUL_INT8
                        if (fast_sh_s && n_rows >= 2u) {
                            size_t qb = 0, qe = 128u;
                            qwen4_omp_range(128u, tid, nth, &qb, &qe);
                            for (size_t q = qb; q < qe; q++) {
                                size_t r0 = 4u * q;
                                float g4[4][4], u4[4][4], sg4[16];
                                cix_q8_pack_mx4_i8mm(sh_xpk, 64u, n_rows,
                                                     wg + (r0 + 0u) * (64u * 34u), wg + (r0 + 1u) * (64u * 34u),
                                                     wg + (r0 + 2u) * (64u * 34u), wg + (r0 + 3u) * (64u * 34u),
                                                     64u, &g4[0][0], 4u);
                                cix_q8_pack_mx4_i8mm(sh_xpk, 64u, n_rows,
                                                     wu + (r0 + 0u) * (64u * 34u), wu + (r0 + 1u) * (64u * 34u),
                                                     wu + (r0 + 2u) * (64u * 34u), wu + (r0 + 3u) * (64u * 34u),
                                                     64u, &u4[0][0], 4u);
                                cix_silu_vec_neon(sg4, &g4[0][0], n_rows * 4u);
                                for (size_t t = 0; t < n_rows; t++) {
                                    vst1q_f32(sh_act + t * QWEN4_FFN_EXP + r0,
                                              vmulq_f32(vld1q_f32(sg4 + t * 4u), vld1q_f32(u4[t])));
                                }
                            }
                        } else
#endif
                        {
                            size_t pb = 0, pe = 256u;
                            qwen4_omp_range(256u, tid, nth, &pb, &pe);
                            for (size_t p = pb; p < pe; p++) {
                                size_t r0 = 2u * p;
                                const uint8_t *g0 = wg + (r0 + 0u) * (64u * 34u), *g1 = wg + (r0 + 1u) * (64u * 34u);
                                const uint8_t *u0 = wu + (r0 + 0u) * (64u * 34u), *u1 = wu + (r0 + 1u) * (64u * 34u);
                                float g2[4][2], u2[4][2];
                                if (n_rows == 4u) {
                                    q8_0_q8_0_dot_4x2_sve128(sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], g2[2], g2[3], 1u);
                                    q8_0_q8_0_dot_4x2_sve128(sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], u2[2], u2[3], 1u);
                                } else if (n_rows == 3u) {
                                    q8_0_q8_0_dot_3x2_sve128(sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], g2[2], 1u);
                                    q8_0_q8_0_dot_3x2_sve128(sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], u2[2], 1u);
                                } else if (n_rows == 2u) {
                                    q8_0_q8_0_dot_2x2_sve128(sh_xq8, 64u * 34u, g0, g1, 64u, g2[0], g2[1], 1u);
                                    q8_0_q8_0_dot_2x2_sve128(sh_xq8, 64u * 34u, u0, u1, 64u, u2[0], u2[1], 1u);
                                } else {
                                    q8_0_q8_0_dot_pair_sve128(sh_xq8, g0, g1, 64u, &g2[0][0], &g2[0][1]);
                                    q8_0_q8_0_dot_pair_sve128(sh_xq8, u0, u1, 64u, &u2[0][0], &u2[0][1]);
                                }
                                if (fast_sh_s) {
                                    float sg2[8];
                                    cix_silu_vec_neon(sg2, &g2[0][0], n_rows * 2u);
                                    for (size_t t = 0; t < n_rows; t++) {
                                        sh_act[t * QWEN4_FFN_EXP + r0 + 0u] = sg2[t * 2u + 0u] * u2[t][0];
                                        sh_act[t * QWEN4_FFN_EXP + r0 + 1u] = sg2[t * 2u + 1u] * u2[t][1];
                                    }
                                } else {
                                    for (size_t t = 0; t < n_rows; t++) {
                                        float gv0 = g2[t][0], gv1 = g2[t][1];
                                        sh_act[t * QWEN4_FFN_EXP + r0 + 0u] = (gv0 / (1.0f + expf(-gv0))) * u2[t][0];
                                        sh_act[t * QWEN4_FFN_EXP + r0 + 1u] = (gv1 / (1.0f + expf(-gv1))) * u2[t][1];
                                    }
                                }
                            }
                        }
                    }
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                    for (size_t ut = 0; ut < n_act * 4u; ut++) {
                        size_t u = ut / 4u, s = ut % 4u;
                        size_t off = offs_s[u], cnt = offs_s[u + 1] - off;
                        size_t r0 = s * 128u;
                        float gs[16 * 128], us[16 * 128];
                        int gu_rc;
                        if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) {
                            gu_rc = matmul_dual_q2k_q8k_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                                 uw_s[u] + r0 * u_rb, gs, us, cnt, 128u, QWEN4_N_EMBD);
                        } else if (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K) {
                            gu_rc = matmul_dual_q4k_q8k_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                                 uw_s[u] + r0 * u_rb, gs, us, cnt, 128u, QWEN4_N_EMBD);
                        } else {
                            gu_rc = (matmul_q8k_any_prequant(grp_q8k + off * q8k_row, gw_s[u] + r0 * g_rb,
                                                             blk->gate_exp_type, gs, cnt, 128u, QWEN4_N_EMBD) != 0 ||
                                     matmul_q8k_any_prequant(grp_q8k + off * q8k_row, uw_s[u] + r0 * u_rb,
                                                             blk->up_exp_type,   us, cnt, 128u, QWEN4_N_EMBD) != 0) ? -1 : 0;
                        }
                        if (gu_rc != 0) {
                            fail_s = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                moe_swiglu_apply(act_s + (off + r) * QWEN4_FFN_EXP + r0,
                                                 gs + r * 128u, us + r * 128u, 128u);
                            }
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
#if defined(__x86_64__)
                    if (fused_sh_s && tid == 0) {
                        for (size_t t = 0; t < n_rows; t++) {
                            q8_0_quant_row(sh_act + t * QWEN4_FFN_EXP, sh_aq8 + t * (16u * 34u), QWEN4_FFN_EXP);
                            float dot = engine_dot2048_x86(ffn_in + t * QWEN4_N_EMBD, blk->shared_expert.gate_inp_weight);
                            sh_sg[t] = 1.0f / (1.0f + expf(-dot));
                            if (!isfinite(sh_sg[t])) fail_s = 1;
                        }
                        xk_s->q8_prep(sh_aq8, 16u * 34u, n_rows, 16u, sh_aad, sh_aas);
                    }
#elif defined(__ARM_FEATURE_SVE)
                    if (fused_sh_s && tid == 0) {
                        for (size_t t = 0; t < n_rows; t++) {
                            q8_0_quant_row(sh_act + t * QWEN4_FFN_EXP, sh_aq8 + t * (16u * 34u), QWEN4_FFN_EXP);
                            const float *xr = ffn_in + t * QWEN4_N_EMBD;
                            float dot = 0.0f;
                            if (fast_sh_s) dot = cix_dot2048_neon(xr, blk->shared_expert.gate_inp_weight);
                            else for (int d = 0; d < QWEN4_N_EMBD; d++) dot += xr[d] * blk->shared_expert.gate_inp_weight[d];
                            sh_sg[t] = 1.0f / (1.0f + expf(-dot));
                            if (!isfinite(sh_sg[t])) fail_s = 1;
                        }
#ifdef __ARM_FEATURE_MATMUL_INT8
                        if (fast_sh_s && n_rows >= 2u) cix_q8_pack2(sh_aq8, 16u * 34u, n_rows, 16u, sh_apk);
#endif
                    }
#endif
                    for (size_t p = (size_t) tid; p < tot_s; p += (size_t) nth) {
                        if (!fail_s) {
                            q8k_quant_row(act_s + p * QWEN4_FFN_EXP, act_qs + p * q8k_act_rb, QWEN4_FFN_EXP);
                        }
                    }
#ifdef _OPENMP
#pragma omp barrier
#endif
#if defined(__x86_64__)
                    if (fused_sh_s && !fail_s) {
                        const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
                        size_t db = 0, de = 512u;
                        qwen4_omp_range(512u, tid, nth, &db, &de);
                        for (size_t q = db; q < de; q++) {
                            size_t d0 = 4u * q;
                            float d4[4][4];
                            xk_s->q8_mx4(sh_aq8, 16u * 34u, sh_aad, sh_aas,
                                         wd + (d0 + 0u) * (16u * 34u), wd + (d0 + 1u) * (16u * 34u),
                                         wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u),
                                         16u, n_rows,
                                         d4[0], n_rows > 1u ? d4[1] : NULL,
                                         n_rows > 2u ? d4[2] : NULL, n_rows > 3u ? d4[3] : NULL);
                            for (size_t t = 0; t < n_rows; t++) {
                                float *yo = ffn_out + t * QWEN4_N_EMBD + d0;
                                float sg = sh_sg[t];
                                for (size_t c = 0; c < 4u; c++) {
                                    float v = d4[t][c] * sg;
                                    yo[c] = v;
                                    if (!isfinite(v)) fail_s = 1;
                                }
                            }
                        }
                    }
#elif defined(__ARM_FEATURE_SVE)
                    if (fused_sh_s && !fail_s) {
                        const uint8_t *wd = (const uint8_t *) blk->shared_expert.down_weight;
#ifdef __ARM_FEATURE_MATMUL_INT8
                        if (fast_sh_s && n_rows >= 2u) {
                            size_t qb = 0, qe = 512u;
                            qwen4_omp_range(512u, tid, nth, &qb, &qe);
                            for (size_t q = qb; q < qe; q++) {
                                size_t d0 = 4u * q;
                                float d4[4][4];
                                cix_q8_pack_mx4_i8mm(sh_apk, 16u, n_rows,
                                                     wd + (d0 + 0u) * (16u * 34u), wd + (d0 + 1u) * (16u * 34u),
                                                     wd + (d0 + 2u) * (16u * 34u), wd + (d0 + 3u) * (16u * 34u),
                                                     16u, &d4[0][0], 4u);
                                for (size_t t = 0; t < n_rows; t++) {
                                    float32x4_t vo = vmulq_n_f32(vld1q_f32(d4[t]), sh_sg[t]);
                                    float o4[4];
                                    vst1q_f32(o4, vo);
                                    vst1q_f32(ffn_out + t * QWEN4_N_EMBD + d0, vo);
                                    for (int c = 0; c < 4; c++) if (!isfinite(o4[c])) fail_s = 1;
                                }
                            }
                        } else
#endif
                        {
                            size_t pb = 0, pe = 1024u;
                            qwen4_omp_range(1024u, tid, nth, &pb, &pe);
                            for (size_t p = pb; p < pe; p++) {
                                size_t d0 = 2u * p;
                                const uint8_t *w0 = wd + (d0 + 0u) * (16u * 34u), *w1 = wd + (d0 + 1u) * (16u * 34u);
                                float d2[4][2];
                                if (n_rows == 4u) {
                                    q8_0_q8_0_dot_4x2_sve128(sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], d2[2], d2[3], 1u);
                                } else if (n_rows == 3u) {
                                    q8_0_q8_0_dot_3x2_sve128(sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], d2[2], 1u);
                                } else if (n_rows == 2u) {
                                    q8_0_q8_0_dot_2x2_sve128(sh_aq8, 16u * 34u, w0, w1, 16u, d2[0], d2[1], 1u);
                                } else {
                                    q8_0_q8_0_dot_pair_sve128(sh_aq8, w0, w1, 16u, &d2[0][0], &d2[0][1]);
                                }
                                for (size_t t = 0; t < n_rows; t++) {
                                    float v0 = d2[t][0] * sh_sg[t], v1 = d2[t][1] * sh_sg[t];
                                    ffn_out[t * QWEN4_N_EMBD + d0 + 0u] = v0;
                                    ffn_out[t * QWEN4_N_EMBD + d0 + 1u] = v1;
                                    if (!isfinite(v0) || !isfinite(v1)) fail_s = 1;
                                }
                            }
                        }
                    }
#endif
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1) nowait
#endif
                    for (size_t ut = 0; ut < n_act * 4u; ut++) {
                        if (fail_s) continue;
                        size_t u = ut / 4u, s = ut % 4u;
                        size_t off = offs_s[u], cnt = offs_s[u + 1] - off;
                        size_t r0 = s * 512u;
                        float ds[16 * 512];
                        if (matmul_q8k_any_prequant(act_qs + off * q8k_act_rb, dw_s[u] + r0 * d_rb,
                                                    blk->down_exp_type, ds, cnt, 512u, QWEN4_FFN_EXP) != 0) {
                            fail_s = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                memcpy(exp_res + (off + r) * QWEN4_N_EMBD + r0, ds + r * 512u, 512u * sizeof(float));
                            }
                        }
                    }
                }
            } else if (!fail_s) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(|:fail_s)
#endif
                for (size_t u = 0; u < n_act; u++) {
                    size_t off = offs_s[u];
                    size_t cnt = offs_s[u + 1] - off;
                    if (run_packed_expert_rows(grp_q8k + off * q8k_row, cnt,
                                               gw_s[u], blk->gate_exp_type, uw_s[u], blk->up_exp_type, dw_s[u], blk->down_exp_type,
                                               exp_res + off * QWEN4_N_EMBD) != 0) {
                        fail_s = 1;
                    }
                }
            }
        }
        for (size_t u = 0; u < n_act; u++) {
            int eid = act_eids[u];
            if (dw_s[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN);
            if (uw_s[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP);
            if (gw_s[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE);
        }
        if (fail_s) return -1;

        for (size_t t = 0; t < n_rows; t++) {
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                float w = sel_w[t * QWEN4_TOP_K + k];
                const float *eo = exp_res + slot_p[t][k] * QWEN4_N_EMBD;
                if (moe_madd_check_2048(dst, eo, w) != 0) return -1;
            }
        }
        return 0;
    }

#if defined(QWEN4_HAVE_XE)
    if (qwen4_xe_is_enabled() && !ctx->npu_prefill &&
        ((blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K) ||
         (blk->gate_exp_type == GGML_T_Q4_K && blk->up_exp_type == GGML_T_Q4_K)) &&
        blk->down_exp_type == GGML_T_Q4_K) {
        size_t xe_min_rows = 128u;
        const char *emr = getenv("QWEN4_XE_MOE_MIN_ROWS");
        if (emr && *emr) {
            long v = strtol(emr, NULL, 10);
            if (v <= 0) xe_min_rows = SIZE_MAX;
            else if (v >= 2) xe_min_rows = (size_t) v;
        }
        if (n_rows >= xe_min_rows &&
            xe_run_moe_chunks(ctx, blk, ffn_in, n_rows, sel_ids, sel_w, ffn_out) == 0) {
            return 0;
        }
    }
#endif

    /* Multi-row MUL_MAT_ID expert grouping + heterogeneous Zhouyi NPU / CPU overlap */
    size_t counts[QWEN4_N_EXPERTS];
    memset(counts, 0, sizeof(counts));
    const size_t total_assign = n_rows * QWEN4_TOP_K;
    for (size_t i = 0; i < total_assign; i++) counts[sel_ids[i]]++;

    int active_eids[QWEN4_N_EXPERTS];
    int eid_to_u[QWEN4_N_EXPERTS];
    size_t exp_offs[QWEN4_N_EXPERTS + 1];
    size_t n_active = 0;
    exp_offs[0] = 0;
    for (int e = 0; e < QWEN4_N_EXPERTS; e++) {
        if (counts[e] > 0) {
            eid_to_u[e] = (int) n_active;
            active_eids[n_active] = e;
            exp_offs[n_active + 1] = exp_offs[n_active] + counts[e];
            n_active++;
        } else {
            eid_to_u[e] = -1;
        }
    }

    size_t  *assign_tok  = ctx->moe_assign_tok;
    int     *assign_slot = ctx->moe_assign_slot;
    size_t cur_pos[QWEN4_N_EXPERTS];
    memcpy(cur_pos, exp_offs, n_active * sizeof(size_t));
    for (size_t t = 0; t < n_rows; t++) {
        for (int k = 0; k < QWEN4_TOP_K; k++) {
            int u = eid_to_u[sel_ids[t * QWEN4_TOP_K + k]];
            size_t p = cur_pos[u]++;
            assign_tok[p] = t;
            assign_slot[p] = k;
        }
    }

    /* Partition >=8-row expert slices onto Zhouyi NPU (2-bit Q2_K + 4-bit Q4_K) when batch >= 16 */
    size_t cpu_start[QWEN4_N_EXPERTS];
    size_t cpu_cnt[QWEN4_N_EXPERTS];
    size_t n_npu_tiles = 0;
    int npu_submitted = 0;

    if (blk->gate_exp_type == GGML_T_Q2_K && blk->up_exp_type == GGML_T_Q2_K &&
        blk->down_exp_type == GGML_T_Q4_K && n_rows >= NPU_MOE_MIN_BATCH_ROWS && ctx->npu_prefill && ctx->npu_prefill->ready &&
        !ctx->npu_prefill->dev->quarantined && ctx->npu_prefill->dev->unknown_jobs == 0) {
        /* Order candidate experts by descending row count so the fullest 24-row experts
         * claim the layer's zero-copy ASID0 resident slots and NPU launches first! */
        size_t moe_min_rows = NPU_MOE_MIN_TILE_ROWS;
        const char *emr = getenv("QWEN4_NPU_MOE_MIN_ROWS");
        if (emr && *emr) {
            long v = strtol(emr, NULL, 10);
            if (v >= 4 && v <= 24) moe_min_rows = (size_t) v;
        }
        size_t max_npu_tiles = 192u;
        const char *emt = getenv("QWEN4_NPU_MAX_TILES");
        if (emt && *emt) {
            long v = strtol(emt, NULL, 10);
            if (v >= 0 && v <= 1024) max_npu_tiles = (size_t) v;
        }

        size_t u_order[QWEN4_N_EXPERTS];
        size_t n_cand = 0;
        for (size_t u = 0; u < n_active; u++) {
            cpu_start[u] = exp_offs[u];
            cpu_cnt[u]   = exp_offs[u + 1] - exp_offs[u];
            if (cpu_cnt[u] >= moe_min_rows) u_order[n_cand++] = u;
        }
        for (size_t i = 1; i < n_cand; i++) {
            size_t key = u_order[i];
            size_t kc = cpu_cnt[key];
            size_t j = i;
            while (j > 0 && cpu_cnt[u_order[j - 1]] < kc) {
                u_order[j] = u_order[j - 1];
                j--;
            }
            u_order[j] = key;
        }

        npu_moe_tile *tiles = ctx->moe_accel_tiles;
        for (size_t ci = 0; ci < n_cand && n_npu_tiles < max_npu_tiles; ci++) {
            size_t u = u_order[ci];
            size_t cnt_tot = cpu_cnt[u];
            size_t cur = 0;
            int aslot = prefill_ensure_expert_bundle(ctx->npu_prefill, block_idx, active_eids[u],
                                                     blk->gate_exps, blk->up_exps, blk->down_exps,
                                                     n_rows >= NPU_MOE_COLD_MIN_ROWS);
            if (aslot >= 0) {
                while (cnt_tot - cur >= moe_min_rows && n_npu_tiles < max_npu_tiles) {
                    size_t take = (cnt_tot - cur >= 24u) ? 24u : (cnt_tot - cur);
                    npu_moe_tile *tl = &tiles[n_npu_tiles++];
                    tl->expert_id = active_eids[u];
                    tl->arena_slot = aslot;
                    tl->count = (int) take;
                    for (size_t r = 0; r < take; r++) {
                        size_t p = exp_offs[u] + cur + r;
                        size_t tok = assign_tok[p];
                        tl->rows[r] = (int) tok;
                        tl->weights[r] = sel_w[tok * QWEN4_TOP_K + (size_t) assign_slot[p]];
                    }
                    cur += take;
                }
                cpu_start[u] = exp_offs[u] + cur;
                cpu_cnt[u]   = cnt_tot - cur;
            }
        }
        if (n_npu_tiles >= 4u &&
            prefill_submit_routed_tiles_async(ctx->npu_prefill, block_idx,
                                              ffn_in, n_rows, tiles, n_npu_tiles,
                                              blk->gate_exps, blk->up_exps, blk->down_exps,
                                              ctx->moe_npu_accum) == 0) {
            npu_submitted = 1;
        }
    }

    if (!npu_submitted) {
        for (size_t u = 0; u < n_active; u++) {
            cpu_start[u] = exp_offs[u];
            cpu_cnt[u]   = exp_offs[u + 1] - exp_offs[u];
        }
    }

    /* Run Q8_0 shared expert on CPU CONCURRENTLY with Zhouyi NPU routed tiles! */
    if (shared_expert_run_rows(&blk->shared_expert, ffn_in, n_rows, sh_out) != 0) {
        if (npu_submitted) (void) npu_wait_async(ctx->npu_prefill);
        return -1;
    }

    const size_t per_exp_bytes = blk->gate_exp_stride + blk->up_exp_stride + blk->down_exp_stride;
    const int cache_fits_all = (n_active * 3u <= ctx->expert_cache.max_entries &&
                                n_active <= ctx->expert_cache.max_bytes / per_exp_bytes);

    if (!cache_fits_all) {
        if (npu_submitted) (void) npu_wait_async(ctx->npu_prefill);
        float exp_out[QWEN4_TOP_K][QWEN4_N_EMBD];
        const uint8_t *gw[QWEN4_TOP_K] = {0}, *uw[QWEN4_TOP_K] = {0}, *dw[QWEN4_TOP_K] = {0};
        for (size_t t = 0; t < n_rows; t++) {
            const float *x = ffn_in + t * QWEN4_N_EMBD;
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            memcpy(dst, sh_out + t * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int eid = sel_ids[t * QWEN4_TOP_K + k];
                gw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                    blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
                uw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                    blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
                dw[k] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                    blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
                if (!gw[k] || !uw[k] || !dw[k]) {
                    for (int j = 0; j <= k; j++) {
                        int e = sel_ids[t * QWEN4_TOP_K + j];
                        if (gw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_GATE);
                        if (uw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_UP);
                        if (dw[j]) expert_cache_release_key(&ctx->expert_cache, block_idx, e, EXPERT_COMP_DOWN);
                    }
                    return -1;
                }
            }
            uint8_t x_q8k[(QWEN4_N_EMBD / 256) * 292];
            q8k_quant_row(x, x_q8k, QWEN4_N_EMBD);
            int expert_fail[QWEN4_TOP_K] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                expert_fail[k] = run_packed_expert(x_q8k, gw[k], blk->gate_exp_type, uw[k], blk->up_exp_type, dw[k], blk->down_exp_type, exp_out[k]);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                int eid = sel_ids[t * QWEN4_TOP_K + k];
                expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN);
                expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP);
                expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE);
            }
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                if (expert_fail[k] != 0) return -1;
                float w = sel_w[t * QWEN4_TOP_K + k];
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * exp_out[k][d];
                    if (!isfinite(dst[d])) return -1;
                }
            }
        }
        return 0;
    }

    /* Execute CPU active/remainder expert slices via zero-copy indexed 8-thread SVE2 MUL_MAT_ID */
    const size_t q8k_in_row  = (QWEN4_N_EMBD / 256u) * 292u;
    const size_t q8k_act_row = (QWEN4_FFN_EXP / 256u) * 292u;
    uint8_t *all_q8k     = ctx->moe_all_q8k;
    float   *act_all     = ctx->moe_act_all;
    uint8_t *act_q8k     = ctx->moe_act_q8k;
    float   *all_exp_out = ctx->moe_all_exp_out;

    int q8_prepared = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t cpu_active_u[QWEN4_N_EXPERTS];
        size_t n_cpu_u = 0;
        size_t total_cpu_rows = 0;
        for (size_t u = 0; u < n_active; u++) {
            if (cpu_cnt[u] > 0) {
                cpu_active_u[n_cpu_u++] = u;
                total_cpu_rows += cpu_cnt[u];
            }
        }

        if (n_cpu_u > 0) {
            if (!q8_prepared) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 8)
#endif
                for (size_t t = 0; t < n_rows; t++) {
                    q8k_quant_row(ffn_in + t * QWEN4_N_EMBD, all_q8k + t * q8k_in_row, QWEN4_N_EMBD);
                }
                q8_prepared = 1;
            }

            const uint8_t *agw[QWEN4_N_EXPERTS], *auw[QWEN4_N_EXPERTS], *adw[QWEN4_N_EXPERTS];
            int acq_ok = 1;
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                agw[u] = auw[u] = adw[u] = NULL;
            }
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                int eid = active_eids[u];
                agw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE,
                    blk->gate_exps + (size_t) eid * blk->gate_exp_stride, blk->gate_exp_stride, blk->gate_exp_type);
                auw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP,
                    blk->up_exps + (size_t) eid * blk->up_exp_stride, blk->up_exp_stride, blk->up_exp_type);
                adw[u] = expert_cache_acquire_raw(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN,
                    blk->down_exps + (size_t) eid * blk->down_exp_stride, blk->down_exp_stride, blk->down_exp_type);
                if (!agw[u] || !auw[u] || !adw[u]) { acq_ok = 0; break; }
            }
            int any_fail = !acq_ok;
            if (acq_ok) {
                const size_t n_sub = (qwen4_compact_hc_enabled() && n_rows >= 16u && n_cpu_u >= 16u) ? 2u : 8u;
                const size_t n_tiles = n_cpu_u * n_sub;
                int gate_fail = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_fail)
#endif
                {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (size_t tile = 0; tile < n_tiles; tile++) {
                        size_t u = cpu_active_u[tile / n_sub];
                        size_t s = tile % n_sub;
                        size_t off = cpu_start[u];
                        size_t cnt = cpu_cnt[u];
                        const size_t slice_n = QWEN4_FFN_EXP / n_sub; /* 256 or 64 */
                        const size_t r0 = s * slice_n;
                        const size_t gate_bytes = ggml_weight_row_bytes(blk->gate_exp_type, QWEN4_N_EMBD);
                        const size_t up_bytes = ggml_weight_row_bytes(blk->up_exp_type, QWEN4_N_EMBD);
                        float gs_stack[32 * 256], us_stack[32 * 256];
                        float *gs = cnt <= 32u ? gs_stack : malloc(cnt * slice_n * sizeof(float));
                        float *us = cnt <= 32u ? us_stack : malloc(cnt * slice_n * sizeof(float));
                        if (!gs || !us) {
                            if (gs != gs_stack) free(gs);
                            if (us != us_stack) free(us);

#ifdef _OPENMP
#pragma omp atomic write
#endif
                            gate_fail = 1;
                            continue;
                        }
                        if (matmul_q8k_any_indexed(all_q8k, assign_tok + off,
                                                   agw[u] + r0 * gate_bytes, blk->gate_exp_type,
                                                   gs, cnt, slice_n, QWEN4_N_EMBD) != 0 ||
                            matmul_q8k_any_indexed(all_q8k, assign_tok + off,
                                                   auw[u] + r0 * up_bytes, blk->up_exp_type,
                                                   us, cnt, slice_n, QWEN4_N_EMBD) != 0) {

#ifdef _OPENMP
#pragma omp atomic write
#endif
                            gate_fail = 1;
                        } else {
                            for (size_t r = 0; r < cnt; r++) {
                                float *dst_act = act_all + (off + r) * QWEN4_FFN_EXP + r0;
                                moe_swiglu_apply(dst_act, gs + r * slice_n, us + r * slice_n, slice_n);
                            }
                        }
                        if (gs != gs_stack) free(gs);
                        if (us != us_stack) free(us);
                    }

                    if (!gate_fail) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (size_t ci = 0; ci < n_cpu_u; ci++) {
                            size_t u = cpu_active_u[ci];
                            for (size_t p = cpu_start[u]; p < cpu_start[u] + cpu_cnt[u]; p++) {
                                q8k_quant_row(act_all + p * QWEN4_FFN_EXP,
                                              act_q8k + p * q8k_act_row, QWEN4_FFN_EXP);
                            }
                        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                        for (size_t tile = 0; tile < n_tiles; tile++) {
                            size_t u = cpu_active_u[tile / n_sub];
                            size_t s = tile % n_sub;
                            size_t off = cpu_start[u];
                            size_t cnt = cpu_cnt[u];
                            const size_t slice_n = QWEN4_N_EMBD / n_sub; /* 1024 or 256 */
                            const size_t r0 = s * slice_n;
                            const size_t down_bytes = ggml_weight_row_bytes(blk->down_exp_type, QWEN4_FFN_EXP);
                            float ds_stack[32 * 1024];
                            float *ds = cnt <= 32u ? ds_stack : malloc(cnt * slice_n * sizeof(float));
                            if (!ds) {
                                any_fail = 1;
                                continue;
                            }
                            if (matmul_q8k_any_prequant(act_q8k + off * q8k_act_row,
                                                        adw[u] + r0 * down_bytes, blk->down_exp_type,
                                                        ds, cnt, slice_n, QWEN4_FFN_EXP) != 0) {
                                any_fail = 1;
                            } else {
                                for (size_t r = 0; r < cnt; r++) {
                                    size_t dst_slot = assign_tok[off + r] * QWEN4_TOP_K +
                                                      (size_t) assign_slot[off + r];
                                    memcpy(all_exp_out + dst_slot * QWEN4_N_EMBD + r0,
                                           ds + r * slice_n, slice_n * sizeof(float));
                                }
                            }
                            if (ds != ds_stack) free(ds);
                        }
                    }
                }
                any_fail |= gate_fail;
            }
            for (size_t ci = 0; ci < n_cpu_u; ci++) {
                size_t u = cpu_active_u[ci];
                int eid = active_eids[u];
                if (adw[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_DOWN);
                if (auw[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_UP);
                if (agw[u]) expert_cache_release_key(&ctx->expert_cache, block_idx, eid, EXPERT_COMP_GATE);
            }
            if (any_fail) {
                if (npu_submitted && pass == 0) (void) npu_wait_async(ctx->npu_prefill);
                return -1;
            }
            if (ctx->npu_prefill) ctx->npu_prefill->routed_cpu_rows += (uint64_t) total_cpu_rows;
        }

        if (pass == 0 && npu_submitted) {
            if (npu_wait_async(ctx->npu_prefill) == 0) {
                break;
            }
            /* Contained NPU failure: discard uncommitted NPU buffer and recompute those slices on CPU */
            npu_submitted = 0;
            for (size_t u = 0; u < n_active; u++) {
                size_t npu_done = cpu_start[u] - exp_offs[u];
                cpu_start[u] = exp_offs[u];
                cpu_cnt[u]   = npu_done;
            }
            continue;
        }
        break;
    }

    /* Combine shared expert + NPU routed tiles + CPU routed remainders */
    if (npu_submitted) {
        for (size_t i = 0; i < n_rows * QWEN4_N_EMBD; i++) {
            ffn_out[i] = sh_out[i] + ctx->moe_npu_accum[i];
            if (!isfinite(ffn_out[i])) return -1;
        }
        for (size_t u = 0; u < n_active; u++) {
            for (size_t p = cpu_start[u]; p < cpu_start[u] + cpu_cnt[u]; p++) {
                size_t tok = assign_tok[p];
                int slot = assign_slot[p];
                float w = sel_w[tok * QWEN4_TOP_K + (size_t) slot];
                float *dst = ffn_out + tok * QWEN4_N_EMBD;
                const float *eo = all_exp_out + (tok * QWEN4_TOP_K + (size_t) slot) * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * eo[d];
                    if (!isfinite(dst[d])) return -1;
                }
            }
        }
    } else {
        memcpy(ffn_out, sh_out, n_rows * QWEN4_N_EMBD * sizeof(float));
        for (size_t t = 0; t < n_rows; t++) {
            float *dst = ffn_out + t * QWEN4_N_EMBD;
            for (int k = 0; k < QWEN4_TOP_K; k++) {
                float w = sel_w[t * QWEN4_TOP_K + k];
                const float *eo = all_exp_out + (t * QWEN4_TOP_K + (size_t) k) * QWEN4_N_EMBD;
                for (int d = 0; d < QWEN4_N_EMBD; d++) {
                    dst[d] += w * eo[d];
                    if (!isfinite(dst[d])) return -1;
                }
            }
        }
    }
    return 0;
}

#if defined(QWEN4_HAVE_XE)
typedef struct {
    const float   *a_f32;
    const uint8_t *b_q8;
    float         *c;
    float         *cpu_vals;
    int           *cpu_ids;
    size_t         m, n, k, col_beg;
} xe_head_cpu_job;

static int xe_head_argmax_cb(void *opaque) {
    xe_head_cpu_job *j = (xe_head_cpu_job *) opaque;
    return matmul_q8_0_argmax_cols_cpu(j->a_f32, j->b_q8, j->m, j->k,
                                       j->col_beg, j->n, j->cpu_vals, j->cpu_ids);
}

static int xe_head_logits_cb(void *opaque) {
    xe_head_cpu_job *j = (xe_head_cpu_job *) opaque;
    return matmul_q8_0_f32_cols_cpu(j->a_f32, j->b_q8, j->c,
                                    j->m, j->n, j->k, j->col_beg, j->n);
}
#endif

static int forward_pass_run_impl(forward_pass_ctx *ctx, const int *input_tokens,
                                 int seq_len, int tree_fork, int head_all, float *output_logits,
                                 int *out_argmax_ids, float *out_h_nextn,
                                 int n_snaps, const int *snap_indices,
                                 qwen4_state_checkpoint *const *out_ckpts) {
    if (!ctx || !input_tokens || seq_len <= 0) return -1;
    if (n_snaps < 0 || n_snaps > QWEN4_MAX_INLINE_SNAPS) return -1;
    if (n_snaps > 0 && (!snap_indices || !out_ckpts)) return -1;
    if (tree_fork && (seq_len != 3 || n_snaps != 1 || snap_indices[0] != 0 || !out_ckpts[0])) return -1;

    const size_t T = (size_t) seq_len;
    const int want_head = (output_logits != NULL || out_argmax_ids != NULL);
    const size_t logit_rows = want_head ? (head_all ? T : 1u) : 0u;

    int valid_snaps = 0;
    int eff_indices[QWEN4_MAX_INLINE_SNAPS];
    qwen4_state_checkpoint *eff_ckpts[QWEN4_MAX_INLINE_SNAPS];
    memset(eff_indices, 0, sizeof(eff_indices));
    memset(eff_ckpts, 0, sizeof(eff_ckpts));
    for (int s = 0; s < n_snaps; s++) {
        if (out_ckpts[s] && snap_indices[s] >= 0 && snap_indices[s] < seq_len) {
            if (valid_snaps > 0 && snap_indices[s] <= eff_indices[valid_snaps - 1]) return -1;
            eff_indices[valid_snaps] = snap_indices[s];
            eff_ckpts[valid_snaps]   = out_ckpts[s];
            valid_snaps++;
        }
    }

    if (engine_ensure_pass_ws(ctx, T, logit_rows) != 0) return -1;
    float *streams   = ctx->ws_streams;
    float *mixed     = ctx->ws_mixed;
    float *inject    = ctx->ws_inject;
    float *blk_out   = ctx->ws_blk_out;
    float *last_norm = logit_rows > 0 ? ctx->ws_last_norm : NULL;
    int rc = -1;
    int do_profile = getenv("QWEN4_PROFILE") != NULL;
    double t_hc = 0.0, t_mix = 0.0, t_ssm = 0.0, t_qsa = 0.0, t_moe = 0.0, t_head = 0.0, tb;

    for (int s = 0; s < valid_snaps; s++) {
        qwen4_checkpoint_release(eff_ckpts[s]);
        memset(&eff_ckpts[s]->ple, 0, sizeof(eff_ckpts[s]->ple));
        memset(eff_ckpts[s]->mtp_pending_h, 0, sizeof(eff_ckpts[s]->mtp_pending_h));
    }

    /* Kick off asynchronous NVMe `MADV_WILLNEED` DMA for Block 1's 41 GB PLE rows
     * BEFORE Block 0 starts, hiding NVMe latency behind Block 0's compute (2.2 ms decode / 210 ms prefill)! */
    if (T <= 4096u && QWEN4_N_BLOCKS > 1 && ctx->blocks[1].ple.enabled && ctx->ssm_state[1]) {
        ple_prefetch_async(&ctx->blocks[1].ple, input_tokens, T, ctx->ssm_state[1], tree_fork);
    }

    /* 1. Embed each token (or inject multimodal visual embeddings) and replicate across 4 HC streams */
    for (size_t t = 0; t < T; t++) {
        float emb[QWEN4_N_EMBD];
        const float *vis_row = NULL;
        if (ctx->n_vis_spans > 0 && ctx->vis_spans) {
            int kv_pos = ctx->pos + (int) t;
            for (int v = 0; v < ctx->n_vis_spans; v++) {
                const qwen4_vis_span_t *sp = &ctx->vis_spans[v];
                int n_sp = sp->nx * sp->ny;
                if (sp->embd && kv_pos >= sp->kv_start && kv_pos < sp->kv_start + n_sp) {
                    vis_row = sp->embd + (size_t)(kv_pos - sp->kv_start) * QWEN4_N_EMBD;
                    break;
                }
            }
        }
        const float *src_emb = vis_row;
        if (!src_emb) {
            if (engine_embed_token(ctx, input_tokens[t], emb) != 0) goto cleanup;
            src_emb = emb;
        }
        float *tok_streams = streams + t * QWEN4_HC_DIM;
        for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
            memcpy(tok_streams + s * QWEN4_N_EMBD, src_emb, QWEN4_N_EMBD * sizeof(float));
        }
    }

    /* 2. Run all 40 blocks in exact qwen4exp order: PLE -> attn HC -> mixer -> combine -> ffn HC -> MoE -> combine */
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        qwen4_block_ctx *blk = &ctx->blocks[b];
        blk->hc_attn.npu = ctx->npu_prefill;
        blk->hc_ffn.npu  = ctx->npu_prefill;
        blk->ssm.npu     = ctx->npu_prefill;
        blk->qsa.npu     = ctx->npu_prefill;

        if (blk->ple.enabled) {
            if (tree_fork) {
                if (ple_run_tree2_ex(&blk->ple, input_tokens, ctx->ssm_state[b], streams,
                                     &eff_ckpts[0]->ple) != 0)
                    goto cleanup;
            } else {
                qwen4_ple_snapshot *psnaps[QWEN4_MAX_INLINE_SNAPS];
                for (int s = 0; s < valid_snaps; s++) psnaps[s] = &eff_ckpts[s]->ple;
                if (ple_run_multi_ex(&blk->ple, input_tokens, T, ctx->ssm_state[b], streams,
                                     valid_snaps, eff_indices, psnaps) != 0)
                    goto cleanup;
            }
        }

        tb = profile_now_ms();
        if (hc_mix(&blk->hc_attn, streams, T, mixed, inject) != 0) goto cleanup;
        if (do_profile) t_hc += profile_now_ms() - tb;

        tb = profile_now_ms();
        if (blk->is_qsa) {
            int arc = tree_fork
                ? attention_run_tree2(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos)
                : attention_run(&blk->qsa, mixed, blk_out, ctx->kv_cache[b], ctx->pos, seq_len);
            if (arc != 0) goto cleanup;
        } else {
            int sslot = qwen4_ssm_slot(b);
            if (tree_fork) {
                if (ssm_run_tree2_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b],
                                     &eff_ckpts[0]->ssm[sslot]) != 0)
                    goto cleanup;
            } else {
                qwen4_ssm_snapshot *ssnaps[QWEN4_MAX_INLINE_SNAPS];
                for (int s = 0; s < valid_snaps; s++) ssnaps[s] = &eff_ckpts[s]->ssm[sslot];
                if (ssm_run_multi_ex(&blk->ssm, mixed, blk_out, ctx->ssm_state[b], seq_len,
                                     valid_snaps, eff_indices, ssnaps) != 0)
                    goto cleanup;
            }
        }
        if (do_profile) {
            double elapsed = profile_now_ms() - tb;
            t_mix += elapsed;
            if (blk->is_qsa) t_qsa += elapsed; else t_ssm += elapsed;
        }

        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;

        tb = profile_now_ms();
        if (hc_mix(&blk->hc_ffn, streams, T, mixed, inject) != 0) goto cleanup;
        if (do_profile) t_hc += profile_now_ms() - tb;

        tb = profile_now_ms();
        if (engine_run_block_moe(ctx, b, mixed, T, blk_out) != 0) goto cleanup;
        if (do_profile) t_moe += profile_now_ms() - tb;

        if (hc_combine(blk_out, inject, T, streams) != 0) goto cleanup;

        if (T >= 64u && ctx->on_block_step &&
            ctx->on_block_step(b + 1, QWEN4_N_BLOCKS, ctx->block_step_user) != 0) {
            goto cleanup;
        }
    }

    if (out_h_nextn) {
        memcpy(out_h_nextn, streams, T * QWEN4_HC_DIM * sizeof(float));
    }
    for (int s = 0; s < valid_snaps; s++) {
        int sidx = eff_indices[s];
        memcpy(eff_ckpts[s]->mtp_pending_h, streams + (size_t) sidx * QWEN4_HC_DIM,
               QWEN4_HC_DIM * sizeof(float));
        eff_ckpts[s]->pos = ctx->pos + sidx + 1;
        eff_ckpts[s]->in_live_kv = 1;
        eff_ckpts[s]->valid = 1;
    }

    /* 3. Final output HC -> Q8_0 LM head [2048 -> 248320] */
    if (logit_rows > 0) {
        tb = profile_now_ms();
        const float *head_streams = head_all ? streams : (streams + (T - 1) * QWEN4_HC_DIM);
        if (hc_mix(&ctx->output_hc, head_streams, logit_rows, last_norm, NULL) != 0) goto cleanup;
        int head_done = 0;
#if defined(QWEN4_HAVE_XE)
        if (qwen4_xe_is_enabled() && !ctx->npu_prefill && ctx->output_type == GGML_T_Q8_0 &&
            ctx->vocab_size > 62080) {
            const char *ehm = getenv("QWEN4_XE_HEAD_MIN_ROWS");
            long h_min = (ehm && *ehm) ? strtol(ehm, NULL, 10) : 32;
            const size_t xe_n = 62080u; /* 25% of 248,320 (<= 65,535 uint16 shader limit, 64-aligned) */
            if (h_min > 0 && logit_rows >= (size_t) h_min) {
                if (!output_logits && out_argmax_ids) {
                    float gpu_v_stk[32], cpu_v_stk[32];
                    int   gpu_i_stk[32], cpu_i_stk[32];
                    float *gpu_v = logit_rows <= 32u ? gpu_v_stk : malloc(logit_rows * sizeof(float));
                    float *cpu_v = logit_rows <= 32u ? cpu_v_stk : malloc(logit_rows * sizeof(float));
                    int   *gpu_i = logit_rows <= 32u ? gpu_i_stk : malloc(logit_rows * sizeof(int));
                    int   *cpu_i = logit_rows <= 32u ? cpu_i_stk : malloc(logit_rows * sizeof(int));
                    if (gpu_v && cpu_v && gpu_i && cpu_i) {
                        xe_head_cpu_job hj = {
                            .a_f32 = last_norm, .b_q8 = ctx->output_weight, .c = NULL,
                            .cpu_vals = cpu_v, .cpu_ids = cpu_i,
                            .m = logit_rows, .n = (size_t) ctx->vocab_size,
                            .k = QWEN4_N_EMBD, .col_beg = xe_n,
                        };
                        if (qwen4_xe_argmax_q8_0_f32_coop(last_norm, ctx->output_weight,
                                                          logit_rows, xe_n, QWEN4_N_EMBD,
                                                          gpu_v, gpu_i, xe_head_argmax_cb, &hj) == 0) {
                            for (size_t r = 0; r < logit_rows; r++) {
                                /* gpu_i[r] < xe_n <= cpu_i[r]: strict '>' preserves lowest-ID tie rule! */
                                out_argmax_ids[r] = (cpu_v[r] > gpu_v[r]) ? cpu_i[r] : gpu_i[r];
                            }
                            head_done = 1;
                        }
                    }
                    if (gpu_v != gpu_v_stk) free(gpu_v);
                    if (cpu_v != cpu_v_stk) free(cpu_v);
                    if (gpu_i != gpu_i_stk) free(gpu_i);
                    if (cpu_i != cpu_i_stk) free(cpu_i);
                } else if (output_logits) {
                    xe_head_cpu_job hj = {
                        .a_f32 = last_norm, .b_q8 = ctx->output_weight, .c = output_logits,
                        .cpu_vals = NULL, .cpu_ids = NULL,
                        .m = logit_rows, .n = (size_t) ctx->vocab_size,
                        .k = QWEN4_N_EMBD, .col_beg = xe_n,
                    };
                    if (qwen4_xe_dense_q8_0_f32_ncol_coop(last_norm, ctx->output_weight, output_logits,
                                                          logit_rows, xe_n, (size_t) ctx->vocab_size,
                                                          QWEN4_N_EMBD, xe_head_logits_cb, &hj) == 0) {
                        if (check_finite_f32_buf(output_logits, logit_rows * (size_t) ctx->vocab_size) != 0)
                            goto cleanup;
                        if (out_argmax_ids) {
                            for (size_t r = 0; r < logit_rows; r++) {
                                const float *row = output_logits + r * (size_t) ctx->vocab_size;
                                int best = 0; float best_v = row[0];
                                for (int v = 1; v < ctx->vocab_size; v++) {
                                    if (row[v] > best_v) { best_v = row[v]; best = v; }
                                }
                                out_argmax_ids[r] = best;
                            }
                        }
                        head_done = 1;
                    }
                }
            }
        }
#endif
        if (!head_done && ctx->output_q2h && ctx->output_type == GGML_T_Q8_0 &&
            logit_rows >= 1u && logit_rows <= 8u
#if defined(__x86_64__)
            && qwen4_x86_get_kernels()->silu_vec != NULL
#endif
            ) {
            if (matmul_q2h_trunk_q8_0_rows(last_norm, ctx->output_q2h, ctx->output_weight,
                                           logit_rows, (size_t) ctx->vocab_size, QWEN4_N_EMBD,
                                           output_logits, out_argmax_ids) == 0) {
                head_done = 1;
            }
        }
        if (!head_done && output_logits) {
            if (matmul_any_f32(last_norm, ctx->output_weight, ctx->output_type,
                               output_logits, logit_rows,
                               (size_t) ctx->vocab_size, QWEN4_N_EMBD) != 0) {
                goto cleanup;
            }
            if (check_finite_f32_buf(output_logits, logit_rows * (size_t) ctx->vocab_size) != 0)
                goto cleanup;
            if (out_argmax_ids) {
                for (size_t r = 0; r < logit_rows; r++) {
                    const float *row = output_logits + r * (size_t) ctx->vocab_size;
                    int best = 0; float best_v = row[0];
                    for (int v = 1; v < ctx->vocab_size; v++) {
                        if (row[v] > best_v) { best_v = row[v]; best = v; }
                    }
                    out_argmax_ids[r] = best;
                }
            }
        } else if (!head_done && out_argmax_ids) {
            if (matmul_any_argmax_rows(last_norm, ctx->output_weight, ctx->output_type,
                                       logit_rows, (size_t) ctx->vocab_size,
                                       QWEN4_N_EMBD, out_argmax_ids) != 0) {
                goto cleanup;
            }
        }
        if (do_profile) t_head += profile_now_ms() - tb;
    }

    if (do_profile) {
        fprintf(stderr, "profile forward(T=%d): HC=%.3fms GDN=%.3fms QSA=%.3fms MoE=%.3fms head=%.3fms total=%.3fms\n",
                seq_len, t_hc, t_ssm, t_qsa, t_moe, t_head, t_hc + t_mix + t_moe + t_head);
    }
    ctx->pos += tree_fork ? 2 : seq_len;
    rc = 0;

cleanup:
    return rc;
}

int forward_pass_run_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                              int seq_len, int logits_all, float *output_logits,
                              float *out_h_nextn, int n_snaps, const int *snap_indices,
                              qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, logits_all,
                                 output_logits, NULL, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_greedy_multi_ex(forward_pass_ctx *ctx, const int *input_tokens,
                                     int seq_len, int argmax_all, int *out_argmax_ids,
                                     float *out_h_nextn, int n_snaps, const int *snap_indices,
                                     qwen4_state_checkpoint *const *out_ckpts) {
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, argmax_all,
                                 NULL, out_argmax_ids, out_h_nextn,
                                 n_snaps, snap_indices, out_ckpts);
}

int forward_pass_run_tree2_greedy(forward_pass_ctx *ctx, const int tokens[3],
                                  int out_argmax_ids[3], float *out_h_nextn,
                                  qwen4_state_checkpoint *out_ckpt0) {
    if (!out_ckpt0 || !out_argmax_ids) return -1;
    const int s0 = 0;
    qwen4_state_checkpoint *arr[1] = {out_ckpt0};
    return forward_pass_run_impl(ctx, tokens, 3, 1, 1, NULL, out_argmax_ids, out_h_nextn,
                                 1, &s0, arr);
}

int forward_pass_run_tree2_ex(forward_pass_ctx *ctx, const int tokens[3],
                              float *output_logits, float *out_h_nextn,
                              qwen4_state_checkpoint *out_ckpt0) {
    if (!out_ckpt0 || !output_logits) return -1;
    const int s0 = 0;
    qwen4_state_checkpoint *arr[1] = {out_ckpt0};
    return forward_pass_run_impl(ctx, tokens, 3, 1, 1, output_logits, NULL, out_h_nextn,
                                 1, &s0, arr);
}

int forward_pass_run_ex(forward_pass_ctx *ctx, const int *input_tokens,
                        int seq_len, int logits_all, float *output_logits,
                        float *out_h_nextn, int snap_idx,
                        qwen4_state_checkpoint *out_ckpt) {
    if (out_ckpt && snap_idx >= 0) {
        qwen4_state_checkpoint *arr[1] = {out_ckpt};
        return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, logits_all,
                                     output_logits, NULL, out_h_nextn, 1, &snap_idx, arr);
    }
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, logits_all,
                                 output_logits, NULL, out_h_nextn, 0, NULL, NULL);
}

int forward_pass_run_greedy_ex(forward_pass_ctx *ctx, const int *input_tokens,
                               int seq_len, int argmax_all, int *out_argmax_ids,
                               float *out_h_nextn, int snap_idx,
                               qwen4_state_checkpoint *out_ckpt) {
    if (out_ckpt && snap_idx >= 0) {
        qwen4_state_checkpoint *arr[1] = {out_ckpt};
        return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, argmax_all,
                                     NULL, out_argmax_ids, out_h_nextn, 1, &snap_idx, arr);
    }
    return forward_pass_run_impl(ctx, input_tokens, seq_len, 0, argmax_all,
                                 NULL, out_argmax_ids, out_h_nextn, 0, NULL, NULL);
}

int forward_pass_run(forward_pass_ctx *ctx, const int *input_tokens,
                     int seq_len, float *output_logits) {
    if (!output_logits) return -1;
    return forward_pass_run_ex(ctx, input_tokens, seq_len, 0, output_logits, NULL, -1, NULL);
}
