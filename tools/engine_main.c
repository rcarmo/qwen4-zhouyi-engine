#define _GNU_SOURCE
/*
 * Standalone Qwen4-35B-A3B raw-C engine CLI.
 *
 * Modes:
 *   --check-model <shard1> <shard2> <shard3>
 *   --prompt TEXT [--max-tokens N] <shard1> <shard2> <shard3>
 *
 * Runtime dependencies: none beyond libc/libm, the three mapped GGUF shards,
 * and (optionally) /dev/aipu once A3 NPU prefill is attached. Decode and the
 * current fallback graph run wholly on the A720 CPU.
 */

#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "xe_backend.h"
#include "engine.h"
#include "npu_prefill.h"
#include "quant.h"
#include "gguf.h"
#include "hw_caps.h"
#include "speculative.h"
#include "tokenizer.h"
#include "vision.h"

static int greedy_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) { best = i; best_v = logits[i]; }
    }
    return best;
}

static int pin_perf_cores(void) {
    return qwen4_pin_perf_cpus();
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static double cpu_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static int check_model(const char *const *paths, int npaths) {
    gguf_model_set set;
    if (gguf_set_open(&set, paths, npaths) != 0) {
        fprintf(stderr, "engine_main: failed to open GGUF shards\n");
        return 1;
    }
    forward_pass_ctx ctx;
    if (forward_pass_init(&ctx, &set, 0, 0) != 0) {
        fprintf(stderr, "engine_main: forward_pass_init failed\n");
        gguf_set_close(&set);
        return 1;
    }
    float emb[QWEN4_N_EMBD];
    int rc = engine_embed_token(&ctx, 42, emb);
    printf("Initialized Qwen4-35B-A3B (%llu tensors, %d blocks, vocab=%d); token[42][0]=%.9f\n",
           (unsigned long long) set.total_tensors, ctx.num_blocks, ctx.vocab_size,
           rc == 0 ? emb[0] : 0.0f);
    forward_pass_cleanup(&ctx);
    gguf_set_close(&set);
    return rc == 0 ? 0 : 1;
}

typedef struct {
    const char *mtp_model;
    const char *mmproj_model;
    const char *image_path;
    int         compact_mmproj;
    const char *spec_type;
    int         ngram_n;
    int         ngram_m;
    int         ngram_adaptive;
    int         ngram_rank;
    int         mtp_draft_max;
    int         repeat_warm;
    float       temperature;
    int         top_k;
    float       top_p;
    float       min_p;
    float       repeat_penalty;
    float       frequency_penalty;
    float       presence_penalty;
    float       dry_multiplier;
    int         think_loop_break;
    uint64_t    seed;
} cli_spec_opts;

static int generate_speculative(const char *prompt, int max_tokens,
                                const char *const *paths, int npaths, int use_npu,
                                const cli_spec_opts *sopts) {
    if (!prompt || max_tokens == 0 || !sopts) {
        fprintf(stderr, "engine_main: invalid prompt or --max-tokens\n");
        return 2;
    }
    gguf_model_set set;
    if (gguf_set_open(&set, paths, npaths) != 0) {
        fprintf(stderr, "engine_main: failed to open GGUF shards\n");
        return 1;
    }

    qwen_tokenizer tokenizer;
    forward_pass_ctx ctx;
    qwen4_mtp_ctx mtp;
    qwen4_session sess;
    zhouyi_dev npu_dev;
    prefill_ctx npu_prefill;
    int npu_opened = 0, npu_ready = 0;
    int mtp_ok = 0;
    memset(&mtp, 0, sizeof(mtp));
    memset(&sess, 0, sizeof(sess));
    memset(&npu_dev, 0, sizeof(npu_dev));
    memset(&npu_prefill, 0, sizeof(npu_prefill));

    if (tokenizer_init(&tokenizer, &set) != 0) {
        fprintf(stderr, "engine_main: tokenizer_init failed\n");
        gguf_set_close(&set);
        return 1;
    }
    if (forward_pass_init(&ctx, &set, 0, 0) != 0) {
        fprintf(stderr, "engine_main: forward_pass_init failed\n");
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }

    int want_ngram = 1;
    int want_mtp = (sopts->mtp_model && sopts->mtp_model[0]) ? 1 : 0;
    if (sopts->spec_type && sopts->spec_type[0]) {
        want_ngram = strstr(sopts->spec_type, "ngram") != NULL;
        want_mtp   = strstr(sopts->spec_type, "mtp") != NULL;
        if (strcmp(sopts->spec_type, "none") == 0) {
            want_ngram = 0;
            want_mtp = 0;
        }
    }

    if (want_mtp) {
        if (qwen4_mtp_init(&mtp, &ctx, &set, sopts->mtp_model) != 0) {
            fprintf(stderr, "engine_main: failed to initialize MTP draft model '%s'\n",
                    sopts->mtp_model ? sopts->mtp_model : "(inline)");
            forward_pass_cleanup(&ctx);
            tokenizer_cleanup(&tokenizer);
            gguf_set_close(&set);
            return 1;
        }
        mtp_ok = 1;
        fprintf(stderr, "engine_main: MTP blk.40 ready (shares_embd=%d, shares_output=%d, gate_type=%s)\n",
                mtp.shares_embd, mtp.shares_output, ggml_type_name(mtp.gate_exp_type));
    }

    if (use_npu) {
        if (zhouyi_open(&npu_dev, "/dev/aipu") == 0) {
            npu_opened = 1;
            if (prefill_init(&npu_prefill, &npu_dev, 0, "assets/q4m_24x512x2048") == 0) {
                npu_ready = 1;
                ctx.npu_dev = &npu_dev;
                ctx.npu_prefill = &npu_prefill;
                if (mtp_ok) {
                    mtp.qsa.npu = &npu_prefill;
                    mtp.hc_attn.npu = &npu_prefill;
                }
                fprintf(stderr, "engine_main: Zhouyi NPU active (resident dense Q8_0 + 2-bit Q2_K gate/up + 4-bit Q4_K down + async CPU overlap)\n");
            } else {
                fprintf(stderr, "engine_main: Zhouyi init failed (%s); using CPU fallback\n", strerror(errno));
            }
        } else {
            fprintf(stderr, "engine_main: /dev/aipu unavailable (%s); using CPU fallback\n", strerror(errno));
        }
    }

    if (qwen4_session_init(&sess, &ctx, mtp_ok ? &mtp : NULL) != 0) {
        fprintf(stderr, "engine_main: session init failed\n");
        if (npu_ready) prefill_cleanup(&npu_prefill);
        if (npu_opened) zhouyi_close(&npu_dev);
        qwen4_mtp_cleanup(&mtp);
        forward_pass_cleanup(&ctx);
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }

    size_t prompt_cap = strlen(prompt) * 4 + 4096;
    int *prompt_ids = malloc(prompt_cap * sizeof(int));
    if (!prompt_ids) {
        qwen4_session_cleanup(&sess);
        if (npu_ready) prefill_cleanup(&npu_prefill);
        if (npu_opened) zhouyi_close(&npu_dev);
        qwen4_mtp_cleanup(&mtp);
        forward_pass_cleanup(&ctx);
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }

    float *vis_embd = NULL;
    qwen4_vis_span_t vis_span = {0};
    int n_vis = 0;
    uint64_t vis_hash = 0;
    size_t prompt_n = 0;

    if (sopts->image_path && sopts->image_path[0]) {
        if (!sopts->mmproj_model || !sopts->mmproj_model[0]) {
            fprintf(stderr, "engine_main: --image requires --mmproj <mmproj.gguf>\n");
            free(prompt_ids);
            qwen4_session_cleanup(&sess);
            if (npu_ready) prefill_cleanup(&npu_prefill);
            if (npu_opened) zhouyi_close(&npu_dev);
            qwen4_mtp_cleanup(&mtp);
            forward_pass_cleanup(&ctx);
            tokenizer_cleanup(&tokenizer);
            gguf_set_close(&set);
            return 2;
        }
        qwen4_vision_ctx vis;
        int nx = 0, ny = 0;
        double tv0 = now_ms();
        int vrc = qwen4_vision_load(&vis, sopts->mmproj_model, sopts->compact_mmproj);
        if (vrc == 0 && npu_ready) vis.npu = &npu_prefill;
        if (vrc != 0 ||
            qwen4_vision_encode_file(&vis, sopts->image_path,
                                     QWEN4_VIS_DEFAULT_MIN_PIXELS, 524288LL,
                                     &vis_embd, &nx, &ny) != 0) {
            fprintf(stderr, "engine_main: failed to encode image '%s' with '%s'\n",
                    sopts->image_path, sopts->mmproj_model);
            qwen4_vision_free(&vis);
            free(prompt_ids);
            qwen4_session_cleanup(&sess);
            if (npu_ready) prefill_cleanup(&npu_prefill);
            if (npu_opened) zhouyi_close(&npu_dev);
            qwen4_mtp_cleanup(&mtp);
            forward_pass_cleanup(&ctx);
            tokenizer_cleanup(&tokenizer);
            gguf_set_close(&set);
            return 1;
        }
        qwen4_vision_free(&vis);
        fprintf(stderr, "engine_main: encoded '%s' -> %dx%d (%d tokens) in %.1f ms\n",
                sopts->image_path, nx, ny, nx * ny, now_ms() - tv0);

        int id_ims  = tokenizer_lookup(&tokenizer, (const uint8_t *) "<|im_start|>", 12);
        int id_ime  = tokenizer_lookup(&tokenizer, (const uint8_t *) "<|im_end|>", 10);
        int id_thk0 = tokenizer_lookup(&tokenizer, (const uint8_t *) "<think>", 7);
        int id_thk1 = tokenizer_lookup(&tokenizer, (const uint8_t *) "</think>", 8);
        int id_vs   = tokenizer_lookup(&tokenizer, (const uint8_t *) "<|vision_start|>", 16);
        int id_ve   = tokenizer_lookup(&tokenizer, (const uint8_t *) "<|vision_end|>", 14);
        int id_ipad = tokenizer_lookup(&tokenizer, (const uint8_t *) "<|image_pad|>", 13);

        size_t need_cap = prompt_cap + (size_t)(nx * ny) + 256u;
        int *np_ids = realloc(prompt_ids, need_cap * sizeof(int));
        if (!np_ids || id_ims < 0 || id_ime < 0 || id_vs < 0 || id_ve < 0 || id_ipad < 0) {
            free(np_ids ? np_ids : prompt_ids);
            free(vis_embd);
            qwen4_session_cleanup(&sess);
            if (npu_ready) prefill_cleanup(&npu_prefill);
            if (npu_opened) zhouyi_close(&npu_dev);
            qwen4_mtp_cleanup(&mtp);
            forward_pass_cleanup(&ctx);
            tokenizer_cleanup(&tokenizer);
            gguf_set_close(&set);
            return 1;
        }
        prompt_ids = np_ids;
        prompt_cap = need_cap;

        size_t got = 0;
        prompt_ids[prompt_n++] = id_ims;
        (void) tokenizer_encode(&tokenizer, "system\nReasoning effort is set to off.", prompt_ids + prompt_n, prompt_cap - prompt_n, &got);
        prompt_n += got;
        prompt_ids[prompt_n++] = id_ime;
        (void) tokenizer_encode(&tokenizer, "\n", prompt_ids + prompt_n, prompt_cap - prompt_n, &got);
        prompt_n += got;
        prompt_ids[prompt_n++] = id_ims;
        (void) tokenizer_encode(&tokenizer, "user\n", prompt_ids + prompt_n, prompt_cap - prompt_n, &got);
        prompt_n += got;
        prompt_ids[prompt_n++] = id_vs;
        int kv_start = (int) prompt_n;
        for (int k = 0; k < nx * ny; k++) prompt_ids[prompt_n++] = id_ipad;
        prompt_ids[prompt_n++] = id_ve;
        if (tokenizer_encode(&tokenizer, prompt, prompt_ids + prompt_n, prompt_cap - prompt_n, &got) != 0) {
            prompt_n = 0;
        } else {
            prompt_n += got;
            prompt_ids[prompt_n++] = id_ime;
            (void) tokenizer_encode(&tokenizer, "\n", prompt_ids + prompt_n, prompt_cap - prompt_n, &got);
            prompt_n += got;
            prompt_ids[prompt_n++] = id_ims;
            (void) tokenizer_encode(&tokenizer, "assistant\n", prompt_ids + prompt_n, prompt_cap - prompt_n, &got);
            prompt_n += got;
            if (id_thk0 >= 0 && id_thk1 >= 0) {
                prompt_ids[prompt_n++] = id_thk0;
                prompt_ids[prompt_n++] = id_thk1;
            }
        }
        vis_span = (qwen4_vis_span_t){ .kv_start = kv_start, .nx = nx, .ny = ny, .embd = vis_embd };
        n_vis = 1;
        vis_hash = 0x517cc1b727220a95ULL ^ (uint64_t) kv_start;
    } else if (tokenizer_encode(&tokenizer, prompt, prompt_ids, prompt_cap, &prompt_n) != 0) {
        prompt_n = 0;
    }

    if (prompt_n == 0 || prompt_n >= sess.capacity) {
        fprintf(stderr, "engine_main: tokenization failed or prompt exceeds context\n");
        free(vis_embd);
        free(prompt_ids);
        qwen4_session_cleanup(&sess);
        if (npu_ready) prefill_cleanup(&npu_prefill);
        if (npu_opened) zhouyi_close(&npu_dev);
        qwen4_mtp_cleanup(&mtp);
        forward_pass_cleanup(&ctx);
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }
    if (max_tokens < 0 || prompt_n + (size_t) max_tokens > sess.capacity) {
        max_tokens = (int)(sess.capacity - prompt_n);
    }
    int *generated = malloc((size_t) max_tokens * sizeof(int));
    if (!generated) {
        free(prompt_ids);
        qwen4_session_cleanup(&sess);
        if (npu_ready) prefill_cleanup(&npu_prefill);
        if (npu_opened) zhouyi_close(&npu_dev);
        qwen4_mtp_cleanup(&mtp);
        forward_pass_cleanup(&ctx);
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }

    qwen4_generate_params gparams;
    qwen4_generate_params_default(&gparams, tokenizer.eos_id);
    gparams.max_tokens        = max_tokens;
    gparams.temperature       = sopts->temperature;
    gparams.top_k             = sopts->top_k;
    gparams.top_p             = sopts->top_p;
    gparams.min_p             = sopts->min_p;
    gparams.repeat_penalty    = sopts->repeat_penalty;
    gparams.frequency_penalty = sopts->frequency_penalty;
    gparams.presence_penalty  = sopts->presence_penalty;
    gparams.dry_multiplier    = sopts->dry_multiplier;
    gparams.think_loop_break  = sopts->think_loop_break;
    gparams.think_start_id    = tokenizer_lookup(&tokenizer, (const uint8_t *) "<think>", 7);
    gparams.think_end_id      = tokenizer_lookup(&tokenizer, (const uint8_t *) "</think>", 8);
    if (sopts->seed != 0) gparams.seed = sopts->seed;
    gparams.enable_ngram      = want_ngram;
    gparams.enable_mtp        = want_mtp && mtp_ok;
    gparams.mtp_draft_max     = sopts->mtp_draft_max;
    gparams.ngram.size_ngram  = (uint16_t) sopts->ngram_n;
    gparams.ngram.size_mgram  = (uint16_t) sopts->ngram_m;
    gparams.ngram.adaptive    = sopts->ngram_adaptive;
    gparams.ngram.rank        = sopts->ngram_rank;

    int rc = 0;
    int rounds = sopts->repeat_warm > 0 ? (1 + sopts->repeat_warm) : 1;
    for (int r = 0; r < rounds; r++) {
        qwen4_generate_result gres;
        printf("timing: begins after GGUF/tokenizer/model/state initialization\n"
               "prompt tokens: %zu; generating up to %d token(s) (ngram=%d[n=%u,m=%u,adaptive=%d,rank=%d], mtp=%d[max=%d])\n",
               prompt_n, max_tokens,
               gparams.enable_ngram, gparams.ngram.size_ngram, gparams.ngram.size_mgram,
               gparams.ngram.adaptive, gparams.ngram.rank,
               gparams.enable_mtp, gparams.mtp_draft_max);
        fflush(stdout);

        if (qwen4_session_generate_multimodal(&sess, prompt_ids, prompt_n,
                                              n_vis ? &vis_span : NULL, n_vis, vis_hash,
                                              &gparams, generated, max_tokens,
                                              NULL, NULL, &gres) != 0) {
            fprintf(stderr, "engine_main: speculative generation failed\n");
            rc = 1;
            break;
        }

        int ngenerated = gres.generated_tokens;
        int output_tokens = ngenerated;
        if (output_tokens > 0 && generated[output_tokens - 1] == tokenizer.eos_id) output_tokens--;
        size_t output_cap = 1;
        for (int i = 0; i < output_tokens; i++) {
            size_t token_len = tokenizer.lengths[generated[i]];
            if (output_cap > SIZE_MAX - token_len) { rc = 1; break; }
            output_cap += token_len;
        }
        char *output_text = rc == 0 ? malloc(output_cap) : NULL;
        size_t output_n = 0;
        if (rc == 0 && (!output_text ||
            tokenizer_decode(&tokenizer, generated, (size_t) output_tokens,
                             output_text, output_cap, &output_n) != 0)) {
            fprintf(stderr, "engine_main: output decode failed\n");
            rc = 1;
        }
        if (rc == 0) {
            printf("output: ");
            if (output_n > 0) fwrite(output_text, 1, output_n, stdout);
            printf("\n");
        }
        free(output_text);
        if (rc != 0) break;

        printf("token_ids:");
        for (int i = 0; i < ngenerated; i++) printf(" %d", generated[i]);
        double prefill_tps = gres.prefill_ms > 0.0
                           ? (double) gres.evaluated_prompt_tokens * 1000.0 / gres.prefill_ms : 0.0;
        double decode_tps  = gres.decode_ms > 0.0 && gres.decode_tokens > 0
                           ? (double) gres.decode_tokens * 1000.0 / gres.decode_ms : 0.0;
        double decode_mean = gres.decode_tokens > 0
                           ? gres.decode_ms / (double) gres.decode_tokens : 0.0;
        printf("\nmetrics: prompt=%zu tokens (cached=%zu, eval=%zu) prefill=%.3f ms [cpu=%.3f ms] (%.3f tok/s), decoded=%d tokens (post_prefill=%d), decode_mean=%.3f ms/token [cpu=%.3f ms] (%.3f tok/s), eos=%d\n",
               gres.prompt_tokens, gres.cached_tokens, gres.evaluated_prompt_tokens,
               gres.prefill_ms, gres.prefill_cpu_ms, prefill_tps, ngenerated, gres.decode_tokens,
               decode_mean, gres.decode_cpu_ms, decode_tps, tokenizer.eos_id);
        printf("speculative: target_passes=%llu ngram=%llu/%llu (drafts=%llu) mtp=%llu/%llu (drafts=%llu) zero_replay=%llu tail_replays=%llu engram_hits=%llu/%llu npu_dense=%llu npu_moe=%llu npu_rows=%llu/%llu\n",
               (unsigned long long) gres.target_passes,
               (unsigned long long) gres.ngram_accepted,
               (unsigned long long) gres.ngram_offered,
               (unsigned long long) gres.ngram_drafts,
               (unsigned long long) gres.mtp_accepted,
               (unsigned long long) gres.mtp_offered,
               (unsigned long long) gres.mtp_drafts,
               (unsigned long long) gres.zero_replay_rejects,
               (unsigned long long) gres.tail_replays,
               (unsigned long long) gres.engram_hits_delta,
               (unsigned long long) (gres.engram_hits_delta + gres.engram_misses_delta),
               (unsigned long long) gres.npu_dense_jobs_delta,
               (unsigned long long) gres.npu_moe_jobs_delta,
               (unsigned long long) gres.npu_routed_rows_delta,
               (unsigned long long) (gres.npu_routed_rows_delta + gres.cpu_routed_rows_delta));
    }

    free(vis_embd);
    free(prompt_ids);
    free(generated);
    ctx.npu_prefill = NULL; ctx.npu_dev = NULL;
    mtp.qsa.npu = NULL; mtp.hc_attn.npu = NULL;
    qwen4_session_cleanup(&sess);
    if (npu_ready) prefill_cleanup(&npu_prefill);
    if (npu_opened && zhouyi_close(&npu_dev) != 0) rc = 1;
    qwen4_mtp_cleanup(&mtp);
    forward_pass_cleanup(&ctx);
    tokenizer_cleanup(&tokenizer);
    gguf_set_close(&set);
    return rc;
}

static char *read_prompt_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || sz > 8 * 1024 * 1024L || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = malloc((size_t) sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1, (size_t) sz, fp);
    fclose(fp);
    if (got != (size_t) sz) { free(buf); return NULL; }
    buf[sz] = '\0';
    return buf;
}

static int generate(const char *prompt, int max_tokens,
                    const char *const *paths, int npaths, int use_npu) {
    if (!prompt || max_tokens == 0) {
        fprintf(stderr, "engine_main: invalid prompt or --max-tokens\n");
        return 2;
    }
    gguf_model_set set;
    if (gguf_set_open(&set, paths, npaths) != 0) {
        fprintf(stderr, "engine_main: failed to open GGUF shards\n");
        return 1;
    }

    qwen_tokenizer tokenizer;
    forward_pass_ctx ctx;
    zhouyi_dev npu_dev;
    prefill_ctx npu_prefill;
    int npu_opened = 0, npu_ready = 0;
    memset(&npu_dev, 0, sizeof(npu_dev));
    memset(&npu_prefill, 0, sizeof(npu_prefill));
    int tokenizer_ok = tokenizer_init(&tokenizer, &set);
    if (tokenizer_ok != 0) {
        fprintf(stderr, "engine_main: tokenizer_init failed\n");
        gguf_set_close(&set);
        return 1;
    }
    if (forward_pass_init(&ctx, &set, 0, 0) != 0) {
        fprintf(stderr, "engine_main: forward_pass_init failed\n");
        tokenizer_cleanup(&tokenizer);
        gguf_set_close(&set);
        return 1;
    }
    if (use_npu) {
        if (zhouyi_open(&npu_dev, "/dev/aipu") == 0) {
            npu_opened = 1;
            if (prefill_init(&npu_prefill, &npu_dev, 0, "assets/q4m_24x512x2048") == 0) {
                npu_ready = 1;
                ctx.npu_dev = &npu_dev;
                ctx.npu_prefill = &npu_prefill;
                fprintf(stderr, "engine_main: Zhouyi NPU active (resident dense Q8_0 + 2-bit Q2_K gate/up + 4-bit Q4_K down + async CPU overlap)\n");
            } else {
                fprintf(stderr, "engine_main: Zhouyi init failed (%s); using CPU fallback\n", strerror(errno));
            }
        } else {
            fprintf(stderr, "engine_main: /dev/aipu unavailable (%s); using CPU fallback\n", strerror(errno));
        }
    }

    size_t prompt_cap = strlen(prompt) * 4 + 64;
    int *prompt_ids = malloc(prompt_cap * sizeof(int));
    float *logits = malloc((size_t) ctx.vocab_size * sizeof(float));
    if (!prompt_ids || !logits) {
        fprintf(stderr, "engine_main: allocation failed\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }

    size_t prompt_n = 0;
    if (tokenizer_encode(&tokenizer, prompt, prompt_ids, prompt_cap, &prompt_n) != 0 ||
        prompt_n == 0 || prompt_n >= ctx.context_len) {
        fprintf(stderr, "engine_main: tokenization failed or prompt exceeds context\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }
    if (max_tokens < 0 || prompt_n + (size_t) max_tokens > ctx.context_len) {
        max_tokens = (int)(ctx.context_len - prompt_n);
    }

    printf("timing: begins after GGUF/tokenizer/model/state initialization\n"
           "prompt: %s\nprompt tokens: %zu; generating up to %d token(s) with CPU fallback\n",
           prompt, prompt_n, max_tokens);
    fflush(stdout);
    double t_prefill = now_ms();
    double c_prefill = cpu_ms();
    if (forward_pass_run(&ctx, prompt_ids, (int) prompt_n, logits) != 0) {
        fprintf(stderr, "engine_main: prompt forward pass failed\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }
    double prefill_ms = now_ms() - t_prefill;
    double prefill_cpu = cpu_ms() - c_prefill;

    int rc = 0;
    int *generated = malloc((size_t) max_tokens * sizeof(int));
    if (!generated) {
        fprintf(stderr, "engine_main: allocation failed\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }
    int ngenerated = 0;
    double decode_sum_ms = 0.0;
    double decode_cpu_sum = 0.0;
    for (int i = 0; i < max_tokens; i++) {
        int token = greedy_argmax(logits, ctx.vocab_size);
        generated[ngenerated++] = token;
        if (token == tokenizer.eos_id) break;

        double t0 = now_ms();
        double c0 = cpu_ms();
        if (forward_pass_run(&ctx, &token, 1, logits) != 0) {
            fprintf(stderr, "\nengine_main: decode forward pass failed\n");
            rc = 1; break;
        }
        decode_sum_ms += now_ms() - t0;
        decode_cpu_sum += cpu_ms() - c0;
    }
    int output_tokens = ngenerated;
    if (output_tokens > 0 && generated[output_tokens - 1] == tokenizer.eos_id) output_tokens--;
    size_t output_cap = 1;
    for (int i = 0; i < output_tokens; i++) {
        size_t token_len = tokenizer.lengths[generated[i]];
        if (output_cap > SIZE_MAX - token_len) {
            fprintf(stderr, "engine_main: decoded output is too large\n");
            rc = 1; break;
        }
        output_cap += token_len;
    }
    char *output_text = rc == 0 ? malloc(output_cap) : NULL;
    size_t output_n = 0;
    if (rc == 0 && (!output_text ||
        tokenizer_decode(&tokenizer, generated, (size_t) output_tokens,
                         output_text, output_cap, &output_n) != 0)) {
        fprintf(stderr, "engine_main: output decode failed\n");
        rc = 1;
    }
    if (rc == 0) {
        printf("output: ");
        if (output_n > 0) fwrite(output_text, 1, output_n, stdout);
        printf("\n");
    }
    free(output_text);
    printf("token_ids:");
    for (int i = 0; i < ngenerated; i++) printf(" %d", generated[i]);
    double prefill_tps = prefill_ms > 0.0 ? (double) prompt_n * 1000.0 / prefill_ms : 0.0;
    double decode_tps = decode_sum_ms > 0.0 ? (double) ngenerated * 1000.0 / decode_sum_ms : 0.0;
    printf("\nmetrics: prompt=%zu tokens prefill=%.3f ms [cpu=%.3f ms] (%.3f tok/s), decoded=%d tokens, decode_mean=%.3f ms/token [cpu=%.3f ms] (%.3f tok/s), npu_jobs=%llu (dense=%llu, moe=%llu), eos=%d\n",
           prompt_n, prefill_ms, prefill_cpu, prefill_tps, ngenerated,
           ngenerated > 0 ? decode_sum_ms / (double) ngenerated : 0.0,
           decode_cpu_sum, decode_tps,
           (unsigned long long) (npu_ready ? npu_prefill.completed_jobs : 0),
           (unsigned long long) (npu_ready ? npu_prefill.completed_dense_jobs : 0),
           (unsigned long long) (npu_ready ? (npu_prefill.completed_gate_jobs + npu_prefill.completed_up_jobs + npu_prefill.completed_down_jobs) : 0),
           tokenizer.eos_id);

    free(generated); free(prompt_ids); free(logits);
    ctx.npu_prefill = NULL; ctx.npu_dev = NULL;
    if (npu_ready) prefill_cleanup(&npu_prefill);
    if (npu_opened && zhouyi_close(&npu_dev) != 0) rc = 1;
    forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
    return rc;
}

int main(int argc, char **argv) {
    qwen4_setup_omp_topology(argv, "300000");

    int use_npu = 0, use_xe = 0, cpu_only = 0;
    if (pin_perf_cores() != 0) {
        fprintf(stderr, "warning: could not pin performance CPUs: %s\n", strerror(errno));
    }
    if (argc >= 4 && strcmp(argv[1], "--check-model") == 0) {
        if (argc - 2 > GGUF_MAX_SHARDS) {
            fprintf(stderr, "engine_main: too many --check-model shards (max %d)\n", GGUF_MAX_SHARDS);
            return 2;
        }
        return check_model((const char *const *) &argv[2], argc - 2);
    }

    const char *prompt = NULL;
    const char *prompt_file = NULL;
    char *owned_prompt = NULL;
    int max_tokens = 16;
    int use_spec_cli = 0;
    cli_spec_opts sopts = {
        .mtp_model         = NULL,
        .spec_type         = NULL,
        .ngram_n           = 6,
        .ngram_m           = 127,
        .ngram_adaptive    = 1,
        .ngram_rank        = 1,
        .mtp_draft_max     = 2,
        .repeat_warm       = 0,
        .temperature       = 0.0f,
        .top_k             = 20,
        .top_p             = 0.95f,
        .min_p             = 0.0f,
        .repeat_penalty    = 1.0f,
        .frequency_penalty = 0.0f,
        .presence_penalty  = 0.0f,
        .dry_multiplier    = 0.0f,
        .think_loop_break  = 0,
        .seed              = 0,
    };
    const char *paths[GGUF_MAX_SHARDS] = {0};
    int npaths = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            prompt_file = argv[++i];
        } else if ((strcmp(argv[i], "--mtp-model") == 0 ||
                    strcmp(argv[i], "--spec-draft-model") == 0 ||
                    strcmp(argv[i], "-md") == 0) && i + 1 < argc) {
            sopts.mtp_model = argv[++i];
            use_spec_cli = 1;
        } else if ((strcmp(argv[i], "--mmproj") == 0 || strcmp(argv[i], "-mm") == 0) && i + 1 < argc) {
            sopts.mmproj_model = argv[++i];
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            setenv("QWEN4_PLE_PATH", argv[++i], 1);
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            sopts.image_path = argv[++i];
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--compact-mmproj") == 0) {
            sopts.compact_mmproj = 1;
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--compact-mmproj-q2k") == 0) {
            sopts.compact_mmproj = 2;
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--spec-type") == 0 && i + 1 < argc) {
            sopts.spec_type = argv[++i];
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--ngram-n") == 0 && i + 1 < argc) {
            sopts.ngram_n = atoi(argv[++i]);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--ngram-m") == 0 && i + 1 < argc) {
            sopts.ngram_m = atoi(argv[++i]);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--no-ngram-adaptive") == 0) {
            sopts.ngram_adaptive = 0;
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--no-ngram-rank") == 0) {
            sopts.ngram_rank = 0;
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--mtp-draft-max") == 0 && i + 1 < argc) {
            sopts.mtp_draft_max = atoi(argv[++i]);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--repeat-warm") == 0 && i + 1 < argc) {
            sopts.repeat_warm = atoi(argv[++i]);
            use_spec_cli = 1;
        } else if ((strcmp(argv[i], "--temp") == 0 || strcmp(argv[i], "--temperature") == 0) && i + 1 < argc) {
            sopts.temperature = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            sopts.top_k = atoi(argv[++i]);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            sopts.top_p = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            sopts.min_p = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            sopts.repeat_penalty = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) {
            sopts.frequency_penalty = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            sopts.presence_penalty = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--dry-multiplier") == 0 && i + 1 < argc) {
            sopts.dry_multiplier = strtof(argv[++i], NULL);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--think-loop-break") == 0) {
            sopts.think_loop_break = 1;
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            sopts.seed = (uint64_t) strtoull(argv[++i], NULL, 10);
            use_spec_cli = 1;
        } else if (strcmp(argv[i], "--npu") == 0) {
            use_npu = 1;
        } else if (strcmp(argv[i], "--xe") == 0) {
            use_xe = 1;
        } else if (strcmp(argv[i], "--no-npu") == 0) {
            use_npu = 0;
        } else if (strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = 1;
        } else if (strcmp(argv[i], "--compact-hc") == 0) {
            setenv("QWEN4_COMPACT_HC", "1", 1);
            (void) qwen4_refresh_compact_hc();
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            free(owned_prompt);
            printf("usage:\n"
                   "  %s --check-model <shard1.gguf> <shard2.gguf> <shard3.gguf>\n"
                   "  %s --prompt \"text\" [--prompt-file <path>] [--max-tokens N] [--repeat-warm K]\n"
                   "     [--npu | --xe | --cpu-only] [--compact-hc]\n"
                   "     [--mmproj <mmproj.gguf>] [--image <img.jpg>] [--compact-mmproj] [--ple <engram.gguf>]\n"
                   "     [--temp F] [--top-k N] [--top-p F] [--presence-penalty F] [--dry-multiplier F]\n"
                   "     [--mtp-model <mtp.gguf>] [--mtp-draft-max N] [--spec-type ngram-simple,draft-mtp]\n"
                   "     [--ngram-n N] [--ngram-m M] [--no-ngram-adaptive] [--no-ngram-rank]\n"
                   "     <shard1.gguf> <shard2.gguf> <shard3.gguf>\n",
                   argv[0], argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            char *end = NULL;
            errno = 0;
            long v = strtol(argv[++i], &end, 10);
            if (errno || !end || *end || v < 1 || v > 4096) {
                fprintf(stderr, "invalid --max-tokens: %s\n", argv[i]);
                return 2;
            }
            max_tokens = (int) v;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 2;
        } else if (npaths < GGUF_MAX_SHARDS) {
            paths[npaths++] = argv[i];
        } else {
            fprintf(stderr, "too many shard paths (max %d)\n", GGUF_MAX_SHARDS);
            return 2;
        }
    }
    if (prompt_file) {
        owned_prompt = read_prompt_file(prompt_file);
        if (!owned_prompt) {
            fprintf(stderr, "failed to read --prompt-file '%s'\n", prompt_file);
            return 2;
        }
        prompt = owned_prompt;
    }
    if (prompt && npaths >= 1) {
        if (cpu_only) use_npu = use_xe = 0;
        if (getenv("QWEN4_NO_NPU")) use_npu = 0;
        if (use_xe && qwen4_xe_enable() != 0)
            fprintf(stderr, "Xe backend unavailable in this build; using CPU for Xe operations\n");
        int rc = use_spec_cli
               ? generate_speculative(prompt, max_tokens, paths, npaths, use_npu, &sopts)
               : generate(prompt, max_tokens, paths, npaths, use_npu);
        free(owned_prompt);
        return rc;
    }
    free(owned_prompt);

    fprintf(stderr,
            "usage:\n"
            "  %s --check-model <shard1.gguf> <shard2.gguf> <shard3.gguf>\n"
            "  %s --prompt \"text\" [--prompt-file <path>] [--max-tokens N] [--repeat-warm K]\n"
            "     [--npu | --xe | --cpu-only] [--compact-hc]\n"
            "     [--mtp-model <mtp.gguf>] [--mtp-draft-max N] [--spec-type ngram-simple,draft-mtp]\n"
            "     [--ngram-n N] [--ngram-m M] [--no-ngram-adaptive] [--no-ngram-rank]\n"
            "     <shard1.gguf> <shard2.gguf> <shard3.gguf>\n",
            argv[0], argv[0]);
    return 2;
}
