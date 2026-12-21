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

#include "engine.h"
#include "gguf.h"
#include "tokenizer.h"

static int greedy_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) { best = i; best_v = logits[i]; }
    }
    return best;
}

static int pin_a720(void) {
    const char *custom = getenv("QWEN4_CPUSET");
    if (custom && custom[0]) {
        cpu_set_t custom_set;
        CPU_ZERO(&custom_set);
        const char *p = custom;
        while (*p) {
            char *end = NULL;
            long cpu = strtol(p, &end, 10);
            if (!end || end == p || cpu < 0 || cpu > CPU_SETSIZE || (*end && *end != ',')) return -1;
            CPU_SET(cpu, &custom_set);
            p = (*end == ',') ? end + 1 : end;
        }
        return sched_setaffinity(0, sizeof(custom_set), &custom_set);
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    const int cpus[] = {0, 1, 6, 7, 8, 9, 10, 11};
    for (size_t i = 0; i < sizeof(cpus) / sizeof(cpus[0]); i++) CPU_SET(cpus[i], &set);
    return sched_setaffinity(0, sizeof(set), &set);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static int check_model(const char *const paths[3]) {
    gguf_model_set set;
    if (gguf_set_open(&set, paths, 3) != 0) {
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

static int generate(const char *prompt, int max_tokens, const char *const paths[3], int use_npu) {
    if (!prompt || max_tokens < 1 || max_tokens > 4096) {
        fprintf(stderr, "engine_main: invalid prompt or --max-tokens (expected 1..4096)\n");
        return 2;
    }
    gguf_model_set set;
    if (gguf_set_open(&set, paths, 3) != 0) {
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
                fprintf(stderr, "engine_main: Zhouyi prefill enabled (full 24-row routes only); CPU fallback active\n");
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
        prompt_n == 0 || prompt_n > QWEN4_DEFAULT_CONTEXT) {
        fprintf(stderr, "engine_main: tokenization failed or prompt exceeds context\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }

    printf("timing: begins after GGUF/tokenizer/model/state initialization\n"
           "prompt: %s\nprompt tokens: %zu; generating up to %d token(s) with CPU fallback\n",
           prompt, prompt_n, max_tokens);
    fflush(stdout);
    double t_prefill = now_ms();
    if (forward_pass_run(&ctx, prompt_ids, (int) prompt_n, logits) != 0) {
        fprintf(stderr, "engine_main: prompt forward pass failed\n");
        free(prompt_ids); free(logits);
        forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
        return 1;
    }
    double prefill_ms = now_ms() - t_prefill;

    int rc = 0;
    int generated[4096];
    int ngenerated = 0;
    double decode_sum_ms = 0.0;
    for (int i = 0; i < max_tokens; i++) {
        int token = greedy_argmax(logits, ctx.vocab_size);
        generated[ngenerated++] = token;
        if (token == tokenizer.eos_id) break;

        double t0 = now_ms();
        if (forward_pass_run(&ctx, &token, 1, logits) != 0) {
            fprintf(stderr, "\nengine_main: decode forward pass failed\n");
            rc = 1; break;
        }
        decode_sum_ms += now_ms() - t0;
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
    printf("\nmetrics: prompt=%zu tokens prefill=%.3f ms (%.3f tok/s), decoded=%d tokens, decode_mean=%.3f ms/token (%.3f tok/s), eos=%d\n",
           prompt_n, prefill_ms, prefill_tps, ngenerated,
           ngenerated > 0 ? decode_sum_ms / (double) ngenerated : 0.0,
           decode_tps, tokenizer.eos_id);

    free(prompt_ids); free(logits);
    ctx.npu_prefill = NULL; ctx.npu_dev = NULL;
    if (npu_ready) prefill_cleanup(&npu_prefill);
    if (npu_opened && zhouyi_close(&npu_dev) != 0) rc = 1;
    forward_pass_cleanup(&ctx); tokenizer_cleanup(&tokenizer); gguf_set_close(&set);
    return rc;
}

int main(int argc, char **argv) {
    if (!getenv("OMP_NUM_THREADS")) setenv("OMP_NUM_THREADS", "8", 0);
    if (!getenv("OMP_DYNAMIC")) setenv("OMP_DYNAMIC", "false", 0);
    if (!getenv("OMP_WAIT_POLICY")) setenv("OMP_WAIT_POLICY", "active", 0);
    if (pin_a720() != 0) fprintf(stderr, "warning: could not pin to A720 CPUs: %s\n", strerror(errno));
    if (argc == 5 && strcmp(argv[1], "--check-model") == 0) {
        const char *paths[3] = {argv[2], argv[3], argv[4]};
        return check_model(paths);
    }

    const char *prompt = NULL;
    int max_tokens = 16;
    int use_npu = 0;
    const char *paths[3] = {NULL, NULL, NULL};
    int npaths = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "--npu") == 0) {
            use_npu = 1;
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
        } else if (npaths < 3) {
            paths[npaths++] = argv[i];
        } else {
            fprintf(stderr, "too many shard paths\n");
            return 2;
        }
    }
    if (prompt && npaths == 3) return generate(prompt, max_tokens, paths, use_npu);

    fprintf(stderr,
            "usage:\n"
            "  %s --check-model <shard1.gguf> <shard2.gguf> <shard3.gguf>\n"
            "  %s --prompt \"text\" [--max-tokens N] [--npu] <shard1.gguf> <shard2.gguf> <shard3.gguf>\n",
            argv[0], argv[0]);
    return 2;
}
