/* One isolated CPU parity leg. No general CLI, trace, text decoder, alternative
 * runner or serving hooks. Only the private mixer records the real dispatch. */
#ifndef QWEN4_CPU_QSA_ALIGN_64
#error "parity-align requires the no-provider alignment candidate"
#endif
static int mixed, applied;
#define QWEN4_PARITY_ALIGN_PROBE(enabled) do { mixed++; applied += (enabled); } while (0)
#include "layers.c"
#include "engine.h"
#include "speculative.h"
#include "tokenizer.h"
#include <fenv.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>

/* The controller owns anonymous memfds. Never emit IDs to a terminal,
 * pipe, or persistent file even if this private executable is misused. */
static int anonymous_output(int fd) {
    struct stat st;
    return !fstat(fd, &st) && S_ISREG(st.st_mode) && !st.st_nlink && fcntl(fd, F_GET_SEALS) >= 0;
}

enum { PREFIX = 62, LIMIT = 64 };
static int options(int argc, char **argv, int *align, int *spec) {
    if (getenv("QWEN4_QSA_ALIGN_64") || (argc != 12 && argc != 13) ||
        strcmp(argv[1], "--cpu-only") || strcmp(argv[2], "--parity-align") ||
        strcmp(argv[3], "--confirm-isolated") || strcmp(argv[4], "--align") ||
        strcmp(argv[6], "--mode")) return -1;
    *align = !strcmp(argv[5], "on");
    *spec = argc == 13;
    if ((!*align && strcmp(argv[5], "off")) || strcmp(argv[7], *spec ? "spec" : "plain")) return -1;
    for (int i = 8; i < argc; i++) if (argv[i][0] != '/') return -1;
    return 0;
}
static int configure(int align) {
    if (getenv("QWEN4_QSA_ALIGN_64")) return -1;
    return align ? setenv("QWEN4_QSA_ALIGN_64", "1", 0) : 0;
}

/* Reject missing/duplicate probes and stale flags in EACH round. Plain never
 * visits a multirow verification batch; speculative must visit block 3 at 62. */
static int emit_round(FILE *out, int round, int align, int spec, const int *ids,
                      const qwen4_generate_result *g) {
    const char *opt = getenv("QWEN4_QSA_ALIGN_64");
    int effective = opt && !strcmp(opt, "1");
    if ((opt && !effective) || effective != align || mixed != spec || applied != spec*effective ||
        g->prompt_tokens != PREFIX || g->cached_tokens != (size_t)round*(PREFIX-1) ||
        g->evaluated_prompt_tokens != PREFIX-g->cached_tokens ||
        g->generated_tokens != LIMIT || g->decode_tokens != LIMIT-1 || g->stopped_eos ||
        g->stopped_callback || g->stopped_loop || g->npu_dense_jobs_delta ||
        g->npu_moe_jobs_delta || g->npu_routed_rows_delta ||
        (spec ? g->mtp_offered <= g->mtp_ext_offered : (g->mtp_offered || g->ngram_offered)) ||
        !g->target_passes || g->target_passes >= LIMIT || g->mtp_accepted >= LIMIT ||
        g->ngram_accepted >= LIMIT || g->mtp_accepted > g->mtp_offered ||
        g->ngram_accepted > g->ngram_offered ||
        g->target_passes+g->mtp_accepted+g->ngram_accepted != LIMIT-1) return -1;
    for (int j = 0; j < LIMIT; j++) if ((unsigned)ids[j] >= QWEN4_VOCAB_SIZE) return -1;
    fprintf(out, "parity-align round=%d effective=%s mode=%s mixed=%d applied=%d\n",
            round, effective ? "on" : "off", spec ? "spec" : "plain", mixed, applied);
    fputs("token_ids:", out);
    for (int j = 0; j < LIMIT; j++) fprintf(out, " %d", ids[j]);
    fputc('\n', out);
    return fflush(out) || ferror(out) ? -1 : 0;
}

#ifndef PARITY_ALIGN_TEST
static int generate_pair(FILE *out, char **args, int align, int spec) {
    FILE *f = fopen(args[0], "rb");
    if (!f) return -1;
    char text[4096];
    int prompt[4096], ids[LIMIT];
    size_t n = fread(text, 1, sizeof(text), f), encoded = 0;
    int invalid = !n || n == sizeof(text) || ferror(f) || memchr(text, 0, n);
    fclose(f);
    int rc = -1;
    gguf_model_set set;
    qwen_tokenizer tok;
    forward_pass_ctx ctx;
    qwen4_mtp_ctx mtp = {0};
    qwen4_session sess;
    const char *shards[3] = {args[1+spec], args[2+spec], args[3+spec]};
    if (invalid) goto done;
    text[n] = 0;
    if (gguf_set_open(&set, shards, 3)) goto done;
    if (tokenizer_init(&tok, &set)) goto close_set;
    if (tok.eos_id != 248046 || tokenizer_encode(&tok, text, prompt, 4096, &encoded) ||
        encoded != PREFIX || forward_pass_init(&ctx, &set, 0, 0)) goto close_tok;
    if (spec && qwen4_mtp_init(&mtp, &ctx, &set, args[1])) goto close_ctx;
    if (qwen4_session_init(&sess, &ctx, spec ? &mtp : NULL)) goto close_mtp;
    qwen4_generate_params p;
    qwen4_generate_params_default(&p, tok.eos_id);
    p.seed = 817; p.temperature = 0; p.max_tokens = LIMIT;
    p.enable_ngram = p.enable_mtp = spec; p.mtp_draft_max = 2;
    p.think_start_id = tokenizer_lookup(&tok, (const uint8_t *)"<think>", 7);
    p.think_end_id = tokenizer_lookup(&tok, (const uint8_t *)"</think>", 8);
    for (int r = 0; r < 2; r++) {
        qwen4_generate_result g = {0};
        mixed = applied = 0;
        for (int j = 0; j < LIMIT; j++) ids[j] = -1;
        if (qwen4_session_generate(&sess, prompt, encoded, &p, ids, LIMIT, NULL, NULL, &g) ||
            emit_round(out, r, align, spec, ids, &g)) goto close_session;
    }
    rc = 0;
close_session:
    qwen4_session_cleanup(&sess);
close_mtp:
    if (spec) qwen4_mtp_cleanup(&mtp);
close_ctx:
    forward_pass_cleanup(&ctx);
close_tok:
    tokenizer_cleanup(&tok);
close_set:
    gguf_set_close(&set);
done:
    explicit_bzero(text, sizeof(text)); explicit_bzero(prompt, sizeof(prompt)); explicit_bzero(ids, sizeof(ids));
    return rc;
}
static int matches(const char *key, const char *want) {
    const char *v = getenv(key);
    return v && !strcmp(v, want);
}
int main(int argc, char **argv) {
    int align, spec;
    const struct rlimit zero = {0, 0};
    if (options(argc, argv, &align, &spec) || !matches("QWEN4_NO_NPU", "1") ||
        !matches("QWEN4_CPUSET", "0,2") || !matches("OMP_NUM_THREADS", "2") ||
        !matches("QWEN4_X86_SIMD", "avx-vnni") || !anonymous_output(STDOUT_FILENO) ||
        setrlimit(RLIMIT_CORE, &zero) || prctl(PR_SET_DUMPABLE, 0)) return 2;
    for (char **v = environ; *v; v++) {
        if (!strncmp(*v, "QWEN4_", 6) && strcmp(*v, "QWEN4_NO_NPU=1") &&
            strcmp(*v, "QWEN4_CPUSET=0,2") && strcmp(*v, "QWEN4_X86_SIMD=avx-vnni")) return 2;
    }
    qwen4_setup_omp_topology(argv, "300000"); /* May re-exec before configure. */
    if (configure(align) || qwen4_pin_perf_cpus() || fegetround() != FE_TONEAREST ||
        strcmp(qwen4_x86_get_kernels()->name, "avx-vnni")) return 2;
    int fd = dup(STDOUT_FILENO);
    if (fd < 3 || !freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) return 2;
    FILE *out = fdopen(fd, "w");
    if (!out) return 2;
    int rc = generate_pair(out, argv+8, align, spec);
    return fclose(out) || rc ? 2 : 0;
}
#endif
