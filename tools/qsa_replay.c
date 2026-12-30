/* Explicit, CPU-only 63/64-key observer. No CLI, server or kernel hooks in
 * normal binaries. Use the same layers translation unit, including its private
 * mixer. Link wrappers run AFTER the real greedy target passes, before the
 * verifier can pick a sibling, roll back KV or reuse any block's scratch. */
#ifndef QWEN4_CPU_QSA_ALIGN_64
#error "QSA diagnostic requires the CPU alignment candidate"
#endif
#include "layers.c"
#include "engine.h"
#include "speculative.h"
#include "tokenizer.h"
#include <fenv.h>
#include <sys/prctl.h>
#include <sys/resource.h>

enum { PREFIX = 62, BLOCK = 3, ROWS = 3, SLOTS = PREFIX+ROWS, LIMIT = 64,
       Q = 8192, IQ = QWEN4_INDEXER_Q_WIDTH, KV = QWEN4_ATTN_KV_WIDTH, OUT = 4096 };
typedef struct {
    float q[ROWS*Q], iq[ROWS*IQ], mix[ROWS*OUT];
    uint16_t k[SLOTS*KV], v[SLOTS*KV];
} window;
typedef struct {
    int pos, rows, heads, tree, prefill, snaps;
} geometry;
typedef struct {
    geometry pass[LIMIT];
    int ids[LIMIT], count, failed, complete, captured;
    window *capture;
} run;
typedef struct {
    int id_diff, pass_diff, batch_diff, serial_diff[ROWS], tree_passes, advanced;
} result;
static _Thread_local run *active;

/* Fixed successful greedy path: one prefill plus at most 63 decode passes.
 * Do not compute floats, allocate, write logs, or save borrowed pointers here. */
static void record_pass(const forward_pass_ctx *ctx, geometry g, int rc) {
    run *r = active;
    if (!r || r->failed) return;
    if (rc || r->count >= LIMIT || g.rows < 1 || g.rows > LIMIT ||
        g.pos < 0 || g.pos >= PREFIX+LIMIT || ctx->pos != g.pos+(g.tree ? 2 : g.rows) ||
        g.prefill != (r->count == 0) || g.heads != (g.prefill ? 1 : g.rows) ||
        (g.prefill && (g.pos != 0 || g.rows != PREFIX)) ||
        (g.tree && g.rows != ROWS) || (!g.prefill && g.snaps != (g.rows > 1)) ||
        (r->count == 1 && (g.pos != PREFIX || g.rows != ROWS))) {
        r->failed = 1;
        return;
    }
    r->pass[r->count++] = g;
    if (!r->capture || r->count != 2) return;
    const attention_ctx *a = &ctx->blocks[BLOCK].qsa;
    const qwen4_attention_state *s = ctx->kv_cache[BLOCK];
    if (r->captured || !ctx->blocks[BLOCK].is_qsa || a->block_idx != BLOCK ||
        a->npu || a->indexer_kpool != 4 || a->indexer_top_k != 2048 ||
        a->indexer_heads != 4 || a->indexer_dim != 128 || a->scratch_seq_cap < ROWS ||
        !a->scratch_qfull || !a->scratch_iq || !a->scratch_attnflat || !s ||
        !s->k || !s->v || s->capacity < SLOTS || s->max_touched < SLOTS ||
        s->n_tokens != (size_t)ctx->pos) {
        r->failed = 1;
        return;
    }
    window *w = r->capture;
    memcpy(w->q, a->scratch_qfull, sizeof(w->q));
    memcpy(w->iq, a->scratch_iq, sizeof(w->iq));
    memcpy(w->mix, a->scratch_attnflat, sizeof(w->mix));
    memcpy(w->k, s->k, sizeof(w->k));
    memcpy(w->v, s->v, sizeof(w->v));
    r->captured = 1;
}

/* GNU ld --wrap: the caller in speculative.o and callee in engine.o remain
 * production objects. No replay branch in any observed arithmetic loop. */
extern __typeof__(forward_pass_run_prefill_greedy_multi_ex) __real_forward_pass_run_prefill_greedy_multi_ex;
extern __typeof__(forward_pass_run_greedy_ex) __real_forward_pass_run_greedy_ex;
extern __typeof__(forward_pass_run_tree2_greedy) __real_forward_pass_run_tree2_greedy;
int __wrap_forward_pass_run_prefill_greedy_multi_ex(forward_pass_ctx *ctx, const int *in,
        int n, int all, int *out, float *h, int snaps, const int *indices, qwen4_state_checkpoint *const *ck) {
    geometry g = {ctx->pos, n, all ? n : 1, 0, 1, snaps};
    int rc = __real_forward_pass_run_prefill_greedy_multi_ex(ctx, in, n, all, out, h, snaps, indices, ck);
    record_pass(ctx, g, rc);
    return rc;
}
int __wrap_forward_pass_run_greedy_ex(forward_pass_ctx *ctx, const int *in,
        int n, int all, int *out, float *h, int snap, qwen4_state_checkpoint *ck) {
    geometry g = {ctx->pos, n, all ? n : 1, 0, 0, ck && snap == 0};
    int rc = __real_forward_pass_run_greedy_ex(ctx, in, n, all, out, h, snap, ck);
    record_pass(ctx, g, rc);
    return rc;
}
int __wrap_forward_pass_run_tree2_greedy(forward_pass_ctx *ctx, const int in[3], int out[3],
        float *h, qwen4_state_checkpoint *ck) {
    geometry g = {ctx->pos, 3, 3, 1, 0, 1};
    int rc = __real_forward_pass_run_tree2_greedy(ctx, in, out, h, ck);
    record_pass(ctx, g, rc);
    return rc;
}

static int finish(run *r, const qwen4_generate_result *g) {
    if (r->failed || r->count < 3 || g->target_passes != (uint64_t)(r->count-1) ||
        g->prompt_tokens != PREFIX || g->cached_tokens || g->evaluated_prompt_tokens != PREFIX ||
        g->generated_tokens != LIMIT || g->decode_tokens != LIMIT-1 || g->stopped_eos ||
        g->stopped_loop || g->stopped_callback || !g->mtp_offered ||
        r->captured != !!r->capture) return -1;
    /* Each verify advances by its anchor and any accepted prefix. The
     * final prediction is not part of KV. Tree siblings share a position. */
    if (g->mtp_accepted > LIMIT || g->ngram_accepted > LIMIT ||
        g->target_passes+g->mtp_accepted+g->ngram_accepted != LIMIT-1) return -1;
    for (int i = 1; i < r->count; i++) {
        const geometry *p = &r->pass[i];
        int next = i+1 == r->count ? PREFIX+LIMIT-1 : r->pass[i+1].pos;
        if (next <= p->pos || next-p->pos > (p->tree ? 2 : p->rows) ||
            p->pos+(p->tree ? 2 : p->rows) > PREFIX+LIMIT-1) return -1;
    }
    for (int i = 0; i < LIMIT; i++) if ((unsigned)r->ids[i] >= QWEN4_VOCAB_SIZE) return -1;
    r->complete = 1;
    return 0;
}

static int finite_array(const float *p, int n) {
    for (int i = 0; i < n; i++) if (!isfinite(p[i])) return 0;
    return 1;
}
static int first_diff(const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) if (memcmp(a+i, b+i, sizeof(float))) return i;
    return -1;
}

/* Only dense selection: attention_indexer_select reads no pool or index
 * state. Replace slot 63 by slot 64 for the second tree sibling, never
 * exposing the first sibling or a future key to a serial query. */
static int private_mix(const window *src, window *dst, int tree, int row) {
    if (!src || !dst || src == dst || row < -1 || row >= ROWS) return -1;
    const int batch = row < 0, t = batch ? 0 : row;
    const int pos = PREFIX + (tree && t == 2 ? 1 : t), n = batch ? ROWS : 1;
    explicit_bzero(dst, sizeof(*dst));
    memcpy(dst->q, src->q+t*Q, n*Q*sizeof(float));
    memcpy(dst->iq, src->iq+t*IQ, n*IQ*sizeof(float));
    memcpy(dst->k, src->k, pos*KV*sizeof(uint16_t));
    memcpy(dst->v, src->v, pos*KV*sizeof(uint16_t));
    memcpy(dst->k+pos*KV, src->k+(PREFIX+t)*KV, n*KV*sizeof(uint16_t));
    memcpy(dst->v+pos*KV, src->v+(PREFIX+t)*KV, n*KV*sizeof(uint16_t));
    /* A missing write cannot masquerade as an equal zero. */
    for (int i = 0; i < n*OUT; i++) dst->mix[i] = NAN;
    attention_ctx a = {.block_idx=BLOCK, .indexer_kpool=4, .indexer_top_k=2048,
        .indexer_heads=4, .indexer_dim=128, .scratch_seq_cap=n, .scratch_qfull=dst->q,
        .scratch_iq=dst->iq, .scratch_attnflat=dst->mix};
    qwen4_attention_state s = {.k=dst->k, .v=dst->v, .capacity=SLOTS,
                               .n_tokens=pos, .max_touched=pos+n};
    return attention_mix(&a, &s, pos, n, batch && tree, 0) || !finite_array(dst->mix, n*OUT);
}

enum { OK, INVALID, DRIFT, CONTROL_FAILED, ANCHOR_FAILED };
static int compare(const run *off, const run *on, window *scratch, result *out) {
    *out = (result){.id_diff=-1, .pass_diff=-1, .batch_diff=-1, .serial_diff={-1,-1,-1}};
    if (!off->complete || !on->complete || off->failed || on->failed ||
        off->capture || off->captured || !on->captured || !on->capture ||
        !scratch || scratch == on->capture) return INVALID;
    for (int i = 0; i < LIMIT; i++) {
        if (off->ids[i] != on->ids[i]) { out->id_diff = i; break; }
    }
    for (int i = 0; i < off->count || i < on->count; i++) {
        const geometry *a = &off->pass[i], *b = &on->pass[i];
        if (i == off->count || i == on->count || a->pos != b->pos || a->rows != b->rows ||
            a->heads != b->heads || a->tree != b->tree || a->prefill != b->prefill || a->snaps != b->snaps) {
            out->pass_diff = i;
            break;
        }
    }
    if (out->id_diff >= 0 || out->pass_diff >= 0) return DRIFT;
    const window *w = on->capture;
    if (!finite_array(w->q, ROWS*Q) || !finite_array(w->iq, ROWS*IQ) ||
        !finite_array(w->mix, ROWS*OUT)) return INVALID;
    for (int j = 0; j < SLOTS*KV; j++) {
        if ((w->k[j]&0x7c00) == 0x7c00 || (w->v[j]&0x7c00) == 0x7c00) return INVALID;
    }
    int tree = on->pass[1].tree;
    out->tree_passes = tree;
    out->advanced = on->pass[2].pos-PREFIX;
    if (private_mix(w, scratch, tree, -1)) return INVALID;
    out->batch_diff = first_diff(w->mix, scratch->mix, ROWS*OUT);
    if (out->batch_diff >= 0) return CONTROL_FAILED;
    for (int t = 0; t < ROWS; t++) {
        if (private_mix(w, scratch, tree, t)) return INVALID;
        out->serial_diff[t] = first_diff(w->mix+t*OUT, scratch->mix, OUT);
        if (!t && out->serial_diff[t] >= 0) return ANCHOR_FAILED;
    }
    return OK;
}

static void report(FILE *f, int status, const result *d, int align) {
    if (status == INVALID) { fputs("qsa valid=0\n", f); return; }
    fprintf(f, "observer ids_equal=%d first_id_index=%d geometry_equal=%d first_pass_index=%d%s\n",
            d->id_diff < 0, d->id_diff, d->pass_diff < 0, d->pass_diff, align ? " align=on" : "");
    if (status == DRIFT) return;
    fprintf(f, "window tree_passes=%d advanced_positions=%d\n", d->tree_passes, d->advanced);
    fprintf(f, "batch block=3 pass=1 equal=%d first_index=%d\n", d->batch_diff < 0, d->batch_diff);
    if (status == CONTROL_FAILED) return;
    for (int t = 0; t < (status == ANCHOR_FAILED ? 1 : ROWS); t++)
        fprintf(f, "serial block=3 pass=1 row=%d equal=%d first_index=%d\n",
                t, d->serial_diff[t] < 0, d->serial_diff[t]);
}

/* Allocate both private buffers before the off/on pair. No observed-pass
 * allocation, no fallback on failure, no retained model/session pointers. */
typedef int (*pair_fn)(run pair[2], char **args);
static int diagnose(pair_fn generate, char **args, void *(*alloc)(size_t), FILE *output, int align) {
    run pair[2] = {0};
    window *capture = alloc(sizeof(window)), *scratch = alloc(sizeof(window));
    result d = {0};
    int status = INVALID;
    if (capture && scratch) {
        explicit_bzero(capture, sizeof(window));
        explicit_bzero(scratch, sizeof(window));
        pair[1].capture = capture;
        if (!generate(pair, args)) status = compare(&pair[0], &pair[1], scratch, &d);
    }
    explicit_bzero(pair, sizeof(pair));
    if (capture) { explicit_bzero(capture, sizeof(window)); free(capture); }
    if (scratch) { explicit_bzero(scratch, sizeof(window)); free(scratch); }
    report(output, status, &d, align);
    /* The baseline measures divergence. Alignment must eliminate it. */
    int mismatch = align && (d.serial_diff[1] >= 0 || d.serial_diff[2] >= 0);
    return fflush(output) || ferror(output) || status != OK || mismatch ? 2 : 0;
}

/* Only this diagnostic can request alignment via its fixed argv. Never
 * accept an inherited flag, even an empty value or one matching the request. */
static int alignment_option(int argc, char **argv) {
    if (getenv("QWEN4_QSA_ALIGN_64")) return -1;
    if (argc == 9) return 0;
    return argc == 11 && !strcmp(argv[4], "--align") && !strcmp(argv[5], "on") ? 1 : -1;
}
static int configure_alignment(int align) {
    if (getenv("QWEN4_QSA_ALIGN_64")) return -1;
    return align ? setenv("QWEN4_QSA_ALIGN_64", "1", 0) : 0;
}

#ifndef QSA_REPLAY_TEST
/* A single loaded engine and sidecar, two sequential cold sessions. Never
 * decode text. All ordinary engine/loader output goes to the null sink. */
static int generate_pair(run pair[2], char **args) {
    char text[4096];
    int prompt[4096];
    FILE *f = fopen(args[0], "rb");
    if (!f) return -1;
    size_t n = fread(text, 1, sizeof(text), f);
    int invalid = !n || n == sizeof(text) || ferror(f) || memchr(text, 0, n);
    fclose(f);
    if (invalid) { explicit_bzero(text, sizeof(text)); return -1; }
    text[n] = 0;
    int rc = -1;
    gguf_model_set set;
    qwen_tokenizer tok;
    forward_pass_ctx ctx;
    qwen4_mtp_ctx mtp = {0};
    size_t encoded = 0;
    const char *shards[3] = {args[2], args[3], args[4]};
    if (gguf_set_open(&set, shards, 3)) goto done;
    if (tokenizer_init(&tok, &set)) goto close_set;
    if (tokenizer_encode(&tok, text, prompt, 4096, &encoded) || encoded != PREFIX ||
        forward_pass_init(&ctx, &set, 0, 0)) goto close_tok;
    if (qwen4_mtp_init(&mtp, &ctx, &set, args[1])) goto close_ctx;
    qwen4_generate_params p;
    qwen4_generate_params_default(&p, tok.eos_id);
    p.seed = 817;
    p.max_tokens = LIMIT;
    p.think_start_id = tokenizer_lookup(&tok, (const uint8_t *)"<think>", 7);
    p.think_end_id = tokenizer_lookup(&tok, (const uint8_t *)"</think>", 8);
    for (int i = 0; i < 2; i++) {
        qwen4_session session;
        if (qwen4_session_init(&session, &ctx, &mtp)) goto close_mtp;
        qwen4_generate_result g = {0};
        for (int j = 0; j < LIMIT; j++) pair[i].ids[j] = -1;
        active = &pair[i];
        int err = qwen4_session_generate(&session, prompt, encoded, &p, pair[i].ids, LIMIT, NULL, NULL, &g);
        active = NULL;
        qwen4_session_cleanup(&session);
        if (err || finish(&pair[i], &g)) goto close_mtp;
    }
    rc = 0;
close_mtp:
    qwen4_mtp_cleanup(&mtp);
close_ctx:
    forward_pass_cleanup(&ctx);
close_tok:
    tokenizer_cleanup(&tok);
close_set:
    gguf_set_close(&set);
done:
    explicit_bzero(text, sizeof(text));
    explicit_bzero(prompt, sizeof(prompt));
    return rc;
}

static int matches(const char *key, const char *want) {
    const char *v = getenv(key);
    return v && !strcmp(v, want);
}
int main(int argc, char **argv) {
    const struct rlimit zero = {0, 0};
    int align = alignment_option(argc, argv);
    if (align < 0 || strcmp(argv[1], "--cpu-only") || strcmp(argv[2], "--qsa-replay") ||
        strcmp(argv[3], "--confirm-isolated") || !matches("QWEN4_NO_NPU", "1") ||
        !matches("QWEN4_CPUSET", "0,2") || !matches("OMP_NUM_THREADS", "2") ||
        !matches("QWEN4_X86_SIMD", "avx-vnni") ||
        setrlimit(RLIMIT_CORE, &zero) || prctl(PR_SET_DUMPABLE, 0)) return 2;
    for (char **v = environ; *v; v++) {
        if (!strncmp(*v, "QWEN4_", 6) && strcmp(*v, "QWEN4_NO_NPU=1") &&
            strcmp(*v, "QWEN4_CPUSET=0,2") && strcmp(*v, "QWEN4_X86_SIMD=avx-vnni")) return 2;
    }
    qwen4_setup_omp_topology(argv, "300000");
    /* Topology setup can re-exec. Set the private flag only after that. */
    if (configure_alignment(align)) return 2;
    if (qwen4_pin_perf_cpus() || fegetround() != FE_TONEAREST ||
        strcmp(qwen4_x86_get_kernels()->name, "avx-vnni")) return 2;
    int outfd = dup(STDOUT_FILENO);
    if (outfd < 3 || !freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) return 2;
    FILE *output = fdopen(outfd, "w");
    if (!output) return 2;
    int rc = diagnose(generate_pair, argv+(align ? 6 : 4), malloc, output, align);
    return fclose(output) ? 2 : rc;
}
#endif
