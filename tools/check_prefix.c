/* Exercise the production checkpoint allocator without loading weights or a device. */
#define forward_pass_run_multi_ex cancelled_trunk
#define forward_pass_run_prefill_multi_ex cancelled_trunk
#define forward_pass_run_greedy_multi_ex fixture_prompt
#define forward_pass_run_prefill_greedy_multi_ex fixture_prompt
#define forward_pass_run_greedy_ex fixture_decode
#define forward_pass_run_ex fixture_sample
#define qwen4_checkpoint_restore fixture_restore
#define forward_pass_fast_forward_accepted fixture_fast_forward
/* Target logits are final before verification. Intercept any regression that
 * asks the approximate head to refine only the proposed token(s). */
#define matmul_q8_0_rescore_row_ids forbidden_proposal_rescore
#include "speculative.c"
#undef matmul_q8_0_rescore_row_ids
#undef qwen4_checkpoint_restore
#undef forward_pass_fast_forward_accepted
#undef forward_pass_run_ex
#undef forward_pass_run_greedy_multi_ex
#undef forward_pass_run_prefill_greedy_multi_ex
#undef forward_pass_run_greedy_ex
#undef forward_pass_run_multi_ex
#undef forward_pass_run_prefill_multi_ex

/* The macro-renamed declarations above are fixture prototypes; retain the
 * real engine entry points for the pre-existing cancellation fixture. */
int qwen4_checkpoint_restore(forward_pass_ctx *, float *, const qwen4_state_checkpoint *);
int forward_pass_fast_forward_accepted(forward_pass_ctx *, const qwen4_state_checkpoint *,
                                      const int *, int);

static int proposal_rescores;
int forbidden_proposal_rescore(const float *a, const uint8_t *b, size_t n, size_t k,
                               const int *ids, int count, float *logits) {
    (void)a; (void)b; (void)n; (void)k; (void)ids; (void)count; (void)logits;
    proposal_rescores++;
    return -1;
}

static int structured;
static int fixture_token(int i);
static int fixture_first_eos;
static int fixture_second_eos;
static int fixture_eos_id = 248046;
static int fixture_restores, fixture_fast_forwards;

/* Synthetic position-only checkpoint for structured=6; all other fixtures use
 * the real recurrent/KV checkpoint implementation. */
int fixture_restore(forward_pass_ctx *ctx, float *h, const qwen4_state_checkpoint *snap) {
    if (structured != 6) return qwen4_checkpoint_restore(ctx, h, snap);
    if (!snap || !snap->valid) return -1;
    ctx->pos = snap->pos;
    fixture_restores++;
    return 0;
}
int fixture_fast_forward(forward_pass_ctx *ctx, const qwen4_state_checkpoint *snap,
                         const int *tokens, int accepted) {
    if (structured != 6) return forward_pass_fast_forward_accepted(ctx, snap, tokens, accepted);
    if (!snap || !snap->valid || accepted <= 0) return -1;
    ctx->pos = snap->pos + accepted;
    fixture_fast_forwards++;
    return 0;
}

/* Simulate a disconnect after some layers have mutated, before MTP catch-up.
 * Leave checkpoint save/restore, cursor management and CoW to the real code. */
int cancelled_trunk(forward_pass_ctx *ctx, const int *ids, int n, int all, float *logits,
                    float *hidden, int count, const int *indices, qwen4_state_checkpoint *const *out) {
    (void)ids; (void)all; (void)hidden; (void)indices;
    if (logits) {
        memset(logits, 0, QWEN4_VOCAB_SIZE * sizeof(float));
        logits[structured == 6 ? fixture_token(0) : 300] = 20;
        ctx->pos += n;
        return 0;
    }
    qwen4_recurrent_state *st = ctx->ssm_state[1];
    qwen4_recurrent_state_reset(st);
    for (int i = 0; i < count; i++) {
        qwen4_checkpoint_release(out[i]);
        ssm_cow_snap_retain(st, &out[i]->ssm[1]);
    }
    ((qwen4_attention_state *)ctx->kv_cache[3])->n_tokens += n;
    prefill_block_step_ctx *pb = ctx->block_step_user;
    pb->sess->cancel_requested = 1;
    return ctx->on_block_step(4, QWEN4_N_BLOCKS, pb) ? -1 : 0;
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "prefix: line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int init_target(forward_pass_ctx *f) {
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (b % 4 == 3) {
            f->blocks[b].is_qsa = 1;
            f->kv_cache[b] = qwen4_attention_state_create(f->context_len);
            CHECK(f->kv_cache[b]);
        } else {
            f->ssm_state[b] = qwen4_recurrent_state_create();
            CHECK(f->ssm_state[b]);
        }
    }
    f->blocks[1].ple.enabled = 1;
    return 0;
}

static void free_target(forward_pass_ctx *f) {
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (f->blocks[b].is_qsa) qwen4_attention_state_free(f->kv_cache[b]);
        else qwen4_recurrent_state_free(f->ssm_state[b]);
    }
    free(f);
}

static int check_cancel(void) {
    forward_pass_ctx *f = calloc(1, sizeof(*f));
    qwen4_mtp_ctx *m = calloc(1, sizeof(*m));
    qwen4_session s;
    CHECK(f && m);
    f->context_len = 512;
    m->ready = 1;
    CHECK(qwen4_session_init(&s, f, m) == 0);
    m->kv_cache = qwen4_attention_state_create(512);
    CHECK(m->kv_cache);
    ((qwen4_attention_state *)m->kv_cache)->n_tokens = 20;
    CHECK(init_target(f) == 0);
    for (int b = 0; b < QWEN4_N_BLOCKS; b++)
        if (f->blocks[b].is_qsa) ((qwen4_attention_state *)f->kv_cache[b])->n_tokens = 20;
    qwen4_recurrent_state *st = f->ssm_state[1];
    st->conv_history[0] = 23;
    st->ple_prev_count = 1;
    st->slabs[0][0] = 41;
    m->pending_h[0] = 17;
    int ids[256] = {7};
    s.last_use_mtp = 1;
    s.n_cached = f->pos = m->pos = 20;
    memcpy(s.tokens, ids, 20 * sizeof(int));
    qwen4_generate_params gp;
    qwen4_generate_params_default(&gp, 248046);
    gp.max_tokens = 0;
    gp.enable_mtp = 1;
    qwen4_generate_result r;
    CHECK(qwen4_session_generate(&s, ids, 256, &gp, NULL, 0, NULL, NULL, &r) == 0);
    CHECK(r.stopped_callback && r.cached_tokens == 20 && s.n_cached == 20);
    CHECK(f->pos == 20 && m->pos == 20 && m->pending_h[0] == 17);
    CHECK(((qwen4_attention_state *)f->kv_cache[3])->n_tokens == 20);
    CHECK(st->active_slab == 0 && st->slabs[0][0] == 41 && st->conv_history[0] == 23);
    CHECK(st->ple_prev_count == 1 && st->refcnt[0] == 1 && st->refcnt[1] == 0);
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, 256) == 20);
    s.cancel_requested = 0;
    gp.enable_mtp = 0;
    gp.max_tokens = 1;
    CHECK(qwen4_session_generate(&s, ids, 1, &gp, NULL, 0, NULL, NULL, &r) == 0);
    CHECK(!r.cached_tokens && !s.last_use_mtp && f->pos == 1 && m->pos == 0);
    int slot = session_find_exact_ckpt(&s, ids, 1);
    CHECK(slot >= 0 && !s.ckpts[slot]->kv_has_mtp);
    gp.enable_mtp = 1;
    gp.max_tokens = 0;
    CHECK(qwen4_session_generate(&s, ids, 256, &gp, NULL, 0, NULL, NULL, &r) == 0);
    CHECK(!r.cached_tokens && r.stopped_callback && !s.n_cached && s.last_use_mtp);
    qwen4_session_cleanup(&s);
    free_target(f);
    qwen4_attention_state_free(m->kv_cache);
    free(m);
    puts("PASS: cancelled append restored KV, recurrent, PLE and MTP state");
    return 0;
}

/* Deterministic target: repeat a 541-token paragraph with a changed counter.
 * No repeated 8-gram in any 512-token window and no short exact period. */
static int fixture_token(int i) {
    if (structured == 6) {
        if (i == fixture_first_eos || i == fixture_second_eos) return fixture_eos_id;
        return 300 + i % 10;
    }
    if (structured == 2 || structured == 4 || structured == 5) return 300 + i % 10;
    if (structured == 3) return 248068 + i % 2;
    if (structured) return i % 48 < 44 ? 100 + i % 48 : 1000 + i;
    return i % 541 ? i % 541 : 1000 + i / 541;
}

/* One history token stands in for a neural proposal. The session still runs
 * the shared greedy verifier, commit and real CoW/KV rollback. Only the trunk
 * and weights are synthetic. Record every state lane the fixture writes;
 * truncated KV beyond the live cursor is intentionally not observable. */
enum { PARITY_PROMPT = 5, PARITY_CAP = 8, PARITY_K = 256, PARITY_N = 32 };
typedef struct {
    float delta, conv, ple;
    int pos, count, prev, k[PARITY_CAP], v[PARITY_CAP];
} parity_state;

typedef struct {
    parity_state start, committed, next;
    int rows[2], output[3], following, proposal;
    enum { UNCHANGED, BAD_ARGMAX, STALE_KV } mutation;
} parity_run;

static parity_run *parity;
static uint8_t parity_head[PARITY_N][PARITY_K / 32 * 34];

static int parity_read(forward_pass_ctx *f, parity_state *s) {
    qwen4_recurrent_state *st = f->ssm_state[1];
    qwen4_attention_state *kv = f->kv_cache[3];
    CHECK(f->pos >= 0 && f->pos <= PARITY_CAP);
    for (int b = 0; b < QWEN4_N_BLOCKS; b++)
        if (f->blocks[b].is_qsa)
            CHECK(((qwen4_attention_state *)f->kv_cache[b])->n_tokens == (size_t)f->pos);
    s->pos = f->pos;
    s->delta = st->slabs[st->active_slab][0];
    s->conv = st->conv_history[0];
    s->ple = st->ple_conv_history[0];
    s->count = st->ple_prev_count;
    s->prev = st->ple_prev_tokens[0];
    for (int i = 0; i < f->pos; i++) {
        s->k[i] = kv->k[i * QWEN4_ATTN_KV_WIDTH];
        s->v[i] = kv->v[i * QWEN4_ATTN_KV_WIDTH];
    }
    return 0;
}

static int parity_step(forward_pass_ctx *f, int token, float *row) {
    parity_state old = {0};
    CHECK(parity_read(f, &old) == 0 && old.pos < PARITY_CAP);
    CHECK(token >= 0 && token < PARITY_N && (!row || old.pos > 0));
    qwen4_recurrent_state *st = f->ssm_state[1];
    /* Reset claims a private slab when the anchor snapshot pins the old one.
     * Rebuild the sparse synthetic state from the previous live lanes. */
    if (st->refcnt[st->active_slab] > 1) qwen4_recurrent_state_reset(st);
    CHECK(st->refcnt[st->active_slab] == 1);
    const int delta = old.delta + token, conv = old.conv + old.pos + 1;
    const int ple = old.ple + (old.count ? old.prev : 0);
    st->slabs[st->active_slab][0] = delta;
    st->conv_history[0] = conv;
    st->ple_conv_history[0] = ple;
    st->ple_prev_count = 1;
    st->ple_prev_tokens[0] = token;
    qwen4_attention_state *kv = f->kv_cache[3];
    kv->k[old.pos * QWEN4_ATTN_KV_WIDTH] = token;
    kv->v[old.pos * QWEN4_ATTN_KV_WIDTH] = delta;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++)
        if (f->blocks[b].is_qsa) ((qwen4_attention_state *)f->kv_cache[b])->n_tokens++;
    f->pos++;
    if (row) {
        int lane = (delta + conv + ple + token + old.k[old.pos - 1] + 24) % PARITY_N;
        row[lane] = 1;
    }
    return 0;
}

int fixture_prompt(forward_pass_ctx *ctx, const int *ids, int n, int all, int *out,
                   float *h, int count, const int *indices, qwen4_state_checkpoint *const *snaps) {
    (void)all; (void)h; (void)indices; (void)snaps;
    if (parity) {
        CHECK(!ctx->pos && n == PARITY_PROMPT && !count);
        for (int i = 0; i < n; i++) CHECK(parity_step(ctx, ids[i], NULL) == 0);
        *out = 7;
        return parity_read(ctx, &parity->start);
    }
    ctx->pos += n;
    *out = fixture_token(0);
    return 0;
}

int fixture_decode(forward_pass_ctx *ctx, const int *ids, int n, int all, int *out,
                   float *h, int idx, qwen4_state_checkpoint *snap) {
    (void)h;
    if (parity) {
        float x[2][PARITY_K] = {{0}};
        CHECK(all && ((n == 1 && !snap && idx == -1) || (n == 2 && snap && idx == 0)));
        CHECK(ctx->pos >= PARITY_PROMPT && ctx->pos + n <= PARITY_CAP);
        for (int i = 0; i < n; i++) {
            CHECK(parity_step(ctx, ids[i], x[i]) == 0);
            if (i == idx) CHECK(qwen4_checkpoint_save(ctx, NULL, snap) == 0);
        }
        CHECK(matmul_q8_0_argmax_rows(x[0], parity_head[0], n, PARITY_N, PARITY_K, out) == 0);
        if (n == 2) {
            CHECK(ctx->pos == PARITY_PROMPT + 2 && ids[0] == 7);
            CHECK(ids[1] == parity->proposal);
            if (parity->mutation == BAD_ARGMAX) out[1] ^= 1;
            memcpy(parity->rows, out, sizeof(parity->rows));
        }
        return 0;
    }
    for (int i = 0; i < n; i++) {
        out[i] = fixture_token(ctx->pos++);
        if (structured == 6 && i == 0 && snap) { snap->pos = ctx->pos; snap->valid = 1; }
    }
    return 0;
}

/* Stop at the first verification boundary, before a rejected proposal can
 * be overwritten by the replacement. Then consume the pending token once. */
static int parity_stop(int token, int index, void *user) {
    (void)token;
    return index == *(const int *)user;
}

static int parity_generate(qwen4_session *s, const int *prompt, int accept, int batch,
                           parity_run *run) {
    qwen4_generate_params gp;
    qwen4_generate_params_default(&gp, 248046);
    gp.max_tokens = 3;
    gp.temperature = 0;
    gp.use_prefix_cache = gp.enable_mtp = 0;
    gp.enable_ngram = batch;
    gp.ngram = (qwen4_ngram_config){ .size_ngram = 1, .size_mgram = 1 };
    run->proposal = prompt[2];
    parity = run;
    int boundary = 1 + accept;
    qwen4_generate_result r;
    CHECK(qwen4_session_generate(s, prompt, PARITY_PROMPT, &gp, run->output, 3,
                                 parity_stop, &boundary, &r) == 0);
    CHECK(r.stopped_callback && r.generated_tokens == boundary + 1);
    CHECK(r.target_passes == (uint64_t)(batch ? 1 : boundary));
    CHECK(r.ngram_offered == (uint64_t)batch && r.ngram_accepted == (uint64_t)(batch && accept));
    CHECK(r.zero_replay_rejects == (uint64_t)(batch && !accept));
    CHECK(s->n_cached == (size_t)(PARITY_PROMPT + boundary) && s->engine->pos == (int)s->n_cached);
    CHECK(!memcmp(s->tokens, prompt, PARITY_PROMPT * sizeof(int)));
    CHECK(!memcmp(s->tokens + PARITY_PROMPT, run->output, boundary * sizeof(int)));
    if (run->mutation == STALE_KV) {
        /* Simulate a rejected token leaking into the live anchor, with the
         * cursor and all emitted tokens still correct. */
        CHECK(batch && !accept);
        qwen4_attention_state *kv = s->engine->kv_cache[3];
        kv->k[(kv->n_tokens - 1) * QWEN4_ATTN_KV_WIDTH] = run->proposal;
    }
    CHECK(parity_read(s->engine, &run->committed) == 0);
    CHECK(fixture_decode(s->engine, run->output + boundary, 1, 1, &run->following, NULL, -1, NULL) == 0);
    CHECK(parity_read(s->engine, &run->next) == 0);
    parity = NULL;
    return 0;
}

enum { ROW_DIFF = 1, OUTPUT_DIFF = 2, COMMIT_DIFF = 4, NEXT_DIFF = 8 };
static int parity_diff(const parity_run *a, const parity_run *b) {
    int diff = 0;
    if (memcmp(a->rows, b->rows, sizeof(a->rows))) diff |= ROW_DIFF;
    if (memcmp(a->output, b->output, sizeof(a->output))) diff |= OUTPUT_DIFF;
    if (memcmp(&a->committed, &b->committed, sizeof(a->committed))) diff |= COMMIT_DIFF;
    if (a->following != b->following || memcmp(&a->next, &b->next, sizeof(a->next))) diff |= NEXT_DIFF;
    return diff;
}

static int check_verify_parity(void) {
    forward_pass_ctx *f = calloc(1, sizeof(*f));
    CHECK(f);
    f->context_len = PARITY_CAP;
    CHECK(init_target(f) == 0);
    qwen4_session s;
    CHECK(qwen4_session_init(&s, f, NULL) == 0);
    unsetenv("QWEN4_SPEC_ECON");
    for (int i = 0; i < PARITY_N; i++) {
        float w[PARITY_K] = {0};
        w[i] = 1;
        q8_0_quant_row(w, parity_head[i], PARITY_K);
    }
    for (int accept = 0; accept <= 1; accept++) {
        /* Same anchor prediction (9), one controlled history proposal (9 or 10). */
        int prompt[] = {1, 7, 10 - accept, 2 + accept, 2};
        parity_run serial = {0};
        CHECK(parity_generate(&s, prompt, accept, 0, &serial) == 0);
        CHECK(serial.output[0] == 7 && serial.output[1] == 9);
        /* Force the exact pair through two independent one-row calls even on
         * rejection. Never use rollback to construct the plain oracle. */
        qwen4_session_reset(&s);
        parity_run forced = {0};
        parity = &forced;
        int pair[2] = {0, prompt[2]};
        CHECK(fixture_prompt(f, prompt, PARITY_PROMPT, 0, pair, NULL, 0, NULL, NULL) == 0);
        CHECK(!memcmp(&serial.start, &forced.start, sizeof(serial.start)));
        for (int i = 0; i < 2; i++)
            CHECK(fixture_decode(f, pair + i, 1, 1, serial.rows + i, NULL, -1, NULL) == 0);
        CHECK(serial.rows[0] == serial.output[1] && (serial.rows[0] == pair[1]) == accept);
        CHECK(!accept || serial.rows[1] == serial.output[2]);
        parity = NULL;
        for (int mutation = UNCHANGED; mutation <= (accept ? BAD_ARGMAX : STALE_KV); mutation++) {
            parity_run batch = { .mutation = mutation };
            CHECK(parity_generate(&s, prompt, accept, 1, &batch) == 0);
            CHECK(!memcmp(&serial.start, &batch.start, sizeof(serial.start)));
            /* Changing the discarded row must still trip the row comparator.
             * On acceptance it also changes output and the next-step state. */
            int expected = 0;
            if (mutation == BAD_ARGMAX) expected = accept ? ROW_DIFF | OUTPUT_DIFF | NEXT_DIFF : ROW_DIFF;
            if (mutation == STALE_KV) {
                CHECK(batch.following != serial.following);
                expected = COMMIT_DIFF | NEXT_DIFF;
            }
            CHECK(parity_diff(&serial, &batch) == expected);
        }
    }
    qwen4_session_cleanup(&s);
    free_target(f);
    puts("PASS: synthetic two-row Q8 verify vs serial, accept/reject, committed state, next step, mutated argmax and stale KV");
    return 0;
}

/* Row-wise synthetic target, including sampled multi-row verification. The
 * structured=5 case makes the alternative negligible, so every proposed token
 * is accepted; rejection/restore and an MTP draft are not modelled here. */
static int sampled_batch_calls;
int fixture_sample(forward_pass_ctx *ctx, const int *ids, int n, int all, float *logits,
                   float *h, int idx, qwen4_state_checkpoint *snap) {
    (void)all; (void)h; (void)idx;
    if (n < 1) return -1;
    if (n > 1) sampled_batch_calls++;
    for (int r = 0; r < n; r++) {
        float *row = logits + (size_t)r * QWEN4_VOCAB_SIZE;
        memset(row, 0, QWEN4_VOCAB_SIZE * sizeof(float));
        row[ids[r] == 777 && structured == 2 ? 248046 : fixture_token(ctx->pos)] = 20;
        row[777] = structured == 5 ? -20 : 10;
        ctx->pos++;
        if (structured == 6 && r == 0 && snap) { snap->pos = ctx->pos; snap->valid = 1; }
    }
    return 0;
}

static int stop_immediately(int tok, int index, void *user) {
    (void)tok; (void)index;
    qwen4_session *s = user;
    __atomic_store_n(&s->cancel_requested, 1, __ATOMIC_SEQ_CST);
    return 1;
}

static int check_eos_thinking(void) {
    forward_pass_ctx *f = calloc(1, sizeof(*f));
    qwen4_session s;
    CHECK(f);
    f->context_len = 512;
    CHECK(qwen4_session_init(&s, f, NULL) == 0);
    qwen4_generate_params gp;
    qwen4_generate_params_default(&gp, 248046);
    CHECK(!gp.end_think_on_eos);
    gp.use_prefix_cache = gp.enable_mtp = gp.enable_ngram = 0;
    gp.starts_in_think = 1;
    gp.think_start_id = 248068;
    gp.think_end_id = 248069;
    gp.max_tokens = 8;
    int prompt = 7, out[128];
    qwen4_generate_result r;
    structured = 6;
    fixture_first_eos = 0;
    fixture_second_eos = 1;
    fixture_eos_id = 248046;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.stopped_eos && r.generated_tokens == 1 && out[0] == fixture_eos_id);
    gp.end_think_on_eos = 1;
    for (int alt = 0; alt <= 1; alt++) {
        fixture_eos_id = alt ? 248044 : 248046;
        CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
        CHECK(r.reasoning_eos_redirected && r.stopped_eos && r.generated_tokens == 2 && out[0] == gp.think_end_id && out[1] == fixture_eos_id);
    }
    /* No spare output token, disabled stops, tools or an invalid end marker:
     * no substitution. The caller must additionally gate tools and stop strings. */
    gp.max_tokens = 1;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.stopped_eos && out[0] == fixture_eos_id);
    gp.max_tokens = 8;
    gp.n_tool_call_end_ids = 1;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.stopped_eos && out[0] == fixture_eos_id);
    gp.n_tool_call_end_ids = 0;
    gp.think_end_id = fixture_eos_id;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.stopped_eos && out[0] == fixture_eos_id);
    gp.think_end_id = 248069;
    gp.starts_in_think = 0;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.stopped_eos && out[0] == fixture_eos_id);
    gp.starts_in_think = 1;
    gp.stop_on_eos = 0;
    gp.max_tokens = 2;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(!r.stopped_eos && out[0] == fixture_eos_id);
    gp.stop_on_eos = 1;
    gp.max_tokens = 8;
    fixture_first_eos = 1;
    fixture_second_eos = -1;
    gp.thinking_budget = 0;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(out[0] == gp.think_end_id && out[1] == fixture_eos_id && r.stopped_eos);
    fixture_first_eos = 2;
    gp.thinking_budget = 1;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(out[0] == 300 && out[1] == gp.think_end_id && out[2] == fixture_eos_id && r.stopped_eos);
    gp.thinking_budget = -1;
    fixture_first_eos = 1;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, stop_immediately, &s, &r) == 0);
    CHECK(r.stopped_callback && r.generated_tokens == 1 && out[0] == 300);
    CHECK(eos_think_transition(&gp, &s, 1, 1, gp.think_end_id, 8, fixture_eos_id) == fixture_eos_id);
    __atomic_store_n(&s.cancel_requested, 0, __ATOMIC_SEQ_CST);

    /* Real verifier wiring, synthetic target + position-only rollback. Exercise
     * greedy and sampled n-gram drafts with an EOS inside a speculative batch. */
    gp.max_tokens = 64;
    gp.enable_ngram = 1;
    fixture_first_eos = 27;
    fixture_second_eos = 29;
    for (int sampled = 0; sampled <= 1; sampled++) {
        gp.temperature = sampled ? 0.7f : 0.0f;
        gp.top_k = 1;
        fixture_restores = fixture_fast_forwards = 0;
        CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
        CHECK(r.stopped_eos && r.generated_tokens == 30 && r.ngram_offered && r.ngram_accepted);
        CHECK(r.reasoning_eos_redirected && out[27] == gp.think_end_id && out[29] == fixture_eos_id);
        CHECK(r.zero_replay_rejects && fixture_restores + fixture_fast_forwards > 0);
        CHECK((size_t)f->pos == s.n_cached);
    }
    structured = 0;
    qwen4_session_cleanup(&s);
    free(f);
    puts("PASS: bounded thinking EOS transition, limits, callback and speculative rollback");
    return 0;
}

static int check_loop(void) {
    forward_pass_ctx *f = calloc(1, sizeof(*f));
    qwen4_session s;
    CHECK(f);
    f->context_len = 16384;
    CHECK(qwen4_session_init(&s, f, NULL) == 0);
    qwen4_generate_params gp;
    qwen4_generate_params_default(&gp, 248046);
    gp.max_tokens = 3000;
    gp.enable_ngram = gp.use_prefix_cache = 0;
    gp.output_loop_break = 1;
    int prompt = 7, out[3000];
    qwen4_generate_result r;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 3000, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens > 1082 && r.generated_tokens < 1500 && r.stopped_loop && !r.stopped_eos);
    printf("PASS: changing paragraph stopped at %d tokens\n", r.generated_tokens);
    gp.output_loop_break = 0;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 3000, NULL, NULL, &r) == 0);
    CHECK(!r.stopped_loop && r.generated_tokens == 3000);
    gp.output_loop_break = gp.think_loop_break = gp.starts_in_think = 1;
    gp.think_end_id = 248069;
    gp.max_tokens = 1400;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 3000, NULL, NULL, &r) == 0);
    CHECK(r.think_loop_breaks == 1 && !r.stopped_loop && r.generated_tokens == 1400);
    gp.enable_ngram = 1;
    gp.think_loop_break = 0;
    const int budgets[] = {0, 1, 7, 623};
    for (size_t i = 0; i < sizeof(budgets)/sizeof(*budgets); i++) {
        int budget = budgets[i];
        gp.thinking_budget = budget;
        gp.max_tokens = budget + 4;
        CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 3000, NULL, NULL, &r) == 0);
        CHECK(r.generated_tokens == gp.max_tokens && out[budget] == gp.think_end_id);
        for (int j = 0; j < budget; j++) CHECK(out[j] == fixture_token(j));
        CHECK(out[budget+1] == fixture_token(budget+1));
        if (budget == 623) CHECK(r.ngram_accepted > 0);
    }
    /* Long records share a schema but each has four new data tokens. */
    structured = 1;
    gp.enable_ngram = 0; /* The fixture does not implement recurrent fast-forward on rejection. */
    gp.max_tokens = 12000;
    gp.thinking_budget = -1;
    gp.think_loop_break = 1;
    for (int reasoning = 0; reasoning <= 1; reasoning++) {
        gp.starts_in_think = reasoning;
        CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, NULL, 0, NULL, NULL, &r) == 0);
        printf("structured reasoning=%d generated=%d loop=%d forced=%d\n", reasoning,
               r.generated_tokens, r.stopped_loop, (int)r.think_loop_breaks);
        CHECK(!r.stopped_loop && !r.think_loop_breaks && r.generated_tokens == 12000);
    }
    structured = 3;
    gp.think_start_id = 248068;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, NULL, 0, NULL, NULL, &r) == 0);
    CHECK(r.stopped_loop && r.generated_tokens == 24);
    structured = 2;
    gp.starts_in_think = 0;
    gp.allow_loop_recovery = 1;
    gp.max_tokens = 128;
    gp.temperature = 0.7f;
    gp.top_k = 1;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.loop_redirects == 1 && !r.stopped_loop && r.stopped_eos && out[30] == 777);
    structured = 4;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(r.loop_redirects == 1 && r.stopped_loop && !r.stopped_eos && r.generated_tokens == 61);
    gp.allow_loop_recovery = 0;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, out, 128, NULL, NULL, &r) == 0);
    CHECK(!r.loop_redirects && r.stopped_loop && r.generated_tokens == 30);
    /* The opt-in controller may change draft widths/park steps, but must not
     * change accepted tokens on this deterministic batched target fixture. */
    int econ_off[128], econ_on[128];
    structured = 2;
    gp.temperature = 0.0f;
    gp.top_k = 1;
    gp.output_loop_break = gp.think_loop_break = gp.starts_in_think = 0;
    gp.thinking_budget = -1;
    gp.enable_ngram = 1;
    gp.max_tokens = 128;
    unsetenv("QWEN4_SPEC_ECON");
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_off, 128, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens == 128 && r.ngram_accepted > 0);
    CHECK(setenv("QWEN4_SPEC_ECON", "1", 1) == 0);
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_on, 128, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens == 128 && !memcmp(econ_off, econ_on, sizeof(econ_off)));
    /* Sampled target-only control exercises the same seeded RNG with policy on
     * and off. It does not replace sampled speculative/MTP replay. */
    gp.enable_ngram = 0;
    gp.temperature = 2.0f;
    gp.top_k = 2;
    gp.seed = 12345;
    unsetenv("QWEN4_SPEC_ECON");
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_off, 128, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens == 128);
    CHECK(setenv("QWEN4_SPEC_ECON", "1", 1) == 0);
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_on, 128, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens == 128 && !memcmp(econ_off, econ_on, sizeof(econ_off)));
    /* Exercise the actual sampled verify wiring with accepted n-gram drafts,
     * comparing against MTP-disabled target-only and policy-off controls. */
    structured = 5;
    const uint8_t mock_head = 0;
    float mock_norm = 0;
    f->output_q2h = &mock_head;
    f->output_type = GGML_T_Q8_0;
    f->ws_last_norm = &mock_norm;
    gp.temperature = 0.7f;
    gp.top_k = 2;
    gp.enable_ngram = 0;
    unsetenv("QWEN4_SPEC_ECON");
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_off, 128, NULL, NULL, &r) == 0);
    CHECK(r.generated_tokens == 128 && !r.ngram_offered && !r.mtp_offered);
    gp.enable_ngram = 1;
    sampled_batch_calls = 0;
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_on, 128, NULL, NULL, &r) == 0);
    CHECK(r.ngram_offered && r.ngram_accepted && sampled_batch_calls &&
          !memcmp(econ_off, econ_on, sizeof(econ_off)));
    sampled_batch_calls = 0;
    CHECK(setenv("QWEN4_SPEC_ECON", "1", 1) == 0);
    CHECK(qwen4_session_generate(&s, &prompt, 1, &gp, econ_on, 128, NULL, NULL, &r) == 0);
    CHECK(r.ngram_offered && r.ngram_accepted && sampled_batch_calls &&
          !memcmp(econ_off, econ_on, sizeof(econ_off)));
    unsetenv("QWEN4_SPEC_ECON");
    structured = 0;
    CHECK(!proposal_rescores);
    f->output_q2h = NULL;
    f->ws_last_norm = NULL;
    puts("PASS: sampled accepted n-gram verify and MTP-disabled target-only fixture parity");
    puts("PASS: opt-in economics preserves batched n-gram and seeded target-only fixture outputs");
    puts("PASS: control-marker cycle, sampled redirection to natural EOS, no forced tool alternatives");
    /* Repeated headings followed by distinct text must not stop a reply. */
    for (int i = 0; i < 3000; i++) out[i] = i % 32 < 12 ? i % 32 : 1000 + i;
    for (int n = 96; n <= 3000; n += 16) {
        CHECK(!qwen4_detect_token_loop(out, n));
        CHECK(!repeated_passage(out, n));
        CHECK(!detect_exact_periodic_tail(out, n));
    }
    for (int i = 0; i < 3000; i++) out[i] = i % 1000;
    CHECK(detect_exact_periodic_tail(out, 3000));
    CHECK(!repeated_passage(out, 2000));
    qwen4_session_cleanup(&s);
    free(f);
    puts("PASS: reasoning exit, speculative budgets, exact loops and non-looping controls");
    return 0;
}

/* Pure sampler fixtures: no checkpoint, service, tokenizer or model needed. */
static int check_dry_boundaries(void) {
    enum { vocab = 20000 };
    float *logits = calloc(vocab, sizeof(*logits));
    uint8_t *breakers = calloc(vocab, 1);
    CHECK(logits && breakers);
    qwen4_generate_params gp;
    qwen4_generate_params_default(&gp, -1);
    gp.dry_multiplier = 0.85f;
    gp.dry_breakers = breakers;
    gp.dry_breaker_count = vocab;
    gp.think_start_id = 19000;
    gp.think_end_id = 19001;
    breakers[198] = 1;  /* newline */
    breakers[1590] = 1; /* punctuation containing colon */
    breakers[19002] = 1; /* other structural boundary */

    /* Actual tokenizer IDs from the audit: repeated valid Python guard and
     * raise statement. The selected 'raise' must remain the best candidate. */
    const int code[] = {257,331,524,11074,3553,11,592,1590,198,260,18141,
                        14953,437,7095,264,886,871,198,
                        257,331,524,11074,3553,11,592,1590,198,260};
    logits[18141] = 10.0f;
    qwen4_apply_sampling_penalties(logits, vocab, code, sizeof(code)/sizeof(code[0]), &gp);
    CHECK(logits[18141] == 10.0f && logits[18141] > logits[1]);

    /* Still penalize a real repeated non-breaker phrase. */
    const int loop[] = {10,11,12,13,10,11,12};
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, loop, sizeof(loop)/sizeof(loop[0]), &gp);
    CHECK(logits[13] < 0.0f);
    /* Do not penalize a breaker as predicted token or match across a newline. */
    const int next_breaker[] = {10,11,198,10,11};
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, next_breaker, 5, &gp);
    CHECK(logits[198] == 0.0f);
    const int line[] = {10,11,198,12,13,14,10,11,198,12,13};
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, line, 11, &gp);
    CHECK(logits[14] < 0.0f && logits[14] > -1.0f); /* only the two tokens after newline */

    /* Same-turn prefix: never manufacture a match across -1, or across the
     * boundary between the supplied prefix and current generated history. */
    const int same[] = {20,21,-1,22,23,24};
    const int current[] = {20,21,22,23};
    gp.same_turn_tokens = same;
    gp.n_same_turn_tokens = sizeof(same)/sizeof(same[0]);
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, current, 4, &gp);
    CHECK(logits[24] == 0.0f);
    const int boundary_prefix[] = {31,32};
    const int boundary_current[] = {33,34,35,31,32,33,34};
    gp.same_turn_tokens = boundary_prefix;
    gp.n_same_turn_tokens = 2;
    gp.dry_allowed_length = 4;
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, boundary_current, 7, &gp);
    CHECK(logits[35] == 0.0f);
    gp.same_turn_tokens = NULL;
    gp.n_same_turn_tokens = 0;
    gp.dry_allowed_length = 2;

    /* Long cross-turn match remains guarded but not when either side crosses
     * a prior span separator, a reasoning marker, or another structural ID. */
    int prior[41], tail[40];
    for (int i = 0; i < 40; i++) prior[i] = tail[i] = 1000 + i;
    prior[40] = 700;
    gp.prior_assistant_tokens = prior;
    gp.n_prior_assistant_tokens = 41;
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, tail, 40, &gp);
    CHECK(logits[700] < 0.0f);
    const int boundaries[] = {-1, 19000, 19001, 19002, 198, 1590};
    for (size_t i = 0; i < sizeof(boundaries)/sizeof(boundaries[0]); i++) {
        prior[20] = tail[20] = boundaries[i];
        memset(logits, 0, vocab * sizeof(*logits));
        qwen4_apply_sampling_penalties(logits, vocab, tail, 40, &gp);
        CHECK(logits[700] == 0.0f);
    }
    /* A breaker on only one side is also sufficient. */
    prior[20] = 1020;
    memset(logits, 0, vocab * sizeof(*logits));
    qwen4_apply_sampling_penalties(logits, vocab, tail, 40, &gp);
    CHECK(logits[700] == 0.0f);
    free(breakers);
    free(logits);
    puts("PASS: DRY code boundaries, separated spans and real repetition");
    return 0;
}

int main(void) {
    qwen4_generate_result counts = {0};
    record_mtp_matches(&counts, 3, 2, 0, 0); /* miss */
    record_mtp_matches(&counts, 3, 2, 0, 1); /* native EOS */
    record_mtp_matches(&counts, 3, 2, 1, 1); /* suffix EOS */
    record_mtp_matches(&counts, 3, 2, 3, 0); /* all accepted */
    record_mtp_matches(&counts, 2, 0, 2, 0); /* depth 2, no suffix */
    record_mtp_matches(&counts, 4, 3, 4, 0); /* long history match */
    CHECK(counts.mtp_accepted == 12 && counts.mtp_ext_offered == 11 && counts.mtp_ext_accepted == 6);
    CHECK(check_dry_boundaries() == 0);
    CHECK(check_cancel() == 0);
    CHECK(check_verify_parity() == 0);
    CHECK(check_eos_thinking() == 0);
    CHECK(check_loop() == 0);
    enum { length = 27288 };
    int *ids = calloc(length, sizeof(int));
    qwen4_session s = { .lineage_base_slot = -1, .lineage_prev_out_slot = -1 };
    CHECK(ids);
    /* Fill the pool, then reserve all offsets BEFORE the pass publishes any.
     * A 1024-row Xe chunk needs four independent recurrent states. */
    for (int base = 0; base < 26624; base += 1024) {
        int slots[4];
        for (int i = 0; i < 4; i++) {
            slots[i] = session_alloc_ckpt_idx(&s);
            CHECK(slots[i] >= 0);
            for (int j = 0; j < i; j++) CHECK(slots[i] != slots[j]);
        }
        for (int i = 0; i < 4; i++) {
            qwen4_state_checkpoint *c = s.ckpts[slots[i]];
            c->pos = base + (i + 1) * 256;
            CHECK(ckpt_record_tokens(c, ids, c->pos, CKPT_ROLE_BLOCK, 1, 1) == 0);
        }
    }
    /* Edits anywhere in older history must keep most of the prefix. Pure LRU
     * kept only the newest ~24 blocks, so an edit before ~20K reused nothing. */
    int worst = 0;
    for (int pos = 256; pos <= 26624; pos += 128) {
        ids[pos] = 123;
        size_t hit = qwen4_session_longest_prefix_hit(&s, ids, length);
        CHECK(hit <= (size_t)pos);
        if (pos - (int)hit > worst) worst = pos - (int)hit;
        ids[pos] = 0;
    }
    printf("checkpoint coverage: worst re-prefill %d tokens over 26624\n", worst);
    CHECK(worst <= 26624 / 8);
    ids[26624] = 123;
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, length) == 26624);
    ids[26624] = 0;
    int full = session_find_exact_ckpt(&s, ids, 26624);
    CHECK(full >= 0);
    setenv("QWEN4_COMPACT_HC", "1", 1);
    qwen4_refresh_compact_hc();
    unsetenv("QWEN4_NO_HEAD_REPLAY");
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, 26624) < 26624);
    s.ckpts[full]->has_head_streams = 1;
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, 26624) == 26624);
    ids[26623] = 1;
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, 26624) < 26624);
    ids[26623] = 0;
    setenv("QWEN4_NO_HEAD_REPLAY", "1", 1);
    CHECK(qwen4_session_longest_prefix_hit(&s, ids, 26624) < 26624);
    /* Deprioritised victims must not cause another reservation to be recycled. */
    s.ckpts[0]->priority = 0;
    int first = session_alloc_ckpt_idx(&s);
    CHECK(first == 0);
    CHECK(session_alloc_ckpt_idx(&s) != first);
    for (int i = 2; i < QWEN4_MAX_CHECKPOINTS; i++) CHECK(session_alloc_ckpt_idx(&s) >= 0);
    CHECK(session_alloc_ckpt_idx(&s) == -1);
    qwen4_session_cleanup(&s);
    free(ids);
    puts("PASS: saturated checkpoint pool, distinct snapshots and exact long prefixes");
    return 0;
}
