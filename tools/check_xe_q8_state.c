/* Hardware-only component of hw-xe-q8-state. One target model per process.
 * The runner also checks actual dispatch and tile ownership; a successful
 * process alone is not a parity verdict. No decode, MTP or logits here. */
#define _POSIX_C_SOURCE 200809L
#include "quant.h"
#include "speculative.h"
#include "tokenizer.h"
#include "trace.h"
#include "xe_backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "FAIL state %s:%d: %s\n", __FILE__, __LINE__, #expr); exit(1); \
} } while (0)

typedef struct {
    FILE *file;
    int record;
    qwen4_session *session;
    off_t a512;
    int saw_restore;
} audit;

/* Stream named fields, not C structures. The expected lengths come from the
 * live schema, never from the file. Report the first failing byte per field. */
static void transfer(FILE *f, int write_mode, const char *name, const void *data, size_t n) {
    REQUIRE(data && n);
    if (write_mode) {
        REQUIRE(fwrite(data, 1, n, f) == n);
        return;
    }
    unsigned char buf[65536];
    const unsigned char *p = data;
    for (size_t off = 0; off < n;) {
        size_t len = n - off < sizeof(buf) ? n - off : sizeof(buf);
        REQUIRE(fread(buf, 1, len, f) == len);
        if (memcmp(buf, p + off, len)) {
            size_t i = 0;
            while (buf[i] == p[off + i]) i++;
            fprintf(stderr, "FAIL %s byte %zu expected=%02x got=%02x\n", name, off + i, buf[i], p[off + i]);
            exit(1);
        }
        off += len;
    }
}

static void field(FILE *f, int writing, const char *branch, int pos, int block, const char *key,
                  const void *data, size_t n) {
    char label[128];
    int len = snprintf(label, sizeof(label), "%s/%d/%d/%s:%zu", branch, pos, block, key, n);
    REQUIRE(len > 0 && (size_t)len < sizeof(label));
    transfer(f, writing, label, label, (size_t)len + 1);
    transfer(f, writing, label, data, n);
}

static const qwen4_state_checkpoint *find_checkpoint(const qwen4_session *s, const int *ids, int pos) {
    const qwen4_state_checkpoint *found = NULL;
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++) {
        const qwen4_state_checkpoint *c = s->ckpts[i];
        if (!c || !c->valid || c->pos != pos) continue;
        REQUIRE(c->tokens && c->tokens_cap >= (size_t)pos);
        if (memcmp(c->tokens, ids, (size_t)pos * sizeof(*ids))) continue;
        REQUIRE(!found);
        found = c;
    }
    REQUIRE(found && !found->kv_has_mtp && found->has_head_streams == 1);
    return found;
}

static void detached(const qwen4_session *s, const int *ids) {
    const qwen4_state_checkpoint *c = find_checkpoint(s, ids, 1024);
    size_t per_layer = 512u * (QWEN4_ATTN_KV_WIDTH + QWEN4_INDEXER_DIM) + 128u * QWEN4_INDEXER_DIM;
    REQUIRE(!c->in_live_kv && c->kv_tail_from == 512 && c->kv_tail_blob &&
            c->kv_tail_floats == (QWEN4_N_BLOCKS - QWEN4_N_SSM_BLOCKS) * per_layer);
}

static const float *slab(const qwen4_recurrent_state *s, int slot) {
    REQUIRE(slot >= 0 && slot < QWEN4_SSM_COW_SLABS && s->refcnt[slot] && s->slabs[slot]);
    return s->slabs[slot];
}

/* A new in-pass checkpoint uses its own recurrent slab and the matching
 * prefix of the current live KV. At a live tip check active recurrent state
 * against that snapshot too. Reuse an earlier file offset for restored tips:
 * this checks replay against the original branch even in the baseline run. */
static off_t capture(audit *a, const char *branch, int pos, int chunk_start, off_t revisit) {
    const qwen4_session *s = a->session;
    const forward_pass_ctx *e = s->engine;
    const int live = pos == e->pos;
    REQUIRE(pos > 0 && pos <= e->pos && s->n_cached == (size_t)e->pos && s->n_cached <= s->capacity);
    const qwen4_state_checkpoint *c = find_checkpoint(s, s->tokens, pos);
    REQUIRE(c->in_live_kv && c->kv_tail_from == pos && !c->kv_tail_blob && !c->kv_tail_floats);
    off_t cursor = ftello(a->file);
    REQUIRE(cursor >= 0);
    if (revisit >= 0) {
        REQUIRE(live && revisit < cursor && !fseeko(a->file, revisit, SEEK_SET));
    } else {
        REQUIRE(pos > chunk_start && e->ws_streams && e->ws_seq_cap >= (size_t)(e->pos - chunk_start));
        REQUIRE(!memcmp(c->mtp_pending_h, e->ws_streams + (size_t)(pos - chunk_start - 1) * QWEN4_HC_DIM,
                        sizeof(c->mtp_pending_h)));
    }
    const int writing = a->record && revisit < 0;
#define FIELD(b, key, data, n) field(a->file, writing, branch, pos, b, key, data, n)
    FIELD(-1, "position", &c->pos, sizeof(c->pos));
    FIELD(-1, "tokens", c->tokens, (size_t)pos * sizeof(int));
    FIELD(-1, "has_head_streams", &c->has_head_streams, sizeof(c->has_head_streams));
    FIELD(-1, "head_streams", c->mtp_pending_h, sizeof(c->mtp_pending_h));
    const qwen4_ple_snapshot *ple = &c->ple;
    int count = ple->ple_prev_count;
    REQUIRE(e->blocks[1].ple.enabled && count == e->blocks[1].ple.ngram_size - 1 &&
            count > 0 && count < QWEN4_PLE_MAX_NGRAM && count <= pos);
    size_t prev_bytes = (size_t)count * sizeof(int);
    REQUIRE(!memcmp(ple->ple_prev_tokens, c->tokens + pos - count, prev_bytes));
    if (live) {
        const qwen4_recurrent_state *p = e->ssm_state[1];
        REQUIRE(p && p->ple_prev_count == count && !memcmp(p->ple_prev_tokens, ple->ple_prev_tokens, prev_bytes));
        REQUIRE(!memcmp(p->ple_conv_history, ple->ple_conv_history, sizeof(ple->ple_conv_history)));
    }
    FIELD(1, "ple.prev_count", &count, sizeof(count));
    FIELD(1, "ple.prev_tokens", ple->ple_prev_tokens, prev_bytes);
    FIELD(1, "ple.conv", ple->ple_conv_history, sizeof(ple->ple_conv_history));
    int recurrent = 0;
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        REQUIRE(e->blocks[b].is_qsa == qwen4_is_qsa_block(b));
        if (e->blocks[b].is_qsa) {
            const qwen4_attention_state *k = e->kv_cache[b];
            REQUIRE(k && k->n_tokens == s->n_cached && k->capacity >= k->n_tokens &&
                    !k->mrope_end && !k->rope_delta && e->blocks[b].qsa.indexer_kpool == 4);
            size_t kv = (size_t)pos * QWEN4_ATTN_KV_WIDTH * sizeof(uint16_t);
            FIELD(b, "qsa.k", k->k, kv);
            FIELD(b, "qsa.v", k->v, kv);
            FIELD(b, "qsa.raw", k->index_raw, (size_t)pos * QWEN4_INDEXER_DIM * sizeof(float));
            FIELD(b, "qsa.pooled", k->index_pooled, (size_t)(pos / 4) * QWEN4_INDEXER_DIM * sizeof(float));
        } else {
            const qwen4_recurrent_state *st = e->ssm_state[b];
            REQUIRE(st && recurrent < QWEN4_N_SSM_BLOCKS);
            const qwen4_ssm_snapshot *snap = &c->ssm[recurrent++];
            REQUIRE(snap->owner == st);
            const float *delta = slab(st, snap->slab_idx);
            const size_t bytes = QWEN4_SSM_DELTA_FLOATS * sizeof(float);
            if (live) {
                REQUIRE(!memcmp(slab(st, st->active_slab), delta, bytes));
                REQUIRE(!memcmp(st->conv_history, snap->conv_history, sizeof(st->conv_history)));
            }
            FIELD(b, "gdn.delta", delta, bytes);
            FIELD(b, "gdn.conv", snap->conv_history, sizeof(snap->conv_history));
        }
    }
#undef FIELD
    REQUIRE(recurrent == QWEN4_N_SSM_BLOCKS);
    if (revisit >= 0) REQUIRE(!fseeko(a->file, cursor, SEEK_SET));
    fprintf(stderr, "state: %s %d %s%s\n", branch, pos, writing ? "recorded" : "matched", live ? " + live" : "");
    return cursor;
}

static void before_suffix(size_t total, size_t cached, size_t processed, double ms, void *user) {
    (void)ms;
    audit *a = user;
    if (a->saw_restore) return;
    REQUIRE(total == 1024 && cached == 512 && processed == 512 && a->session->engine->pos == 512);
    capture(a, "A", 512, 0, a->a512);
    a->saw_restore = 1;
}

static void request(audit *a, const char *name, const int *ids, size_t n, size_t cached) {
    qwen4_session *s = a->session;
    qwen4_generate_params p;
    qwen4_generate_params_default(&p, -1);
    p.max_tokens = p.enable_ngram = p.enable_mtp = 0;
    p.use_prefix_cache = 1;
    int partial = cached && cached < n;
    s->on_prefill_progress = partial ? before_suffix : NULL;
    s->prefill_cb_user = a;
    qwen4_generate_result r;
    REQUIRE(!qwen4_session_generate(s, ids, n, &p, NULL, 0, NULL, NULL, &r));
    REQUIRE(!partial || a->saw_restore);
    REQUIRE(r.prompt_tokens == n && r.cached_tokens == cached && r.evaluated_prompt_tokens == n - cached &&
            !r.generated_tokens && !r.stopped_callback && !s->last_use_mtp);
    REQUIRE(s->n_cached == n && s->engine->pos == (int)n && !memcmp(s->tokens, ids, n * sizeof(*ids)));
    qwen4_trace_event("state_request", qwen4_trace_now_ms(), "\"name\":\"%s\",\"cached\":%zu,\"evaluated\":%zu",
                      name, cached, n - cached);
}

static void prompt(qwen_tokenizer *tok, const char *path, int *ids, size_t n) {
    FILE *f = fopen(path, "rb");
    REQUIRE(f);
    char buf[65536];
    size_t len = fread(buf, 1, sizeof(buf), f);
    REQUIRE(len && len < sizeof(buf) && !ferror(f) && !fclose(f) && !memchr(buf, 0, len));
    buf[len] = 0;
    size_t got = 0;
    REQUIRE(!tokenizer_encode(tok, buf, ids, n + 1, &got) && got == n);
}

int main(int argc, char **argv) {
    if (argc != 8 || (strcmp(argv[1], "--record") && strcmp(argv[1], "--compare"))) {
        fprintf(stderr, "Use hw-xe-q8-state: %s --record|--compare STATE PROMPT1024 PROMPT512 SHARD1 SHARD2 SHARD3\n", argv[0]);
        return 2;
    }
    int baseline = !strcmp(argv[1], "--record");
    const char *w = getenv("QWEN4_XE_Q8_PE_WEIGHT");
    REQUIRE(baseline ? !w : (w && !strcmp(w, "340")));
    REQUIRE(qwen4_trace_q8_workers_enabled() && qwen4_refresh_compact_hc() && !getenv("QWEN4_NO_HEAD_REPLAY"));
    umask(0077);
    qwen4_session s;
    audit a = {.file = fopen(argv[2], baseline ? "w+bx" : "rb"), .record = baseline, .session = &s, .a512 = -1};
    REQUIRE(a.file && !qwen4_xe_enable() && !qwen4_xe_balance_enabled());
    const char *paths[] = {argv[5], argv[6], argv[7]};
    gguf_model_set set;
    REQUIRE(!gguf_set_open(&set, paths, 3));
    qwen_tokenizer tok;
    REQUIRE(!tokenizer_init(&tok, &set));
    int x[1025], y[1024], z[513];
    prompt(&tok, argv[3], x, 1024);
    prompt(&tok, argv[4], z, 512);
    memcpy(y, x, sizeof(y));
    y[512] = x[512] == 42 ? 43 : 42; /* exactly 512 shared token IDs */
    tokenizer_cleanup(&tok);
    forward_pass_ctx e;
    REQUIRE(!forward_pass_init(&e, &set, 0, 0) && !qwen4_session_init(&s, &e, NULL));
    request(&a, "cold-A", x, 1024, 0);
    capture(&a, "A", 256, 0, -1);
    a.a512 = capture(&a, "A", 512, 0, -1);
    capture(&a, "A", 768, 0, -1);
    capture(&a, "A", 960, 0, -1);
    off_t ax = capture(&a, "A", 1024, 0, -1);
    request(&a, "partial-B", y, 1024, 512);
    detached(&s, x);
    capture(&a, "B", 768, 512, -1);
    capture(&a, "B", 960, 512, -1);
    off_t by = capture(&a, "B", 1024, 512, -1);
    request(&a, "replay-A", x, 1024, 1024);
    detached(&s, y);
    capture(&a, "A", 1024, 0, ax);
    request(&a, "replay-B", y, 1024, 1024);
    detached(&s, x);
    capture(&a, "B", 1024, 0, by);
    qwen4_session_reset(&s);
    REQUIRE(!s.n_cached && !e.pos);
    request(&a, "cold-512", z, 512, 0);
    capture(&a, "cold", 256, 0, -1);
    capture(&a, "cold", 448, 0, -1);
    capture(&a, "cold", 512, 0, -1);
    if (!baseline) REQUIRE(fgetc(a.file) == EOF && feof(a.file) && !ferror(a.file));
    fprintf(stderr, "state: %s %lld named bytes\n", baseline ? "recorded" : "matched", (long long)ftello(a.file));
    REQUIRE(!fclose(a.file));
    qwen4_session_cleanup(&s);
    forward_pass_cleanup(&e);
    gguf_set_close(&set);
    return 0;
}
