/* Exercise the production checkpoint allocator without loading weights or a device. */
#define forward_pass_run_multi_ex cancelled_trunk
#include "speculative.c"
#undef forward_pass_run_multi_ex

/* Simulate a disconnect after some layers have mutated, before MTP catch-up.
 * Leave checkpoint save/restore, cursor management and CoW to the real code. */
int cancelled_trunk(forward_pass_ctx *ctx, const int *ids, int n, int all, float *logits,
                    float *hidden, int count, const int *indices, qwen4_state_checkpoint *const *out) {
    (void)ids; (void)all; (void)logits; (void)hidden; (void)indices;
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
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (b % 4 == 3) {
            f->blocks[b].is_qsa = 1;
            f->kv_cache[b] = qwen4_attention_state_create(512);
            CHECK(f->kv_cache[b]);
            ((qwen4_attention_state *)f->kv_cache[b])->n_tokens = 20;
        } else {
            f->ssm_state[b] = qwen4_recurrent_state_create();
            CHECK(f->ssm_state[b]);
        }
    }
    f->blocks[1].ple.enabled = 1;
    qwen4_recurrent_state *st = f->ssm_state[1];
    st->conv_history[0] = 23;
    st->ple_prev_count = 1;
    st->slabs[0][0] = 41;
    m->pending_h[0] = 17;
    int ids[256] = {7};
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
    qwen4_session_cleanup(&s);
    for (int b = 0; b < QWEN4_N_BLOCKS; b++) {
        if (f->blocks[b].is_qsa) qwen4_attention_state_free(f->kv_cache[b]);
        else qwen4_recurrent_state_free(f->ssm_state[b]);
    }
    qwen4_attention_state_free(m->kv_cache);
    free(m);
    free(f);
    puts("PASS: cancelled append restored KV, recurrent, PLE and MTP state");
    return 0;
}

int main(void) {
    CHECK(check_cancel() == 0);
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
    for (int pos = 25856; pos <= 26624; pos += 256) {
        ids[pos] = 123;
        CHECK(qwen4_session_longest_prefix_hit(&s, ids, length) == (size_t)pos);
        ids[pos] = 0;
    }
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
