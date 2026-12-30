/* Replace only the surrounding target computation. Exercise the same pass
 * wrappers, post-pass capture, production mixer, gates and evidence writer. */
#define QSA_REPLAY_TEST 1
#define __real_forward_pass_run_prefill_greedy_multi_ex fake_prefill
#define __real_forward_pass_run_greedy_ex fake_linear
#define __real_forward_pass_run_tree2_greedy fake_tree
#include "qsa_replay.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "QSA replay failure at line %d\n", __LINE__); exit(1); } } while (0)
enum fault { NONE, ALLOC1, ALLOC2, NO_CAPTURE, WRONG_BLOCK, BAD_CAPACITY, BAD_OFFSET,
             WRONG_HEAD, FAILED_PASS, SHORT_RUN, MISSING_PASS, ID_DRIFT, SHAPE_DRIFT,
             TREE_DRIFT, CORRUPT, NAN_MIX, INF_QUERY, NAN_KV, BAD_SIBLING };
static enum fault fault;
static int tree, alloc_count, calls, align;
static window source, before;
static forward_pass_ctx ctx;
static qwen4_attention_state st;
static qwen4_state_checkpoint snap;

static void *allocate(size_t n) {
    if (++alloc_count == (int)fault && (fault == ALLOC1 || fault == ALLOC2)) return NULL;
    return malloc(n);
}
int fake_prefill(forward_pass_ctx *c, const int *in, int n, int all, int *out, float *h,
                 int ns, const int *indices, qwen4_state_checkpoint *const *ck) {
    (void)in; (void)all; (void)out; (void)h; (void)ns; (void)indices; (void)ck;
    c->pos += n;
    return 0;
}
static int target(forward_pass_ctx *c, int n, int fork) {
    if (c->pos == PREFIX) {
        CHECK(!attention_mix(&c->blocks[BLOCK].qsa, &st, PREFIX, n, fork, 0));
        st.n_tokens = PREFIX+(fork ? 2 : n);
        st.max_touched = SLOTS;
        memcpy(&before, &source, sizeof(before));
    }
    c->pos += fork ? 2 : n;
    return fault == FAILED_PASS && active->capture ? -1 : 0;
}
int fake_linear(forward_pass_ctx *c, const int *in, int n, int all, int *out, float *h,
                int idx, qwen4_state_checkpoint *ck) {
    (void)in; (void)all; (void)out; (void)h; (void)idx; (void)ck;
    return target(c, n, 0);
}
int fake_tree(forward_pass_ctx *c, const int in[3], int out[3], float *h, qwen4_state_checkpoint *ck) {
    (void)in; (void)out; (void)h; (void)ck;
    return target(c, 3, 1);
}

static int mock_pair(run pair[2], char **args) {
    (void)args;
    calls++;
    CHECK(align ? getenv("QWEN4_QSA_ALIGN_64") && !strcmp(getenv("QWEN4_QSA_ALIGN_64"), "1")
                : !getenv("QWEN4_QSA_ALIGN_64"));
    for (int i = 0; i < 2; i++) {
        memset(&source, 0, sizeof(source));
        memset(&ctx, 0, sizeof(ctx));
        for (int h = 0; h < ROWS*16; h++) {
            float *q = source.q+h*512;
            q[0] = 16; q[8] = 0x1p-20f; q[16] = -16;
        }
        source.k[0] = source.k[8] = source.k[16] = q4k_f32_to_f16(16);
        source.v[0] = q4k_f32_to_f16(1);
        source.v[(PREFIX+1)*KV+1] = q4k_f32_to_f16(-1);
        source.v[(PREFIX+2)*KV+1] = q4k_f32_to_f16(1);
        st = (qwen4_attention_state){.k=source.k, .v=source.v, .capacity=SLOTS};
        ctx.kv_cache[BLOCK] = &st;
        ctx.blocks[BLOCK].is_qsa = 1;
        ctx.blocks[BLOCK].qsa = (attention_ctx){.block_idx=BLOCK, .indexer_kpool=4,
            .indexer_top_k=2048, .indexer_heads=4, .indexer_dim=128, .scratch_seq_cap=ROWS,
            .scratch_qfull=source.q, .scratch_iq=source.iq, .scratch_attnflat=source.mix};
        active = &pair[i];
        CHECK(!__wrap_forward_pass_run_prefill_greedy_multi_ex(&ctx, NULL, PREFIX, 0, NULL, NULL, 0, NULL, NULL));
        CHECK(!active->captured);
        if (i && fault == BAD_OFFSET) ctx.pos++;
        if (i && fault == WRONG_BLOCK) ctx.blocks[BLOCK].qsa.block_idx = 40;
        if (i && fault == BAD_CAPACITY) st.capacity--;
        int fork = tree || (i && fault == TREE_DRIFT);
        int rc = fork ? __wrap_forward_pass_run_tree2_greedy(&ctx, NULL, NULL, NULL, &snap)
                      : __wrap_forward_pass_run_greedy_ex(&ctx, NULL, ROWS, !(i && fault == WRONG_HEAD),
                                                          NULL, NULL, 0, &snap);
        CHECK(rc == (i && fault == FAILED_PASS ? -1 : 0));
        if (!(i && fault == BAD_OFFSET)) CHECK(!memcmp(&source, &before, sizeof(source)));
        if (!i) CHECK(!active->captured && !active->capture);
        /* Poison the entire source as the next pass would. No borrowed
         * pointer can produce a valid replay after this point. */
        memset(&source, 0xff, sizeof(source));
        ctx.pos = PREFIX+2;
        for (int pos = PREFIX+2; pos < PREFIX+LIMIT-1; pos++) {
            int n = i && fault == SHAPE_DRIFT && pos == PREFIX+LIMIT-3 ? 2 : 1;
            (void)__wrap_forward_pass_run_greedy_ex(&ctx, NULL, n, 1, NULL, NULL, n-2, n == 1 ? NULL : &snap);
            ctx.pos = pos+1;
        }
        for (int j = 0; j < LIMIT; j++) active->ids[j] = 112233+j;
        if (i && fault == ID_DRIFT) active->ids[LIMIT-1]++;
        if (i && fault == NO_CAPTURE) active->captured = 0;
        qwen4_generate_result g = {.prompt_tokens=PREFIX, .evaluated_prompt_tokens=PREFIX,
            .generated_tokens=LIMIT, .decode_tokens=LIMIT-1, .target_passes=LIMIT-2,
            .mtp_offered=2, .mtp_accepted=1};
        if (i && fault == SHORT_RUN) g.generated_tokens--;
        if (i && fault == MISSING_PASS) g.target_passes--;
        active = NULL;
        if (finish(&pair[i], &g)) return -1;
    }
    window *w = pair[1].capture;
    if (fault == CORRUPT) w->mix[ROWS*OUT-1] += .125f;
    if (fault == NAN_MIX) w->mix[0] = NAN;
    if (fault == INF_QUERY) w->iq[ROWS*IQ-1] = INFINITY;
    if (fault == NAN_KV) w->k[SLOTS*KV-1] = 0x7e00;
    if (fault == BAD_SIBLING) w->v[64*KV+1] = w->v[63*KV+1];
    return 0;
}

static void test(enum fault which, int fork, const char *expected) {
    fault = which; tree = fork; calls = alloc_count = 0;
    char *text = NULL;
    size_t n = 0;
    FILE *f = open_memstream(&text, &n);
    CHECK(f);
    int rc = diagnose(mock_pair, NULL, allocate, f, align);
    CHECK(!fclose(f));
    CHECK(rc == (fault == NONE ? 0 : 2));
    CHECK(calls == (fault == ALLOC1 || fault == ALLOC2 ? 0 : 1));
    CHECK(strstr(text, expected) && !strstr(text, "112233"));
    if (fault != NONE) CHECK(!strstr(text, "serial "));
    if (fault == ID_DRIFT || fault == SHAPE_DRIFT || fault == TREE_DRIFT) CHECK(!strstr(text, "batch "));
    if (!fault) {
        CHECK(strstr(text, tree ? "window tree_passes=1 advanced_positions=2" : "window tree_passes=0 advanced_positions=2"));
        CHECK(strstr(text, "batch block=3 pass=1 equal=1 first_index=-1"));
        CHECK(strstr(text, "row=0 equal=1 first_index=-1"));
        CHECK(!!strstr(text, " align=on\n") == align);
        int differs = !align && qwen4_x86_get_kernels()->has_f16c;
        CHECK(strstr(text, differs ? "row=1 equal=0 first_index=0" : "row=1 equal=1 first_index=-1"));
        CHECK(strstr(text, differs ? "row=2 equal=0 first_index=0" : "row=2 equal=1 first_index=-1"));
    }
    free(text);
}
static void exercise(void) {
    test(NONE, 0, "ids_equal=1 first_id_index=-1 geometry_equal=1");
    test(NONE, 1, "ids_equal=1 first_id_index=-1 geometry_equal=1");
    for (int i = ALLOC1; i <= MISSING_PASS; i++) test(i, 0, "qsa valid=0");
    test(ID_DRIFT, 0, "ids_equal=0 first_id_index=63");
    test(SHAPE_DRIFT, 0, "geometry_equal=0 first_pass_index=61");
    test(TREE_DRIFT, 0, "geometry_equal=0 first_pass_index=1");
    test(CORRUPT, 0, "batch block=3 pass=1 equal=0 first_index=12287");
    test(BAD_SIBLING, 1, "batch block=3 pass=1 equal=0 first_index=8193");
    for (int i = NAN_MIX; i <= NAN_KV; i++) test(i, 0, "qsa valid=0");
}
int main(void) {
    CHECK(private_mix(&source, NULL, 0, -1) && private_mix(NULL, &before, 0, -1));
    CHECK(private_mix(&source, &source, 0, -1));
    CHECK(private_mix(&source, &before, 0, -2) && private_mix(&source, &before, 0, ROWS));
    char *args[] = {"qsa_replay", "--cpu-only", "--qsa-replay", "--confirm-isolated", "--align", "on"};
    const char *invalid[] = {"", "0", "1", "on"};
    for (size_t i = 0; i < sizeof(invalid)/sizeof(*invalid); i++) {
        CHECK(!setenv("QWEN4_QSA_ALIGN_64", invalid[i], 1));
        CHECK(alignment_option(9, args) < 0 && alignment_option(11, args) < 0);
        CHECK(configure_alignment(0) && configure_alignment(1));
    }
    CHECK(!unsetenv("QWEN4_QSA_ALIGN_64"));
    CHECK(alignment_option(10, args) < 0 && alignment_option(13, args) < 0);
    args[5] = "1"; CHECK(alignment_option(11, args) < 0); args[5] = "on";
    for (align = 0; align < 2; align++) {
        CHECK(alignment_option(align ? 11 : 9, args) == align);
        CHECK(!configure_alignment(align));
        exercise();
    }
    /* Simulate an aligned request that silently used the old path. Even
     * with matching IDs, geometry, private batch and anchor it must fail. */
    if (qwen4_x86_get_kernels()->has_f16c) {
        CHECK(!unsetenv("QWEN4_QSA_ALIGN_64"));
        align = 0; tree = 1; fault = NONE;
        char *text = NULL;
        size_t n = 0;
        FILE *f = open_memstream(&text, &n);
        CHECK(f && diagnose(mock_pair, NULL, allocate, f, 1) == 2);
        CHECK(!fclose(f) && strstr(text, "row=2 equal=0 first_index=0"));
        free(text);
    }
    puts("PASS: QSA off/on capture, clean environment, source eviction, same-path/serial replay, allocation, geometry, ID and corruption controls");
    return 0;
}
