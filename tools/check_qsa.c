/* Exercise the actual attention dispatch without loading a checkpoint or a device. */
#include "layers.c"
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "QSA failure line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

/* Replay the projected mixer inputs through the verification tiles, then
 * compare every output bit with width-one decode. The sibling has the same
 * key count as the first branch, but a different physical KV slot. */
static int verify_rows(attention_ctx *ctx, qwen4_attention_state *st, int offset, int rows, int tree) {
    const int q_stride = 8192, iq_stride = 512, out_stride = 4096;
    float serial[4096];
    for (int t = 0; t < rows; t += QSA_VERIFY_TILE) {
        attention_ctx view = *ctx;
        view.scratch_qfull += t * q_stride;
        view.scratch_iq += t * iq_stride;
        view.scratch_attnflat += t * out_stride;
        int n = rows - t < QSA_VERIFY_TILE ? rows - t : QSA_VERIFY_TILE;
        CHECK(attention_cpu_range(&view, st, offset + t, n, tree, 0, 0, 1) == 0);
    }
    for (int t = 0; t < rows; t++) {
        attention_ctx view = *ctx;
        view.scratch_qfull += t * q_stride;
        view.scratch_iq += t * iq_stride;
        view.scratch_attnflat = serial;
        int pos = offset + t;
        uint16_t old_k[512], old_v[512];
        if (tree && t == 2) {
            /* Tree fixtures are dense, so moving the KV row is sufficient. */
            CHECK(pos < ctx->indexer_top_k);
            pos--;
            memcpy(old_k, st->k + pos * 512, sizeof(old_k));
            memcpy(old_v, st->v + pos * 512, sizeof(old_v));
            memcpy(st->k + pos * 512, st->k + (pos + 1) * 512, sizeof(old_k));
            memcpy(st->v + pos * 512, st->v + (pos + 1) * 512, sizeof(old_v));
        }
        CHECK(attention_mix(&view, st, pos, 1, 0, 0) == 0);
        if (tree && t == 2) {
            memcpy(st->k + pos * 512, old_k, sizeof(old_k));
            memcpy(st->v + pos * 512, old_v, sizeof(old_v));
        }
        CHECK(memcmp(serial, ctx->scratch_attnflat + t * out_stride, sizeof(serial)) == 0);
    }
    return 0;
}

/* Real projections must let tile one commit if the outer capacity check
 * is missing; the inner guard will reject tile two, but too late. */
static int verify_capacity(void) {
    enum { OFFSET = 1, FIT = 7, ROWS = 8, CAPACITY = OFFSET + FIT, POOL = 4,
           N_POOL = (CAPACITY + POOL - 1) / POOL + 1, D = QWEN4_N_EMBD,
           KV = QWEN4_ATTN_KV_WIDTH, IDX = QWEN4_INDEXER_DIM, Q8_ROW = (D / 32) * 34 };
    /* The zero Q8_0 blocks are valid for Q/K/V and output; Q is largest. */
    static uint8_t zero_q8[8192 * Q8_ROW];
    static const float input[ROWS * D];
    float norm[QWEN4_ATTN_HEAD_DIM], out[ROWS * D], before_out[ROWS * D];
    for (size_t i = 0; i < QWEN4_ATTN_HEAD_DIM; i++) norm[i] = 1.0f;
    for (size_t i = 0; i < ROWS * D; i++) before_out[i] = 1.0f;
    attention_ctx ctx = {
        .q_weight = zero_q8, .k_weight = zero_q8, .v_weight = zero_q8, .output_weight = zero_q8,
        .q_type = GGML_T_Q8_0, .k_type = GGML_T_Q8_0, .v_type = GGML_T_Q8_0, .output_type = GGML_T_Q8_0,
        .owned_idx_q_q8 = calloc(QWEN4_INDEXER_Q_WIDTH, Q8_ROW), .owned_idx_k_q8 = calloc(IDX, Q8_ROW),
        .q_norm = norm, .k_norm = norm, .idx_q_norm = norm, .idx_k_norm = norm, .rms_eps = 1e-6f,
        .rope_base = 10000000.0f, .rope_sections = {11, 11, 10, 0},
        .indexer_kpool = POOL, .indexer_top_k = 2048,
        .indexer_heads = QWEN4_INDEXER_HEADS, .indexer_dim = IDX,
    };
    CHECK(ctx.owned_idx_q_q8 && ctx.owned_idx_k_q8);
    struct {
        uint16_t k[CAPACITY * KV], v[CAPACITY * KV];
        float raw[CAPACITY * IDX], pooled[N_POOL * IDX];
        int32_t mrope[CAPACITY * 3];
    } initial = {0}, state;
    /* A zero prefix row at offset 0 and finite sentinels in unused slots. */
    for (int i = OFFSET * KV; i < CAPACITY * KV; i++) initial.k[i] = initial.v[i] = 0x3c00;
    for (int i = OFFSET * IDX; i < CAPACITY * IDX; i++) initial.raw[i] = 1.0f;
    for (int i = 0; i < N_POOL * IDX; i++) initial.pooled[i] = 1.0f;
    for (int i = OFFSET * 3; i < CAPACITY * 3; i++) initial.mrope[i] = -1;
    const qwen4_attention_state fresh = {
        .capacity = CAPACITY, .n_tokens = OFFSET, .max_touched = OFFSET,
        .k = state.k, .v = state.v, .index_raw = state.raw, .index_pooled = state.pooled,
        .mrope_pos = state.mrope, .mrope_end = OFFSET,
    };
    qwen4_attention_state st = fresh;
    state = initial;
    memcpy(out, before_out, sizeof(out));
    CHECK(attention_run_verify(&ctx, input, out, &st, OFFSET, FIT, 0) == 0);
    CHECK(st.n_tokens == CAPACITY && st.max_touched == CAPACITY);
    CHECK(st.k[(CAPACITY - 1) * KV] == 0 && st.v[(CAPACITY - 1) * KV] == 0);
    CHECK(st.index_raw[(CAPACITY - 1) * IDX] == 0 && st.index_pooled[IDX] == 0);
    CHECK(st.mrope_pos[(CAPACITY - 1) * 3] == CAPACITY - 1);
    for (size_t i = 0; i < FIT * D; i++) CHECK(out[i] == 0.0f);
    CHECK(memcmp(out + FIT * D, before_out + FIT * D, D * sizeof(float)) == 0);

    st = fresh;
    state = initial;
    memcpy(out, before_out, sizeof(out));
    CHECK(attention_run_verify(&ctx, input, out, &st, OFFSET, ROWS, 0) == -1);
    CHECK(st.n_tokens == fresh.n_tokens && st.max_touched == fresh.max_touched);
    CHECK(st.capacity == fresh.capacity && st.mrope_end == fresh.mrope_end && st.rope_delta == fresh.rope_delta);
    CHECK(memcmp(state.k, initial.k, sizeof(state.k)) == 0);
    CHECK(memcmp(state.v, initial.v, sizeof(state.v)) == 0);
    CHECK(memcmp(state.raw, initial.raw, sizeof(state.raw)) == 0);
    CHECK(memcmp(state.pooled, initial.pooled, sizeof(state.pooled)) == 0);
    CHECK(memcmp(state.mrope, initial.mrope, sizeof(state.mrope)) == 0);
    CHECK(memcmp(out, before_out, sizeof(out)) == 0);
    attention_cleanup(&ctx);
    return 0;
}

static int fixture(int offset, int rows, int bench) {
    const int count = offset + rows;
    attention_ctx ctx = { .indexer_kpool = 4, .indexer_top_k = 2048,
                          .indexer_heads = 4, .indexer_dim = 128 };
    qwen4_attention_state *st = qwen4_attention_state_create(count);
    CHECK(st && attention_ensure_scratch(&ctx, rows) == 0);
    memset(ctx.scratch_iq, 0, (size_t) rows * 512 * sizeof(float));
    memset(ctx.scratch_qfull, 0, (size_t) rows * 8192 * sizeof(float));
    for (int t = 0; t < rows; t++) {
        ctx.scratch_iq[t * 512] = (t & 1) ? 1 : 0;
        for (int h = 0; h < 16; h++) {
            float *q = ctx.scratch_qfull + t * 8192 + h * 512;
            q[0] = (float)(h + 1);
            q[256] = 0.25f;
        }
    }
    for (int i = 0; i < count; i++) {
        if (i % 4 == 0) st->index_pooled[i / 4 * 128] = (float)(i + 1);
        for (int k = 0; k < 2; k++) {
            st->k[i * 512 + k * 256] = q4k_f32_to_f16((float)((i + k) % 7 - 3));
            for (int d = 0; d < 256; d++)
                st->v[i * 512 + k * 256 + d] = q4k_f32_to_f16((float)((i * 13 + d) % 17 - 8) / 8 + k);
        }
    }
    if (bench) {
        unsigned seed = 42;
        for (int i = 0; i < count / 4 * 128; i++)
            st->index_pooled[i] = (int)((seed = seed * 1664525u + 1013904223u) >> 24) - 128;
        for (int i = 0; i < rows * 512; i++)
            ctx.scratch_iq[i] = (int)((seed = seed * 1664525u + 1013904223u) >> 24) - 128;
    }
    CHECK(attention_mix(&ctx, st, offset, rows, 0, 0) == 0);
    if (bench) {
        double start = now_ms();
        for (int i = 0; i < 3; i++) CHECK(attention_mix(&ctx, st, offset, rows, 0, 0) == 0);
        printf("offset=%d rows=%d ms=%.4f checksum=", offset, rows, (now_ms() - start) / 3);
        double sum = 0;
        for (int i = 0; i < rows * 4096; i++) sum += ctx.scratch_attnflat[i];
        printf("%.9f\n", sum);
    } else {
        /* Even rows tie and keep the first 512 pools; odd rows keep the last 512.
         * The incomplete pool must remain causal in either case. */
        for (int t = 0; t < rows; t++) {
            int end = offset + t + 1, full = end / 4 * 4;
            for (int h = 0; h < 16; h++) {
                int k = h / 8;
                double den = 0, acc[256] = {0};
                for (int i = 0; i < end; i++) {
                    if (i < full && ((t & 1) ? i < full - 2048 : i >= 2048)) continue;
                    double w = exp((double)(h + 1) * ((i + k) % 7 - 3) / 16);
                    den += w;
                    for (int d = 0; d < 256; d++) acc[d] += w * (((i * 13 + d) % 17 - 8) / 8.0 + k);
                }
                for (int d = 0; d < 256; d++) {
                    double ref = acc[d] / den / (1 + exp(d ? 0 : -0.25));
                    CHECK(fabs(ctx.scratch_attnflat[t * 4096 + h * 256 + d] - ref) < 3e-5);
                }
            }
        }
    }
    if (!bench) {
        CHECK(verify_rows(&ctx, st, offset, rows, 0) == 0);
        if (offset < 256 && rows >= 3) {
            CHECK(verify_rows(&ctx, st, offset + 1, 3, 1) == 0);
            CHECK(verify_rows(&ctx, st, offset + 2, 2, 0) == 0);
        }
    }
    attention_cleanup(&ctx);
    qwen4_attention_state_free(st);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        return fixture(4096, 96, 1) || fixture(16384, 96, 1);
    }
    for (int compact = 0; compact <= 1; compact++) {
        if (compact) setenv("QWEN4_COMPACT_HC", "1", 1);
        else unsetenv("QWEN4_COMPACT_HC");
        (void) qwen4_refresh_compact_hc();
        CHECK(verify_capacity() == 0);
        CHECK(!fixture(61, 7, 0));
        CHECK(!fixture(253, 7, 0));
        CHECK(!fixture(512, 12, 0)); /* exercises 8-query Flash-GQA (`pos < 2048, rows >= 8`) */
        CHECK(!fixture(248, 33, 0)); /* verifies multiple short tiles over the 256-key boundary */
        CHECK(!fixture(2043, 8, 0));
        CHECK(!fixture(2044, 8, 0));
        CHECK(!fixture(8191, 9, 0));
    }
    unsetenv("QWEN4_COMPACT_HC");
    (void) qwen4_refresh_compact_hc();
    puts("  PASS [QSA] seven-row commit and eight-row rejection with untouched state/output");
    puts("  PASS [QSA] scalar reference and byte-exact verification: 64/256 boundaries, trees, Flash8, sparse pools and tails");
    return 0;
}
