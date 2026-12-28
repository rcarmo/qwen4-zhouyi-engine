/* Exercise the actual attention dispatch without loading a checkpoint or a device. */
#include "layers.c"
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "QSA failure line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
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
        CHECK(!fixture(61, 7, 0));
        CHECK(!fixture(253, 7, 0));
        CHECK(!fixture(512, 12, 0)); /* exercises 8-query Flash-GQA (`pos < 2048, rows >= 8`) */
        CHECK(!fixture(2043, 8, 0));
        CHECK(!fixture(2044, 8, 0));
        CHECK(!fixture(8191, 9, 0));
    }
    unsetenv("QWEN4_COMPACT_HC");
    (void) qwen4_refresh_compact_hc();
    puts("  PASS [QSA] projected attention vs scalar reference: 64/256 boundaries, Flash8, sparse pools, ties and tails");
    return 0;
}
