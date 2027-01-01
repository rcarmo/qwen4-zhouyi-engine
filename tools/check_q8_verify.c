/* Offline x86 only. Observe the actual column owners without adding a test
 * branch to production. All dots use the selected production kernels. */
#include "engine.h"
#include "quant.h"
#include <omp.h>

static qwen4_x86_kernels observed;
static const qwen4_x86_kernels *observe_kernels(void) { return &observed; }
#define qwen4_x86_get_kernels observe_kernels
#include "quant.c"
#undef qwen4_x86_get_kernels

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "Q8 verify:%d: %s\n", __LINE__, #x); return 1; } } while (0)
enum { N = QWEN4_VOCAB_SIZE, K = QWEN4_N_EMBD, RB = K / 32 * 34 };
static const qwen4_x86_kernels *real;
static uint8_t *weights;
static int owners[2], columns[2];

static void record(const uint8_t *w, int width) {
    int tid = omp_get_thread_num(), first = (int)((w - weights) / RB);
    if (omp_get_num_threads() != 2 || tid > 1) abort();
    columns[tid] += width;
    for (int i = 0; i < 2; i++)
        if (first <= N/2-1+i && N/2-1+i < first+width) owners[i] = tid;
}

static void quad(const uint8_t *a, size_t rb, const float *d, const int32_t *s,
                 const uint8_t *w0, const uint8_t *w1, const uint8_t *w2, const uint8_t *w3,
                 size_t nb, size_t m, float *c0, float *c1, float *c2, float *c3) {
    record(w0, 4);
    real->q8_mx4(a, rb, d, s, w0, w1, w2, w3, nb, m, c0, c1, c2, c3);
}

static void octet(const qwen4_q8_pack4_blk *a, size_t m, const uint8_t *w,
                  size_t rb, size_t nb, float *c, size_t ldc) {
    record(w, 8);
    real->q8_pack4x8(a, m, w, rb, nb, c, ldc);
}

/* Independent scalar reference, no quantized activation, SIMD or shared
 * reduction. Inputs are exact Q8 integers with amax=127 in each used block. */
static int reference(const float *x, float *gap) {
    double best = -INFINITY, second = -INFINITY;
    int id = -1;
    for (int i = 0; i < N; i++) {
        double score = 0;
        for (int k = 0; k < K; k += 32) {
            const uint8_t *b = weights + i * RB + k/32 * 34;
            uint16_t scale;
            memcpy(&scale, b, 2);
            if (!scale) continue;
            for (int j = 0; j < 32; j++)
                score += (double)x[k+j] * q4k_f16_to_f32(scale) * (int8_t)b[2+j];
        }
        if (score > best) { second = best; best = score; id = i; }
        else if (score > second) second = score;
    }
    *gap = (float)(best - second);
    return id;
}

static int score(const float *x, int rows, int *out) {
    owners[0] = owners[1] = -1;
    columns[0] = columns[1] = 0;
    CHECK(matmul_any_argmax_rows(x, weights, GGML_T_Q8_0, rows, N, K, out) == 0);
    CHECK(columns[0] == N/2 && columns[1] == N/2);
    CHECK(owners[0] == 0 && owners[1] == 1);
    return 0;
}

static int matches(const int *ids, const int *ref) {
    return ids[0] == ref[0] && ids[1] == ref[1];
}

int main(void) {
    CHECK(setenv("QWEN4_COMPACT_HC", "1", 1) == 0);
    (void)qwen4_refresh_compact_hc();
    real = qwen4_x86_get_kernels();
    if (!real->q8_prep || !real->q8_mx4) {
        puts("SKIP: parallel Q8 quad kernels unavailable");
        return 0;
    }
    observed = *real;
    observed.q8_mx4 = quad;
    if (real->q8_pack4x8) observed.q8_pack4x8 = octet;
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    pthread_once(&g_omp_w_once, init_omp_weights);
    g_omp_hetero = 0; /* Two equal-capacity workers, even on hybrid hosts. */
    weights = calloc(N, RB);
    CHECK(weights);
    float x[2*K] = {0};
    for (int r = 0; r < 2; r++) {
        uint8_t *w = weights + (N/2-1+r) * RB;
        uint16_t one = 0x3c00, ulp = 0x0400; /* 1, 2^-14 (one float ULP at 635) */
        memcpy(w, &one, 2);
        w[2] = 5;
        if (r) {
            memcpy(w + RB-34, &ulp, 2);
            w[RB-1] = 1;
        }
        x[r*K] = x[r*K+K-32] = 127;
        x[r*K+K-1] = r ? 1 : -1;
    }
    for (int tie = 0; tie <= 1; tie++) {
        if (tie) x[K-1] = x[2*K-1] = 0;
        int ref[2], single[2], batch[2];
        for (int r = 0; r < 2; r++) {
            float gap;
            ref[r] = reference(x + r*K, &gap);
            CHECK(gap == (tie ? 0 : 0x1p-14f));
            CHECK(ref[r] == N/2-1 + (!tie && r));
            CHECK(score(x + r*K, 1, single + r) == 0);
        }
        CHECK(score(x, 2, batch) == 0);
        CHECK(matches(single, ref) && matches(batch, ref));
        /* Seven rows use packed argmax on AVX-VNNI. The 33-row case
         * exercises heap-backed quad tiles and a single-row tail. */
        enum { WIDE = 33 };
        static float wide[WIDE * K];
        int wide_ids[WIDE];
        for (int r = 0; r < WIDE; r++) memcpy(wide + r*K, x + r%2*K, K*sizeof(float));
        const int widths[] = {7, WIDE};
        for (size_t i = 0; i < sizeof(widths)/sizeof(widths[0]); i++) {
            int n = widths[i];
            CHECK(matmul_any_argmax_rows(wide, weights, GGML_T_Q8_0, n, N, K, wide_ids) == 0);
            for (int r = 0; r < n; r++) CHECK(wide_ids[r] == ref[r%2]);
        }
        batch[1] = N-1-batch[1]; /* wrong worker's winner */
        CHECK(!matches(batch, ref));
    }
    free(weights);
    printf("PASS: %s Q8 %dx%d, two observed workers, adjacent one-ULP winners/tie, serial, batch and mutation\n", real->name, N, K);
    return 0;
}
