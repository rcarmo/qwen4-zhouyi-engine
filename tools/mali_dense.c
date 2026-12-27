/* Synthetic Mali + CPU projection, no model or NPU access. */
#define _GNU_SOURCE
#include "hw_caps.h"
#include "quant.h"
#include "pack.h"
#include <math.h>
#include <stdio.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

enum { M = 234, N = 12288, K = 2048, RB = K / 32 * 34 };
static uint8_t a[M * RB], w[N * RB];
static float ref[M * N], out[M * N];
struct tail { unsigned split; double ms; int calls; };

static int cpu_tail(void *opaque) {
    struct tail *t = opaque;
    double start = now_ms();
    ++t->calls;
    int rc = matmul_q8_0_prequant_cols_cpu(a, w + t->split * RB, out + t->split,
                                           M, N - t->split, N, K);
    t->ms = now_ms() - start;
    return rc;
}

int main(int argc, char **argv) {
    (void)argc;
    qwen4_setup_omp_topology(argv, "300000");
    setenv("QWEN4_COMPACT_HC", "1", 1);
    qwen4_refresh_compact_hc();
    if (qwen4_xe_enable()) return 1;
    unsigned seed = 42;
    for (int i = 0; i < N + M; ++i) {
        float row[K];
        for (int j = 0; j < K; ++j) {
            seed = seed * 1664525u + 1013904223u;
            row[j] = (float)(seed >> 8) / 8388608.0f - 1.0f;
        }
        q8_0_quant_row(row, i < M ? a + i * RB : w + (i - M) * RB, K);
    }
    if (matmul_q8_0_prequant_cpu(a, w, ref, M, N, K)) return 1;

    if (mali_pack_input_weights(w, 1028)) return 1; /* reject partial column groups */
    const unsigned sizes[] = {0, 256, 512, 1024, 1088, 2048, 4096};
    for (size_t i = 0; i < sizeof(sizes)/sizeof(*sizes); ++i) {
        const uint8_t *arena = sizes[i] ? mali_pack_input_weights(w, sizes[i]) : NULL;
        if (sizes[i] && !arena) return 1;
        if (arena) {
            /* Isolate the device path, including packing, fence, and readback.
             * Poison all rows and check both the partial tile and untouched columns. */
            for (int run = 0; run < 6; ++run) {
                memset(out, 0xff, sizeof(out));
                double begin = now_ms();
                if (qwen4_xe_dense_q8_0_ncol_coop(a, arena, out, M, sizes[i], N, K, NULL, NULL)) return 1;
                double elapsed = now_ms() - begin;
                for (int r = 0; r < M; ++r) {
                    for (unsigned c = 0; c < N; ++c) {
                        int j = r * N + c;
                        if (c >= sizes[i] ? !isnan(out[j]) : (!isfinite(out[j]) || out[j] != ref[j])) {
                            fprintf(stderr, "mismatch row=%d col=%u split=%u\n", r, c, sizes[i]);
                            return 1;
                        }
                    }
                }
                printf("gpu_columns=%u run=%d wall=%.3f\n", sizes[i], run, elapsed);
            }
        }
        for (int run = 0; run < 4; ++run) {
            memset(out, 0xff, sizeof(out));
            struct tail job = {.split = sizes[i]};
            double start = now_ms();
            int rc = job.split ? qwen4_xe_dense_q8_0_ncol_coop(a, arena, out, M, job.split,
                                                                N, K, cpu_tail, &job) : cpu_tail(&job);
            double wall = now_ms() - start;
            if (rc || job.calls != 1) {
                fprintf(stderr, "split=%u rc=%d calls=%d\n", job.split, rc, job.calls);
                return 1;
            }
            double err = 0, norm = 0;
            for (int r = 0; r < M; ++r) for (int c = 0; c < N; ++c) {
                int j = r * N + c;
                double d = out[j] - ref[j];
                if (!isfinite(d) || (c >= (int)job.split && d)) return 1;
                if (c < (int)job.split) { err += d*d; norm += ref[j]*ref[j]; }
            }
            double rel = sqrt(err / fmax(norm, 1e-30));
            printf("columns=%u run=%d wall=%.3f cpu_tail=%.3f nrmse=%.3g\n", job.split, run, wall, job.ms, rel);
            if (rel > 1e-5) return 1;
        }
        if (arena) qwen4_xe_release_arena_containing(arena);
    }
    qwen4_xe_release_moe_arenas();
    return 0;
}
