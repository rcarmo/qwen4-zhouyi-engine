/* Synthetic, opt-in hardware fixture. No model or service is used.
 * Build only: bash scripts/project-env.sh make GPU_BACKEND=xe NPU_BACKEND=none xe-tile-check-build
 * Run ONLY in an authorized isolated GPU window:
 *   bash scripts/project-env.sh make GPU_BACKEND=xe NPU_BACKEND=none hw-xe-tile
 * Pass VULKAN_INCLUDE=/path/to/include if the host lacks Vulkan headers.
 * The private backend inclusion lets the fixture verify actual tiled dispatches,
 * rather than accepting a CPU fallback or a silently ignored option. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "quant.h"
#include "xe_backend.c"

enum { K = 4096, N = 64, GUARD = 16 };
static const uint32_t sentinel = UINT32_C(0x7fc12345);

static void fill_sentinel(float *p, size_t count) {
    for (size_t i = 0; i < count; ++i) memcpy(p + i, &sentinel, sizeof(sentinel));
}
static int is_sentinel(const float *p) {
    uint32_t bits;
    memcpy(&bits, p, sizeof(bits));
    return bits == sentinel;
}

static int execute(const float *a, const uint8_t *q, const uint8_t *w, float *out,
                   size_t m, size_t ldc, int f32, unsigned tile) {
    char value[8];
    if (tile) {
        snprintf(value, sizeof(value), "%u", tile);
        if (setenv("QWEN4_XE_PHASE2_TILE_ROWS", value, 1)) return -1;
    } else if (unsetenv("QWEN4_XE_PHASE2_TILE_ROWS")) return -1;
    size_t before = g_q8b_tiled_successes;
    int rc;
    if (ldc == N) {
        rc = f32 ? qwen4_xe_dense_q8_0_f32_coop(a, w, out, m, N, K, NULL, NULL)
                 : qwen4_xe_dense_q8_0_coop(q, w, out, m, N, K, NULL, NULL);
    } else {
        rc = f32 ? qwen4_xe_dense_q8_0_f32_ncol_coop(a, w, out, m, N, ldc, K, NULL, NULL)
                 : qwen4_xe_dense_q8_0_ncol_coop(q, w, out, m, N, ldc, K, NULL, NULL);
    }
    size_t expected = tile && m > tile ? 1u : 0u;
    if (rc || g_q8b_tiled_successes != before + expected) {
        fprintf(stderr, "FAIL dispatch m=%zu ldc=%zu f32=%d tile=%u rc=%d tiled_delta=%zu expected=%zu\n",
                m, ldc, f32, tile, rc, g_q8b_tiled_successes - before, expected);
        return -1;
    }
    return 0;
}

static int check_case(const float *a, const uint8_t *q, const uint8_t *w,
                      size_t m, unsigned tile, int f32, int ncol) {
    size_t ldc = N + (ncol ? 4u : 0u), count = m * ldc + 2u * GUARD;
    float *base = malloc(count * sizeof(*base));
    float *tiled = malloc(count * sizeof(*tiled));
    float *ref = malloc(m * N * sizeof(*ref));
    int rc = 1;
    if (!base || !tiled || !ref) goto done;
    fill_sentinel(base, count); fill_sentinel(tiled, count);
    if (matmul_q8_0_prequant_cpu(q, w, ref, m, N, K) ||
        execute(a, q, w, base + GUARD, m, ldc, f32, 0) ||
        execute(a, q, w, tiled + GUARD, m, ldc, f32, tile)) goto done;
    for (size_t i = 0; i < GUARD; ++i) {
        if (!is_sentinel(base + i) || !is_sentinel(tiled + i) ||
            !is_sentinel(base + GUARD + m * ldc + i) ||
            !is_sentinel(tiled + GUARD + m * ldc + i)) {
            fprintf(stderr, "FAIL outer guard m=%zu tile=%u\n", m, tile); goto done;
        }
    }
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < ldc; ++c) {
            const float *x = base + GUARD + r * ldc + c;
            const float *y = tiled + GUARD + r * ldc + c;
            if (c >= N) {
                if (!is_sentinel(x) || !is_sentinel(y)) {
                    fprintf(stderr, "FAIL suffix m=%zu tile=%u row=%zu col=%zu\n", m, tile, r, c); goto done;
                }
            } else {
                float expected = ref[r * N + c];
                float err = fabsf(*x - expected);
                uint32_t xb, yb;
                memcpy(&xb, x, sizeof(xb)); memcpy(&yb, y, sizeof(yb));
                if (!isfinite(*x) || !isfinite(*y) || !isfinite(expected) || !isfinite(err) ||
                    err > 3e-5f * (1.0f + fabsf(expected)) || xb != yb) {
                    fprintf(stderr, "FAIL m=%zu tile=%u f32=%d ncol=%d row=%zu col=%zu base=%08x tile=%08x ref=%g err=%g\n",
                            m, tile, f32, ncol, r, c, xb, yb, (double)expected, (double)err);
                    goto done;
                }
            }
        }
    }
    rc = 0;
done:
    free(base); free(tiled); free(ref);
    return rc;
}

int main(void) {
    static const unsigned tiles[] = {16, 32, 64, 128};
    const size_t max_m = 257, row_bytes = (K / 32u) * 34u;
    float *a = malloc(max_m * K * sizeof(*a));
    float *row = malloc(K * sizeof(*row));
    uint8_t *q = malloc(max_m * row_bytes), *weights = malloc(N * row_bytes);
    const uint8_t *arena = NULL;
    int rc = 1;
    if (!a || !row || !q || !weights) goto done;
    for (size_t r = 0; r < max_m; ++r) {
        for (size_t k = 0; k < K; ++k)
            a[r * K + k] = (float)((int)((r * 131u + k * 31u) % 257u) - 128) / 128.0f;
        q8_0_quant_row(a + r * K, q + r * row_bytes, K);
    }
    for (size_t r = 0; r < N; ++r) {
        for (size_t k = 0; k < K; ++k)
            row[k] = (float)((int)((r * 47u + k * 67u) % 251u) - 125) / 128.0f;
        q8_0_quant_row(row, weights + r * row_bytes, K);
    }
    if (qwen4_xe_enable() || qwen4_xe_setup_dense_spans(1, (const uint8_t *const[]){weights},
                                                         (const size_t[]){N * row_bytes}, &arena) || !arena) {
        fprintf(stderr, "FAIL Xe initialization or synthetic weight arena\n"); goto done;
    }
    for (size_t i = 0; i < sizeof(tiles) / sizeof(tiles[0]); ++i) {
        unsigned t = tiles[i];
        const size_t rows[] = {1, 3, 4, 5, t-1u, t, t+1u, 2u*t-1u, 2u*t, 2u*t+1u};
        for (size_t j = 0; j < sizeof(rows) / sizeof(rows[0]); ++j)
            for (int f32 = 0; f32 < 2; ++f32)
                for (int ncol = 0; ncol < 2; ++ncol)
                    if (check_case(a, q, arena, rows[j], t, f32, ncol)) goto done;
        printf("PASS tile=%u: baseline bitwise, CPU tolerance, guards and row tails\n", t);
    }
    rc = 0;
done:
    if (arena) qwen4_xe_release_moe_arenas();
    free(a); free(row); free(q); free(weights);
    return rc;
}
