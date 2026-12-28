/* Offline-only tests of the exact private Q8 cooperative partition code.
 * Include quant.c so synthetic topologies never change runtime configuration. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include "quant.c"

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; \
} } while (0)

static int test_pure(void) {
    CHECK(q8_coop_weight(NULL) == 0);
    CHECK(q8_coop_weight("") == 0);
    CHECK(q8_coop_weight("099") == 0);
    CHECK(q8_coop_weight("100") == 100);
    CHECK(q8_coop_weight("240") == 240);
    CHECK(q8_coop_weight("800") == 800);
    CHECK(q8_coop_weight("801") == 0);
    CHECK(q8_coop_weight("0240") == 0);
    CHECK(q8_coop_weight("240x") == 0);
    CHECK(q8_coop_weight(" 240") == 0);
    CHECK(q8_coop_weight("-100") == 0);
    CHECK(q8_coop_eligible(8, 8192, 2048, 512));
    CHECK(q8_coop_eligible(9, 12288, 2048, 513));
    CHECK(!q8_coop_eligible(7, 8192, 2048, 512));
    CHECK(!q8_coop_eligible(8, 8192, 2048, 511));
    CHECK(!q8_coop_eligible(512, 8192, 2048, 512));
    CHECK(!q8_coop_eligible(8, 8191, 2048, 512));
    CHECK(!q8_coop_eligible(8, 8192, 4096, 512));

    pthread_once(&g_omp_w_once, init_omp_weights);
    /* NULL weights, team mismatch and invalid tids preserve the ordinary policy. */
    {
        uint32_t cum[] = {0, 350, 450, 800};
        g_omp_n_cpus = 3;
        for (int nth = 1; nth <= 4; ++nth) {
            for (int tid = -1; tid <= nth; ++tid) {
                size_t a, b, x, y;
                qwen4_omp_range(101, tid, nth, &a, &b);
                q8_coop_range(NULL, 101, tid, nth, &x, &y);
                CHECK(a == x && b == y);
                if (nth != 3 || tid < 0 || tid >= nth || nth <= 1) {
                    q8_coop_range(cum, 101, tid, nth, &x, &y);
                    CHECK(a == x && b == y);
                }
            }
        }
    }
    /* Exhaust contiguous partitions for varied team sizes and interleaved types. */
    for (int nth = 2; nth <= 16; ++nth) {
        uint32_t cum[17] = {0};
        for (int order = 0; order < 3; ++order) {
            for (int i = 0; i < nth; ++i)
                cum[i + 1] = cum[i] + (order == 0 ? 100u : ((i + order) % 3 ? 100u : 350u));
            g_omp_n_cpus = nth;
            for (size_t total = 0; total <= 257; ++total) {
                size_t prev = 0;
                for (int tid = 0; tid < nth; ++tid) {
                    size_t beg = 9999, end = 9999;
                    q8_coop_range(cum, total, tid, nth, &beg, &end);
                    CHECK(beg == prev && beg <= end && end <= total);
                    CHECK(beg == total * cum[tid] / cum[nth]);
                    CHECK(end == total * cum[tid + 1] / cum[nth]);
                    prev = end;
                }
                CHECK(prev == total);
            }
        }
    }
    return 0;
}

static int test_matrix(size_t m, size_t n, size_t k, size_t full_m) {
    size_t rb = (k / 32u) * 34u, cells = m * n, guard = 16;
    uint8_t *a = malloc(m * rb), *b = malloc(n * rb);
    float *row = malloc(k * sizeof(float));
    float *old = malloc((cells + 2 * guard) * sizeof(float));
    float *got = malloc((cells + 2 * guard) * sizeof(float));
    CHECK(a && b && row && old && got);
    for (size_t r = 0; r < m; ++r) {
        for (size_t i = 0; i < k; ++i) row[i] = (float)((int)((r * 31 + i * 7) % 251) - 125) / 128.0f;
        q8_0_quant_row(row, a + r * rb, k);
    }
    for (size_t r = 0; r < n; ++r) {
        for (size_t i = 0; i < k; ++i) row[i] = (float)((int)((r * 37 + i * 13) % 257) - 128) / 128.0f;
        q8_0_quant_row(row, b + r * rb, k);
    }
    memset(old, 0xa5, (cells + 2 * guard) * sizeof(float));
    memset(got, 0xa5, (cells + 2 * guard) * sizeof(float));
    CHECK(matmul_q8_0_prequant_cpu(a, b, old + guard, m, n, k) == 0);
    CHECK(matmul_q8_0_prequant_coop_cpu(a, b, got + guard, m, n, k, full_m) == 0);
    CHECK(memcmp(old, got, (cells + 2 * guard) * sizeof(float)) == 0);
    for (size_t i = 0; i < guard * sizeof(float); ++i) {
        CHECK(((unsigned char *)got)[i] == 0xa5);
        CHECK(((unsigned char *)(got + guard + cells))[i] == 0xa5);
    }
    for (size_t i = 0; i < cells; ++i) CHECK(isfinite(got[guard + i]));
    free(a); free(b); free(row); free(old); free(got);
    return 0;
}

static int test_child(int nth, int topology) {
    /* Explicitly synthesize topology before the once-only cooperative setup. */
    pthread_once(&g_omp_w_once, init_omp_weights);
    g_omp_n_cpus = nth;
    g_omp_hetero = topology != 0;
    g_omp_cum_w[0] = 0;
    for (int i = 0; i < nth; ++i) {
        g_omp_is_perf[i] = topology ? (i % 2 == 0) : 1;
        g_omp_cum_w[i + 1] = g_omp_cum_w[i] + 100u;
    }
    CHECK(setenv("QWEN4_XE_Q8_PE_WEIGHT", "350", 1) == 0);
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(nth);
    int actual_nth = 0;
#pragma omp parallel
    {
#pragma omp single
        actual_nth = omp_get_num_threads();
    }
    CHECK(actual_nth == nth);
#endif
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (!xk->q8_pack8 || !xk->q8_pack8x8 || !xk->q8_pack8x4 || !xk->q8_mx4 || !xk->q8_prep)
        fprintf(stderr, "NOTE packed Q8 kernels unavailable; matrix parity covers fallback, not weighted branch\n");
    const uint32_t *cum = q8_coop_weights();
    if (topology && nth > 1) {
        CHECK(cum != NULL);
        for (int i = 0; i < nth; ++i)
            CHECK(cum[i + 1] - cum[i] == (g_omp_is_perf[i] ? 350u : 100u));
    }
    CHECK(test_matrix(9, 8192, 2048, 512) == 0);
    CHECK(test_matrix(8, 12288, 2048, 512) == 0);
    /* Unscoped odd output sizes exercise quad/octet and scalar column tails. */
    CHECK(test_matrix(7, 8192, 2048, 512) == 0);
    CHECK(test_matrix(9, 8192, 2048, 511) == 0);
    CHECK(test_matrix(9, 65, 2048, 512) == 0);
    CHECK(test_matrix(9, 69, 2048, 512) == 0);
    CHECK(test_matrix(9, 64, 4096, 512) == 0);
    CHECK(test_matrix(9, 64, 2048, 511) == 0);
    return 0;
}

int main(void) {
    CHECK(test_pure() == 0);
    const struct { int nth, topology; } cases[] = {{1, 0}, {3, 1}, {4, 1}, {4, 0}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        pid_t pid = fork();
        CHECK(pid >= 0);
        if (!pid) _exit(test_child(cases[i].nth, cases[i].topology));
        int status;
        CHECK(waitpid(pid, &status, 0) == pid);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    puts("PASS offline scoped Xe Q8 partition and bitwise matrix parity");
    return 0;
}
