#pragma once
#include "xe_backend.h"

/* The NPU worker owns the leading rows. Vulkan owns [0, split) of the
 * remainder; the CPU callback runs on disjoint columns before the fence. */
typedef struct {
    const uint8_t *a, *w;
    float *out;
    size_t rows, cols, split;
} mali_tail_job;

static int mali_cpu_tail(void *arg) {
    mali_tail_job *j = arg;
    return matmul_q8_0_prequant_cols_cpu(j->a, j->w + j->split * 2176u,
                                         j->out + j->split, j->rows, j->cols - j->split,
                                         j->cols, QWEN4_N_EMBD);
}

static inline int gpu_try_input_tail(const gpu_input_panel *panel, const float *input,
                                     const uint8_t *aq, const uint8_t *w, float *out,
                                     size_t rows, size_t cols, int prefill) {
    if (!prefill || !panel->weights || !panel->columns || panel->columns >= cols ||
        rows < 64 || rows > 1344)
        return 1;
    int claimed = 0;
    uint8_t *tmp = NULL;
    if (!aq) {
        tmp = layers_acquire_tmp_ws(rows * 2176u, &claimed);
        if (!tmp) return 1;
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
        for (size_t r = 0; r < rows; ++r)
            q8_0_quant_row(input + r * QWEN4_N_EMBD, tmp + r * 2176u, QWEN4_N_EMBD);
        aq = tmp;
    }
    mali_tail_job job = {aq, w, out, rows, cols, panel->columns};
    int rc = qwen4_xe_dense_q8_0_ncol_coop(aq, panel->weights, out, rows, panel->columns,
                                            cols, QWEN4_N_EMBD, mali_cpu_tail, &job);
    if (!rc && getenv("QWEN4_MALI_VERIFY")) {
        const size_t n = rows * panel->columns;
        float *ref = malloc(n * sizeof(float));
        if (!ref || matmul_q8_0_prequant_cpu(aq, w, ref, rows, panel->columns, QWEN4_N_EMBD)) rc = -1;
        double err = 0, norm = 0;
        if (!rc) for (size_t i = 0; i < n; ++i) {
            double d = ref[i] - out[(i / panel->columns) * cols + i % panel->columns];
            err += d*d;
            norm += (double)ref[i] * ref[i];
        }
        double rel = sqrt(err / fmax(1e-30, norm));
        if (!(rel <= 1e-5)) rc = -1;
        fprintf(stderr, "mali: verified rows=%zu cols=%zu rel=%.4g rc=%d\n", rows, panel->columns, rel, rc);
        free(ref);
    }
    if (tmp) layers_release_tmp_ws(tmp, claimed);
    return rc; /* On failure the caller recomputes the entire tail on CPU. */
}
