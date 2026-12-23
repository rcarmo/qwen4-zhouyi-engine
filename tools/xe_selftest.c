#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gguf.h"
#include "quant.h"
#include "xe_backend.h"

static double st_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static int check_batch_arena(const gguf_model_set *set, const char *name, size_t m) {
    const gguf_file *file = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &file);
    if (!t || t->ndim != 2 || t->type != GGML_T_Q8_0 || t->dims[0] > 8192 || t->dims[1] > 16384) return 1;
    const uint8_t *w_src = gguf_tensor_ptr(file, t);
    const size_t n = (size_t) t->dims[1], k = (size_t) t->dims[0];
    const size_t q8_row = (k / 32u) * 34u;
    const size_t w_bytes = n * q8_row;
    const uint8_t *srcs[1] = { w_src };
    const size_t   lens[1] = { w_bytes };
    const uint8_t *w_arena = NULL;
    if (!w_src || qwen4_xe_setup_dense_spans(1u, srcs, lens, &w_arena) != 0 || !w_arena) return 1;

    float   *a   = malloc(m * k * sizeof(float));
    uint8_t *q   = malloc(m * q8_row);
    float   *got = malloc(m * n * sizeof(float));
    float   *ref = malloc(m * n * sizeof(float));
    int rc = 1;
    if (!a || !q || !got || !ref) goto done;

    for (size_t r = 0; r < m; r++) {
        for (size_t j = 0; j < k; j++) {
            a[r * k + j] = ((int)(((r * 131u + j * 31u) % 257u)) - 128) / 128.0f;
        }
        q8_0_quant_row(a + r * k, q + r * q8_row, k);
    }

    /* Warmup */
    if (qwen4_xe_dense_q8_0_coop(q, w_arena, got, m, n, k, NULL, NULL) != 0) goto done;

    double t0 = st_now_ms();
    if (qwen4_xe_dense_q8_0_coop(q, w_arena, got, m, n, k, NULL, NULL) != 0) goto done;
    double xe_ms = st_now_ms() - t0;

    t0 = st_now_ms();
    if (matmul_q8_0_prequant_cpu(q, w_arena, ref, m, n, k) != 0) goto done;
    double cpu_ms = st_now_ms() - t0;

    float max_abs = 0.0f;
    for (size_t i = 0; i < m * n; i++) {
        float err = fabsf(got[i] - ref[i]);
        if (!isfinite(err) || err > 3e-5f * (1.0f + fabsf(ref[i]))) goto done;
        if (err > max_abs) max_abs = err;
    }
    printf("PASS batch %s [M=%zu, N=%zu, K=%zu] max_abs=%g xe=%.2fms cpu=%.2fms (%.2fx)\n",
           name, m, n, k, (double) max_abs, xe_ms, cpu_ms, cpu_ms / (xe_ms > 0.0 ? xe_ms : 1e-6));
    rc = 0;
done:
    free(a); free(q); free(got); free(ref);
    qwen4_xe_release_moe_arenas();
    return rc;
}

static int check_projection(const gguf_model_set *set, const char *name, int offline) {
    const gguf_file *file = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &file);
    if (!t || t->ndim != 2 || t->type != GGML_T_Q8_0 || t->dims[0] > 8192 || t->dims[1] > 16384) return 1;
    const uint8_t *w = gguf_tensor_ptr(file, t);
    const size_t n = t->dims[1], k = t->dims[0];
    float a[8192], got[16384], ref[16384];
    uint8_t q[8192/32*34];
    if (!w) return 1;
    for (size_t j = 0; j < k; j++) a[j] = ((int)((j*31)%257)-128) / 128.f;
    q8_0_quant_row(a, q, k);
    int rc = offline ? matmul_q8_0_prequant(q, w, got, 1, n, k) :
                       qwen4_xe_global_q8_0_prequant(q, w, got, 1, n, k);
    if (rc != 0 || matmul_q8_0_prequant_cpu(q, w, ref, 1, n, k) != 0) {
        fprintf(stderr, "xe: %s dispatch did not complete (%d)\n", name, rc);
        return 1;
    }
    if (offline && memcmp(got, ref, n*sizeof(float))) return 1;
    float max_abs = 0;
    for (size_t j = 0; j < n; j++) {
        float err = fabsf(got[j] - ref[j]);
        if (!isfinite(err) || err > 3e-5f*(1+fabsf(ref[j]))) return 1;
        max_abs = fmaxf(max_abs, err);
    }
    printf("PASS %s [%zux%zu] offset=%llu max_abs=%g (%s)\n", name, n, k,
           (unsigned long long)(file->data_offset+t->offset), (double)max_abs,
           offline ? "CPU fallback" : "Vulkan host import");
    return 0;
}

int main(int argc, char **argv) {
    int offline = argc == 5 && !strcmp(argv[1], "--fallback");
    if ((!offline && argc != 4) || qwen4_xe_enable() != 0) return 2;
    int first = 1 + offline;
    const char *paths[3] = {argv[first], argv[first+1], argv[first+2]};
    gguf_model_set set;
    if (gguf_set_open(&set, paths, 3) != 0) return 2;
    int rc = set.total_tensors != 882 ||
        check_projection(&set, "blk.0.attn_qkv_gate.weight", offline) ||
        check_projection(&set, "blk.0.ssm_out.weight", offline) ||
        check_projection(&set, "blk.3.attn_output.weight", offline) ||
        (!offline && (
            check_batch_arena(&set, "blk.0.attn_qkv_gate.weight", 256u) ||
            check_batch_arena(&set, "blk.0.ssm_out.weight", 256u) ||
            check_batch_arena(&set, "blk.3.attn_q.weight", 256u) ||
            check_batch_arena(&set, "blk.0.hc_attn_down_inject.weight", 256u)
        ));
    gguf_set_close(&set);
    return rc;
}
