#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gguf.h"
#include "npu_prefill.h"
#include "quant.h"
#include "zhouyi.h"

#define GU_ELEMS (2048u * 512u)
#define DN_ELEMS (512u * 2048u)
#define GU_BYTES ((GU_ELEMS / 256u) * 84u)
#define DN_BYTES ((DN_ELEMS / 256u) * 144u)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static void cpu_direct_moe(const float *input,
                           const float *all_gw, const float *all_uw, const float *all_dw,
                           const int ids[8], const float weights[8], float *out) {
    float *gw = NULL, *uw = NULL, *dw = NULL;
    float *go = malloc(512u * sizeof(float));
    float *uo = malloc(512u * sizeof(float));
    float *ac = malloc(512u * sizeof(float));
    float *eo = malloc(2048u * sizeof(float));
    memset(out, 0, 24u * 2048u * sizeof(float));
    (void) ids;
    if (!go || !uo || !ac || !eo) abort();
    for (int k = 0; k < 8; k++) {
        gw = (float *) all_gw + (size_t) k * GU_ELEMS;
        uw = (float *) all_uw + (size_t) k * GU_ELEMS;
        dw = (float *) all_dw + (size_t) k * DN_ELEMS;
        for (int r = 0; r < 24; r++) {
            matmul_f32(input + (size_t) r * 2048u, gw, go, 1, 512, 2048);
            matmul_f32(input + (size_t) r * 2048u, uw, uo, 1, 512, 2048);
            for (int i = 0; i < 512; i++) ac[i] = (go[i] / (1.0f + expf(-go[i]))) * uo[i];
            matmul_f32(ac, dw, eo, 1, 2048, 512);
            for (int d = 0; d < 2048; d++) out[(size_t) r * 2048u + d] += weights[k] * eo[d];
        }
    }
    free(go); free(uo); free(ac); free(eo);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <shard1> <shard2> <shard3>\n", argv[0]);
        return 2;
    }
    const char *paths[3] = {argv[1], argv[2], argv[3]};
    gguf_model_set set;
    if (gguf_set_open(&set, paths, 3) != 0) return 1;

    const void *vg = NULL, *vu = NULL, *vd = NULL;
    size_t gs = 0, us = 0, ds = 0;
    uint32_t gt, ut, dt;
    if (layer_load_experts_set_ex(&set, 0, &vg, &gs, &gt, &vu, &us, &ut, &vd, &ds, &dt) != 0 ||
        gt != GGML_T_Q2_K || ut != GGML_T_Q2_K || dt != GGML_T_Q4_K) {
        fprintf(stderr, "hw-prefill requires Q2_K/Q2_K/Q4_K routed experts\n");
        gguf_set_close(&set); return 1;
    }

    zhouyi_dev dev;
    if (zhouyi_open(&dev, "/dev/aipu") != 0) {
        fprintf(stderr, "open /dev/aipu: %s\n", strerror(errno));
        gguf_set_close(&set); return 1;
    }
    prefill_ctx p;
    if (prefill_init(&p, &dev, 0, "assets/q4m_24x512x2048") != 0) {
        fprintf(stderr, "prefill_init: %s\n", strerror(errno));
        zhouyi_close(&dev); gguf_set_close(&set); return 1;
    }

    int ids[8] = {0, 7, 14, 21, 1, 2, 3, 4};
    float route_w[8];
    for (int k = 0; k < 8; k++) route_w[k] = 0.125f;
    int *selected = malloc(24u * 8u * sizeof(int));
    float *selected_w = malloc(24u * 8u * sizeof(float));
    float *input = malloc(24u * 2048u * sizeof(float));
    float *got = malloc(24u * 2048u * sizeof(float));
    float *got_warm = malloc(24u * 2048u * sizeof(float));
    float *want = malloc(24u * 2048u * sizeof(float));
    if (!selected || !selected_w || !input || !got || !got_warm || !want) abort();
    for (int r = 0; r < 24; r++) {
        for (int k = 0; k < 8; k++) {
            selected[r * 8 + k] = ids[k]; selected_w[r * 8 + k] = route_w[k];
        }
        for (int d = 0; d < 2048; d++) input[(size_t) r * 2048u + d] = sinf((float) (r * 97 + d) * 0.013f);
    }

    float *all_gw = malloc(8u * GU_ELEMS * sizeof(float));
    float *all_uw = malloc(8u * GU_ELEMS * sizeof(float));
    float *all_dw = malloc(8u * DN_ELEMS * sizeof(float));
    if (!all_gw || !all_uw || !all_dw) abort();
    for (int k = 0; k < 8; k++) {
        int e = ids[k];
        q2k_dequant_to_f32((const uint8_t *) vg + (size_t) e * GU_BYTES, 4096,
                           all_gw + (size_t) k * GU_ELEMS);
        q2k_dequant_to_f32((const uint8_t *) vu + (size_t) e * GU_BYTES, 4096,
                           all_uw + (size_t) k * GU_ELEMS);
        q4k_dequant_to_f32((const uint8_t *) vd + (size_t) e * DN_BYTES, 4096,
                           all_dw + (size_t) k * DN_ELEMS);
    }

    double npu_t0 = now_ms();
    if (prefill_run_routed_moe(&p, input, 24, selected, selected_w,
                              (const uint8_t *) vg, (const uint8_t *) vu,
                              (const uint8_t *) vd, got) != 0) {
        fprintf(stderr, "NPU routed prefill failed: %s\n", strerror(errno));
        free(selected); free(selected_w); free(input); free(got); free(want);
        prefill_cleanup(&p); zhouyi_close(&dev); gguf_set_close(&set); return 1;
    }
    double npu_ms = now_ms() - npu_t0;
    double warm_t0 = now_ms();
    if (prefill_run_routed_moe(&p, input, 24, selected, selected_w,
                              (const uint8_t *) vg, (const uint8_t *) vu,
                              (const uint8_t *) vd, got_warm) != 0) {
        fprintf(stderr, "warm NPU routed prefill failed: %s\n", strerror(errno));
        return 1;
    }
    double npu_warm_ms = now_ms() - warm_t0;
    double cpu_t0 = now_ms();
    cpu_direct_moe(input, all_gw, all_uw, all_dw, ids, route_w, want);
    double cpu_ms = now_ms() - cpu_t0;
    double err2 = 0.0, ref2 = 0.0, maxe = 0.0;
    for (size_t i = 0; i < 24u * 2048u; i++) {
        double d = (double) got[i] - want[i]; err2 += d*d; ref2 += (double) want[i] * want[i];
        if (fabs(d) > maxe) maxe = fabs(d);
    }
    double nrmse = sqrt(err2 / ref2);
    printf("NPU mixed Q2_K gate/up + Q4_K down: jobs gate=%llu up=%llu down=%llu; nrmse_fp32=%.6g maxabs=%.6g; wall_cold=%.3fms wall_warm=%.3fms cpu_ref=%.3fms\n",
           (unsigned long long) p.completed_gate_jobs, (unsigned long long) p.completed_up_jobs,
           (unsigned long long) p.completed_down_jobs, nrmse, maxe, npu_ms, npu_warm_ms, cpu_ms);
    int warm_ok = 1;
    for (size_t i = 0; i < 24u * 2048u; i++) if (got[i] != got_warm[i]) { warm_ok = 0; break; }
    int rc = isfinite(nrmse) && nrmse <= 0.01 && warm_ok ? 0 : 1;
    if (!warm_ok) fprintf(stderr, "cold/warm NPU outputs differ\n");

    free(selected); free(selected_w); free(input); free(got); free(got_warm); free(want);
    free(all_gw); free(all_uw); free(all_dw);
    prefill_cleanup(&p);
    if (zhouyi_close(&dev) != 0) rc = 1;
    gguf_set_close(&set);
    return rc;
}
