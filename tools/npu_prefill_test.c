#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "npu_prefill.h"
#include "quant.h"
#include "zhouyi.h"

#define GU_ELEMS (2048u * 512u)
#define DN_ELEMS (512u * 2048u)
#define GU_BYTES ((GU_ELEMS / 256u) * 84u)
#define DN_BYTES ((DN_ELEMS / 256u) * 144u)

static void cpu_direct_moe(const float *input, const uint8_t *gate, const uint8_t *up,
                           const uint8_t *down, const int ids[8], const float weights[8],
                           float *out) {
    float *gw = malloc(GU_ELEMS * sizeof(float));
    float *uw = malloc(GU_ELEMS * sizeof(float));
    float *dw = malloc(DN_ELEMS * sizeof(float));
    float *go = malloc(512u * sizeof(float));
    float *uo = malloc(512u * sizeof(float));
    float *ac = malloc(512u * sizeof(float));
    float *eo = malloc(2048u * sizeof(float));
    memset(out, 0, 24u * 2048u * sizeof(float));
    if (!gw || !uw || !dw || !go || !uo || !ac || !eo) abort();
    for (int k = 0; k < 8; k++) {
        int e = ids[k];
        q2k_dequant_to_f32(gate + (size_t) e * GU_BYTES, 4096, gw);
        q2k_dequant_to_f32(up + (size_t) e * GU_BYTES, 4096, uw);
        q4k_dequant_to_f32(down + (size_t) e * DN_BYTES, 4096, dw);
        for (int r = 0; r < 24; r++) {
            matmul_f32(input + (size_t) r * 2048u, gw, go, 1, 512, 2048);
            matmul_f32(input + (size_t) r * 2048u, uw, uo, 1, 512, 2048);
            for (int i = 0; i < 512; i++) ac[i] = (go[i] / (1.0f + expf(-go[i]))) * uo[i];
            matmul_f32(ac, dw, eo, 1, 2048, 512);
            for (int d = 0; d < 2048; d++) out[(size_t) r * 2048u + d] += weights[k] * eo[d];
        }
    }
    free(gw); free(uw); free(dw); free(go); free(uo); free(ac); free(eo);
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
    if (layer_load_experts_set(&set, 0, &vg, &gs, &vu, &us, &vd, &ds) != 0) {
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
    float *want = malloc(24u * 2048u * sizeof(float));
    if (!selected || !selected_w || !input || !got || !want) abort();
    for (int r = 0; r < 24; r++) {
        for (int k = 0; k < 8; k++) {
            selected[r * 8 + k] = ids[k]; selected_w[r * 8 + k] = route_w[k];
        }
        for (int d = 0; d < 2048; d++) input[(size_t) r * 2048u + d] = sinf((float) (r * 97 + d) * 0.013f);
    }

    if (prefill_run_routed_moe(&p, input, 24, selected, selected_w,
                              (const uint8_t *) vg, (const uint8_t *) vu,
                              (const uint8_t *) vd, got) != 0) {
        fprintf(stderr, "NPU routed prefill failed: %s\n", strerror(errno));
        free(selected); free(selected_w); free(input); free(got); free(want);
        prefill_cleanup(&p); zhouyi_close(&dev); gguf_set_close(&set); return 1;
    }
    cpu_direct_moe(input, (const uint8_t *) vg, (const uint8_t *) vu,
                   (const uint8_t *) vd, ids, route_w, want);
    double err2 = 0.0, ref2 = 0.0, maxe = 0.0;
    for (size_t i = 0; i < 24u * 2048u; i++) {
        double d = (double) got[i] - want[i]; err2 += d*d; ref2 += (double) want[i] * want[i];
        if (fabs(d) > maxe) maxe = fabs(d);
    }
    double nrmse = sqrt(err2 / ref2);
    printf("NPU mixed Q2_K gate/up + Q4_K down: jobs gate=%llu up=%llu down=%llu; nrmse_fp32=%.6g maxabs=%.6g\n",
           (unsigned long long) p.completed_gate_jobs, (unsigned long long) p.completed_up_jobs,
           (unsigned long long) p.completed_down_jobs, nrmse, maxe);
    int rc = isfinite(nrmse) && nrmse <= 0.01 ? 0 : 1;

    free(selected); free(selected_w); free(input); free(got); free(want);
    prefill_cleanup(&p);
    if (zhouyi_close(&dev) != 0) rc = 1;
    gguf_set_close(&set);
    return rc;
}
