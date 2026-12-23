#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "quant.h"
#include "xe_backend.h"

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
        check_projection(&set, "blk.3.attn_output.weight", offline);
    gguf_set_close(&set);
    return rc;
}
