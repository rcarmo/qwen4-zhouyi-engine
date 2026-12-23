/* Optional test-only GGML oracle; no GGML dependency in the engine. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "quant.h"
#include "quant_simd.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)
typedef void (*decode_fn)(const void *, float *, int64_t);
typedef void (*encode_fn)(const float *, void *, int64_t);
typedef void (*dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static int close_enough(float x, float y) {
    return isfinite(x) && isfinite(y) && fabsf(x - y) <= 3e-5f * (1.0f + fabsf(y));
}

static int check_tensor(const gguf_model_set *set, void *ggml, const char *name,
                        uint32_t type, const char *decode, const char *dot, size_t row) {
    enum { M = 3, N = 5, KMAX = 8192 };
    const gguf_file *file = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &file);
    CHECK(t && t->type == type && t->ndim >= 2 && t->dims[0] <= KMAX && row + N <= t->dims[1]);
    const size_t k = t->dims[0], br = ggml_weight_row_bytes(type, k);
    const uint8_t *base = gguf_tensor_ptr(file, t);
    CHECK(base && br);
    const uint8_t *w = base + row * br;
    if (type != GGML_T_BF16) CHECK(ggml_weight_row_bytes(type, k - 1) == 0);
    gguf_tensor_info bad = *t;
    bad.offset = UINT64_MAX;
    CHECK(gguf_tensor_ptr(file, &bad) == NULL);
    decode_fn deq = (decode_fn) dlsym(ggml, decode);
    CHECK(deq);
    float a[M * KMAX], ref[KMAX], got[KMAX];
    for (size_t r = 0; r < N; r++) {
        deq(w + r * br, ref, k);
        CHECK(ggml_dequant_row_f32(type, w + r * br, got, k) == 0);
        for (size_t j = 0; j < k; j++) CHECK(close_enough(got[j], ref[j]));
    }
    if (type == GGML_T_BF16) {
        uint16_t qa[KMAX];
        float c[N];
        encode_fn encode = (encode_fn) dlsym(ggml, "ggml_fp32_to_bf16_row");
        CHECK(encode);
        for (size_t j = 0; j < k; j++) a[j] = ((int)((j*31)%257)-128) / 113.f;
        encode(a, qa, k);
        deq(qa, got, k);
        CHECK(matmul_any_f32(a, w, type, c, 1, N, k) == 0);
        for (size_t n = 0; n < N; n++) {
            deq(w + n*br, ref, k);
            double sum = 0;
            for (size_t j = 0; j < k; j++) sum += (double)got[j]*ref[j];
            CHECK(close_enough(c[n], (float)sum));
        }
    }
    if (dot) {
        const int q8 = type == GGML_T_Q8_0;
        const size_t ar = q8 ? k / 32 * 34 : k / 256 * 292;
        _Alignas(16) uint8_t q[M * KMAX * 2], qref[M * KMAX * 2];
        encode_fn encode = (encode_fn) dlsym(ggml, q8 ? "quantize_row_q8_0_ref" : "quantize_row_q8_K_ref");
        dot_fn vec = (dot_fn) dlsym(ggml, dot);
        CHECK(encode && vec);
        for (size_t m = 0; m < M; m++) {
            for (size_t j = 0; j < k; j++) a[m*k+j] = ((int)((j*23+91*m)%255)-127) / 128.f;
            /* Exact half ties in Q8_K, and a zero sub-block (not a zero all-row). */
            if (!q8) {
                a[m*k] = 127.f;
                a[m*k+1] = -2.5f;
                a[m*k+2] = 3.5f;
                if (k >= 512) memset(a + m*k + 256, 0, 256*sizeof(float));
            }
            memset(qref + m*ar, 0, ar);
            encode(a + m*k, qref + m*ar, k);
            if (q8) q8_0_quant_row(a + m*k, q + m*ar, k);
            else q8k_quant_row(a + m*k, q + m*ar, k);
            /* GGML may choose negative zero for zero Q8_0 scale. */
            if (!q8) CHECK(memcmp(qref + m*ar, q + m*ar, ar) == 0);
        }
        float c[M*N], rev[M*N];
        CHECK(matmul_any_f32(a, w, type, c, M, N, k) == 0);
        const size_t idx[M] = {2, 0, 1};
        if (!q8) {
            CHECK(matmul_q8k_any_prequant(q, w, type, rev, SIZE_MAX, N, k) != 0);
            CHECK(matmul_q8k_any_indexed(q, idx, w, type, rev, M, N, k-1) != 0);
            CHECK(matmul_q8k_any_indexed(q, idx, w, type, rev, M, N, k) == 0);
        }
        for (size_t m = 0; m < M; m++) for (size_t n = 0; n < N; n++) {
            float oracle = 0;
            vec((int) k, &oracle, 0, w + n*br, 0, qref + m*ar, 0, 1);
            CHECK(close_enough(c[m*N+n], oracle));
            if (!q8) CHECK(close_enough(rev[m*N+n], c[idx[m]*N+n]));
        }
    }
    printf("PASS %s (%s), rows %zu..%zu, width %zu\n", name, ggml_type_name(type), row, row+N-1, k);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <libggml-cpu.so> <CIX shard 1> <shard 2> <shard 3>\n", argv[0]);
        return 2;
    }
#if defined(__x86_64__)
    const char *mode = qwen4_x86_get_kernels()->name;
    const char *requested = getenv("QWEN4_X86_SIMD");
    printf("CPU kernel dispatch: %s\n", mode);
    if (requested && strcmp(requested, "auto")) CHECK(strcmp(mode, requested) == 0);
#endif
    void *ggml = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!ggml) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    void (*init)(void) = (void (*)(void))dlsym(ggml, "ggml_cpu_init");
    CHECK(init); init();
    const char *paths[3] = {argv[2], argv[3], argv[4]};
    gguf_model_set set;
    CHECK(gguf_set_open(&set, paths, 3) == 0 && set.total_tensors == 882);
    CHECK(check_tensor(&set, ggml, "blk.36.ffn_gate_exps.weight", GGML_T_Q2_K, "dequantize_row_q2_K", "ggml_vec_dot_q2_K_q8_K_generic", 15) == 0);
    CHECK(check_tensor(&set, ggml, "blk.36.ffn_up_exps.weight", GGML_T_Q2_K, "dequantize_row_q2_K", "ggml_vec_dot_q2_K_q8_K_generic", 61) == 0);
    CHECK(check_tensor(&set, ggml, "blk.36.ffn_down_exps.weight", GGML_T_Q4_K, "dequantize_row_q4_K", "ggml_vec_dot_q4_K_q8_K_generic", 19) == 0);
    CHECK(check_tensor(&set, ggml, "blk.0.attn_qkv_gate.weight", GGML_T_Q8_0, "dequantize_row_q8_0", "ggml_vec_dot_q8_0_q8_0_generic", 63) == 0);
    CHECK(check_tensor(&set, ggml, "output.weight", GGML_T_Q8_0, "dequantize_row_q8_0", "ggml_vec_dot_q8_0_q8_0_generic", 248315) == 0);
    CHECK(check_tensor(&set, ggml, "blk.0.hc_ffn_down_inject.weight", GGML_T_BF16, "ggml_bf16_to_fp32_row", NULL, 7) == 0);
    CHECK(check_tensor(&set, ggml, "per_layer_token_embd.weight", GGML_T_IQ4_NL, "dequantize_row_iq4_nl", NULL, 1024) == 0);
    gguf_set_close(&set);
    dlclose(ggml);
    return 0;
}
