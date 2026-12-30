/* Model-free dense QSA diagnostic only. Count calls at the private CPU
 * boundary; leave the production selector and both dot implementations intact. */
#define _GNU_SOURCE
#include "layers.h"
#include "hw_caps.h"
#include "npu.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
static float silu_f32(float);
static float sigmoid_f32(float);
#include "cpu_layers.h"

static int single_calls, grouped_calls;
static float single_dot(const float *q, const uint16_t *k, float (*convert)(uint16_t)) {
    __atomic_fetch_add(&single_calls, 1, __ATOMIC_RELAXED);
    return cpu_qsa_dot_256_f16(q, k, convert);
}
static void grouped_dot(const float *q, const uint16_t *k, float scale, float out[8],
                        float (*convert)(uint16_t)) {
    __atomic_fetch_add(&grouped_calls, 1, __ATOMIC_RELAXED);
    cpu_qsa_dot8_256_f16(q, k, scale, out, convert);
}
/* Dot counts alone cannot distinguish a short row sent through the
 * grouped fallback: that path calls dot1 but still accumulates V in eights. */
static int single_v, grouped_v;
static void count_single_v(double *acc, const uint16_t *v, double weight, float (*convert)(uint16_t)) {
    __atomic_fetch_add(&single_v, 1, __ATOMIC_RELAXED);
    cpu_qsa_acc1_v_f64(acc, v, weight, convert);
}
static void count_grouped_v(const uint16_t *v, const int *sel, int n, int kh, const float *scores,
                            size_t stride, const float *inv, double acc[8][256], float (*convert)(uint16_t)) {
    __atomic_fetch_add(&grouped_v, 1, __ATOMIC_RELAXED);
    cpu_qsa_acc8_v_f64(v, sel, n, kh, scores, stride, inv, acc, convert);
}
#undef cpu_qsa_acc1_v_f64
#undef cpu_qsa_acc8_v_f64
#define cpu_qsa_acc1_v_f64 count_single_v
#define cpu_qsa_acc8_v_f64 count_grouped_v
#undef cpu_qsa_dot_256_f16
#undef cpu_qsa_dot8_256_f16
#define cpu_qsa_dot_256_f16 single_dot
#define cpu_qsa_dot8_256_f16 grouped_dot
#include "layers.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "QSA boundary failed at line %d\n", __LINE__); return 1; } } while (0)
enum { ROWS = 3, CAP = 66, Q = 8192, IQ = 512, KV = 512, OUT = 4096 };
/* Only the dense <=66-key case is supported. Selection is the entire causal
 * prefix; no index pools, top-k ranking, RoPE or projections are replayed. */
typedef struct {
    float q[ROWS*Q], iq[ROWS*IQ];
    uint16_t k[CAP*KV], v[CAP*KV];
} inputs;
typedef struct { float flat[ROWS*OUT]; } outputs;

static void seed(inputs *in) {
    for (int t = 0; t < ROWS; t++) {
        for (int h = 0; h < 16; h++) {
            float *q = in->q + t*Q + 512*h;
            /* On AVX2, single-dot combines terms 0 and 16 before term 8.
             * Grouped-dot adds term 8 (a half-ULP) before cancellation. */
            q[0] = 16; q[8] = 0x1p-20f; q[16] = -16;
            q[256] = (float)(t - h%3) * .125f;
        }
    }
    for (int kh = 0; kh < 2; kh++) {
        uint16_t *k = in->k + kh*256;
        k[0] = k[8] = k[16] = q4k_f32_to_f16(16);
        for (int d = 0; d < 256; d++) {
            int j = kh*256+d;
            in->v[j] = q4k_f32_to_f16((d+kh)%2 ? 1 : -1);
            /* Distinct primary and sibling values expose incorrect tree KV. */
            in->v[63*KV+j] = q4k_f32_to_f16(-.5f);
            in->v[64*KV+j] = q4k_f32_to_f16(.5f);
        }
    }
}

static int mix(inputs *in, int offset, int rows, int tree, float *out, int align, int prefill) {
    CHECK(rows >= 1 && rows <= ROWS && offset >= 0 && offset+rows <= CAP);
    CHECK(!tree || rows == 3);
    attention_ctx ctx = { .indexer_kpool=4, .indexer_top_k=2048, .indexer_heads=4,
        .indexer_dim=128, .scratch_qfull=in->q, .scratch_iq=in->iq, .scratch_attnflat=out };
    qwen4_attention_state st = { .capacity=CAP, .n_tokens=offset, .max_touched=offset+rows,
                                 .k=in->k, .v=in->v };
    single_calls = grouped_calls = single_v = grouped_v = 0;
    CHECK(attention_mix(&ctx, &st, offset, rows, tree, prefill) == 0);
    int singles = 0, grouped = 0, groups = 0;
    for (int t = 0; t < rows; t++) {
        int keys = offset+1+((tree && t==2) ? 1 : t);
        if ((align && !prefill ? keys : offset+1) < 64) singles += 16*keys;
        else { grouped += 2*keys; groups += 2; }
    }
    CHECK(single_calls == singles && single_v == singles);
    CHECK(grouped_calls == grouped && grouped_v == groups);
    return 0;
}

/* Independent double reference, including softmax, FP16 values and gate.
 * For the sibling, address its physical slot directly, not the serial copy. */
static int close_to_reference(const inputs *src, const float *out, int offset, int t, int tree) {
    const int n = offset+1+((tree && t==2) ? 1 : t);
    for (int h = 0; h < 16; h++) {
        const float *q = src->q + t*Q + h*512;
        double den = 0, acc[256] = {0};
        for (int j = 0; j < n; j++) {
            int slot = tree && t==2 && j==n-1 ? offset+2 : j;
            const uint16_t *k = src->k + slot*KV + (h/8)*256;
            const uint16_t *v = src->v + slot*KV + (h/8)*256;
            double dot = 0;
            for (int d = 0; d < 256; d++) dot += (double)q[d]*q4k_f16_to_f32(k[d]);
            double w = exp(dot/16.0);
            den += w;
            for (int d = 0; d < 256; d++) acc[d] += w*q4k_f16_to_f32(v[d]);
        }
        for (int d = 0; d < 256; d++) {
            double ref = acc[d]/den/(1.0+exp(-(double)q[256+d]));
            if (!(fabs(out[h*256+d]-ref) < 3e-5)) return 0;
        }
    }
    return 1;
}

/* The replay receives a frozen copy, never the observed context. Each serial
 * row gets a new causal KV image; neither sibling inherits the other. */
static int replay(const inputs *src, int offset, int rows, int tree,
                  outputs *batch, outputs *serial, int align) {
    inputs *copy = malloc(sizeof(*copy));
    CHECK(copy && batch != serial);
    memcpy(copy, src, sizeof(*copy));
    CHECK(!mix(copy, offset, rows, tree, batch->flat, align, 0));
    CHECK(!memcmp(copy, src, sizeof(*copy)));
    free(copy);
    for (int t = 0; t < rows; t++) {
        int pos = offset+((tree && t==2) ? 1 : t);
        inputs *one = calloc(1, sizeof(*one));
        CHECK(one);
        memcpy(one->q, src->q + t*Q, Q*sizeof(float));
        memcpy(one->iq, src->iq + t*IQ, IQ*sizeof(float));
        memcpy(one->k, src->k, pos*KV*sizeof(uint16_t));
        memcpy(one->v, src->v, pos*KV*sizeof(uint16_t));
        memcpy(one->k + pos*KV, src->k + (offset+t)*KV, KV*sizeof(uint16_t));
        memcpy(one->v + pos*KV, src->v + (offset+t)*KV, KV*sizeof(uint16_t));
        CHECK(!mix(one, pos, 1, 0, serial->flat + t*OUT, align, 0));
        free(one);
    }
    return 0;
}

static int boundary(int offset, int rows, int tree, int cancel, int align) {
    inputs *observed = calloc(1, sizeof(*observed)), *frozen = malloc(sizeof(*frozen));
    outputs original = {0}, batch = {0}, serial = {0};
    CHECK(observed && frozen);
    seed(observed);
    if (!cancel) { /* Exact control: remove the half-ULP term, keep dispatch. */
        for (int h = 0; h < ROWS*16; h++) observed->q[512*h+8] = 0;
    }
    CHECK(!mix(observed, offset, rows, tree, original.flat, align, 0));
    memcpy(frozen, observed, sizeof(*frozen));
    CHECK(!replay(frozen, offset, rows, tree, &batch, &serial, align));
    CHECK(!memcmp(observed, frozen, sizeof(*frozen)) && !memcmp(&batch, &original, sizeof(batch)));
    float dot8[8];
    float dot = single_dot(frozen->q, frozen->k, f16_to_f32_fast)/16;
    grouped_dot(frozen->q, frozen->k, 1.0f/16, dot8, f16_to_f32_fast);
#ifdef LAYERS_AVX2
    if (qwen4_x86_get_kernels()->has_f16c) CHECK(dot == (cancel ? 0x1p-20f : 0) && dot8[0] == 0);
#endif
    for (int t = 0; t < rows; t++) {
        int n = offset+1+((tree && t==2) ? 1 : t);
        const float *a = batch.flat + t*OUT, *b = serial.flat + t*OUT;
        int equal = !memcmp(a, b, OUT*sizeof(float));
        CHECK(close_to_reference(frozen, a, offset, t, tree));
        CHECK(close_to_reference(frozen, b, offset, t, tree));
        CHECK(equal == !(!align && offset+1 < 64 && n >= 64 && dot != dot8[0]));
        printf("QSA synthetic align=%d cancellation=%d offset=%d tree=%d row=%d keys=%d equal=%d\n",
               align, cancel, offset, tree, t, n, equal);
    }
    if (tree) {
        /* Deliberately alias the second sibling's KV to the first, without
         * changing its Q/gate or the number of keys. */
        inputs *bad = malloc(sizeof(*bad));
        CHECK(bad);
        memcpy(bad, frozen, sizeof(*bad));
        memcpy(bad->v + 64*KV, frozen->v + 63*KV, KV*sizeof(uint16_t));
        CHECK(!close_to_reference(bad, serial.flat + 2*OUT, offset, 2, tree));
        free(bad);
    }
    serial.flat[2*OUT-1] += .125f;
    CHECK(!close_to_reference(frozen, serial.flat + OUT, offset, 1, tree));
    CHECK(!memcmp(observed, frozen, sizeof(*frozen)) && !memcmp(&batch, &original, sizeof(batch)));
    free(frozen); free(observed);
    return 0;
}

int main(void) {
#ifdef LAYERS_AVX2
    printf("QSA synthetic dispatch=%s f16c=%d\n", qwen4_x86_get_kernels()->name,
           qwen4_x86_get_kernels()->has_f16c);
#endif
    CHECK(!unsetenv("QWEN4_QSA_ALIGN_64"));
    for (int align = 0; align < 2; align++) {
        if (align) CHECK(!setenv("QWEN4_QSA_ALIGN_64", "1", 1));
        CHECK(!boundary(60, 3, 0, 1, align)); /* all short */
        CHECK(!boundary(61, 3, 0, 1, align)); /* two short, one grouped */
        CHECK(!boundary(62, 2, 0, 1, align));
        CHECK(!boundary(62, 3, 0, 1, align));
        CHECK(!boundary(62, 3, 1, 1, align));
        CHECK(!boundary(62, 3, 0, 0, align)); /* exact dots */
        CHECK(!boundary(63, 3, 0, 1, align)); /* all grouped */
    }
    /* Even with the switch enabled, short prefill must stay on the old path. */
    inputs *in = calloc(1, sizeof(*in));
    outputs prefill, disabled;
    CHECK(in);
    seed(in);
    CHECK(!mix(in, 62, 3, 0, prefill.flat, 1, 1));
    CHECK(!setenv("QWEN4_QSA_ALIGN_64", "0", 1));
    CHECK(!mix(in, 62, 3, 0, disabled.flat, 0, 0));
    CHECK(!memcmp(&prefill, &disabled, sizeof(prefill)));
    free(in);
    CHECK(!setenv("QWEN4_QSA_ALIGN_64", "yes", 1));
    CHECK(!boundary(62, 3, 1, 1, 0)); /* only literal 1 opts in */
    puts("PASS: QSA 63/64 off/on dot and V dispatch, serial parity, prefill, tolerance and negatives");
    return 0;
}
