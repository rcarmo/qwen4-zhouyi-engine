/* Private x86_64 implementation; included by the shared module. */
#pragma once

static inline int cpu_try_f32(const float *A, const float *B, float *C, size_t M, size_t N, size_t K) {
    qwen4_f32_mm_fn f32_fn = qwen4_x86_get_kernels()->f32_mm;
    if (f32_fn) return f32_fn(A, B, C, M, N, K);
    return 1;
}

static inline float cpu_dot_f32(const float *arow, const float *brow, size_t K) {
    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) sum += arow[k] * brow[k];
    return sum;
}

static inline int cpu_quant_q8(const float *arow, uint8_t *qrow, size_t K) {
    qwen4_q8_quant_fn qfn = qwen4_x86_get_kernels()->q8_quant;
    if (qfn) {
        qfn(arow, qrow, K);
        return 1;
    }
    return 0;
}

static inline int cpu_quant_q8k(const float *x, uint8_t *out, size_t K) {
    qwen4_q8_quant_fn qfn = qwen4_x86_get_kernels()->q8k_quant;
    if (qfn) {
        qfn(x, out, K);
        return 1;
    }
    return 0;
}

static inline int cpu_q2k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q2k;
    if (dot) {
        *out = dot(a, b, nb);
        return 1;
    }
    return 0;
}

static inline int cpu_q4k_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q4k;
    if (dot) {
        *out = dot(a, b, nb);
        return 1;
    }
    return 0;
}

static inline int cpu_q8_dot(const uint8_t *a, const uint8_t *b, size_t nb, float *out) {
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q8;
    if (dot) {
        *out = dot(a, b, nb);
        return 1;
    }
    return 0;
}
