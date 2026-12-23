#include "quant_simd.h"
#if defined(__x86_64__)
#include "quant.h"
#include <cpuid.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdlib.h>

#define AVX2 __attribute__((target("avx2")))
#define VNNI __attribute__((target("avx2,avxvnni")))

static inline uint16_t read16(const uint8_t *p) { uint16_t x; memcpy(&x, p, 2); return x; }
static inline float read_f32(const uint8_t *p) { float x; memcpy(&x, p, 4); return x; }
static inline int16_t read_i16(const uint8_t *p) { int16_t x; memcpy(&x, p, 2); return x; }

static AVX2 inline __m256i load32(const void *p) { return _mm256_loadu_si256(p); }
static AVX2 inline int sum4(__m128i x) {
    x = _mm_hadd_epi32(x, x);
    x = _mm_hadd_epi32(x, x);
    return _mm_cvtsi128_si32(x);
}
static AVX2 inline int sum8(__m256i x) {
    return sum4(_mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
}
static AVX2 inline __m256i dot_avx2(__m256i u, __m256i s) {
    /* For packed K weights u<=15 so no saturation. For biased Q8_0 the
     * widened path below is required; u can use the full unsigned byte range. */
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}
static VNNI inline __m256i dot_vnni(__m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
}
static AVX2 inline int signed_avx2(__m256i a, __m256i b) {
    __m256i lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)),
                                  _mm256_cvtepi8_epi16(_mm256_castsi256_si128(b)));
    __m256i hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1)),
                                  _mm256_cvtepi8_epi16(_mm256_extracti128_si256(b, 1)));
    return sum8(_mm256_add_epi32(lo, hi));
}
static VNNI inline int signed_vnni(__m256i a, __m256i b) {
    __m256i bias = _mm256_set1_epi8(-128);
    __m256i ax = _mm256_xor_si256(a, bias);
    __m256i corrected = _mm256_sub_epi32(dot_vnni(ax, b), dot_vnni(bias, b));
    return sum8(corrected);
}

/* Same scale/accumulation order as the portable K and Q8_0 kernels. */
#define Q8_KERNEL(SUFFIX, ATTR) \
static ATTR float q8_##SUFFIX(const uint8_t *a, const uint8_t *b, size_t nb) { \
    float sum = 0; \
    for (size_t i = 0; i < nb; i++, a += 34, b += 34) { \
        int q = signed_##SUFFIX(load32(a+2), load32(b+2)); \
        volatile float scaled = (f16_to_f32_fast(read16(a))*f16_to_f32_fast(read16(b))) * (float)q; \
        sum += scaled; \
    } \
    return sum; \
}
#define K_KERNELS(SUFFIX, ATTR) \
static ATTR float q2k_##SUFFIX(const uint8_t *w, const uint8_t *q, size_t nb) { \
    double sum = 0; \
    const __m256i mask = _mm256_set1_epi8(3); \
    for (size_t ib = 0; ib < nb; ib++, w += 84, q += 292) { \
        int im = 0, ip = 0; \
        for (int j = 0; j < 16; j++) im += read_i16(q+260+2*j) * (w[j] >> 4); \
        for (int h = 0; h < 2; h++) { \
            __m256i u = load32(w + 16 + h*32); \
            for (int j = 0; j < 4; j++, u = _mm256_srli_epi16(u, 2)) { \
                const int sc = h*8+2*j; \
                __m256i p = dot_##SUFFIX(_mm256_and_si256(u, mask), load32(q+4+128*h+32*j)); \
                ip += sum4(_mm256_castsi256_si128(p)) * (w[sc]&15); \
                ip += sum4(_mm256_extracti128_si256(p, 1)) * (w[sc+1]&15); \
            } \
        } \
        double d = read_f32(q); \
        sum += d * f16_to_f32_fast(read16(w+80)) * ip - d * f16_to_f32_fast(read16(w+82)) * im; \
    } \
    return (float)sum; \
} \
static ATTR float q4k_##SUFFIX(const uint8_t *w, const uint8_t *q, size_t nb) { \
    double sums[8] = {0}, sub = 0; \
    const __m256i mask = _mm256_set1_epi8(15); \
    for (size_t ib = 0; ib < nb; ib++, w += 144, q += 292) { \
        float yd = read_f32(q), d = f16_to_f32_fast(read16(w)), dm = f16_to_f32_fast(read16(w+2)); \
        const uint8_t *sc = w+4; \
        for (int j = 0; j < 4; j++) { \
            __m256i packed = load32(w+16+32*j); \
            for (int group = 2*j; group < 2*j+2; group++, packed = _mm256_srli_epi16(packed, 4)) { \
                int p = group & 3; \
                int s = group < 4 ? sc[p]&63 : (sc[8+p]&15) | ((sc[p]>>6)<<4); \
                int m = group < 4 ? sc[4+p]&63 : (sc[8+p]>>4) | ((sc[4+p]>>6)<<4); \
                int dot = sum8(dot_##SUFFIX(_mm256_and_si256(packed, mask), load32(q+4+32*group))); \
                int qs = read_i16(q+260+4*group) + read_i16(q+262+4*group); \
                sums[group] += (double)yd * (double)(d*s) * dot; \
                sub += (double)(-dm*m) * (double)yd * qs; \
            } \
        } \
    } \
    for (int j = 0; j < 8; j++) sub += sums[j]; \
    return (float)sub; \
}
Q8_KERNEL(avx2, AVX2)
Q8_KERNEL(vnni, VNNI)
K_KERNELS(avx2, AVX2)
K_KERNELS(vnni, VNNI)

/* Keep the existing BF16 accumulation order: lane-wise reductions can
 * change greedy choices on this checkpoint even when the dots are close. */
static const qwen4_x86_kernels avx2 = { "avx2", q8_avx2, q2k_avx2, q4k_avx2 };
static const qwen4_x86_kernels vnni = { "avx-vnni", q8_vnni, q2k_vnni, q4k_vnni };
static const qwen4_x86_kernels scalar = { .name = "scalar" };
static const qwen4_x86_kernels *chosen = &scalar;
static pthread_once_t once = PTHREAD_ONCE_INIT;
static void select_kernels(void) {
    const char *mode = getenv("QWEN4_X86_SIMD");
    if ((mode && strcmp(mode, "auto") && strcmp(mode, "avx-vnni") && strcmp(mode, "avx2")) ||
        !__builtin_cpu_supports("avx2")) return;
    unsigned int eax, ebx, ecx, edx;
    const int has_vnni = __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx) && (eax & (1u<<4));
    if (!mode || !strcmp(mode,"auto") || !strcmp(mode,"avx-vnni")) {
        if (has_vnni) { chosen = &vnni; return; }
    }
    if (!mode || strcmp(mode,"avx-vnni")) chosen = &avx2;
}
const qwen4_x86_kernels *qwen4_x86_get_kernels(void) {
    pthread_once(&once, select_kernels);
    return chosen;
}
#endif
