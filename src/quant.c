#include "quant.h"
#include "quant_simd.h"
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#endif

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#include "quant_sve.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#define QUANT_CAN_OMP(N, K) (!omp_in_parallel() && ((N) >= 64u) && ((N) * (K) >= 262144u))
#endif

#define QWEN4_MAX_OMP_SLOTS 256
static uint32_t g_omp_cum_w[QWEN4_MAX_OMP_SLOTS + 1];
static int      g_omp_hetero = 0;
static int      g_omp_perf_n = 4;
static pthread_once_t g_omp_w_once = PTHREAD_ONCE_INIT;

static long quant_read_cpu_freq(int cpu) {
    char path[128], buf[64];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long v = -1;
    if (fgets(buf, sizeof(buf), f)) v = strtol(buf, NULL, 10);
    fclose(f);
    return v;
}

static void init_omp_weights(void) {
    int cpus[QWEN4_MAX_OMP_SLOTS];
    int n_cpus = 0;
    const char *spec = getenv("GOMP_CPU_AFFINITY");
    if (!spec || !spec[0]) spec = getenv("QWEN4_CPUSET");
    if (spec && spec[0]) {
        const char *p = spec;
        while (*p && n_cpus < QWEN4_MAX_OMP_SLOTS) {
            while (*p == ' ' || *p == ',' || *p == '\t') p++;
            if (!*p) break;
            char *end = NULL;
            long a = strtol(p, &end, 10);
            if (end == p || a < 0) break;
            long b = a;
            if (*end == '-') {
                char *end2 = NULL;
                long v2 = strtol(end + 1, &end2, 10);
                if (end2 != end + 1 && v2 >= a) { b = v2; end = end2; }
            }
            for (long c = a; c <= b && n_cpus < QWEN4_MAX_OMP_SLOTS; c++) cpus[n_cpus++] = (int) c;
            p = end;
        }
    }

    uint32_t pe_w = 240u;
    const char *ew = getenv("QWEN4_PE_WEIGHT");
    if (ew && *ew) {
        long v = strtol(ew, NULL, 10);
        if (v >= 100 && v <= 800) pe_w = (uint32_t) v;
    }

    long max_f = -1, min_f = -1;
    long freqs[QWEN4_MAX_OMP_SLOTS];
    for (int i = 0; i < n_cpus; i++) {
        freqs[i] = quant_read_cpu_freq(cpus[i]);
        if (freqs[i] > 0) {
            if (max_f < 0 || freqs[i] > max_f) max_f = freqs[i];
            if (min_f < 0 || freqs[i] < min_f) min_f = freqs[i];
        }
    }

    g_omp_cum_w[0] = 0;
    if (n_cpus > 1 && max_f > 0 && min_f > 0 && min_f * 100L < max_f * 85L) {
        g_omp_hetero = 1;
        long thr = (max_f * 85L) / 100L;
        int perf = 0;
        for (int i = 0; i < QWEN4_MAX_OMP_SLOTS; i++) {
            uint32_t w = 100u;
            if (i < n_cpus && (freqs[i] < 0 || freqs[i] >= thr)) {
                w = pe_w;
                perf++;
            }
            g_omp_cum_w[i + 1] = g_omp_cum_w[i] + w;
        }
        g_omp_perf_n = perf > 0 ? perf : 4;
    } else {
        g_omp_hetero = 0;
#ifdef _OPENMP
        int mth = omp_get_max_threads();
        g_omp_perf_n = mth > 0 ? mth : 1;
#else
        g_omp_perf_n = 1;
#endif
        for (int i = 0; i < QWEN4_MAX_OMP_SLOTS; i++) g_omp_cum_w[i + 1] = (uint32_t)(i + 1);
    }
}

int qwen4_omp_perf_threads(void) {
    pthread_once(&g_omp_w_once, init_omp_weights);
    return g_omp_perf_n;
}

void qwen4_omp_range(size_t total, int tid, int nth, size_t *out_beg, size_t *out_end) {
    if (nth <= 1 || tid < 0 || tid >= nth) {
        *out_beg = (tid == 0) ? 0u : total;
        *out_end = (tid == 0) ? total : total;
        return;
    }
    pthread_once(&g_omp_w_once, init_omp_weights);
    if (!g_omp_hetero || nth > QWEN4_MAX_OMP_SLOTS) {
        *out_beg = (total * (size_t) tid) / (size_t) nth;
        *out_end = (total * (size_t)(tid + 1)) / (size_t) nth;
        return;
    }
    uint64_t denom = g_omp_cum_w[nth];
    *out_beg = (size_t)((total * (uint64_t) g_omp_cum_w[tid]) / denom);
    *out_end = (size_t)((total * (uint64_t) g_omp_cum_w[tid + 1]) / denom);
}

static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

int g_qwen4_compact_hc = -1;

int qwen4_refresh_compact_hc(void) {
    const char *v = getenv("QWEN4_COMPACT_HC");
    int en = (v && (*v == '1' || *v == 'y' || *v == 'Y' || *v == 't' || *v == 'T')) ? 1 : 0;
    __atomic_store_n(&g_qwen4_compact_hc, en, __ATOMIC_RELAXED);
    return en;
}

uint16_t q4k_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) {
        uint16_t h = (uint16_t) (sign | 0x7C00u);
        if (mant) h |= (uint16_t) ((mant >> 13) | 1u);
        return h;
    }
    exp += 15;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        uint32_t m = mant | 0x800000u;
        uint32_t shift = (uint32_t) (14 - exp);
        uint32_t hi = m >> shift;
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hi & 1u))) hi++;
        return (uint16_t) (sign | hi);
    }
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) m++;
    if (m == 0x400u) {
        m = 0;
        exp++;
        if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

float q4k_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign;
        } else {
            uint32_t shift = (uint32_t) (__builtin_clz(m) - 8);
            uint32_t efield = (uint32_t) (32 - __builtin_clz(m)) + 102u;
            u = sign | (efield << 23) | ((m << shift) & 0x7FFFFFu);
        }
    } else if (e == 0x1F) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void q4k_superblock(const uint8_t blk[144], uint8_t u[256], float a[8], float b[8]) {
    float d = q4k_f16_to_f32(rd16(blk));
    float dmin = q4k_f16_to_f32(rd16(blk + 2));
    const uint8_t *sc = blk + 4;
    const uint8_t *qs = blk + 16;
    int s[8], m[8];
    for (int i = 0; i < 4; i++) {
        s[i] = sc[i] & 63;
        m[i] = sc[4 + i] & 63;
    }
    for (int i = 0; i < 4; i++) {
        s[4 + i] = (sc[8 + i] & 0xF) | ((sc[i] >> 6) << 4);
        m[4 + i] = (sc[8 + i] >> 4) | ((sc[4 + i] >> 6) << 4);
    }
    for (int c = 0; c < 4; c++) {
        for (int j = 0; j < 32; j++) {
            uint8_t byte = qs[c * 32 + j];
            u[(2 * c) * 32 + j] = byte & 0xF;
            u[(2 * c + 1) * 32 + j] = byte >> 4;
        }
    }
    for (int sb = 0; sb < 8; sb++) {
        a[sb] = d * (float) s[sb];
        b[sb] = -dmin * (float) m[sb];
    }
}

static void pack_group(const uint8_t *u, const float *a, const float *b,
                       size_t N, size_t K, size_t group, size_t ns, uint8_t *out) {
    size_t nsl = K / 128;
    size_t rows = 16 * ns;
    size_t r0 = rows * group;
    size_t nr = N > r0 ? (N - r0 < rows ? N - r0 : rows) : 0;
    size_t nib_bytes = rows * 64;
    size_t sc_bytes = 2 * rows * 4 * 2;
    size_t slice_bytes = nib_bytes + sc_bytes;
    memset(out, 0, nsl * slice_bytes);
    for (size_t slice = 0; slice < nsl; slice++) {
        uint8_t *nib = out + slice * slice_bytes;
        uint16_t *sc = (uint16_t *) (nib + nib_bytes);
        for (size_t r = 0; r < rows; r++) {
            size_t d0 = r / 16, d1 = (r % 16) / 4, d2 = r % 4;
            const uint8_t *ur = r < nr ? u + (r0 + r) * K : NULL;
            for (size_t d4 = 0; d4 < 16; d4++) {
                for (size_t d6 = 0; d6 < 4; d6++) {
                    size_t c0 = slice * 128 + d4 * 8 + d6;
                    uint8_t byte = 0;
                    if (ur) byte = (uint8_t) ((ur[c0] & 0xF) | ((ur[c0 + 4] & 0xF) << 4));
                    nib[(((d0 * 16 + d4) * 4 + d1) * 4 + d2) * 4 + d6] = byte;
                }
            }
        }
        if (nr == 0) continue;
        for (size_t s = 0; s < ns; s++) {
            for (size_t y = 0; y < 16; y++) {
                size_t r = s * 16 + y;
                if (r >= nr) continue;
                const float *ar = a + (r0 + r) * (K / 32);
                for (size_t x = 0; x < 4; x++)
                    sc[((s * 4 + x) * 16 + y)] = q4k_f32_to_f16(ar[slice * 4 + x]);
            }
            for (size_t j = 0; j < 4; j++) {
                for (size_t n = 0; n < 4; n++) {
                    size_t r = s * 16 + j * 4 + n;
                    if (r >= nr) continue;
                    const float *br = b + (r0 + r) * (K / 32);
                    for (size_t sb2 = 0; sb2 < 4; sb2++)
                        sc[4 * rows + (((s * 4 + j) * 4 + n) * 4 + sb2)] =
                            q4k_f32_to_f16(br[slice * 4 + sb2]);
                }
            }
        }
    }
}

size_t q4k_pack_expert_bytes(size_t N, size_t K, size_t ns) {
    if (N == 0 || K == 0 || ns == 0 || (K % 256) != 0 || ns > SIZE_MAX / 16) return 0;
    size_t rows = 16 * ns;
    if (N > SIZE_MAX - (rows - 1)) return 0;
    size_t ngroups = (N + rows - 1) / rows;
    size_t nsl = K / 128;
    if (rows > SIZE_MAX / 80) return 0;
    size_t slice_bytes = rows * 80;
    if (nsl > SIZE_MAX / slice_bytes) return 0;
    size_t group_bytes = nsl * slice_bytes;
    if (ngroups > SIZE_MAX / group_bytes) return 0;
    return ngroups * group_bytes;
}

size_t q4k_pack_expert(const uint8_t *w, size_t N, size_t K, size_t ns, uint8_t *out) {
    if (!w || !out) return 0;
    size_t total_out = q4k_pack_expert_bytes(N, K, ns);
    if (total_out == 0 || N > SIZE_MAX / K) return 0;

    size_t nsb = K / 256;
    size_t rows = 16 * ns;
    size_t ngroups = (N + rows - 1) / rows;
    size_t nsl = K / 128;
    size_t group_bytes = nsl * (rows * 80);

    uint8_t *u = malloc(N * K);
    float *a = malloc(N * (K / 32) * sizeof(float));
    float *b = malloc(N * (K / 32) * sizeof(float));
    if (!u || !a || !b) {
        free(u); free(a); free(b);
        return 0;
    }
    for (size_t r = 0; r < N; r++) {
        for (size_t sbk = 0; sbk < nsb; sbk++) {
            q4k_superblock(w + (r * nsb + sbk) * 144,
                           u + r * K + sbk * 256,
                           a + r * (K / 32) + sbk * 8,
                           b + r * (K / 32) + sbk * 8);
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && ngroups >= 8)
#endif
    for (size_t g = 0; g < ngroups; g++)
        pack_group(u, a, b, N, K, g, ns, out + g * group_bytes);
    free(u); free(a); free(b);
    return total_out;
}

int64_t q4k_dequant_to_f32(const uint8_t *src, int64_t num_blocks, float *dst) {
    if (!src || !dst || num_blocks < 0) return -1;
    if ((uint64_t) num_blocks > SIZE_MAX / (256 * sizeof(float))) return -1;

    uint8_t u[256];
    float a[8], b[8];
    for (int64_t blk = 0; blk < num_blocks; blk++) {
        q4k_superblock(src + (size_t) blk * 144, u, a, b);
        for (int i = 0; i < 256; i++) {
            dst[(size_t) blk * 256 + (size_t) i] = a[i / 32] * (float) u[i] + b[i / 32];
        }
    }
    return num_blocks;
}

void q2k_deblock(const uint8_t blk[84], float out[256]) {
    const uint8_t *scales = blk;
    const uint8_t *qs = blk + 16;
    float d = q4k_f16_to_f32(rd16(blk + 80));
    float dmin = q4k_f16_to_f32(rd16(blk + 82));

    int is = 0;
    for (int n = 0; n < 2; n++) {
        const uint8_t *q = qs + n * 32;
        for (int j = 0; j < 4; j++) {
            int shift = j * 2;
            uint8_t sc = scales[is++];
            float dl = d * (float) (sc & 0xF);
            float ml = dmin * (float) (sc >> 4);
            int base_first = n * 128 + j * 32;
            for (int l = 0; l < 16; l++) {
                out[base_first + l] = dl * (float) ((q[l] >> shift) & 3) - ml;
            }
            sc = scales[is++];
            dl = d * (float) (sc & 0xF);
            ml = dmin * (float) (sc >> 4);
            int base_second = n * 128 + j * 32 + 16;
            for (int l = 0; l < 16; l++) {
                out[base_second + l] = dl * (float) ((q[l + 16] >> shift) & 3) - ml;
            }
        }
    }
}

int64_t q2k_dequant_tensor(const uint8_t *src, int64_t num_blocks, uint16_t *dst) {
    if (!src || !dst || num_blocks < 0) return -1;
    if ((uint64_t) num_blocks > SIZE_MAX / (256 * sizeof(uint16_t))) return -1;

    float tmp[256];
    for (int64_t i = 0; i < num_blocks; i++) {
        q2k_deblock(src + (size_t) i * 84, tmp);
        for (int j = 0; j < 256; j++) {
            dst[(size_t) i * 256 + (size_t) j] = q4k_f32_to_f16(tmp[j]);
        }
    }
    return num_blocks;
}

int64_t q2k_dequant_to_f32(const uint8_t *src, int64_t num_blocks, float *dst) {
    if (!src || !dst || num_blocks < 0) return -1;
    if ((uint64_t) num_blocks > SIZE_MAX / (256 * sizeof(float))) return -1;

    for (int64_t b = 0; b < num_blocks; b++) {
        q2k_deblock(src + (size_t) b * 84, dst + (size_t) b * 256);
    }
    return num_blocks;
}

size_t q2k_pack_expert_bytes(size_t N, size_t K, size_t ns) {
    if (N == 0 || K == 0 || (K % 256) != 0 || ns == 0 || ns > 3) return 0;
    size_t ngroups = (N + 16 * ns - 1) / (16 * ns);
    size_t nslices = K / 128;
    size_t slice_bytes = ns * 32u * 16u + ns * 8u * 64u; /* 3,072 B for ns=3 */
    return ngroups * nslices * slice_bytes;
}

size_t q2k_pack_expert(const uint8_t *w, size_t N, size_t K, size_t ns, uint8_t *out) {
    size_t total_out = q2k_pack_expert_bytes(N, K, ns);
    if (!w || !out || total_out == 0) return 0;

    const size_t nsb = K / 256u;
    const size_t ngroups = (N + 16u * ns - 1u) / (16u * ns);
    const size_t nslices = K / 128u;
    const size_t bh = ns * 32u * 16u;
    const size_t sclb = ns * 8u * 64u;
    const size_t slice_bytes = bh + sclb;
    static const uint8_t zero16[16] = {0};

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && ngroups >= 8)
#endif
    for (size_t g = 0; g < ngroups; g++) {
        const size_t r0 = g * 16u * ns;
        for (size_t sl = 0; sl < nslices; sl++) {
            uint8_t *sl_dst = out + (g * nslices + sl) * slice_bytes;
            uint8_t *code_cur = sl_dst;
            uint8_t *sc_cur = sl_dst + bh;
            const size_t sbk = sl >> 1;
            const size_t half = sl & 1u;

            for (size_t s = 0; s < ns; s++) {
                for (size_t sb = 0; sb < 8u; sb++) {
                    uint16_t a_f16[16], b_f16[16];
                    const uint8_t *q16[16];
                    const int shift = (int)((sb >> 1) * 2u);

                    for (size_t c = 0; c < 16u; c++) {
                        size_t row = r0 + s * 16u + c;
                        if (row < N) {
                            const uint8_t *blk = w + (row * nsb + sbk) * 84u;
                            float d = f16_to_f32_fast(rd16(blk + 80));
                            float dmin = f16_to_f32_fast(rd16(blk + 82));
                            uint8_t sc = blk[half * 8u + sb];
                            a_f16[c] = q4k_f32_to_f16(d * (float)(sc & 0xFu));
                            b_f16[c] = q4k_f32_to_f16(-dmin * (float)(sc >> 4));
                            q16[c] = blk + 16u + half * 32u + (sb & 1u) * 16u;
                        } else {
                            a_f16[c] = 0;
                            b_f16[c] = 0;
                            q16[c] = zero16;
                        }
                    }
                    memcpy(sc_cur,       a_f16, 32u);
                    memcpy(sc_cur + 32u, b_f16, 32u);
                    sc_cur += 64u;

                    for (size_t p = 0; p < 2u; p++) {
                        for (size_t h = 0; h < 2u; h++) {
                            for (size_t n = 0; n < 4u; n++) {
                                const uint8_t *q_j0 = q16[0u * 4u + n];
                                const uint8_t *q_j1 = q16[1u * 4u + n];
                                const uint8_t *q_j2 = q16[2u * 4u + n];
                                const uint8_t *q_j3 = q16[3u * 4u + n];
                                for (size_t k = 0; k < 4u; k++) {
                                    size_t l = p * 8u + h * 4u + k;
                                    uint8_t u0 = (q_j0[l] >> shift) & 3u;
                                    uint8_t u1 = (q_j1[l] >> shift) & 3u;
                                    uint8_t u2 = (q_j2[l] >> shift) & 3u;
                                    uint8_t u3 = (q_j3[l] >> shift) & 3u;
                                    code_cur[h * 16u + 4u * n + k] =
                                        (uint8_t)(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                                }
                            }
                        }
                        code_cur += 32u;
                    }
                }
            }
        }
    }
    return total_out;
}

size_t q8_0_pack_q8f_bytes(size_t N, size_t K, size_t ns) {
    if (N == 0 || K == 0 || (K % 128) != 0 || ns == 0 || ns > 3) return 0;
    size_t ngroups = (N + 16u * ns - 1u) / (16u * ns);
    size_t nslices = K / 128u;
    size_t slice_bytes = ns * 32u * 64u + ns * 4u * 32u; /* 6,528 B for ns=3 */
    return ngroups * nslices * slice_bytes;
}

size_t q8_0_pack_q8f_matrix(const uint8_t *w_q8, size_t N, size_t K, size_t ns, uint8_t *out) {
    size_t total_out = q8_0_pack_q8f_bytes(N, K, ns);
    if (!w_q8 || !out || total_out == 0) return 0;

    const size_t nb_row = K / 32u;
    const size_t ngroups = (N + 16u * ns - 1u) / (16u * ns);
    const size_t nslices = K / 128u;
    const size_t bh = ns * 32u * 64u;
    const size_t sclb = ns * 4u * 32u;
    const size_t slice_bytes = bh + sclb;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && ngroups >= 8)
#endif
    for (size_t g = 0; g < ngroups; g++) {
        const size_t r0 = g * 16u * ns;
        for (size_t sl = 0; sl < nslices; sl++) {
            uint8_t *sl_dst = out + (g * nslices + sl) * slice_bytes;
            uint8_t *codes = sl_dst;
            uint8_t *scales = sl_dst + bh;

            for (size_t s = 0; s < ns; s++) {
                for (size_t qb = 0; qb < 4u; qb++) {
                    uint8_t *sc_dst = scales + (s * 4u + qb) * 32u;
                    for (size_t c = 0; c < 16u; c++) {
                        size_t row = r0 + s * 16u + c;
                        size_t j = c >> 2;
                        size_t n = c & 3u;
                        if (row < N) {
                            const uint8_t *b34 = w_q8 + (row * nb_row + sl * 4u + qb) * 34u;
                            memcpy(sc_dst + c * 2u, b34, 2u);
                            const uint8_t *qs = b34 + 2u;
                            for (size_t ks_sub = 0; ks_sub < 8u; ks_sub++) {
                                size_t kk = qb * 8u + ks_sub;
                                uint32_t w4;
                                memcpy(&w4, qs + ks_sub * 4u, 4u);
                                w4 ^= 0x80808080u;
                                memcpy(codes + (((s * 32u + kk) * 4u + j) * 4u + n) * 4u, &w4, 4u);
                            }
                        } else {
                            uint16_t z = 0;
                            memcpy(sc_dst + c * 2u, &z, 2u);
                            uint32_t zc = 0x80808080u;
                            for (size_t ks_sub = 0; ks_sub < 8u; ks_sub++) {
                                size_t kk = qb * 8u + ks_sub;
                                memcpy(codes + (((s * 32u + kk) * 4u + j) * 4u + n) * 4u, &zc, 4u);
                            }
                        }
                    }
                }
            }
        }
    }
    return total_out;
}

size_t q8_size(size_t num_elements) {
    if (num_elements == 0 || (num_elements % 32) != 0) return 0;
    size_t nb = num_elements / 32;
    if (nb > SIZE_MAX / 34) return 0;
    return nb * 34;
}

int q8_dequant(const uint8_t *src, float *dst, size_t num_elements) {
    if (!src || !dst || num_elements == 0 || (num_elements % 32) != 0) return -1;
    if (num_elements > SIZE_MAX / sizeof(float)) return -1;

    size_t num_blocks = num_elements / 32;
    if (num_blocks > SIZE_MAX / 34) return -1;

    for (size_t b = 0; b < num_blocks; b++) {
        const uint8_t *blk = src + b * 34;
        float scale = q4k_f16_to_f32(rd16(blk));
        const int8_t *qs = (const int8_t *) (blk + 2);
        float *out = dst + b * 32;
        for (size_t i = 0; i < 32; i++) {
            out[i] = scale * (float) qs[i];
        }
    }
    return 0;
}

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

int iq4_nl_dequant_row(const uint8_t *src, float *dst, size_t num_elements) {
    if (!src || !dst || num_elements == 0 || (num_elements % 32) != 0) return -1;
    size_t nb = num_elements / 32;
    if (nb > SIZE_MAX / 18) return -1;

    for (size_t i = 0; i < nb; i++) {
        const uint8_t *blk = src + i * 18;
        float d = q4k_f16_to_f32(rd16(blk));
        const uint8_t *qs = blk + 2;
        float *y = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            y[j]      = d * (float) KVALUES_IQ4NL[qs[j] & 0x0F];
            y[j + 16] = d * (float) KVALUES_IQ4NL[qs[j] >> 4];
        }
    }
    return 0;
}

int matmul_f32(const float *A, const float *B, float *C,
               size_t M, size_t N, size_t K) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0) return -1;
    if (C == A || C == B || M > SIZE_MAX / N || M * N > SIZE_MAX / sizeof(float)) return -1;

#if defined(__x86_64__)
    qwen4_f32_mm_fn f32_fn = qwen4_x86_get_kernels()->f32_mm;
    if (f32_fn) return f32_fn(A, B, C, M, N, K);
#elif defined(__aarch64__)
    if (qwen4_compact_hc_enabled() && (N & 3u) == 0u && (K & 3u) == 0u) {
        return cix_f32_mm_neon(A, B, C, M, N, K);
    }
#endif

#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t n_beg = 0, n_end = N;
        qwen4_omp_range(N, tid, nth, &n_beg, &n_end);
        for (size_t n = n_beg; n < n_end; n++) {
            const float *brow = B + n * K;
            if (n + 2 < n_end) __builtin_prefetch(B + (n + 2) * K, 0, 0);
            for (size_t m = 0; m < M; m++) {
                const float *arow = A + m * K;
#ifdef __ARM_FEATURE_SVE
                svfloat32_t acc = svdup_f32(0.0f);
                for (size_t k = 0; k < K; k += svcntw()) {
                    svbool_t p = svwhilelt_b32((uint64_t) k, (uint64_t) K);
                    svfloat32_t av = svld1_f32(p, arow + k);
                    svfloat32_t bv = svld1_f32(p, brow + k);
                    acc = svmla_f32_x(p, acc, av, bv);
                }
                C[m * N + n] = svaddv_f32(svptrue_b32(), acc);
#else
                float sum = 0.0f;
                for (size_t k = 0; k < K; k++) sum += arow[k] * brow[k];
                C[m * N + n] = sum;
#endif
            }
        }
    }
    return 0;
}

void q8_0_quant_row(const float *arow, uint8_t *qrow, size_t K) {
#if defined(__x86_64__)
    qwen4_q8_quant_fn qfn = qwen4_x86_get_kernels()->q8_quant;
    if (qfn) { qfn(arow, qrow, K); return; }
#endif
    size_t nb = K / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *x = arow + b * 32;
#ifdef __aarch64__
        float32x4_t s0 = vld1q_f32(x + 0),  s1 = vld1q_f32(x + 4);
        float32x4_t s2 = vld1q_f32(x + 8),  s3 = vld1q_f32(x + 12);
        float32x4_t s4 = vld1q_f32(x + 16), s5 = vld1q_f32(x + 20);
        float32x4_t s6 = vld1q_f32(x + 24), s7 = vld1q_f32(x + 28);
        float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(s0), vabsq_f32(s1)),
                                   vmaxq_f32(vabsq_f32(s2), vabsq_f32(s3)));
        float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(s4), vabsq_f32(s5)),
                                   vmaxq_f32(vabsq_f32(s6), vabsq_f32(s7)));
        float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = f32_to_f16_fast(d);
        memcpy(qrow + b * 34, &dh, 2);
        int8_t *qs = (int8_t *) (qrow + b * 34 + 2);
        int16x8_t q01 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s0, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s1, id))));
        int16x8_t q23 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s2, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s3, id))));
        int16x8_t q45 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s4, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s5, id))));
        int16x8_t q67 = vcombine_s16(vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s6, id))),
                                     vqmovn_s32(vcvtaq_s32_f32(vmulq_n_f32(s7, id))));
        vst1q_s8(qs,      vcombine_s8(vqmovn_s16(q01), vqmovn_s16(q23)));
        vst1q_s8(qs + 16, vcombine_s8(vqmovn_s16(q45), vqmovn_s16(q67)));
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float ax = fabsf(x[j]);
            if (ax > amax) amax = ax;
        }
        float d = amax / 127.0f;
        float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint16_t dh = q4k_f32_to_f16(d);
        memcpy(qrow + b * 34, &dh, 2);
        int8_t *qs = (int8_t *) (qrow + b * 34 + 2);
        for (int j = 0; j < 32; j++) qs[j] = (int8_t) roundf(x[j] * id);
#endif
    }
}

int matmul_q8_0_prequant(const uint8_t *aq, const uint8_t *B_q8, float *C,
                         size_t M, size_t N, size_t K) {
    if (!aq || !B_q8 || !C || M == 0 || N == 0 || K == 0 || K % 32 || M > SIZE_MAX / sizeof(float) / N ||
        K/32 > SIZE_MAX/34 || M > SIZE_MAX/(K/32*34) || N > SIZE_MAX/(K/32*34)) return -1;
#if defined(QWEN4_HAVE_XE)
    /* Single-row userptr dispatches are ~10x slower than AVX-VNNI CPU; keep
     * m=1 Vulkan Q8_0 opt-in via QWEN4_XE_Q8_DECODE=1 while batched MoE uses Xe. */
    const char *xe_q8 = getenv("QWEN4_XE_Q8_DECODE");
    if (xe_q8 && strcmp(xe_q8, "1") == 0 && qwen4_xe_global_q8_0_prequant(aq, B_q8, C, M, N, K) == 0) return 0;
#endif
    return matmul_q8_0_prequant_cpu(aq, B_q8, C, M, N, K);
}

static int      g_q8_aq_busy = 0;
static size_t   g_q8_aq_cap  = 0;
static uint8_t *g_q8_aq_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void q8_aq_shared_dtor(void) {
    free(g_q8_aq_buf);
    g_q8_aq_buf = NULL;
    g_q8_aq_cap = 0;
}
#endif

static uint8_t *q8_acquire_aq_ws(size_t bytes, int *out_claimed) {
    *out_claimed = 0;
    if (__atomic_exchange_n(&g_q8_aq_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (bytes > g_q8_aq_cap) {
            size_t ncap = bytes < (6u << 20) ? (6u << 20) : bytes;
            uint8_t *nb = realloc(g_q8_aq_buf, ncap);
            if (nb) {
                g_q8_aq_buf = nb;
                g_q8_aq_cap = ncap;
            }
        }
        if (g_q8_aq_cap >= bytes && g_q8_aq_buf) {
            *out_claimed = 1;
            return g_q8_aq_buf;
        }
        __atomic_store_n(&g_q8_aq_busy, 0, __ATOMIC_RELEASE);
    }
    return malloc(bytes);
}

static void q8_release_aq_ws(uint8_t *p, int claimed) {
    if (claimed) __atomic_store_n(&g_q8_aq_busy, 0, __ATOMIC_RELEASE);
    else free(p);
}

#if defined(__x86_64__)
static int                 g_q8_pack_busy = 0;
static size_t              g_q8_pack_cap  = 0;
static qwen4_q8_pack8_blk *g_q8_pack_buf  = NULL;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((destructor))
static void q8_pack_shared_dtor(void) {
    free(g_q8_pack_buf);
    g_q8_pack_buf = NULL;
    g_q8_pack_cap = 0;
}
#endif

static qwen4_q8_pack8_blk *q8_acquire_pack8_ws(size_t n_blks, int *out_claimed) {
    *out_claimed = 0;
    if (__atomic_exchange_n(&g_q8_pack_busy, 1, __ATOMIC_ACQ_REL) == 0) {
        if (n_blks > g_q8_pack_cap) {
            size_t ncap = n_blks < 8192u ? 8192u : n_blks;
            qwen4_q8_pack8_blk *nb = realloc(g_q8_pack_buf, ncap * sizeof(*nb));
            if (nb) {
                g_q8_pack_buf = nb;
                g_q8_pack_cap = ncap;
            }
        }
        if (g_q8_pack_cap >= n_blks && g_q8_pack_buf) {
            *out_claimed = 1;
            return g_q8_pack_buf;
        }
        __atomic_store_n(&g_q8_pack_busy, 0, __ATOMIC_RELEASE);
    }
    return malloc(n_blks * sizeof(qwen4_q8_pack8_blk));
}

static void q8_release_pack8_ws(qwen4_q8_pack8_blk *p, int claimed) {
    if (claimed) __atomic_store_n(&g_q8_pack_busy, 0, __ATOMIC_RELEASE);
    else free(p);
}
#endif

int matmul_q8_0_prequant_cols_cpu(const uint8_t *aq, const uint8_t *B_q8, float *C,
                                  size_t M, size_t N, size_t ldc, size_t K) {
    if (!aq || !B_q8 || !C || M == 0 || N == 0 || ldc < N || K == 0 || K % 32 ||
        M > SIZE_MAX / sizeof(float) / ldc ||
        K/32 > SIZE_MAX/34 || M > SIZE_MAX/(K/32*34) || N > SIZE_MAX/(K/32*34)) return -1;
    size_t nb = K / 32;
    size_t row_bytes = nb * 34;
    size_t tail = 0;
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (M >= 8u && nb <= 256u && N >= 4u && xk->q8_pack8 && xk->q8_pack8x8 && xk->q8_pack8x4 &&
        xk->q8_mx4 && xk->q8_prep) {
        const size_t bm_step = 1024u;
        const size_t quads   = N / 4u;
        const size_t octs    = N / 8u;
        const int    has_q4  = ((quads & 1u) != 0);
        const size_t max_m8  = ((M < bm_step ? M : bm_step) / 8u);
        int claimed_pk = 0;
        qwen4_q8_pack8_blk *ap = q8_acquire_pack8_ws(max_m8 * nb, &claimed_pk);
        if (ap) {
            float   ad_tail[8 * 256];
            int32_t as_tail[8 * 256];
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                const size_t n_m8  = m_len / 8u;
                const size_t m8    = n_m8 * 8u;
                const size_t m_rem = m_len - m8;
                if (n_m8 > 0) {
                    xk->q8_pack8(aq + m0 * row_bytes, row_bytes, m8, nb, ap);
                }
                if (m_rem > 0) {
                    xk->q8_prep(aq + (m0 + m8) * row_bytes, row_bytes, m_rem, nb, ad_tail, as_tail);
                }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    if (n_m8 > 0 && octs > 0) {
                        size_t o_beg = 0, o_end = octs;
                        qwen4_omp_range(octs, tid, nth, &o_beg, &o_end);
                        for (size_t o = o_beg; o < o_end; o++) {
                            const size_t nn = 8u * o;
                            xk->q8_pack8x8(ap, n_m8, B_q8 + nn * row_bytes, nb,
                                           &C[m0 * ldc + nn], ldc);
                        }
                        if (has_q4 && tid == 0) {
                            const size_t nn = octs * 8u;
                            xk->q8_pack8x4(ap, n_m8, B_q8 + nn * row_bytes, nb,
                                           &C[m0 * ldc + nn], ldc);
                        }
                    } else if (n_m8 > 0 && has_q4 && tid == 0) {
                        xk->q8_pack8x4(ap, n_m8, B_q8, nb, &C[m0 * ldc], ldc);
                    }
                    if (m_rem > 0) {
                        size_t q_beg = 0, q_end = quads;
                        qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                        for (size_t q = q_beg; q < q_end; q++) {
                            const size_t nn = 4u * q;
                            const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                            const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                            const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                            const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                            size_t tm = 0;
                            for (; tm + 3u < m_rem; tm += 4u) {
                                xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                           ad_tail + tm * nb, as_tail + tm * nb,
                                           b0, b1, b2, b3, nb, 4u,
                                           &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                           &C[(m0 + m8 + tm + 1u) * ldc + nn],
                                           &C[(m0 + m8 + tm + 2u) * ldc + nn],
                                           &C[(m0 + m8 + tm + 3u) * ldc + nn]);
                            }
                            if (tm < m_rem) {
                                const size_t r = m_rem - tm;
                                xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                           ad_tail + tm * nb, as_tail + tm * nb,
                                           b0, b1, b2, b3, nb, r,
                                           &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                           r > 1u ? &C[(m0 + m8 + tm + 1u) * ldc + nn] : NULL,
                                           r > 2u ? &C[(m0 + m8 + tm + 2u) * ldc + nn] : NULL,
                                           NULL);
                            }
                        }
                    }
                }
            }
            q8_release_pack8_ws(ap, claimed_pk);
            tail = quads * 4u;
            goto col_tail;
        }
    }
    if (M >= 2u && M <= 7u && nb <= 256u && N >= 8u && (N & 7u) == 0u &&
        xk->q8_pack4 && xk->q8_pack4x8) {
        const size_t noct = N / 8u;
        const size_t n_m4 = (M + 3u) / 4u; /* 1 or 2 */
        qwen4_q8_pack4_blk p4[2 * 256] __attribute__((aligned(32)));
        for (size_t mb = 0; mb < n_m4; mb++) {
            size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
            xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4 + mb * nb);
        }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t o_beg = 0, o_end = noct;
            qwen4_omp_range(noct, tid, nth, &o_beg, &o_end);
            for (size_t o = o_beg; o < o_end; o++) {
                const size_t nn = 8u * o;
                if (o + 1u < o_end) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                for (size_t mb = 0; mb < n_m4; mb++) {
                    size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                    xk->q8_pack4x8(p4 + mb * nb, vm, B_q8 + nn * row_bytes, row_bytes,
                                   nb, &C[(mb * 4u) * ldc + nn], ldc);
                }
            }
        }
        tail = noct * 8u;
        goto col_tail;
    }
    if (xk->q8_mx4 && xk->q8_prep && N >= 4u) {
        const size_t quads = N / 4u;
        const size_t bm_step = 1024u;
        float   ad_stk[32 * 256];
        int32_t as_stk[32 * 256];
        const size_t need = (M < bm_step ? M : bm_step) * nb;
        float   *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
        int32_t *as_buf = need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
        if (!ad_buf || !as_buf) {
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return -1;
        }
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
            xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t nn = 4u * q;
                    if (q + 1u < q_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                    size_t m = 0;
                    if (xk->q8_mx8) {
                        for (; m + 7u < m_len; m += 8u) {
                            xk->q8_mx8(aq + (m0 + m) * row_bytes, row_bytes,
                                       ad_buf + m * nb, as_buf + m * nb,
                                       b0, b1, b2, b3, nb,
                                       &C[(m0 + m) * ldc + nn], ldc);
                        }
                    }
                    for (; m + 3u < m_len; m += 4u) {
                        xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                   b0, b1, b2, b3, nb, 4u,
                                   &C[(m0 + m + 0u) * ldc + nn], &C[(m0 + m + 1u) * ldc + nn],
                                   &C[(m0 + m + 2u) * ldc + nn], &C[(m0 + m + 3u) * ldc + nn]);
                    }
                    if (m < m_len) {
                        const size_t rem = m_len - m;
                        xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                   b0, b1, b2, b3, nb, rem,
                                   &C[(m0 + m + 0u) * ldc + nn],
                                   rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                   rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL,
                                   NULL);
                    }
                }
            }
        }
        if (ad_buf != ad_stk) free(ad_buf);
        if (as_buf != as_stk) free(as_buf);
        tail = quads * 4u;
    } else if (xk->q8_mx2 && xk->q8_prep && N >= 2u) {
        const size_t pairs = N / 2u;
        const size_t bm_step = 32u;
        float   ad_stk[32 * 256];
        int32_t as_stk[32 * 256];
        const size_t need = (M < bm_step ? M : bm_step) * nb;
        float   *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
        int32_t *as_buf = need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
        if (!ad_buf || !as_buf) {
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return -1;
        }
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
            xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num();
                int nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t p_beg = 0, p_end = pairs;
                qwen4_omp_range(pairs, tid, nth, &p_beg, &p_end);
                for (size_t p = p_beg; p < p_end; p++) {
                    const size_t nn = 2u * p;
                    if (p + 2u < p_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + nn * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    size_t m = 0;
                    for (; m + 3u < m_len; m += 4u) {
                        xk->q8_mx2(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                   b0, b1, nb, 4u,
                                   &C[(m0 + m + 0u) * ldc + nn], &C[(m0 + m + 1u) * ldc + nn],
                                   &C[(m0 + m + 2u) * ldc + nn], &C[(m0 + m + 3u) * ldc + nn], 1u);
                    }
                    if (m < m_len) {
                        const size_t rem = m_len - m;
                        xk->q8_mx2(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                   b0, b1, nb, rem,
                                   &C[(m0 + m + 0u) * ldc + nn],
                                   rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                   rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL,
                                   NULL, 1u);
                    }
                }
            }
        }
        if (ad_buf != ad_stk) free(ad_buf);
        if (as_buf != as_stk) free(as_buf);
        tail = pairs * 2u;
    }
col_tail:;
#endif
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (tail == 0u && qwen4_compact_hc_enabled() && M >= 2u && (N & 3u) == 0u && nb <= 256u) {
        const size_t quads = N / 4u;
        const size_t bm_step = 64u; /* 32 pack2 groups * 256 * 72B = 576 KiB L2-resident */
        cix_q8_pack2_blk pk_stk[32 * 256];
        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
            const size_t m_len = (m0 + bm_step <= M) ? bm_step : (M - m0);
            const size_t n_mp  = (m_len + 1u) / 2u;
            for (size_t mp = 0; mp < n_mp; mp++) {
                size_t rm = m0 + 2u * mp;
                size_t vm = (rm + 2u <= m0 + m_len) ? 2u : 1u;
                cix_q8_pack2(aq + rm * row_bytes, row_bytes, vm, nb, pk_stk + mp * nb);
            }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    const size_t nn = 4u * q;
                    if (q + 2u < q_end) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                    size_t m = 0;
                    for (; m + 7u < m_len; m += 8u) {
                        cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, 8u,
                                             b0, b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                    }
                    if (m < m_len) {
                        cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, m_len - m,
                                             b0, b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                    }
                }
            }
        }
        for (size_t m = 0; m < M; m++) {
            for (size_t n = 0; n < N; n++) {
                if (!isfinite(C[m * ldc + n])) return -1;
            }
        }
        return 0;
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) {
        if (M == 1u && N >= 4u && qwen4_compact_hc_enabled()) {
            const size_t quads = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
            for (size_t q = 0; q < quads; q++) {
                const size_t nn = 4u * q;
                if (q + 2u < quads) __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                q8_0_q8_0_dot_quad_sve128(aq,
                                          B_q8 + (nn + 0u) * row_bytes,
                                          B_q8 + (nn + 1u) * row_bytes,
                                          B_q8 + (nn + 2u) * row_bytes,
                                          B_q8 + (nn + 3u) * row_bytes,
                                          nb, &C[nn]);
            }
            tail = quads * 4u;
            if ((N - tail) >= 2u) {
                q8_0_q8_0_dot_pair_sve128(aq, B_q8 + tail * row_bytes, B_q8 + (tail + 1u) * row_bytes,
                                          nb, &C[tail], &C[tail + 1u]);
                tail += 2u;
            }
        } else {
            size_t pairs = N / 2;
            const size_t bm_step = 32u; /* L2-resident activation tile */
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
                for (size_t p = 0; p < pairs; p++) {
                    size_t nn = 2 * p;
                    if (p + 2 < pairs) __builtin_prefetch(B_q8 + (nn + 4) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_q8 + nn * row_bytes;
                    const uint8_t *b1 = B_q8 + (nn + 1) * row_bytes;
                    size_t m = m0;
                    for (; m + 3 < m_end; m += 4) {
                        q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0) * ldc + nn], &C[(m + 1) * ldc + nn],
                                                 &C[(m + 2) * ldc + nn], &C[(m + 3) * ldc + nn], 1);
                    }
                    if (m + 3 == m_end) {
                        q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0) * ldc + nn], &C[(m + 1) * ldc + nn],
                                                 &C[(m + 2) * ldc + nn], 1);
                        m += 3;
                    }
                    for (; m + 1 < m_end; m += 2) {
                        q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0) * ldc + nn], &C[(m + 1) * ldc + nn], 1);
                    }
                    for (; m < m_end; m++) {
                        q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb,
                                                  &C[m * ldc + nn], &C[m * ldc + nn + 1]);
                    }
                }
            }
            tail = pairs * 2;
        }
    }
#endif
#if defined(__x86_64__)
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q8;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
#endif
    for (size_t nt = tail; nt < N; nt++) {
        const uint8_t *brow = B_q8 + nt * row_bytes;
        for (size_t m = 0; m < M; m++) {
            const uint8_t *arow = aq + m * row_bytes;
#if defined(__x86_64__)
            if (dot) { C[m*ldc+nt] = dot(arow, brow, nb); continue; }
#endif
            float sum = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                const uint8_t *ab = arow + b * 34;
                const uint8_t *bb = brow + b * 34;
                int sumi = 0;
                const int8_t *aqs = (const int8_t *) (ab + 2);
                const int8_t *bqs = (const int8_t *) (bb + 2);
#ifdef __ARM_FEATURE_SVE
                svint32_t acc = svdup_s32(0);
                for (size_t j = 0; j < 32; j += svcntb()) {
                    svbool_t p = svwhilelt_b8((uint64_t) j, (uint64_t) 32);
                    svint8_t av = svld1_s8(p, aqs + j);
                    svint8_t bv = svld1_s8(p, bqs + j);
                    acc = svdot_s32(acc, av, bv);
                }
                sumi = (int) svaddv_s32(svptrue_b32(), acc);
#else
                for (int j = 0; j < 32; j++) sumi += (int) aqs[j] * (int) bqs[j];
#endif
                sum += (f16_to_f32_fast(rd16(ab)) * f16_to_f32_fast(rd16(bb))) * (float) sumi;
            }
            C[m * ldc + nt] = sum;
        }
    }
    return 0;
}

int matmul_q8_0_prequant_cpu(const uint8_t *aq, const uint8_t *B_q8, float *C,
                            size_t M, size_t N, size_t K) {
    return matmul_q8_0_prequant_cols_cpu(aq, B_q8, C, M, N, N, K);
}

int matmul_multi_q8_0_prequant_cpu(const uint8_t *aq, size_t n_mats,
                                   const uint8_t *const *B_list, const size_t *N_list,
                                   float *const *C_list, size_t M, size_t K) {
    if (!aq || n_mats == 0 || n_mats > 8u || !B_list || !N_list || !C_list ||
        M == 0 || K == 0 || (K % 32u) != 0) return -1;
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx4 && xk->q8_prep) {
        size_t q_offs[9];
        q_offs[0] = 0;
        int all_div4 = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 3u) != 0) {
                all_div4 = 0;
                break;
            }
            q_offs[i + 1u] = q_offs[i] + (N_list[i] / 4u);
        }
        const size_t total_quads = q_offs[n_mats];
        if (all_div4 && total_quads > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            const size_t bm_step = 1024u;
            if (M >= 8u && nb <= 256u && xk->q8_pack8 && xk->q8_pack8x8 && xk->q8_pack8x4) {
                size_t o_offs[9];
                o_offs[0] = 0;
                int all_div8 = 1;
                for (size_t i = 0; i < n_mats; i++) {
                    if ((N_list[i] & 7u) != 0) { all_div8 = 0; break; }
                    o_offs[i + 1u] = o_offs[i] + (N_list[i] / 8u);
                }
                if (all_div8) {
                    const size_t total_octs = o_offs[n_mats];
                    const size_t max_m8 = ((M < bm_step ? M : bm_step) / 8u);
                    int claimed_pk = 0;
                    qwen4_q8_pack8_blk *ap = q8_acquire_pack8_ws(max_m8 * nb, &claimed_pk);
                    if (ap) {
                        float   ad_tail[8 * 256];
                        int32_t as_tail[8 * 256];
                        for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                            const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                            const size_t n_m8  = m_len / 8u;
                            const size_t m8    = n_m8 * 8u;
                            const size_t m_rem = m_len - m8;
                            if (n_m8 > 0) xk->q8_pack8(aq + m0 * row_bytes, row_bytes, m8, nb, ap);
                            if (m_rem > 0) xk->q8_prep(aq + (m0 + m8) * row_bytes, row_bytes, m_rem, nb, ad_tail, as_tail);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_octs * 8u, K))
#endif
                            {
#ifdef _OPENMP
                                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                                int tid = 0, nth = 1;
#endif
                                if (n_m8 > 0) {
                                    size_t o_beg = 0, o_end = total_octs;
                                    qwen4_omp_range(total_octs, tid, nth, &o_beg, &o_end);
                                    size_t mi = 0;
                                    for (size_t o = o_beg; o < o_end; o++) {
                                        while (mi + 1u < n_mats && o >= o_offs[mi + 1u]) mi++;
                                        const size_t nn = 8u * (o - o_offs[mi]);
                                        xk->q8_pack8x8(ap, n_m8, B_list[mi] + nn * row_bytes, nb,
                                                       &C_list[mi][m0 * N_list[mi] + nn], N_list[mi]);
                                    }
                                }
                                if (m_rem > 0) {
                                    size_t q_beg = 0, q_end = total_quads;
                                    qwen4_omp_range(total_quads, tid, nth, &q_beg, &q_end);
                                    size_t mi = 0;
                                    for (size_t q = q_beg; q < q_end; q++) {
                                        while (mi + 1u < n_mats && q >= q_offs[mi + 1u]) mi++;
                                        const size_t nn = 4u * (q - q_offs[mi]);
                                        const size_t ldc = N_list[mi];
                                        const uint8_t *B_q8 = B_list[mi];
                                        float *C = C_list[mi];
                                        const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                                        const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                                        const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                                        const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                                        size_t tm = 0;
                                        for (; tm + 3u < m_rem; tm += 4u) {
                                            xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                                       ad_tail + tm * nb, as_tail + tm * nb,
                                                       b0, b1, b2, b3, nb, 4u,
                                                       &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 1u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 2u) * ldc + nn],
                                                       &C[(m0 + m8 + tm + 3u) * ldc + nn]);
                                        }
                                        if (tm < m_rem) {
                                            const size_t r = m_rem - tm;
                                            xk->q8_mx4(aq + (m0 + m8 + tm) * row_bytes, row_bytes,
                                                       ad_tail + tm * nb, as_tail + tm * nb,
                                                       b0, b1, b2, b3, nb, r,
                                                       &C[(m0 + m8 + tm + 0u) * ldc + nn],
                                                       r > 1u ? &C[(m0 + m8 + tm + 1u) * ldc + nn] : NULL,
                                                       r > 2u ? &C[(m0 + m8 + tm + 2u) * ldc + nn] : NULL,
                                                       NULL);
                                        }
                                    }
                                }
                            }
                        }
                        q8_release_pack8_ws(ap, claimed_pk);
                        return 0;
                    }
                }
            }
            if (M >= 2u && M <= 7u && nb <= 256u && xk->q8_pack4 && xk->q8_pack4x8) {
                int all_oct_m = 1;
                size_t o_offs_m[9] = {0};
                for (size_t i = 0; i < n_mats; i++) {
                    if ((N_list[i] & 7u) != 0u) { all_oct_m = 0; break; }
                    o_offs_m[i + 1u] = o_offs_m[i] + (N_list[i] / 8u);
                }
                if (all_oct_m && o_offs_m[n_mats] > 0) {
                    const size_t total_octs_m = o_offs_m[n_mats];
                    const size_t n_m4 = (M + 3u) / 4u;
                    qwen4_q8_pack4_blk p4_m[2 * 256] __attribute__((aligned(32)));
                    for (size_t mb = 0; mb < n_m4; mb++) {
                        size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                        xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4_m + mb * nb);
                    }
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_octs_m * 8u, K))
#endif
                    {
#ifdef _OPENMP
                        int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                        int tid = 0, nth = 1;
#endif
                        size_t o_beg = 0, o_end = total_octs_m;
                        qwen4_omp_range(total_octs_m, tid, nth, &o_beg, &o_end);
                        size_t mi = 0;
                        for (size_t o = o_beg; o < o_end; o++) {
                            while (mi + 1u < n_mats && o >= o_offs_m[mi + 1u]) mi++;
                            const size_t nn = 8u * (o - o_offs_m[mi]);
                            const uint8_t *B_q8 = B_list[mi];
                            float *C = C_list[mi];
                            const size_t ldc = N_list[mi];
                            if (o + 1u < o_offs_m[mi + 1u]) {
                                __builtin_prefetch(B_q8 + (nn + 8u) * row_bytes, 0, 0);
                            }
                            for (size_t mb = 0; mb < n_m4; mb++) {
                                size_t m0 = mb * 4u;
                                size_t vm = (m0 + 4u <= M) ? 4u : (M - m0);
                                xk->q8_pack4x8(p4_m + mb * nb, vm, B_q8 + nn * row_bytes,
                                               row_bytes, nb, &C[m0 * ldc + nn], ldc);
                            }
                        }
                    }
                    return 0;
                }
            }
            float   ad_stk[32 * 256];
            int32_t as_stk[32 * 256];
            const size_t need = (M < bm_step ? M : bm_step) * nb;
            float   *ad_buf = need <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(need * sizeof(float));
            int32_t *as_buf = need <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(need * sizeof(int32_t));
            if (!ad_buf || !as_buf) {
                if (ad_buf != ad_stk) free(ad_buf);
                if (as_buf != as_stk) free(as_buf);
                return -1;
            }
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step < M) ? bm_step : (M - m0);
                xk->q8_prep(aq + m0 * row_bytes, row_bytes, m_len, nb, ad_buf, as_buf);
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(total_quads * 4u, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
                    int nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    size_t q_beg = 0, q_end = total_quads;
                    qwen4_omp_range(total_quads, tid, nth, &q_beg, &q_end);
                    size_t mi = 0;
                    for (size_t q = q_beg; q < q_end; q++) {
                        while (mi + 1u < n_mats && q >= q_offs[mi + 1u]) mi++;
                        const size_t lq = q - q_offs[mi];
                        const size_t nn = 4u * lq;
                        const size_t ldc = N_list[mi];
                        const uint8_t *B_q8 = B_list[mi];
                        float *C = C_list[mi];
                        if (q + 1u < q_offs[mi + 1u]) {
                            __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                        }
                        const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                        const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                        const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                        size_t m = 0;
                        if (xk->q8_mx8) {
                            for (; m + 7u < m_len; m += 8u) {
                                xk->q8_mx8(aq + (m0 + m) * row_bytes, row_bytes,
                                           ad_buf + m * nb, as_buf + m * nb,
                                           b0, b1, b2, b3, nb,
                                           &C[(m0 + m) * ldc + nn], ldc);
                            }
                        }
                        for (; m + 3u < m_len; m += 4u) {
                            xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                       b0, b1, b2, b3, nb, 4u,
                                       &C[(m0 + m + 0u) * ldc + nn], &C[(m0 + m + 1u) * ldc + nn],
                                       &C[(m0 + m + 2u) * ldc + nn], &C[(m0 + m + 3u) * ldc + nn]);
                        }
                        if (m < m_len) {
                            const size_t rem = m_len - m;
                            xk->q8_mx4(aq + (m0 + m) * row_bytes, row_bytes, ad_buf + m * nb, as_buf + m * nb,
                                       b0, b1, b2, b3, nb, rem,
                                       &C[(m0 + m + 0u) * ldc + nn],
                                       rem > 1u ? &C[(m0 + m + 1u) * ldc + nn] : NULL,
                                       rem > 2u ? &C[(m0 + m + 2u) * ldc + nn] : NULL,
                                       NULL);
                        }
                    }
                }
            }
            if (ad_buf != ad_stk) free(ad_buf);
            if (as_buf != as_stk) free(as_buf);
            return 0;
        }
    }
#elif defined(__ARM_FEATURE_SVE)
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (K / 32u) <= 256u) {
        size_t q_offs[9] = {0};
        int all_div4 = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 3u) != 0u) {
                all_div4 = 0;
                break;
            }
            q_offs[i + 1u] = q_offs[i] + (N_list[i] / 4u);
        }
        const size_t total_quads = q_offs[n_mats];
        if (all_div4 && total_quads > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            const size_t bm_step = 64u;
            cix_q8_pack2_blk pk_stk[32 * 256];
            int nonfinite = 0;
            for (size_t m0 = 0; m0 < M; m0 += bm_step) {
                const size_t m_len = (m0 + bm_step <= M) ? bm_step : (M - m0);
                const size_t n_mp  = (m_len + 1u) / 2u;
                for (size_t mp = 0; mp < n_mp; mp++) {
                    size_t rm = m0 + 2u * mp;
                    size_t vm = (rm + 2u <= m0 + m_len) ? 2u : 1u;
                    cix_q8_pack2(aq + rm * row_bytes, row_bytes, vm, nb, pk_stk + mp * nb);
                }
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (QUANT_CAN_OMP(total_quads * 4u, K))
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                    int tid = 0, nth = 1;
#endif
                    size_t q_beg = 0, q_end = total_quads;
                    qwen4_omp_range(total_quads, tid, nth, &q_beg, &q_end);
                    size_t mi = 0;
                    for (size_t q = q_beg; q < q_end; q++) {
                        while (mi + 1u < n_mats && q >= q_offs[mi + 1u]) mi++;
                        const size_t nn  = 4u * (q - q_offs[mi]);
                        const size_t ldc = N_list[mi];
                        const uint8_t *B_q8 = B_list[mi];
                        float *C = C_list[mi];
                        const uint8_t *b0 = B_q8 + (nn + 0u) * row_bytes;
                        const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                        const uint8_t *b2 = B_q8 + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_q8 + (nn + 3u) * row_bytes;
                        size_t m = 0;
                        for (; m + 7u < m_len; m += 8u) {
                            cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, 8u,
                                                 b0, b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                        }
                        if (m < m_len) {
                            cix_q8_pack_mx4_i8mm(pk_stk + (m / 2u) * nb, nb, m_len - m,
                                                 b0, b1, b2, b3, nb, &C[(m0 + m) * ldc + nn], ldc);
                        }
                        for (size_t r = 0; r < m_len; r++) {
                            for (size_t c = 0; c < 4u; c++) {
                                if (!isfinite(C[(m0 + r) * ldc + nn + c])) nonfinite = 1;
                            }
                        }
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
#endif
    if (svcntb() == 16) {
        size_t p_offs[9] = {0};
        int all_even = 1;
        for (size_t i = 0; i < n_mats; i++) {
            if (!B_list[i] || !C_list[i] || N_list[i] == 0 || (N_list[i] & 1u) != 0) {
                all_even = 0;
                break;
            }
            p_offs[i + 1u] = p_offs[i] + (N_list[i] / 2u);
        }
        const size_t total_pairs = p_offs[n_mats];
        if (all_even && total_pairs > 0) {
            const size_t nb = K / 32u;
            const size_t row_bytes = nb * 34u;
            int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (QUANT_CAN_OMP(total_pairs * 2u, K))
#endif
            {
#ifdef _OPENMP
                int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
                int tid = 0, nth = 1;
#endif
                size_t p_beg = 0, p_end = total_pairs;
                qwen4_omp_range(total_pairs, tid, nth, &p_beg, &p_end);
                size_t mi = 0;
                for (size_t p = p_beg; p < p_end; p++) {
                    while (mi + 1u < n_mats && p >= p_offs[mi + 1u]) mi++;
                    const size_t nn  = 2u * (p - p_offs[mi]);
                    const size_t ldc = N_list[mi];
                    const uint8_t *b0 = B_list[mi] + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_list[mi] + (nn + 1u) * row_bytes;
                    float *C = C_list[mi];
                    if (M == 1u && qwen4_compact_hc_enabled() && p + 1u < p_end && (p + 1u) < p_offs[mi + 1u]) {
                        const uint8_t *b2 = B_list[mi] + (nn + 2u) * row_bytes;
                        const uint8_t *b3 = B_list[mi] + (nn + 3u) * row_bytes;
                        q8_0_q8_0_dot_quad_sve128(aq, b0, b1, b2, b3, nb, &C[nn]);
                        for (size_t d = 0; d < 4u; d++) {
                            if (!isfinite(C[nn + d])) nonfinite = 1;
                        }
                        p++;
                        continue;
                    }
                    size_t m = 0;
                    for (; m + 3u < M; m += 4u) {
                        q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn],
                                                 &C[(m + 2u) * ldc + nn], &C[(m + 3u) * ldc + nn], 1u);
                    }
                    if (M - m == 3u) {
                        q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn],
                                                 &C[(m + 2u) * ldc + nn], 1u);
                    } else if (M - m == 2u) {
                        q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                                 &C[(m + 0u) * ldc + nn], &C[(m + 1u) * ldc + nn], 1u);
                    } else if (M - m == 1u) {
                        q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb,
                                                  &C[m * ldc + nn + 0u], &C[m * ldc + nn + 1u]);
                    }
                    for (size_t r = 0; r < M; r++) {
                        if (!isfinite(C[r * ldc + nn]) || !isfinite(C[r * ldc + nn + 1u])) nonfinite = 1;
                    }
                }
            }
            return nonfinite ? -1 : 0;
        }
    }
#endif
    for (size_t i = 0; i < n_mats; i++) {
        if (matmul_q8_0_prequant_cpu(aq, B_list[i], C_list[i], M, N_list[i], K) != 0)
            return -1;
    }
    return 0;
}

int matmul_q8_0_f32_cols_cpu(const float *A, const uint8_t *B_q8, float *C,
                             size_t M, size_t N, size_t K, size_t col_beg, size_t col_end) {
    if (!A || !B_q8 || !C || M == 0 || N == 0 || K == 0 || (K % 32) != 0) return -1;
    if (col_beg >= col_end || col_end > N || C == A || M > SIZE_MAX / N) return -1;
    const size_t row_bytes = (K / 32u) * 34u;
    const size_t total_bytes = M * row_bytes;
    uint8_t stack_buf[16384];
    int claimed_aq = 0;
    uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : q8_acquire_aq_ws(total_bytes, &claimed_aq);
    if (!aq) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && M >= 16u)
#endif
    for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
    int rc = matmul_q8_0_prequant_cols_cpu(aq, B_q8 + col_beg * row_bytes,
                                           C + col_beg, M, col_end - col_beg, N, K);
    if (aq != stack_buf) q8_release_aq_ws(aq, claimed_aq);
    return rc;
}

int matmul_q8_0_f32(const float *A, const uint8_t *B_q8, float *C,
                    size_t M, size_t N, size_t K) {
    if (!A || !B_q8 || !C || M == 0 || N == 0 || K == 0 || (K % 32) != 0) return -1;
    if (C == A || M > SIZE_MAX / N || M > SIZE_MAX / (K / 32 * 34)) return -1;

    size_t row_bytes = (K / 32) * 34;
    size_t total_bytes = M * row_bytes;
    uint8_t stack_buf[16384];
    int claimed_aq = 0;
    uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : q8_acquire_aq_ws(total_bytes, &claimed_aq);
    if (!aq) return -1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && M >= 16)
#endif
    for (size_t m = 0; m < M; m++) {
        q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
    }
    int rc = matmul_q8_0_prequant(aq, B_q8, C, M, N, K);
    if (aq != stack_buf) q8_release_aq_ws(aq, claimed_aq);
    return rc;
}

int matmul_q8_0_argmax_cols_cpu(const float *A, const uint8_t *B_q8,
                                size_t M, size_t K, size_t col_beg, size_t col_end,
                                float *out_vals, int *out_ids) {
    if (!A || !B_q8 || !out_vals || !out_ids || M == 0 || K == 0 || (K % 32) != 0) return -1;
    if (col_beg >= col_end || col_end > (size_t) INT_MAX || M > SIZE_MAX / (K / 32 * 34)) return -1;
    const size_t N = col_end - col_beg;
    const uint8_t *B_sub = B_q8 + col_beg * ((K / 32u) * 34u);

#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx4 && xk->q8_prep && (N % 4u) == 0u) {
        const size_t nb = K / 32u;
        const size_t row_bytes = nb * 34u;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        float   ad_stk[8 * 256];
        int32_t as_stk[8 * 256];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        float   *ad = (M * nb) <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(M * nb * sizeof(float));
        int32_t *as = (M * nb) <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(M * nb * sizeof(int32_t));
        if (!aq || !ad || !as) {
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
        xk->q8_prep(aq, row_bytes, M, nb, ad, as);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[32 * 32];
        int   thr_ids[32 * 32];
        const size_t n_slots = (size_t) max_th * M;
        float *tvals = n_slots <= 1024u ? thr_vals : malloc(n_slots * sizeof(float));
        int   *tids  = n_slots <= 1024u ? thr_ids  : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids  != thr_ids)  free(tids);
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) { tvals[i] = -INFINITY; tids[i] = -1; }

        const size_t quads = N / 4u;
        const int use_p4_arg = (M >= 2u && M <= 7u && nb <= 256u && (N % 8u) == 0u &&
                                xk->q8_pack4 && xk->q8_pack4x8);
        qwen4_q8_pack4_blk p4_arg[2 * 256] __attribute__((aligned(32)));
        const size_t n_m4_arg = (M + 3u) / 4u;
        if (use_p4_arg) {
            for (size_t mb = 0; mb < n_m4_arg; mb++) {
                size_t vm = (mb * 4u + 4u <= M) ? 4u : (M - mb * 4u);
                xk->q8_pack4(aq + mb * 4u * row_bytes, row_bytes, vm, nb, p4_arg + mb * nb);
            }
        }
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_nonfinite) if (!omp_in_parallel() && quads >= 128u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            float *my_val = tvals + (size_t) tid * M;
            int   *my_id  = tids  + (size_t) tid * M;

            if (use_p4_arg) {
                const size_t noct = N / 8u;
                size_t o_beg = 0, o_end = noct;
                qwen4_omp_range(noct, tid, nth, &o_beg, &o_end);
                for (size_t o = o_beg; o < o_end; o++) {
                    const size_t nn = 8u * o;
                    if (o + 1u < o_end) __builtin_prefetch(B_sub + (nn + 8u) * row_bytes, 0, 0);
                    const int gid0 = (int)(col_beg + nn);
                    for (size_t mb = 0; mb < n_m4_arg; mb++) {
                        size_t m0 = mb * 4u;
                        size_t vm = (m0 + 4u <= M) ? 4u : (M - m0);
                        float c8[4][8];
                        xk->q8_pack4x8(p4_arg + mb * nb, vm, B_sub + nn * row_bytes,
                                       row_bytes, nb, c8[0], 8u);
                        for (size_t r = 0; r < vm; r++) {
                            for (int j = 0; j < 8; j++) {
                                float vj = c8[r][j];
                                if (!isfinite(vj)) { any_nonfinite = 1; continue; }
                                if (vj > my_val[m0 + r]) { my_val[m0 + r] = vj; my_id[m0 + r] = gid0 + j; }
                            }
                        }
                    }
                }
            } else {
                size_t q_beg = 0, q_end = quads;
                qwen4_omp_range(quads, tid, nth, &q_beg, &q_end);
                for (size_t q = q_beg; q < q_end; q++) {
                    size_t nn = 4u * q;
                    if (q + 1u < q_end) __builtin_prefetch(B_sub + (nn + 4u) * row_bytes, 0, 0);
                    const uint8_t *b0 = B_sub + (nn + 0u) * row_bytes;
                    const uint8_t *b1 = B_sub + (nn + 1u) * row_bytes;
                    const uint8_t *b2 = B_sub + (nn + 2u) * row_bytes;
                    const uint8_t *b3 = B_sub + (nn + 3u) * row_bytes;
                    const int gid0 = (int)(col_beg + nn);
                    size_t m = 0;
                    for (; m < M; ) {
                        size_t step = (M - m >= 4u) ? 4u : (M - m);
                        float c[4][4];
                        xk->q8_mx4(aq + m * row_bytes, row_bytes, ad + m * nb, as + m * nb,
                                   b0, b1, b2, b3, nb, step, c[0], c[1], c[2], c[3]);
                        for (size_t r = 0; r < step; r++) {
                            for (int j = 0; j < 4; j++) {
                                float vj = c[r][j];
                                if (!isfinite(vj)) { any_nonfinite = 1; continue; }
                                if (vj > my_val[m + r]) { my_val[m + r] = vj; my_id[m + r] = gid0 + j; }
                            }
                        }
                        m += step;
                    }
                }
            }
        }

        if (!any_nonfinite) {
            for (size_t m = 0; m < M; m++) {
                float best_v = -INFINITY;
                int best_i = (int) col_beg;
                for (int t = 0; t < max_th; t++) {
                    int id = tids[(size_t) t * M + m];
                    float v = tvals[(size_t) t * M + m];
                    if (id >= 0 && v > best_v) { best_v = v; best_i = id; }
                }
                out_vals[m] = best_v;
                out_ids[m]  = best_i;
            }
        }

        if (tvals != thr_vals) free(tvals);
        if (tids  != thr_ids)  free(tids);
        if (aq != stack_buf) free(aq);
        if (ad != ad_stk) free(ad);
        if (as != as_stk) free(as);
        return any_nonfinite ? -1 : 0;
    }
#endif
    float *tmp_c = malloc(M * N * sizeof(float));
    if (!tmp_c) return -1;
    int rc = matmul_q8_0_f32(A, B_sub, tmp_c, M, N, K);
    if (rc == 0) {
        for (size_t m = 0; m < M; m++) {
            const float *row = tmp_c + m * N;
            float best_v = row[0];
            int best_i = (int) col_beg;
            if (!isfinite(best_v)) { rc = -1; break; }
            for (size_t v = 1; v < N; v++) {
                if (!isfinite(row[v])) { rc = -1; break; }
                if (row[v] > best_v) { best_v = row[v]; best_i = (int)(col_beg + v); }
            }
            if (rc != 0) break;
            out_vals[m] = best_v;
            out_ids[m]  = best_i;
        }
    }
    free(tmp_c);
    return rc;
}

int matmul_q8_0_argmax_rows(const float *A, const uint8_t *B_q8,
                            size_t M, size_t N, size_t K, int *out_argmax) {
    if (!A || !B_q8 || !out_argmax || M == 0 || N == 0 || K == 0 || (K % 32) != 0) return -1;
    if (N > (size_t) INT_MAX || M > SIZE_MAX / (K / 32 * 34)) return -1;
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk_arg = qwen4_x86_get_kernels();
    if (xk_arg->q8_mx4 && xk_arg->q8_prep && (N % 4u) == 0u) {
        float v_stk[32];
        float *v_buf = M <= 32u ? v_stk : malloc(M * sizeof(float));
        if (!v_buf) return -1;
        int rc = matmul_q8_0_argmax_cols_cpu(A, B_q8, M, K, 0u, N, v_buf, out_argmax);
        if (v_buf != v_stk) free(v_buf);
        return rc;
    }
#endif

#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (xk->q8_mx2 && xk->q8_prep && (N % 2u) == 0u) {
        const size_t nb = K / 32u;
        const size_t row_bytes = nb * 34u;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        float   ad_stk[8 * 256];
        int32_t as_stk[8 * 256];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        float   *ad = (M * nb) <= (sizeof(ad_stk) / sizeof(ad_stk[0])) ? ad_stk : malloc(M * nb * sizeof(float));
        int32_t *as = (M * nb) <= (sizeof(as_stk) / sizeof(as_stk[0])) ? as_stk : malloc(M * nb * sizeof(int32_t));
        if (!aq || !ad || !as) {
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);
        xk->q8_prep(aq, row_bytes, M, nb, ad, as);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[32 * 32];
        int   thr_ids[32 * 32];
        const size_t n_slots = (size_t) max_th * M;
        float *tvals = n_slots <= 1024u ? thr_vals : malloc(n_slots * sizeof(float));
        int   *tids  = n_slots <= 1024u ? thr_ids  : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids  != thr_ids)  free(tids);
            if (aq != stack_buf) free(aq);
            if (ad != ad_stk) free(ad);
            if (as != as_stk) free(as);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) { tvals[i] = -INFINITY; tids[i] = -1; }

        const size_t pairs = N / 2u;
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_nonfinite) if (!omp_in_parallel() && pairs >= 256u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = pairs;
            qwen4_omp_range(pairs, tid, nth, &p_beg, &p_end);
            float *my_val = tvals + (size_t) tid * M;
            int   *my_id  = tids  + (size_t) tid * M;

            for (size_t p = p_beg; p < p_end; p++) {
                size_t nn = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q8 + (nn + 4u) * row_bytes, 0, 0);
                const uint8_t *b0 = B_q8 + nn * row_bytes;
                const uint8_t *b1 = B_q8 + (nn + 1u) * row_bytes;
                size_t m = 0;
                for (; m < M; ) {
                    size_t step = (M - m >= 4u) ? 4u : (M - m);
                    float c[4][2];
                    xk->q8_mx2(aq + m * row_bytes, row_bytes, ad + m * nb, as + m * nb,
                               b0, b1, nb, step, c[0], c[1], c[2], c[3], 1u);
                    for (size_t r = 0; r < step; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) { any_nonfinite = 1; continue; }
                        if (v0 > my_val[m + r]) { my_val[m + r] = v0; my_id[m + r] = (int) nn; }
                        if (v1 > my_val[m + r]) { my_val[m + r] = v1; my_id[m + r] = (int)(nn + 1u); }
                    }
                    m += step;
                }
            }
        }

        if (!any_nonfinite) {
            for (size_t m = 0; m < M; m++) {
                float best_v = -INFINITY;
                int best_i = 0;
                for (int t = 0; t < max_th; t++) {
                    int id = tids[(size_t) t * M + m];
                    float v = tvals[(size_t) t * M + m];
                    if (id >= 0 && v > best_v) { best_v = v; best_i = id; }
                }
                out_argmax[m] = best_i;
            }
        }

        if (tvals != thr_vals) free(tvals);
        if (tids  != thr_ids)  free(tids);
        if (aq != stack_buf) free(aq);
        if (ad != ad_stk) free(ad);
        if (as != as_stk) free(as);
        return any_nonfinite ? -1 : 0;
    }
#endif

#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16 && (N % 2) == 0) {
        const size_t nb = K / 32;
        const size_t row_bytes = nb * 34;
        const size_t total_bytes = M * row_bytes;
        uint8_t stack_buf[16384];
        uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
        if (!aq) return -1;
        for (size_t m = 0; m < M; m++) q8_0_quant_row(A + m * K, aq + m * row_bytes, K);

#ifdef _OPENMP
        int max_th = omp_get_max_threads();
        if (max_th < 1) max_th = 1;
#else
        const int max_th = 1;
#endif
        float thr_vals[16 * 32];
        int   thr_ids[16 * 32];
        const size_t n_slots = (size_t) max_th * M;
        float *tvals = n_slots <= 512u ? thr_vals : malloc(n_slots * sizeof(float));
        int   *tids  = n_slots <= 512u ? thr_ids  : malloc(n_slots * sizeof(int));
        if (!tvals || !tids) {
            if (tvals != thr_vals) free(tvals);
            if (tids  != thr_ids)  free(tids);
            if (aq    != stack_buf) free(aq);
            return -1;
        }
        for (size_t i = 0; i < n_slots; i++) {
            tvals[i] = -INFINITY;
            tids[i] = -1;
        }

        const size_t pairs = N / 2;
        int any_nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:any_nonfinite) if (!omp_in_parallel() && pairs >= 256)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
            int nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = (pairs * (size_t) tid) / (size_t) nth;
            size_t p_end = (pairs * (size_t) (tid + 1)) / (size_t) nth;
            float *my_val = tvals + (size_t) tid * M;
            int   *my_id  = tids  + (size_t) tid * M;

            for (size_t p = p_beg; p < p_end; p++) {
                size_t nn = 2 * p;
                if (p + 2 < p_end) __builtin_prefetch(B_q8 + (nn + 4) * row_bytes, 0, 0);
                const uint8_t *b0 = B_q8 + nn * row_bytes;
                const uint8_t *b1 = B_q8 + (nn + 1) * row_bytes;
                size_t m = 0;
                for (; m + 3 < M; m += 4) {
                    float c[4][2];
                    q8_0_q8_0_dot_4x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                             c[0], c[1], c[2], c[3], 1);
                    for (size_t r = 0; r < 4; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) { any_nonfinite = 1; continue; }
                        if (v0 > my_val[m + r]) { my_val[m + r] = v0; my_id[m + r] = (int) nn; }
                        if (v1 > my_val[m + r]) { my_val[m + r] = v1; my_id[m + r] = (int) (nn + 1); }
                    }
                }
                if (m + 3 == M) {
                    float c[3][2];
                    q8_0_q8_0_dot_3x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                             c[0], c[1], c[2], 1);
                    for (size_t r = 0; r < 3; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) { any_nonfinite = 1; continue; }
                        if (v0 > my_val[m + r]) { my_val[m + r] = v0; my_id[m + r] = (int) nn; }
                        if (v1 > my_val[m + r]) { my_val[m + r] = v1; my_id[m + r] = (int) (nn + 1); }
                    }
                    m += 3;
                }
                for (; m + 1 < M; m += 2) {
                    float c[2][2];
                    q8_0_q8_0_dot_2x2_sve128(aq + m * row_bytes, row_bytes, b0, b1, nb,
                                             c[0], c[1], 1);
                    for (size_t r = 0; r < 2; r++) {
                        float v0 = c[r][0], v1 = c[r][1];
                        if (!isfinite(v0) || !isfinite(v1)) { any_nonfinite = 1; continue; }
                        if (v0 > my_val[m + r]) { my_val[m + r] = v0; my_id[m + r] = (int) nn; }
                        if (v1 > my_val[m + r]) { my_val[m + r] = v1; my_id[m + r] = (int) (nn + 1); }
                    }
                }
                for (; m < M; m++) {
                    float v0, v1;
                    q8_0_q8_0_dot_pair_sve128(aq + m * row_bytes, b0, b1, nb, &v0, &v1);
                    if (!isfinite(v0) || !isfinite(v1)) { any_nonfinite = 1; continue; }
                    if (v0 > my_val[m]) { my_val[m] = v0; my_id[m] = (int) nn; }
                    if (v1 > my_val[m]) { my_val[m] = v1; my_id[m] = (int) (nn + 1); }
                }
            }
        }

        if (!any_nonfinite) {
            for (size_t m = 0; m < M; m++) {
                float best_v = -INFINITY;
                int best_i = 0;
                for (int t = 0; t < max_th; t++) {
                    int id = tids[(size_t) t * M + m];
                    float v = tvals[(size_t) t * M + m];
                    if (id >= 0 && v > best_v) {
                        best_v = v;
                        best_i = id;
                    }
                }
                out_argmax[m] = best_i;
            }
        }

        if (tvals != thr_vals) free(tvals);
        if (tids  != thr_ids)  free(tids);
        if (aq    != stack_buf) free(aq);
        return any_nonfinite ? -1 : 0;
    }
#endif
    {
        float *tmp = malloc(M * N * sizeof(float));
        if (!tmp) return -1;
        if (matmul_q8_0_f32(A, B_q8, tmp, M, N, K) != 0) { free(tmp); return -1; }
        for (size_t m = 0; m < M; m++) {
            const float *row = tmp + m * N;
            if (!isfinite(row[0])) { free(tmp); return -1; }
            int best = 0;
            float best_v = row[0];
            for (size_t n = 1; n < N; n++) {
                if (!isfinite(row[n])) { free(tmp); return -1; }
                if (row[n] > best_v) { best_v = row[n]; best = (int) n; }
            }
            out_argmax[m] = best;
        }
        free(tmp);
        return 0;
    }
}

int matmul_f32_q8k_graph(const float *A, const float *B_f32, float *C,
                         size_t M, size_t N, size_t K) {
    if (!A || !B_f32 || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
    if (C == A || C == B_f32 || M > SIZE_MAX / K) return -1;
    float *aq = malloc(M * K * sizeof(float));
    if (!aq) return -1;
    for (size_t m = 0; m < M; m++) {
        const float *src = A + m * K;
        float *dst = aq + m * K;
        for (size_t b = 0; b < K / 256; b++) {
            const float *x = src + b * 256;
            float *y = dst + b * 256;
            float amax = 0.0f, vmax = 0.0f;
            for (int j = 0; j < 256; j++) {
                float ax = fabsf(x[j]);
                if (ax > amax) { amax = ax; vmax = x[j]; }
            }
            if (amax == 0.0f) { memset(y, 0, 256 * sizeof(float)); continue; }
            float iscale = -127.0f / vmax;
            float d = 1.0f / iscale;
            for (int j = 0; j < 256; j++) {
                int q = (int) roundf(iscale * x[j]);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                y[j] = d * (float) q;
            }
        }
    }
    int rc = matmul_f32(aq, B_f32, C, M, N, K);
    free(aq);
    return rc;
}

void q8k_quant_row(const float *x, uint8_t *out, size_t K) {
#if defined(__x86_64__)
    qwen4_q8_quant_fn qfn = qwen4_x86_get_kernels()->q8k_quant;
    if (qfn) { qfn(x, out, K); return; }
#elif defined(__aarch64__)
    if (qwen4_compact_hc_enabled()) {
    for (size_t b = 0; b < K / 256u; b++) {
        const float *in = x + b * 256u;
        uint8_t *blk = out + b * 292u;
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = vdupq_n_f32(0.0f);
        float32x4_t m2 = vdupq_n_f32(0.0f), m3 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 256; j += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(in + j +  0)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(in + j +  4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(in + j +  8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(in + j + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (amax == 0.0f) { memset(blk, 0, 292u); continue; }
        /* Preserve exact first-occurrence tie-break of `if (fabsf(in[j]) > amax)` */
        float vmax = 0.0f;
        float32x4_t vamax = vdupq_n_f32(amax);
        for (int j = 0; j < 256; j += 4) {
            uint32x4_t eq = vceqq_f32(vabsq_f32(vld1q_f32(in + j)), vamax);
            if (vmaxvq_u32(eq) != 0u) {
                for (int l = 0; l < 4; l++) {
                    if (fabsf(in[j + l]) == amax) { vmax = in[j + l]; break; }
                }
                break;
            }
        }
        float iscale = -127.0f / vmax;
        float d = 1.0f / iscale;
        memcpy(blk, &d, 4u);
        int8_t  *qs    = (int8_t *) (blk + 4u);
        int16_t *bsums = (int16_t *) (blk + 260u);
        float32x4_t vis = vdupq_n_f32(iscale);
        for (int g = 0; g < 16; g++) {
            const float *p = in + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  0), vis));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  4), vis));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p +  8), vis));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vis));
            int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            int8x16_t b8 = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
            vst1q_s8(qs + g * 16, b8);
            bsums[g] = vaddlvq_s8(b8);
        }
    }
    return;
    }
#endif
    for (size_t b = 0; b < K / 256; b++) {
        const float *in = x + b * 256;
        uint8_t *blk = out + b * 292;
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 256; j++) {
            float ax = fabsf(in[j]);
            if (ax > amax) { amax = ax; vmax = in[j]; }
        }
        if (amax == 0.0f) { memset(blk, 0, 292); continue; }
        float iscale = -127.0f / vmax;
        float d = 1.0f / iscale;
        memcpy(blk, &d, 4);
        int8_t *qs = (int8_t *) (blk + 4);
        int16_t *bsums = (int16_t *) (blk + 260);
        for (int j = 0; j < 256; j++) {
            int q = (int) nearbyintf(iscale * in[j]);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            qs[j] = (int8_t) q;
        }
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int k = 0; k < 16; k++) sum += qs[j * 16 + k];
            bsums[j] = (int16_t) sum;
        }
    }
}

static float q2k_q8k_dot(const uint8_t *q2, const uint8_t *q8, size_t blocks) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) return q2k_q8k_dot_sve128(q2, q8, blocks);
#endif
#if defined(__x86_64__)
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q2k;
    if (dot) return dot(q2, q8, blocks);
#endif
    double sumf = 0.0;
    for (size_t ib = 0; ib < blocks; ib++) {
        const uint8_t *x = q2 + ib * 84;
        const uint8_t *y = q8 + ib * 292;
        const int8_t *yi = (const int8_t *) (y + 4);
        const int16_t *bs = (const int16_t *) (y + 260);
        float yd; memcpy(&yd, y, 4);
        float xd = q4k_f16_to_f32(rd16(x + 80));
        float xmin = q4k_f16_to_f32(rd16(x + 82));
        int summs = 0;
        for (int j = 0; j < 16; j++) summs += (int) bs[j] * (x[j] >> 4);
        int isum = 0, is = 0;
        const uint8_t *q = x + 16;
        const int8_t *q8p = yi;
        for (int k = 0; k < 2; k++) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                int scale = x[is++] & 15, sub = 0;
                for (int l = 0; l < 16; l++) sub += (int) q8p[l] * ((q[l] >> shift) & 3);
                isum += scale * sub;
                scale = x[is++] & 15; sub = 0;
                for (int l = 16; l < 32; l++) sub += (int) q8p[l] * ((q[l] >> shift) & 3);
                isum += scale * sub;
                shift += 2; q8p += 32;
            }
            q += 32;
        }
        sumf += (double) yd * (double) xd * (double) isum - (double) yd * (double) xmin * (double) summs;
    }
    return (float) sumf;
}

static float q4k_q8k_dot(const uint8_t *q4, const uint8_t *q8, size_t blocks) {
#ifdef __ARM_FEATURE_SVE
    if (svcntb() == 16) return q4k_q8k_dot_sve128(q4, q8, blocks);
#endif
#if defined(__x86_64__)
    qwen4_quant_dot dot = qwen4_x86_get_kernels()->q4k;
    if (dot) return dot(q4, q8, blocks);
#endif
    double sums[8] = {0};
    double sub = 0.0;
    for (size_t ib = 0; ib < blocks; ib++) {
        uint8_t u[256]; float a[8], b[8];
        q4k_superblock(q4 + ib * 144, u, a, b);
        const uint8_t *qy = q8 + ib * 292;
        const int8_t *yi = (const int8_t *) (qy + 4);
        float yd; memcpy(&yd, qy, 4);
        int32_t aux[8] = {0};
        for (int sb = 0; sb < 8; sb++) {
            int sumq = 0;
            for (int j = 0; j < 32; j++) sumq += (int) yi[sb * 32 + j];
            sub += (double) b[sb] * (double) yd * (double) sumq;
            for (int j = 0; j < 32; j++) aux[sb] += (int) yi[sb * 32 + j] * (int) u[sb * 32 + j];
        }
        for (int j = 0; j < 8; j++) sums[j] += (double) yd * (double) a[j] * (double) aux[j];
    }
    for (int j = 0; j < 8; j++) sub += sums[j];
    return (float) sub;
}

int matmul_dual_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                 float *C0, float *C1, size_t M, size_t N, size_t K) {
    if (!A_q8k || !B0 || !B1 || !C0 || !C1 || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
#if defined(__x86_64__)
    const size_t nb = K / 256u;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= 512u)) && (N & 3u) == 0u && nb <= 8u && xk->q2k_dual_fast) {
        return xk->q2k_dual_fast(A_q8k, B0, B1, C0, C1, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N & 3u) == 0u && xk->q2k_mx4) {
        const size_t nq  = N / 4u;
        const size_t tot = nq * 2u;
        const size_t rb  = nb * 84u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gq = g_beg; gq < g_end; gq++) {
                const uint8_t *Bm = (gq < nq) ? B0 : B1;
                float *Cm = (gq < nq) ? C0 : C1;
                const size_t q = (gq < nq) ? gq : (gq - nq);
                const size_t n = 4u * q;
                xk->q2k_mx4(A_q8k, rba, M,
                            Bm + (n + 0u) * rb, Bm + (n + 1u) * rb,
                            Bm + (n + 2u) * rb, Bm + (n + 3u) * rb,
                            nb, &Cm[n], N);
            }
        }
        return 0;
    }
#elif defined(__ARM_FEATURE_SVE)
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && (K / 256u) <= 8u) {
        return cix_q2k_dual_mm_i8mm(A_q8k, B0, B1, C0, C1, M, N, K / 256u);
    }
#endif
    if (svcntb() == 16 && M >= 1u && M <= 4u && (N & 1u) == 0u &&
        (!qwen4_compact_hc_enabled() || M == 1u)) {
        const size_t nb  = K / 256u;
        const size_t np  = N / 2u;
        const size_t tot = np * 2u;
        const size_t rb  = nb * 84u;
        const size_t rba = nb * 292u;
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gp = g_beg; gp < g_end; gp++) {
                const uint8_t *Bm = (gp < np) ? B0 : B1;
                float *Cm = (gp < np) ? C0 : C1;
                const size_t n = 2u * ((gp < np) ? gp : (gp - np));
                const uint8_t *b0 = Bm + (n + 0u) * rb;
                const uint8_t *b1 = Bm + (n + 1u) * rb;
                if (M == 1u) {
                    q2k_q8k_dot_pair_sve128(b0, b1, A_q8k, nb, &Cm[n + 0u], &Cm[n + 1u]);
                } else if (M == 2u) {
                    float o0[2], o1[2];
                    q2k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0]; Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1]; Cm[1u * N + n + 1u] = o1[1];
                } else if (M == 3u) {
                    float o0[2], o1[2];
                    q2k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0]; Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1]; Cm[1u * N + n + 1u] = o1[1];
                    q2k_q8k_dot_pair_sve128(b0, b1, A_q8k + 2u * rba, nb,
                                            &Cm[2u * N + n + 0u], &Cm[2u * N + n + 1u]);
                } else {
                    float o0[4], o1[4];
                    q2k_q8k_dot_4x1_sve128(b0, A_q8k, rba, nb, o0);
                    q2k_q8k_dot_4x1_sve128(b1, A_q8k, rba, nb, o1);
                    for (size_t r = 0; r < 4u; r++) {
                        Cm[r * N + n + 0u] = o0[r];
                        Cm[r * N + n + 1u] = o1[r];
                    }
                }
                for (size_t r = 0; r < M; r++) {
                    if (!isfinite(Cm[r * N + n + 0u]) || !isfinite(Cm[r * N + n + 1u])) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
    if (matmul_q2k_q8k_prequant(A_q8k, B0, C0, M, N, K) != 0) return -1;
    return matmul_q2k_q8k_prequant(A_q8k, B1, C1, M, N, K);
}

int matmul_dual_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B0, const uint8_t *B1,
                                 float *C0, float *C1, size_t M, size_t N, size_t K) {
    if (!A_q8k || !B0 || !B1 || !C0 || !C1 || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
#if defined(__x86_64__)
    const size_t nb = K / 256u;
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= (K == 2048u ? 512u : 2048u))) &&
        (N % 4u) == 0u && nb <= 8u && xk->q4k_dual_fast) {
        return xk->q4k_dual_fast(A_q8k, B0, B1, C0, C1, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N % 4u) == 0u && xk->q4k_mx4) {
        const size_t nq  = N / 4u;
        const size_t tot = nq * 2u;
        const size_t rb  = nb * 144u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gq = g_beg; gq < g_end; gq++) {
                const uint8_t *Bm = (gq < nq) ? B0 : B1;
                float *Cm = (gq < nq) ? C0 : C1;
                const size_t q = (gq < nq) ? gq : (gq - nq);
                const size_t n = 4u * q;
                xk->q4k_mx4(A_q8k, rba, M,
                            Bm + (n + 0u) * rb, Bm + (n + 1u) * rb,
                            Bm + (n + 2u) * rb, Bm + (n + 3u) * rb,
                            nb, &Cm[n], N);
            }
        }
        return 0;
    }
#elif defined(__ARM_FEATURE_SVE)
    if (svcntb() == 16 && M >= 1u && M <= 4u && (N & 1u) == 0u &&
        (!qwen4_compact_hc_enabled() || M == 1u)) {
        const size_t nb  = K / 256u;
        const size_t np  = N / 2u;
        const size_t tot = np * 2u;
        const size_t rb  = nb * 144u;
        const size_t rba = nb * 292u;
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (QUANT_CAN_OMP(N * 2u, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t g_beg = 0, g_end = tot;
            qwen4_omp_range(tot, tid, nth, &g_beg, &g_end);
            for (size_t gp = g_beg; gp < g_end; gp++) {
                const uint8_t *Bm = (gp < np) ? B0 : B1;
                float *Cm = (gp < np) ? C0 : C1;
                const size_t n = 2u * ((gp < np) ? gp : (gp - np));
                const uint8_t *b0 = Bm + (n + 0u) * rb;
                const uint8_t *b1 = Bm + (n + 1u) * rb;
                if (M == 1u) {
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k, nb, &Cm[n + 0u], &Cm[n + 1u]);
                } else if (M == 2u) {
                    float o0[2], o1[2];
                    q4k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0]; Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1]; Cm[1u * N + n + 1u] = o1[1];
                } else if (M == 3u) {
                    float o0[2], o1[2];
                    q4k_q8k_dot_2x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_2x1_sve128(b1, A_q8k, rba, nb, o1);
                    Cm[0u * N + n + 0u] = o0[0]; Cm[0u * N + n + 1u] = o1[0];
                    Cm[1u * N + n + 0u] = o0[1]; Cm[1u * N + n + 1u] = o1[1];
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k + 2u * rba, nb,
                                            &Cm[2u * N + n + 0u], &Cm[2u * N + n + 1u]);
                } else {
                    float o0[4], o1[4];
                    q4k_q8k_dot_4x1_sve128(b0, A_q8k, rba, nb, o0);
                    q4k_q8k_dot_4x1_sve128(b1, A_q8k, rba, nb, o1);
                    for (size_t r = 0; r < 4u; r++) {
                        Cm[r * N + n + 0u] = o0[r];
                        Cm[r * N + n + 1u] = o1[r];
                    }
                }
                for (size_t r = 0; r < M; r++) {
                    if (!isfinite(Cm[r * N + n + 0u]) || !isfinite(Cm[r * N + n + 1u])) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
    if (matmul_q4k_q8k_prequant(A_q8k, B0, C0, M, N, K) != 0) return -1;
    return matmul_q4k_q8k_prequant(A_q8k, B1, C1, M, N, K);
}

int matmul_q2k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q2k,
                            float *C, size_t M, size_t N, size_t K) {
    if (!A_q8k || !B_q2k || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
    size_t nb = K / 256;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q2k_mm_i8mm(A_q8k, B_q2k, C, M, N, N, nb);
    }
#endif
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= 512u)) && (N & 3u) == 0u && nb <= 8u && xk->q2k_mm_fast) {
        return xk->q2k_mm_fast(A_q8k, B_q2k, C, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N & 3u) == 0u && xk->q2k_mx4) {
        const size_t nq  = N / 4u;
        const size_t rb  = nb * 84u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q2k + (n + 4u) * rb, 0, 0);
                xk->q2k_mx4(A_q8k, rba, M,
                            B_q2k + (n + 0u) * rb, B_q2k + (n + 1u) * rb,
                            B_q2k + (n + 2u) * rb, B_q2k + (n + 3u) * rb,
                            nb, &C[n], N);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 3u) == 0u && xk->q2k_quad) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
                xk->q2k_quad(B_q2k + (n + 0u) * nb * 84u, B_q2k + (n + 1u) * nb * 84u,
                             B_q2k + (n + 2u) * nb * 84u, B_q2k + (n + 3u) * nb * 84u,
                             A_q8k, nb, &C[n]);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && xk->q2k_pair) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = np;
            qwen4_omp_range(np, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
                xk->q2k_pair(B_q2k + n * nb * 84u, B_q2k + (n + 1u) * nb * 84u,
                             A_q8k, nb, &C[n], &C[n + 1u]);
            }
        }
        return 0;
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (M == 1u && (N & 3u) == 0u && svcntb() == 16 && qwen4_compact_hc_enabled()) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t q = 0; q < nq; q++) {
            const size_t n = 4u * q;
            if (q + 2u < nq) __builtin_prefetch(B_q2k + (n + 8u) * nb * 84u, 0, 0);
            q2k_q8k_dot_quad_sve128(B_q2k + (n + 0u) * nb * 84u, B_q2k + (n + 1u) * nb * 84u,
                                    B_q2k + (n + 2u) * nb * 84u, B_q2k + (n + 3u) * nb * 84u,
                                    A_q8k, nb, &C[n]);
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && svcntb() == 16) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < np; p++) {
            const size_t n = 2u * p;
            if (p + 2u < np) __builtin_prefetch(B_q2k + (n + 4u) * nb * 84u, 0, 0);
            q2k_q8k_dot_pair_sve128(B_q2k + n * nb * 84u, B_q2k + (n + 1u) * nb * 84u,
                                    A_q8k, nb, &C[n], &C[n + 1u]);
        }
        return 0;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
    for (size_t n = 0; n < N; n++) {
        if (n + 2 < N) __builtin_prefetch(B_q2k + (n + 2) * nb * 84, 0, 0);
        const uint8_t *brow = B_q2k + n * nb * 84;
        size_t m = 0;
#ifdef __ARM_FEATURE_SVE
        if (svcntb() == 16) {
            for (; m + 3 < M; m += 4) {
                float out4[4];
                q2k_q8k_dot_4x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out4);
                C[(m + 0) * N + n] = out4[0];
                C[(m + 1) * N + n] = out4[1];
                C[(m + 2) * N + n] = out4[2];
                C[(m + 3) * N + n] = out4[3];
            }
            for (; m + 1 < M; m += 2) {
                float out2[2];
                q2k_q8k_dot_2x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out2);
                C[(m + 0) * N + n] = out2[0];
                C[(m + 1) * N + n] = out2[1];
            }
        }
#endif
#if defined(__x86_64__)
        if (xk->q2k_mx1) {
            for (; m < M; ) {
                size_t step = (M - m >= 4u) ? 4u : (M - m);
                const uint8_t *ptrs[4];
                float out4[4];
                for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k + (m + r) * nb * 292u;
                xk->q2k_mx1(brow, ptrs, step, nb, out4);
                for (size_t r = 0; r < step; r++) C[(m + r) * N + n] = out4[r];
                m += step;
            }
        }
#endif
        for (; m < M; m++) {
            C[m * N + n] = q2k_q8k_dot(brow, A_q8k + m * nb * 292, nb);
        }
    }
    return 0;
}

int matmul_q2k_q8k_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                           const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K) {
    if (!A_q8k_pool || !row_indices || !B_q2k || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0)
        return -1;
    const size_t nb = K / 256;
    const size_t row_stride = nb * 292;
    if (M == 1u)
        return matmul_q2k_q8k_prequant(A_q8k_pool + row_indices[0] * row_stride, B_q2k, C, 1u, N, K);
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q2k_mm_i8mm_ex(A_q8k_pool, row_indices, B_q2k, C, M, N, N, nb);
    }
#endif
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
    for (size_t n = 0; n < N; n++) {
        if (n + 2 < N) __builtin_prefetch(B_q2k + (n + 2) * nb * 84, 0, 0);
        const uint8_t *brow = B_q2k + n * nb * 84;
        size_t m = 0;
#ifdef __ARM_FEATURE_SVE
        if (svcntb() == 16) {
            for (; m + 3 < M; m += 4) {
                float out4[4];
                q2k_q8k_dot_4ptrs_sve128(brow,
                                         A_q8k_pool + row_indices[m + 0] * row_stride,
                                         A_q8k_pool + row_indices[m + 1] * row_stride,
                                         A_q8k_pool + row_indices[m + 2] * row_stride,
                                         A_q8k_pool + row_indices[m + 3] * row_stride,
                                         nb, out4);
                C[(m + 0) * N + n] = out4[0];
                C[(m + 1) * N + n] = out4[1];
                C[(m + 2) * N + n] = out4[2];
                C[(m + 3) * N + n] = out4[3];
            }
            for (; m + 1 < M; m += 2) {
                float out2[2];
                q2k_q8k_dot_2ptrs_sve128(brow,
                                         A_q8k_pool + row_indices[m + 0] * row_stride,
                                         A_q8k_pool + row_indices[m + 1] * row_stride,
                                         nb, out2);
                C[(m + 0) * N + n] = out2[0];
                C[(m + 1) * N + n] = out2[1];
            }
        }
#endif
#if defined(__x86_64__)
        if (xk->q2k_mx1) {
            for (; m < M; ) {
                size_t step = (M - m >= 4u) ? 4u : (M - m);
                const uint8_t *ptrs[4];
                float out4[4];
                for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k_pool + row_indices[m + r] * row_stride;
                xk->q2k_mx1(brow, ptrs, step, nb, out4);
                for (size_t r = 0; r < step; r++) C[(m + r) * N + n] = out4[r];
                m += step;
            }
        }
#endif
        for (; m < M; m++) {
            C[m * N + n] = q2k_q8k_dot(brow, A_q8k_pool + row_indices[m] * row_stride, nb);
        }
    }
    return 0;
}

int matmul_q2k_q8k(const float *A, const uint8_t *B_q2k, float *C, size_t M, size_t N, size_t K) {
    if (!A || !B_q2k || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
    size_t nb = K / 256;
    size_t total_bytes = M * nb * 292;
    uint8_t stack_buf[16384];
    uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
    if (!aq) return -1;
    for (size_t m = 0; m < M; m++) q8k_quant_row(A + m * K, aq + m * nb * 292, K);
    int rc = matmul_q2k_q8k_prequant(aq, B_q2k, C, M, N, K);
    if (aq != stack_buf) free(aq);
    return rc;
}

int matmul_q4k_q8k_prequant(const uint8_t *A_q8k, const uint8_t *B_q4k,
                            float *C, size_t M, size_t N, size_t K) {
    if (!A_q8k || !B_q4k || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
    size_t nb = K / 256;
#ifdef __ARM_FEATURE_MATMUL_INT8
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q4k_mm_i8mm(A_q8k, B_q4k, C, M, N, N, nb);
    }
#endif
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if ((M >= 4u || (M >= 2u && N >= (K == 2048u ? 512u : 2048u))) &&
        (N % 4u) == 0u && nb <= 8u && xk->q4k_mm_fast) {
        return xk->q4k_mm_fast(A_q8k, B_q4k, C, M, N, nb);
    }
    if (M >= 1u && M <= 4u && (N % 4u) == 0u && xk->q4k_mx4) {
        const size_t nq  = N / 4u;
        const size_t rb  = nb * 144u;
        const size_t rba = nb * 292u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q4k + (n + 4u) * rb, 0, 0);
                xk->q4k_mx4(A_q8k, rba, M,
                            B_q4k + (n + 0u) * rb, B_q4k + (n + 1u) * rb,
                            B_q4k + (n + 2u) * rb, B_q4k + (n + 3u) * rb,
                            nb, &C[n], N);
            }
        }
        return 0;
    }
    if (M == 1u && (N % 4u) == 0u && xk->q4k_quad) {
        const size_t nq = N / 4u;
        const size_t rb = nb * 144u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t q_beg = 0, q_end = nq;
            qwen4_omp_range(nq, tid, nth, &q_beg, &q_end);
            for (size_t q = q_beg; q < q_end; q++) {
                const size_t n = 4u * q;
                if (q + 1u < q_end) __builtin_prefetch(B_q4k + (n + 4u) * rb, 0, 0);
                xk->q4k_quad(B_q4k + (n + 0u) * rb, B_q4k + (n + 1u) * rb,
                             B_q4k + (n + 2u) * rb, B_q4k + (n + 3u) * rb,
                             A_q8k, nb, &C[n]);
            }
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && xk->q4k_pair) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel if (QUANT_CAN_OMP(N, K))
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            size_t p_beg = 0, p_end = np;
            qwen4_omp_range(np, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                if (p + 2u < p_end) __builtin_prefetch(B_q4k + (n + 4u) * nb * 144u, 0, 0);
                xk->q4k_pair(B_q4k + n * nb * 144u, B_q4k + (n + 1u) * nb * 144u,
                             A_q8k, nb, &C[n], &C[n + 1u]);
            }
        }
        return 0;
    }
#endif
#ifdef __ARM_FEATURE_SVE
    if (M == 1u && (N & 3u) == 0u && svcntb() == 16 && qwen4_compact_hc_enabled()) {
        const size_t nq = N / 4u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t q = 0; q < nq; q++) {
            const size_t n = 4u * q;
            if (q + 2u < nq) __builtin_prefetch(B_q4k + (n + 8u) * nb * 144u, 0, 0);
            q4k_q8k_dot_quad_sve128(B_q4k + (n + 0u) * nb * 144u, B_q4k + (n + 1u) * nb * 144u,
                                    B_q4k + (n + 2u) * nb * 144u, B_q4k + (n + 3u) * nb * 144u,
                                    A_q8k, nb, &C[n]);
        }
        return 0;
    }
    if (M == 1u && (N & 1u) == 0u && svcntb() == 16) {
        const size_t np = N / 2u;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < np; p++) {
            const size_t n = 2u * p;
            if (p + 2u < np) __builtin_prefetch(B_q4k + (n + 4u) * nb * 144u, 0, 0);
            q4k_q8k_dot_pair_sve128(B_q4k + n * nb * 144u, B_q4k + (n + 1u) * nb * 144u,
                                    A_q8k, nb, &C[n], &C[n + 1u]);
        }
        return 0;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
    for (size_t n = 0; n < N; n++) {
        if (n + 2 < N) __builtin_prefetch(B_q4k + (n + 2) * nb * 144, 0, 0);
        const uint8_t *brow = B_q4k + n * nb * 144;
        size_t m = 0;
#ifdef __ARM_FEATURE_SVE
        if (svcntb() == 16) {
            for (; m + 3 < M; m += 4) {
                float out4[4];
                q4k_q8k_dot_4x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out4);
                C[(m + 0) * N + n] = out4[0];
                C[(m + 1) * N + n] = out4[1];
                C[(m + 2) * N + n] = out4[2];
                C[(m + 3) * N + n] = out4[3];
            }
            for (; m + 1 < M; m += 2) {
                float out2[2];
                q4k_q8k_dot_2x1_sve128(brow, A_q8k + m * nb * 292, nb * 292, nb, out2);
                C[(m + 0) * N + n] = out2[0];
                C[(m + 1) * N + n] = out2[1];
            }
        }
#endif
#if defined(__x86_64__)
        if (xk->q4k_mx1) {
            for (; m < M; ) {
                size_t step = (M - m >= 4u) ? 4u : (M - m);
                const uint8_t *ptrs[4];
                float out4[4];
                for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k + (m + r) * nb * 292u;
                xk->q4k_mx1(brow, ptrs, step, nb, out4);
                for (size_t r = 0; r < step; r++) C[(m + r) * N + n] = out4[r];
                m += step;
            }
        }
#endif
        for (; m < M; m++) {
            C[m * N + n] = q4k_q8k_dot(brow, A_q8k + m * nb * 292, nb);
        }
    }
    return 0;
}

int matmul_q4k_q8k(const float *A, const uint8_t *B_q4k, float *C, size_t M, size_t N, size_t K) {
    if (!A || !B_q4k || !C || M == 0 || N == 0 || K == 0 || (K % 256) != 0) return -1;
    size_t nb = K / 256;
    size_t total_bytes = M * nb * 292;
    uint8_t stack_buf[16384];
    uint8_t *aq = total_bytes <= sizeof(stack_buf) ? stack_buf : malloc(total_bytes);
    if (!aq) return -1;
    for (size_t m = 0; m < M; m++) q8k_quant_row(A + m * K, aq + m * nb * 292, K);
    int rc = matmul_q4k_q8k_prequant(aq, B_q4k, C, M, N, K);
    if (aq != stack_buf) free(aq);
    return rc;
}

int matmul_bf16_f32(const float *A, const uint16_t *B_bf16, float *C,
                    size_t M, size_t N, size_t K) {
    if (!A || !B_bf16 || !C || M == 0 || N == 0 || K == 0) return -1;
    if (C == A || M > SIZE_MAX / N || M > SIZE_MAX / K) return -1;

    size_t total_elems = M * K;
    uint16_t stack_buf[8192];
    uint16_t *abf = total_elems <= (sizeof(stack_buf) / sizeof(stack_buf[0]))
                  ? stack_buf : malloc(total_elems * sizeof(uint16_t));
    if (!abf) return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && total_elems >= 65536u)
#endif
    for (size_t i = 0; i < total_elems; i++) abf[i] = f32_to_bf16(A[i]);

#if defined(__x86_64__)
    qwen4_bf16_mm_fn bf16_fn = qwen4_x86_get_kernels()->bf16_mm;
    if (bf16_fn) {
        int rc = bf16_fn(abf, B_bf16, C, M, N, K);
        if (abf != stack_buf) free(abf);
        return rc;
    }
#endif
#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC
    if (qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && (K & 7u) == 0u) {
        int rc = cix_bf16_mm_2d(abf, B_bf16, C, M, N, K);
        if (abf != stack_buf) free(abf);
        return rc;
    }
#endif
#ifdef __aarch64__
    /* L2-resident M-blocking (32 * 8192 * 2 = 512 KiB fits in private A720 L2!) + 2-col pairing,
     * preserving exact `vshll_n_u16 + vfmaq_f32` dual-accumulator rounding order! */
    const size_t bm_step = 32u;
    const size_t n_pairs = N / 2u;
    for (size_t m0 = 0; m0 < M; m0 += bm_step) {
        const size_t m_end = (m0 + bm_step < M) ? (m0 + bm_step) : M;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
        for (size_t p = 0; p < n_pairs; p++) {
            const size_t n = 2u * p;
            const uint16_t *b0 = B_bf16 + n * K;
            const uint16_t *b1 = B_bf16 + (n + 1u) * K;
            if (p + 2u < n_pairs) {
                __builtin_prefetch(B_bf16 + (n + 4u) * K, 0, 0);
                __builtin_prefetch(B_bf16 + (n + 5u) * K, 0, 0);
            }
            size_t m = m0;
            for (; m + 3u < m_end; m += 4u) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                const uint16_t *a2 = abf + (m + 2u) * K;
                const uint16_t *a3 = abf + (m + 3u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                float32x4_t c20a = vdupq_n_f32(0.0f), c20b = vdupq_n_f32(0.0f);
                float32x4_t c21a = vdupq_n_f32(0.0f), c21b = vdupq_n_f32(0.0f);
                float32x4_t c30a = vdupq_n_f32(0.0f), c30b = vdupq_n_f32(0.0f);
                float32x4_t c31a = vdupq_n_f32(0.0f), c31b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
#define BF16_PAIR_ACC(APTR, C0A, C0B, C1A, C1B) do { \
                        const uint16x8_t vx = vld1q_u16((APTR) + k); \
                        const float32x4_t xf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16)); \
                        const float32x4_t xf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16)); \
                        C0A = vfmaq_f32(C0A, xf0, y0f0); C0B = vfmaq_f32(C0B, xf1, y0f1); \
                        C1A = vfmaq_f32(C1A, xf0, y1f0); C1B = vfmaq_f32(C1B, xf1, y1f1); \
                    } while (0)
                    BF16_PAIR_ACC(a0, c00a, c00b, c01a, c01b);
                    BF16_PAIR_ACC(a1, c10a, c10b, c11a, c11b);
                    BF16_PAIR_ACC(a2, c20a, c20b, c21a, c21b);
                    BF16_PAIR_ACC(a3, c30a, c30b, c31a, c31b);
#undef BF16_PAIR_ACC
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                float s20 = vaddvq_f32(vaddq_f32(c20a, c20b)), s21 = vaddvq_f32(vaddq_f32(c21a, c21b));
                float s30 = vaddvq_f32(vaddq_f32(c30a, c30b)), s31 = vaddvq_f32(vaddq_f32(c31a, c31b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]);
                    float x2 = bf16_to_f32_fast(a2[k]), x3 = bf16_to_f32_fast(a3[k]);
                    s00 += x0 * y0; s01 += x0 * y1;
                    s10 += x1 * y0; s11 += x1 * y1;
                    s20 += x2 * y0; s21 += x2 * y1;
                    s30 += x3 * y0; s31 += x3 * y1;
                }
                C[(m + 0u) * N + n] = s00; C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10; C[(m + 1u) * N + n + 1u] = s11;
                C[(m + 2u) * N + n] = s20; C[(m + 2u) * N + n + 1u] = s21;
                C[(m + 3u) * N + n] = s30; C[(m + 3u) * N + n + 1u] = s31;
            }
            if (m + 3u == m_end) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                const uint16_t *a2 = abf + (m + 2u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                float32x4_t c20a = vdupq_n_f32(0.0f), c20b = vdupq_n_f32(0.0f);
                float32x4_t c21a = vdupq_n_f32(0.0f), c21b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    const uint16x8_t vx0 = vld1q_u16(a0 + k);
                    const uint16x8_t vx1 = vld1q_u16(a1 + k);
                    const uint16x8_t vx2 = vld1q_u16(a2 + k);
                    const float32x4_t x0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx0), 16));
                    const float32x4_t x0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx0), 16));
                    const float32x4_t x1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx1), 16));
                    const float32x4_t x1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx1), 16));
                    const float32x4_t x2f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx2), 16));
                    const float32x4_t x2f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx2), 16));
                    c00a = vfmaq_f32(c00a, x0f0, y0f0); c00b = vfmaq_f32(c00b, x0f1, y0f1);
                    c01a = vfmaq_f32(c01a, x0f0, y1f0); c01b = vfmaq_f32(c01b, x0f1, y1f1);
                    c10a = vfmaq_f32(c10a, x1f0, y0f0); c10b = vfmaq_f32(c10b, x1f1, y0f1);
                    c11a = vfmaq_f32(c11a, x1f0, y1f0); c11b = vfmaq_f32(c11b, x1f1, y1f1);
                    c20a = vfmaq_f32(c20a, x2f0, y0f0); c20b = vfmaq_f32(c20b, x2f1, y0f1);
                    c21a = vfmaq_f32(c21a, x2f0, y1f0); c21b = vfmaq_f32(c21b, x2f1, y1f1);
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                float s20 = vaddvq_f32(vaddq_f32(c20a, c20b)), s21 = vaddvq_f32(vaddq_f32(c21a, c21b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]), x2 = bf16_to_f32_fast(a2[k]);
                    s00 += x0 * y0; s01 += x0 * y1;
                    s10 += x1 * y0; s11 += x1 * y1;
                    s20 += x2 * y0; s21 += x2 * y1;
                }
                C[(m + 0u) * N + n] = s00; C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10; C[(m + 1u) * N + n + 1u] = s11;
                C[(m + 2u) * N + n] = s20; C[(m + 2u) * N + n + 1u] = s21;
                m += 3u;
            }
            for (; m + 1u < m_end; m += 2u) {
                const uint16_t *a0 = abf + (m + 0u) * K;
                const uint16_t *a1 = abf + (m + 1u) * K;
                float32x4_t c00a = vdupq_n_f32(0.0f), c00b = vdupq_n_f32(0.0f);
                float32x4_t c01a = vdupq_n_f32(0.0f), c01b = vdupq_n_f32(0.0f);
                float32x4_t c10a = vdupq_n_f32(0.0f), c10b = vdupq_n_f32(0.0f);
                float32x4_t c11a = vdupq_n_f32(0.0f), c11b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    const uint16x8_t vx0 = vld1q_u16(a0 + k);
                    const uint16x8_t vx1 = vld1q_u16(a1 + k);
                    const float32x4_t x0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx0), 16));
                    const float32x4_t x0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx0), 16));
                    const float32x4_t x1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx1), 16));
                    const float32x4_t x1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx1), 16));
                    c00a = vfmaq_f32(c00a, x0f0, y0f0); c00b = vfmaq_f32(c00b, x0f1, y0f1);
                    c01a = vfmaq_f32(c01a, x0f0, y1f0); c01b = vfmaq_f32(c01b, x0f1, y1f1);
                    c10a = vfmaq_f32(c10a, x1f0, y0f0); c10b = vfmaq_f32(c10b, x1f1, y0f1);
                    c11a = vfmaq_f32(c11a, x1f0, y1f0); c11b = vfmaq_f32(c11b, x1f1, y1f1);
                }
                float s00 = vaddvq_f32(vaddq_f32(c00a, c00b)), s01 = vaddvq_f32(vaddq_f32(c01a, c01b));
                float s10 = vaddvq_f32(vaddq_f32(c10a, c10b)), s11 = vaddvq_f32(vaddq_f32(c11a, c11b));
                for (; k < K; k++) {
                    float y0 = bf16_to_f32_fast(b0[k]), y1 = bf16_to_f32_fast(b1[k]);
                    float x0 = bf16_to_f32_fast(a0[k]), x1 = bf16_to_f32_fast(a1[k]);
                    s00 += x0 * y0; s01 += x0 * y1;
                    s10 += x1 * y0; s11 += x1 * y1;
                }
                C[(m + 0u) * N + n] = s00; C[(m + 0u) * N + n + 1u] = s01;
                C[(m + 1u) * N + n] = s10; C[(m + 1u) * N + n + 1u] = s11;
            }
            for (; m < m_end; m++) {
                const uint16_t *arow = abf + m * K;
                float32x4_t c0a = vdupq_n_f32(0.0f), c0b = vdupq_n_f32(0.0f);
                float32x4_t c1a = vdupq_n_f32(0.0f), c1b = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vx  = vld1q_u16(arow + k);
                    const uint16x8_t vy0 = vld1q_u16(b0 + k);
                    const uint16x8_t vy1 = vld1q_u16(b1 + k);
                    const float32x4_t xf0  = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16));
                    const float32x4_t xf1  = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16));
                    const float32x4_t y0f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy0), 16));
                    const float32x4_t y0f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy0), 16));
                    const float32x4_t y1f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy1), 16));
                    const float32x4_t y1f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy1), 16));
                    c0a = vfmaq_f32(c0a, xf0, y0f0); c0b = vfmaq_f32(c0b, xf1, y0f1);
                    c1a = vfmaq_f32(c1a, xf0, y1f0); c1b = vfmaq_f32(c1b, xf1, y1f1);
                }
                float s0 = vaddvq_f32(vaddq_f32(c0a, c0b));
                float s1 = vaddvq_f32(vaddq_f32(c1a, c1b));
                for (; k < K; k++) {
                    float xv = bf16_to_f32_fast(arow[k]);
                    s0 += xv * bf16_to_f32_fast(b0[k]);
                    s1 += xv * bf16_to_f32_fast(b1[k]);
                }
                C[m * N + n]      = s0;
                C[m * N + n + 1u] = s1;
            }
        }
        if (N & 1u) {
            const size_t n = N - 1u;
            const uint16_t *brow = B_bf16 + n * K;
            for (size_t m = m0; m < m_end; m++) {
                const uint16_t *arow = abf + m * K;
                float32x4_t c1 = vdupq_n_f32(0.0f), c2 = vdupq_n_f32(0.0f);
                size_t k = 0;
                for (; k + 8u <= K; k += 8u) {
                    const uint16x8_t vx = vld1q_u16(arow + k);
                    const uint16x8_t vy = vld1q_u16(brow + k);
                    c1 = vfmaq_f32(c1, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vx), 16)),
                                       vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vy), 16)));
                    c2 = vfmaq_f32(c2, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vx), 16)),
                                       vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vy), 16)));
                }
                float sum = vaddvq_f32(vaddq_f32(c1, c2));
                for (; k < K; k++) sum += bf16_to_f32_fast(arow[k]) * bf16_to_f32_fast(brow[k]);
                C[m * N + n] = sum;
            }
        }
    }
    if (abf != stack_buf) free(abf);
    return 0;
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (QUANT_CAN_OMP(N, K))
#endif
    for (size_t n = 0; n < N; n++) {
        const uint16_t *brow = B_bf16 + n * K;
        for (size_t m = 0; m < M; m++) {
            const uint16_t *arow = abf + m * K;
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++) sum += bf16_to_f32(arow[k]) * bf16_to_f32(brow[k]);
            C[m * N + n] = sum;
        }
    }
    if (abf != stack_buf) free(abf);
    return 0;
#endif
}

/* ============================================================================
 * Compact 2-bit Coarse + Exact-Q8_0 Top-256 Rescored Speculative Draft Head
 * ============================================================================ */

size_t q2h_row_bytes(size_t K) {
    if (K == 0 || (K % 64u) != 0) return 0;
    return (K / 64u) * 20u;
}

static inline uint8_t q2h_encode_int8(int8_t q) {
    if (q < -64) return 0u;
    if (q <   0) return 1u;
    if (q <  64) return 2u;
    return 3u;
}

int q2h_pack_from_q8_0(const uint8_t *B_q8, uint8_t *B_q2h, size_t N, size_t K) {
    if (!B_q8 || !B_q2h || N == 0 || K == 0 || (K % 64u) != 0) return -1;
    const size_t nb = K / 32u;
    const size_t npairs = K / 64u;
    const size_t q8_stride  = nb * 34u;
    const size_t q2h_stride = npairs * 20u;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && N >= 256u)
#endif
    for (size_t n = 0; n < N; n++) {
        const uint8_t *src_row = B_q8  + n * q8_stride;
        uint8_t       *dst_row = B_q2h + n * q2h_stride;
        for (size_t p = 0; p < npairs; p++) {
            const uint8_t *b0 = src_row + (2u * p + 0u) * 34u;
            const uint8_t *b1 = src_row + (2u * p + 1u) * 34u;
            uint16_t raw_d0, raw_d1;
            memcpy(&raw_d0, b0, 2u);
            memcpy(&raw_d1, b1, 2u);
            uint16_t d0 = q4k_f32_to_f16(f16_to_f32_fast(raw_d0) * 32.0f);
            uint16_t d1 = q4k_f32_to_f16(f16_to_f32_fast(raw_d1) * 32.0f);

            uint8_t *dp = dst_row + p * 20u;
            memcpy(dp + 0, &d0, 2u);
            memcpy(dp + 2, &d1, 2u);
            const int8_t *q0 = (const int8_t *)(b0 + 2);
            const int8_t *q1 = (const int8_t *)(b1 + 2);
            uint8_t *codes = dp + 4;
            for (size_t j = 0; j < 16u; j++) {
                codes[j] = (uint8_t)(q2h_encode_int8(q0[j]) |
                                    (q2h_encode_int8(q0[j + 16u]) << 2) |
                                    (q2h_encode_int8(q1[j]) << 4) |
                                    (q2h_encode_int8(q1[j + 16u]) << 6));
            }
        }
    }
    return 0;
}

static float q2h_dot_scalar(const uint8_t *aq, const float *a2, const float *abias,
                            const uint8_t *row, size_t npairs) {
    float acc = 0.0f;
    for (size_t p = 0; p < npairs; p++) {
        const uint8_t *dp = row + p * 20u;
        uint16_t rd0, rd1;
        memcpy(&rd0, dp + 0, 2u);
        memcpy(&rd1, dp + 2, 2u);
        float d0 = f16_to_f32_fast(rd0), d1 = f16_to_f32_fast(rd1);
        const int8_t *a0 = (const int8_t *)(aq + (2u * p + 0u) * 34u + 2u);
        const int8_t *a1 = (const int8_t *)(aq + (2u * p + 1u) * 34u + 2u);
        const uint8_t *codes = dp + 4;
        int32_t s0 = 0, s1 = 0;
        for (size_t j = 0; j < 16u; j++) {
            uint8_t c = codes[j];
            s0 += (int32_t) a0[j] * (int32_t)(c & 3u) + (int32_t) a0[j + 16u] * (int32_t)((c >> 2) & 3u);
            s1 += (int32_t) a1[j] * (int32_t)((c >> 4) & 3u) + (int32_t) a1[j + 16u] * (int32_t)(c >> 6);
        }
        acc += (a2[2u * p + 0u] * (float) s0 + abias[2u * p + 0u]) * d0;
        acc += (a2[2u * p + 1u] * (float) s1 + abias[2u * p + 1u]) * d1;
    }
    return acc;
}

#define Q2H_LOCAL_TOPK 32

static inline void q2h_heap_push(float *vals, int *ids, int *used, float v, int id) {
    if (*used < Q2H_LOCAL_TOPK) {
        int i = (*used)++;
        vals[i] = v;
        ids[i]  = id;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (vals[p] <= vals[i]) break;
            float tv = vals[p]; vals[p] = vals[i]; vals[i] = tv;
            int   ti = ids[p];  ids[p]  = ids[i];  ids[i]  = ti;
            i = p;
        }
        return;
    }
    if (v <= vals[0]) return;
    vals[0] = v;
    ids[0]  = id;
    int i = 0;
    for (;;) {
        int l = 2 * i + 1, r = l + 1, sm = i;
        if (l < Q2H_LOCAL_TOPK && vals[l] < vals[sm]) sm = l;
        if (r < Q2H_LOCAL_TOPK && vals[r] < vals[sm]) sm = r;
        if (sm == i) break;
        float tv = vals[i]; vals[i] = vals[sm]; vals[sm] = tv;
        int   ti = ids[i];  ids[i]  = ids[sm];  ids[sm]  = ti;
        i = sm;
    }
}

int matmul_q2h_rescore_q8_0_top32(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                                  size_t N, size_t K, int out_ids[32], float out_vals[32],
                                  int *out_n) {
    if (!arow || !B_q2h || !B_q8 || !out_ids || !out_vals || !out_n ||
        N == 0 || K == 0 || (K % 64u) != 0)
        return -1;
    *out_n = 0;
    for (size_t k = 0; k < K; k++) {
        if (!isfinite(arow[k])) return -1;
    }

    const size_t nb         = K / 32u;
    const size_t npairs     = K / 64u;
    const size_t q8_stride  = nb * 34u;
    const size_t q2h_stride = npairs * 20u;

    uint8_t aq_stack[128 * 34];
    float   a2_stack[128], abias_stack[128];
    uint8_t *aq    = nb <= 128u ? aq_stack    : malloc(q8_stride);
    float   *a2    = nb <= 128u ? a2_stack    : malloc(nb * sizeof(float));
    float   *abias = nb <= 128u ? abias_stack : malloc(nb * sizeof(float));
    if (!aq || !a2 || !abias) {
        if (aq != aq_stack) free(aq);
        if (a2 != a2_stack) free(a2);
        if (abias != abias_stack) free(abias);
        return -1;
    }

    q8_0_quant_row(arow, aq, K);
    for (size_t b = 0; b < nb; b++) {
        uint16_t raw_ad;
        memcpy(&raw_ad, aq + b * 34u, 2u);
        float ad = f16_to_f32_fast(raw_ad);
        const int8_t *qs = (const int8_t *)(aq + b * 34u + 2u);
        int32_t asum = 0;
        for (int i = 0; i < 32; i++) asum += qs[i];
        a2[b]    = 2.0f * ad;
        abias[b] = -3.0f * ad * (float) asum;
    }

#ifdef _OPENMP
    int max_th = omp_get_max_threads();
    if (max_th < 1) max_th = 1;
#else
    const int max_th = 1;
#endif
    float h_vals_stk[16 * Q2H_LOCAL_TOPK];
    int   h_ids_stk[16 * Q2H_LOCAL_TOPK];
    int   h_used_stk[16];
    float *h_vals = max_th <= 16 ? h_vals_stk : malloc((size_t) max_th * Q2H_LOCAL_TOPK * sizeof(float));
    int   *h_ids  = max_th <= 16 ? h_ids_stk  : malloc((size_t) max_th * Q2H_LOCAL_TOPK * sizeof(int));
    int   *h_used = max_th <= 16 ? h_used_stk : malloc((size_t) max_th * sizeof(int));
    if (!h_vals || !h_ids || !h_used) {
        if (h_vals != h_vals_stk) free(h_vals);
        if (h_ids  != h_ids_stk)  free(h_ids);
        if (h_used != h_used_stk) free(h_used);
        if (aq    != aq_stack)    free(aq);
        if (a2    != a2_stack)    free(a2);
        if (abias != abias_stack) free(abias);
        return -1;
    }
    memset(h_used, 0, (size_t) max_th * sizeof(int));
    const size_t row_pairs = N / 2u;

    int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && N >= 512u)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t p_beg = 0, p_end = row_pairs;
        qwen4_omp_range(row_pairs, tid, nth, &p_beg, &p_end);
        float *my_v = h_vals + (size_t) tid * Q2H_LOCAL_TOPK;
        int   *my_i = h_ids  + (size_t) tid * Q2H_LOCAL_TOPK;
        int    used = 0;

        size_t rp = p_beg;
#if defined(__x86_64__)
        qwen4_q2h_oct_fn q2h_ofn = qwen4_x86_get_kernels()->q2h_oct;
        if (q2h_ofn) {
            for (; rp + 3u < p_end; rp += 4u) {
                size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out8[8];
                q2h_ofn(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                for (size_t d = 0; d < 8u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out8[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out8[d], (int)(n0 + d));
                }
            }
        }
        qwen4_q2h_quad_fn q2h_qfn = qwen4_x86_get_kernels()->q2h_quad;
        if (q2h_qfn) {
            for (; rp + 1u < p_end; rp += 2u) {
                size_t n0 = 2u * rp;
                if (rp + 4u < p_end) __builtin_prefetch(B_q2h + (n0 + 8u) * q2h_stride, 0, 0);
                float out4[4];
                q2h_qfn(aq, a2, abias,
                        B_q2h + (n0 + 0u) * q2h_stride,
                        B_q2h + (n0 + 1u) * q2h_stride,
                        B_q2h + (n0 + 2u) * q2h_stride,
                        B_q2h + (n0 + 3u) * q2h_stride,
                        npairs, out4);
                for (size_t d = 0; d < 4u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out4[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out4[d], (int)(n0 + d));
                }
            }
        }
#elif defined(__ARM_FEATURE_SVE)
        if (svcntb() == 16) {
            for (; rp + 3u < p_end; rp += 4u) {
                size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out8[8];
                q2h_oct_sve128(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                for (size_t d = 0; d < 8u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out8[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out8[d], (int)(n0 + d));
                }
            }
            for (; rp + 1u < p_end; rp += 2u) {
                size_t n0 = 2u * rp;
                float out4[4];
                q2h_quad_sve128(aq, a2, abias, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out4);
                for (size_t d = 0; d < 4u; d++) {
                    if (used < Q2H_LOCAL_TOPK || out4[d] > my_v[0])
                        q2h_heap_push(my_v, my_i, &used, out4[d], (int)(n0 + d));
                }
            }
        }
#endif
        for (; rp < p_end; rp++) {
            size_t n0 = 2u * rp;
            if (rp + 3u < p_end) __builtin_prefetch(B_q2h + (n0 + 6u) * q2h_stride, 0, 0);
            float v0, v1;
#ifdef __ARM_FEATURE_SVE
            if (svcntb() == 16) {
                q2h_dot_pair_sve128(aq, a2, abias,
                                    B_q2h + n0 * q2h_stride,
                                    B_q2h + (n0 + 1u) * q2h_stride,
                                    npairs, &v0, &v1);
            } else
#elif defined(__x86_64__)
            qwen4_q2h_pair_fn q2h_fn = qwen4_x86_get_kernels()->q2h_pair;
            if (q2h_fn) {
                q2h_fn(aq, a2, abias,
                       B_q2h + n0 * q2h_stride,
                       B_q2h + (n0 + 1u) * q2h_stride,
                       npairs, &v0, &v1);
            } else
#endif
            {
                v0 = q2h_dot_scalar(aq, a2, abias, B_q2h + n0 * q2h_stride, npairs);
                v1 = q2h_dot_scalar(aq, a2, abias, B_q2h + (n0 + 1u) * q2h_stride, npairs);
            }
            if (used < Q2H_LOCAL_TOPK || v0 > my_v[0]) q2h_heap_push(my_v, my_i, &used, v0, (int) n0);
            if (used < Q2H_LOCAL_TOPK || v1 > my_v[0]) q2h_heap_push(my_v, my_i, &used, v1, (int)(n0 + 1u));
        }
        if (tid == nth - 1 && (N & 1u)) {
            size_t last_n = N - 1u;
            float vl = q2h_dot_scalar(aq, a2, abias, B_q2h + last_n * q2h_stride, npairs);
            if (used < Q2H_LOCAL_TOPK || vl > my_v[0]) q2h_heap_push(my_v, my_i, &used, vl, (int) last_n);
        }

        /* Rescore this thread's own local top-K directly in place against exact Q8_0 (no extra barrier!) */
        for (int k = 0; k < used; k++) {
            if (k + 3 < used) {
                __builtin_prefetch(B_q8 + (size_t) my_i[k + 3] * q8_stride, 0, 0);
            }
            int id = my_i[k];
            float ex;
#ifdef __ARM_FEATURE_SVE
            if (svcntb() == 16) {
                ex = q8_0_q8_0_dot_sve128(aq, B_q8 + (size_t) id * q8_stride, nb);
            } else
#elif defined(__x86_64__)
            qwen4_quant_dot q8_fn = qwen4_x86_get_kernels()->q8;
            if (q8_fn) {
                ex = q8_fn(aq, B_q8 + (size_t) id * q8_stride, nb);
            } else
#endif
            {
                ex = 0.0f;
                for (size_t b = 0; b < nb; b++) {
                    uint16_t raw_ad, raw_bd;
                    memcpy(&raw_ad, aq + b * 34u, 2u);
                    const uint8_t *bb = B_q8 + (size_t) id * q8_stride + b * 34u;
                    memcpy(&raw_bd, bb, 2u);
                    const int8_t *qa = (const int8_t *)(aq + b * 34u + 2u);
                    const int8_t *qb = (const int8_t *)(bb + 2u);
                    int32_t s = 0;
                    for (int i = 0; i < 32; i++) s += (int32_t) qa[i] * (int32_t) qb[i];
                    ex += f16_to_f32_fast(raw_ad) * f16_to_f32_fast(raw_bd) * (float) s;
                }
            }
            if (!isfinite(ex)) nonfinite = 1;
            my_v[k] = ex;
        }
        h_used[tid] = used;
    }

    if (aq != aq_stack) free(aq);
    if (a2 != a2_stack) free(a2);
    if (abias != abias_stack) free(abias);

    int total_cands = 0;
    for (int t = 0; t < max_th; t++) total_cands += h_used[t];
    if (nonfinite || total_cands == 0) {
        if (h_vals != h_vals_stk) free(h_vals);
        if (h_ids  != h_ids_stk)  free(h_ids);
        if (h_used != h_used_stk) free(h_used);
        return -1;
    }

    /* Extract exact top-32 (sorted descending, break ties toward smaller ID) */
    int k_used = 0;
    for (int t = 0; t < max_th; t++) {
        const float *tv = h_vals + (size_t) t * Q2H_LOCAL_TOPK;
        const int   *ti = h_ids  + (size_t) t * Q2H_LOCAL_TOPK;
        for (int k = 0; k < h_used[t]; k++) {
            int id = ti[k];
            float v = tv[k];
            int dup = 0;
            for (int j = 0; j < k_used; j++) {
                if (out_ids[j] == id) { dup = 1; break; }
            }
            if (dup) continue;
            if (k_used < 32) {
                int pos = k_used++;
                while (pos > 0 && (v > out_vals[pos - 1] || (v == out_vals[pos - 1] && id < out_ids[pos - 1]))) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos]  = out_ids[pos - 1];
                    pos--;
                }
                out_vals[pos] = v;
                out_ids[pos]  = id;
            } else if (v > out_vals[31] || (v == out_vals[31] && id < out_ids[31])) {
                int pos = 31;
                while (pos > 0 && (v > out_vals[pos - 1] || (v == out_vals[pos - 1] && id < out_ids[pos - 1]))) {
                    out_vals[pos] = out_vals[pos - 1];
                    out_ids[pos]  = out_ids[pos - 1];
                    pos--;
                }
                out_vals[pos] = v;
                out_ids[pos]  = id;
            }
        }
    }
    if (h_vals != h_vals_stk) free(h_vals);
    if (h_ids  != h_ids_stk)  free(h_ids);
    if (h_used != h_used_stk) free(h_used);
    *out_n = k_used;
    return 0;
}

int matmul_q2h_rescore_q8_0_top2(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                                 size_t N, size_t K, int *out_best_id, float *out_top1_prob,
                                 int *out_top2_id, float *out_top2_prob) {
    if (!out_best_id) return -1;
    int top_ids[32];
    float top_vals[32];
    int n_got = 0;
    if (matmul_q2h_rescore_q8_0_top32(arow, B_q2h, B_q8, N, K, top_ids, top_vals, &n_got) != 0 ||
        n_got <= 0)
        return -1;
    const int k_used = n_got < 10 ? n_got : 10;
    *out_best_id = top_ids[0];
    if (out_top2_id) *out_top2_id = (k_used >= 2) ? top_ids[1] : top_ids[0];
    if (out_top1_prob || out_top2_prob) {
        double sum_exp = 0.0;
        for (int i = 0; i < k_used; i++) sum_exp += exp((double)(top_vals[i] - top_vals[0]));
        if (out_top1_prob) *out_top1_prob = sum_exp > 0.0 ? (float)(1.0 / sum_exp) : 1.0f;
        if (out_top2_prob) *out_top2_prob = (k_used >= 2 && sum_exp > 0.0)
                                          ? (float)(exp((double)(top_vals[1] - top_vals[0])) / sum_exp)
                                          : 0.0f;
    }
    return 0;
}

int matmul_q2h_rescore_q8_0(const float *arow, const uint8_t *B_q2h, const uint8_t *B_q8,
                            size_t N, size_t K, int *out_best_id, float *out_top1_prob) {
    return matmul_q2h_rescore_q8_0_top2(arow, B_q2h, B_q8, N, K, out_best_id, out_top1_prob, NULL, NULL);
}

int bf16_SmoothQuant_to_q8_0(const uint16_t *B_bf16, uint8_t *B_q8, float *out_col_scale,
                             size_t N, size_t K, float alpha) {
    if (!B_bf16 || !B_q8 || !out_col_scale || N == 0 || K == 0 || (K % 32u) != 0 || K > 16384u)
        return -1;
    const size_t q8_stride = (K / 32u) * 34u;

    for (size_t k = 0; k < K; k++) out_col_scale[k] = 0.0f;
    for (size_t n = 0; n < N; n++) {
        const uint16_t *src = B_bf16 + n * K;
        for (size_t k = 0; k < K; k++) {
            float av = fabsf(bf16_to_f32_fast(src[k]));
            if (av > out_col_scale[k]) out_col_scale[k] = av;
        }
    }
    float inv_scale[16384];
    for (size_t k = 0; k < K; k++) {
        float s = out_col_scale[k] > 1e-6f ? powf(out_col_scale[k], alpha) : 1.0f;
        if (s < 1e-4f) s = 1.0f;
        out_col_scale[k] = s;
        inv_scale[k]     = 1.0f / s;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && N >= 64u)
#endif
    for (size_t n = 0; n < N; n++) {
        float row_f32[16384];
        const uint16_t *src = B_bf16 + n * K;
        for (size_t k = 0; k < K; k++) row_f32[k] = bf16_to_f32_fast(src[k]) * inv_scale[k];
        q8_0_quant_row(row_f32, B_q8 + n * q8_stride, K);
    }
    return 0;
}

static inline int qk_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static float qk_make_qkx2_quants(int n, int nmax, const float *x, const float *weights,
                                 uint8_t *L, float *the_min, uint8_t *Laux,
                                 float rmin, float rdelta, int nstep, int use_mad) {
    float min_v = x[0], max_v = x[0];
    float sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min_v) min_v = x[i];
        if (x[i] > max_v) max_v = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min_v > 0.0f) min_v = 0.0f;
    if (max_v == min_v) {
        memset(L, 0, (size_t) n);
        *the_min = -min_v;
        return 0.0f;
    }
    float iscale = (float) nmax / (max_v - min_v);
    float scale  = 1.0f / iscale;
    float best_err = 0.0f;
    for (int i = 0; i < n; i++) {
        int l = qk_nearest_int(iscale * (x[i] - min_v));
        if (l < 0) l = 0; else if (l > nmax) l = nmax;
        L[i] = (uint8_t) l;
        float diff = scale * (float) l + min_v - x[i];
        diff = use_mad ? fabsf(diff) : (diff * diff);
        best_err += weights[i] * diff;
    }
    for (int is = 0; is <= nstep; is++) {
        iscale = (rmin + rdelta * (float) is + (float) nmax) / (max_v - min_v);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; i++) {
            int l = qk_nearest_int(iscale * (x[i] - min_v));
            if (l < 0) l = 0; else if (l > nmax) l = nmax;
            Laux[i] = (uint8_t) l;
            float w = weights[i];
            sum_l  += w * (float) l;
            sum_l2 += w * (float) (l * l);
            sum_xl += w * (float) l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min   = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_err = 0.0f;
            for (int i = 0; i < n; i++) {
                float diff = this_scale * (float) Laux[i] + this_min - x[i];
                diff = use_mad ? fabsf(diff) : (diff * diff);
                cur_err += weights[i] * diff;
            }
            if (cur_err < best_err) {
                memcpy(L, Laux, (size_t) n);
                best_err = cur_err;
                scale    = this_scale;
                min_v    = this_min;
            }
        }
    }
    *the_min = -min_v;
    return scale;
}

int q8_0_requant_q2k(const uint8_t *src_q8, uint8_t *dst_q2k, size_t n_rows, size_t K) {
    if (!src_q8 || !dst_q2k || n_rows == 0 || K == 0 || (K % 256u) != 0) return -1;
    const size_t nsb       = K / 256u;
    const size_t q8_stride = (K / 32u) * 34u;
    const size_t q2_stride = nsb * 84u;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 32u)
#endif
    for (size_t r = 0; r < n_rows; r++) {
        const uint8_t *srow = src_q8  + r * q8_stride;
        uint8_t       *drow = dst_q2k + r * q2_stride;
        float x[256], w[16], mins[16], scales[16];
        uint8_t L[256], Laux[16];

        for (size_t b = 0; b < nsb; b++) {
            q8_dequant(srow + b * 8u * 34u, x, 256u);
            uint8_t *yb = drow + b * 84u;
            uint8_t *y_sc = yb;
            uint8_t *y_qs = yb + 16u;

            float max_scale = 0.0f, max_min = 0.0f;
            for (int j = 0; j < 16; j++) {
                for (int l = 0; l < 16; l++) w[l] = fabsf(x[16 * j + l]);
                scales[j] = qk_make_qkx2_quants(16, 3, x + 16 * j, w, L + 16 * j,
                                                &mins[j], Laux, -0.5f, 0.1f, 6, 1);
                if (scales[j] > max_scale) max_scale = scales[j];
                if (mins[j]   > max_min)   max_min   = mins[j];
            }
            uint16_t d_h = 0, dm_h = 0;
            if (max_scale > 0.0f) {
                float isc = 15.0f / max_scale;
                for (int j = 0; j < 16; j++) {
                    int ls = qk_nearest_int(isc * scales[j]);
                    if (ls < 0) ls = 0; else if (ls > 15) ls = 15;
                    y_sc[j] = (uint8_t) ls;
                }
                d_h = q4k_f32_to_f16(max_scale / 15.0f);
            } else {
                memset(y_sc, 0, 16u);
            }
            if (max_min > 0.0f) {
                float im = 15.0f / max_min;
                for (int j = 0; j < 16; j++) {
                    int lm = qk_nearest_int(im * mins[j]);
                    if (lm < 0) lm = 0; else if (lm > 15) lm = 15;
                    y_sc[j] |= (uint8_t)(lm << 4);
                }
                dm_h = q4k_f32_to_f16(max_min / 15.0f);
            }
            memcpy(yb + 80u, &d_h,  2u);
            memcpy(yb + 82u, &dm_h, 2u);

            const float d_f  = f16_to_f32_fast(d_h);
            const float dm_f = f16_to_f32_fast(dm_h);
            for (int j = 0; j < 16; j++) {
                float d  = d_f  * (float)(y_sc[j] & 0xFu);
                if (d == 0.0f) { memset(L + 16 * j, 0, 16u); continue; }
                float dm = dm_f * (float)(y_sc[j] >> 4);
                for (int ii = 0; ii < 16; ii++) {
                    int l = qk_nearest_int((x[16 * j + ii] + dm) / d);
                    if (l < 0) l = 0; else if (l > 3) l = 3;
                    L[16 * j + ii] = (uint8_t) l;
                }
            }
            for (int j = 0; j < 256; j += 128) {
                for (int l = 0; l < 32; l++) {
                    y_qs[(j >> 2) + l] = (uint8_t)(L[j + l] |
                                                  (L[j + l + 32] << 2) |
                                                  (L[j + l + 64] << 4) |
                                                  (L[j + l + 96] << 6));
                }
            }
        }
    }
    return 0;
}

int q8_0_requant_q4k(const uint8_t *src_q8, uint8_t *dst_q4k, size_t n_rows, size_t K) {
    if (!src_q8 || !dst_q4k || n_rows == 0 || K == 0 || (K % 256u) != 0) return -1;
    const size_t nsb       = K / 256u;
    const size_t q8_stride = (K / 32u) * 34u;
    const size_t q4_stride = nsb * 144u;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && n_rows >= 32u)
#endif
    for (size_t r = 0; r < n_rows; r++) {
        const uint8_t *srow = src_q8  + r * q8_stride;
        uint8_t       *drow = dst_q4k + r * q4_stride;
        float x[256], w[32], mins[8], scales[8];
        uint8_t L[256], Laux[32];

        for (size_t b = 0; b < nsb; b++) {
            q8_dequant(srow + b * 8u * 34u, x, 256u);
            uint8_t *yb   = drow + b * 144u;
            uint8_t *y_sc = yb + 4u;
            uint8_t *y_qs = yb + 16u;

            float max_scale = 0.0f, max_min = 0.0f;
            for (int j = 0; j < 8; j++) {
                float sum_x2 = 0.0f;
                for (int l = 0; l < 32; l++) sum_x2 += x[32 * j + l] * x[32 * j + l];
                float av_x = sqrtf(sum_x2 * (1.0f / 32.0f));
                for (int l = 0; l < 32; l++) w[l] = av_x + fabsf(x[32 * j + l]);
                scales[j] = qk_make_qkx2_quants(32, 15, x + 32 * j, w, L + 32 * j,
                                                &mins[j], Laux, -1.0f, 0.2f, 6, 0);
                if (scales[j] > max_scale) max_scale = scales[j];
                if (mins[j]   > max_min)   max_min   = mins[j];
            }
            memset(y_sc, 0, 12u);
            float inv_sc  = max_scale > 0.0f ? (63.0f / max_scale) : 0.0f;
            float inv_min = max_min   > 0.0f ? (63.0f / max_min)   : 0.0f;
            for (int j = 0; j < 8; j++) {
                int ls = qk_nearest_int(inv_sc  * scales[j]);
                int lm = qk_nearest_int(inv_min * mins[j]);
                if (ls < 0) ls = 0; else if (ls > 63) ls = 63;
                if (lm < 0) lm = 0; else if (lm > 63) lm = 63;
                if (j < 4) {
                    y_sc[j]     = (uint8_t) ls;
                    y_sc[j + 4] = (uint8_t) lm;
                } else {
                    y_sc[j + 4] = (uint8_t)((ls & 0xF) | ((lm & 0xF) << 4));
                    y_sc[j - 4] |= (uint8_t)((ls >> 4) << 6);
                    y_sc[j]     |= (uint8_t)((lm >> 4) << 6);
                }
            }
            uint16_t d_h  = q4k_f32_to_f16(max_scale / 63.0f);
            uint16_t dm_h = q4k_f32_to_f16(max_min   / 63.0f);
            memcpy(yb + 0u, &d_h,  2u);
            memcpy(yb + 2u, &dm_h, 2u);

            const float d_f  = f16_to_f32_fast(d_h);
            const float dm_f = f16_to_f32_fast(dm_h);
            for (int j = 0; j < 8; j++) {
                uint8_t sc_u, m_u;
                if (j < 4) {
                    sc_u = y_sc[j] & 63u;
                    m_u  = y_sc[j + 4] & 63u;
                } else {
                    sc_u = (uint8_t)((y_sc[j + 4] & 0xFu) | ((y_sc[j - 4] >> 6) << 4));
                    m_u  = (uint8_t)((y_sc[j + 4] >> 4)   | ((y_sc[j]     >> 6) << 4));
                }
                float d  = d_f  * (float) sc_u;
                if (d == 0.0f) { memset(L + 32 * j, 0, 32u); continue; }
                float dm = dm_f * (float) m_u;
                for (int ii = 0; ii < 32; ii++) {
                    int l = qk_nearest_int((x[32 * j + ii] + dm) / d);
                    if (l < 0) l = 0; else if (l > 15) l = 15;
                    L[32 * j + ii] = (uint8_t) l;
                }
            }
            for (int j = 0; j < 256; j += 64) {
                for (int l = 0; l < 32; l++) {
                    y_qs[(j >> 1) + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 4));
                }
            }
        }
    }
    return 0;
}

int matmul_q8_0_rescore_row_ids(const float *arow, const uint8_t *B_q8,
                                size_t N, size_t K, const int *ids, int n_ids,
                                float *logits_row) {
    if (!arow || !B_q8 || !logits_row || !ids || n_ids <= 0 || N == 0 || K == 0 || (K % 32u) != 0)
        return -1;
    const size_t nb = K / 32u;
    const size_t q8_stride = nb * 34u;
    uint8_t aq_stk[128 * 34];
    uint8_t *aq = nb <= 128u ? aq_stk : malloc(q8_stride);
    if (!aq) return -1;
    q8_0_quant_row(arow, aq, K);
#if defined(__x86_64__)
    qwen4_quant_dot q8_fn = qwen4_x86_get_kernels()->q8;
#endif
    for (int i = 0; i < n_ids; i++) {
        int id = ids[i];
        if (id < 0 || (size_t) id >= N) continue;
        float ex;
#ifdef __ARM_FEATURE_SVE
        if (svcntb() == 16) ex = q8_0_q8_0_dot_sve128(aq, B_q8 + (size_t) id * q8_stride, nb);
        else
#elif defined(__x86_64__)
        if (q8_fn) ex = q8_fn(aq, B_q8 + (size_t) id * q8_stride, nb);
        else
#endif
        {
            ex = 0.0f;
            for (size_t b = 0; b < nb; b++) {
                uint16_t raw_ad, raw_bd;
                memcpy(&raw_ad, aq + b * 34u, 2u);
                const uint8_t *bb = B_q8 + (size_t) id * q8_stride + b * 34u;
                memcpy(&raw_bd, bb, 2u);
                const int8_t *qa = (const int8_t *)(aq + b * 34u + 2u);
                const int8_t *qb = (const int8_t *)(bb + 2u);
                int32_t s = 0;
                for (int j = 0; j < 32; j++) s += (int32_t) qa[j] * (int32_t) qb[j];
                ex += f16_to_f32_fast(raw_ad) * f16_to_f32_fast(raw_bd) * (float) s;
            }
        }
        if (!isfinite(ex)) { if (aq != aq_stk) free(aq); return -1; }
        logits_row[id] = ex;
    }
    if (aq != aq_stk) free(aq);
    return 0;
}

/* Multi-row (`1 <= M <= 8`) single-pass 151.5 MiB `q2h` coarse head + per-thread exact-Q8_0
 * top-384 (`12 x 32`) rescore: cuts 540 MiB `output.weight` LPDDR5 traffic by 3.57x on BOTH
 * greedy (`out_argmax_ids`) and stochastic/penalised (`out_logits`) decode! */
int matmul_q2h_trunk_q8_0_rows(const float *A, const uint8_t *B_q2h, const uint8_t *B_q8,
                               size_t M, size_t N, size_t K,
                               float *out_logits, int *out_argmax_ids) {
    if (!A || !B_q2h || !B_q8 || M == 0 || M > 8u || N == 0 || K == 0 || (K % 64u) != 0 ||
        (!out_logits && !out_argmax_ids))
        return -1;
    const size_t nb = K / 32u;
    if (nb > 128u) return -1;
    for (size_t i = 0; i < M * K; i++) {
        if (!isfinite(A[i])) return -1;
    }

    const size_t npairs     = K / 64u;
    const size_t q8_stride  = nb * 34u;
    const size_t q2h_stride = npairs * 20u;

    uint8_t aq[8][128 * 34];
    float   a2[8][128], abias[8][128];
    for (size_t m = 0; m < M; m++) {
        q8_0_quant_row(A + m * K, aq[m], K);
        for (size_t b = 0; b < nb; b++) {
            uint16_t raw_ad;
            memcpy(&raw_ad, aq[m] + b * 34u, 2u);
            float ad = f16_to_f32_fast(raw_ad);
            const int8_t *qs = (const int8_t *)(aq[m] + b * 34u + 2u);
            int32_t asum = 0;
            for (int i = 0; i < 32; i++) asum += qs[i];
            a2[m][b]    = 2.0f * ad;
            abias[m][b] = -3.0f * ad * (float) asum;
        }
    }
#ifdef __ARM_FEATURE_MATMUL_INT8
    cix_q8_pack2_blk q2h_pk[4 * 128];
    if (M >= 2u) {
        cix_q8_pack2(&aq[0][0], sizeof(aq[0]), M, nb, q2h_pk);
    }
#endif

#ifdef _OPENMP
    int max_th = omp_get_max_threads();
    if (max_th < 1) max_th = 1;
#else
    const int max_th = 1;
#endif
    float h_vals_stk[16 * 8 * Q2H_LOCAL_TOPK];
    int   h_ids_stk[16 * 8 * Q2H_LOCAL_TOPK];
    int   h_used_stk[16 * 8];
    float *h_vals = max_th <= 16 ? h_vals_stk : malloc((size_t) max_th * M * Q2H_LOCAL_TOPK * sizeof(float));
    int   *h_ids  = max_th <= 16 ? h_ids_stk  : malloc((size_t) max_th * M * Q2H_LOCAL_TOPK * sizeof(int));
    int   *h_used = max_th <= 16 ? h_used_stk : malloc((size_t) max_th * M * sizeof(int));
    if (!h_vals || !h_ids || !h_used) {
        if (h_vals != h_vals_stk) free(h_vals);
        if (h_ids  != h_ids_stk)  free(h_ids);
        if (h_used != h_used_stk) free(h_used);
        return -1;
    }
    memset(h_used, 0, (size_t) max_th * M * sizeof(int));
    const size_t row_pairs = N / 2u;
    int nonfinite = 0;

#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && N >= 512u)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
#else
        int tid = 0, nth = 1;
#endif
        size_t p_beg = 0, p_end = row_pairs;
        qwen4_omp_range(row_pairs, tid, nth, &p_beg, &p_end);

        float my_v[8][Q2H_LOCAL_TOPK];
        int   my_i[8][Q2H_LOCAL_TOPK];
        int   used[8] = {0};

        size_t rp = p_beg;
#if defined(__x86_64__)
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        if (M >= 2u && xk->q2h_mx4) {
            for (; rp + 1u < p_end; rp += 2u) {
                const size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                float out_m4[8 * 4];
                xk->q2h_mx4(&aq[0][0], sizeof(aq[0]), &a2[0][0], 128u, &abias[0][0],
                            M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
                for (size_t m = 0; m < M; m++) {
                    const float *om = out_m4 + m * 4u;
                    if (out_logits) memcpy(out_logits + m * N + n0, om, 4u * sizeof(float));
                    for (size_t d = 0; d < 4u; d++) {
                        if (used[m] < Q2H_LOCAL_TOPK || om[d] > my_v[m][0])
                            q2h_heap_push(my_v[m], my_i[m], &used[m], om[d], (int)(n0 + d));
                    }
                }
            }
        } else if (xk->q2h_oct) {
            for (; rp + 3u < p_end; rp += 4u) {
                const size_t n0 = 2u * rp;
                if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                const uint8_t *w8 = B_q2h + n0 * q2h_stride;
                /* 8 q2h vocab rows = 5.0 KiB -> stays hot in L1d across all M = 1..8 rows! */
                for (size_t m = 0; m < M; m++) {
                    float out8[8];
                    xk->q2h_oct(aq[m], a2[m], abias[m], w8, q2h_stride, npairs, out8);
                    if (out_logits) memcpy(out_logits + m * N + n0, out8, 8u * sizeof(float));
                    for (size_t d = 0; d < 8u; d++) {
                        if (used[m] < Q2H_LOCAL_TOPK || out8[d] > my_v[m][0])
                            q2h_heap_push(my_v[m], my_i[m], &used[m], out8[d], (int)(n0 + d));
                    }
                }
            }
        }
#elif defined(__ARM_FEATURE_SVE)
        if (svcntb() == 16) {
            if (M >= 2u) {
                for (; rp + 1u < p_end; rp += 2u) {
                    const size_t n0 = 2u * rp;
                    if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                    float out_m4[8 * 4];
#ifdef __ARM_FEATURE_MATMUL_INT8
                    cix_q2h_mx4_i8mm(q2h_pk, nb, &a2[0][0], 128u, &abias[0][0],
                                     M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
#else
                    q2h_mx4_sve128(&aq[0][0], sizeof(aq[0]), &a2[0][0], 128u, &abias[0][0],
                                   M, B_q2h + n0 * q2h_stride, q2h_stride, npairs, out_m4);
#endif
                    for (size_t m = 0; m < M; m++) {
                        const float *om = out_m4 + m * 4u;
                        if (out_logits) memcpy(out_logits + m * N + n0, om, 4u * sizeof(float));
                        for (size_t d = 0; d < 4u; d++) {
                            if (used[m] < Q2H_LOCAL_TOPK || om[d] > my_v[m][0])
                                q2h_heap_push(my_v[m], my_i[m], &used[m], om[d], (int)(n0 + d));
                        }
                    }
                }
            } else {
                for (; rp + 3u < p_end; rp += 4u) {
                    const size_t n0 = 2u * rp;
                    if (rp + 8u < p_end) __builtin_prefetch(B_q2h + (n0 + 16u) * q2h_stride, 0, 0);
                    float out8[8];
                    q2h_oct_sve128(aq[0], a2[0], abias[0], B_q2h + n0 * q2h_stride, q2h_stride, npairs, out8);
                    if (out_logits) memcpy(out_logits + n0, out8, 8u * sizeof(float));
                    for (size_t d = 0; d < 8u; d++) {
                        if (used[0] < Q2H_LOCAL_TOPK || out8[d] > my_v[0][0])
                            q2h_heap_push(my_v[0], my_i[0], &used[0], out8[d], (int)(n0 + d));
                    }
                }
                for (; rp + 1u < p_end; rp += 2u) {
                    const size_t n0 = 2u * rp;
                    float out4[4];
                    q2h_quad_sve128(aq[0], a2[0], abias[0], B_q2h + n0 * q2h_stride, q2h_stride, npairs, out4);
                    if (out_logits) memcpy(out_logits + n0, out4, 4u * sizeof(float));
                    for (size_t d = 0; d < 4u; d++) {
                        if (used[0] < Q2H_LOCAL_TOPK || out4[d] > my_v[0][0])
                            q2h_heap_push(my_v[0], my_i[0], &used[0], out4[d], (int)(n0 + d));
                    }
                }
            }
        }
#endif
        for (; rp < p_end; rp++) {
            const size_t n0 = 2u * rp;
            for (size_t m = 0; m < M; m++) {
                float v0, v1;
#ifdef __ARM_FEATURE_SVE
                if (svcntb() == 16) {
                    q2h_dot_pair_sve128(aq[m], a2[m], abias[m],
                                        B_q2h + n0 * q2h_stride, B_q2h + (n0 + 1u) * q2h_stride,
                                        npairs, &v0, &v1);
                } else
#elif defined(__x86_64__)
                if (xk->q2h_pair) {
                    xk->q2h_pair(aq[m], a2[m], abias[m],
                                 B_q2h + n0 * q2h_stride, B_q2h + (n0 + 1u) * q2h_stride,
                                 npairs, &v0, &v1);
                } else
#endif
                {
                    v0 = q2h_dot_scalar(aq[m], a2[m], abias[m], B_q2h + n0 * q2h_stride, npairs);
                    v1 = q2h_dot_scalar(aq[m], a2[m], abias[m], B_q2h + (n0 + 1u) * q2h_stride, npairs);
                }
                if (out_logits) {
                    out_logits[m * N + n0 + 0u] = v0;
                    out_logits[m * N + n0 + 1u] = v1;
                }
                if (used[m] < Q2H_LOCAL_TOPK || v0 > my_v[m][0]) q2h_heap_push(my_v[m], my_i[m], &used[m], v0, (int) n0);
                if (used[m] < Q2H_LOCAL_TOPK || v1 > my_v[m][0]) q2h_heap_push(my_v[m], my_i[m], &used[m], v1, (int)(n0 + 1u));
            }
        }
        if (tid == nth - 1 && (N & 1u)) {
            const size_t last_n = N - 1u;
            for (size_t m = 0; m < M; m++) {
                float vl = q2h_dot_scalar(aq[m], a2[m], abias[m], B_q2h + last_n * q2h_stride, npairs);
                if (out_logits) out_logits[m * N + last_n] = vl;
                if (used[m] < Q2H_LOCAL_TOPK || vl > my_v[m][0]) q2h_heap_push(my_v[m], my_i[m], &used[m], vl, (int) last_n);
            }
        }

        /* Rescore each thread's local top-32 candidates per row against exact Q8_0 in place! */
        for (size_t m = 0; m < M; m++) {
            float *dst_v = h_vals + ((size_t) tid * M + m) * Q2H_LOCAL_TOPK;
            int   *dst_i = h_ids  + ((size_t) tid * M + m) * Q2H_LOCAL_TOPK;
            for (int k = 0; k < used[m]; k++) {
                if (k + 3 < used[m]) {
                    __builtin_prefetch(B_q8 + (size_t) my_i[m][k + 3] * q8_stride, 0, 0);
                }
                int id = my_i[m][k];
                float ex;
#ifdef __ARM_FEATURE_SVE
                if (svcntb() == 16) ex = q8_0_q8_0_dot_sve128(aq[m], B_q8 + (size_t) id * q8_stride, nb);
                else
#elif defined(__x86_64__)
                if (xk->q8) ex = xk->q8(aq[m], B_q8 + (size_t) id * q8_stride, nb);
                else
#endif
                {
                    ex = 0.0f;
                    for (size_t b = 0; b < nb; b++) {
                        uint16_t raw_ad, raw_bd;
                        memcpy(&raw_ad, aq[m] + b * 34u, 2u);
                        const uint8_t *bb = B_q8 + (size_t) id * q8_stride + b * 34u;
                        memcpy(&raw_bd, bb, 2u);
                        const int8_t *qa = (const int8_t *)(aq[m] + b * 34u + 2u);
                        const int8_t *qb = (const int8_t *)(bb + 2u);
                        int32_t s = 0;
                        for (int i = 0; i < 32; i++) s += (int32_t) qa[i] * (int32_t) qb[i];
                        ex += f16_to_f32_fast(raw_ad) * f16_to_f32_fast(raw_bd) * (float) s;
                    }
                }
                if (!isfinite(ex)) nonfinite = 1;
                dst_v[k] = ex;
                dst_i[k] = id;
                if (out_logits) out_logits[m * N + (size_t) id] = ex;
            }
            h_used[(size_t) tid * M + m] = used[m];
        }
    }

    if (nonfinite) {
        if (h_vals != h_vals_stk) free(h_vals);
        if (h_ids  != h_ids_stk)  free(h_ids);
        if (h_used != h_used_stk) free(h_used);
        return -1;
    }

    if (out_argmax_ids) {
        for (size_t m = 0; m < M; m++) {
            float best_v = -INFINITY;
            int best_id  = 0;
            int got_any  = 0;
            for (int t = 0; t < max_th; t++) {
                int u = h_used[(size_t) t * M + m];
                const float *tv = h_vals + ((size_t) t * M + m) * Q2H_LOCAL_TOPK;
                const int   *ti = h_ids  + ((size_t) t * M + m) * Q2H_LOCAL_TOPK;
                for (int k = 0; k < u; k++) {
                    if (!got_any || tv[k] > best_v || (tv[k] == best_v && ti[k] < best_id)) {
                        best_v  = tv[k];
                        best_id = ti[k];
                        got_any = 1;
                    }
                }
            }
            if (!got_any) {
                if (h_vals != h_vals_stk) free(h_vals);
                if (h_ids  != h_ids_stk)  free(h_ids);
                if (h_used != h_used_stk) free(h_used);
                return -1;
            }
            out_argmax_ids[m] = best_id;
        }
    }

    if (h_vals != h_vals_stk) free(h_vals);
    if (h_ids  != h_ids_stk)  free(h_ids);
    if (h_used != h_used_stk) free(h_used);
    return 0;
}
