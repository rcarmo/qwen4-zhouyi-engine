#include "quant.h"
#if defined(__aarch64__)
#include "quant_sve.h"
#endif
#include "quant_simd.h"
#include "gguf.h"
#include "quant_iq_tables.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#endif

static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static float rd_f32(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }

int ggml_is_supported_linear_type(uint32_t t) {
    switch (t) {
    case GGML_T_F32:
    case GGML_T_F16:
    case GGML_T_BF16:
    case GGML_T_Q8_0:
    case GGML_T_Q2_K:
    case GGML_T_Q3_K:
    case GGML_T_Q4_K:
    case GGML_T_Q5_K:
    case GGML_T_Q6_K:
    case GGML_T_IQ2_XXS:
    case GGML_T_IQ2_XS:
    case GGML_T_IQ3_XXS:
    case GGML_T_IQ1_S:
    case GGML_T_IQ3_S:
    case GGML_T_IQ2_S:
    case GGML_T_IQ4_NL:
    case GGML_T_IQ4_XS:
    case GGML_T_IQ1_M:
        return 1;
    default:
        return 0;
    }
}

int ggml_is_q8k_type(uint32_t t) {
    switch (t) {
    case GGML_T_Q8_0:
    case GGML_T_Q2_K:
    case GGML_T_Q3_K:
    case GGML_T_Q4_K:
    case GGML_T_Q5_K:
    case GGML_T_Q6_K:
    case GGML_T_IQ2_XXS:
    case GGML_T_IQ2_XS:
    case GGML_T_IQ2_S:
    case GGML_T_IQ3_XXS:
    case GGML_T_IQ3_S:
    case GGML_T_IQ1_S:
    case GGML_T_IQ1_M:
    case GGML_T_IQ4_XS:
        return 1;
    default:
        return 0;
    }
}

size_t ggml_weight_row_bytes(uint32_t t, size_t K) {
    uint64_t bytes;
    if (!ggml_is_supported_linear_type(t) || !K ||
        ggml_row_bytes(t, K, &bytes) != 0 || bytes > SIZE_MAX) return 0;
    return (size_t) bytes;
}

static void deq_q3k_block(const uint8_t *x, float *out) {
    const uint8_t *hm = x, *qs = x + 32, *sc = x + 96;
    const uint32_t lo_mask = 0x0f0f0f0fu, hi_mask = 0x03030303u;
    uint32_t utmp[4];
    memcpy(utmp, sc, 12);
    const uint32_t high = utmp[2];
    utmp[2] = ((utmp[0] >> 4) & lo_mask) | (((high >> 4) & hi_mask) << 4);
    utmp[3] = ((utmp[1] >> 4) & lo_mask) | (((high >> 6) & hi_mask) << 4);
    utmp[0] = (utmp[0] & lo_mask) | (((high >> 0) & hi_mask) << 4);
    utmp[1] = (utmp[1] & lo_mask) | (((high >> 2) & hi_mask) << 4);
    const uint8_t *ss = (const uint8_t *) utmp;
    float d = q4k_f16_to_f32(rd16(x + 108));
    for (int j = 0; j < 256; j += 128) {
        for (int l = 0; l < 32; l++) {
            int qidx = j + l, hi = (hm[l] >> (j / 32)) & 1;
            out[qidx] = d * (float)(ss[qidx / 16] - 32) * (float)((qs[l] & 3) - (hi ? 0 : 4));
            qidx = j + 32 + l; hi = (hm[l] >> (j / 32 + 1)) & 1;
            out[qidx] = d * (float)(ss[qidx / 16] - 32) * (float)(((qs[l] >> 2) & 3) - (hi ? 0 : 4));
            qidx = j + 64 + l; hi = (hm[l] >> (j / 32 + 2)) & 1;
            out[qidx] = d * (float)(ss[qidx / 16] - 32) * (float)(((qs[l] >> 4) & 3) - (hi ? 0 : 4));
            qidx = j + 96 + l; hi = (hm[l] >> (j / 32 + 3)) & 1;
            out[qidx] = d * (float)(ss[qidx / 16] - 32) * (float)(((qs[l] >> 6) & 3) - (hi ? 0 : 4));
        }
        qs += 32;
    }
}

static void deq_q5k_block(const uint8_t *x, float *out) {
    float d = q4k_f16_to_f32(rd16(x));
    float dmin = q4k_f16_to_f32(rd16(x + 2));
    const uint8_t *sc = x + 4, *qh = x + 16, *qs = x + 48;
    int s[8], m[8];
    for (int i = 0; i < 4; i++) { s[i] = sc[i] & 63; m[i] = sc[4+i] & 63; }
    for (int i = 0; i < 4; i++) {
        s[4+i] = (sc[8+i] & 0xf) | ((sc[i] >> 6) << 4);
        m[4+i] = (sc[8+i] >> 4)   | ((sc[4+i] >> 6) << 4);
    }
    for (int c = 0; c < 4; c++) {
        for (int j = 0; j < 32; j++) {
            int lo0 = qs[c*32+j] & 15, lo1 = qs[c*32+j] >> 4;
            int h0 = (qh[j] >> (2*c)) & 1, h1 = (qh[j] >> (2*c+1)) & 1;
            out[(2*c)*32+j]   = d * (float)s[2*c]   * (float)(lo0 + 16*h0) - dmin * (float)m[2*c];
            out[(2*c+1)*32+j] = d * (float)s[2*c+1] * (float)(lo1 + 16*h1) - dmin * (float)m[2*c+1];
        }
    }
}

static void deq_q6k_block(const uint8_t *x, float *out) {
    const uint8_t *ql = x, *qh = x + 128;
    const int8_t *sc = (const int8_t *)(x + 192);
    float d = q4k_f16_to_f32(rd16(x + 208));
    for (int j = 0; j < 2; j++) {
        for (int l = 0; l < 32; l++) {
            int q0 = (ql[l] & 15) | (((qh[l] >> 0) & 3) << 4);
            int q1 = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
            int q2 = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            int q3 = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            int base = j * 128;
            out[base + l]      = d * (float)sc[j*8 + 0 + l/16] * (float)(q0 - 32);
            out[base + 32 + l] = d * (float)sc[j*8 + 2 + l/16] * (float)(q1 - 32);
            out[base + 64 + l] = d * (float)sc[j*8 + 4 + l/16] * (float)(q2 - 32);
            out[base + 96 + l] = d * (float)sc[j*8 + 6 + l/16] * (float)(q3 - 32);
        }
        ql += 64; qh += 32;
    }
}

int ggml_dequant_row_f32(uint32_t t, const void *srcv, float *dst, size_t K) {
    if (!srcv || !dst || K > SIZE_MAX / sizeof(float) || !ggml_weight_row_bytes(t, K)) return -1;
    const uint8_t *src = (const uint8_t *) srcv;
    if (t == GGML_T_F32) { memcpy(dst, src, K * sizeof(float)); return 0; }
    if (t == GGML_T_F16) {
        for (size_t k = 0; k < K; k++) dst[k] = q4k_f16_to_f32(rd16(src + 2*k));
        return 0;
    }
    if (t == GGML_T_BF16) {
        for (size_t k = 0; k < K; k++) dst[k] = bf16_to_f32(rd16(src + 2*k));
        return 0;
    }
    if (t == GGML_T_Q8_0) return q8_dequant(src, dst, K);
    if (t == GGML_T_IQ4_NL) return iq4_nl_dequant_row(src, dst, K);
    if (K % 256u != 0) return -1;
    for (size_t b = 0; b < K / 256u; b++, src += ggml_weight_row_bytes(t, 256)) {
        float *y = dst + b * 256u;
        switch (t) {
        case GGML_T_Q2_K: q2k_deblock(src, y); break;
        case GGML_T_Q3_K: deq_q3k_block(src, y); break;
        case GGML_T_Q4_K:
            return q4k_dequant_to_f32(src, (int64_t)(K / 256u), dst) == (int64_t)(K / 256u) ? 0 : -1;
        case GGML_T_Q5_K: deq_q5k_block(src, y); break;
        case GGML_T_Q6_K: deq_q6k_block(src, y); break;
        case GGML_T_IQ2_XXS: {
            float d = q4k_f16_to_f32(rd16(src)); const uint16_t *q = (const uint16_t *)(src + 2);
            uint32_t aux[2]; int p = 0;
            for (int ib = 0; ib < 8; ib++) {
                memcpy(aux, q, 8); q += 4;
                const uint8_t *a = (const uint8_t *)aux; int ls = 2*(aux[1] >> 28) + 1;
                for (int l = 0; l < 4; l++, p += 8) {
                    const uint8_t *g = (const uint8_t *)(iq2xxs_grid + a[l]);
                    uint8_t signs = ksigns_iq2xs[(aux[1] >> (7*l)) & 127];
                    for (int j = 0; j < 8; j++) y[p+j] = d * .125f * (float)ls * (float)g[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
            }
            break;
        }
        case GGML_T_IQ2_XS: {
            float d = q4k_f16_to_f32(rd16(src)); const uint16_t *q=(const uint16_t*)(src+2); const uint8_t *sc=src+66; int p=0;
            for (int ib=0;ib<8;ib++) { int l1=2*(sc[ib]&15)+1,l2=2*(sc[ib]>>4)+1; for(int l=0;l<4;l++,p+=8){ const uint8_t *g=(const uint8_t*)(iq2xs_grid+(q[l]&511)); uint8_t signs=ksigns_iq2xs[q[l]>>9]; int ls=l<2?l1:l2; for(int j=0;j<8;j++) y[p+j]=d*.125f*ls*(float)g[j]*(signs&kmask_iq2xs[j]?-1:1);} q+=4;} break;
        }
        case GGML_T_IQ2_S: {
            float d=q4k_f16_to_f32(rd16(src)); const uint8_t *q=src+2,*qh=q+64,*sc=qh+8,*sg=q+32; int p=0;
            for(int ib=0;ib<8;ib++){int l1=1+2*(sc[ib]&15),l2=1+2*(sc[ib]>>4);for(int l=0;l<4;l++,p+=8){const uint8_t *g=(const uint8_t*)(iq2s_grid+(q[l]|((qh[ib]<<(8-2*l))&0x300)));int ls=l<2?l1:l2;for(int j=0;j<8;j++)y[p+j]=d*.125f*ls*(float)g[j]*(sg[l]&kmask_iq2xs[j]?-1:1);}q+=4;sg+=4;}break;
        }
        case GGML_T_IQ3_XXS: {
            float d=q4k_f16_to_f32(rd16(src));const uint8_t*q=src+2,*gas=q+64;int p=0;for(int ib=0;ib<8;ib++){uint32_t a;memcpy(&a,gas+4*ib,4);int ls=2*(a>>28)+1;for(int l=0;l<4;l++,p+=8){const uint8_t*g1=(const uint8_t*)(iq3xxs_grid+q[2*l]),*g2=(const uint8_t*)(iq3xxs_grid+q[2*l+1]);uint8_t sg=ksigns_iq2xs[(a>>(7*l))&127];for(int j=0;j<4;j++){y[p+j]=d*.25f*ls*g1[j]*(sg&kmask_iq2xs[j]?-1:1);y[p+j+4]=d*.25f*ls*g2[j]*(sg&kmask_iq2xs[j+4]?-1:1);}}q+=8;}break;
        }
        case GGML_T_IQ3_S: {
            float d=q4k_f16_to_f32(rd16(src));const uint8_t*q=src+2,*qh=q+64,*sg=qh+8,*sc=sg+32;int p=0;for(int ib=0;ib<4;ib++){int l1=1+2*(sc[ib]&15),l2=1+2*(sc[ib]>>4);for(int h=0;h<2;h++){for(int l=0;l<4;l++,p+=8){const uint8_t*g1=(const uint8_t*)(iq3s_grid+(q[2*l]|((qh[h]<<(8-2*l))&256))),*g2=(const uint8_t*)(iq3s_grid+(q[2*l+1]|((qh[h]<<(7-2*l))&256)));int ls=h?l2:l1;for(int j=0;j<4;j++){y[p+j]=d*ls*g1[j]*(sg[l]&kmask_iq2xs[j]?-1:1);y[p+4+j]=d*ls*g2[j]*(sg[l]&kmask_iq2xs[j+4]?-1:1);}}q+=8;sg+=4;}qh+=2;}break;
        }
        case GGML_T_IQ4_XS: {
            float d=q4k_f16_to_f32(rd16(src));uint16_t sh=rd16(src+2);const uint8_t*sl=src+4,*q=src+8;for(int ib=0,p=0;ib<4;ib++){int s1=(sl[ib]&15)|((sh<<4)&0x30),s2=(sl[ib]>>4)|((sh<<2)&0x30);sh>>=4;for(int j=0;j<16;j++){y[p+j]=d*(s1-32)*kvalues_iq4nl[q[j]&15];y[p+16+j]=d*(s1-32)*kvalues_iq4nl[q[j]>>4];}p+=32;q+=16;for(int j=0;j<16;j++){y[p+j]=d*(s2-32)*kvalues_iq4nl[q[j]&15];y[p+16+j]=d*(s2-32)*kvalues_iq4nl[q[j]>>4];}p+=32;q+=16;}break;
        }
        case GGML_T_IQ1_S: {
            float d=q4k_f16_to_f32(rd16(src));const uint8_t*q=src+2;const uint16_t*qh=(const uint16_t*)(q+32);int p=0;for(int ib=0;ib<8;ib++){int ls=2*((qh[ib]>>12)&7)+1,delta=qh[ib]&0x8000?-1:1;for(int l=0;l<4;l++,p+=8){const int8_t*g=(const int8_t*)(iq1s_grid+(q[l]|(((qh[ib]>>(3*l))&7)<<8)));for(int j=0;j<8;j++)y[p+j]=d*ls*(g[j]+IQ1S_DELTA*delta);}q+=4;}break;
        }
        case GGML_T_IQ1_M: {
            const uint8_t*q=src,*qh=q+32;const uint16_t*sc=(const uint16_t*)(qh+16);uint16_t us=(sc[0]>>12)|((sc[1]>>8)&0xf0)|((sc[2]>>4)&0xf00)|(sc[3]&0xf000);float d=q4k_f16_to_f32(us);int p=0;for(int ib=0;ib<8;ib++){int ls1=2*((sc[ib/2]>>(6*(ib%2)+0))&7)+1,ls2=2*((sc[ib/2]>>(6*(ib%2)+3))&7)+1;for(int l=0;l<4;l++,p+=8){const int8_t*g=(const int8_t*)(iq1s_grid+(q[l]|(((uint16_t)qh[l/2]<<(8-4*(l%2)))&0x700)));int delta=(qh[l/2]&((l%2)?0x80:0x08))?-1:1,ls=l<2?ls1:ls2;for(int j=0;j<8;j++)y[p+j]=d*ls*(g[j]+IQ1M_DELTA*delta);}q+=4;qh+=2;}break;
        }
        default: return -1;
        }
    }
    return 0;
}

static float q8k_dot_row(uint32_t type, const void *w, const uint8_t *q8, size_t nb) {
    if (type == GGML_T_F32 || type == GGML_T_F16 || type == GGML_T_BF16) {
        double sum = 0.0;
        const uint8_t *qw = (const uint8_t *) w;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *q = q8 + b * 292;
            float yd = rd_f32(q); const int8_t *yi = (const int8_t *)(q + 4);
            for (int i = 0; i < 256; i++) {
                float x = type == GGML_T_F32 ? rd_f32(qw + (b*256+i)*4) :
                          type == GGML_T_F16 ? q4k_f16_to_f32(rd16(qw + (b*256+i)*2)) :
                          bf16_to_f32(rd16(qw + (b*256+i)*2));
                sum += (double) yd * (double) yi[i] * (double) x;
            }
        }
        return (float) sum;
    }
    float deq[256];
    double sum = 0.0;
    size_t stride = ggml_weight_row_bytes(type, 256u);
    const uint8_t *qw = (const uint8_t *) w;
    for (size_t b = 0; b < nb; b++) {
        if (ggml_dequant_row_f32(type, qw + b * stride, deq, 256u) != 0) return NAN;
        const uint8_t *q = q8 + b * 292;
        float yd = rd_f32(q); const int8_t *yi = (const int8_t *)(q + 4);
        for (int i = 0; i < 256; i++) sum += (double) yd * (double) yi[i] * (double) deq[i];
    }
    return (float) sum;
}

int matmul_q8k_any_prequant(const uint8_t *A_q8k, const void *B, uint32_t t,
                            float *C, size_t M, size_t N, size_t K) {
    if (!A_q8k || !B || !C || M == 0 || N == 0 || K == 0 || (K % 256u) != 0 || !ggml_is_supported_linear_type(t)) return -1;
    const size_t nb = K / 256u, br = ggml_weight_row_bytes(t, K);
    if (!br || nb > SIZE_MAX / 292u || M > SIZE_MAX / sizeof(float) / N || N > SIZE_MAX / br) return -1;
    const size_t ar = nb * 292u;
    if (M > SIZE_MAX / ar) return -1;
    if (t == GGML_T_Q2_K) return matmul_q2k_q8k_prequant(A_q8k, B, C, M, N, K);
    if (t == GGML_T_Q4_K) return matmul_q4k_q8k_prequant(A_q8k, B, C, M, N, K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && (N * M * K >= 262144u))
#endif
    for (size_t n = 0; n < N; n++) {
        const uint8_t *w = (const uint8_t *) B + n * br;
        for (size_t m = 0; m < M; m++) C[m*N+n] = q8k_dot_row(t, w, A_q8k + m*ar, nb);
    }
    for (size_t i = 0; i < M*N; i++) if (!isfinite(C[i])) return -1;
    return 0;
}

int matmul_q8k_any_indexed(const uint8_t *A_q8k_pool, const size_t *row_indices,
                           const void *B, uint32_t t, float *C, size_t M, size_t N, size_t K) {
    if (!A_q8k_pool || !row_indices || !B || !C || M == 0 || N == 0 || K == 0 ||
        (K % 256u) != 0 || !ggml_is_supported_linear_type(t)) return -1;
    const size_t nb = K / 256u, br = ggml_weight_row_bytes(t, K);
    if (!br || nb > SIZE_MAX / 292u || M > SIZE_MAX / sizeof(float) / N || N > SIZE_MAX / br) return -1;
    const size_t ar = nb * 292u;
    for (size_t m = 0; m < M; m++) if (row_indices[m] >= SIZE_MAX / ar) return -1;
    if (M == 1u) return matmul_q8k_any_prequant(A_q8k_pool + row_indices[0] * ar, B, t, C, 1u, N, K);
    if (t == GGML_T_Q2_K) return matmul_q2k_q8k_indexed(A_q8k_pool, row_indices, B, C, M, N, K);
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (t == GGML_T_Q4_K && qwen4_compact_hc_enabled() && M >= 2u && (N & 1u) == 0u && nb <= 8u) {
        return cix_q4k_mm_i8mm_ex(A_q8k_pool, row_indices, (const uint8_t *) B, C, M, N, N, nb);
    }
#endif
#if defined(__x86_64__)
    const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
    if (t == GGML_T_Q4_K && xk->q4k_mx1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && N*M*K >= 262144u)
#endif
        for (size_t n = 0; n < N; n++) {
            const uint8_t *brow = (const uint8_t *) B + n * br;
            if (n + 2u < N) __builtin_prefetch((const uint8_t *) B + (n + 2u) * br, 0, 0);
            for (size_t m = 0; m < M; ) {
                size_t step = (M - m >= 4u) ? 4u : (M - m);
                const uint8_t *ptrs[4];
                float out4[4];
                for (size_t r = 0; r < step; r++) ptrs[r] = A_q8k_pool + row_indices[m + r] * ar;
                xk->q4k_mx1(brow, ptrs, step, nb, out4);
                for (size_t r = 0; r < step; r++) C[(m + r) * N + n] = out4[r];
                m += step;
            }
        }
        for (size_t i = 0; i < M * N; i++) if (!isfinite(C[i])) return -1;
        return 0;
    }
#elif defined(__ARM_FEATURE_SVE)
    if (t == GGML_T_Q4_K && svcntb() == 16) {
        int nonfinite = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(|:nonfinite) if (!omp_in_parallel() && N * M * K >= 262144u)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
            int tid = 0, nth = 1;
#endif
            const size_t n_pairs = N / 2u;
            size_t p_beg = 0, p_end = n_pairs;
            qwen4_omp_range(n_pairs, tid, nth, &p_beg, &p_end);
            for (size_t p = p_beg; p < p_end; p++) {
                const size_t n = 2u * p;
                const uint8_t *b0 = (const uint8_t *) B + (n + 0u) * br;
                const uint8_t *b1 = (const uint8_t *) B + (n + 1u) * br;
                for (size_t m = 0; m < M; m++) {
                    float v0, v1;
                    q4k_q8k_dot_pair_sve128(b0, b1, A_q8k_pool + row_indices[m] * ar, nb, &v0, &v1);
                    C[m * N + n + 0u] = v0;
                    C[m * N + n + 1u] = v1;
                    if (!isfinite(v0) || !isfinite(v1)) nonfinite = 1;
                }
            }
            if (tid == nth - 1 && (N & 1u)) {
                const size_t ln = N - 1u;
                const uint8_t *bl = (const uint8_t *) B + ln * br;
                for (size_t m = 0; m < M; m++) {
                    float vl = q4k_q8k_dot_sve128(bl, A_q8k_pool + row_indices[m] * ar, nb);
                    C[m * N + ln] = vl;
                    if (!isfinite(vl)) nonfinite = 1;
                }
            }
        }
        return nonfinite ? -1 : 0;
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (!omp_in_parallel() && N*M*K >= 262144u)
#endif
    for (size_t n=0;n<N;n++) for(size_t m=0;m<M;m++)
        C[m*N+n]=q8k_dot_row(t,(const uint8_t*)B+n*br,A_q8k_pool+row_indices[m]*ar,nb);
    for(size_t i=0;i<M*N;i++) if(!isfinite(C[i])) return -1;
    return 0;
}

int matmul_any_f32(const float *A, const void *B, uint32_t t, float *C, size_t M, size_t N, size_t K) {
    if (!A || !B || !C || M == 0 || N == 0 || K == 0 ||
        M > SIZE_MAX / sizeof(float) / N || M > SIZE_MAX / sizeof(float) / K) return -1;
    const size_t br = ggml_weight_row_bytes(t, K);
    if (!br || N > SIZE_MAX / br) return -1;
    if (t == GGML_T_F32) return matmul_f32(A, (const float *)B, C, M, N, K);
    if (t == GGML_T_BF16) return matmul_bf16_f32(A, (const uint16_t *)B, C, M, N, K);
#if defined(__x86_64__)
    if (t == GGML_T_F16) {
        const qwen4_x86_kernels *xk = qwen4_x86_get_kernels();
        if (xk->f16_mm) {
            if (xk->f16_mm(A, (const uint16_t *)B, C, M, N, K) != 0) return -1;
            for (size_t i = 0; i < M * N; i++) if (!isfinite(C[i])) return -1;
            return 0;
        }
    }
#endif
    if (t == GGML_T_Q8_0) return matmul_q8_0_f32(A, (const uint8_t *)B, C, M, N, K);
    if (ggml_is_q8k_type(t) && (K % 256u) == 0) {
        const size_t ar=K/256u*292u;
        if (M > SIZE_MAX / ar) return -1;
        uint8_t *aq=malloc(M*ar); if(!aq)return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(!omp_in_parallel()&&M>=8u)
#endif
        for(size_t m=0;m<M;m++) q8k_quant_row(A+m*K,aq+m*ar,K);
        int rc=matmul_q8k_any_prequant(aq,B,t,C,M,N,K);free(aq);return rc;
    }
    float *tmp=malloc(K*sizeof(float));if(!tmp)return -1;
    for(size_t n=0;n<N;n++){if(ggml_dequant_row_f32(t,(const uint8_t*)B+n*br,tmp,K)!=0){free(tmp);return -1;}for(size_t m=0;m<M;m++){double s=0;for(size_t k=0;k<K;k++)s+=(double)A[m*K+k]*(double)tmp[k];C[m*N+n]=(float)s;}}
    free(tmp);return 0;
}

int matmul_any_argmax_rows(const float *A, const void *B, uint32_t t,
                           size_t M, size_t N, size_t K, int *out_argmax) {
    if (!out_argmax || N == 0 || N > INT_MAX || !M || M > SIZE_MAX / sizeof(float) / N) return -1;
    if (t == GGML_T_Q8_0)
        return matmul_q8_0_argmax_rows(A, B, M, N, K, out_argmax);
    float *c=malloc(M*N*sizeof(float));if(!c)return -1;
    if(matmul_any_f32(A,B,t,c,M,N,K)!=0){free(c);return -1;}
    for(size_t m=0;m<M;m++){int best=0;float v=c[m*N];for(size_t n=1;n<N;n++)if(c[m*N+n]>v){v=c[m*N+n];best=(int)n;}out_argmax[m]=best;}
    free(c);return 0;
}
