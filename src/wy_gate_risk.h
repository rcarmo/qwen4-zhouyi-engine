#pragma once

#include <stdint.h>
#include <string.h>

/* Negative log2 decay bands in Q8. 88/ln(2)*256 is between 32501 and
 * 32502; classify the interval covering the cutoff as ambiguous.
 * These are gate-only bounds, not bounds on Delta or on libm rounding. */
enum {
    WY_RISK_LT96, WY_RISK_LT112, WY_RISK_LT126, WY_RISK_NEAR,
    WY_RISK_CUTOFF, WY_RISK_ZERO, WY_RISK_AMBIG, WY_RISK_UNKNOWN, WY_RISK_BINS
};
enum { WY_RISK_NEG = 1, WY_RISK_GT1 = 2, WY_RISK_NONFINITE = 4, WY_RISK_SUBGATE = 8 };
typedef struct { unsigned lo, hi, zero, unknown; } wy_gate_decay;
typedef struct {
    unsigned suffix[WY_RISK_BINS], end[WY_RISK_BINS], unknown;
} wy_gate_v_risk;
typedef struct {
    _Alignas(64) uint64_t scan_ns;
    unsigned full, partial, short_tiles, interior;
    wy_gate_v_risk v[2];
} wy_gate_pair_risk;

static inline void wy_gate_decay_add(wy_gate_decay *d, const float *gate) {
    /* floor(256*log2(1+i/32)); the next entry +1 is an upper bound. */
    static const unsigned short log2_lo[33] = {
        0,11,22,33,43,53,63,73,82,91,100,109,117,125,134,141,149,
        157,164,172,179,186,193,200,206,213,219,225,232,238,244,250,256
    };
    uint32_t bits;
    memcpy(&bits, gate, sizeof(bits));
    const uint32_t mag = bits & UINT32_C(0x7fffffff);
    if (!mag) d->zero = 1; /* Both signs of zero take the live gate's -1000 branch. */
    else if (mag >= UINT32_C(0x7f800000)) d->unknown |= WY_RISK_NONFINITE;
    else if (bits != mag) d->unknown |= WY_RISK_NEG;
    else if (mag > UINT32_C(0x3f800000)) d->unknown |= WY_RISK_GT1;
    else if (mag < UINT32_C(0x00800000)) d->unknown |= WY_RISK_SUBGATE;
    else {
        const unsigned power = (127u - (mag >> 23)) * 256u;
        if (!(mag & UINT32_C(0x007fffff))) {
            d->lo += power;
            d->hi += power;
        } else {
            const unsigned i = (mag >> 18) & 31u;
            const unsigned high_log = log2_lo[i + 1] + 1u;
            d->lo += power > high_log ? power - high_log : 0;
            d->hi += power - log2_lo[i];
        }
    }
}

static inline int wy_gate_decay_bin(wy_gate_decay d) {
    if (d.unknown) return WY_RISK_UNKNOWN;
    if (d.zero) return WY_RISK_ZERO;
    if (d.hi < 96u * 256u) return WY_RISK_LT96;
    if (d.lo >= 96u * 256u && d.hi < 112u * 256u) return WY_RISK_LT112;
    if (d.lo >= 112u * 256u && d.hi < 126u * 256u) return WY_RISK_LT126;
    if (d.lo >= 126u * 256u && d.hi <= 32501u) return WY_RISK_NEAR;
    if (d.lo >= 32502u) return WY_RISK_CUTOFF;
    return WY_RISK_AMBIG;
}

static inline void wy_gate_risk_scan(wy_gate_pair_risk *pair, const float *gates, int rows, int kh,
                                    int n_snaps, const int *snap_indices, float *const *snap_bases) {
    /* Same geometry as the fused WY body. Short tiles take priority in coverage. */
    for (int c0 = 0; c0 < rows; c0 += 64) {
        const int end = c0 + 64 <= rows ? c0 + 64 : rows;
        if (end - c0 < 16) { pair->short_tiles++; continue; }
        int interior = 0;
        for (int s = 0; s < n_snaps; s++)
            if (snap_bases[s] && snap_indices[s] >= c0 && snap_indices[s] < end - 1) interior = 1;
        if (interior) { pair->interior++; continue; }
        if (end - c0 == 64) pair->full++;
        else pair->partial++;
        for (int vp = 0; vp < 2; vp++) {
            const int h = kh + vp * QWEN4_SSM_K_HEADS;
            wy_gate_v_risk *v = &pair->v[vp];
            wy_gate_decay suffix = {0};
            for (int r = end - 1; r >= c0; r--) {
                /* Delta[r] scales by D[end-1][r]: exclude gate[r] itself.
                 * The final row is never scaled, including in partial tiles. */
                if (r != end - 1) v->suffix[wy_gate_decay_bin(suffix)]++;
                wy_gate_decay_add(&suffix, gates + (size_t)r * QWEN4_SSM_V_HEADS + h);
            }
            v->end[wy_gate_decay_bin(suffix)]++;
            v->unknown |= suffix.unknown;
        }
    }
}
