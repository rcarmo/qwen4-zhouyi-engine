/* Compare unrescored Q2H values against independent two-row calls. A tiny
 * vocabulary test after exact rescoring would mask coarse scan errors. */
#define _GNU_SOURCE
#include "hw_caps.h"
#include "quant.h"
#include <stdio.h>
#include <omp.h>

enum { K = 2048, NB = K/32, RB = NB*34, WS = K/64*20 };
static uint8_t aq[8 * RB];
static float scale[8 * NB], bias[8 * NB];
static cix_q8_pack2_blk pk[4 * NB];

static void scan(const uint8_t *w, float *out, size_t m, size_t step) {
    for (size_t r = 0; r < m; r += step)
        cix_q2h_mx4_i8mm(pk + r/2*NB, NB, scale + r*NB, NB, bias + r*NB,
                         m-r < step ? m-r : step, w, WS, NB/2, out + 4*r);
}

int main(int argc, char **argv) {
    qwen4_setup_omp_topology(argv, "300000");
    int bench = argc == 2 && !strcmp(argv[1], "--bench");
    size_t n = bench ? 248320 : 128;
    uint8_t *w = malloc(n * WS);
    float *out = malloc(n * 8 * sizeof(float));
    if (!w || !out) return 1;
    unsigned rng = 67;
    for (size_t i = 0; i < n*WS; ++i) {
        rng = 1664525u*rng + 1013904223u;
        w[i] = rng >> 24;
        if (i % 20 == 1 || i % 20 == 3) w[i] = 0x20 + (w[i] & 15);
    }
    for (size_t i = 0; i < 8*NB; ++i) {
        scale[i] = 0.0007f * (1 + i%23);
        bias[i] = 0.013f * ((int)(i%31)-15);
        for (int j = 2; j < RB/NB; ++j) {
            rng = 1664525u*rng + 1013904223u;
            aq[i*34+j] = rng >> 24;
        }
    }
    for (size_t m = 3; m <= 8; ++m) {
        cix_q8_pack2(aq, RB, m, NB, pk);
        for (size_t i = 0; i < 128; i += 4) {
            float ref[32] = {0}, got[32] = {0};
            scan(w+i*WS, ref, m, 2);
            scan(w+i*WS, got, m, 8);
            if (memcmp(ref, got, sizeof(ref))) return 1;
        }
        if (!bench || (m != 3 && m != 4 && m != 8)) continue;
        for (int run = 0; run < 12; ++run) {
            size_t step = ((run ^ (run/2)) & 1) ? 8 : 2;
            double start = omp_get_wtime();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i += 4) scan(w+i*WS, out+i*m, m, step);
            printf("rows=%zu step=%zu ms=%.3f\n", m, step, 1e3*(omp_get_wtime()-start));
        }
    }
    free(w); free(out);
    puts("PASS: unrescored Arm head matches row pairs, M=3..8");
    return 0;
}
