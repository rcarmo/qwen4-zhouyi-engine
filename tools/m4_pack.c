/*
 * Offline M4 byte-exact Q4_K -> Zhouyi `q4m` weight panel packer verifier.
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "quant.h"

static int parse_size_arg(const char *s, size_t *out) {
    if (!s || !*s) return -1;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v > SIZE_MAX) return -1;
    *out = (size_t) v;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <raw_w.bin> <N> <K> <ns> <expected_packed.bin> [offset]\n", argv[0]);
        return 2;
    }
    size_t N = 0, K = 0, ns = 0, offset = 0;
    if (parse_size_arg(argv[2], &N) != 0 ||
        parse_size_arg(argv[3], &K) != 0 ||
        parse_size_arg(argv[4], &ns) != 0 ||
        (argc > 6 && parse_size_arg(argv[6], &offset) != 0)) {
        fprintf(stderr, "invalid numeric argument\n");
        return 2;
    }
    size_t cap = q4k_pack_expert_bytes(N, K, ns);
    if (cap == 0 || N > SIZE_MAX / ((K / 256) * 144)) {
        fprintf(stderr, "invalid or unaligned shape N=%zu K=%zu ns=%zu\n", N, K, ns);
        return 2;
    }
    size_t want_raw = N * (K / 256) * 144;

    int rc = 1;
    uint8_t *raw = NULL, *packed = NULL, *expected = NULL;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); goto out; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); goto out; }
    long raw_len = ftell(f);
    if (raw_len < 0 || (size_t) raw_len != want_raw || fseek(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "raw size %ld != expected %zu\n", raw_len, want_raw);
        fclose(f);
        goto out;
    }
    raw = malloc(want_raw);
    if (!raw || fread(raw, 1, want_raw, f) != want_raw) {
        fprintf(stderr, "failed reading %s\n", argv[1]);
        fclose(f);
        goto out;
    }
    fclose(f);

    packed = malloc(cap);
    if (!packed) goto out;
    size_t got = q4k_pack_expert(raw, N, K, ns, packed);
    if (got != cap) {
        fprintf(stderr, "pack failed\n");
        goto out;
    }

    f = fopen(argv[5], "rb");
    if (!f) { perror(argv[5]); goto out; }
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); goto out; }
    long exp_len = ftell(f);
    if (exp_len < 0 || offset > (size_t) exp_len || got > (size_t) exp_len - offset ||
        fseek(f, (long) offset, SEEK_SET) != 0) {
        fprintf(stderr, "expected file too short for %zu B at offset %zu\n", got, offset);
        fclose(f);
        goto out;
    }
    expected = malloc(got);
    if (!expected || fread(expected, 1, got, f) != got) {
        fclose(f);
        goto out;
    }
    fclose(f);

    size_t mism = 0, first = SIZE_MAX;
    for (size_t i = 0; i < got; i++) {
        if (packed[i] != expected[i]) {
            mism++;
            if (first == SIZE_MAX) first = i;
        }
    }
    if (mism == 0) {
        printf("M4 PASS: byte-exact against reference pack (%zu B)\n", got);
        rc = 0;
    } else {
        printf("M4 FAIL: %zu/%zu bytes differ, first at %zu (packed %02x expected %02x)\n",
               mism, got, first, packed[first], expected[first]);
    }

out:
    free(raw);
    free(packed);
    free(expected);
    return rc;
}
