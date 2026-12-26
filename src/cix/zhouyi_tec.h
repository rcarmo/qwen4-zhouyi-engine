#ifndef ZHOUYI_TEC_H
#define ZHOUYI_TEC_H

/*
 * Pure-C Zhouyi X2 VLIW TEC machine-code generator & DMA descriptor builder.
 *
 * Zero Python or vendor compiler dependency. Emits loadable 128-bit VLIW bundle
 * streams (`text`) and 32-byte DMA descriptor tables (`desc`) for `gemm_gs`
 * (`ks = 32, ns = 3, nrb = 2, kw = 4, drain = dma`):
 *   - ZHOUYI_KERN_F16: generic FP16 panel stream (verified byte-exact against
 *                      `assets/gemm_f16_24x2048x512/{blob.bin,desc.bin}`)
 *   - ZHOUYI_KERN_Q8F: native GGUF Q8_0 (`q8f`: 6,144 B (q+128) codes + 384 B
 *                      FP16 scales = 6,528 B/slice) for resident dense projections
 *   - ZHOUYI_KERN_Q2K: native 2-bit GGUF Q2_K (`q2k`: 1,536 B packed 2-bit codes +
 *                      1,536 B 16-weight (a, b) FP16 scales = 3,072 B/slice =
 *                      540,672 B/expert, LSRAM double-buffered `BPF = 1`)
 */

#include <stddef.h>
#include <stdint.h>

typedef enum {
    ZHOUYI_KERN_F16 = 0,
    ZHOUYI_KERN_Q8F = 1,
    ZHOUYI_KERN_Q2K = 2,
} zhouyi_kern_kind;

#define ZHOUYI_DESC_MAX_BYTES 160u
#define ZHOUYI_RODATA_BYTES   4096u

#define ZHOUYI_Q8F_SLICE_BYTES (6144u + 384u)   /* 6,528 B per 48-col x 128-K slice */
#define ZHOUYI_Q2K_SLICE_BYTES (1536u + 1536u)  /* 3,072 B per 48-col x 128-K slice */

/* Emit loadable TEC machine code (`*out_text`, caller `free()`s) and 32-B aligned
 * DMA descriptors (`out_desc[0 .. *out_desc_len)`). Returns 0 on success. */
int zhouyi_tec_build_gemm_gs(zhouyi_kern_kind kind, uint32_t c_stride,
                             uint8_t **out_text, size_t *out_text_len,
                             uint8_t out_desc[ZHOUYI_DESC_MAX_BYTES],
                             size_t *out_desc_len);

#endif /* ZHOUYI_TEC_H */
