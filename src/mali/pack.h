#pragma once
#include "quant.h"
#include "xe_backend.h"

/* [64 Q8 blocks][scale,8 packed words][columns], CPU reads stay on GGUF. */
static inline const uint8_t *mali_pack_input_weights(const uint8_t *w, size_t cols) {
    if (!w || cols < 64 || cols > 12288 || cols % 64) return NULL;
    const size_t bytes = cols * 64 * 9 * sizeof(uint32_t);
    uint32_t *buf = malloc(bytes);
    if (!buf) return NULL;
    for (size_t b = 0; b < 64; ++b) {
        uint32_t *dst = buf + b * 9 * cols;
        for (size_t n = 0; n < cols; ++n) {
            const uint8_t *src = w + (64 * n + b) * 34;
            uint16_t h;
            memcpy(&h, src, 2);
            float d = f16_to_f32_fast(h);
            memcpy(dst + n, &d, 4);
            for (int i = 0; i < 8; ++i) memcpy(dst + (1 + i) * cols + n, src + 2 + 4 * i, 4);
        }
    }
    const uint8_t *src = (const uint8_t *)buf, *arena = NULL;
    int rc = qwen4_xe_setup_dense_spans(1, &src, &bytes, &arena);
    free(buf);
    return rc ? NULL : arena;
}
