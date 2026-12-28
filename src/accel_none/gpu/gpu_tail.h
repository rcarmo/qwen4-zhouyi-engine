#pragma once

/* No cooperative GPU split while the NPU owns the first rows. */
static inline int gpu_try_input_tail(const gpu_input_panel *panel, const float *input,
                                     const uint8_t *aq, const uint8_t *w, float *out,
                                     size_t rows, size_t cols, int prefill) {
    (void)panel; (void)input; (void)aq; (void)w; (void)out; (void)rows; (void)cols;
    (void)prefill; return 1;
}
