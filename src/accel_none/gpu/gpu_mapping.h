#pragma once

static inline size_t gguf_try_shared_reflink(gguf_file *f) {
    (void)f;
    return 0;
}

static inline void gpu_track(const void *base, size_t size, size_t shared_bytes) {
    (void)base;
    (void)size;
    (void)shared_bytes;
}

static inline int gpu_untrack(const void *base) {
    (void)base;
    return 0;
}
