#pragma once
static inline int gpu_wants_gdn(int rows, int prefill) { (void)rows; (void)prefill; return 0; }
static inline int gpu_sparse_rows(int pos, int rows, int prefill) {
    (void)pos; (void)rows; (void)prefill; return 0;
}
static inline int gpu_gdn(const float *conv, const float *gates, const float *betas,
                          const float *initial, float *state, float *core, int rows,
                          int ns, const int *indices, float *const *snapshots) {
    (void)conv; (void)gates; (void)betas; (void)initial; (void)state; (void)core;
    (void)rows; (void)ns; (void)indices; (void)snapshots;
    return 1;
}
static inline int gpu_sparse(const float *q, const uint16_t *k, const uint16_t *v,
                             const int *indices, int rows, size_t cells, float *out,
                             int (*work)(void *), void *arg) {
    (void)q; (void)k; (void)v; (void)indices; (void)rows; (void)cells; (void)out;
    (void)work; (void)arg; return 1;
}
