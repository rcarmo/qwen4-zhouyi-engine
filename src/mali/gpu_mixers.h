#pragma once
#include "xe_backend.h"
#include "vk_mixer.h"

static inline int mali_opt_in(const char *key) {
    const char *v = getenv(key);
    return v && !strcmp(v, "1") && qwen4_xe_is_enabled() && qwen4_compact_hc_enabled();
}
/* GPU mixers run only during prompt prefill. Decode, MTP and batched verify
 * must stay on the CPU even when max drafts push verification past 8 rows. */
static inline int gpu_wants_gdn(int rows, int prefill) {
    return prefill && rows >= 32 && rows <= 1344 && mali_opt_in("QWEN4_MALI_GDN");
}
static inline int gpu_sparse_rows(int pos, int rows, int prefill) {
    if (!prefill || pos < 0 || rows < 8 || (size_t)pos + rows > 65536 || pos + rows < 2052 ||
        !mali_opt_in("QWEN4_MALI_QSA")) return 0;
    const char *v = getenv("QWEN4_MALI_QSA_PCT");
    long pct = v ? strtol(v, NULL, 10) : 16;
    if (pct <= 0 || pct > 100) return 0;
    int n = (int)(rows * pct / 100);
    if (!n) n = 1;
    /* Only rows from the first completed 513th pool are sparse. */
    if (n > pos + rows - 2051) n = pos + rows - 2051;
    return n > 512 ? 512 : n;
}

/* CPU and Vulkan own disjoint V heads. Preserve the initial slab until the
 * entire batch succeeds so any failed segment can fall back to CPU WY. */
typedef struct {
    const float *conv, *gates, *betas;
    float *state, *core;
    int first, len;
} gdn_tail_job;

static int gdn_cpu_tail(void *opaque) {
    gdn_tail_job *job = opaque;
#pragma omp parallel for schedule(static) if (!omp_in_parallel())
    for (int row = job->first; row < 4096; ++row) {
        const int h = row / 128;
        float *s = job->state + (row - job->first)*128;
        for (int t = 0; t < job->len; ++t) {
            const float *x = job->conv + t*8192u;
            const float *q = x + (h % 16)*128, *k = q + 2048;
            float dp = cpu_gdn_scale_dot_cow_128(s, s, k, job->gates[t*32+h], 1);
            float delta = (x[4096+row] - dp) * job->betas[t*32+h];
            job->core[t*4096 + row] = cpu_gdn_mad_dot_128(s, k, delta, q, 1) * (1.f / sqrtf(128.f));
        }
    }
    return 0;
}

/* Segment at snapshot boundaries. GPU commands never reference host state;
 * defer the final write to the potentially aliased active slab until success. */
static int gpu_gdn(const float *conv, const float *gates, const float *betas,
                   const float *initial, float *state, float *core, int rows,
                   int ns, const int *indices, float *const *snapshots) {
    static const uint32_t shader[] =
#include "gdn_spv.inc"
    ;
    const char *value = getenv("QWEN4_MALI_GDN_HEADS");
    long heads = value ? strtol(value, NULL, 10) : 8;
    if (heads < 1 || heads > 32) return 1;
    size_t width = (size_t)heads * 128u;
    const size_t state_bytes = width * 128u * sizeof(float);
    size_t tail_bytes = QWEN4_SSM_DELTA_FLOATS * sizeof(float) - state_bytes;
    float *stage = malloc(state_bytes + tail_bytes + 256u * width * sizeof(float));
    if (!stage) return 1;
    float *tail = stage + width * (128u + 256u);
    if (tail_bytes) memcpy(tail, initial + width*128u, tail_bytes);
    int rc = 0, cursor = 0;
    const float *prev = initial;
    while (cursor < rows) {
        int end = rows - cursor > 256 ? cursor + 256 : rows;
        for (int s = 0; s < ns; ++s)
            if (snapshots[s] && indices[s] >= cursor && indices[s] < end) end = indices[s]+1;
        const size_t len = end - cursor;
        const void *inputs[] = {conv + cursor*8192u, gates + cursor*32u, betas + cursor*32u, prev};
        const size_t bytes[] = {len*8192u*4, len*32u*4, len*32u*4, state_bytes, len*width*4 + state_bytes};
        gdn_tail_job host = {inputs[0], inputs[1], inputs[2], tail, core + cursor*4096u, (int)width, (int)len};
        rc = qwen4_vk_mix(VK_MIX_GDN, shader, sizeof(shader), inputs, bytes, stage, len,
                          tail_bytes ? gdn_cpu_tail : NULL, &host);
        if (rc) break;
        for (size_t r = 0; r < len; ++r)
            memcpy(host.core + r*4096u, stage + r*width, width*sizeof(float));
        prev = stage + len*width;
        for (int s = 0; s < ns; ++s) {
            if (!snapshots[s] || indices[s] != end-1) continue;
            memcpy(snapshots[s], prev, state_bytes);
            if (tail_bytes) memcpy(snapshots[s] + width*128u, tail, tail_bytes);
        }
        cursor = end;
    }
    if (!rc) {
        memcpy(state, prev, state_bytes);
        if (tail_bytes) memcpy(state + width*128u, tail, tail_bytes);
    }
    free(stage);
    if (getenv("QWEN4_PROFILE")) fprintf(stderr, "mali: gdn rows=%d rc=%d\n", rows, rc);
    return rc;
}

static int gpu_sparse(const float *q, const uint16_t *k, const uint16_t *v,
                      const int *indices, int rows, size_t cells, float *out,
                      int (*work)(void *), void *arg) {
    static const uint32_t shader[] =
#include "sparse_spv.inc"
    ;
    const void *inputs[] = {q,k,v,indices};
    const size_t bytes[] = {rows*8192u*4, cells*512u*2, cells*512u*2, rows*2052u*4, rows*4096u*4};
    int rc = qwen4_vk_mix(VK_MIX_SPARSE, shader, sizeof(shader), inputs, bytes, out, rows, work, arg);
    if (getenv("QWEN4_PROFILE")) fprintf(stderr, "mali: sparse rows=%d cells=%zu rc=%d\n", rows,cells,rc);
    return rc;
}
