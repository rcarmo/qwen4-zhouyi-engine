#pragma once
#include "xe_backend.h"
#include "vk_mixer.h"

static inline int mali_opt_in(const char *key) {
    const char *v = getenv(key);
    return v && !strcmp(v, "1") && qwen4_xe_is_enabled() && qwen4_compact_hc_enabled();
}
static inline int gpu_wants_gdn(int rows) {
    return rows >= 32 && rows <= 1344 && mali_opt_in("QWEN4_MALI_GDN");
}
static inline int gpu_sparse_rows(int pos, int rows) {
    if (pos < 2048 || rows < 8 || (size_t)pos + rows > 65536 || !mali_opt_in("QWEN4_MALI_QSA")) return 0;
    const char *v = getenv("QWEN4_MALI_QSA_PCT");
    long pct = v ? strtol(v, NULL, 10) : 50;
    if (pct <= 0 || pct > 100) return 0;
    int n = (int)(rows * pct / 100);
    return n > 512 ? 512 : n;
}

/* Segment at snapshot boundaries. GPU commands never reference host state;
 * defer the final write to the potentially aliased active slab until success. */
static int gpu_gdn(const float *conv, const float *gates, const float *betas,
                   const float *initial, float *state, float *core, int rows,
                   int ns, const int *indices, float *const *snapshots) {
    static const uint32_t shader[] =
#include "gdn_spv.inc"
    ;
    const size_t state_bytes = QWEN4_SSM_DELTA_FLOATS * sizeof(float);
    float *stage = malloc(state_bytes + 256u * 4096u * sizeof(float));
    if (!stage) return 1;
    int rc = 0, cursor = 0;
    const float *prev = initial;
    while (cursor < rows) {
        int end = rows - cursor > 256 ? cursor + 256 : rows;
        for (int s = 0; s < ns; ++s)
            if (snapshots[s] && indices[s] >= cursor && indices[s] < end) end = indices[s]+1;
        const size_t len = end - cursor;
        const void *inputs[] = {conv + cursor*8192u, gates + cursor*32u, betas + cursor*32u, prev};
        const size_t bytes[] = {len*8192u*4, len*32u*4, len*32u*4, state_bytes, len*4096u*4 + state_bytes};
        rc = qwen4_vk_mix(VK_MIX_GDN, shader, sizeof(shader), inputs, bytes, stage, len, NULL, NULL);
        if (rc) break;
        memcpy(core + cursor*4096u, stage, len*4096u*4);
        prev = stage + len*4096u;
        for (int s = 0; s < ns; ++s)
            if (snapshots[s] && indices[s] == end-1) memcpy(snapshots[s], prev, state_bytes);
        cursor = end;
    }
    if (!rc) memcpy(state, prev, state_bytes);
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
