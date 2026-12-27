#ifndef QWEN4_VISION_H
#define QWEN4_VISION_H

/*
 * Pure-C Qwen4 / Qwen3-VL Vision Encoder (`clip.projector_type = qwen3vl_merger`).
 *
 * Accelerations:
 *   - Load-time zero-padded `F16 -> Q8_0` compaction of `v.blk.*.ffn_down.weight`
 *     (`[4304 -> 4352, 1152]`, saving ~123 MiB RAM at >0.99998 cosine parity).
 *   - Persistent unified-RAM `HOST_CACHED` Iris Xe Vulkan weight arenas (`ENABLE_XE=1 --xe`)
 *     with `POSIX_FADV_DONTNEED` GGUF page eviction + N-column cooperative Xe/12-core-CPU GEMM.
 *   - L1-tiled `8x64` online-softmax FlashAttention partitioned across `4P+8E` via `qwen4_omp_range`.
 *   - Fused single-pass `LayerNorm -> Q8_0` and `Bias + GELU + Q8_0` quantisers + persistent scratch.
 */

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#define QWEN4_VIS_MAX_BLOCKS  32
#define QWEN4_VIS_DEFAULT_MIN_PIXELS (65536LL)   /* 256x256 -> 64 merged tokens */
#define QWEN4_VIS_DEFAULT_MAX_PIXELS (1048576LL) /* 1024x1024 -> 1024 merged tokens */

typedef struct {
    const float *ln1_w;
    const float *ln1_b;
    const void  *qkv_w;
    uint32_t     qkv_type;
    size_t       qkv_k_pad;
    const float *qkv_b;
    const void  *out_w;
    uint32_t     out_type;
    size_t       out_k_pad;
    const float *out_b;

    const float *ln2_w;
    const float *ln2_b;
    const void  *ffn_up_w;
    uint32_t     ffn_up_type;
    size_t       ffn_up_k_pad;
    const float *ffn_up_b;
    const void  *ffn_down_w;
    uint32_t     ffn_down_type;
    size_t       ffn_down_k_pad;
    const float *ffn_down_b;
} qwen4_vis_block_t;

typedef struct qwen4_vision_ctx {
    gguf_model_set gguf_set;
    int            loaded;
    int            compact_q2k;

    int            n_blocks;
    int            n_embd;      /* 1152 */
    int            n_ffn;       /* 4304 */
    int            n_heads;     /* 16   */
    int            d_head;      /* 72   */
    int            patch_size;  /* 16   */
    int            n_merge;     /* 2    */
    int            proj_dim;    /* 2048 */
    int            pos_grid;    /* 48 (48x48 = 2304) */
    float          ln_eps;      /* 1e-6 */
    float          image_mean[3];
    float          image_std[3];

    float         *patch_w_sum; /* [n_embd, patch_size*patch_size*3] F32 (owned) */
    const float   *patch_b;     /* [n_embd] F32 */
    const float   *pos_embd;    /* [pos_grid*pos_grid, n_embd] F32 */
    const float   *post_ln_w;   /* [n_embd] F32 */
    const float   *post_ln_b;   /* [n_embd] F32 */

    const void    *mm0_w;
    uint32_t       mm0_type;
    size_t         mm0_k_pad;
    const float   *mm0_b;

    const void    *mm2_w;
    uint32_t       mm2_type;
    size_t         mm2_k_pad;
    const float   *mm2_b;

    qwen4_vis_block_t blocks[QWEN4_VIS_MAX_BLOCKS];
    uint8_t       *owned_q2k_slab;
    size_t         owned_q2k_bytes;
    uint8_t       *owned_ffn_down_q8;
    const void    *gpu_arena_anchors[8];
    int            n_gpu_arenas;
    struct prefill_ctx *npu;

    /* Persistent high-water ViT execution workspace (zero malloc/free on warm images) */
    size_t         ws_pos_cap;
    float         *ws_patch_in;
    float         *ws_hidden;
    float         *ws_cur;
    float         *ws_qkv;
    float         *ws_attn_out;
    float         *ws_ffn_buf;
    float         *ws_kv_pack;
    float         *ws_rope_cs;
    uint8_t       *ws_aq8;
} qwen4_vision_ctx;

int qwen4_vision_load(qwen4_vision_ctx *ctx, const char *mmproj_path, int compact_q2k);
void qwen4_vision_free(qwen4_vision_ctx *ctx);

/* Compute Qwen3-VL smart_resize dimensions aligned to patch_size * n_merge (= 32). */
void qwen4_vision_smart_resize(int width, int height, int factor,
                               int64_t min_pixels, int64_t max_pixels,
                               int *out_w, int *out_h);

/* Encode RGB8 pixels [height, width, 3] into [(*out_nx)*(*out_ny), proj_dim] embeddings.
 * Caller frees `*out_embd` with `free()`. Returns 0 on success. */
int qwen4_vision_encode_rgb8(qwen4_vision_ctx *ctx,
                             const uint8_t *rgb, int width, int height,
                             int64_t min_pixels, int64_t max_pixels,
                             float **out_embd, int *out_nx, int *out_ny);

/* Decode encoded image bytes (PNG/JPEG/BMP/GIF/TGA/PPM/PSD) and run ViT + merger. */
int qwen4_vision_encode_memory(qwen4_vision_ctx *ctx,
                               const uint8_t *img_bytes, size_t img_len,
                               int64_t min_pixels, int64_t max_pixels,
                               float **out_embd, int *out_nx, int *out_ny);

/* Read image file from disk and run ViT + merger. */
int qwen4_vision_encode_file(qwen4_vision_ctx *ctx,
                             const char *image_path,
                             int64_t min_pixels, int64_t max_pixels,
                             float **out_embd, int *out_nx, int *out_ny);

#endif /* QWEN4_VISION_H */
