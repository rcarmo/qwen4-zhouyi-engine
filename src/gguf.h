#ifndef ZHOUYI_GGUF_H
#define ZHOUYI_GGUF_H

/*
 * Consolidated GGUF v3 mmap reader and multi-shard tensor binder.
 *
 * Handles:
 *   - Shard 1 (0 tensors, KV metadata + tokenizer) and weight shards 2 & 3
 *   - Exact GGML row-major block sizing along dims[0] (contiguous dimension)
 *   - Validated data_offset + offset + nbytes spans and general.alignment
 *   - Cross-shard tensor lookup by exact name (including split block 36)
 */

#include <stddef.h>
#include <stdint.h>

#define GGUF_MAX_NAME   256
#define GGUF_MAX_DIMS   8
#define GGUF_MAX_SHARDS 8

typedef enum {
    GGML_T_F32     = 0,
    GGML_T_F16     = 1,
    GGML_T_Q4_0    = 2,
    GGML_T_Q4_1    = 3,
    GGML_T_Q5_0    = 6,
    GGML_T_Q5_1    = 7,
    GGML_T_Q8_0    = 8,
    GGML_T_Q8_1    = 9,
    GGML_T_Q2_K    = 10,
    GGML_T_Q3_K    = 11,
    GGML_T_Q4_K    = 12,
    GGML_T_Q5_K    = 13,
    GGML_T_Q6_K    = 14,
    GGML_T_Q8_K    = 15,
    GGML_T_IQ2_XXS = 16,
    GGML_T_IQ2_XS  = 17,
    GGML_T_IQ3_XXS = 18,
    GGML_T_IQ1_S   = 19,
    GGML_T_IQ4_NL  = 20,
    GGML_T_IQ3_S   = 21,
    GGML_T_IQ2_S   = 22,
    GGML_T_IQ4_XS  = 23,
    GGML_T_IQ1_M   = 29,
    GGML_T_BF16    = 30,
    GGML_T_TQ1_0   = 34,
    GGML_T_TQ2_0   = 35,
} ggml_type_id;

const char *ggml_type_name(uint32_t type);
int ggml_type_block_info(uint32_t type, uint64_t *blck_size, uint64_t *type_size);
int ggml_row_bytes(uint32_t type, uint64_t ne0, uint64_t *out_bytes);

typedef struct {
    char name[GGUF_MAX_NAME];
    uint32_t ndim;
    uint64_t dims[GGUF_MAX_DIMS];  /* dims[0] is contiguous input width in GGML */
    uint32_t type;                 /* ggml_type_id */
    uint64_t offset;               /* byte offset relative to data_offset */
} gguf_tensor_info;

typedef struct {
    int fd;
    void *base;
    size_t file_size;

    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
    uint64_t alignment;

    gguf_tensor_info *tensors;
    int tensors_parsed;

    uint64_t kv_offset;
    uint64_t kv_size;
    uint64_t data_offset;
} gguf_file;

typedef struct gguf_model_set {
    gguf_file shards[GGUF_MAX_SHARDS];
    int n_shards;
    uint64_t total_tensors;
} gguf_model_set;

void gguf_file_init_empty(gguf_file *f);
int gguf_open(gguf_file *f, const char *path);
int gguf_open_random_ro(gguf_file *f, const char *path);
void gguf_close(gguf_file *f);

const gguf_tensor_info *gguf_find_tensor(const gguf_file *f, const char *name);
const void *gguf_tensor_data(const gguf_file *f, const char *name);
const void *gguf_tensor_ptr(const gguf_file *f, const gguf_tensor_info *t);
size_t gguf_tensor_size(const gguf_tensor_info *t);

int gguf_tensor_numel(const gguf_tensor_info *t, uint64_t *numel);
int gguf_tensor_nbytes(const gguf_tensor_info *t, uint64_t *nbytes);
int gguf_validate_tensor_span(const gguf_file *f, const gguf_tensor_info *t);

/* KV metadata queries (scans validated KV section in shard). Returns 0 on hit, -1 if absent/type mismatch. */
int gguf_get_u32(const gguf_file *f, const char *key, uint32_t *out);
int gguf_get_f32(const gguf_file *f, const char *key, float *out);
int gguf_get_str(const gguf_file *f, const char *key, const char **out_ptr, uint64_t *out_len);
int gguf_get_u32_arr(const gguf_file *f, const char *key, uint32_t *out, size_t cap, size_t *out_n);
int gguf_get_u64_arr(const gguf_file *f, const char *key, uint64_t *out, size_t cap, size_t *out_n);
int gguf_get_kv_array(const gguf_file *f, const char *key, uint32_t *out_type,
                      uint64_t *out_count, const uint8_t **out_data);

/* Multi-shard model set: opens all shards, rejects cross-shard duplicate tensor names. */
int gguf_set_open(gguf_model_set *set, const char *const *paths, int n_paths);
void gguf_set_close(gguf_model_set *set);
const gguf_tensor_info *gguf_set_find_tensor(const gguf_model_set *set, const char *name,
                                             const gguf_file **out_shard);
const void *gguf_set_require_tensor(const gguf_model_set *set, const char *name,
                                    uint32_t expected_type, uint32_t expected_ndim,
                                    const uint64_t *expected_dims, size_t *out_nbytes);

/* KV lookup across all shards in set (typically satisfied by shard 0). */
int gguf_set_get_u32(const gguf_model_set *set, const char *key, uint32_t *out);
int gguf_set_get_f32(const gguf_model_set *set, const char *key, float *out);
int gguf_set_find_kv_array(const gguf_model_set *set, const char *key, const gguf_file **out_shard,
                           uint32_t *out_type, uint64_t *out_count, const uint8_t **out_data);

/* Checked routed-expert loader across shards (supports split blocks and mixed K/IQ quants). */
int layer_load_experts_set(const gguf_model_set *set, int layer_idx,
                           const void **gate_data, size_t *gate_size,
                           const void **up_data, size_t *up_size,
                           const void **down_data, size_t *down_size);
int layer_load_experts_set_ex(const gguf_model_set *set, int layer_idx,
                              const void **gate_data, size_t *gate_size, uint32_t *gate_type,
                              const void **up_data, size_t *up_size, uint32_t *up_type,
                              const void **down_data, size_t *down_size, uint32_t *down_type);

#endif /* ZHOUYI_GGUF_H */
