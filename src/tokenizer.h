#ifndef ZHOUYI_TOKENIZER_H
#define ZHOUYI_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

typedef struct {
    int *table;       /* open-addressed token ID table */
    size_t capacity;
    size_t count;
    char **bytes;
    uint16_t *lengths;
    int32_t *types;
    int special_count;
    int *special_ids;

    uint32_t *pair_left;
    uint32_t *pair_right;
    int32_t *pair_rank;
    int32_t *pair_new_id;
    size_t pair_capacity;
    size_t pair_count;

    int eos_id;
    int pad_id;
    int byte_to_cp[256];
    int cp_to_byte[512];
} qwen_tokenizer;

int  tokenizer_init(qwen_tokenizer *tok, const gguf_model_set *set);
void tokenizer_cleanup(qwen_tokenizer *tok);
int  tokenizer_lookup(const qwen_tokenizer *tok, const uint8_t *bytes, size_t len);
int  tokenizer_encode(const qwen_tokenizer *tok, const char *text, int *ids, size_t cap,
                      size_t *out_count);
int  tokenizer_decode(const qwen_tokenizer *tok, const int *ids, size_t n_ids,
                      char *out, size_t cap, size_t *out_len);
int  tokenizer_is_special(const qwen_tokenizer *tok, int id);

#endif
