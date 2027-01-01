#include "tokenizer.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define EMPTY_ID (-1)
#define BYTE_CP_BASE 256

static uint64_t hash_bytes(const uint8_t *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static size_t next_pow2(size_t n) {
    size_t c = 1;
    while (c < n) {
        if (c > SIZE_MAX / 2) return 0;
        c *= 2;
    }
    return c;
}

static int cp_encode(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80) { out[0] = (uint8_t) cp; return 1; }
    if (cp < 0x800) {
        out[0] = (uint8_t) (0xC0 | (cp >> 6)); out[1] = (uint8_t) (0x80 | (cp & 63)); return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t) (0xE0 | (cp >> 12)); out[1] = (uint8_t) (0x80 | ((cp >> 6) & 63));
        out[2] = (uint8_t) (0x80 | (cp & 63)); return 3;
    }
    out[0] = (uint8_t) (0xF0 | (cp >> 18)); out[1] = (uint8_t) (0x80 | ((cp >> 12) & 63));
    out[2] = (uint8_t) (0x80 | ((cp >> 6) & 63)); out[3] = (uint8_t) (0x80 | (cp & 63)); return 4;
}

static int cp_decode(const uint8_t *p, size_t n, uint32_t *cp) {
    if (n < 1) return 0;
    uint8_t c = p[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c & 0xE0) == 0xC0 && n >= 2 && (p[1] & 0xC0) == 0x80) {
        *cp = ((c & 0x1F) << 6) | (p[1] & 63); return 2;
    }
    if ((c & 0xF0) == 0xE0 && n >= 3 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
        *cp = ((c & 0x0F) << 12) | ((p[1] & 63) << 6) | (p[2] & 63); return 3;
    }
    if ((c & 0xF8) == 0xF0 && n >= 4 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) {
        *cp = ((c & 7) << 18) | ((p[1] & 63) << 12) | ((p[2] & 63) << 6) | (p[3] & 63); return 4;
    }
    *cp = c;
    return 1;
}

static void init_byte_maps(qwen_tokenizer *tok) {
    for (int b = 0; b < 256; b++) tok->byte_to_cp[b] = b;
    int extra = 0;
    memset(tok->cp_to_byte, 0xFF, sizeof(tok->cp_to_byte));
    for (int b = 0; b < 256; b++) {
        int visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        int cp = visible ? b : BYTE_CP_BASE + extra++;
        tok->byte_to_cp[b] = cp;
        if (cp < 512) tok->cp_to_byte[cp] = b;
    }
}

int tokenizer_lookup(const qwen_tokenizer *tok, const uint8_t *bytes, size_t len) {
    if (!tok || !tok->table || !bytes) return -1;
    uint64_t h = hash_bytes(bytes, len);
    size_t i = (size_t) h & (tok->capacity - 1);
    for (size_t n = 0; n < tok->capacity; n++, i = (i + 1) & (tok->capacity - 1)) {
        int id = tok->table[i];
        if (id < 0) return -1;
        if (tok->lengths[id] == len && memcmp(tok->bytes[id], bytes, len) == 0) return id;
    }
    return -1;
}

static int token_insert(qwen_tokenizer *tok, int id) {
    uint64_t h = hash_bytes((const uint8_t *) tok->bytes[id], tok->lengths[id]);
    size_t i = (size_t) h & (tok->capacity - 1);
    while (tok->table[i] >= 0) i = (i + 1) & (tok->capacity - 1);
    tok->table[i] = id;
    return 0;
}

static int pair_slot(const qwen_tokenizer *tok, uint32_t left, uint32_t right,
                     size_t start, int allow_empty) {
    uint64_t h = ((uint64_t) left * UINT64_C(0x9E3779B185EBCA87)) ^
                 ((uint64_t) right * UINT64_C(0xC2B2AE3D27D4EB4F));
    size_t i = ((size_t) h + start) & (tok->pair_capacity - 1);
    for (size_t n = 0; n < tok->pair_capacity; n++, i = (i + 1) & (tok->pair_capacity - 1)) {
        if (tok->pair_rank[i] < 0) return allow_empty ? (int) i : -1;
        if (tok->pair_left[i] == left && tok->pair_right[i] == right) return (int) i;
    }
    return -1;
}

static int pair_lookup(const qwen_tokenizer *tok, int left, int right, int *new_id) {
    int slot = pair_slot(tok, (uint32_t) left, (uint32_t) right, 0, 0);
    if (slot < 0) return INT_MAX;
    if (new_id) *new_id = tok->pair_new_id[slot];
    return tok->pair_rank[slot];
}

static int parse_string_array(const uint8_t *p, uint64_t count, char ***out_ptrs, uint16_t **out_lens,
                              const uint8_t **out_end) {
    char **ptrs = calloc((size_t) count, sizeof(char *));
    uint16_t *lens = calloc((size_t) count, sizeof(uint16_t));
    if (!ptrs || !lens) { free(ptrs); free(lens); return -1; }
    for (uint64_t i = 0; i < count; i++) {
        uint64_t n;
        memcpy(&n, p, 8); p += 8;
        if (n <= UINT16_MAX) ptrs[i] = malloc((size_t) n + 1);
        if (!ptrs[i]) {
            while (i > 0) free(ptrs[--i]);
            free(ptrs); free(lens); return -1;
        }
        memcpy(ptrs[i], p, (size_t) n); ptrs[i][n] = 0; p += n;
        lens[i] = (uint16_t) n;
    }
    *out_ptrs = ptrs;
    *out_lens = lens;
    if (out_end) *out_end = p;
    return 0;
}

int tokenizer_init(qwen_tokenizer *tok, const gguf_model_set *set) {
    if (!tok || !set) return -1;
    memset(tok, 0, sizeof(*tok));
    for (int i = 0; i < 512; i++) tok->cp_to_byte[i] = -1;
    init_byte_maps(tok);

    const char *model = NULL; uint64_t model_len = 0;
    int model_ok = 0;
    for (int s = 0; s < set->n_shards; s++) {
        if (gguf_get_str(&set->shards[s], "tokenizer.ggml.model", &model, &model_len) == 0) { model_ok = 1; break; }
    }
    if (!model_ok || model_len != 4 || memcmp(model, "gpt2", 4) != 0) return -1;

    const gguf_file *tok_shard = NULL;
    uint32_t elem_type = 0;
    uint64_t n_tokens = 0;
    const uint8_t *token_data = NULL;
    if (gguf_set_find_kv_array(set, "tokenizer.ggml.tokens", &tok_shard,
                               &elem_type, &n_tokens, &token_data) != 0 ||
        elem_type != 8 || n_tokens == 0 || n_tokens > INT_MAX) return -1;

    tok->count = (size_t) n_tokens;
    tok->capacity = next_pow2(tok->count * 2 + 1);
    if (!tok->capacity || tok->capacity > SIZE_MAX / sizeof(int)) goto fail;
    tok->table = malloc(tok->capacity * sizeof(int));
    tok->types = calloc(tok->count, sizeof(int32_t));
    if (!tok->table || !tok->types) goto fail;
    for (size_t i = 0; i < tok->capacity; i++) tok->table[i] = EMPTY_ID;
    if (parse_string_array(token_data, n_tokens, &tok->bytes, &tok->lengths, NULL) != 0) goto fail;
    for (size_t i = 0; i < tok->count; i++) token_insert(tok, (int) i);

    uint32_t type_type = 0;
    uint64_t n_types = 0;
    const uint8_t *type_data = NULL;
    if (gguf_set_find_kv_array(set, "tokenizer.ggml.token_type", NULL,
                               &type_type, &n_types, &type_data) == 0) {
        if ((type_type != 4 && type_type != 5) || n_types != n_tokens) goto fail;
        for (size_t i = 0; i < tok->count; i++) memcpy(&tok->types[i], type_data + i * 4, 4);
    }
    for (size_t i = 0; i < tok->count; i++) {
        int angle_special = tok->lengths[i] >= 4 && tok->bytes[i][0] == '<' && tok->bytes[i][1] == '|' &&
                            tok->bytes[i][tok->lengths[i] - 2] == '|' &&
                            tok->bytes[i][tok->lengths[i] - 1] == '>';
        if ((tok->types[i] != 1 || angle_special) && tok->lengths[i] > 0) tok->special_count++;
    }
    tok->special_ids = malloc((size_t) tok->special_count * sizeof(int));
    if (tok->special_count && !tok->special_ids) goto fail;
    int sp = 0;
    for (size_t i = 0; i < tok->count; i++) {
        int angle_special = tok->lengths[i] >= 4 && tok->bytes[i][0] == '<' && tok->bytes[i][1] == '|' &&
                            tok->bytes[i][tok->lengths[i] - 2] == '|' &&
                            tok->bytes[i][tok->lengths[i] - 1] == '>';
        if ((tok->types[i] != 1 || angle_special) && tok->lengths[i] > 0) tok->special_ids[sp++] = (int) i;
    }

    uint32_t eos = 0, pad = 0;
    tok->eos_id = (gguf_set_get_u32(set, "tokenizer.ggml.eos_token_id", &eos) == 0 &&
                   (size_t) eos < tok->count) ? (int) eos : -1;
    tok->pad_id = (gguf_set_get_u32(set, "tokenizer.ggml.padding_token_id", &pad) == 0 &&
                   (size_t) pad < tok->count) ? (int) pad : -1;

    uint32_t merges_type = 0;
    uint64_t n_merges = 0;
    const uint8_t *merge_data = NULL;
    if (gguf_set_find_kv_array(set, "tokenizer.ggml.merges", NULL,
                               &merges_type, &n_merges, &merge_data) != 0 || merges_type != 8 || n_merges > INT_MAX) goto fail;
    tok->pair_capacity = next_pow2((size_t) n_merges * 2 + 1);
    tok->pair_left = malloc(tok->pair_capacity * sizeof(uint32_t));
    tok->pair_right = malloc(tok->pair_capacity * sizeof(uint32_t));
    tok->pair_rank = malloc(tok->pair_capacity * sizeof(int32_t));
    tok->pair_new_id = malloc(tok->pair_capacity * sizeof(int32_t));
    if (!tok->pair_left || !tok->pair_right || !tok->pair_rank || !tok->pair_new_id) goto fail;
    for (size_t i = 0; i < tok->pair_capacity; i++) tok->pair_rank[i] = -1;

    const uint8_t *p = merge_data;
    for (uint64_t i = 0; i < n_merges; i++) {
        uint64_t n; memcpy(&n, p, 8); p += 8;
        const uint8_t *s = p; p += n;
        if (n > SIZE_MAX) goto fail;
        size_t split = SIZE_MAX;
        for (size_t j = 0; j < (size_t) n; j++) if (s[j] == ' ') { split = j; break; }
        if (split == SIZE_MAX || split == 0 || split + 1 >= (size_t) n) goto fail;
        int left = tokenizer_lookup(tok, s, split);
        int right = tokenizer_lookup(tok, s + split + 1, (size_t) n - split - 1);
        if (left < 0 || right < 0) goto fail;
        size_t cat_len = tok->lengths[left] + tok->lengths[right];
        char *cat = malloc(cat_len);
        if (!cat) goto fail;
        memcpy(cat, tok->bytes[left], tok->lengths[left]);
        memcpy(cat + tok->lengths[left], tok->bytes[right], tok->lengths[right]);
        int merged = tokenizer_lookup(tok, (const uint8_t *) cat, cat_len);
        free(cat);
        if (merged < 0) continue;
        int slot = pair_slot(tok, (uint32_t) left, (uint32_t) right, 0, 1);
        if (slot < 0) goto fail;
        if (tok->pair_rank[slot] < 0) tok->pair_count++;
        tok->pair_left[slot] = (uint32_t) left;
        tok->pair_right[slot] = (uint32_t) right;
        tok->pair_rank[slot] = (int32_t) i;
        tok->pair_new_id[slot] = merged;
    }
    return 0;

fail:
    tokenizer_cleanup(tok);
    return -1;
}

void tokenizer_cleanup(qwen_tokenizer *tok) {
    if (!tok) return;
    if (tok->bytes) {
        for (size_t i = 0; i < tok->count; i++) free(tok->bytes[i]);
    }
    free(tok->bytes); free(tok->lengths); free(tok->types); free(tok->table);
    free(tok->special_ids);
    free(tok->pair_left); free(tok->pair_right); free(tok->pair_rank); free(tok->pair_new_id);
    memset(tok, 0, sizeof(*tok));
}

int tokenizer_is_special(const qwen_tokenizer *tok, int id) {
    if (!tok || id < 0 || (size_t) id >= tok->count) return 0;
    return tok->types[id] != 1;
}

static int is_ascii_letter(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_ascii_digit(uint8_t c) { return c >= '0' && c <= '9'; }

static int contraction_len(const uint8_t *p, size_t n) {
    if (n < 2 || p[0] != '\'') return 0;
    uint8_t a = p[1]; uint8_t au = (a >= 'a' && a <= 'z') ? (uint8_t) (a - 32) : a;
    if (au == 'S' || au == 'T' || au == 'M' || au == 'D') return 2;
    if (n >= 3 && au == 'R' && ((p[2] == 'e') || (p[2] == 'E'))) return 3;
    if (n >= 3 && au == 'V' && ((p[2] == 'e') || (p[2] == 'E'))) return 3;
    if (n >= 3 && ((au == 'L' || au == 'R') && p[2] == p[1])) return 3;
    return 0;
}

static size_t next_piece(const uint8_t *p, size_t n, size_t at) {
    size_t i = at;
    /* Qwen4 optional-prefix letter/mark alternative: one non-letter, non-number
     * byte followed by a letter/mark run, e.g. "_start" is a single BPE piece. */
    if (i + 1 < n && !is_ascii_letter(p[i]) && !is_ascii_digit(p[i]) &&
        p[i] != ' ' && p[i] != '\t' && p[i] != '\r' && p[i] != '\n' &&
        (is_ascii_letter(p[i + 1]) || p[i + 1] >= 0x80)) {
        size_t j = i + 2;
        while (j < n && (is_ascii_letter(p[j]) || p[j] >= 0x80)) j++;
        return j;
    }
    int c = contraction_len(p + i, n - i);
    if (c) return i + (size_t) c;
    if (p[i] == '\r' || p[i] == '\n') {
        if (p[i] == '\r' && i + 1 < n && p[i + 1] == '\n') return i + 2;
        return i + 1;
    }
    if (p[i] == ' ' || p[i] == '\t') {
        size_t j = i;
        while (j < n && (p[j] == ' ' || p[j] == '\t')) j++;
        if (j < n && (p[j] == '\r' || p[j] == '\n')) {
            while (j < n && (p[j] == '\r' || p[j] == '\n')) j++;
            return j;
        }
        if (j < n && !is_ascii_letter(p[j]) && !is_ascii_digit(p[j]) && p[j] != ' ') {
            size_t k = j;
            while (k < n && !is_ascii_letter(p[k]) && !is_ascii_digit(p[k]) && p[k] != ' ' && p[k] != '\t') k++;
            return k;
        }
        if (j < n && (is_ascii_letter(p[j]) || p[j] >= 0x80)) {
            i = j;
        } else {
            return j == n ? n : j + 1;
        }
    }
    if (is_ascii_letter(p[i]) || p[i] >= 0x80) {
        size_t j = i;
        while (j < n) {
            if (is_ascii_letter(p[j]) || p[j] >= 0x80) j++;
            else break;
        }
        return j;
    }
    if (is_ascii_digit(p[i])) return i + 1;
    size_t j = i + 1;
    while (j < n && !is_ascii_letter(p[j]) && !is_ascii_digit(p[j]) && p[j] != ' ' && p[j] != '\t' &&
           p[j] != '\r' && p[j] != '\n') j++;
    return j;
}

static int bpe_piece(const qwen_tokenizer *tok, const uint8_t *raw, size_t n, int *ids, size_t cap) {
    if (n > SIZE_MAX / sizeof(int) - 1u) return -1;
    int stack_tmp[256];
    int *tmp = (n < sizeof(stack_tmp) / sizeof(stack_tmp[0])) ? stack_tmp : malloc((n + 1u) * sizeof(int));
    if (!tmp) return -1;
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t enc[4];
        int cp = tok->byte_to_cp[raw[i]];
        int el = cp_encode((uint32_t) cp, enc);
        int id = tokenizer_lookup(tok, enc, (size_t) el);
        if (id < 0) { if (tmp != stack_tmp) free(tmp); return -1; }
        tmp[count++] = id;
    }
    for (;;) {
        int best_rank = INT_MAX, best_new = -1;
        for (size_t i = 0; i + 1 < count; i++) {
            int ni = -1;
            int rank = pair_lookup(tok, tmp[i], tmp[i + 1], &ni);
            if (rank < best_rank) { best_rank = rank; best_new = ni; }
        }
        if (best_rank == INT_MAX || best_new < 0) break;
        size_t w = 0;
        for (size_t r = 0; r < count; ) {
            if (r + 1 < count && pair_lookup(tok, tmp[r], tmp[r + 1], NULL) == best_rank) {
                int ni = -1; pair_lookup(tok, tmp[r], tmp[r + 1], &ni);
                tmp[w++] = ni;
                r += 2;
            } else tmp[w++] = tmp[r++];
        }
        count = w;
    }
    if (count > cap) { if (tmp != stack_tmp) free(tmp); return -1; }
    memcpy(ids, tmp, count * sizeof(int));
    if (tmp != stack_tmp) free(tmp);
    return (int) count;
}

int tokenizer_encode(const qwen_tokenizer *tok, const char *text, int *ids, size_t cap,
                     size_t *out_count) {
    if (!tok || !text || !ids || !out_count) return -1;
    const uint8_t *p = (const uint8_t *) text;
    size_t n = strlen(text), used = 0;
    size_t at = 0;
    while (at < n) {
        /* The plain tokenizer follows llama_tokenize(parse_special=false): markup-like
         * strings are ordinary BPE text. Chat-template callers may explicitly insert
         * known control-token IDs if parse-special behaviour is required. */
        size_t end = next_piece(p, n, at);
        if (end <= at) end = at + 1;
        int got = bpe_piece(tok, p + at, end - at, ids + used, cap - used);
        if (got < 0) return -1;
        used += (size_t) got;
        at = end;
    }
    *out_count = used;
    return 0;
}

int tokenizer_decode(const qwen_tokenizer *tok, const int *ids, size_t n_ids,
                      char *out, size_t cap, size_t *out_len) {
    if (!tok || !ids || !out || !out_len) return -1;
    size_t used = 0;
    for (size_t t = 0; t < n_ids; t++) {
        int id = ids[t];
        if (id < 0 || (size_t) id >= tok->count) return -1;
        if (tokenizer_is_special(tok, id)) {
            if (used + tok->lengths[id] > cap) return -1;
            memcpy(out + used, tok->bytes[id], tok->lengths[id]); used += tok->lengths[id];
            continue;
        }
        const uint8_t *p = (const uint8_t *) tok->bytes[id];
        size_t n = tok->lengths[id], off = 0;
        while (off < n) {
            uint32_t cp; int cl = cp_decode(p + off, n - off, &cp); off += (size_t) cl;
            int b = cp < 512 ? tok->cp_to_byte[cp] : -1;
            if (b >= 0) {
                if (used >= cap) return -1;
                out[used++] = (char) b;
            } else {
                if (used + (size_t) cl > cap) return -1;
                memcpy(out + used, p + off - (size_t) cl, (size_t) cl); used += (size_t) cl;
            }
        }
    }
    if (used < cap) out[used] = 0;
    *out_len = used;
    return 0;
}
