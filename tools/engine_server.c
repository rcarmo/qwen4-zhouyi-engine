#define _GNU_SOURCE
/*
 * Standalone Qwen4-35B-A3B OpenAI-Compatible HTTP/1.1 + SSE Server (`engine_server`).
 *
 * Runtime dependencies: none beyond POSIX sockets + libc/libm, the mapped GGUF
 * shards, optional MTP GGUF (`--mtp-model`), and optional `/dev/aipu` (`--npu`).
 *
 * Features:
 *   - Remote TCP listener (`--host 0.0.0.0 --port 9932 [--api-key SECRET]`) + CORS
 *   - Endpoints:
 *       GET  /health, /v1/health
 *       GET  /v1/models, /models
 *       GET  /slots
 *       POST /v1/chat/completions, /chat/completions  (JSON & SSE `stream: true`)
 *       POST /v1/completions, /completions            (JSON & SSE `stream: true`)
 *   - Exact Qwen4 chat template token encoding with control-token IDs (`<|im_start|>`,
 *     `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`) and
 *     anti-injection on message text
 *   - Automatic `<think>...</think>` -> `reasoning_content` split and
 *     `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
 *     -> OpenAI `tool_calls` parsing
 *   - Backed by `qwen4_session`: Ranked Adaptive N-Gram (`6/127`) + MTP1 (`blk.40`) +
 *     multi-checkpoint KV/GDN/PLE prefix reuse + 4-way Engram cache
 */

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "agent_tools.h"
#include "gpu_runtime.h"
#include "engine.h"
#include "npu.h"
#include "quant.h"
#include "gguf.h"
#include "hw_caps.h"
#include "speculative.h"
#include "tokenizer.h"
#include "vision.h"

#define MAX_HTTP_HEADER_BYTES (64 * 1024)
#define MAX_HTTP_BODY_BYTES   (64 * 1024 * 1024)
#define CHAT_REPLY_DEFAULT (-1)
#define MAX_STOP_SEQS         8
#define MAX_STOP_LEN          128
#define MAX_TOOL_CALLS        16
#define REPLY_CACHE_SLOTS     64
#define MAX_REQ_IMAGES        16
/* Each span borrows its embedding until generation finishes. infer_lock
 * serialises requests and every hit refreshes LRU, so a request must fit. */
#define VIS_CACHE_SLOTS       MAX_REQ_IMAGES

typedef struct server_ctx server_ctx;
static int server_encode_image_cached(server_ctx *srv, const uint8_t *raw, size_t raw_len,
                                      int *out_nx, int *out_ny, const float **out_embd,
                                      uint64_t *out_hash);
static int server_vision_enabled(const server_ctx *srv);

typedef struct {
    char *name;
    char *arguments_json;
} parsed_tool_call;

typedef struct {
    int    valid;
    int    includes_think_end;
    int    n_tools;
    char   request_id[64];
    parsed_tool_call tools[MAX_TOOL_CALLS];
    char  *content;
    size_t content_len;
    char  *reasoning;
    size_t reasoning_len;
    int   *body_ids;
    size_t n_body_ids;
} assistant_reply_entry;

static volatile sig_atomic_t g_stop_server = 0;
static int g_listen_fd = -1;

static void handle_sig(int sig) {
    (void) sig;
    g_stop_server = 1;
    int fd = __atomic_load_n(&g_listen_fd, __ATOMIC_RELAXED);
    if (fd >= 0) {
        (void) shutdown(fd, SHUT_RDWR);
    }
}

static int pin_perf_cores(void) {
    return qwen4_pin_perf_cpus();
}

/* ============================================================================
 * 1. Growable String / JSON Builder (`jbuf`)
 * ============================================================================ */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    int    oom;
} jbuf;

static void jbuf_init(jbuf *b) {
    memset(b, 0, sizeof(*b));
}

static void jbuf_free(jbuf *b) {
    if (!b) return;
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static int jbuf_reserve(jbuf *b, size_t extra) {
    if (b->oom) return -1;
    if (extra > SIZE_MAX - b->len - 1u) { b->oom = 1; return -1; }
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 512u;
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
        ncap *= 2u;
    }
    char *p = realloc(b->data, ncap);
    if (!p) { b->oom = 1; return -1; }
    b->data = p;
    b->cap = ncap;
    return 0;
}

static void jbuf_append_mem(jbuf *b, const char *s, size_t n) {
    if (n == 0) {
        if (!b->data && jbuf_reserve(b, 0) == 0) b->data[0] = '\0';
        return;
    }
    if (jbuf_reserve(b, n) != 0) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void jbuf_append_str(jbuf *b, const char *s) {
    if (!s) return;
    jbuf_append_mem(b, s, strlen(s));
}

static void jbuf_printf(jbuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void jbuf_printf(jbuf *b, const char *fmt, ...) {
    if (b->oom) return;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0 || jbuf_reserve(b, (size_t) n) != 0) { va_end(ap2); return; }
    vsnprintf(b->data + b->len, (size_t) n + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t) n;
}

static void jbuf_append_json_str_n(jbuf *b, const char *s, size_t n) {
    jbuf_append_mem(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char) s[i];
        switch (c) {
            case '"':  jbuf_append_mem(b, "\\\"", 2); break;
            case '\\': jbuf_append_mem(b, "\\\\", 2); break;
            case '\b': jbuf_append_mem(b, "\\b",  2); break;
            case '\f': jbuf_append_mem(b, "\\f",  2); break;
            case '\n': jbuf_append_mem(b, "\\n",  2); break;
            case '\r': jbuf_append_mem(b, "\\r",  2); break;
            case '\t': jbuf_append_mem(b, "\\t",  2); break;
            default:
                if (c < 0x20u) jbuf_printf(b, "\\u%04x", (unsigned) c);
                else jbuf_append_mem(b, (const char *) &c, 1);
                break;
        }
    }
    jbuf_append_mem(b, "\"", 1);
}

static void jbuf_append_json_str(jbuf *b, const char *s) {
    if (!s) { jbuf_append_str(b, "null"); return; }
    jbuf_append_json_str_n(b, s, strlen(s));
}

/* ============================================================================
 * 2. Minimal RFC-8259 JSON DOM Parser
 * ============================================================================ */
typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} jtype_t;

typedef struct jval jval;
struct jval {
    jtype_t     type;
    int         bval;
    double      nval;
    char       *sval;
    size_t      slen;
    jval      **items;
    char      **keys;
    size_t      count;
    const char *raw_start;
    size_t      raw_len;
};

static void jval_free(jval *v) {
    if (!v) return;
    free(v->sval);
    if (v->items) {
        for (size_t i = 0; i < v->count; i++) jval_free(v->items[i]);
        free(v->items);
    }
    if (v->keys) {
        for (size_t i = 0; i < v->count; i++) free(v->keys[i]);
        free(v->keys);
    }
    free(v);
}

typedef struct {
    const char *src;
    size_t      len;
    size_t      pos;
    int         depth;
} jparser;

static void jp_skip_ws(jparser *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static void jbuf_append_utf8(jbuf *b, uint32_t cp) {
    char u[4];
    if (cp <= 0x7Fu) {
        u[0] = (char) cp;
        jbuf_append_mem(b, u, 1);
    } else if (cp <= 0x7FFu) {
        u[0] = (char) (0xC0u | (cp >> 6));
        u[1] = (char) (0x80u | (cp & 0x3Fu));
        jbuf_append_mem(b, u, 2);
    } else if (cp <= 0xFFFFu) {
        u[0] = (char) (0xE0u | (cp >> 12));
        u[1] = (char) (0x80u | ((cp >> 6) & 0x3Fu));
        u[2] = (char) (0x80u | (cp & 0x3Fu));
        jbuf_append_mem(b, u, 3);
    } else if (cp <= 0x10FFFFu) {
        u[0] = (char) (0xF0u | (cp >> 18));
        u[1] = (char) (0x80u | ((cp >> 12) & 0x3Fu));
        u[2] = (char) (0x80u | ((cp >> 6) & 0x3Fu));
        u[3] = (char) (0x80u | (cp & 0x3Fu));
        jbuf_append_mem(b, u, 4);
    }
}

static int jp_parse_raw_string(jparser *p, char **out_s, size_t *out_len) {
    if (p->pos >= p->len || p->src[p->pos] != '"') return -1;
    p->pos++;
    jbuf sb;
    jbuf_init(&sb);
    if (jbuf_reserve(&sb, 16) != 0) return -1;
    sb.data[0] = '\0';

    while (p->pos < p->len) {
        unsigned char c = (unsigned char) p->src[p->pos++];
        if (c == '"') {
            if (sb.oom) { jbuf_free(&sb); return -1; }
            *out_s = sb.data;
            if (out_len) *out_len = sb.len;
            return 0;
        }
        if (c < 0x20u) { jbuf_free(&sb); return -1; }
        if (c != '\\') {
            jbuf_append_mem(&sb, (const char *) &c, 1);
            continue;
        }
        if (p->pos >= p->len) { jbuf_free(&sb); return -1; }
        char esc = p->src[p->pos++];
        switch (esc) {
            case '"':  jbuf_append_mem(&sb, "\"", 1); break;
            case '\\': jbuf_append_mem(&sb, "\\", 1); break;
            case '/':  jbuf_append_mem(&sb, "/",  1); break;
            case 'b':  jbuf_append_mem(&sb, "\b", 1); break;
            case 'f':  jbuf_append_mem(&sb, "\f", 1); break;
            case 'n':  jbuf_append_mem(&sb, "\n", 1); break;
            case 'r':  jbuf_append_mem(&sb, "\r", 1); break;
            case 't':  jbuf_append_mem(&sb, "\t", 1); break;
            case 'u': {
                if (p->pos + 4 > p->len) { jbuf_free(&sb); return -1; }
                uint32_t u1 = 0;
                for (int k = 0; k < 4; k++) {
                    int d = hex_digit(p->src[p->pos++]);
                    if (d < 0) { jbuf_free(&sb); return -1; }
                    u1 = (u1 << 4) | (uint32_t) d;
                }
                if (u1 >= 0xD800u && u1 <= 0xDBFFu &&
                    p->pos + 6 <= p->len && p->src[p->pos] == '\\' && p->src[p->pos + 1] == 'u') {
                    p->pos += 2;
                    uint32_t u2 = 0;
                    for (int k = 0; k < 4; k++) {
                        int d = hex_digit(p->src[p->pos++]);
                        if (d < 0) { jbuf_free(&sb); return -1; }
                        u2 = (u2 << 4) | (uint32_t) d;
                    }
                    if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                        u1 = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                    }
                }
                jbuf_append_utf8(&sb, u1);
                break;
            }
            default:
                jbuf_free(&sb);
                return -1;
        }
    }
    jbuf_free(&sb);
    return -1;
}

static jval *jp_parse_value(jparser *p);

static jval *jp_parse_array(jparser *p) {
    const char *start = p->src + p->pos;
    p->pos++; /* '[' */
    jp_skip_ws(p);
    jval *v = calloc(1, sizeof(*v));
    if (!v) return NULL;
    v->type = J_ARR;
    if (p->pos < p->len && p->src[p->pos] == ']') {
        p->pos++;
        v->raw_start = start;
        v->raw_len = (size_t) ((p->src + p->pos) - start);
        return v;
    }
    size_t cap = 0;
    while (p->pos < p->len) {
        jval *elem = jp_parse_value(p);
        if (!elem) { jval_free(v); return NULL; }
        if (v->count == cap) {
            size_t ncap = cap ? cap * 2u : 8u;
            jval **ni = realloc(v->items, ncap * sizeof(*ni));
            if (!ni) { jval_free(elem); jval_free(v); return NULL; }
            v->items = ni;
            cap = ncap;
        }
        v->items[v->count++] = elem;
        jp_skip_ws(p);
        if (p->pos >= p->len) { jval_free(v); return NULL; }
        if (p->src[p->pos] == ']') {
            p->pos++;
            v->raw_start = start;
            v->raw_len = (size_t) ((p->src + p->pos) - start);
            return v;
        }
        if (p->src[p->pos] != ',') { jval_free(v); return NULL; }
        p->pos++;
        jp_skip_ws(p);
    }
    jval_free(v);
    return NULL;
}

static jval *jp_parse_object(jparser *p) {
    const char *start = p->src + p->pos;
    p->pos++; /* '{' */
    jp_skip_ws(p);
    jval *v = calloc(1, sizeof(*v));
    if (!v) return NULL;
    v->type = J_OBJ;
    if (p->pos < p->len && p->src[p->pos] == '}') {
        p->pos++;
        v->raw_start = start;
        v->raw_len = (size_t) ((p->src + p->pos) - start);
        return v;
    }
    size_t cap = 0;
    while (p->pos < p->len) {
        char *key = NULL;
        if (jp_parse_raw_string(p, &key, NULL) != 0) { jval_free(v); return NULL; }
        jp_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != ':') { free(key); jval_free(v); return NULL; }
        p->pos++;
        jval *val = jp_parse_value(p);
        if (!val) { free(key); jval_free(v); return NULL; }
        if (v->count == cap) {
            size_t ncap = cap ? cap * 2u : 8u;
            char **nk = realloc(v->keys, ncap * sizeof(*nk));
            jval **ni = realloc(v->items, ncap * sizeof(*ni));
            if (!nk || !ni) {
                if (nk) v->keys = nk;
                if (ni) v->items = ni;
                free(key); jval_free(val); jval_free(v);
                return NULL;
            }
            v->keys = nk;
            v->items = ni;
            cap = ncap;
        }
        v->keys[v->count] = key;
        v->items[v->count] = val;
        v->count++;
        jp_skip_ws(p);
        if (p->pos >= p->len) { jval_free(v); return NULL; }
        if (p->src[p->pos] == '}') {
            p->pos++;
            v->raw_start = start;
            v->raw_len = (size_t) ((p->src + p->pos) - start);
            return v;
        }
        if (p->src[p->pos] != ',') { jval_free(v); return NULL; }
        p->pos++;
        jp_skip_ws(p);
    }
    jval_free(v);
    return NULL;
}

static jval *jp_parse_value(jparser *p) {
    if (p->depth > 64) return NULL;
    jp_skip_ws(p);
    if (p->pos >= p->len) return NULL;
    const char *start = p->src + p->pos;
    char c = p->src[p->pos];

    if (c == '{') {
        p->depth++;
        jval *v = jp_parse_object(p);
        p->depth--;
        return v;
    }
    if (c == '[') {
        p->depth++;
        jval *v = jp_parse_array(p);
        p->depth--;
        return v;
    }
    if (c == '"') {
        char *s = NULL;
        size_t slen = 0;
        if (jp_parse_raw_string(p, &s, &slen) != 0) return NULL;
        jval *v = calloc(1, sizeof(*v));
        if (!v) { free(s); return NULL; }
        v->type = J_STR;
        v->sval = s;
        v->slen = slen;
        v->raw_start = start;
        v->raw_len = (size_t) ((p->src + p->pos) - start);
        return v;
    }
    if (p->pos + 4 <= p->len && memcmp(start, "true", 4) == 0) {
        p->pos += 4;
        jval *v = calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->type = J_BOOL; v->bval = 1; v->raw_start = start; v->raw_len = 4;
        return v;
    }
    if (p->pos + 5 <= p->len && memcmp(start, "false", 5) == 0) {
        p->pos += 5;
        jval *v = calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->type = J_BOOL; v->bval = 0; v->raw_start = start; v->raw_len = 5;
        return v;
    }
    if (p->pos + 4 <= p->len && memcmp(start, "null", 4) == 0) {
        p->pos += 4;
        jval *v = calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->type = J_NULL; v->raw_start = start; v->raw_len = 4;
        return v;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        char numbuf[64];
        size_t n = 0;
        while (p->pos < p->len && n + 1 < sizeof(numbuf)) {
            char nc = p->src[p->pos];
            if ((nc >= '0' && nc <= '9') || nc == '-' || nc == '+' || nc == '.' || nc == 'e' || nc == 'E') {
                numbuf[n++] = nc;
                p->pos++;
            } else break;
        }
        numbuf[n] = '\0';
        char *endp = NULL;
        errno = 0;
        double d = strtod(numbuf, &endp);
        if (errno != 0 || !endp || *endp != '\0' || !isfinite(d)) return NULL;
        jval *v = calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->type = J_NUM; v->nval = d; v->raw_start = start; v->raw_len = n;
        return v;
    }
    return NULL;
}

static jval *json_parse(const char *src, size_t len) {
    jparser p = {.src = src, .len = len, .pos = 0, .depth = 0};
    jval *root = jp_parse_value(&p);
    if (!root) return NULL;
    jp_skip_ws(&p);
    if (p.pos != p.len) { jval_free(root); return NULL; }
    return root;
}

static const jval *jobj_get(const jval *obj, const char *key) {
    if (!obj || obj->type != J_OBJ || !key) return NULL;
    for (size_t i = 0; i < obj->count; i++) {
        if (strcmp(obj->keys[i], key) == 0) return obj->items[i];
    }
    return NULL;
}

static const char *jobj_str(const jval *obj, const char *key) {
    const jval *v = jobj_get(obj, key);
    return (v && v->type == J_STR) ? v->sval : NULL;
}

static int jobj_bool(const jval *obj, const char *key, int def) {
    const jval *v = jobj_get(obj, key);
    return (v && v->type == J_BOOL) ? v->bval : def;
}

static double jobj_num(const jval *obj, const char *key, double def) {
    const jval *v = jobj_get(obj, key);
    return (v && v->type == J_NUM && fabs(v->nval) <= FLT_MAX) ? v->nval : def;
}

static int jobj_int(const jval *obj, const char *key, int def) {
    double n = jobj_num(obj, key, def);
    return n >= INT_MIN && n <= INT_MAX ? (int) n : def;
}

static int json_token_id(const jval *v, size_t count) {
    if (!v || v->type != J_NUM || v->nval < 0 || v->nval > INT_MAX ||
        v->nval >= (double) count || v->nval != trunc(v->nval)) return -1;
    return (int) v->nval;
}

/* ============================================================================
 * 3. Qwen4 Special Tokens, Chat Template Encoder & Tool-Call XML Parser
 * ============================================================================ */
typedef struct {
    int id_im_start;
    int id_im_end;
    int id_think_start;
    int id_think_end;
    int id_tool_start;
    int id_tool_end;
    int id_vision_start;
    int id_vision_end;
    int id_image_pad;
    int id_endoftext;
} qwen4_special_ids;

static int init_special_ids(const qwen_tokenizer *tok, qwen4_special_ids *sp) {
    sp->id_im_start     = tokenizer_lookup(tok, (const uint8_t *) "<|im_start|>",     12);
    sp->id_im_end       = tokenizer_lookup(tok, (const uint8_t *) "<|im_end|>",       10);
    sp->id_think_start  = tokenizer_lookup(tok, (const uint8_t *) "<think>",           7);
    sp->id_think_end    = tokenizer_lookup(tok, (const uint8_t *) "</think>",          8);
    sp->id_tool_start   = tokenizer_lookup(tok, (const uint8_t *) "<tool_call>",      11);
    sp->id_tool_end     = tokenizer_lookup(tok, (const uint8_t *) "</tool_call>",     12);
    sp->id_vision_start = tokenizer_lookup(tok, (const uint8_t *) "<|vision_start|>", 16);
    sp->id_vision_end   = tokenizer_lookup(tok, (const uint8_t *) "<|vision_end|>",   14);
    sp->id_image_pad    = tokenizer_lookup(tok, (const uint8_t *) "<|image_pad|>",    13);
    sp->id_endoftext    = tokenizer_lookup(tok, (const uint8_t *) "<|endoftext|>",    13);
    return (sp->id_im_start >= 0 && sp->id_im_end >= 0 &&
            sp->id_think_start >= 0 && sp->id_think_end >= 0 &&
            sp->id_tool_start >= 0 && sp->id_tool_end >= 0) ? 0 : -1;
}

static uint64_t fnv1a64_bytes(const uint8_t *buf, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t) buf[i];
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t) len;
    h *= 1099511628211ULL;
    return h ? h : 1ULL;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static int b64_decode_alloc(const char *s, size_t slen, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    uint8_t *dst = malloc((slen * 3u) / 4u + 4u);
    if (!dst) return -1;
    size_t dlen = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char) s[i];
        if (c == '=' ) break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        int v = b64_val(c);
        if (v < 0) { free(dst); return -1; }
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[dlen++] = (uint8_t)((acc >> bits) & 0xffu);
        }
    }
    if (dlen == 0) { free(dst); return -1; }
    *out_buf = dst;
    *out_len = dlen;
    return 0;
}

static int extract_part_image_bytes(const jval *part, uint8_t **out_bytes, size_t *out_len) {
    *out_bytes = NULL;
    *out_len = 0;
    if (!part || part->type != J_OBJ) return 0;
    const char *tp = jobj_str(part, "type");
    const char *url = NULL;
    const char *raw_b64 = NULL;

    if (tp && (strcmp(tp, "image_url") == 0 || strcmp(tp, "input_image") == 0)) {
        const jval *iu = jobj_get(part, "image_url");
        if (iu && iu->type == J_OBJ) url = jobj_str(iu, "url");
        else if (iu && iu->type == J_STR) url = iu->sval;
        if (!url) url = jobj_str(part, "url");
    } else if (tp && strcmp(tp, "image") == 0) {
        const jval *src = jobj_get(part, "source");
        if (src && src->type == J_OBJ) {
            raw_b64 = jobj_str(src, "data");
            if (!raw_b64) url = jobj_str(src, "url");
        }
        if (!raw_b64 && !url) raw_b64 = jobj_str(part, "data");
        if (!raw_b64 && !url) url = jobj_str(part, "url");
    } else {
        return 0;
    }

    if (raw_b64 && *raw_b64) {
        return b64_decode_alloc(raw_b64, strlen(raw_b64), out_bytes, out_len) == 0 ? 1 : -1;
    }
    if (!url || !*url) return -1;
    if (strncmp(url, "data:", 5) == 0) {
        const char *comma = strchr(url + 5, ',');
        if (!comma) return -1;
        return b64_decode_alloc(comma + 1, strlen(comma + 1), out_bytes, out_len) == 0 ? 1 : -1;
    }
    if (strncmp(url, "file://", 7) == 0) url += 7;
    if (url[0] == '/' || (url[0] == '.' && url[1] == '/')) {
        FILE *fp = fopen(url, "rb");
        if (!fp) return -1;
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
        long sz = ftell(fp);
        if (sz <= 0 || sz > (64L << 20) || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return -1; }
        uint8_t *buf = malloc((size_t) sz);
        if (!buf) { fclose(fp); return -1; }
        if (fread(buf, 1, (size_t) sz, fp) != (size_t) sz) { free(buf); fclose(fp); return -1; }
        fclose(fp);
        *out_bytes = buf;
        *out_len = (size_t) sz;
        return 1;
    }
    return -1;
}

typedef struct {
    int   *ids;
    size_t len;
    size_t cap;
    int    err;
} tok_vec;

static int tv_push_id(tok_vec *tv, int id) {
    if (tv->err) return -1;
    if (tv->len == tv->cap) {
        size_t ncap = tv->cap ? tv->cap * 2u : 1024u;
        int *ni = realloc(tv->ids, ncap * sizeof(int));
        if (!ni) { tv->err = 1; return -1; }
        tv->ids = ni;
        tv->cap = ncap;
    }
    tv->ids[tv->len++] = id;
    return 0;
}

static int tv_push_text(tok_vec *tv, const qwen_tokenizer *tok, const char *text) {
    if (tv->err || !text || !text[0]) return tv->err ? -1 : 0;
    size_t slen = strlen(text);
    size_t max_add = slen * 2u + 64u;
    if (tv->len + max_add > tv->cap) {
        size_t ncap = tv->cap ? tv->cap : 1024u;
        while (ncap < tv->len + max_add) ncap *= 2u;
        int *ni = realloc(tv->ids, ncap * sizeof(int));
        if (!ni) { tv->err = 1; return -1; }
        tv->ids = ni;
        tv->cap = ncap;
    }
    size_t got = 0;
    if (tokenizer_encode(tok, text, tv->ids + tv->len, tv->cap - tv->len, &got) != 0) {
        tv->err = 1;
        return -1;
    }
    tv->len += got;
    return 0;
}

static void extract_content_text(const jval *content, jbuf *out) {
    if (!content || content->type == J_NULL) return;
    if (content->type == J_STR) {
        jbuf_append_mem(out, content->sval, content->slen);
        return;
    }
    if (content->type == J_ARR) {
        for (size_t i = 0; i < content->count; i++) {
            const jval *part = content->items[i];
            if (!part) continue;
            if (part->type == J_STR) {
                jbuf_append_mem(out, part->sval, part->slen);
            } else if (part->type == J_OBJ) {
                const char *tp = jobj_str(part, "type");
                const char *tx = jobj_str(part, "text");
                if ((!tp || strcmp(tp, "text") == 0) && tx) {
                    jbuf_append_str(out, tx);
                }
            }
        }
        return;
    }
    if (content->raw_start && content->raw_len > 0) {
        jbuf_append_mem(out, content->raw_start, content->raw_len);
    }
}

static void append_tools_section_tokens(tok_vec *tv, const qwen_tokenizer *tok,
                                        const qwen4_special_ids *sp, const jval *tools) {
    if (!tools || tools->type != J_ARR || tools->count == 0) return;
    jbuf out;
    jbuf_init(&out);
    jbuf_append_str(&out,
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for (size_t i = 0; i < tools->count; i++) {
        const jval *t = tools->items[i];
        if (!t || t->type != J_OBJ) continue;
        const jval *fn = jobj_get(t, "function");
        const char *tp = jobj_str(t, "type");
        if (tp && strcmp(tp, "function") == 0 && fn && t->raw_start) {
            jbuf_append_mem(&out, t->raw_start, t->raw_len);
        } else if (fn && fn->raw_start) {
            jbuf_append_str(&out, "{\"type\":\"function\",\"function\":");
            jbuf_append_mem(&out, fn->raw_start, fn->raw_len);
            jbuf_append_str(&out, "}");
        } else if (t->raw_start) {
            jbuf_append_str(&out, "{\"type\":\"function\",\"function\":");
            jbuf_append_mem(&out, t->raw_start, t->raw_len);
            jbuf_append_str(&out, "}");
        }
        jbuf_append_str(&out, "\n");
    }
    jbuf_append_str(&out, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    if (out.data) tv_push_text(tv, tok, out.data);
    jbuf_free(&out);
    /* Emit actual `<tool_call>` / `</tool_call>` control tokens (`parse_special=true` parity). */
    tv_push_id(tv, sp->id_tool_start);
    tv_push_text(tv, tok,
                 "\n<function={function-name}>\n<parameter={parameter-name}>\n"
                 "{parameter-value}\n</parameter>\n</function>\n");
    tv_push_id(tv, sp->id_tool_end);
}

static void append_canonical_tool_call(tok_vec *tv, const qwen_tokenizer *tok,
                                       const qwen4_special_ids *sp,
                                       const char *name, const jval *arg_obj) {
    tv_push_id(tv, sp->id_tool_start);
    jbuf xml;
    jbuf_init(&xml);
    jbuf_printf(&xml, "\n<function=%s>\n", name ? name : "");
    if (arg_obj && arg_obj->type == J_OBJ) {
        for (size_t k = 0; k < arg_obj->count; k++) {
            const jval *av = arg_obj->items[k];
            jbuf_printf(&xml, "<parameter=%s>\n", arg_obj->keys[k]);
            if (av && av->type == J_STR) {
                jbuf_append_mem(&xml, av->sval, av->slen);
            } else if (av && av->raw_start) {
                jbuf_append_mem(&xml, av->raw_start, av->raw_len);
            }
            jbuf_append_str(&xml, "\n</parameter>\n");
        }
    }
    jbuf_append_str(&xml, "</function>\n");
    if (xml.data) tv_push_text(tv, tok, xml.data);
    jbuf_free(&xml);
    tv_push_id(tv, sp->id_tool_end);
}

static void append_assistant_tool_call(tok_vec *tv, const qwen_tokenizer *tok,
                                       const qwen4_special_ids *sp, const jval *tc) {
    if (!tc || tc->type != J_OBJ) return;
    const jval *fn = jobj_get(tc, "function");
    const jval *src = (fn && fn->type == J_OBJ) ? fn : tc;
    const char *name = jobj_str(src, "name");
    const jval *args = jobj_get(src, "arguments");

    jval *parsed_args = NULL;
    const jval *arg_obj = NULL;
    if (args && args->type == J_OBJ) {
        arg_obj = args;
    } else if (args && args->type == J_STR && args->slen > 0) {
        parsed_args = json_parse(args->sval, args->slen);
        if (parsed_args && parsed_args->type == J_OBJ) arg_obj = parsed_args;
    }
    append_canonical_tool_call(tv, tok, sp, name, arg_obj);
    jval_free(parsed_args);
}

static void trim_span(const char *s, size_t n, const char **out_s, size_t *out_n) {
    size_t a = 0, b = n;
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\r' || s[a] == '\t')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\r' || s[b - 1] == '\t')) b--;
    *out_s = s + a;
    *out_n = b - a;
}

/* A tool ID is not a cache key. Check every call, including calls with no
 * visible text. A different serialisation may miss but must never alias. */
static int reply_tools_match(const assistant_reply_entry *e, const jval *calls) {
    size_t count = calls && calls->type == J_ARR ? calls->count : 0;
    if (count != (size_t)e->n_tools) return 0;
    for (size_t k = 0; k < count; k++) {
        char id[96];
        snprintf(id, sizeof(id), "call_%s_%zu", e->request_id, k);
        const jval *call = calls->items[k], *fn = jobj_get(call, "function");
        const jval *tid = jobj_get(call, "id"), *name = jobj_get(fn, "name");
        const jval *args = jobj_get(fn, "arguments");
        if (!tid || tid->type != J_STR || tid->slen != strlen(id) || strcmp(tid->sval, id) ||
            !name || name->type != J_STR || name->slen != strlen(e->tools[k].name) ||
            memcmp(name->sval, e->tools[k].name, name->slen) || !args ||
            (args->type != J_STR && args->type != J_OBJ)) return 0;
        const char *a = args->type == J_STR ? args->sval : args->raw_start;
        size_t n = args->type == J_STR ? args->slen : args->raw_len;
        if (n != strlen(e->tools[k].arguments_json) || memcmp(a, e->tools[k].arguments_json, n))
            return 0;
    }
    return 1;
}

static const assistant_reply_entry *lookup_reply_cache(
        const assistant_reply_entry cache[REPLY_CACHE_SLOTS],
        const jval *calls, int keep_turn_think,
        const char *content, size_t content_len,
        const char *reasoning, size_t reasoning_len) {
    if (!cache) return NULL;
    for (int i = 0; i < REPLY_CACHE_SLOTS; i++) {
        const assistant_reply_entry *e = &cache[i];
        if (!e->valid || !reply_tools_match(e, calls)) continue;
        if (!keep_turn_think && e->reasoning_len > 0) continue;
        if (e->content_len != content_len || (content_len && memcmp(e->content, content, content_len))) continue;
        if (keep_turn_think && (e->reasoning_len != reasoning_len ||
            (reasoning_len && memcmp(e->reasoning, reasoning, reasoning_len)))) continue;
        return e;
    }
    return NULL;
}

static void free_parsed_tool_calls(parsed_tool_call *calls, int count) {
    for (int i = 0; i < count; i++) {
        free(calls[i].name);
        free(calls[i].arguments_json);
        calls[i].name = NULL;
        calls[i].arguments_json = NULL;
    }
}

static void xml_skip_space(const char **p) {
    while (**p && isspace((unsigned char) **p)) (*p)++;
}

static int xml_take(const char **p, const char *literal) {
    size_t n = strlen(literal);
    if (strncmp(*p, literal, n) != 0) return 0;
    *p += n;
    return 1;
}

static const jval *find_request_function(const jval *tools, const char *name) {
    if (!tools || tools->type != J_ARR || !name) return NULL;
    for (size_t i = 0; i < tools->count; i++) {
        const jval *t = tools->items[i];
        const jval *fn = jobj_get(t, "function");
        const jval *src = (fn && fn->type == J_OBJ) ? fn : t;
        const char *n = jobj_str(src, "name");
        if (n && strcmp(n, name) == 0) return src;
    }
    return NULL;
}

static int schema_only_non_string(const jval *prop) {
    const jval *tv = jobj_get(prop, "type");
    if (tv && tv->type == J_STR) return strcmp(tv->sval, "string") != 0;
    if (tv && tv->type == J_ARR && tv->count > 0) {
        for (size_t i = 0; i < tv->count; i++) {
            if (!tv->items[i] || tv->items[i]->type != J_STR ||
                strcmp(tv->items[i]->sval, "string") == 0) return 0;
        }
        return 1;
    }
    const jval *any_of = jobj_get(prop, "anyOf");
    if (!any_of || any_of->type != J_ARR || any_of->count == 0) return 0;
    for (size_t i = 0; i < any_of->count; i++) {
        const char *t = jobj_str(any_of->items[i], "type");
        if (!t || strcmp(t, "string") == 0) return 0;
    }
    return 1;
}

/* Only the argument-level types used by the XML bridge; callers still
 * validate their full JSON Schema before executing a tool. */
static int tool_type_matches(const char *type, const jval *v) {
    if (!type) return 0;
    if (!strcmp(type, "integer")) return v->type == J_NUM && trunc(v->nval) == v->nval;
    if (!strcmp(type, "number")) return v->type == J_NUM;
    if (!strcmp(type, "boolean")) return v->type == J_BOOL;
    if (!strcmp(type, "array")) return v->type == J_ARR;
    if (!strcmp(type, "object")) return v->type == J_OBJ;
    if (!strcmp(type, "null")) return v->type == J_NULL;
    return !strcmp(type, "string") && v->type == J_STR;
}

static int tool_value_matches(const jval *prop, const jval *v) {
    if (!prop || !v) return 0;
    if (v->type == J_NULL && jobj_bool(prop, "nullable", 0)) return 1;
    const jval *type = jobj_get(prop, "type");
    if (type && type->type == J_STR && !tool_type_matches(type->sval, v)) return 0;
    if (type && type->type == J_ARR) {
        size_t i = 0;
        while (i < type->count && !tool_type_matches(type->items[i]->sval, v)) i++;
        if (i == type->count) return 0;
    }
    const jval *any = jobj_get(prop, "anyOf");
    if (!any) return 1;
    if (any->type != J_ARR) return 0;
    for (size_t i = 0; i < any->count; i++)
        if (tool_value_matches(any->items[i], v)) return 1;
    return 0;
}

/* Diagnostics use fixed labels only: never arguments, prompts or reasoning. */
typedef struct {
    const char *why;      /* first structural rejection, NULL when accepted */
    int schema_mismatch;  /* published, but the caller's validator will reject it */
} tool_parse_diag;

/* Returns 0 for a structurally invalid batch. A JSON object without duplicate
 * keys is structurally sufficient: unknown keys, missing required keys and
 * type mismatches are reported to the caller's validator, which can return a
 * tool error the model can correct, rather than failing the whole turn. */
static int valid_tool_args(const jval *fn, const jbuf *args, int *schema_mismatch) {
    const jval *params = jobj_get(fn, "parameters");
    const jval *props = jobj_get(params, "properties");
    const jval *required = jobj_get(params, "required");
    jval *obj = json_parse(args->data, args->len);
    int ok = obj && obj->type == J_OBJ, mismatch = required && required->type != J_ARR;
    for (size_t i = 0; ok && i < obj->count; i++) {
        const char *key = obj->keys[i];
        /* jobj_get returns the first instance; a later duplicate is ambiguous. */
        ok = jobj_get(obj, key) == obj->items[i];
        if (ok && !tool_value_matches(jobj_get(props, key), obj->items[i])) mismatch = 1;
    }
    for (size_t i = 0; ok && !mismatch && required && required->type == J_ARR &&
                       i < required->count; i++)
        if (required->items[i]->type != J_STR || !jobj_get(obj, required->items[i]->sval))
            mismatch = 1;
    jval_free(obj);
    if (ok && mismatch && schema_mismatch) *schema_mismatch = 1;
    return ok;
}

/* Models often emit literal newlines or tabs inside JSON string values in an
 * array/object parameter. Escape only control characters inside strings. */
static jval *json_parse_raw_controls(const char *s, size_t n, jbuf *fixed) {
    int in_str = 0, esc = 0, changed = 0;
    jbuf_init(fixed);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char) s[i];
        if (in_str && !esc && c < 0x20) {
            changed = 1;
            if (c == '\n') jbuf_append_str(fixed, "\\n");
            else if (c == '\r') jbuf_append_str(fixed, "\\r");
            else if (c == '\t') jbuf_append_str(fixed, "\\t");
            else jbuf_printf(fixed, "\\u%04x", c);
            continue;
        }
        jbuf_append_mem(fixed, s + i, 1);
        if (esc) esc = 0;
        else if (in_str && c == '\\') esc = 1;
        else if (c == '"') in_str = !in_str;
    }
    if (!changed || fixed->oom || !fixed->data) { jbuf_free(fixed); return NULL; }
    jval *v = json_parse(fixed->data, fixed->len);
    if (!v) jbuf_free(fixed);
    return v;
}

static const struct {
    const char *open_tag;
    const char *close_tag;
} k_text_tool_markers[] = {
    { "<tool_calls>",           "</tool_calls>" },
    { "<function_calls>",       "</function_calls>" },
    { "<antml:function_calls>", "</antml:function_calls>" },
    { "<tool_call>",            NULL },
    { "<function=",             NULL },
    { "<invoke ",               NULL },
    { "<antml:invoke ",         NULL },
};

static size_t tool_tag_guard_tail(const char *buf, size_t len) {
    size_t hold = 0;
    const size_t n_markers = sizeof(k_text_tool_markers) / sizeof(k_text_tool_markers[0]);
    for (size_t m = 0; m < n_markers; m++) {
        const char *tag = k_text_tool_markers[m].open_tag;
        size_t tlen = strlen(tag);
        size_t max_k = tlen > 1u ? (tlen - 1u) : 0u;
        if (max_k > len) max_k = len;
        for (size_t k = max_k; k > hold; k--) {
            if (memcmp(buf + len - k, tag, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

/* Locate the earliest unquoted/unfenced tool-call XML start tag at or after `min_offset`. */
static ssize_t find_unquoted_tool_xml_start(const char *buf, size_t len,
                                            size_t min_offset, const char **out_close_tag) {
    if (out_close_tag) *out_close_tag = NULL;
    if (!buf || len == 0) return -1;
    int in_fence = 0;
    int in_inline = 0;
    const size_t n_markers = sizeof(k_text_tool_markers) / sizeof(k_text_tool_markers[0]);
    for (size_t i = 0; i < len; i++) {
        if (!in_inline && i + 3u <= len && memcmp(buf + i, "```", 3) == 0) {
            in_fence = !in_fence;
            i += 2u;
            continue;
        }
        if (in_fence) continue;
        if (buf[i] == '`') {
            in_inline = !in_inline;
            continue;
        }
        if (buf[i] == '\n') {
            in_inline = 0;
            continue;
        }
        if (in_inline || i < min_offset || buf[i] != '<') continue;
        for (size_t m = 0; m < n_markers; m++) {
            const char *tag = k_text_tool_markers[m].open_tag;
            size_t tlen = strlen(tag);
            if (i + tlen <= len && memcmp(buf + i, tag, tlen) == 0) {
                if (out_close_tag) *out_close_tag = k_text_tool_markers[m].close_tag;
                return (ssize_t) i;
            }
        }
    }
    return -1;
}

/* Parse alternate/plain-text XML tool calls (`<tool_calls>`, `<block>`, `<invoke>`, `<function=...>`)
 * against the request's declared tool schemas. Requires complete `</parameter>` + `</invoke>`/`</function>`
 * closures on every call; allows omitted outer `</tool_calls>` only when `allow_unclosed_outer != 0` (EOS). */
static int parse_text_tool_calls_ex(const char *text, const jval *tools, int allow_unclosed_outer,
                                    parsed_tool_call *calls, int *count, tool_parse_diag *diag) {
    const char *p = text;
    tool_parse_diag scratch = {0};
    if (!diag) diag = &scratch;
    diag->why = "markup";
    diag->schema_mismatch = 0;
    *count = 0;
    if (!p || !tools || tools->type != J_ARR || tools->count == 0) { diag->why = "no_tools"; return -1; }
    xml_skip_space(&p);

    const char *outer_close = NULL;
    if (xml_take(&p, "<tool_calls>")) outer_close = "</tool_calls>";
    else if (xml_take(&p, "<function_calls>")) outer_close = "</function_calls>";
    else if (xml_take(&p, "<antml:function_calls>")) outer_close = "</antml:function_calls>";

    for (;;) {
        xml_skip_space(&p);
        while (xml_take(&p, "</block>")) xml_skip_space(&p);
        if (outer_close && xml_take(&p, outer_close)) {
            xml_skip_space(&p);
            if (!*p && *count > 0) { diag->why = NULL; return 0; }
            diag->why = *count ? "trailing_text" : "empty_batch";
            break;
        }
        if (!*p) {
            if ((!outer_close || allow_unclosed_outer) && *count > 0) { diag->why = NULL; return 0; }
            diag->why = *count ? "unclosed_batch" : "empty_batch";
            break;
        }
        if (*count >= MAX_TOOL_CALLS) { diag->why = "too_many_calls"; break; }

        int had_tool_call_wrap = 0;
        if (xml_take(&p, "<block>")) {
            xml_skip_space(&p);
        } else if (xml_take(&p, "<tool_call>")) {
            had_tool_call_wrap = 1;
            xml_skip_space(&p);
        }

        char *name = NULL;
        const char *call_close = NULL;
        int is_antml_call = xml_take(&p, "<antml:invoke name=");
        if (is_antml_call || xml_take(&p, "<invoke name=")) {
            call_close = is_antml_call ? "</antml:invoke>" : "</invoke>";
            char q = *p;
            if (q != '"' && q != '\'') break;
            p++;
            const char *end = strchr(p, q);
            if (!end || end == p) break;
            name = strndup(p, (size_t) (end - p));
            p = end + 1;
            xml_skip_space(&p);
            if (!xml_take(&p, ">")) { free(name); break; }
        } else if (xml_take(&p, "<function=")) {
            call_close = "</function>";
            const char *end = strchr(p, '>');
            if (!end || end == p) break;
            size_t nlen = (size_t) (end - p);
            if (memchr(p, '\n', nlen) || memchr(p, '<', nlen)) break;
            name = strndup(p, nlen);
            p = end + 1;
        } else {
            break;
        }
        if (!name) break;

        const jval *fn = find_request_function(tools, name);
        if (!fn) { free(name); diag->why = "undeclared_function"; break; }
        diag->why = "markup";

        jbuf args;
        jbuf_init(&args);
        jbuf_append_str(&args, "{");
        int ok = 1, n_args = 0;
        while (ok) {
            xml_skip_space(&p);
            if (xml_take(&p, call_close)) break;
            char *key = NULL;
            const char *param_close = "</parameter>";
            int is_antml_param = xml_take(&p, "<antml:parameter name=");
            if (is_antml_param || xml_take(&p, "<parameter name=")) {
                if (is_antml_param) param_close = "</antml:parameter>";
                char q = *p;
                if (q != '"' && q != '\'') { ok = 0; break; }
                p++;
                const char *end = strchr(p, q);
                if (!end || end == p) { ok = 0; break; }
                key = strndup(p, (size_t) (end - p));
                p = end + 1;
                xml_skip_space(&p);
                if (!xml_take(&p, ">")) { free(key); ok = 0; break; }
            } else if (xml_take(&p, "<parameter=")) {
                const char *end = strchr(p, '>');
                if (!end || end == p) { ok = 0; break; }
                key = strndup(p, (size_t) (end - p));
                p = end + 1;
            } else {
                if (!*p) diag->why = "unclosed_call";
                ok = 0;
                break;
            }
            if (!key) { ok = 0; break; }
            const jval *prop = jobj_get(jobj_get(jobj_get(fn, "parameters"), "properties"), key);
            const char *end = strstr(p, param_close);
            if (!end) { free(key); diag->why = "unclosed_parameter"; ok = 0; break; }
            if (!prop) diag->schema_mismatch = 1;

            if (n_args++) jbuf_append_str(&args, ",");
            jbuf_append_json_str(&args, key);
            jbuf_append_str(&args, ":");
            free(key);

            const char *vstart = p;
            const char *vend = end;
            if (vstart < vend && *vstart == '\r' && vstart + 1 < vend && vstart[1] == '\n') {
                vstart += 2;
                if (vend > vstart && vend[-1] == '\n') {
                    vend--;
                    if (vend > vstart && vend[-1] == '\r') vend--;
                }
            } else if (vstart < vend && *vstart == '\n') {
                vstart++;
                if (vend > vstart && vend[-1] == '\n') {
                    vend--;
                    if (vend > vstart && vend[-1] == '\r') vend--;
                }
            }
            size_t len = (size_t) (vend - vstart);
            if (!prop || schema_only_non_string(prop)) {
                /* Typed values are JSON. An unparseable value is passed on
                 * as a string so the caller reports a correctable error. */
                const char *ts = NULL;
                size_t tl = 0;
                trim_span(vstart, len, &ts, &tl);
                jbuf fixed = {0};
                jval *v = tl > 0 ? json_parse(ts, tl) : NULL;
                if (!v && tl > 0) v = json_parse_raw_controls(ts, tl, &fixed);
                if (v && (prop || v->type != J_STR)) {
                    if (fixed.data) jbuf_append_mem(&args, fixed.data, fixed.len);
                    else jbuf_append_mem(&args, ts, tl);
                } else {
                    if (prop) diag->schema_mismatch = 1;
                    jbuf_append_json_str_n(&args, vstart, len);
                }
                jval_free(v);
                jbuf_free(&fixed);
            } else {
                jbuf_append_json_str_n(&args, vstart, len);
            }
            p = end + strlen(param_close);
        }
        if (ok && had_tool_call_wrap) {
            xml_skip_space(&p);
            if (!xml_take(&p, "</tool_call>") && !(allow_unclosed_outer && !*p)) {
                diag->why = "unclosed_call";
                ok = 0;
            }
        }
        jbuf_append_str(&args, "}");
        if (ok && !args.oom && !valid_tool_args(fn, &args, &diag->schema_mismatch)) {
            diag->why = "duplicate_or_invalid_arguments";
            ok = 0;
        }
        if (!ok || args.oom) { free(name); jbuf_free(&args); break; }
        calls[*count].name = name;
        calls[*count].arguments_json = args.data;
        (*count)++;
    }
    free_parsed_tool_calls(calls, *count);
    *count = 0;
    return -1;
}

static int parse_text_tool_calls(const char *text, const jval *tools, int allow_unclosed_outer,
                                 parsed_tool_call *calls, int *count) {
    return parse_text_tool_calls_ex(text, tools, allow_unclosed_outer, calls, count, NULL);
}

static int is_explicit_zero_predict(const jval *req) {
    if (!req || req->type != J_OBJ) return 0;
    const char *keys[3] = { "max_completion_tokens", "max_tokens", "n_predict" };
    for (int i = 0; i < 3; i++) {
        const jval *v = jobj_get(req, keys[i]);
        if (v && v->type == J_NUM) {
            return (v->nval >= 0.0 && v->nval < 1.0) ? 1 : 0;
        }
    }
    return 0;
}

/* OpenAI-compatible clients can flatten a failed tool result to plain
 * text without isError. Do not penalise a corrected retry as a duplicate of
 * successful work. This changes sampling history only, never dispatch. */
static int failed_tool_result(const jval *message) {
    if (jobj_bool(message, "isError", 0) || jobj_bool(message, "is_error", 0)) return 1;
    jbuf text = {0};
    extract_content_text(jobj_get(message, "content"), &text);
    const char *s = text.data ? text.data : "";
    int failed = text.oom || strstr(s, "\"error\"") || !strncmp(s, "edit:", 5) ||
                 !strncmp(s, "write:", 6) || !strncmp(s, "read:", 5) || !strncmp(s, "bash:", 5);
    /* Pi harness trailer or the server's own agent_tools.c exit/timeout line. */
    const char *end = s + text.len;
    while (end > s && isspace((unsigned char)end[-1])) end--;
    const char *line = end;
    while (line > s && line[-1] != '\n') line--;
    if ((size_t)(end - line) == sizeof("</harness>") - 1 && xml_take(&line, "</harness>")) {
        failed |= strstr(s, "<harness>\n[error]") != NULL;
    } else if (xml_take(&line, "Command exited with code ")) {
        char *tail = NULL;
        long code = strtol(line, &tail, 10);
        failed |= code != 0 && tail == end;
    } else if (xml_take(&line, "Command timed out after ")) {
        char *tail = NULL;
        (void) strtol(line, &tail, 10);
        failed |= tail > line && tail < end && *tail == 's' && tail + 1 == end;
    }
    jbuf_free(&text);
    return failed;
}

static int encode_chat_prompt(server_ctx *srv, const qwen_tokenizer *tok, const qwen4_special_ids *sp,
                              const assistant_reply_entry reply_cache[REPLY_CACHE_SLOTS],
                              const jval *req, const char *default_effort,
                              tok_vec *tv, tok_vec *out_prior_asst, tok_vec *out_same_turn,
                              int *out_starts_in_think,
                              qwen4_reasoning_reuse *out_inferred_reuse,
                              qwen4_vis_span_t vis_spans[MAX_REQ_IMAGES], int *out_n_vis,
                              uint64_t *out_vis_hash, const char **out_err_msg) {
    if (out_n_vis) *out_n_vis = 0;
    if (out_vis_hash) *out_vis_hash = 0;
    if (out_err_msg) *out_err_msg = NULL;
    const jval *messages = jobj_get(req, "messages");
    if (!messages || messages->type != J_ARR || messages->count == 0) return -1;

    const int resume = jobj_bool(req, "continue_final_message", 0);
    const jval *last = messages->items[messages->count - 1u];
    const char *role_final = jobj_str(last, "role");
    const jval *calls_final = jobj_get(last, "tool_calls");
    if (resume && (jobj_bool(req, "add_generation_prompt", 0) || !role_final ||
                   strcmp(role_final, "assistant") || !jobj_str(last, "content") ||
                   !*jobj_str(last, "content") || (calls_final && calls_final->count))) {
        if (out_err_msg) *out_err_msg = "Continue requires a nonempty final assistant text without tool calls or a generation prompt";
        return -1;
    }

    /* Default `preserve_thinking = 1` keeps multi-turn token sequences 100% append-only so
     * follow-up user turns after tool loops hit the live KV/GDN cache in ~0.4s instead of
     * invalidating 1.5K-2K post-tool tokens (`preserve_thinking: false` remains explicit opt-in). */
    const char *effort = jobj_str(req, "reasoning_effort");
    const jval *ethink = jobj_get(req, "enable_thinking");
    const jval *kwargs = jobj_get(req, "chat_template_kwargs");
    int preserve_thinking = 1;
    int explicit_preserve = 0;
    const jval *pt_top = jobj_get(req, "preserve_thinking");
    if (pt_top && pt_top->type == J_BOOL) {
        preserve_thinking = pt_top->bval;
        explicit_preserve = 1;
    }
    if (kwargs && kwargs->type == J_OBJ) {
        if (!ethink) ethink = jobj_get(kwargs, "enable_thinking");
        if (!effort) effort = jobj_str(kwargs, "reasoning_effort");
        const jval *pt_kw = jobj_get(kwargs, "preserve_thinking");
        if (pt_kw && pt_kw->type == J_BOOL) {
            preserve_thinking = pt_kw->bval;
            explicit_preserve = 1;
        }
    }
    if (out_inferred_reuse) {
        *out_inferred_reuse = (!preserve_thinking && explicit_preserve)
                            ? QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP
                            : QWEN4_REASONING_REUSE_ALWAYS;
    }
    if (ethink && ethink->type == J_BOOL) {
        if (!ethink->bval) effort = "off";
        else if (!effort || strcmp(effort, "off") == 0 || strcmp(effort, "none") == 0) effort = "high";
    }
    if (effort) {
        if (strcmp(effort, "none") == 0) effort = "off";
        else if (strcmp(effort, "minimal") == 0) effort = "low";
        else if (strcmp(effort, "medium") == 0) effort = "high";
        else if (strcmp(effort, "max") == 0) effort = "xhigh";
    }
    if (!effort || (strcmp(effort, "off") != 0 && strcmp(effort, "low") != 0 &&
                    strcmp(effort, "high") != 0 && strcmp(effort, "xhigh") != 0)) {
        effort = default_effort;
    }

    /* 1. Preamble `<|im_start|>system\nReasoning effort is set to <effort>.[tools]<|im_end|>\n` */
    const jval *req_tools = jobj_get(req, "tools");
    const char *req_tchoice = jobj_str(req, "tool_choice");
    const int active_tools = (req_tools && req_tools->type == J_ARR && req_tools->count > 0 &&
                              (!req_tchoice || strcmp(req_tchoice, "none") != 0));
    tv_push_id(tv, sp->id_im_start);
    jbuf hdr;
    jbuf_init(&hdr);
    jbuf_printf(&hdr, "system\nReasoning effort is set to %s.", effort);
    if (hdr.data) tv_push_text(tv, tok, hdr.data);
    jbuf_free(&hdr);
    if (active_tools) append_tools_section_tokens(tv, tok, sp, req_tools);
    tv_push_id(tv, sp->id_im_end);
    tv_push_text(tv, tok, "\n");

    /* Locate the final `user` message so `preserve_thinking: false` drops `<think>` before it
     * while preserving `<think>` inside the active tool loop (`i > last_user_idx`, `vllm#75697`)! */
    ssize_t last_user_idx = -1;
    for (size_t i = 0; i < messages->count; i++) {
        const jval *mi = messages->items[i];
        const char *ri = (mi && mi->type == J_OBJ) ? jobj_str(mi, "role") : NULL;
        if (ri && strcmp(ri, "user") == 0) last_user_idx = (ssize_t) i;
    }

    /* 2. Conversation turns */
    for (size_t i = 0; i < messages->count; i++) {
        const jval *m = messages->items[i];
        if (!m || m->type != J_OBJ) return -1;
        const char *role = jobj_str(m, "role");
        if (!role) return -1;
        if (strcmp(role, "developer") == 0) role = "system";

        const jval *mcontent = jobj_get(m, "content");
        jbuf cbuf;
        jbuf_init(&cbuf);
        extract_content_text(mcontent, &cbuf);

        /* Check if `user` message carries multimodal image parts */
        int has_image_parts = 0;
        if (strcmp(role, "user") == 0 && mcontent && mcontent->type == J_ARR) {
            for (size_t pi = 0; pi < mcontent->count; pi++) {
                const jval *part = mcontent->items[pi];
                if (part && part->type == J_OBJ) {
                    const char *ptp = jobj_str(part, "type");
                    if (ptp && (strcmp(ptp, "image_url") == 0 ||
                                strcmp(ptp, "input_image") == 0 ||
                                strcmp(ptp, "image") == 0)) {
                        has_image_parts = 1;
                        break;
                    }
                }
            }
        }

        if (strcmp(role, "user") == 0 && has_image_parts) {
            if (!srv || !server_vision_enabled(srv) ||
                sp->id_vision_start < 0 || sp->id_vision_end < 0 || sp->id_image_pad < 0) {
                jbuf_free(&cbuf);
                if (out_err_msg)
                    *out_err_msg = "Vision is not enabled on this server (pass --mmproj <mmproj.gguf>)";
                return -2;
            }
            tv_push_id(tv, sp->id_im_start);
            tv_push_text(tv, tok, "user\n");
            for (size_t pi = 0; pi < mcontent->count; pi++) {
                const jval *part = mcontent->items[pi];
                if (!part) continue;
                if (part->type == J_STR) {
                    tv_push_text(tv, tok, part->sval);
                    continue;
                }
                if (part->type != J_OBJ) continue;
                const char *ptp = jobj_str(part, "type");
                if (!ptp || strcmp(ptp, "text") == 0 || strcmp(ptp, "input_text") == 0) {
                    const char *tx = jobj_str(part, "text");
                    if (tx) tv_push_text(tv, tok, tx);
                    continue;
                }
                uint8_t *img_bytes = NULL;
                size_t img_len = 0;
                int prc = extract_part_image_bytes(part, &img_bytes, &img_len);
                if (prc <= 0) {
                    free(img_bytes);
                    jbuf_free(&cbuf);
                    if (out_err_msg) *out_err_msg = "Invalid or unsupported image_url payload (expected data:image/...;base64,... or local file)";
                    return -2;
                }
                if (!vis_spans || !out_n_vis || *out_n_vis >= MAX_REQ_IMAGES) {
                    free(img_bytes);
                    jbuf_free(&cbuf);
                    if (out_err_msg) *out_err_msg = "Too many images in a single request (max 16)";
                    return -2;
                }
                int nx = 0, ny = 0;
                const float *embd = NULL;
                uint64_t img_h = 0;
                int erc = server_encode_image_cached(srv, img_bytes, img_len, &nx, &ny, &embd, &img_h);
                free(img_bytes);
                if (erc != 0 || !embd || nx <= 0 || ny <= 0) {
                    jbuf_free(&cbuf);
                    if (out_err_msg) *out_err_msg = "Failed to decode or encode attached image";
                    return -2;
                }
                tv_push_id(tv, sp->id_vision_start);
                int kv_start = (int) tv->len;
                for (int k = 0; k < nx * ny; k++) {
                    tv_push_id(tv, sp->id_image_pad);
                }
                tv_push_id(tv, sp->id_vision_end);
                vis_spans[*out_n_vis] = (qwen4_vis_span_t){
                    .kv_start = kv_start, .nx = nx, .ny = ny, .embd = embd
                };
                (*out_n_vis)++;
                if (out_vis_hash) {
                    uint64_t vh = *out_vis_hash ? *out_vis_hash : 14695981039346656037ULL;
                    vh = (vh ^ img_h) * 1099511628211ULL;
                    vh = (vh ^ (uint64_t) kv_start) * 1099511628211ULL;
                    *out_vis_hash = vh ? vh : 1ULL;
                }
            }
            tv_push_id(tv, sp->id_im_end);
            tv_push_text(tv, tok, "\n");
        } else if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            tv_push_id(tv, sp->id_im_start);
            jbuf body;
            jbuf_init(&body);
            jbuf_printf(&body, "%s\n", role);
            if (cbuf.data && cbuf.len > 0) jbuf_append_mem(&body, cbuf.data, cbuf.len);
            const int need_tool_reanchor =
                (strcmp(role, "system") == 0 && active_tools && cbuf.data &&
                 strstr(cbuf.data, "<tools>") != NULL && strstr(cbuf.data, "<function=") == NULL);
            if (body.data) tv_push_text(tv, tok, body.data);
            jbuf_free(&body);
            /* Agent harnesses like Pi pass a second `system` prompt with `<tools>...</tools>`
             * 2,400+ tokens after the preamble, overwriting Qwen4's GDN `<tools>` association.
             * Re-anchor with real `sp->id_tool_start` / `sp->id_tool_end` control tokens. */
            if (need_tool_reanchor) {
                tv_push_text(tv, tok,
                             "\n\nWhen calling tools, always use this exact format "
                             "(never <tool_calls>, <block>, or <invoke>):\n");
                tv_push_id(tv, sp->id_tool_start);
                tv_push_text(tv, tok,
                             "\n<function={function-name}>\n<parameter={parameter-name}>\n"
                             "{parameter-value}\n</parameter>\n</function>\n");
                tv_push_id(tv, sp->id_tool_end);
            }
            tv_push_id(tv, sp->id_im_end);
            tv_push_text(tv, tok, "\n");
        } else if (strcmp(role, "assistant") == 0) {
            const int continuing = resume && i + 1 == messages->count;
            const int keep_turn_think = preserve_thinking || ((ssize_t) i > last_user_idx);
            jbuf rbuf;
            jbuf_init(&rbuf);
            if (keep_turn_think) {
                const jval *rv = jobj_get(m, "reasoning_content");
                if (!rv) rv = jobj_get(m, "reasoning");
                extract_content_text(rv, &rbuf);
            }

            if (rbuf.oom || cbuf.oom || (cbuf.len && memchr(cbuf.data, 0, cbuf.len)) ||
                (rbuf.len && memchr(rbuf.data, 0, rbuf.len))) {
                jbuf_free(&rbuf);
                jbuf_free(&cbuf);
                return -1;
            }
            const jval *tcalls = jobj_get(m, "tool_calls");
            const int has_tcalls = (tcalls && tcalls->type == J_ARR && tcalls->count > 0);
            const assistant_reply_entry *cached_rep = lookup_reply_cache(
                reply_cache, tcalls, keep_turn_think,
                cbuf.data ? cbuf.data : "", cbuf.len,
                rbuf.data ? rbuf.data : "", rbuf.len);

            tv_push_id(tv, sp->id_im_start);
            tv_push_text(tv, tok, "assistant\n");
            tv_push_id(tv, sp->id_think_start);
            const size_t asst_tok_start = tv->len;
            if (cached_rep) {
                /* Replay the exact native generated token IDs so multi-turn KV/GDN/MTP
                 * prefix caching hits 100% of the assistant reply without BPE drift! */
                if (!cached_rep->includes_think_end) tv_push_id(tv, sp->id_think_end);
                for (size_t k = 0; k < cached_rep->n_body_ids; k++) {
                    tv_push_id(tv, cached_rep->body_ids[k]);
                }
            } else {
                if (rbuf.len) tv_push_text(tv, tok, rbuf.data);
                tv_push_id(tv, sp->id_think_end);

                /* Canonicalize any historical unparsed `<tool_calls><block><invoke>` text in
                 * assistant content so resumed sessions do not few-shot the wrong dialect. */
                parsed_tool_call hist_calls[MAX_TOOL_CALLS];
                int hist_n = 0;
                size_t c_use_len = cbuf.len;
                if (!continuing && !has_tcalls && active_tools && cbuf.data && cbuf.len > 0) {
                    const char *unused_close = NULL;
                    ssize_t tag_off = find_unquoted_tool_xml_start(cbuf.data, cbuf.len, 0, &unused_close);
                    if (tag_off >= 0 &&
                        parse_text_tool_calls(cbuf.data + tag_off, req_tools, 1, hist_calls, &hist_n) == 0) {
                        c_use_len = (size_t) tag_off;
                    }
                }
                if (c_use_len) {
                    cbuf.data[c_use_len] = 0;
                    tv_push_text(tv, tok, cbuf.data);
                }
                if (has_tcalls) {
                    for (size_t k = 0; k < tcalls->count; k++) {
                        append_assistant_tool_call(tv, tok, sp, tcalls->items[k]);
                    }
                } else if (hist_n > 0) {
                    for (int k = 0; k < hist_n; k++) {
                        jval *aobj = json_parse(hist_calls[k].arguments_json,
                                                strlen(hist_calls[k].arguments_json));
                        append_canonical_tool_call(tv, tok, sp, hist_calls[k].name, aobj);
                        jval_free(aobj);
                    }
                    free_parsed_tool_calls(hist_calls, hist_n);
                }
            }
            /* Continue inside the visible body. Do not teach the sampler that
             * the partial reply is a completed tool step, or start a new turn. */
            if (continuing) {
                jbuf_free(&rbuf);
                jbuf_free(&cbuf);
                *out_starts_in_think = 0;
                return tv->err ? -1 : 0;
            }
            if (!tv->err && tv->len > asst_tok_start) {
                size_t body0 = asst_tok_start;
                for (size_t k = asst_tok_start; k < tv->len; k++) {
                    if (tv->ids[k] == sp->id_think_end) { body0 = k + 1u; break; }
                }
                /* Keep failed retries out of the same-turn opt-in DRY window. */
                int in_active_turn = ((ssize_t) i > last_user_idx);
                int tool_failed = 0;
                if (in_active_turn && has_tcalls) {
                    size_t results = 0;
                    for (size_t ti = i + 1u; ti < messages->count; ti++) {
                        const jval *tm = messages->items[ti];
                        const char *tr_role = (tm && tm->type == J_OBJ) ? jobj_str(tm, "role") : NULL;
                        if (!tr_role || strcmp(tr_role, "tool") != 0) break;
                        results++;
                        if (failed_tool_result(tm)) tool_failed = 1;
                    }
                    if (results != tcalls->count) tool_failed = 1;
                }
                tok_vec *dst_tv = (in_active_turn && !tool_failed && out_same_turn)
                                ? out_same_turn : out_prior_asst;
                if (dst_tv && body0 < tv->len) {
                    if (dst_tv->len) tv_push_id(dst_tv, -1); /* penalty-only span boundary */
                    for (size_t k = body0; k < tv->len; k++) tv_push_id(dst_tv, tv->ids[k]);
                    if (dst_tv->len > 2048u) {
                        size_t drop = dst_tv->len - 2048u;
                        memmove(dst_tv->ids, dst_tv->ids + drop, 2048u * sizeof(int));
                        dst_tv->len = 2048u;
                    }
                }
            }
            tv_push_id(tv, sp->id_im_end);
            tv_push_text(tv, tok, "\n");
            jbuf_free(&rbuf);
        } else if (strcmp(role, "tool") == 0) {
            tv_push_id(tv, sp->id_im_start);
            jbuf body;
            jbuf_init(&body);
            jbuf_append_str(&body, "tool\n");
            if (cbuf.data && cbuf.len > 0) jbuf_append_mem(&body, cbuf.data, cbuf.len);
            jbuf_append_str(&body, "\n");
            if (body.data) tv_push_text(tv, tok, body.data);
            jbuf_free(&body);
            tv_push_id(tv, sp->id_im_end);
            tv_push_text(tv, tok, "\n");
        } else {
            jbuf_free(&cbuf);
            return -1;
        }
        jbuf_free(&cbuf);
    }

    /* 3. Generation prompt `<|im_start|>assistant\n<think>[</think>]`
     *    For `n_predict: 0` (`preEncode`) ending in a completed `assistant` or `tool` turn,
     *    stop right after `<|im_end|>\n` so the pre-warmed KV/GDN/PLE/MTP prefix matches
     *    the exact start of the upcoming `<|im_start|>user\n` turn byte for byte! */
    const jval *last_msg = messages->items[messages->count - 1u];
    const char *last_role = (last_msg && last_msg->type == J_OBJ) ? jobj_str(last_msg, "role") : NULL;
    const int preencode_hist = is_explicit_zero_predict(req) && last_role &&
                               (strcmp(last_role, "assistant") == 0 || strcmp(last_role, "tool") == 0);
    if (preencode_hist || !jobj_bool(req, "add_generation_prompt", 1)) {
        *out_starts_in_think = 0;
        return tv->err ? -1 : 0;
    }
    tv_push_id(tv, sp->id_im_start);
    tv_push_text(tv, tok, "assistant\n");
    tv_push_id(tv, sp->id_think_start);
    if (strcmp(effort, "off") == 0) {
        tv_push_id(tv, sp->id_think_end);
        *out_starts_in_think = 0;
    } else {
        *out_starts_in_think = 1;
    }
    return tv->err ? -1 : 0;
}

/* ============================================================================
 * 4. HTTP/1.1 Socket I/O & Streaming Generation State Machine
 * ============================================================================ */
static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t) n;
    }
    return 0;
}

#define QWEN4_CORS_ALLOW_HEADERS \
    "Authorization, Content-Type, Accept, X-Conversation-Id, X-Tool-Cwd, X-Resp-Type, X-Tool-Runtime"

static void send_json_response(int fd, int status, const char *status_text,
                               const char *body, size_t body_len) {
    jbuf hdr;
    jbuf_init(&hdr);
    jbuf_printf(&hdr,
                "HTTP/1.1 %d %s\r\n"
                "Content-Type: application/json; charset=utf-8\r\n"
                "Content-Length: %zu\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: " QWEN4_CORS_ALLOW_HEADERS "\r\n"
                "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n"
                "Connection: close\r\n\r\n",
                status, status_text, body_len);
    if (hdr.data) {
        if (send_all(fd, hdr.data, hdr.len) == 0 && body_len > 0) {
            (void) send_all(fd, body, body_len);
        }
    }
    jbuf_free(&hdr);
}

static void send_openai_error(int fd, int status, const char *status_text,
                              const char *err_type, const char *msg) {
    jbuf b;
    jbuf_init(&b);
    jbuf_append_str(&b, "{\"error\":{\"message\":");
    jbuf_append_json_str(&b, msg);
    jbuf_append_str(&b, ",\"type\":");
    jbuf_append_json_str(&b, err_type);
    jbuf_printf(&b, ",\"code\":%d}}", status);
    if (b.data) send_json_response(fd, status, status_text, b.data, b.len);
    jbuf_free(&b);
}

/* Return number of trailing bytes in `buf[0..len-1]` that belong to an incomplete UTF-8 sequence. */
static size_t incomplete_utf8_tail(const char *buf, size_t len) {
    if (len == 0) return 0;
    size_t back = 0;
    while (back < len && back < 4u && (((unsigned char) buf[len - 1u - back] & 0xC0u) == 0x80u)) {
        back++;
    }
    if (back >= len || back >= 4u) return 0;
    unsigned char lead = (unsigned char) buf[len - 1u - back];
    size_t need = 1u;
    if (lead < 0x80u) need = 1u;
    else if ((lead & 0xE0u) == 0xC0u) need = 2u;
    else if ((lead & 0xF0u) == 0xE0u) need = 3u;
    else if ((lead & 0xF8u) == 0xF0u) need = 4u;
    else return 0;
    size_t have = back + 1u;
    return have < need ? have : 0u;
}

typedef struct {
    const qwen_tokenizer    *tok;
    const qwen4_special_ids *sp;
    qwen4_session           *sess;
    pthread_mutex_t          write_mu;
    int                      write_mu_init;
    int                      is_chat;
    int                      stream;
    int                      timings_per_token;
    int                      in_generation;
    int                      sent_prompt_timings;
    int                      raw_reasoning_inline;
    int                      tokens_emitted;
    double                   t_gen_start_ms;
    int                      client_fd;
    const char              *req_id;
    const char              *model_name;
    long                     created_ts;

    int                      started_thinking;
    int                      in_think;
    int                      in_tool;
    int                      invalid_tool;
    const char              *tool_issue;   /* fixed diagnostic label, never request text */
    const char              *tool_recovery; /* native_eos / text_close, or NULL */
    int                      require_tool;
    const char              *forced_tool;
    const jval              *request_tools;       /* borrowed for this request only */
    size_t                   tool_xml_skip_until; /* never parse inline reasoning as a tool */
    int                      sent_role;
    int                      hit_stop_seq;
    int                      send_failed;

    char                     stops[MAX_STOP_SEQS][MAX_STOP_LEN];
    size_t                   stop_lens[MAX_STOP_SEQS];
    int                      n_stops;

    jbuf                     reasoning_buf;
    jbuf                     content_buf;
    size_t                   content_flushed;
    jbuf                     tool_cur_xml;
    parsed_tool_call         pending[MAX_TOOL_CALLS];
    int                      n_pending;
    parsed_tool_call         tools[MAX_TOOL_CALLS];
    int                      n_tools;
    int                      tools_from_text; /* canonicalize replay instead of raw XML ids */

    size_t                   reasoning_flushed;
} stream_gen_state;

static double srv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1000.0 + (double) ts.tv_nsec * 1e-6;
}

static void append_timings_fields(jbuf *b,
                                  size_t cache_n, size_t prompt_n, double prompt_ms,
                                  int predicted_n, int decode_steps, double predicted_ms,
                                  uint64_t draft_offered, uint64_t draft_accepted) {
    const double prompt_per_tok = (prompt_n > 0 && prompt_ms > 0.0)
                                ? prompt_ms / (double) prompt_n : 0.0;
    const double prompt_tps     = (prompt_n > 0 && prompt_ms > 0.0)
                                ? (double) prompt_n * 1000.0 / prompt_ms : 0.0;
    /* Note: Llama Chat Web UI computes generation tok/s directly as `(predicted_n / predicted_ms) * 1000`.
     * When `predicted_n >= 2`, `decode_steps = predicted_n - 1` tokens were decoded post-prefill in
     * `predicted_ms`; scaling `ui_pred_ms = predicted_ms * predicted_n / decode_steps` makes the UI's
     * `(predicted_n / ui_pred_ms) * 1000` equal the exact true decode tok/s (`decode_steps / predicted_ms * 1000`)
     * even on short 2..6-token replies! */
    double ui_pred_ms = predicted_ms;
    double pred_per_tok = 0.0;
    double pred_tps = 0.0;
    if (decode_steps > 0 && predicted_ms > 0.0) {
        pred_per_tok = predicted_ms / (double) decode_steps;
        pred_tps     = (double) decode_steps * 1000.0 / predicted_ms;
        ui_pred_ms   = pred_per_tok * (double) predicted_n;
    } else if (predicted_n == 1 && prompt_per_tok > 0.0) {
        pred_per_tok = prompt_per_tok;
        pred_tps     = prompt_tps;
        ui_pred_ms   = prompt_per_tok;
    }
    jbuf_printf(b,
                ",\"timings\":{\"cache_n\":%zu,\"prompt_n\":%zu,\"prompt_ms\":%.3f,"
                "\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.3f,"
                "\"predicted_n\":%d,\"predicted_ms\":%.3f,"
                "\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.3f",
                cache_n, prompt_n, prompt_ms, prompt_per_tok, prompt_tps,
                predicted_n, ui_pred_ms, pred_per_tok, pred_tps);
    if (draft_offered > 0) {
        jbuf_printf(b, ",\"draft_n\":%" PRIu64 ",\"draft_n_accepted\":%" PRIu64,
                    draft_offered, draft_accepted);
    }
    jbuf_append_str(b, "}");
}

enum { STOP_WRITE = 1, STOP_PEER, STOP_COMPLETION };
static void request_stop(qwen4_session *sess, int source) {
    int clear = 0;
    (void)__atomic_compare_exchange_n(&sess->cancel_requested, &clear, source, 0,
                                       __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

static int st_send_locked(stream_gen_state *st, const char *data, size_t len) {
    if (!st || !data || len == 0) return -1;
    if (__atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return -1;
    if (st->write_mu_init) pthread_mutex_lock(&st->write_mu);
    int rc = __atomic_load_n(&st->send_failed, __ATOMIC_RELAXED) ? -1 : send_all(st->client_fd, data, len);
    if (rc != 0) {
        __atomic_store_n(&st->send_failed, 1, __ATOMIC_RELEASE);
        if (st->sess) request_stop(st->sess, STOP_WRITE);
    }
    if (st->write_mu_init) pthread_mutex_unlock(&st->write_mu);
    return rc;
}

static void on_server_prefill_progress(size_t total_tokens, size_t cached_tokens,
                                       size_t processed_tokens, double elapsed_ms,
                                       void *user_data) {
    stream_gen_state *st = (stream_gen_state *) user_data;
    if (!st || !st->stream || __atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return;
    jbuf chunk;
    jbuf_init(&chunk);
    jbuf_printf(&chunk,
                "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                st->req_id,
                st->is_chat ? "chat.completion.chunk" : "text_completion",
                st->created_ts);
    jbuf_append_json_str(&chunk, st->model_name);
    if (st->is_chat) {
        jbuf_append_str(&chunk, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (!st->sent_role) {
            jbuf_append_str(&chunk, "\"role\":\"assistant\"");
            st->sent_role = 1;
        }
        jbuf_append_str(&chunk, "},\"finish_reason\":null}]");
    } else {
        jbuf_append_str(&chunk, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":null}]");
    }
    jbuf_printf(&chunk,
                ",\"prompt_progress\":{\"total\":%zu,\"cache\":%zu,\"processed\":%zu,\"time_ms\":%.0f}}\n\n",
                total_tokens, cached_tokens, processed_tokens, elapsed_ms);
    if (!chunk.data || chunk.oom) {
        __atomic_store_n(&st->send_failed, 1, __ATOMIC_RELEASE);
    } else {
        (void) st_send_locked(st, chunk.data, chunk.len);
    }
    jbuf_free(&chunk);
}

static int sse_send_chat_delta(stream_gen_state *st, const char *field_name,
                               const char *text, size_t text_len) {
    jbuf chunk;
    jbuf_init(&chunk);
    jbuf_printf(&chunk,
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                "\"created\":%ld,\"model\":",
                st->req_id, st->created_ts);
    jbuf_append_json_str(&chunk, st->model_name);
    jbuf_append_str(&chunk, ",\"choices\":[{\"index\":0,\"delta\":{");
    int need_comma = 0;
    if (!st->sent_role) {
        jbuf_append_str(&chunk, "\"role\":\"assistant\"");
        st->sent_role = 1;
        need_comma = 1;
    }
    if (field_name && text_len > 0) {
        if (need_comma) jbuf_append_str(&chunk, ",");
        jbuf_printf(&chunk, "\"%s\":", field_name);
        jbuf_append_json_str_n(&chunk, text, text_len);
    }
    jbuf_append_str(&chunk, "},\"finish_reason\":null}]");
    if (st->timings_per_token && st->in_generation && st->sess && st->sess->live_batch_rem == 0) {
        if (st->sess->live_decode_tokens > 0 || !st->sent_prompt_timings) {
            append_timings_fields(&chunk,
                                  st->sess->live_cached_tokens,
                                  st->sess->live_prompt_tokens,
                                  st->sess->live_prefill_ms,
                                  st->sess->live_decode_tokens > 0 ? st->sess->live_generated : 0,
                                  st->sess->live_decode_tokens,
                                  st->sess->live_decode_ms,
                                  st->sess->live_draft_offered,
                                  st->sess->live_draft_accepted);
            st->sent_prompt_timings = 1;
        }
    }
    jbuf_append_str(&chunk, "}\n\n");
    int rc = chunk.data && !chunk.oom ? st_send_locked(st, chunk.data, chunk.len) : -1;
    jbuf_free(&chunk);
    if (rc != 0) __atomic_store_n(&st->send_failed, 1, __ATOMIC_RELEASE);
    return rc;
}

static int sse_send_completion_delta(stream_gen_state *st, const char *text, size_t text_len) {
    if (text_len == 0) return 0;
    jbuf chunk;
    jbuf_init(&chunk);
    jbuf_printf(&chunk,
                "data: {\"id\":\"%s\",\"object\":\"text_completion\","
                "\"created\":%ld,\"model\":",
                st->req_id, st->created_ts);
    jbuf_append_json_str(&chunk, st->model_name);
    jbuf_append_str(&chunk, ",\"choices\":[{\"index\":0,\"text\":");
    jbuf_append_json_str_n(&chunk, text, text_len);
    jbuf_append_str(&chunk, ",\"finish_reason\":null}]}\n\n");
    int rc = chunk.data && !chunk.oom ? st_send_locked(st, chunk.data, chunk.len) : -1;
    jbuf_free(&chunk);
    if (rc != 0) __atomic_store_n(&st->send_failed, 1, __ATOMIC_RELEASE);
    return rc;
}

/* Compute how many bytes at the end of `buf[0..len-1]` could still be a prefix of any stop seq. */
static size_t stop_guard_tail(const stream_gen_state *st, const char *buf, size_t len) {
    size_t hold = 0;
    for (int s = 0; s < st->n_stops; s++) {
        const char *stop = st->stops[s];
        size_t slen = st->stop_lens[s];
        size_t max_k = slen > 1u ? (slen - 1u) : 0u;
        if (max_k > len) max_k = len;
        for (size_t k = max_k; k > hold; k--) {
            if (memcmp(buf + len - k, stop, k) == 0) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

/* Only the newly appended bytes and a possible partial prefix can match.
 * If multiple sequences finish in one token, stop at the earliest start. */
static int check_and_trim_stops(stream_gen_state *st, jbuf *buf, size_t appended) {
    size_t cut = buf->len;
    for (int i = 0; i < st->n_stops; i++) {
        size_t len = st->stop_lens[i];
        if (!len || buf->len < len) continue;
        size_t span = appended + len - 1;
        if (span > buf->len) span = buf->len;
        const char *found = memmem(buf->data + buf->len - span, span, st->stops[i], len);
        if (found && (size_t)(found - buf->data) < cut) cut = (size_t)(found - buf->data);
    }
    if (cut == buf->len) return 0;
    buf->len = cut;
    buf->data[cut] = '\0';
    st->hit_stop_seq = 1;
    return 1;
}

static int flush_reasoning(stream_gen_state *st, int final) {
    jbuf *buf = &st->reasoning_buf;
    if (!st->stream || !buf->len) return 0;
    size_t end = buf->len;
    if (!final) end -= stop_guard_tail(st, buf->data, end);
    end -= incomplete_utf8_tail(buf->data, end);
    if (end <= st->reasoning_flushed) return 0;
    int rc = sse_send_chat_delta(st, "reasoning_content", buf->data + st->reasoning_flushed,
                                 end - st->reasoning_flushed);
    st->reasoning_flushed = end;
    return rc;
}

static int flush_safe_content(stream_gen_state *st, int force_all) {
    if (!st->stream || !st->content_buf.data) return 0;
    size_t safe_end = st->content_buf.len;
    if (!force_all) {
        if (st->is_chat && st->request_tools && st->n_tools == 0) {
            const char *unused_close = NULL;
            ssize_t tag_off = find_unquoted_tool_xml_start(
                st->content_buf.data, safe_end, st->tool_xml_skip_until, &unused_close);
            if (tag_off >= 0) {
                safe_end = (size_t) tag_off;
                while (safe_end > st->content_flushed &&
                       isspace((unsigned char) st->content_buf.data[safe_end - 1])) {
                    safe_end--;
                }
            } else {
                size_t hold_tool = tool_tag_guard_tail(st->content_buf.data, safe_end);
                if (hold_tool < safe_end) safe_end -= hold_tool;
                else safe_end = 0;
            }
        }
        size_t hold_stop = stop_guard_tail(st, st->content_buf.data, safe_end);
        if (hold_stop < safe_end) safe_end -= hold_stop;
        else safe_end = 0;
        size_t hold_utf8 = incomplete_utf8_tail(st->content_buf.data, safe_end);
        if (hold_utf8 <= safe_end) safe_end -= hold_utf8;
    }
    if (safe_end > st->content_flushed) {
        const char *delta = st->content_buf.data + st->content_flushed;
        size_t dlen = safe_end - st->content_flushed;
        int rc = st->is_chat ? sse_send_chat_delta(st, "content", delta, dlen)
                             : sse_send_completion_delta(st, delta, dlen);
        st->content_flushed = safe_end;
        return rc;
    }
    return 0;
}

static int publish_tool_call(stream_gen_state *st, parsed_tool_call tc) {
    int idx = st->n_tools++;
    st->tools[idx] = tc;
    if (!st->stream) return 0;
    jbuf chunk;
    jbuf_init(&chunk);
    jbuf_printf(&chunk,
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
        "\"created\":%ld,\"model\":", st->req_id, st->created_ts);
    jbuf_append_json_str(&chunk, st->model_name);
    jbuf_printf(&chunk,
        ",\"choices\":[{\"index\":0,\"delta\":{%s\"tool_calls\":[{\"index\":%d,"
        "\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":",
        st->sent_role ? "" : "\"role\":\"assistant\",", idx, st->req_id, idx);
    st->sent_role = 1;
    jbuf_append_json_str(&chunk, tc.name);
    jbuf_append_str(&chunk, ",\"arguments\":");
    jbuf_append_json_str(&chunk, tc.arguments_json);
    jbuf_append_str(&chunk, "}}]},\"finish_reason\":null}]}\n\n");
    int rc = chunk.data && !chunk.oom ? st_send_locked(st, chunk.data, chunk.len) : -1;
    jbuf_free(&chunk);
    if (rc != 0) __atomic_store_n(&st->send_failed, 1, __ATOMIC_RELEASE);
    return rc;
}

static int tool_choice_matches(const stream_gen_state *st, const parsed_tool_call *calls, int count) {
    for (int i = 0; i < count; i++)
        if (st->forced_tool && strcmp(st->forced_tool, calls[i].name)) return 0;
    return 1;
}

/* Returns 1 if tool calls were parsed & published, 0 if not a valid tool batch, -1 on send error. */
static int try_emit_text_tool_calls(stream_gen_state *st, size_t tag_off, int allow_unclosed_outer) {
    if (st->in_think || st->in_tool || st->n_pending || st->invalid_tool ||
        !st->content_buf.data || tag_off > st->content_buf.len || st->n_tools > 0 ||
        memchr(st->content_buf.data, 0, st->content_buf.len)) return 0;
    parsed_tool_call calls[MAX_TOOL_CALLS];
    int count = 0;
    tool_parse_diag diag = {0};
    if (parse_text_tool_calls_ex(st->content_buf.data + tag_off, st->request_tools,
                                 allow_unclosed_outer, calls, &count, &diag) != 0) {
        st->tool_issue = diag.why;
        return 0;
    }
    if (diag.schema_mismatch) st->tool_issue = "schema_mismatch";
    if (!tool_choice_matches(st, calls, count)) {
        free_parsed_tool_calls(calls, count);
        st->invalid_tool = 1;
        st->tool_issue = "forced_choice_mismatch";
        return -1;
    }
    size_t keep_len = tag_off;
    while (keep_len > st->content_flushed &&
           isspace((unsigned char) st->content_buf.data[keep_len - 1])) {
        keep_len--;
    }
    st->content_buf.len = keep_len;
    st->content_buf.data[keep_len] = '\0';
    if (flush_safe_content(st, 1) != 0) {
        free_parsed_tool_calls(calls, count);
        return -1;
    }
    for (int i = 0; i < count; i++) {
        if (publish_tool_call(st, calls[i]) != 0) {
            free_parsed_tool_calls(calls + i + 1, count - i - 1);
            return -1;
        }
    }
    st->tools_from_text = 1;
    return 1;
}

static int on_server_content(stream_gen_state *st, const char *piece, size_t piece_n) {
    jbuf_append_mem(&st->content_buf, piece, piece_n);
    if (st->content_buf.oom) return 1;
    if (check_and_trim_stops(st, &st->content_buf, piece_n)) return 1;
    /* Even a complete closing wrapper is provisional until clean EOS. */
    return flush_safe_content(st, 0) != 0;
}

/* Close the current native `<tool_call>` body. Returns nonzero on a rejected
 * call (st->invalid_tool set), 0 when the call is queued for clean EOS. */
static int close_native_tool(stream_gen_state *st) {
    parsed_tool_call calls[MAX_TOOL_CALLS];
    int count = 0;
    tool_parse_diag diag = {0};
    st->in_tool = 0;
    const char *xml = st->tool_cur_xml.data;
    if (xml) xml_skip_space(&xml);
    if (!xml || st->n_pending >= MAX_TOOL_CALLS || strncmp(xml, "<function=", 10) ||
        memchr(st->tool_cur_xml.data, 0, st->tool_cur_xml.len) ||
        parse_text_tool_calls_ex(xml, st->request_tools, 0, calls, &count, &diag) ||
        count != 1 || !tool_choice_matches(st, calls, count)) {
        st->tool_issue = st->n_pending >= MAX_TOOL_CALLS ? "too_many_calls"
                       : !xml || strncmp(xml, "<function=", 10) ? "not_function_markup"
                       : memchr(st->tool_cur_xml.data, 0, st->tool_cur_xml.len) ? "embedded_nul"
                       : diag.why ? diag.why : count != 1 ? "multiple_functions"
                       : "forced_choice_mismatch";
        free_parsed_tool_calls(calls, count);
        st->invalid_tool = 1;
        return 1;
    }
    if (diag.schema_mismatch) st->tool_issue = "schema_mismatch";
    st->pending[st->n_pending++] = calls[0];
    jbuf_free(&st->tool_cur_xml);
    return 0;
}

/* The model sometimes closes a native call with plain `</tool_call>` text, or
 * ends the turn right after `</function>` without any close marker. Accept
 * either only directly after a complete `</function>`; otherwise the call is
 * still open. Strips the textual close marker from the buffer. */
static int native_tool_body_complete(jbuf *b, int strip_text_close) {
    if (!b->data) return 0;
    size_t n = b->len;
    while (n && isspace((unsigned char) b->data[n - 1])) n--;
    static const char close[] = "</tool_call>", fn[] = "</function>";
    const size_t cl = sizeof(close) - 1, fl = sizeof(fn) - 1;
    size_t body = n;
    if (n >= cl && !memcmp(b->data + n - cl, close, cl)) {
        body = n - cl;
        while (body && isspace((unsigned char) b->data[body - 1])) body--;
    } else if (strip_text_close) {
        return 0;
    }
    if (body < fl || memcmp(b->data + body - fl, fn, fl)) return 0;
    b->len = body;
    b->data[body] = '\0';
    return 1;
}

static int on_server_token(int token_id, int index, void *user_data) {
    stream_gen_state *st = (stream_gen_state *) user_data;
    if (__atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return 1;
    if (st->sess && __atomic_load_n(&st->sess->cancel_requested, __ATOMIC_ACQUIRE)) return 1;
    st->in_generation = 1;
    if (index == 0) {
        st->t_gen_start_ms = srv_now_ms();
        /* Immediately publish prompt reading stats when prefill finishes! */
        if (st->stream && st->is_chat && st->timings_per_token && !st->sent_prompt_timings) {
            if (sse_send_chat_delta(st, NULL, NULL, 0) != 0) return 1;
        }
    }
    st->tokens_emitted = index + 1;

    if (st->is_chat) {
        if (st->in_tool && (token_id == st->sp->id_think_start || token_id == st->sp->id_think_end)) {
            st->invalid_tool = 1;
            st->tool_issue = "think_marker_in_call";
            return 1;
        }
        if (token_id == st->sp->id_think_start) {
            st->in_think = 1;
            if (st->raw_reasoning_inline) {
                jbuf_append_str(&st->content_buf, "<think>");
                return flush_safe_content(st, 0);
            }
            return 0;
        }
        if (token_id == st->sp->id_think_end) {
            st->in_think = 0;
            if (st->raw_reasoning_inline) {
                jbuf_append_str(&st->content_buf, "</think>");
                st->tool_xml_skip_until = st->content_buf.len;
                return flush_safe_content(st, 0);
            }
            return flush_reasoning(st, 1) != 0;
        }
        /* Never turn examples in reasoning into tool calls. Keep the entire
         * native batch private until clean EOS, including multiple calls. */
        if (token_id == st->sp->id_tool_start || token_id == st->sp->id_tool_end) {
            if (st->in_think) return 0;
            int opening = token_id == st->sp->id_tool_start;
            if (!opening && !st->in_tool && st->request_tools && st->content_buf.data &&
                find_unquoted_tool_xml_start(st->content_buf.data, st->content_buf.len,
                                             st->tool_xml_skip_until, NULL) >= 0) {
                return on_server_content(st, "</tool_call>", sizeof("</tool_call>") - 1);
            }
            /* A predecessor closed only by `</tool_call>` text is finalized
             * when the next native call opens; anything else is nested. */
            if (opening && st->in_tool && st->request_tools &&
                native_tool_body_complete(&st->tool_cur_xml, 1)) {
                st->tools_from_text = 1;
                st->tool_recovery = "text_close";
                if (close_native_tool(st)) return 1;
                st->in_tool = 1;
                return 0;
            }
            if (!st->request_tools || opening == st->in_tool) {
                st->invalid_tool = 1;
                st->tool_issue = !st->request_tools ? "no_declared_tools"
                               : opening ? "nested_call" : "unopened_call_end";
                return 1;
            }
            st->in_tool = opening;
            if (opening) return 0;
            return close_native_tool(st);
        }
        if (tokenizer_is_special(st->tok, token_id)) {
            if (st->in_tool) { st->invalid_tool = 1; st->tool_issue = "special_token_in_call"; }
            return st->invalid_tool;
        }
    } else if (tokenizer_is_special(st->tok, token_id)) {
        return 0;
    }

    char piece[1024];
    size_t piece_n = 0;
    if (tokenizer_decode(st->tok, &token_id, 1, piece, sizeof(piece), &piece_n) != 0 || !piece_n) {
        if (st->in_tool) { st->invalid_tool = 1; st->tool_issue = "undecodable_token_in_call"; }
        return st->invalid_tool;
    }

    if (st->is_chat && st->in_tool) {
        jbuf_append_mem(&st->tool_cur_xml, piece, piece_n);
        return st->tool_cur_xml.oom || check_and_trim_stops(st, &st->tool_cur_xml, piece_n);
    }

    if (st->is_chat && st->in_think && !st->raw_reasoning_inline) {
        jbuf_append_mem(&st->reasoning_buf, piece, piece_n);
        if (st->reasoning_buf.oom || check_and_trim_stops(st, &st->reasoning_buf, piece_n)) return 1;
        return flush_reasoning(st, 0) != 0;
    }

    return on_server_content(st, piece, piece_n);
}

/* Only clean EOS may release a deferred native batch or recover a missing
 * outer text wrapper. A stop string, cancellation or limit is not EOS. */
static void finish_chat_tools(stream_gen_state *st, const qwen4_generate_result *r) {
    if (!st->is_chat || !st->request_tools || st->n_tools || !r->stopped_eos ||
        st->hit_stop_seq || r->stopped_callback || r->stopped_loop || st->in_think ||
        st->invalid_tool || __atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return;
    /* EOS right after a complete `</function>` closes the call. */
    if (st->in_tool) {
        if (!native_tool_body_complete(&st->tool_cur_xml, 0)) {
            st->tool_issue = "eos_in_call";
            return;
        }
        /* Never replay noncanonical markup as cached token IDs. */
        st->tools_from_text = 1;
        st->tool_recovery = "native_eos";
        if (close_native_tool(st)) return;
    }
    ssize_t tag = find_unquoted_tool_xml_start(st->content_buf.data, st->content_buf.len,
                                              st->tool_xml_skip_until, NULL);
    if (!st->n_pending) {
        if (tag >= 0 && try_emit_text_tool_calls(st, (size_t) tag, 1) == 0) {
            /* An unquoted invocation beginning a line must not silently
             * become a successful prose-only reply on parse failure. */
            size_t pos = (size_t)tag;
            while (pos && (st->content_buf.data[pos-1] == ' ' || st->content_buf.data[pos-1] == '\t')) pos--;
            if (!pos || st->content_buf.data[pos-1] == '\n') {
                st->invalid_tool = 1;
                if (!st->tool_issue) st->tool_issue = "text_markup";
            } else {
                st->tool_issue = NULL; /* prose that merely mentions markup */
            }
        }
        return;
    }
    if (tag >= 0 || tool_tag_guard_tail(st->content_buf.data, st->content_buf.len)) {
        st->invalid_tool = 1;
        st->tool_issue = "mixed_native_text_batch";
        return;
    }
    if (flush_safe_content(st, 1)) return;
    for (int i = 0; i < st->n_pending; i++) {
        parsed_tool_call call = st->pending[i];
        st->pending[i] = (parsed_tool_call){0}; /* publish takes ownership even on write failure */
        if (publish_tool_call(st, call)) return;
    }
    st->n_pending = 0;
}

typedef struct {
    const char *finish;  /* OpenAI finish_reason, or NULL for a failed response */
    const char *cause;   /* fixed diagnostic label; never include request text */
} termination;

static termination classify_termination(const stream_gen_state *st, const qwen4_generate_result *r,
                                        int gen_rc, int cancelled) {
    if (__atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return (termination){NULL, "send_failed"};
    if (gen_rc) return (termination){NULL, "engine_error"};
    if (st->tool_cur_xml.oom || st->reasoning_buf.oom || st->content_buf.oom)
        return (termination){NULL, "buffer_error"};
    if (cancelled) return (termination){"length", "cancelled"};
    if (st->invalid_tool) return (termination){NULL, "invalid_tool"};
    if (r->stopped_loop) return (termination){"length", "output_loop"};
    if (st->hit_stop_seq) {
        int incomplete = st->in_tool || st->in_think || st->n_pending || st->require_tool;
        return (termination){incomplete ? "length" : "stop", "stop_sequence"};
    }
    if (st->n_tools) return (termination){"tool_calls", "tool_calls"};
    if (r->stopped_callback) return (termination){"length", "callback"};
    if (!r->stopped_eos) return (termination){"length", "token_limit"};
    if (st->in_think) return (termination){NULL, "eos_in_reasoning"};
    if (st->in_tool || st->n_pending) return (termination){NULL, "incomplete_tool"};
    if (st->require_tool) return (termination){NULL, "missing_required_tool"};
    if (st->is_chat && !st->raw_reasoning_inline && (st->started_thinking || st->reasoning_buf.len)) {
        const char *body = st->content_buf.data;
        if (body) xml_skip_space(&body);
        if (!body || !*body) return (termination){NULL, "reasoning_only"};
    }
    return (termination){"stop", "eos"};
}

/* On a partial terminal, never flush held tool markup as ordinary code.
 * Trim incomplete UTF-8 identically for JSON and SSE. */
static void seal_partial_buffers(stream_gen_state *st) {
    jbuf *b = &st->content_buf;
    if (st->request_tools && b->len) {
        ssize_t tag = find_unquoted_tool_xml_start(b->data, b->len, st->tool_xml_skip_until, NULL);
        if (tag >= 0) b->len = (size_t)tag;
        /* A lone `<` or other short prefix may be code, not tool markup. */
    }
    b->len -= incomplete_utf8_tail(b->data, b->len);
    if (b->data) b->data[b->len] = 0;
    b = &st->reasoning_buf;
    b->len -= incomplete_utf8_tail(b->data, b->len);
    if (b->data) b->data[b->len] = 0;
}

static void send_generation_error(stream_gen_state *st, const char *cause) {
    if (__atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) return;
    if (!st->stream) {
        send_openai_error(st->client_fd, 500, "Internal Server Error", "server_error", cause);
        return;
    }
    char event[256];
    int n = snprintf(event, sizeof(event),
        "data: {\"error\":{\"type\":\"server_error\",\"message\":\"%s\",\"code\":500}}\n\ndata: [DONE]\n\n", cause);
    if (n > 0 && (size_t)n < sizeof(event)) (void) st_send_locked(st, event, (size_t)n);
}

static void stream_gen_state_cleanup(stream_gen_state *st) {
    if (st->write_mu_init) {
        pthread_mutex_destroy(&st->write_mu);
        st->write_mu_init = 0;
    }
    jbuf_free(&st->reasoning_buf);
    jbuf_free(&st->content_buf);
    jbuf_free(&st->tool_cur_xml);
    free_parsed_tool_calls(st->pending, st->n_pending);
    for (int i = 0; i < st->n_tools; i++) {
        free(st->tools[i].name);
        free(st->tools[i].arguments_json);
    }
}

/* ============================================================================
 * 5. Server Context, Vendored Llama Web UI & Endpoint Handlers
 * ============================================================================ */
typedef struct {
    int      valid;
    uint64_t hash;
    size_t   raw_len;
    int      nx;
    int      ny;
    float   *embd;  /* owned [nx*ny, 2048] */
    uint64_t stamp;
} vis_cache_entry;

enum {
    EXEC_OP_NONE     = 0,
    EXEC_OP_GENERATE = 1,
    EXEC_OP_VISION   = 2
};

/* Published between requests: HTTP status readers must not dereference
 * checkpoints or read counters while the engine is mutating them. */
typedef struct {
    size_t cached;
    int checkpoints;
    uint64_t engram_hits, engram_misses, expert_hits, expert_misses;
    uint64_t dense_jobs, moe_jobs, routed_rows;
    uint64_t requests, prompt, reused, generated;
    uint64_t ngram_offered, ngram_accepted, mtp_offered, mtp_accepted;
} server_stats;

struct server_ctx {
    server_stats       stats; /* guarded by exec_mu, as is active_req_id */
    gguf_model_set     set;
    qwen_tokenizer     tokenizer;
    qwen4_special_ids  sp;
    forward_pass_ctx   engine;
    qwen4_mtp_ctx      mtp;
    int                mtp_ready;
    qwen4_vision_ctx   vision;
    int                vision_ready;
    const char        *mmproj_path;
    int                compact_mmproj;
    qwen4_session      session;

    npu_session        device;
    int                npu_ready;

    pthread_mutex_t    infer_lock;
    pthread_mutex_t    exec_mu;
    pthread_cond_t     exec_cv_req;
    pthread_cond_t     exec_cv_done;
    pthread_t          exec_thread;
    int                exec_alive;
    int                exec_stop;
    int                exec_pending;
    int                exec_op;
    int                exec_rc;
    int                exec_init_done;
    int                exec_init_rc;
    const char        *mtp_model_path;
    const int         *exec_prompt_ids;
    size_t             exec_prompt_len;
    const qwen4_vis_span_t *exec_vis_spans;
    int                exec_n_vis_spans;
    uint64_t           exec_vis_hash;
    const qwen4_generate_params *exec_params;
    int               *exec_out_ids;
    int                exec_out_cap;
    qwen4_token_cb     exec_cb;
    void              *exec_cb_user;
    qwen4_generate_result *exec_result;

    const uint8_t     *exec_img_bytes;
    size_t             exec_img_len;
    float            **exec_img_embd_out;
    int               *exec_img_nx_out;
    int               *exec_img_ny_out;

    vis_cache_entry    vis_cache[VIS_CACHE_SLOTS];
    uint64_t           vis_cache_clock;

    _Atomic int        is_processing;
    volatile int       active_workers;

    const char        *model_id;
    const char        *model_path_primary;
    const char        *api_key;
    const char        *default_effort;
    const char        *chat_template_str;
    uint64_t           chat_template_len;
    char               webui_dir[PATH_MAX];
    int                webui_enabled;
    int                ui_agent;
    int                agent_enabled;
    qwen4_agent_sandbox agent_sandbox;

    int                enable_ngram;
    int                enable_mtp;
    int                mtp_draft_max;
    float              default_temp;          /* < 0: mode-aware (0.6 think / 0.7 non-think) */
    float              default_presence_pen;  /* neutral unless configured */
    float              default_dry_mult;      /* opt-in; independent loop guards stay on */
    int                think_loop_break;      /* default 1 */
    qwen4_ngram_config ngram_cfg;
    _Atomic uint64_t   req_seq;
    char               active_req_id[64];
    assistant_reply_entry reply_cache[REPLY_CACHE_SLOTS];
    int                reply_cache_next;
    uint64_t           start_ns;
    int                has_chat; /* guarded by infer_lock */
};

static void publish_stats(server_ctx *srv) {
    const qwen4_session *s = &srv->session;
    server_stats m = {
        .cached = s->n_cached, .requests = s->total_requests,
        .prompt = s->total_prompt_tokens, .reused = s->total_cached_tokens,
        .generated = s->total_generated_tokens, .ngram_offered = s->total_ngram_offered,
        .ngram_accepted = s->total_ngram_accepted, .mtp_offered = s->total_mtp_offered,
        .mtp_accepted = s->total_mtp_accepted, .expert_hits = srv->engine.expert_cache.cache_hits,
        .expert_misses = srv->engine.expert_cache.cache_misses
    };
    for (int i = 0; i < QWEN4_MAX_CHECKPOINTS; i++)
        if (s->ckpts[i] && s->ckpts[i]->valid) m.checkpoints++;
    forward_pass_engram_stats(&srv->engine, &m.engram_hits, &m.engram_misses);
    if (srv->npu_ready) {
        const npu_stats n = npu_counters(srv->engine.npu_prefill);
        m.dense_jobs = n.dense;
        m.moe_jobs = n.moe;
        m.routed_rows = n.routed;
    }
    pthread_mutex_lock(&srv->exec_mu);
    srv->stats = m;
    pthread_mutex_unlock(&srv->exec_mu);
}

static server_stats read_stats(server_ctx *srv) {
    pthread_mutex_lock(&srv->exec_mu);
    server_stats m = srv->stats;
    pthread_mutex_unlock(&srv->exec_mu);
    return m;
}

static int server_vision_enabled(const server_ctx *srv) {
    return srv && srv->vision_ready && srv->vision.loaded;
}

static void *infer_exec_worker_main(void *arg) {
    server_ctx *srv = (server_ctx *) arg;
    (void) pin_perf_cores();
    /* Initialize trunk + MTP + Vision on the dedicated inference thread so `libgomp` creates
     * ONLY ONE OpenMP team in the process and maps tid 0..N-1 1:1 to GOMP_CPU_AFFINITY! */
    int init_rc = 0;
    if (forward_pass_init(&srv->engine, &srv->set, 0, 0) != 0) {
        fprintf(stderr, "engine_server: forward_pass_init failed\n");
        init_rc = -1;
    } else if (srv->enable_mtp) {
        if (qwen4_mtp_init(&srv->mtp, &srv->engine, &srv->set, srv->mtp_model_path) != 0) {
            fprintf(stderr, "engine_server: failed to initialize MTP draft model '%s'\n",
                    srv->mtp_model_path ? srv->mtp_model_path : "(inline)");
            forward_pass_cleanup(&srv->engine);
            init_rc = -1;
        } else {
            srv->mtp_ready = 1;
        }
    }
    if (init_rc == 0 && srv->mmproj_path && srv->mmproj_path[0]) {
        if (qwen4_vision_load(&srv->vision, srv->mmproj_path, srv->compact_mmproj) != 0) {
            fprintf(stderr, "engine_server: failed to load vision projector '%s'\n", srv->mmproj_path);
            if (srv->mtp_ready) qwen4_mtp_cleanup(&srv->mtp);
            forward_pass_cleanup(&srv->engine);
            init_rc = -1;
        } else {
            srv->vision_ready = 1;
        }
    }
    pthread_mutex_lock(&srv->exec_mu);
    srv->exec_init_rc   = init_rc;
    srv->exec_init_done = 1;
    pthread_cond_signal(&srv->exec_cv_done);
    if (init_rc != 0) {
        pthread_mutex_unlock(&srv->exec_mu);
        return NULL;
    }
    while (!srv->exec_stop) {
        while (!srv->exec_pending && !srv->exec_stop) {
            pthread_cond_wait(&srv->exec_cv_req, &srv->exec_mu);
        }
        if (srv->exec_stop) break;
        int op = srv->exec_op;
        pthread_mutex_unlock(&srv->exec_mu);

        int rc = -1;
        if (op == EXEC_OP_VISION) {
            int64_t min_px = QWEN4_VIS_DEFAULT_MIN_PIXELS;
            int64_t max_px = 524288LL; /* default 512 tokens (~724x724); override via QWEN4_VISION_MAX_PIXELS */
            const char *emp = getenv("QWEN4_VISION_MAX_PIXELS");
            if (emp && *emp) {
                long long v = strtoll(emp, NULL, 10);
                if (v >= 65536LL && v <= 4194304LL) max_px = (int64_t) v;
            }
            rc = qwen4_vision_encode_memory(&srv->vision, srv->exec_img_bytes, srv->exec_img_len,
                                            min_px, max_px, srv->exec_img_embd_out,
                                            srv->exec_img_nx_out, srv->exec_img_ny_out);
        } else {
            rc = qwen4_session_generate_multimodal(&srv->session,
                                                   srv->exec_prompt_ids, srv->exec_prompt_len,
                                                   srv->exec_vis_spans, srv->exec_n_vis_spans,
                                                   srv->exec_vis_hash, srv->exec_params,
                                                   srv->exec_out_ids, srv->exec_out_cap,
                                                   srv->exec_cb, srv->exec_cb_user,
                                                   srv->exec_result);
        }

        pthread_mutex_lock(&srv->exec_mu);
        srv->exec_rc = rc;
        srv->exec_pending = 0;
        srv->exec_op = EXEC_OP_NONE;
        pthread_cond_signal(&srv->exec_cv_done);
    }
    pthread_mutex_unlock(&srv->exec_mu);
    return NULL;
}

static int server_encode_image_cached(server_ctx *srv, const uint8_t *raw, size_t raw_len,
                                      int *out_nx, int *out_ny, const float **out_embd,
                                      uint64_t *out_hash) {
    if (!srv || !srv->vision_ready || !raw || raw_len == 0) return -1;
    uint64_t h = fnv1a64_bytes(raw, raw_len);
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        vis_cache_entry *e = &srv->vis_cache[i];
        if (e->valid && e->hash == h && e->raw_len == raw_len && e->embd) {
            e->stamp = ++srv->vis_cache_clock;
            *out_nx = e->nx;
            *out_ny = e->ny;
            *out_embd = e->embd;
            *out_hash = h;
            return 0;
        }
    }

    float *embd = NULL;
    int nx = 0, ny = 0;
    int rc = -1;
    if (srv->exec_alive) {
        pthread_mutex_lock(&srv->exec_mu);
        srv->exec_op           = EXEC_OP_VISION;
        srv->exec_img_bytes    = raw;
        srv->exec_img_len      = raw_len;
        srv->exec_img_embd_out = &embd;
        srv->exec_img_nx_out   = &nx;
        srv->exec_img_ny_out   = &ny;
        srv->exec_pending      = 1;
        pthread_cond_signal(&srv->exec_cv_req);
        while (srv->exec_pending) {
            pthread_cond_wait(&srv->exec_cv_done, &srv->exec_mu);
        }
        rc = srv->exec_rc;
        pthread_mutex_unlock(&srv->exec_mu);
    } else {
        rc = qwen4_vision_encode_memory(&srv->vision, raw, raw_len,
                                        QWEN4_VIS_DEFAULT_MIN_PIXELS, 524288LL,
                                        &embd, &nx, &ny);
    }
    if (rc != 0 || !embd) { free(embd); return -1; }

    int slot = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        if (!srv->vis_cache[i].valid) { slot = i; break; }
        if (srv->vis_cache[i].stamp < oldest) {
            oldest = srv->vis_cache[i].stamp;
            slot = i;
        }
    }
    free(srv->vis_cache[slot].embd);
    srv->vis_cache[slot] = (vis_cache_entry){
        .valid = 1, .hash = h, .raw_len = raw_len,
        .nx = nx, .ny = ny, .embd = embd, .stamp = ++srv->vis_cache_clock
    };
    *out_nx = nx;
    *out_ny = ny;
    *out_embd = embd;
    *out_hash = h;
    return 0;
}

static int server_run_session_generate(server_ctx *srv,
                                       const int *prompt_ids, size_t prompt_len,
                                       const qwen4_vis_span_t *vis_spans, int n_vis_spans,
                                       uint64_t vis_hash,
                                       const qwen4_generate_params *params,
                                       int *out_ids, int out_cap,
                                       qwen4_token_cb cb, void *cb_user,
                                       qwen4_generate_result *result) {
    if (cb != on_server_token) __atomic_store_n(&srv->session.cancel_requested, 0, __ATOMIC_SEQ_CST);
    if (!srv->exec_alive) {
        return qwen4_session_generate_multimodal(&srv->session, prompt_ids, prompt_len,
                                                 vis_spans, n_vis_spans, vis_hash,
                                                 params, out_ids, out_cap, cb, cb_user, result);
    }
    stream_gen_state *st = (cb == on_server_token) ? (stream_gen_state *) cb_user : NULL;
    const int preencode_fd = (!st && params && params->max_tokens == 0 && cb == NULL && cb_user != NULL)
                           ? *(const int *) cb_user : -1;
    pthread_mutex_lock(&srv->exec_mu);
    srv->exec_op          = EXEC_OP_GENERATE;
    srv->exec_prompt_ids  = prompt_ids;
    srv->exec_prompt_len  = prompt_len;
    srv->exec_vis_spans   = vis_spans;
    srv->exec_n_vis_spans = n_vis_spans;
    srv->exec_vis_hash    = vis_hash;
    srv->exec_params      = params;
    srv->exec_out_ids     = out_ids;
    srv->exec_out_cap     = out_cap;
    srv->exec_cb          = cb;
    srv->exec_cb_user     = preencode_fd >= 0 ? NULL : cb_user;
    srv->exec_result      = result;
    srv->exec_pending     = 1;
    pthread_cond_signal(&srv->exec_cv_req);
    const int watch_fd = st && !st->stream ? st->client_fd : preencode_fd;
    while (srv->exec_pending) {
        struct timespec abstime;
        clock_gettime(CLOCK_REALTIME, &abstime);
        const long step_ns = (preencode_fd >= 0) ? 150000000L : 900000000L;
        abstime.tv_nsec += step_ns;
        if (abstime.tv_nsec >= 1000000000L) {
            abstime.tv_sec  += 1;
            abstime.tv_nsec -= 1000000000L;
        }
        int wrc = pthread_cond_timedwait(&srv->exec_cv_done, &srv->exec_mu, &abstime);
        if (wrc == ETIMEDOUT && srv->exec_pending) {
            if (watch_fd >= 0) {
                struct pollfd pfd = { .fd = watch_fd, .events = POLLIN | POLLERR | POLLHUP };
                if (poll(&pfd, 1u, 0) > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLIN))) {
                    char peek_b;
                    ssize_t pr = recv(watch_fd, &peek_b, 1u, MSG_PEEK | MSG_DONTWAIT);
                    if ((pfd.revents & (POLLERR | POLLHUP)) || pr == 0) {
                        request_stop(&srv->session, STOP_PEER);
                    }
                }
            } else if (st && st->stream && !__atomic_load_n(&st->send_failed, __ATOMIC_ACQUIRE)) {
                pthread_mutex_unlock(&srv->exec_mu);
                (void) st_send_locked(st, ": ping\n\n", 8u);
                pthread_mutex_lock(&srv->exec_mu);
            }
        }
    }
    int rc = srv->exec_rc;
    pthread_mutex_unlock(&srv->exec_mu);
    return rc;
}

static void record_reply_cache(server_ctx *srv, int includes_think_end,
                               const stream_gen_state *st,
                               const char *content, size_t content_len,
                               const char *reasoning, size_t reasoning_len,
                               const int *gen_ids, int n_gen, int stopped_eos) {
    if (!srv || !gen_ids || n_gen <= 0) return;
    size_t n_body = (size_t) n_gen;
    if (stopped_eos) n_body--;
    if (n_body == 0) return;

    int slot = srv->reply_cache_next;
    srv->reply_cache_next = (slot + 1) % REPLY_CACHE_SLOTS;
    assistant_reply_entry *e = &srv->reply_cache[slot];
    free_parsed_tool_calls(e->tools, e->n_tools);
    free(e->content);
    free(e->reasoning);
    free(e->body_ids);
    memset(e, 0, sizeof(*e));

    e->content = malloc(content_len + 1u);
    e->reasoning = malloc(reasoning_len + 1u);
    e->body_ids = malloc(n_body * sizeof(int));
    if (!e->content || !e->reasoning || !e->body_ids) {
        free(e->content); free(e->reasoning); free(e->body_ids);
        memset(e, 0, sizeof(*e));
        return;
    }
    if (content_len > 0) memcpy(e->content, content, content_len);
    e->content[content_len] = '\0';
    e->content_len = content_len;
    if (reasoning_len > 0) memcpy(e->reasoning, reasoning, reasoning_len);
    e->reasoning[reasoning_len] = '\0';
    e->reasoning_len = reasoning_len;
    snprintf(e->request_id, sizeof(e->request_id), "%s", st->req_id);
    for (int k = 0; k < st->n_tools; k++) {
        e->tools[k].name = strdup(st->tools[k].name);
        e->tools[k].arguments_json = strdup(st->tools[k].arguments_json);
        e->n_tools++;
        if (!e->tools[k].name || !e->tools[k].arguments_json) return; /* invalid until complete */
    }
    memcpy(e->body_ids, gen_ids, n_body * sizeof(int));
    e->n_body_ids = n_body;
    e->includes_think_end = includes_think_end;
    e->valid = 1;
}

static void append_usage_and_timings(jbuf *b, const qwen4_generate_result *gres) {
    jbuf_printf(b,
        ",\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%zu}}",
        gres->prompt_tokens, gres->generated_tokens,
        gres->prompt_tokens + (size_t) gres->generated_tokens,
        gres->cached_tokens);
    jbuf_printf(b, ",\"loop_detection\":{\"reasoning_exits\":%" PRIu64
                ",\"redirects\":%d,\"stopped\":%s}", gres->think_loop_breaks,
                gres->loop_redirects, gres->stopped_loop ? "true" : "false");
    append_timings_fields(b,
                          gres->cached_tokens,
                          gres->evaluated_prompt_tokens,
                          gres->prefill_ms,
                          gres->generated_tokens,
                          gres->decode_tokens,
                          gres->decode_ms,
                          gres->ngram_offered + gres->mtp_offered,
                          gres->ngram_accepted + gres->mtp_accepted);
}

static void parse_stop_sequences(const jval *req, stream_gen_state *st) {
    const jval *stop = jobj_get(req, "stop");
    if (!stop) return;
    if (stop->type == J_STR && stop->slen > 0 && stop->slen < MAX_STOP_LEN) {
        memcpy(st->stops[0], stop->sval, stop->slen + 1u);
        st->stop_lens[0] = stop->slen;
        st->n_stops = 1;
    } else if (stop->type == J_ARR) {
        for (size_t i = 0; i < stop->count && st->n_stops < MAX_STOP_SEQS; i++) {
            const jval *it = stop->items[i];
            if (it && it->type == J_STR && it->slen > 0 && it->slen < MAX_STOP_LEN) {
                int idx = st->n_stops++;
                memcpy(st->stops[idx], it->sval, it->slen + 1u);
                st->stop_lens[idx] = it->slen;
            }
        }
    }
}

static int allow_initial_think_exit(const jval *req, const qwen4_generate_params *gp) {
    if (!gp->starts_in_think || gp->temperature <= 0 || gp->thinking_budget >= 0 ||
        jobj_get(req, "tools") || jobj_get(req, "tool_choice") || jobj_get(req, "stop") ||
        jobj_get(req, "response_format") || jobj_get(req, "tool_call_end_token_ids") ||
        !jobj_bool(req, "end_think_on_eos", 1)) return 0;
    const char *format = jobj_str(req, "reasoning_format");
    if (format && !strcmp(format, "none")) return 0;
    const jval *messages = jobj_get(req, "messages");
    if (!messages || messages->type != J_ARR || !messages->count) return 0;
    const char *last = jobj_str(messages->items[messages->count-1], "role");
    return last && !strcmp(last, "user");
}

static int dry_breaker_map(const qwen_tokenizer *tok, const jval *req, uint8_t **out) {
    unsigned char chars[256] = {0};
    const jval *list = jobj_get(req, "dry_sequence_breakers");
    if (list) {
        if (list->type != J_ARR) return -1;
        for (size_t i = 0; i < list->count; i++) {
            const jval *v = list->items[i];
            if (!v || v->type != J_STR || v->slen != 1 || (unsigned char)v->sval[0] >= 128) return -1;
            chars[(unsigned char)v->sval[0]] = 1;
        }
    } else {
        chars['\n'] = chars[':'] = chars['"'] = chars['*'] = 1;
    }
    uint8_t *map = calloc(tok->count, 1);
    char piece[UINT16_MAX + 1u];
    if (!map) return -2;
    for (int id = 0; (size_t)id < tok->count; id++) {
        if (tokenizer_is_special(tok, id)) { map[id] = 1; continue; }
        size_t n = 0;
        if (tokenizer_decode(tok, &id, 1, piece, sizeof(piece), &n)) { free(map); return -2; }
        for (size_t k = 0; k < n; k++) {
            if (chars[(unsigned char)piece[k]]) { map[id] = 1; break; }
        }
    }
    *out = map;
    return 0;
}

static void fill_sampling_params(const server_ctx *srv, const jval *req,
                                 size_t prompt_len, int is_chat, int starts_in_think,
                                 qwen4_generate_params *gp) {
    qwen4_generate_params_default(gp, srv->tokenizer.eos_id);
    if (srv->sp.id_endoftext >= 0 && srv->sp.id_endoftext != gp->eos_id) {
        gp->eos_id_alt = srv->sp.id_endoftext;
    }
    double raw_max = jobj_num(req, "max_completion_tokens",
                              jobj_num(req, "max_tokens",
                                       jobj_num(req, "n_predict", -1.0)));
    int max_toks = raw_max > 0 && raw_max <= INT_MAX ? (int) raw_max : -1;
    /* Automatic generation uses the remaining context, not a reply quota. */
    if (is_chat) gp->thinking_budget = jobj_int(req, "thinking_budget_tokens", -1);
    int room = prompt_len < srv->session.capacity ? (int)(srv->session.capacity - prompt_len) : 0;
    if (max_toks <= 0 || max_toks > room) max_toks = room;
    if (max_toks < 1) max_toks = 1;

    /* Mode-aware defaults when client omits `temperature` (prevents accidental greedy lock-in
     * on `pi` / OpenAI SDKs, while keeping explicit `"temperature": 0` 100% deterministic). */
    const jval *temp_val = jobj_get(req, "temperature");
    const int explicit_zero_temp = (temp_val && temp_val->type == J_NUM && temp_val->nval <= 0.0);
    const float mode_temp = (srv->default_temp >= 0.0f)
                          ? srv->default_temp
                          : (starts_in_think ? 0.6f : 0.7f);
    const float mode_top_p = starts_in_think ? 0.95f : 0.80f;
    const float mode_pres  = explicit_zero_temp ? 0.0f : srv->default_presence_pen;
    const float mode_rep   = 1.0f;
    const float mode_dry   = explicit_zero_temp ? 0.0f : srv->default_dry_mult;

    gp->max_tokens         = max_toks;
    gp->temperature        = (float) jobj_num(req, "temperature", (double) mode_temp);
    gp->top_k              = jobj_int(req, "top_k", 20);
    gp->top_p              = (float) jobj_num(req, "top_p", (double) mode_top_p);
    gp->min_p              = (float) jobj_num(req, "min_p", 0.0);
    gp->repeat_penalty     = (float) jobj_num(req, "repeat_penalty",
                                              jobj_num(req, "repetition_penalty", (double) mode_rep));
    gp->frequency_penalty  = (float) jobj_num(req, "frequency_penalty", 0.0);
    gp->presence_penalty   = (float) jobj_num(req, "presence_penalty", (double) mode_pres);
    gp->penalty_last_n     = jobj_int(req, "repeat_last_n",
                                            jobj_int(req, "penalty_last_n", 256));
    gp->dry_multiplier     = (float) jobj_num(req, "dry_multiplier", (double) mode_dry);
    gp->dry_base           = (float) jobj_num(req, "dry_base", 1.75);
    gp->dry_allowed_length = jobj_int(req, "dry_allowed_length", 2);
    gp->dry_penalty_last_n = jobj_int(req, "dry_penalty_last_n", 2048);
    gp->penalize_prompt    = jobj_bool(req, "penalize_prompt", is_chat ? 0 : 1);
    gp->think_loop_break   = jobj_bool(req, "think_loop_break", is_chat ? srv->think_loop_break : 0);
    gp->output_loop_break  = jobj_bool(req, "output_loop_break",
                                       is_chat ? srv->think_loop_break : 0);

    /* Explicit sampler controls win, including zero and short windows. */
    gp->allow_loop_recovery = is_chat && !jobj_get(req, "tools") && !jobj_get(req, "response_format");
    gp->think_start_id     = srv->sp.id_think_start;
    gp->think_end_id       = srv->sp.id_think_end;
    gp->starts_in_think    = is_chat ? starts_in_think : 0;
    gp->end_think_on_eos   = allow_initial_think_exit(req, gp);
    const double seed = jobj_num(req, "seed", -1.0);
    gp->seed = seed >= 0 && seed < 0x1p64 ? (uint64_t) seed : 1000003ULL + srv->req_seq;
    gp->enable_ngram       = srv->enable_ngram && jobj_bool(req, "enable_ngram", 1);
    gp->enable_mtp         = srv->enable_mtp && srv->mtp_ready && jobj_bool(req, "enable_mtp", 1);
    gp->mtp_draft_max      = srv->mtp_draft_max;
    gp->use_prefix_cache   = jobj_bool(req, "cache_prompt", 1);
    gp->ngram              = srv->ngram_cfg;

    /* `vllm#75697` reasoning_reuse + tool_call_end_token_ids protocol support */
    const char *rreuse = jobj_str(req, "reasoning_reuse");
    if (rreuse) {
        if (strcmp(rreuse, "always") == 0)
            gp->reasoning_reuse = QWEN4_REASONING_REUSE_ALWAYS;
        else if (strcmp(rreuse, "within_tool_loop") == 0)
            gp->reasoning_reuse = QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP;
        else if (strcmp(rreuse, "never") == 0)
            gp->reasoning_reuse = QWEN4_REASONING_REUSE_NEVER;
    }
    const jval *tc_end = jobj_get(req, "tool_call_end_token_ids");
    if (tc_end) {
        if (tc_end->type == J_NULL) {
            gp->n_tool_call_end_ids = -1;
        } else if (tc_end->type == J_ARR) {
            int n = 0;
            for (size_t i = 0; i < tc_end->count && n < 4; i++) {
                int id = json_token_id(tc_end->items[i], srv->tokenizer.count);
                if (id >= 0) gp->tool_call_end_ids[n++] = id;
            }
            gp->n_tool_call_end_ids = n;
        }
    } else {
        const jval *tools_arr = jobj_get(req, "tools");
        const jval *tchoice   = jobj_get(req, "tool_choice");
        if (tchoice && tchoice->type == J_OBJ) {
            gp->n_tool_call_end_ids = -1; /* forced tool call */
        } else if (tools_arr && tools_arr->type == J_ARR && tools_arr->count > 0 &&
                   srv->sp.id_tool_end >= 0) {
            gp->tool_call_end_ids[0] = srv->sp.id_tool_end;
            gp->n_tool_call_end_ids  = 1;
        }
    }
}

static int preencode_hit(const qwen4_session *s, const int *ids, size_t len, uint64_t vis_hash) {
    return s->last_vis_hash == vis_hash && s->n_cached >= len &&
           memcmp(s->tokens, ids, len * sizeof(int)) == 0;
}

/* The Web UI sends n_predict:0 without all generation options. Do not
 * replace a conversation on a best-effort probe from a stale or other tab.
 * Explicit max_tokens:0 API calls can still switch branches. */
static int conflicting_probe(const qwen4_session *s, const jval *req, const int *ids,
                             size_t len, uint64_t vis_hash) {
    return jobj_int(req, "n_predict", -1) == 0 && !jobj_get(req, "max_tokens") &&
           !jobj_get(req, "max_completion_tokens") && s->n_cached &&
           (s->last_vis_hash != vis_hash ||
            memcmp(s->tokens, ids, (len < s->n_cached ? len : s->n_cached) * sizeof(int)) != 0);
}

static void handle_inference_request(server_ctx *srv, int client_fd,
                                     const char *body, size_t body_len, int is_chat) {
    jval *req = json_parse(body, body_len);
    if (!req || req->type != J_OBJ) {
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Request body must be a valid JSON object");
        return;
    }

    const int stream = jobj_bool(req, "stream", 0);
    const int timings_per_token = jobj_bool(req, "timings_per_token", 0);
    const char *rformat = jobj_str(req, "reasoning_format");
    const int raw_reasoning_inline = (rformat && strcmp(rformat, "none") == 0) ? 1 : 0;
    const jval *stream_opts = jobj_get(req, "stream_options");
    const int include_usage = (stream_opts && stream_opts->type == J_OBJ)
                            ? jobj_bool(stream_opts, "include_usage", 1) : 1;
    const char *req_model = jobj_str(req, "model");
    const char *model_name = (req_model && req_model[0]) ? req_model : srv->model_id;

    tok_vec prompt_tv = {0};
    tok_vec prior_asst_tv = {0};
    tok_vec same_turn_tv = {0};
    int starts_in_think = 0;
    qwen4_reasoning_reuse inferred_reuse = QWEN4_REASONING_REUSE_AUTO;
    qwen4_vis_span_t req_vis_spans[MAX_REQ_IMAGES];
    int req_n_vis = 0;
    uint64_t req_vis_hash = 0;

    pthread_mutex_lock(&srv->infer_lock);

    if (is_chat) {
        const char *vis_err = NULL;
        int enc_rc = encode_chat_prompt(srv, &srv->tokenizer, &srv->sp, srv->reply_cache,
                                        req, srv->default_effort,
                                        &prompt_tv, &prior_asst_tv, &same_turn_tv,
                                        &starts_in_think, &inferred_reuse,
                                        req_vis_spans, &req_n_vis, &req_vis_hash, &vis_err);
        if (enc_rc != 0 || prompt_tv.len == 0) {
            pthread_mutex_unlock(&srv->infer_lock);
            free(prompt_tv.ids);
            free(prior_asst_tv.ids);
            free(same_turn_tv.ids);
            jval_free(req);
            send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                              vis_err ? vis_err : "Invalid or empty 'messages' array");
            return;
        }
    } else {
        const char *prompt_str = jobj_str(req, "prompt");
        if (!prompt_str || !prompt_str[0] ||
            tv_push_text(&prompt_tv, &srv->tokenizer, prompt_str) != 0 ||
            prompt_tv.len == 0) {
            pthread_mutex_unlock(&srv->infer_lock);
            free(prompt_tv.ids);
            free(prior_asst_tv.ids);
            free(same_turn_tv.ids);
            jval_free(req);
            send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                              "Invalid or empty 'prompt' string");
            return;
        }
    }

    /* Background prefill skips the LM head. Poll for disconnects every 150 ms. */
    if (is_explicit_zero_predict(req)) {
        free(prior_asst_tv.ids);
        free(same_turn_tv.ids);
        prior_asst_tv.ids = NULL;
        same_turn_tv.ids = NULL;
        if (prompt_tv.len >= srv->session.capacity) {
            char err_msg[128];
            snprintf(err_msg, sizeof(err_msg),
                     "Prompt (%zu tokens) exceeds configured context window (%zu)",
                     prompt_tv.len, srv->session.capacity);
            pthread_mutex_unlock(&srv->infer_lock);
            free(prompt_tv.ids);
            jval_free(req);
            send_openai_error(client_fd, 400, "Bad Request", "exceed_context_size_error", err_msg);
            return;
        }
        if (is_chat && srv->has_chat && conflicting_probe(&srv->session, req, prompt_tv.ids,
                                                         prompt_tv.len, req_vis_hash)) {
            pthread_mutex_unlock(&srv->infer_lock);
            free(prompt_tv.ids);
            jval_free(req);
            send_openai_error(client_fd, 409, "Conflict", "cache_conflict",
                              "Background prefill would replace the current conversation");
            return;
        }
        qwen4_generate_result zres;
        memset(&zres, 0, sizeof(zres));
        if (!preencode_hit(&srv->session, prompt_tv.ids, prompt_tv.len, req_vis_hash)) {
            qwen4_generate_params zgp;
            qwen4_generate_params_default(&zgp, srv->tokenizer.eos_id);
            zgp.max_tokens = 0;
            zgp.enable_ngram = srv->enable_ngram;
            zgp.enable_mtp = srv->enable_mtp && srv->mtp_ready;
            zgp.mtp_draft_max = srv->mtp_draft_max;
            zgp.use_prefix_cache = 1;
            zgp.reasoning_reuse = inferred_reuse;
            int cfd_watch = client_fd;
            srv->is_processing = 1;
            int zrc = server_run_session_generate(srv, prompt_tv.ids, prompt_tv.len,
                                                  req_vis_spans, req_n_vis, req_vis_hash,
                                                  &zgp, NULL, 0, NULL, &cfd_watch, &zres);
            publish_stats(srv);
            srv->is_processing = 0;
            if (zrc != 0 || zres.stopped_callback) {
                pthread_mutex_unlock(&srv->infer_lock);
                free(prompt_tv.ids);
                jval_free(req);
                send_openai_error(client_fd, 500, "Internal Server Error", "server_error",
                                  zrc != 0 ? "Prompt prefill failed" : "Prompt prefill cancelled");
                return;
            }
        } else {
            zres.prompt_tokens = prompt_tv.len;
            zres.cached_tokens = prompt_tv.len;
            zres.evaluated_prompt_tokens = 0u;
        }
        uint64_t rseq = ++srv->req_seq;
        pthread_mutex_unlock(&srv->infer_lock);

        char req_id[64];
        snprintf(req_id, sizeof(req_id), "%s-%" PRIu64, is_chat ? "chatcmpl" : "cmpl", rseq);
        long now_ts = (long) time(NULL);

        if (stream) {
            jbuf fin;
            jbuf_init(&fin);
            jbuf_append_str(&fin,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n"
                "X-Accel-Buffering: no\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Headers: " QWEN4_CORS_ALLOW_HEADERS "\r\n"
                "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n\r\n");
            jbuf_printf(&fin, "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                        req_id, is_chat ? "chat.completion.chunk" : "text_completion", now_ts);
            jbuf_append_json_str(&fin, model_name);
            if (is_chat) {
                jbuf_append_str(&fin, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"length\"}]");
            } else {
                jbuf_append_str(&fin, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"length\"}]");
            }
            if (include_usage) append_usage_and_timings(&fin, &zres);
            jbuf_append_str(&fin, "}\n\ndata: [DONE]\n\n");
            if (fin.data && !fin.oom) (void) send_all(client_fd, fin.data, fin.len);
            else send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "buffer_error");
            jbuf_free(&fin);
        } else {
            jbuf resp;
            jbuf_init(&resp);
            jbuf_printf(&resp, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                        req_id, is_chat ? "chat.completion" : "text_completion", now_ts);
            jbuf_append_json_str(&resp, model_name);
            if (is_chat) {
                jbuf_append_str(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":\"length\"}]");
            } else {
                jbuf_append_str(&resp, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"length\"}]");
            }
            append_usage_and_timings(&resp, &zres);
            jbuf_append_str(&resp, "}");
            if (resp.data && !resp.oom) send_json_response(client_fd, 200, "OK", resp.data, resp.len);
            else send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "buffer_error");
            jbuf_free(&resp);
        }
        free(prompt_tv.ids);
        jval_free(req);
        return;
    }

    srv->is_processing = 1;

    qwen4_generate_params gp;
    srv->req_seq++;
    fill_sampling_params(srv, req, prompt_tv.len, is_chat, starts_in_think, &gp);
    if (is_chat && prior_asst_tv.ids && prior_asst_tv.len > 0 && gp.dry_multiplier > 1e-6f) {
        gp.prior_assistant_tokens   = prior_asst_tv.ids;
        gp.n_prior_assistant_tokens = prior_asst_tv.len;
    }
    if (is_chat && same_turn_tv.ids && same_turn_tv.len > 0 && gp.dry_multiplier > 1e-6f) {
        gp.same_turn_tokens   = same_turn_tv.ids;
        gp.n_same_turn_tokens = same_turn_tv.len;
    }
    if (gp.reasoning_reuse == QWEN4_REASONING_REUSE_AUTO && is_chat) {
        gp.reasoning_reuse = inferred_reuse;
    }

    if (prompt_tv.len >= srv->session.capacity ||
        prompt_tv.len + (size_t) gp.max_tokens > srv->session.capacity) {
        char err_msg[128];
        snprintf(err_msg, sizeof(err_msg),
                 "Prompt (%zu tokens) exceeds configured context window (%zu)",
                 prompt_tv.len, srv->session.capacity);
        srv->is_processing = 0;
        pthread_mutex_unlock(&srv->infer_lock);
        free(prompt_tv.ids);
        free(prior_asst_tv.ids);
        free(same_turn_tv.ids);
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "exceed_context_size_error", err_msg);
        return;
    }

    uint8_t *breakers = NULL;
    if (gp.dry_multiplier > 1e-6f) {
        int rc = dry_breaker_map(&srv->tokenizer, req, &breakers);
        if (rc) {
            srv->is_processing = 0;
            pthread_mutex_unlock(&srv->infer_lock);
            free(prompt_tv.ids); free(prior_asst_tv.ids); free(same_turn_tv.ids);
            jval_free(req);
            if (rc == -1) send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                                            "dry_sequence_breakers must be a list of single ASCII characters");
            else send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "breaker_map");
            return;
        }
        gp.dry_breakers = breakers;
        gp.dry_breaker_count = srv->tokenizer.count;
    }
    char req_id[64];
    snprintf(req_id, sizeof(req_id), "%s-%" PRIu64 "-%" PRIx64,
             is_chat ? "chatcmpl" : "cmpl", srv->req_seq, srv->start_ns);

    stream_gen_state st;
    memset(&st, 0, sizeof(st));
    pthread_mutex_init(&st.write_mu, NULL);
    st.write_mu_init        = 1;
    st.tok                  = &srv->tokenizer;
    st.sp                   = &srv->sp;
    st.sess                 = &srv->session;
    st.is_chat              = is_chat;
    const jval *request_tools = jobj_get(req, "tools");
    const char *tool_choice = jobj_str(req, "tool_choice");
    if (is_chat && request_tools && request_tools->type == J_ARR && request_tools->count > 0 &&
        (!tool_choice || strcmp(tool_choice, "none") != 0)) st.request_tools = request_tools;
    const jval *choice = jobj_get(req, "tool_choice");
    st.require_tool = is_chat && ((tool_choice && !strcmp(tool_choice, "required")) ||
                                  (choice && choice->type == J_OBJ));
    if (choice && choice->type == J_OBJ) {
        st.forced_tool = jobj_str(jobj_get(choice, "function"), "name");
        if (!st.forced_tool) st.request_tools = NULL;
    }
    st.stream               = stream;
    st.timings_per_token    = timings_per_token;
    st.raw_reasoning_inline = raw_reasoning_inline;
    st.client_fd            = client_fd;
    st.req_id               = req_id;
    st.model_name           = model_name;
    st.created_ts           = (long) time(NULL);
    st.started_thinking     = starts_in_think;
    st.in_think             = starts_in_think;
    parse_stop_sequences(req, &st);

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: close\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: " QWEN4_CORS_ALLOW_HEADERS "\r\n"
            "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n\r\n";
        if (st_send_locked(&st, sse_hdr, strlen(sse_hdr)) != 0) {
            srv->is_processing = 0;
            pthread_mutex_unlock(&srv->infer_lock);
            stream_gen_state_cleanup(&st);
            free(breakers);
            free(prompt_tv.ids);
            free(prior_asst_tv.ids);
            free(same_turn_tv.ids);
            jval_free(req);
            return;
        }
    }

    srv->session.end_think_id = srv->sp.id_think_end;
    srv->session.on_prefill_progress = stream ? on_server_prefill_progress : NULL;
    srv->session.prefill_cb_user = stream ? &st : NULL;
    pthread_mutex_lock(&srv->exec_mu);
    __atomic_store_n(&srv->session.force_end_think, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&srv->session.cancel_requested, 0, __ATOMIC_SEQ_CST);
    snprintf(srv->active_req_id, sizeof(srv->active_req_id), "%s", req_id);
    pthread_mutex_unlock(&srv->exec_mu);
    if (stream && is_chat) (void) sse_send_chat_delta(&st, NULL, NULL, 0);
    qwen4_generate_result gres = {0};
    int *gen_ids = malloc((size_t) gp.max_tokens * sizeof(int));
    int gen_rc = gen_ids ? server_run_session_generate(srv, prompt_tv.ids, prompt_tv.len,
                                                       req_vis_spans, req_n_vis, req_vis_hash,
                                                       &gp, gen_ids, gp.max_tokens,
                                                       on_server_token, &st, &gres) : -1;
    free(prior_asst_tv.ids);
    free(same_turn_tv.ids);
    prior_asst_tv.ids = NULL;
    same_turn_tv.ids = NULL;
    free(breakers);
    /* Close the cancellation window before publishing any deferred tools. */
    pthread_mutex_lock(&srv->exec_mu);
    int cancelled = __atomic_load_n(&srv->session.cancel_requested, __ATOMIC_ACQUIRE);
    srv->active_req_id[0] = '\0';
    pthread_mutex_unlock(&srv->exec_mu);
    st.in_generation = 0;
    st.sess = NULL;
    if (!gen_rc && !cancelled) finish_chat_tools(&st, &gres);
    const termination term = classify_termination(&st, &gres, gen_rc, cancelled);
    const char *finish_reason = term.finish;
    if (finish_reason && !strcmp(finish_reason, "length")) seal_partial_buffers(&st);
    if (finish_reason && is_chat && gres.generated_tokens > 0) srv->has_chat = 1;
    if (finish_reason && is_chat && gres.stopped_eos && !cancelled && !gres.stopped_loop &&
        !gres.stopped_callback && !st.in_tool && !st.in_think && !st.hit_stop_seq &&
        !st.tools_from_text && !raw_reasoning_inline && !jobj_bool(req, "continue_final_message", 0)) {
        record_reply_cache(srv, starts_in_think, &st,
                           st.content_buf.data ? st.content_buf.data : "", st.content_buf.len,
                           st.reasoning_buf.data ? st.reasoning_buf.data : "", st.reasoning_buf.len,
                           gen_ids, gres.generated_tokens, gres.stopped_eos);
    }
    free(gen_ids);
    srv->session.on_prefill_progress = NULL;
    srv->session.prefill_cb_user     = NULL;
    publish_stats(srv);
    srv->is_processing = 0;
    pthread_mutex_unlock(&srv->infer_lock);
    if (!finish_reason) {
        send_generation_error(&st, term.cause);
    } else if (stream) {
        (void) flush_reasoning(&st, 1);
        (void) flush_safe_content(&st, 1);
        jbuf fin;
        jbuf_init(&fin);
        jbuf_printf(&fin,
                    "data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    req_id, is_chat ? "chat.completion.chunk" : "text_completion",
                    st.created_ts);
        jbuf_append_json_str(&fin, model_name);
        if (is_chat) {
            jbuf_printf(&fin, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]",
                        finish_reason);
        } else {
            jbuf_printf(&fin, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]",
                        finish_reason);
        }
        if (include_usage) append_usage_and_timings(&fin, &gres);
        jbuf_append_str(&fin, "}\n\ndata: [DONE]\n\n");
        if (fin.data && !fin.oom) (void) st_send_locked(&st, fin.data, fin.len);
        else send_generation_error(&st, "buffer_error");
        jbuf_free(&fin);
    } else {
        jbuf resp;
        jbuf_init(&resp);
        jbuf_printf(&resp,
                    "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":",
                    req_id, is_chat ? "chat.completion" : "text_completion", st.created_ts);
        jbuf_append_json_str(&resp, model_name);
        jbuf_append_str(&resp, ",\"choices\":[{\"index\":0,");
        if (is_chat) {
            jbuf_append_str(&resp, "\"message\":{\"role\":\"assistant\",\"content\":");
            if (st.n_tools > 0 && st.content_buf.len == 0) {
                jbuf_append_str(&resp, "null");
            } else {
                jbuf_append_json_str_n(&resp,
                                       st.content_buf.data ? st.content_buf.data : "",
                                       st.content_buf.len);
            }
            if (st.reasoning_buf.len > 0 && st.reasoning_buf.data) {
                jbuf_append_str(&resp, ",\"reasoning_content\":");
                jbuf_append_json_str_n(&resp, st.reasoning_buf.data, st.reasoning_buf.len);
            }
            if (st.n_tools > 0) {
                jbuf_append_str(&resp, ",\"tool_calls\":[");
                for (int i = 0; i < st.n_tools; i++) {
                    if (i > 0) jbuf_append_str(&resp, ",");
                    jbuf_printf(&resp, "{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":",
                                req_id, i);
                    jbuf_append_json_str(&resp, st.tools[i].name);
                    jbuf_append_str(&resp, ",\"arguments\":");
                    jbuf_append_json_str(&resp, st.tools[i].arguments_json);
                    jbuf_append_str(&resp, "}}");
                }
                jbuf_append_str(&resp, "]");
            }
            jbuf_printf(&resp, "},\"finish_reason\":\"%s\"}]", finish_reason);
        } else {
            jbuf_append_str(&resp, "\"text\":");
            jbuf_append_json_str_n(&resp,
                                   st.content_buf.data ? st.content_buf.data : "",
                                   st.content_buf.len);
            jbuf_printf(&resp, ",\"finish_reason\":\"%s\"}]", finish_reason);
        }
        append_usage_and_timings(&resp, &gres);
        jbuf_append_str(&resp, "}");
        if (resp.data && !resp.oom) send_json_response(client_fd, 200, "OK", resp.data, resp.len);
        else send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "buffer_error");
        jbuf_free(&resp);
    }

    const double pred_tps = gres.decode_ms > 0.0 && gres.decode_tokens > 0
                          ? (double) gres.decode_tokens * 1000.0 / gres.decode_ms : 0.0;
    fprintf(stderr,
            "[engine_server] %s prompt=%zu (cached=%zu, eval=%zu in %.1f ms) gen=%d (%.2f tok/s) "
            "passes=%" PRIu64 " ngram=%" PRIu64 "/%" PRIu64 " mtp=%" PRIu64 "/%" PRIu64 " engram=%" PRIu64
            " think_loops=%" PRIu64 " output_loop=%d finish=%s cause=%s max_tokens=%d"
            " limit_source=%s thinking_budget=%d started_thinking=%d in_think=%d eos_redirect=%d tools=%d"
            " same_turn_penalty_tokens=%zu prior_penalty_tokens=%zu"
            " stream=%d send_failed=%d prefill_tps=%.2f decode_ms=%.1f tool_issue=%s"
            " prefix_common=%zu tool_recovery=%s open_call=%d pending_calls=%d call_bytes=%zu"
            " cancel_source=%s continue=%d dry=%.3g repeat=%.3g presence=%.3g frequency=%.3g head=%s\n",
            req_id, gres.prompt_tokens, gres.cached_tokens, gres.evaluated_prompt_tokens,
            gres.prefill_ms, gres.generated_tokens, pred_tps, gres.target_passes,
            gres.ngram_accepted, gres.ngram_offered, gres.mtp_accepted, gres.mtp_offered,
            gres.engram_hits_delta, gres.think_loop_breaks, gres.stopped_loop,
            finish_reason ? finish_reason : "error", term.cause, gp.max_tokens,
            prompt_tv.len + (size_t)gp.max_tokens == srv->session.capacity ? "context" : "request",
            gp.thinking_budget,
            starts_in_think, st.in_think, gres.reasoning_eos_redirected, st.n_tools,
            gp.n_same_turn_tokens, gp.n_prior_assistant_tokens, stream,
            __atomic_load_n(&st.send_failed, __ATOMIC_ACQUIRE),
            gres.prefill_ms > 0 ? 1000.0 * gres.evaluated_prompt_tokens / gres.prefill_ms : 0.0,
            gres.decode_ms, st.tool_issue ? st.tool_issue : "none", gres.prefix_common_tokens,
            st.tool_recovery ? st.tool_recovery : "none", st.in_tool, st.n_pending, st.tool_cur_xml.len,
            cancelled == STOP_COMPLETION ? "completion" : cancelled == STOP_PEER ? "peer" :
            cancelled == STOP_WRITE ? "write" : "none", jobj_bool(req, "continue_final_message", 0),
            gp.dry_multiplier, gp.repeat_penalty, gp.presence_penalty, gp.frequency_penalty,
            srv->engine.output_q2h ? "compact" : "full");

    stream_gen_state_cleanup(&st);
    free(prompt_tv.ids);
    jval_free(req);
}

static void handle_models(const server_ctx *srv, int client_fd) {
    jbuf b;
    jbuf_init(&b);
    long now = (long) time(NULL);
    const int has_vis = server_vision_enabled(srv);
    const int has_mtp = (srv->enable_mtp && srv->mtp_ready);
    const char *sidecars = (has_mtp && has_vis) ? "[\"mtp\",\"mmproj\"]"
                         : (has_mtp ? "[\"mtp\"]" : (has_vis ? "[\"mmproj\"]" : "[]"));
    const char *caps = has_vis
        ? "[\"completion\",\"tools\",\"thinking\",\"vision\"]"
        : "[\"completion\",\"tools\",\"thinking\"]";
    const char *in_mods = has_vis ? "[\"text\",\"image\"]" : "[\"text\"]";
    jbuf_append_str(&b, "{\"models\":[{\"name\":");
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_append_str(&b, ",\"model\":");
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_printf(&b,
        ",\"modified_at\":\"\",\"size\":27864673920,\"digest\":\"\",\"type\":\"model\","
        "\"description\":\"Qwen4-35B-A3B Zhouyi Dedicated Engine (Q2_K + Q8_0 MTP + Ranked N-Gram)\","
        "\"tags\":[\"zhouyi\",\"mtp\",\"ranked-ngram\"],\"capabilities\":%s,"
        "\"parameters\":\"35B-A3B\",\"details\":{\"parent_model\":\"\",\"format\":\"gguf\","
        "\"family\":\"qwen4exp\",\"families\":[\"qwen4exp\"],\"parameter_size\":\"35B-A3B\","
        "\"quantization_level\":\"Q2_K\"}}],\"object\":\"list\",\"data\":[{\"id\":",
        caps);
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_append_str(&b, ",\"name\":");
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_append_str(&b, ",\"aliases\":[");
    jbuf_append_json_str(&b, srv->model_id);
    if (strcmp(srv->model_id, "qwen4-35b-a3b-q2_k") != 0) {
        jbuf_append_str(&b, ",\"qwen4-35b-a3b-q2_k\"");
    }
    jbuf_printf(&b,
        "],\"tags\":[\"zhouyi\",\"mtp\",\"ranked-ngram\"],\"object\":\"model\","
        "\"owned_by\":\"zhouyi-engine\",\"created\":%ld,\"in_cache\":true,\"path\":",
        now);
    jbuf_append_json_str(&b, srv->model_path_primary ? srv->model_path_primary : "");
    jbuf_printf(&b,
        ",\"status\":{\"value\":\"loaded\"},\"context_length\":%zu,\"sidecars\":%s,"
        "\"architecture\":{\"input_modalities\":%s,\"output_modalities\":[\"text\"]},"
        "\"meta\":{\"vocab_type\":2,\"n_vocab\":%d,\"n_ctx\":%zu,\"n_ctx_train\":1048576,"
        "\"n_embd\":%d,\"n_params\":35000000000,\"size\":27864673920,\"ftype\":\"Q2_K + Q8_0 MTP\"}}]}",
        srv->session.capacity, sidecars, in_mods, QWEN4_VOCAB_SIZE, srv->session.capacity, QWEN4_N_EMBD);
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
}

static void handle_props(const server_ctx *srv, int client_fd) {
    const int spec_on = srv->enable_ngram || (srv->enable_mtp && srv->mtp_ready);
    const int spec_max = srv->enable_ngram ? (int) srv->ngram_cfg.size_mgram
                       : ((srv->enable_mtp && srv->mtp_ready) ? srv->mtp_draft_max : 0);
    jbuf b;
    jbuf_init(&b);
    jbuf_printf(&b,
        "{\"default_generation_settings\":{\"id\":0,\"id_task\":0,\"n_ctx\":%zu,"
        "\"speculative\":%s,\"is_processing\":%s,"
        "\"params\":{\"n_predict\":%d,\"max_tokens\":%d,\"seed\":4294967295,"
        "\"temperature\":0.6,\"dynatemp_range\":0.0,\"dynatemp_exponent\":1.0,"
        "\"top_k\":20,\"top_p\":0.95,\"min_p\":0.0,\"top_n_sigma\":-1.0,"
        "\"xtc_probability\":0.0,\"xtc_threshold\":0.1,\"typ_p\":1.0,\"typical_p\":1.0,"
        "\"repeat_last_n\":256,\"repeat_penalty\":1.0,\"presence_penalty\":%.3f,"
        "\"frequency_penalty\":0.0,\"dry_multiplier\":%.2f,\"dry_base\":1.75,"
        "\"dry_allowed_length\":2,\"dry_penalty_last_n\":2048,"
        "\"dry_sequence_breakers\":[\"\\n\",\":\",\"\\\"\",\"*\"],"
        "\"mirostat\":0,\"mirostat_tau\":5.0,\"mirostat_eta\":0.1,"
        "\"stop\":[],\"n_keep\":0,\"n_discard\":0,\"ignore_eos\":false,\"stream\":true,"
        "\"logit_bias\":[],\"n_probs\":0,\"min_keep\":0,\"grammar\":\"\",\"grammar_lazy\":false,"
        "\"grammar_triggers\":[],\"preserved_tokens\":[],\"chat_format\":\"Content-only\","
        "\"reasoning_format\":\"deepseek\",\"reasoning_in_content\":false,"
        "\"generation_prompt\":\"\",\"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"],"
        "\"backend_sampling\":true,\"speculative.n_max\":%d,\"speculative.n_min\":1,"
        "\"speculative.p_min\":0.0,\"timings_per_token\":true,\"post_sampling_probs\":false,\"lora\":[]},"
        "\"prompt\":\"\",\"next_token\":{\"has_next_token\":false,\"has_new_line\":false,"
        "\"n_remain\":0,\"n_decoded\":0,\"stopping_word\":\"\"}},"
        "\"total_slots\":1,\"role\":\"model\",\"model_alias\":",
        srv->session.capacity,
        spec_on ? "true" : "false",
        srv->is_processing ? "true" : "false",
        CHAT_REPLY_DEFAULT, CHAT_REPLY_DEFAULT,
        (double) srv->default_presence_pen, (double) srv->default_dry_mult,
        spec_max);
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_append_str(&b, ",\"model_ftype\":\"Q2_K - Medium\",\"model_path\":");
    jbuf_append_json_str(&b, srv->model_path_primary ? srv->model_path_primary : "");
    #define QWEN4_WEBUI_SPEED_JSON \
        "{\"preEncodeConversation\":true,\"excludeReasoningFromContext\":false," \
        "\"backend_sampling\":true,\"titleGenerationUseFirstLine\":true," \
        "\"titleGenerationUseLLM\":false,\"maxImageMPixels\":1," \
        "\"liveMarkdownPreview\":false,\"showMessageStats\":true," \
        "\"alwaysShowMessageStats\":true,\"showAgenticTurnStats\":true}"
    jbuf_printf(&b,
        ",\"modalities\":{\"vision\":%s,\"audio\":false,\"video\":false},"
        "\"endpoint_slots\":true,\"endpoint_props\":true,\"endpoint_metrics\":false,"
        "\"ui\":true,\"ui_settings\":" QWEN4_WEBUI_SPEED_JSON
        ",\"webui_settings\":" QWEN4_WEBUI_SPEED_JSON ",\"cors_proxy_enabled\":false,"
        "\"ui_agent\":",
        server_vision_enabled(srv) ? "true" : "false");
    #undef QWEN4_WEBUI_SPEED_JSON
    jbuf_append_str(&b, srv->ui_agent ? "true" : "false");
    jbuf_append_str(&b, ",\"chat_template\":");
    if (srv->chat_template_str && srv->chat_template_len > 0) {
        jbuf_append_json_str_n(&b, srv->chat_template_str, (size_t) srv->chat_template_len);
    } else {
        jbuf_append_json_str(&b, "");
    }
    jbuf_append_str(&b,
        ",\"chat_template_caps\":{\"reasoning_effort_levels\":[\"low\",\"high\",\"xhigh\"],"
        "\"reasoning_effort_rejected\":[\"minimal\",\"medium\",\"max\"],"
        "\"supports_object_arguments\":true,\"supports_parallel_tool_calls\":true,"
        "\"supports_preserve_reasoning\":true,\"supports_reasoning_effort\":true,"
        "\"supports_string_content\":true,\"supports_system_role\":true,"
        "\"supports_tool_calls\":true,\"supports_tools\":true,\"supports_typed_content\":true},"
        "\"bos_token\":\"\",\"eos_token\":\"<|im_end|>\",\"build_info\":\"zhouyi-engine-qwen4-c\","
        "\"is_sleeping\":false}");
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
}

static void handle_tokenize(const server_ctx *srv, int client_fd, const char *body, size_t body_len) {
    jval *req = json_parse(body, body_len);
    const char *content = req ? jobj_str(req, "content") : NULL;
    if (!content) {
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error", "Missing 'content'");
        return;
    }
    tok_vec tv = {0};
    if (tv_push_text(&tv, &srv->tokenizer, content) != 0) {
        free(tv.ids); jval_free(req);
        send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "Tokenization failed");
        return;
    }
    jbuf b;
    jbuf_init(&b);
    jbuf_append_str(&b, "{\"tokens\":[");
    for (size_t i = 0; i < tv.len; i++) {
        if (i > 0) jbuf_append_str(&b, ",");
        jbuf_printf(&b, "%d", tv.ids[i]);
    }
    jbuf_append_str(&b, "]}");
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
    free(tv.ids);
    jval_free(req);
}

static void handle_detokenize(const server_ctx *srv, int client_fd, const char *body, size_t body_len) {
    jval *req = json_parse(body, body_len);
    const jval *arr = req ? jobj_get(req, "tokens") : NULL;
    if (!arr || arr->type != J_ARR) {
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error", "Missing 'tokens' array");
        return;
    }
    int *ids = arr->count > 0 ? malloc(arr->count * sizeof(int)) : NULL;
    if (arr->count && !ids) {
        jval_free(req);
        send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "Detokenize failed");
        return;
    }
    size_t out_cap = 1;
    for (size_t i = 0; i < arr->count; i++) {
        int id = json_token_id(arr->items[i], srv->tokenizer.count);
        if (id < 0 || srv->tokenizer.lengths[id] > SIZE_MAX - out_cap) {
            free(ids); jval_free(req);
            send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error", "Token ID out of range");
            return;
        }
        ids[i] = id;
        out_cap += srv->tokenizer.lengths[id];
    }
    char *text = malloc(out_cap);
    size_t text_n = 0;
    if (!text || (arr->count > 0 &&
        tokenizer_decode(&srv->tokenizer, ids, arr->count, text, out_cap, &text_n) != 0)) {
        free(text); free(ids); jval_free(req);
        send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "Detokenize failed");
        return;
    }
    jbuf b;
    jbuf_init(&b);
    jbuf_append_str(&b, "{\"content\":");
    jbuf_append_json_str_n(&b, text, text_n);
    jbuf_append_str(&b, "}");
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
    free(text);
    free(ids);
    jval_free(req);
}

static void handle_health(server_ctx *srv, int client_fd) {
    const server_stats m = read_stats(srv);
    jbuf b;
    jbuf_init(&b);
    jbuf_append_str(&b, "{\"status\":\"ok\",\"model\":");
    jbuf_append_json_str(&b, srv->model_id);
    jbuf_printf(&b,
                ",\"webui\":%s,\"mtp_ready\":%s,\"ngram_enabled\":%s,\"ngram_rank\":%s,"
                "\"ngram_adaptive\":%s,\"npu_prefill\":%s,\"npu_dense_jobs\":%" PRIu64 ","
                "\"npu_moe_jobs\":%" PRIu64 ",\"npu_routed_rows\":%" PRIu64 ","
                "\"gpu_gdn_jobs\":%" PRIu64 ",\"gpu_sparse_jobs\":%" PRIu64 ","
                "\"cached_tokens\":%zu,\"engram_hits\":%" PRIu64 ",\"engram_misses\":%" PRIu64 "}",
                srv->webui_enabled ? "true" : "false",
                (srv->enable_mtp && srv->mtp_ready) ? "true" : "false",
                srv->enable_ngram ? "true" : "false",
                srv->ngram_cfg.rank ? "true" : "false",
                srv->ngram_cfg.adaptive ? "true" : "false",
                srv->npu_ready ? "true" : "false",
                m.dense_jobs, m.moe_jobs, m.routed_rows, gpu_gdn_jobs(), gpu_sparse_jobs(),
                m.cached, m.engram_hits, m.engram_misses);
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
}

static void handle_slots(server_ctx *srv, int client_fd) {
    const server_stats m = read_stats(srv);
    const int spec_on = srv->enable_ngram || (srv->enable_mtp && srv->mtp_ready);
    const int spec_max = srv->enable_ngram ? (int) srv->ngram_cfg.size_mgram : srv->mtp_draft_max;
    jbuf b;
    jbuf_init(&b);
    jbuf_printf(&b,
                "[{\"id\":0,\"id_task\":%" PRIu64 ",\"n_ctx\":%zu,\"is_processing\":%s,\"speculative\":%s,"
                "\"params\":{\"n_predict\":%d,\"max_tokens\":%d,\"seed\":4294967295,"
                "\"temperature\":0.6,\"dynatemp_range\":0.0,\"dynatemp_exponent\":1.0,"
                "\"top_k\":20,\"top_p\":0.95,\"min_p\":0.0,\"top_n_sigma\":-1.0,"
                "\"xtc_probability\":0.0,\"xtc_threshold\":0.1,\"typical_p\":1.0,"
                "\"repeat_last_n\":64,\"repeat_penalty\":1.0,\"presence_penalty\":0.0,"
                "\"frequency_penalty\":0.0,\"dry_multiplier\":0.0,\"dry_base\":1.75,"
                "\"dry_allowed_length\":2,\"dry_penalty_last_n\":64,"
                "\"mirostat\":0,\"mirostat_tau\":5.0,\"mirostat_eta\":0.1,"
                "\"n_keep\":0,\"n_discard\":0,\"ignore_eos\":false,\"stream\":true,"
                "\"n_probs\":0,\"min_keep\":0,\"chat_format\":\"Content-only\","
                "\"reasoning_format\":\"deepseek\",\"reasoning_in_content\":false,"
                "\"generation_prompt\":\"\",\"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"],"
                "\"backend_sampling\":false,\"speculative.n_max\":%d,\"speculative.n_min\":1,"
                "\"speculative.p_min\":0.0,\"timings_per_token\":true,\"post_sampling_probs\":false,\"lora\":[]},"
                "\"next_token\":{\"has_next_token\":false,\"has_new_line\":false,\"n_remain\":0,\"n_decoded\":0},"
                "\"cached_tokens\":%zu,\"valid_checkpoints\":%d,"
                "\"spec_config\":{\"ngram\":%s,\"ngram_size_n\":%u,\"ngram_size_m\":%u,"
                "\"ngram_adaptive\":%s,\"ngram_rank\":%s,\"mtp\":%s,\"mtp_draft_max\":%d},"
                "\"totals\":{\"requests\":%" PRIu64 ",\"prompt_tokens\":%" PRIu64 ","
                "\"cached_prompt_tokens\":%" PRIu64 ",\"generated_tokens\":%" PRIu64 ","
                "\"ngram_offered\":%" PRIu64 ",\"ngram_accepted\":%" PRIu64 ","
                "\"mtp_offered\":%" PRIu64 ",\"mtp_accepted\":%" PRIu64 ","
                "\"engram_hits\":%" PRIu64 ",\"engram_misses\":%" PRIu64 ","
                "\"npu_dense_jobs\":%" PRIu64 ",\"npu_moe_jobs\":%" PRIu64 ",\"npu_routed_rows\":%" PRIu64 ","
                "\"expert_cache_hits\":%" PRIu64 ",\"expert_cache_misses\":%" PRIu64 "}}]",
                srv->req_seq, srv->session.capacity,
                srv->is_processing ? "true" : "false",
                spec_on ? "true" : "false",
                CHAT_REPLY_DEFAULT, CHAT_REPLY_DEFAULT, spec_max,
                m.cached, m.checkpoints,
                srv->enable_ngram ? "true" : "false",
                srv->ngram_cfg.size_ngram, srv->ngram_cfg.size_mgram,
                srv->ngram_cfg.adaptive ? "true" : "false",
                srv->ngram_cfg.rank ? "true" : "false",
                (srv->enable_mtp && srv->mtp_ready) ? "true" : "false",
                srv->mtp_draft_max,
                m.requests, m.prompt, m.reused, m.generated,
                m.ngram_offered, m.ngram_accepted, m.mtp_offered, m.mtp_accepted,
                m.engram_hits, m.engram_misses,
                m.dense_jobs, m.moe_jobs, m.routed_rows,
                m.expert_hits, m.expert_misses);
    if (b.data) send_json_response(client_fd, 200, "OK", b.data, b.len);
    jbuf_free(&b);
}

static const char *find_header_ci(const char *headers, size_t hlen, const char *name) {
    size_t nlen = strlen(name);
    const char *p = headers;
    const char *end = headers + hlen;
    while (p < end) {
        const char *eol = memmem(p, (size_t) (end - p), "\r\n", 2);
        if (!eol) break;
        if ((size_t) (eol - p) > nlen + 1u && p[nlen] == ':' &&
            strncasecmp(p, name, nlen) == 0) {
            const char *v = p + nlen + 1u;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            return v;
        }
        p = eol + 2;
    }
    return NULL;
}

static int header_line_contains(const char *val, const char *needle) {
    if (!val || !needle) return 0;
    const char *eol = strstr(val, "\r\n");
    size_t len = eol ? (size_t) (eol - val) : strlen(val);
    size_t nlen = strlen(needle);
    for (size_t i = 0; i + nlen <= len; i++) {
        if (strncasecmp(val + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

static const char *webui_mime_type(const char *rel) {
    const char *dot = strrchr(rel, '.');
    if (!dot) return "application/octet-stream";
    if (strcmp(dot, ".html") == 0) return "text/html; charset=utf-8";
    if (strcmp(dot, ".js") == 0 || strcmp(dot, ".mjs") == 0) return "application/javascript; charset=utf-8";
    if (strcmp(dot, ".css") == 0) return "text/css; charset=utf-8";
    if (strcmp(dot, ".json") == 0) return "application/json; charset=utf-8";
    if (strcmp(dot, ".webmanifest") == 0) return "application/manifest+json";
    if (strcmp(dot, ".svg") == 0) return "image/svg+xml";
    if (strcmp(dot, ".png") == 0) return "image/png";
    if (strcmp(dot, ".ico") == 0) return "image/x-icon";
    if (strcmp(dot, ".woff2") == 0) return "font/woff2";
    if (strcmp(dot, ".wasm") == 0) return "application/wasm";
    if (strcmp(dot, ".txt") == 0 || strcmp(dot, ".md") == 0) return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

static int path_is_safe_rel(const char *rel) {
    if (!rel || !rel[0] || rel[0] == '/' || rel[0] == '.') return 0;
    if (strncmp(rel, "_gzip/", 6) == 0 || strcmp(rel, "_gzip") == 0) return 0;
    if (strstr(rel, "..") != NULL || strchr(rel, '\\') != NULL) return 0;
    for (const unsigned char *p = (const unsigned char *) rel; *p; p++) {
        if (*p < 0x20u) return 0;
    }
    return 1;
}

static int is_spa_route(const char *path, int accepts_html) {
    if (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0) return 1;
    if (strcmp(path, "/chat") == 0 || strncmp(path, "/chat/", 6) == 0) return 1;
    if (strcmp(path, "/settings") == 0 || strncmp(path, "/settings/", 10) == 0) return 1;
    if (strcmp(path, "/search") == 0 || strncmp(path, "/search/", 8) == 0) return 1;
    if (strcmp(path, "/mcp-servers") == 0 || strncmp(path, "/mcp-servers/", 13) == 0) return 1;
    if (accepts_html && strcmp(path, "/models") == 0) return 1;
    return 0;
}

/* Returns 1 if handled (200, 304, etc.), 0 if asset does not exist. */
static int try_serve_webui(const server_ctx *srv, int client_fd,
                           const char *method, const char *path,
                           const char *hdr_buf, size_t hdr_len) {
    if (!srv->webui_enabled || !srv->webui_dir[0]) return 0;
    const int is_head = (strcmp(method, "HEAD") == 0);
    if (!is_head && strcmp(method, "GET") != 0) return 0;

    const char *accept_hdr = find_header_ci(hdr_buf, hdr_len, "Accept");
    const int accepts_html = header_line_contains(accept_hdr, "text/html");
    const char *rel = NULL;
    int isolation = 0;

    if (is_spa_route(path, accepts_html)) {
        rel = "index.html";
        isolation = 1;
    } else if (path[0] == '/' && path_is_safe_rel(path + 1)) {
        rel = path + 1;
    } else {
        return 0;
    }

    char raw_path[PATH_MAX];
    char gz_path[PATH_MAX];
    if (snprintf(raw_path, sizeof(raw_path), "%s/%s", srv->webui_dir, rel) >= (int) sizeof(raw_path))
        return 0;

    struct stat st_raw;
    if (stat(raw_path, &st_raw) != 0 || !S_ISREG(st_raw.st_mode)) return 0;

    const int inject_speed_html  = (strcmp(rel, "index.html") == 0);
    const int patch_sw_version   = (strcmp(rel, "service-worker.js") == 0);
    const int custom_fav_light   = (strcmp(rel, "favicon.svg") == 0);
    const int custom_fav_dark    = (strcmp(rel, "favicon-dark.svg") == 0);
    const int is_dynamic_asset   = (inject_speed_html || patch_sw_version || custom_fav_light || custom_fav_dark);
    const char *enc_hdr = find_header_ci(hdr_buf, hdr_len, "Accept-Encoding");
    const int allow_gzip = (!is_dynamic_asset && header_line_contains(enc_hdr, "gzip"));
    int use_gz = 0;
    struct stat st_send = st_raw;
    const char *send_path = raw_path;

    if (allow_gzip &&
        snprintf(gz_path, sizeof(gz_path), "%s/_gzip/%s", srv->webui_dir, rel) < (int) sizeof(gz_path)) {
        struct stat st_gz;
        if (stat(gz_path, &st_gz) == 0 && S_ISREG(st_gz.st_mode)) {
            use_gz = 1;
            st_send = st_gz;
            send_path = gz_path;
        }
    }

    char etag[96];
    snprintf(etag, sizeof(etag), "W/\"%lx-%lx%s%s\"",
             (unsigned long) st_raw.st_mtime, (unsigned long) st_raw.st_size,
             use_gz ? "-gz" : "",
             is_dynamic_asset ? "-q4logo3" : "");

    const char *inm = find_header_ci(hdr_buf, hdr_len, "If-None-Match");
    const int immutable = (strncmp(rel, "_app/immutable/", 15) == 0);
    const char *cache_ctl = immutable ? "public, max-age=31536000, immutable" : "no-cache";

    if (inm && header_line_contains(inm, etag)) {
        jbuf h304;
        jbuf_init(&h304);
        jbuf_printf(&h304,
                    "HTTP/1.1 304 Not Modified\r\n"
                    "ETag: %s\r\n"
                    "Cache-Control: %s\r\n"
                    "Connection: close\r\n\r\n",
                    etag, cache_ctl);
        if (h304.data) (void) send_all(client_fd, h304.data, h304.len);
        jbuf_free(&h304);
        return 1;
    }

    /* Serve light/dark-aware Faceted Tensor Q-Core SVG favicons directly from memory
     * while leaving on-disk `webui/` untouched (`make check-webui` SHA-256s stay intact!). */
    if (custom_fav_light || custom_fav_dark) {
        static const char k_fav_light_svg[] =
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"512\" height=\"512\" viewBox=\"0 0 64 64\" fill=\"none\">"
            "<style>"
            ".c{fill:#4F46E5}.p{fill:#141417}.w{fill:#3F3F46}.r{fill:#0284C7}"
            "@media(prefers-color-scheme:dark){.c{fill:#818CF8}.p{fill:#F4F4F5}.w{fill:#A1A1AA}.r{fill:#38BDF8}}"
            "</style>"
            "<path class=\"c\" fill-rule=\"evenodd\" clip-rule=\"evenodd\" d=\"M32 5.6L55.2 19L32 32.4L8.8 19ZM32 14L42.4 20L32 26L21.6 20Z\"/>"
            "<path class=\"p\" d=\"M7.2 22.8L29.8 35.8V58.6L7.2 45.6Z\"/>"
            "<path class=\"w\" d=\"M34.2 35.8L56.8 22.8V34.8L34.2 47.8Z\"/>"
            "<path class=\"r\" d=\"M36.5 51L45.5 45.8L59.5 53.9L50.5 59.1Z\"/>"
            "</svg>\n";
        static const char k_fav_dark_svg[] =
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"512\" height=\"512\" viewBox=\"0 0 64 64\" fill=\"none\">"
            "<path fill=\"#818CF8\" fill-rule=\"evenodd\" clip-rule=\"evenodd\" d=\"M32 5.6L55.2 19L32 32.4L8.8 19ZM32 14L42.4 20L32 26L21.6 20Z\"/>"
            "<path fill=\"#F4F4F5\" d=\"M7.2 22.8L29.8 35.8V58.6L7.2 45.6Z\"/>"
            "<path fill=\"#A1A1AA\" d=\"M34.2 35.8L56.8 22.8V34.8L34.2 47.8Z\"/>"
            "<path fill=\"#38BDF8\" d=\"M36.5 51L45.5 45.8L59.5 53.9L50.5 59.1Z\"/>"
            "</svg>\n";
        const char *svg_body = custom_fav_dark ? k_fav_dark_svg : k_fav_light_svg;
        const size_t svg_len = strlen(svg_body);
        jbuf hdr;
        jbuf_init(&hdr);
        jbuf_printf(&hdr,
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: image/svg+xml\r\n"
                    "Content-Length: %zu\r\n"
                    "ETag: %s\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n",
                    svg_len, etag);
        if (hdr.data && send_all(client_fd, hdr.data, hdr.len) == 0 && !is_head) {
            (void) send_all(client_fd, svg_body, svg_len);
        }
        jbuf_free(&hdr);
        return 1;
    }

    int fd = open(send_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;

    /* For `index.html` and `service-worker.js`, serve the in-memory speed-profile + Qwen4 SVG brand
     * bootstrap without modifying the SHA-256-verified files on disk (`make check-webui` stays intact!). */
    if ((inject_speed_html || patch_sw_version) && st_send.st_size > 0 && st_send.st_size < (1 << 20)) {
        size_t fsz = (size_t) st_send.st_size;
        char *raw = malloc(fsz + 1u);
        if (raw) {
            size_t got = 0;
            while (got < fsz) {
                ssize_t nr = read(fd, raw + got, fsz - got);
                if (nr < 0) { if (errno == EINTR) continue; break; }
                if (nr == 0) break;
                got += (size_t) nr;
            }
            close(fd);
            if (got == fsz) {
                raw[fsz] = '\0';
                jbuf dyn;
                jbuf_init(&dyn);
                if (inject_speed_html) {
                    static const char k_early_head_boot[] =
                        "<style>"
                        "html{background-color:oklch(98.8% 0 0)}"
                        "@media(prefers-color-scheme:dark){html:not([data-q4-light]){background-color:oklch(16% 0 0);color-scheme:dark}}"
                        "html.dark,html.dark body{background-color:oklch(16% 0 0);color-scheme:dark}"
                        ":root{--q4-crown:#4F46E5;--q4-pillar:#141417;--q4-wing:#3F3F46;--q4-ray:#0284C7}"
                        "@media(prefers-color-scheme:dark){:root:not([data-q4-light]){--q4-crown:#818CF8;--q4-pillar:#F4F4F5;--q4-wing:#A1A1AA;--q4-ray:#38BDF8}}"
                        ":root.dark,html.dark,.dark{--q4-crown:#818CF8;--q4-pillar:#F4F4F5;--q4-wing:#A1A1AA;--q4-ray:#38BDF8}"
                        "div.svelte-1jwuteh>svg[viewBox=\"0 0 600 600\"]{visibility:hidden}"
                        "</style>"
                        "<script>try{"
                        "const de=document.documentElement;"
                        "const cfg=JSON.parse(localStorage.getItem('LlamaUi.config')||'{}');"
                        "const mw=localStorage.getItem('mode-watcher-mode')||cfg.theme||'system';"
                        "const dark=mw==='dark'||(mw!=='light'&&matchMedia('(prefers-color-scheme:dark)').matches);"
                        "de.classList.toggle('dark',dark);"
                        "if(dark)de.removeAttribute('data-q4-light');else de.setAttribute('data-q4-light','1');"
                        "de.style.colorScheme=dark?'dark':'light';"
                        "const V='sigma-integrity-v3';"
                        "if(localStorage.getItem('LlamaUi.speedProfile')!==V){"
                        "const ov=new Set(JSON.parse(localStorage.getItem('LlamaUi.userOverrides')||'[]'));"
                        "const sp={preEncodeConversation:true,excludeReasoningFromContext:false,"
                        "backend_sampling:true,titleGenerationUseFirstLine:true,titleGenerationUseLLM:false,"
                        "maxImageMPixels:1,liveMarkdownPreview:false,showMessageStats:true,"
                        "alwaysShowMessageStats:true,showAgenticTurnStats:true,"
                        "dry_multiplier:0,dry_base:1.75,dry_allowed_length:2,dry_penalty_last_n:2048,"
                        "repeat_last_n:256,repeat_penalty:1,presence_penalty:0};"
                        "for(const[k,v]of Object.entries(sp))if(!ov.has(k))cfg[k]=v;"
                        "localStorage.setItem('LlamaUi.config',JSON.stringify(cfg));"
                        "if(!localStorage.getItem('LlamaUi.reasoningEffortDefault'))"
                        "localStorage.setItem('LlamaUi.reasoningEffortDefault','low');"
                        "localStorage.setItem('LlamaUi.speedProfile',V);}"
                        "new MutationObserver(()=>{if(de.classList.contains('dark'))de.removeAttribute('data-q4-light');})"
                        ".observe(de,{attributes:true,attributeFilter:['class']});"
                        "const QPATHS='<path fill=\"var(--q4-crown)\" fill-rule=\"evenodd\" clip-rule=\"evenodd\" d=\"M32 5.6L55.2 19L32 32.4L8.8 19ZM32 14L42.4 20L32 26L21.6 20Z\"/>'"
                        "+'<path fill=\"var(--q4-pillar)\" d=\"M7.2 22.8L29.8 35.8V58.6L7.2 45.6Z\"/>'"
                        "+'<path fill=\"var(--q4-wing)\" d=\"M34.2 35.8L56.8 22.8V34.8L34.2 47.8Z\"/>'"
                        "+'<path fill=\"var(--q4-ray)\" d=\"M36.5 51L45.5 45.8L59.5 53.9L50.5 59.1Z\"/>';"
                        "const swapLogos=()=>{"
                        "document.querySelectorAll('svg[viewBox=\"0 0 600 600\"]').forEach(svg=>{"
                        "svg.setAttribute('viewBox','0 0 64 64');"
                        "svg.removeAttribute('width');svg.removeAttribute('height');"
                        "svg.setAttribute('data-q4-logo','1');"
                        "svg.innerHTML=QPATHS;"
                        "});};"
                        "new MutationObserver(swapLogos).observe(de,{childList:true,subtree:true});"
                        "addEventListener('DOMContentLoaded',()=>{swapLogos();"
                        "if(dark){const f=document.querySelector('link[rel=\"icon\"][type=\"image/svg+xml\"]');"
                        "if(f)f.setAttribute('href','favicon-dark.svg');}});"
                        "if('serviceWorker'in navigator)navigator.serviceWorker.getRegistrations()"
                        ".then(rs=>rs.forEach(r=>r.update())).catch(()=>{});"
                        "}catch{}</script>";
                    /* Inject right after `<meta charset="utf-8" />` (BEFORE stylesheets!) so Frame 0
                     * paints in `oklch(16% 0 0)` (`--neutral-925`) with zero dark-mode white flash,
                     * and strip the legacy raster 48x48 `.ico` link! */
                    const char *meta_tag = "<meta charset=\"utf-8\" />";
                    const char *ico_tag  = "<link rel=\"icon\" href=\"favicon.ico\" sizes=\"48x48\" />";
                    const char *meta_pos = strstr(raw, meta_tag);
                    const char *ico_pos  = strstr(raw, ico_tag);
                    if (meta_pos) {
                        const char *after_meta = meta_pos + strlen(meta_tag);
                        jbuf_append_mem(&dyn, raw, (size_t)(after_meta - raw));
                        jbuf_append_str(&dyn, k_early_head_boot);
                        if (ico_pos && ico_pos >= after_meta) {
                            jbuf_append_mem(&dyn, after_meta, (size_t)(ico_pos - after_meta));
                            const char *after_ico = ico_pos + strlen(ico_tag);
                            jbuf_append_mem(&dyn, after_ico, fsz - (size_t)(after_ico - raw));
                        } else {
                            jbuf_append_mem(&dyn, after_meta, fsz - (size_t)(after_meta - raw));
                        }
                    } else {
                        jbuf_append_mem(&dyn, raw, fsz);
                    }
                } else {
                    const char *ver = strstr(raw, "version:`1797870910493`");
                    if (ver) {
                        jbuf_append_mem(&dyn, raw, (size_t)(ver - raw));
                        jbuf_append_str(&dyn, "version:`1797870910500`");
                        size_t rest_off = (size_t)(ver - raw) + strlen("version:`1797870910493`");
                        jbuf_append_mem(&dyn, raw + rest_off, fsz - rest_off);
                    } else {
                        jbuf_append_mem(&dyn, raw, fsz);
                    }
                    jbuf_append_str(&dyn,
                        "\nself.addEventListener('install',()=>self.skipWaiting());"
                        "self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));\n");
                }
                free(raw);
                if (dyn.data) {
                    jbuf hdr;
                    jbuf_init(&hdr);
                    jbuf_printf(&hdr,
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: %s\r\n"
                                "Content-Length: %zu\r\n"
                                "ETag: %s\r\n"
                                "Cache-Control: %s\r\n"
                                "Vary: Accept-Encoding\r\n"
                                "%s"
                                "Access-Control-Allow-Origin: *\r\n"
                                "Connection: close\r\n\r\n",
                                webui_mime_type(rel), dyn.len, etag, cache_ctl,
                                isolation ? "Cross-Origin-Embedder-Policy: credentialless\r\nCross-Origin-Opener-Policy: same-origin\r\n" : "");
                    if (hdr.data && send_all(client_fd, hdr.data, hdr.len) == 0 && !is_head) {
                        (void) send_all(client_fd, dyn.data, dyn.len);
                    }
                    jbuf_free(&hdr);
                    jbuf_free(&dyn);
                    return 1;
                }
                jbuf_free(&dyn);
                return 0;
            }
            free(raw);
            return 0;
        }
    }

    jbuf hdr;
    jbuf_init(&hdr);
    jbuf_printf(&hdr,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: %s\r\n"
                "Content-Length: %zu\r\n"
                "ETag: %s\r\n"
                "Cache-Control: %s\r\n"
                "Vary: Accept-Encoding\r\n"
                "%s"
                "%s"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n",
                webui_mime_type(rel),
                (size_t) st_send.st_size,
                etag,
                cache_ctl,
                use_gz ? "Content-Encoding: gzip\r\n" : "",
                isolation ? "Cross-Origin-Embedder-Policy: credentialless\r\nCross-Origin-Opener-Policy: same-origin\r\n" : "");
    int ok = hdr.data ? (send_all(client_fd, hdr.data, hdr.len) == 0) : 0;
    jbuf_free(&hdr);

    if (ok && !is_head) {
        char io_buf[65536];
        size_t rem = (size_t) st_send.st_size;
        while (rem > 0) {
            size_t chunk = rem < sizeof(io_buf) ? rem : sizeof(io_buf);
            ssize_t nr = read(fd, io_buf, chunk);
            if (nr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (nr == 0) break;
            if (send_all(client_fd, io_buf, (size_t) nr) != 0) break;
            rem -= (size_t) nr;
        }
    }
    close(fd);
    return 1;
}

static int is_api_path(const char *path, int accepts_html) {
    if (strncmp(path, "/v1/", 4) == 0) return 1;
    if (strcmp(path, "/health") == 0 || strcmp(path, "/props") == 0 ||
        strcmp(path, "/slots") == 0 || strcmp(path, "/tools") == 0 ||
        strncmp(path, "/tools/", 7) == 0 || strcmp(path, "/cors-proxy") == 0 ||
        strcmp(path, "/tokenize") == 0 || strcmp(path, "/detokenize") == 0 ||
        strcmp(path, "/chat/completions") == 0 || strcmp(path, "/completions") == 0) {
        return 1;
    }
    if ((strcmp(path, "/models") == 0 || strncmp(path, "/models/", 8) == 0) && !accepts_html) {
        return 1;
    }
    return 0;
}

static void copy_header_value(const char *hdr_buf, size_t hdr_len, const char *name,
                              char *out, size_t out_cap) {
    out[0] = '\0';
    const char *v = find_header_ci(hdr_buf, hdr_len, name);
    if (!v) return;
    const char *eol = strstr(v, "\r\n");
    size_t n = eol ? (size_t)(eol - v) : strlen(v);
    while (n > 0 && (v[n - 1] == ' ' || v[n - 1] == '\t')) n--;
    if (n >= out_cap) n = out_cap - 1u;
    memcpy(out, v, n);
    out[n] = '\0';
}

/* Block cross-site browser CSRF on `/tools` when `--api-key` is unset, while allowing
 * same-origin Web UI (`http://<Host>`) and loopback origins. */
static int origin_allowed_for_tools(const server_ctx *srv, const char *origin, const char *host_hdr) {
    if (srv->api_key && srv->api_key[0]) return 1; /* already authenticated via Bearer token */
    if (!origin || !origin[0]) return 1;           /* non-browser CLI/SDK client */
    const char *oh = NULL;
    if (strncasecmp(origin, "http://", 7) == 0) oh = origin + 7;
    else if (strncasecmp(origin, "https://", 8) == 0) oh = origin + 8;
    else return 0;

    size_t oh_len = strcspn(oh, "/");
    if (oh_len == 0) return 0;

    /* Allow loopback origins (`localhost`, `127.0.0.1`, `[::1]`) */
    if ((oh_len == 9 && strncasecmp(oh, "localhost", 9) == 0) ||
        (oh_len > 10 && strncasecmp(oh, "localhost:", 10) == 0) ||
        (oh_len == 9 && strncmp(oh, "127.0.0.1", 9) == 0) ||
        (oh_len > 10 && strncmp(oh, "127.0.0.1:", 10) == 0) ||
        (oh_len >= 5 && strncmp(oh, "[::1]", 5) == 0)) {
        return 1;
    }

    /* Allow exact match against the request's `Host` header (e.g. `192.168.1.70:9932`, `sigma.local:9932`) */
    if (host_hdr && host_hdr[0] && strlen(host_hdr) == oh_len &&
        strncasecmp(oh, host_hdr, oh_len) == 0) {
        return 1;
    }
    return 0;
}

typedef struct {
    int fd;
    int disconnected;
} tool_sse_ctx;

static int tool_sse_send_chunk(const char *chunk, size_t len, void *user) {
    tool_sse_ctx *tc = (tool_sse_ctx *) user;
    if (!tc || tc->disconnected || len == 0) return tc ? tc->disconnected : 1;
    jbuf b;
    jbuf_init(&b);
    jbuf_append_str(&b, "data: {\"chunk\":");
    jbuf_append_json_str_n(&b, chunk, len);
    jbuf_append_str(&b, "}\n\n");
    int rc = 0;
    if (!b.data || send_all(tc->fd, b.data, b.len) != 0) {
        tc->disconnected = 1;
        rc = 1;
    }
    jbuf_free(&b);
    return rc;
}

static int tool_sse_should_stop(void *user) {
    tool_sse_ctx *tc = (tool_sse_ctx *) user;
    if (!tc || tc->disconnected) return 1;
    char peek_b;
    ssize_t r = recv(tc->fd, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) {
        tc->disconnected = 1;
        return 1;
    }
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        tc->disconnected = 1;
        return 1;
    }
    return 0;
}

static void handle_tools_get(const server_ctx *srv, int client_fd) {
    if (!srv->agent_enabled) {
        if (srv->ui_agent) {
            send_json_response(client_fd, 200, "OK", "[]", 2);
        } else {
            send_openai_error(client_fd, 403, "Forbidden", "feature_disabled",
                              "this feature is disabled (pass --agent to enable)");
        }
        return;
    }
    char *json = qwen4_agent_tools_list_json();
    if (!json) {
        send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "out of memory");
        return;
    }
    send_json_response(client_fd, 200, "OK", json, strlen(json));
    free(json);
}

static void handle_tools_post(const server_ctx *srv, int client_fd,
                              const char *body, size_t body_len,
                              const char *origin_hdr, const char *host_hdr,
                              const char *cwd_hdr, const char *resp_type_hdr,
                              const char *runtime_hdr) {
    if (!srv->agent_enabled) {
        send_openai_error(client_fd, 403, "Forbidden", "feature_disabled",
                          "this feature is disabled (pass --agent to enable)");
        return;
    }
    if (!origin_allowed_for_tools(srv, origin_hdr, host_hdr)) {
        send_openai_error(client_fd, 403, "Forbidden", "permission_error",
                          "Cross-origin /tools request rejected");
        return;
    }
    if (runtime_hdr && runtime_hdr[0]) {
        send_openai_error(client_fd, 403, "Forbidden", "permission_error",
                          "x-tool-runtime override is not allowed when write sandboxing is active");
        return;
    }

    jval *req = json_parse(body ? body : "", body_len);
    if (!req || req->type != J_OBJ) {
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Invalid JSON body for POST /tools");
        return;
    }

    const char *tool_name = jobj_str(req, "tool");
    const jval *params    = jobj_get(req, "params");
    const int   stream    = jobj_bool(req, "stream", 0);
    if (!tool_name || !tool_name[0]) {
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Missing 'tool' string in POST /tools");
        return;
    }

    /* Internal Web UI home/cwd probe (`requestServerHome` -> `file_glob_search` on `~`):
     * point Web UI's default home straight at the write-sandbox root! */
    if (!stream && strcmp(tool_name, "file_glob_search") == 0) {
        jbuf gb;
        jbuf_init(&gb);
        jbuf_append_str(&gb, "{\"base\":");
        jbuf_append_json_str(&gb, srv->agent_sandbox.root);
        jbuf_append_str(&gb, ",\"entries\":[]}");
        jval_free(req);
        if (gb.data) send_json_response(client_fd, 200, "OK", gb.data, gb.len);
        jbuf_free(&gb);
        return;
    }

    if (!qwen4_agent_tool_is_known(tool_name)) {
        char msg[160];
        snprintf(msg, sizeof(msg), "unknown tool '%s'", tool_name);
        jval_free(req);
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }
    if (stream && !qwen4_agent_tool_supports_stream(tool_name)) {
        char msg[160];
        snprintf(msg, sizeof(msg), "tool '%s' does not support stream = true", tool_name);
        jval_free(req);
        send_openai_error(client_fd, 404, "Not Found", "invalid_request_error", msg);
        return;
    }

    qwen4_agent_call call;
    memset(&call, 0, sizeof(call));
    call.cwd       = (cwd_hdr && cwd_hdr[0]) ? cwd_hdr : NULL;
    call.resp_type = (resp_type_hdr && resp_type_hdr[0]) ? resp_type_hdr : NULL;

    if (params && params->type == J_OBJ) {
        call.path    = jobj_str(params, "path");
        call.content = jobj_str(params, "content");
        call.command = jobj_str(params, "command");
        call.timeout_sec = jobj_int(params, "timeout", 0);
        int off = jobj_int(params, "offset", jobj_int(params, "start_line", 1));
        int lim = jobj_int(params, "limit", 0);
        int end_line = jobj_int(params, "end_line", -1);
        if (lim <= 0 && end_line >= off && off > 0) {
            lim = end_line - off + 1;
        }
        call.offset = off;
        call.limit  = lim;
    }

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (send_all(client_fd, sse_hdr, strlen(sse_hdr)) != 0) {
            jval_free(req);
            return;
        }
        tool_sse_ctx tctx = { .fd = client_fd, .disconnected = 0 };
        char *err_msg = NULL;
        char *unused_json = qwen4_agent_exec_bash(&srv->agent_sandbox, &call,
                                                  tool_sse_send_chunk, tool_sse_should_stop, &tctx,
                                                  &err_msg);
        free(unused_json);
        if (!tctx.disconnected) {
            jbuf done_b;
            jbuf_init(&done_b);
            jbuf_append_str(&done_b, "data: {\"done\":true");
            if (err_msg) {
                jbuf_append_str(&done_b, ",\"error\":");
                jbuf_append_json_str(&done_b, err_msg);
            }
            jbuf_append_str(&done_b, "}\n\n");
            if (done_b.data) (void) send_all(client_fd, done_b.data, done_b.len);
            jbuf_free(&done_b);
        }
        free(err_msg);
        jval_free(req);
        return;
    }

    char *resp_json = NULL;
    if (strcmp(tool_name, "bash") == 0 || strcmp(tool_name, "exec_shell_command") == 0) {
        resp_json = qwen4_agent_exec_bash(&srv->agent_sandbox, &call, NULL, NULL, NULL, NULL);
    } else if (strcmp(tool_name, "read") == 0 || strcmp(tool_name, "read_file") == 0) {
        resp_json = qwen4_agent_exec_read(&srv->agent_sandbox, &call);
    } else if (strcmp(tool_name, "write") == 0 || strcmp(tool_name, "write_file") == 0) {
        resp_json = qwen4_agent_exec_write(&srv->agent_sandbox, &call);
    } else if (strcmp(tool_name, "edit") == 0 || strcmp(tool_name, "edit_file") == 0) {
        qwen4_agent_edit_op *ops = NULL;
        size_t n_ops = 0;
        const jval *edits_arr = (params && params->type == J_OBJ) ? jobj_get(params, "edits") : NULL;
        if (edits_arr && edits_arr->type == J_ARR && edits_arr->count > 0) {
            ops = calloc(edits_arr->count, sizeof(*ops));
            if (ops) {
                for (size_t i = 0; i < edits_arr->count; i++) {
                    const jval *it = edits_arr->items[i];
                    if (!it || it->type != J_OBJ) { n_ops = 0; break; }
                    const char *ot = jobj_str(it, "oldText");
                    if (!ot) ot = jobj_str(it, "old_text");
                    const char *nt = jobj_str(it, "newText");
                    if (!nt) nt = jobj_str(it, "new_text");
                    ops[n_ops].old_text = ot;
                    ops[n_ops].new_text = nt ? nt : "";
                    n_ops++;
                }
            }
        } else if (params && params->type == J_OBJ) {
            const char *ot = jobj_str(params, "oldText");
            if (!ot) ot = jobj_str(params, "old_text");
            const char *nt = jobj_str(params, "newText");
            if (!nt) nt = jobj_str(params, "new_text");
            if (ot) {
                ops = calloc(1, sizeof(*ops));
                if (ops) {
                    ops[0].old_text = ot;
                    ops[0].new_text = nt ? nt : "";
                    n_ops = 1;
                }
            }
        }
        resp_json = qwen4_agent_exec_edit(&srv->agent_sandbox, call.cwd, call.path, ops, n_ops);
        free(ops);
    }

    jval_free(req);
    if (!resp_json) {
        send_openai_error(client_fd, 500, "Internal Server Error", "server_error", "out of memory");
        return;
    }
    send_json_response(client_fd, 200, "OK", resp_json, strlen(resp_json));
    free(resp_json);
}

/* Conversation IDs are reused. Only an exact completion ID can safely stop a request. */
static int stream_matches(const server_ctx *srv, const char *path, const char *query) {
    return !query && srv->active_req_id[0] && !strncmp(path, "/v1/stream/", 11) &&
           !strcmp(path + 11, srv->active_req_id);
}

/* Strict RFC 7230 body-framing check:
 *   0: ok (*out_len set; 0 when no Content-Length header present)
 *  -400: malformed or conflicting duplicate Content-Length
 *  -413: exceeds MAX_HTTP_BODY_BYTES
 *  -501: unsupported Transfer-Encoding */
static int parse_http_body_framing(const char *headers, size_t hlen, size_t *out_len) {
    *out_len = 0;
    int have_cl = 0;
    size_t parsed_cl = 0;
    const char *p = headers;
    const char *end = headers + hlen;
    while (p < end) {
        const char *eol = memmem(p, (size_t) (end - p), "\r\n", 2);
        if (!eol) break;
        if ((size_t) (eol - p) >= 18u && p[17] == ':' &&
            strncasecmp(p, "Transfer-Encoding", 17) == 0) {
            return -501;
        }
        if ((size_t) (eol - p) >= 15u && p[14] == ':' &&
            strncasecmp(p, "Content-Length", 14) == 0) {
            const char *v = p + 15u;
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (v >= eol || *v < '0' || *v > '9') return -400;
            uint64_t acc = 0;
            while (v < eol && *v >= '0' && *v <= '9') {
                uint64_t d = (uint64_t) (*v - '0');
                if (acc > (UINT64_MAX - d) / 10u) return -413;
                acc = acc * 10u + d;
                v++;
            }
            while (v < eol && (*v == ' ' || *v == '\t')) v++;
            if (v != eol) return -400;
            if (acc > MAX_HTTP_BODY_BYTES) return -413;
            if (have_cl && (size_t) acc != parsed_cl) return -400;
            parsed_cl = (size_t) acc;
            have_cl = 1;
        }
        p = eol + 2;
    }
    *out_len = parsed_cl;
    return 0;
}

static void set_socket_recv_timeout_sec(int fd, int sec) {
    struct timeval tv = { .tv_sec = sec, .tv_usec = 0 };
    (void) setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static void handle_client(server_ctx *srv, int client_fd) {
    int one = 1;
    (void) setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    set_socket_recv_timeout_sec(client_fd, 30);

    char *hdr_buf = malloc(MAX_HTTP_HEADER_BYTES + 1u);
    if (!hdr_buf) return;
    size_t used = 0;
    const char *hdr_end = NULL;

    while (used < MAX_HTTP_HEADER_BYTES) {
        ssize_t n = recv(client_fd, hdr_buf + used, MAX_HTTP_HEADER_BYTES - used, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(hdr_buf);
            return;
        }
        if (n == 0) { free(hdr_buf); return; }
        used += (size_t) n;
        hdr_buf[used] = '\0';
        hdr_end = memmem(hdr_buf, used, "\r\n\r\n", 4);
        if (hdr_end) break;
    }
    if (!hdr_end) {
        send_openai_error(client_fd, 431, "Request Header Fields Too Large",
                          "invalid_request_error", "HTTP headers exceed 64 KiB");
        free(hdr_buf);
        return;
    }

    size_t hdr_len = (size_t) (hdr_end - hdr_buf) + 2u;
    size_t body_off = hdr_len + 2u;
    size_t body_have = used - body_off;

    char method[16] = {0}, path[512] = {0};
    if (sscanf(hdr_buf, "%15s %511s", method, path) != 2) {
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Malformed HTTP request line");
        free(hdr_buf);
        return;
    }
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        const char *cors =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: " QWEN4_CORS_ALLOW_HEADERS "\r\n"
            "Access-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        (void) send_all(client_fd, cors, strlen(cors));
        free(hdr_buf);
        return;
    }

    const char *accept_hdr = find_header_ci(hdr_buf, hdr_len, "Accept");
    const int accepts_html = header_line_contains(accept_hdr, "text/html");

    /* Serve vendored Llama Chat Web UI static/SPA routes first (without requiring Bearer auth
     * so remote browsers can load the UI and enter their API key in Settings!). */
    if (!is_api_path(path, accepts_html) &&
        try_serve_webui(srv, client_fd, method, path, hdr_buf, hdr_len)) {
        free(hdr_buf);
        return;
    }

    /* Optional Bearer API key authentication on API routes */
    if (srv->api_key && srv->api_key[0] &&
        strcmp(path, "/health") != 0 && strcmp(path, "/v1/health") != 0) {
        const char *auth = find_header_ci(hdr_buf, hdr_len, "Authorization");
        size_t klen = strlen(srv->api_key);
        int ok = 0;
        if (auth && strncasecmp(auth, "Bearer ", 7) == 0) {
            auth += 7;
            while (*auth == ' ') auth++;
            if (strncmp(auth, srv->api_key, klen) == 0 &&
                (auth[klen] == '\r' || auth[klen] == '\n' || auth[klen] == ' ' || auth[klen] == '\0')) {
                ok = 1;
            }
        }
        if (!ok) {
            send_openai_error(client_fd, 401, "Unauthorized", "authentication_error",
                              "Invalid or missing Bearer API key");
            free(hdr_buf);
            return;
        }
    }

    const char *exp_hdr = find_header_ci(hdr_buf, hdr_len, "Expect");
    if (exp_hdr && strncasecmp(exp_hdr, "100-continue", 12) == 0) {
        const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
        (void) send_all(client_fd, cont, strlen(cont));
    }

    size_t content_len = 0;
    int framing_rc = parse_http_body_framing(hdr_buf, hdr_len, &content_len);
    if (framing_rc == -501) {
        send_openai_error(client_fd, 501, "Not Implemented", "invalid_request_error",
                          "Transfer-Encoding is not supported; provide Content-Length");
        free(hdr_buf);
        return;
    }
    if (framing_rc == -413) {
        send_openai_error(client_fd, 413, "Payload Too Large", "invalid_request_error",
                          "HTTP body exceeds 64 MiB limit");
        free(hdr_buf);
        return;
    }
    if (framing_rc != 0) {
        send_openai_error(client_fd, 400, "Bad Request", "invalid_request_error",
                          "Malformed or conflicting Content-Length header");
        free(hdr_buf);
        return;
    }

    char *body = NULL;
    if (content_len > 0) {
        body = malloc(content_len + 1u);
        if (!body) { free(hdr_buf); return; }
        size_t copy_init = body_have < content_len ? body_have : content_len;
        if (copy_init > 0) memcpy(body, hdr_buf + body_off, copy_init);
        size_t got = copy_init;
        while (got < content_len) {
            ssize_t n = recv(client_fd, body + got, content_len - got, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                free(body); free(hdr_buf);
                return;
            }
            if (n == 0) { free(body); free(hdr_buf); return; }
            got += (size_t) n;
        }
        body[content_len] = '\0';
    }
    /* Request headers and body are complete; clear recv timeout so long prefill/SSE streams never expire. */
    set_socket_recv_timeout_sec(client_fd, 0);
    char origin_hdr[256], host_hdr[256], cwd_hdr[PATH_MAX], resp_type_hdr[64], runtime_hdr[128];
    copy_header_value(hdr_buf, hdr_len, "Origin", origin_hdr, sizeof(origin_hdr));
    copy_header_value(hdr_buf, hdr_len, "Host", host_hdr, sizeof(host_hdr));
    copy_header_value(hdr_buf, hdr_len, "X-Tool-Cwd", cwd_hdr, sizeof(cwd_hdr));
    copy_header_value(hdr_buf, hdr_len, "X-Resp-Type", resp_type_hdr, sizeof(resp_type_hdr));
    copy_header_value(hdr_buf, hdr_len, "X-Tool-Runtime", runtime_hdr, sizeof(runtime_hdr));
    free(hdr_buf);

    if (strcmp(path, "/props") == 0) {
        if (strcmp(method, "GET") == 0) handle_props(srv, client_fd);
        else send_openai_error(client_fd, 405, "Method Not Allowed", "invalid_request_error", "GET only");
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0)) {
        handle_health(srv, client_fd);
    } else if (strcmp(method, "GET") == 0 &&
               (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0)) {
        handle_models(srv, client_fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/slots") == 0) {
        handle_slots(srv, client_fd);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/tools") == 0) {
        handle_tools_get(srv, client_fd);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/tools") == 0) {
        handle_tools_post(srv, client_fd, body ? body : "", content_len,
                          origin_hdr, host_hdr, cwd_hdr, resp_type_hdr, runtime_hdr);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/tools/tasks/events") == 0) {
        if (!srv->agent_enabled) {
            send_openai_error(client_fd, 403, "Forbidden", "feature_disabled", "this feature is disabled");
        } else {
            const char *ev =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n"
                "data: {\"type\":\"snapshot\",\"tasks\":[]}\n\n";
            (void) send_all(client_fd, ev, strlen(ev));
        }
    } else if (strncmp(path, "/tools/", 7) == 0 || strcmp(path, "/cors-proxy") == 0) {
        send_openai_error(client_fd, 403, "Forbidden", "feature_disabled", "this feature is disabled");
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/streams/lookup") == 0) {
        send_json_response(client_fd, 200, "OK", "[]", 2);
    } else if (strcmp(path, "/v1/stream") == 0 || strncmp(path, "/v1/stream/", 11) == 0) {
        if (strcmp(method, "DELETE") == 0) {
            pthread_mutex_lock(&srv->exec_mu);
            int matched = stream_matches(srv, path, qmark ? qmark + 1 : NULL);
            if (matched) request_stop(&srv->session, STOP_COMPLETION);
            pthread_mutex_unlock(&srv->exec_mu);
            if (matched) send_json_response(client_fd, 200, "OK", "{\"ok\":true}", 11);
            else send_openai_error(client_fd, 410, "Gone", "stream_gone", "No matching stream");
        } else {
            send_openai_error(client_fd, 410, "Gone", "stream_gone", "Stream session ended");
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions/control") == 0) {
        jval *creq = json_parse(body ? body : "", content_len);
        const char *cact = creq ? jobj_str(creq, "action") : NULL;
        const char *cid  = creq ? jobj_str(creq, "id") : NULL;
        int matched = 0;
        pthread_mutex_lock(&srv->exec_mu);
        if (cact && strcmp(cact, "reasoning_end") == 0 && cid && cid[0] &&
            srv->is_processing && strcmp(srv->active_req_id, cid) == 0) {
            __atomic_store_n(&srv->session.force_end_think, 1, __ATOMIC_SEQ_CST);
            matched = 1;
        }
        pthread_mutex_unlock(&srv->exec_mu);
        jval_free(creq);
        const char *cresp = matched ? "{\"success\":true}" : "{\"success\":false}";
        send_json_response(client_fd, 200, "OK", cresp, strlen(cresp));
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/tokenize") == 0 || strcmp(path, "/v1/tokenize") == 0)) {
        handle_tokenize(srv, client_fd, body ? body : "", content_len);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/detokenize") == 0 || strcmp(path, "/v1/detokenize") == 0)) {
        handle_detokenize(srv, client_fd, body ? body : "", content_len);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_inference_request(srv, client_fd, body ? body : "", content_len, 1);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/completions") == 0 || strcmp(path, "/completions") == 0)) {
        handle_inference_request(srv, client_fd, body ? body : "", content_len, 0);
    } else {
        send_openai_error(client_fd, 404, "Not Found", "invalid_request_error",
                          "Unknown endpoint");
    }

    free(body);
}

typedef struct {
    server_ctx *srv;
    int         cfd;
} client_job;

static void *client_worker_main(void *arg) {
    client_job *job = (client_job *) arg;
    server_ctx *srv = job->srv;
    int cfd = job->cfd;
    free(job);
    handle_client(srv, cfd);
    close(cfd);
    __atomic_sub_fetch(&srv->active_workers, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

static int resolve_webui_dir(const char *arg_dir, const char *argv0, char out[PATH_MAX]) {
    out[0] = '\0';
    char probe[PATH_MAX];
    const char *env_dir = getenv("QWEN4_WEBUI_DIR");
    char sibling[PATH_MAX] = {0}, exe[PATH_MAX];
    if (argv0 && realpath(argv0, exe)) {
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            if (snprintf(sibling, sizeof(sibling), "%s/webui", exe) >= (int)sizeof(sibling)) sibling[0] = 0;
        }
    }
    const char *candidates[] = {arg_dir, env_dir, sibling, "webui"};
    for (size_t i = 0; i < sizeof(candidates)/sizeof(*candidates); i++) {
        const char *root = candidates[i];
        if (!root || !root[0]) continue;
        if (snprintf(probe, sizeof(probe), "%s/index.html", root) >= (int)sizeof(probe) ||
            access(probe, R_OK) != 0) continue;
        /* Never auto-serve the pinned upstream reader: it treats a failed
         * stream as success. Prefer the generated sibling for source runs. */
        if (snprintf(probe, sizeof(probe), "%s/_app/immutable/chunks/D_JBaYyZ.js", root) >= (int)sizeof(probe)) continue;
        if (access(probe, R_OK) == 0) {
            fprintf(stderr, "engine_server: skipping unpatched Web UI; run make build-webui\n");
            continue;
        }
        if (realpath(root, out)) return 1;
    }
    return 0;
}

/* Tiny tokenizer and socket pairs: exercise real callbacks, not a model or
 * a tool executor. The native start/end markers are distinct token IDs. */
static int test_termination(void) {
#define VERIFY(expr) do { if (!(expr)) { fprintf(stderr, "termination test failed: %s:%d: %s\n", \
                                        __FILE__, __LINE__, #expr); return 1; } } while (0)
    const char *schema = "[{\"function\":{\"name\":\"bash\",\"parameters\":{\"required\":[\"command\"],"
                         "\"properties\":{\"command\":{\"type\":\"string\"},\"timeout\":{\"type\":\"integer\"},"
                         "\"edits\":{\"type\":\"array\"}}}}}]";
    jval *tools = json_parse(schema, strlen(schema));
    VERIFY(tools);
    qwen4_special_ids sp = {.id_tool_start = 1, .id_tool_end = 2, .id_think_start = 3, .id_think_end = 4};
    /* IDs 1-4 are special markers; 5-7 are textual closes (whole and split). */
    char *bytes[] = {"<function=bash><parameter=command>123</parameter></function>", "", "", "", "",
                     "\n</tool_call>", "\n</tool", "_call>"};
    uint16_t lengths[8];
    for (int i = 0; i < 8; i++) lengths[i] = (uint16_t)strlen(bytes[i]);
    int32_t types[] = {1, 3, 3, 3, 3, 1, 1, 1};
    qwen_tokenizer tok = {.count = 8, .bytes = bytes, .lengths = lengths, .types = types};
    for (int i = 0; i < 128; i++) tok.cp_to_byte[i] = i;
    stream_gen_state base = {.is_chat = 1, .request_tools = tools, .tok = &tok, .sp = &sp,
                             .req_id = "test", .model_name = "fixture"};
    uint8_t *map = NULL;
    VERIFY(!dry_breaker_map(&tok, NULL, &map));
    VERIFY(!map[0] && map[1] && map[5] && map[6] && !map[7]);
    free(map);
    const char *custom = "{\"dry_sequence_breakers\":[\">\"]}";
    jval *br = json_parse(custom, strlen(custom));
    VERIFY(br && !dry_breaker_map(&tok, br, &map));
    VERIFY(map[0] && map[1] && !map[6] && map[7]);
    free(map);
    jval_free(br);
    const qwen4_generate_result eos = {.stopped_eos = 1};
    const qwen4_generate_result cut = {0}, loop = {.stopped_loop = 1}, cb = {.stopped_callback = 1};
    stream_gen_state partial = base;
    jbuf_append_str(&partial.content_buf, "answer\n<tool_calls><invoke name=");
    jbuf_append_mem(&partial.reasoning_buf, "ok\xe2\x82", 4);
    seal_partial_buffers(&partial);
    VERIFY(!strcmp(partial.content_buf.data, "answer\n") && !strcmp(partial.reasoning_buf.data, "ok"));
    stream_gen_state_cleanup(&partial);
    partial = base;
    jbuf_append_str(&partial.content_buf, "if (i <");
    seal_partial_buffers(&partial);
    VERIFY(!strcmp(partial.content_buf.data, "if (i <"));
    stream_gen_state_cleanup(&partial);
    const char *bad[] = {
        "<function=bash><parameter=command>abc",
        "<function=bash><parameter=command>abc</parameter>",
        "<function=undeclared></function>",
        "<function=bash><parameter=command>a</parameter><parameter=command>b</parameter></function>"
    };
    const char *bad_why[] = {"unclosed_parameter", "unclosed_call", "undeclared_function",
                             "duplicate_or_invalid_arguments"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); i++) {
        stream_gen_state st = base;
        VERIFY(!on_server_content(&st, bad[i], strlen(bad[i])));
        finish_chat_tools(&st, &eos);
        VERIFY(st.invalid_tool && !st.n_tools && st.tool_issue && !strcmp(st.tool_issue, bad_why[i]));
        stream_gen_state_cleanup(&st);
        st = base;
        VERIFY(!on_server_token(1, 0, &st));
        jbuf_append_str(&st.tool_cur_xml, bad[i]);
        VERIFY(on_server_token(2, 1, &st) && st.invalid_tool && !st.n_tools);
        VERIFY(st.tool_issue && !strcmp(st.tool_issue, bad_why[i]));
        VERIFY(!classify_termination(&st, &cb, 0, 0).finish);
        stream_gen_state_cleanup(&st);
    }
    /* Complete calls to a declared function are published even when they do
     * not satisfy the schema: the caller's validator returns a correctable
     * tool error instead of the whole turn failing after a long prefill. */
    const char *lenient[][2] = {
        {"<function=bash></function>", "{}"},
        {"<function=bash><parameter=command>a</parameter><parameter=timeout>true</parameter></function>",
         "{\"command\":\"a\",\"timeout\":true}"},
        {"<function=bash><parameter=command>a</parameter><parameter=timeout>1.5</parameter></function>",
         "{\"command\":\"a\",\"timeout\":1.5}"},
        {"<function=bash><parameter=command>a</parameter><parameter=timeout>ten</parameter></function>",
         "{\"command\":\"a\",\"timeout\":\"ten\"}"},
        {"<function=bash><parameter=command>a</parameter><parameter=description>x</parameter></function>",
         "{\"command\":\"a\",\"description\":\"x\"}"},
    };
    for (size_t i = 0; i < sizeof(lenient)/sizeof(*lenient); i++) {
        for (int native = 0; native <= 1; native++) {
            stream_gen_state st = base;
            if (native) {
                VERIFY(!on_server_token(1, 0, &st));
                jbuf_append_str(&st.tool_cur_xml, lenient[i][0]);
                VERIFY(!on_server_token(2, 1, &st) && st.n_pending == 1);
            } else {
                VERIFY(!on_server_content(&st, lenient[i][0], strlen(lenient[i][0])));
            }
            finish_chat_tools(&st, &eos);
            VERIFY(!st.invalid_tool && st.n_tools == 1);
            VERIFY(!strcmp(st.tools[0].arguments_json, lenient[i][1]));
            VERIFY(st.tool_issue && !strcmp(st.tool_issue, "schema_mismatch"));
            VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).finish, "tool_calls"));
            stream_gen_state_cleanup(&st);
        }
    }
    {
        /* Literal newlines inside JSON strings are escaped, not rejected. */
        const char *raw = "<function=bash><parameter=command>a</parameter><parameter=edits>\n"
                          "[{\"old\":\"x\ny\",\"new\":\"\tz\\\"q\"}]\n</parameter></function>";
        stream_gen_state st = base;
        VERIFY(!on_server_token(1, 0, &st));
        jbuf_append_str(&st.tool_cur_xml, raw);
        VERIFY(!on_server_token(2, 1, &st));
        finish_chat_tools(&st, &eos);
        VERIFY(st.n_tools == 1 && !st.tool_issue);
        jval *args = json_parse(st.tools[0].arguments_json, strlen(st.tools[0].arguments_json));
        const jval *edits = jobj_get(args, "edits");
        VERIFY(edits && edits->type == J_ARR && edits->count == 1);
        VERIFY(!strcmp(jobj_str(edits->items[0], "old"), "x\ny"));
        VERIFY(!strcmp(jobj_str(edits->items[0], "new"), "\tz\"q"));
        jval_free(args);
        stream_gen_state_cleanup(&st);
    }
    {
        /* Native call ended by EOS straight after `</function>`, or closed by
         * plain `</tool_call>` text: both are complete and published. */
        stream_gen_state st = base;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && st.in_tool);
        finish_chat_tools(&st, &eos);
        VERIFY(!st.invalid_tool && !st.in_tool && st.n_tools == 1);
        VERIFY(!strcmp(st.tools[0].arguments_json, "{\"command\":\"123\"}"));
        VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).finish, "tool_calls"));
        VERIFY(st.tools_from_text && !strcmp(st.tool_recovery, "native_eos"));
        stream_gen_state_cleanup(&st);
        /* Plain-text close, then EOS: recovered at EOS only. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
        VERIFY(!on_server_token(6, 2, &st) && st.in_tool && !st.n_pending);
        VERIFY(!on_server_token(7, 3, &st) && st.in_tool && !st.n_pending);
        finish_chat_tools(&st, &eos);
        VERIFY(st.n_tools == 1 && !strcmp(classify_termination(&st, &eos, 0, 0).finish, "tool_calls"));
        stream_gen_state_cleanup(&st);
        /* Text close followed by trailing bytes, a duplicate close, or a cut:
         * nothing is published. */
        const int bad_tails[][3] = {{5, 0, -1}, {5, 5, -1}, {0, -1, -1}};
        for (size_t k = 0; k < 3; k++) {
            st = base;
            VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
            for (int j = 0; j < 3 && bad_tails[k][j] >= 0; j++)
                VERIFY(!on_server_token(bad_tails[k][j], 2 + j, &st));
            finish_chat_tools(&st, &eos);
            VERIFY(!st.n_tools && classify_termination(&st, &eos, 0, 0).finish == NULL);
            stream_gen_state_cleanup(&st);
        }
        /* Text-closed call followed by a native call: both published. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && !on_server_token(5, 2, &st));
        VERIFY(!on_server_token(1, 3, &st) && st.in_tool && st.n_pending == 1);
        VERIFY(!on_server_token(0, 4, &st) && !on_server_token(2, 5, &st) && st.n_pending == 2);
        finish_chat_tools(&st, &eos);
        VERIFY(st.n_tools == 2 && !strcmp(st.tool_recovery, "text_close") && st.tools_from_text);
        stream_gen_state_cleanup(&st);
        /* A complete first call, then a second cut mid-body: nothing. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && !on_server_token(2, 2, &st));
        VERIFY(!on_server_token(1, 3, &st));
        jbuf_append_str(&st.tool_cur_xml, "<function=bash><parameter=command>12");
        finish_chat_tools(&st, &eos);
        VERIFY(!st.n_tools && !strcmp(st.tool_issue, "eos_in_call"));
        stream_gen_state_cleanup(&st);
        /* A stop string spanning the text close keeps the call unpublished. */
        st = base;
        strcpy(st.stops[0], "tool_call"); st.stop_lens[0] = 9; st.n_stops = 1;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
        VERIFY(!on_server_token(6, 2, &st) && !st.hit_stop_seq);
        VERIFY(on_server_token(7, 3, &st) && st.hit_stop_seq);
        finish_chat_tools(&st, &cb);
        VERIFY(!st.n_tools);
        stream_gen_state_cleanup(&st);
        /* A partial textual opening cannot follow a completed native call. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && !on_server_token(2, 2, &st));
        VERIFY(!on_server_content(&st, "<tool_cal", 9));
        finish_chat_tools(&st, &eos);
        VERIFY(!st.n_tools && st.invalid_tool && !strcmp(st.tool_issue, "mixed_native_text_batch"));
        stream_gen_state_cleanup(&st);
        /* Forced choice still applies on recovery. */
        st = base;
        st.forced_tool = "read";
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
        finish_chat_tools(&st, &eos);
        VERIFY(!st.n_tools && st.invalid_tool && !strcmp(st.tool_issue, "forced_choice_mismatch"));
        stream_gen_state_cleanup(&st);
        /* Embedded NUL is labelled. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st));
        jbuf_append_mem(&st.tool_cur_xml, "<function=bash>\0", 16);
        VERIFY(on_server_token(2, 1, &st) && st.invalid_tool && !strcmp(st.tool_issue, "embedded_nul"));
        stream_gen_state_cleanup(&st);
        /* Never splice diagnostics into generated code. */
        {
            int fd[2];
            VERIFY(!socketpair(AF_UNIX, SOCK_STREAM, 0, fd));
            st = base;
            st.stream = 1;
            st.client_fd = fd[0];
            send_generation_error(&st, "incomplete_tool");
            close(fd[0]);
            char wire[2048] = {0};
            VERIFY(recv(fd[1], wire, sizeof(wire) - 1, MSG_WAITALL) > 0);
            close(fd[1]);
            VERIFY(strstr(wire, "\"error\"") && strstr(wire, "data: [DONE]"));
            VERIFY(!strstr(wire, "Generation stopped") && !strstr(wire, "delta"));
            VERIFY(!strstr(wire, "tool_calls"));
            stream_gen_state_cleanup(&st);
        }
        /* EOS inside a parameter is still incomplete and never published. */
        st = base;
        VERIFY(!on_server_token(1, 0, &st));
        jbuf_append_str(&st.tool_cur_xml, "<function=bash><parameter=command>12");
        finish_chat_tools(&st, &eos);
        VERIFY(!st.n_tools && st.in_tool && !strcmp(st.tool_issue, "eos_in_call"));
        VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).cause, "incomplete_tool"));
        stream_gen_state_cleanup(&st);
    }
    stream_gen_state st = base;
    st.require_tool = 1;
    VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).cause, "missing_required_tool"));
    st = base;
    st.request_tools = NULL; /* tool_choice:none */
    VERIFY(on_server_token(1, 0, &st) && st.invalid_tool);
    st = base;
    st.forced_tool = "read";
    VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
    VERIFY(on_server_token(2, 2, &st) && st.invalid_tool);
    stream_gen_state_cleanup(&st);
    for (int stream = 0; stream <= 1; stream++) {
        int fd[2];
        VERIFY(!socketpair(AF_UNIX, SOCK_STREAM, 0, fd));
        st = base;
        st.stream = stream;
        st.client_fd = fd[0];
        st.in_think = st.started_thinking = 1;
        VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && !on_server_token(2, 2, &st));
        VERIFY(!st.in_tool && !st.n_pending && !st.n_tools && st.reasoning_buf.len);
        VERIFY(!classify_termination(&st, &eos, 0, 0).finish);
        VERIFY(!strcmp(classify_termination(&st, &cut, 0, 0).finish, "length"));
        VERIFY(!strcmp(classify_termination(&st, &loop, 0, 0).cause, "output_loop"));
        VERIFY(!strcmp(classify_termination(&st, &cb, 0, 1).cause, "cancelled"));
        VERIFY(!on_server_token(4, 3, &st));
        VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).cause, "reasoning_only"));
        const termination failure = classify_termination(&st, &cut, -1, 0);
        VERIFY(!failure.finish);
        send_generation_error(&st, failure.cause);
        close(fd[0]);
        char wire[4096] = {0};
        VERIFY(recv(fd[1], wire, sizeof(wire)-1, MSG_WAITALL) > 0);
        close(fd[1]);
        VERIFY(strstr(wire, "\"error\"") && strstr(wire, "engine_error") && !strstr(wire, "\"tool_calls\""));
        VERIFY(stream ? strstr(wire, "data: [DONE]") != NULL : strstr(wire, "HTTP/1.1 500") != NULL);
        stream_gen_state_cleanup(&st);
    }
    st = base;
    VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st));
    VERIFY(!classify_termination(&st, &eos, 0, 0).finish);
    VERIFY(!on_server_token(2, 2, &st) && st.n_pending == 1 && !st.n_tools);
    finish_chat_tools(&st, &cut);
    VERIFY(!st.n_tools && !strcmp(classify_termination(&st, &cut, 0, 0).finish, "length"));
    finish_chat_tools(&st, &eos);
    VERIFY(st.n_tools == 1 && !strcmp(st.tools[0].arguments_json, "{\"command\":\"123\"}"));
    VERIFY(!strcmp(classify_termination(&st, &eos, 0, 0).finish, "tool_calls"));
    stream_gen_state_cleanup(&st);
    st = base;
    strcpy(st.stops[0], "HALT"); st.stop_lens[0] = 4; st.n_stops = 1;
    const char *stop = "<tool_calls><function=bash><parameter=command>abc</parameter></function>HALT";
    VERIFY(on_server_content(&st, stop, strlen(stop)) && st.hit_stop_seq);
    finish_chat_tools(&st, &cb);
    VERIFY(!st.n_tools && !strcmp(classify_termination(&st, &cb, 0, 0).cause, "stop_sequence"));
    stream_gen_state_cleanup(&st);
    st = base;
    VERIFY(!on_server_token(1, 0, &st) && !on_server_token(0, 1, &st) && !on_server_token(2, 2, &st));
    const char *mixed = "<tool_calls><function=bash><parameter=command>abc</parameter></function></tool_calls>";
    VERIFY(!on_server_content(&st, mixed, strlen(mixed)) && !st.n_tools);
    finish_chat_tools(&st, &eos);
    VERIFY(st.invalid_tool && !st.n_tools && !strcmp(st.tool_issue, "mixed_native_text_batch"));
    stream_gen_state_cleanup(&st);
    for (int thinking = 0; thinking <= 1; thinking++) {
        st = base;
        strcpy(st.stops[0], "123"); st.stop_lens[0] = 3; st.n_stops = 1;
        if (thinking) st.in_think = 1;
        else VERIFY(!on_server_token(1, 0, &st));
        VERIFY(on_server_token(0, 1, &st) && st.hit_stop_seq);
        finish_chat_tools(&st, &cb);
        VERIFY(!st.n_tools && !strcmp(classify_termination(&st, &cb, 0, 0).finish, "length"));
        stream_gen_state_cleanup(&st);
    }
    jval_free(tools);

    const char *results[] = {"{\"content\":\"out\\n<harness>\\n[error] Command exited with code 2\\n</harness>\"}",
        "{\"content\":\"out\\n\\nCommand exited with code 2\"}", "{\"content\":\"Command timed out after 3s\"}",
        "{\"isError\":true}", "{\"content\":\"Command exited with code 0\"}", "{\"content\":\"ordinary output\"}"};
    for (size_t i = 0; i < sizeof(results)/sizeof(*results); i++) {
        jval *msg = json_parse(results[i], strlen(results[i]));
        VERIFY(msg && failed_tool_result(msg) == (i < 4));
        jval_free(msg);
    }
    /* Drive the actual chat history split with a one-symbol BPE vocabulary:
     * token identity is irrelevant, only routing to the penalty window matters. */
    int only_id = 0;
    char *symbol = "x";
    uint16_t one = 1;
    qwen_tokenizer tiny = {.count = 1, .capacity = 1, .table = &only_id,
                           .bytes = &symbol, .lengths = &one};
    for (int i = 0; i < 256; i++) tiny.byte_to_cp[i] = 'x';
    for (int failed = 0; failed <= 1; failed++) {
        char body[512];
        snprintf(body, sizeof(body), "{\"messages\":[{\"role\":\"user\",\"content\":\"status\"},"
                 "{\"role\":\"assistant\",\"tool_calls\":[{\"function\":{\"name\":\"bash\",\"arguments\":\"{}\"}}]},"
                 "{\"role\":\"tool\",\"content\":\"out%s\"}]}",
                 failed ? "\\n<harness>\\n[error] Command exited with code 2\\n</harness>" : "");
        jval *req = json_parse(body, strlen(body));
        tok_vec prompt = {0}, prior = {0}, same = {0};
        int thinking = 0;
        VERIFY(req && !encode_chat_prompt(NULL, &tiny, &sp, NULL, req, "low", &prompt,
                                         &prior, &same, &thinking, NULL, NULL, NULL, NULL, NULL));
        VERIFY(thinking && (failed ? (prior.len && !same.len) : (same.len && !prior.len)));
        free(prompt.ids); free(prior.ids); free(same.ids);
        jval_free(req);
    }
    const char *continuations[] = {
        "{\"role\":\"assistant\",\"content\":\"    return    \"}",
        "{\"role\":\"assistant\",\"content\":\"return\"}",
        "{\"role\":\"user\",\"content\":\"return\"}",
        "{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[{}]}",
        "{\"role\":\"assistant\",\"content\":\"x\"}",
    };
    for (size_t i = 0; i < sizeof(continuations)/sizeof(*continuations); i++) {
        char body[512];
        snprintf(body, sizeof(body), "{\"messages\":[{\"role\":\"user\",\"content\":\"code\"},%s],"
                 "\"continue_final_message\":true,\"add_generation_prompt\":%s}",
                 continuations[i], i == 4 ? "true" : "false");
        jval *req = json_parse(body, strlen(body));
        tok_vec prompt = {0}, prior = {0}, same = {0};
        int thinking = 1;
        int rc = encode_chat_prompt(NULL, &tiny, &sp, NULL, req, "low", &prompt,
                                    &prior, &same, &thinking, NULL, NULL, NULL, NULL, NULL);
        VERIFY(req && (i < 2 ? !rc : rc != 0));
        if (!rc) {
            size_t n = i ? 6 : 14;
            VERIFY(!thinking && !same.len && !prior.len && prompt.len > n);
            VERIFY(prompt.ids[prompt.len - n - 1] == sp.id_think_end);
            for (size_t k = prompt.len - n; k < prompt.len; k++) VERIFY(!prompt.ids[k]);
        }
        free(prompt.ids); free(prior.ids); free(same.ids); jval_free(req);
    }
    const char *steps = "{\"messages\":[{\"role\":\"user\",\"content\":\"code\"},"
                        "{\"role\":\"assistant\",\"content\":\"ab\"},{\"role\":\"tool\",\"content\":\"ok\"},"
                        "{\"role\":\"assistant\",\"content\":\"cd\"}]}";
    jval *history = json_parse(steps, strlen(steps));
    tok_vec prompt = {0}, same = {0};
    int thinking = 0;
    VERIFY(history && !encode_chat_prompt(NULL, &tiny, &sp, NULL, history, "low", &prompt,
                                          NULL, &same, &thinking, NULL, NULL, NULL, NULL, NULL));
    VERIFY(thinking && same.len == 5 && same.ids[2] == -1);
    for (size_t k = 0; k < prompt.len; k++) VERIFY(prompt.ids[k] >= 0);
    free(prompt.ids); free(same.ids); jval_free(history);
    puts("PASS: continuation bytes, rejected ambiguous prompts, DRY bitmap and isolated tool spans");
    const char *options[] = {"", ",\"tools\":[{}],\"tool_call_end_token_ids\":[]", ",\"stop\":\"END\"",
        ",\"reasoning_format\":\"none\"", ",\"end_think_on_eos\":false", ",\"response_format\":{}"};
    qwen4_generate_params gp = {.starts_in_think = 1, .temperature = 0.6f, .thinking_budget = -1};
    for (size_t i = 0; i < sizeof(options)/sizeof(*options); i++) {
        char req[200];
        snprintf(req, sizeof(req), "{\"messages\":[{\"role\":\"user\"}]%s}", options[i]);
        jval *obj = json_parse(req, strlen(req));
        VERIFY(obj && allow_initial_think_exit(obj, &gp) == (i == 0));
        jval_free(obj);
    }
    puts("PASS: native tool validation, termination, SSE/JSON errors, failed retries and reasoning gates");
#undef VERIFY
    return 0;
}

static int run_tool_xml_self_tests(void) {
    if (test_termination()) return 1;
    const char *tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"},"
        "\"timeout\":{\"anyOf\":[{\"type\":\"number\"}],\"nullable\":true}}}}}]";
    jval *tools = json_parse(tools_json, strlen(tools_json));
    if (!tools) return 1;

    /* 1. Transcript 1 (`ea0c6ac8`): prose + `<br>` tags + closed `<tool_calls>` streamed in 3B slices */
    const char *sample1 =
        "I'll help you create a cinematic rendering.\n\n<br>\n\nLet me explore.\n\n"
        "<tool_calls>\n<block>\n<invoke name=\"bash\">\n"
        "<parameter name=\"command\">ls -la /home/me/ 2>/dev/null && echo \"---\"</parameter>\n"
        "</invoke>\n</block>\n<block>\n<invoke name=\"bash\">\n"
        "<parameter name=\"command\">which blender 2>/dev/null</parameter>\n"
        "<parameter name=\"timeout\">10</parameter>\n"
        "</invoke>\n</block>\n</tool_calls>\n";
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) { jval_free(tools); return 1; }
    stream_gen_state st = { .is_chat = 1, .stream = 1, .client_fd = sv[0], .req_id = "t1",
                            .model_name = "m", .request_tools = tools };
    int stopped = 0;
    for (size_t i = 0, n = strlen(sample1); i < n && !stopped; i += 3) {
        size_t step = n - i < 3 ? n - i : 3;
        stopped = on_server_content(&st, sample1 + i, step);
    }
    if (st.n_tools) return 1;
    finish_chat_tools(&st, &(qwen4_generate_result){.stopped_eos = 1});
    close(sv[0]);
    char wire[8192];
    size_t wlen = 0;
    for (;;) {
        ssize_t r = recv(sv[1], wire + wlen, sizeof(wire) - 1u - wlen, 0);
        if (r <= 0) break;
        wlen += (size_t) r;
        if (wlen + 1u >= sizeof(wire)) break;
    }
    close(sv[1]);
    wire[wlen] = '\0';
    int ok1 = !stopped && st.n_tools == 2 &&
              st.content_buf.data != NULL &&
              strstr(st.content_buf.data, "<br>") != NULL &&
              strstr(st.content_buf.data, "<tool_calls>") == NULL &&
              strstr(wire, "invoke") == NULL &&
              strcmp(st.tools[0].name, "bash") == 0 &&
              strstr(st.tools[0].arguments_json, "2>/dev/null && echo") != NULL &&
              strstr(st.tools[1].arguments_json, "\"timeout\":10") != NULL &&
              strstr(wire, "\"id\":\"call_t1_0\"") != NULL &&
              strstr(wire, "\"id\":\"call_t1_1\"") != NULL;
    stream_gen_state_cleanup(&st);
    if (!ok1) { fprintf(stderr, "[self-test] FAIL case 1\n"); jval_free(tools); return 1; }

    /* 2. Transcript 2 (`2adebe85` / `chatcmpl-1`): prose + 3 `<block><invoke>` calls missing
     *    intermediate `</block>` AND missing outer `</tool_calls>` before `<|im_end|>` EOS! */
    const char *sample2 =
        "Let me re-run the search for the Christmas tree files and check Blender availability.\n"
        "<tool_calls>\n"
        "<block>\n<invoke name=\"bash\">\n"
        "<parameter name=\"command\">ls -la /home/me/ | head -40</parameter>\n"
        "</invoke>\n"
        "<block>\n<invoke name=\"bash\">\n"
        "<parameter name=\"command\">find /home/me -maxdepth 4 \\( -iname \"*christmas*\" -o -iname \"*xmas*\" \\) 2>/dev/null</parameter>\n"
        "</invoke>\n"
        "<block>\n<invoke name=\"bash\">\n"
        "<parameter name=\"command\">which blender; blender --version 2>/dev/null | head -3</parameter>\n"
        "</invoke>\n</block>";
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) { jval_free(tools); return 1; }
    memset(&st, 0, sizeof(st));
    st.is_chat = 1; st.stream = 1; st.client_fd = sv[0]; st.req_id = "t2"; st.model_name = "m";
    st.request_tools = tools;
    int premature_stop = 0;
    for (size_t i = 0, n = strlen(sample2); i < n; i += 5) {
        size_t step = n - i < 5 ? n - i : 5;
        if (on_server_content(&st, sample2 + i, step) != 0) { premature_stop = 1; break; }
    }
    const char *unused_close = NULL;
    ssize_t tag_off = find_unquoted_tool_xml_start(st.content_buf.data, st.content_buf.len, 0, &unused_close);
    int eos_emitted = (tag_off > 0) ? try_emit_text_tool_calls(&st, (size_t) tag_off, 1) : 0;
    close(sv[0]);
    wlen = 0;
    for (;;) {
        ssize_t r = recv(sv[1], wire + wlen, sizeof(wire) - 1u - wlen, 0);
        if (r <= 0) break;
        wlen += (size_t) r;
        if (wlen + 1u >= sizeof(wire)) break;
    }
    close(sv[1]);
    wire[wlen] = '\0';
    int ok2 = !premature_stop && eos_emitted == 1 && st.n_tools == 3 &&
              strstr(wire, "invoke") == NULL &&
              strstr(st.content_buf.data, "Let me re-run the search") != NULL &&
              strstr(st.content_buf.data, "<tool_calls>") == NULL &&
              strstr(st.tools[1].arguments_json, "-maxdepth 4") != NULL &&
              strstr(wire, "\"id\":\"call_t2_2\"") != NULL;
    stream_gen_state_cleanup(&st);
    if (!ok2) { fprintf(stderr, "[self-test] FAIL case 2\n"); jval_free(tools); return 1; }

    /* 3. Code-fenced and inline-backtick `<tool_calls>` examples MUST remain visible text! */
    memset(&st, 0, sizeof(st));
    st.is_chat = 1;
    st.request_tools = tools;
    const char *fenced =
        "Use `<tool_calls>` only in docs:\n```xml\n"
        "<tool_calls><block><invoke name=\"bash\"><parameter name=\"command\">id</parameter></invoke></block></tool_calls>\n```";
    (void) on_server_content(&st, fenced, strlen(fenced));
    int ok3 = (st.n_tools == 0 && st.content_buf.len == strlen(fenced));
    stream_gen_state_cleanup(&st);
    if (!ok3) { fprintf(stderr, "[self-test] FAIL case 3\n"); jval_free(tools); return 1; }

    /* 4. Reject undeclared tools and mid-parameter truncation. A complete call
     * with a schema type mismatch is passed on for the caller to validate. */
    parsed_tool_call bad[MAX_TOOL_CALLS];
    int count = 0;
    const char *undeclared =
        "<tool_calls><block><invoke name=\"rm\"><parameter name=\"command\">x</parameter>"
        "</invoke></block></tool_calls>";
    int r_und = parse_text_tool_calls(undeclared, tools, 1, bad, &count);

    const char *truncated = "<tool_calls><block><invoke name=\"bash\"><parameter name=\"command\">ls";
    int r_trunc = parse_text_tool_calls(truncated, tools, 1, bad, &count);

    const char *wrong_type =
        "<tool_calls><block><invoke name=\"bash\"><parameter name=\"timeout\">\"10\"</parameter>"
        "</invoke></block></tool_calls>";
    tool_parse_diag wdiag = {0};
    int r_wtype = parse_text_tool_calls_ex(wrong_type, tools, 1, bad, &count, &wdiag);
    int ok_wtype = r_wtype == 0 && count == 1 && wdiag.schema_mismatch &&
                   strcmp(bad[0].arguments_json, "{\"timeout\":\"10\"}") == 0;
    free_parsed_tool_calls(bad, count);
    count = 0;
    if (r_und == 0 || r_trunc == 0 || !ok_wtype) {
        fprintf(stderr, "[self-test] FAIL case 4\n");
        jval_free(tools);
        return 1;
    }

    /* 5. Bare `<invoke>` at byte 0, `<antml:...>`, and plain-text `<tool_call><function=...>`. */
    parsed_tool_call good[MAX_TOOL_CALLS];
    const char *bare_invoke =
        "<invoke name='bash'><parameter name='command'>pwd</parameter></invoke>";
    int r_bare = parse_text_tool_calls(bare_invoke, tools, 1, good, &count);
    int ok_bare = (r_bare == 0 && count == 1 && strstr(good[0].arguments_json, "\"pwd\"") != NULL);
    free_parsed_tool_calls(good, count);

    const char *antml =
        "<antml:function_calls><antml:invoke name=\"bash\">"
        "<antml:parameter name=\"command\">\necho hi\n</antml:parameter>"
        "</antml:invoke></antml:function_calls>";
    int r_ant = parse_text_tool_calls(antml, tools, 0, good, &count);
    int ok_ant = (r_ant == 0 && count == 1 && strcmp(good[0].arguments_json, "{\"command\":\"echo hi\"}") == 0);
    free_parsed_tool_calls(good, count);

    const char *plain_qwen =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls /tmp\n</parameter>\n</function>\n</tool_call>";
    int r_pq = parse_text_tool_calls(plain_qwen, tools, 0, good, &count);
    int ok_pq = (r_pq == 0 && count == 1 && strcmp(good[0].arguments_json, "{\"command\":\"ls /tmp\"}") == 0);
    free_parsed_tool_calls(good, count);

    const char *asymmetric_qwen =
        "<tool_call>\n<function=bash>\n<parameter=command>\nls -la /home/me/\n</parameter>\n</function>\n";
    int r_asym = parse_text_tool_calls(asymmetric_qwen, tools, 1, good, &count);
    int ok_asym = (r_asym == 0 && count == 1 && strcmp(good[0].arguments_json, "{\"command\":\"ls -la /home/me/\"}") == 0);
    free_parsed_tool_calls(good, count);

    jval_free(tools);
    if (!ok_bare || !ok_ant || !ok_pq || !ok_asym) {
        fprintf(stderr, "[self-test] FAIL case 5\n");
        return 1;
    }

    /* 6. `n_predict: 0` / `max_tokens: 0` Web UI `preEncode` probe vs `-1`/omitted automatic chat limits. */
    const char *s_z0 = "{\"n_predict\":0,\"stream\":false}";
    const char *s_z1 = "{\"max_tokens\":0}";
    const char *s_z2 = "{\"max_tokens\":-1}";
    const char *s_z3 = "{\"messages\":[]}";
    jval *z0 = json_parse(s_z0, strlen(s_z0));
    jval *z1 = json_parse(s_z1, strlen(s_z1));
    jval *z2 = json_parse(s_z2, strlen(s_z2));
    jval *z3 = json_parse(s_z3, strlen(s_z3));
    int ok_zero = (z0 && is_explicit_zero_predict(z0) == 1 &&
                   z1 && is_explicit_zero_predict(z1) == 1 &&
                   z2 && is_explicit_zero_predict(z2) == 0 &&
                   z3 && is_explicit_zero_predict(z3) == 0);
    server_ctx *test_srv = calloc(1, sizeof(*test_srv));
    if (!test_srv) return 1;
    test_srv->session.capacity = 131072;
    test_srv->think_loop_break = 1;
    qwen4_generate_params cfg;
    fill_sampling_params(test_srv, z2, 31448, 1, 1, &cfg);
    if (cfg.max_tokens != 131072 - 31448 || cfg.thinking_budget != -1) return 1;
    fill_sampling_params(test_srv, z3, 31448, 1, 1, &cfg);
    if (cfg.max_tokens != 131072 - 31448 || cfg.thinking_budget != -1) return 1;
    const char *explicit = "{\"temperature\":0,\"thinking_budget_tokens\":7,\"max_tokens\":9000}";
    jval *limits = json_parse(explicit, strlen(explicit));
    if (!limits) return 1;
    fill_sampling_params(test_srv, limits, 31448, 1, 1, &cfg);
    if (!cfg.output_loop_break || cfg.thinking_budget != 7 || cfg.max_tokens != 9000 ||
        qwen4_params_has_penalties(&cfg)) return 1;
    fill_sampling_params(test_srv, limits, 131060, 1, 1, &cfg);
    if (cfg.max_tokens != 12) return 1;
    jval_free(limits);
    test_srv->default_presence_pen = 0.6f;
    test_srv->default_dry_mult = 0.85f;
    test_srv->enable_mtp = test_srv->mtp_ready = test_srv->enable_ngram = 1;
    const char *neutral = "{\"temperature\":0.6,\"backend_sampling\":true,\"dry_multiplier\":0,"
                          "\"repeat_last_n\":12,\"dry_penalty_last_n\":21,\"repeat_penalty\":1,"
                          "\"presence_penalty\":0,\"frequency_penalty\":0,\"enable_mtp\":false,\"enable_ngram\":false}";
    limits = json_parse(neutral, strlen(neutral));
    if (!limits) return 1;
    fill_sampling_params(test_srv, limits, 1681, 1, 1, &cfg);
    jval_free(limits);
    if (qwen4_params_has_penalties(&cfg) || cfg.enable_mtp || cfg.enable_ngram ||
        cfg.dry_penalty_last_n != 21 || cfg.penalty_last_n != 12 || !cfg.output_loop_break) return 1;
    if (!path_is_safe_rel("_app/immutable/integrity-af01/chunks/D_JBaYyZ.js") ||
        path_is_safe_rel("_app/immutable/../bad")) return 1;
    request_stop(&test_srv->session, STOP_COMPLETION);
    request_stop(&test_srv->session, STOP_WRITE);
    if (test_srv->session.cancel_requested != STOP_COMPLETION) return 1;
    strcpy(test_srv->active_req_id, "chatcmpl-1");
    if (stream_matches(test_srv, "/v1/stream", NULL) ||
        stream_matches(test_srv, "/v1/stream", "conv_id=a%3A%3Amodel") ||
        !stream_matches(test_srv, "/v1/stream/chatcmpl-1", NULL) ||
        stream_matches(test_srv, "/v1/stream/chatcmpl-2", NULL) ||
        stream_matches(test_srv, "/v1/stream", "conv_id=b%3A%3Amodel") ||
        stream_matches(test_srv, "/v1/stream", "conv_id=a%")) return 1;
    free(test_srv);
    puts("PASS: context-only defaults, explicit limits and greedy protection");
    jval_free(z0); jval_free(z1); jval_free(z2); jval_free(z3);
    if (!ok_zero) {
        fprintf(stderr, "[self-test] FAIL case 6 (is_explicit_zero_predict)\n");
        return 1;
    }
    jval id = { .type = J_NUM, .nval = 1e100 };
    if (json_token_id(&id, 10) != -1) return 1;
    id.nval = 1.5;
    if (json_token_id(&id, 10) != -1) return 1;
    id.nval = 9;
    if (json_token_id(&id, 10) != 9 || json_token_id(&id, 9) != -1) return 1;
    int ids[] = {7, 9};
    qwen4_session cached = { .tokens = ids, .n_cached = 2, .last_vis_hash = 42 };
    if (!preencode_hit(&cached, ids, 2, 42) || preencode_hit(&cached, ids, 2, 43) ||
        preencode_hit(&cached, ids, 2, 0) || preencode_hit(&cached, ids, 3, 42)) {
        fprintf(stderr, "[self-test] FAIL preencode visual identity\n");
        return 1;
    }
    /* A browser may replay old tool IDs after a restart. The ID alone
     * cannot authorise replacing historical content with a new reply. */
    assistant_reply_entry entries[REPLY_CACHE_SLOTS] = {0};
    entries[0] = (assistant_reply_entry){ .valid = 1, .n_tools = 2,
        .request_id = "chatcmpl-1", .content = "new", .content_len = 3,
        .tools = {{"test", "{}"}, {"read", "{}"}}, .reasoning = "", .reasoning_len = 0 };
    const char *sample_calls = "[{\"id\":\"call_chatcmpl-1_0\",\"function\":{\"name\":\"test\",\"arguments\":\"{}\"}},"
                               "{\"id\":\"call_chatcmpl-1_1\",\"function\":{\"name\":\"read\",\"arguments\":{}}}]";
    jval *calls = json_parse(sample_calls, strlen(sample_calls));
    if (!calls || lookup_reply_cache(entries, calls, 1, " new ", 5, "", 0) ||
        lookup_reply_cache(entries, calls, 1, "old", 3, "", 0) ||
        lookup_reply_cache(entries, calls, 1, "new", 3, "old", 3) ||
        !lookup_reply_cache(entries, calls, 1, "new", 3, "", 0)) return 1;
    entries[0].tools[1].arguments_json = "{\"a\":1}";
    if (lookup_reply_cache(entries, calls, 1, "new", 3, "", 0)) return 1;
    jval_free(calls);
    const char *probe = "{\"n_predict\":0}";
    jval *bg = json_parse(probe, strlen(probe));
    int append[] = {7, 9, 3}, edit[] = {7, 8, 3};
    if (!bg || !conflicting_probe(&cached, bg, edit, 3, 42) ||
        !conflicting_probe(&cached, bg, append, 3, 43) ||
        conflicting_probe(&cached, bg, append, 3, 42)) return 1;
    jval_free(bg);
    {
        size_t cl = 99;
        const char *h_ok  = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 42 \r\n\r\n";
        const char *h_dup = "POST /x HTTP/1.1\r\nContent-Length: 4\r\nContent-Length: 8\r\n\r\n";
        const char *h_neg = "POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\n";
        const char *h_gar = "POST /x HTTP/1.1\r\nContent-Length: 12abc\r\n\r\n";
        const char *h_te  = "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n";
        if (parse_http_body_framing(h_ok, strlen(h_ok), &cl) != 0 || cl != 42 ||
            parse_http_body_framing(h_dup, strlen(h_dup), &cl) != -400 ||
            parse_http_body_framing(h_neg, strlen(h_neg), &cl) != -400 ||
            parse_http_body_framing(h_gar, strlen(h_gar), &cl) != -400 ||
            parse_http_body_framing(h_te, strlen(h_te), &cl) != -501) {
            fprintf(stderr, "[self-test] FAIL HTTP body framing validation\n");
            return 1;
        }
    }
    puts("PASS: reply identity, HTTP framing, and background prefix protection");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_tool_xml_self_tests();
    }
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    qwen4_setup_omp_topology(argv, "300000");
    /* Default server context window to 128K (131072) unless overridden by QWEN4_CTX_SIZE / --ctx-size */
    setenv("QWEN4_CTX_SIZE", "131072", 0);

    if (pin_perf_cores() != 0) {
        fprintf(stderr, "engine_server: warning: could not pin performance CPUs: %s\n", strerror(errno));
    }

    const char *host = "0.0.0.0";
    int port = 9932;
    const char *api_key = NULL;
    const char *model_id = "qwen4-35b-a3b";
    const char *default_effort = "low";
    const char *mtp_model = NULL;
    const char *mmproj_model = NULL;
    const char *warmup_file = NULL;
    int compact_mmproj = 0;
    const char *spec_type = NULL;
    const char *webui_arg = NULL;
    const char *agent_sandbox_arg = NULL;
    int enable_webui = 1;
    int ui_agent = 1;
    int agent_enabled = 0;
    int no_mtp = 0, no_mmproj = 0, no_warmup = 0;
    int compact_hc = 1;
    {
        const char *chc_env = getenv("QWEN4_COMPACT_HC");
        if (chc_env && (strcmp(chc_env, "0") == 0 || strcasecmp(chc_env, "false") == 0)) {
            compact_hc = 0;
        }
        const char *ea = getenv("LLAMA_ARG_AGENT");
        if (!ea || !ea[0]) ea = getenv("QWEN4_AGENT");
        if (ea && (strcmp(ea, "1") == 0 || strcasecmp(ea, "true") == 0)) {
            agent_enabled = 1;
        }
    }
    int cpu_only = 0;
    int use_npu = npu_default_enabled();
    int use_xe = gpu_default_enabled();
    int ngram_n = 6;
    int ngram_m = 127;
    int ngram_adaptive = 1;
    int ngram_rank = 1;
    int mtp_draft_max = 2;
    float default_temp = -1.0f;
    float default_presence_pen = 0.0f;
    float default_dry_mult = 0.0f;
    int think_loop_break = 1;
    const char *paths[3] = {NULL, NULL, NULL};
    int npaths = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--api-key") == 0 && i + 1 < argc) {
            api_key = argv[++i];
        } else if ((strcmp(argv[i], "--alias") == 0 || strcmp(argv[i], "--model-id") == 0) && i + 1 < argc) {
            model_id = argv[++i];
        } else if (strcmp(argv[i], "--reasoning-effort") == 0 && i + 1 < argc) {
            default_effort = argv[++i];
        } else if ((strcmp(argv[i], "--webui-dir") == 0 || strcmp(argv[i], "--path") == 0) && i + 1 < argc) {
            webui_arg = argv[++i];
            enable_webui = 1;
        } else if (strcmp(argv[i], "--webui") == 0 || strcmp(argv[i], "--ui") == 0) {
            enable_webui = 1;
        } else if (strcmp(argv[i], "--no-webui") == 0 || strcmp(argv[i], "--no-ui") == 0) {
            enable_webui = 0;
        } else if (strcmp(argv[i], "--ui-agent") == 0) {
            ui_agent = 1;
        } else if (strcmp(argv[i], "--no-ui-agent") == 0) {
            ui_agent = 0;
        } else if (strcmp(argv[i], "--agent") == 0 || strcmp(argv[i], "-ag") == 0) {
            agent_enabled = 1;
            ui_agent = 1;
        } else if (strcmp(argv[i], "--no-agent") == 0 || strcmp(argv[i], "-no-ag") == 0) {
            agent_enabled = 0;
        } else if (strcmp(argv[i], "--agent-sandbox") == 0 && i + 1 < argc) {
            agent_sandbox_arg = argv[++i];
        } else if ((strcmp(argv[i], "--mtp-model") == 0 ||
                    strcmp(argv[i], "--spec-draft-model") == 0 ||
                    strcmp(argv[i], "-md") == 0) && i + 1 < argc) {
            mtp_model = argv[++i];
            no_mtp = 0;
        } else if (strcmp(argv[i], "--no-mtp") == 0) {
            no_mtp = 1;
            mtp_model = NULL;
        } else if ((strcmp(argv[i], "--mmproj") == 0 || strcmp(argv[i], "-mm") == 0) && i + 1 < argc) {
            mmproj_model = argv[++i];
            no_mmproj = 0;
        } else if (strcmp(argv[i], "--no-mmproj") == 0) {
            no_mmproj = 1;
            mmproj_model = NULL;
        } else if (strcmp(argv[i], "--ple") == 0 && i + 1 < argc) {
            setenv("QWEN4_PLE_PATH", argv[++i], 1);
        } else if (strcmp(argv[i], "--compact-mmproj") == 0) {
            compact_mmproj = 1;
        } else if (strcmp(argv[i], "--compact-mmproj-q2k") == 0) {
            compact_mmproj = 2;
        } else if (strcmp(argv[i], "--warmup-file") == 0 && i + 1 < argc) {
            warmup_file = argv[++i];
            no_warmup = 0;
        } else if (strcmp(argv[i], "--no-warmup") == 0) {
            no_warmup = 1;
        } else if (strcmp(argv[i], "--spec-type") == 0 && i + 1 < argc) {
            spec_type = argv[++i];
        } else if (strcmp(argv[i], "--ngram-n") == 0 && i + 1 < argc) {
            ngram_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ngram-m") == 0 && i + 1 < argc) {
            ngram_m = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-ngram-adaptive") == 0) {
            ngram_adaptive = 0;
        } else if (strcmp(argv[i], "--no-ngram-rank") == 0) {
            ngram_rank = 0;
        } else if (strcmp(argv[i], "--mtp-draft-max") == 0 && i + 1 < argc) {
            mtp_draft_max = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "--default-temp") == 0 || strcmp(argv[i], "--temp") == 0) && i + 1 < argc) {
            default_temp = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) {
            default_presence_pen = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--dry-multiplier") == 0 && i + 1 < argc) {
            default_dry_mult = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--no-think-loop-break") == 0) {
            think_loop_break = 0;
        } else if ((strcmp(argv[i], "--ctx-size") == 0 || strcmp(argv[i], "-c") == 0) && i + 1 < argc) {
            setenv("QWEN4_CTX_SIZE", argv[++i], 1);
        } else if (strcmp(argv[i], "--npu") == 0) {
            use_npu = 1;
        } else if (strcmp(argv[i], "--xe") == 0 || strcmp(argv[i], "--gpu") == 0) {
            use_xe = 1;
        } else if (strcmp(argv[i], "--no-xe") == 0) {
            use_xe = 0;
        } else if (strcmp(argv[i], "--no-npu") == 0) {
            use_npu = 0;
        } else if (strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = 1;
        } else if (strcmp(argv[i], "--compact-hc") == 0) {
            compact_hc = 1;
        } else if (strcmp(argv[i], "--no-compact-hc") == 0) {
            compact_hc = 0;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("usage: %s [--host 0.0.0.0] [--port 9932] [--api-key KEY] [--alias NAME]\n"
                   "          [--ctx-size N] [--reasoning-effort off|low|high|xhigh]\n"
                   "          [--webui-dir <dir>] [--webui | --no-webui] [--ui-agent | --no-ui-agent]\n"
                   "          [--agent | --no-agent] [--agent-sandbox <dir>]\n"
                   "          [--mtp-model <mtp.gguf> | --no-mtp] [--mtp-draft-max N]\n"
                   "          [--mmproj <mmproj.gguf> | --no-mmproj] [--compact-mmproj] [--ple <engram.gguf>]\n"
                   "          [--warmup-file <file> | --no-warmup]\n"
                   "          [--default-temp F] [--presence-penalty F] [--dry-multiplier F] [--no-think-loop-break]\n"
                   "          [--spec-type ngram-simple,draft-mtp] [--ngram-n N] [--ngram-m M]\n"
                   "          [--no-ngram-adaptive] [--no-ngram-rank]\n"
                   "          [--gpu | --xe | --no-xe] [--npu] [--cpu-only] [--compact-hc | --no-compact-hc]\n"
                   "          <shard1.gguf> <shard2.gguf> <shard3.gguf>\n",
                   argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "engine_server: unknown option '%s'\n", argv[i]);
            return 2;
        } else if (npaths < 3) {
            paths[npaths++] = argv[i];
        } else {
            fprintf(stderr, "engine_server: too many shard paths\n");
            return 2;
        }
    }

    if (npaths < 1 || npaths > 3 || port <= 0 || port > 65535) {
        fprintf(stderr,
                "usage: %s [--host 0.0.0.0] [--port 9932] [--api-key KEY] [--alias NAME]\n"
                "          [--ctx-size N] [--reasoning-effort off|low|high|xhigh]\n"
                "          [--webui-dir <dir>] [--webui | --no-webui] [--ui-agent | --no-ui-agent]\n"
                "          [--agent | --no-agent] [--agent-sandbox <dir>]\n"
                "          [--mtp-model <mtp.gguf>] [--mtp-draft-max N]\n"
                "          [--mmproj <mmproj.gguf>] [--compact-mmproj] [--ple <engram.gguf>] [--warmup-file <file>]\n"
                "          [--default-temp F] [--presence-penalty F] [--dry-multiplier F] [--no-think-loop-break]\n"
                "          [--spec-type ngram-simple,draft-mtp] [--ngram-n N] [--ngram-m M]\n"
                "          [--no-ngram-adaptive] [--no-ngram-rank]\n"
                "          [--npu] [--gpu | --xe] [--cpu-only] [--compact-hc]\n"
                "          <shard1.gguf> <shard2.gguf> <shard3.gguf>\n",
                argv[0]);
        return 2;
    }

    if (compact_hc) setenv("QWEN4_COMPACT_HC", "1", 1);
    else unsetenv("QWEN4_COMPACT_HC");
    (void) qwen4_refresh_compact_hc();

    /* Auto-discover sibling `mtp-Qwen4-35B-A3B-Q8_0.gguf` & `mmproj-Qwen4-35B-A3B-Q8_0.gguf`
     * next to the primary shard when omitted on the CLI (`--no-mtp` / `--no-mmproj` opt out). */
    char auto_mtp_path[PATH_MAX] = "";
    char auto_mmproj_path[PATH_MAX] = "";
    {
        const char *sl = strrchr(paths[0], '/');
        if (sl && sl > paths[0]) {
            size_t dlen = (size_t)(sl - paths[0]);
            if (!mtp_model && !no_mtp && (!spec_type || strcmp(spec_type, "none") != 0) &&
                dlen + 40u < sizeof(auto_mtp_path)) {
                snprintf(auto_mtp_path, sizeof(auto_mtp_path),
                         "%.*s/mtp-Qwen4-35B-A3B-Q8_0.gguf", (int) dlen, paths[0]);
                if (access(auto_mtp_path, R_OK) == 0) mtp_model = auto_mtp_path;
            }
            if (!mmproj_model && !no_mmproj && dlen + 44u < sizeof(auto_mmproj_path)) {
                snprintf(auto_mmproj_path, sizeof(auto_mmproj_path),
                         "%.*s/mmproj-Qwen4-35B-A3B-Q8_0.gguf", (int) dlen, paths[0]);
                if (access(auto_mmproj_path, R_OK) == 0) mmproj_model = auto_mmproj_path;
            }
        }
    }

    if (cpu_only) use_npu = use_xe = 0;
    if (getenv("QWEN4_NO_NPU")) use_npu = 0;
    if (getenv("QWEN4_NO_XE"))  use_xe  = 0;
    if (use_xe && gpu_enable() != 0)
        fprintf(stderr, "GPU backend unavailable in this build; using CPU for GPU operations\n");
    server_ctx *srv = calloc(1, sizeof(*srv));
    if (!srv) return 1;
    struct timespec started = {0};
    clock_gettime(CLOCK_REALTIME, &started);
    srv->start_ns = (uint64_t)started.tv_sec * 1000000000u + (uint64_t)started.tv_nsec;
    srv->req_seq = 0;
    srv->is_processing = 0;
    pthread_mutex_init(&srv->infer_lock, NULL);
    srv->model_id           = model_id;
    srv->model_path_primary = paths[0];
    srv->api_key            = api_key;
    srv->default_effort     = default_effort;
    srv->ui_agent           = agent_enabled ? 1 : ui_agent;
    srv->agent_enabled      = agent_enabled;
    if (agent_enabled) {
        if (qwen4_agent_sandbox_init(&srv->agent_sandbox, agent_sandbox_arg) != 0) {
            fprintf(stderr, "engine_server: failed to initialize --agent write sandbox\n");
            pthread_mutex_destroy(&srv->infer_lock);
            free(srv);
            return 1;
        }
        fprintf(stderr, "engine_server: --agent enabled (tools=bash,read,write,edit, sandbox=%s, landlock_abi=%d)\n",
                srv->agent_sandbox.root, srv->agent_sandbox.landlock_abi);
    }
    srv->enable_ngram       = 1;
    srv->enable_mtp         = (mtp_model && mtp_model[0]) ? 1 : 0;
    srv->mtp_draft_max      = mtp_draft_max;
    srv->default_temp       = default_temp;
    srv->default_presence_pen = default_presence_pen;
    srv->default_dry_mult   = default_dry_mult >= 0.0f ? default_dry_mult : 0.0f;
    srv->think_loop_break   = think_loop_break;
    qwen4_ngram_config_default(&srv->ngram_cfg);
    srv->ngram_cfg.size_ngram = (uint16_t) ngram_n;
    srv->ngram_cfg.size_mgram = (uint16_t) ngram_m;
    srv->ngram_cfg.adaptive   = ngram_adaptive;
    srv->ngram_cfg.rank       = ngram_rank;

    if (enable_webui && resolve_webui_dir(webui_arg, argv[0], srv->webui_dir)) {
        srv->webui_enabled = 1;
    }

    if (spec_type && spec_type[0]) {
        srv->enable_ngram = strstr(spec_type, "ngram") != NULL;
        srv->enable_mtp   = strstr(spec_type, "mtp") != NULL;
        if (strcmp(spec_type, "none") == 0) {
            srv->enable_ngram = 0;
            srv->enable_mtp = 0;
        }
    }

    if (gguf_set_open(&srv->set, paths, npaths) != 0) {
        fprintf(stderr, "engine_server: failed to open GGUF shards\n");
        pthread_mutex_destroy(&srv->infer_lock);
        free(srv);
        return 1;
    }
    for (int s = 0; s < srv->set.n_shards; s++) {
        if (gguf_get_str(&srv->set.shards[s], "tokenizer.chat_template",
                         &srv->chat_template_str, &srv->chat_template_len) == 0) {
            break;
        }
    }

    if (tokenizer_init(&srv->tokenizer, &srv->set) != 0 ||
        init_special_ids(&srv->tokenizer, &srv->sp) != 0) {
        fprintf(stderr, "engine_server: tokenizer/special-token initialization failed\n");
        tokenizer_cleanup(&srv->tokenizer);
        gguf_set_close(&srv->set);
        pthread_mutex_destroy(&srv->infer_lock);
        free(srv);
        return 1;
    }
    srv->mtp_model_path = mtp_model;
    srv->mmproj_path    = mmproj_model;
    srv->compact_mmproj = compact_mmproj;
    pthread_mutex_init(&srv->exec_mu, NULL);
    pthread_cond_init(&srv->exec_cv_req, NULL);
    pthread_cond_init(&srv->exec_cv_done, NULL);
    if (pthread_create(&srv->exec_thread, NULL, infer_exec_worker_main, srv) != 0) {
        fprintf(stderr, "engine_server: failed to spawn inference worker thread\n");
        pthread_cond_destroy(&srv->exec_cv_done);
        pthread_cond_destroy(&srv->exec_cv_req);
        pthread_mutex_destroy(&srv->exec_mu);
        tokenizer_cleanup(&srv->tokenizer);
        gguf_set_close(&srv->set);
        pthread_mutex_destroy(&srv->infer_lock);
        free(srv);
        return 1;
    }
    srv->exec_alive = 1;
    pthread_mutex_lock(&srv->exec_mu);
    while (!srv->exec_init_done) {
        pthread_cond_wait(&srv->exec_cv_done, &srv->exec_mu);
    }
    int init_rc = srv->exec_init_rc;
    pthread_mutex_unlock(&srv->exec_mu);
    if (init_rc != 0) {
        pthread_join(srv->exec_thread, NULL);
        srv->exec_alive = 0;
        pthread_cond_destroy(&srv->exec_cv_done);
        pthread_cond_destroy(&srv->exec_cv_req);
        pthread_mutex_destroy(&srv->exec_mu);
        tokenizer_cleanup(&srv->tokenizer);
        gguf_set_close(&srv->set);
        pthread_mutex_destroy(&srv->infer_lock);
        free(srv);
        return 1;
    }
    /* `srv->exec_thread` has initialized its 1-to-1 OpenMP worker team; widen the
     * HTTP accept/client threads off singleton CPU 0 so I/O never stalls tid 0. */
    qwen4_widen_io_thread_cpus();

    if (use_npu) {
        srv->engine.npu_prefill = npu_start(&srv->device);
        srv->npu_ready = srv->engine.npu_prefill != NULL;
        if (srv->mtp_ready) {
            srv->mtp.qsa.npu = srv->engine.npu_prefill;
            srv->mtp.hc_attn.npu = srv->engine.npu_prefill;
        }
        if (srv->vision_ready) srv->vision.npu = srv->engine.npu_prefill;
    }

    if (qwen4_session_init(&srv->session, &srv->engine, srv->mtp_ready ? &srv->mtp : NULL) != 0) {
        fprintf(stderr, "engine_server: session initialization failed\n");
        pthread_mutex_lock(&srv->exec_mu);
        srv->exec_stop = 1;
        pthread_cond_signal(&srv->exec_cv_req);
        pthread_mutex_unlock(&srv->exec_mu);
        pthread_join(srv->exec_thread, NULL);
        srv->exec_alive = 0;
        pthread_cond_destroy(&srv->exec_cv_done);
        pthread_cond_destroy(&srv->exec_cv_req);
        pthread_mutex_destroy(&srv->exec_mu);
        (void)npu_stop(&srv->device);
        qwen4_vision_free(&srv->vision);
        qwen4_mtp_cleanup(&srv->mtp);
        forward_pass_cleanup(&srv->engine);
        tokenizer_cleanup(&srv->tokenizer);
        gguf_set_close(&srv->set);
        pthread_mutex_destroy(&srv->infer_lock);
        free(srv);
        return 1;
    }

    if (warmup_file && warmup_file[0]) {
        FILE *wfp = fopen(warmup_file, "rb");
        if (wfp && fseek(wfp, 0, SEEK_END) == 0) {
            long wsz = ftell(wfp);
            if (wsz > 0 && wsz <= (8L << 20) && fseek(wfp, 0, SEEK_SET) == 0) {
                char *wbuf = malloc((size_t) wsz + 1u);
                if (wbuf && fread(wbuf, 1, (size_t) wsz, wfp) == (size_t) wsz) {
                    wbuf[wsz] = '\0';
                    tok_vec wtv = {0};
                    int wthink = 0;
                    qwen4_reasoning_reuse wreuse = QWEN4_REASONING_REUSE_AUTO;
                    jval *wreq = json_parse(wbuf, (size_t) wsz);
                    int w_ok = 0;
                    if (wreq && wreq->type == J_OBJ && jobj_get(wreq, "messages")) {
                        w_ok = (encode_chat_prompt(srv, &srv->tokenizer, &srv->sp, srv->reply_cache,
                                                   wreq, srv->default_effort, &wtv, NULL, NULL,
                                                   &wthink, &wreuse,
                                                   NULL, NULL, NULL, NULL) == 0 && wtv.len > 0);
                    } else {
                        w_ok = (tv_push_text(&wtv, &srv->tokenizer, wbuf) == 0 && wtv.len > 0);
                    }
                    jval_free(wreq);
                    if (w_ok && wtv.len + 4u <= srv->session.capacity) {
                        qwen4_generate_params wgp;
                        qwen4_generate_params_default(&wgp, srv->tokenizer.eos_id);
                        wgp.max_tokens = 1;
                        wgp.enable_ngram = srv->enable_ngram;
                        wgp.enable_mtp = srv->enable_mtp && srv->mtp_ready;
                        wgp.mtp_draft_max = srv->mtp_draft_max;
                        wgp.use_prefix_cache = 1;
                        wgp.reasoning_reuse = QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP;
                        int wid = 0;
                        qwen4_generate_result wres;
                        if (server_run_session_generate(srv, wtv.ids, wtv.len, NULL, 0, 0,
                                                        &wgp, &wid, 1, NULL, NULL, &wres) == 0) {
                            fprintf(stderr, "[engine_server] Pre-warmed %zu prefix tokens from '%s' in %.1f ms\n",
                                    wtv.len, warmup_file, wres.prefill_ms);
                        }
                    }
                    free(wtv.ids);
                }
                free(wbuf);
            }
        }
        if (wfp) fclose(wfp);
    } else if (!no_warmup && !getenv("QWEN4_NO_WARMUP")) {
        /* Default zero-head startup pre-warming: populates non-destructive prefix checkpoints
         * for BOTH plain chat (`13` tokens) and `--agent` tool chat (`~350` tokens) while
         * pre-compiling Iris Xe Vulkan compute pipelines before `/health` opens! */
        qwen4_generate_params wgp;
        qwen4_generate_params_default(&wgp, srv->tokenizer.eos_id);
        wgp.max_tokens = 0;
        wgp.enable_ngram = srv->enable_ngram;
        wgp.enable_mtp = srv->enable_mtp && srv->mtp_ready;
        wgp.mtp_draft_max = srv->mtp_draft_max;
        wgp.use_prefix_cache = 1;
        wgp.reasoning_reuse = QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP;

        tok_vec wplain = {0};
        tv_push_id(&wplain, srv->sp.id_im_start);
        jbuf phdr;
        jbuf_init(&phdr);
        jbuf_printf(&phdr, "system\nReasoning effort is set to %s.", srv->default_effort);
        if (phdr.data) tv_push_text(&wplain, &srv->tokenizer, phdr.data);
        jbuf_free(&phdr);
        tv_push_id(&wplain, srv->sp.id_im_end);
        tv_push_text(&wplain, &srv->tokenizer, "\n");
        if (!wplain.err && wplain.len > 0 && wplain.len + 4u <= srv->session.capacity) {
            qwen4_generate_result wres;
            if (server_run_session_generate(srv, wplain.ids, wplain.len, NULL, 0, 0,
                                            &wgp, NULL, 0, NULL, NULL, &wres) == 0) {
                fprintf(stderr, "[engine_server] Pre-warmed %zu plain preamble tokens in %.1f ms\n",
                        wplain.len, wres.prefill_ms);
            }
        }
        free(wplain.ids);

        if (srv->agent_enabled) {
            char *tjson = qwen4_agent_tools_list_json();
            jval *tarr  = tjson ? json_parse(tjson, strlen(tjson)) : NULL;
            if (tarr && tarr->type == J_ARR && tarr->count > 0) {
                tok_vec wagent = {0};
                tv_push_id(&wagent, srv->sp.id_im_start);
                jbuf ahdr;
                jbuf_init(&ahdr);
                jbuf_printf(&ahdr, "system\nReasoning effort is set to %s.", srv->default_effort);
                if (ahdr.data) tv_push_text(&wagent, &srv->tokenizer, ahdr.data);
                jbuf_free(&ahdr);
                append_tools_section_tokens(&wagent, &srv->tokenizer, &srv->sp, tarr);
                tv_push_id(&wagent, srv->sp.id_im_end);
                tv_push_text(&wagent, &srv->tokenizer, "\n");
                if (!wagent.err && wagent.len > 0 && wagent.len + 4u <= srv->session.capacity) {
                    qwen4_generate_result wares;
                    if (server_run_session_generate(srv, wagent.ids, wagent.len, NULL, 0, 0,
                                                    &wgp, NULL, 0, NULL, NULL, &wares) == 0) {
                        fprintf(stderr, "[engine_server] Pre-warmed %zu --agent preamble tokens in %.1f ms\n",
                                wagent.len, wares.prefill_ms);
                    }
                }
                free(wagent.ids);
            }
            jval_free(tarr);
            free(tjson);
        }
    }

    publish_stats(srv);
    int lfd = -1;
#ifdef SOCK_CLOEXEC
    lfd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
    lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd >= 0) (void) fcntl(lfd, F_SETFD, FD_CLOEXEC);
#endif
    if (lfd < 0) {
        perror("socket");
        goto shutdown;
    }
    int yes = 1;
    (void) setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) port);
    if (strcmp(host, "0.0.0.0") == 0 || strcmp(host, "*") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "engine_server: invalid IPv4 host '%s'\n", host);
        close(lfd);
        lfd = -1;
        goto shutdown;
    }

    if (bind(lfd, (struct sockaddr *) &addr, sizeof(addr)) != 0) {
        fprintf(stderr, "engine_server: bind(%s:%d) failed: %s\n", host, port, strerror(errno));
        close(lfd);
        lfd = -1;
        goto shutdown;
    }
    if (listen(lfd, 128) != 0) {
        perror("listen");
        close(lfd);
        lfd = -1;
        goto shutdown;
    }
    __atomic_store_n(&g_listen_fd, lfd, __ATOMIC_RELEASE);

    fprintf(stderr,
            "[engine_server] Web UI + OpenAI API ready on http://%s:%d/ (webui=%s, model=%s, "
            "ngram=%d[n=%u,m=%u,adaptive=%d,rank=%d], mtp=%d[max=%d], vision=%d, npu=%d)\n",
            host, port, srv->webui_enabled ? srv->webui_dir : "disabled", srv->model_id,
            srv->enable_ngram, srv->ngram_cfg.size_ngram, srv->ngram_cfg.size_mgram,
            srv->ngram_cfg.adaptive, srv->ngram_cfg.rank,
            srv->mtp_ready, srv->mtp_draft_max, srv->vision_ready, srv->npu_ready);
    fflush(stderr);

    pthread_attr_t tattr;
    pthread_attr_init(&tattr);
    pthread_attr_setdetachstate(&tattr, PTHREAD_CREATE_DETACHED);

    while (!g_stop_server) {
        struct sockaddr_in peer;
        socklen_t peer_len = sizeof(peer);
#if defined(__linux__) && defined(SOCK_CLOEXEC)
        int cfd = accept4(lfd, (struct sockaddr *) &peer, &peer_len, SOCK_CLOEXEC);
#else
        int cfd = accept(lfd, (struct sockaddr *) &peer, &peer_len);
        if (cfd >= 0) (void) fcntl(cfd, F_SETFD, FD_CLOEXEC);
#endif
        if (cfd < 0) {
            if (errno == EINTR && !g_stop_server) continue;
            break;
        }
        client_job *job = malloc(sizeof(*job));
        if (!job) { close(cfd); continue; }
        job->srv = srv;
        job->cfd = cfd;
        __atomic_add_fetch(&srv->active_workers, 1, __ATOMIC_SEQ_CST);
        pthread_t tid;
        if (pthread_create(&tid, &tattr, client_worker_main, job) != 0) {
            __atomic_sub_fetch(&srv->active_workers, 1, __ATOMIC_SEQ_CST);
            free(job);
            handle_client(srv, cfd);
            close(cfd);
        }
    }
    pthread_attr_destroy(&tattr);

shutdown:
    __atomic_store_n(&g_listen_fd, -1, __ATOMIC_RELEASE);
    if (lfd >= 0) { close(lfd); lfd = -1; }
    while (__atomic_load_n(&srv->active_workers, __ATOMIC_SEQ_CST) > 0) {
        struct timespec ts = {0, 10000000L}; /* 10 ms */
        nanosleep(&ts, NULL);
    }
    if (srv->exec_alive) {
        pthread_mutex_lock(&srv->exec_mu);
        srv->exec_stop = 1;
        pthread_cond_signal(&srv->exec_cv_req);
        pthread_mutex_unlock(&srv->exec_mu);
        pthread_join(srv->exec_thread, NULL);
        srv->exec_alive = 0;
    }
    pthread_cond_destroy(&srv->exec_cv_done);
    pthread_cond_destroy(&srv->exec_cv_req);
    pthread_mutex_destroy(&srv->exec_mu);
    srv->engine.npu_prefill = NULL;
    srv->mtp.qsa.npu = NULL;
    srv->mtp.hc_attn.npu = NULL;
    srv->vision.npu = NULL;
    for (int i = 0; i < REPLY_CACHE_SLOTS; i++) {
        free_parsed_tool_calls(srv->reply_cache[i].tools, srv->reply_cache[i].n_tools);
        free(srv->reply_cache[i].content);
        free(srv->reply_cache[i].reasoning);
        free(srv->reply_cache[i].body_ids);
    }
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        free(srv->vis_cache[i].embd);
    }
    qwen4_session_cleanup(&srv->session);
    (void)npu_stop(&srv->device);
    qwen4_vision_free(&srv->vision);
    qwen4_mtp_cleanup(&srv->mtp);
    forward_pass_cleanup(&srv->engine);
    tokenizer_cleanup(&srv->tokenizer);
    gguf_set_close(&srv->set);
    pthread_mutex_destroy(&srv->infer_lock);
    free(srv);
    fprintf(stderr, "[engine_server] cleanly stopped\n");
    return 0;
}
