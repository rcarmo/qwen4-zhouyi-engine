#define _GNU_SOURCE
#include "gguf.h"
#include "hw_caps.h"
#if defined(QWEN4_HAVE_XE)
#include "xe_backend.h"
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define GGUF_MAGIC             0x46554747u  /* "GGUF" LE */
#define GGUF_VERSION_SUPPORTED 3u
#define GGUF_DEFAULT_ALIGNMENT 32u
#define GGUF_MAX_ARRAY_DEPTH   2u

enum {
    KV_U8 = 0, KV_I8 = 1, KV_U16 = 2, KV_I16 = 3,
    KV_U32 = 4, KV_I32 = 5, KV_F32 = 6, KV_BOOL = 7,
    KV_STR = 8, KV_ARR = 9, KV_U64 = 10, KV_I64 = 11, KV_F64 = 12,
};

const char *ggml_type_name(uint32_t type) {
    switch (type) {
    case GGML_T_F32:     return "F32";
    case GGML_T_F16:     return "F16";
    case GGML_T_Q4_0:    return "Q4_0";
    case GGML_T_Q4_1:    return "Q4_1";
    case GGML_T_Q5_0:    return "Q5_0";
    case GGML_T_Q5_1:    return "Q5_1";
    case GGML_T_Q8_0:    return "Q8_0";
    case GGML_T_Q8_1:    return "Q8_1";
    case GGML_T_Q2_K:    return "Q2_K";
    case GGML_T_Q3_K:    return "Q3_K";
    case GGML_T_Q4_K:    return "Q4_K";
    case GGML_T_Q5_K:    return "Q5_K";
    case GGML_T_Q6_K:    return "Q6_K";
    case GGML_T_Q8_K:    return "Q8_K";
    case GGML_T_IQ2_XXS: return "IQ2_XXS";
    case GGML_T_IQ2_XS:  return "IQ2_XS";
    case GGML_T_IQ3_XXS: return "IQ3_XXS";
    case GGML_T_IQ1_S:   return "IQ1_S";
    case GGML_T_IQ4_NL:  return "IQ4_NL";
    case GGML_T_IQ3_S:   return "IQ3_S";
    case GGML_T_IQ2_S:   return "IQ2_S";
    case GGML_T_IQ4_XS:  return "IQ4_XS";
    case GGML_T_IQ1_M:   return "IQ1_M";
    case GGML_T_BF16:    return "BF16";
    case GGML_T_TQ1_0:   return "TQ1_0";
    case GGML_T_TQ2_0:   return "TQ2_0";
    default:             return "UNKNOWN";
    }
}

int ggml_type_block_info(uint32_t type, uint64_t *blck_size, uint64_t *type_size) {
    switch (type) {
    case GGML_T_F32:    *blck_size = 1;   *type_size = 4;   return 0;
    case GGML_T_F16:
    case GGML_T_BF16:   *blck_size = 1;   *type_size = 2;   return 0;
    case GGML_T_Q4_0:   *blck_size = 32;  *type_size = 18;  return 0;
    case GGML_T_Q4_1:   *blck_size = 32;  *type_size = 20;  return 0;
    case GGML_T_Q5_0:   *blck_size = 32;  *type_size = 22;  return 0;
    case GGML_T_Q5_1:   *blck_size = 32;  *type_size = 24;  return 0;
    case GGML_T_Q8_0:   *blck_size = 32;  *type_size = 34;  return 0;
    case GGML_T_Q8_1:   *blck_size = 32;  *type_size = 36;  return 0;
    case GGML_T_Q2_K:   *blck_size = 256; *type_size = 84;  return 0;
    case GGML_T_Q3_K:   *blck_size = 256; *type_size = 110; return 0;
    case GGML_T_Q4_K:   *blck_size = 256; *type_size = 144; return 0;
    case GGML_T_Q5_K:   *blck_size = 256; *type_size = 176; return 0;
    case GGML_T_Q6_K:    *blck_size = 256; *type_size = 210; return 0;
    case GGML_T_Q8_K:    *blck_size = 256; *type_size = 292; return 0;
    case GGML_T_IQ2_XXS: *blck_size = 256; *type_size = 66;  return 0;
    case GGML_T_IQ2_XS:  *blck_size = 256; *type_size = 74;  return 0;
    case GGML_T_IQ3_XXS: *blck_size = 256; *type_size = 98;  return 0;
    case GGML_T_IQ1_S:   *blck_size = 256; *type_size = 50;  return 0;
    case GGML_T_IQ4_NL:  *blck_size = 32;  *type_size = 18;  return 0;
    case GGML_T_IQ3_S:   *blck_size = 256; *type_size = 110; return 0;
    case GGML_T_IQ2_S:   *blck_size = 256; *type_size = 82;  return 0;
    case GGML_T_IQ4_XS:  *blck_size = 256; *type_size = 136; return 0;
    case GGML_T_IQ1_M:   *blck_size = 256; *type_size = 56;  return 0;
    case GGML_T_TQ1_0:   *blck_size = 256; *type_size = 54;  return 0;
    case GGML_T_TQ2_0:   *blck_size = 256; *type_size = 66;  return 0;
    default: return -1;
    }
}

static int checked_mul(uint64_t a, uint64_t b, uint64_t *result) {
    if (a == 0 || b == 0) {
        *result = 0;
        return 0;
    }
    if (a > UINT64_MAX / b) return -1;
    *result = a * b;
    return 0;
}

int ggml_row_bytes(uint32_t type, uint64_t ne0, uint64_t *out_bytes) {
    uint64_t blck = 0, tsize = 0;
    if (!out_bytes || ne0 == 0) return -1;
    if (ggml_type_block_info(type, &blck, &tsize) != 0) return -1;
    if (ne0 % blck != 0) return -1;
    return checked_mul(ne0 / blck, tsize, out_bytes);
}

static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static float    rd_f32(const uint8_t *p) { float v;    memcpy(&v, p, 4); return v; }

static const char *read_string(const uint8_t *p, const uint8_t *end, uint64_t *len) {
    if (p > end || (size_t) (end - p) < 8) return NULL;
    uint64_t n = rd_u64(p);
    p += 8;
    if (n > (uint64_t) (end - p)) return NULL;
    *len = n;
    return (const char *) p;
}

static size_t kv_scalar_size(uint32_t type) {
    switch (type) {
    case KV_U8: case KV_I8: case KV_BOOL: return 1;
    case KV_U16: case KV_I16:             return 2;
    case KV_U32: case KV_I32: case KV_F32: return 4;
    case KV_U64: case KV_I64: case KV_F64: return 8;
    default: return 0;
    }
}

static const uint8_t *skip_value(const uint8_t *p, const uint8_t *end, uint32_t type, uint32_t depth) {
    if (!p || p > end || depth > GGUF_MAX_ARRAY_DEPTH) return NULL;
    size_t sz = kv_scalar_size(type);
    if (sz > 0) {
        if ((size_t) (end - p) < sz) return NULL;
        return p + sz;
    }
    if (type == KV_STR) {
        uint64_t n = 0;
        const char *s = read_string(p, end, &n);
        if (!s) return NULL;
        return (const uint8_t *) s + n;
    }
    if (type == KV_ARR) {
        if ((size_t) (end - p) < 12) return NULL;
        uint32_t etype = rd_u32(p);
        uint64_t count = rd_u64(p + 4);
        p += 12;
        size_t esz = kv_scalar_size(etype);
        if (esz > 0) {
            uint64_t total = 0;
            if (checked_mul(count, esz, &total) != 0 || total > (uint64_t) (end - p)) return NULL;
            return p + total;
        }
        for (uint64_t i = 0; i < count; i++) {
            p = skip_value(p, end, etype, depth + 1);
            if (!p) return NULL;
        }
        return p;
    }
    return NULL;
}

void gguf_file_init_empty(gguf_file *f) {
    if (!f) return;
    memset(f, 0, sizeof(*f));
    f->fd = -1;
}

#if defined(QWEN4_HAVE_XE)
/* i915 needs writable pins. An unlinked reflink permits a shared writable
 * mapping without granting write access to the source GGUF. Never copy bytes
 * or fall back to a private writable mapping if reflinking is unavailable. */
static size_t gguf_try_shared_reflink(gguf_file *f) {
    const char *dir = qwen4_xe_shared_gguf_dir();
    if (!dir) return 0;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || f->file_size > SIZE_MAX - (size_t)page) goto fail;
    size_t mapped = (f->file_size + (size_t)page - 1) / (size_t)page * (size_t)page;
    if (mapped > INT64_MAX) goto fail;
    int fd = open(dir, O_TMPFILE | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) goto fail;
    void *base = MAP_FAILED;
    struct stat st;
    /* The final tensor may reach EOF mid-page. Extend only the anonymous
     * clone so the import can pin a complete page; validate against the
     * original file size below. */
    if (ioctl(fd, FICLONE, f->fd) == 0 && fstat(fd, &st) == 0 && (uint64_t)st.st_size == f->file_size &&
        (mapped == f->file_size || ftruncate(fd, (off_t)mapped) == 0))
        base = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) goto fail;
    munmap(f->base, f->file_size);
    /* Drop clean source-inode pages so the host does not hold two 14 GiB page-cache copies. */
    (void) posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
    f->base = base;
    return mapped;
fail:
    fprintf(stderr, "xe: anonymous GGUF reflink unavailable in %s; retaining read-only mapping\n", dir);
    return 0;
}
#endif

static int gguf_open_internal(gguf_file *f, const char *path, int random_ro) {
    if (!f || !path) {
        errno = EINVAL;
        return -1;
    }
    gguf_file_init_empty(f);

    f->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (f->fd < 0) return -1;

    struct stat st;
    if (fstat(f->fd, &st) < 0 || st.st_size < 24) goto fail;
    f->file_size = (size_t) st.st_size;

    f->base = mmap(NULL, f->file_size, PROT_READ, MAP_SHARED, f->fd, 0);
    if (f->base == MAP_FAILED) {
        f->base = NULL;
        goto fail;
    }
    if (random_ro) {
#if defined(__linux__)
        (void) madvise((void *) f->base, f->file_size, MADV_RANDOM);
#ifdef MADV_NOHUGEPAGE
        (void) madvise((void *) f->base, f->file_size, MADV_NOHUGEPAGE);
#endif
        (void) posix_fadvise(f->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    } else {
        qwen4_advise_huge((void *) f->base, f->file_size);
    }

#if defined(QWEN4_HAVE_XE)
    /* Parse and validate the same snapshot that inference will read. */
    size_t shared_bytes = random_ro ? 0u : gguf_try_shared_reflink(f);
#endif
    const uint8_t *base = (const uint8_t *) f->base;
    const uint8_t *p = base;
    const uint8_t *end = base + f->file_size;

    if (rd_u32(p) != GGUF_MAGIC) goto fail;
    p += 4;
    f->version = rd_u32(p);
    p += 4;
    if (f->version != GGUF_VERSION_SUPPORTED) goto fail;

    f->n_tensors = rd_u64(p);
    f->n_kv = rd_u64(p + 8);
    p += 16;

    f->alignment = GGUF_DEFAULT_ALIGNMENT;
    f->kv_offset = (uint64_t) (p - base);

    /* Minimum KV entry is 8 (len) + 1 (key) + 4 (type) + 1 (val) = 14 bytes */
    if (f->n_kv > (uint64_t) (end - p) / 14) goto fail;

    for (uint64_t i = 0; i < f->n_kv; i++) {
        uint64_t klen = 0;
        const char *kstr = read_string(p, end, &klen);
        if (!kstr || klen == 0 || memchr(kstr, '\0', (size_t) klen) != NULL) goto fail;
        p = (const uint8_t *) kstr + klen;

        if ((size_t) (end - p) < 4) goto fail;
        uint32_t vtype = rd_u32(p);
        p += 4;

        if (klen == 17 && memcmp(kstr, "general.alignment", 17) == 0) {
            if (vtype != KV_U32 || (size_t) (end - p) < 4) goto fail;
            uint32_t align = rd_u32(p);
            if (align == 0 || (align & (align - 1)) != 0) goto fail;
            f->alignment = align;
        }

        p = skip_value(p, end, vtype, 0);
        if (!p) goto fail;
    }
    f->kv_size = (uint64_t) (p - base) - f->kv_offset;

    /* Minimum tensor info entry is 8+1 (name) + 4 (ndim) + 8 (dim0) + 4 (type) + 8 (off) = 33 bytes */
    if (f->n_tensors > (uint64_t) (end - p) / 33) goto fail;

    if (f->n_tensors > 0) {
        if (f->n_tensors > SIZE_MAX / sizeof(gguf_tensor_info)) goto fail;
        f->tensors = calloc((size_t) f->n_tensors, sizeof(gguf_tensor_info));
        if (!f->tensors) goto fail;
    }

    for (uint64_t i = 0; i < f->n_tensors; i++) {
        gguf_tensor_info *t = &f->tensors[i];
        uint64_t nlen = 0;
        const char *name = read_string(p, end, &nlen);
        if (!name || nlen == 0 || nlen >= GGUF_MAX_NAME || memchr(name, '\0', (size_t) nlen) != NULL)
            goto fail;
        memcpy(t->name, name, (size_t) nlen);
        t->name[nlen] = '\0';
        p = (const uint8_t *) name + nlen;

        /* Reject duplicate tensor names inside this shard */
        for (uint64_t j = 0; j < i; j++) {
            if (strcmp(f->tensors[j].name, t->name) == 0) goto fail;
        }

        if ((size_t) (end - p) < 4) goto fail;
        t->ndim = rd_u32(p);
        p += 4;
        if (t->ndim == 0 || t->ndim > GGUF_MAX_DIMS) goto fail;

        if ((size_t) (end - p) < (size_t) t->ndim * 8) goto fail;
        for (uint32_t d = 0; d < t->ndim; d++) {
            t->dims[d] = rd_u64(p);
            if (t->dims[d] == 0) goto fail;
            p += 8;
        }

        if ((size_t) (end - p) < 12) goto fail;
        t->type = rd_u32(p);
        t->offset = rd_u64(p + 4);
        p += 12;
    }

    uint64_t raw_offset = (uint64_t) (p - base);
    uint64_t align = f->alignment;
    if (raw_offset > UINT64_MAX - (align - 1)) goto fail;
    f->data_offset = (raw_offset + align - 1) & ~(align - 1);
    if (f->n_tensors > 0 && f->data_offset > f->file_size) goto fail;
    if (f->n_tensors == 0 && f->data_offset > f->file_size) f->data_offset = f->file_size;

    f->tensors_parsed = 1;

    /* Validate every tensor span up front before exposing the shard */
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (gguf_validate_tensor_span(f, &f->tensors[i]) != 0) goto fail;
    }
#if defined(QWEN4_HAVE_XE)
    if (!random_ro) {
        qwen4_xe_track_mapping(f->base, f->file_size, shared_bytes);
    }
#endif
    return 0;

fail:
    gguf_close(f);
    errno = EINVAL;
    return -1;
}

int gguf_open(gguf_file *f, const char *path) {
    return gguf_open_internal(f, path, 0);
}

int gguf_open_random_ro(gguf_file *f, const char *path) {
    return gguf_open_internal(f, path, 1);
}

void gguf_close(gguf_file *f) {
    if (!f) return;
    if (f->tensors) {
        free(f->tensors);
        f->tensors = NULL;
    }
    if (f->base && f->base != MAP_FAILED) {
#if defined(QWEN4_HAVE_XE)
        if (!qwen4_xe_untrack_mapping(f->base))
#endif
            munmap(f->base, f->file_size);
    }
    if (f->fd >= 0) {
        close(f->fd);
    }
    gguf_file_init_empty(f);
}

const gguf_tensor_info *gguf_find_tensor(const gguf_file *f, const char *name) {
    if (!f || !name || !f->tensors_parsed) return NULL;
    for (uint64_t i = 0; i < f->n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

int gguf_tensor_numel(const gguf_tensor_info *t, uint64_t *numel) {
    if (!t || !numel || t->ndim == 0 || t->ndim > GGUF_MAX_DIMS) return -1;
    uint64_t n = 1;
    for (uint32_t i = 0; i < t->ndim; i++) {
        if (t->dims[i] == 0) return -1;
        if (checked_mul(n, t->dims[i], &n) != 0) return -1;
    }
    *numel = n;
    return 0;
}

int gguf_tensor_nbytes(const gguf_tensor_info *t, uint64_t *nbytes) {
    if (!t || !nbytes || t->ndim == 0 || t->ndim > GGUF_MAX_DIMS) return -1;
    uint64_t row_bytes = 0;
    /* GGML stores rows contiguously along dims[0], NOT dims[ndim - 1]. */
    if (ggml_row_bytes(t->type, t->dims[0], &row_bytes) != 0) return -1;
    uint64_t n_rows = 1;
    for (uint32_t d = 1; d < t->ndim; d++) {
        if (t->dims[d] == 0) return -1;
        if (checked_mul(n_rows, t->dims[d], &n_rows) != 0) return -1;
    }
    return checked_mul(n_rows, row_bytes, nbytes);
}

int gguf_validate_tensor_span(const gguf_file *f, const gguf_tensor_info *t) {
    uint64_t nbytes = 0;
    if (!f || !t || !f->base || f->data_offset > f->file_size) return -1;
    if (gguf_tensor_nbytes(t, &nbytes) != 0 || nbytes == 0) return -1;
    if (f->alignment > 0 && (t->offset % f->alignment) != 0) return -1;
    uint64_t data_cap = (uint64_t) f->file_size - f->data_offset;
    if (t->offset > data_cap || nbytes > data_cap - t->offset) return -1;
    return 0;
}

const void *gguf_tensor_ptr(const gguf_file *f, const gguf_tensor_info *t) {
    if (gguf_validate_tensor_span(f, t) != 0) return NULL;
    return (const uint8_t *) f->base + f->data_offset + t->offset;
}

const void *gguf_tensor_data(const gguf_file *f, const char *name) {
    const gguf_tensor_info *t = gguf_find_tensor(f, name);
    if (!t) return NULL;
    return gguf_tensor_ptr(f, t);
}

size_t gguf_tensor_size(const gguf_tensor_info *t) {
    uint64_t nbytes = 0;
    if (gguf_tensor_nbytes(t, &nbytes) != 0 || nbytes > SIZE_MAX) return 0;
    return (size_t) nbytes;
}

static const uint8_t *find_kv_raw(const gguf_file *f, const char *key, uint32_t *out_type) {
    if (!f || !key || !f->base || !f->tensors_parsed) return NULL;
    size_t want_len = strlen(key);
    const uint8_t *p = (const uint8_t *) f->base + f->kv_offset;
    const uint8_t *end = p + f->kv_size;
    for (uint64_t i = 0; i < f->n_kv; i++) {
        uint64_t klen = 0;
        const char *kstr = read_string(p, end, &klen);
        if (!kstr) return NULL;
        p = (const uint8_t *) kstr + klen;
        if ((size_t) (end - p) < 4) return NULL;
        uint32_t vtype = rd_u32(p);
        p += 4;
        if (klen == want_len && memcmp(kstr, key, want_len) == 0) {
            *out_type = vtype;
            return p;
        }
        p = skip_value(p, end, vtype, 0);
        if (!p) return NULL;
    }
    return NULL;
}

int gguf_get_u32(const gguf_file *f, const char *key, uint32_t *out) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || !out) return -1;
    if (t == KV_U32 || t == KV_I32) {
        *out = rd_u32(p);
        return 0;
    }
    return -1;
}

int gguf_get_f32(const gguf_file *f, const char *key, float *out) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || !out || t != KV_F32) return -1;
    *out = rd_f32(p);
    return 0;
}

int gguf_get_str(const gguf_file *f, const char *key, const char **out_ptr, uint64_t *out_len) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || !out_ptr || !out_len || t != KV_STR) return -1;
    const uint8_t *end = (const uint8_t *) f->base + f->kv_offset + f->kv_size;
    const char *s = read_string(p, end, out_len);
    if (!s) return -1;
    *out_ptr = s;
    return 0;
}

int gguf_get_kv_array(const gguf_file *f, const char *key, uint32_t *out_type,
                      uint64_t *out_count, const uint8_t **out_data) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || t != KV_ARR || !out_type || !out_count || !out_data) return -1;
    *out_type = rd_u32(p);
    *out_count = rd_u64(p + 4);
    *out_data = p + 12;
    return 0;
}

int gguf_get_u32_arr(const gguf_file *f, const char *key, uint32_t *out, size_t cap, size_t *out_n) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || t != KV_ARR) return -1;
    uint32_t etype = rd_u32(p);
    uint64_t count = rd_u64(p + 4);
    if ((etype != KV_U32 && etype != KV_I32) || count > SIZE_MAX) return -1;
    if (out_n) *out_n = (size_t) count;
    if (!out) return 0;
    if (count > cap) return -1;
    p += 12;
    for (size_t i = 0; i < (size_t) count; i++) out[i] = rd_u32(p + i * 4);
    return 0;
}

int gguf_get_u64_arr(const gguf_file *f, const char *key, uint64_t *out, size_t cap, size_t *out_n) {
    uint32_t t = 0;
    const uint8_t *p = find_kv_raw(f, key, &t);
    if (!p || t != KV_ARR) return -1;
    uint32_t etype = rd_u32(p);
    uint64_t count = rd_u64(p + 4);
    if ((etype != KV_U64 && etype != KV_I64) || count > SIZE_MAX) return -1;
    if (out_n) *out_n = (size_t) count;
    if (!out) return 0;
    if (count > cap) return -1;
    p += 12;
    for (size_t i = 0; i < (size_t) count; i++) out[i] = rd_u64(p + i * 8);
    return 0;
}

int gguf_set_open(gguf_model_set *set, const char *const *paths, int n_paths) {
    if (!set || !paths || n_paths <= 0 || n_paths > GGUF_MAX_SHARDS) return -1;
    memset(set, 0, sizeof(*set));
    for (int i = 0; i < GGUF_MAX_SHARDS; i++) gguf_file_init_empty(&set->shards[i]);

    for (int s = 0; s < n_paths; s++) {
        if (gguf_open(&set->shards[s], paths[s]) != 0) {
            gguf_set_close(set);
            return -1;
        }
        set->n_shards = s + 1;
        /* Reject duplicate tensor names across earlier shards */
        for (uint64_t i = 0; i < set->shards[s].n_tensors; i++) {
            const char *name = set->shards[s].tensors[i].name;
            for (int prev = 0; prev < s; prev++) {
                if (gguf_find_tensor(&set->shards[prev], name) != NULL) {
                    fprintf(stderr, "gguf_set_open: duplicate tensor '%s' in shards %d and %d\n",
                            name, prev, s);
                    gguf_set_close(set);
                    return -1;
                }
            }
        }
        set->total_tensors += set->shards[s].n_tensors;
    }
    return 0;
}

void gguf_set_close(gguf_model_set *set) {
    if (!set) return;
    for (int s = 0; s < set->n_shards; s++) {
        gguf_close(&set->shards[s]);
    }
    set->n_shards = 0;
    set->total_tensors = 0;
}

const gguf_tensor_info *gguf_set_find_tensor(const gguf_model_set *set, const char *name,
                                             const gguf_file **out_shard) {
    if (!set || !name) return NULL;
    for (int s = 0; s < set->n_shards; s++) {
        const gguf_tensor_info *t = gguf_find_tensor(&set->shards[s], name);
        if (t) {
            if (out_shard) *out_shard = &set->shards[s];
            return t;
        }
    }
    return NULL;
}

const void *gguf_set_require_tensor(const gguf_model_set *set, const char *name,
                                    uint32_t expected_type, uint32_t expected_ndim,
                                    const uint64_t *expected_dims, size_t *out_nbytes) {
    const gguf_file *shard = NULL;
    const gguf_tensor_info *t = gguf_set_find_tensor(set, name, &shard);
    if (!t || !shard) {
        fprintf(stderr, "gguf: missing required tensor '%s'\n", name ? name : "(null)");
        return NULL;
    }
    if (t->type != expected_type) {
        fprintf(stderr, "gguf: tensor '%s' has type %u (%s), expected %u (%s)\n",
                name, t->type, ggml_type_name(t->type),
                expected_type, ggml_type_name(expected_type));
        return NULL;
    }
    if (t->ndim != expected_ndim) {
        fprintf(stderr, "gguf: tensor '%s' has ndim %u, expected %u\n",
                name, t->ndim, expected_ndim);
        return NULL;
    }
    if (expected_dims) {
        for (uint32_t d = 0; d < expected_ndim; d++) {
            if (t->dims[d] != expected_dims[d]) {
                fprintf(stderr, "gguf: tensor '%s' dim[%u]=%llu, expected %llu\n",
                        name, d, (unsigned long long) t->dims[d],
                        (unsigned long long) expected_dims[d]);
                return NULL;
            }
        }
    }
    uint64_t nb = 0;
    if (gguf_tensor_nbytes(t, &nb) != 0 || nb > SIZE_MAX) return NULL;
    if (out_nbytes) *out_nbytes = (size_t) nb;
    return gguf_tensor_ptr(shard, t);
}

int gguf_set_get_u32(const gguf_model_set *set, const char *key, uint32_t *out) {
    if (!set) return -1;
    for (int s = 0; s < set->n_shards; s++) {
        if (gguf_get_u32(&set->shards[s], key, out) == 0) return 0;
    }
    return -1;
}

int gguf_set_get_f32(const gguf_model_set *set, const char *key, float *out) {
    if (!set) return -1;
    for (int s = 0; s < set->n_shards; s++) {
        if (gguf_get_f32(&set->shards[s], key, out) == 0) return 0;
    }
    return -1;
}

int gguf_set_find_kv_array(const gguf_model_set *set, const char *key, const gguf_file **out_shard,
                           uint32_t *out_type, uint64_t *out_count, const uint8_t **out_data) {
    if (!set) return -1;
    for (int s = 0; s < set->n_shards; s++) {
        if (gguf_get_kv_array(&set->shards[s], key, out_type, out_count, out_data) == 0) {
            if (out_shard) *out_shard = &set->shards[s];
            return 0;
        }
    }
    return -1;
}

static int is_supported_routed_expert_type(uint32_t t) {
    switch (t) {
    case GGML_T_Q8_0:
    case GGML_T_Q2_K:
    case GGML_T_Q3_K:
    case GGML_T_Q4_K:
    case GGML_T_Q5_K:
    case GGML_T_Q6_K:
    case GGML_T_IQ2_XXS:
    case GGML_T_IQ2_XS:
    case GGML_T_IQ2_S:
    case GGML_T_IQ3_XXS:
    case GGML_T_IQ3_S:
    case GGML_T_IQ1_S:
    case GGML_T_IQ1_M:
    case GGML_T_IQ4_XS:
        return 1;
    default:
        return 0;
    }
}

int layer_load_experts_set_ex(const gguf_model_set *set, int layer_idx,
                              const void **gate_data, size_t *gate_size, uint32_t *gate_type,
                              const void **up_data, size_t *up_size, uint32_t *up_type,
                              const void **down_data, size_t *down_size, uint32_t *down_type) {
    if (!set || layer_idx < 0 || layer_idx > 40 ||
        !gate_data || !gate_size || !up_data || !up_size || !down_data || !down_size) {
        return -1;
    }
    const uint64_t gu_dims[3] = {2048, 512, 256};
    const uint64_t dn_dims[3] = {512, 2048, 256};
    char gname[64], uname[64], dname[64];
    snprintf(gname, sizeof(gname), "blk.%d.ffn_gate_exps.weight", layer_idx);
    snprintf(uname, sizeof(uname), "blk.%d.ffn_up_exps.weight", layer_idx);
    snprintf(dname, sizeof(dname), "blk.%d.ffn_down_exps.weight", layer_idx);

    const gguf_file *gs = NULL, *us = NULL, *ds = NULL;
    const gguf_tensor_info *gt = gguf_set_find_tensor(set, gname, &gs);
    const gguf_tensor_info *ut = gguf_set_find_tensor(set, uname, &us);
    const gguf_tensor_info *dt = gguf_set_find_tensor(set, dname, &ds);
    if (!gt || !ut || !dt || !gs || !us || !ds) return -1;
    if (gt->ndim != 3 || gt->dims[0] != gu_dims[0] || gt->dims[1] != gu_dims[1] || gt->dims[2] != gu_dims[2]) return -1;
    if (ut->ndim != 3 || ut->dims[0] != gu_dims[0] || ut->dims[1] != gu_dims[1] || ut->dims[2] != gu_dims[2]) return -1;
    if (dt->ndim != 3 || dt->dims[0] != dn_dims[0] || dt->dims[1] != dn_dims[1] || dt->dims[2] != dn_dims[2]) return -1;
    if (!is_supported_routed_expert_type(gt->type) ||
        !is_supported_routed_expert_type(ut->type) ||
        !is_supported_routed_expert_type(dt->type)) {
        return -1;
    }

    uint64_t gb = 0, ub = 0, db = 0;
    if (gguf_tensor_nbytes(gt, &gb) != 0 || gguf_tensor_nbytes(ut, &ub) != 0 || gguf_tensor_nbytes(dt, &db) != 0) {
        return -1;
    }
    *gate_data = gguf_tensor_ptr(gs, gt);
    *up_data   = gguf_tensor_ptr(us, ut);
    *down_data = gguf_tensor_ptr(ds, dt);
    if (!*gate_data || !*up_data || !*down_data) return -1;
    *gate_size = (size_t) gb;
    *up_size   = (size_t) ub;
    *down_size = (size_t) db;
    if (gate_type) *gate_type = gt->type;
    if (up_type)   *up_type   = ut->type;
    if (down_type) *down_type = dt->type;
    return 0;
}

int layer_load_experts_set(const gguf_model_set *set, int layer_idx,
                           const void **gate_data, size_t *gate_size,
                           const void **up_data, size_t *up_size,
                           const void **down_data, size_t *down_size) {
    if (layer_idx < 0 || layer_idx >= 40) return -1;
    return layer_load_experts_set_ex(set, layer_idx,
                                     gate_data, gate_size, NULL,
                                     up_data, up_size, NULL,
                                     down_data, down_size, NULL);
}
