/*
 * Multi-shard GGUF v3 directory, span, and layer inspector.
 * Consolidates `m5_gguf_meta.c`, `m5_load_layer.c`, and `m5_layer_test.c`.
 *
 * Usage:
 *   gguf_inspect <shard.gguf>... [--full] [--layer N] [--tensor NAME]
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"

int main(int argc, char **argv) {
    const char *shard_paths[GGUF_MAX_SHARDS];
    int n_shards = 0;
    int full = 0;
    int query_layer = -1;
    const char *query_tensor = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--full") == 0) {
            full = 1;
        } else if (strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
            char *endp = NULL;
            long v = strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 0 || v >= 40) {
                fprintf(stderr, "invalid layer index '%s' (expected 0..39)\n", argv[i]);
                return 2;
            }
            query_layer = (int) v;
        } else if (strcmp(argv[i], "--tensor") == 0 && i + 1 < argc) {
            query_tensor = argv[++i];
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "unknown flag: %s\n", argv[i]);
            return 2;
        } else {
            if (n_shards >= GGUF_MAX_SHARDS) {
                fprintf(stderr, "too many shards (max %d)\n", GGUF_MAX_SHARDS);
                return 2;
            }
            shard_paths[n_shards++] = argv[i];
        }
    }

    if (n_shards == 0) {
        fprintf(stderr, "usage: %s <shard.gguf>... [--full] [--layer N] [--tensor NAME]\n", argv[0]);
        return 2;
    }

    gguf_model_set set;
    if (gguf_set_open(&set, shard_paths, n_shards) != 0) {
        fprintf(stderr, "failed to open/validate GGUF shard set\n");
        return 1;
    }

    for (int s = 0; s < set.n_shards; s++) {
        const gguf_file *f = &set.shards[s];
        printf("shard[%d]: v%u, tensors=%llu, kv=%llu, align=%llu, data_offset=%llu (%s)\n",
               s, f->version,
               (unsigned long long) f->n_tensors,
               (unsigned long long) f->n_kv,
               (unsigned long long) f->alignment,
               (unsigned long long) f->data_offset,
               shard_paths[s]);
        if (full) {
            for (uint64_t i = 0; i < f->n_tensors; i++) {
                const gguf_tensor_info *t = &f->tensors[i];
                uint64_t nb = 0;
                gguf_tensor_nbytes(t, &nb);
                printf("  [%d:%llu] %s type=%u/%s dims=",
                       s, (unsigned long long) i, t->name, t->type, ggml_type_name(t->type));
                for (uint32_t d = 0; d < t->ndim; d++) {
                    printf("%llu%s", (unsigned long long) t->dims[d], d + 1 < t->ndim ? "x" : "");
                }
                printf(" bytes=%llu offset=%llu\n",
                       (unsigned long long) nb, (unsigned long long) t->offset);
            }
        }
    }
    printf("total unique validated tensors across %d shard(s): %llu\n",
           set.n_shards, (unsigned long long) set.total_tensors);

    int rc = 0;
    if (query_layer >= 0) {
        const void *gd = NULL, *ud = NULL, *dd = NULL;
        size_t gs = 0, us = 0, ds = 0;
        if (layer_load_experts_set(&set, query_layer, &gd, &gs, &ud, &us, &dd, &ds) != 0) {
            fprintf(stderr, "layer %d: failed cross-shard routed expert validation\n", query_layer);
            rc = 1;
        } else {
            printf("layer %d routed experts OK: gate=%zu B, up=%zu B, down=%zu B\n",
                   query_layer, gs, us, ds);
        }
    }

    if (query_tensor) {
        const gguf_file *sh = NULL;
        const gguf_tensor_info *t = gguf_set_find_tensor(&set, query_tensor, &sh);
        if (!t || !sh) {
            fprintf(stderr, "tensor '%s' not found\n", query_tensor);
            rc = 1;
        } else {
            uint64_t nb = 0;
            gguf_tensor_nbytes(t, &nb);
            printf("tensor '%s': type=%u/%s bytes=%llu ptr=%p\n",
                   t->name, t->type, ggml_type_name(t->type),
                   (unsigned long long) nb, gguf_tensor_ptr(sh, t));
        }
    }

    gguf_set_close(&set);
    return rc;
}
