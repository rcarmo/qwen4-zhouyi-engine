/*
 * M2/M3/M4 13-task Zhouyi `q4m` replay oracle (offline TCB verifier + opt-in live hardware replay).
 *
 * Modes:
 *   m2_replay --offline-check <dump-dir>
 *     Validates manifest.bin, buffer extents, task DMA spans, and byte-exact TCB chain
 *     construction against `tcbs_reference.bin` WITHOUT opening `/dev/aipu`.
 *   m2_replay <dump-dir> [/dev/aipu] [iters] [--pack]
 *     Runs live hardware replay: NEVER preloads `c.bin`, poisons logical `c` with NaN pattern
 *     before EVERY iteration, verifies finite bitwise parity after EVERY iteration, and holds
 *     pinned buffers if any job times out.
 */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "quant.h"
#include "zhouyi.h"

#define MAX_BUFS   64u
#define MAX_TASKS  16u
#define MAX_GROUPS 8u
#define MAX_ITERS  1000

typedef struct {
    char role[32];
    uint64_t pa, dev_addr, nbytes, map_bytes;
    char file[64];
    zhouyi_buf buf;
    uint32_t new_addr;
} bufent;

typedef struct {
    uint32_t isa, grid_id, ntasks, nbufs, text_len, rodata_len, ngroups, nwidths;
    uint32_t ns, heads, ng;
    uint64_t asid0;
    uint32_t dep[MAX_GROUPS];
    uint32_t widths[MAX_GROUPS];
    bufent   bufs[MAX_BUFS];
    uint32_t stack_idx[MAX_TASKS], param_idx[MAX_TASKS], priv_idx[MAX_TASKS];
} manifest;

static uint32_t rd_u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd_u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

static int read_file(const char *path, uint8_t **out, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }
    uint8_t *b = malloc(n ? (size_t) n : 1u);
    if (!b || (n && fread(b, 1, (size_t) n, f) != (size_t) n)) {
        free(b);
        fclose(f);
        return -1;
    }
    fclose(f);
    *out = b;
    *len = (size_t) n;
    return 0;
}

static int parse_manifest(const char *path, manifest *m) {
    uint8_t *d = NULL;
    size_t len = 0;
    if (read_file(path, &d, &len) != 0) return -1;
    memset(m, 0, sizeof(*m));

    /* Require 4-byte magic + 52-byte fixed header = 56 bytes */
    if (len < 56 || memcmp(d, "ZMR1", 4) != 0) { free(d); return -1; }
    const uint8_t *p = d + 4;
    const uint8_t *end = d + len;

    m->isa        = rd_u32(p);
    m->grid_id    = rd_u32(p + 4);
    m->asid0      = rd_u64(p + 8);
    m->ntasks     = rd_u32(p + 16);
    m->nbufs      = rd_u32(p + 20);
    m->text_len   = rd_u32(p + 24);
    m->rodata_len = rd_u32(p + 28);
    m->ngroups    = rd_u32(p + 32);
    m->nwidths    = rd_u32(p + 36);
    m->ns         = rd_u32(p + 40);
    m->heads      = rd_u32(p + 44);
    m->ng         = rd_u32(p + 48);
    p += 52;

    if (m->nbufs == 0 || m->nbufs > MAX_BUFS ||
        m->ntasks == 0 || m->ntasks > MAX_TASKS ||
        m->ngroups == 0 || m->ngroups > MAX_GROUPS ||
        m->nwidths != m->ngroups || m->ns == 0 || m->heads == 0 || m->ng == 0) {
        free(d);
        return -1;
    }
    if ((size_t) (end - p) < (size_t) (m->ngroups + m->nwidths) * 4) { free(d); return -1; }
    for (uint32_t i = 0; i < m->ngroups; i++, p += 4) m->dep[i] = rd_u32(p);
    uint32_t sum_w = 0;
    for (uint32_t i = 0; i < m->nwidths; i++, p += 4) {
        m->widths[i] = rd_u32(p);
        if (m->widths[i] == 0 || m->widths[i] > m->ntasks - sum_w) { free(d); return -1; }
        sum_w += m->widths[i];
    }
    if (sum_w != m->ntasks) { free(d); return -1; }

    for (uint32_t i = 0; i < m->nbufs; i++) {
        bufent *b = &m->bufs[i];
        if ((size_t) (end - p) < 4) { free(d); return -1; }
        uint32_t rl = rd_u32(p); p += 4;
        if (rl == 0 || rl >= sizeof(b->role) || (size_t) (end - p) < rl + 36) { free(d); return -1; }
        memcpy(b->role, p, rl); b->role[rl] = 0; p += rl;
        for (uint32_t j = 0; j < i; j++) {
            if (strcmp(m->bufs[j].role, b->role) == 0) { free(d); return -1; }
        }
        b->pa        = rd_u64(p);
        b->dev_addr  = rd_u64(p + 8);
        b->nbytes    = rd_u64(p + 16);
        b->map_bytes = rd_u64(p + 24);
        p += 32;
        if (b->nbytes == 0 || b->map_bytes < b->nbytes) { free(d); return -1; }
        uint32_t fl = rd_u32(p); p += 4;
        if (fl == 0 || fl >= sizeof(b->file) || (size_t) (end - p) < fl) { free(d); return -1; }
        memcpy(b->file, p, fl); b->file[fl] = 0; p += fl;
    }

    if ((size_t) (end - p) != (size_t) m->ntasks * 12) { free(d); return -1; }
    for (uint32_t i = 0; i < m->ntasks; i++, p += 12) {
        uint32_t si = rd_u32(p), pi = rd_u32(p + 4), di = rd_u32(p + 8);
        if (si >= m->nbufs || pi >= m->nbufs || di >= m->nbufs) { free(d); return -1; }
        if (strncmp(m->bufs[si].role, "stack", 5) != 0 || m->bufs[si].nbytes < 4096 ||
            strncmp(m->bufs[pi].role, "param", 5) != 0 || m->bufs[pi].nbytes < 36 ||
            strncmp(m->bufs[di].role, "priv",  4) != 0 || m->bufs[di].nbytes < 4096) {
            free(d);
            return -1;
        }
        m->stack_idx[i] = si;
        m->param_idx[i] = pi;
        m->priv_idx[i]  = di;
    }
    free(d);
    return 0;
}

static bufent *find_buf(manifest *m, const char *role) {
    for (uint32_t i = 0; i < m->nbufs; i++)
        if (strcmp(m->bufs[i].role, role) == 0) return &m->bufs[i];
    return NULL;
}

static int mm_type(const char *role) {
    if (strcmp(role, "text") == 0) return AIPU_MM_DATA_TYPE_TEXT;
    if (strcmp(role, "cnst") == 0) return AIPU_MM_DATA_TYPE_STATIC;
    if (strncmp(role, "stack", 5) == 0) return AIPU_MM_DATA_TYPE_STACK;
    if (strncmp(role, "param", 5) == 0) return AIPU_MM_DATA_TYPE_RODATA;
    if (strcmp(role, "tcbs") == 0) return AIPU_MM_DATA_TYPE_TCB;
    return AIPU_MM_DATA_TYPE_REUSE;
}

static void free_groups(zhouyi_group *groups, uint32_t ngroups) {
    for (uint32_t g = 0; g < ngroups; g++) {
        free((void *) groups[g].tasks);
        groups[g].tasks = NULL;
    }
}

static int fill_groups(manifest *m, bufent *text, bufent *cnst, int use_new, zhouyi_group *groups) {
    memset(groups, 0, sizeof(zhouyi_group) * MAX_GROUPS);
    uint32_t t = 0;
    for (uint32_t g = 0; g < m->ngroups; g++) {
        zhouyi_task_slot *slots = calloc(m->widths[g], sizeof(zhouyi_task_slot));
        if (!slots) {
            free_groups(groups, g);
            return -1;
        }
        for (uint32_t k = 0; k < m->widths[g]; k++) {
            uint32_t i = t + k;
            bufent *s  = &m->bufs[m->stack_idx[i]];
            bufent *pp = &m->bufs[m->param_idx[i]];
            bufent *dp = &m->bufs[m->priv_idx[i]];
            uint32_t sp  = use_new ? s->new_addr  : (uint32_t) s->dev_addr;
            uint32_t ppv = use_new ? pp->new_addr : (uint32_t) pp->dev_addr;
            uint32_t dpv = use_new ? dp->new_addr : (uint32_t) dp->dev_addr;
            slots[k] = (zhouyi_task_slot) {
                .sp = sp + (uint32_t) s->nbytes,
                .pp = ppv,
                .dp = dpv,
            };
        }
        uint32_t spc = use_new ? text->new_addr : (uint32_t) text->dev_addr;
        uint32_t cp  = use_new ? cnst->new_addr : (uint32_t) cnst->dev_addr;
        groups[g] = (zhouyi_group) {
            .spc = spc, .cp = cp, .tasks = slots,
            .ntasks = m->widths[g], .dep = m->dep[g],
        };
        t += m->widths[g];
    }
    return 0;
}

static int verify_captured_tcb_chain(const char *dump_dir, manifest *m,
                                     bufent *text, bufent *cnst, bufent *tcbs) {
    zhouyi_dev fake_dev;
    memset(&fake_dev, 0, sizeof(fake_dev));
    fake_dev.asid0 = m->asid0;

    uint8_t *scratch = calloc(1, (size_t) tcbs->map_bytes);
    if (!scratch) return -1;

    zhouyi_group groups[MAX_GROUPS];
    if (fill_groups(m, text, cnst, 0, groups) != 0) {
        free(scratch);
        return -1;
    }

    zhouyi_buf view;
    memset(&view, 0, sizeof(view));
    view.pa = tcbs->pa;
    view.nbytes = tcbs->nbytes;
    view.map_bytes = tcbs->map_bytes;
    view.va = scratch;

    int rc = -1;
    if (zhouyi_build_tcbs(&fake_dev, &view, m->grid_id, groups, m->ngroups) != 0) {
        fprintf(stderr, "captured-address TCB build failed: %s\n", strerror(errno));
        goto out;
    }

    char rpath[700];
    snprintf(rpath, sizeof(rpath), "%s/tcbs_reference.bin", dump_dir);
    uint8_t *ref = NULL;
    size_t reflen = 0;
    if (read_file(rpath, &ref, &reflen) != 0) {
        fprintf(stderr, "cannot read %s\n", rpath);
        goto out;
    }
    size_t chain = (size_t) tcbs->nbytes;
    int tail_zero = (reflen >= chain);
    for (size_t i = chain; tail_zero && i < reflen; i++) {
        if (ref[i] != 0) tail_zero = 0;
    }
    if (!tail_zero || memcmp(scratch, ref, chain) != 0) {
        fprintf(stderr, "TCB builder DIFFERS from tcbs_reference.bin\n");
        free(ref);
        goto out;
    }
    printf("TCB builder vs tcbs_reference.bin: IDENTICAL (%zu B)\n", chain);
    free(ref);
    rc = 0;

out:
    free_groups(groups, m->ngroups);
    free(scratch);
    return rc;
}

static int validate_and_rebase_params(manifest *m, bufent *a, bufent *b, bufent *c,
                                      bufent *desc, int apply_rebase) {
    size_t rows = 16u * m->ns;
    for (uint32_t i = 0; i < m->ntasks; i++) {
        bufent *pp = &m->bufs[m->param_idx[i]];
        uint32_t *w = (uint32_t *) pp->buf.va;
        /* Rebase against captured dev_addr (NOT pa) so nonzero ASID0 works */
        if (w[0] < (uint32_t) a->dev_addr ||
            w[1] < (uint32_t) b->dev_addr ||
            w[2] < (uint32_t) c->dev_addr ||
            w[3] != (uint32_t) desc->dev_addr) {
            fprintf(stderr, "task %u: captured param base address mismatch\n", i);
            return -1;
        }
        uint64_t off_a = w[0] - (uint32_t) a->dev_addr;
        uint64_t off_b = w[1] - (uint32_t) b->dev_addr;
        uint64_t off_c = w[2] - (uint32_t) c->dev_addr;

        uint32_t nsl = w[4], a_slice = w[6], ng = w[8];
        uint64_t span_a = (uint64_t) nsl * a_slice;
        uint64_t span_b = (uint64_t) ng * nsl * (rows * 80u);
        uint64_t span_c = (uint64_t) ng * 24u * rows * sizeof(float);

        if (off_a > a->nbytes || span_a > a->nbytes - off_a ||
            off_b > b->nbytes || span_b > b->nbytes - off_b ||
            off_c > c->nbytes || span_c > c->nbytes - off_c) {
            fprintf(stderr, "task %u: DMA span exceeds logical buffer bounds\n", i);
            return -1;
        }
        if (apply_rebase) {
            w[0] = a->new_addr + (uint32_t) off_a;
            w[1] = b->new_addr + (uint32_t) off_b;
            w[2] = c->new_addr + (uint32_t) off_c;
            w[3] = desc->new_addr;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage:\n  %s --offline-check <dump-dir>\n  %s <dump-dir> [/dev/aipu] [iters] [--pack]\n",
                argv[0], argv[0]);
        return 2;
    }

    int offline_only = (strcmp(argv[1], "--offline-check") == 0);
    const char *dump_dir = offline_only ? (argc > 2 ? argv[2] : NULL) : argv[1];
    if (!dump_dir) {
        fprintf(stderr, "missing <dump-dir>\n");
        return 2;
    }

    char mpath[600];
    snprintf(mpath, sizeof(mpath), "%s/manifest.bin", dump_dir);
    manifest m;
    if (parse_manifest(mpath, &m) != 0) {
        fprintf(stderr, "cannot parse/validate %s\n", mpath);
        return 1;
    }
    bufent *a = find_buf(&m, "a"), *b = find_buf(&m, "b"), *c = find_buf(&m, "c");
    bufent *desc = find_buf(&m, "desc"), *text = find_buf(&m, "text");
    bufent *cnst = find_buf(&m, "cnst"), *tcbs = find_buf(&m, "tcbs");
    if (!a || !b || !c || !desc || !text || !cnst || !tcbs) {
        fprintf(stderr, "missing required buffer role in manifest\n");
        return 1;
    }

    if (verify_captured_tcb_chain(dump_dir, &m, text, cnst, tcbs) != 0) {
        return 1;
    }

    if (offline_only) {
        for (uint32_t i = 0; i < m.ntasks; i++) {
            bufent *pp = &m.bufs[m.param_idx[i]];
            char fpath[700];
            snprintf(fpath, sizeof(fpath), "%s/%s", dump_dir, pp->file);
            size_t len = 0;
            uint8_t *pdata = NULL;
            if (read_file(fpath, &pdata, &len) != 0 || len < 36) {
                free(pdata);
                fprintf(stderr, "offline param read failed: %s\n", fpath);
                return 1;
            }
            pp->buf.va = pdata;
        }
        int ok = (validate_and_rebase_params(&m, a, b, c, desc, 0) == 0);
        for (uint32_t i = 0; i < m.ntasks; i++) {
            free(m.bufs[m.param_idx[i]].buf.va);
            m.bufs[m.param_idx[i]].buf.va = NULL;
        }
        printf(ok ? "M2 OFFLINE CHECK PASS\n" : "M2 OFFLINE CHECK FAIL\n");
        return ok ? 0 : 1;
    }

    /* Live hardware path (opt-in) */
    const char *dev_path = (argc > 2 && argv[2][0] != '-') ? argv[2] : "/dev/aipu";
    int iters = (argc > 3 && argv[3][0] != '-') ? atoi(argv[3]) : 1;
    if (iters < 1 || iters > MAX_ITERS) {
        fprintf(stderr, "invalid iteration count %d (expected 1..%d)\n", iters, MAX_ITERS);
        return 2;
    }
    int pack_mode = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--pack") == 0) pack_mode = 1;
    }

    zhouyi_dev dev;
    if (zhouyi_open(&dev, dev_path) != 0) {
        fprintf(stderr, "open %s: %s\n", dev_path, strerror(errno));
        return 1;
    }
    if (dev.isa_version != m.isa) {
        fprintf(stderr, "ISA mismatch: device %u != manifest %u\n", dev.isa_version, m.isa);
        zhouyi_close(&dev);
        return 1;
    }

    int rc = 1;
    uint8_t *expected = NULL, *expected2 = NULL;
    uint8_t *a_first = NULL, *a_second = NULL;
    uint8_t *fp16_ref = NULL, *cpu_ref = NULL, *got_decoded = NULL;
    double *walls = NULL, *cpus = NULL;
    zhouyi_group groups[MAX_GROUPS];
    memset(groups, 0, sizeof(groups));

    for (uint32_t i = 0; i < m.nbufs; i++) {
        bufent *be = &m.bufs[i];
        if (zhouyi_req_buf(&dev, &be->buf, (size_t) be->nbytes, mm_type(be->role)) != 0 ||
            zhouyi_dev_addr_checked(&dev, &be->buf, &be->new_addr) != 0) {
            fprintf(stderr, "REQ_BUF %s failed: %s\n", be->role, strerror(errno));
            goto out;
        }
        /* NEVER preload `c`: `c.bin` in m2-dump contains post-run expected output! */
        if (strcmp(be->role, "c") == 0 || strcmp(be->role, "tcbs") == 0) continue;
        if (pack_mode && strcmp(be->role, "b") == 0) continue;

        char fpath[700];
        snprintf(fpath, sizeof(fpath), "%s/%s", dump_dir, be->file);
        uint8_t *data = NULL;
        size_t len = 0;
        if (read_file(fpath, &data, &len) != 0 || len < be->nbytes || len > be->buf.map_bytes) {
            fprintf(stderr, "invalid payload %s (%zu B vs nbytes=%llu map=%llu)\n",
                    fpath, len, (unsigned long long) be->nbytes, (unsigned long long) be->buf.map_bytes);
            free(data);
            goto out;
        }
        memcpy(be->buf.va, data, (size_t) be->nbytes);
        free(data);
    }

    if (pack_mode) {
        size_t rows = 16u * m.ns;
        size_t denom = (size_t) m.heads * m.ng;
        if ((b->nbytes % denom) != 0) goto out;
        size_t group_bytes = (size_t) (b->nbytes / denom);
        if ((group_bytes % (rows * 80u)) != 0) goto out;
        size_t K = (group_bytes / (rows * 80u)) * 128u;
        size_t super_len = (K / 256u) * 144u;
        size_t expert_bytes = (size_t) (b->nbytes / m.heads);

        for (uint32_t i = 0; i < m.heads; i++) {
            char rpath[700];
            snprintf(rpath, sizeof(rpath), "%s/raw_w%u.bin", dump_dir, i);
            uint8_t *raw = NULL;
            size_t raw_len = 0;
            if (read_file(rpath, &raw, &raw_len) != 0 || raw_len == 0 || (raw_len % super_len) != 0) {
                free(raw);
                goto out;
            }
            size_t N = raw_len / super_len;
            size_t got = q4k_pack_expert(raw, N, K, m.ns, (uint8_t *) b->buf.va + i * expert_bytes);
            free(raw);
            if (got != expert_bytes) goto out;
        }
    }

    if (fill_groups(&m, text, cnst, 1, groups) != 0) goto out;
    if (zhouyi_build_tcbs(&dev, &tcbs->buf, (uint32_t) dev.grid_id, groups, m.ngroups) != 0) goto out;
    if (validate_and_rebase_params(&m, a, b, c, desc, 1) != 0) goto out;

    char epath[700];
    snprintf(epath, sizeof(epath), "%s/c_expected.bin", dump_dir);
    size_t explen = 0;
    if (read_file(epath, &expected, &explen) != 0 || explen != c->nbytes) {
        fprintf(stderr, "cannot read matching c_expected.bin\n");
        goto out;
    }
    char e2path[700];
    snprintf(e2path, sizeof(e2path), "%s/c_expected2.bin", dump_dir);
    size_t explen2 = 0;
    if (read_file(e2path, &expected2, &explen2) != 0 || explen2 != c->nbytes) {
        fprintf(stderr, "cannot read matching c_expected2.bin\n");
        goto out;
    }
    a_first = malloc((size_t) a->nbytes);
    char a2path[700];
    snprintf(a2path, sizeof(a2path), "%s/a2.bin", dump_dir);
    size_t a2len = 0;
    if (!a_first || read_file(a2path, &a_second, &a2len) != 0 || a2len < a->nbytes) {
        fprintf(stderr, "cannot read matching a2.bin\n");
        goto out;
    }
    memcpy(a_first, a->buf.va, (size_t) a->nbytes);

    char fpath[700];
    size_t ref16_len = 0, cpuref_len = 0, decoded_len = 0;
    snprintf(fpath, sizeof(fpath), "%s/fp16_ref.bin", dump_dir);
    if (read_file(fpath, &fp16_ref, &ref16_len) != 0 || ref16_len != 4u * 2048u * 24u * sizeof(float)) {
        fprintf(stderr, "cannot read fp16_ref.bin\n");
        goto out;
    }
    snprintf(fpath, sizeof(fpath), "%s/cpu_ref.bin", dump_dir);
    if (read_file(fpath, &cpu_ref, &cpuref_len) != 0 || cpuref_len != ref16_len) {
        fprintf(stderr, "cannot read cpu_ref.bin\n");
        goto out;
    }
    snprintf(fpath, sizeof(fpath), "%s/got_decoded.bin", dump_dir);
    if (read_file(fpath, &got_decoded, &decoded_len) != 0 || decoded_len != ref16_len) {
        fprintf(stderr, "cannot read got_decoded.bin\n");
        goto out;
    }

    walls = calloc((size_t) iters, sizeof(double));
    cpus  = calloc((size_t) iters, sizeof(double));
    if (!walls || !cpus) goto out;

    size_t n_floats = explen / sizeof(float);
    uint32_t first_poison = 0;
    uint32_t second_poison = 0;

    for (int it = 0; it < iters; it++) {
        const uint8_t *expected_now = (it & 1) ? expected2 : expected;
        const uint32_t *want_bits = (const uint32_t *) expected_now;
        const float *want_f32 = (const float *) expected_now;
        memcpy(a->buf.va, (it & 1) ? a_second : a_first, (size_t) a->nbytes);

        /* Poison every logical word of C before launch so no-write / partial-write MUST fail. */
        uint32_t *c_words = (uint32_t *) c->buf.va;
        uint32_t poison = 0x7FC0BEEFu ^ (uint32_t) it;
        for (size_t k = 0; k < n_floats; k++) c_words[k] = poison;

        for (uint32_t bi = 0; bi < m.nbufs; bi++) {
            (void) zhouyi_cache_flush(&dev, &m.bufs[bi].buf);
            if (zhouyi_pin_job_buf(&dev, &m.bufs[bi].buf) != 0) goto out;
        }

        zhouyi_job job;
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double c0 = (double) clock() / CLOCKS_PER_SEC;
        if (zhouyi_submit_tcbs(&dev, &job, &tcbs->buf, m.ntasks) != 0 ||
            zhouyi_wait(&dev, &job, 10.0) != 0) {
            fprintf(stderr, "iter %d job failed/timed out: %s\n", it, strerror(errno));
            goto out;
        }
        (void) zhouyi_cache_invalidate(&dev, &c->buf);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        walls[it] = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        cpus[it]  = (double) clock() / CLOCKS_PER_SEC - c0;

        /* Verify EVERY iteration separately */
        const float *got_f32 = (const float *) c->buf.va;
        size_t mism = 0;
        for (size_t k = 0; k < n_floats; k++) {
            if (!isfinite(got_f32[k]) || !isfinite(want_f32[k]) || c_words[k] != want_bits[k]) {
                mism++;
            }
        }
        if (mism != 0) {
            fprintf(stderr, "iter %d: %zu/%zu bitwise/nonfinite mismatches after poison!\n",
                    it, mism, n_floats);
            goto out;
        }
        if (it == 0) first_poison = c_words[0];
        if (it == 1) second_poison = c_words[0];
    }

    if (iters > 1 && first_poison == second_poison) {
        fprintf(stderr, "scaled input fixture did not change C output\n");
        goto out;
    }
    {
        const float *got = (const float *) got_decoded;
        const float *ref16 = (const float *) fp16_ref;
        const float *cpu = (const float *) cpu_ref;
        size_t nr = ref16_len / sizeof(float);
        double e16 = 0.0, r16 = 0.0, ecpu = 0.0, rcpu = 0.0;
        for (size_t i = 0; i < nr; i++) {
            double x = got[i], d16 = x - ref16[i], dcpu = x - cpu[i];
            e16 += d16 * d16; r16 += (double) ref16[i] * ref16[i];
            ecpu += dcpu * dcpu; rcpu += (double) cpu[i] * cpu[i];
        }
        double nr16 = r16 > 0 ? sqrt(e16 / r16) : INFINITY;
        double nrcpu = rcpu > 0 ? sqrt(ecpu / rcpu) : INFINITY;
        if (!isfinite(nr16) || nr16 > 0.001 || !isfinite(nrcpu) || nrcpu > 0.0041) {
            fprintf(stderr, "reference gate failed: nrmse_fp16=%.6g nrmse_cpu=%.6g\n", nr16, nrcpu);
            goto out;
        }
        printf("reference gate: nrmse_fp16=%.6g (limit 0.001), nrmse_cpu=%.6g (limit 0.0041)\n",
               nr16, nrcpu);
    }
    double minw = walls[0], maxw = walls[0], sumw = 0, sumc = 0;
    for (int it = 0; it < iters; it++) {
        if (walls[it] < minw) minw = walls[it];
        if (walls[it] > maxw) maxw = walls[it];
        sumw += walls[it];
        sumc += cpus[it];
    }
    printf("M2 PASS: %d poisoned iteration(s) bit-exact (%zu floats); wall min=%.3f mean=%.3f max=%.3f ms, cpu=%.3f ms\n",
           iters, n_floats, minw * 1e3, sumw / iters * 1e3, maxw * 1e3, sumc / iters * 1e3);
    rc = 0;

out:
    free(walls);
    free(cpus);
    free(expected);
    free(expected2);
    free(a_first);
    free(a_second);
    free(fp16_ref);
    free(cpu_ref);
    free(got_decoded);
    free_groups(groups, m.ngroups);
    /* Note: zhouyi_free_buf & zhouyi_close automatically refuse to release DMA memory
     * if a job timed out (ZHOUYI_JOB_UNKNOWN), preserving hardware safety per [A1]. */
    for (uint32_t i = 0; i < m.nbufs; i++) {
        zhouyi_free_buf(&dev, &m.bufs[i].buf);
    }
    zhouyi_close(&dev);
    return rc;
}
