#ifndef ZHOUYI_HW_CAPS_H
#define ZHOUYI_HW_CAPS_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

/*
 * Dynamic host CPU topology, heterogeneity (big.LITTLE / P+E), and physical RAM
 * discovery (pure C, zero hardcoded core IDs or fixed host memory sizes).
 */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cpu_simd.h"
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#include <sys/mman.h>
#endif

#define QWEN4_MAX_DETECTED_CPUS 256

static inline long qwen4_read_sysfs_long(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char buf[64];
    long val = -1;
    if (fgets(buf, sizeof(buf), f)) {
        char *end = NULL;
        long v = strtol(buf, &end, 10);
        if (end != buf && v > 0) val = v;
    }
    fclose(f);
    return val;
}

/* Discover performance (big / P) CPU IDs allowed for this process:
 *   1. If `QWEN4_CPUSET` is set (e.g. "0,1,6-11" or "0,1,2,3"), parse it directly.
 *   2. On Linux, inspect `sched_getaffinity` allowed CPUs and sysfs `cpu_capacity` /
 *      `cpufreq/cpuinfo_max_freq`: if heterogeneous cores exist, keep cores with
 *      `cpu_capacity >= 65%` of peak capacity (or `max_freq >= 75%` of peak freq);
 *      on homogeneous systems or VMs without sysfs cpufreq, keep all allowed CPUs.
 *   3. On non-Linux POSIX hosts, return `0 .. min(_SC_NPROCESSORS_ONLN, max_cpus) - 1`. */
static inline int qwen4_detect_perf_cpus(int *out_cpus, int max_cpus, int *out_total_allowed) {
    if (!out_cpus || max_cpus <= 0) return 0;

    const char *custom = getenv("QWEN4_CPUSET");
    if (custom && custom[0]) {
        int n = 0;
        const char *p = custom;
        while (*p && n < max_cpus) {
            while (*p == ',' || *p == ' ' || *p == '\t') p++;
            if (!*p) break;
            char *end = NULL;
            long a = strtol(p, &end, 10);
            if (end == p || a < 0 || a >= QWEN4_MAX_DETECTED_CPUS) break;
            long b = a;
            if (*end == '-') {
                char *end2 = NULL;
                long v2 = strtol(end + 1, &end2, 10);
                if (end2 != end + 1 && v2 >= a) {
                    b = v2 < QWEN4_MAX_DETECTED_CPUS ? v2 : (QWEN4_MAX_DETECTED_CPUS - 1);
                    end = end2;
                }
            }
            for (long c = a; c <= b && n < max_cpus; c++) {
                out_cpus[n++] = (int) c;
            }
            p = end;
        }
        if (out_total_allowed) *out_total_allowed = n;
        if (n > 0) return n;
    }

#ifdef __linux__
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        int cand[QWEN4_MAX_DETECTED_CPUS];
        long cap[QWEN4_MAX_DETECTED_CPUS];
        long freq[QWEN4_MAX_DETECTED_CPUS];
        int n_all = 0;
        long max_cap = -1, min_cap = -1;
        long max_freq = -1, min_freq = -1;

        for (int c = 0; c < CPU_SETSIZE && n_all < QWEN4_MAX_DETECTED_CPUS; c++) {
            if (!CPU_ISSET(c, &allowed)) continue;
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            long cp = qwen4_read_sysfs_long(path);
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            long fq = qwen4_read_sysfs_long(path);

            int sibling_dup = 0;
            char sib_path[128];
            snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            FILE *sf = fopen(sib_path, "r");
            if (sf) {
                char sbuf[64];
                if (fgets(sbuf, sizeof(sbuf), sf)) {
                    char *send = NULL;
                    long primary = strtol(sbuf, &send, 10);
                    if (send != sbuf && primary >= 0 && primary < CPU_SETSIZE &&
                        primary != c && CPU_ISSET((int) primary, &allowed)) {
                        sibling_dup = 1;
                    }
                }
                fclose(sf);
            }
            if (sibling_dup) continue;

            cand[n_all] = c;
            cap[n_all]  = cp;
            freq[n_all] = fq;
            if (cp > 0) {
                if (max_cap < 0 || cp > max_cap) max_cap = cp;
                if (min_cap < 0 || cp < min_cap) min_cap = cp;
            }
            if (fq > 0) {
                if (max_freq < 0 || fq > max_freq) max_freq = fq;
                if (min_freq < 0 || fq < min_freq) min_freq = fq;
            }
            n_all++;
        }

        if (out_total_allowed) *out_total_allowed = n_all;
        if (n_all > 0) {
            if (CPU_HYBRID_ORDER_P_FIRST && !getenv("QWEN4_PERF_ONLY") && max_freq > 0 && min_freq > 0 &&
                min_freq * 100L >= max_freq * 60L) {
                /* Hybrid P+E cores sharing SIMD ISA: order P-cores first, E-cores second */
                int order[QWEN4_MAX_DETECTED_CPUS];
                for (int i = 0; i < n_all; i++) order[i] = i;
                for (int i = 1; i < n_all; i++) {
                    int k = order[i];
                    int j = i;
                    while (j > 0 && freq[order[j - 1]] < freq[k]) {
                        order[j] = order[j - 1];
                        j--;
                    }
                    order[j] = k;
                }
                int n_copy = n_all < max_cpus ? n_all : max_cpus;
                for (int i = 0; i < n_copy; i++) out_cpus[i] = cand[order[i]];
                return n_copy;
            }
            int n_perf = 0;
            /* Prefer architectural cpu_capacity when heterogeneous; otherwise max_freq */
            if (max_cap > 0 && min_cap > 0 && min_cap * 100L < max_cap * 65L) {
                long thr = (max_cap * 65L) / 100L;
                for (int i = 0; i < n_all && n_perf < max_cpus; i++) {
                    if (cap[i] < 0 || cap[i] >= thr) out_cpus[n_perf++] = cand[i];
                }
            } else if (max_freq > 0 && min_freq > 0 && min_freq * 100L < max_freq * 75L) {
                long thr = (max_freq * 75L) / 100L;
                for (int i = 0; i < n_all && n_perf < max_cpus; i++) {
                    if (freq[i] < 0 || freq[i] >= thr) out_cpus[n_perf++] = cand[i];
                }
            }
            if (n_perf > 0) return n_perf;

            int n_copy = n_all < max_cpus ? n_all : max_cpus;
            for (int i = 0; i < n_copy; i++) out_cpus[i] = cand[i];
            return n_copy;
        }
    }
#endif

    long onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (onln < 1) onln = 1;
    if (onln > max_cpus) onln = max_cpus;
    for (int i = 0; i < (int) onln; i++) out_cpus[i] = i;
    if (out_total_allowed) *out_total_allowed = (int) onln;
    return (int) onln;
}

static inline int qwen4_pin_perf_cpus(void) {
#ifdef __linux__
    /* Preserve libgomp's 1-to-1 singleton worker binding when GOMP_CPU_AFFINITY is active. */
    const char *gomp_aff = getenv("GOMP_CPU_AFFINITY");
    if (gomp_aff && gomp_aff[0]) {
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (sched_getaffinity(0, sizeof(cur), &cur) == 0 && CPU_COUNT(&cur) == 1) {
            return 0;
        }
    }
    int cpus[QWEN4_MAX_DETECTED_CPUS];
    int n = qwen4_detect_perf_cpus(cpus, QWEN4_MAX_DETECTED_CPUS, NULL);
    if (n <= 0) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < n; i++) {
        if (cpus[i] >= 0 && cpus[i] < CPU_SETSIZE) CPU_SET(cpus[i], &set);
    }
    return sched_setaffinity(0, sizeof(set), &set);
#else
    return 0;
#endif
}

/* Widen non-compute HTTP/accept threads off libgomp's singleton CPU 0 slot AFTER
 * the dedicated inference worker thread has initialized its 1-to-1 OpenMP team. */
static inline void qwen4_widen_io_thread_cpus(void) {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    const char *custom = getenv("QWEN4_CPUSET");
    const char *spec = (custom && custom[0]) ? custom : getenv("GOMP_CPU_AFFINITY");
    if (spec && spec[0]) {
        const char *p = spec;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') p++;
            if (!*p) break;
            char *end = NULL;
            long a = strtol(p, &end, 10);
            if (end == p || a < 0 || a >= CPU_SETSIZE) break;
            long b = a;
            if (*end == '-') {
                char *end2 = NULL;
                long v2 = strtol(end + 1, &end2, 10);
                if (end2 != end + 1 && v2 >= a) {
                    b = v2 < CPU_SETSIZE ? v2 : (CPU_SETSIZE - 1);
                    end = end2;
                }
            }
            for (long c = a; c <= b; c++) {
                CPU_SET((int) c, &set);
                count++;
                if (!custom || !custom[0]) {
                    char sib_path[128], sbuf[64];
                    snprintf(sib_path, sizeof(sib_path), "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", c);
                    FILE *sf = fopen(sib_path, "r");
                    if (sf) {
                        if (fgets(sbuf, sizeof(sbuf), sf)) {
                            const char *sp = sbuf;
                            while (*sp) {
                                while (*sp == ',' || *sp == ' ' || *sp == '\t' || *sp == '\n') sp++;
                                if (!*sp) break;
                                char *se = NULL;
                                long sa = strtol(sp, &se, 10);
                                if (se == sp || sa < 0 || sa >= CPU_SETSIZE) break;
                                long sb = sa;
                                if (*se == '-') {
                                    char *se2 = NULL;
                                    long sv2 = strtol(se + 1, &se2, 10);
                                    if (se2 != se + 1 && sv2 >= sa && sv2 < CPU_SETSIZE) { sb = sv2; se = se2; }
                                }
                                for (long sc = sa; sc <= sb; sc++) CPU_SET((int) sc, &set);
                                sp = se;
                            }
                        }
                        fclose(sf);
                    }
                }
            }
            p = end;
        }
    }
    if (count > 0) (void) sched_setaffinity(0, sizeof(set), &set);
#endif
}

/* Configure OpenMP thread count, 1-to-1 performance-core affinity, and spin policy
 * dynamically from the detected host topology before `libgomp` initializes its team. */
static inline void qwen4_setup_omp_topology(char **argv, const char *default_spincount) {
    int cpus[QWEN4_MAX_DETECTED_CPUS];
    int total_allowed = 0;
    int n_perf = qwen4_detect_perf_cpus(cpus, QWEN4_MAX_DETECTED_CPUS, &total_allowed);
    if (n_perf < 1) n_perf = 1;

    int want_xe = 0, want_cpu_only = 0;
    if (argv) {
        for (int a = 1; argv[a]; a++) {
            if (strcmp(argv[a], "--xe") == 0) want_xe = 1;
            else if (strcmp(argv[a], "--cpu-only") == 0) want_cpu_only = 1;
        }
    }
    const char *eff_spin = default_spincount;
    if ((want_xe && !want_cpu_only) ||
        (n_perf > 8 && default_spincount && strcmp(default_spincount, "300000") == 0)) {
        /* ~50 us spin avoids futex syscalls on fast CPU barriers while sleeping promptly
         * during multi-millisecond vkWaitForFences so Iris Xe gets full package TDP! */
        eff_spin = "20000";
    }

    char nth_buf[32];
    snprintf(nth_buf, sizeof(nth_buf), "%d", n_perf);

    char aff_buf[1024];
    size_t off = 0;
    aff_buf[0] = '\0';
    for (int i = 0; i < n_perf && off + 16u < sizeof(aff_buf); i++) {
        int w = snprintf(aff_buf + off, sizeof(aff_buf) - off, "%s%d", i ? " " : "", cpus[i]);
        if (w > 0) off += (size_t) w;
    }

#ifdef __linux__
    if (!getenv("_QWEN4_GOMP_INIT") &&
        (!getenv("OMP_NUM_THREADS") || (!getenv("GOMP_CPU_AFFINITY") && off > 0) ||
         !getenv("GOMP_SPINCOUNT"))) {
        char exe_path[4096];
        ssize_t elen = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1u);
        if (elen > 0 && (size_t) elen < sizeof(exe_path) - 1u) {
            exe_path[elen] = '\0';
            setenv("_QWEN4_GOMP_INIT", "1", 1);
            if (!getenv("OMP_NUM_THREADS")) setenv("OMP_NUM_THREADS", nth_buf, 0);
            if (!getenv("OMP_DYNAMIC"))     setenv("OMP_DYNAMIC", "false", 0);
            if (!getenv("GOMP_CPU_AFFINITY") && off > 0) setenv("GOMP_CPU_AFFINITY", aff_buf, 0);
            if (!getenv("GOMP_SPINCOUNT") && eff_spin)
                setenv("GOMP_SPINCOUNT", eff_spin, 0);
            execv(exe_path, argv);
        }
    }
#else
    (void) argv;
#endif
    if (!getenv("OMP_NUM_THREADS")) setenv("OMP_NUM_THREADS", nth_buf, 0);
    if (!getenv("OMP_DYNAMIC"))     setenv("OMP_DYNAMIC", "false", 0);
    if (!getenv("GOMP_SPINCOUNT") && eff_spin)
        setenv("GOMP_SPINCOUNT", eff_spin, 0);
    (void) total_allowed;
}

/* Derive bounded CPU expert-cache budget from host physical RAM (~12.5% of total RAM,
 * clamped to [256 MiB, 16 GiB], overrideable via `QWEN4_CACHE_MB`). */
static inline size_t qwen4_default_cache_bytes(void) {
    const char *env_mb = getenv("QWEN4_CACHE_MB");
    if (env_mb && env_mb[0]) {
        long mb = strtol(env_mb, NULL, 10);
        if (mb >= 64) return (size_t) mb * 1024ULL * 1024ULL;
    }
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psize > 0) {
        uint64_t total = (uint64_t) pages * (uint64_t) psize;
        uint64_t budget = total / 8ULL; /* 12.5% of physical RAM */
        const uint64_t min_b = 256ULL * 1024ULL * 1024ULL;
        const uint64_t max_b = 16384ULL * 1024ULL * 1024ULL;
        if (budget < min_b) budget = min_b;
        if (budget > max_b) budget = max_b;
        if (budget > (uint64_t)(SIZE_MAX / 2u)) budget = (uint64_t)(SIZE_MAX / 2u);
        return (size_t) budget;
    }
    return (size_t)(2048ULL * 1024ULL * 1024ULL);
}

static inline size_t qwen4_default_cache_slots(size_t cache_bytes) {
    /* Average raw GGUF expert projection is ~426 KiB; provide >= 2x metadata slots */
    size_t est = (cache_bytes / (256ULL * 1024ULL)) + 512u;
    if (est < 1024u) est = 1024u;
    if (est > 32768u) est = 32768u;
    return est;
}

/* Advise 2 MiB Transparent Huge Pages on large mapped/arena spans (`[madvise]` THP). */
static inline void qwen4_advise_huge(void *ptr, size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const size_t hp = 2u * 1024u * 1024u;
    if (!ptr || bytes < hp) return;
    long ps = sysconf(_SC_PAGESIZE);
    size_t align = (ps > 0) ? (size_t) ps : 4096u;
    uintptr_t beg = ((uintptr_t) ptr + align - 1u) & ~(uintptr_t)(align - 1u);
    uintptr_t end = ((uintptr_t) ptr + bytes) & ~(uintptr_t)(align - 1u);
    if (end > beg && (size_t)(end - beg) >= hp) {
        (void) madvise((void *) beg, (size_t)(end - beg), MADV_HUGEPAGE);
    }
#else
    (void) ptr;
    (void) bytes;
#endif
}

/* Allocate anonymous heap memory backed by 2 MiB THP when `bytes >= 2 MiB`.
 * Pointers remain 100% compatible with standard `free()`. */
static inline void *qwen4_alloc_huge(size_t bytes) {
    if (bytes == 0) return NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const size_t hp = 2u * 1024u * 1024u;
    if (bytes >= hp) {
        void *p = NULL;
        if (posix_memalign(&p, hp, bytes) == 0 && p) {
            (void) madvise(p, bytes, MADV_HUGEPAGE);
            return p;
        }
    }
#endif
    return malloc(bytes);
}

#endif /* ZHOUYI_HW_CAPS_H */
