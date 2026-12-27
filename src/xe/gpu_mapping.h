#pragma once

#include "xe_backend.h"
#include <linux/fs.h>
#include <sys/ioctl.h>
/* i915 needs writable pins. An unlinked reflink permits a shared writable
 * mapping without granting write access to the source GGUF. Never copy bytes
 * or fall back to a private writable mapping if reflinking is unavailable. */
static inline size_t gguf_try_shared_reflink(gguf_file *f) {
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

static inline void gpu_track(const void *base, size_t size, size_t shared_bytes) {
    qwen4_xe_track_mapping(base, size, shared_bytes);
}

static inline int gpu_untrack(const void *base) {
    return qwen4_xe_untrack_mapping(base);
}
