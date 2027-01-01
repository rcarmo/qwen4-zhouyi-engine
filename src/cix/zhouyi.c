#include "zhouyi.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define ZHOUYI_LOAD_OVERHANG 16u
#define ZHOUYI_PAGE          4096u
#define QUERY_SLOTS          16u

/* TCB v3 header/task constants and byte offsets (128 B per TCB) */
#define GRID_SEGMMU_COUNT 3u
#define FLAG_TASK         1u
#define FLAG_GROUP_END    (1u << 6)
#define INTERRUPT_EN      0x73du
#define ASID_RD           (1u << 6)
#define ASID_WR           (1u << 5)
#define GROUP_ID_X        1u

#define T_FLAG         0
#define T_NEXT         4
#define T_SPC          12
#define T_INTERRUPT_EN 16
#define T_GROUP_ID     20
#define T_GRID_ID      22
#define T_TASK_ID      26
#define T_GRID_DIM     28
#define T_GROUP_DIM    34
#define T_GROUP_ID_X   40
#define T_TASK_ID_X    46
#define T_SP           52
#define T_PP           56
#define T_DP           60
#define T_CP           64
#define T_TCBP         108

static int real_open(const char *path, int flags) { return open(path, flags); }
static int real_close(int fd) { return close(fd); }
static int real_ioctl(int fd, unsigned long req, void *arg) { return ioctl(fd, req, arg); }
static void *real_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    return mmap(addr, len, prot, flags, fd, off);
}
static int real_munmap(void *addr, size_t len) { return munmap(addr, len); }

static const zhouyi_ops DEFAULT_OPS = {
    .open_fn = real_open,
    .close_fn = real_close,
    .ioctl_fn = real_ioctl,
    .mmap_fn = real_mmap,
    .munmap_fn = real_munmap,
};

static uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
static void put_u16(uint8_t *t, size_t off, uint16_t v) { memcpy(t + off, &v, 2); }
static void put_u32(uint8_t *t, size_t off, uint32_t v) { memcpy(t + off, &v, 4); }
static void put_u64(uint8_t *t, size_t off, uint64_t v) { memcpy(t + off, &v, 8); }

int zhouyi_open_with_ops(zhouyi_dev *dev, const char *path, const zhouyi_ops *ops) {
    if (!dev || !path) {
        errno = EINVAL;
        return -1;
    }
    memset(dev, 0, sizeof(*dev));
    dev->ops = ops ? ops : &DEFAULT_OPS;
#ifndef QWEN4_REAL_AIPU_UAPI
    if (!ops || ops == &DEFAULT_OPS) { dev->fd = -1; errno = ENOSYS; return -1; }
#endif
    dev->next_job_id = 0x4660000ULL;
    dev->fd = dev->ops->open_fn(path, O_RDWR | O_CLOEXEC);
    if (dev->fd < 0) return -1;

    struct aipu_cap cap;
    memset(&cap, 0, sizeof(cap));
    if (dev->ops->ioctl_fn(dev->fd, AIPU_IOCTL_QUERY_CAP, &cap) != 0) goto fail;
    if (cap.partition_cnt != 1 || cap.partition_cap.cluster_cnt < 1) {
        errno = ENOTSUP;
        goto fail;
    }
    if (cap.partition_cap.version != AIPU_ISA_VERSION_ZHOUYI_V3 &&
        cap.partition_cap.version != AIPU_ISA_VERSION_ZHOUYI_V3_2) {
        errno = ENOTSUP;
        goto fail;
    }
    if (cap.partition_cap.clusters[0].core_cnt < 1 ||
        cap.partition_cap.clusters[0].tec_cnt < 1) {
        errno = ENOTSUP;
        goto fail;
    }
    dev->asid0 = cap.asid_base[0];
    dev->isa_version = cap.partition_cap.version;
    dev->cluster_cnt = cap.partition_cap.cluster_cnt;
    dev->core_cnt = cap.partition_cap.clusters[0].core_cnt;
    dev->tec_cnt = cap.partition_cap.clusters[0].tec_cnt;

    int grid_id = 0;
    if (dev->ops->ioctl_fn(dev->fd, AIPU_IOCTL_ALLOC_GRID_ID, &grid_id) != 0) goto fail;
    if (grid_id < 0 || grid_id > UINT16_MAX) {
        errno = ERANGE;
        goto fail;
    }
    dev->grid_id = grid_id;
    return 0;

fail: {
    int e = errno;
    dev->ops->close_fn(dev->fd);
    dev->fd = -1;
    errno = e;
    return -1;
}
}

int zhouyi_open(zhouyi_dev *dev, const char *path) {
    return zhouyi_open_with_ops(dev, path, &DEFAULT_OPS);
}

int zhouyi_close(zhouyi_dev *dev) {
    if (!dev) {
        errno = EINVAL;
        return -1;
    }
    if (dev->in_flight_jobs > 0 || dev->unknown_jobs > 0) {
        /* Never close /dev/aipu with an unresolved job: driver release frees DMA pages. */
        errno = EBUSY;
        return -1;
    }
    if (dev->fd >= 0) {
        const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
        if (ops->close_fn(dev->fd) != 0) return -1;
    }
    dev->fd = -1;
    return 0;
}

int zhouyi_dev_addr_checked(const zhouyi_dev *dev, const zhouyi_buf *buf, uint32_t *out_addr) {
    if (!dev || !buf || !out_addr || buf->map_bytes == 0) {
        errno = EINVAL;
        return -1;
    }
    if (buf->pa < dev->asid0) {
        errno = ERANGE;
        return -1;
    }
    uint64_t rel = buf->pa - dev->asid0;
    if (rel > ZHOUYI_ASID0_LIMIT || buf->map_bytes > ZHOUYI_ASID0_LIMIT - rel) {
        errno = ERANGE;
        return -1;
    }
    *out_addr = (uint32_t) rel;
    return 0;
}

uint32_t zhouyi_dev_addr(const zhouyi_dev *dev, const zhouyi_buf *buf) {
    uint32_t addr = 0;
    if (zhouyi_dev_addr_checked(dev, buf, &addr) != 0) return UINT32_MAX;
    return addr;
}

int zhouyi_req_buf(zhouyi_dev *dev, zhouyi_buf *buf, size_t nbytes, int data_type) {
    if (!dev || !buf || dev->fd < 0 || nbytes == 0) {
        errno = EINVAL;
        return -1;
    }
    if (dev->quarantined) {
        errno = ESHUTDOWN;
        return -1;
    }
    memset(buf, 0, sizeof(*buf));
    if ((uint64_t) nbytes > ZHOUYI_ASID0_LIMIT - ZHOUYI_LOAD_OVERHANG - ZHOUYI_PAGE) {
        errno = EOVERFLOW;
        return -1;
    }

    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    struct aipu_buf_request rq;
    memset(&rq, 0, sizeof(rq));
    rq.bytes = round_up((uint64_t) nbytes + ZHOUYI_LOAD_OVERHANG, ZHOUYI_PAGE);
    rq.align_in_page = 1;
    rq.data_type = data_type;
    rq.region = AIPU_BUF_REGION_DEFAULT;
    rq.asid = 0;
    if (ops->ioctl_fn(dev->fd, AIPU_IOCTL_REQ_BUF, &rq) != 0) return -1;

    /* Validate returned descriptor before mapping; free driver allocation on any rejection. */
    if (rq.desc.bytes < rq.bytes || rq.desc.pa < dev->asid0 ||
        (rq.desc.pa - dev->asid0) > ZHOUYI_ASID0_LIMIT ||
        rq.desc.bytes > ZHOUYI_ASID0_LIMIT - (rq.desc.pa - dev->asid0)) {
        ops->ioctl_fn(dev->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
        errno = ERANGE;
        return -1;
    }

    void *va = ops->mmap_fn(NULL, rq.desc.bytes, PROT_READ | PROT_WRITE,
                            MAP_SHARED, dev->fd, (off_t) rq.desc.dev_offset);
    if (va == MAP_FAILED) {
        int e = errno;
        ops->ioctl_fn(dev->fd, AIPU_IOCTL_FREE_BUF, &rq.desc);
        errno = e;
        return -1;
    }
    memset(va, 0, rq.desc.bytes);
    buf->pa = rq.desc.pa;
    buf->dev_offset = rq.desc.dev_offset;
    buf->nbytes = nbytes;
    buf->map_bytes = rq.desc.bytes;
    buf->va = va;
    return 0;
}

int zhouyi_free_buf(zhouyi_dev *dev, zhouyi_buf *buf) {
    if (!dev || !buf) {
        errno = EINVAL;
        return -1;
    }
    if (buf->pa == 0 && (!buf->va || buf->va == MAP_FAILED)) {
        memset(buf, 0, sizeof(*buf));
        return 0;
    }
    if (buf->pinned_by_job > 0 || dev->in_flight_jobs > 0 || dev->unknown_jobs > 0) {
        errno = EBUSY;
        return -1;
    }
    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    int rc = 0;
    int saved_errno = 0;
    if (buf->va && buf->va != MAP_FAILED) {
        if (ops->munmap_fn(buf->va, buf->map_bytes) != 0) {
            rc = -1;
            saved_errno = errno;
        }
    }
    if (buf->pa != 0 && dev->fd >= 0) {
        struct aipu_buf_desc desc;
        memset(&desc, 0, sizeof(desc));
        desc.pa = buf->pa;
        desc.dev_offset = buf->dev_offset;
        desc.bytes = buf->map_bytes;
        if (ops->ioctl_fn(dev->fd, AIPU_IOCTL_FREE_BUF, &desc) != 0) {
            rc = -1;
            if (!saved_errno) saved_errno = errno;
        }
    }
    if (rc != 0) {
        dev->quarantined = 1;
        errno = saved_errno;
        return -1;
    }
    memset(buf, 0, sizeof(*buf));
    return 0;
}

int zhouyi_cache_invalidate(zhouyi_dev *dev, const zhouyi_buf *buf) {
    if (!dev || !buf || dev->fd < 0 || buf->pa == 0 || buf->map_bytes == 0) {
        errno = EINVAL;
        return -1;
    }
    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    struct aipu_buf_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.pa = buf->pa;
    desc.dev_offset = buf->dev_offset;
    desc.bytes = buf->map_bytes;
    return ops->ioctl_fn(dev->fd, AIPU_IOCTL_BUF_CACHE_INVALID, &desc);
}

int zhouyi_cache_flush(zhouyi_dev *dev, const zhouyi_buf *buf) {
    if (!dev || !buf || dev->fd < 0 || buf->pa == 0 || buf->map_bytes == 0) {
        errno = EINVAL;
        return -1;
    }
    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    struct aipu_buf_desc desc;
    memset(&desc, 0, sizeof(desc));
    desc.pa = buf->pa;
    desc.dev_offset = buf->dev_offset;
    desc.bytes = buf->map_bytes;
    return ops->ioctl_fn(dev->fd, AIPU_IOCTL_BUF_CACHE_FLUSH, &desc);
}

int zhouyi_pin_job_buf(zhouyi_dev *dev, zhouyi_buf *buf) {
    if (!dev || !buf || buf->map_bytes == 0) {
        errno = EINVAL;
        return -1;
    }
    for (uint32_t i = 0; i < dev->npinned; i++) {
        if (dev->pinned[i] == buf) return 0;
    }
    if (dev->npinned >= ZHOUYI_MAX_PINNED) {
        errno = ENOSPC;
        return -1;
    }
    buf->pinned_by_job++;
    dev->pinned[dev->npinned++] = buf;
    return 0;
}

void zhouyi_unpin_all_if_idle(zhouyi_dev *dev) {
    if (!dev || dev->in_flight_jobs > 0 || dev->unknown_jobs > 0) return;
    for (uint32_t i = 0; i < dev->npinned; i++) {
        if (dev->pinned[i] && dev->pinned[i]->pinned_by_job > 0) {
            dev->pinned[i]->pinned_by_job--;
        }
        dev->pinned[i] = NULL;
    }
    dev->npinned = 0;
}

int zhouyi_build_tcbs(zhouyi_dev *dev, zhouyi_buf *tcbs, uint32_t grid_id,
                      const zhouyi_group *groups, uint32_t ngroups) {
    if (!dev || !tcbs || !tcbs->va || ngroups < 1 || ngroups > UINT16_MAX ||
        grid_id > UINT16_MAX || !groups) {
        errno = EINVAL;
        return -1;
    }
    uint32_t ntasks = 0;
    for (uint32_t g = 0; g < ngroups; g++) {
        if (groups[g].ntasks < 1 || groups[g].ntasks > UINT16_MAX || !groups[g].tasks) {
            errno = EINVAL;
            return -1;
        }
        if (ntasks > UINT32_MAX - groups[g].ntasks) {
            errno = EOVERFLOW;
            return -1;
        }
        ntasks += groups[g].ntasks;
    }
    uint64_t total_tcbs = (uint64_t) ZHOUYI_HEAD_TCBS + ntasks;
    if (total_tcbs > UINT64_MAX / ZHOUYI_TCB_LEN) {
        errno = EOVERFLOW;
        return -1;
    }
    uint64_t chain_bytes = total_tcbs * ZHOUYI_TCB_LEN;
    if (tcbs->nbytes < chain_bytes || tcbs->map_bytes < chain_bytes) {
        errno = ENOMEM;
        return -1;
    }

    uint32_t base = 0;
    if (zhouyi_dev_addr_checked(dev, tcbs, &base) != 0) return -1;
    if (chain_bytes > ZHOUYI_ASID0_LIMIT - base) {
        errno = ERANGE;
        return -1;
    }
    if ((dev->asid0 & 0xFFULL) != 0) {
        /* Low bits 5..6 carry ASID_WR | ASID_RD permissions in TCB header. */
        errno = ERANGE;
        return -1;
    }

    uint8_t *t = tcbs->va;
    memset(t, 0, (size_t) chain_bytes);

    uint32_t task0 = base + ZHOUYI_TASK_INDEX * ZHOUYI_TCB_LEN;
    put_u32(t, 0, (GRID_SEGMMU_COUNT << 16) | 0);
    put_u32(t, 4, task0);
    put_u32(t, 20, grid_id << 16);
    put_u64(t, 48, dev->asid0 | ASID_RD | ASID_WR);
    put_u64(t, 56, dev->asid0 | ASID_RD | ASID_WR);
    for (uint32_t k = 1; k <= 2; k++) {
        put_u32(t, k * ZHOUYI_TCB_LEN + 24, 0x31);
        put_u32(t, k * ZHOUYI_TCB_LEN + 88, 0x31);
    }

    uint32_t i = 0;
    for (uint32_t g = 0; g < ngroups; g++) {
        const zhouyi_group *grp = &groups[g];
        for (uint32_t idx = 0; idx < grp->ntasks; idx++, i++) {
            size_t o = (size_t) (ZHOUYI_TASK_INDEX + i) * ZHOUYI_TCB_LEN;
            int last_task = (i == ntasks - 1);
            int last_in_group = (idx == grp->ntasks - 1);
            uint32_t flags = FLAG_TASK;
            if (last_in_group) flags |= FLAG_GROUP_END;
            if (idx == 0 && g > 0) flags |= grp->dep;
            uint32_t next = last_task ? 0 : base + (ZHOUYI_TASK_INDEX + i + 1) * ZHOUYI_TCB_LEN;
            put_u32(t, o + T_FLAG, flags);
            put_u32(t, o + T_NEXT, next);
            put_u32(t, o + T_SPC, grp->spc);
            put_u32(t, o + T_INTERRUPT_EN, INTERRUPT_EN);
            put_u16(t, o + T_GROUP_ID, (uint16_t) g);
            put_u16(t, o + T_GRID_ID, (uint16_t) grid_id);
            put_u16(t, o + T_TASK_ID, (uint16_t) idx);
            put_u16(t, o + T_GRID_DIM, 1);
            put_u16(t, o + T_GRID_DIM + 2, 1);
            put_u16(t, o + T_GRID_DIM + 4, 1);
            put_u16(t, o + T_GROUP_DIM, (uint16_t) grp->ntasks);
            put_u16(t, o + T_GROUP_DIM + 2, 1);
            put_u16(t, o + T_GROUP_DIM + 4, 1);
            put_u16(t, o + T_GROUP_ID_X, GROUP_ID_X);
            put_u16(t, o + T_TASK_ID_X, (uint16_t) idx);
            put_u32(t, o + T_SP, grp->tasks[idx].sp);
            put_u32(t, o + T_PP, grp->tasks[idx].pp);
            put_u32(t, o + T_DP, grp->tasks[idx].dp);
            put_u32(t, o + T_CP, grp->cp);
            put_u32(t, o + T_TCBP, base + (ZHOUYI_TASK_INDEX + i) * ZHOUYI_TCB_LEN);
        }
    }
    return 0;
}

int zhouyi_submit(zhouyi_dev *dev, zhouyi_job *job, uint64_t head_pa,
                  uint64_t first_task_pa, uint64_t last_task_pa) {
    if (!dev || !job || dev->fd < 0) {
        errno = EINVAL;
        return -1;
    }
    if (dev->quarantined) {
        errno = ESHUTDOWN;
        return -1;
    }
    if (dev->in_flight_jobs > 0 || dev->unknown_jobs > 0) {
        errno = EBUSY;
        return -1;
    }
    if (first_task_pa != head_pa + ZHOUYI_TASK_INDEX * ZHOUYI_TCB_LEN ||
        last_task_pa < first_task_pa ||
        ((last_task_pa - first_task_pa) % ZHOUYI_TCB_LEN) != 0) {
        errno = EINVAL;
        return -1;
    }

    /* Refused submissions must not erase an existing job's ownership state. */
    job->job_id = 0;
    job->state = ZHOUYI_JOB_IDLE;
    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    struct aipu_job_desc jd;
    memset(&jd, 0, sizeof(jd));
    jd.job_id = ++dev->next_job_id;
    jd.aipu_arch = 0;
    jd.aipu_version = dev->isa_version;
    jd.exec_flag = AIPU_JOB_EXEC_FLAG_QOS_SLOW | AIPU_JOB_EXEC_FLAG_MULTI_GROUP;
    jd.enable_poll_opt = 1;
    jd.profile_fd = -1;
    jd.asid0_base = dev->asid0;
    jd.head_tcb_pa = head_pa;
    jd.first_task_tcb_pa = first_task_pa;
    jd.last_task_tcb_pa = last_task_pa;
    jd.tail_tcb_pa = last_task_pa;
#if defined(__aarch64__)
    /* Drain Cortex-A720 write-combining gathering buffers before NPU DMA reads TCBs/A/B/C! */
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __sync_synchronize();
#endif
    if (ops->ioctl_fn(dev->fd, AIPU_IOCTL_SCHEDULE_JOB, &jd) != 0) {
        zhouyi_unpin_all_if_idle(dev);
        return -1;
    }
    job->job_id = jd.job_id;
    job->state = ZHOUYI_JOB_SUBMITTED;
    dev->active_job_id = jd.job_id;
    dev->in_flight_jobs = 1;
    return 0;
}

int zhouyi_submit_tcbs(zhouyi_dev *dev, zhouyi_job *job, zhouyi_buf *tcbs, uint32_t ntasks) {
    if (!dev || !job || !tcbs || ntasks < 1 || dev->fd < 0) {
        errno = EINVAL;
        return -1;
    }
    if (dev->quarantined) {
        errno = ESHUTDOWN;
        return -1;
    }
    if (dev->in_flight_jobs > 0 || dev->unknown_jobs > 0) {
        errno = EBUSY;
        return -1;
    }
    uint64_t need = ((uint64_t) ZHOUYI_HEAD_TCBS + ntasks) * ZHOUYI_TCB_LEN;
    if (tcbs->nbytes < need || tcbs->map_bytes < need || tcbs->pa == 0) {
        errno = EINVAL;
        return -1;
    }
    if (zhouyi_pin_job_buf(dev, tcbs) != 0) return -1;
    uint64_t head_pa = tcbs->pa;
    uint64_t first_pa = head_pa + ZHOUYI_TASK_INDEX * ZHOUYI_TCB_LEN;
    uint64_t last_pa = head_pa + ((uint64_t) ZHOUYI_TASK_INDEX + ntasks - 1) * ZHOUYI_TCB_LEN;
    if (zhouyi_submit(dev, job, head_pa, first_pa, last_pa) != 0) {
        zhouyi_unpin_all_if_idle(dev);
        return -1;
    }
    return 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int zhouyi_wait(zhouyi_dev *dev, zhouyi_job *job, double timeout_s) {
    if (!dev || !job || dev->fd < 0 || job->state != ZHOUYI_JOB_SUBMITTED) {
        errno = EINVAL;
        return -1;
    }
    const zhouyi_ops *ops = dev->ops ? dev->ops : &DEFAULT_OPS;
    struct aipu_job_status_desc st[QUERY_SLOTS];
    struct aipu_job_status_query q;
    memset(&q, 0, sizeof(q));
    q.max_cnt = QUERY_SLOTS;
    q.of_this_thread = 0;
    q.status = st;
    double t0 = now_s();
    for (;;) {
        q.poll_cnt = 0;
        if (ops->ioctl_fn(dev->fd, AIPU_IOCTL_QUERY_STATUS, &q) != 0) {
            /* Interrupted queries still count against the watchdog deadline. */
            if (errno == EINTR) goto check_deadline;
            /* Status lost while job in flight: hold ownership permanently and quarantine. */
            job->state = ZHOUYI_JOB_UNKNOWN;
            dev->in_flight_jobs = 0;
            dev->unknown_jobs++;
            dev->quarantined = 1;
            return -1;
        }
        if (q.poll_cnt > QUERY_SLOTS) {
            job->state = ZHOUYI_JOB_UNKNOWN;
            dev->in_flight_jobs = 0;
            dev->unknown_jobs++;
            dev->quarantined = 1;
            errno = EPROTO;
            return -1;
        }
        for (uint32_t k = 0; k < q.poll_cnt; k++) {
            if (st[k].job_id != job->job_id) continue;
            dev->in_flight_jobs = 0;
            dev->active_job_id = 0;
            if (st[k].state != AIPU_JOB_STATE_DONE) {
                /* Terminal device exception: hardware retired job with fault; quarantine device,
                 * release buffer pins since hardware confirmed terminal retirement. */
                job->state = ZHOUYI_JOB_FAILED;
                dev->quarantined = 1;
                zhouyi_unpin_all_if_idle(dev);
                errno = EIO;
                return -1;
            }
            job->state = ZHOUYI_JOB_COMPLETED;
#if defined(__aarch64__)
            __asm__ volatile("dsb sy" ::: "memory");
#else
            __sync_synchronize();
#endif
            zhouyi_unpin_all_if_idle(dev);
            return 0;
        }
check_deadline:
        if (now_s() - t0 >= timeout_s) {
            /* Deadline expired with job still unretired: keep buffers pinned, quarantine, never retry. */
            job->state = ZHOUYI_JOB_UNKNOWN;
            dev->in_flight_jobs = 0;
            dev->unknown_jobs++;
            dev->quarantined = 1;
            errno = ETIMEDOUT;
            return -1;
        }
        struct timespec ts = {0, 20000};
        nanosleep(&ts, NULL);
    }
}
