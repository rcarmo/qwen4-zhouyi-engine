#ifndef ZHOUYI_H
#define ZHOUYI_H

/*
 * Raw Arm China Zhouyi v3 NPU driver interface (/dev/aipu, DKMS 6.2.0-1).
 *
 * Consolidates device open/alloc, v3 TCB chain construction, and job submit/poll.
 * Hardware rules (see AGENTS.md and plan.md [A1]):
 *   - Never unload `aipu` with a job outstanding.
 *   - Never retry a timed-out or uncertain kernel job.
 *   - Never munmap / AIPU_IOCTL_FREE_BUF memory referenced by an unresolved job;
 *     quarantine the device handle and hold all in-flight buffers until confirmed idle.
 */

#include <armchina_aipu.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#define ZHOUYI_ASID0_LIMIT  0xC0000000ULL
#define ZHOUYI_TCB_LEN      128u
#define ZHOUYI_HEAD_TCBS    3u
#define ZHOUYI_TASK_INDEX   ZHOUYI_HEAD_TCBS
#define ZHOUYI_DEP_PRE_ALL  (2u << 4)
#define ZHOUYI_MAX_PINNED   64u

typedef enum {
    ZHOUYI_JOB_IDLE = 0,
    ZHOUYI_JOB_SUBMITTED,
    ZHOUYI_JOB_COMPLETED,
    ZHOUYI_JOB_FAILED,
    ZHOUYI_JOB_UNKNOWN,  /* Timeout or query ioctl error: buffers MUST stay pinned */
} zhouyi_job_state;

/* Optional ioctl/mmap hooks for offline A1 unit tests (NULL = real syscalls). */
typedef struct zhouyi_ops {
    int   (*open_fn)(const char *path, int flags);
    int   (*close_fn)(int fd);
    int   (*ioctl_fn)(int fd, unsigned long req, void *arg);
    void *(*mmap_fn)(void *addr, size_t len, int prot, int flags, int fd, off_t off);
    int   (*munmap_fn)(void *addr, size_t len);
} zhouyi_ops;

struct zhouyi_buf;

typedef struct zhouyi_dev {
    int fd;
    uint64_t asid0;
    uint32_t isa_version;
    uint32_t cluster_cnt;
    uint32_t core_cnt;
    uint32_t tec_cnt;
    int grid_id;
    uint64_t next_job_id;
    int quarantined;
    int in_flight_jobs;
    int unknown_jobs;  /* >0 if any job timed out or lost status; blocks free/close */
    uint64_t active_job_id;
    struct zhouyi_buf *pinned[ZHOUYI_MAX_PINNED];
    uint32_t npinned;
    const zhouyi_ops *ops;
} zhouyi_dev;

typedef struct zhouyi_buf {
    uint64_t pa;
    uint64_t dev_offset;
    uint64_t nbytes;
    uint64_t map_bytes;
    void *va;
    int pinned_by_job;
} zhouyi_buf;

typedef struct zhouyi_task_slot {
    uint32_t sp;  /* Stack TOP device address (stack_base + stack_nbytes), NOT base */
    uint32_t pp;  /* Task parameter buffer device address */
    uint32_t dp;  /* Task private scratch buffer device address */
} zhouyi_task_slot;

typedef struct zhouyi_group {
    uint32_t spc;  /* Kernel text start PC (ASID0-relative device address) */
    uint32_t cp;   /* Constant pool base (ASID0-relative device address) */
    const zhouyi_task_slot *tasks;
    uint32_t ntasks;
    uint32_t dep;  /* Dependency flags on task 0 of groups > 0 (e.g. ZHOUYI_DEP_PRE_ALL) */
} zhouyi_group;

typedef struct zhouyi_job {
    uint64_t job_id;
    zhouyi_job_state state;
} zhouyi_job;

int zhouyi_open_with_ops(zhouyi_dev *dev, const char *path, const zhouyi_ops *ops);
int zhouyi_open(zhouyi_dev *dev, const char *path);

/* Returns 0 if closed cleanly, -1 (EBUSY) if in-flight/unknown jobs hold DMA ownership. */
int zhouyi_close(zhouyi_dev *dev);

int zhouyi_req_buf(zhouyi_dev *dev, zhouyi_buf *buf, size_t nbytes, int data_type);
int zhouyi_free_buf(zhouyi_dev *dev, zhouyi_buf *buf);
int zhouyi_cache_invalidate(zhouyi_dev *dev, const zhouyi_buf *buf);
int zhouyi_cache_flush(zhouyi_dev *dev, const zhouyi_buf *buf);

/* Checked ASID0-relative device address conversion: verifies [pa, pa + map_bytes) fits < 0xC0000000. */
int zhouyi_dev_addr_checked(const zhouyi_dev *dev, const zhouyi_buf *buf, uint32_t *out_addr);
uint32_t zhouyi_dev_addr(const zhouyi_dev *dev, const zhouyi_buf *buf);

/* Register buffers referenced by the next submitted job so timeout/unknown holds them pinned. */
int zhouyi_pin_job_buf(zhouyi_dev *dev, zhouyi_buf *buf);
void zhouyi_unpin_all_if_idle(zhouyi_dev *dev);

int zhouyi_build_tcbs(zhouyi_dev *dev, zhouyi_buf *tcbs, uint32_t grid_id,
                      const zhouyi_group *groups, uint32_t ngroups);

/* head_pa, first_task_pa, last_task_pa MUST be 64-bit physical addresses inside `tcbs`. */
int zhouyi_submit_tcbs(zhouyi_dev *dev, zhouyi_job *job, zhouyi_buf *tcbs, uint32_t ntasks);
int zhouyi_submit(zhouyi_dev *dev, zhouyi_job *job, uint64_t head_pa,
                  uint64_t first_task_pa, uint64_t last_task_pa);
int zhouyi_wait(zhouyi_dev *dev, zhouyi_job *job, double timeout_s);

#endif /* ZHOUYI_H */
