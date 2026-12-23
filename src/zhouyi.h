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

#include <stddef.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/types.h>

#if defined(__has_include) && __has_include(<armchina_aipu.h>)
#include <armchina_aipu.h>
#define QWEN4_REAL_AIPU_UAPI 1
#else
/* Portable fallback UAPI declarations when building or running offline CPU/mocked
 * tests on hosts without the CIX/ArmChina `aipu` DKMS kernel headers installed. */
#define AIPU_IOCTL_MAGIC 'A'

enum {
    AIPU_ISA_VERSION_ZHOUYI_V3   = 5,
    AIPU_ISA_VERSION_ZHOUYI_V3_2 = 6,
};

enum {
    AIPU_MM_DATA_TYPE_NONE   = 0,
    AIPU_MM_DATA_TYPE_TEXT   = 1,
    AIPU_MM_DATA_TYPE_RODATA = 2,
    AIPU_MM_DATA_TYPE_STACK  = 3,
    AIPU_MM_DATA_TYPE_STATIC = 4,
    AIPU_MM_DATA_TYPE_REUSE  = 5,
    AIPU_MM_DATA_TYPE_TCB    = 6,
};

enum {
    AIPU_BUF_REGION_DEFAULT = 0,
};

enum {
    AIPU_JOB_EXEC_FLAG_QOS_SLOW    = (1u << 2),
    AIPU_JOB_EXEC_FLAG_MULTI_GROUP = (1u << 4),
};

enum {
    AIPU_JOB_STATE_DONE      = 0x3,
    AIPU_JOB_STATE_EXCEPTION = 0x4,
};

struct aipu_cluster_cap {
    uint32_t id;
    uint32_t core_cnt;
    uint32_t aiff_cnt;
    uint32_t tec_cnt;
    uint32_t gm_bytes;
};

struct aipu_partition_cap {
    uint32_t id;
    uint32_t arch;
    uint32_t version;
    uint32_t config;
    uint32_t cluster_cnt;
    struct aipu_cluster_cap clusters[8];
};

struct aipu_cap {
    uint32_t partition_cnt;
    uint32_t is_homogeneous;
    uint64_t asid_base[4];
    uint32_t dtf_cnt;
    struct aipu_partition_cap partition_cap;
};

struct aipu_buf_desc {
    uint64_t pa;
    uint64_t dev_offset;
    uint64_t bytes;
    uint8_t  asid;
    uint8_t  region;
    uint32_t mode;
};

struct aipu_buf_request {
    uint64_t bytes;
    uint32_t align_in_page;
    uint32_t data_type;
    uint8_t  region;
    uint8_t  asid;
    uint32_t reserve_iova_size;
    uint32_t exec_id;
    struct aipu_buf_desc desc;
};

struct aipu_job_desc {
    uint32_t is_defer_run;
    uint32_t version_compatible;
    uint32_t core_id;
    uint32_t do_trigger;
    uint32_t aipu_arch;
    uint32_t aipu_version;
    uint32_t aipu_config;
    uint32_t start_pc_addr;
    uint32_t intr_handler_addr;
    uint32_t data_0_addr;
    uint32_t data_1_addr;
    uint64_t job_id;
    uint32_t enable_prof;
    int32_t  profile_fd;
    uint64_t profile_pa;
    uint32_t profile_sz;
    uint32_t enable_asid;
    uint64_t asid0_base;
    uint64_t asid1_base;
    uint64_t asid2_base;
    uint64_t asid3_base;
    uint64_t head_tcb_pa;
    uint64_t first_task_tcb_pa;
    uint64_t last_task_tcb_pa;
    uint64_t tail_tcb_pa;
    uint32_t exec_flag;
    uint32_t dtcm_size_kb;
    uint32_t enable_poll_opt;
    uint64_t exec_id;
};

struct aipu_job_status_desc {
    uint64_t job_id;
    uint32_t thread_id;
    uint32_t state;
    struct {
        int64_t  execution_time_ns;
        uint32_t rdata_tot_msb;
        uint32_t rdata_tot_lsb;
        uint32_t wdata_tot_msb;
        uint32_t wdata_tot_lsb;
        uint32_t tot_cycle_msb;
        uint32_t tot_cycle_lsb;
    } pdata;
};

struct aipu_job_status_query {
    uint32_t max_cnt;
    uint32_t of_this_thread;
    struct aipu_job_status_desc *status;
    uint32_t poll_cnt;
};

#define AIPU_IOCTL_QUERY_CAP         _IOR(AIPU_IOCTL_MAGIC,  0, struct aipu_cap)
#define AIPU_IOCTL_REQ_BUF           _IOWR(AIPU_IOCTL_MAGIC, 2, struct aipu_buf_request)
#define AIPU_IOCTL_FREE_BUF          _IOW(AIPU_IOCTL_MAGIC,  3, struct aipu_buf_desc)
#define AIPU_IOCTL_SCHEDULE_JOB      _IOW(AIPU_IOCTL_MAGIC,  5, struct aipu_job_desc)
#define AIPU_IOCTL_QUERY_STATUS      _IOWR(AIPU_IOCTL_MAGIC, 6, struct aipu_job_status_query)
#define AIPU_IOCTL_ALLOC_GRID_ID     _IOR(AIPU_IOCTL_MAGIC, 14, int)
#define AIPU_IOCTL_BUF_CACHE_INVALID _IOW(AIPU_IOCTL_MAGIC, 19, struct aipu_buf_desc)
#define AIPU_IOCTL_BUF_CACHE_FLUSH   _IOW(AIPU_IOCTL_MAGIC, 20, struct aipu_buf_desc)
#endif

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
