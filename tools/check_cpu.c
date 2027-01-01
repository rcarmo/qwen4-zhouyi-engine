/*
 * Consolidated offline CPU & mocked-driver test suite (`make check-offline`).
 *
 * NEVER opens `/dev/aipu` or submits hardware jobs.
 * Covers:
 *   - [A1] Mocked `aipu` ioctl ownership, unwind, quarantine & timeout buffer pinning
 *   - [A3] Offline 13-task q4m parameter planner & bounds checks
 *   - [B2] Q8_0 subnormal/NaN scales, Q8_0/BF16 matmul parity, IQ4_NL, Q2_K, Q4_K
 *   - [C1] 4-stream Hyper-Connection mix/combine & head-only mix invariants
 *   - [C2] Top-8 router normalization, tie-breaking & nonfinite rejection
 *   - [C3] Expert cache nonzero-block hits, component isolation, pin protection & byte cap
 *   - [B1/C2/C3] Optional `--shards <s1> <s2> <s3>`: 882-tensor inventory, split blk.36,
 *                token 42 embedding stride, block 0 cold/warm MoE parity
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "agent_tools.h"
#include "engine.h"
#include "gguf.h"
#include "hw_caps.h"
#include "vision.h"
#include "layers.h"
#include "npu_prefill.h"
#include "quant.h"
#include "speculative.h"
#include "tokenizer.h"
#include "zhouyi.h"
#include "zhouyi_tec.h"

#define ASSERT_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

/* ============================================================================
 * [A1] Mocked /dev/aipu driver fixture (purely in-memory, never touches /dev)
 * ============================================================================ */
typedef struct {
    int      open_ok;
    int      fail_mmap;
    int      fail_invalidate;
    int      high_pa;
    int      wait_mode; /* 0 = DONE, 1 = EXCEPTION, 2 = empty, 3 = EINTR, 4 = EIO, 5 = unrelated ID */
    uint64_t next_pa;
    int      alloc_live;
    uint64_t last_submitted_id;
} mock_aipu_state;

static mock_aipu_state g_mock;

static int mock_open(const char *path, int flags) {
    (void) path; (void) flags;
    if (!g_mock.open_ok) { errno = ENOENT; return -1; }
    return 42;
}

static int mock_close(int fd) {
    return (fd == 42) ? 0 : -1;
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    (void) addr; (void) prot; (void) flags; (void) fd; (void) off;
    if (g_mock.fail_mmap) { errno = ENOMEM; return MAP_FAILED; }
    void *p = calloc(1, len);
    return p ? p : MAP_FAILED;
}

static int mock_munmap(void *addr, size_t len) {
    (void) len;
    free(addr);
    return 0;
}

static int mock_ioctl(int fd, unsigned long req, void *arg) {
    if (fd != 42) { errno = EBADF; return -1; }
    if (req == AIPU_IOCTL_QUERY_CAP) {
        struct aipu_cap *cap = (struct aipu_cap *) arg;
        memset(cap, 0, sizeof(*cap));
        cap->partition_cnt = 1;
        cap->asid_base[0] = 0x100000000ULL;
        cap->partition_cap.version = AIPU_ISA_VERSION_ZHOUYI_V3;
        cap->partition_cap.cluster_cnt = 1;
        cap->partition_cap.clusters[0].core_cnt = 3;
        cap->partition_cap.clusters[0].tec_cnt = 4;
        return 0;
    }
    if (req == AIPU_IOCTL_ALLOC_GRID_ID) {
        *(int *) arg = 7;
        return 0;
    }
    if (req == AIPU_IOCTL_REQ_BUF) {
        struct aipu_buf_request *rq = (struct aipu_buf_request *) arg;
        rq->desc.bytes = rq->bytes;
        rq->desc.pa = g_mock.high_pa ? (0x100000000ULL + ZHOUYI_ASID0_LIMIT) : g_mock.next_pa;
        rq->desc.dev_offset = rq->desc.pa;
        g_mock.next_pa += rq->bytes;
        g_mock.alloc_live++;
        return 0;
    }
    if (req == AIPU_IOCTL_FREE_BUF) {
        g_mock.alloc_live--;
        return 0;
    }
    if (req == AIPU_IOCTL_BUF_CACHE_INVALID || req == AIPU_IOCTL_BUF_CACHE_FLUSH) {
        if (req == AIPU_IOCTL_BUF_CACHE_INVALID && g_mock.fail_invalidate) { errno = EIO; return -1; }
        return 0;
    }
    if (req == AIPU_IOCTL_SCHEDULE_JOB) {
        struct aipu_job_desc *jd = (struct aipu_job_desc *) arg;
        g_mock.last_submitted_id = jd->job_id;
        return 0;
    }
    if (req == AIPU_IOCTL_QUERY_STATUS) {
        struct aipu_job_status_query *q = (struct aipu_job_status_query *) arg;
        if (g_mock.wait_mode == 2) {
            q->poll_cnt = 0; /* Timeout simulation */
            return 0;
        }
        if (g_mock.wait_mode == 3 || g_mock.wait_mode == 4) {
            errno = g_mock.wait_mode == 3 ? EINTR : EIO;
            return -1;
        }
        if (g_mock.wait_mode == 6) {
            q->poll_cnt = q->max_cnt + 1u; /* Out-of-bounds poll_cnt simulation */
            return 0;
        }
        q->poll_cnt = 1;
        q->status[0].job_id = g_mock.last_submitted_id + (g_mock.wait_mode == 5);
        q->status[0].state = (g_mock.wait_mode == 0) ? AIPU_JOB_STATE_DONE : AIPU_JOB_STATE_EXCEPTION;
        return 0;
    }
    errno = ENOTTY;
    return -1;
}

static const zhouyi_ops MOCK_OPS = {
    .open_fn = mock_open,
    .close_fn = mock_close,
    .ioctl_fn = mock_ioctl,
    .mmap_fn = mock_mmap,
    .munmap_fn = mock_munmap,
};

static int test_a1_ownership(void) {
    zhouyi_dev dev;
    zhouyi_buf tcbs, data_buf;
    zhouyi_job job;

#ifndef QWEN4_REAL_AIPU_UAPI
    ASSERT_TRUE(zhouyi_open(&dev, "/dev/null") != 0 && errno == ENOSYS && dev.fd == -1,
                "placeholder UAPI must never open real devices");
#endif
    /* 1. Missing device fails cleanly */
    memset(&g_mock, 0, sizeof(g_mock));
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) != 0, "missing dev must fail");

    /* 2. Normal completion + unwind on mmap failure + ASID0 ceiling check */
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_ok = 1;
    g_mock.next_pa = 0x100100000ULL;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) == 0, "mock open");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 0, AIPU_MM_DATA_TYPE_TCB) != 0, "zero-byte alloc rejected");

    g_mock.fail_mmap = 1;
    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 4096, AIPU_MM_DATA_TYPE_TCB) != 0, "mmap fail handled");
    ASSERT_TRUE(g_mock.alloc_live == 0, "failed mmap unwound kernel REQ_BUF");
    g_mock.fail_mmap = 0;

    g_mock.high_pa = 1;
    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 4096, AIPU_MM_DATA_TYPE_TCB) != 0, "ASID0 ceiling enforced");
    ASSERT_TRUE(g_mock.alloc_live == 0, "out-of-window REQ_BUF unwound");
    g_mock.high_pa = 0;

    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 2048, AIPU_MM_DATA_TYPE_TCB) == 0, "alloc tcbs");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &data_buf, 8192, AIPU_MM_DATA_TYPE_REUSE) == 0, "alloc data");
    ASSERT_TRUE(zhouyi_pin_job_buf(&dev, &data_buf) == 0, "pin data_buf");
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 13) == 0, "submit 13-task job");
    uint64_t submitted_id = job.job_id;
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 13) != 0 && errno == EBUSY &&
                job.state == ZHOUYI_JOB_SUBMITTED && job.job_id == submitted_id,
                "busy resubmit preserves submitted job identity");
    ASSERT_TRUE(zhouyi_wait(&dev, &job, 0.05) == 0 && job.state == ZHOUYI_JOB_COMPLETED, "wait DONE");
    ASSERT_TRUE(zhouyi_free_buf(&dev, &data_buf) == 0, "free data after DONE");
    ASSERT_TRUE(zhouyi_free_buf(&dev, &tcbs) == 0, "free tcbs after DONE");
    ASSERT_TRUE(g_mock.alloc_live == 0 && zhouyi_close(&dev) == 0, "clean close");

    /* 3. Device exception quarantines device, blocks resubmit, but allows freeing retired buffers */
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_ok = 1;
    g_mock.wait_mode = 1; /* EXCEPTION */
    g_mock.next_pa = 0x100100000ULL;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) == 0, "open exc");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 2048, AIPU_MM_DATA_TYPE_TCB) == 0, "alloc exc tcbs");
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) == 0, "submit exc");
    ASSERT_TRUE(zhouyi_wait(&dev, &job, 0.05) != 0 && job.state == ZHOUYI_JOB_FAILED, "wait FAILED");
    ASSERT_TRUE(dev.quarantined == 1, "quarantined on exception");
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) != 0, "resubmit denied when quarantined");
    ASSERT_TRUE(zhouyi_free_buf(&dev, &tcbs) == 0 && zhouyi_close(&dev) == 0, "free after retired fault");

    /* 4. Timeout -> ZHOUYI_JOB_UNKNOWN: quarantines AND refuses free_buf / close / resubmit */
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_ok = 1;
    g_mock.wait_mode = 2; /* TIMEOUT */
    g_mock.next_pa = 0x100100000ULL;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) == 0, "open timeout");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 2048, AIPU_MM_DATA_TYPE_TCB) == 0, "alloc timeout tcbs");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &data_buf, 8192, AIPU_MM_DATA_TYPE_REUSE) == 0, "alloc timeout data");
    ASSERT_TRUE(zhouyi_pin_job_buf(&dev, &data_buf) == 0, "pin timeout data");
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) == 0, "submit timeout");
    ASSERT_TRUE(zhouyi_wait(&dev, &job, 0.001) != 0 && errno == ETIMEDOUT, "wait ETIMEDOUT");
    ASSERT_TRUE(job.state == ZHOUYI_JOB_UNKNOWN && dev.quarantined == 1, "UNKNOWN + quarantined");
    ASSERT_TRUE(zhouyi_free_buf(&dev, &data_buf) != 0 && errno == EBUSY, "pinned data held on timeout");
    ASSERT_TRUE(zhouyi_free_buf(&dev, &tcbs) != 0 && errno == EBUSY, "pinned tcbs held on timeout");
    ASSERT_TRUE(zhouyi_close(&dev) != 0 && errno == EBUSY, "close refused while job UNKNOWN");
    uint64_t unknown_id = job.job_id;
    ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) != 0, "retry refused after timeout");
    ASSERT_TRUE(job.state == ZHOUYI_JOB_UNKNOWN && job.job_id == unknown_id,
                "refused retry preserves unknown job identity");

    /* Release mock heap allocations after verifying rejection */
    free(data_buf.va);
    free(tcbs.va);

    /* Repeated EINTR, unrelated statuses, and out-of-bounds poll_cnt must not
     * bypass the deadline or read off the stack; a refused second submit must not pin. */
    for (int mode = 3; mode <= 6; mode++) {
        memset(&g_mock, 0, sizeof(g_mock));
        g_mock.open_ok = 1;
        g_mock.wait_mode = mode;
        g_mock.next_pa = 0x100100000ULL;
        zhouyi_buf tcbs2 = {0};
        zhouyi_job job2 = {0};
        ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) == 0, "open query error");
        ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs, 2048, AIPU_MM_DATA_TYPE_TCB) == 0, "alloc query tcbs");
        ASSERT_TRUE(zhouyi_req_buf(&dev, &tcbs2, 2048, AIPU_MM_DATA_TYPE_TCB) == 0, "alloc second tcbs");
        ASSERT_TRUE(zhouyi_req_buf(&dev, &data_buf, 8192, AIPU_MM_DATA_TYPE_REUSE) == 0, "alloc query data");
        ASSERT_TRUE(zhouyi_pin_job_buf(&dev, &data_buf) == 0, "pin query data");
        ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) == 0, "submit query job");
        ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job2, &tcbs2, 4) != 0 && errno == EBUSY &&
                    tcbs2.pinned_by_job == 0, "refused busy submit must not pin tcbs2");
        int rc = zhouyi_wait(&dev, &job, 0.001);
        int want_err = (mode == 4) ? EIO : (mode == 6) ? EPROTO : ETIMEDOUT;
        ASSERT_TRUE(rc != 0 && errno == want_err, "query error/deadline/poll_cnt");
        ASSERT_TRUE(job.state == ZHOUYI_JOB_UNKNOWN && dev.quarantined && dev.unknown_jobs == 1,
                    "query error quarantines unknown job");
        ASSERT_TRUE(zhouyi_free_buf(&dev, &data_buf) != 0 && errno == EBUSY, "query data retained");
        ASSERT_TRUE(zhouyi_free_buf(&dev, &tcbs) != 0 && errno == EBUSY, "query tcbs retained");
        ASSERT_TRUE(zhouyi_close(&dev) != 0 && errno == EBUSY, "query close refused");
        ASSERT_TRUE(zhouyi_submit_tcbs(&dev, &job, &tcbs, 4) != 0 && errno == ESHUTDOWN, "query retry refused");
        free(data_buf.va);
        free(tcbs2.va);
        free(tcbs.va);
    }
    return 0;
}

/* A completed device job with a failed invalidate must not publish its output. */
static int test_invalidate_failure(void) {
    zhouyi_dev dev;
    npu_job_ctx ctx;
    zhouyi_buf a, b, c;
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_ok = 1;
    g_mock.next_pa = 0x100100000ULL;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &MOCK_OPS) == 0, "open invalidate mock");
    ASSERT_TRUE(npu_job_init(&ctx, &dev) == 0, "init invalidate job");
    ASSERT_TRUE(npu_job_load_generated(&ctx, ZHOUYI_KERN_Q2K) == 0, "load mock q2k kernel");
    ASSERT_TRUE(zhouyi_req_buf(&dev, &a, NPU_F16_A_BYTES, AIPU_MM_DATA_TYPE_REUSE) == 0 &&
                zhouyi_req_buf(&dev, &b, NPU_Q2K_B_BYTES, AIPU_MM_DATA_TYPE_REUSE) == 0 &&
                zhouyi_req_buf(&dev, &c, NPU_F16_C_BYTES, AIPU_MM_DATA_TYPE_REUSE) == 0,
                "allocate invalidate buffers");
    ASSERT_TRUE(npu_job_run_q2k_gu(&ctx, &a, &b, &c) == 0, "successful invalidate control");
    ((uint32_t *) c.va)[0] = 0x12345678u;
    dev.in_flight_jobs = 1; /* Mock a job that has not retired. */
    ASSERT_TRUE(npu_job_run_q2k_gu(&ctx, &a, &b, &c) != 0 && errno == EBUSY &&
                ((uint32_t *) c.va)[0] == 0x12345678u,
                "in-flight job refuses preparation before touching output");
    dev.in_flight_jobs = 0;
    g_mock.fail_invalidate = 1;
    ASSERT_TRUE(npu_job_run_q2k_gu(&ctx, &a, &b, &c) != 0 && errno == EIO,
                "invalidate failure propagated");
    ASSERT_TRUE(dev.quarantined && !dev.in_flight_jobs && !dev.unknown_jobs && !c.pinned_by_job,
                "invalidate error quarantines retired device without unknown pins");
    ((uint32_t *) c.va)[0] = 0x12345678u;
    ASSERT_TRUE(npu_job_run_q2k_gu(&ctx, &a, &b, &c) != 0 && errno == ESHUTDOWN &&
                ((uint32_t *) c.va)[0] == 0x12345678u,
                "invalidate failure refuses retry before touching output");
    npu_job_cleanup(&ctx);
    ASSERT_TRUE(zhouyi_free_buf(&dev, &a) == 0 && zhouyi_free_buf(&dev, &b) == 0 &&
                zhouyi_free_buf(&dev, &c) == 0 && g_mock.alloc_live == 0 && zhouyi_close(&dev) == 0,
                "retired mock allocations may be freed");
    return 0;
}

/* Deterministically pause a mock call with no worker_mu held. */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int paused, entered;
} mock_async_gate;

#define MOCK_ASYNC_GATE { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0 }
static mock_async_gate mock_alloc_gate = MOCK_ASYNC_GATE, mock_status_gate = MOCK_ASYNC_GATE;
static prefill_ctx *mock_async_ctx;

static void mock_async_set_gate(mock_async_gate *g, int pause) {
    pthread_mutex_lock(&g->mu);
    g->paused = pause;
    if (pause) g->entered = 0;
    pthread_cond_broadcast(&g->cv);
    pthread_mutex_unlock(&g->mu);
}

static void mock_async_until_entered(mock_async_gate *g) {
    pthread_mutex_lock(&g->mu);
    while (!g->entered) pthread_cond_wait(&g->cv, &g->mu);
    pthread_mutex_unlock(&g->mu);
}

static void mock_async_pause(mock_async_gate *g) {
    pthread_mutex_lock(&g->mu);
    if (g->paused) {
        g->entered = 1;
        pthread_cond_broadcast(&g->cv);
        while (g->paused) pthread_cond_wait(&g->cv, &g->mu);
    }
    pthread_mutex_unlock(&g->mu);
}

static int mock_async_ioctl(int fd, unsigned long req, void *arg) {
    if (req == AIPU_IOCTL_REQ_BUF) mock_async_pause(&mock_alloc_gate);
    if (req == AIPU_IOCTL_QUERY_STATUS) {
        mock_async_pause(&mock_status_gate);
        if (g_mock.wait_mode == 0) {
            memset(mock_async_ctx->c_dense_buf.va, 0, mock_async_ctx->c_dense_buf.nbytes);
        }
    }
    return mock_ioctl(fd, req, arg);
}

enum { ASYNC_TEST_M = 64, ASYNC_TEST_N = 256, ASYNC_TEST_K = 128 };
typedef struct {
    prefill_ctx *ctx;
    const float *in;
    const uint8_t *weights;
    float *out;
    int rc;
} mock_dense_submit;

static int mock_submit_dense(mock_dense_submit *s, int slot) {
    return npu_submit_dense_q8_0_async(s->ctx, slot, s->in, s->weights, s->out,
                                     ASYNC_TEST_M, ASYNC_TEST_N, ASYNC_TEST_K);
}

static void *mock_submit_dense_thread(void *arg) {
    mock_dense_submit *s = arg;
    s->rc = mock_submit_dense(s, 0);
    return NULL;
}

static int mock_submit_routed(mock_dense_submit *s) {
    /* If accepted, this command fails worker-side validation without touching output. */
    static const npu_moe_tile invalid_tile = { .arena_slot = -1, .count = 25 };
    return prefill_submit_routed_tiles_async(s->ctx, 0, s->in, 1, &invalid_tile, 1,
                                            s->weights, s->weights, s->weights, s->out);
}

static void mock_async_finish(prefill_ctx *ctx) {
    pthread_mutex_lock(&ctx->worker_mu);
    int running = ctx->worker_cmd;
    pthread_mutex_unlock(&ctx->worker_mu);
    mock_async_set_gate(&mock_status_gate, 0);
    pthread_mutex_lock(&ctx->worker_mu);
    while (ctx->worker_cmd == running) pthread_cond_wait(&ctx->worker_cv_done, &ctx->worker_mu);
    pthread_mutex_unlock(&ctx->worker_mu);
}

static int test_async_worker(void) {
    prefill_ctx ctx;
    zhouyi_dev dev;
    zhouyi_ops ops = MOCK_OPS;
    ops.ioctl_fn = mock_async_ioctl;
    float in[ASYNC_TEST_M * ASYNC_TEST_K] = {0};
    uint8_t weights[ASYNC_TEST_N * (ASYNC_TEST_K / 32) * 34] = {0};
    float first[ASYNC_TEST_M * ASYNC_TEST_N] = {9.0f}, other[ASYNC_TEST_M * ASYNC_TEST_N] = {7.0f};
    mock_dense_submit a = { &ctx, in, weights, first, -1 }, b = { &ctx, in, weights, other, -1 };
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_ok = 1;
    g_mock.next_pa = 0x100100000ULL;
    mock_async_ctx = &ctx;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &ops) == 0, "open async mock");
    ASSERT_TRUE(prefill_init(&ctx, &dev, 0, NULL) == 0, "start mock prefill worker");
    ctx.dense_q8_budget = NPU_DENSE_DEFAULT_BUDGET;
    int initial = g_mock.alloc_live;

    g_mock.fail_mmap = 1;
    ASSERT_TRUE(mock_submit_dense(&b, 2) == -1 && errno == ENOMEM && g_mock.alloc_live == initial,
                "cold preparation failure unwinds allocation and releases reservation");
    g_mock.fail_mmap = 0;

    mock_async_set_gate(&mock_alloc_gate, 1);
    mock_async_set_gate(&mock_status_gate, 1);
    pthread_t submitter;
    ASSERT_TRUE(pthread_create(&submitter, NULL, mock_submit_dense_thread, &a) == 0, "first submitter");
    mock_async_until_entered(&mock_alloc_gate);
    ASSERT_TRUE(mock_submit_routed(&b) == -1 && errno == EBUSY, "reject routed during dense preparation");
    ASSERT_TRUE(mock_submit_dense(&b, 1) == -1 && errno == EBUSY && g_mock.alloc_live == initial &&
                !ctx.dense_q8_bufs[1].va && !ctx.dense_q8_failed[1], "reject dense before residency work");
    mock_async_set_gate(&mock_alloc_gate, 0);
    ASSERT_TRUE(pthread_join(submitter, NULL) == 0 && a.rc == 0, "first submitter publishes command");
    mock_async_until_entered(&mock_status_gate);
    ASSERT_TRUE(mock_submit_dense(&b, 0) == -1 && errno == EBUSY && ctx.async_C == first,
                "reject duplicate on already resident slot without replacing arguments");
    ASSERT_TRUE(mock_submit_routed(&b) == -1 && errno == EBUSY, "reject routed while dense is active");
    mock_async_finish(&ctx);
    ASSERT_TRUE(mock_submit_routed(&b) == -1 && errno == EBUSY &&
                mock_submit_dense(&b, 1) == -1 && errno == EBUSY && g_mock.alloc_live == initial + 1,
                "completed unread result still owns the slot and excludes cold preparation");
    ASSERT_TRUE(npu_wait_async(&ctx) == 0 && ctx.completed_dense_jobs == 1 && first[0] == 0.0f &&
                other[0] == 7.0f, "consume original success and output only once");
    ASSERT_TRUE(npu_wait_async(&ctx) == -1 && errno == EINVAL, "no stale success on second wait");
    ASSERT_TRUE(mock_submit_routed(&b) == 0 && npu_wait_async(&ctx) == -1 &&
                ctx.route_done_ms > 0.0 && other[0] == 7.0f,
                "routed command accepted after consumption and reports worker failure");

    /* Lose status on an already resident command, without a hardware timeout. */
    g_mock.wait_mode = 4;
    mock_async_set_gate(&mock_status_gate, 1);
    ASSERT_TRUE(mock_submit_dense(&a, 0) == 0, "resident dense accepted on idle slot");
    mock_async_until_entered(&mock_status_gate);
    mock_async_finish(&ctx);
    ASSERT_TRUE(mock_submit_routed(&b) == -1 && errno == EBUSY && npu_wait_async(&ctx) == -1 &&
                dev.quarantined && dev.unknown_jobs == 1, "unread failure preserved and consumed");
    ASSERT_TRUE(mock_submit_dense(&b, 1) == -1 && errno == EBUSY &&
                mock_submit_routed(&b) == -1 && errno == ENOSYS, "no submission after quarantine");
    prefill_cleanup(&ctx);
    ASSERT_TRUE(!ctx.worker_alive && ctx.dev == &dev && ctx.dense_q8_bufs[0].pinned_by_job &&
                g_mock.alloc_live == initial + 1 && zhouyi_close(&dev) == -1 && errno == EBUSY,
                "cleanup joins worker but keeps unknown job mappings and fd");
    /* Simulate retirement solely to release this fixture's fake heap mappings. */
    dev.unknown_jobs = 0;
    zhouyi_unpin_all_if_idle(&dev);
    prefill_cleanup(&ctx);
    ASSERT_TRUE(g_mock.alloc_live == 0 && zhouyi_close(&dev) == 0, "free mock fixture");

    /* Cleanup also drains submitted work when the caller never waits for its result. */
    g_mock.wait_mode = 0;
    ASSERT_TRUE(zhouyi_open_with_ops(&dev, "/mock/aipu", &ops) == 0 &&
                prefill_init(&ctx, &dev, 0, NULL) == 0 && mock_submit_routed(&b) == 0,
                "queue routed validation failure before cleanup without wait");
    prefill_cleanup(&ctx);
    ASSERT_TRUE(!ctx.worker_alive && ctx.route_done_ms > 0.0 && g_mock.alloc_live == 0 &&
                zhouyi_close(&dev) == 0, "cleanup drains unread command and frees idle buffers");
    mock_async_ctx = NULL;
    return 0;
}

/* ============================================================================
 * [A3] Offline 13-task q4m launch plan check
 * ============================================================================ */
static int test_a3_plan(void) {
    zhouyi_dev mock_dev = {0};
    prefill_ctx mock_ctx = { .dev = &mock_dev, .ready = 1 };
    npu_moe_tile tile = { .arena_slot = -1, .count = 25 };
    float data[2048] = { 7.0f };
    const uint8_t stub = 0;
    for (int i = 0; i < 5; i++) {
        if (i == 1) { tile.count = 1; tile.rows[0] = 1; }
        if (i == 2) { tile.rows[0] = 0; tile.expert_id = 256; }
        if (i == 3) { tile.expert_id = 0; tile.arena_slot = 0; }
        if (i == 4) { tile.arena_slot = -1; tile.weights[0] = NAN; }
        ASSERT_TRUE(prefill_run_routed_tiles(&mock_ctx, 0, data, 1, &tile, 1,
                    &stub, &stub, &stub, data) == -1 && errno == EINVAL && data[0] == 7.0f,
                    "bad routed tile rejected before dispatch or output write");
    }
    npu_q4m_plan p;
    /* Undersized C buffer (old M5 bug: 49152 B instead of 792576 B) must be rejected */
    ASSERT_TRUE(npu_build_q4m_down_plan(&p, 0x10000, NPU_Q4M_DOWN_A_BYTES,
                                        0x40000, NPU_Q4M_DOWN_B_BYTES,
                                        0x400000, 49152, 0x500000) != 0,
                "undersized 49152 B C buffer rejected");

    /* Exact M2 captured device addresses must reproduce M2 task 1 & task 12 words */
    ASSERT_TRUE(npu_build_q4m_down_plan(&p,
                                        0xbee0b000u, NPU_Q4M_DOWN_A_BYTES,
                                        0xbee60000u, NPU_Q4M_DOWN_B_BYTES,
                                        0xbed49000u, NPU_Q4M_DOWN_C_BYTES,
                                        0xbee5f000u) == 0,
                "valid M2 down plan");
    ASSERT_TRUE(p.words[1][1] - 0xbee60000u == 0x038400u, "task 1 B prefix sum = 15 * 0x3C00");
    ASSERT_TRUE(p.words[1][2] - 0xbed49000u == 0x010e00u, "task 1 C prefix sum = 15 * 0x1200");
    ASSERT_TRUE(p.words[3][0] - 0xbee0b000u == 0x006000u, "task 3 A head 1 offset = 0x6000");
    ASSERT_TRUE(p.words[4][7] == 0xF8000000u && p.words[7][7] == 0xF8030000u, "GSRAM by TEC slot");
    ASSERT_TRUE(p.words[12][4] == 0 && p.words[12][8] == 0, "task 12 drain barrier");

    npu_q4m_plan gu;
    ASSERT_TRUE(npu_build_f16_gu_plan(&gu,
                                      0xbe485000u, NPU_F16_A_BYTES,
                                      0xbe520000u, NPU_F16_B_BYTES,
                                      0xbe453000u, NPU_F16_C_BYTES,
                                      0xbe51f000u) == 0, "valid FP16 gate/up plan");
    ASSERT_TRUE(gu.words[0][0] == 0xbe485000u && gu.words[3][0] == 0xbe49d000u,
                "GU task A per-head stride 0x18000");
    ASSERT_TRUE(gu.words[1][1] == 0xbe5e0000u && gu.words[2][1] == 0xbe6a0000u,
                "GU B task prefix sums 4*0x30000");
    ASSERT_TRUE(gu.words[2][2] == 0xbe45c000u && gu.words[3][2] == 0xbe45f600u,
                "GU C group/head offsets");
    ASSERT_TRUE(gu.words[0][4] == 16 && gu.words[0][5] == 2 && gu.words[0][6] == 6144 &&
                gu.words[0][8] == 4 && gu.words[2][8] == 3, "GU captured task scalars");
    ASSERT_TRUE(gu.words[12][4] == 0 && gu.words[12][8] == 0, "GU task 12 drain");

    /* Verify pure-C Zhouyi TEC VLIW encoder reproduces pinned gemm_f16 blob & desc BYTE-FOR-BYTE! */
    {
        uint8_t *c_text = NULL, c_desc[ZHOUYI_DESC_MAX_BYTES];
        size_t c_text_len = 0, c_desc_len = 0;
        ASSERT_TRUE(zhouyi_tec_build_gemm_gs(ZHOUYI_KERN_F16, 4608u,
                                             &c_text, &c_text_len, c_desc, &c_desc_len) == 0,
                    "pure-C F16 TEC kernel build");
        FILE *fb = fopen("assets/gemm_f16_24x2048x512/blob.bin", "rb");
        FILE *fd_f = fopen("assets/gemm_f16_24x2048x512/desc.bin", "rb");
        ASSERT_TRUE(fb != NULL && fd_f != NULL, "open pinned gemm_f16 asset");
        uint32_t hdr[2] = {0, 0};
        ASSERT_TRUE(fread(hdr, sizeof(uint32_t), 2, fb) == 2, "read blob header");
        if (hdr[0] != c_text_len) {
            fprintf(stderr, "F16 text len mismatch: ours=%zu pinned=%u\n", c_text_len, hdr[0]);
        }
        ASSERT_TRUE(hdr[0] == c_text_len, "pure-C F16 text length matches pinned blob");
        uint8_t *ref_text = malloc(c_text_len);
        uint8_t ref_desc[96];
        ASSERT_TRUE(ref_text != NULL, "alloc ref_text");
        ASSERT_TRUE(fread(ref_text, 1, c_text_len, fb) == c_text_len, "read ref_text");
        ASSERT_TRUE(fread(ref_desc, 1, 96, fd_f) == 96 && c_desc_len == 96, "read ref_desc");
        fclose(fb);
        fclose(fd_f);
        for (size_t bi = 0; bi < c_text_len; bi++) {
            if (c_text[bi] != ref_text[bi]) {
                fprintf(stderr, "F16 byte diff at %zu (bundle %zu word %zu): ours=0x%02x ref=0x%02x\n",
                        bi, bi / 16, (bi % 16) / 4, c_text[bi], ref_text[bi]);
                break;
            }
        }
        ASSERT_TRUE(memcmp(c_text, ref_text, c_text_len) == 0, "pure-C F16 text is BYTE-IDENTICAL to pinned blob");
        ASSERT_TRUE(memcmp(c_desc, ref_desc, 96) == 0, "pure-C F16 desc is BYTE-IDENTICAL to pinned desc");
        free(ref_text);
        free(c_text);

        /* Also verify Q2K (2-bit) and Q8F (Q8_0) TEC kernels assemble cleanly */
        uint8_t *q2_text = NULL, *q8_text = NULL;
        size_t q2_len = 0, q8_len = 0, d2_len = 0, d8_len = 0;
        ASSERT_TRUE(zhouyi_tec_build_gemm_gs(ZHOUYI_KERN_Q2K, 4608u,
                                             &q2_text, &q2_len, c_desc, &d2_len) == 0 &&
                    q2_len > 0 && d2_len == 160u, "pure-C 2-bit Q2K TEC kernel build");
        ASSERT_TRUE(zhouyi_tec_build_gemm_gs(ZHOUYI_KERN_Q8F, 4608u,
                                             &q8_text, &q8_len, c_desc, &d8_len) == 0 &&
                    q8_len > 0 && d8_len == 160u, "pure-C Q8F TEC kernel build");
        free(q2_text);
        free(q8_text);
    }
    return 0;
}

/* ============================================================================
 * [B1] Negative GGUF binding checks
 * ============================================================================ */
static int test_b1_negative_gguf(void) {
    gguf_tensor_info q8 = {.ndim = 1, .dims = {31}, .type = GGML_T_Q8_0, .offset = 0};
    uint64_t nb = 0;
    ASSERT_TRUE(gguf_tensor_nbytes(&q8, &nb) != 0, "unaligned Q8_0 dim0 rejected");

    const char *dir = getenv("QWEN4_RUN_DIR");
    char path[PATH_MAX];
    ASSERT_TRUE(dir && *dir, "use scripts/project-env.sh for offline fixtures");
    int len = snprintf(path, sizeof(path), "%s/qwen4-bad-gguf-XXXXXX", dir);
    ASSERT_TRUE(len > 0 && (size_t) len < sizeof(path), "bad GGUF fixture path");
    int fd = mkstemp(path);
    ASSERT_TRUE(fd >= 0, "mkstemp bad GGUF");
    uint8_t bad[24] = {0x42, 0x41, 0x44, 0x21};
    ASSERT_TRUE(write(fd, bad, sizeof(bad)) == (ssize_t) sizeof(bad), "write bad GGUF");
    close(fd);
    gguf_file f;
    ASSERT_TRUE(gguf_open(&f, path) != 0 && f.fd == -1, "bad magic GGUF rejected");
    unlink(path);

    uint8_t base[128] = {0};
    gguf_file span;
    gguf_file_init_empty(&span);
    span.base = base; span.file_size = sizeof(base); span.alignment = 32; span.data_offset = 32;
    gguf_tensor_info t = {.ndim = 1, .dims = {32}, .type = GGML_T_Q8_0, .offset = 96};
    ASSERT_TRUE(gguf_validate_tensor_span(&span, &t) != 0, "tensor span beyond mapped file rejected");
    t.offset = 32;
    ASSERT_TRUE(gguf_validate_tensor_span(&span, &t) == 0, "valid data_offset-relative span accepted");
    span.base = NULL;
    return 0;
}

/* ============================================================================
 * [B2] Numerical primitive checks (subnormals, NaNs, Q8_0, IQ4_NL, matmuls)
 * ============================================================================ */
static int test_b2_numerics(void) {
    /* Audit probe from plan.md: Q8_0 block with fp16 0x0001 (2^-24) and code 1 */
    uint8_t blk[34];
    memset(blk, 0, sizeof(blk));
    blk[0] = 0x01; blk[1] = 0x00; /* fp16 smallest positive subnormal = 2^-24 */
    blk[2] = 1;
    blk[3] = (uint8_t) -2;
    float out[32];
    ASSERT_TRUE(q8_dequant(blk, out, 32) == 0, "q8_dequant subnormal");
    float want_sub = ldexpf(1.0f, -24);
    ASSERT_TRUE(out[0] == want_sub && out[1] == -2.0f * want_sub,
                "fp16 0x0001 subnormal decoded as exact 2^-24 (not 1/1024)");

    /* NaN scale must stay NaN (not turn into +Inf) */
    blk[0] = 0x01; blk[1] = 0x7E; /* quiet NaN */
    blk[2] = 1;
    ASSERT_TRUE(q8_dequant(blk, out, 32) == 0 && isnan(out[0]), "fp16 NaN preserved");

    /* Signed zero scale */
    blk[0] = 0x00; blk[1] = 0x80;
    blk[2] = 1;
    ASSERT_TRUE(q8_dequant(blk, out, 32) == 0 && out[0] == 0.0f && signbit(out[0]), "fp16 -0.0 preserved");

    /* Q8_0 row size for 2048 must be 2176 bytes */
    ASSERT_TRUE(q8_size(2048) == 2176 && q8_size(31) == 0, "q8_size(2048) == 2176");

    /* matmul_q8_0_f32 must match q8_dequant + matmul_f32 */
    uint8_t w_q8[2 * 34];
    memset(w_q8, 0, sizeof(w_q8));
    uint16_t h_half = q4k_f32_to_f16(0.5f);
    memcpy(w_q8, &h_half, 2);
    memcpy(w_q8 + 34, &h_half, 2);
    for (int i = 0; i < 32; i++) {
        w_q8[2 + i] = (uint8_t) (i - 10);
        w_q8[34 + 2 + i] = (uint8_t) (15 - i);
    }
    float w_f32[64], x[32], xd[32], c_ref[2], c_q8[2];
    for (int i = 0; i < 32; i++) x[i] = 0.25f * (float) (i + 1);
    uint8_t ax_q8[34];
    float axmax = 0.0f;
    for (int i = 0; i < 32; i++) if (fabsf(x[i]) > axmax) axmax = fabsf(x[i]);
    uint16_t axd = q4k_f32_to_f16(axmax / 127.0f);
    memcpy(ax_q8, &axd, 2);
    for (int i = 0; i < 32; i++) ax_q8[2 + i] = (int8_t) roundf(x[i] / (axmax / 127.0f));
    ASSERT_TRUE(q8_dequant(w_q8, w_f32, 64) == 0 && q8_dequant(ax_q8, xd, 32) == 0,
                "dequant 2 weight rows and Q8_0 activation");
    ASSERT_TRUE(matmul_f32(xd, w_f32, c_ref, 1, 2, 32) == 0, "matmul_f32 over quantized activation");
    ASSERT_TRUE(matmul_q8_0_f32(x, w_q8, c_q8, 1, 2, 32) == 0, "matmul_q8_0_f32");
    ASSERT_TRUE(fabsf(c_ref[0] - c_q8[0]) < 1e-5f && fabsf(c_ref[1] - c_q8[1]) < 1e-5f,
                "matmul_q8_0_f32 matches F32 reference");

    /* IQ4_NL codebook sanity: nibble 0 -> -127, nibble 15 -> 113 */
    uint8_t iq_blk[18];
    memset(iq_blk, 0, sizeof(iq_blk));
    uint16_t h_one = q4k_f32_to_f16(1.0f);
    memcpy(iq_blk, &h_one, 2);
    iq_blk[2] = 0xF0u; /* low nibble = 0 (-127), high nibble = 15 (113) */
    ASSERT_TRUE(iq4_nl_dequant_row(iq_blk, out, 32) == 0, "iq4_nl_dequant_row");
    ASSERT_TRUE(out[0] == -127.0f && out[16] == 113.0f, "iq4_nl nibble layout matches ggml");

    /* [G3] Q8_0 -> Q2_K / Q4_K requantization + matmul NRMSE sanity */
    float rq_w[2 * 256], rq_x[256], rq_ref[2], rq_c2[2], rq_c4[2];
    uint8_t rq_q8[2 * 8 * 34], rq_q2[2 * 84], rq_q4[2 * 144];
    for (int i = 0; i < 512; i++) rq_w[i] = sinf((float)(i + 1) * 0.137f) * 0.85f;
    for (int i = 0; i < 256; i++) rq_x[i] = cosf((float)(i + 1) * 0.091f) * 0.75f;
    q8_0_quant_row(rq_w +   0, rq_q8 + 0 * 8 * 34, 256);
    q8_0_quant_row(rq_w + 256, rq_q8 + 1 * 8 * 34, 256);
    ASSERT_TRUE(q8_0_requant_q2k(rq_q8, rq_q2, 2, 256) == 0, "q8_0_requant_q2k");
    ASSERT_TRUE(q8_0_requant_q4k(rq_q8, rq_q4, 2, 256) == 0, "q8_0_requant_q4k");
    ASSERT_TRUE(matmul_q8_0_f32(rq_x, rq_q8, rq_ref, 1, 2, 256) == 0, "rq ref q8_0");
    ASSERT_TRUE(matmul_q2k_q8k(rq_x,  rq_q2, rq_c2,  1, 2, 256) == 0, "rq q2_k matmul");
    ASSERT_TRUE(matmul_q4k_q8k(rq_x,  rq_q4, rq_c4,  1, 2, 256) == 0, "rq q4_k matmul");
    ASSERT_TRUE(fabsf(rq_c4[0] - rq_ref[0]) < 0.25f && fabsf(rq_c4[1] - rq_ref[1]) < 0.25f,
                "Q8_0 -> Q4_K requant dot accuracy");
    ASSERT_TRUE(fabsf(rq_c2[0] - rq_ref[0]) < 0.75f && fabsf(rq_c2[1] - rq_ref[1]) < 0.75f,
                "Q8_0 -> Q2_K requant dot accuracy");

#if defined(__x86_64__)
    /* Packed decode: distinct columns, halves and signed offsets, including
     * a partial second tile. Unit scales make the integer oracle exact. */
    {
        uint8_t rows[7 + 8][3 * 34];
        float c[7 * 8];
        for (size_t r = 0; r < 15; r++) {
            for (size_t b = 0; b < 3; b++) {
                uint8_t *block = rows[r] + 34 * b;
                const uint16_t one = 0x3c00;
                memcpy(block, &one, sizeof(one));
                for (size_t k = 0; k < 32; k++)
                    block[k + 2] = (uint8_t)(r * 53 + b * 97 + k * (r + 3));
            }
        }
        for (size_t m = 2; m <= 7; m++) {
            ASSERT_TRUE(matmul_q8_0_prequant_cpu(rows[0], rows[7], c, m, 8, 96) == 0, "Q8_0 decode");
            for (size_t i = 0; i < m; i++) {
                for (size_t j = 0; j < 8; j++) {
                    int dot = 0;
                    for (size_t k = 0; k < 96; k++) {
                        size_t off = 34 * (k / 32) + 2 + k % 32;
                        dot += (int8_t)rows[i][off] * (int8_t)rows[7 + j][off];
                    }
                    ASSERT_TRUE(c[8 * i + j] == (float)dot, "Q8_0 packed decode lane or bias mismatch");
                }
            }
        }
    }
    /* Equal and opposite Q8_0 blocks cancel exactly when each scaled dot is
     * rounded before addition. An FMA in the second block leaves a residual.
     * Exercise single, paired, quad, packed and tail dispatches independently. */
    {
        uint8_t a[11][68], b[13][68];
        float c[11 * 13];
        const uint16_t scale = 0x3c01; /* binary16: 1 + 2^-10 */
        for (size_t r = 0; r < 13; r++) {
            for (size_t off = 0; off < 68; off += 34) {
                memcpy(b[r] + off, &scale, sizeof(scale));
                memset(b[r] + off + 2, off ? -127 : 127, 32);
            }
        }
        for (size_t r = 0; r < 11; r++) {
            memcpy(a[r], b[0], 34);
            memcpy(a[r] + 34, b[0], 34);
        }
        const size_t cols[] = {1, 2, 4, 8, 13};
        for (size_t m = 1; m <= 11; m++) {
            for (size_t i = 0; i < sizeof(cols) / sizeof(cols[0]); i++) {
                size_t n = cols[i];
                memset(c, 0xff, sizeof(c));
                ASSERT_TRUE(matmul_q8_0_prequant_cpu(a[0], b[0], c, m, n, 64) == 0, "Q8_0 cancellation");
                for (size_t j = 0; j < m * n; j++)
                    ASSERT_TRUE(c[j] == 0.0f, "Q8_0 must round each scaled block before summing");
            }
        }
    }
#endif

    /* Verify multi-row (M=11 = 8+3) fast-path Q2_K, Q4_K (both 8-col N=8 and 4-col N=12), Q8_0, and F32 */
    {
        const size_t tm = 11u, tn = 12u, tk = 512u;
        float tx[11 * 512], tw[12 * 512];
        uint8_t tq8_w[12 * 16 * 34], tq2_w[12 * 2 * 84], tq4_w[12 * 2 * 144];
        float c2_exact[11 * 12], c2_fast[11 * 12], c2_e8[11 * 8], c2_f8[11 * 8];
        float c4_exact[11 * 12], c4_fast[11 * 12], c4_e8[11 * 8], c4_f8[11 * 8];
        float c8_exact[11 * 12], c8_fast[11 * 12];
        float cf_exact[11 * 12], cf_fast[11 * 12];
        for (size_t i = 0; i < tm * tk; i++) tx[i] = 0.7f * sinf((float)(i + 3u) * 0.213f) - 0.19f;
        for (size_t r = 0; r < tn; r++) {
            for (size_t k = 0; k < tk; k++) tw[r * tk + k] = 0.9f * cosf((float)(r * 37u + k + 1u) * 0.119f) + 0.13f;
            q8_0_quant_row(tw + r * tk, tq8_w + r * 16u * 34u, tk);
        }
        ASSERT_TRUE(q8_0_requant_q2k(tq8_w, tq2_w, tn, tk) == 0, "multi-row q2k setup");
        ASSERT_TRUE(q8_0_requant_q4k(tq8_w, tq4_w, tn, tk) == 0, "multi-row q4k setup");

        const char *old_chc = getenv("QWEN4_COMPACT_HC");
        char saved_chc[16] = "";
        if (old_chc) snprintf(saved_chc, sizeof(saved_chc), "%s", old_chc);

        unsetenv("QWEN4_COMPACT_HC"); (void) qwen4_refresh_compact_hc();
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_exact, tm, tn, tk) == 0, "exact q2k M=11 N=12");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_exact, tm, tn, tk) == 0, "exact q4k M=11 N=12");
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_e8, tm, 8u, tk) == 0, "exact q2k M=11 N=8");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_e8, tm, 8u, tk) == 0, "exact q4k M=11 N=8");
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_exact, tm, tn, tk) == 0, "exact q8_0 M=11");
        ASSERT_TRUE(matmul_f32(tx, tw, cf_exact, tm, tn, tk) == 0, "exact f32 M=11");

        setenv("QWEN4_COMPACT_HC", "1", 1); (void) qwen4_refresh_compact_hc();
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_fast, tm, tn, tk) == 0, "fast q2k M=11 N=12");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_fast, tm, tn, tk) == 0, "fast q4k M=11 N=12");
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_f8, tm, 8u, tk) == 0, "fast q2k M=11 N=8");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_f8, tm, 8u, tk) == 0, "fast q4k M=11 N=8");
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_fast, tm, tn, tk) == 0, "fast q8_0 M=11");
        ASSERT_TRUE(matmul_f32(tx, tw, cf_fast, tm, tn, tk) == 0, "fast f32 M=11");

        if (saved_chc[0]) setenv("QWEN4_COMPACT_HC", saved_chc, 1);
        else unsetenv("QWEN4_COMPACT_HC");
        (void) qwen4_refresh_compact_hc();

        for (size_t i = 0; i < tm * tn; i++) {
            ASSERT_TRUE(fabsf(c2_fast[i] - c2_exact[i]) < 1e-4f, "fast q2k 4-col matches exact");
            ASSERT_TRUE(fabsf(c4_fast[i] - c4_exact[i]) < 1e-4f, "fast q4k 4-col matches exact");
#if defined(__x86_64__)
            ASSERT_TRUE(c8_fast[i] == c8_exact[i], "q8_pack8x8/4 bit-exact M=11");
#else
            ASSERT_TRUE(fabsf(c8_fast[i] - c8_exact[i]) < 1e-4f, "q8_pack_mx4_i8mm matches exact M=11");
#endif
            ASSERT_TRUE(fabsf(cf_fast[i] - cf_exact[i]) < 1e-4f, "fast f32_mm_avx2 matches exact M=11");
        }
        for (size_t i = 0; i < tm * 8u; i++) {
            ASSERT_TRUE(fabsf(c2_f8[i] - c2_e8[i]) < 1e-4f, "fast q2k 8-col matches exact");
            ASSERT_TRUE(fabsf(c4_f8[i] - c4_e8[i]) < 1e-4f, "fast q4k 8-col matches exact");
        }

        /* Verify M=3 N=8 decode paths (q8_pack4x8 bit-exact, q2k_mx4, q4k_mx4) and 16-row q2h_oct */
        float c2_m3e[24], c2_m3f[24], c4_m3e[24], c4_m3f[24], c8_m3e[24], c8_m3f[24];
        uint8_t tq2h[16 * 160], tq8_16[16 * 16 * 34];
        for (size_t r = 0; r < 16u; r++) {
            memcpy(tq8_16 + r * 16u * 34u, tq8_w + (r % tn) * 16u * 34u, 16u * 34u);
        }
        ASSERT_TRUE(q2h_pack_from_q8_0(tq8_16, tq2h, 16u, tk) == 0, "q2h 16-row pack");
        int b_e1 = -1, b_e2 = -1, b_f1 = -1, b_f2 = -1;
        float p_e1 = 0, p_e2 = 0, p_f1 = 0, p_f2 = 0;

        unsetenv("QWEN4_COMPACT_HC"); (void) qwen4_refresh_compact_hc();
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_m3e, 3u, 8u, tk) == 0, "exact q2k M=3 N=8");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_m3e, 3u, 8u, tk) == 0, "exact q4k M=3 N=8");
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_m3e, 3u, 8u, tk) == 0, "exact q8_0 M=3 N=8");
        ASSERT_TRUE(matmul_q2h_rescore_q8_0_top2(tx, tq2h, tq8_16, 16u, tk, &b_e1, &p_e1, &b_e2, &p_e2) == 0, "q2h quad");

        setenv("QWEN4_COMPACT_HC", "1", 1); (void) qwen4_refresh_compact_hc();
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_m3f, 3u, 8u, tk) == 0, "fast q2k_mx4 M=3 N=8");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_m3f, 3u, 8u, tk) == 0, "fast q4k_mx4 M=3 N=8");
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_m3f, 3u, 8u, tk) == 0, "fast q8_pack4x8 M=3 N=8");
        ASSERT_TRUE(matmul_q2h_rescore_q8_0_top2(tx, tq2h, tq8_16, 16u, tk, &b_f1, &p_f1, &b_f2, &p_f2) == 0, "q2h oct");

        if (saved_chc[0]) setenv("QWEN4_COMPACT_HC", saved_chc, 1);
        else unsetenv("QWEN4_COMPACT_HC");
        (void) qwen4_refresh_compact_hc();

        for (size_t i = 0; i < 24u; i++) {
            ASSERT_TRUE(fabsf(c2_m3f[i] - c2_m3e[i]) < 1e-4f, "q2k_mx4 matches exact M=3");
            ASSERT_TRUE(fabsf(c4_m3f[i] - c4_m3e[i]) < 1e-4f, "q4k_mx4 matches exact M=3");
#if defined(__x86_64__)
            ASSERT_TRUE(c8_m3f[i] == c8_m3e[i], "q8_pack4x8 bit-exact M=3");
#else
            ASSERT_TRUE(fabsf(c8_m3f[i] - c8_m3e[i]) < 1e-4f, "q8_pack_mx4_i8mm matches exact M=3");
#endif
        }
        ASSERT_TRUE(b_f1 == b_e1 && fabsf(p_f1 - p_e1) < 1e-5f, "q2h_oct matches q2h_quad top-1");

        /* Verify fused dual gate+up Q2_K / Q4_K single-pack paths (M=1, M=3, M=11) */
        uint8_t tx_q8k[11 * 2 * 292];
        for (size_t m = 0; m < tm; m++) q8k_quant_row(tx + m * tk, tx_q8k + m * 2u * 292u, tk);
        float d2_g[11 * 8], d2_u[11 * 8], d4_g[11 * 8], d4_u[11 * 8];
        setenv("QWEN4_COMPACT_HC", "1", 1); (void) qwen4_refresh_compact_hc();
        ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w + 4u * 2u * 84u, d2_g, d2_u, tm, 8u, tk) == 0, "dual q2k M=11");
        ASSERT_TRUE(matmul_dual_q4k_q8k_prequant(tx_q8k, tq4_w, tq4_w + 4u * 2u * 144u, d4_g, d4_u, tm, 8u, tk) == 0, "dual q4k M=11");
        for (size_t i = 0; i < tm * 8u; i++) {
            ASSERT_TRUE(fabsf(d2_g[i] - c2_e8[i]) < 1e-4f, "dual q2k gate matches exact");
            ASSERT_TRUE(fabsf(d4_g[i] - c4_e8[i]) < 1e-4f, "dual q4k gate matches exact");
        }
        /* Verify M=1..3 mx4 specialization (quad M=1, unrolled M=2, M=3) & M>=4 mm_pack8 boundary */
        {
            float s2_g[3 * 8], s2_u[3 * 8], s4_g[3 * 8], s4_u[3 * 8];
            for (size_t r = 0; r < 3u; r++) {
                ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k + r * 2u * 292u, tq2_w, tq2_w + 4u * 2u * 84u,
                                                         s2_g + r * 8u, s2_u + r * 8u, 1u, 8u, tk) == 0, "dual q2k M=1");
                ASSERT_TRUE(matmul_dual_q4k_q8k_prequant(tx_q8k + r * 2u * 292u, tq4_w, tq4_w + 4u * 2u * 144u,
                                                         s4_g + r * 8u, s4_u + r * 8u, 1u, 8u, tk) == 0, "dual q4k M=1");
            }
            for (size_t m = 2u; m <= 3u; m++) {
                float m2_g[3 * 8], m2_u[3 * 8], m4_g[3 * 8], m4_u[3 * 8];
                ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w + 4u * 2u * 84u,
                                                         m2_g, m2_u, m, 8u, tk) == 0, "dual q2k M=2..3");
                ASSERT_TRUE(matmul_dual_q4k_q8k_prequant(tx_q8k, tq4_w, tq4_w + 4u * 2u * 144u,
                                                         m4_g, m4_u, m, 8u, tk) == 0, "dual q4k M=2..3");
#if defined(__x86_64__)
                ASSERT_TRUE(memcmp(m2_g, s2_g, m * 8u * sizeof(float)) == 0 &&
                            memcmp(m2_u, s2_u, m * 8u * sizeof(float)) == 0, "dual q2k M=1..3 bitwise row-invariant");
                ASSERT_TRUE(memcmp(m4_g, s4_g, m * 8u * sizeof(float)) == 0 &&
                            memcmp(m4_u, s4_u, m * 8u * sizeof(float)) == 0, "dual q4k M=1..3 bitwise row-invariant");
#else
                for (size_t i = 0; i < m * 8u; i++) {
                    ASSERT_TRUE(fabsf(m2_g[i] - s2_g[i]) < 1e-4f && fabsf(m2_u[i] - s2_u[i]) < 1e-4f, "dual q2k M=2..3");
                    ASSERT_TRUE(fabsf(m4_g[i] - s4_g[i]) < 1e-4f && fabsf(m4_u[i] - s4_u[i]) < 1e-4f, "dual q4k M=2..3");
                }
#endif
            }
            float m4_g[4 * 8], m4_u[4 * 8], m4_4g[4 * 8], m4_4u[4 * 8];
            ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w + 4u * 2u * 84u,
                                                     m4_g, m4_u, 4u, 8u, tk) == 0, "dual q2k M=4");
            ASSERT_TRUE(matmul_dual_q4k_q8k_prequant(tx_q8k, tq4_w, tq4_w + 4u * 2u * 144u,
                                                     m4_4g, m4_4u, 4u, 8u, tk) == 0, "dual q4k M=4");
            for (size_t i = 0; i < 4u * 8u; i++) {
                ASSERT_TRUE(fabsf(m4_g[i] - c2_e8[i]) < 1e-4f, "dual q2k M=4 matches exact");
                ASSERT_TRUE(fabsf(m4_4g[i] - c4_e8[i]) < 1e-4f, "dual q4k M=4 matches exact");
            }
        }
        /* #9 decision fixture: same expert weights and same arithmetic shape,
         * but differing input bytes must not be treated as a reusable result.
         * This calls the real dual expert projection; no runtime work is skipped. */
        {
            float first_g[8], first_u[8], repeat_g[8], repeat_u[8], other_g[8], other_u[8];
            ASSERT_TRUE(memcmp(tx, tx + tk, tk * sizeof(float)) != 0, "distinct per-layer input bytes");
            ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w, first_g, first_u, 1, 8, tk) == 0,
                        "reuse fixture first expert projection");
            ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w, repeat_g, repeat_u, 1, 8, tk) == 0,
                        "reuse fixture repeated expert projection");
            ASSERT_TRUE(!memcmp(first_g, repeat_g, sizeof(first_g)) && !memcmp(first_u, repeat_u, sizeof(first_u)),
                        "identical input and path projection bit identity");
            ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k + 2u * 292u, tq2_w, tq2_w, other_g, other_u, 1, 8, tk) == 0,
                        "reuse fixture same expert different input");
            ASSERT_TRUE(memcmp(first_g, other_g, sizeof(first_g)) != 0,
                        "equal expert ID alone does not identify result");
        }
        float d2_m3g[24], d2_m3u[24], d4_m3g[24], d4_m3u[24];
        ASSERT_TRUE(matmul_dual_q2k_q8k_prequant(tx_q8k, tq2_w, tq2_w, d2_m3g, d2_m3u, 3u, 8u, tk) == 0, "dual q2k M=3");
        ASSERT_TRUE(matmul_dual_q4k_q8k_prequant(tx_q8k, tq4_w, tq4_w, d4_m3g, d4_m3u, 3u, 8u, tk) == 0, "dual q4k M=3");
        for (size_t i = 0; i < 24u; i++) {
            ASSERT_TRUE(fabsf(d2_m3g[i] - c2_m3e[i]) < 1e-4f && d2_m3g[i] == d2_m3u[i], "dual q2k M=3 matches");
            ASSERT_TRUE(fabsf(d4_m3g[i] - c4_m3e[i]) < 1e-4f && d4_m3g[i] == d4_m3u[i], "dual q4k M=3 matches");
        }
        /* Verify M=2 decode gap closure (q2k_mx4 / q4k_mx4 / q8_pack4x8) and multi-row q2h trunk head */
        float c2_m2f[16], c4_m2f[16], c8_m2f[16];
        ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_m2f, 2u, 8u, tk) == 0, "fast q2k_mx4 M=2");
        ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_m2f, 2u, 8u, tk) == 0, "fast q4k_mx4 M=2");
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_m2f, 2u, 8u, tk) == 0, "fast q8_pack4x8 M=2");
        for (size_t i = 0; i < 16u; i++) {
            ASSERT_TRUE(fabsf(c2_m2f[i] - c2_m3e[i]) < 1e-4f, "q2k_mx4 M=2 matches exact");
            ASSERT_TRUE(fabsf(c4_m2f[i] - c4_m3e[i]) < 1e-4f, "q4k_mx4 M=2 matches exact");
#if defined(__x86_64__)
            ASSERT_TRUE(c8_m2f[i] == c8_m3e[i], "q8_pack4x8 M=2 bit-exact");
#else
            ASSERT_TRUE(fabsf(c8_m2f[i] - c8_m3e[i]) < 1e-4f, "q8_pack_mx4_i8mm M=2 matches exact");
#endif
        }
        /* Verify M=1 quad kernels, M=3 multi-pair q2h I8MM trunk head, and M=5 indexed I8MM MoE */
        {
            float c2_m1[8], c4_m1[8], c8_m1[8], cf_m1[12];
            ASSERT_TRUE(matmul_q2k_q8k(tx, tq2_w, c2_m1, 1u, 8u, tk) == 0, "q2k_quad M=1");
            ASSERT_TRUE(matmul_q4k_q8k(tx, tq4_w, c4_m1, 1u, 8u, tk) == 0, "q4k_quad M=1");
            ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_w, c8_m1, 1u, 8u, tk) == 0, "q8_quad M=1");
            ASSERT_TRUE(matmul_f32(tx, tw, cf_m1, 1u, tn, tk) == 0, "f32_mm M=1");
            for (size_t i = 0; i < 8u; i++) {
                ASSERT_TRUE(fabsf(c2_m1[i] - c2_m3e[i]) < 1e-4f, "q2k_quad M=1 matches exact");
                ASSERT_TRUE(fabsf(c4_m1[i] - c4_m3e[i]) < 1e-4f, "q4k_quad M=1 matches exact");
                ASSERT_TRUE(fabsf(c8_m1[i] - c8_m3e[i]) < 1e-4f, "q8_quad M=1 matches exact");
            }
            for (size_t i = 0; i < tn; i++) {
                ASSERT_TRUE(fabsf(cf_m1[i] - cf_exact[i]) < 1e-4f, "f32_mm M=1 matches exact");
            }
            const size_t ridx[5] = { 9u, 2u, 7u, 0u, 4u };
            float idx_q2[5 * 8], idx_q4[5 * 8];
            ASSERT_TRUE(matmul_q8k_any_indexed(tx_q8k, ridx, tq2_w, GGML_T_Q2_K, idx_q2, 5u, 8u, tk) == 0, "indexed q2k i8mm M=5");
            ASSERT_TRUE(matmul_q8k_any_indexed(tx_q8k, ridx, tq4_w, GGML_T_Q4_K, idx_q4, 5u, 8u, tk) == 0, "indexed q4k i8mm M=5");
            for (size_t r = 0; r < 5u; r++) {
                for (size_t c = 0; c < 8u; c++) {
                    ASSERT_TRUE(fabsf(idx_q2[r * 8u + c] - c2_e8[ridx[r] * 8u + c]) < 1e-4f, "indexed q2k i8mm matches exact");
                    ASSERT_TRUE(fabsf(idx_q4[r * 8u + c] - c4_e8[ridx[r] * 8u + c]) < 1e-4f, "indexed q4k i8mm matches exact");
                }
            }
            int q2h_ids1[1] = {-1}, q2h_ids3[3] = {-1, -1, -1};
            float q2h_log3[3 * 16];
            ASSERT_TRUE(matmul_q2h_trunk_q8_0_rows(tx, tq2h, tq8_16, 1u, 16u, tk, NULL, q2h_ids1) == 0, "q2h trunk M=1");
            ASSERT_TRUE(matmul_q2h_trunk_q8_0_rows(tx, tq2h, tq8_16, 3u, 16u, tk, q2h_log3, q2h_ids3) == 0, "q2h trunk M=3");
            ASSERT_TRUE(q2h_ids1[0] == q2h_ids3[0], "q2h trunk M=3 row0 matches M=1");
            for (size_t i = 0; i < 48u; i++) ASSERT_TRUE(isfinite(q2h_log3[i]), "q2h trunk M=3 finite");
        }
        {
            uint16_t tbf_w[12 * 512];
            float cbf_e[11 * 12], cbf_f[11 * 12];
            for (size_t i = 0; i < tn * tk; i++) tbf_w[i] = f32_to_bf16(tw[i]);
            unsetenv("QWEN4_COMPACT_HC"); (void) qwen4_refresh_compact_hc();
            ASSERT_TRUE(matmul_bf16_f32(tx, tbf_w, cbf_e, tm, tn, tk) == 0, "exact bf16 M=11");
            setenv("QWEN4_COMPACT_HC", "1", 1); (void) qwen4_refresh_compact_hc();
            ASSERT_TRUE(matmul_bf16_f32(tx, tbf_w, cbf_f, tm, tn, tk) == 0, "fast bf16 M=11");
            for (size_t i = 0; i < tm * tn; i++) {
                ASSERT_TRUE(fabsf(cbf_f[i] - cbf_e[i]) < 1e-4f, "fast bf16 2D matches exact M=11");
            }
        }
        float q2h_log[3 * 16], ref_log[3 * 16];
        int q2h_arg[3] = {-1, -1, -1};
        ASSERT_TRUE(matmul_q8_0_f32(tx, tq8_16, ref_log, 3u, 16u, tk) == 0, "ref 16-vocab logits");
        ASSERT_TRUE(matmul_q2h_trunk_q8_0_rows(tx, tq2h, tq8_16, 3u, 16u, tk, q2h_log, q2h_arg) == 0, "q2h trunk M=3");
        for (size_t r = 0; r < 3u; r++) {
            int rbest = 0;
            for (int j = 1; j < 16; j++) if (ref_log[r * 16u + (size_t) j] > ref_log[r * 16u + (size_t) rbest]) rbest = j;
            ASSERT_TRUE(q2h_arg[r] == rbest, "q2h trunk M=3 exact argmax");
            ASSERT_TRUE(fabsf(q2h_log[r * 16u + (size_t) rbest] - ref_log[r * 16u + (size_t) rbest]) < 1e-5f,
                        "q2h trunk M=3 exact Q8_0 rescored logit");
        }
        int r_ids[2] = { 0, 15 };
        ASSERT_TRUE(matmul_q8_0_rescore_row_ids(tx, tq8_16, 16u, tk, r_ids, 2, q2h_log) == 0, "rescore row ids");
        ASSERT_TRUE(fabsf(q2h_log[0] - ref_log[0]) < 1e-5f && fabsf(q2h_log[15] - ref_log[15]) < 1e-5f,
                    "rescore row ids exact");
        if (saved_chc[0]) setenv("QWEN4_COMPACT_HC", saved_chc, 1);
        else unsetenv("QWEN4_COMPACT_HC");
        (void) qwen4_refresh_compact_hc();
    }
    return 0;
}

/* ============================================================================
 * [C2 & C3] Router & Expert Cache unit checks (including audit probes)
 * ============================================================================ */
/* Exercise the production raw-mode selector and pass-boundary reporter with
 * both bypass modes. Scan labels model prefill/verification, not a full graph. */
static int test_raw_profile(void) {
    uint8_t src[4][84] = {{0}};
    for (int bypass = 0; bypass <= 1; bypass++) {
        expert_cache_t c; expert_raw_report r;
        ASSERT_TRUE(!expert_cache_init(&c, 2, 2 * sizeof(src[0])), "raw profile cache init");
        ASSERT_TRUE(!expert_raw_profile_begin(&c, 0), "decode begin");
        ASSERT_TRUE(expert_raw_profile_begin(&c, 0) != 0, "nested profile rejected");
        for (int key = 0; key < 2; key++) for (int n = 0; n < 2; n++) {
            ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, 0, 0, key, 0, src[key], sizeof(src[0]), GGML_T_Q2_K) == src[key],
                        "profiled decode acquire");
            ASSERT_TRUE(!expert_cache_release_key(&c, 0, key, 0), "profiled decode release");
        }
        ASSERT_TRUE(!expert_raw_profile_end(&c, &r) && r.hits == 2 && r.misses == 2 && r.admissions == 2 &&
                    r.evictions == 0 && r.bypasses == 0 && r.protected_before == 0,
                    "decode raw counters");
        ASSERT_TRUE(expert_raw_profile_end(&c, &r) != 0, "double end rejected");
        /* Pin key zero across the scan; key one is hot but unpinned. */
        ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, 0, 0, 0, 0, src[0], sizeof(src[0]), GGML_T_Q2_K) == src[0],
                    "decode pin");
        ASSERT_TRUE(!expert_raw_profile_begin(&c, 1), "prefill/verify begin");
        for (int i = 0; i < 3; i++) {
            int key = i ? i + 1 : 0;
            ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, bypass, 0, key, 0, src[key], sizeof(src[0]), GGML_T_Q2_K) == src[key],
                        "raw scan selector");
            if (!bypass) ASSERT_TRUE(!expert_cache_release_key(&c, 0, key, 0), "normal scan release");
        }
        ASSERT_TRUE(!expert_raw_profile_end(&c, &r), "scan end");
        ASSERT_TRUE(r.protected_before == 2 && r.protected_after == (bypass ? 2u : 1u),
                    "scan hot decode set survival");
        ASSERT_TRUE(r.hits == (bypass ? 0u : 1u) && r.misses == (bypass ? 0u : 2u) &&
                    r.admissions == (bypass ? 0u : 2u) && r.evictions == (bypass ? 0u : 2u) &&
                    r.bypasses == (bypass ? 3u : 0u), "scan counters reflect actual path");
        ASSERT_TRUE(c.entries[c.slot_index[0]].pin_count == 1, "scan preserves live pin");
        ASSERT_TRUE(!expert_cache_release_key(&c, 0, 0, 0), "release live decode pin");
        ASSERT_TRUE(!expert_raw_profile_begin(&c, 0), "post scan decode begin");
        ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, 0, 0, 1, 0, src[1], sizeof(src[0]), GGML_T_Q2_K) == src[1],
                    "post scan decode acquire");
        ASSERT_TRUE(!expert_cache_release_key(&c, 0, 1, 0), "post scan decode release");
        ASSERT_TRUE(!expert_raw_profile_end(&c, &r) && r.hits == (bypass ? 1u : 0u) &&
                    r.misses == (bypass ? 0u : 1u), "post scan actual warm hit difference");
        expert_cache_cleanup(&c);
    }
    /* Negative control: no pressure, so ordinary scan protects the hot key. */
    expert_cache_t c; expert_raw_report r;
    ASSERT_TRUE(!expert_cache_init(&c, 4, 4 * sizeof(src[0])), "negative control init");
    ASSERT_TRUE(!expert_raw_profile_begin(&c, 0), "negative decode begin");
    for (int n = 0; n < 2; n++) {
        ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, 0, 0, 0, 0, src[0], sizeof(src[0]), GGML_T_Q2_K) == src[0], "negative warm");
        ASSERT_TRUE(!expert_cache_release_key(&c, 0, 0, 0), "negative release");
    }
    ASSERT_TRUE(!expert_raw_profile_end(&c, &r) && !expert_raw_profile_begin(&c, 1), "negative scan begin");
    ASSERT_TRUE(expert_cache_acquire_raw_mode(&c, 0, 0, 1, 0, src[1], sizeof(src[0]), GGML_T_Q2_K) == src[1], "negative scan");
    ASSERT_TRUE(!expert_cache_release_key(&c, 0, 1, 0), "negative scan release");
    ASSERT_TRUE(!expert_raw_profile_end(&c, &r) && r.protected_before == 1 && r.protected_after == 1 && r.evictions == 0,
                "negative no-pressure control");
    expert_cache_cleanup(&c);

    /* Evict the first hot key, compact the surviving entry, then re-admit
     * the victim. The new entry must not inherit its old protection tag. */
    ASSERT_TRUE(!expert_cache_init(&c, 2, 2 * sizeof(src[0])), "relocation fixture init");
    for (int scan = 0; scan <= 1; scan++) {
        ASSERT_TRUE(!expert_raw_profile_begin(&c, scan), "relocation pass begin");
        for (int i = 0; i < 4; i++) {
            int key = scan ? (i == 0 ? 2 : 0) : i / 2;
            ASSERT_TRUE(expert_cache_acquire_raw(&c, 0, key, 0, src[key], 84, GGML_T_Q2_K) == src[key] &&
                        !expert_cache_release_key(&c, 0, key, 0), "relocation access");
        }
        ASSERT_TRUE(!expert_raw_profile_end(&c, &r), "relocation pass end");
    }
    ASSERT_TRUE(r.protected_before == 2 && r.protected_after == 1 && r.evictions == 2 &&
                r.admissions == 2 && r.entries_before == 2 && r.entries_after == 2 &&
                r.logical_bytes_before == 168 && r.logical_bytes_after == 168, "same-key replacement not retained");
    ASSERT_TRUE(!expert_raw_profile_begin(&c, 1) && !expert_raw_profile_end(&c, &r) &&
                r.protected_before == 1 && r.protected_after == 1, "scan-only hot key excluded");
    expert_cache_cleanup(&c);

    /* Same key, type and matching numeric lengths do not imply the same
     * representation. Raw bytes must never be treated as an owned float array. */
    uint8_t packed[256 * 84] = {0};
    ASSERT_TRUE(!expert_cache_init(&c, 2, 2 * sizeof(packed)), "mixed binding cache");
    ASSERT_TRUE(expert_cache_acquire_raw(&c, 0, 0, 0, packed, 64 * 84, GGML_T_Q2_K) == packed &&
                !expert_cache_release_key(&c, 0, 0, 0), "raw binding");
    ASSERT_TRUE(!expert_cache_acquire(&c, 0, 0, 0, packed, 21 * 84, GGML_T_Q2_K), "raw bytes != float count");
    ASSERT_TRUE(expert_cache_acquire(&c, 0, 1, 0, packed, 21 * 84, GGML_T_Q2_K) &&
                !expert_cache_release_key(&c, 0, 1, 0), "owned binding");
    ASSERT_TRUE(!expert_raw_profile_begin(&c, 0), "invalid binding pass");
    for (int bypass = 0; bypass <= 1; bypass++) {
        ASSERT_TRUE(!expert_cache_acquire_raw_mode(&c, bypass, 0, 0, 0, packed + 84, 64 * 84, GGML_T_Q2_K),
                    "rebound span rejected");
        ASSERT_TRUE(!expert_cache_acquire_raw_mode(&c, bypass, 0, 1, 0, packed, sizeof(packed), GGML_T_Q2_K),
                    "owned floats != raw span");
    }
    ASSERT_TRUE(!expert_raw_profile_end(&c, &r) && !r.hits && !r.misses && !r.bypasses &&
                !c.entries[0].pin_count && !c.entries[1].pin_count, "invalid bindings never count or pin");
    expert_cache_cleanup(&c);
    return 0;
}

typedef struct { uint64_t now, step; } test_cost_clock;
static uint64_t test_cost_now(void *ctx) {
    test_cost_clock *c = ctx;
    uint64_t value = c->now;
    c->now += c->step;
    return value;
}

static int test_cost_admission(void) {
    expert_cache_t c;
    expert_cost_policy p;
    expert_cost_result r = {0}, pin = {0}, scan = {0};
    uint8_t q2[84] = {0}, other[84] = {0}, q2_two[168] = {0};
    uint16_t scale = q4k_f32_to_f16(0.25f);
    memcpy(q2 + 80, &scale, 2); q2[0] = 2; q2[16] = 1;
    memcpy(q2_two, q2, sizeof(q2)); memcpy(q2_two + 84, q2, sizeof(q2));
    float expected[256];
    ASSERT_TRUE(!ggml_dequant_row_f32(GGML_T_Q2_K, q2, expected, 256), "reference dequant");
    test_cost_clock clk = {100, 10};
    ASSERT_TRUE(!expert_cache_init(&c, 2, 2 * 256 * sizeof(float)), "cost cache init");
    ASSERT_TRUE(expert_cost_init(&p, &c, 50, 1, test_cost_now, &clk) != 0, "reuse threshold rejected");
    ASSERT_TRUE(!expert_cost_init(&p, &c, 50, 2, test_cost_now, &clk), "cost policy init");
    for (int i = 0; i < 3; i++) {
        ASSERT_TRUE(!expert_cost_acquire(&p, 0, 1, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                    "cheap decode transient");
        ASSERT_TRUE(!expert_cost_release(&p, &r), "free cheap transient");
    }
    ASSERT_TRUE(c.num_cached == 0 && p.materialize_ns == 30, "measured cheap cost");
    clk.step = 100;
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 2, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                "first expensive materialization transient");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "free first use");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 2, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &pin) && pin.cached,
                "expensive reuse admitted");
    const float *resident = pin.data;
    ASSERT_TRUE(!memcmp(resident, expected, sizeof(expected)), "owned buffer dequant exact");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 2, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && r.cached && r.data == resident,
                "same key warm hit");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "release warm hit");
    ASSERT_TRUE(c.materialized_hits == 1 && p.hits == 1, "owned hit counters reconciled");
    cached_expert_t entry = c.entries[0];
    uint64_t evictions = c.evictions, accesses = c.access_counter;
    for (int i = 0; i < 30; i++) {
        int key = i == 0 ? 2 : i + 3;
        ASSERT_TRUE(!expert_cost_acquire(&p, 0, key, 0, q2, sizeof(q2), GGML_T_Q2_K, 1, &scan) && !scan.cached,
                    "scan transient");
        ASSERT_TRUE(!expert_cost_release(&p, &scan), "scan cleanup");
    }
    ASSERT_TRUE(c.evictions == evictions && c.access_counter == accesses &&
                !memcmp(&entry, &c.entries[0], sizeof(entry)), "scan preserves pinned metadata");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 3, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                "scan does not establish decode reuse");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "scan reuse cleanup");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 3, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && r.cached,
                "second decode admitted");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "unpinned eviction candidate");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 50, 0, q2_two, sizeof(q2_two), GGML_T_Q2_K, 0, &r) && !r.cached,
                "large first use transient");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "large first cleanup");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 50, 0, q2_two, sizeof(q2_two), GGML_T_Q2_K, 0, &r) && !r.cached && c.evictions == 0,
                "insufficient unpinned bytes do not partially evict");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "large second cleanup");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 4, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                "another first use");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "another first cleanup");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 4, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && r.cached && c.evictions == 1,
                "evict unpinned, preserve pin");
    ASSERT_TRUE(c.entries[c.slot_index[2 * 3]].data_ptr == resident, "pin survived");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 5, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &scan) && !scan.cached,
                "all pinned first transient");
    ASSERT_TRUE(!expert_cost_release(&p, &scan), "all pinned first cleanup");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 5, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &scan) && !scan.cached && c.evictions == 1,
                "all pinned eligible transient");
    ASSERT_TRUE(!expert_cost_release(&p, &scan), "all pinned cleanup");
    ASSERT_TRUE(expert_cost_release(&p, &scan) != 0, "double release rejected");
    ASSERT_TRUE(expert_cost_acquire(&p, 0, 2, 0, other, sizeof(other), GGML_T_Q2_K, 0, &scan) != 0 && !scan.data,
                "source identity mismatch rejected");
    ASSERT_TRUE(expert_cost_acquire(&p, 0, 2, 0, q2, sizeof(q2)-1, GGML_T_Q2_K, 0, &scan) != 0 && !scan.data,
                "invalid quant span rejected");
    ASSERT_TRUE(c.materializations == p.materializations, "cache materialization counter reconciled");
    ASSERT_TRUE(!expert_cost_release(&p, &r) && !expert_cost_release(&p, &pin), "release resident pins");
    expert_cost_cleanup(&p);
    expert_cache_cleanup(&c);

    ASSERT_TRUE(!expert_cache_init(&c, 1, 256 * sizeof(float)), "clock test init");
    clk.now = 0; clk.step = 0;
    ASSERT_TRUE(!expert_cost_init(&p, &c, 0, 2, test_cost_now, &clk), "bad clock policy");
    for (int i = 0; i < 2; i++) {
        ASSERT_TRUE(!expert_cost_acquire(&p, 0, 1, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                    "failed clock stays transient");
        ASSERT_TRUE(!expert_cost_release(&p, &r), "failed clock cleanup");
    }
    ASSERT_TRUE(c.num_cached == 0, "failed clock admitted nothing");
    expert_cost_cleanup(&p);
    ASSERT_TRUE(!expert_cost_init(&p, &c, 0, 2, NULL, NULL), "real clock policy");
    ASSERT_TRUE(!expert_cost_acquire(&p, 0, 1, 0, q2, sizeof(q2), GGML_T_Q2_K, 0, &r) && !r.cached,
                "real clock materialization");
    ASSERT_TRUE(p.materializations == 1 && !memcmp(r.data, expected, sizeof(expected)), "real clock dequant result");
    ASSERT_TRUE(!expert_cost_release(&p, &r), "real clock cleanup");
    expert_cost_cleanup(&p);
    expert_cache_cleanup(&c);
    return 0;
}

static int test_c2_c3_router_and_cache(void) {
    ASSERT_TRUE(test_cost_admission() == 0, "cost admission fixture");
    ASSERT_TRUE(test_raw_profile() == 0, "production raw profile fixture");
    /* Router top-8 normalization, tie-breaking, and NaN rejection */
    float *rw = calloc(QWEN4_N_EMBD * QWEN4_N_EXPERTS, sizeof(float));
    ASSERT_TRUE(rw != NULL, "alloc router weights");
    for (int e = 0; e < QWEN4_N_EXPERTS; e++) rw[e * QWEN4_N_EMBD + 0] = (float) e * 0.01f;
    expert_router_ctx rctx;
    ASSERT_TRUE(expert_router_init(&rctx, rw, 0, 2.0f) == 0, "router init");

    float xin[QWEN4_N_EMBD];
    memset(xin, 0, sizeof(xin));
    xin[0] = 1.0f;
    float scores[QWEN4_N_EXPERTS], sel_w[QWEN4_TOP_K];
    int sel_ids[QWEN4_TOP_K];
    ASSERT_TRUE(expert_router_select(&rctx, xin, scores, sel_ids, sel_w) == 0, "router select");
    ASSERT_TRUE(sel_ids[0] == 255 && sel_ids[7] == 248, "top-8 expert IDs descending");
    float wsum = 0.0f;
    for (int k = 0; k < QWEN4_TOP_K; k++) wsum += sel_w[k];
    ASSERT_TRUE(fabsf(wsum - 2.0f) < 1e-5f, "top-8 weights sum to weights_scale");

    xin[0] = NAN;
    ASSERT_TRUE(expert_router_select(&rctx, xin, scores, sel_ids, sel_w) != 0, "NaN input rejected");
    free(rw);

    /* Expert cache audit probe: two identical block 3 requests -> 1 miss + 1 hit,
     * projection isolation (gate vs up vs down), pin protection, byte cap eviction */
    expert_cache_t cache;
    uint8_t q2_dummy[84], q4_dummy[144];
    memset(q2_dummy, 0, sizeof(q2_dummy));
    memset(q4_dummy, 0, sizeof(q4_dummy));
    uint16_t h1 = q4k_f32_to_f16(0.25f);
    memcpy(q2_dummy + 80, &h1, 2);
    q2_dummy[0] = 0x02; q2_dummy[16] = 0x01;
    memcpy(q4_dummy, &h1, 2);
    q4_dummy[4] = 2; q4_dummy[16] = 3;

    /* Cap at 3 panels (3 * 1024 B = 3072 B). Opt in to timing only
     * for this fixture, restoring any caller's setting after initialization. */
    const char *old_cost_profile = getenv("QWEN4_EXPERT_COST_PROFILE");
    char *saved_cost_profile = old_cost_profile ? strdup(old_cost_profile) : NULL;
    ASSERT_TRUE(!old_cost_profile || saved_cost_profile, "save cost profile setting");
    ASSERT_TRUE(setenv("QWEN4_EXPERT_COST_PROFILE", "1", 1) == 0, "enable materialization timer");
    ASSERT_TRUE(expert_cache_init(&cache, 4, 3 * 256 * sizeof(float)) == 0, "cache init");
    if (saved_cost_profile) { setenv("QWEN4_EXPERT_COST_PROFILE", saved_cost_profile, 1); free(saved_cost_profile); }
    else unsetenv("QWEN4_EXPERT_COST_PROFILE");

    /* Reject wrong quant types (audit bug: Q6_K=14, Q4_0=2, Q8_0=8 were accepted) */
    ASSERT_TRUE(expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q6_K) == NULL,
                "Q6_K rejected for gate");
    ASSERT_TRUE(expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_DOWN, q4_dummy, 144, GGML_T_Q4_0) == NULL,
                "Q4_0 rejected for down");

    const float *g1 = expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q2_K);
    ASSERT_TRUE(g1 != NULL && cache.cache_misses == 1 && cache.cache_hits == 0, "block 3 first miss");
    ASSERT_TRUE(cache.materializations == 1 && cache.materialized_bytes == 256 * sizeof(float) &&
                cache.materialized_hits == 0 && cache.timed_materializations == 1 && cache.materialize_ms >= 0.0,
                "owned dequantization counters on miss");
    ASSERT_TRUE(expert_cache_release(&cache, g1) == 0, "release g1");

    const float *g2 = expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q2_K);
    ASSERT_TRUE(g2 == g1 && cache.cache_hits == 1 && cache.cache_misses == 1, "block 3 second hit");
    ASSERT_TRUE(cache.materializations == 1 && cache.timed_materializations == 1 && cache.materialized_hits == 1,
                "owned cache avoids repeat dequantization");

    /* Keep g2 pinned, acquire up and down (filling 3/3 byte budget), then a 4th while all 3 pinned must fail */
    const float *u1 = expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_UP,   q2_dummy, 84,  GGML_T_Q2_K);
    const float *d1 = expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_DOWN, q4_dummy, 144, GGML_T_Q4_K);
    ASSERT_TRUE(u1 != NULL && d1 != NULL && u1 != g2 && d1 != g2, "component isolation");
    ASSERT_TRUE(expert_cache_acquire(&cache, 3, 6, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q2_K) == NULL,
                "all-pinned cache refuses eviction");

    /* Release u1 (cold, 1 access) while g2 is hot (2 accesses): evicting for expert 6 must evict u1, not hot g2 */
    ASSERT_TRUE(expert_cache_release(&cache, u1) == 0, "release cold u1");
    ASSERT_TRUE(expert_cache_release(&cache, g2) == 0, "release hot g2");
    const float *g6 = expert_cache_acquire(&cache, 3, 6, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q2_K);
    ASSERT_TRUE(g6 != NULL && cache.evictions == 1, "byte-cap evicted cold entry");
    const float *g2_check = expert_cache_acquire(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, 84, GGML_T_Q2_K);
    ASSERT_TRUE(g2_check == g2 && cache.cache_hits == 2, "hot entry retained over cold entry");

    expert_cache_release(&cache, d1);
    expert_cache_release(&cache, g6);
    expert_cache_release(&cache, g2_check);
    expert_cache_cleanup(&cache);

    /* Raw cache owns metadata only. A bypass scan must not evict, touch LRU,
     * or release a pin even if it borrows the same key as a live decode. */
    ASSERT_TRUE(expert_cache_init(&cache, 4, 3 * sizeof(q2_dummy)) == 0, "raw scan cache init");
    ASSERT_TRUE(expert_cache_acquire_raw(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, sizeof(q2_dummy), GGML_T_Q2_K) == q2_dummy,
                "raw hot first acquire");
    ASSERT_TRUE(expert_cache_release_key(&cache, 3, 5, EXPERT_COMP_GATE) == 0, "raw first release");
    ASSERT_TRUE(expert_cache_acquire_raw(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, sizeof(q2_dummy), GGML_T_Q2_K) == q2_dummy,
                "raw hot pinned acquire");
    expert_cache_t before;
    memcpy(&before, &cache, sizeof(before));
    cached_expert_t before_entries[4];
    memcpy(before_entries, cache.entries, sizeof(before_entries));
    for (int e = 0; e < 100; e++)
        ASSERT_TRUE(expert_cache_borrow_raw(&cache, 3, e, EXPERT_COMP_GATE, q2_dummy, sizeof(q2_dummy), GGML_T_Q2_K) == q2_dummy,
                    "valid transient borrowed scan");
    ASSERT_TRUE(expert_cache_borrow_raw(&cache, 3, 5, EXPERT_COMP_GATE, q2_dummy, sizeof(q2_dummy), GGML_T_Q4_K) == NULL,
                "transient borrow validates quant type");
    ASSERT_TRUE(memcmp(&before, &cache, sizeof(cache)) == 0 &&
                memcmp(before_entries, cache.entries, sizeof(before_entries)) == 0,
                "transient scan preserves all metadata and live pin");
    ASSERT_TRUE(expert_cache_release_key(&cache, 3, 5, EXPERT_COMP_GATE) == 0, "raw pinned release");
    ASSERT_TRUE(cache.cache_hits == 1 && cache.materializations == 0 && cache.materialized_bytes == 0 &&
                cache.materialized_hits == 0, "raw metadata hits are not owned dequantizations");
    expert_cache_cleanup(&cache);
    return 0;
}

/* ============================================================================
 * [B1/C1/C2/C3] Optional 3-shard checkpoint checks (`--shards s1 s2 s3`)
 * ============================================================================ */
static int test_shards(const char *const *paths) {
    gguf_model_set set;
    ASSERT_TRUE(gguf_set_open(&set, paths, 3) == 0, "open 3 GGUF shards");
    ASSERT_TRUE(set.shards[0].n_tensors == 0 &&
                set.shards[1].n_tensors == 118 &&
                set.shards[2].n_tensors == 764 &&
                set.total_tensors == 882,
                "exact 0 + 118 + 764 = 882 unique tensors");
    ASSERT_TRUE(gguf_set_find_tensor(&set, "blk.40.ffn_gate_inp.weight", NULL) == NULL,
                "no MTP block 40 in checkpoint");

    forward_pass_ctx ctx;
    /* Small 24-slot (96 MiB) cache to exercise bounded residency */
    ASSERT_TRUE(forward_pass_init(&ctx, &set, 24, 96ULL * 1024ULL * 1024ULL) == 0,
                "forward_pass_init across all 40 blocks (including split blk.36)");

    /* Audit baseline check: token 42 first float at stride 2176 B (~0.000403821, NOT 0.0074327) */
    float emb42[QWEN4_N_EMBD];
    ASSERT_TRUE(engine_embed_token(&ctx, 42, emb42) == 0, "embed token 42");
    ASSERT_TRUE(fabsf(emb42[0] - 0.000403821f) < 1e-6f,
                "token 42 embedding[0] == 0.000403821 at 2176-byte Q8_0 stride");
    /* Final vocab row (248319) must also decode cleanly within shard bounds */
    ASSERT_TRUE(engine_embed_token(&ctx, QWEN4_VOCAB_SIZE - 1, emb42) == 0, "embed final token 248319");

    /* Exercise 4-stream HC mix + combine + Block 0 cached MoE (cold vs warm bit-identical) */
    float streams[QWEN4_HC_DIM], mixed[QWEN4_N_EMBD], inject[QWEN4_HC_STREAMS];
    float moe_cold[QWEN4_N_EMBD], moe_warm[QWEN4_N_EMBD];
    ASSERT_TRUE(engine_embed_token(&ctx, 42, mixed) == 0, "re-embed token 42");
    for (int s = 0; s < QWEN4_HC_STREAMS; s++) {
        memcpy(streams + s * QWEN4_N_EMBD, mixed, QWEN4_N_EMBD * sizeof(float));
    }
    ASSERT_TRUE(hc_mix(&ctx.blocks[0].hc_ffn, streams, 1, mixed, inject) == 0, "blk.0 hc_ffn mix");
    ASSERT_TRUE(engine_run_block_moe(&ctx, 0, mixed, 1, moe_cold) == 0, "blk.0 MoE cold");
    ASSERT_TRUE(ctx.expert_cache.cache_misses == 24 && ctx.expert_cache.cache_hits == 0, "24 cold misses (8x3)");
    ASSERT_TRUE(engine_run_block_moe(&ctx, 0, mixed, 1, moe_warm) == 0, "blk.0 MoE warm");
    ASSERT_TRUE(ctx.expert_cache.cache_hits == 24, "24 warm hits (8x3)");
    ASSERT_TRUE(memcmp(moe_cold, moe_warm, sizeof(moe_cold)) == 0, "cold vs warm MoE bit-exact");
    ASSERT_TRUE(hc_combine(moe_warm, inject, 1, streams) == 0, "blk.0 hc_combine");
    ASSERT_TRUE(hc_mix(&ctx.output_hc, streams, 1, mixed, NULL) == 0, "output_hc head mix");

    /* Compare grouped (4 rows), tiled (7 rows) and constrained-cache (7 rows)
     * paths against independent single-row calls with the same activations. */
    {
        enum { ROWS = 7 };
        float input[ROWS * QWEN4_N_EMBD], ref[ROWS * QWEN4_N_EMBD], out[ROWS * QWEN4_N_EMBD];
        expert_cache_t tiny = ctx.expert_cache;
        memset(&ctx.expert_cache, 0, sizeof(ctx.expert_cache));
        ASSERT_TRUE(expert_cache_init(&ctx.expert_cache, 3 * ROWS * QWEN4_TOP_K, 96u << 20) == 0,
                    "allocate grouped/tiled MoE cache");
        for (size_t r = 0; r < ROWS; r++) {
            ASSERT_TRUE(engine_embed_token(&ctx, 42 + (int)r, input + r*QWEN4_N_EMBD) == 0,
                        "embed MoE batch fixture");
            ASSERT_TRUE(engine_run_block_moe(&ctx, 36, input + r*QWEN4_N_EMBD, 1, ref + r*QWEN4_N_EMBD) == 0,
                        "split-layer MoE single-row reference");
        }
        for (size_t rows = 4; rows <= ROWS; rows += 3) {
            ASSERT_TRUE(engine_run_block_moe(&ctx, 36, input, rows, out) == 0, "split-layer MoE batch");
            for (size_t i = 0; i < rows * QWEN4_N_EMBD; i++)
                ASSERT_TRUE(fabsf(out[i] - ref[i]) < 3e-5f, "grouped/tiled MoE parity");
        }
        expert_cache_cleanup(&ctx.expert_cache);
        ctx.expert_cache = tiny;
        ASSERT_TRUE(engine_run_block_moe(&ctx, 36, input, ROWS, out) == 0, "split-layer MoE constrained cache");
        for (size_t i = 0; i < ROWS * QWEN4_N_EMBD; i++)
            ASSERT_TRUE(fabsf(out[i] - ref[i]) < 3e-5f, "constrained-cache MoE parity");
        /* Force a partial acquisition; every successful acquire must be released. */
        size_t saved = ctx.expert_cache.max_bytes;
        ctx.expert_cache.max_bytes = ctx.blocks[36].gate_exp_stride;
        ASSERT_TRUE(engine_run_block_moe(&ctx, 36, input, 1, out) != 0, "partial acquisition failure");
        for (size_t i = 0; i < ctx.expert_cache.num_cached; i++)
            ASSERT_TRUE(ctx.expert_cache.entries[i].pin_count == 0, "no leaked MoE pins");
        ctx.expert_cache.max_bytes = saved;
        printf("  PASS [CIX] split-layer grouped, tiled and constrained-cache MoE\n");
    }

    /* Fixed llama.cpp tensor fixtures for the canonical token 12675 (tokenizes `Hi`). */
    const float ref_embed[8] = {-0.00922679901f, 0.0207602978f, -0.0170695782f, 0.00945746899f,
                                -0.00553607941f, -0.0136095285f, 0.0138401985f, 0.00784277916f};
    const float ref_hc[8] = {-0.426297605f, 0.642604232f, -0.79498589f, 0.509178162f,
                             -0.298230946f, -0.801995099f, 0.91145283f, 0.371377856f};
    const float ref_ssm[8] = {-0.466409922f, 0.218882784f, 0.0112583563f, -0.313352227f,
                              0.372036368f, 0.645846725f, 0.116296597f, -0.0102690421f};
    const float ref_ffn[8] = {-0.428741813f, 0.318080336f, -0.175082505f, 0.132310078f,
                              0.0903936923f, 0.0349577181f, 0.164222136f, 0.0401491001f};
    const float ref_moe[8] = {0.00579255866f, -0.0135893589f, -0.0476189554f, 0.0786203444f,
                              0.0145432735f, 0.0731395334f, -0.0456922278f, 0.0430661067f};
    float gstreams[QWEN4_HC_DIM], gmix[QWEN4_N_EMBD], ginj[QWEN4_HC_STREAMS], gout[QWEN4_N_EMBD];
    int tok12675 = 12675;
    ASSERT_TRUE(engine_embed_token(&ctx, tok12675, gmix) == 0, "embed golden token 12675");
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gmix[i] - ref_embed[i]) < 1e-7f, "embedding golden parity");
    for (int s = 0; s < QWEN4_HC_STREAMS; s++) memcpy(gstreams + s * QWEN4_N_EMBD, gmix, QWEN4_N_EMBD * sizeof(float));
    ASSERT_TRUE(hc_mix(&ctx.blocks[0].hc_attn, gstreams, 1, gmix, ginj) == 0, "golden hc_attn mix");
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gmix[i] - ref_hc[i]) < 1e-5f, "HC golden parity");
    void *gold_state = qwen4_recurrent_state_create();
    ASSERT_TRUE(gold_state && ssm_run(&ctx.blocks[0].ssm, gmix, gout, gold_state, 1) == 0, "golden blk.0 SSM");
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gout[i] - ref_ssm[i]) < 3e-5f, "GDN golden parity");
    ASSERT_TRUE(hc_combine(gout, ginj, 1, gstreams) == 0, "golden post-SSM combine");
    /* Verify both raw BF16 (<1e-5) and default packed Q8_0 (<1.5e-3) FFN HC golden parity */
    {
        hc_ctx raw_ffn;
        setenv("QWEN4_HC_FFN_BF16", "1", 1);
        ASSERT_TRUE(hc_bind_stage(&raw_ffn, &set, 0, 1, ctx.rms_eps) == 0, "bind raw BF16 hc_ffn");
        unsetenv("QWEN4_HC_FFN_BF16");
        float rmix[QWEN4_N_EMBD], rinj[QWEN4_HC_STREAMS];
        ASSERT_TRUE(hc_mix(&raw_ffn, gstreams, 1, rmix, rinj) == 0, "golden raw BF16 hc_ffn mix");
        for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(rmix[i] - ref_ffn[i]) < 1e-5f, "raw BF16 FFN HC golden parity");
        hc_cleanup(&raw_ffn);
    }
    ASSERT_TRUE(hc_mix(&ctx.blocks[0].hc_ffn, gstreams, 1, gmix, ginj) == 0, "golden hc_ffn mix");
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gmix[i] - ref_ffn[i]) < 1e-2f, "Q8_0-packed FFN HC golden parity");
    ASSERT_TRUE(engine_run_block_moe(&ctx, 0, gmix, 1, gout) == 0, "golden blk.0 MoE");
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gout[i] - ref_moe[i]) < 5e-3f, "MoE golden parity");
    qwen4_recurrent_state_free(gold_state);

    ASSERT_TRUE(hc_combine(gout, ginj, 1, gstreams) == 0, "golden blk.0 FFN combine");
    void *ple_ref_state = qwen4_recurrent_state_create();
    ASSERT_TRUE(ple_ref_state && ple_run(&ctx.blocks[1].ple, &tok12675, 1, ple_ref_state, gstreams) == 0,
                "golden blk.1 PLE before mixer");
    ASSERT_TRUE(hc_mix(&ctx.blocks[1].hc_attn, gstreams, 1, gmix, ginj) == 0 &&
                ssm_run(&ctx.blocks[1].ssm, gmix, gout, ple_ref_state, 1) == 0 &&
                hc_combine(gout, ginj, 1, gstreams) == 0 &&
                hc_mix(&ctx.blocks[1].hc_ffn, gstreams, 1, gmix, ginj) == 0 &&
                engine_run_block_moe(&ctx, 1, gmix, 1, gout) == 0 &&
                hc_combine(gout, ginj, 1, gstreams) == 0,
                "golden blk.1 PLE + GDN + MoE");
    const float ref_layer1[8] = {0.0466860682f, 0.0117620854f, -0.0291957613f, 0.0525100455f,
                                 -0.0684116483f, -0.019427035f, -0.0212546811f, 0.00828290358f};
    for (int i = 0; i < 8; i++) ASSERT_TRUE(fabsf(gstreams[i] - ref_layer1[i]) < 1.5e-3f,
                                             "PLE block golden parity");
    qwen4_recurrent_state_free(ple_ref_state);

    /* End-to-end greedy parity against llama.cpp for tokenized prompt `Hi`. */
    const int greedy_ref[8] = {11, 271, 40, 1044, 4313, 310, 958, 279};
    int generated[8];
    float *gold_logits = malloc((size_t) ctx.vocab_size * sizeof(float));
    ASSERT_TRUE(gold_logits != NULL, "allocate golden logits");
    forward_pass_reset(&ctx);
    int current = tok12675;
    for (int step = 0; step < 8; step++) {
        ASSERT_TRUE(forward_pass_run(&ctx, &current, 1, gold_logits) == 0, "full forward greedy fixture");
        int best = 0;
        for (int i = 1; i < ctx.vocab_size; i++) if (gold_logits[i] > gold_logits[best]) best = i;
        if (best != greedy_ref[step] && !memcmp(generated, greedy_ref, step * sizeof(int))) {
            float expected = greedy_ref[step] < ctx.vocab_size ? gold_logits[greedy_ref[step]] : NAN;
            fprintf(stderr, "Hi: step %d, expected ID %d (%.9g), got %d (%.9g)\n",
                    step, greedy_ref[step], expected, best, gold_logits[best]);
        }
        generated[step] = best; current = best;
    }
    free(gold_logits);
    ASSERT_TRUE(memcmp(generated, greedy_ref, sizeof(generated)) == 0,
                "8-token greedy parity with llama.cpp CPU reference");

    /* C1 mixer execution and sequence-state checks on real checkpoint tensors. */
    float emb2[2 * QWEN4_N_EMBD];
    ASSERT_TRUE(engine_embed_token(&ctx, 42, emb2) == 0 &&
                engine_embed_token(&ctx, 43, emb2 + QWEN4_N_EMBD) == 0,
                "embed C1 smoke tokens");

    void *ssm_state_b = qwen4_recurrent_state_create();
    void *ssm_state_i = qwen4_recurrent_state_create();
    float ssm_batch[2 * QWEN4_N_EMBD], ssm_inc0[QWEN4_N_EMBD], ssm_inc1[QWEN4_N_EMBD];
    ASSERT_TRUE(ssm_state_b && ssm_state_i, "allocate recurrent smoke states");
    ASSERT_TRUE(ssm_run(&ctx.blocks[0].ssm, emb2, ssm_batch, ssm_state_b, 2) == 0,
                "blk.0 Gated Delta-Net batch");
    ASSERT_TRUE(ssm_run(&ctx.blocks[0].ssm, emb2, ssm_inc0, ssm_state_i, 1) == 0 &&
                ssm_run(&ctx.blocks[0].ssm, emb2 + QWEN4_N_EMBD, ssm_inc1, ssm_state_i, 1) == 0,
                "blk.0 Gated Delta-Net incremental");
    for (int d = 0; d < QWEN4_N_EMBD; d++) {
        ASSERT_TRUE(isfinite(ssm_batch[d]) && isfinite(ssm_batch[QWEN4_N_EMBD + d]), "finite SSM output");
        ASSERT_TRUE(fabsf(ssm_batch[d] - ssm_inc0[d]) < 1e-5f &&
                    fabsf(ssm_batch[QWEN4_N_EMBD + d] - ssm_inc1[d]) < 1e-5f,
                    "SSM batch/incremental parity");
    }
    qwen4_recurrent_state_free(ssm_state_b);
    qwen4_recurrent_state_free(ssm_state_i);

    /* [G5] WY chunked GDN (`BT=64`) vs token-by-token parity across 160 tokens + boundary/interior snaps */
    {
        float *emb160  = malloc(160u * QWEN4_N_EMBD * sizeof(float));
        float *wy_out  = malloc(160u * QWEN4_N_EMBD * sizeof(float));
        float *ref_out = malloc(160u * QWEN4_N_EMBD * sizeof(float));
        ASSERT_TRUE(emb160 && wy_out && ref_out, "alloc G5 WY parity buffers");
        for (int t = 0; t < 160; t++) {
            ASSERT_TRUE(engine_embed_token(&ctx, 200 + t * 5, emb160 + (size_t) t * QWEN4_N_EMBD) == 0,
                        "embed G5 token");
        }
        qwen4_recurrent_state *st_wy  = qwen4_recurrent_state_create();
        qwen4_recurrent_state *st_ref = qwen4_recurrent_state_create();
        qwen4_ssm_snapshot *sn_wy0  = calloc(1, sizeof(*sn_wy0));
        qwen4_ssm_snapshot *sn_wy1  = calloc(1, sizeof(*sn_wy1));
        qwen4_ssm_snapshot *sn_ref0 = calloc(1, sizeof(*sn_ref0));
        qwen4_ssm_snapshot *sn_ref1 = calloc(1, sizeof(*sn_ref1));
        ASSERT_TRUE(st_wy && st_ref && sn_wy0 && sn_wy1 && sn_ref0 && sn_ref1, "alloc G5 snaps");
        sn_wy0->slab_idx = sn_wy1->slab_idx = sn_ref0->slab_idx = sn_ref1->slab_idx = -1;
        int sidxs[2] = {63, 99}; /* 63 = WY chunk boundary, 99 = interior chunk fallback */
        qwen4_ssm_snapshot *wy_snaps[2]  = {sn_wy0,  sn_wy1};
        qwen4_ssm_snapshot *ref_snaps[2] = {sn_ref0, sn_ref1};

        unsetenv("QWEN4_DISABLE_WY_GDN");
        ASSERT_TRUE(ssm_run_multi_ex(&ctx.blocks[0].ssm, emb160, wy_out, st_wy, 160, 2, sidxs, wy_snaps) == 0,
                    "G5 WY chunked ssm_run_multi_ex");
        setenv("QWEN4_DISABLE_WY_GDN", "1", 1);
        ASSERT_TRUE(ssm_run_multi_ex(&ctx.blocks[0].ssm, emb160, ref_out, st_ref, 160, 2, sidxs, ref_snaps) == 0,
                    "G5 serial reference ssm_run_multi_ex");
        unsetenv("QWEN4_DISABLE_WY_GDN");

        float max_d = 0.0f;
        for (size_t i = 0; i < 160u * QWEN4_N_EMBD; i++) {
            float d = fabsf(wy_out[i] - ref_out[i]);
            if (d > max_d) max_d = d;
        }
        /* `ssm_out` quantizes `core` to `Q8_0` (`int8`), so a 1e-7 FP32 boundary shift is <= 1 Q8 step (~2e-4) */
        ASSERT_TRUE(max_d < 5e-4f, "G5 WY 160-token output parity");
        const size_t slab_elems = (size_t) QWEN4_SSM_V_HEADS * QWEN4_SSM_STATE_DIM * QWEN4_SSM_STATE_DIM;
        for (size_t i = 0; i < slab_elems; i++) {
            ASSERT_TRUE(fabsf(st_wy->slabs[st_wy->active_slab][i] -
                              st_ref->slabs[st_ref->active_slab][i]) < 1e-5f,
                        "G5 WY final state parity");
            ASSERT_TRUE(fabsf(sn_wy0->owner->slabs[sn_wy0->slab_idx][i] -
                              sn_ref0->owner->slabs[sn_ref0->slab_idx][i]) < 1e-5f,
                        "G5 WY boundary snap[63] parity");
            ASSERT_TRUE(fabsf(sn_wy1->owner->slabs[sn_wy1->slab_idx][i] -
                              sn_ref1->owner->slabs[sn_ref1->slab_idx][i]) < 1e-5f,
                        "G5 WY interior snap[99] parity");
        }
        qwen4_recurrent_state_free(st_wy);
        qwen4_recurrent_state_free(st_ref);
        free(sn_wy0); free(sn_wy1); free(sn_ref0); free(sn_ref1);
        free(emb160); free(wy_out); free(ref_out);
    }

    float ple_streams[2 * QWEN4_HC_DIM];
    for (int t = 0; t < 2; t++)
        for (int s = 0; s < QWEN4_HC_STREAMS; s++)
            memcpy(ple_streams + (size_t) t * QWEN4_HC_DIM + s * QWEN4_N_EMBD,
                   emb2 + t * QWEN4_N_EMBD, QWEN4_N_EMBD * sizeof(float));
    void *ple_state = qwen4_recurrent_state_create();
    int ple_tokens[2] = {42, 43};
    ASSERT_TRUE(ple_state != NULL && ple_run(&ctx.blocks[1].ple, ple_tokens, 2, ple_state, ple_streams) == 0,
                "blk.1 PLE n-gram / dilated conv");
    for (size_t i = 0; i < 2u * QWEN4_HC_DIM; i++) ASSERT_TRUE(isfinite(ple_streams[i]), "finite PLE output");
    qwen4_recurrent_state_free(ple_state);

    void *qsa_state_b = qwen4_attention_state_create(64);
    void *qsa_state_i = qwen4_attention_state_create(64);
    float qsa_batch[2 * QWEN4_N_EMBD], qsa_inc0[QWEN4_N_EMBD], qsa_inc1[QWEN4_N_EMBD];
    ASSERT_TRUE(qsa_state_b && qsa_state_i, "allocate QSA smoke states");
    ASSERT_TRUE(attention_run(&ctx.blocks[3].qsa, emb2, qsa_batch, qsa_state_b, 0, 2) == 0,
                "blk.3 QSA batch");
    ASSERT_TRUE(attention_run(&ctx.blocks[3].qsa, emb2, qsa_inc0, qsa_state_i, 0, 1) == 0 &&
                attention_run(&ctx.blocks[3].qsa, emb2 + QWEN4_N_EMBD, qsa_inc1, qsa_state_i, 1, 1) == 0,
                "blk.3 QSA incremental");
    for (int d = 0; d < QWEN4_N_EMBD; d++) {
        ASSERT_TRUE(isfinite(qsa_batch[d]) && isfinite(qsa_batch[QWEN4_N_EMBD + d]), "finite QSA output");
        ASSERT_TRUE(fabsf(qsa_batch[d] - qsa_inc0[d]) < 2e-5f &&
                    fabsf(qsa_batch[QWEN4_N_EMBD + d] - qsa_inc1[d]) < 2e-5f,
                    "QSA batch/incremental parity");
    }
    qwen4_attention_state_free(qsa_state_b);
    qwen4_attention_state_free(qsa_state_i);

    qwen_tokenizer tokenizer;
    ASSERT_TRUE(tokenizer_init(&tokenizer, &set) == 0, "initialize Qwen4 GPT-2 tokenizer");
    const char *tok_text = "Hello, world! The <|im_start|> token says 123.'s";
    int tok_ids[512];
    size_t tok_n = 0;
    char tok_roundtrip[1024];
    size_t tok_roundtrip_n = 0;
    const int tok_ref[] = {9419, 11, 1814, 0, 561, 79790, 316, 4747, 91, 29,
                           3817, 2640, 220, 16, 17, 18, 3058, 82};
    ASSERT_TRUE(tokenizer_encode(&tokenizer, tok_text, tok_ids, 512, &tok_n) == 0 &&
                tok_n == sizeof(tok_ref) / sizeof(tok_ref[0]) &&
                memcmp(tok_ids, tok_ref, sizeof(tok_ref)) == 0,
                "token IDs match llama.cpp Qwen4 vocabulary on mixed ASCII/special prompt");
    ASSERT_TRUE(tokenizer_decode(&tokenizer, tok_ids, tok_n, tok_roundtrip, sizeof(tok_roundtrip),
                                 &tok_roundtrip_n) == 0 &&
                tok_roundtrip_n == strlen(tok_text) && memcmp(tok_roundtrip, tok_text, tok_roundtrip_n) == 0,
                "tokenizer encode/decode roundtrip");

    /* E2/E3 check: Engram cache + multi-checkpoint prefix reuse must match cold generation bit-for-bit */
    {
        qwen4_session sess;
        ASSERT_TRUE(qwen4_session_init(&sess, &ctx, NULL) == 0, "qwen4_session_init");
        qwen4_generate_params gparams;
        qwen4_generate_params_default(&gparams, tokenizer.eos_id);
        gparams.max_tokens = 6;
        gparams.enable_mtp = 0;
        gparams.enable_ngram = 1;
        gparams.use_prefix_cache = 1;

        const int p_turn1[4] = {9419, 11, 1814, 0}; /* "Hello, world!" */
        const int p_turn2[6] = {9419, 11, 1814, 0, 220, 16}; /* extends shared 4-token prefix */
        int gen_cold[6] = {0}, gen_warm1[6] = {0}, gen_warm2[8] = {0}, gen_turn2_cold[8] = {0};
        qwen4_generate_result r1, r2, r3, r4;

        ASSERT_TRUE(qwen4_session_generate(&sess, p_turn1, 4, &gparams, gen_cold, 6, NULL, NULL, &r1) == 0,
                    "session cold turn1");
        ASSERT_TRUE(r1.cached_tokens == 0 && r1.evaluated_prompt_tokens == 4, "turn1 cold counters");

        /* Repeat identical prompt -> must reuse 3/4 prompt tokens via pre-end checkpoint + hit Engram cache */
        ASSERT_TRUE(qwen4_session_generate(&sess, p_turn1, 4, &gparams, gen_warm1, 6, NULL, NULL, &r2) == 0,
                    "session warm repeat turn1");
        ASSERT_TRUE(r2.cached_tokens == 3 && r2.evaluated_prompt_tokens == 1,
                    "warm repeat reused n_prompt - 1 prefix checkpoint");
        ASSERT_TRUE(r2.engram_hits_delta > 0, "Engram n-gram cache recorded hits on warm repeat");
        ASSERT_TRUE(memcmp(gen_cold, gen_warm1, sizeof(gen_cold)) == 0,
                    "warm prefix-cached generation matches cold token IDs bit-for-bit");

        /* Branching follow-up sharing first 4 tokens -> must restore checkpoint and match cold scratch run */
        gparams.max_tokens = 8;
        ASSERT_TRUE(qwen4_session_generate(&sess, p_turn2, 6, &gparams, gen_warm2, 8, NULL, NULL, &r3) == 0,
                    "session branched turn2");
        ASSERT_TRUE(r3.cached_tokens >= 3, "branched turn2 reused shared prefix checkpoint");

        gparams.use_prefix_cache = 0;
        ASSERT_TRUE(qwen4_session_generate(&sess, p_turn2, 6, &gparams, gen_turn2_cold, 8, NULL, NULL, &r4) == 0,
                    "session uncached reference turn2");
        ASSERT_TRUE(memcmp(gen_warm2, gen_turn2_cold, sizeof(gen_warm2)) == 0,
                    "branched prefix-cached continuation matches uncached reference bit-for-bit");

#if defined(__x86_64__)
        /* The second Sigma golden detects drift even when warm and cold agree. */
        const int turn2_ref[8] = {15, 16, 15, 16, 15, 16, 15, 16};
        int matches_ref = r4.generated_tokens == 8 && !memcmp(gen_turn2_cold, turn2_ref, sizeof(turn2_ref));
        if (!matches_ref) {
            fprintf(stderr, "Hello, world! 1: generated %d, n-gram accepted %llu/%llu, IDs:",
                    r4.generated_tokens, (unsigned long long)r4.ngram_accepted,
                    (unsigned long long)r4.ngram_offered);
            for (int i = 0; i < r4.generated_tokens && i < 8; i++) fprintf(stderr, " %d", gen_turn2_cold[i]);
            fputc('\n', stderr);
        }
        ASSERT_TRUE(matches_ref, "Hello, world! 1: eight-token CIX greedy reference");
#endif

        /* [vllm#75424] Dual/multi-offset in-pass export + non-destructive sibling branching:
         *   - Prompt A (80 tokens) exports BOTH 64-token match-unit fallback (`pos=64`) AND
         *     fine-grained `pos=79` checkpoint in ONE single unsplit forward pass.
         *   - Sibling B (68 shared tokens + 12 divergent suffix tokens) hits `cached == 64`,
         *     lazily preserves A's `[64..79)` QSA KV tail without invalidating A, and matches cold B!
         *   - Replay A hits `cached == 79` (A's fine state survived B!) and matches cold A!
         *   - Replay B hits `cached == 79` and matches cold B! */
        qwen4_session_reset(&sess);
        int sib_a[80], sib_b[80];
        for (int i = 0; i < 68; i++) {
            sib_a[i] = 300 + i * 7;
            sib_b[i] = sib_a[i];
        }
        for (int i = 68; i < 80; i++) {
            sib_a[i] = 500 + i;
            sib_b[i] = 900 + i;
        }
        int out_a_cold[4] = {0}, out_b_cold[4] = {0};
        int out_a1[4] = {0}, out_b1[4] = {0}, out_a2[4] = {0}, out_b2[4] = {0};
        qwen4_generate_result ra_c, rb_c, ra1, rb1, ra2, rb2;

        gparams.max_tokens = 4;
        gparams.use_prefix_cache = 0;
        ASSERT_TRUE(qwen4_session_generate(&sess, sib_a, 80, &gparams, out_a_cold, 4, NULL, NULL, &ra_c) == 0,
                    "vllm#75424 cold A reference");
        ASSERT_TRUE(qwen4_session_generate(&sess, sib_b, 80, &gparams, out_b_cold, 4, NULL, NULL, &rb_c) == 0,
                    "vllm#75424 cold B reference");

        qwen4_session_reset(&sess);
        gparams.use_prefix_cache = 1;
        ASSERT_TRUE(qwen4_session_generate(&sess, sib_a, 80, &gparams, out_a1, 4, NULL, NULL, &ra1) == 0,
                    "vllm#75424 initial A prefill");
        ASSERT_TRUE(ra1.cached_tokens == 0 && memcmp(out_a1, out_a_cold, sizeof(out_a1)) == 0,
                    "vllm#75424 initial A bit-exact");

        ASSERT_TRUE(qwen4_session_generate(&sess, sib_b, 80, &gparams, out_b1, 4, NULL, NULL, &rb1) == 0,
                    "vllm#75424 sibling B prefill");
        ASSERT_TRUE(rb1.cached_tokens == 64 && memcmp(out_b1, out_b_cold, sizeof(out_b1)) == 0,
                    "vllm#75424 sibling B hit 64-token in-pass fallback & matched cold B bit-for-bit");

        ASSERT_TRUE(qwen4_session_generate(&sess, sib_a, 80, &gparams, out_a2, 4, NULL, NULL, &ra2) == 0,
                    "vllm#75424 replay A after sibling B");
        ASSERT_TRUE(ra2.cached_tokens == 79 && memcmp(out_a2, out_a_cold, sizeof(out_a2)) == 0,
                    "vllm#75424 replay A preserved 79-token fine hit across sibling B & matched cold A");

        ASSERT_TRUE(qwen4_session_generate(&sess, sib_b, 80, &gparams, out_b2, 4, NULL, NULL, &rb2) == 0,
                    "vllm#75424 replay B after replay A");
        ASSERT_TRUE(rb2.cached_tokens == 79 && memcmp(out_b2, out_b_cold, sizeof(out_b2)) == 0,
                    "vllm#75424 replay B preserved 79-token fine hit & matched cold B");

        /* [vllm#75697] Reasoning-aware eviction & tool-loop lineage check:
         *   - Step 1 (`WITHIN_TOOL_LOOP`, forced tool call `n_tool_call_end_ids = -1`) pins
         *     `lineage_base_slot` (`priority == 2`) and keeps tool-call output (`priority == 1`).
         *   - Step 2 (continues Step 1's `prompt + output`, ends in final answer with no tool end ID)
         *     keeps `lineage_base_slot` pinned (`priority == 2`), deprioritizes intermediate prompt,
         *     previous tool-call output, and final-answer output (`priority == 0`)! */
        qwen4_session_reset(&sess);
        gparams.reasoning_reuse     = QWEN4_REASONING_REUSE_WITHIN_TOOL_LOOP;
        gparams.n_tool_call_end_ids = -1; /* forced tool call */
        gparams.max_tokens          = 2;
        int tl_out1[2] = {0}, tl_out2[2] = {0};
        qwen4_generate_result rtl1, rtl2;
        ASSERT_TRUE(qwen4_session_generate(&sess, p_turn1, 4, &gparams, tl_out1, 2, NULL, NULL, &rtl1) == 0,
                    "vllm#75697 tool-loop step 1 (tool call)");
        int base_sl = sess.lineage_base_slot;
        int out1_sl = sess.lineage_prev_out_slot;
        ASSERT_TRUE(base_sl >= 0 && sess.ckpts[base_sl]->priority == 2,
                    "vllm#75697 tool-loop base pinned at priority 2");
        ASSERT_TRUE(out1_sl >= 0 && sess.ckpts[out1_sl]->priority == 1,
                    "vllm#75697 tool-call output kept in normal LRU");

        int tl_step2_prompt[8];
        memcpy(tl_step2_prompt, p_turn1, 4 * sizeof(int));
        tl_step2_prompt[4] = tl_out1[0];
        tl_step2_prompt[5] = tl_out1[1];
        tl_step2_prompt[6] = 220;
        tl_step2_prompt[7] = 17;
        gparams.n_tool_call_end_ids = 1;
        gparams.tool_call_end_ids[0] = 248319; /* impossible end marker -> final answer! */
        ASSERT_TRUE(qwen4_session_generate(&sess, tl_step2_prompt, 8, &gparams, tl_out2, 2, NULL, NULL, &rtl2) == 0,
                    "vllm#75697 tool-loop step 2 (final answer)");
        int out2_sl = sess.lineage_prev_out_slot;
        ASSERT_TRUE(rtl2.cached_tokens == 5,
                    "vllm#75697 tool-loop step 2 resumed directly from step 1 tool-call output state");
        ASSERT_TRUE(sess.lineage_base_slot == base_sl && sess.ckpts[base_sl]->priority == 2,
                    "vllm#75697 tool-loop base remained pinned across final answer");
        ASSERT_TRUE(sess.ckpts[out1_sl]->priority == 0 && out2_sl >= 0 && sess.ckpts[out2_sl]->priority == 0,
                    "vllm#75697 final answer deprioritized both tool-loop output states");

        qwen4_session_cleanup(&sess);
    }

    tokenizer_cleanup(&tokenizer);

    forward_pass_cleanup(&ctx);
    gguf_set_close(&set);
    return 0;
}

static int test_e2_e3_ngram_and_adaptive(void) {
    /* Ranked vs unranked n-gram: older match has longer backwards context (14 tokens) than
     * newest match (only 6 tokens), so `rank=1` picks the older continuation while `rank=0`
     * picks the newest continuation. */
    int hist[64];
    for (int i = 0; i < 64; i++) hist[i] = 1000 + i;
    /* Older block at [4..17]: prefix 10..17 + 6-gram [1,2,3,4,5,6] followed by [90,91,92,93,94,95,96,97] */
    for (int i = 0; i < 8; i++) hist[2 + i] = 10 + i;
    const int pat[6] = {1, 2, 3, 4, 5, 6};
    memcpy(hist + 10, pat, sizeof(pat));
    for (int i = 0; i < 8; i++) hist[16 + i] = 90 + i;

    /* Newer block at [34..39]: different prefix + same 6-gram [1,2,3,4,5,6] followed by [70..77] */
    hist[32] = 555; hist[33] = 556;
    memcpy(hist + 34, pat, sizeof(pat));
    for (int i = 0; i < 8; i++) hist[40 + i] = 70 + i;

    /* Current tail at [51..63]: matches older prefix 10..17 + [1,2,3,4,5], with sampled = 6 */
    for (int i = 0; i < 8; i++) hist[51 + i] = 10 + i;
    for (int i = 0; i < 5; i++) hist[59 + i] = pat[i];

    int draft_unranked[16] = {0}, draft_ranked[16] = {0};
    int matched = 0;
    size_t n_un = qwen4_ngram_simple_draft(6, 8, hist, 64, 6, draft_unranked, &matched, 0);
    ASSERT_TRUE(n_un == 8 && draft_unranked[0] == 70, "unranked picks newest 6-gram match");

    size_t n_rk = qwen4_ngram_simple_draft(6, 8, hist, 64, 6, draft_ranked, &matched, 1);
    ASSERT_TRUE(n_rk == 8 && draft_ranked[0] == 90 && matched >= 14,
                "ranked picks older match with deeper backwards context");

    /* Adaptive controller ladder: 8 -> 12 -> 31 -> fallback on <50% acceptance */
    qwen4_ngram_config cfg;
    qwen4_ngram_config_default(&cfg);
    qwen4_ngram_adaptive_state st;
    qwen4_ngram_adaptive_reset(&st);
    ASSERT_TRUE(st.level == 0 && !st.fallback, "adaptive starts at width 8");
    qwen4_ngram_observe(&cfg, &st, 8, 8, 1000);
    ASSERT_TRUE(st.level == 1, "full 8-token accept promotes to 12");
    qwen4_ngram_observe(&cfg, &st, 12, 12, 1200);
    ASSERT_TRUE(st.level == 2, "full 12-token accept promotes to 31");
    /* Cost backoff: if 31-token verify rate is < 0.97 of 12-token rate, step back down */
    qwen4_ngram_observe(&cfg, &st, 31, 31, 10000);
    ASSERT_TRUE(st.level == 1, "slower verify rate backs off from 31 to 12");
    /* Rejecting >50% triggers 1-round fallback to MTP */
    qwen4_ngram_observe(&cfg, &st, 12, 2, 2000);
    ASSERT_TRUE(st.level == 0 && st.fallback == 1, "<50% accept triggers MTP fallback");
    int dummy_out[128];
    ASSERT_TRUE(qwen4_ngram_propose(&cfg, &st, hist, 64, 6, 32, dummy_out) == 0 && st.fallback == 0,
                "fallback yields one round to MTP then clears");

    /* Dynamic host topology & RAM budget sanity checks (`src/hw_caps.h`) */
    int perf_cpus[QWEN4_MAX_DETECTED_CPUS];
    int total_allowed = 0;
    int n_perf = qwen4_detect_perf_cpus(perf_cpus, QWEN4_MAX_DETECTED_CPUS, &total_allowed);
    ASSERT_TRUE(n_perf >= 1 && n_perf <= total_allowed,
                "dynamic CPU topology detector discovers >=1 valid performance CPUs");
    size_t dyn_cache = qwen4_default_cache_bytes();
    ASSERT_TRUE(dyn_cache >= (256ULL * 1024ULL * 1024ULL) &&
                qwen4_default_cache_slots(dyn_cache) >= 1024u,
                "dynamic RAM expert-cache budget scales within safe bounds");

    /* 3D IMRoPE & Qwen3-VL smart_resize invariants (`src/vision.h`, `src/layers.h`) */
    {
        int rw = 0, rh = 0;
        qwen4_vision_smart_resize(1920, 1080, 32, 65536, 524288, &rw, &rh);
        ASSERT_TRUE((rw % 32) == 0 && (rh % 32) == 0 &&
                    (int64_t) rw * (int64_t) rh <= 524288LL &&
                    (int64_t) rw * (int64_t) rh >= 65536LL,
                    "smart_resize aligns 1920x1080 to 32-pixel spatial-merge grid within pixel cap");
        qwen4_vision_smart_resize(1, 16384, 32, 65536, 524288, &rw, &rh);
        ASSERT_TRUE(rw >= 32 && rh >= 32 && (int64_t)rw * rh <= 524288,
                    "minimum grid width must not exceed the vision pixel budget");
        qwen4_attention_state *ast = (qwen4_attention_state *) qwen4_attention_state_create(128);
        ASSERT_TRUE(ast != NULL, "create 128-slot attention state for IMRoPE check");
        ASSERT_TRUE(qwen4_attention_set_mrope_span(ast, 5, 4, 3) == 0, "set 4x3 IMRoPE span at kv=5");
        ASSERT_TRUE(ast->mrope_end == 17u && ast->rope_delta == (4 - 12),
                    "4x3 image advances KV by 12 and 1D RoPE by max(4,3)=4 (delta=-8)");
        ASSERT_TRUE(ast->mrope_pos[5 * 3 + 0] == 5 &&
                    ast->mrope_pos[5 * 3 + 1] == 5 &&
                    ast->mrope_pos[5 * 3 + 2] == 5,
                    "top-left visual token gets (5,5,5)");
        ASSERT_TRUE(ast->mrope_pos[16 * 3 + 0] == 5 &&
                    ast->mrope_pos[16 * 3 + 1] == 7 &&
                    ast->mrope_pos[16 * 3 + 2] == 8,
                    "bottom-right visual token (y=2,x=3) gets (5,7,8)");
        qwen4_attention_clear_mrope_from(ast, 5);
        ASSERT_TRUE(ast->mrope_end == 5u && ast->rope_delta == 0,
                    "clearing IMRoPE at image start restores 0 delta");
        qwen4_attention_state_free(ast);
    }

    /* Anti-loop mitigations: dual EOS, repeat/frequency/presence, DRY, and <think> circuit-breaker */
    {
        qwen4_generate_params gp;
        qwen4_generate_params_default(&gp, 248046);
        ASSERT_TRUE(gp.eos_id == 248046 && gp.eos_id_alt == 248044,
                    "default params pair <|im_end|> (248046) with <|endoftext|> (248044)");
        ASSERT_TRUE(qwen4_params_has_penalties(&gp) == 0,
                    "default params keep zero penalties for fast greedy path");

        float logits[128];
        for (int i = 0; i < 128; i++) logits[i] = 4.0f;
        logits[12] = -2.0f;
        gp.repeat_penalty = 2.0f;
        gp.presence_penalty = 1.5f;
        gp.frequency_penalty = 0.25f;
        gp.penalty_last_n = 16;
        gp.eos_id = 90;
        gp.eos_id_alt = 91;
        gp.think_end_id = 92;
        gp.tool_call_end_ids[0] = 93;
        gp.n_tool_call_end_ids = 1;
        gp.dry_multiplier = 0.8f;
        gp.dry_base = 1.75f;
        gp.dry_allowed_length = 2;
        gp.dry_penalty_last_n = 64;
        ASSERT_TRUE(qwen4_params_has_penalties(&gp) == 1, "active penalties detected");

        /* History: [10, 20, 30, 40, 12, 90, 91, 92, 93, 10, 20, 30] -> suffix [10,20,30] (len=3) precedes 40! */
        const int hist[12] = { 10, 20, 30, 40, 12, 90, 91, 92, 93, 10, 20, 30 };
        qwen4_apply_sampling_penalties(logits, 128, hist, 12, &gp);
        /* Token 90..93 are protected exit tokens -> untouched at 4.0f */
        ASSERT_TRUE(logits[90] == 4.0f && logits[91] == 4.0f &&
                    logits[92] == 4.0f && logits[93] == 4.0f,
                    "EOS, </think>, and </tool_call> are never suppressed by penalties or DRY");
        /* Token 12 appeared once with negative logit -2.0: (-2.0 * 2.0) - (0.25 + 1.5) = -5.75 */
        ASSERT_TRUE(fabsf(logits[12] - (-5.75f)) < 1e-5f,
                    "negative logit multiplied by repeat_penalty then subtracted by freq+pres");
        /* Token 40 appeared once (4.0 / 2.0 - 1.75 = 0.25) AND follows len=3 DRY match (-0.8 * 1.75^1 = -1.40) -> -1.15 */
        ASSERT_TRUE(fabsf(logits[40] - (-1.15f)) < 1e-5f,
                    "DRY exponential tail penalty subtracts mult * base^(L - allowed)");

        int non_loop[80];
        for (int i = 0; i < 80; i++) non_loop[i] = i * 3 + 1;
        ASSERT_TRUE(qwen4_detect_token_loop(non_loop, 80) == 0,
                    "distinct reasoning trace does not trigger loop detector");

        int exact_cycle[30];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 10; k++) exact_cycle[r * 10 + k] = 100 + k;
        ASSERT_TRUE(qwen4_detect_token_loop(exact_cycle, 30) == 1,
                    "3x 10-token exact phrase cycle triggers <think> circuit-breaker");

        int churn_seq[80];
        for (int i = 0; i < 80; i++) churn_seq[i] = 500 + i;
        const int anchor[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        memcpy(churn_seq +  4, anchor, sizeof(anchor));
        memcpy(churn_seq + 22, anchor, sizeof(anchor));
        memcpy(churn_seq + 47, anchor, sizeof(anchor));
        memcpy(churn_seq + 72, anchor, sizeof(anchor));
        ASSERT_TRUE(qwen4_detect_token_loop(churn_seq, 80) == 0,
                    "four headings with distinct content must not end reasoning");

        int wide_cycle[600];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 200; k++) wide_cycle[r * 200 + k] = 1000 + k;
        ASSERT_TRUE(qwen4_detect_token_loop(wide_cycle, 600) == 1,
                    "3x 200-token paragraph/tool-call cycle triggers P<=384 loop detector");

        /* A successful tool step must not create artificial DRY matches at the join. */
        const int saved[] = {10, 20, 30, 40, 50, 90, 91, 92, 93};
        gp.same_turn_tokens = saved;
        gp.n_same_turn_tokens = sizeof(saved) / sizeof(saved[0]);
        for (int i = 0; i < 128; i++) logits[i] = 4.0f;
        qwen4_apply_sampling_penalties(logits, 128, NULL, 0, &gp);
        ASSERT_TRUE(logits[50] == 0.25f && logits[90] == 4 && logits[93] == 4,
                    "same-turn frequency penalties apply immediately but spare exits");
        gp.penalty_last_n = 0;
        for (int i = 0; i < 128; i++) logits[i] = 4.0f;
        qwen4_apply_sampling_penalties(logits, 128, saved, 3, &gp);
        ASSERT_TRUE(logits[40] == 4, "three-token tool prefix remains free");
        qwen4_apply_sampling_penalties(logits, 128, saved, 4, &gp);
        ASSERT_TRUE(fabsf(logits[50] - 3.2f) < 1e-5f, "four-token same-turn DRY threshold");
        const int join[] = {30, 40, 50, 90, 91, 92, 93};
        qwen4_apply_sampling_penalties(logits, 128, join, 7, &gp);
        ASSERT_TRUE(logits[30] == 4, "no invented transition from prior step to current token");
        int long_history[2100];
        for (int i = 0; i < 2100; i++) long_history[i] = -1;
        long_history[2000] = long_history[2098] = 60;
        long_history[2001] = long_history[2099] = 61;
        long_history[2002] = 62;
        long_history[1999] = 7; /* Only the final two tokens match. */
        gp.dry_penalty_last_n = 2048;
        qwen4_apply_sampling_penalties(logits, 128, long_history, 2100, &gp);
        ASSERT_TRUE(fabsf(logits[62] - 3.2f) < 1e-5f, "long replies retain normal DRY threshold");

        /* Cross-turn `prior_assistant_tokens` DRY: leaves `<40`-token `<function=edit>...` schema
         * wrapper untouched so JSON/XML parameter names never mutate, then heavily penalises
         * repeating `>=40`-token `oldText` bodies (or `>=34` tokens on `>=2` prior hits)! */
        int pa_single[56];
        for (int i = 0; i < 56; i++) pa_single[i] = 10 + i;
        qwen4_generate_params gp_pa;
        qwen4_generate_params_default(&gp_pa, 90);
        gp_pa.dry_multiplier = 0.8f;
        gp_pa.dry_base = 1.75f;
        gp_pa.prior_assistant_tokens = pa_single;
        gp_pa.n_prior_assistant_tokens = 56;

        float lg_pa[128];
        for (int i = 0; i < 128; i++) lg_pa[i] = 4.0f;
        qwen4_apply_sampling_penalties(lg_pa, 128, pa_single, 32, &gp_pa);
        ASSERT_TRUE(lg_pa[42] == 4.0f,
                    "single prior assistant occurrence leaves <40-token tool schema wrapper unpenalised");

        for (int i = 0; i < 128; i++) lg_pa[i] = 4.0f;
        qwen4_apply_sampling_penalties(lg_pa, 128, pa_single, 45, &gp_pa);
        ASSERT_TRUE(lg_pa[55] < 0.0f,
                    "single prior assistant occurrence heavily penalises >=40-token repeated oldText");

        int pa_double[112];
        memcpy(pa_double, pa_single, sizeof(pa_single));
        memcpy(pa_double + 56, pa_single, sizeof(pa_single));
        gp_pa.prior_assistant_tokens = pa_double;
        gp_pa.n_prior_assistant_tokens = 112;
        for (int i = 0; i < 128; i++) lg_pa[i] = 4.0f;
        qwen4_apply_sampling_penalties(lg_pa, 128, pa_single, 38, &gp_pa);
        ASSERT_TRUE(lg_pa[48] < 0.0f,
                    ">=2 prior assistant occurrences penalise >=34-token repeated tool arguments");
    }
    return 0;
}

static int stream_accum_cb(const char *chunk, size_t len, void *user) {
    (void) chunk;
    size_t *tot = (size_t *) user;
    *tot += len;
    return 0;
}

static int test_f1_agent_tools_sandbox(void) {
    const char *run_dir = getenv("QWEN4_RUN_DIR");
    if (!run_dir || !run_dir[0]) run_dir = getenv("TMPDIR");
    ASSERT_TRUE(run_dir && run_dir[0], "QWEN4_RUN_DIR or TMPDIR set for sandbox test");

    /* 1. Reject unsafe top-level roots */
    qwen4_agent_sandbox bad_sb;
    ASSERT_TRUE(qwen4_agent_sandbox_init(&bad_sb, "/") != 0, "reject '/' as write sandbox");
    ASSERT_TRUE(qwen4_agent_sandbox_init(&bad_sb, "/etc") != 0, "reject '/etc' as write sandbox");

    /* 2. Initialize isolated sandbox + sibling outside fixture inside QWEN4_RUN_DIR */
    char base_tpl[PATH_MAX];
    snprintf(base_tpl, sizeof(base_tpl), "%s/agent-ut-XXXXXX", run_dir);
    ASSERT_TRUE(mkdtemp(base_tpl) != NULL, "mkdtemp inside QWEN4_RUN_DIR");

    char sb_dir[PATH_MAX + 32], outside_dir[PATH_MAX + 32], outside_file[PATH_MAX + 64];
    snprintf(sb_dir, sizeof(sb_dir), "%s/sandbox", base_tpl);
    snprintf(outside_dir, sizeof(outside_dir), "%s/outside", base_tpl);
    snprintf(outside_file, sizeof(outside_file), "%s/outside/secret.txt", base_tpl);
    ASSERT_TRUE(mkdir(outside_dir, 0755) == 0, "mkdir outside_dir");
    {
        FILE *fp = fopen(outside_file, "wb");
        ASSERT_TRUE(fp != NULL, "create outside_file");
        fputs("DO_NOT_TOUCH\n", fp);
        fclose(fp);
    }

    qwen4_agent_sandbox sb;
    ASSERT_TRUE(qwen4_agent_sandbox_init(&sb, sb_dir) == 0, "init sandbox");

    char *list_json = qwen4_agent_tools_list_json();
    ASSERT_TRUE(list_json != NULL &&
                strstr(list_json, "\"tool\":\"bash\"") &&
                strstr(list_json, "\"tool\":\"read\"") &&
                strstr(list_json, "\"tool\":\"write\"") &&
                strstr(list_json, "\"tool\":\"edit\""),
                "GET /tools JSON exposes bash, read, write, edit");
    free(list_json);

    /* 3. Write + Read pagination + Edit with +/- diff summary */
    const char *src_code =
        "#include <stdio.h>\n"
        "\n"
        "int add(int a, int b) {\n"
        "    return a + b;\n"
        "}\n"
        "\n"
        "int main(void) {\n"
        "    printf(\"%d\\n\", add(1, 2));\n"
        "    return 0;\n"
        "}\n";
    qwen4_agent_call wcall = { .path = "src/demo.c", .content = src_code };
    char *wres = qwen4_agent_exec_write(&sb, &wcall);
    ASSERT_TRUE(wres && strstr(wres, "\"plain_text_response\"") &&
                strstr(wres, "10 lines) to src/demo.c"),
                "write creates nested parent dirs and reports byte/line summary");
    free(wres);

    qwen4_agent_call rcall = { .path = "src/demo.c", .offset = 3, .limit = 3 };
    char *rres = qwen4_agent_exec_read(&sb, &rcall);
    ASSERT_TRUE(rres && strstr(rres, "int add(int a, int b)") &&
                strstr(rres, "[5 more lines in file. Use offset=6 to continue.]"),
                "read supports 1-based offset/limit pagination footer");
    free(rres);

    /* Disjoint 2-hunk edit -> line-numbered +/- diff summary */
    qwen4_agent_edit_op edits_ok[2] = {
        { .old_text = "    return a + b;",
          .new_text = "    int sum = a + b;\n    return sum;" },
        { .old_text = "    printf(\"%d\\n\", add(1, 2));",
          .new_text = "    printf(\"sum=%d\\n\", add(20, 22));" },
    };
    char *eres = qwen4_agent_exec_edit(&sb, NULL, "src/demo.c", edits_ok, 2);
    ASSERT_TRUE(eres && strstr(eres, "Successfully replaced 2 block(s) in src/demo.c (+3 -2 lines).") &&
                strstr(eres, "-    4     return a + b;") &&
                strstr(eres, "+    4     int sum = a + b;") &&
                strstr(eres, "+    5     return sum;") &&
                strstr(eres, "-    8     printf(") &&
                strstr(eres, "+    9     printf("),
                "edit returns PiClaw-style line-numbered +/- diff summary");
    free(eres);

    /* Reject overlapping edits and non-unique oldText */
    qwen4_agent_edit_op edits_overlap[2] = {
        { .old_text = "int sum = a + b;\n    return sum;", .new_text = "return a + b;" },
        { .old_text = "return sum;\n}", .new_text = "return 0;\n}" },
    };
    char *eov = qwen4_agent_exec_edit(&sb, NULL, "src/demo.c", edits_overlap, 2);
    ASSERT_TRUE(eov && strstr(eov, "\"error\"") && strstr(eov, "overlap"),
                "edit rejects overlapping hunks");
    free(eov);

    qwen4_agent_edit_op edits_dup[1] = {
        { .old_text = "return", .new_text = "return /*dup*/" },
    };
    char *edup = qwen4_agent_exec_edit(&sb, NULL, "src/demo.c", edits_dup, 1);
    ASSERT_TRUE(edup && strstr(edup, "\"error\"") && strstr(edup, "must be unique"),
                "edit rejects non-unique oldText");
    free(edup);

    /* 4. Path traversal (`..`) and symlink escape (`O_NOFOLLOW`) must fail closed */
    qwen4_agent_call wtrav = { .path = "../outside/secret.txt", .content = "PWNED\n" };
    char *tres = qwen4_agent_exec_write(&sb, &wtrav);
    ASSERT_TRUE(tres && strstr(tres, "\"error\"") && strstr(tres, "write sandbox violation"),
                "write blocks ../ traversal outside sandbox");
    free(tres);

    char sym_file[PATH_MAX + 32], sym_dir[PATH_MAX + 32];
    snprintf(sym_file, sizeof(sym_file), "%s/link_file.txt", sb.root);
    snprintf(sym_dir,  sizeof(sym_dir),  "%s/link_dir", sb.root);
    ASSERT_TRUE(symlink(outside_file, sym_file) == 0, "create file symlink inside sandbox");
    ASSERT_TRUE(symlink(outside_dir,  sym_dir)  == 0, "create dir symlink inside sandbox");

    qwen4_agent_call wsym1 = { .path = "link_file.txt", .content = "PWNED\n" };
    char *sres1 = qwen4_agent_exec_write(&sb, &wsym1);
    ASSERT_TRUE(sres1 && strstr(sres1, "\"error\"") && strstr(sres1, "symlink"),
                "write blocks leaf symlink escape");
    free(sres1);

    qwen4_agent_call wsym2 = { .path = "link_dir/escaped.txt", .content = "PWNED\n" };
    char *sres2 = qwen4_agent_exec_write(&sb, &wsym2);
    ASSERT_TRUE(sres2 && strstr(sres2, "\"error\"") && strstr(sres2, "write sandbox violation"),
                "write blocks intermediate directory symlink escape");
    free(sres2);

    qwen4_agent_edit_op esym_op[1] = { { .old_text = "DO_NOT_TOUCH", .new_text = "PWNED" } };
    char *sres3 = qwen4_agent_exec_edit(&sb, NULL, "link_file.txt", esym_op, 1);
    ASSERT_TRUE(sres3 && strstr(sres3, "\"error\""), "edit blocks symlink escape");
    free(sres3);

    /* 5. Bash tool: in-sandbox write + here-doc + /dev/null allowed, outside write Landlock-blocked */
    size_t streamed = 0;
    qwen4_agent_call b_ok = {
        .command = "cat <<'EOF' > hello_sh.txt 2>/dev/null\nsandboxed-ok\nEOF\ncat hello_sh.txt",
        .timeout_sec = 10,
    };
    qwen4_agent_sandbox unavailable = sb;
    unavailable.landlock_abi = 2;
    char *blocked = qwen4_agent_exec_bash(&unavailable, &b_ok, NULL, NULL, NULL, NULL);
    ASSERT_TRUE(blocked && strstr(blocked, "requires Landlock"), "refuse shell without truncate isolation");
    free(blocked);
    if (sb.landlock_abi >= 3) {
        char *bres_ok = qwen4_agent_exec_bash(&sb, &b_ok, stream_accum_cb, NULL, &streamed, NULL);
        ASSERT_TRUE(bres_ok && strstr(bres_ok, "sandboxed-ok") && streamed >= 12u,
                    "bash allows in-sandbox writes, here-docs ($TMPDIR), /dev/null, and streaming");
        free(bres_ok);

        {
            char cmd_escape[PATH_MAX + 128];
            snprintf(cmd_escape, sizeof(cmd_escape), "echo PWNED > '%s'", outside_file);
            qwen4_agent_call b_esc = { .command = cmd_escape, .timeout_sec = 10 };
            char *bres_esc = qwen4_agent_exec_bash(&sb, &b_esc, NULL, NULL, NULL, NULL);
            ASSERT_TRUE(bres_esc && strstr(bres_esc, "Command exited with code"),
                        "Landlock kernel-blocks bash redirection outside sandbox");
            free(bres_esc);
        }

    }

    /* Verify outside_file is still 100% intact ("DO_NOT_TOUCH\n") */
    {
        char check_buf[64] = {0};
        FILE *fp = fopen(outside_file, "rb");
        ASSERT_TRUE(fp != NULL, "reopen outside_file");
        size_t nr = fread(check_buf, 1, sizeof(check_buf) - 1u, fp);
        fclose(fp);
        ASSERT_TRUE(nr == 13u && strcmp(check_buf, "DO_NOT_TOUCH\n") == 0,
                    "outside_file remained untouched across all escape attempts");
    }

    /* 6. Bash timeout kills runaway process group cleanly */
    if (sb.landlock_abi >= 3) {
        qwen4_agent_call b_to = { .command = "sleep 15", .timeout_sec = 1 };
        char *bres_to = qwen4_agent_exec_bash(&sb, &b_to, NULL, NULL, NULL, NULL);
        ASSERT_TRUE(bres_to && strstr(bres_to, "Command timed out after 1s"),
                    "bash timeout terminates process group cleanly");
        free(bres_to);
        b_to.command = "exec 1>&- 2>&-; sleep 3";
        bres_to = qwen4_agent_exec_bash(&sb, &b_to, NULL, NULL, NULL, NULL);
        ASSERT_TRUE(bres_to && strstr(bres_to, "Command timed out after 1s"),
                    "closing stdout and stderr must not disable the timeout");
        free(bres_to);

        /* Inherited SIG_IGN on SIGPIPE in the parent must not break child pipelines */
        void (*prev_pipe)(int) = signal(SIGPIPE, SIG_IGN);
        qwen4_agent_call b_pipe = { .command = "yes pipe-ok | head -n 1; (sleep 10 >/dev/null 2>&1 &)", .timeout_sec = 2 };
        char *bres_pipe = qwen4_agent_exec_bash(&sb, &b_pipe, NULL, NULL, NULL, NULL);
        signal(SIGPIPE, prev_pipe);
        ASSERT_TRUE(bres_pipe && strstr(bres_pipe, "pipe-ok") && !strstr(bres_pipe, "timed out"),
                    "child resets SIGPIPE to SIG_DFL and reaps backgrounded grandchildren");
        free(bres_pipe);
    }

    /* Clean up scratch directory */
    char rm_cmd[PATH_MAX + 32];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", base_tpl);
    int sys_rc = system(rm_cmd);
    (void) sys_rc;
    return 0;
}

int main(int argc, char **argv) {
    qwen4_setup_omp_topology(argv, "300000");
    (void) qwen4_pin_perf_cpus();
    printf("[check_cpu] Running offline unit checks (no /dev/aipu access)...\n");
    cix_route_policy policy = {0};
    ASSERT_TRUE(cix_route_share(&policy) == 24, "route seed");
    for (int i = 0; i < 50; ++i) cix_route_observe(&policy, 1000, 240, 10, 40);
    ASSERT_TRUE(cix_route_share(&policy) == 16, "slow device floor");
    for (int i = 0; i < 50; ++i) cix_route_observe(&policy, 1000, 20, 40, 10);
    ASSERT_TRUE(cix_route_share(&policy) == 16, "residency-limited samples do not grow budget");
    for (int i = 0; i < 50; ++i) cix_route_observe(&policy, 1000, 400, 40, 10);
    ASSERT_TRUE(cix_route_share(&policy) == 40, "slow CPU ceiling");
    alarm(30); /* Bound EINTR watchdog, gated mock and worker-join regressions. */
    if (test_a1_ownership() != 0) return 1;
    printf("  PASS [A1] mocked driver ownership, unwind, quarantine & timeout pinning\n");
    if (test_invalidate_failure() != 0) return 1;
    printf("  PASS [A1] invalidate failure quarantines retired device\n");
    if (test_async_worker() != 0) return 1;
    alarm(0);
    printf("  PASS [A1] mock async slot ownership during preparation, dispatch, and unread completion\n");

    if (test_a3_plan() != 0) return 1;
    printf("  PASS [A3] 13-task q4m down parameter plan & bounds validation\n");

    if (test_b1_negative_gguf() != 0) return 1;
    printf("  PASS [B1] negative GGUF/version/span checks\n");

    if (test_b2_numerics() != 0) return 1;
    printf("  PASS [B2] Q8_0 subnormal/NaN, Q8_0 matmul, IQ4_NL & stride checks\n");

    if (test_c2_c3_router_and_cache() != 0) return 1;
    printf("  PASS [C2/C3] top-8 router & bounded pinned expert cache checks\n");

    if (test_e2_e3_ngram_and_adaptive() != 0) return 1;
    printf("  PASS [E2/E3] ranked n-gram span selection, adaptive ladder & MTP fallback\n");

    if (test_f1_agent_tools_sandbox() != 0) return 1;
    printf("  PASS [F1] --agent bash/read/write/edit diff summaries, O_NOFOLLOW & Landlock write sandbox\n");

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--shards") == 0) {
            if (i + 3 >= argc) {
                fprintf(stderr, "usage: %s [--shards <shard1.gguf> <shard2.gguf> <shard3.gguf>]\n", argv[0]);
                return 2;
            }
            const char *paths[3] = { argv[i + 1], argv[i + 2], argv[i + 3] };
            printf("[check_cpu] Running 3-shard offline checkpoint checks...\n");
            if (test_shards(paths) != 0) return 1;
            printf("  PASS [B1/C1/C2/C3] 882-tensor bind, token 42 stride, HC & cold/warm MoE\n");
            i += 3;
        }
    }

    /* D2 golden coverage is embedded in test_shards: tokenizer IDs, block-0 HC/GDN,
     * block-1 PLE, block-3 QSA, MoE output, 248320 logits, and 8-token greedy parity. */
    printf("[check_cpu] ALL OFFLINE CHECKS PASSED\n");
    return 0;
}
