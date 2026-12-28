/* Exercise the exact submission policy without creating any Vulkan objects. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <vulkan/vulkan.h>
static VkResult submit_result, wait_result;
static unsigned submits, waits;
static VkResult mock_submit(VkQueue queue, uint32_t count, const VkSubmitInfo *info, VkFence fence) {
    (void)queue; (void)count; (void)info; (void)fence;
    submits++;
    return submit_result;
}
static VkResult mock_wait(VkDevice device, uint32_t count, const VkFence *fence, VkBool32 all, uint64_t timeout) {
    (void)device; (void)count; (void)fence; (void)all; (void)timeout;
    waits++;
    return wait_result;
}
static VkResult query_create_result, query_read_result;
static unsigned query_creates, query_reads, query_bad_args;
static uint64_t query_ticks[2];
static VkQueryPool query_handle = (VkQueryPool)(uintptr_t)0x1234;
static VkResult mock_create_query(VkDevice device, const VkQueryPoolCreateInfo *info,
                                  const VkAllocationCallbacks *allocator, VkQueryPool *pool) {
    (void)device;
    ++query_creates;
    if (!info || info->sType != VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO ||
        info->queryType != VK_QUERY_TYPE_TIMESTAMP || info->queryCount != 2 || allocator || !pool)
        ++query_bad_args;
    /* Vulkan may write a non-null garbage handle even on failure. */
    *pool = query_handle;
    return query_create_result;
}
static VkResult mock_read_query(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count,
                                size_t size, void *data, VkDeviceSize stride, VkQueryResultFlags flags) {
    (void)device;
    ++query_reads;
    if (pool != query_handle || first != 0 || count != 2 || size != sizeof(query_ticks) ||
        !data || stride != sizeof(query_ticks[0]) || flags != VK_QUERY_RESULT_64_BIT)
        ++query_bad_args;
    if (query_read_result == VK_SUCCESS) {
        uint64_t *ticks = data;
        ticks[0] = query_ticks[0]; ticks[1] = query_ticks[1];
    }
    return query_read_result;
}
#define vkQueueSubmit mock_submit
#define vkWaitForFences mock_wait
#define vkCreateQueryPool mock_create_query
#define vkGetQueryPoolResults mock_read_query
#include "xe_backend.c"

static int check_timestamps(void) {
    qwen4_xe_ctx ctx = { .timestamp_bits = 8 };
    double ms;
    query_creates = query_reads = query_bad_args = 0;
    query_create_result = VK_SUCCESS;
    if (xe_timestamps_ensure(&ctx) != VK_SUCCESS || ctx.moe_timestamps != query_handle ||
        ctx.quarantined || query_creates != 1) goto fail;
    /* Existing pool must be reused, without creating another object. */
    if (xe_timestamps_ensure(&ctx) != VK_SUCCESS || query_creates != 1) goto fail;
    ctx = (qwen4_xe_ctx){ .timestamp_bits = 8 };
    query_create_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    if (xe_timestamps_ensure(&ctx) != VK_ERROR_OUT_OF_HOST_MEMORY ||
        ctx.moe_timestamps != VK_NULL_HANDLE || ctx.quarantined || query_creates != 2) goto fail;
    query_create_result = VK_ERROR_DEVICE_LOST;
    if (xe_timestamps_ensure(&ctx) != VK_ERROR_DEVICE_LOST ||
        ctx.moe_timestamps != VK_NULL_HANDLE || !ctx.quarantined || ctx.unresolved || query_creates != 3) goto fail;

    ctx = (qwen4_xe_ctx){ .timestamp_bits = 8, .moe_timestamps = query_handle };
    ctx.limits.timestampPeriod = 1000000.0f;
    query_read_result = VK_ERROR_OUT_OF_HOST_MEMORY;
    ms = 123;
    if (xe_timestamps_read(&ctx, &ms) != VK_ERROR_OUT_OF_HOST_MEMORY || ms != -1.0 ||
        ctx.quarantined || ctx.unresolved || query_reads != 1) goto fail;
    query_read_result = VK_ERROR_DEVICE_LOST;
    ms = 123;
    if (xe_timestamps_read(&ctx, &ms) != VK_ERROR_DEVICE_LOST || ms != -1.0 ||
        !ctx.quarantined || ctx.unresolved || query_reads != 2) goto fail;
    ctx.quarantined = 0;
    query_read_result = VK_SUCCESS;
    query_ticks[0] = 10; query_ticks[1] = 15;
    if (xe_timestamps_read(&ctx, &ms) != VK_SUCCESS || ms != 5.0 || ctx.quarantined) goto fail;
    query_ticks[0] = 250; query_ticks[1] = 5;
    if (xe_timestamps_read(&ctx, &ms) != VK_SUCCESS || ms != 11.0 || ctx.quarantined) goto fail;
    ctx.timestamp_bits = 64;
    query_ticks[0] = UINT64_MAX - 2; query_ticks[1] = 3;
    if (xe_timestamps_read(&ctx, &ms) != VK_SUCCESS || ms != 6.0 || ctx.quarantined ||
        query_reads != 5 || query_bad_args) goto fail;
    return 0;
fail:
    fprintf(stderr, "FAIL Xe timestamp mocks: creates=%u reads=%u bad_args=%u\n",
            query_creates, query_reads, query_bad_args);
    return 1;
}

int main(void) {
    if (check_timestamps()) return 1;
    const struct { VkResult submit, wait; int quarantine; unsigned nwait; } cases[] = {
        {VK_SUCCESS, VK_SUCCESS, 0, 1},
        {VK_ERROR_OUT_OF_HOST_MEMORY, VK_SUCCESS, 0, 0},
        {VK_SUCCESS, VK_TIMEOUT, 1, 1},
        {VK_SUCCESS, VK_ERROR_DEVICE_LOST, 1, 1},
        {VK_ERROR_DEVICE_LOST, VK_SUCCESS, 1, 0},
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); i++) {
        qwen4_xe_ctx ctx = {0};
        xe_mapping map = {0}, other = {0};
        xe_mapping *maps[] = {&map, &other, &other};
        const VkSubmitInfo info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit_result = cases[i].submit;
        wait_result = cases[i].wait;
        submits = waits = 0;
        VkResult rc = xe_submit(&ctx, maps, 3, &info, VK_NULL_HANDLE);
        VkResult expected = submit_result == VK_SUCCESS ? wait_result : submit_result;
        if (rc != expected || submits != 1 || waits != cases[i].nwait ||
            ctx.quarantined != cases[i].quarantine || ctx.unresolved != ctx.quarantined ||
            map.retained != ctx.quarantined || other.retained != ctx.quarantined) {
            fprintf(stderr, "FAIL Xe submission policy case %zu\n", i);
            return 1;
        }
        if (ctx.quarantined) {
            g_xe_enabled = g_xe_init_attempted = 1;
            g_xe = &ctx;
            map.base = &ctx;
            map.bytes = 256u * 544u;
            g_mappings = &map;
            float out;
            int skip = qwen4_xe_global_q8_0_prequant((const uint8_t *)&ctx, map.base, &out, 1, 256, 512);
            if (skip != 1 || submits != 1) return 1;
            g_mappings = NULL;
            g_xe = NULL;
        }
    }
    static qwen4_xe_ctx ctx = {.requires_shared_reflink = 1};
    static xe_mapping read_only = {.base = &ctx, .bytes = 256u * 544u};
    g_xe = &ctx;
    g_mappings = &read_only;
    size_t skips = g_map_skips, attempts = g_attempts;
    float out;
    if (qwen4_xe_global_q8_0_prequant((const uint8_t *)&ctx, read_only.base, &out, 1, 256, 512) != 1 ||
        g_map_skips != skips + 1 || g_attempts != attempts) return 1;
    g_mappings = NULL;
    g_xe = NULL;
    /* Padding permits an aligned import; it does not extend the weight span. */
    uint8_t bytes[64];
    qwen4_xe_track_mapping(bytes, 33, sizeof(bytes));
    if (!xe_find_mapping(bytes + 32, 1) || xe_find_mapping(bytes + 32, 2) ||
        g_mappings->mapped_bytes != sizeof(bytes) || qwen4_xe_untrack_mapping(bytes)) return 1;
    puts("PASS Xe timestamp creation/read, submit/wait, multi-mapping retention, quarantine, padding and i915 mapping guard");
    return 0;
}
