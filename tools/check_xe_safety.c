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
#define vkQueueSubmit mock_submit
#define vkWaitForFences mock_wait
#include "xe_backend.c"

int main(void) {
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
    puts("PASS Xe mocked submit/wait, multi-mapping retention, quarantine, padding and i915 mapping guard");
    return 0;
}
