#include "xe_backend.h"
#include "xe_q8_0_spv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define XE_HOST_HANDLE VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
#define XE_FENCE_TIMEOUT_NS UINT64_C(2000000000)

typedef struct qwen4_xe_ctx qwen4_xe_ctx;
struct qwen4_xe_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family;
    VkCommandPool command_pool;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
    VkDescriptorPool descriptor_pool;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props;
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceMemoryProperties memory_props;
    size_t alignment;
    uint64_t max_buffer;
    int quarantined, unresolved, requires_shared_reflink;
};

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize offset;
} xe_import;

typedef struct xe_mapping {
    const void *base;
    size_t bytes;
    int retained, shared_reflink;
    struct xe_mapping *next;
} xe_mapping;

static pthread_mutex_t g_xe_lock = PTHREAD_MUTEX_INITIALIZER;
static xe_mapping *g_mappings;
static qwen4_xe_ctx *g_xe;
static int g_xe_enabled, g_xe_init_attempted;
static size_t g_attempts, g_successes, g_shape_skips, g_map_skips, g_unavailable, g_failures, g_quarantined;

static void xe_release_import(qwen4_xe_ctx *ctx, xe_import *x) {
    if (x->buffer) vkDestroyBuffer(ctx->device, x->buffer, NULL);
    if (x->memory) vkFreeMemory(ctx->device, x->memory, NULL);
}

static int round_aligned(size_t n, size_t alignment, size_t *rounded) {
    if (!alignment || (alignment & (alignment - 1)) || n > SIZE_MAX - (alignment - 1)) return -1;
    *rounded = (n + alignment - 1) & ~(alignment - 1);
    return 0;
}

static int xe_import_host(qwen4_xe_ctx *ctx, const void *ptr, size_t nbytes,
                         const void *mapped_base, size_t mapped_bytes, xe_import *out) {
    uintptr_t p = (uintptr_t) ptr, mapping = (uintptr_t) mapped_base;
    uintptr_t base = p & ~(uintptr_t)(ctx->alignment - 1);
    size_t prefix = p - base, size;
    if (base < mapping || base - mapping > mapped_bytes ||
        nbytes > UINT32_MAX - prefix || nbytes > ctx->limits.maxStorageBufferRange ||
        prefix % ctx->limits.minStorageBufferOffsetAlignment ||
        round_aligned(prefix + nbytes, ctx->alignment, &size) != 0 ||
        size > mapped_bytes - (base - mapping) || size > ctx->max_buffer) return 1;

    VkExternalMemoryBufferCreateInfo external = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = XE_HOST_HANDLE,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external, .size = prefix + nbytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult rc = vkCreateBuffer(ctx->device, &bci, NULL, &out->buffer);
    if (rc != VK_SUCCESS) goto fail;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, out->buffer, &req);
    if (req.size > size) return 1;

    VkMemoryHostPointerPropertiesEXT hp = { .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT };
    rc = ctx->host_props(ctx->device, XE_HOST_HANDLE, (void *) base, &hp);
    if (rc != VK_SUCCESS) goto fail;
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mt = 0;
    for (; mt < ctx->memory_props.memoryTypeCount; mt++) {
        uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
        if ((bits & (1u << mt)) && (ctx->memory_props.memoryTypes[mt].propertyFlags & coherent) == coherent) break;
    }
    if (mt == ctx->memory_props.memoryTypeCount) return 1;
    VkImportMemoryHostPointerInfoEXT imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .handleType = XE_HOST_HANDLE, .pHostPointer = (void *) base,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &imp,
        .allocationSize = size, .memoryTypeIndex = mt,
    };
    rc = vkAllocateMemory(ctx->device, &mai, NULL, &out->memory);
    if (rc != VK_SUCCESS) goto fail;
    rc = vkBindBufferMemory(ctx->device, out->buffer, out->memory, 0);
    if (rc != VK_SUCCESS) goto fail;
    out->offset = prefix;
    return 0;
fail:
    if (rc == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
    fprintf(stderr, "xe: host import failed (VkResult %d)\n", rc);
    return -1;
}

static int xe_check_device(qwen4_xe_ctx *ctx, size_t page) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, NULL) != VK_SUCCESS || !n) return -1;
    VkExtensionProperties *exts = calloc(n, sizeof(*exts));
    if (!exts) return -1;
    int found = 0, has_drm = 0;
    if (vkEnumerateDeviceExtensionProperties(ctx->physical, NULL, &n, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; i++) {
            if (!strcmp(exts[i].extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) found = 1;
            if (!strcmp(exts[i].extensionName, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME)) has_drm = 1;
        }
    }
    free(exts);
    if (!found) return -1;

    /* On Raptor Lake i915, EXECBUFFER2 needs writable host pages. Require
     * explicit reflink opt-in here and check each mapping before submitting. */
    VkPhysicalDeviceDrmPropertiesEXT drm = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT };
    if (has_drm) {
        VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drm };
        vkGetPhysicalDeviceProperties2(ctx->physical, &props);
    }
    char path[128], driver[256];
    ssize_t len = -1;
    if (drm.hasRender) {
        snprintf(path, sizeof(path), "/sys/dev/char/%lld:%lld/device/driver",
                 (long long)drm.renderMajor, (long long)drm.renderMinor);
        len = readlink(path, driver, sizeof(driver) - 1);
    }
    if (len <= 0 || (size_t)len >= sizeof(driver) - 1) {
        fprintf(stderr, "xe: cannot identify the render driver for read-only GGUF imports; using CPU\n");
        return -1;
    }
    driver[len] = '\0';
    const char *name = strrchr(driver, '/');
    ctx->requires_shared_reflink = !strcmp(name ? name + 1 : driver, "i915");
    if (ctx->requires_shared_reflink && !qwen4_xe_shared_gguf_dir()) {
        fprintf(stderr, "xe: i915 on this GPU cannot submit read-only GGUF host imports; using CPU\n");
        return -1;
    }

    VkPhysicalDeviceMaintenance4Properties m4 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES };
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, .pNext = &m4,
    };
    VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &host };
    vkGetPhysicalDeviceProperties2(ctx->physical, &p);
    ctx->limits = p.properties.limits;
    if (!host.minImportedHostPointerAlignment || host.minImportedHostPointerAlignment > UINT32_MAX ||
        ctx->limits.maxComputeWorkGroupSize[0] < 32 || ctx->limits.maxComputeWorkGroupInvocations < 32 ||
        ctx->limits.maxComputeSharedMemorySize < 32 * sizeof(float) || !ctx->limits.minStorageBufferOffsetAlignment) return -1;
    ctx->alignment = host.minImportedHostPointerAlignment > page ? host.minImportedHostPointerAlignment : page;
    ctx->max_buffer = m4.maxBufferSize;
    vkGetPhysicalDeviceMemoryProperties(ctx->physical, &ctx->memory_props);
    VkPhysicalDeviceExternalBufferInfo info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .handleType = XE_HOST_HANDLE,
    };
    VkExternalBufferProperties ext = { .sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES };
    vkGetPhysicalDeviceExternalBufferProperties(ctx->physical, &info, &ext);
    const VkExternalMemoryProperties *mp = &ext.externalMemoryProperties;
    return (mp->compatibleHandleTypes & XE_HOST_HANDLE) &&
           (mp->externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) &&
           !(mp->externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) ? 0 : -1;
}

static void xe_destroy(qwen4_xe_ctx *ctx);

static qwen4_xe_ctx *xe_create(void) {
    qwen4_xe_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "qwen4-xe", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    if (vkCreateInstance(&ici, NULL, &ctx->instance) != VK_SUCCESS) goto fail;

    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(ctx->instance, &ndev, NULL) != VK_SUCCESS || !ndev) goto fail;
    VkPhysicalDevice *devices = calloc(ndev ? ndev : 1u, sizeof(*devices));
    if (!devices) goto fail;
    if (vkEnumeratePhysicalDevices(ctx->instance, &ndev, devices) != VK_SUCCESS) { free(devices); goto fail; }
    for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        if (props.vendorID == 0x8086 && props.deviceID == 0xa7a0 && props.apiVersion >= VK_API_VERSION_1_3) { ctx->physical = devices[i]; break; }
    }
    free(devices);
    long page = sysconf(_SC_PAGESIZE);
    if (!ctx->physical || page <= 0 || xe_check_device(ctx, (size_t)page) != 0) goto fail;

    VkQueueFamilyProperties qf[16]; uint32_t nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nq, qf);
    int found = 0;
    for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->queue_family = i; found = 1; break; }
    if (!found) goto fail;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = ctx->queue_family, .queueCount = 1,
                                    .pQueuePriorities = &prio };
    const char *exts[] = { VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME };
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
    };
    VkPhysicalDevice8BitStorageFeatures s8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, .pNext = &f16i8,
    };
    VkPhysicalDeviceFeatures2 enabled = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s8 };
    vkGetPhysicalDeviceFeatures2(ctx->physical, &enabled);
    if (!s8.storageBuffer8BitAccess || !f16i8.shaderInt8) goto fail;
    enabled.features = (VkPhysicalDeviceFeatures){0};
    s8.uniformAndStorageBuffer8BitAccess = s8.storagePushConstant8 = VK_FALSE;
    f16i8.shaderFloat16 = VK_FALSE;
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                               .pNext = &enabled, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .enabledExtensionCount = sizeof(exts)/sizeof(exts[0]), .ppEnabledExtensionNames = exts };
    if (vkCreateDevice(ctx->physical, &dci, NULL, &ctx->device) != VK_SUCCESS) goto fail;
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    ctx->host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
        vkGetDeviceProcAddr(ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
    if (!ctx->host_props) goto fail;

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = ctx->queue_family };
    if (vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->command_pool) != VK_SUCCESS) goto fail;

    VkDescriptorSetLayoutBinding bindings[3];
    for (int i = 0; i < 3; i++) bindings[i] = (VkDescriptorSetLayoutBinding){ .binding=(uint32_t)i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dlci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=3, .pBindings=bindings };
    if (vkCreateDescriptorSetLayout(ctx->device, &dlci, NULL, &ctx->set_layout) != VK_SUCCESS) goto fail;
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=8 };
    VkPipelineLayoutCreateInfo plci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount=1, .pSetLayouts=&ctx->set_layout,
                                        .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &ctx->pipeline_layout) != VK_SUCCESS) goto fail;

    VkShaderModuleCreateInfo smci = { .sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                      .codeSize=sizeof(qwen4_xe_q8_0_spv), .pCode=qwen4_xe_q8_0_spv };
    VkShaderModule shader = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &smci, NULL, &shader) != VK_SUCCESS) goto fail;
    VkComputePipelineCreateInfo pci = { .sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                        .layout=ctx->pipeline_layout,
                                        .stage={ .sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                 .stage=VK_SHADER_STAGE_COMPUTE_BIT,
                                                 .module=shader, .pName="main" } };
    VkResult pr = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &pci, NULL, &ctx->pipeline);
    vkDestroyShaderModule(ctx->device, shader, NULL);
    if (pr != VK_SUCCESS) goto fail;

    VkDescriptorPoolSize psz = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=3 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets=1, .poolSizeCount=1, .pPoolSizes=&psz };
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->descriptor_pool) != VK_SUCCESS) goto fail;
    return ctx;

fail:
    xe_destroy(ctx);
    return NULL;
}

static void xe_destroy(qwen4_xe_ctx *ctx) {
    if (!ctx || ctx->unresolved) return;
    if (ctx->device) {
        if (ctx->descriptor_pool) vkDestroyDescriptorPool(ctx->device, ctx->descriptor_pool, NULL);
        if (ctx->pipeline) vkDestroyPipeline(ctx->device, ctx->pipeline, NULL);
        if (ctx->pipeline_layout) vkDestroyPipelineLayout(ctx->device, ctx->pipeline_layout, NULL);
        if (ctx->set_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->set_layout, NULL);
        if (ctx->command_pool) vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

/* A device loss during submit does not prove that the queue never acquired
 * the command buffer. Treat it exactly like an unsuccessful wait. */
static VkResult xe_submit(qwen4_xe_ctx *ctx, xe_mapping *mapping,
                          const VkSubmitInfo *info, VkFence fence) {
    VkResult rc = vkQueueSubmit(ctx->queue, 1, info, fence);
    if (rc == VK_SUCCESS) rc = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, XE_FENCE_TIMEOUT_NS);
    else if (rc != VK_ERROR_DEVICE_LOST) return rc;
    if (rc != VK_SUCCESS) {
        ctx->quarantined = ctx->unresolved = 1;
        mapping->retained = 1;
    }
    return rc;
}

static int xe_dispatch(qwen4_xe_ctx *ctx, const uint8_t *a, const uint8_t *b, float *c,
                       size_t n, size_t k, xe_mapping *mapping) {
    size_t nb = k/32, ar = nb*34, br = n*ar, cr = n*sizeof(float), ab, cb;
    if (n > ctx->limits.maxComputeWorkGroupCount[0] || br > UINT32_MAX ||
        round_aligned(ar, ctx->alignment, &ab) != 0 || round_aligned(cr, ctx->alignment, &cb) != 0) return 1;
    void *ah = NULL, *ch = NULL;
    xe_import imports[3] = {0};
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkResult status = VK_SUCCESS;
    int rc = -1;
    if (posix_memalign(&ah, ctx->alignment, ab) || posix_memalign(&ch, ctx->alignment, cb)) goto done;
    memcpy(ah, a, ar);
    memset(ch, 0, cr);
    if ((rc = xe_import_host(ctx, ah, ar, ah, ab, &imports[0])) != 0 ||
        (rc = xe_import_host(ctx, b, br, mapping->base, mapping->bytes, &imports[1])) != 0 ||
        (rc = xe_import_host(ctx, ch, cr, ch, cb, &imports[2])) != 0) goto done;
    rc = -1;

    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &ctx->set_layout };
    status = vkAllocateDescriptorSets(ctx->device, &dsai, &set);
    if (status != VK_SUCCESS) goto done;
    VkDescriptorBufferInfo bis[3];
    const size_t spans[] = { ar, br, cr };
    VkWriteDescriptorSet writes[3];
    for (uint32_t i = 0; i < 3; i++) {
        bis[i] = (VkDescriptorBufferInfo){ .buffer = imports[i].buffer, .offset = imports[i].offset, .range = spans[i] };
        writes[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &bis[i] };
    }
    vkUpdateDescriptorSets(ctx->device, 3, writes, 0, NULL);
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->command_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    status = vkAllocateCommandBuffers(ctx->device, &cbai, &cmd);
    if (status != VK_SUCCESS) goto done;
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    status = vkBeginCommandBuffer(cmd, &begin);
    if (status != VK_SUCCESS) goto done;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout, 0, 1, &set, 0, NULL);
    uint32_t pc[2] = {(uint32_t)n, (uint32_t)nb};
    vkCmdPushConstants(cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(cmd, (uint32_t)n, 1, 1);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    status = vkEndCommandBuffer(cmd);
    if (status != VK_SUCCESS) goto done;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    status = vkCreateFence(ctx->device, &fci, NULL, &fence);
    if (status != VK_SUCCESS) goto done;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    status = xe_submit(ctx, mapping, &si, fence);
    if (ctx->unresolved) {
        fprintf(stderr, "xe: completion unconfirmed (%d); quarantining device and retaining backing memory until process exit\n", status);
        return -1;
    }
    if (status != VK_SUCCESS) goto done;
    for (size_t i = 0; i < n; i++) if (!isfinite(((const float *)ch)[i])) goto done;
    memcpy(c, ch, cr);
    rc = 0;
done:
    if (status != VK_SUCCESS) {
        if (status == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
        fprintf(stderr, "xe: dispatch failed (VkResult %d)\n", status);
    }
    if (fence) vkDestroyFence(ctx->device, fence, NULL);
    if (cmd) vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
    if (set && vkResetDescriptorPool(ctx->device, ctx->descriptor_pool, 0) != VK_SUCCESS) ctx->quarantined = 1;
    for (size_t i = 0; i < 3; i++) xe_release_import(ctx, &imports[i]);
    free(ah);
    free(ch);
    return rc;
}

const char *qwen4_xe_shared_gguf_dir(void) {
    const char *dir = getenv("QWEN4_XE_REFLINK_DIR");
    return dir && *dir ? dir : NULL;
}

void qwen4_xe_track_mapping(const void *base, size_t size, int shared_reflink) {
    if (!g_xe_enabled || !base || !size) return;
    xe_mapping *m = calloc(1, sizeof(*m));
    if (!m) return;
    /* Keep imported spans strictly within complete file-backed pages. */
    m->base = base;
    m->bytes = size;
    m->shared_reflink = shared_reflink;
    pthread_mutex_lock(&g_xe_lock);
    m->next = g_mappings;
    g_mappings = m;
    pthread_mutex_unlock(&g_xe_lock);
}

int qwen4_xe_untrack_mapping(const void *base) {
    if (!g_xe_enabled) return 0;
    pthread_mutex_lock(&g_xe_lock);
    xe_mapping **p = &g_mappings;
    while (*p && (*p)->base != base) p = &(*p)->next;
    int retained = 0;
    if (*p) {
        xe_mapping *m = *p;
        retained = m->retained;
        *p = m->next;
        free(m);
    }
    pthread_mutex_unlock(&g_xe_lock);
    return retained;
}

static void xe_report(void) {
    pthread_mutex_lock(&g_xe_lock);
    fprintf(stderr, "xe: init_attempts=%d attempts=%zu successes=%zu skip_shape=%zu skip_mapping=%zu "
                    "fallback_unavailable=%zu fallback_error=%zu fallback_quarantined=%zu\n",
            g_xe_init_attempted, g_attempts, g_successes, g_shape_skips, g_map_skips,
            g_unavailable, g_failures, g_quarantined);
    xe_destroy(g_xe);
    pthread_mutex_unlock(&g_xe_lock);
}

int qwen4_xe_enable(void) {
    if (g_xe_enabled) return 0;
    if (atexit(xe_report) != 0) return -1;
    g_xe_enabled = 1;
    return 0;
}

int qwen4_xe_global_q8_0_prequant(const uint8_t *a, const uint8_t *b,
                                 float *c, size_t m, size_t n, size_t k) {
    if (!g_xe_enabled) return 1;
    int rc = 1;
    pthread_mutex_lock(&g_xe_lock);
    if (!a || !b || !c || m != 1 || n < 256 || k < 512 || k % 32 ||
        k/32 > UINT32_MAX/34 || n > UINT32_MAX/(k/32*34)) {
        g_shape_skips++;
        goto done;
    }
    size_t bytes = n*(k/32*34);
    xe_mapping *mapping = g_mappings;
    for (; mapping; mapping = mapping->next) {
        uintptr_t p = (uintptr_t)b, base = (uintptr_t)mapping->base;
        if (p >= base && p-base < mapping->bytes && bytes <= mapping->bytes-(p-base)) break;
    }
    if (!mapping) { g_map_skips++; goto done; }
    if (!g_xe_init_attempted) {
        g_xe_init_attempted = 1;
        g_xe = xe_create();
    }
    if (!g_xe) g_unavailable++;
    else if (g_xe->requires_shared_reflink && !mapping->shared_reflink) g_map_skips++;
    else if (g_xe->quarantined) g_quarantined++;
    else {
        g_attempts++;
        rc = xe_dispatch(g_xe, a, b, c, n, k, mapping);
        if (rc == 0) g_successes++;
        else if (rc < 0) g_failures++;
        else g_shape_skips++;
    }
done:
    pthread_mutex_unlock(&g_xe_lock);
    return rc;
}
