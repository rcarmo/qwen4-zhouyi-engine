#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "xe_backend.h"
#include "trace.h"
#include "vk_mixer.h"
#include "hw_caps.h"
#include "xe_q8_0_spv.h"
#include "xe_moe_spv.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include <vk_profile.h>
#if defined(__x86_64__)
#include <immintrin.h>
#define XE_HOST_AVX2 __attribute__((target("avx2")))
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#define XE_HOST_HANDLE VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
#define XE_FENCE_TIMEOUT_NS UINT64_C(2000000000)

/* Keep imported pages bounded even if a checkpoint has more eligible tensors. */
#define XE_CACHE_BYTES (UINT64_C(64) << 20)
#define XE_CACHE_ENTRIES 64u
#define XE_MOE_TILE 4u /* Must match the shader. */

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    VkDeviceSize offset;
} xe_import;

typedef struct xe_mapping {
    const void *base;
    size_t bytes, mapped_bytes;
    int retained, shared_reflink;
    struct xe_mapping *next;
} xe_mapping;

typedef struct xe_weight {
    const uint8_t *ptr;
    size_t span, pin_bytes;
    xe_mapping *mapping;
    xe_import import;
    struct xe_weight *next;
} xe_weight;

typedef struct xe_arena {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t *mapped;
    size_t bytes;
    struct xe_arena *next;
} xe_arena;

typedef struct qwen4_xe_ctx qwen4_xe_ctx;
struct qwen4_xe_ctx {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t queue_family, batch_local_y;
    VkCommandPool command_pool;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline, q8_batch_pipeline[5], moe_pipeline[4];
#ifdef VK_BATCH_PHASE2_TILED_SHADER
    VkPipeline q8_phase2_tiled;
    int phase2_tiling_disabled;
#endif
    VkPipeline mixers[VK_MIX_COUNT];
    int subgroup_shuffle;
    VkDescriptorPool descriptor_pool;
    VkDescriptorSet set;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool moe_timestamps;
    uint32_t timestamp_bits;
    int cache_enabled, packed_dot;
    PFN_vkGetMemoryHostPointerPropertiesEXT host_props;
    VkPhysicalDeviceLimits limits;
    VkPhysicalDeviceMemoryProperties memory_props;
    size_t alignment;
    uint64_t max_buffer;
    int quarantined, unresolved, requires_shared_reflink;
    xe_weight *weights;
    xe_arena *arenas;
    size_t arena_bytes, arena_count;
    size_t cache_bytes, cache_count;
    xe_import inputs, outputs, moe_scratch;
    void *ah, *ch, *moe_host;
    int moe_host_native;
    size_t ab, cb, moe_cap;
    VkDescriptorBufferInfo desc_cache[8];
    int desc_valid[8];
    qwen4_xe_route moe_tiles[QWEN4_XE_MOE_MAX_ROWS * 8];
    size_t moe_index[QWEN4_XE_MOE_MAX_ROWS * 8];
};

static pthread_mutex_t g_xe_lock = PTHREAD_MUTEX_INITIALIZER;
static xe_mapping *g_mappings;
static qwen4_xe_ctx *g_xe;
static int g_xe_enabled, g_xe_init_attempted;
static pthread_once_t g_balance_once = PTHREAD_ONCE_INIT;
static int g_balance_enabled;
static _Thread_local qwen4_xe_coop_timing g_last_coop = { .device_ms = -1.0, .rc = 1 };

static void xe_balance_init(void) {
    const char *s = getenv("QWEN4_XE_BALANCE");
    g_balance_enabled = (s && strcmp(s, "1") == 0);
}

int qwen4_xe_balance_enabled(void) {
    pthread_once(&g_balance_once, xe_balance_init);
    return g_balance_enabled;
}

int qwen4_xe_last_coop_timing(qwen4_xe_coop_timing *out) {
    if (!out) return -1;
    *out = g_last_coop;
    return g_last_coop.rc == 0 ? 0 : -1;
}
static size_t g_attempts, g_successes, g_shape_skips, g_map_skips, g_unavailable, g_failures, g_quarantined;
static size_t g_q8b_attempts, g_q8b_successes, g_q8b_arena_hits, g_q8b_map_skips, g_q8b_failures;
static size_t g_q8b_tiled_successes;
static size_t g_moe_attempts, g_moe_successes, g_moe_arena_hits, g_moe_map_skips, g_moe_failures;

static size_t g_hits, g_imports, g_evictions, g_peak_cache;

static void xe_invalidate_descriptors(qwen4_xe_ctx *ctx) {
    if (ctx) memset(ctx->desc_valid, 0, sizeof(ctx->desc_valid));
}

static void xe_update_descriptors(qwen4_xe_ctx *ctx, uint32_t count, const VkDescriptorBufferInfo *bis) {
    VkWriteDescriptorSet writes[8];
    uint32_t n_writes = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (ctx->desc_valid[i] &&
            ctx->desc_cache[i].buffer == bis[i].buffer &&
            ctx->desc_cache[i].offset == bis[i].offset &&
            ctx->desc_cache[i].range  == bis[i].range) {
            continue;
        }
        ctx->desc_cache[i] = bis[i];
        ctx->desc_valid[i] = 1;
        writes[n_writes++] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ctx->set, .dstBinding = i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bis[i],
        };
    }
    if (n_writes > 0) vkUpdateDescriptorSets(ctx->device, n_writes, writes, 0, NULL);
}

static void xe_release_import(qwen4_xe_ctx *ctx, xe_import *x) {
    if (x->buffer) {
        xe_invalidate_descriptors(ctx);
        vkDestroyBuffer(ctx->device, x->buffer, NULL);
    }
    if (x->memory) vkFreeMemory(ctx->device, x->memory, NULL);
    *x = (xe_import){0};
}

static int round_aligned(size_t n, size_t alignment, size_t *rounded) {
    if (!alignment || (alignment & (alignment - 1)) || n > SIZE_MAX - (alignment - 1)) return -1;
    *rounded = (n + alignment - 1) & ~(alignment - 1);
    return 0;
}

static int xe_import_host(qwen4_xe_ctx *ctx, const void *ptr, size_t nbytes,
                         const void *mapped_base, size_t mapped_bytes, xe_import *out) {
    if (!VK_ENGINE_IMPORT_HOST || !ctx->host_props) return 1;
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
    if (req.size > size) {
        xe_release_import(ctx, out);
        return 1;
    }

    VkMemoryHostPointerPropertiesEXT hp = { .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT };
    rc = ctx->host_props(ctx->device, XE_HOST_HANDLE, (void *) base, &hp);
    if (rc != VK_SUCCESS) goto fail;
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t mt = 0;
    for (; mt < ctx->memory_props.memoryTypeCount; mt++) {
        uint32_t bits = req.memoryTypeBits & hp.memoryTypeBits;
        if ((bits & (1u << mt)) && (ctx->memory_props.memoryTypes[mt].propertyFlags & coherent) == coherent) break;
    }
    if (mt == ctx->memory_props.memoryTypeCount) {
        xe_release_import(ctx, out);
        return 1;
    }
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
    xe_release_import(ctx, out);
    if (rc == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
    fprintf(stderr, "xe: host import failed (VkResult %d)\n", rc);
    return -1;
}

static void xe_drop_weight(qwen4_xe_ctx *ctx, xe_weight **p) {
    xe_weight *w = *p;
    *p = w->next;
    xe_release_import(ctx, &w->import);
    ctx->cache_bytes -= w->pin_bytes;
    ctx->cache_count--;
    free(w);
}

/* MRU at the head. All operations run with the queue lock held, after the
 * previous fence completed. Entries are also removed before GGUF munmap. */
static int xe_weight_import(qwen4_xe_ctx *ctx, const uint8_t *b, size_t bytes,
                            xe_mapping *mapping, xe_import **out) {
    for (xe_weight **p = &ctx->weights; *p; p = &(*p)->next) {
        xe_weight *w = *p;
        if (w->ptr != b || w->span != bytes || w->mapping != mapping) continue;
        *p = w->next;
        w->next = ctx->weights;
        ctx->weights = w;
        g_hits++;
        *out = &w->import;
        return 0;
    }
    size_t prefix = (uintptr_t)b & (ctx->alignment - 1), pin_bytes;
    if (bytes > SIZE_MAX - prefix || round_aligned(prefix + bytes, ctx->alignment, &pin_bytes) != 0 ||
        pin_bytes > XE_CACHE_BYTES) return 1;
    while (ctx->cache_bytes > XE_CACHE_BYTES - pin_bytes || ctx->cache_count >= XE_CACHE_ENTRIES) {
        xe_weight **tail = &ctx->weights;
        while ((*tail)->next) tail = &(*tail)->next;
        xe_drop_weight(ctx, tail);
        g_evictions++;
    }
    xe_weight *w = calloc(1, sizeof(*w));
    if (!w) return -1;
    int rc = xe_import_host(ctx, b, bytes, mapping->base, mapping->mapped_bytes, &w->import);
    if (rc) {
        xe_release_import(ctx, &w->import);
        free(w);
        return rc;
    }
    w->ptr = b;
    w->span = bytes;
    w->pin_bytes = pin_bytes;
    w->mapping = mapping;
    w->next = ctx->weights;
    ctx->weights = w;
    ctx->cache_count++;
    ctx->cache_bytes += pin_bytes;
    if (ctx->cache_bytes > g_peak_cache) g_peak_cache = ctx->cache_bytes;
    g_imports++;
    *out = &w->import;
    return 0;
}

static int xe_alloc_coherent(qwen4_xe_ctx *ctx, size_t bytes, VkBuffer *out_buf,
                             VkDeviceMemory *out_mem, void **out_ptr) {
    if (!bytes || bytes > ctx->max_buffer) return 1;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *ptr = NULL;
    if (vkCreateBuffer(ctx->device, &bci, NULL, &buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &req);
    const VkMemoryPropertyFlags coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached   = coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    uint32_t mt = ctx->memory_props.memoryTypeCount;
    for (uint32_t i = 0; i < ctx->memory_props.memoryTypeCount; i++) {
        VkMemoryPropertyFlags flags = ctx->memory_props.memoryTypes[i].propertyFlags;
        if (!(req.memoryTypeBits & (1u << i)) || (flags & coherent) != coherent) continue;
        if ((flags & cached) == cached) { mt = i; break; }
        if (mt == ctx->memory_props.memoryTypeCount) mt = i;
    }
    if (mt == ctx->memory_props.memoryTypeCount) { vkDestroyBuffer(ctx->device, buf, NULL); return 1; }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(ctx->device, &mai, NULL, &mem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->device, buf, mem, 0) != VK_SUCCESS ||
        vkMapMemory(ctx->device, mem, 0, bytes, 0, &ptr) != VK_SUCCESS) {
        if (mem) vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return -1;
    }
    qwen4_advise_huge(ptr, bytes);
    *out_buf = buf;
    *out_mem = mem;
    *out_ptr = ptr;
    return 0;
}

static int xe_moe_scratch_ensure(qwen4_xe_ctx *ctx, size_t needed) {
    if (needed <= ctx->moe_cap) return 0;
    /* Avoid a partial last page for uncached PanVK readback. */
    if (ctx->batch_local_y && round_aligned(needed, 65536u, &needed)) return 1;
    if (needed > ctx->limits.maxStorageBufferRange || needed > ctx->max_buffer) return 1;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *ptr = NULL;
    int rc = xe_alloc_coherent(ctx, needed, &buf, &mem, &ptr);
    if (rc != 0) return rc;
    if (ctx->moe_host_native && ctx->moe_scratch.memory) vkUnmapMemory(ctx->device, ctx->moe_scratch.memory);
    else free(ctx->moe_host);
    xe_release_import(ctx, &ctx->moe_scratch);
    ctx->moe_scratch = (xe_import){ .buffer = buf, .memory = mem, .offset = 0 };
    ctx->moe_host = ptr;
    ctx->moe_host_native = 1;
    ctx->moe_cap = needed;
    return 0;
}

static int xe_scratch(qwen4_xe_ctx *ctx, void **host, xe_import *import, size_t *cap, size_t needed) {
    if (needed <= *cap) return 0;
    size_t size;
    void *fresh;
    if (round_aligned(needed, ctx->alignment, &size) != 0) return 1;
    if (posix_memalign(&fresh, ctx->alignment, size) != 0) return -1;
    xe_import imp = {0};
    int rc = xe_import_host(ctx, fresh, needed, fresh, size, &imp);
    if (rc) {
        xe_release_import(ctx, &imp);
        free(fresh);
        return rc;
    }
    xe_release_import(ctx, import);
    free(*host);
    *host = fresh;
    *import = imp;
    /* The Vulkan buffer size is needed, even if the host allocation is larger. */
    *cap = needed;
    return 0;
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
    if (VK_ENGINE_IMPORT_HOST && !found) return -1;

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
    if (!VK_ENGINE_IMPORT_HOST) {
        len = 0; /* No userptr imports, including for fallback paths. */
    } else if (len <= 0 || (size_t)len >= sizeof(driver) - 1) {
        fprintf(stderr, "xe: cannot identify the render driver for read-only GGUF imports; using CPU\n");
        return -1;
    }
    driver[len] = '\0';
    const char *name = strrchr(driver, '/');
    /* Raw read-only GGUF userptr imports fail EXECBUFFER2 on i915 without a writable
     * reflink, whereas native coherent MoE arenas require no userptr or reflink. */
    ctx->requires_shared_reflink = !strcmp(name ? name + 1 : driver, "i915");

    VkPhysicalDeviceVulkan11Properties v11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
    VkPhysicalDeviceMaintenance4Properties m4 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES, .pNext = &v11 };
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT, .pNext = &m4,
    };
    VkPhysicalDeviceProperties2 p = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = VK_ENGINE_IMPORT_HOST ? (void *)&host : (void *)&m4 };
    vkGetPhysicalDeviceProperties2(ctx->physical, &p);
    ctx->limits = p.properties.limits;
    ctx->subgroup_shuffle = (v11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
    const VkSubgroupFeatureFlags req_sg = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    if ((VK_ENGINE_IMPORT_HOST && (!host.minImportedHostPointerAlignment || host.minImportedHostPointerAlignment > UINT32_MAX)) ||
        v11.subgroupSize < 8u || (ctx->batch_local_y && (v11.subgroupSize != 16u ||
            ctx->limits.maxComputeWorkGroupSize[1] < ctx->batch_local_y ||
            ctx->limits.maxComputeWorkGroupInvocations < 16u * ctx->batch_local_y)) ||
        ctx->limits.maxComputeWorkGroupSize[0] < 32 || ctx->limits.maxComputeWorkGroupInvocations < 32 ||
        ctx->limits.maxComputeSharedMemorySize < (4u * 4u * 4u + 32u) * sizeof(float) ||
        !(v11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        (v11.subgroupSupportedOperations & req_sg) != req_sg ||
        ctx->limits.maxPerStageDescriptorStorageBuffers < 8 || ctx->limits.maxDescriptorSetStorageBuffers < 8 || !ctx->limits.minStorageBufferOffsetAlignment) return -1;
    ctx->alignment = host.minImportedHostPointerAlignment > page ? host.minImportedHostPointerAlignment : page;
    ctx->max_buffer = m4.maxBufferSize;
    vkGetPhysicalDeviceMemoryProperties(ctx->physical, &ctx->memory_props);
    if (!VK_ENGINE_IMPORT_HOST) return 0;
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

static VkResult xe_pipeline(qwen4_xe_ctx *ctx, const uint32_t *code, size_t bytes, VkPipeline *out,
                            const VkSpecializationInfo *spec) {
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                     .codeSize = bytes, .pCode = code };
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(ctx->device, &smci, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkComputePipelineCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = ctx->pipeline_layout,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = spec } };
    rc = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &pci, NULL, out);
    vkDestroyShaderModule(ctx->device, shader, NULL);
    return rc;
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
        if (props.vendorID == VK_ENGINE_VENDOR && props.deviceID == VK_ENGINE_DEVICE && props.apiVersion >= VK_API_VERSION_1_3) { ctx->physical = devices[i]; break; }
    }
    free(devices);
    long page = sysconf(_SC_PAGESIZE);
    ctx->batch_local_y = vk_batch_local_y();
    if (!ctx->physical || page <= 0 || xe_check_device(ctx, (size_t)page) != 0) goto fail;

    VkQueueFamilyProperties qf[16]; uint32_t nq = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->physical, &nq, qf);
    int found = 0;
    for (uint32_t i = 0; i < nq; i++) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { ctx->queue_family = i; found = 1; break; }
    if (!found) goto fail;
    ctx->timestamp_bits = qf[ctx->queue_family].timestampValidBits;
    const char *cache = getenv("QWEN4_XE_CACHE_WEIGHTS");
    ctx->cache_enabled = cache && strcmp(cache, "1") == 0;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                    .queueFamilyIndex = ctx->queue_family, .queueCount = 1,
                                    .pQueuePriorities = &prio };
    const char *exts[] = { VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME };
    /* The Mali SPIR-V uses LocalSizeId to keep the host grid and workgroup
     * specialization in lockstep. Vulkan 1.3 still requires feature opt-in. */
    VkPhysicalDeviceMaintenance4Features maintenance4 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures dot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .pNext = ctx->batch_local_y ? &maintenance4 : NULL,
    };
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, .pNext = &dot,
    };
    VkPhysicalDevice8BitStorageFeatures s8 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES, .pNext = &f16i8,
    };
    VkPhysicalDeviceFeatures2 enabled = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &s8 };
    vkGetPhysicalDeviceFeatures2(ctx->physical, &enabled);
    if (!s8.storageBuffer8BitAccess || !f16i8.shaderInt8 || !dot.shaderIntegerDotProduct ||
        (ctx->batch_local_y && !maintenance4.maintenance4)) goto fail;
    ctx->packed_dot = dot.shaderIntegerDotProduct;
    enabled.features = (VkPhysicalDeviceFeatures){0};
    s8.uniformAndStorageBuffer8BitAccess = s8.storagePushConstant8 = VK_FALSE;
    f16i8.shaderFloat16 = VK_FALSE;
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                               .pNext = &enabled, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .enabledExtensionCount = VK_ENGINE_IMPORT_HOST ? 1u : 0u, .ppEnabledExtensionNames = exts };
    if (vkCreateDevice(ctx->physical, &dci, NULL, &ctx->device) != VK_SUCCESS) goto fail;
    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);
    ctx->host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
        vkGetDeviceProcAddr(ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
    if (VK_ENGINE_IMPORT_HOST && !ctx->host_props) goto fail;

    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                    .queueFamilyIndex = ctx->queue_family };
    if (vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->command_pool) != VK_SUCCESS) goto fail;

    VkDescriptorSetLayoutBinding bindings[8];
    for (int i = 0; i < 8; i++) bindings[i] = (VkDescriptorSetLayoutBinding){ .binding=(uint32_t)i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dlci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount=8, .pBindings=bindings };
    if (vkCreateDescriptorSetLayout(ctx->device, &dlci, NULL, &ctx->set_layout) != VK_SUCCESS) goto fail;
    VkPushConstantRange pcr = { .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT, .offset=0, .size=8 };
    VkPipelineLayoutCreateInfo plci = { .sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                        .setLayoutCount=1, .pSetLayouts=&ctx->set_layout,
                                        .pushConstantRangeCount=1, .pPushConstantRanges=&pcr };
    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &ctx->pipeline_layout) != VK_SUCCESS) goto fail;

    if (VK_ENGINE_IMPORT_HOST &&
        xe_pipeline(ctx, qwen4_xe_q8_0_spv, sizeof(qwen4_xe_q8_0_spv), &ctx->pipeline, NULL) != VK_SUCCESS) goto fail;

    VkDescriptorPoolSize psz = { .type=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount=8 };
    VkDescriptorPoolCreateInfo dpci = { .sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                        .maxSets=1, .poolSizeCount=1, .pPoolSizes=&psz };
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &ctx->descriptor_pool) != VK_SUCCESS) goto fail;
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = ctx->descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &ctx->set_layout };
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->set) != VK_SUCCESS) goto fail;
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->command_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    if (vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd) != VK_SUCCESS) goto fail;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(ctx->device, &fci, NULL, &ctx->fence) != VK_SUCCESS) goto fail;
    return ctx;

fail:
    xe_destroy(ctx);
    return NULL;
}

static void xe_free_arenas_locked(qwen4_xe_ctx *ctx) {
    if (!ctx || ctx->unresolved) return;
    xe_invalidate_descriptors(ctx);
    while (ctx->arenas) {
        xe_arena *a = ctx->arenas;
        ctx->arenas = a->next;
        if (a->mapped && a->memory) vkUnmapMemory(ctx->device, a->memory);
        if (a->buffer) vkDestroyBuffer(ctx->device, a->buffer, NULL);
        if (a->memory) vkFreeMemory(ctx->device, a->memory, NULL);
        free(a);
    }
    ctx->arena_bytes = 0;
    ctx->arena_count = 0;
}

static void xe_destroy(qwen4_xe_ctx *ctx) {
    if (!ctx || ctx->unresolved) return;
    if (ctx->device) {
        if (ctx->moe_timestamps) vkDestroyQueryPool(ctx->device, ctx->moe_timestamps, NULL);
        if (ctx->fence) vkDestroyFence(ctx->device, ctx->fence, NULL);
        xe_free_arenas_locked(ctx);
        while (ctx->weights) xe_drop_weight(ctx, &ctx->weights);
        xe_release_import(ctx, &ctx->inputs);
        xe_release_import(ctx, &ctx->outputs);
        free(ctx->ah);
        free(ctx->ch);
        if (ctx->moe_host_native && ctx->moe_scratch.memory) vkUnmapMemory(ctx->device, ctx->moe_scratch.memory);
        else free(ctx->moe_host);
        xe_release_import(ctx, &ctx->moe_scratch);
        for (unsigned p = 0; p < 4; ++p) if (ctx->moe_pipeline[p]) vkDestroyPipeline(ctx->device, ctx->moe_pipeline[p], NULL);
        for (unsigned p = 0; p < 5; ++p) if (ctx->q8_batch_pipeline[p]) vkDestroyPipeline(ctx->device, ctx->q8_batch_pipeline[p], NULL);
#ifdef VK_BATCH_PHASE2_TILED_SHADER
        if (ctx->q8_phase2_tiled) vkDestroyPipeline(ctx->device, ctx->q8_phase2_tiled, NULL);
#endif
        if (ctx->descriptor_pool) vkDestroyDescriptorPool(ctx->device, ctx->descriptor_pool, NULL);
        for (unsigned i = 0; i < VK_MIX_COUNT; ++i)
            if (ctx->mixers[i]) vkDestroyPipeline(ctx->device, ctx->mixers[i], NULL);
        if (ctx->pipeline) vkDestroyPipeline(ctx->device, ctx->pipeline, NULL);
        if (ctx->pipeline_layout) vkDestroyPipelineLayout(ctx->device, ctx->pipeline_layout, NULL);
        if (ctx->set_layout) vkDestroyDescriptorSetLayout(ctx->device, ctx->set_layout, NULL);
        if (ctx->command_pool) vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

typedef struct {
    double start, submit_ms, cpu_ms, wait_ms, end;
} xe_submit_trace;

/* A device loss during submit does not prove that the queue never acquired
 * the command buffer. Treat it exactly like an unsuccessful wait. */
static VkResult xe_submit_work(qwen4_xe_ctx *ctx, xe_mapping *const *maps, size_t count,
                               const VkSubmitInfo *info, VkFence fence, int (*work)(void *), void *arg,
                               int *work_rc, xe_submit_trace *trace) {
    if (trace) trace->start = qwen4_trace_now_ms();
    VkResult rc = vkQueueSubmit(ctx->queue, 1, info, fence);
    if (trace) trace->submit_ms = qwen4_trace_now_ms() - trace->start;
    if (rc == VK_SUCCESS) {
        if (work) {
            double start = trace ? qwen4_trace_now_ms() : 0;
            *work_rc = work(arg);
            if (trace) trace->cpu_ms = qwen4_trace_now_ms() - start;
        }
        double start = trace ? qwen4_trace_now_ms() : 0;
        rc = vkWaitForFences(ctx->device, 1, &fence, VK_TRUE, XE_FENCE_TIMEOUT_NS);
        if (trace) {
            trace->end = qwen4_trace_now_ms();
            trace->wait_ms = trace->end - start;
        }
    } else if (rc != VK_ERROR_DEVICE_LOST) return rc;
    if (rc != VK_SUCCESS) {
        ctx->quarantined = ctx->unresolved = 1;
        for (size_t i = 0; i < count; ++i) if (maps && maps[i]) maps[i]->retained = 1;
    }
    return rc;
}

static VkResult xe_submit(qwen4_xe_ctx *ctx, xe_mapping *const *maps, size_t count,
                          const VkSubmitInfo *info, VkFence fence) {
    return xe_submit_work(ctx, maps, count, info, fence, NULL, NULL, NULL, NULL);
}

static int xe_dispatch(qwen4_xe_ctx *ctx, const uint8_t *a, const uint8_t *b, float *c,
                       size_t n, size_t k, xe_mapping *mapping) {
    size_t nb = k/32, ar = nb*34, br = n*ar, cr = n*sizeof(float);
    if (n > ctx->limits.maxComputeWorkGroupCount[0] || br > UINT32_MAX) return 1;
    xe_import transient = {0}, *weight = &transient;
    int rc = xe_scratch(ctx, &ctx->ah, &ctx->inputs, &ctx->ab, ar);
    if (!rc) rc = xe_scratch(ctx, &ctx->ch, &ctx->outputs, &ctx->cb, cr);
    if (!rc) {
        if (ctx->cache_enabled) rc = xe_weight_import(ctx, b, br, mapping, &weight);
        else rc = xe_import_host(ctx, b, br, mapping->base, mapping->mapped_bytes, &transient);
    }
    if (rc) { xe_release_import(ctx, &transient); return rc; }
    memcpy(ctx->ah, a, ar);
    VkResult status = vkResetCommandBuffer(ctx->cmd, 0);
    if (status != VK_SUCCESS) goto fail;
    status = vkResetFences(ctx->device, 1, &ctx->fence);
    if (status != VK_SUCCESS) goto fail;
    const VkDescriptorBufferInfo bis[3] = {
        { ctx->inputs.buffer, 0, ar }, { weight->buffer, weight->offset, br }, { ctx->outputs.buffer, 0, cr },
    };
    xe_update_descriptors(ctx, 3u, bis);
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    status = vkBeginCommandBuffer(ctx->cmd, &begin);
    if (status != VK_SUCCESS) goto fail;
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline);
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout, 0, 1, &ctx->set, 0, NULL);
    uint32_t pc[2] = {(uint32_t)n, (uint32_t)nb};
    vkCmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(ctx->cmd, (uint32_t)n, 1, 1);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    status = vkEndCommandBuffer(ctx->cmd);
    if (status != VK_SUCCESS) goto fail;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd };
    status = xe_submit(ctx, &mapping, 1, &si, ctx->fence);
    if (status != VK_SUCCESS) goto fail;
    xe_release_import(ctx, &transient);
    for (size_t i = 0; i < n; i++) if (!isfinite(((const float *)ctx->ch)[i])) return -1;
    memcpy(c, ctx->ch, cr);
    return 0;
fail:
    if (!ctx->unresolved) xe_release_import(ctx, &transient);
    if (status == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
    fprintf(stderr, "xe: dispatch failed (%d)%s\n", status,
            ctx->unresolved ? "; retaining backing memory until process exit" : "");
    return -1;
}

const char *qwen4_xe_shared_gguf_dir(void) {
    const char *dir = getenv("QWEN4_XE_REFLINK_DIR");
    return dir && *dir ? dir : NULL;
}

void qwen4_xe_track_mapping(const void *base, size_t size, size_t shared_bytes) {
    if (!g_xe_enabled || !base || !size) return;
    xe_mapping *m = calloc(1, sizeof(*m));
    if (!m) return;
    /* Keep imported spans strictly within complete file-backed pages. */
    m->base = base;
    m->bytes = size;
    m->mapped_bytes = shared_bytes ? shared_bytes : size;
    m->shared_reflink = shared_bytes != 0;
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
        if (!retained) {
            if (g_xe) for (xe_weight **w = &g_xe->weights; *w;) {
                if ((*w)->mapping == m) xe_drop_weight(g_xe, w);
                else w = &(*w)->next;
            }
            free(m);
        }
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
    fprintf(stderr, "xe: weight_imports=%zu cache_hits=%zu evictions=%zu peak_import_bytes=%zu\n",
            g_imports, g_hits, g_evictions, g_peak_cache);
    if (g_q8b_attempts || g_q8b_map_skips || g_q8b_failures) {
        fprintf(stderr, "xe: q8_batch_attempts=%zu q8_batch_successes=%zu q8_batch_arena_hits=%zu q8_batch_skip_mapping=%zu q8_batch_failures=%zu\n",
                g_q8b_attempts, g_q8b_successes, g_q8b_arena_hits, g_q8b_map_skips, g_q8b_failures);
    }
    if (g_moe_attempts || g_moe_map_skips || g_moe_failures) {
        fprintf(stderr, "xe: moe_attempts=%zu moe_successes=%zu moe_arena_hits=%zu moe_skip_mapping=%zu moe_failures=%zu\n",
                g_moe_attempts, g_moe_successes, g_moe_arena_hits, g_moe_map_skips, g_moe_failures);
    }
    xe_destroy(g_xe);
    pthread_mutex_unlock(&g_xe_lock);
}

int qwen4_xe_is_enabled(void) {
    return g_xe_enabled;
}

int qwen4_xe_enable(void) {
    if (g_xe_enabled) return 0;
    if (atexit(xe_report) != 0) return -1;
    g_xe_enabled = 1;
    return 0;
}

static xe_mapping *xe_find_mapping(const void *ptr, size_t bytes) {
    const uintptr_t p = (uintptr_t)ptr;
    for (xe_mapping *m = g_mappings; m; m = m->next) {
        const uintptr_t base = (uintptr_t)m->base;
        if (p >= base && p-base < m->bytes && bytes <= m->bytes-(p-base)) return m;
    }
    return NULL;
}

static qwen4_xe_ctx *xe_get_ctx(void) {
    if (!g_xe_init_attempted) {
        g_xe_init_attempted = 1;
        g_xe = xe_create();
    }
    return g_xe;
}

static double xe_now_ms(void);
static uint64_t mixer_count[VK_MIX_COUNT];

uint64_t qwen4_vk_mix_count(enum vk_mixer_op op) {
    if ((unsigned)op >= VK_MIX_COUNT) return 0;
    return __atomic_load_n(&mixer_count[op], __ATOMIC_RELAXED);
}

int qwen4_vk_mix(enum vk_mixer_op op, const uint32_t *shader, size_t shader_bytes,
                 const void *inputs[4], const size_t bytes[5], float *out,
                 uint32_t rows, int (*work)(void *), void *arg) {
    if (!g_xe_enabled || (unsigned)op >= VK_MIX_COUNT || !rows || rows > 512 || !out ||
        !shader || !shader_bytes || !inputs || !bytes || bytes[4] % sizeof(float)) return 1;
    uint32_t width = 0;
    if (op == VK_MIX_GDN) {
        if (!bytes[3] || bytes[3] > 32u * 65536 || bytes[3] % 65536) return 1;
        width = (uint32_t)(bytes[3] / 512u);
        if (bytes[0] != rows * 8192u * 4 || bytes[1] != rows * 32u * 4 || bytes[2] != bytes[1] ||
            bytes[4] != bytes[3] + rows * width * 4u) return 1;
    } else if (bytes[0] != rows * 8192u * 4 || bytes[1] != bytes[2] || bytes[1] % 1024u ||
               bytes[3] != rows * 2052u * 4 || bytes[4] != rows * 4096u * 4) return 1;
    const uint32_t groups = op == VK_MIX_GDN ? width / 2u : rows * 8u;
    int rc = 1, work_rc = 0;
    pthread_mutex_lock(&g_xe_lock);
    qwen4_xe_ctx *ctx = xe_get_ctx();
    if (!ctx || !ctx->batch_local_y || ctx->quarantined || !ctx->subgroup_shuffle ||
        ctx->limits.maxComputeWorkGroupCount[0] < groups || ctx->limits.maxComputeWorkGroupSize[0] < 128 ||
        ctx->limits.maxComputeWorkGroupInvocations < 128 || ctx->limits.maxComputeSharedMemorySize < 18432)
        goto unlock;
    size_t used = 0, offsets[5];
    const size_t cap = 160u << 20;
    for (int i = 0; i < 5; ++i) {
        if ((i < 4 && !inputs[i]) || !bytes[i] || bytes[i] > ctx->limits.maxStorageBufferRange ||
            round_aligned(used, ctx->limits.minStorageBufferOffsetAlignment, &offsets[i]) ||
            offsets[i] > cap || bytes[i] > cap - offsets[i]) goto unlock;
        used = offsets[i] + bytes[i];
    }
    if (!ctx->mixers[op] && xe_pipeline(ctx, shader, shader_bytes, &ctx->mixers[op], NULL) != VK_SUCCESS)
        goto failed;
    if (xe_moe_scratch_ensure(ctx, used)) goto unlock;
    const int profile = getenv("QWEN4_PROFILE_GPU") != NULL;
    double start = profile ? xe_now_ms() : 0;
    uint8_t *base = ctx->moe_host;
    VkDescriptorBufferInfo views[5];
    for (int i = 0; i < 5; ++i) {
        views[i] = (VkDescriptorBufferInfo){ctx->moe_scratch.buffer, offsets[i], bytes[i]};
        if (i < 4) memcpy(base + offsets[i], inputs[i], bytes[i]);
    }
    /* Ungenerated lanes must fail validation rather than inherit old results. */
    memset(base + offsets[4], 0xff, bytes[4]);
    if (vkResetCommandBuffer(ctx->cmd, 0) || vkResetFences(ctx->device, 1, &ctx->fence)) goto failed;
    xe_update_descriptors(ctx, 5, views);
    VkCommandBufferBeginInfo begin = {.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkBeginCommandBuffer(ctx->cmd, &begin)) goto failed;
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->mixers[op]);
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout, 0, 1, &ctx->set, 0, NULL);
    const uint32_t pc[] = {rows, width};
    vkCmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(ctx->cmd, groups, 1, 1);
    VkMemoryBarrier mb = {.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT,
                          .dstAccessMask=VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (vkEndCommandBuffer(ctx->cmd)) goto failed;
    VkSubmitInfo si = {.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&ctx->cmd};
    double submit = profile ? xe_now_ms() : 0;
    if (xe_submit_work(ctx, NULL, 0, &si, ctx->fence, work, arg, &work_rc, NULL) != VK_SUCCESS) goto failed;
    double ready = profile ? xe_now_ms() : 0;
    if (work_rc) goto unlock;
    /* Read uncached coherent storage only once, in disjoint strips. */
    int invalid = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:invalid) if (!omp_in_parallel())
#endif
    for (size_t off = 0; off < bytes[4]; off += 32768) {
        size_t count = bytes[4] - off;
        if (count > 32768) count = 32768;
        float *dst = out + off / sizeof(float);
        memcpy(dst, base + offsets[4] + off, count);
        for (size_t i = 0; i < count / sizeof(float); ++i) if (!isfinite(dst[i])) invalid = 1;
    }
    if (invalid) goto failed;
    __atomic_add_fetch(&mixer_count[op], 1, __ATOMIC_RELAXED);
    if (profile) fprintf(stderr, "vk_mix op=%d rows=%u stage_ms=%.3f overlap_ms=%.3f read_ms=%.3f\n",
                         op, rows, submit-start, ready-submit, xe_now_ms()-ready);
    rc = 0;
    goto unlock;
failed:
    ctx->quarantined = 1;
    fprintf(stderr, "Vulkan mixer %d failed, quarantined; using CPU\n", op);
    rc = -1;
unlock:
    pthread_mutex_unlock(&g_xe_lock);
    return rc;
}

int qwen4_xe_global_q8_0_prequant(const uint8_t *a, const uint8_t *b,
                                 float *c, size_t m, size_t n, size_t k) {
    if (!g_xe_enabled) return 1;
    /* Batched CPU projections may run while the MoE owner holds g_xe_lock. */
    if (m != 1) return 1;
    int rc = 1;
    pthread_mutex_lock(&g_xe_lock);
    if (!a || !b || !c || m != 1 || n < 256 || k < 512 || k % 32 ||
        k/32 > UINT32_MAX/34 || n > UINT32_MAX/(k/32*34)) {
        g_shape_skips++;
        goto done;
    }
    size_t bytes = n*(k/32*34);
    xe_mapping *mapping = xe_find_mapping(b, bytes);
    if (!mapping) { g_map_skips++; goto done; }
    (void)xe_get_ctx();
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

static double xe_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}


static int xe_find_arena(const qwen4_xe_ctx *ctx, const uint8_t *ptr, size_t bytes, xe_import *out) {
    uintptr_t p = (uintptr_t) ptr;
    for (const xe_arena *a = ctx->arenas; a; a = a->next) {
        uintptr_t base = (uintptr_t) a->mapped;
        if (p >= base && p - base <= a->bytes && bytes <= a->bytes - (p - base)) {
            VkDeviceSize off = (VkDeviceSize)(p - base);
            if (off % ctx->limits.minStorageBufferOffsetAlignment != 0) return 0;
            *out = (xe_import){ .buffer = a->buffer, .memory = VK_NULL_HANDLE, .offset = off };
            return 1;
        }
    }
    return 0;
}

int qwen4_xe_setup_moe_arena(const uint8_t *src_gate, size_t gate_bytes,
                             const uint8_t *src_up,   size_t up_bytes,
                             const uint8_t *src_down, size_t down_bytes,
                             const uint8_t **out_gate, const uint8_t **out_up, const uint8_t **out_down) {
    if (!g_xe_enabled || !src_gate || !src_up || !src_down || !out_gate || !out_up || !out_down) return 1;
    if (!gate_bytes || !up_bytes || !down_bytes) return 1;
    const char *no_arena = getenv("QWEN4_XE_NO_ARENA");
    if (no_arena && strcmp(no_arena, "1") == 0) return 1;

    int rc = 1;
    pthread_mutex_lock(&g_xe_lock);
    qwen4_xe_ctx *ctx = xe_get_ctx();
    if (!ctx || !ctx->packed_dot || ctx->quarantined) goto unlock;

    size_t align = ctx->limits.minStorageBufferOffsetAlignment;
    if (align < 64u) align = 64u;
    size_t g_aln = 0, u_aln = 0, d_aln = 0;
    if (round_aligned(gate_bytes, align, &g_aln) != 0 ||
        round_aligned(up_bytes,   align, &u_aln) != 0 ||
        round_aligned(down_bytes, align, &d_aln) != 0 ||
        g_aln > SIZE_MAX - u_aln || g_aln + u_aln > SIZE_MAX - d_aln) goto unlock;
    size_t total = g_aln + u_aln + d_aln;
    if (total > ctx->limits.maxStorageBufferRange || total > ctx->max_buffer) goto unlock;

    xe_arena *a = calloc(1, sizeof(*a));
    if (!a) { rc = -1; goto unlock; }
    void *ptr = NULL;
    if (xe_alloc_coherent(ctx, total, &a->buffer, &a->memory, &ptr) != 0) {
        free(a);
        goto unlock;
    }
    a->mapped = (uint8_t *) ptr;
    a->bytes  = total;

    memcpy(a->mapped,                 src_gate, gate_bytes);
    memcpy(a->mapped + g_aln,         src_up,   up_bytes);
    memcpy(a->mapped + g_aln + u_aln, src_down, down_bytes);

    a->next = ctx->arenas;
    ctx->arenas = a;
    ctx->arena_bytes += total;
    ctx->arena_count++;

    *out_gate = a->mapped;
    *out_up   = a->mapped + g_aln;
    *out_down = a->mapped + g_aln + u_aln;
    rc = 0;
unlock:
    pthread_mutex_unlock(&g_xe_lock);
    return rc;
}

int qwen4_xe_setup_dense_spans(size_t count, const uint8_t *const *srcs,
                               const size_t *span_bytes, const uint8_t **outs) {
    if (!g_xe_enabled || count == 0 || count > 256u || !srcs || !span_bytes || !outs) return 1;
    const char *no_arena = getenv("QWEN4_XE_NO_ARENA");
    if (no_arena && strcmp(no_arena, "1") == 0) return 1;
    for (size_t i = 0; i < count; i++) {
        if (!srcs[i] || !span_bytes[i]) return 1;
    }

    int rc = 1;
    pthread_mutex_lock(&g_xe_lock);
    qwen4_xe_ctx *ctx = xe_get_ctx();
    if (!ctx || !ctx->packed_dot || ctx->quarantined) goto unlock;

    size_t align = ctx->limits.minStorageBufferOffsetAlignment;
    if (align < 64u) align = 64u;
    size_t offs[256];
    size_t total = 0;
    for (size_t i = 0; i < count; i++) {
        size_t aln = 0;
        if (round_aligned(span_bytes[i], align, &aln) != 0 || total > SIZE_MAX - aln) goto unlock;
        offs[i] = total;
        total += aln;
    }
    if (total == 0 || total > ctx->limits.maxStorageBufferRange || total > ctx->max_buffer) goto unlock;

    xe_arena *a = calloc(1, sizeof(*a));
    if (!a) { rc = -1; goto unlock; }
    void *ptr = NULL;
    if (xe_alloc_coherent(ctx, total, &a->buffer, &a->memory, &ptr) != 0) {
        free(a);
        goto unlock;
    }
    a->mapped = (uint8_t *) ptr;
    a->bytes  = total;

    for (size_t i = 0; i < count; i++) {
        memcpy(a->mapped + offs[i], srcs[i], span_bytes[i]);
        outs[i] = a->mapped + offs[i];
    }
    a->next = ctx->arenas;
    ctx->arenas = a;
    ctx->arena_bytes += total;
    ctx->arena_count++;
    rc = 0;
unlock:
    pthread_mutex_unlock(&g_xe_lock);
    return rc;
}

void qwen4_xe_release_arena_containing(const void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_xe_lock);
    if (g_xe && !g_xe->unresolved) {
        uintptr_t p = (uintptr_t) ptr;
        xe_arena **pp = &g_xe->arenas;
        while (*pp) {
            xe_arena *a = *pp;
            uintptr_t base = (uintptr_t) a->mapped;
            if (p >= base && p < base + a->bytes) {
                *pp = a->next;
                xe_invalidate_descriptors(g_xe);
                if (g_xe->arena_bytes >= a->bytes) g_xe->arena_bytes -= a->bytes;
                if (g_xe->arena_count > 0) g_xe->arena_count--;
                if (a->mapped && a->memory) vkUnmapMemory(g_xe->device, a->memory);
                if (a->buffer) vkDestroyBuffer(g_xe->device, a->buffer, NULL);
                if (a->memory) vkFreeMemory(g_xe->device, a->memory, NULL);
                free(a);
                break;
            }
            pp = &a->next;
        }
    }
    pthread_mutex_unlock(&g_xe_lock);
}

static inline uint32_t xe_f16_to_f32_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    if (exp == 0) {
        if (mant == 0) return sign;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31u) {
        return sign | 0x7f800000u | (mant << 13);
    }
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

static inline uint16_t xe_f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 128) return (uint16_t)(sign | 0x7c00u | (mant ? ((mant >> 13) | 1u) : 0u));
    exp += 15;
    if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        uint32_t m = mant | 0x800000u;
        uint32_t sh = (uint32_t)(14 - exp);
        uint32_t hi = m >> sh, rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (hi & 1u))) hi++;
        return (uint16_t)(sign | hi);
    }
    uint32_t hi = mant >> 13, rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hi & 1u))) {
        hi++;
        if (hi == 0x0400u) { hi = 0; exp++; if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u); }
    }
    return (uint16_t)(sign | ((uint32_t) exp << 10) | hi);
}

#if defined(__x86_64__)
static __attribute__((target("avx2,f16c"))) inline void xe_quant_pack_row_avx2(const float *src, uint32_t *dst, size_t npairs) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 half_pred = _mm256_castsi256_ps(_mm256_set1_epi32(0x3effffff));
    for (size_t p = 0; p < npairs; p++) {
        uint32_t *dp = dst + p * 18u;
        for (size_t b = 0; b < 2u; b++) {
            const float *x = src + (p * 2u + b) * 32u;
            __m256 s0 = _mm256_loadu_ps(x +  0), s1 = _mm256_loadu_ps(x +  8);
            __m256 s2 = _mm256_loadu_ps(x + 16), s3 = _mm256_loadu_ps(x + 24);
            __m256 m0 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, s0), _mm256_andnot_ps(sign_mask, s1));
            __m256 m1 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, s2), _mm256_andnot_ps(sign_mask, s3));
            __m256 mv = _mm256_max_ps(m0, m1);
            __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mv), _mm256_extractf128_ps(mv, 1));
            m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
            float amax = _mm_cvtss_f32(m4);
            float d = amax / 127.0f;
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            uint16_t dh = xe_f32_to_f16_bits(d);
            dp[b] = xe_f16_to_f32_bits(dh);
            __m256 vid = _mm256_set1_ps(id);
#define XE_RND8(SV) ({ \
                __m256 sv_ = _mm256_mul_ps((SV), vid); \
                __m256 av_ = _mm256_andnot_ps(sign_mask, sv_); \
                __m256 rv_ = _mm256_or_ps(_mm256_floor_ps(_mm256_add_ps(av_, half_pred)), _mm256_and_ps(sv_, sign_mask)); \
                _mm256_cvttps_epi32(rv_); \
            })
            __m256i i0 = XE_RND8(s0), i1 = XE_RND8(s1), i2 = XE_RND8(s2), i3 = XE_RND8(s3);
#undef XE_RND8
            __m128i q0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i q1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i q2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i q3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            uint32_t *qdst = dp + (b == 0u ? 2u : 10u);
            _mm_storeu_si128((__m128i *)(qdst + 0u), _mm_packs_epi16(q0, q1));
            _mm_storeu_si128((__m128i *)(qdst + 4u), _mm_packs_epi16(q2, q3));
        }
    }
}

static XE_HOST_AVX2 inline int xe_copy_check_row_avx2(float *dst, const float *src, size_t n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    size_t j = 0;
    for (; j + 8u <= n; j += 8u) {
        __m256 v = _mm256_loadu_ps(src + j);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask));
        _mm256_storeu_ps(dst + j, v);
    }
    if (!_mm256_testz_si256(bad, bad)) return 1;
    for (; j < n; j++) {
        float f = src[j];
        if (!isfinite(f)) return 1;
        dst[j] = f;
    }
    return 0;
}

static XE_HOST_AVX2 inline int xe_moe_reduce8_avx2(float *y, const float *result,
                                                   const size_t *idx8, const float *mix8) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    const float *x0 = result + idx8[0] * 2048u, *x1 = result + idx8[1] * 2048u;
    const float *x2 = result + idx8[2] * 2048u, *x3 = result + idx8[3] * 2048u;
    const float *x4 = result + idx8[4] * 2048u, *x5 = result + idx8[5] * 2048u;
    const float *x6 = result + idx8[6] * 2048u, *x7 = result + idx8[7] * 2048u;
    __m256 w0 = _mm256_set1_ps(mix8[0]), w1 = _mm256_set1_ps(mix8[1]);
    __m256 w2 = _mm256_set1_ps(mix8[2]), w3 = _mm256_set1_ps(mix8[3]);
    __m256 w4 = _mm256_set1_ps(mix8[4]), w5 = _mm256_set1_ps(mix8[5]);
    __m256 w6 = _mm256_set1_ps(mix8[6]), w7 = _mm256_set1_ps(mix8[7]);
    for (size_t d = 0; d < 2048u; d += 8u) {
        __m256 vy = _mm256_loadu_ps(y + d);
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w0, _mm256_loadu_ps(x0 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w1, _mm256_loadu_ps(x1 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w2, _mm256_loadu_ps(x2 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w3, _mm256_loadu_ps(x3 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w4, _mm256_loadu_ps(x4 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w5, _mm256_loadu_ps(x5 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w6, _mm256_loadu_ps(x6 + d)));
        vy = _mm256_add_ps(vy, _mm256_mul_ps(w7, _mm256_loadu_ps(x7 + d)));
        _mm256_storeu_ps(y + d, vy);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vy), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}

static __attribute__((target("avx2,fma"))) inline int xe_moe_reduce8_split_avx2(float *y, const float *gpu_res, size_t gpu_count,
                                                         const float *cpu_parts, const size_t *idx8,
                                                         const float *mix8) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    const float *xp[8];
    for (int k = 0; k < 8; k++) {
        size_t p = idx8[k];
        xp[k] = (p < gpu_count) ? (gpu_res + p * 2048u) : (cpu_parts + (p - gpu_count) * 2048u);
    }
    __m256 w0 = _mm256_set1_ps(mix8[0]), w1 = _mm256_set1_ps(mix8[1]);
    __m256 w2 = _mm256_set1_ps(mix8[2]), w3 = _mm256_set1_ps(mix8[3]);
    __m256 w4 = _mm256_set1_ps(mix8[4]), w5 = _mm256_set1_ps(mix8[5]);
    __m256 w6 = _mm256_set1_ps(mix8[6]), w7 = _mm256_set1_ps(mix8[7]);
    for (size_t d = 0; d < 2048u; d += 8u) {
        __m256 vy = _mm256_loadu_ps(y + d);
        __m256 v0 = _mm256_loadu_ps(xp[0] + d), v1 = _mm256_loadu_ps(xp[1] + d);
        __m256 v2 = _mm256_loadu_ps(xp[2] + d), v3 = _mm256_loadu_ps(xp[3] + d);
        __m256 v4 = _mm256_loadu_ps(xp[4] + d), v5 = _mm256_loadu_ps(xp[5] + d);
        __m256 v6 = _mm256_loadu_ps(xp[6] + d), v7 = _mm256_loadu_ps(xp[7] + d);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v2), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v3), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v4), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v5), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v6), exp_mask), exp_mask));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v7), exp_mask), exp_mask));
        vy = _mm256_fmadd_ps(w0, v0, vy);
        vy = _mm256_fmadd_ps(w1, v1, vy);
        vy = _mm256_fmadd_ps(w2, v2, vy);
        vy = _mm256_fmadd_ps(w3, v3, vy);
        vy = _mm256_fmadd_ps(w4, v4, vy);
        vy = _mm256_fmadd_ps(w5, v5, vy);
        vy = _mm256_fmadd_ps(w6, v6, vy);
        vy = _mm256_fmadd_ps(w7, v7, vy);
        _mm256_storeu_ps(y + d, vy);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(vy), exp_mask), exp_mask));
    }
    return _mm256_testz_si256(bad, bad) ? 0 : 1;
}
#endif

/* Shared by the serialized Q8 and MoE paths under g_xe_lock. A missing pool
 * is a valid fallback; Vulkan can leave the output handle undefined on error. */
static VkResult xe_timestamps_ensure(qwen4_xe_ctx *ctx) {
    if (!ctx->timestamp_bits || ctx->timestamp_bits > 64u) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (ctx->moe_timestamps) return VK_SUCCESS;
    VkQueryPoolCreateInfo query = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VkQueryPool pool = VK_NULL_HANDLE;
    VkResult rc = vkCreateQueryPool(ctx->device, &query, NULL, &pool);
    if (rc == VK_SUCCESS) ctx->moe_timestamps = pool;
    else if (rc == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
    return rc;
}

/* Called only after a successful fence wait. Device loss still quarantines
 * the queue but does not imply outstanding work on this completed fence. */
static VkResult xe_timestamps_read(qwen4_xe_ctx *ctx, double *device_ms) {
    uint64_t ticks[2];
    *device_ms = -1.0;
    VkResult rc = vkGetQueryPoolResults(ctx->device, ctx->moe_timestamps, 0, 2,
                                        sizeof(ticks), ticks, sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT);
    if (rc == VK_SUCCESS) {
        uint64_t mask = UINT64_MAX >> (64u - ctx->timestamp_bits);
        double ms = (double)((ticks[1] - ticks[0]) & mask) * ctx->limits.timestampPeriod / 1e6;
        if (isfinite(ms) && ms > 0) *device_ms = ms;
    } else if (rc == VK_ERROR_DEVICE_LOST) {
        ctx->quarantined = 1;
    }
    return rc;
}

#ifdef VK_BATCH_PHASE2_TILED_SHADER
/* Called under g_xe_lock only for K=4096. Keep the original pipeline when
 * the setting is absent/invalid, only one tile fits, or the grid is too big.
 * m is the Xe slab height, not necessarily the full prefill row count. */
static uint32_t xe_phase2_tile_rows(const qwen4_xe_ctx *ctx, size_t m) {
    if (ctx->phase2_tiling_disabled) return 0;
    const char *s = getenv("QWEN4_XE_PHASE2_TILE_ROWS");
    if (!s || !*s) return 0;
    uint32_t rows = !strcmp(s, "16") ? 16u : !strcmp(s, "32") ? 32u :
                    !strcmp(s, "64") ? 64u : !strcmp(s, "128") ? 128u : 0u;
    if (!rows || m <= rows || 1u + (m - 1u) / rows > ctx->limits.maxComputeWorkGroupCount[1]) return 0;
    return rows;
}
#endif

static int xe_dense_q8_0_impl(const uint8_t *a_q8, const float *a_f32,
                              const uint8_t *b_q8, float *c,
                              size_t m, size_t n, size_t ldc, size_t k,
                              float *argmax_vals, int *argmax_ids,
                              int (*work)(void *), void *arg) {
    const int trace = qwen4_trace_enabled();
    const int sample = trace || qwen4_xe_balance_enabled();
    if (sample) g_last_coop = (qwen4_xe_coop_timing){ .device_ms = -1.0, .rc = 1 };
    double start = 0, pack_ms = 0, device_ms = -1.0;
    size_t full_m = m, full_n = ldc ? ldc : n;
    uint32_t phase2_tile_rows = 0;
    xe_submit_trace st;
    if (sample) {
        start = qwen4_trace_now_ms();
        st = (xe_submit_trace){0};
        if (qwen4_trace.full_m) full_m = qwen4_trace.full_m;
        if (qwen4_trace.full_n) full_n = qwen4_trace.full_n;
        qwen4_trace.full_m = qwen4_trace.full_n = 0;
    }
    if (!g_xe_enabled || (!a_q8 && !a_f32) || !b_q8) return 1;
    const int is_argmax = (argmax_vals != NULL && argmax_ids != NULL);
    if (!is_argmax && (!c || ldc < n)) return 1;
    if (m < 1u || m > 4096u || n < 64u || n > 65535u || (n & 3u) != 0 || k < 64u || (k & 63u) != 0) return 1;
    const size_t npairs = k / 64u;
    if (npairs > 4096u) return 1;
    const size_t w_row_bytes = npairs * 68u;
    if (n > SIZE_MAX / w_row_bytes || m > SIZE_MAX / (npairs * 72u) || m > SIZE_MAX / (n * sizeof(float)))
        return 1;
    const size_t w_bytes = n * npairs * VK_BATCH_WEIGHT_PAIR_BYTES;
    const size_t a_bytes = m * npairs * 72u;
    const size_t c_bytes = m * n * sizeof(float);

    xe_mapping *map = NULL;
    xe_import w_imp = {0};
    int in_arena = 0;
    int rc = 1;
    VkResult status = VK_SUCCESS;

    pthread_mutex_lock(&g_xe_lock);
    qwen4_xe_ctx *ctx = xe_get_ctx();
    if (!ctx || !ctx->packed_dot || ctx->quarantined) goto unlock;
    const uint32_t q8_phase = (npairs == 32u) ? 1u
                            : (npairs == 64u) ? 2u
                            : (npairs <  32u) ? 4u
                            : (npairs >  64u && npairs <= 96u) ? 5u
                            : 3u;
    const uint32_t wg_x = (q8_phase == 2u || q8_phase == 5u) ? (uint32_t)(n / 2u)
                       : (uint32_t)((n + VK_BATCH_TILE_COLS - 1u) / VK_BATCH_TILE_COLS);
    const uint32_t tile_rows = ctx->batch_local_y * 4u;
    if (tile_rows && (k != 2048u || n % VK_BATCH_TILE_COLS)) goto unlock;
    uint32_t wg_y = tile_rows ? (uint32_t)((m + tile_rows - 1) / tile_rows)
                              : (q8_phase != 3u) ? 1u : (uint32_t)((m + 31u) / 32u);
    if (wg_x > ctx->limits.maxComputeWorkGroupCount[0] ||
        wg_y > ctx->limits.maxComputeWorkGroupCount[1] ||
        w_bytes > ctx->limits.maxStorageBufferRange ||
        a_bytes > ctx->limits.maxStorageBufferRange ||
        c_bytes > ctx->limits.maxStorageBufferRange) goto unlock;

    if (xe_find_arena(ctx, b_q8, w_bytes, &w_imp)) {
        in_arena = 1;
    } else {
        map = xe_find_mapping(b_q8, w_bytes);
        if (!map || (ctx->requires_shared_reflink && !map->shared_reflink)) {
            g_q8b_map_skips++;
            goto unlock;
        }
    }

    g_q8b_attempts++;
    if (in_arena) g_q8b_arena_hits++;

    const int device_ts = sample && xe_timestamps_ensure(ctx) == VK_SUCCESS;
    if (ctx->quarantined) { status = VK_ERROR_DEVICE_LOST; goto done; }
    VkPipeline *pipeline = &ctx->q8_batch_pipeline[q8_phase - 1u];
    VkSpecializationMapEntry entry = { .constantID = 0, .offset = 0, .size = sizeof(q8_phase) };
    VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &entry,
                                  .dataSize = sizeof(q8_phase), .pData = &q8_phase };
    if (tile_rows) spec.pData = &ctx->batch_local_y;
#ifdef VK_BATCH_PHASE2_TILED_SHADER
    if (q8_phase == 2u) {
        uint32_t rows = xe_phase2_tile_rows(ctx, m);
        if (rows && !ctx->q8_phase2_tiled) {
            VkPipeline tiled = VK_NULL_HANDLE;
            status = xe_pipeline(ctx, VK_BATCH_PHASE2_TILED_SHADER, sizeof(VK_BATCH_PHASE2_TILED_SHADER),
                                 &tiled, &spec);
            if (status == VK_ERROR_DEVICE_LOST) goto done;
            if (status == VK_SUCCESS) ctx->q8_phase2_tiled = tiled;
            else {
                fprintf(stderr, "xe: phase-2 tiled pipeline unavailable (%d); using original\n", status);
                ctx->phase2_tiling_disabled = 1;
                status = VK_SUCCESS;
            }
        }
        if (rows && ctx->q8_phase2_tiled) {
            pipeline = &ctx->q8_phase2_tiled;
            phase2_tile_rows = rows;
            wg_y = 1u + (uint32_t)((m - 1u) / rows);
        }
    }
#endif
    if (!*pipeline) {
        status = xe_pipeline(ctx, VK_BATCH_SHADER, sizeof(VK_BATCH_SHADER), pipeline, &spec);
        if (status != VK_SUCCESS) goto done;
    }

    size_t a_aln = 0, c_aln = 0;
    if (round_aligned(a_bytes, ctx->limits.minStorageBufferOffsetAlignment, &a_aln) != 0 ||
        round_aligned(c_bytes, ctx->limits.minStorageBufferOffsetAlignment, &c_aln) != 0 ||
        a_aln > SIZE_MAX - c_aln) goto done;
    rc = xe_moe_scratch_ensure(ctx, a_aln + c_aln);
    if (rc) goto done;

    if (!in_arena) {
        rc = xe_import_host(ctx, b_q8, w_bytes, map->base, map->mapped_bytes, &w_imp);
        if (rc) goto done;
    }
    rc = -1;

    const double pack_start = trace ? qwen4_trace_now_ms() : 0;
    uint32_t *ax = (uint32_t *) ctx->moe_host;
    if (a_f32) {
#if defined(__x86_64__)
        const int use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (!omp_in_parallel() && m >= 16u)
#endif
        for (size_t r = 0; r < m; r++) {
            const float *src_r = a_f32 + r * k;
            uint32_t *dst_r = ax + r * npairs * 18u;
#if defined(__x86_64__)
            if (use_avx2) { xe_quant_pack_row_avx2(src_r, dst_r, npairs); continue; }
#endif
            for (size_t p = 0; p < npairs; p++) {
                uint32_t *dp = dst_r + p * 18u;
                for (size_t b = 0; b < 2u; b++) {
                    const float *xb = src_r + (p * 2u + b) * 32u;
                    float amax = 0.0f;
                    for (int j = 0; j < 32; j++) { float v = fabsf(xb[j]); if (v > amax) amax = v; }
                    float d = amax / 127.0f;
                    float id = d != 0.0f ? 1.0f / d : 0.0f;
                    dp[b] = xe_f16_to_f32_bits(xe_f32_to_f16_bits(d));
                    int8_t *qs = (int8_t *)(dp + (b == 0u ? 2u : 10u));
                    for (int j = 0; j < 32; j++) qs[j] = (int8_t) roundf(xb[j] * id);
                }
            }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) if (!omp_in_parallel() && m >= 16u)
#endif
        for (size_t r = 0; r < m; r++) {
            const uint8_t *src_r = a_q8 + r * w_row_bytes;
            uint32_t *dst_r = ax + r * npairs * 18u;
            for (size_t p = 0; p < npairs; p++) {
                const uint8_t *b0 = src_r + p * 68u;
                const uint8_t *b1 = b0 + 34u;
                uint16_t hd0, hd1;
                memcpy(&hd0, b0, 2u);
                memcpy(&hd1, b1, 2u);
                uint32_t *dp = dst_r + p * 18u;
                dp[0] = xe_f16_to_f32_bits(hd0);
                dp[1] = xe_f16_to_f32_bits(hd1);
                memcpy(dp +  2u, b0 + 2u, 32u);
                memcpy(dp + 10u, b1 + 2u, 32u);
            }
        }
    }

    if (trace) pack_ms = qwen4_trace_now_ms() - pack_start;
    status = vkResetCommandBuffer(ctx->cmd, 0);
    if (status != VK_SUCCESS) goto done;
    status = vkResetFences(ctx->device, 1, &ctx->fence);
    if (status != VK_SUCCESS) goto done;

    VkDescriptorBufferInfo bis[7] = {
        { ctx->moe_scratch.buffer, 0,     4u      },
        { ctx->moe_scratch.buffer, 0,     4u      },
        { ctx->moe_scratch.buffer, 0,     4u      },
        { ctx->moe_scratch.buffer, 0,     a_bytes },
        { w_imp.buffer,            w_imp.offset, w_bytes },
        { ctx->moe_scratch.buffer, a_aln, c_bytes },
        { ctx->moe_scratch.buffer, a_aln, c_bytes },
    };
    xe_update_descriptors(ctx, 7u, bis);

    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    status = vkBeginCommandBuffer(ctx->cmd, &begin);
    if (status != VK_SUCCESS) goto done;
    vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout,
                            0, 1, &ctx->set, 0, NULL);
    if (device_ts) {
        vkCmdResetQueryPool(ctx->cmd, ctx->moe_timestamps, 0, 2);
        vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->moe_timestamps, 0);
    }
    /* Only the phase-2 variant uses the high half as a row tile; the
     * original shader still gets npairs. Both fields are bounded above. */
    const uint32_t high = phase2_tile_rows ? phase2_tile_rows : (uint32_t)npairs;
    uint32_t pc[2] = { (uint32_t) m, (uint32_t) n | (high << 16) };
    vkCmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
    vkCmdDispatch(ctx->cmd, wg_x, wg_y, 1u);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT };
    vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (device_ts)
        vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->moe_timestamps, 1);
    status = vkEndCommandBuffer(ctx->cmd);
    if (status != VK_SUCCESS) goto done;

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd };
    int work_rc = 0;
    status = xe_submit_work(ctx, map ? &map : NULL, map ? 1u : 0u, &si, ctx->fence, work, arg,
                            &work_rc, sample ? &st : NULL);
    if (ctx->unresolved) goto unlock;
    if (status == VK_SUCCESS && device_ts && xe_timestamps_read(ctx, &device_ms) == VK_ERROR_DEVICE_LOST)
        status = VK_ERROR_DEVICE_LOST;
    if (work_rc) fprintf(stderr, "Vulkan Q8 CPU tail failed: %d\n", work_rc);
    if (status != VK_SUCCESS || work_rc != 0) goto done;

    const float *res = (const float *)((const uint8_t *) ctx->moe_host + a_aln);
    int bad = 0;
    if (is_argmax) {
        for (size_t r = 0; r < m; r++) {
            const float *sr = res + r * n;
            float best_v = -INFINITY;
            int best_i = 0;
            for (size_t j = 0; j < n; j++) {
                float vj = sr[j];
                if (!isfinite(vj)) { bad = 1; break; }
                if (vj > best_v) { best_v = vj; best_i = (int) j; }
            }
            if (bad) break;
            argmax_vals[r] = best_v;
            argmax_ids[r]  = best_i;
        }
    } else {
#if defined(__x86_64__)
        const int copy_avx2 = __builtin_cpu_supports("avx2");
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) reduction(|:bad) if (!omp_in_parallel() && m >= 16u)
#endif
        for (size_t r = 0; r < m; r++) {
            const float *sr = res + r * n;
#if defined(__x86_64__)
            if (copy_avx2) { bad |= xe_copy_check_row_avx2(c + r * ldc, sr, n); continue; }
#endif
            /* PanVK coherent memory is uncached. Burst copy once and validate
             * the cacheable destination rather than reading each float twice. */
            float *dst = c + r * ldc;
            memcpy(dst, sr, n * sizeof(float));
            for (size_t j = 0; j < n; j++) {
                if (!isfinite(dst[j])) { bad = 1; break; }
            }
        }
    }
    if (bad) {
        if (ctx->batch_local_y) ctx->quarantined = 1;
        fprintf(stderr, "Vulkan Q8 nonfinite result: %zu x %zu\n", m, n);
        if (!is_argmax) for (size_t i = 0; i < m*n; ++i) if (!isfinite(c[(i/n)*ldc+i%n])) {
            fprintf(stderr, "first bad row=%zu column=%zu offset=%zu\n", i/n, i%n, a_aln + i*4);
            break;
        }
        goto done;
    }
    g_q8b_successes++;
    if (phase2_tile_rows) g_q8b_tiled_successes++;
    rc = 0;

done:
    if (status != VK_SUCCESS || rc < 0) {
        if (status == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
        if (status != VK_SUCCESS) fprintf(stderr, "xe: batched Q8_0 dispatch failed (%d)\n", status);
        g_q8b_failures++;
        rc = -1;
    }
    if (!in_arena) xe_release_import(ctx, &w_imp);
unlock:
    pthread_mutex_unlock(&g_xe_lock);
    const double end = sample ? qwen4_trace_now_ms() : 0.0;
    if (sample) {
        g_last_coop = (qwen4_xe_coop_timing){
            .cpu_ms = st.cpu_ms,
            .wait_ms = st.wait_ms,
            .device_ms = device_ms,
            .total_ms = end - start,
            .rc = rc,
        };
    }
    if (trace) {
        qwen4_trace_event("xe_dense", start,
            "\"m\":%zu,\"n\":%zu,\"ldc\":%zu,\"k\":%zu,\"full_m\":%zu,\"full_n\":%zu,"
            "\"split\":\"%s\",\"path\":\"%s\",\"rc\":%d,\"prep_ms\":%.6f,\"pack_ms\":%.6f,"
            "\"submit_ms\":%.6f,\"cpu_ms\":%.6f,\"wait_ms\":%.6f,\"device_ms\":%.6f,"
            "\"copy_ms\":%.6f,\"total_ms\":%.6f,\"phase2_tile_rows\":%u",
            m, n, ldc, k, full_m, full_n, ldc != n ? "n" : "m", is_argmax ? "argmax" : a_f32 ? "f32" : "q8",
            rc, (st.start ? st.start : end) - start - pack_ms, pack_ms, st.submit_ms, st.cpu_ms, st.wait_ms,
            device_ms, st.end ? end - st.end : 0, end - start, phase2_tile_rows);
    }
    return rc;
}

int qwen4_xe_dense_q8_0_coop(const uint8_t *a_q8, const uint8_t *b_q8, float *c,
                             size_t m, size_t n, size_t k,
                             int (*work)(void *), void *arg) {
    return xe_dense_q8_0_impl(a_q8, NULL, b_q8, c, m, n, n, k, NULL, NULL, work, arg);
}

int qwen4_xe_dense_q8_0_f32_coop(const float *a_f32, const uint8_t *b_q8, float *c,
                                 size_t m, size_t n, size_t k,
                                 int (*work)(void *), void *arg) {
    return xe_dense_q8_0_impl(NULL, a_f32, b_q8, c, m, n, n, k, NULL, NULL, work, arg);
}

int qwen4_xe_dense_q8_0_ncol_coop(const uint8_t *a_q8, const uint8_t *b_q8, float *c,
                                  size_t m, size_t xe_n, size_t ldc, size_t k,
                                  int (*work)(void *), void *arg) {
    return xe_dense_q8_0_impl(a_q8, NULL, b_q8, c, m, xe_n, ldc, k, NULL, NULL, work, arg);
}

int qwen4_xe_dense_q8_0_f32_ncol_coop(const float *a_f32, const uint8_t *b_q8, float *c,
                                      size_t m, size_t xe_n, size_t ldc, size_t k,
                                      int (*work)(void *), void *arg) {
    return xe_dense_q8_0_impl(NULL, a_f32, b_q8, c, m, xe_n, ldc, k, NULL, NULL, work, arg);
}

int qwen4_xe_argmax_q8_0_f32_coop(const float *a_f32, const uint8_t *b_q8,
                                  size_t m, size_t xe_n, size_t k,
                                  float *out_vals, int *out_ids,
                                  int (*work)(void *), void *arg) {
    return xe_dense_q8_0_impl(NULL, a_f32, b_q8, NULL, m, xe_n, 0u, k, out_vals, out_ids, work, arg);
}

void qwen4_xe_release_moe_arenas(void) {
    if (!g_xe_enabled) return;
    pthread_mutex_lock(&g_xe_lock);
    if (g_xe) xe_free_arenas_locked(g_xe);
    pthread_mutex_unlock(&g_xe_lock);
}

/* One submit per MoE block. Uses pre-populated coherent unified-RAM arenas when
 * available (zero userptr pins or dirty-page marks), or transient host imports. */
static int xe_moe_group(const uint8_t *input, size_t rows, const uint8_t *const weights[3],
                        size_t experts, const qwen4_xe_route *route, size_t count, int q4k_gu,
                        float *out, qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg,
                        const size_t *slots, const float *mix,
                        const float *cpu_parts, const size_t *slot_to_p) {
    const int trace = qwen4_trace_enabled();
    const int sample = trace || qwen4_xe_balance_enabled();
    if (sample) g_last_coop = (qwen4_xe_coop_timing){ .device_ms = -1.0, .rc = 1 };
    const double start = sample ? qwen4_trace_now_ms() : 0;
    double device_ms = -1;
    xe_submit_trace st;
    if (sample) st = (xe_submit_trace){0};
    if (!g_xe_enabled || !input || !weights || !route || !out || rows < 1 || rows > QWEN4_XE_MOE_MAX_ROWS ||
        experts < 1 || experts > QWEN4_XE_MOE_MAX_EXPERTS || count < 1 || count > rows * 8) return 1;
    for (size_t i = 0; i < count; ++i)
        if (route[i].token >= rows || route[i].expert >= experts) return 1;

    xe_mapping *maps[3] = {0};
    xe_import w[3] = {0};
    int in_arena[3] = {0};
    int rc = 1;
    VkResult status = VK_SUCCESS;
    pthread_mutex_lock(&g_xe_lock);
    qwen4_xe_ctx *ctx = xe_get_ctx();
    if (!ctx || !ctx->packed_dot || ctx->quarantined) goto unlock;

    size_t *index = NULL;
    if (slots) {
        index = ctx->moe_index;
        for (size_t j = 0; j < count; ++j) index[j] = SIZE_MAX;
        for (size_t j = 0; j < count; ++j) {
            if (slots[j] >= count || index[slots[j]] != SIZE_MAX || !isfinite(mix[slots[j]])) goto unlock;
            index[slots[j]] = j;
        }
    }

    qwen4_xe_route *tiles = ctx->moe_tiles;
    size_t tile_count = 0;
    for (size_t i = 0; i < count;) {
        size_t j = i + 1;
        while (j < count && route[j].expert == route[i].expert) ++j;
        tiles[tile_count++] = (qwen4_xe_route){(uint32_t)i, (uint32_t)(j-i)};
        i = j;
    }
    const size_t gu_row_bytes = q4k_gu ? (8u * 144u) : (8u * 84u);
    const size_t spans[8] = {rows * 8 * 292, experts * 512 * gu_row_bytes, experts * 512 * gu_row_bytes,
                             experts * 2048 * 2 * 144, (count + tile_count) * sizeof(*route),
                             count * 512 * sizeof(float), count * 2 * 292, count * 2048 * sizeof(float)};
    if (ctx->limits.maxComputeWorkGroupCount[0] < 2048 ||
        ctx->limits.maxComputeWorkGroupCount[1] < count) goto unlock;
    for (unsigned i = 0; i < 3; ++i) {
        if (xe_find_arena(ctx, weights[i], spans[i+1], &w[i])) {
            in_arena[i] = 1;
            continue;
        }
        maps[i] = xe_find_mapping(weights[i], spans[i+1]);
        if (!maps[i] || (ctx->requires_shared_reflink && !maps[i]->shared_reflink)) {
            g_moe_map_skips++;
            goto unlock;
        }
    }
    g_moe_attempts++;
    if (in_arena[0] && in_arena[1] && in_arena[2]) g_moe_arena_hits++;
    for (uint32_t phase = 0; phase < 4; ++phase) if (!ctx->moe_pipeline[phase]) {
        VkSpecializationMapEntry entry = { .constantID = 0, .offset = 0, .size = sizeof(phase) };
        VkSpecializationInfo spec = { .mapEntryCount = 1, .pMapEntries = &entry,
            .dataSize = sizeof(phase), .pData = &phase };
        status = xe_pipeline(ctx, qwen4_xe_moe_spv, sizeof(qwen4_xe_moe_spv), &ctx->moe_pipeline[phase], &spec);
        if (status != VK_SUCCESS) goto done;
    }
    const int device_ts = (timing || sample) && xe_timestamps_ensure(ctx) == VK_SUCCESS;
    if (ctx->quarantined) { status = VK_ERROR_DEVICE_LOST; goto done; }
    /* The scratch regions share one native coherent buffer with disjoint aligned ranges. */
    size_t off[8] = {0}, scratch = 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (i >= 1 && i <= 3) continue;
        off[i] = scratch;
        size_t used;
        if (round_aligned(spans[i], ctx->limits.minStorageBufferOffsetAlignment, &used) != 0) goto done;
        scratch += used;
    }
    double t_import = timing ? xe_now_ms() : 0;
    rc = xe_moe_scratch_ensure(ctx, scratch);
    if (rc) goto done;
    for (unsigned i = 0; i < 3; ++i) {
        if (in_arena[i]) continue;
        rc = xe_import_host(ctx, weights[i], spans[i+1], maps[i]->base, maps[i]->mapped_bytes, &w[i]);
        if (rc) {
            fprintf(stderr, "xe: MoE weight import %u rc=%d offset=%zu bytes=%zu mapping_bytes=%zu\n",
                    i, rc, (size_t)((uintptr_t)weights[i] - (uintptr_t)maps[i]->base), spans[i+1], maps[i]->bytes);
            goto done;
        }
    }
    if (timing) timing->import_ms += xe_now_ms() - t_import;
    rc = -1;
    uint8_t *host = ctx->moe_host;
    memcpy(host, input, spans[0]);
    memcpy(host + off[4], route, count * sizeof(*route));
    memcpy(host + off[4] + count * sizeof(*route), tiles, tile_count * sizeof(*tiles));
    status = vkResetCommandBuffer(ctx->cmd, 0);
    if (status != VK_SUCCESS) goto done;
    status = vkResetFences(ctx->device, 1, &ctx->fence);
    if (status != VK_SUCCESS) goto done;
    VkDescriptorBufferInfo bis[8];
    for (unsigned i = 0; i < 8; ++i) {
        bis[i] = i >= 1 && i <= 3 ? (VkDescriptorBufferInfo){w[i-1].buffer, w[i-1].offset, spans[i]}
                                  : (VkDescriptorBufferInfo){ctx->moe_scratch.buffer, off[i], spans[i]};
    }
    xe_update_descriptors(ctx, 8u, bis);
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    status = vkBeginCommandBuffer(ctx->cmd, &begin);
    if (status != VK_SUCCESS) goto done;
    vkCmdBindDescriptorSets(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline_layout, 0, 1, &ctx->set, 0, NULL);
    if (device_ts) {
        vkCmdResetQueryPool(ctx->cmd, ctx->moe_timestamps, 0, 2);
        vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->moe_timestamps, 0);
    }
    const uint32_t workgroups[] = {256, 2, 512};
    for (uint32_t step = 0; step < 3; ++step) {
        uint32_t phase = (step == 0 && q4k_gu) ? 3u : step;
        vkCmdBindPipeline(ctx->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->moe_pipeline[phase]);
        uint32_t params[] = { phase, (uint32_t)count };
        vkCmdPushConstants(ctx->cmd, ctx->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), params);
        vkCmdDispatch(ctx->cmd, workgroups[step], (uint32_t)(step == 1 ? count : tile_count), 1);
        VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = step == 2 ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_SHADER_READ_BIT };
        vkCmdPipelineBarrier(ctx->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            step == 2 ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    if (device_ts)
        vkCmdWriteTimestamp(ctx->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ctx->moe_timestamps, 1);
    status = vkEndCommandBuffer(ctx->cmd);
    if (status != VK_SUCCESS) goto done;
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &ctx->cmd };
    const double t = timing ? xe_now_ms() : 0;
    int work_rc = 0;
    status = xe_submit_work(ctx, maps, 3, &si, ctx->fence, work, arg, &work_rc, sample ? &st : NULL);
    if (timing) timing->submit_ms += xe_now_ms() - t;
    /* The command can still reference all three import objects and scratch. */
    if (ctx->unresolved) goto unlock;
    if (status != VK_SUCCESS) goto done;
    if (device_ts) {
        VkResult query = xe_timestamps_read(ctx, &device_ms);
        if (query == VK_SUCCESS) {
            if (timing && device_ms >= 0.0) timing->device_ms += device_ms;
        } else if (query == VK_ERROR_DEVICE_LOST || timing) {
            /* Preserve the explicit benchmark API's query-read error path. */
            status = query;
            goto done;
        }
    }
    if (work_rc != 0) goto done;
    const float *result = (const float *)(host + off[7]);
    if (index) {
        /* The fence makes the coherent output visible. Consume it before
         * unlocking/reusing scratch. Preserve CPU top-k accumulation order. */
        int bad = 0;
#if defined(__x86_64__)
        const int reduce_avx2 = __builtin_cpu_supports("avx2");
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && rows >= 16)
#endif
        for (size_t t=0; t<rows; ++t) {
            float *y=out+t*2048;
            const size_t j=t*8;
#if defined(__x86_64__)
            if (reduce_avx2) {
                bad |= xe_moe_reduce8_avx2(y, result, index + j, mix + j);
                continue;
            }
#endif
            for (size_t k=0; k<8; ++k) {
                const float *x=result+index[j+k]*2048;
                const float scale=mix[j+k];
                for (size_t d=0; d<2048; ++d) y[d]+=scale*x[d];
            }
            /* Without finite-math-only, a nonfinite routed contribution cannot
             * produce a finite sum (even a zero scale leaves NaN). */
            for (size_t d=0; d<2048; ++d) if (!isfinite(y[d])) bad = 1;
        }
        if (bad) goto done;
    } else if (slot_to_p && mix) {
        /* Zero-copy cooperative reduction: consumes Iris Xe `result` directly in place from
         * coherent `ctx->moe_host` alongside `cpu_parts`, saving 3.4 GB of intermediate copies! */
        int bad = 0;
        for (size_t i = 0; i < rows * 8u; ++i) {
            if (slot_to_p[i] >= rows * 8u || !isfinite(mix[i])) { bad = 1; break; }
        }
        if (bad) goto done;
#if defined(__x86_64__)
        const int reduce_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && rows >= 16)
#endif
        for (size_t t = 0; t < rows; ++t) {
            float *y = out + t * 2048u;
            const size_t j = t * 8u;
#if defined(__x86_64__)
            if (reduce_avx2) {
                bad |= xe_moe_reduce8_split_avx2(y, result, count, cpu_parts, slot_to_p + j, mix + j);
                continue;
            }
#endif
            for (size_t k = 0; k < 8u; ++k) {
                size_t p = slot_to_p[j + k];
                const float *x = (p < count) ? (result + p * 2048u) : (cpu_parts + (p - count) * 2048u);
                const float scale = mix[j + k];
                for (size_t d = 0; d < 2048u; ++d) {
                    if (!isfinite(x[d])) { bad = 1; break; }
                    y[d] += scale * x[d];
                    if (!isfinite(y[d])) { bad = 1; break; }
                }
            }
        }
        if (bad) goto done;
    } else {
        int bad = 0;
#if defined(__x86_64__)
        const int copy_avx2 = __builtin_cpu_supports("avx2");
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:bad) if (!omp_in_parallel() && count >= 16u)
#endif
        for (size_t r = 0; r < count; ++r) {
#if defined(__x86_64__)
            if (copy_avx2) { bad |= xe_copy_check_row_avx2(out + r * 2048u, result + r * 2048u, 2048u); continue; }
#endif
            for (size_t d = 0; d < 2048u; ++d) if (!isfinite(result[r * 2048u + d])) { bad = 1; break; }
            if (!bad) memcpy(out + r * 2048u, result + r * 2048u, 2048u * sizeof(float));
        }
        if (bad) goto done;
    }
    g_moe_successes++;
    rc = 0;
done:
    if (status != VK_SUCCESS || rc < 0) {
        if (status == VK_ERROR_DEVICE_LOST) ctx->quarantined = 1;
        if (status != VK_SUCCESS) fprintf(stderr, "xe: grouped MoE dispatch failed (%d)\n", status);
        g_moe_failures++;
        rc = -1;
    }
    for (unsigned i = 0; i < 3; ++i) if (!in_arena[i]) xe_release_import(ctx, &w[i]);
unlock:
    pthread_mutex_unlock(&g_xe_lock);
    const double end = sample ? qwen4_trace_now_ms() : 0.0;
    if (sample) {
        g_last_coop = (qwen4_xe_coop_timing){
            .cpu_ms = st.cpu_ms,
            .wait_ms = st.wait_ms,
            .device_ms = device_ms,
            .total_ms = end - start,
            .rc = rc,
        };
    }
    if (trace) {
        qwen4_trace_event("xe_moe", start,
            "\"rows\":%zu,\"experts\":%zu,\"gpu_count\":%zu,\"q4k_gu\":%d,\"rc\":%d,\"prep_ms\":%.6f,"
            "\"submit_ms\":%.6f,\"cpu_ms\":%.6f,\"wait_ms\":%.6f,\"device_ms\":%.6f,"
            "\"reduce_ms\":%.6f,\"total_ms\":%.6f",
            rows, experts, count, q4k_gu, rc, (st.start ? st.start : end) - start,
            st.submit_ms, st.cpu_ms, st.wait_ms, device_ms, st.end ? end - st.end : 0, end - start);
    }
    return rc;
}

int qwen4_xe_moe_group_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3], size_t experts,
                          const qwen4_xe_route *route, size_t count, int q4k_gu, float *out, qwen4_xe_moe_timing *timing) {
    return xe_moe_group(input, rows, weights, experts, route, count, q4k_gu, out, timing, NULL, NULL, NULL, NULL, NULL, NULL);
}

int qwen4_xe_moe_group_coop_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3], size_t experts,
                               const qwen4_xe_route *route, size_t count, int q4k_gu, float *out,
                               qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg) {
    return xe_moe_group(input, rows, weights, experts, route, count, q4k_gu, out, timing, work, arg, NULL, NULL, NULL, NULL);
}

int qwen4_xe_moe_coop_reduce_ex(const uint8_t *input, size_t rows, const uint8_t *const weights[3], size_t experts,
                                const qwen4_xe_route *route, size_t gpu_count, int q4k_gu,
                                const float *cpu_parts, const size_t *slot_to_p,
                                const float *mix, float *out, int (*work)(void *), void *arg) {
    if (rows < 2 || rows > QWEN4_XE_MOE_MAX_ROWS || !slot_to_p || !mix || !out || !work) return 1;
    if (gpu_count < rows * 8u && !cpu_parts) return 1;
    return xe_moe_group(input, rows, weights, experts, route, gpu_count, q4k_gu, out, NULL,
                        work, arg, NULL, mix, cpu_parts, slot_to_p);
}

int qwen4_xe_moe_group(const uint8_t *input, size_t rows, const uint8_t *const weights[3], size_t experts,
                       const qwen4_xe_route *route, size_t count, float *out, qwen4_xe_moe_timing *timing) {
    return xe_moe_group(input, rows, weights, experts, route, count, 0, out, timing, NULL, NULL, NULL, NULL, NULL, NULL);
}

/* The supplied work must execute batched CPU-only projections; callbacks
 * running single-row Xe operations or mutating mappings are not permitted. */
int qwen4_xe_moe_block_ex(const uint8_t *input, size_t rows, const uint8_t *const *weights, size_t experts,
                          const qwen4_xe_route *route, size_t count, int q4k_gu, const size_t *slots, const float *mix,
                          float *out, float *parts, qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg) {
    (void)parts;
    if (rows < 2 || rows > QWEN4_XE_MOE_MAX_ROWS || count != rows*8 || !slots || !mix || !out || !work) return 1;
    return xe_moe_group(input, rows, weights, experts, route, count, q4k_gu, out, timing, work, arg, slots, mix, NULL, NULL);
}

int qwen4_xe_moe_block(const uint8_t *input, size_t rows, const uint8_t *const *weights, size_t experts,
                       const qwen4_xe_route *route, size_t count, const size_t *slots, const float *mix,
                       float *out, float *parts, qwen4_xe_moe_timing *timing, int (*work)(void *), void *arg) {
    return qwen4_xe_moe_block_ex(input, rows, weights, experts, route, count, 0, slots, mix, out, parts, timing, work, arg);
}
