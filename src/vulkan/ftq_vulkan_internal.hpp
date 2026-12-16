// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_VULKAN_INTERNAL_HPP
#define FTQ_VULKAN_INTERNAL_HPP

#include "ftq/ftq_vulkan.h"
#include "../core/ftq_internal.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#define FTQ_VK_RETURN_IF_ERR(expr) do { ftq_status st_ = (expr); if (st_ != FTQ_OK) return st_; } while (0)

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility push(hidden)
#endif

namespace ftq_vulkan_internal {

enum class ShaderId : uint32_t {
    Fwht128F32 = 0,
    Fwht128F16,
    Fwht128ColsF32,
    Fwht128ColsF16,
    DecodeF32,
    DecodeF16,
    PrecomputeI8RowParams,
    DecodeI8,
    CheckI8Overflow,
    GetRows,
    Count
};

enum class LayoutKind : uint32_t {
    Core8 = 0,
    Ext12 = 1
};

struct VkDispatch {
    void *lib_handle = nullptr;
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
    PFN_vkGetDeviceProcAddr   vkGetDeviceProcAddr   = nullptr;

    // Global
    PFN_vkEnumerateInstanceVersion             vkEnumerateInstanceVersion             = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties vkEnumerateInstanceExtensionProperties = nullptr;
    PFN_vkCreateInstance                       vkCreateInstance                       = nullptr;

    // Instance
    PFN_vkDestroyInstance                          vkDestroyInstance                          = nullptr;
    PFN_vkEnumeratePhysicalDevices                 vkEnumeratePhysicalDevices                 = nullptr;
    PFN_vkGetPhysicalDeviceProperties              vkGetPhysicalDeviceProperties              = nullptr;
    PFN_vkGetPhysicalDeviceProperties2             vkGetPhysicalDeviceProperties2             = nullptr;
    PFN_vkGetPhysicalDeviceFeatures                vkGetPhysicalDeviceFeatures                = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2               vkGetPhysicalDeviceFeatures2               = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties        vkGetPhysicalDeviceMemoryProperties        = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties   vkGetPhysicalDeviceQueueFamilyProperties   = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties       vkEnumerateDeviceExtensionProperties       = nullptr;
    PFN_vkCreateDevice                             vkCreateDevice                             = nullptr;

    // Device
    PFN_vkDestroyDevice                vkDestroyDevice                = nullptr;
    PFN_vkGetDeviceQueue               vkGetDeviceQueue               = nullptr;
    PFN_vkCreateBuffer                 vkCreateBuffer                 = nullptr;
    PFN_vkDestroyBuffer                vkDestroyBuffer                = nullptr;
    PFN_vkGetBufferMemoryRequirements  vkGetBufferMemoryRequirements  = nullptr;
    PFN_vkAllocateMemory               vkAllocateMemory               = nullptr;
    PFN_vkFreeMemory                   vkFreeMemory                   = nullptr;
    PFN_vkBindBufferMemory             vkBindBufferMemory             = nullptr;
    PFN_vkMapMemory                    vkMapMemory                    = nullptr;
    PFN_vkUnmapMemory                  vkUnmapMemory                  = nullptr;
    PFN_vkFlushMappedMemoryRanges      vkFlushMappedMemoryRanges      = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateShaderModule           vkCreateShaderModule           = nullptr;
    PFN_vkDestroyShaderModule          vkDestroyShaderModule          = nullptr;
    PFN_vkCreateDescriptorSetLayout    vkCreateDescriptorSetLayout    = nullptr;
    PFN_vkDestroyDescriptorSetLayout   vkDestroyDescriptorSetLayout   = nullptr;
    PFN_vkCreatePipelineLayout         vkCreatePipelineLayout         = nullptr;
    PFN_vkDestroyPipelineLayout        vkDestroyPipelineLayout        = nullptr;
    PFN_vkCreatePipelineCache          vkCreatePipelineCache          = nullptr;
    PFN_vkDestroyPipelineCache         vkDestroyPipelineCache         = nullptr;
    PFN_vkGetPipelineCacheData         vkGetPipelineCacheData         = nullptr;
    PFN_vkCreateComputePipelines       vkCreateComputePipelines       = nullptr;
    PFN_vkDestroyPipeline              vkDestroyPipeline              = nullptr;
    PFN_vkCreateDescriptorPool         vkCreateDescriptorPool         = nullptr;
    PFN_vkDestroyDescriptorPool        vkDestroyDescriptorPool        = nullptr;
    PFN_vkResetDescriptorPool          vkResetDescriptorPool          = nullptr;
    PFN_vkAllocateDescriptorSets       vkAllocateDescriptorSets       = nullptr;
    PFN_vkUpdateDescriptorSets         vkUpdateDescriptorSets         = nullptr;
    PFN_vkCreateCommandPool            vkCreateCommandPool            = nullptr;
    PFN_vkDestroyCommandPool           vkDestroyCommandPool           = nullptr;
    PFN_vkResetCommandPool             vkResetCommandPool             = nullptr;
    PFN_vkAllocateCommandBuffers       vkAllocateCommandBuffers       = nullptr;
    PFN_vkFreeCommandBuffers           vkFreeCommandBuffers           = nullptr;
    PFN_vkBeginCommandBuffer           vkBeginCommandBuffer           = nullptr;
    PFN_vkEndCommandBuffer             vkEndCommandBuffer             = nullptr;
    PFN_vkResetCommandBuffer           vkResetCommandBuffer           = nullptr;
    PFN_vkCreateFence                  vkCreateFence                  = nullptr;
    PFN_vkDestroyFence                 vkDestroyFence                 = nullptr;
    PFN_vkWaitForFences                vkWaitForFences                = nullptr;
    PFN_vkResetFences                  vkResetFences                  = nullptr;
    PFN_vkQueueSubmit                  vkQueueSubmit                  = nullptr;
    PFN_vkQueueWaitIdle                vkQueueWaitIdle                = nullptr;
    PFN_vkCmdBindPipeline              vkCmdBindPipeline              = nullptr;
    PFN_vkCmdBindDescriptorSets        vkCmdBindDescriptorSets        = nullptr;
    PFN_vkCmdPushConstants             vkCmdPushConstants             = nullptr;
    PFN_vkCmdDispatch                  vkCmdDispatch                  = nullptr;
    PFN_vkCmdPipelineBarrier           vkCmdPipelineBarrier           = nullptr;
    PFN_vkCmdCopyBuffer                vkCmdCopyBuffer                = nullptr;
    PFN_vkCmdFillBuffer                vkCmdFillBuffer                = nullptr;
    PFN_vkCmdPushDescriptorSetKHR      vkCmdPushDescriptorSetKHR      = nullptr;
};

struct VulkanBuffer {
    ftq_vulkan_ctx *owner = nullptr;
    VkBuffer        buffer = VK_NULL_HANDLE;
    VkDeviceMemory  memory = VK_NULL_HANDLE;
    VkDeviceSize    size   = 0;
    void           *mapped = nullptr;
    bool            device_local = false;
    bool            host_visible = false;

    VulkanBuffer() = default;
    VulkanBuffer(const VulkanBuffer &) = delete;
    VulkanBuffer &operator=(const VulkanBuffer &) = delete;
    VulkanBuffer(VulkanBuffer &&o) noexcept { *this = std::move(o); }
    VulkanBuffer &operator=(VulkanBuffer &&o) noexcept {
        if (this != &o) {
            release();
            owner = o.owner;
            buffer = o.buffer;
            memory = o.memory;
            size = o.size;
            mapped = o.mapped;
            device_local = o.device_local;
            host_visible = o.host_visible;
            o.owner = nullptr;
            o.buffer = VK_NULL_HANDLE;
            o.memory = VK_NULL_HANDLE;
            o.size = 0;
            o.mapped = nullptr;
            o.device_local = false;
            o.host_visible = false;
        }
        return *this;
    }
    ~VulkanBuffer() { release(); }

    void release();
};

struct PipelineKey {
    uint32_t shader_id = 0;
    uint32_t spec0     = 0;
    uint32_t spec1     = 0;
    uint32_t spec2     = 0;
    uint32_t spec3     = 0;

    bool operator==(const PipelineKey &o) const {
        return shader_id == o.shader_id && spec0 == o.spec0 && spec1 == o.spec1 &&
               spec2 == o.spec2 && spec3 == o.spec3;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey &k) const noexcept {
        size_t h = std::hash<uint32_t>{}(k.shader_id);
        auto mix = [&](uint32_t v) {
            h ^= std::hash<uint32_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        };
        mix(k.spec0);
        mix(k.spec1);
        mix(k.spec2);
        mix(k.spec3);
        return h;
    }
};

struct PipelineBundle {
    VkPipeline       pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    LayoutKind       kind     = LayoutKind::Core8;
};

struct SsboBinding {
    VkDescriptorBufferInfo info{};
    uint32_t               byte_delta = 0;
};

struct I8RowParamsCache {
    std::atomic<bool> ready{false};
    std::mutex        mu;
    VulkanBuffer      buf;
};

enum I8GridMode : uint32_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible  = 1u,
    i8_grid_mixed         = 2u,
};

// Helper prototypes (implemented in ftq_vulkan_context.cpp)
ftq_status alloc_buffer(ftq_vulkan_ctx *ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                        VkMemoryPropertyFlags preferred_props, VkMemoryPropertyFlags required_props,
                        bool persistent_map, VulkanBuffer &out_buf);
ftq_status upload_to_device_buffer(ftq_vulkan_ctx *ctx, const void *src, VkDeviceSize bytes,
                                   VkBufferUsageFlags usage, VulkanBuffer &out_buf);
ftq_status download_from_device_buffer(ftq_vulkan_ctx *ctx, const VulkanBuffer &src_buf,
                                       VkDeviceSize offset, void *dst, VkDeviceSize bytes);

ftq_status make_ssbo_binding(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                             uint64_t required_bytes, uint64_t required_align,
                             SsboBinding *out_bind);
ftq_status validate_2d_buffer_span(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                                   uint32_t nrows, uint32_t ncols, size_t elem_size,
                                   ptrdiff_t row_stride_bytes, size_t required_align,
                                   uint64_t *out_span);

ftq_status get_pipeline(ftq_vulkan_ctx *ctx, ShaderId shader, LayoutKind layout_kind,
                        const uint32_t *spec_vals, uint32_t n_spec, PipelineBundle *out_bundle);

using SyncEncodeFn = ftq_status (*)(ftq_vulkan_encoder *enc, void *user);
ftq_status run_sync_encode(ftq_vulkan_ctx *ctx, SyncEncodeFn fn, void *user);

uint32_t builtin_lut_u32_offset(uint8_t lut_kind);

} // namespace ftq_vulkan_internal

struct ftq_vulkan_ctx {
    ftq_vulkan_internal::VkDispatch vk{};
    bool                            owns_instance = false;
    bool                            owns_device   = false;
    bool                            is_external   = false;

    VkInstance       instance           = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device    = VK_NULL_HANDLE;
    VkDevice         device             = VK_NULL_HANDLE;
    VkQueue          compute_queue      = VK_NULL_HANDLE;
    uint32_t         queue_family_index = 0;

    ftq_vulkan_device_info               info{};
    VkPhysicalDeviceMemoryProperties     mem_props{};

    // Standalone queue/submit synchronization
    std::mutex      queue_mu;
    VkCommandPool   sync_cmd_pool = VK_NULL_HANDLE;

    // Built-in LUT GPU buffer (all 4 half2 LUTs packed, 12288 B, host-visible so external never submits)
    ftq_vulkan_internal::VulkanBuffer builtin_lut_buf;
    // 16-byte dummy buffer for optional absent bindings
    ftq_vulkan_internal::VulkanBuffer dummy_buf;

    // Pipeline infrastructure
    std::mutex                                                                   pipe_mu;
    VkDescriptorSetLayout                                                        dsl_core8  = VK_NULL_HANDLE;
    VkDescriptorSetLayout                                                        dsl_ext12  = VK_NULL_HANDLE;
    VkPipelineLayout                                                             pl_core8   = VK_NULL_HANDLE;
    VkPipelineLayout                                                             pl_ext12   = VK_NULL_HANDLE;
    VkPipelineCache                                                              pipe_cache = VK_NULL_HANDLE;
    VkShaderModule                                                               modules[(size_t)ftq_vulkan_internal::ShaderId::Count]{};
    std::unordered_map<ftq_vulkan_internal::PipelineKey, VkPipeline, ftq_vulkan_internal::PipelineKeyHash> pipelines;
};

struct ftq_vulkan_tensor {
    ftq_vulkan_ctx *owner = nullptr;
    ftq_format      fmt{};
    uint32_t        pr = 0;
    uint32_t        pc = 0;
    uint32_t        lut_entries = 0;
    uint32_t        lut_shift   = 0;
    uint32_t        lut_mask    = 0;
    bool            is_row_tile = false;
    bool            has_rot_in  = false;
    bool            has_rot_out = false;
    bool            is_var_rate = false;
    bool            is_custom_lut = false;

    // Owned storage when created via ftq_vulkan_tensor_create()
    ftq_vulkan_internal::VulkanBuffer owned_blob;

    // Active blob span (either owned_blob or caller-borrowed buffer)
    ftq_vulkan_buffer blob_buf{};
    uint64_t          payload_rel_off   = 0;
    uint64_t          payload_bytes     = 0;
    uint64_t          scales_rel_off    = 0;
    uint64_t          scales_bytes      = 0;
    uint64_t          lut_rel_off       = 0;
    uint64_t          lut_bytes         = 0;
    uint64_t          signs_in_rel_off  = 0;
    uint64_t          signs_in_bytes    = 0;
    uint64_t          signs_out_rel_off = 0;
    uint64_t          signs_out_bytes   = 0;
    uint64_t          row_meta_rel_off  = 0;
    uint64_t          row_meta_bytes    = 0;

    // Static rate info (nominal for var-rate)
    uint16_t static_nc         = 0;
    uint16_t static_fb         = 0;
    float    static_fine_delta = 0.0f;

    // W8A8 / INT8 eligibility & overflow state
    ftq_vulkan_internal::I8GridMode i8_grid_mode = ftq_vulkan_internal::i8_grid_none_eligible;
    bool     may_have_i8_grid_overflow = false;
    bool     has_actual_i8_overflow    = false;
    bool     w8a8_eligible             = false;
    bool     fp16_mma_safe             = false;

    // Tiny host-visible-coherent per-tile-row eligibility buffer (4B per tile-row) for mixed var-rate dequant_i8
    ftq_vulkan_internal::VulkanBuffer tile_row_i8_eligible_buf;
    // Cached per-row I8RowParam buffers for [0]=logical, [1]=padded
    std::shared_ptr<ftq_vulkan_internal::I8RowParamsCache> i8_params[2];
};

struct ftq_vulkan_moe_table {
    ftq_vulkan_ctx   *owner      = nullptr;
    uint32_t          n_slots    = 0;
    uint32_t          rows       = 0;
    uint32_t          cols       = 0;
    uint32_t          pr_max     = 0;
    uint32_t          pc_max     = 0;
    ftq_vulkan_buffer blob_buf{};
    // Host-visible-coherent array of GPU slot descriptors + W8A8/rot flags
    ftq_vulkan_internal::VulkanBuffer slot_meta_buf;
    bool              w8a8_eligible = false;
    bool              shared_rot_in = false;
    bool              shared_rot_out = false;
};

struct ftq_vulkan_encoder {
    ftq_vulkan_ctx   *owner     = nullptr;
    VkCommandBuffer   cmd       = VK_NULL_HANDLE;
    bool              recording = false;

    // Optional caller-provided scratch buffer
    ftq_vulkan_buffer user_scratch{};
    VkDeviceSize      user_scratch_cursor = 0;

    // Internal scratch pool (kept alive until retire())
    std::vector<ftq_vulkan_internal::VulkanBuffer> used_scratches;
    std::vector<ftq_vulkan_internal::VulkanBuffer> free_scratches;

    // Pooled descriptor sets (fallback when VK_KHR_push_descriptor is unavailable)
    std::vector<VkDescriptorPool> used_pools;
    std::vector<VkDescriptorPool> free_pools;
    VkDescriptorPool              active_pool      = VK_NULL_HANDLE;
    uint32_t                      active_pool_sets = 0;
};

namespace ftq_vulkan_internal {

ftq_status encoder_checkout_scratch(ftq_vulkan_encoder *enc, VkDeviceSize bytes, VkDeviceSize align,
                                    ftq_vulkan_buffer *out_buf);
void       encoder_compute_barrier(ftq_vulkan_encoder *enc);
ftq_status encoder_bind_and_dispatch(ftq_vulkan_encoder *enc,
                                     ShaderId shader, LayoutKind layout_kind,
                                     const uint32_t *spec_vals, uint32_t n_spec,
                                     const VkDescriptorBufferInfo *bindings, uint32_t n_bindings,
                                     const void *push_data, uint32_t push_bytes,
                                     uint32_t gx, uint32_t gy, uint32_t gz);

} // namespace ftq_vulkan_internal

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility pop
#endif

#endif /* FTQ_VULKAN_INTERNAL_HPP */
