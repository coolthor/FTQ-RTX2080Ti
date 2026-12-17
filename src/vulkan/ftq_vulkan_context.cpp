// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"
#include "ftq_vulkan_spv_embedded.hpp"

#include <cctype>
#include <cstdlib>
#include <cstring>

using namespace ftq_vulkan_internal;

namespace ftq_vulkan_internal {

namespace {

bool is_zero_bytes(const void *ptr, size_t n) {
    const auto *p = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0u) return false;
    }
    return true;
}

template <typename FnPtr>
bool load_inst_fn(PFN_vkGetInstanceProcAddr getter, VkInstance inst, const char *name, FnPtr &out) {
    out = reinterpret_cast<FnPtr>(getter(inst, name));
    return out != nullptr;
}

template <typename FnPtr>
bool load_dev_fn(PFN_vkGetDeviceProcAddr getter, VkDevice dev, const char *name, FnPtr &out) {
    out = reinterpret_cast<FnPtr>(getter(dev, name));
    return out != nullptr;
}

bool load_global_dispatch(VkDispatch &vk, PFN_vkGetInstanceProcAddr gipa) {
    vk.vkGetInstanceProcAddr = gipa;
    if (!gipa) return false;
    load_inst_fn(gipa, VK_NULL_HANDLE, "vkEnumerateInstanceVersion", vk.vkEnumerateInstanceVersion);
    if (!load_inst_fn(gipa, VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties", vk.vkEnumerateInstanceExtensionProperties))
        return false;
    if (!load_inst_fn(gipa, VK_NULL_HANDLE, "vkCreateInstance", vk.vkCreateInstance))
        return false;
    return true;
}

bool load_instance_dispatch(VkDispatch &vk, VkInstance inst) {
    auto g = vk.vkGetInstanceProcAddr;
    if (!g || inst == VK_NULL_HANDLE) return false;
    bool ok = true;
    ok &= load_inst_fn(g, inst, "vkDestroyInstance", vk.vkDestroyInstance);
    ok &= load_inst_fn(g, inst, "vkEnumeratePhysicalDevices", vk.vkEnumeratePhysicalDevices);
    ok &= load_inst_fn(g, inst, "vkGetPhysicalDeviceProperties", vk.vkGetPhysicalDeviceProperties);
    ok &= load_inst_fn(g, inst, "vkGetPhysicalDeviceFeatures", vk.vkGetPhysicalDeviceFeatures);
    ok &= load_inst_fn(g, inst, "vkGetPhysicalDeviceMemoryProperties", vk.vkGetPhysicalDeviceMemoryProperties);
    ok &= load_inst_fn(g, inst, "vkGetPhysicalDeviceQueueFamilyProperties", vk.vkGetPhysicalDeviceQueueFamilyProperties);
    ok &= load_inst_fn(g, inst, "vkEnumerateDeviceExtensionProperties", vk.vkEnumerateDeviceExtensionProperties);
    ok &= load_inst_fn(g, inst, "vkCreateDevice", vk.vkCreateDevice);
    load_inst_fn(g, inst, "vkGetPhysicalDeviceProperties2", vk.vkGetPhysicalDeviceProperties2);
    if (!vk.vkGetPhysicalDeviceProperties2)
        load_inst_fn(g, inst, "vkGetPhysicalDeviceProperties2KHR", vk.vkGetPhysicalDeviceProperties2);
    load_inst_fn(g, inst, "vkGetPhysicalDeviceFeatures2", vk.vkGetPhysicalDeviceFeatures2);
    if (!vk.vkGetPhysicalDeviceFeatures2)
        load_inst_fn(g, inst, "vkGetPhysicalDeviceFeatures2KHR", vk.vkGetPhysicalDeviceFeatures2);
    if (!vk.vkGetDeviceProcAddr)
        load_inst_fn(g, inst, "vkGetDeviceProcAddr", vk.vkGetDeviceProcAddr);
    return ok && vk.vkGetDeviceProcAddr != nullptr;
}

bool load_device_dispatch(VkDispatch &vk, VkDevice dev) {
    auto g = vk.vkGetDeviceProcAddr;
    if (!g || dev == VK_NULL_HANDLE) return false;
    bool ok = true;
    ok &= load_dev_fn(g, dev, "vkDestroyDevice", vk.vkDestroyDevice);
    ok &= load_dev_fn(g, dev, "vkGetDeviceQueue", vk.vkGetDeviceQueue);
    ok &= load_dev_fn(g, dev, "vkCreateBuffer", vk.vkCreateBuffer);
    ok &= load_dev_fn(g, dev, "vkDestroyBuffer", vk.vkDestroyBuffer);
    ok &= load_dev_fn(g, dev, "vkGetBufferMemoryRequirements", vk.vkGetBufferMemoryRequirements);
    ok &= load_dev_fn(g, dev, "vkAllocateMemory", vk.vkAllocateMemory);
    ok &= load_dev_fn(g, dev, "vkFreeMemory", vk.vkFreeMemory);
    ok &= load_dev_fn(g, dev, "vkBindBufferMemory", vk.vkBindBufferMemory);
    ok &= load_dev_fn(g, dev, "vkMapMemory", vk.vkMapMemory);
    ok &= load_dev_fn(g, dev, "vkUnmapMemory", vk.vkUnmapMemory);
    ok &= load_dev_fn(g, dev, "vkFlushMappedMemoryRanges", vk.vkFlushMappedMemoryRanges);
    ok &= load_dev_fn(g, dev, "vkInvalidateMappedMemoryRanges", vk.vkInvalidateMappedMemoryRanges);
    ok &= load_dev_fn(g, dev, "vkCreateShaderModule", vk.vkCreateShaderModule);
    ok &= load_dev_fn(g, dev, "vkDestroyShaderModule", vk.vkDestroyShaderModule);
    ok &= load_dev_fn(g, dev, "vkCreateDescriptorSetLayout", vk.vkCreateDescriptorSetLayout);
    ok &= load_dev_fn(g, dev, "vkDestroyDescriptorSetLayout", vk.vkDestroyDescriptorSetLayout);
    ok &= load_dev_fn(g, dev, "vkCreatePipelineLayout", vk.vkCreatePipelineLayout);
    ok &= load_dev_fn(g, dev, "vkDestroyPipelineLayout", vk.vkDestroyPipelineLayout);
    ok &= load_dev_fn(g, dev, "vkCreatePipelineCache", vk.vkCreatePipelineCache);
    ok &= load_dev_fn(g, dev, "vkDestroyPipelineCache", vk.vkDestroyPipelineCache);
    ok &= load_dev_fn(g, dev, "vkGetPipelineCacheData", vk.vkGetPipelineCacheData);
    ok &= load_dev_fn(g, dev, "vkCreateComputePipelines", vk.vkCreateComputePipelines);
    ok &= load_dev_fn(g, dev, "vkDestroyPipeline", vk.vkDestroyPipeline);
    ok &= load_dev_fn(g, dev, "vkCreateDescriptorPool", vk.vkCreateDescriptorPool);
    ok &= load_dev_fn(g, dev, "vkDestroyDescriptorPool", vk.vkDestroyDescriptorPool);
    ok &= load_dev_fn(g, dev, "vkResetDescriptorPool", vk.vkResetDescriptorPool);
    ok &= load_dev_fn(g, dev, "vkAllocateDescriptorSets", vk.vkAllocateDescriptorSets);
    ok &= load_dev_fn(g, dev, "vkUpdateDescriptorSets", vk.vkUpdateDescriptorSets);
    ok &= load_dev_fn(g, dev, "vkCreateCommandPool", vk.vkCreateCommandPool);
    ok &= load_dev_fn(g, dev, "vkDestroyCommandPool", vk.vkDestroyCommandPool);
    ok &= load_dev_fn(g, dev, "vkResetCommandPool", vk.vkResetCommandPool);
    ok &= load_dev_fn(g, dev, "vkAllocateCommandBuffers", vk.vkAllocateCommandBuffers);
    ok &= load_dev_fn(g, dev, "vkFreeCommandBuffers", vk.vkFreeCommandBuffers);
    ok &= load_dev_fn(g, dev, "vkBeginCommandBuffer", vk.vkBeginCommandBuffer);
    ok &= load_dev_fn(g, dev, "vkEndCommandBuffer", vk.vkEndCommandBuffer);
    ok &= load_dev_fn(g, dev, "vkResetCommandBuffer", vk.vkResetCommandBuffer);
    ok &= load_dev_fn(g, dev, "vkCreateFence", vk.vkCreateFence);
    ok &= load_dev_fn(g, dev, "vkDestroyFence", vk.vkDestroyFence);
    ok &= load_dev_fn(g, dev, "vkWaitForFences", vk.vkWaitForFences);
    ok &= load_dev_fn(g, dev, "vkResetFences", vk.vkResetFences);
    ok &= load_dev_fn(g, dev, "vkQueueSubmit", vk.vkQueueSubmit);
    ok &= load_dev_fn(g, dev, "vkQueueWaitIdle", vk.vkQueueWaitIdle);
    ok &= load_dev_fn(g, dev, "vkCmdBindPipeline", vk.vkCmdBindPipeline);
    ok &= load_dev_fn(g, dev, "vkCmdBindDescriptorSets", vk.vkCmdBindDescriptorSets);
    ok &= load_dev_fn(g, dev, "vkCmdPushConstants", vk.vkCmdPushConstants);
    ok &= load_dev_fn(g, dev, "vkCmdDispatch", vk.vkCmdDispatch);
    ok &= load_dev_fn(g, dev, "vkCmdPipelineBarrier", vk.vkCmdPipelineBarrier);
    ok &= load_dev_fn(g, dev, "vkCmdCopyBuffer", vk.vkCmdCopyBuffer);
    ok &= load_dev_fn(g, dev, "vkCmdFillBuffer", vk.vkCmdFillBuffer);
    load_dev_fn(g, dev, "vkCmdPushDescriptorSetKHR", vk.vkCmdPushDescriptorSetKHR);
    return ok;
}

bool parse_uuid_str(const char *s, uint8_t out[16]) {
    if (!s || !*s) return false;
    if (std::strncmp(s, "GPU-", 4) == 0 || std::strncmp(s, "gpu-", 4) == 0) s += 4;
    char hex[32];
    size_t n = 0;
    for (const char *p = s; *p; ++p) {
        if (*p == '-' || *p == ' ') continue;
        if (!std::isxdigit(static_cast<unsigned char>(*p)) || n >= 32u) return false;
        hex[n++] = *p;
    }
    if (n != 32u) return false;
    auto hexval = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return uint8_t(c - '0');
        if (c >= 'a' && c <= 'f') return uint8_t(10 + (c - 'a'));
        return uint8_t(10 + (c - 'A'));
    };
    for (size_t i = 0; i < 16u; ++i) {
        out[i] = uint8_t((hexval(hex[2u * i]) << 4u) | hexval(hex[2u * i + 1u]));
    }
    return true;
}

uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties &mp,
                          uint32_t type_bits,
                          VkMemoryPropertyFlags preferred,
                          VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & preferred) == preferred) {
            return i;
        }
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool has_ext(const std::vector<VkExtensionProperties> &exts, const char *name) {
    for (const auto &e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

void query_physical_device_info(ftq_vulkan_ctx *ctx, const ftq_vulkan_features &enabled_feats) {
    VkPhysicalDeviceProperties props{};
    ctx->vk.vkGetPhysicalDeviceProperties(ctx->physical_device, &props);
    ctx->vk.vkGetPhysicalDeviceMemoryProperties(ctx->physical_device, &ctx->mem_props);

    std::memset(&ctx->info, 0, sizeof(ctx->info));
    ctx->info.struct_size = sizeof(ctx->info);
    ctx->info.abi_version = FTQ_VULKAN_ABI_VERSION;
    std::snprintf(ctx->info.device_name, sizeof(ctx->info.device_name), "%s", props.deviceName);
    ctx->info.vendor_id = props.vendorID;
    ctx->info.device_id = props.deviceID;
    ctx->info.api_version = props.apiVersion;
    ctx->info.driver_version = props.driverVersion;
    ctx->info.max_compute_shared_memory_size = props.limits.maxComputeSharedMemorySize;
    ctx->info.max_storage_buffer_range = props.limits.maxStorageBufferRange;
    ctx->info.min_storage_buffer_offset_alignment = props.limits.minStorageBufferOffsetAlignment;
    ctx->info.max_push_constants_size = props.limits.maxPushConstantsSize;
    ctx->info.is_external = ctx->is_external ? 1u : 0u;
    ctx->info.active_features = enabled_feats;

    // Detect UMA (all memory types are host visible, or integrated GPU with device-local+host-visible heap)
    bool any_dev_only = false;
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = ctx->mem_props.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            any_dev_only = true;
            break;
        }
    }
    ctx->info.is_uma = (!any_dev_only || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 1u : 0u;

    ctx->info.subgroup_size = 32u;
    if (ctx->vk.vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceIDProperties id_props{};
        id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        sg_props.pNext = &id_props;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg_props;
        ctx->vk.vkGetPhysicalDeviceProperties2(ctx->physical_device, &p2);
        std::memcpy(ctx->info.device_uuid, id_props.deviceUUID, 16u);
        if (sg_props.subgroupSize != 0u) {
            ctx->info.subgroup_size = sg_props.subgroupSize;
        }
        // Only advertise subgroup shuffle/arithmetic if hardware also reports the bits
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u)
            ctx->info.active_features.subgroup_shuffle = 0u;
        if ((sg_props.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) == 0u)
            ctx->info.active_features.subgroup_arithmetic = 0u;
    }
    if (!ctx->vk.vkCmdPushDescriptorSetKHR) {
        ctx->info.active_features.push_descriptor = 0u;
    }
}

ftq_status init_builtin_luts(ftq_vulkan_ctx *ctx) {
    // Pack all 4 built-in half2 LUTs into one 12288-byte host-visible buffer:
    //   [0..4096)    INT8_1024 -> 1024 x half2
    //   [4096..6144) INT8_512  ->  512 x half2
    //   [6144..10240) FP16_1024 -> 1024 x half2
    //   [10240..12288) FP16_512 ->  512 x half2
    constexpr VkDeviceSize kTotalBytes = 12288u;
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, kTotalBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, ctx->builtin_lut_buf));

    auto *dst = static_cast<uint32_t *>(ctx->builtin_lut_buf.mapped);
    auto pack_i8_table = [](const int8_t *src, uint32_t entries, uint32_t *out) {
        for (uint32_t i = 0; i < entries; ++i) {
            float a = static_cast<float>(src[2u * i + 0u]) * (1.0f / 64.0f);
            float b = static_cast<float>(src[2u * i + 1u]) * (1.0f / 64.0f);
            uint16_t ha = ftq_internal::fp32_to_fp16(a);
            uint16_t hb = ftq_internal::fp32_to_fp16(b);
            out[i] = static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16u);
        }
    };
    pack_i8_table(ftq_builtin_lut_int8_1024(), 1024u, dst + 0u);
    pack_i8_table(ftq_builtin_lut_int8_512(),  512u,  dst + 1024u);
    std::memcpy(dst + 1536u, ftq_builtin_lut_fp16_1024(), 4096u);
    std::memcpy(dst + 2560u, ftq_builtin_lut_fp16_512(),  2048u);

    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, 64u,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, ctx->dummy_buf));
    std::memset(ctx->dummy_buf.mapped, 0, 64u);
    return FTQ_OK;
}

ftq_status init_layouts_and_cache(ftq_vulkan_ctx *ctx) {
    auto make_layout = [&](uint32_t n_bindings, VkDescriptorSetLayout *out_dsl, VkPipelineLayout *out_pl) -> ftq_status {
        std::vector<VkDescriptorSetLayoutBinding> bindings(n_bindings);
        for (uint32_t i = 0; i < n_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1u;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        if (ctx->info.active_features.push_descriptor != 0u) {
            dsl_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        }
        dsl_ci.bindingCount = n_bindings;
        dsl_ci.pBindings = bindings.data();
        if (ctx->vk.vkCreateDescriptorSetLayout(ctx->device, &dsl_ci, nullptr, out_dsl) != VK_SUCCESS) {
            return FTQ_ERROR_BACKEND;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0u;
        pcr.size = 128u;
        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1u;
        pl_ci.pSetLayouts = out_dsl;
        pl_ci.pushConstantRangeCount = 1u;
        pl_ci.pPushConstantRanges = &pcr;
        if (ctx->vk.vkCreatePipelineLayout(ctx->device, &pl_ci, nullptr, out_pl) != VK_SUCCESS) {
            return FTQ_ERROR_BACKEND;
        }
        return FTQ_OK;
    };

    FTQ_VK_RETURN_IF_ERR(make_layout(8u, &ctx->dsl_core8, &ctx->pl_core8));
    FTQ_VK_RETURN_IF_ERR(make_layout(12u, &ctx->dsl_ext12, &ctx->pl_ext12));

    VkPipelineCacheCreateInfo pc_ci{};
    pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    if (ctx->vk.vkCreatePipelineCache(ctx->device, &pc_ci, nullptr, &ctx->pipe_cache) != VK_SUCCESS) {
        return FTQ_ERROR_BACKEND;
    }
    return FTQ_OK;
}

void get_spv_code(ShaderId id, const uint32_t **out_words, size_t *out_count) {
    using namespace ftq_vulkan_spv;
    switch (id) {
    case ShaderId::Fwht128F32:           *out_words = k_fwht128_words; *out_count = k_fwht128_word_count; return;
    case ShaderId::Fwht128F16:           *out_words = k_fwht128_f16_words; *out_count = k_fwht128_f16_word_count; return;
    case ShaderId::Fwht128ColsF32:       *out_words = k_fwht128_cols_words; *out_count = k_fwht128_cols_word_count; return;
    case ShaderId::Fwht128ColsF16:       *out_words = k_fwht128_cols_f16_words; *out_count = k_fwht128_cols_f16_word_count; return;
    case ShaderId::DecodeF32:            *out_words = k_decode_f32_words; *out_count = k_decode_f32_word_count; return;
    case ShaderId::DecodeF16:            *out_words = k_decode_f16_words; *out_count = k_decode_f16_word_count; return;
    case ShaderId::PrecomputeI8RowParams:*out_words = k_precompute_i8_row_params_words; *out_count = k_precompute_i8_row_params_word_count; return;
    case ShaderId::DecodeI8:             *out_words = k_decode_i8_words; *out_count = k_decode_i8_word_count; return;
    case ShaderId::CheckI8Overflow:      *out_words = k_check_i8_overflow_words; *out_count = k_check_i8_overflow_word_count; return;
    case ShaderId::GetRows:              *out_words = k_get_rows_words; *out_count = k_get_rows_word_count; return;
    case ShaderId::CopyPad2DF32:         *out_words = k_copy_pad_2d_words; *out_count = k_copy_pad_2d_word_count; return;
    case ShaderId::CopyPad2DF16:         *out_words = k_copy_pad_2d_f16_words; *out_count = k_copy_pad_2d_f16_word_count; return;
    case ShaderId::GemvF32:              *out_words = k_gemv_words; *out_count = k_gemv_word_count; return;
    case ShaderId::GemvF16:              *out_words = k_gemv_f16_words; *out_count = k_gemv_f16_word_count; return;
    case ShaderId::GemmTiledF32:         *out_words = k_gemm_tiled_words; *out_count = k_gemm_tiled_word_count; return;
    case ShaderId::Epilogue:             *out_words = k_epilogue_words; *out_count = k_epilogue_word_count; return;
    case ShaderId::MoeRouteMap:          *out_words = k_moe_route_map_words; *out_count = k_moe_route_map_word_count; return;
    case ShaderId::MoeFwhtPre:           *out_words = k_moe_fwht_pre_words; *out_count = k_moe_fwht_pre_word_count; return;
    case ShaderId::MoeFwhtPost:          *out_words = k_moe_fwht_post_words; *out_count = k_moe_fwht_post_word_count; return;
    case ShaderId::MoeGemv:              *out_words = k_moe_gemv_words; *out_count = k_moe_gemv_word_count; return;
    case ShaderId::MoeGemm:              *out_words = k_moe_gemm_words; *out_count = k_moe_gemm_word_count; return;
    case ShaderId::MoeWeightedReduce:    *out_words = k_moe_weighted_reduce_words; *out_count = k_moe_weighted_reduce_word_count; return;
    case ShaderId::MoeCheckSharedSigns:  *out_words = k_moe_check_shared_signs_words; *out_count = k_moe_check_shared_signs_word_count; return;
    case ShaderId::MoeZeroMissing:       *out_words = k_moe_zero_missing_words; *out_count = k_moe_zero_missing_word_count; return;
    default:                             *out_words = nullptr; *out_count = 0; return;
    }
}

ftq_status create_standalone_context(int device_index, const uint8_t *req_uuid, ftq_vulkan_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;

    ftq_vulkan_ctx *ctx = new (std::nothrow) ftq_vulkan_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;
    auto cleanup = [&](ftq_status st) {
        ftq_vulkan_destroy(ctx);
        return st;
    };

    if (!load_global_dispatch(ctx->vk, vkGetInstanceProcAddr)) {
        return cleanup(FTQ_ERROR_UNSUPPORTED);
    }

    uint32_t inst_ver = VK_API_VERSION_1_0;
    if (ctx->vk.vkEnumerateInstanceVersion) {
        ctx->vk.vkEnumerateInstanceVersion(&inst_ver);
    }
    if (inst_ver < VK_API_VERSION_1_2) {
        return cleanup(FTQ_ERROR_UNSUPPORTED);
    }

    uint32_t ext_count = 0;
    ctx->vk.vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> inst_exts(ext_count);
    if (ext_count > 0u) {
        ctx->vk.vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, inst_exts.data());
    }

    std::vector<const char *> enabled_inst_exts;
    VkInstanceCreateFlags inst_flags = 0;
    if (has_ext(inst_exts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        enabled_inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    if (has_ext(inst_exts, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
        enabled_inst_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "FTQ";
    app_info.applicationVersion = 1;
    app_info.pEngineName = "FTQ";
    app_info.engineVersion = 1;
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.flags = inst_flags;
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = static_cast<uint32_t>(enabled_inst_exts.size());
    ici.ppEnabledExtensionNames = enabled_inst_exts.data();

    if (ctx->vk.vkCreateInstance(&ici, nullptr, &ctx->instance) != VK_SUCCESS) {
        return cleanup(FTQ_ERROR_BACKEND);
    }
    ctx->owns_instance = true;
    if (!load_instance_dispatch(ctx->vk, ctx->instance)) {
        return cleanup(FTQ_ERROR_BACKEND);
    }

    uint32_t pd_count = 0;
    ctx->vk.vkEnumeratePhysicalDevices(ctx->instance, &pd_count, nullptr);
    if (pd_count == 0u) return cleanup(FTQ_ERROR_UNSUPPORTED);
    std::vector<VkPhysicalDevice> pds(pd_count);
    ctx->vk.vkEnumeratePhysicalDevices(ctx->instance, &pd_count, pds.data());

    // Resolve target physical device
    uint8_t env_uuid[16]{};
    bool use_uuid = (req_uuid != nullptr);
    if (use_uuid) {
        std::memcpy(env_uuid, req_uuid, 16u);
    } else if (device_index < 0) {
        if (const char *u = std::getenv("FTQ_VULKAN_DEVICE_UUID")) {
            if (!parse_uuid_str(u, env_uuid)) return cleanup(FTQ_ERROR_INVALID_ARG);
            use_uuid = true;
        } else if (const char *idx_s = std::getenv("FTQ_VULKAN_DEVICE")) {
            char *end = nullptr;
            long v = std::strtol(idx_s, &end, 10);
            if (!end || *end != '\0' || v < 0 || static_cast<uint32_t>(v) >= pd_count) {
                return cleanup(FTQ_ERROR_INVALID_ARG);
            }
            device_index = static_cast<int>(v);
        }
    }

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    if (use_uuid) {
        if (!ctx->vk.vkGetPhysicalDeviceProperties2) return cleanup(FTQ_ERROR_UNSUPPORTED);
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceIDProperties idp{};
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &idp;
            ctx->vk.vkGetPhysicalDeviceProperties2(pd, &p2);
            if (std::memcmp(idp.deviceUUID, env_uuid, 16u) == 0) {
                chosen = pd;
                break;
            }
        }
        if (chosen == VK_NULL_HANDLE) return cleanup(FTQ_ERROR_UNSUPPORTED);
    } else if (device_index >= 0) {
        if (static_cast<uint32_t>(device_index) >= pd_count) return cleanup(FTQ_ERROR_INVALID_ARG);
        chosen = pds[static_cast<size_t>(device_index)];
    } else {
        int best_score = -1;
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceProperties props{};
            ctx->vk.vkGetPhysicalDeviceProperties(pd, &props);
            if (props.apiVersion < VK_API_VERSION_1_2) continue;
            int score = 1;
            if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 50;
            else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 0;
            if (score > best_score) {
                best_score = score;
                chosen = pd;
            }
        }
        if (chosen == VK_NULL_HANDLE) return cleanup(FTQ_ERROR_UNSUPPORTED);
    }

    VkPhysicalDeviceProperties chosen_props{};
    ctx->vk.vkGetPhysicalDeviceProperties(chosen, &chosen_props);
    if (chosen_props.apiVersion < VK_API_VERSION_1_2) {
        return cleanup(FTQ_ERROR_UNSUPPORTED);
    }
    ctx->physical_device = chosen;

    // Select compute queue family
    uint32_t qf_count = 0;
    ctx->vk.vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    ctx->vk.vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qf_count, qfs.data());
    uint32_t chosen_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
            chosen_qf = i;
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) break;
        }
    }
    if (chosen_qf == UINT32_MAX) return cleanup(FTQ_ERROR_UNSUPPORTED);
    ctx->queue_family_index = chosen_qf;

    // Query device extensions & features
    uint32_t dev_ext_count = 0;
    ctx->vk.vkEnumerateDeviceExtensionProperties(chosen, nullptr, &dev_ext_count, nullptr);
    std::vector<VkExtensionProperties> dev_exts(dev_ext_count);
    if (dev_ext_count > 0u) {
        ctx->vk.vkEnumerateDeviceExtensionProperties(chosen, nullptr, &dev_ext_count, dev_exts.data());
    }

    std::vector<const char *> enabled_dev_exts;
    if (has_ext(dev_exts, "VK_KHR_portability_subset")) {
        enabled_dev_exts.push_back("VK_KHR_portability_subset");
    }
    bool ext_push_desc = has_ext(dev_exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    if (ext_push_desc) enabled_dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    bool ext_coopmat = has_ext(dev_exts, "VK_KHR_cooperative_matrix");
    if (ext_coopmat) enabled_dev_exts.push_back("VK_KHR_cooperative_matrix");
    bool ext_idp = has_ext(dev_exts, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    if (ext_idp) enabled_dev_exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    bool ext_sg_ctl = has_ext(dev_exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    if (ext_sg_ctl) enabled_dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features vk12{};
    vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk11.pNext = &vk12;
    VkBaseOutStructure *tail = reinterpret_cast<VkBaseOutStructure *>(&vk12);

    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_feats{};
    idp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
    if (ext_idp) {
        tail->pNext = reinterpret_cast<VkBaseOutStructure *>(&idp_feats);
        tail = reinterpret_cast<VkBaseOutStructure *>(&idp_feats);
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (ext_coopmat) {
        tail->pNext = reinterpret_cast<VkBaseOutStructure *>(&cm_feats);
        tail = reinterpret_cast<VkBaseOutStructure *>(&cm_feats);
    }

    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sgc_feats{};
    sgc_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
    if (ext_sg_ctl) {
        tail->pNext = reinterpret_cast<VkBaseOutStructure *>(&sgc_feats);
        tail = reinterpret_cast<VkBaseOutStructure *>(&sgc_feats);
    }

    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feats2.pNext = &vk11;
    if (ctx->vk.vkGetPhysicalDeviceFeatures2) {
        ctx->vk.vkGetPhysicalDeviceFeatures2(chosen, &feats2);
    } else {
        ctx->vk.vkGetPhysicalDeviceFeatures(chosen, &feats2.features);
    }

    ftq_vulkan_features enabled_feats;
    ftq_vulkan_features_init(&enabled_feats);
    enabled_feats.shader_float16 = vk12.shaderFloat16 ? 1u : 0u;
    enabled_feats.shader_int8 = vk12.shaderInt8 ? 1u : 0u;
    enabled_feats.storage_buffer_16bit = vk11.storageBuffer16BitAccess ? 1u : 0u;
    enabled_feats.storage_buffer_8bit = vk12.storageBuffer8BitAccess ? 1u : 0u;
    enabled_feats.subgroup_shuffle = 1u;
    enabled_feats.subgroup_arithmetic = 1u;
    enabled_feats.subgroup_size_control = (ext_sg_ctl && sgc_feats.subgroupSizeControl) ? 1u : 0u;
    enabled_feats.push_descriptor = ext_push_desc ? 1u : 0u;
    enabled_feats.integer_dot_product = (ext_idp && idp_feats.shaderIntegerDotProduct) ? 1u : 0u;
    enabled_feats.cooperative_matrix = (ext_coopmat && cm_feats.cooperativeMatrix) ? 1u : 0u;
    enabled_feats.vulkan_memory_model = vk12.vulkanMemoryModel ? 1u : 0u;
    enabled_feats.shader_int64 = feats2.features.shaderInt64 ? 1u : 0u;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosen_qf;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &feats2;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(enabled_dev_exts.size());
    dci.ppEnabledExtensionNames = enabled_dev_exts.data();

    if (ctx->vk.vkCreateDevice(chosen, &dci, nullptr, &ctx->device) != VK_SUCCESS) {
        return cleanup(FTQ_ERROR_BACKEND);
    }
    ctx->owns_device = true;
    if (!load_device_dispatch(ctx->vk, ctx->device)) {
        return cleanup(FTQ_ERROR_BACKEND);
    }
    ctx->vk.vkGetDeviceQueue(ctx->device, chosen_qf, 0u, &ctx->compute_queue);

    query_physical_device_info(ctx, enabled_feats);

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cp_ci.queueFamilyIndex = chosen_qf;
    if (ctx->vk.vkCreateCommandPool(ctx->device, &cp_ci, nullptr, &ctx->sync_cmd_pool) != VK_SUCCESS) {
        return cleanup(FTQ_ERROR_BACKEND);
    }

    ftq_status st = init_builtin_luts(ctx);
    if (st != FTQ_OK) return cleanup(st);
    st = init_layouts_and_cache(ctx);
    if (st != FTQ_OK) return cleanup(st);
    *out_ctx = ctx;
    return FTQ_OK;
}

} // namespace

void VulkanBuffer::release() {
    if (!owner) return;
    if (mapped && memory != VK_NULL_HANDLE) {
        owner->vk.vkUnmapMemory(owner->device, memory);
        mapped = nullptr;
    }
    if (buffer != VK_NULL_HANDLE) {
        owner->vk.vkDestroyBuffer(owner->device, buffer, nullptr);
        buffer = VK_NULL_HANDLE;
    }
    if (memory != VK_NULL_HANDLE) {
        owner->vk.vkFreeMemory(owner->device, memory, nullptr);
        memory = VK_NULL_HANDLE;
    }
    owner = nullptr;
    size = 0;
    device_local = false;
    host_visible = false;
}

ftq_status alloc_buffer(ftq_vulkan_ctx *ctx, VkDeviceSize bytes, VkBufferUsageFlags usage,
                        VkMemoryPropertyFlags preferred_props, VkMemoryPropertyFlags required_props,
                        bool persistent_map, VulkanBuffer &out_buf) {
    if (!ctx || bytes == 0u) return FTQ_ERROR_INVALID_ARG;
    out_buf.release();

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->vk.vkCreateBuffer(ctx->device, &bci, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    out_buf.owner = ctx;
    out_buf.size = bytes;

    VkMemoryRequirements mr{};
    ctx->vk.vkGetBufferMemoryRequirements(ctx->device, out_buf.buffer, &mr);
    uint32_t mem_idx = find_memory_type(ctx->mem_props, mr.memoryTypeBits, preferred_props, required_props);
    if (mem_idx == UINT32_MAX) {
        out_buf.release();
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = mem_idx;
    if (ctx->vk.vkAllocateMemory(ctx->device, &mai, nullptr, &out_buf.memory) != VK_SUCCESS) {
        out_buf.release();
        return FTQ_ERROR_OUT_OF_MEMORY;
    }
    if (ctx->vk.vkBindBufferMemory(ctx->device, out_buf.buffer, out_buf.memory, 0u) != VK_SUCCESS) {
        out_buf.release();
        return FTQ_ERROR_BACKEND;
    }

    VkMemoryPropertyFlags actual = ctx->mem_props.memoryTypes[mem_idx].propertyFlags;
    out_buf.device_local = (actual & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
    out_buf.host_visible = (actual & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
    if (persistent_map) {
        if (!out_buf.host_visible ||
            ctx->vk.vkMapMemory(ctx->device, out_buf.memory, 0u, bytes, 0u, &out_buf.mapped) != VK_SUCCESS) {
            out_buf.release();
            return FTQ_ERROR_BACKEND;
        }
    }
    return FTQ_OK;
}

ftq_status upload_to_device_buffer(ftq_vulkan_ctx *ctx, const void *src, VkDeviceSize bytes,
                                   VkBufferUsageFlags usage, VulkanBuffer &out_buf) {
    if (!ctx || !src || bytes == 0u) return FTQ_ERROR_INVALID_ARG;
    if (ctx->info.is_uma || ctx->sync_cmd_pool == VK_NULL_HANDLE || ctx->compute_queue == VK_NULL_HANDLE) {
        // Direct host-visible coherent copy (zero queue submit)
        FTQ_VK_RETURN_IF_ERR(alloc_buffer(
            ctx, bytes, usage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, out_buf));
        std::memcpy(out_buf.mapped, src, static_cast<size_t>(bytes));
        return FTQ_OK;
    }

    VulkanBuffer staging;
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, staging));
    std::memcpy(staging.mapped, src, static_cast<size_t>(bytes));

    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        false, out_buf));

    std::lock_guard<std::mutex> qlock(ctx->queue_mu);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->sync_cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (ctx->vk.vkAllocateCommandBuffers(ctx->device, &cbai, &cmd) != VK_SUCCESS) {
        return FTQ_ERROR_BACKEND;
    }

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    ctx->vk.vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0u, 0u, bytes};
    ctx->vk.vkCmdCopyBuffer(cmd, staging.buffer, out_buf.buffer, 1u, &region);
    ctx->vk.vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
    ctx->vk.vkCreateFence(ctx->device, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &cmd, 0u, nullptr};
    VkResult sr = ctx->vk.vkQueueSubmit(ctx->compute_queue, 1u, &si, fence);
    if (sr == VK_SUCCESS) {
        ctx->vk.vkWaitForFences(ctx->device, 1u, &fence, VK_TRUE, UINT64_MAX);
    }
    ctx->vk.vkDestroyFence(ctx->device, fence, nullptr);
    ctx->vk.vkFreeCommandBuffers(ctx->device, ctx->sync_cmd_pool, 1u, &cmd);
    return (sr == VK_SUCCESS) ? FTQ_OK : FTQ_ERROR_BACKEND;
}

ftq_status download_from_device_buffer(ftq_vulkan_ctx *ctx, const VulkanBuffer &src_buf,
                                       VkDeviceSize offset, void *dst, VkDeviceSize bytes) {
    if (!ctx || !dst || bytes == 0u) return FTQ_ERROR_INVALID_ARG;
    if (offset + bytes > src_buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
    if (src_buf.mapped) {
        std::memcpy(dst, static_cast<const uint8_t *>(src_buf.mapped) + offset, static_cast<size_t>(bytes));
        return FTQ_OK;
    }
    if (ctx->sync_cmd_pool == VK_NULL_HANDLE || ctx->compute_queue == VK_NULL_HANDLE) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    VulkanBuffer staging;
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, staging));

    std::lock_guard<std::mutex> qlock(ctx->queue_mu);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->sync_cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (ctx->vk.vkAllocateCommandBuffers(ctx->device, &cbai, &cmd) != VK_SUCCESS) {
        return FTQ_ERROR_BACKEND;
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    ctx->vk.vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{offset, 0u, bytes};
    ctx->vk.vkCmdCopyBuffer(cmd, src_buf.buffer, staging.buffer, 1u, &region);
    ctx->vk.vkEndCommandBuffer(cmd);

    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
    ctx->vk.vkCreateFence(ctx->device, &fci, nullptr, &fence);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &cmd, 0u, nullptr};
    VkResult sr = ctx->vk.vkQueueSubmit(ctx->compute_queue, 1u, &si, fence);
    if (sr == VK_SUCCESS) {
        ctx->vk.vkWaitForFences(ctx->device, 1u, &fence, VK_TRUE, UINT64_MAX);
    }
    ctx->vk.vkDestroyFence(ctx->device, fence, nullptr);
    ctx->vk.vkFreeCommandBuffers(ctx->device, ctx->sync_cmd_pool, 1u, &cmd);
    if (sr != VK_SUCCESS) return FTQ_ERROR_BACKEND;

    std::memcpy(dst, staging.mapped, static_cast<size_t>(bytes));
    return FTQ_OK;
}

ftq_status make_ssbo_binding(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                             uint64_t required_bytes, uint64_t required_align,
                             SsboBinding *out_bind) {
    if (!ctx || !out_bind) return FTQ_ERROR_INVALID_ARG;
    if (buf.buffer == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
    if (required_align > 1u && (buf.offset % required_align) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (required_bytes > buf.size) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    uint64_t align = std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 1u);
    uint64_t aligned_off = (buf.offset / align) * align;
    uint64_t delta = buf.offset - aligned_off;
    uint64_t span = (required_bytes > 0u ? required_bytes : buf.size) + delta;
    // Pad range up to 4 bytes so u32 access near tail never runs past bound descriptor range
    uint64_t span_padded = (span + 3u) & ~3ull;
    if (span_padded > buf.size + delta) {
        span_padded = buf.size + delta;
    }
    if (span_padded == 0u) span_padded = 4u;
    if (span_padded > ctx->info.max_storage_buffer_range) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out_bind->info.buffer = buf.buffer;
    out_bind->info.offset = aligned_off;
    out_bind->info.range = span_padded;
    out_bind->byte_delta = static_cast<uint32_t>(delta);
    return FTQ_OK;
}

ftq_status validate_2d_buffer_span(const ftq_vulkan_ctx *ctx, ftq_vulkan_buffer buf,
                                   uint32_t nrows, uint32_t ncols, size_t elem_size,
                                   ptrdiff_t row_stride_bytes, size_t required_align,
                                   uint64_t *out_span) {
    if (!ctx || !out_span) return FTQ_ERROR_INVALID_ARG;
    if (buf.buffer == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
    if (required_align > 1u && (buf.offset % required_align) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if (row_stride_bytes > 0) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
            row_stride_bytes, elem_size, ncols, nrows));
    }
    size_t row_bytes = 0;
    if (!ftq_internal::safe_mul_size(static_cast<size_t>(ncols), elem_size, &row_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    size_t eff_stride = (row_stride_bytes == 0) ? row_bytes : static_cast<size_t>(row_stride_bytes);
    size_t span = 0;
    if (nrows > 0u && ncols > 0u) {
        size_t prev = 0;
        if (nrows > 1u && !ftq_internal::safe_mul_size(static_cast<size_t>(nrows - 1u), eff_stride, &prev)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (!ftq_internal::safe_add_size(prev, row_bytes, &span)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (static_cast<uint64_t>(span) > buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
    *out_span = static_cast<uint64_t>(span);
    return FTQ_OK;
}

ftq_status get_pipeline(ftq_vulkan_ctx *ctx, ShaderId shader, LayoutKind layout_kind,
                        const uint32_t *spec_vals, uint32_t n_spec, PipelineBundle *out_bundle) {
    if (!ctx || !out_bundle || n_spec > 6u) return FTQ_ERROR_INVALID_ARG;
    size_t sid = static_cast<size_t>(shader);
    if (sid >= static_cast<size_t>(ShaderId::Count)) return FTQ_ERROR_INVALID_ARG;

    PipelineKey key{};
    key.shader_id = static_cast<uint32_t>(shader);
    if (n_spec > 0u) key.spec0 = spec_vals[0];
    if (n_spec > 1u) key.spec1 = spec_vals[1];
    if (n_spec > 2u) key.spec2 = spec_vals[2];
    if (n_spec > 3u) key.spec3 = spec_vals[3];
    if (n_spec > 4u) key.spec4 = spec_vals[4];
    if (n_spec > 5u) key.spec5 = spec_vals[5];

    std::lock_guard<std::mutex> lock(ctx->pipe_mu);
    VkPipelineLayout pl = (layout_kind == LayoutKind::Core8) ? ctx->pl_core8 : ctx->pl_ext12;
    auto it = ctx->pipelines.find(key);
    if (it != ctx->pipelines.end()) {
        out_bundle->pipeline = it->second;
        out_bundle->layout = pl;
        out_bundle->kind = layout_kind;
        return FTQ_OK;
    }

    if (ctx->modules[sid] == VK_NULL_HANDLE) {
        const uint32_t *words = nullptr;
        size_t word_count = 0;
        get_spv_code(shader, &words, &word_count);
        if (!words || word_count == 0u) return FTQ_ERROR_UNSUPPORTED;
        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = word_count * sizeof(uint32_t);
        sm_ci.pCode = words;
        if (ctx->vk.vkCreateShaderModule(ctx->device, &sm_ci, nullptr, &ctx->modules[sid]) != VK_SUCCESS) {
            return FTQ_ERROR_BACKEND;
        }
    }

    VkSpecializationMapEntry entries[6]{};
    uint32_t data[6]{};
    for (uint32_t i = 0; i < n_spec; ++i) {
        entries[i].constantID = i;
        entries[i].offset = i * sizeof(uint32_t);
        entries[i].size = sizeof(uint32_t);
        data[i] = spec_vals[i];
    }
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = n_spec;
    spec_info.pMapEntries = entries;
    spec_info.dataSize = n_spec * sizeof(uint32_t);
    spec_info.pData = data;

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = ctx->modules[sid];
    cp_ci.stage.pName = "main";
    cp_ci.stage.pSpecializationInfo = (n_spec > 0u) ? &spec_info : nullptr;
    cp_ci.layout = pl;

    VkPipeline pipe = VK_NULL_HANDLE;
    if (ctx->vk.vkCreateComputePipelines(ctx->device, ctx->pipe_cache, 1u, &cp_ci, nullptr, &pipe) != VK_SUCCESS) {
        return FTQ_ERROR_BACKEND;
    }
    ctx->pipelines[key] = pipe;
    out_bundle->pipeline = pipe;
    out_bundle->layout = pl;
    out_bundle->kind = layout_kind;
    return FTQ_OK;
}

ftq_status run_sync_encode(ftq_vulkan_ctx *ctx, SyncEncodeFn fn, void *user) {
    if (!ctx || !fn) return FTQ_ERROR_INVALID_ARG;
    if (ctx->sync_cmd_pool == VK_NULL_HANDLE || ctx->compute_queue == VK_NULL_HANDLE) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    ftq_vulkan_encoder *enc = nullptr;
    FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encoder_create(ctx, &enc));

    std::lock_guard<std::mutex> qlock(ctx->queue_mu);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->sync_cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (ctx->vk.vkAllocateCommandBuffers(ctx->device, &cbai, &cmd) != VK_SUCCESS) {
        ftq_vulkan_encoder_destroy(enc);
        return FTQ_ERROR_BACKEND;
    }

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    if (ctx->vk.vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        ctx->vk.vkFreeCommandBuffers(ctx->device, ctx->sync_cmd_pool, 1u, &cmd);
        ftq_vulkan_encoder_destroy(enc);
        return FTQ_ERROR_BACKEND;
    }

    ftq_status st = ftq_vulkan_encoder_begin(enc, cmd);
    if (st == FTQ_OK) st = fn(enc, user);
    ftq_status end_st = ftq_vulkan_encoder_end(enc);
    if (st == FTQ_OK) st = end_st;

    if (ctx->vk.vkEndCommandBuffer(cmd) != VK_SUCCESS && st == FTQ_OK) {
        st = FTQ_ERROR_BACKEND;
    }

    if (st == FTQ_OK) {
        VkFence fence = VK_NULL_HANDLE;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0u};
        if (ctx->vk.vkCreateFence(ctx->device, &fci, nullptr, &fence) != VK_SUCCESS) {
            st = FTQ_ERROR_BACKEND;
        } else {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &cmd, 0u, nullptr};
            if (ctx->vk.vkQueueSubmit(ctx->compute_queue, 1u, &si, fence) != VK_SUCCESS ||
                ctx->vk.vkWaitForFences(ctx->device, 1u, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
                st = FTQ_ERROR_BACKEND;
            }
            ctx->vk.vkDestroyFence(ctx->device, fence, nullptr);
        }
    }

    ftq_vulkan_encoder_retire(enc);
    ctx->vk.vkFreeCommandBuffers(ctx->device, ctx->sync_cmd_pool, 1u, &cmd);
    ftq_vulkan_encoder_destroy(enc);
    return st;
}

uint32_t builtin_lut_u32_offset(uint8_t lut_kind) {
    switch (lut_kind) {
    case FTQ_LUT_INT8_1024: return 0u;
    case FTQ_LUT_INT8_512:  return 1024u;
    case FTQ_LUT_FP16_1024: return 1536u;
    case FTQ_LUT_FP16_512:  return 2560u;
    default:                return 0u;
    }
}

} // namespace ftq_vulkan_internal

extern "C" {

FTQ_VULKAN_API ftq_status ftq_vulkan_create(int device_index, ftq_vulkan_ctx **out_ctx) {
    return create_standalone_context(device_index, nullptr, out_ctx);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_create_by_uuid(const uint8_t device_uuid[16], ftq_vulkan_ctx **out_ctx) {
    if (!device_uuid || !out_ctx) return FTQ_ERROR_INVALID_ARG;
    return create_standalone_context(-1, device_uuid, out_ctx);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_create_with_device(const ftq_vulkan_external_device_desc *desc,
                                                        ftq_vulkan_ctx **out_ctx) {
    if (!desc || !out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;
    if (desc->struct_size < sizeof(ftq_vulkan_external_device_desc) ||
        desc->struct_size > 4096u ||
        desc->abi_version != FTQ_VULKAN_ABI_VERSION) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (desc->struct_size > sizeof(ftq_vulkan_external_device_desc) &&
        !is_zero_bytes(reinterpret_cast<const uint8_t *>(desc) + sizeof(ftq_vulkan_external_device_desc),
                       desc->struct_size - sizeof(ftq_vulkan_external_device_desc))) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->flags != FTQ_VULKAN_EXTERNAL_DEFAULT) return FTQ_ERROR_UNSUPPORTED;
    if (desc->enabled_features.struct_size < sizeof(ftq_vulkan_features) ||
        desc->enabled_features.struct_size > 4096u ||
        desc->enabled_features.abi_version != FTQ_VULKAN_ABI_VERSION) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    if (!is_zero_bytes(desc->enabled_features.reserved, sizeof(desc->enabled_features.reserved))) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->instance == VK_NULL_HANDLE || desc->physical_device == VK_NULL_HANDLE ||
        desc->device == VK_NULL_HANDLE || !desc->get_instance_proc_addr || !desc->get_device_proc_addr) {
        return FTQ_ERROR_INVALID_ARG;
    }

    ftq_vulkan_ctx *ctx = new (std::nothrow) ftq_vulkan_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;
    auto cleanup = [&](ftq_status st) {
        ftq_vulkan_destroy(ctx);
        return st;
    };

    ctx->is_external = true;
    ctx->instance = desc->instance;
    ctx->physical_device = desc->physical_device;
    ctx->device = desc->device;
    ctx->compute_queue = desc->compute_queue;
    ctx->queue_family_index = desc->queue_family_index;

    ctx->vk.vkGetInstanceProcAddr = desc->get_instance_proc_addr;
    ctx->vk.vkGetDeviceProcAddr = desc->get_device_proc_addr;
    if (!load_instance_dispatch(ctx->vk, ctx->instance) ||
        !load_device_dispatch(ctx->vk, ctx->device)) {
        return cleanup(FTQ_ERROR_BACKEND);
    }

    VkPhysicalDeviceProperties props{};
    ctx->vk.vkGetPhysicalDeviceProperties(ctx->physical_device, &props);
    if (props.apiVersion < VK_API_VERSION_1_2) {
        return cleanup(FTQ_ERROR_UNSUPPORTED);
    }

    query_physical_device_info(ctx, desc->enabled_features);

    if (ctx->compute_queue != VK_NULL_HANDLE) {
        VkCommandPoolCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cp_ci.queueFamilyIndex = ctx->queue_family_index;
        if (ctx->vk.vkCreateCommandPool(ctx->device, &cp_ci, nullptr, &ctx->sync_cmd_pool) != VK_SUCCESS) {
            ctx->sync_cmd_pool = VK_NULL_HANDLE;
        }
    }

    ftq_status st = init_builtin_luts(ctx);
    if (st != FTQ_OK) return cleanup(st);
    st = init_layouts_and_cache(ctx);
    if (st != FTQ_OK) return cleanup(st);
    *out_ctx = ctx;
    return FTQ_OK;
}

FTQ_VULKAN_API void ftq_vulkan_destroy(ftq_vulkan_ctx *ctx) {
    if (!ctx) return;
    if (ctx->device != VK_NULL_HANDLE) {
        ctx->builtin_lut_buf.release();
        ctx->dummy_buf.release();
        for (auto &kv : ctx->pipelines) {
            if (kv.second != VK_NULL_HANDLE) {
                ctx->vk.vkDestroyPipeline(ctx->device, kv.second, nullptr);
            }
        }
        ctx->pipelines.clear();
        for (VkShaderModule &m : ctx->modules) {
            if (m != VK_NULL_HANDLE) {
                ctx->vk.vkDestroyShaderModule(ctx->device, m, nullptr);
                m = VK_NULL_HANDLE;
            }
        }
        if (ctx->pipe_cache != VK_NULL_HANDLE) {
            ctx->vk.vkDestroyPipelineCache(ctx->device, ctx->pipe_cache, nullptr);
            ctx->pipe_cache = VK_NULL_HANDLE;
        }
        if (ctx->pl_core8 != VK_NULL_HANDLE) ctx->vk.vkDestroyPipelineLayout(ctx->device, ctx->pl_core8, nullptr);
        if (ctx->pl_ext12 != VK_NULL_HANDLE) ctx->vk.vkDestroyPipelineLayout(ctx->device, ctx->pl_ext12, nullptr);
        if (ctx->dsl_core8 != VK_NULL_HANDLE) ctx->vk.vkDestroyDescriptorSetLayout(ctx->device, ctx->dsl_core8, nullptr);
        if (ctx->dsl_ext12 != VK_NULL_HANDLE) ctx->vk.vkDestroyDescriptorSetLayout(ctx->device, ctx->dsl_ext12, nullptr);
        if (ctx->sync_cmd_pool != VK_NULL_HANDLE) {
            ctx->vk.vkDestroyCommandPool(ctx->device, ctx->sync_cmd_pool, nullptr);
            ctx->sync_cmd_pool = VK_NULL_HANDLE;
        }
        if (ctx->owns_device && ctx->vk.vkDestroyDevice) {
            ctx->vk.vkDestroyDevice(ctx->device, nullptr);
        }
    }
    if (ctx->owns_instance && ctx->instance != VK_NULL_HANDLE && ctx->vk.vkDestroyInstance) {
        ctx->vk.vkDestroyInstance(ctx->instance, nullptr);
    }
    delete ctx;
}

FTQ_VULKAN_API const char *ftq_vulkan_device_name(const ftq_vulkan_ctx *ctx) {
    return ctx ? ctx->info.device_name : nullptr;
}

FTQ_VULKAN_API ftq_status ftq_vulkan_get_device_info(const ftq_vulkan_ctx *ctx,
                                                     ftq_vulkan_device_info *out_info) {
    if (!ctx || !out_info) return FTQ_ERROR_INVALID_ARG;
    if (out_info->struct_size != 0u &&
        (out_info->struct_size < sizeof(ftq_vulkan_device_info) || out_info->struct_size > 4096u)) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    *out_info = ctx->info;
    return FTQ_OK;
}

} // extern "C"
