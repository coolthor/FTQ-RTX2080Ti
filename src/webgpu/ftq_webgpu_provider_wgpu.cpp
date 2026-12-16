// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"

#include <webgpu/wgpu.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ftq_webgpu_internal {
namespace {

inline std::string sv_to_string(WGPUStringView sv) {
    if (!sv.data || sv.length == 0u) return {};
    if (sv.length == WGPU_STRLEN) return std::string(sv.data);
    return std::string(sv.data, sv.length);
}

inline uint32_t backend_to_ftq(WGPUBackendType bt) {
    switch (bt) {
        case WGPUBackendType_Metal:  return FTQ_WEBGPU_BACKEND_METAL;
        case WGPUBackendType_Vulkan: return FTQ_WEBGPU_BACKEND_VULKAN;
        case WGPUBackendType_D3D12:  return FTQ_WEBGPU_BACKEND_D3D12;
        default:                     return FTQ_WEBGPU_BACKEND_ANY;
    }
}

struct DeviceReqState {
    bool done = false;
    WGPURequestDeviceStatus status = WGPURequestDeviceStatus_Error;
    WGPUDevice device = nullptr;
    std::string message;
};

void on_request_device(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView msg,
                       void *u1, void *u2) {
    (void)u2;
    auto *st = static_cast<DeviceReqState *>(u1);
    st->status = status;
    st->device = device;
    st->message = sv_to_string(msg);
    st->done = true;
}

struct ErrorScopeState {
    bool done = false;
    WGPUPopErrorScopeStatus status = WGPUPopErrorScopeStatus_Error;
    WGPUErrorType type = WGPUErrorType_Unknown;
    std::string message;
};

void on_pop_error_scope(WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView msg,
                        void *u1, void *u2) {
    (void)u2;
    auto *st = static_cast<ErrorScopeState *>(u1);
    st->status = status;
    st->type = type;
    st->message = sv_to_string(msg);
    st->done = true;
}

struct QueueWorkState {
    bool done = false;
    WGPUQueueWorkDoneStatus status = WGPUQueueWorkDoneStatus_Error;
    std::string message;
};

void on_queue_work_done(WGPUQueueWorkDoneStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)u2;
    auto *st = static_cast<QueueWorkState *>(u1);
    st->status = status;
    st->message = sv_to_string(msg);
    st->done = true;
}

struct MapAsyncState {
    bool done = false;
    WGPUMapAsyncStatus status = WGPUMapAsyncStatus_Error;
    std::string message;
};

void on_map_async(WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)u2;
    auto *st = static_cast<MapAsyncState *>(u1);
    st->status = status;
    st->message = sv_to_string(msg);
    st->done = true;
}

void on_uncaptured_error(WGPUDevice const *device, WGPUErrorType type, WGPUStringView message,
                         void *u1, void *u2) {
    (void)device;
    (void)u1;
    (void)u2;
    std::string msg = sv_to_string(message);
    std::fprintf(stderr, "[ftq_webgpu] uncaptured device error (%u): %s\n", uint32_t(type), msg.c_str());
}

uint32_t extract_features_from_list(const WGPUFeatureName *feats, size_t count) {
    uint32_t mask = 0u;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t f = uint32_t(feats[i]);
        if (f == uint32_t(WGPUFeatureName_ShaderF16)) mask |= FTQ_WEBGPU_FEAT_SHADER_F16;
        if (f == uint32_t(WGPUFeatureName_Subgroups) ||
            f == uint32_t(WGPUNativeFeature_Subgroup)) {
            mask |= FTQ_WEBGPU_FEAT_SUBGROUPS;
        }
        if (f == uint32_t(WGPUFeatureName_TimestampQuery)) mask |= FTQ_WEBGPU_FEAT_TIMESTAMP_QUERY;
    }
    return mask;
}

bool clamp_limits_to_adapter(const WGPULimits &avail, WGPULimits *req) {
    *req = avail;
    // Ensure required minimum compute limits fit.
    if (avail.maxStorageBuffersPerShaderStage < 8u ||
        avail.maxComputeInvocationsPerWorkgroup < 256u ||
        avail.maxComputeWorkgroupSizeX < 256u ||
        avail.maxComputeWorkgroupStorageSize < 16384u) {
        return false;
    }
    return true;
}

} // namespace

ftq_status provider_create_instance(WGPUInstance *out_inst) {
    if (!out_inst) return FTQ_ERROR_INVALID_ARG;
    WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    WGPUInstance inst = wgpuCreateInstance(&desc);
    if (!inst) return FTQ_ERROR_BACKEND;
    *out_inst = inst;
    return FTQ_OK;
}

ftq_status provider_select_and_create_device(
    WGPUInstance inst,
    const ftq_webgpu_adapter_desc *desc,
    WGPUAdapter *out_adapter,
    WGPUDevice *out_device,
    WGPUQueue *out_queue,
    std::string *out_name,
    uint32_t *out_features,
    WGPULimits *out_limits) {
    if (!inst || !out_adapter || !out_device || !out_queue) return FTQ_ERROR_INVALID_ARG;

    ftq_webgpu_adapter_desc eff{};
    ftq_webgpu_adapter_desc_init(&eff);
    if (desc) {
        if (desc->struct_size < sizeof(ftq_webgpu_adapter_desc) || desc->struct_size > 4096u) {
            return FTQ_ERROR_ABI_MISMATCH;
        }
        const uint8_t *raw = reinterpret_cast<const uint8_t *>(desc);
        for (uint32_t i = uint32_t(sizeof(ftq_webgpu_adapter_desc)); i < desc->struct_size; ++i) {
            if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
        }
        const uint32_t known_sel =
            FTQ_WEBGPU_SEL_BACKEND | FTQ_WEBGPU_SEL_VENDOR | FTQ_WEBGPU_SEL_DEVICE |
            FTQ_WEBGPU_SEL_NAME | FTQ_WEBGPU_SEL_INDEX | FTQ_WEBGPU_SEL_REQUIRE_UNIQUE;
        if ((desc->flags & ~known_sel) != 0u || desc->reserved != 0ull) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if ((desc->flags & FTQ_WEBGPU_SEL_BACKEND) != 0u && desc->backend > FTQ_WEBGPU_BACKEND_D3D12) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if ((desc->flags & FTQ_WEBGPU_SEL_NAME) != 0u &&
            (!desc->name_substring || desc->name_substring[0] == '\0')) {
            return FTQ_ERROR_INVALID_ARG;
        }
        eff = *desc;
    } else {
        const char *env_name = std::getenv("FTQ_WEBGPU_ADAPTER");
        if (env_name && env_name[0] != '\0') {
            eff.flags = FTQ_WEBGPU_SEL_NAME;
            eff.name_substring = env_name;
        }
    }

    WGPUInstanceEnumerateAdapterOptions enum_opts{};
    enum_opts.backends = WGPUInstanceBackend_All;
    const size_t n = wgpuInstanceEnumerateAdapters(inst, &enum_opts, nullptr);
    if (n == 0u) return FTQ_ERROR_BACKEND;

    std::vector<WGPUAdapter> adapters(n, nullptr);
    const size_t n2 = wgpuInstanceEnumerateAdapters(inst, &enum_opts, adapters.data());
    auto release_all = [&](WGPUAdapter keep) {
        for (size_t i = 0; i < n2; ++i) {
            if (adapters[i] && adapters[i] != keep) wgpuAdapterRelease(adapters[i]);
        }
    };

    struct Candidate {
        WGPUAdapter adapter;
        std::string name;
        WGPUBackendType backend;
        WGPUAdapterType adapter_type;
    };
    std::vector<Candidate> matches;
    for (size_t i = 0; i < n2; ++i) {
        WGPUAdapter ad = adapters[i];
        if (!ad) continue;
        WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
        wgpuAdapterGetInfo(ad, &info);
        const std::string dev_name = sv_to_string(info.device);
        const std::string desc_str = sv_to_string(info.description);
        const uint32_t b_ftq = backend_to_ftq(info.backendType);

        bool ok = true;
        if ((eff.flags & FTQ_WEBGPU_SEL_BACKEND) != 0u && eff.backend != FTQ_WEBGPU_BACKEND_ANY) {
            if (b_ftq != eff.backend) ok = false;
        }
        if (ok && (eff.flags & FTQ_WEBGPU_SEL_VENDOR) != 0u && info.vendorID != eff.vendor_id) {
            ok = false;
        }
        if (ok && (eff.flags & FTQ_WEBGPU_SEL_DEVICE) != 0u && info.deviceID != eff.device_id) {
            ok = false;
        }
        if (ok && (eff.flags & FTQ_WEBGPU_SEL_NAME) != 0u) {
            if (dev_name.find(eff.name_substring) == std::string::npos &&
                desc_str.find(eff.name_substring) == std::string::npos) {
                ok = false;
            }
        }
        if (ok) {
            matches.push_back(Candidate{ad, !dev_name.empty() ? dev_name : desc_str, info.backendType, info.adapterType});
        }
        wgpuAdapterInfoFreeMembers(info);
    }

    if (matches.empty()) {
        release_all(nullptr);
        return FTQ_ERROR_BACKEND;
    }

    size_t pick = 0u;
    if ((eff.flags & FTQ_WEBGPU_SEL_INDEX) != 0u) {
        if (eff.adapter_index >= matches.size()) {
            release_all(nullptr);
            return FTQ_ERROR_INVALID_ARG;
        }
        pick = eff.adapter_index;
    } else if ((eff.flags & FTQ_WEBGPU_SEL_REQUIRE_UNIQUE) != 0u) {
        if (matches.size() != 1u) {
            release_all(nullptr);
            return FTQ_ERROR_INVALID_ARG;
        }
        pick = 0u;
    } else {
        // Default preference: Discrete GPU (Vulkan/Metal) > Integrated GPU > other, skipping llvmpipe/CPU when possible.
        int best_score = -1;
        for (size_t i = 0; i < matches.size(); ++i) {
            int score = 0;
            if (matches[i].backend == WGPUBackendType_Vulkan || matches[i].backend == WGPUBackendType_Metal ||
                matches[i].backend == WGPUBackendType_D3D12) {
                score += 100;
            }
            if (matches[i].adapter_type == WGPUAdapterType_DiscreteGPU) score += 50;
            else if (matches[i].adapter_type == WGPUAdapterType_IntegratedGPU) score += 30;
            else if (matches[i].adapter_type == WGPUAdapterType_CPU) score -= 50;
            if (score > best_score) {
                best_score = score;
                pick = i;
            }
        }
    }

    WGPUAdapter chosen = matches[pick].adapter;
    std::string chosen_name = matches[pick].name;
    release_all(chosen);

    WGPULimits avail = WGPU_LIMITS_INIT;
    if (wgpuAdapterGetLimits(chosen, &avail) != WGPUStatus_Success) {
        wgpuAdapterRelease(chosen);
        return FTQ_ERROR_BACKEND;
    }
    WGPULimits req_limits = WGPU_LIMITS_INIT;
    if (!clamp_limits_to_adapter(avail, &req_limits)) {
        wgpuAdapterRelease(chosen);
        return FTQ_ERROR_UNSUPPORTED;
    }

    WGPUSupportedFeatures sf{};
    wgpuAdapterGetFeatures(chosen, &sf);
    std::vector<WGPUFeatureName> req_feats;
    bool has_subgroup_barrier = false;
    for (size_t i = 0; i < sf.featureCount; ++i) {
        const uint32_t f = uint32_t(sf.features[i]);
        if (f == uint32_t(WGPUFeatureName_ShaderF16) ||
            f == uint32_t(WGPUFeatureName_TimestampQuery) ||
            f == uint32_t(WGPUFeatureName_Subgroups) ||
            f == uint32_t(WGPUNativeFeature_Subgroup) ||
            f == uint32_t(WGPUNativeFeature_SubgroupBarrier) ||
            f == uint32_t(WGPUNativeFeature_TimestampQueryInsideEncoders)) {
            req_feats.push_back(sf.features[i]);
            if (f == uint32_t(WGPUNativeFeature_SubgroupBarrier)) has_subgroup_barrier = true;
        }
    }
    (void)has_subgroup_barrier;
    wgpuSupportedFeaturesFreeMembers(sf);

    WGPUDeviceDescriptor dev_desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    dev_desc.label = WGPUStringView{"ftq_webgpu", WGPU_STRLEN};
    dev_desc.requiredFeatureCount = req_feats.size();
    dev_desc.requiredFeatures = req_feats.empty() ? nullptr : req_feats.data();
    dev_desc.requiredLimits = &req_limits;
    dev_desc.uncapturedErrorCallbackInfo.callback = on_uncaptured_error;

    DeviceReqState dstate{};
    WGPURequestDeviceCallbackInfo cb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.callback = on_request_device;
    cb.userdata1 = &dstate;
    wgpuAdapterRequestDevice(chosen, &dev_desc, cb);
    if (!dstate.done || dstate.status != WGPURequestDeviceStatus_Success || !dstate.device) {
        wgpuAdapterRelease(chosen);
        return FTQ_ERROR_BACKEND;
    }

    WGPUQueue queue = wgpuDeviceGetQueue(dstate.device);
    if (!queue) {
        wgpuDeviceRelease(dstate.device);
        wgpuAdapterRelease(chosen);
        return FTQ_ERROR_BACKEND;
    }

    WGPUSupportedFeatures dev_sf{};
    wgpuDeviceGetFeatures(dstate.device, &dev_sf);
    const uint32_t feat_mask = extract_features_from_list(dev_sf.features, dev_sf.featureCount);
    wgpuSupportedFeaturesFreeMembers(dev_sf);

    WGPULimits actual_limits = WGPU_LIMITS_INIT;
    wgpuDeviceGetLimits(dstate.device, &actual_limits);

    *out_adapter = chosen;
    *out_device = dstate.device;
    *out_queue = queue;
    if (out_name) *out_name = chosen_name;
    if (out_features) *out_features = feat_mask;
    if (out_limits) *out_limits = actual_limits;
    return FTQ_OK;
}

ftq_status provider_inspect_external_device(
    WGPUDevice device,
    uint32_t *out_features,
    WGPULimits *out_limits,
    std::string *out_name) {
    if (!device) return FTQ_ERROR_INVALID_ARG;
    WGPULimits lim = WGPU_LIMITS_INIT;
    if (wgpuDeviceGetLimits(device, &lim) != WGPUStatus_Success) return FTQ_ERROR_BACKEND;
    if (lim.maxStorageBuffersPerShaderStage < 8u ||
        lim.maxComputeInvocationsPerWorkgroup < 256u ||
        lim.maxComputeWorkgroupSizeX < 256u ||
        lim.maxComputeWorkgroupStorageSize < 16384u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    WGPUSupportedFeatures sf{};
    wgpuDeviceGetFeatures(device, &sf);
    const uint32_t mask = extract_features_from_list(sf.features, sf.featureCount);
    wgpuSupportedFeaturesFreeMembers(sf);
    if (out_features) *out_features = mask;
    if (out_limits) *out_limits = lim;
    if (out_name) {
        *out_name = "External WebGPU Device";
    }
    return FTQ_OK;
}

bool provider_needs_enable_subgroups() {
    // Naga (wgpu-native v29) rejects `enable subgroups;` in WGSL; subgroups work directly via WGPUNativeFeature_Subgroup.
    return false;
}

void provider_poll_device(WGPUDevice device, bool wait) {
    wgpuDevicePoll(device, wait ? WGPU_TRUE : WGPU_FALSE, nullptr);
}

ftq_status provider_create_shader_module(WGPUDevice device, const char *wgsl, const char *label,
                                         WGPUShaderModule *out_mod) {
    if (!device || !wgsl || !out_mod) return FTQ_ERROR_INVALID_ARG;
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);

    WGPUShaderSourceWGSL src = WGPU_SHADER_SOURCE_WGSL_INIT;
    src.code = WGPUStringView{wgsl, std::strlen(wgsl)};
    WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    smd.nextInChain = &src.chain;
    if (label) smd.label = WGPUStringView{label, std::strlen(label)};

    const char *trusted_env = std::getenv("FTQ_WEBGPU_TRUSTED_SHADERS");
    WGPUShaderModule sm = (trusted_env && trusted_env[0] == '1')
        ? wgpuDeviceCreateShaderModuleTrusted(device, &smd, WGPUShaderRuntimeChecks_None)
        : wgpuDeviceCreateShaderModule(device, &smd);

    ErrorScopeState err{};
    WGPUPopErrorScopeCallbackInfo pcb = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_pop_error_scope;
    pcb.userdata1 = &err;
    wgpuDevicePopErrorScope(device, pcb);
    while (!err.done) wgpuDevicePoll(device, WGPU_TRUE, nullptr);

    if (err.status != WGPUPopErrorScopeStatus_Success || err.type != WGPUErrorType_NoError || !sm) {
        std::fprintf(stderr, "[ftq_webgpu] shader '%s' failed (%u): %s\n",
                     label ? label : "", uint32_t(err.type), err.message.c_str());
        if (sm) wgpuShaderModuleRelease(sm);
        return FTQ_ERROR_BACKEND;
    }
    *out_mod = sm;
    return FTQ_OK;
}

ftq_status provider_create_compute_pipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *desc,
                                            WGPUComputePipeline *out_cp) {
    if (!device || !desc || !out_cp) return FTQ_ERROR_INVALID_ARG;
    wgpuDevicePushErrorScope(device, WGPUErrorFilter_Validation);
    WGPUComputePipeline cp = wgpuDeviceCreateComputePipeline(device, desc);

    ErrorScopeState err{};
    WGPUPopErrorScopeCallbackInfo pcb = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    pcb.mode = WGPUCallbackMode_AllowSpontaneous;
    pcb.callback = on_pop_error_scope;
    pcb.userdata1 = &err;
    wgpuDevicePopErrorScope(device, pcb);
    while (!err.done) wgpuDevicePoll(device, WGPU_TRUE, nullptr);

    if (err.status != WGPUPopErrorScopeStatus_Success || err.type != WGPUErrorType_NoError || !cp) {
        std::fprintf(stderr, "[ftq_webgpu] pipeline creation failed (%u): %s\n",
                     uint32_t(err.type), err.message.c_str());
        if (cp) wgpuComputePipelineRelease(cp);
        return FTQ_ERROR_BACKEND;
    }
    *out_cp = cp;
    return FTQ_OK;
}

ftq_status provider_submit_and_wait(WGPUDevice device, WGPUQueue queue, WGPUCommandBuffer cmd) {
    if (!device || !queue || !cmd) return FTQ_ERROR_INVALID_ARG;
    QueueWorkState qst{};
    WGPUQueueWorkDoneCallbackInfo qcb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    qcb.mode = WGPUCallbackMode_AllowSpontaneous;
    qcb.callback = on_queue_work_done;
    qcb.userdata1 = &qst;
    wgpuQueueSubmit(queue, 1u, &cmd);
    wgpuQueueOnSubmittedWorkDone(queue, qcb);
    while (!qst.done) {
        wgpuDevicePoll(device, WGPU_TRUE, nullptr);
    }
    if (qst.status != WGPUQueueWorkDoneStatus_Success) {
        std::fprintf(stderr, "[ftq_webgpu] queue wait failed (%u): %s\n",
                     uint32_t(qst.status), qst.message.c_str());
        return FTQ_ERROR_BACKEND;
    }
    return FTQ_OK;
}

ftq_status provider_map_read_sync(WGPUDevice device, WGPUBuffer staging, size_t offset, size_t size, void *dst) {
    if (!device || !staging || (size > 0u && !dst)) return FTQ_ERROR_INVALID_ARG;
    if (size == 0u) return FTQ_OK;
    const size_t map_size = (size + 3u) & ~size_t(3u);
    MapAsyncState mst{};
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = on_map_async;
    mcb.userdata1 = &mst;
    wgpuBufferMapAsync(staging, WGPUMapMode_Read, offset, map_size, mcb);
    while (!mst.done) {
        wgpuDevicePoll(device, WGPU_TRUE, nullptr);
    }
    if (mst.status != WGPUMapAsyncStatus_Success) {
        std::fprintf(stderr, "[ftq_webgpu] buffer map failed (%u): %s\n",
                     uint32_t(mst.status), mst.message.c_str());
        return FTQ_ERROR_BACKEND;
    }
    const void *mapped = wgpuBufferGetConstMappedRange(staging, offset, map_size);
    if (!mapped) {
        wgpuBufferUnmap(staging);
        return FTQ_ERROR_BACKEND;
    }
    std::memcpy(dst, mapped, size);
    wgpuBufferUnmap(staging);
    return FTQ_OK;
}

} // namespace ftq_webgpu_internal
