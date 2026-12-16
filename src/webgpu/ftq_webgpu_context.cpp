// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"
#include "ftq_wgsl_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

bool check_fp16_safe(const ftq_internal::PairLutF32 &lut, const WgpuTileRowRate *rates, uint32_t nr) {
    float max_lut = 0.0f;
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        if (!std::isfinite(lut.a[i]) || !std::isfinite(lut.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(lut.a[i]), std::fabs(lut.b[i])));
    }
    if (max_lut > 65504.0f) return false;
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint32_t fb = rates[r].fine_bits;
        const float eff_delta = rates[r].fine_delta;
        if (fb == 0u || eff_delta == 0.0f) continue;
        if (!std::isfinite(eff_delta) || eff_delta < 6.103515625e-5f || eff_delta > 65504.0f) return false;
        const float half_range = 0.5f * float((1u << fb) - 1u);
        const float max_w = max_lut + half_range * eff_delta;
        if (!std::isfinite(max_w) || max_w > 65504.0f) return false;
    }
    return true;
}

const char *shader_body_for_kind(uint32_t kind, const char **out_entry, const char **out_mod_name,
                                 std::vector<WGPUBufferBindingType> *out_bindings) {
    using namespace ftq_webgpu_shaders;
    const WGPUBufferBindingType RO = WGPUBufferBindingType_ReadOnlyStorage;
    const WGPUBufferBindingType RW = WGPUBufferBindingType_Storage;
    const WGPUBufferBindingType UF = WGPUBufferBindingType_Uniform;

    switch (kind) {
        case kPipeDecodeF32Stored:
            *out_entry = "decode_f32_stored";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeF32RotIn:
            *out_entry = "decode_f32_rot_in";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeF16Stored:
            *out_entry = "decode_f16_stored_aligned";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeDecodeRowTileF32:
            *out_entry = "decode_row_tile_f32";
            *out_mod_name = "decode";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_decode;
        case kPipeFwhtBatchF32:
            *out_entry = "fwht128_batch_f32";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeFwhtBatchF16:
            *out_entry = "fwht128_batch_f16";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeFwhtBatchF32Sg:
            *out_entry = "fwht128_batch_f32_sg";
            *out_mod_name = "fwht_subgroups";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht_subgroups;
        case kPipeFwhtBatchF16Sg:
            *out_entry = "fwht128_batch_f16_sg";
            *out_mod_name = "fwht_subgroups";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht_subgroups;
        case kPipeFwhtColsF32:
            *out_entry = "fwht128_cols_f32";
            *out_mod_name = "fwht";
            *out_bindings = {RW, RO, UF};
            return kWgsl_fwht;
        case kPipeGetRowsRowTileF32:
            *out_entry = "get_rows_row_tile_f32";
            *out_mod_name = "get_rows";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows;
        case kPipeGetRowsRowTileF32Sg:
            *out_entry = "get_rows_row_tile_f32_sg";
            *out_mod_name = "get_rows_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows_subgroups;
        case kPipeGetRowsTile16F32:
            *out_entry = "get_rows_tile16_f32";
            *out_mod_name = "get_rows";
            *out_bindings = {RO, RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_get_rows;
        case kPipeGemvF32Wg128:
            *out_entry = "gemv_f32_wg128";
            *out_mod_name = "gemv";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv;
        case kPipeGemvF32Wg256:
            *out_entry = "gemv_f32_wg256";
            *out_mod_name = "gemv";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv;
        case kPipeGemvSgWg256:
            *out_entry = "gemv_sg_wg256";
            *out_mod_name = "gemv_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv_subgroups;
        case kPipeGemvSgWg512:
            *out_entry = "gemv_sg_wg512";
            *out_mod_name = "gemv_subgroups";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemv_subgroups;
        case kPipeGemmF32Fused:
            *out_entry = "gemm_f32_fused";
            *out_mod_name = "gemm";
            *out_bindings = {RO, RO, RO, RO, RO, RW, UF};
            return kWgsl_gemm;
        case kPipeGemmF32Tiled:
            *out_entry = "gemm_f32_tiled";
            *out_mod_name = "gemm_tiled";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_tiled;
        case kPipeGemmF32Tiled128:
            *out_entry = "gemm_f32_tiled_128x128";
            *out_mod_name = "gemm_tiled_128";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_tiled_128;
        case kPipeGemmF16Tiled:
            *out_entry = "gemm_f16_tiled_64x64";
            *out_mod_name = "gemm_f16_tiled";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_f16_tiled;
        case kPipeGemmF16Tiled128:
            *out_entry = "gemm_f16_tiled_128x128";
            *out_mod_name = "gemm_f16_tiled_128";
            *out_bindings = {RO, RO, RW, UF};
            return kWgsl_gemm_f16_tiled_128;
        case kPipeEpilogueApply:
            *out_entry = "epilogue_apply";
            *out_mod_name = "epilogue";
            *out_bindings = {RO, RO, RO, RO, RW, UF};
            return kWgsl_epilogue;
        case kPipeEpilogueInplace:
            *out_entry = "epilogue_apply_inplace";
            *out_mod_name = "epilogue";
            *out_bindings = {RO, RO, RO, RO, RW, UF};
            return kWgsl_epilogue;
        case kPipePackF32ToF16Pairs:
            *out_entry = "pack_f32_to_f16_strided";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        case kPipeF16ToF32Pad:
            *out_entry = "f16_to_f32_pad";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        case kPipeF32StridedPad:
            *out_entry = "f32_strided_pad";
            *out_mod_name = "convert";
            *out_bindings = {RO, RW, UF};
            return kWgsl_convert;
        default:
            return nullptr;
    }
}

bool pipeline_uses_overrides(uint32_t kind) {
    return kind == kPipeGemvF32Wg128 || kind == kPipeGemvF32Wg256 ||
           kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512 ||
           kind == kPipeGemmF32Fused;
}

bool pipeline_is_subgroup_gemv(uint32_t kind) {
    return kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512;
}

ftq_status finish_ctx_init(ftq_webgpu_ctx *ctx) {
    static const uint32_t kZero[4] = {0u, 0u, 0u, 0u};
    ctx->dummy_u32 = create_buffer(
        ctx->device,
        WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
        sizeof(kZero), kZero);
    if (!ctx->dummy_u32) return FTQ_ERROR_OUT_OF_MEMORY;
    return FTQ_OK;
}

} // namespace

namespace ftq_webgpu_internal {

ftq_status get_pipeline(ftq_webgpu_ctx *ctx, const PipelineKey &key, CachedPipeline *out) {
    if (!ctx || !out) return FTQ_ERROR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->pipelines.find(key);
    if (it != ctx->pipelines.end()) {
        *out = it->second;
        return FTQ_OK;
    }

    const char *entry = nullptr;
    const char *mod_name = nullptr;
    std::vector<WGPUBufferBindingType> bindings;
    const char *body = shader_body_for_kind(key.kind, &entry, &mod_name, &bindings);
    if (!body || !entry || !mod_name) return FTQ_ERROR_UNSUPPORTED;

    std::string mod_key(mod_name);
    WGPUShaderModule sm = nullptr;
    auto mit = ctx->modules.find(mod_key);
    if (mit != ctx->modules.end()) {
        sm = mit->second;
    } else {
        std::string full_src;
        if (key.kind != kPipeGemmF32Tiled && key.kind != kPipeGemmF32Tiled128 &&
            key.kind != kPipeGemmF16Tiled && key.kind != kPipeGemmF16Tiled128 &&
            key.kind != kPipeEpilogueApply && key.kind != kPipeEpilogueInplace &&
            key.kind != kPipePackF32ToF16Pairs && key.kind != kPipeF16ToF32Pad &&
            key.kind != kPipeF32StridedPad) {
            full_src = std::string(ftq_webgpu_shaders::kWgsl_ftq_common) + "\n" + body;
        } else {
            full_src = body;
        }
        ftq_status st = provider_create_shader_module(ctx->device, full_src.c_str(), mod_name, &sm);
        if (st != FTQ_OK) return st;
        ctx->modules.emplace(mod_key, sm);
    }

    WGPUBindGroupLayout bgl = create_storage_bgl(ctx->device, bindings.data(), bindings.size());
    if (!bgl) return FTQ_ERROR_OUT_OF_MEMORY;

    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1u;
    pld.bindGroupLayouts = &bgl;
    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);
    if (!pl) {
        wgpuBindGroupLayoutRelease(bgl);
        return FTQ_ERROR_BACKEND;
    }

    WGPUConstantEntry consts[5] = {
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
        WGPU_CONSTANT_ENTRY_INIT,
    };
    size_t n_consts = 0u;
    if (pipeline_uses_overrides(key.kind)) {
        consts[0].key = WGPUStringView{"STATIC_NC", WGPU_STRLEN};
        consts[0].value = double(key.nc);
        consts[1].key = WGPUStringView{"STATIC_FB", WGPU_STRLEN};
        consts[1].value = double(key.fb);
        consts[2].key = WGPUStringView{"VAR_RATE", WGPU_STRLEN};
        consts[2].value = key.var_rate ? 1.0 : 0.0;
        n_consts = 3u;
        if (pipeline_is_subgroup_gemv(key.kind)) {
            consts[3].key = WGPUStringView{"USE_SMEM_LUT", WGPU_STRLEN};
            consts[3].value = (key.extra & 1u) ? 1.0 : 0.0;
            consts[4].key = WGPUStringView{"USE_F16_IO", WGPU_STRLEN};
            consts[4].value = (key.extra & 2u) ? 1.0 : 0.0;
            n_consts = 5u;
        }
    }

    WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    cpd.layout = pl;
    cpd.compute.module = sm;
    cpd.compute.entryPoint = WGPUStringView{entry, std::strlen(entry)};
    cpd.compute.constantCount = n_consts;
    cpd.compute.constants = n_consts ? consts : nullptr;

    WGPUComputePipeline cp = nullptr;
    ftq_status st = provider_create_compute_pipeline(ctx->device, &cpd, &cp);
    if (st != FTQ_OK) {
        wgpuPipelineLayoutRelease(pl);
        wgpuBindGroupLayoutRelease(bgl);
        return st;
    }

    CachedPipeline cached{bgl, pl, cp};
    ctx->pipelines.emplace(key, cached);
    *out = cached;
    return FTQ_OK;
}

} // namespace ftq_webgpu_internal

extern "C" {

ftq_status ftq_webgpu_create(ftq_webgpu_ctx **out_ctx) {
    return ftq_webgpu_create_selected(nullptr, out_ctx);
}

ftq_status ftq_webgpu_create_selected(const ftq_webgpu_adapter_desc *desc, ftq_webgpu_ctx **out_ctx) {
    if (!out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;

    auto *ctx = new (std::nothrow) ftq_webgpu_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;

    ftq_status st = provider_create_instance(&ctx->instance);
    if (st != FTQ_OK) {
        delete ctx;
        return st;
    }
    ctx->owns_instance = true;

    st = provider_select_and_create_device(
        ctx->instance, desc, &ctx->adapter, &ctx->device, &ctx->queue,
        &ctx->device_name, &ctx->features, &ctx->limits);
    if (st != FTQ_OK) {
        ftq_webgpu_destroy(ctx);
        return st;
    }
    ctx->owns_adapter = true;
    ctx->owns_device = true;
    ctx->owns_queue = true;

    st = finish_ctx_init(ctx);
    if (st != FTQ_OK) {
        ftq_webgpu_destroy(ctx);
        return st;
    }
    *out_ctx = ctx;
    return FTQ_OK;
}

ftq_status ftq_webgpu_create_with_device(WGPUInstance instance, WGPUDevice device, WGPUQueue queue,
                                         ftq_webgpu_ctx **out_ctx) {
    if (!device || !out_ctx) return FTQ_ERROR_INVALID_ARG;
    *out_ctx = nullptr;

    auto *ctx = new (std::nothrow) ftq_webgpu_ctx();
    if (!ctx) return FTQ_ERROR_OUT_OF_MEMORY;

    if (instance) {
        wgpuInstanceAddRef(instance);
        ctx->instance = instance;
        ctx->owns_instance = true;
    }
    wgpuDeviceAddRef(device);
    ctx->device = device;
    ctx->owns_device = true;

    if (queue) {
        wgpuQueueAddRef(queue);
        ctx->queue = queue;
    } else {
        ctx->queue = wgpuDeviceGetQueue(device);
        if (!ctx->queue) {
            ftq_webgpu_destroy(ctx);
            return FTQ_ERROR_BACKEND;
        }
    }
    ctx->owns_queue = true;

    ftq_status st = provider_inspect_external_device(
        device, &ctx->features, &ctx->limits, &ctx->device_name);
    if (st != FTQ_OK) {
        ftq_webgpu_destroy(ctx);
        return st;
    }
    st = finish_ctx_init(ctx);
    if (st != FTQ_OK) {
        ftq_webgpu_destroy(ctx);
        return st;
    }
    *out_ctx = ctx;
    return FTQ_OK;
}

void ftq_webgpu_destroy(ftq_webgpu_ctx *ctx) {
    if (!ctx) return;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        for (auto &kv : ctx->pipelines) {
            if (kv.second.cp) wgpuComputePipelineRelease(kv.second.cp);
            if (kv.second.pl) wgpuPipelineLayoutRelease(kv.second.pl);
            if (kv.second.bgl) wgpuBindGroupLayoutRelease(kv.second.bgl);
        }
        ctx->pipelines.clear();
        for (auto &kv : ctx->modules) {
            if (kv.second) wgpuShaderModuleRelease(kv.second);
        }
        ctx->modules.clear();
    }
    if (ctx->dummy_u32) wgpuBufferRelease(ctx->dummy_u32);
    if (ctx->owns_queue && ctx->queue) wgpuQueueRelease(ctx->queue);
    if (ctx->owns_device && ctx->device) wgpuDeviceRelease(ctx->device);
    if (ctx->owns_adapter && ctx->adapter) wgpuAdapterRelease(ctx->adapter);
    if (ctx->owns_instance && ctx->instance) wgpuInstanceRelease(ctx->instance);
    delete ctx;
}

const char *ftq_webgpu_device_name(const ftq_webgpu_ctx *ctx) {
    if (!ctx) return nullptr;
    return ctx->device_name.c_str();
}

WGPUDevice ftq_webgpu_device(const ftq_webgpu_ctx *ctx) {
    return ctx ? ctx->device : nullptr;
}

WGPUQueue ftq_webgpu_queue(const ftq_webgpu_ctx *ctx) {
    return ctx ? ctx->queue : nullptr;
}

uint32_t ftq_webgpu_features(const ftq_webgpu_ctx *ctx) {
    return ctx ? ctx->features : 0u;
}

ftq_status ftq_webgpu_tensor_create(ftq_webgpu_ctx *ctx, const ftq_tensor *host_tensor,
                                    ftq_webgpu_tensor **out_tensor) {
    if (!ctx || !host_tensor || !out_tensor) return FTQ_ERROR_INVALID_ARG;
    *out_tensor = nullptr;

    ftq_status st = ftq_tensor_validate(host_tensor);
    if (st != FTQ_OK) return st;

    const ftq_format &fmt = host_tensor->fmt;
    const uint32_t pr = ftq_internal::padded_rows_for(fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;

    const bool is_rt = (fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const bool is_var = (fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
    if (host_tensor->payload_bytes > ctx->limits.maxStorageBufferBindingSize - 16ull) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    auto *t = new (std::nothrow) ftq_webgpu_tensor();
    if (!t) return FTQ_ERROR_OUT_OF_MEMORY;
    t->owner = ctx;
    t->fmt = fmt;
    t->pr = pr;
    t->pc = pc;
    t->is_row_tile = is_rt;
    t->is_var_rate = is_var;

    // Pad payload to 4B + 8B zero guard so unaligned ROW_TILE u32 reads never read past allocation.
    const uint64_t pl_pad_bytes = ((host_tensor->payload_bytes + 3ull) & ~3ull) + 8ull;
    std::vector<uint8_t> pl_host(size_t(pl_pad_bytes), 0u);
    std::memcpy(pl_host.data(), host_tensor->payload, size_t(host_tensor->payload_bytes));
    t->payload_bytes = pl_pad_bytes;
    t->payload = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                               pl_pad_bytes, pl_host.data());
    if (!t->payload) {
        ftq_webgpu_tensor_destroy(t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    // Scales expanded to float[pr].
    std::vector<float> scales_f32(pr, 0.0f);
    for (uint32_t r = 0u; r < pr; ++r) {
        scales_f32[r] = ftq_internal::load_row_scale(host_tensor, r);
    }
    t->scales_bytes = uint64_t(pr) * sizeof(float);
    t->scales = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                              t->scales_bytes, scales_f32.data());
    if (!t->scales) {
        ftq_webgpu_tensor_destroy(t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    // LUT packed as uint32_t half2.
    uint32_t lut_h2_host[FTQ_LUT_MAX_ENTRIES]{};
    ftq_internal::resolve_lut_half2_u32(fmt.lut_kind, host_tensor->lut, lut_h2_host, &t->lut_entries);
    if (t->lut_entries == 0u) {
        ftq_webgpu_tensor_destroy(t);
        return FTQ_ERROR_UNSUPPORTED;
    }
    t->lut_bytes = uint64_t(t->lut_entries) * sizeof(uint32_t);
    t->lut_h2 = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                              t->lut_bytes, lut_h2_host);
    if (!t->lut_h2) {
        ftq_webgpu_tensor_destroy(t);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_rate_spec spec{};
    if (is_rt) {
        ftq_rate_info(fmt.rate_q3, &spec);
        t->static_nc = spec.nc;
        t->static_fb = spec.fine_bits;
        t->row_tile_bytes = 2u * uint32_t(fmt.rate_q3);
        t->row_tile_delta = (fmt.fine_delta > 0.0f) ? fmt.fine_delta : spec.default_delta;
        t->fp16_safe = false;
    } else {
        const uint32_t nr = pr / 16u;
        std::vector<WgpuTileRowRate> rates(nr);
        uint64_t word_off = 0ull;
        for (uint32_t tr = 0u; tr < nr; ++tr) {
            const uint16_t rq3 = is_var ? host_tensor->row_meta[tr].rate_q3 : fmt.rate_q3;
            ftq_rate_info(rq3, &spec);
            const float raw_d = is_var ? host_tensor->row_meta[tr].fine_delta : fmt.fine_delta;
            const float eff_d = (raw_d > 0.0f) ? raw_d : spec.default_delta;
            if (is_var) {
                const uint64_t bo = host_tensor->row_meta[tr].byte_offset;
                if ((bo & 3ull) != 0ull || (bo >> 2u) > UINT32_MAX) {
                    ftq_webgpu_tensor_destroy(t);
                    return FTQ_ERROR_UNSUPPORTED;
                }
                word_off = bo >> 2u;
            } else {
                if (word_off > UINT32_MAX) {
                    ftq_webgpu_tensor_destroy(t);
                    return FTQ_ERROR_UNSUPPORTED;
                }
            }
            rates[tr] = WgpuTileRowRate{uint32_t(word_off), eff_d, spec.nc, spec.fine_bits};
            if (!is_var) {
                word_off += uint64_t(pc / 16u) * (uint64_t(spec.tile_bytes) / 4ull);
            }
        }
        if (!is_var) {
            t->static_nc = spec.nc;
            t->static_fb = spec.fine_bits;
        }
        t->row_rates_bytes = uint64_t(nr) * sizeof(WgpuTileRowRate);
        t->row_rates = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                     t->row_rates_bytes, rates.data());
        if (!t->row_rates) {
            ftq_webgpu_tensor_destroy(t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }

        ftq_internal::PairLutF32 lut32{};
        ftq_internal::resolve_lut_f32(host_tensor, lut32);
        t->fp16_safe = check_fp16_safe(lut32, rates.data(), nr);
    }

    if (fmt.flags & FTQ_FLAG_ROT_IN_128) {
        const uint64_t sb = pc / 8u;
        const uint64_t sb_pad = (sb + 3ull) & ~3ull;
        std::vector<uint8_t> tmp(size_t(sb_pad), 0u);
        std::memcpy(tmp.data(), host_tensor->signs_in, size_t(sb));
        t->signs_in_bytes = sb;
        t->signs_in = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                    sb_pad, tmp.data());
        if (!t->signs_in) {
            ftq_webgpu_tensor_destroy(t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }
    if (fmt.flags & FTQ_FLAG_ROT_OUT_128) {
        const uint64_t sb = pr / 8u;
        const uint64_t sb_pad = (sb + 3ull) & ~3ull;
        std::vector<uint8_t> tmp(size_t(sb_pad), 0u);
        std::memcpy(tmp.data(), host_tensor->signs_out, size_t(sb));
        t->signs_out_bytes = sb;
        t->signs_out = create_buffer(ctx->device, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                     sb_pad, tmp.data());
        if (!t->signs_out) {
            ftq_webgpu_tensor_destroy(t);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }

    *out_tensor = t;
    return FTQ_OK;
}

void ftq_webgpu_tensor_destroy(ftq_webgpu_tensor *tensor) {
    if (!tensor) return;
    if (tensor->payload) wgpuBufferRelease(tensor->payload);
    if (tensor->scales) wgpuBufferRelease(tensor->scales);
    if (tensor->lut_h2) wgpuBufferRelease(tensor->lut_h2);
    if (tensor->signs_in) wgpuBufferRelease(tensor->signs_in);
    if (tensor->signs_out) wgpuBufferRelease(tensor->signs_out);
    if (tensor->row_rates) wgpuBufferRelease(tensor->row_rates);
    delete tensor;
}

} // extern "C"
