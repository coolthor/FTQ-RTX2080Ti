// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_WEBGPU_INTERNAL_HPP
#define FTQ_WEBGPU_INTERNAL_HPP

#include "ftq/ftq_webgpu.h"
#include "ftq_internal.hpp"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#pragma GCC visibility push(hidden)

namespace ftq_webgpu_internal {

struct WgpuTileRowRate {
    uint32_t word_offset;
    float    fine_delta;
    uint32_t nc;
    uint32_t fine_bits;
};
static_assert(sizeof(WgpuTileRowRate) == 16u, "WgpuTileRowRate must be 16 bytes");

struct UniformDecodeCfg {
    uint32_t tiles_per_row;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t pr;
    uint32_t pc;
    uint32_t out_stride_elems;
    uint32_t out_elem_shift;
    uint32_t keep_rotated;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t nc;
    uint32_t fb;
    uint32_t tile_bytes;
    float    fine_delta;
    uint32_t rot_in;
    uint32_t pad0;
};
static_assert(sizeof(UniformDecodeCfg) == 64u, "UniformDecodeCfg must be 64 bytes");

struct UniformFwhtCfg {
    uint32_t batch;
    uint32_t padded_width;
    uint32_t blocks_per_line;
    uint32_t line_stride_elems;
    uint32_t pre_sign;
    uint32_t has_signs;
    uint32_t data_word_shift;
    uint32_t signs_word_shift;
};
static_assert(sizeof(UniformFwhtCfg) == 32u, "UniformFwhtCfg must be 32 bytes");

struct UniformGetRowsCfg {
    uint32_t rows;
    uint32_t cols;
    uint32_t pc;
    uint32_t nc;
    uint32_t fb;
    uint32_t tile_bytes;
    float    fine_delta;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t rot_in;
    uint32_t dst_stride_elems;
    uint32_t n_rows_gather;
    uint32_t ids_word_shift;
    uint32_t dst_word_shift;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(UniformGetRowsCfg) == 64u, "UniformGetRowsCfg must be 64 bytes");

struct UniformGemvCfg {
    uint32_t tiles_per_row;
    uint32_t out_rows_lim;
    uint32_t valid_cols;
    uint32_t x_elem_shift;
    uint32_t y_elem_shift;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t pad0;
};
static_assert(sizeof(UniformGemvCfg) == 32u, "UniformGemvCfg must be 32 bytes");

struct UniformGemmCfg {
    uint32_t tiles_per_row;
    uint32_t valid_cols;
    uint32_t out_rows_lim;
    uint32_t batch;
    uint32_t ld_x_elems;
    uint32_t ld_y_elems;
    uint32_t x_word_shift;
    uint32_t y_word_shift;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint32_t row_tile_off;
    uint32_t use_f16_io;
};
static_assert(sizeof(UniformGemmCfg) == 48u, "UniformGemmCfg must be 48 bytes");

struct UniformF16ConvertCfg {
    uint32_t batch;
    uint32_t valid_cols;
    uint32_t pc;
    uint32_t ld_src_elems;
    uint32_t ld_dst_elems;
    uint32_t src_word_shift;
    uint32_t dst_word_shift;
    uint32_t pad0;
};
static_assert(sizeof(UniformF16ConvertCfg) == 32u, "UniformF16ConvertCfg must be 32 bytes");

struct UniformEpilogueCfg {
    uint32_t glu_op;
    float    glu_alpha;
    float    glu_limit;
    uint32_t bias_kind;
    uint32_t gbias_kind;
    uint32_t out_rows;
    uint32_t batch;
    uint32_t has_gate;
    uint32_t ld_u_elems;
    uint32_t ld_g_elems;
    uint32_t ld_y_elems;
    uint32_t bias_row_elems;
    uint32_t gbias_row_elems;
    uint32_t u_word_shift;
    uint32_t g_word_shift;
    uint32_t bias_word_shift;
    uint32_t gbias_word_shift;
    uint32_t y_word_shift;
    uint32_t u_from_y;
    uint32_t ext_up;
};
static_assert(sizeof(UniformEpilogueCfg) == 80u, "UniformEpilogueCfg must be 80 bytes");

struct PipelineKey {
    uint32_t kind;
    uint32_t nc;
    uint32_t fb;
    uint32_t var_rate;
    uint32_t lut_entries;
    uint32_t tiles_per_row;
    uint32_t extra;

    bool operator==(const PipelineKey &o) const {
        return kind == o.kind && nc == o.nc && fb == o.fb && var_rate == o.var_rate &&
               lut_entries == o.lut_entries && tiles_per_row == o.tiles_per_row && extra == o.extra;
    }
};

struct PipelineKeyHash {
    size_t operator()(const PipelineKey &k) const {
        uint64_t h = uint64_t(k.kind) * 0x9E3779B97F4A7C15ull;
        h ^= uint64_t(k.nc) << 8;
        h ^= uint64_t(k.fb) << 16;
        h ^= uint64_t(k.var_rate) << 20;
        h ^= uint64_t(k.lut_entries) << 24;
        h ^= uint64_t(k.tiles_per_row) << 36;
        h ^= uint64_t(k.extra) * 0xBF58476D1CE4E5B9ull;
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        return size_t(h);
    }
};

enum PipelineKind : uint32_t {
    kPipeDecodeF32Stored = 1u,
    kPipeDecodeF32RotIn = 2u,
    kPipeDecodeF16Stored = 3u,
    kPipeDecodeF16RotIn = 4u,
    kPipeDecodeRowTileF32 = 5u,
    kPipeDecodeRowTileF16 = 6u,
    kPipeFwhtColsF32 = 7u,
    kPipeFwhtBatchF32 = 8u,
    kPipeFwhtBatchF16 = 9u,
    kPipeGetRowsRowTileF32 = 10u,
    kPipeGetRowsTile16F32 = 11u,
    kPipeGemvF32 = 12u,
    kPipeGemvF32Wg128 = 13u,
    kPipeGemvF32Wg256 = 14u,
    kPipeGemvF32Subgroup = 15u,
    kPipeGemmF32Fused = 16u,
    kPipeGemmF32Tiled = 17u,
    kPipeGemmF16Tiled = 18u,
    kPipeF32ToF16Pad = 19u,
    kPipeF16ToF32Pad = 20u,
    kPipeEpilogueApply = 21u,
    kPipeEpilogueInplace = 22u,
    kPipePackF32ToF16Pairs = 23u,
    kPipeGemmF32FusedVec = 24u,
    kPipeF32StridedPad = 25u,
    kPipeFwhtBatchF32Sg = 26u,
    kPipeFwhtBatchF16Sg = 27u,
    kPipeGetRowsRowTileF32Sg = 28u,
    kPipeGemvSgWg256 = 29u,
    kPipeGemvSgWg512 = 30u,
    kPipeGemmF32Tiled128 = 31u,
    kPipeGemmF16Tiled128 = 32u,
};

struct CachedPipeline {
    WGPUBindGroupLayout bgl = nullptr;
    WGPUPipelineLayout  pl = nullptr;
    WGPUComputePipeline cp = nullptr;
};

/* ---------- Provider layer (implemented in ftq_webgpu_provider_wgpu.cpp) ---------- */
ftq_status provider_create_instance(WGPUInstance *out_inst);
ftq_status provider_select_and_create_device(
    WGPUInstance inst,
    const ftq_webgpu_adapter_desc *desc,
    WGPUAdapter *out_adapter,
    WGPUDevice *out_device,
    WGPUQueue *out_queue,
    std::string *out_name,
    uint32_t *out_features,
    WGPULimits *out_limits);
ftq_status provider_inspect_external_device(
    WGPUDevice device,
    uint32_t *out_features,
    WGPULimits *out_limits,
    std::string *out_name);
bool provider_needs_enable_subgroups();
void provider_poll_device(WGPUDevice device, bool wait);
ftq_status provider_create_shader_module(WGPUDevice device, const char *wgsl, const char *label,
                                         WGPUShaderModule *out_mod);
ftq_status provider_create_compute_pipeline(WGPUDevice device, const WGPUComputePipelineDescriptor *desc,
                                            WGPUComputePipeline *out_cp);
ftq_status provider_submit_and_wait(WGPUDevice device, WGPUQueue queue, WGPUCommandBuffer cmd);
ftq_status provider_map_read_sync(WGPUDevice device, WGPUBuffer staging, size_t offset, size_t size, void *dst);

/* ---------- Buffer / Binding / Alignment Helpers ---------- */
struct AlignedBinding {
    uint64_t offset;
    uint64_t size;
    uint32_t elem_shift;
};

inline bool make_aligned_binding(uint64_t byte_off, uint64_t byte_len, uint64_t buf_size,
                                 uint32_t min_align, uint32_t elem_bytes, AlignedBinding *out) {
    if (byte_len == 0u || byte_off > buf_size || byte_len > buf_size - byte_off) return false;
    const uint64_t mask = uint64_t(min_align) - 1ull;
    const uint64_t bind_off = byte_off & ~mask;
    const uint64_t delta = byte_off - bind_off;
    if ((delta % elem_bytes) != 0u) return false;
    uint64_t bind_sz = (delta + byte_len + 3ull) & ~3ull;
    if (bind_off + bind_sz > buf_size) {
        // Clamp to buffer end if delta + byte_len fits and buffer size is 4B-aligned.
        if (bind_off + delta + byte_len <= buf_size && (buf_size & 3ull) == 0ull) {
            bind_sz = buf_size - bind_off;
        } else {
            return false;
        }
    }
    out->offset = bind_off;
    out->size = bind_sz;
    out->elem_shift = uint32_t(delta / elem_bytes);
    return true;
}

inline WGPUBuffer create_buffer(WGPUDevice dev, WGPUBufferUsage usage, uint64_t size, const void *init_data) {
    const uint64_t aligned_sz = std::max<uint64_t>(4ull, (size + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = usage;
    bd.size = aligned_sz;
    bd.mappedAtCreation = init_data ? WGPU_TRUE : WGPU_FALSE;
    WGPUBuffer buf = wgpuDeviceCreateBuffer(dev, &bd);
    if (!buf) return nullptr;
    if (init_data) {
        void *ptr = wgpuBufferGetMappedRange(buf, 0, size_t(aligned_sz));
        if (!ptr) {
            wgpuBufferRelease(buf);
            return nullptr;
        }
        if (aligned_sz > size) std::memset(static_cast<uint8_t *>(ptr) + size, 0, size_t(aligned_sz - size));
        if (size > 0u) std::memcpy(ptr, init_data, size_t(size));
        wgpuBufferUnmap(buf);
    }
    return buf;
}

template <typename T>
inline WGPUBuffer create_uniform_buffer(WGPUDevice dev, const T &val) {
    return create_buffer(dev, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, sizeof(T), &val);
}

inline WGPUBindGroupLayout create_storage_bgl(WGPUDevice dev, const WGPUBufferBindingType *types, size_t count) {
    std::vector<WGPUBindGroupLayoutEntry> entries(count, WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT);
    for (size_t i = 0; i < count; ++i) {
        entries[i].binding = uint32_t(i);
        entries[i].visibility = WGPUShaderStage_Compute;
        entries[i].buffer.type = types[i];
    }
    WGPUBindGroupLayoutDescriptor desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    desc.entryCount = count;
    desc.entries = entries.data();
    return wgpuDeviceCreateBindGroupLayout(dev, &desc);
}

inline WGPUBindGroup create_bind_group(WGPUDevice dev, WGPUBindGroupLayout bgl,
                                      const WGPUBuffer *bufs, const uint64_t *offs,
                                      const uint64_t *sizes, size_t count) {
    std::vector<WGPUBindGroupEntry> entries(count, WGPU_BIND_GROUP_ENTRY_INIT);
    for (size_t i = 0; i < count; ++i) {
        entries[i].binding = uint32_t(i);
        entries[i].buffer = bufs[i];
        entries[i].offset = offs[i];
        entries[i].size = sizes[i];
    }
    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.layout = bgl;
    desc.entryCount = count;
    desc.entries = entries.data();
    return wgpuDeviceCreateBindGroup(dev, &desc);
}

inline ftq_status dispatch_compute(
    WGPUDevice dev, WGPUCommandEncoder enc, const CachedPipeline &cp,
    const WGPUBuffer *bufs, const uint64_t *offs, const uint64_t *sizes, size_t n_bindings,
    uint32_t gx, uint32_t gy, uint32_t gz) {
    if (gx == 0u || gy == 0u || gz == 0u) return FTQ_OK;
    WGPUBindGroup bg = create_bind_group(dev, cp.bgl, bufs, offs, sizes, n_bindings);
    if (!bg) return FTQ_ERROR_OUT_OF_MEMORY;
    WGPUComputePassDescriptor pass_desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &pass_desc);
    if (!pass) {
        wgpuBindGroupRelease(bg);
        return FTQ_ERROR_BACKEND;
    }
    wgpuComputePassEncoderSetPipeline(pass, cp.cp);
    wgpuComputePassEncoderSetBindGroup(pass, 0u, bg, 0u, nullptr);
    wgpuComputePassEncoderDispatchWorkgroups(pass, gx, gy, gz);
    wgpuComputePassEncoderEnd(pass);
    wgpuComputePassEncoderRelease(pass);
    wgpuBindGroupRelease(bg);
    return FTQ_OK;
}

inline bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                            ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size(size_t(ncols), elem_bytes, &row_bytes)) return false;
    if (nrows > 1u && !ftq_internal::safe_mul_size(size_t(nrows - 1u), size_t(stride_bytes), &prev_span)) {
        return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

inline uint32_t lut_shift_for(uint32_t entries) {
    return (entries == FTQ_LUT_FIB1024) ? 21u : 22u;
}

/* ---------- Context & Tensor Definitions ---------- */
ftq_status get_pipeline(ftq_webgpu_ctx *ctx, const PipelineKey &key, CachedPipeline *out);
ftq_status encode_fwht128_cols_f32(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                  WGPUBuffer buf_mat, uint64_t mat_off, uint64_t mat_bytes,
                                  WGPUBuffer buf_signs, uint32_t pr, uint32_t pc);
ftq_status encode_f32_to_f16_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                 WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                 WGPUBuffer buf_dst, uint32_t batch, uint32_t valid_cols, uint32_t pc);
ftq_status encode_f16_to_f32_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                 WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                 WGPUBuffer buf_dst, uint32_t batch, uint32_t valid_cols, uint32_t pc);
ftq_status encode_f32_strided_pad(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                  WGPUBuffer buf_src, uint64_t off_src, uint32_t ld_src_elems,
                                  WGPUBuffer buf_dst, uint64_t off_dst, uint32_t ld_dst_elems,
                                  uint32_t rows, uint32_t valid_cols, uint32_t dst_cols_lim);
ftq_status encode_pack_f32_to_f16_pub(ftq_webgpu_ctx *ctx, WGPUCommandEncoder enc,
                                      WGPUBuffer src, uint64_t src_off, uint64_t src_span, uint32_t src_stride_elems,
                                      WGPUBuffer dst, uint64_t dst_off, uint64_t dst_span, uint32_t dst_stride_elems,
                                      uint32_t rows, uint32_t cols);
ftq_status encode_gemm_f32_slice(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    uint32_t batch, uint32_t row_tile_off, uint32_t out_rows,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags, bool raw_rot_out);

} // namespace ftq_webgpu_internal

struct ftq_webgpu_ctx {
    WGPUInstance instance = nullptr;
    WGPUAdapter  adapter = nullptr;
    WGPUDevice   device = nullptr;
    WGPUQueue    queue = nullptr;
    bool         owns_instance = false;
    bool         owns_adapter = false;
    bool         owns_device = false;
    bool         owns_queue = false;
    uint32_t     features = 0u;
    WGPULimits   limits{};
    std::string  device_name;
    WGPUBuffer   dummy_u32 = nullptr;

    std::mutex mu;
    std::unordered_map<std::string, WGPUShaderModule> modules;
    std::unordered_map<ftq_webgpu_internal::PipelineKey, ftq_webgpu_internal::CachedPipeline,
                       ftq_webgpu_internal::PipelineKeyHash> pipelines;
};

struct ftq_webgpu_tensor {
    ftq_webgpu_ctx *owner = nullptr;
    ftq_format      fmt{};
    uint32_t        pr = 0u;
    uint32_t        pc = 0u;
    bool            is_row_tile = false;
    bool            is_var_rate = false;
    bool            fp16_safe = false;
    uint32_t        static_nc = 0u;
    uint32_t        static_fb = 0u;
    uint32_t        row_tile_bytes = 0u;
    float           row_tile_delta = 0.0f;
    uint32_t        lut_entries = 0u;
    uint64_t        payload_bytes = 0u;
    uint64_t        scales_bytes = 0u;
    uint64_t        lut_bytes = 0u;
    uint64_t        signs_in_bytes = 0u;
    uint64_t        signs_out_bytes = 0u;
    uint64_t        row_rates_bytes = 0u;

    WGPUBuffer      payload = nullptr;
    WGPUBuffer      scales = nullptr;
    WGPUBuffer      lut_h2 = nullptr;
    WGPUBuffer      signs_in = nullptr;
    WGPUBuffer      signs_out = nullptr;
    WGPUBuffer      row_rates = nullptr;
};

#pragma GCC visibility pop

#endif /* FTQ_WEBGPU_INTERNAL_HPP */
