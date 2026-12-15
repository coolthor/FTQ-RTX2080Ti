// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Internal declarations shared by the Metal backend translation units (mirrors src/cuda/ftq_cuda_internal.cuh):
//   ftq_metal_shaders_core.mm / ftq_metal_shaders_gemm.mm  embedded MSL sources
//   ftq_metal_context.mm    context / library / pipeline setup, scratch pool, dense tensors, shared helpers, bridge
//   ftq_metal_gemm.mm       dense GEMV / GEMM entry points and the GEMV benchmark
//   ftq_metal_decode.mm     decode, i8 dequant and FWHT entry points
//   ftq_metal_moe_table.mm  MoE tables and uniform-rate MoE pipelines
//   ftq_metal_moe_gemm.mm   MoE GEMM (decode GEMV, grouped prefill) entry point
//   ftq_metal_epilogue.mm   fused epilogue entry points (uses only the ftq_metal_bridge views below)
// Everything after the includes and the Objective-C scratch batch class is hidden from libftq_metal's exports.
#ifndef FTQ_METAL_INTERNAL_HPP
#define FTQ_METAL_INTERNAL_HPP

#if !__has_feature(objc_arc)
#error "src/metal must be compiled with -fobjc-arc"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "ftq/ftq_metal.h"
#include "ftq_internal.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

// Scratch buffers checked out against one command buffer (released by its completion handler), plus the compute
// encoder borrowed through ftq_metal_set_encoder. Implemented in ftq_metal_context.mm.
@interface FTQCmdScratchBatch : NSObject {
@public
    std::vector<id<MTLBuffer>> bufs;
    id<MTLComputeCommandEncoder> borrowedEnc;
    bool borrowedConcurrent;
}
@end

#define FTQ_METAL_HIDDEN __attribute__((visibility("hidden")))
#define FTQ_METAL_BRIDGE_API FTQ_METAL_HIDDEN

#pragma GCC visibility push(hidden)

namespace ftq_metal_internal {

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

// Mirrors TileRowRate in MSL. Offsets are in 32-bit words, including for variable-rate tile rows.
struct TileRowRate {
    uint64_t word_offset;
    float fine_delta;
    uint16_t nc, fine_bits;
};
static_assert(sizeof(TileRowRate) == 16);

struct RowTileCfg {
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
};
static_assert(sizeof(RowTileCfg) == 48u);

struct alignas(16) I8RowParam {
    float dst_scale;
    float rscale;
    float inv;
    uint32_t is_grid; /* 0 = normal, 1 = grid (1/64), 2 = tiny-normal boost (0x1p64f) */
};
static_assert(sizeof(I8RowParam) == 16);

struct MetalMoeSlot {
    uint64_t payload_off_words;
    uint64_t scales_off_elems;
    uint64_t row_rates_off_elems;
    uint64_t lut_off_elems;
    uint64_t lut_half2_off_elems;
    uint64_t lut_i8_off_elems;
    uint64_t signs_in_off_bytes;
    uint64_t signs_out_off_bytes;
    uint32_t pr;
    uint32_t pc;
    uint32_t flags;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint16_t nc;
    uint16_t fine_bits;
    uint8_t  is_var;
    uint8_t  valid;
    uint16_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(MetalMoeSlot) == 96);

struct MetalMoeTile {
    uint32_t slot;
    uint32_t pos_start;
    uint32_t m_len;
    uint32_t pad;
};
static_assert(sizeof(MetalMoeTile) == 16);

struct MetalMoeArgs {
    uint32_t n_pairs;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_slots;
    uint32_t n_logical_experts;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t flags;
    uint64_t ids_slot_s;
    uint64_t ids_tok_s;
    uint64_t x_slot_s;
    uint64_t x_tok_s;
    uint64_t y_slot_s;
    uint64_t y_tok_s;
    uint32_t x_is_rot_buf;
    uint32_t y_is_rot_buf;
    uint32_t pc_max;
    uint32_t pr_max;
    uint32_t max_m_tiles;
    uint32_t tile_m;
};
static_assert(sizeof(MetalMoeArgs) == 104);

/* Embedded MSL sources (ftq_metal_shaders_core.mm / ftq_metal_shaders_gemm.mm). */
extern const char kShaderCommon[];  /* prelude prepended to every library */
extern const char kShaderCore[];    /* dense GEMV, decode, i8 dequant, FWHT (first half of the main library) */
extern const char kShaderGemmMoe[]; /* dense GEMM + MoE kernels (second half, continues kShaderCore) */
extern const char kShaderTensor[];  /* Metal 4 matmul2d dense + MoE grouped kernels */

enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};

struct ScratchPool {
    std::mutex mu;
    id<MTLDevice> device = nil;
    std::vector<Buffer> free_bufs;
    size_t cached_bytes = 0;
    static constexpr size_t kMaxCachedBytes = 512ull << 20;

    Buffer acquire(size_t bytes) {
        if (!bytes || !device || bytes > device.maxBufferLength) return nil;
        {
            std::lock_guard<std::mutex> g(mu);
            size_t best_idx = free_bufs.size();
            size_t best_len = SIZE_MAX;
            for (size_t i = 0; i < free_bufs.size(); ++i) {
                size_t len = free_bufs[i].length;
                if (len >= bytes && len <= bytes * 2 && len < best_len) {
                    best_len = len;
                    best_idx = i;
                }
            }
            if (best_idx < free_bufs.size()) {
                Buffer buf = free_bufs[best_idx];
                free_bufs.erase(free_bufs.begin() + ptrdiff_t(best_idx));
                cached_bytes -= best_len;
                return buf;
            }
        }
        return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }

    void recycle(Buffer buf) {
        if (!buf) return;
        size_t len = buf.length;
        if (len > kMaxCachedBytes) return;
        std::lock_guard<std::mutex> g(mu);
        while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
            cached_bytes -= free_bufs.front().length;
            free_bufs.erase(free_bufs.begin());
        }
        free_bufs.push_back(buf);
        cached_bytes += len;
    }

    void recycleBatch(FTQCmdScratchBatch *batch) {
        if (!batch) return;
        std::vector<Buffer> local;
        {
            std::lock_guard<std::mutex> g(mu);
            local.swap(batch->bufs);
        }
        if (local.empty()) return;
        std::lock_guard<std::mutex> g(mu);
        for (const Buffer &buf : local) {
            if (!buf) continue;
            size_t len = buf.length;
            if (len > kMaxCachedBytes) continue;
            while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
                cached_bytes -= free_bufs.front().length;
                free_bufs.erase(free_bufs.begin());
            }
            free_bufs.push_back(buf);
            cached_bytes += len;
        }
    }
};

static constexpr uint32_t kMaxMetalW8A8K = 133120u; /* floor(INT32_MAX / (127 * 127)) */

struct I8RowParamsCache {
    std::atomic<bool> ready{false};
    std::mutex mu;
    bool inflight = false;
    Buffer buf;
};

} // namespace ftq_metal_internal

/* Opaque public handles (declared in ftq/ftq_metal.h). */
struct ftq_metal_borrowed_slot {
    const void *cmd = nullptr;
    id<MTLComputeCommandEncoder> enc = nil;
    bool concurrent = false;
};

struct ftq_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> librarySafe, libraryFast, libraryTensor;
    bool hasTensor;
    NSString *name;
    ftq_metal_internal::Pipeline fwht, fwht16, fwhtColsF32, fwhtColsFromTToF16, f16ToF32Pad, f16ToF32PadFwht, fwht128F32ToF16,
                                 f32Pad, f32PadFwht, fwht128F32Crop, f32StridedPadFwhtBatch, f32StridedPadFwhtScaleF16Batch,
                                 f32StridedPadFwhtScaleI8Batch, f32StridedPadScaleI8Batch,
                                 fwht128BatchF32CropStrided, f32Copy2d,
                                 moeFwhtPrePairsF32, moeFwhtPreUniqueF32, moeGemmF32Pairs, moeFwhtPostPairsF32,
                                 moeZeroU32, moeHistPairs, moeScanEmitTiles, moeScatterPairs,
                                 moePrepSortedF16, moePrepSortedI8, moePrepSortedI8Norot,
                                 moeZeroMissingF32, moeGroupedF16Mma, moeGroupedF16Tensor, moeGroupedW8A8Tensor,
                                 moeFwhtPostSortedF32,
                                 f32StridedPadScaleF16Batch, moePrepSortedF16Norot, moeGemmF32PairsNorot, moeRouteMapTiles,
                                 decodeRow128F32, decodeRow128F16, getRowsRow128F32, getRowsTile16F32
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                 , checkI8ActualOverflow
#endif
                                 ;
    NSMutableDictionary<NSNumber *, NSArray *> *cache;
    NSMutableDictionary<NSNumber *, NSArray *> *moeCache;
    std::mutex lock;
    std::shared_ptr<ftq_metal_internal::ScratchPool> scratch_pool;
    mutable std::atomic<const void *> epilogue_fast_ptr{nullptr};
    mutable id epilogue_state_owner;
    static constexpr size_t kBorrowedSlots = 4u;
    mutable std::mutex borrowed_mu;
    mutable ftq_metal_borrowed_slot borrowed_slots[kBorrowedSlots];
    mutable std::atomic<uint32_t> borrowed_count{0u};
    mutable std::atomic<uint32_t> borrowed_overflow{0u};
};

struct ftq_metal_tensor {
    const ftq_metal_ctx *owner;
    ftq_format fmt;
    uint32_t pr, pc;
    bool is_row_tile;
    uint16_t row_tile_nc, row_tile_fb;
    uint32_t row_tile_bytes;
    float row_tile_delta;
    size_t packed_payload_bytes;
    size_t payload_offset_bytes, inSignsOffset, outSignsOffset;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow;
    bool has_actual_i8_overflow;
    bool fp16_mma_safe;
    bool w8a8_eligible;
    ftq_metal_internal::Buffer payload, tile_row_rates, tile_row_i8_grid_eligible, scales, lut32, lutHalf2, lutI8,
                               inSigns, outSigns;
    uint32_t lutEntries;
    ftq_metal_internal::Pipeline gemv_f16_fast, gemv_f32_opt[3], gemv_f32_opt_rot_in, gemv_f32_precise,
                                 gemv_f32_precise_f32_to_f16, gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                                 gemm_f32_batch8, gemm_f16_mma, gemm_f16_tensor, gemm_w8a8_tensor,
                                 decode_f32_stored, decode_f32_rot_in, decode_f32_stored_T, decode_f32_rot_in_T,
                                 decode_f16_stored, decode_f16_rot_in,
                                 precompute_i8_row_params, decode_i8_with_params;
    mutable std::shared_ptr<ftq_metal_internal::I8RowParamsCache> i8_params[2]; /* 0: DEFAULT (fmt.rows x fmt.cols), 1: PADDED (pr x pc) */
};

struct ftq_metal_moe_table {
    const ftq_metal_ctx *owner;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    bool has_rot_in, has_rot_out, shared_rot_in, shared_rot_out, uniform_rate, all_fp16_mma_safe, all_w8a8_eligible;
    bool single_builtin_lut;
    uint8_t builtin_lut_kind;
    uint16_t builtin_lut_id, builtin_lut_version;
    size_t shared_signs_in_off, shared_signs_out_off;
    ftq_metal_internal::Buffer blob_buf, slots_buf, row_rates_pool, scales_pool, lut_pool, lut_half2_pool, lut_i8_pool;
    ftq_metal_internal::Pipeline moe_gemv_uniform, moe_gemv_uniform_norot,
                                 moe_gemv_uniform_norot_r4_s4, moe_gemv_uniform_norot_r4_s8, moe_grouped_mma_uniform,
                                 moe_grouped_tensor_uniform, moe_grouped_w8a8_tensor_uniform;
};

namespace ftq_metal_internal {

/* ---------- Shared helpers (defined in ftq_metal_context.mm) ---------- */
FTQ_METAL_HIDDEN Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name,
                                   MTLFunctionConstantValues *constants = nil);
FTQ_METAL_HIDDEN Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source = nullptr);
FTQ_METAL_HIDDEN Buffer checkout_scratch(const ftq_metal_ctx *c, Command cmd, size_t bytes);
FTQ_METAL_HIDDEN Encoder acquire_encoder(const ftq_metal_ctx *c, Command cmd, bool *out_owned, bool *out_concurrent);
FTQ_METAL_HIDDEN unsigned split_k_threads(Pipeline p, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs,
                                          uint32_t min_tiles_per_sg);
FTQ_METAL_HIDDEN unsigned gemv_split_threads(Pipeline p, uint32_t k_tiles, uint32_t groups);
FTQ_METAL_HIDDEN bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align);
FTQ_METAL_HIDDEN bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes, ptrdiff_t stride_bytes,
                                      size_t *out_span);
FTQ_METAL_HIDDEN bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &lut, const TileRowRate *rates, uint32_t nr);
FTQ_METAL_HIDDEN bool resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                                         const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                                         uint32_t *out_entries);

inline void stage_barrier(Encoder e, bool concurrent, id<MTLResource> r0, id<MTLResource> r1 = nil) {
    if (!concurrent) return;
    if (r0 && r1) {
        id<MTLResource> res[2] = {r0, r1};
        [e memoryBarrierWithResources:res count:2u];
    } else if (r0) {
        [e memoryBarrierWithResources:&r0 count:1u];
    }
}

inline ftq_status finish(Command cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? FTQ_OK : FTQ_ERROR_BACKEND;
}

inline void dispatch_end(Encoder e, bool owned, size_t x, size_t y, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    if (owned) [e endEncoding];
}

inline void dispatch(Encoder e, size_t x, size_t y, unsigned threads) {
    dispatch_end(e, true, x, y, threads);
}

} // namespace ftq_metal_internal

/* ---------- Bridge for the fused epilogue TU (ftq_metal_epilogue.mm): read-only POD views + helper entry points.
 * The epilogue does not use ftq_metal_internal directly; it only reaches the core backend through these. ---------- */
namespace ftq_metal_bridge {

static constexpr uint32_t kMaxW8A8K = ftq_metal_internal::kMaxMetalW8A8K;

/* Read-only view of a dense ftq_metal_tensor. */
struct TensorView {
    id<MTLBuffer> payload, tile_row_rates, scales, lut_half2, lut_i8, in_signs, out_signs;
    size_t payload_offset_bytes, in_signs_offset, out_signs_offset;
    ftq_format fmt;
    uint32_t pr, pc, lut_entries;
    bool fp16_mma_safe;
    bool w8a8_eligible;
};

/* Read-only view of an ftq_metal_moe_table. */
struct MoeTableView {
    id<MTLBuffer> blob, slots, row_rates_pool, scales_pool, lut_half2_pool, lut_i8_pool;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    bool has_rot_in, has_rot_out, shared_rot_in, shared_rot_out;
    size_t shared_signs_in_off, shared_signs_out_off;
    bool all_fp16_mma_safe, all_w8a8_eligible;
    bool single_builtin_lut;
    uint8_t builtin_lut_kind;
    uint16_t builtin_lut_id, builtin_lut_version;
    bool uniform_rate;          /* all slots share (nc, fine_bits, LUT entries) and none is variable-rate */
    uint16_t u_nc, u_fine_bits; /* valid iff uniform_rate */
    uint32_t u_lut_entries;     /* valid iff uniform_rate */
};

/* Shared context pipelines reused by the fused epilogue paths. */
enum class CtxPipe : uint32_t {
    f32_strided_pad_fwht_batch = 0,
    f32_strided_pad_fwht_scale_f16_batch,
    f32_strided_pad_scale_f16_batch,
    f32_strided_pad_fwht_scale_i8_batch,
    f32_strided_pad_scale_i8_batch,
    moe_zero_u32,
    moe_hist_pairs,
    moe_scan_emit_tiles,
    moe_scatter_pairs,
    moe_prep_sorted_f16,
    moe_prep_sorted_f16_norot,
    moe_prep_sorted_i8,
    moe_prep_sorted_i8_norot,
    moe_zero_missing_f32,
    /* Single-TG fused zero + hist + scan_emit + scatter (same buffers/totals as the 4-kernel path). Valid when
     * n_slots <= 256; dispatch 1 TG of 256..1024 threads (multiple of 32, 1024 measured best). */
    moe_route_map_tiles,
    moe_fwht_pre_unique_f32,
};

/* kShaderCore + kShaderGemmMoe form the main library source (contiguous, no separator). */
enum class ShaderPart : uint32_t { common = 0, core, gemm_moe, tensor };

FTQ_METAL_BRIDGE_API id<MTLDevice> ctx_device(const ftq_metal_ctx *c);
/* Ctx-owned object whose lifetime matches the context (anchor for lazily attached state). */
FTQ_METAL_BRIDGE_API id ctx_lifetime_anchor(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API id ctx_get_epilogue_state(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API void ctx_set_epilogue_state(const ftq_metal_ctx *c, id state);
FTQ_METAL_BRIDGE_API bool ctx_has_tensor_ops(const ftq_metal_ctx *c);
FTQ_METAL_BRIDGE_API id<MTLComputePipelineState> ctx_pipeline(const ftq_metal_ctx *c, CtxPipe which);
/* Returns false when w is NULL or not owned by c. */
FTQ_METAL_BRIDGE_API bool tensor_view(const ftq_metal_ctx *c, const ftq_metal_tensor *w, TensorView *out);
/* Returns false when tbl is NULL or not owned by c. */
FTQ_METAL_BRIDGE_API bool moe_table_view(const ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, MoeTableView *out);
FTQ_METAL_BRIDGE_API id<MTLBuffer> checkout_scratch(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd, size_t bytes);
FTQ_METAL_BRIDGE_API id<MTLComputeCommandEncoder> acquire_encoder(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd,
                                                                 bool *out_owned, bool *out_concurrent);
FTQ_METAL_BRIDGE_API const char *shader_source(ShaderPart part);

struct DenseRawPrep {
    id<MTLBuffer> x_f16 = nil;
    id<MTLBuffer> x_i8 = nil;
    id<MTLBuffer> x_scales = nil;
};

struct MoeGroupedPlan {
    bool grouped = false;
    bool use_w8a8 = false;
    bool use_tensor_grouped = false;
    uint32_t tile_m = 0u;
    id<MTLComputePipelineState> grouped_pipe = nil;
};

struct MoeRawPrep {
    id<MTLBuffer> work = nil;
    id<MTLBuffer> x_sorted_f16 = nil;
    id<MTLBuffer> x_sorted_i8 = nil;
    size_t off_totals = 0u, off_sorted = 0u, off_mtiles = 0u, off_xscales = 0u;
    uint32_t max_m_tiles = 0u;
    uint32_t tile_m = 0u;
    uint32_t force_tile_m = 0u;
    bool grouped = false;
    bool allow_x_reuse = true;
};

FTQ_METAL_BRIDGE_API MoeGroupedPlan resolve_moe_grouped_plan(const ftq_metal_ctx *c,
                                                             const ftq_metal_moe_table *tbl,
                                                             uint32_t flags,
                                                             uint32_t n_tokens,
                                                             uint32_t n_pairs);

FTQ_METAL_BRIDGE_API ftq_status prepare_dense_mma_input(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                                        id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                                        size_t off_x, ptrdiff_t x_row_stride_bytes,
                                                        bool w8a8, DenseRawPrep *out_prep);
FTQ_METAL_BRIDGE_API ftq_status encode_dense_gemm_raw_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                                          id<MTLCommandBuffer> cmd, uint32_t batch, id<MTLBuffer> bx,
                                                          size_t off_x, ptrdiff_t x_row_stride_bytes,
                                                          id<MTLBuffer> y_rot, size_t off_y_rot,
                                                          ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags,
                                                          const DenseRawPrep *shared_prep);
FTQ_METAL_BRIDGE_API ftq_status encode_moe_gemm_raw_f32(
    ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, id<MTLCommandBuffer> cmd, const ftq_moe_gemm_desc *desc,
    id<MTLBuffer> bids, size_t off_ids, id<MTLBuffer> be2s, size_t off_expert_to_slot, id<MTLBuffer> bx, size_t off_x,
    id<MTLBuffer> y_rot, size_t off_y_rot, const MoeRawPrep *shared_prep, MoeRawPrep *out_prep);

} // namespace ftq_metal_bridge

#pragma GCC visibility pop

#endif /* FTQ_METAL_INTERNAL_HPP */
