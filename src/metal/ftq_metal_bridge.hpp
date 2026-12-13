// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Internal bridge between the core Metal backend (ftq_metal.mm) and the fused epilogue
// translation unit (ftq_metal_epilogue.mm). The core context/tensor/table structs stay private
// to ftq_metal.mm; this header only exposes read-only POD views and a few helper entry points.
#ifndef FTQ_METAL_BRIDGE_HPP
#define FTQ_METAL_BRIDGE_HPP

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq_metal.h"

#define FTQ_METAL_BRIDGE_API __attribute__((visibility("hidden")))

namespace ftq_metal_bridge {

/* Read-only view of a dense ftq_metal_tensor. */
struct TensorView {
    id<MTLBuffer> payload, tile_row_rates, scales, lut_half2, in_signs, out_signs;
    size_t payload_offset_bytes, in_signs_offset, out_signs_offset;
    ftq_format fmt;
    uint32_t pr, pc, lut_entries;
};

/* Read-only view of an ftq_metal_moe_table. */
struct MoeTableView {
    id<MTLBuffer> blob, slots, row_rates_pool, scales_pool, lut_half2_pool;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    bool has_rot_in, has_rot_out;
    bool uniform_rate;          /* all slots share (nc, fine_bits, LUT entries) and none is variable-rate */
    uint16_t u_nc, u_fine_bits; /* valid iff uniform_rate */
    uint32_t u_lut_entries;     /* valid iff uniform_rate */
};

/* Shared context pipelines reused by the fused epilogue paths. */
enum class CtxPipe : uint32_t {
    f32_strided_pad_fwht_batch = 0,
    f32_strided_pad_fwht_scale_f16_batch,
    f32_strided_pad_scale_f16_batch,
    moe_zero_u32,
    moe_hist_pairs,
    moe_scan_emit_tiles,
    moe_scatter_pairs,
    moe_prep_sorted_f16,
    moe_prep_sorted_f16_norot,
    moe_zero_missing_f32,
    /* Single-TG fused zero + hist + scan_emit + scatter (same buffers/totals as the 4-kernel path). Valid when
     * n_slots <= 256; dispatch 1 TG of 256..1024 threads (multiple of 32, 1024 measured best). */
    moe_route_map_tiles,
};

enum class ShaderPart : uint32_t { common = 0, main, tensor };

FTQ_METAL_BRIDGE_API id<MTLDevice> ctx_device(const ftq_metal_ctx *c);
/* Ctx-owned object whose lifetime matches the context (anchor for lazily attached state). */
FTQ_METAL_BRIDGE_API id ctx_lifetime_anchor(const ftq_metal_ctx *c);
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

} // namespace ftq_metal_bridge

#endif /* FTQ_METAL_BRIDGE_HPP */
