// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

struct UniformTiledGemmCfg {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t ld_w_elems;
    uint32_t ld_x_elems;
    uint32_t ld_y_elems;
    uint32_t w_word_shift;
    uint32_t x_word_shift;
    uint32_t y_word_shift;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(UniformTiledGemmCfg) == 48u, "UniformTiledGemmCfg must be 48 bytes");

bool check_tensor_overlap(const ftq_webgpu_tensor *w, WGPUBuffer buf) {
    return buf == w->payload || buf == w->scales || buf == w->lut_h2 ||
           (w->signs_in && buf == w->signs_in) || (w->signs_out && buf == w->signs_out) ||
           (w->row_rates && buf == w->row_rates);
}

uint32_t gemv_wg_kind(const ftq_webgpu_ctx *ctx, bool allow_sg) {
    if (allow_sg) {
        const bool can_512 =
            ctx->limits.maxComputeWorkgroupSizeX >= 512u &&
            ctx->limits.maxComputeInvocationsPerWorkgroup >= 512u;
        if (ctx->env_gemv_wg == 256) return kPipeGemvSgWg256;
        if (can_512) return kPipeGemvSgWg512;
        return kPipeGemvSgWg256;
    }
    if (ctx->env_gemv_wg == 256) return kPipeGemvF32Wg256;
    return kPipeGemvF32Wg128;
}

bool is_apple_metal_tuning(const ftq_webgpu_ctx *ctx) {
    if (ctx->backend_type == FTQ_WEBGPU_BACKEND_METAL) return true;
    if (ctx->backend_type == FTQ_WEBGPU_BACKEND_ANY) {
        return ctx->limits.minStorageBufferOffsetAlignment < 256u;
    }
    return false;
}

bool gemv_use_smem_lut(const ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w) {
    if (ctx->env_lut_smem == 0) return false;
    if (ctx->env_lut_smem == 1) return true;
    // Shared-memory LUT pays off over direct storage cache on long-K reductions with larger shared banks.
    return is_apple_metal_tuning(ctx) && w->pc >= 8192u;
}

bool prefer_tiled_gemm(const ftq_webgpu_ctx *ctx, uint32_t batch, uint32_t row_tile_off) {
    if (row_tile_off != 0u) return false;
    if (ctx->env_gemm_path == 0) return false;
    if (ctx->env_gemm_path == 1) return batch > 1u;
    const uint32_t min_batch = is_apple_metal_tuning(ctx) ? 24u : 64u;
    return batch >= min_batch;
}

bool prefer_tile_128(const ftq_webgpu_ctx *ctx, uint32_t batch, uint32_t out_rows, bool use_f16_w) {
    const uint32_t req_smem = use_f16_w ? 13312u : 17408u;
    if (ctx->limits.maxComputeWorkgroupStorageSize < req_smem) return false;
    if (ctx->env_gemm_tile == 64) return false;
    if (ctx->env_gemm_tile == 128) return true;
    if (is_apple_metal_tuning(ctx)) return false;
    return batch >= 128u && out_rows >= 128u;
}

bool tiled_use_f16_weights(
    const ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, uint32_t gemm_flags) {
    if ((ctx->features & FTQ_WEBGPU_FEAT_SHADER_F16) == 0u) return false;
    if ((w->pc & 1u) != 0u) return false;
    if (ctx->env_gemm_f16w == 0) return false;
    return (gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u && w->fp16_safe;
}

ftq_status encode_gemv_core(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_x, size_t off_x, uint64_t x_span,
    WGPUBuffer buf_y, size_t off_y, uint64_t y_span,
    uint32_t valid_cols, uint32_t out_rows_lim, bool use_f16_io, bool allow_sg) {
    if (use_f16_io && !allow_sg) return FTQ_ERROR_UNSUPPORTED;
    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    const uint32_t elem_b = use_f16_io ? 2u : 4u;
    AlignedBinding ab_x{}, ab_y{};
    if (!make_aligned_binding(off_x, x_span, wgpuBufferGetSize(buf_x), align, elem_b, max_bind, &ab_x) ||
        !make_aligned_binding(off_y, y_span, wgpuBufferGetSize(buf_y), align, elem_b, max_bind, &ab_y)) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    UniformGemvCfg ucfg{};
    ucfg.tiles_per_row = w->pc / 16u;
    ucfg.out_rows_lim = out_rows_lim;
    ucfg.valid_cols = valid_cols;
    ucfg.x_elem_shift = ab_x.elem_shift;
    ucfg.y_elem_shift = ab_y.elem_shift;
    ucfg.lut_shift = lut_shift_for(w->lut_entries);
    ucfg.lut_mask = w->lut_entries - 1u;

    uint32_t kind = gemv_wg_kind(ctx, allow_sg);
    const bool is_sg = (kind == kPipeGemvSgWg256 || kind == kPipeGemvSgWg512);
    uint32_t extra = is_sg
        ? ((gemv_use_smem_lut(ctx, w) ? 1u : 0u) | (use_f16_io ? 2u : 0u))
        : 0u;
    CachedPipeline cp{};
    ftq_status st = get_pipeline(
        ctx, PipelineKey{kind, w->static_nc, w->static_fb, w->is_var_rate ? 1u : 0u, w->lut_entries, 0u, extra}, &cp);
    if (st != FTQ_OK && is_sg) {
        ctx->subgroup_32_safe.store(false, std::memory_order_release);
        if (use_f16_io) return FTQ_ERROR_UNSUPPORTED;
        kind = gemv_wg_kind(ctx, false);
        extra = 0u;
        st = get_pipeline(
            ctx, PipelineKey{kind, w->static_nc, w->static_fb, w->is_var_rate ? 1u : 0u, w->lut_entries, 0u, extra}, &cp);
    }
    if (st != FTQ_OK) return st;
    WGPUBuffer ubuf = create_uniform_buffer(ctx, ucfg);
    if (!ubuf) return FTQ_ERROR_OUT_OF_MEMORY;

    uint32_t gx = 0u, gy = 1u;
    if (!plan_grid_1d((uint64_t(out_rows_lim) + 15ull) / 16ull,
                      ctx->limits.maxComputeWorkgroupsPerDimension, &gx, &gy)) {
        wgpuBufferRelease(ubuf);
        return FTQ_ERROR_BAD_SHAPE;
    }

    WGPUBuffer bufs[7] = {w->payload, w->row_rates, w->lut_h2, w->scales, buf_x, buf_y, ubuf};
    uint64_t offs[7] = {0ull, 0ull, 0ull, 0ull, ab_x.offset, ab_y.offset, 0ull};
    uint64_t szs[7] = {w->payload_bytes, w->row_rates_bytes, w->lut_bytes, w->scales_bytes, ab_x.size, ab_y.size, sizeof(ucfg)};
    st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 7u, gx, gy, 1u);
    wgpuBufferRelease(ubuf);
    return st;
}

ftq_status encode_gemv_f32_core(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_x, size_t off_x, uint64_t x_span,
    WGPUBuffer buf_y, size_t off_y, uint64_t y_span,
    uint32_t valid_cols, uint32_t out_rows_lim) {
    return encode_gemv_core(ctx, w, enc, buf_x, off_x, x_span, buf_y, off_y, y_span,
                          valid_cols, out_rows_lim, false, gemv_use_subgroups(ctx));
}

} // namespace

namespace ftq_webgpu_internal {

ftq_status encode_gemm_f32_slice(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    uint32_t batch, uint32_t row_tile_off, uint32_t out_rows,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags, bool raw_rot_out) {
    if (!ctx || !w || w->owner != ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (out_rows == 0u || (row_tile_off * 16u) >= w->pr) return FTQ_ERROR_BAD_SHAPE;
    if (batch == 0u) return FTQ_OK;
    if (!buf_x || !buf_y || !has_storage_usage(buf_x) || !has_storage_usage(buf_y)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((off_x & 3u) != 0u || (off_y & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (check_tensor_overlap(w, buf_y)) return FTQ_ERROR_INVALID_ARG;

    const ptrdiff_t eff_xs = (x_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : x_row_stride_bytes;
    const ptrdiff_t eff_ys = (y_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(out_rows) * sizeof(float))
        : y_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), w->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, batch);
    if (st != FTQ_OK) return st;
    const uint64_t ld_x_64 = uint64_t(eff_xs / ptrdiff_t(sizeof(float)));
    const uint64_t ld_y_64 = uint64_t(eff_ys / ptrdiff_t(sizeof(float)));
    if (ld_x_64 > uint64_t(UINT32_MAX) || ld_y_64 > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;

    size_t x_span = 0u, y_span = 0u;
    if (!compute_2d_span(batch, w->fmt.cols, sizeof(float), eff_xs, &x_span) ||
        !compute_2d_span(batch, out_rows, sizeof(float), eff_ys, &y_span)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t x_buf_sz = wgpuBufferGetSize(buf_x);
    const uint64_t y_buf_sz = wgpuBufferGetSize(buf_y);
    if (off_x > x_buf_sz || x_span > x_buf_sz - off_x ||
        off_y > y_buf_sz || y_span > y_buf_sz - off_y) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    // WebGPU tracks usage per entire WGPUBuffer; any buf_x == buf_y (even non-overlapping) must stage x.
    const bool same_buf_xy = (buf_x == buf_y);

    const uint32_t ld_x = uint32_t(ld_x_64);
    const uint32_t ld_y = uint32_t(ld_y_64);
    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    const uint64_t max_f32_elems = max_lim / sizeof(float);

    // Prepare x buffer (handle ROT_IN_128 or x==y same-buffer aliasing).
    WGPUBuffer x_use = buf_x;
    size_t off_x_use = off_x;
    uint32_t ld_x_use = ld_x;
    uint32_t valid_cols_use = w->fmt.cols;
    uint64_t x_span_use = x_span;
    WGPUBuffer x_scratch = nullptr;
    if (w->signs_in || same_buf_xy) {
        const uint32_t cols_pad = w->signs_in ? w->pc : w->fmt.cols;
        const uint64_t elems = uint64_t(batch) * uint64_t(cols_pad);
        if (elems > max_f32_elems) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const uint64_t bytes = elems * sizeof(float);
        x_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                  bytes, nullptr);
        if (!x_scratch) return FTQ_ERROR_OUT_OF_MEMORY;
        st = encode_f32_strided_pad(ctx, enc, buf_x, off_x, ld_x, x_scratch, 0u, cols_pad,
                                    batch, w->fmt.cols, cols_pad);
        if (st == FTQ_OK && w->signs_in) {
            st = ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, x_scratch, 0u, batch, w->pc, w->signs_in, 0u, 1);
        }
        if (st != FTQ_OK) {
            wgpuBufferRelease(x_scratch);
            return st;
        }
        x_use = x_scratch;
        off_x_use = 0u;
        ld_x_use = cols_pad;
        valid_cols_use = cols_pad;
        x_span_use = bytes;
    }

    // Prepare y buffer (handle ROT_OUT_128 when not raw_rot_out).
    const bool do_rot_out = !raw_rot_out && (w->signs_out != nullptr);
    const uint32_t y_rows_compute = do_rot_out ? w->pr : out_rows;
    WGPUBuffer y_use = buf_y;
    size_t off_y_use = off_y;
    uint32_t ld_y_use = ld_y;
    uint64_t y_span_use = y_span;
    WGPUBuffer y_scratch = nullptr;
    if (do_rot_out) {
        const uint64_t elems = uint64_t(batch) * uint64_t(w->pr);
        if (elems > max_f32_elems) {
            if (x_scratch) wgpuBufferRelease(x_scratch);
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        const uint64_t bytes = elems * sizeof(float);
        y_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, bytes, nullptr);
        if (!y_scratch) {
            if (x_scratch) wgpuBufferRelease(x_scratch);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        y_use = y_scratch;
        off_y_use = 0u;
        ld_y_use = w->pr;
        y_span_use = bytes;
    }

    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    const bool use_f16_w = tiled_use_f16_weights(ctx, w, gemm_flags);
    const uint64_t w_elem_bytes = use_f16_w ? sizeof(uint16_t) : sizeof(float);
    const uint64_t w_bytes = uint64_t(w->pr) * uint64_t(w->pc) * w_elem_bytes;
    const bool can_tiled = prefer_tiled_gemm(ctx, batch, row_tile_off) && (w_bytes <= max_lim);

    if (batch == 1u && row_tile_off == 0u && (ld_y_use >= y_rows_compute)) {
        st = encode_gemv_f32_core(ctx, w, enc, x_use, off_x_use, x_span_use,
                                  y_use, off_y_use, y_span_use, valid_cols_use, y_rows_compute);
    } else if (can_tiled) {
        const bool use_128 = prefer_tile_128(ctx, batch, y_rows_compute, use_f16_w);
        WGPUBuffer w_dec = create_buffer(ctx, WGPUBufferUsage_Storage, w_bytes, nullptr);
        if (!w_dec) {
            if (x_scratch) wgpuBufferRelease(x_scratch);
            if (y_scratch) wgpuBufferRelease(y_scratch);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        st = use_f16_w
            ? ftq_webgpu_encode_decode_f16(ctx, w, enc, w_dec, 0u, 0,
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)
            : ftq_webgpu_encode_decode_f32(ctx, w, enc, w_dec, 0u, 0,
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED);
        if (st == FTQ_OK) {
            AlignedBinding ab_x{}, ab_y{};
            if (!make_aligned_binding(off_x_use, x_span_use, wgpuBufferGetSize(x_use), align, 4u, max_bind, &ab_x) ||
                !make_aligned_binding(off_y_use, y_span_use, wgpuBufferGetSize(y_use), align, 4u, max_bind, &ab_y)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            } else {
                UniformTiledGemmCfg tcfg{};
                tcfg.M = batch;
                tcfg.N = y_rows_compute;
                tcfg.K = valid_cols_use;
                tcfg.ld_w_elems = w->pc;
                tcfg.ld_x_elems = ld_x_use;
                tcfg.ld_y_elems = ld_y_use;
                tcfg.w_word_shift = 0u;
                tcfg.x_word_shift = ab_x.elem_shift;
                tcfg.y_word_shift = ab_y.elem_shift;

                const uint32_t kind = use_f16_w
                    ? (use_128 ? kPipeGemmF16Tiled128 : kPipeGemmF16Tiled)
                    : (use_128 ? kPipeGemmF32Tiled128 : kPipeGemmF32Tiled);
                const uint32_t tile = use_128 ? 128u : 64u;
                CachedPipeline cp{};
                st = get_pipeline(ctx, PipelineKey{kind, 0, 0, 0, 0, 0, 0}, &cp);
                if (st == FTQ_OK) {
                    WGPUBuffer ubuf = create_uniform_buffer(ctx, tcfg);
                    if (!ubuf) {
                        st = FTQ_ERROR_OUT_OF_MEMORY;
                    } else {
                        uint32_t gy = 1u, gz = 1u;
                        if (!plan_grid_1d((uint64_t(batch) + tile - 1ull) / tile,
                                          ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
                            st = FTQ_ERROR_BAD_SHAPE;
                        } else {
                            WGPUBuffer bufs[4] = {w_dec, x_use, y_use, ubuf};
                            uint64_t offs[4] = {0ull, ab_x.offset, ab_y.offset, 0ull};
                            uint64_t szs[4] = {w_bytes, ab_x.size, ab_y.size, sizeof(tcfg)};
                            st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 4u,
                                                  (y_rows_compute + tile - 1u) / tile, gy, gz);
                        }
                        wgpuBufferRelease(ubuf);
                    }
                }
            }
        }
        wgpuBufferRelease(w_dec);
    } else {
        AlignedBinding ab_x{}, ab_y{};
        if (!make_aligned_binding(off_x_use, x_span_use, wgpuBufferGetSize(x_use), align, 4u, max_bind, &ab_x) ||
            !make_aligned_binding(off_y_use, y_span_use, wgpuBufferGetSize(y_use), align, 4u, max_bind, &ab_y)) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        } else {
            UniformGemmCfg gcfg{};
            gcfg.tiles_per_row = w->pc / 16u;
            gcfg.valid_cols = valid_cols_use;
            gcfg.out_rows_lim = y_rows_compute;
            gcfg.batch = batch;
            gcfg.ld_x_elems = ld_x_use;
            gcfg.ld_y_elems = ld_y_use;
            gcfg.x_word_shift = ab_x.elem_shift;
            gcfg.y_word_shift = ab_y.elem_shift;
            gcfg.lut_shift = lut_shift_for(w->lut_entries);
            gcfg.lut_mask = w->lut_entries - 1u;
            gcfg.row_tile_off = row_tile_off;
            gcfg.use_f16_io = 0u;

            const PipelineKey pkey{kPipeGemmF32Fused, w->static_nc, w->static_fb,
                                   w->is_var_rate ? 1u : 0u, w->lut_entries, 0u, 0u};
            CachedPipeline cp{};
            st = get_pipeline(ctx, pkey, &cp);
            if (st == FTQ_OK) {
                WGPUBuffer ubuf = create_uniform_buffer(ctx, gcfg);
                if (!ubuf) {
                    st = FTQ_ERROR_OUT_OF_MEMORY;
                } else {
                    uint32_t gy = 1u, gz = 1u;
                    if (!plan_grid_1d((uint64_t(batch) + 7ull) / 8ull,
                                      ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
                        st = FTQ_ERROR_BAD_SHAPE;
                    } else {
                        WGPUBuffer bufs[7] = {w->payload, w->row_rates, w->lut_h2, w->scales, x_use, y_use, ubuf};
                        uint64_t offs[7] = {0ull, 0ull, 0ull, 0ull, ab_x.offset, ab_y.offset, 0ull};
                        uint64_t szs[7] = {w->payload_bytes, w->row_rates_bytes, w->lut_bytes, w->scales_bytes,
                                           ab_x.size, ab_y.size, sizeof(gcfg)};
                        st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 7u,
                                              (y_rows_compute + 15u) / 16u, gy, gz);
                    }
                    wgpuBufferRelease(ubuf);
                }
            }
        }
    }

    if (st == FTQ_OK && do_rot_out) {
        st = ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, y_scratch, 0u, batch, w->pr, w->signs_out, 0u, 0);
        if (st == FTQ_OK) {
            st = encode_f32_strided_pad(ctx, enc, y_scratch, 0u, w->pr, buf_y, off_y, ld_y,
                                        batch, out_rows, out_rows);
        }
    }

    if (x_scratch) wgpuBufferRelease(x_scratch);
    if (y_scratch) wgpuBufferRelease(y_scratch);
    return st;
}

} // namespace ftq_webgpu_internal

extern "C" {

ftq_status ftq_webgpu_encode_gemv_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_x, size_t off_x,
    WGPUBuffer buf_y, size_t off_y) {
    return encode_gemm_f32_slice(ctx, w, enc, 1u, 0u, w ? w->fmt.rows : 0u,
                                 buf_x, off_x, 0, buf_y, off_y, 0, FTQ_GEMM_DEFAULT, false);
}

ftq_status ftq_webgpu_encode_gemv_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    WGPUBuffer buf_x, size_t off_x,
    WGPUBuffer buf_y, size_t off_y) {
    if (!ctx || !w || w->owner != ctx || !enc || !buf_x || !buf_y) return FTQ_ERROR_INVALID_ARG;
    if (!has_storage_usage(buf_x) || !has_storage_usage(buf_y)) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((off_x & 1u) != 0u || (off_y & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (check_tensor_overlap(w, buf_y)) return FTQ_ERROR_INVALID_ARG;

    const uint64_t x_bytes = uint64_t(w->fmt.cols) * sizeof(uint16_t);
    const uint64_t y_bytes = uint64_t(w->fmt.rows) * sizeof(uint16_t);
    const uint64_t x_buf_sz = wgpuBufferGetSize(buf_x);
    const uint64_t y_buf_sz = wgpuBufferGetSize(buf_y);
    if (off_x > x_buf_sz || x_bytes > x_buf_sz - off_x ||
        off_y > y_buf_sz || y_bytes > y_buf_sz - off_y) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    const bool same_buf_xy = (buf_x == buf_y);
    const bool use_sg_f16 = gemv_use_subgroups(ctx);
    if (!w->signs_in && !w->signs_out && !same_buf_xy &&
        ((off_x & 3u) == 0u) && ((off_y & 3u) == 0u) && ((w->fmt.rows & 1u) == 0u) &&
        use_sg_f16) {
        const ftq_status direct_st = encode_gemv_core(
            ctx, w, enc, buf_x, off_x, x_bytes, buf_y, off_y, y_bytes,
            w->fmt.cols, w->fmt.rows, true, true);
        if (direct_st != FTQ_ERROR_BUFFER_TOO_SMALL && direct_st != FTQ_ERROR_UNSUPPORTED) {
            return direct_st;
        }
    }

    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    const uint64_t xf_bytes = uint64_t(w->pc) * sizeof(float);
    const uint64_t yf_bytes = uint64_t(w->pr) * sizeof(float);
    if (xf_bytes > max_lim || yf_bytes > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;
    WGPUBuffer xf = create_buffer(ctx, WGPUBufferUsage_Storage, xf_bytes, nullptr);
    WGPUBuffer yf = create_buffer(ctx, WGPUBufferUsage_Storage, yf_bytes, nullptr);
    if (!xf || !yf) {
        if (xf) wgpuBufferRelease(xf);
        if (yf) wgpuBufferRelease(yf);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_status st = encode_f16_to_f32_pad(ctx, enc, buf_x, off_x, w->fmt.cols, xf, 1u, w->fmt.cols, w->pc);
    if (st == FTQ_OK && w->signs_in) {
        st = ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, xf, 0u, 1u, w->pc, w->signs_in, 0u, 1);
    }
    if (st == FTQ_OK) {
        const uint32_t out_lim = w->signs_out ? w->pr : w->fmt.rows;
        st = encode_gemv_f32_core(ctx, w, enc, xf, 0u, xf_bytes, yf, 0u, yf_bytes,
                                  w->signs_in ? w->pc : w->fmt.cols, out_lim);
    }
    if (st == FTQ_OK && w->signs_out) {
        st = ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, yf, 0u, 1u, w->pr, w->signs_out, 0u, 0);
    }
    if (st == FTQ_OK) {
        st = encode_pack_f32_to_f16_pub(
            ctx, enc, yf, 0u, yf_bytes, w->fmt.rows,
            buf_y, off_y, y_bytes, w->fmt.rows, 1u, w->fmt.rows);
    }
    wgpuBufferRelease(xf);
    wgpuBufferRelease(yf);
    return st;
}

ftq_status ftq_webgpu_encode_gemm_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder enc,
    uint32_t batch,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    return encode_gemm_f32_slice(ctx, w, enc, batch, 0u, w ? w->fmt.rows : 0u,
                                 buf_x, off_x, x_row_stride_bytes,
                                 buf_y, off_y, y_row_stride_bytes,
                                 gemm_flags, false);
}

/* ---------- Synchronous Host Wrappers ---------- */

ftq_status ftq_webgpu_gemv_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const float *x, float *y) {
    if (!ctx || !w || w->owner != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    return ftq_webgpu_gemm_f32(ctx, w, 1u, x, 0, y, 0, FTQ_GEMM_DEFAULT);
}

ftq_status ftq_webgpu_gemv_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const uint16_t *x, uint16_t *y) {
    if (!ctx || !w || w->owner != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;

    const uint64_t x_bytes = uint64_t(w->fmt.cols) * sizeof(uint16_t);
    const uint64_t y_bytes = uint64_t(w->fmt.rows) * sizeof(uint16_t);
    const uint64_t x_aligned = (x_bytes + 3ull) & ~3ull;
    const uint64_t y_aligned = (y_bytes + 3ull) & ~3ull;
    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    if (x_aligned > max_lim || y_aligned > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;

    ScopedErrorGuard err_guard(ctx->device);
    WGPUBuffer bx = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, x_bytes, x);
    WGPUBuffer by = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, y_aligned, nullptr);
    WGPUBuffer stg = create_buffer(ctx, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, y_aligned, nullptr);
    if (!bx || !by || !stg) {
        if (bx) wgpuBufferRelease(bx);
        if (by) wgpuBufferRelease(by);
        if (stg) wgpuBufferRelease(stg);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, nullptr);
    ftq_status st = enc ? ftq_webgpu_encode_gemv_f16(ctx, w, enc, bx, 0u, by, 0u) : FTQ_ERROR_BACKEND;
    if (st == FTQ_OK) {
        wgpuCommandEncoderCopyBufferToBuffer(enc, by, 0u, stg, 0u, y_aligned);
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        if (!cmd) {
            st = FTQ_ERROR_BACKEND;
        } else {
            st = provider_submit_and_wait(ctx->device, ctx->queue, cmd);
            wgpuCommandBufferRelease(cmd);
        }
    }
    if (enc) wgpuCommandEncoderRelease(enc);
    if (st == FTQ_OK) st = provider_map_read_sync(ctx->device, stg, 0u, size_t(y_bytes), y);
    const ftq_status scope_st = err_guard.finish();
    if (st == FTQ_OK && scope_st != FTQ_OK) st = scope_st;
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by);
    wgpuBufferRelease(stg);
    return st;
}

ftq_status ftq_webgpu_gemm_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    float *y, ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags) {
    if (!ctx || !w || w->owner != ctx) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;

    const ptrdiff_t eff_xs = (x_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : x_row_stride_bytes;
    const ptrdiff_t eff_ys = (y_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.rows) * sizeof(float))
        : y_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), w->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), w->fmt.rows, batch);
    if (st != FTQ_OK) return st;

    const uint64_t x_tight = uint64_t(batch) * uint64_t(w->fmt.cols) * sizeof(float);
    const uint64_t y_tight = uint64_t(batch) * uint64_t(w->fmt.rows) * sizeof(float);
    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    if (x_tight > max_lim || y_tight > max_lim) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    std::vector<float> x_tmp;
    const float *x_src = x;
    if (eff_xs != ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))) {
        x_tmp.resize(size_t(batch) * size_t(w->fmt.cols));
        const auto *s8 = reinterpret_cast<const uint8_t *>(x);
        for (uint32_t m = 0u; m < batch; ++m) {
            std::memcpy(x_tmp.data() + size_t(m) * w->fmt.cols,
                        s8 + size_t(m) * size_t(eff_xs), size_t(w->fmt.cols) * sizeof(float));
        }
        x_src = x_tmp.data();
    }

    ScopedErrorGuard err_guard(ctx->device);
    WGPUBuffer bx = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, x_tight, x_src);
    WGPUBuffer by = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, y_tight, nullptr);
    WGPUBuffer stg = create_buffer(ctx, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, y_tight, nullptr);
    if (!bx || !by || !stg) {
        if (bx) wgpuBufferRelease(bx);
        if (by) wgpuBufferRelease(by);
        if (stg) wgpuBufferRelease(stg);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, nullptr);
    st = enc ? ftq_webgpu_encode_gemm_f32(ctx, w, enc, batch, bx, 0u, 0, by, 0u, 0, gemm_flags)
             : FTQ_ERROR_BACKEND;
    if (st == FTQ_OK) {
        wgpuCommandEncoderCopyBufferToBuffer(enc, by, 0u, stg, 0u, y_tight);
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        if (!cmd) {
            st = FTQ_ERROR_BACKEND;
        } else {
            st = provider_submit_and_wait(ctx->device, ctx->queue, cmd);
            wgpuCommandBufferRelease(cmd);
        }
    }
    if (enc) wgpuCommandEncoderRelease(enc);

    if (st == FTQ_OK) {
        if (eff_ys == ptrdiff_t(size_t(w->fmt.rows) * sizeof(float))) {
            st = provider_map_read_sync(ctx->device, stg, 0u, size_t(y_tight), y);
        } else {
            std::vector<float> y_tmp(size_t(batch) * size_t(w->fmt.rows));
            st = provider_map_read_sync(ctx->device, stg, 0u, size_t(y_tight), y_tmp.data());
            if (st == FTQ_OK) {
                auto *d8 = reinterpret_cast<uint8_t *>(y);
                for (uint32_t m = 0u; m < batch; ++m) {
                    std::memcpy(d8 + size_t(m) * size_t(eff_ys),
                                y_tmp.data() + size_t(m) * w->fmt.rows, size_t(w->fmt.rows) * sizeof(float));
                }
            }
        }
    }
    const ftq_status scope_st = err_guard.finish();
    if (st == FTQ_OK && scope_st != FTQ_OK) st = scope_st;
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by);
    wgpuBufferRelease(stg);
    return st;
}

} // extern "C"
