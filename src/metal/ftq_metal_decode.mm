// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Decode / dequant / FWHT entry points: async i8 dequant (cached per-row params), F16 decode, batched FWHT-128
// (F32 / F16), and the synchronous F32 decode and i8 dequant.
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

namespace {
struct InflightClaimToken {
    std::shared_ptr<I8RowParamsCache> cache;
    Buffer buf = nil;
    InflightClaimToken() = default;
    InflightClaimToken(const InflightClaimToken &) = delete;
    InflightClaimToken &operator=(const InflightClaimToken &) = delete;
    ~InflightClaimToken() {
        if (cache) {
            std::lock_guard<std::mutex> lk(cache->mu);
            if (!cache->ready.load(std::memory_order_relaxed) && cache->buf == buf) {
                cache->inflight = false;
                cache->buf = nil;
            }
        }
    }
};

bool encode_stored_matrix_decode_f32(Command cmd, const ftq_metal_tensor *w, Buffer out) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    [e setComputePipelineState:w->decode_f32_stored];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:out offset:0 atIndex:4];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:5];
    dispatch(e, (tiles + 7u) / 8u, w->pr / 16u, 128u);
    return true;
}

bool encode_rot_in_matrix_decode_f32(Command cmd, const ftq_metal_tensor *w, Buffer out) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    [e setComputePipelineState:w->decode_f32_rot_in];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
    [e setBuffer:out offset:0 atIndex:5];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
    dispatch(e, w->pc / 128u, w->pr / 16u, 128u);
    return true;
}

Buffer matrix(ftq_metal_ctx *c, const ftq_metal_tensor *w) {
    size_t elements = size_t(w->pr) * w->pc;
    return elements <= c->device.maxBufferLength / 4 ? allocate(c, elements * 4) : nil;
}
} // namespace

static Buffer prepare_i8_row_params_async(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                         bool padded, ftq_status *out_err,
                                         bool *out_ran_gpu_precompute = nullptr) {
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = false;
    const std::shared_ptr<I8RowParamsCache> &cache = w->i8_params[padded ? 1 : 0];
    if (cache->ready.load(std::memory_order_acquire))
        return cache->buf;

    const size_t param_bytes = size_t(w->pr) * sizeof(I8RowParam);
    if (!param_bytes || param_bytes > c->device.maxBufferLength) {
        *out_err = FTQ_ERROR_OUT_OF_MEMORY;
        return nil;
    }
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t probed_rows = w->outSigns ? w->pr : w->fmt.rows;
    const uint32_t probed_cols = w->inSigns ? w->pc : w->fmt.cols;
    const bool unscanned_padded_ovf =
        padded && w->may_have_i8_grid_overflow && (out_rows > probed_rows || out_cols > probed_cols);
#else
    const bool unscanned_padded_ovf = false;
#endif

    /* Fast path: when every tile row is guaranteed overflow-safe INT8 grid (or verified overflow-free),
     * populate on CPU (~2 us, zero GPU wait). */
    if (w->i8_grid_mode == i8_grid_all_eligible && !w->has_actual_i8_overflow && !unscanned_padded_ovf) {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModeShared];
        if (!pbuf) {
            *out_err = FTQ_ERROR_OUT_OF_MEMORY;
            return nil;
        }
        const auto *rscales = static_cast<const float *>(w->scales.contents);
        auto *dst = static_cast<I8RowParam *>(pbuf.contents);
        for (uint32_t r = 0; r < out_rows; ++r) {
            const float rs = rscales[r];
            dst[r] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        }
        cache->buf = pbuf;
        cache->ready.store(true, std::memory_order_release);
        return cache->buf;
    }

    /* Otherwise encode precompute pass directly into caller's MTLCommandBuffer (zero commit/wait blocking). */
    Buffer target = nil;
    std::shared_ptr<InflightClaimToken> claim;
    {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        if (!cache->inflight) {
            Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModePrivate];
            if (!pbuf) {
                *out_err = FTQ_ERROR_OUT_OF_MEMORY;
                return nil;
            }
            try {
                claim = std::shared_ptr<InflightClaimToken>(new (std::nothrow) InflightClaimToken());
            } catch (...) {
                claim.reset();
            }
            if (!claim) {
                *out_err = FTQ_ERROR_OUT_OF_MEMORY;
                return nil;
            }
            claim->cache = cache;
            claim->buf = pbuf;
            cache->buf = pbuf;
            cache->inflight = true;
            target = pbuf;
        }
    }
    if (!target) {
        target = checkout_scratch(c, cmd, param_bytes);
        if (!target) {
            *out_err = FTQ_ERROR_OUT_OF_MEMORY;
            return nil;
        }
    }

    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
    if (!e) {
        *out_err = FTQ_ERROR_BACKEND;
        return nil;
    }
    const bool check_ovf = (w->i8_grid_mode == i8_grid_mixed)
                               ? w->may_have_i8_grid_overflow
                               : (w->has_actual_i8_overflow || unscanned_padded_ovf);
    uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, 0u};
    uint32_t flags[2] = {uint32_t(w->i8_grid_mode), check_ovf ? 1u : 0u};
    [e setComputePipelineState:w->precompute_i8_row_params];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:4];
    [e setBuffer:target offset:0 atIndex:5];
    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
    [e setBytes:flags length:sizeof(flags) atIndex:7];
    dispatch_end(e, enc_owned, w->pr / 16u, 1u, 256u);
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = true;

    if (claim) {
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            std::lock_guard<std::mutex> lk(claim->cache->mu);
            if (claim->cache->buf == claim->buf) {
                if (cb.status == MTLCommandBufferStatusCompleted) {
                    claim->cache->ready.store(true, std::memory_order_release);
                } else {
                    claim->cache->buf = nil;
                }
                claim->cache->inflight = false;
            }
        }];
    }
    return target;
}

ftq_status ftq_metal_encode_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_q8, size_t off_q8,
                                       ptrdiff_t dst_row_stride_bytes,
                                       void *mtl_buf_scales, size_t off_scales,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_q8 || !mtl_buf_scales)
        return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    if ((uint64_t)dst_row_stride_bytes > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    size_t q8_span = 0, sc_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), dst_row_stride_bytes, &q8_span) ||
        !ftq_internal::safe_mul_size((size_t)out_rows, sizeof(float), &sc_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)mtl_buf_q8;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)mtl_buf_scales;
        if (cmd.device != c->device || bq.device != c->device || bs.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_scales & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bq, c->device, off_q8, q8_span, 1u) ||
            !check_mtl_span(bs, c->device, off_scales, sc_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (bq == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_q8, (uint64_t)q8_span,
                                                          (uint64_t)off_scales, (uint64_t)sc_span))
            return FTQ_ERROR_INVALID_ARG;
        ftq_status err = FTQ_OK;
        bool ran_gpu_precompute = false;
        Buffer params = prepare_i8_row_params_async(c, w, cmd, padded, &err, &ran_gpu_precompute);
        if (!params) return err;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        if (ran_gpu_precompute) stage_barrier(e, enc_conc, params);
        uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, (uint32_t)dst_row_stride_bytes};
        [e setComputePipelineState:w->decode_i8_with_params];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
        [e setBuffer:w->lut32 offset:0 atIndex:2];
        [e setBuffer:params offset:0 atIndex:3];
        [e setBuffer:bq offset:off_q8 atIndex:4];
        [e setBuffer:bs offset:off_scales atIndex:5];
        [e setBytes:cfg length:sizeof(cfg) atIndex:6];
        dispatch_end(e, enc_owned, (w->pc / 16u + 7u) / 8u, w->pr / 16u, 128u);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_decode_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_f16, size_t off_f16,
                                       ptrdiff_t dst_row_stride_bytes,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_f16)
        return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = (uint64_t)(dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t));
    if (stride_elems_64 > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t stride_elems = (uint32_t)stride_elems_64;
    size_t f16_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), dst_row_stride_bytes, &f16_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bf = (__bridge id<MTLBuffer>)mtl_buf_f16;
        if (cmd.device != c->device || bf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if ((off_f16 & 1u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bf, c->device, off_f16, f16_span, 2u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (w->is_row_tile) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            RowTileCfg rcfg{};
            rcfg.rows = out_rows;
            rcfg.cols = out_cols;
            rcfg.pc = w->pc;
            rcfg.nc = w->row_tile_nc;
            rcfg.fb = w->row_tile_fb;
            rcfg.tile_bytes = w->row_tile_bytes;
            rcfg.fine_delta = w->row_tile_delta;
            rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
            rcfg.lut_mask = w->lutEntries - 1u;
            rcfg.rot_in = (!keep_rot && w->inSigns) ? 1u : 0u;
            rcfg.dst_stride_elems = stride_elems;
            [e setComputePipelineState:c->decodeRow128F16];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:5];
            dispatch_end(e, enc_owned, w->pc / FTQ_ROW_TILE_COLS, (out_rows + 7u) / 8u, 256u);
            return FTQ_OK;
        }
        if (keep_rot || (!w->inSigns && !w->outSigns)) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_stored];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:cfg length:sizeof(cfg) atIndex:5];
            dispatch_end(e, enc_owned, (tiles + 7u) / 8u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        if (w->inSigns && !w->outSigns) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_ERROR_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_rot_in];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
            [e setBuffer:bf offset:off_f16 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            dispatch_end(e, enc_owned, w->pc / 128u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        size_t elements = size_t(w->pr) * w->pc;
        Buffer a_T = (elements <= c->device.maxBufferLength / 4u)
                         ? checkout_scratch(c, cmd, elements * 4u)
                         : nil;
        if (!a_T) return FTQ_ERROR_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;
        {
            uint32_t dims[2] = {w->pc / 16u, w->pr};
            if (w->inSigns) {
                [e setComputePipelineState:w->decode_f32_rot_in_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
                [e setBuffer:a_T offset:0 atIndex:5];
                [e setBytes:dims length:sizeof(dims) atIndex:6];
            } else {
                [e setComputePipelineState:w->decode_f32_stored_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:a_T offset:0 atIndex:4];
                [e setBytes:dims length:sizeof(dims) atIndex:5];
            }
            [e dispatchThreadgroups:MTLSizeMake((dims[0] + 7u) / 8u, w->pr / 16u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        stage_barrier(e, enc_conc, a_T);
        uint32_t cfg[4] = {w->pc, out_rows, out_cols, stride_elems};
        uint32_t pr = w->pr;
        [e setComputePipelineState:c->fwhtColsFromTToF16];
        [e setBuffer:a_T offset:0 atIndex:0];
        [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
        [e setBuffer:bf offset:off_f16 atIndex:2];
        [e setBytes:cfg length:sizeof(cfg) atIndex:3];
        [e setBytes:&pr length:sizeof(pr) atIndex:4];
        dispatch_end(e, enc_owned, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
        return FTQ_OK;
    }
}

static ftq_status encode_fwht128_batch_impl(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                           void *mtl_buf_data, size_t off_data,
                                           uint32_t batch, uint32_t padded_width,
                                           void *mtl_buf_signs, size_t off_signs,
                                           int pre_sign, size_t elem_bytes, Pipeline pipe) {
    if (!c || !mtl_cmd_buf || !mtl_buf_data)
        return FTQ_ERROR_INVALID_ARG;
    if (batch == 0u || padded_width == 0u || (padded_width & 127u) != 0u)
        return FTQ_ERROR_BAD_SHAPE;
    if (!mtl_buf_signs && off_signs != 0u)
        return FTQ_ERROR_INVALID_ARG;
    size_t total_elems = 0u, data_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)padded_width, &total_elems) ||
        !ftq_internal::safe_mul_size(total_elems, elem_bytes, &data_bytes))
        return FTQ_ERROR_BAD_SHAPE;
    if ((off_data & (elem_bytes - 1u)) != 0u)
        return FTQ_ERROR_BAD_ALIGNMENT;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_data;
        id<MTLBuffer> bs = mtl_buf_signs ? (__bridge id<MTLBuffer>)mtl_buf_signs : nil;
        if (cmd.device != c->device || bd.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if (!check_mtl_span(bd, c->device, off_data, data_bytes, elem_bytes))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        const size_t sign_bytes = (size_t)(padded_width / 8u);
        if (bs) {
            if (bs.device != c->device)
                return FTQ_ERROR_INVALID_ARG;
            if (!check_mtl_span(bs, c->device, off_signs, sign_bytes, 1u))
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            if (bd == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_data, (uint64_t)data_bytes,
                                                              (uint64_t)off_signs, (uint64_t)sign_bytes))
                return FTQ_ERROR_INVALID_ARG;
        }
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e)
            return FTQ_ERROR_BACKEND;
        uint32_t blocks_per_line = padded_width / 128u;
        uint32_t flags = (pre_sign ? 1u : 0u) | (bs ? 2u : 0u);
        uint32_t cfg[4] = {1u, padded_width, flags, batch};
        [e setComputePipelineState:pipe];
        [e setBuffer:bd offset:off_data atIndex:0];
        [e setBuffer:(bs ? bs : bd) offset:(bs ? off_signs : off_data) atIndex:1];
        [e setBytes:cfg length:sizeof(cfg) atIndex:2];
        [e setBytes:&blocks_per_line length:sizeof(blocks_per_line) atIndex:3];
        if (batch == 1u) {
            dispatch_end(e, enc_owned, (blocks_per_line + 7u) / 8u, 1u, 256u);
        } else {
            dispatch_end(e, enc_owned, blocks_per_line, size_t((uint64_t(batch) + 7u) / 8u), 256u);
        }
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_ERROR_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(float), c->fwht);
}

ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_ERROR_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(uint16_t), c->fwht16);
}

ftq_status ftq_metal_decode_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, float *dst, uint32_t flags) {
    if (!c || !w || w->owner != c || !dst)
        return FTQ_ERROR_INVALID_ARG;
    if ((flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_ERROR_UNSUPPORTED;
    const bool keep_rot = (flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded   = (flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_ERROR_INVALID_ARG;
    @autoreleasepool {
        Buffer a = matrix(c, w);
        if (!a)
            return FTQ_ERROR_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        if (w->is_row_tile) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_ERROR_BACKEND;
            RowTileCfg rcfg{};
            rcfg.rows = w->fmt.rows;
            rcfg.cols = w->pc;
            rcfg.pc = w->pc;
            rcfg.nc = w->row_tile_nc;
            rcfg.fb = w->row_tile_fb;
            rcfg.tile_bytes = w->row_tile_bytes;
            rcfg.fine_delta = w->row_tile_delta;
            rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
            rcfg.lut_mask = w->lutEntries - 1u;
            rcfg.rot_in = (!keep_rot && w->inSigns) ? 1u : 0u;
            rcfg.dst_stride_elems = w->pc;
            [e setComputePipelineState:c->decodeRow128F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:a offset:0 atIndex:4];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:5];
            dispatch(e, w->pc / FTQ_ROW_TILE_COLS, (w->fmt.rows + 7u) / 8u, 256u);
            ftq_status st = finish(cmd);
            if (st != FTQ_OK) return st;
            auto *src = static_cast<const float *>(a.contents);
            const uint32_t out_rows = w->fmt.rows;
            const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
            for (uint32_t r = 0; r < out_rows; ++r)
                memcpy(dst + size_t(r) * out_cols, src + size_t(r) * w->pc, size_t(out_cols) * 4u);
            return FTQ_OK;
        }
        bool ok = (!keep_rot && w->inSigns) ? encode_rot_in_matrix_decode_f32(cmd, w, a)
                                            : encode_stored_matrix_decode_f32(cmd, w, a);
        if (!ok)
            return FTQ_ERROR_BACKEND;
        if (!keep_rot && w->outSigns) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_ERROR_BACKEND;
            uint32_t pc = w->pc;
            [e setComputePipelineState:c->fwhtColsF32];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
            [e setBytes:&pc length:sizeof(pc) atIndex:2];
            dispatch(e, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
        }
        ftq_status st = finish(cmd);
        if (st != FTQ_OK)
            return st;
        auto *src = static_cast<const float *>(a.contents);
        const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
        const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
        for (uint32_t r = 0; r < out_rows; ++r)
            memcpy(dst + size_t(r) * out_cols, src + size_t(r) * w->pc, size_t(out_cols) * 4);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w, int8_t *dst, float *scales) {
    if (!c || !w || w->owner != c || !dst || !scales)
        return FTQ_ERROR_INVALID_ARG;
    const uint32_t out_rows = w->fmt.rows;
    const uint32_t out_cols = w->fmt.cols;
    @autoreleasepool {
        Buffer q = allocate(c, size_t(out_rows) * out_cols);
        Buffer sc = allocate(c, size_t(out_rows) * sizeof(float));
        if (!q || !sc) return FTQ_ERROR_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        ftq_status st = ftq_metal_encode_dequant_i8(c, w, (__bridge void *)cmd,
                                                    (__bridge void *)q, 0, ptrdiff_t(out_cols),
                                                    (__bridge void *)sc, 0, FTQ_DECODE_DEFAULT);
        if (st != FTQ_OK) return st;
        st = finish(cmd);
        if (st == FTQ_OK) {
            memcpy(dst, q.contents, size_t(out_rows) * out_cols);
            memcpy(scales, sc.contents, size_t(out_rows) * sizeof(float));
        }
        return st;
    }
}

ftq_status ftq_metal_encode_get_rows_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                         void *mtl_cmd_buf,
                                         void *mtl_buf_row_ids, size_t off_row_ids,
                                         uint32_t n_rows,
                                         void *mtl_buf_dst, size_t off_dst,
                                         ptrdiff_t dst_row_stride_bytes) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf) return FTQ_ERROR_INVALID_ARG;
    if (!w->is_row_tile && w->outSigns) return FTQ_ERROR_UNSUPPORTED;
    if (n_rows == 0u) return FTQ_OK;
    if (!mtl_buf_row_ids || !mtl_buf_dst) return FTQ_ERROR_INVALID_ARG;
    const ptrdiff_t eff_stride = (dst_row_stride_bytes == 0)
        ? ptrdiff_t(size_t(w->fmt.cols) * sizeof(float))
        : dst_row_stride_bytes;
    ftq_status st = ftq_internal::validate_row_stride_bytes(eff_stride, sizeof(float), w->fmt.cols, n_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = uint64_t(eff_stride / ptrdiff_t(sizeof(float)));
    if (stride_elems_64 > UINT32_MAX) return FTQ_ERROR_BAD_SHAPE;
    size_t ids_span = 0u, dst_span = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_rows), sizeof(int32_t), &ids_span) ||
        !compute_2d_span(n_rows, w->fmt.cols, sizeof(float), eff_stride, &dst_span))
        return FTQ_ERROR_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bi = (__bridge id<MTLBuffer>)mtl_buf_row_ids;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_dst;
        if (cmd.device != c->device || bi.device != c->device || bd.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if ((off_row_ids & 3u) != 0u || (off_dst & 3u) != 0u)
            return FTQ_ERROR_BAD_ALIGNMENT;
        if (!check_mtl_span(bi, c->device, off_row_ids, ids_span, 4u) ||
            !check_mtl_span(bd, c->device, off_dst, dst_span, 4u))
            return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (bi == bd && ftq_internal::byte_ranges_overlap((uint64_t)off_row_ids, (uint64_t)ids_span,
                                                          (uint64_t)off_dst, (uint64_t)dst_span))
            return FTQ_ERROR_INVALID_ARG;
        if ((bd == w->payload && ftq_internal::byte_ranges_overlap((uint64_t)off_dst, (uint64_t)dst_span,
                                                                   (uint64_t)w->payload_offset_bytes,
                                                                   (uint64_t)w->packed_payload_bytes)) ||
            (bd == w->scales && ftq_internal::byte_ranges_overlap((uint64_t)off_dst, (uint64_t)dst_span,
                                                                  0ull, (uint64_t)w->scales.length)) ||
            (w->inSigns && bd == w->inSigns && ftq_internal::byte_ranges_overlap(
                (uint64_t)off_dst, (uint64_t)dst_span, (uint64_t)w->inSignsOffset, (uint64_t)(w->pc / 8u)))) {
            return FTQ_ERROR_INVALID_ARG;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_ERROR_BACKEND;

        RowTileCfg rcfg{};
        rcfg.rows = w->fmt.rows;
        rcfg.cols = w->fmt.cols;
        rcfg.pc = w->pc;
        rcfg.nc = w->row_tile_nc;
        rcfg.fb = w->row_tile_fb;
        rcfg.tile_bytes = w->row_tile_bytes;
        rcfg.fine_delta = w->row_tile_delta;
        rcfg.lut_shift = (w->lutEntries == FTQ_LUT_FIB1024) ? 21u : 22u;
        rcfg.lut_mask = w->lutEntries - 1u;
        rcfg.rot_in = w->inSigns ? 1u : 0u;
        rcfg.dst_stride_elems = uint32_t(stride_elems_64);
        rcfg.n_rows_gather = n_rows;

        const size_t y_groups = (size_t(n_rows) + 7u) / 8u;
        if (w->is_row_tile) {
            [e setComputePipelineState:c->getRowsRow128F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->lut32 offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:3];
            [e setBuffer:bi offset:off_row_ids atIndex:4];
            [e setBuffer:bd offset:off_dst atIndex:5];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:6];
            dispatch_end(e, enc_owned, w->pc / FTQ_ROW_TILE_COLS, y_groups, 256u);
        } else {
            [e setComputePipelineState:c->getRowsTile16F32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:(w->inSigns ? w->inSigns : w->scales) offset:(w->inSigns ? w->inSignsOffset : 0u) atIndex:4];
            [e setBuffer:bi offset:off_row_ids atIndex:5];
            [e setBuffer:bd offset:off_dst atIndex:6];
            [e setBytes:&rcfg length:sizeof(rcfg) atIndex:7];
            dispatch_end(e, enc_owned, (w->pc + 127u) / 128u, y_groups, 256u);
        }
        return FTQ_OK;
    }
}
