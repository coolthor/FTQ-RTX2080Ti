// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// Metal backend context: device / library / pipeline initialization, the per-command-buffer scratch pool,
// dense tensor creation (host copy and zero-copy blob), encoder borrowing, shared dispatch helpers, and the
// ftq_metal_bridge accessors used by ftq_metal_epilogue.mm.
#include "ftq_metal_internal.hpp"

@implementation FTQCmdScratchBatch
@end

using namespace ftq_metal_internal;

static char kCmdScratchBatchKey = 0;

namespace ftq_metal_internal {

Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name, MTLFunctionConstantValues *constants) {
    NSError *error = nil;
    id<MTLFunction> fn = constants
                             ? [library newFunctionWithName:name constantValues:constants error:&error]
                             : [library newFunctionWithName:name];
    Pipeline p = fn ? [c->device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p)
        NSLog(@"FTQ Metal pipeline %@: %@", name, error);
    return p;
}

Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source) {
    if (!bytes || bytes > c->device.maxBufferLength)
        return nil;
    return source ? [c->device newBufferWithBytes:source length:bytes options:MTLResourceStorageModeShared]
                  : [c->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

Buffer checkout_scratch(const ftq_metal_ctx *c, Command cmd, size_t bytes) {
    if (!c || !c->scratch_pool) return nil;
    Buffer buf = c->scratch_pool->acquire(bytes);
    if (buf && cmd) {
        std::shared_ptr<ScratchPool> pool = c->scratch_pool;
        bool need_handler = false;
        FTQCmdScratchBatch *batch = nil;
        {
            std::lock_guard<std::mutex> g(pool->mu);
            batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
            if (!batch) {
                batch = [FTQCmdScratchBatch new];
                objc_setAssociatedObject(cmd, &kCmdScratchBatchKey, batch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                need_handler = true;
            }
            batch->bufs.push_back(buf);
        }
        if (need_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                pool->recycleBatch(batch);
            }];
        }
    }
    return buf;
}

Encoder acquire_encoder(const ftq_metal_ctx *c, Command cmd, bool *out_owned, bool *out_concurrent) {
    if (c && cmd) {
        if (c->borrowed_count.load(std::memory_order_acquire) != 0u) {
            const void *cmd_key = (__bridge const void *)cmd;
            std::lock_guard<std::mutex> bg(c->borrowed_mu);
            for (size_t i = 0u; i < ftq_metal_ctx::kBorrowedSlots; ++i) {
                const auto &sl = c->borrowed_slots[i];
                if (sl.cmd == cmd_key && sl.enc != nil) {
                    *out_owned = false;
                    *out_concurrent = sl.concurrent;
                    return sl.enc;
                }
            }
        }
        if (c->borrowed_overflow.load(std::memory_order_acquire) != 0u && c->scratch_pool) {
            std::lock_guard<std::mutex> g(c->scratch_pool->mu);
            FTQCmdScratchBatch *batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
            if (batch && batch->borrowedEnc != nil) {
                *out_owned = false;
                *out_concurrent = batch->borrowedConcurrent;
                return batch->borrowedEnc;
            }
        }
    }
    *out_owned = true;
    *out_concurrent = false;
    return [cmd computeCommandEncoder];
}

// Threads per TG for the split-K GEMV kernels: grow SGs per TG until the grid holds about target_sgs SGs
// (memory-level parallelism for the latency-bound M=1 chain), keeping >= min_tiles_per_sg tiles per half-SG,
// 4..16 SGs, and the pipeline limit.
unsigned split_k_threads(Pipeline p, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs, uint32_t min_tiles_per_sg) {
    const uint32_t g = std::max<uint32_t>(groups, 1u);
    uint32_t want = (target_sgs + g - 1u) / g;
    uint32_t nsg = std::clamp<uint32_t>(std::min<uint32_t>(want, k_tiles / min_tiles_per_sg), 4u, 16u);
    nsg = std::min<uint32_t>(nsg, uint32_t(p.maxTotalThreadsPerThreadgroup / 32u));
    return 32u * std::max<uint32_t>(nsg, 1u);
}

// Dense M=1 GEMV (gemv_f32_opt*): about 2048 SGs, >= 2 tiles per half-SG (2048 beat 1024 by 5-20% on M5 Ultra).
unsigned gemv_split_threads(Pipeline p, uint32_t k_tiles, uint32_t groups) {
    return split_k_threads(p, k_tiles, groups, 2048u, 4u);
}

bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align) {
    if (!buf || buf.device != dev) return false;
    if (align > 1u && (off % align) != 0u) return false;
    if (len > buf.length || off > buf.length - len) return false;
    return true;
}

bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                     ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size((size_t)ncols, elem_bytes, &row_bytes)) return false;
    if (nrows > 1u) {
        if (!ftq_internal::safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &prev_span)) return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

bool check_fp16_mma_safe(const ftq_internal::PairLutF32 &lut, const TileRowRate *rates, uint32_t nr) {
    float max_lut = 0.0f;
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        if (!std::isfinite(lut.a[i]) || !std::isfinite(lut.b[i])) return false;
        max_lut = std::max(max_lut, std::max(std::fabs(lut.a[i]), std::fabs(lut.b[i])));
    }
    if (max_lut > 65504.0f) return false;
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint16_t fb = rates[r].fine_bits;
        const float eff_delta = rates[r].fine_delta;
        if (fb == 0u || eff_delta == 0.0f) continue;
        if (!std::isfinite(eff_delta) || eff_delta < 6.103515625e-5f || eff_delta > 65504.0f) return false;
        const float half_range = 0.5f * float((1u << fb) - 1u);
        const float max_w = max_lut + half_range * eff_delta;
        if (!std::isfinite(max_w) || max_w > 65504.0f) return false;
    }
    return true;
}

bool resolve_lut_i8_u16(uint8_t lut_kind, uint32_t lut_id, uint32_t lut_version,
                        const void *custom_lut, uint16_t out[FTQ_LUT_MAX_ENTRIES],
                        uint32_t *out_entries) {
    if (out_entries) *out_entries = 0u;
    if (!ftq_internal::is_lut_int8(lut_kind)) return true;
    const uint32_t M = ftq_internal::lut_entry_count(lut_kind);
    const void *src = custom_lut ? custom_lut : ftq_builtin_lut_resolve(lut_kind, lut_id, lut_version);
    if (!src || M == 0u || M > FTQ_LUT_MAX_ENTRIES) return false;
    const int8_t *p = static_cast<const int8_t *>(src);
    for (uint32_t m = 0u; m < M; ++m) {
        int qa = p[2u * m + 0u]; if (qa < 0) qa = -qa; if (qa > 127) qa = 127;
        int qb = p[2u * m + 1u]; if (qb < 0) qb = -qb; if (qb > 127) qb = 127;
        out[m] = uint16_t(uint8_t(qa)) | (uint16_t(uint8_t(qb)) << 8u);
    }
    if (out_entries) *out_entries = M;
    return true;
}

} // namespace ftq_metal_internal

namespace {
// Uniform-rate dense pipeline set for one (nc, fine_bits, LUT size, tile count) key, cached on the context.
ftq_status specialize(ftq_metal_ctx *c, ftq_metal_tensor *w, uint16_t nc, uint16_t fb, bool var) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = w->lutEntries == 1024 ? 21 : 22, mask = w->lutEntries - 1;
    uint32_t tiles = w->pc / 16;
    NSNumber *key = @((uint64_t(!var ? tiles : 0) << 32) | (w->lutEntries << 10) | (nc << 4) | (fb << 1) | var);
    NSArray *pipelines = c->cache[key];
    if (!pipelines) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        Pipeline gemv_f32_precise = pipeline(c, c->librarySafe, @"gemv_f32_precise", v);
        // Constant-address-space LUT avoids 4 KB TG copy + barriers: use it on all NSG for fb <= 1 or fb == 4,
        // and on s4 (128 thr/TG) for fb == 2..3 (higher NSG on fb == 2..3 use TG LUT to avoid constant-cache saturation).
        const bool opt_clut_s4 = (!var && fb <= 4u);
        const bool opt_clut_s8_16 = (!var && (fb <= 1u || fb == 4u));
        Pipeline gemv_f32_opt = pipeline(c, c->libraryFast, opt_clut_s4 ? @"gemv_f32_opt_const_lut_s4" : @"gemv_f32_opt_s4", v);
        Pipeline gemv_f32_opt_s8 = pipeline(c, c->libraryFast, opt_clut_s8_16 ? @"gemv_f32_opt_const_lut_s8" : @"gemv_f32_opt_s8", v);
        Pipeline gemv_f32_opt_s16 = pipeline(c, c->libraryFast, opt_clut_s8_16 ? @"gemv_f32_opt_const_lut_s16" : @"gemv_f32_opt_s16", v);
        if (gemv_f32_opt_s8 && (gemv_f32_opt_s8.threadExecutionWidth != 32 || gemv_f32_opt_s8.maxTotalThreadsPerThreadgroup < 256))
            gemv_f32_opt_s8 = nil;
        if (gemv_f32_opt_s16 && (gemv_f32_opt_s16.threadExecutionWidth != 32 || gemv_f32_opt_s16.maxTotalThreadsPerThreadgroup < 512))
            gemv_f32_opt_s16 = nil;
        Pipeline gemv_f32_opt_rot_in = pipeline(c, c->libraryFast, @"gemv_f32_opt_rot_in", v);
        Pipeline gemv_f32_precise_f32_to_f16 = pipeline(c, c->librarySafe, @"gemv_f32_precise_f32_to_f16", v);
        Pipeline gemv_f32_precise_f16_to_f32 = pipeline(c, c->librarySafe, @"gemv_f32_precise_f16_to_f32", v);
        Pipeline gemv_f32_precise_f16_io = pipeline(c, c->librarySafe, @"gemv_f32_precise_f16_io", v);
        Pipeline decode_f32_stored = pipeline(c, c->librarySafe, @"decode_f32_stored", v);
        Pipeline decode_f32_rot_in = pipeline(c, c->librarySafe, @"decode_f32_rot_in", v);
        Pipeline decode_f32_stored_T = pipeline(c, c->librarySafe, @"decode_f32_stored_T", v);
        Pipeline decode_f32_rot_in_T = pipeline(c, c->librarySafe, @"decode_f32_rot_in_T", v);
        Pipeline decode_f16_stored = pipeline(c, c->librarySafe, @"decode_f16_stored", v);
        Pipeline decode_f16_rot_in = pipeline(c, c->librarySafe, @"decode_f16_rot_in", v);
        Pipeline precompute_i8_row_params = pipeline(c, c->librarySafe, @"precompute_i8_row_params", v);
        Pipeline decode_i8_with_params = pipeline(c, c->librarySafe, @"decode_i8_with_params", v);
        Pipeline gemm_f32_batch8 = pipeline(c, c->libraryFast, @"gemm_f32_batch8", v);
        Pipeline gemm_f16_mma = pipeline(c, c->libraryFast, @"gemm_f16_mma", v);
        Pipeline gemm_f16_tensor = (c->hasTensor && c->libraryTensor)
                                       ? pipeline(c, c->libraryTensor, @"gemm_f16_tensor", v)
                                       : nil;
        if (gemm_f16_tensor && (gemm_f16_tensor.threadExecutionWidth != 32 || gemm_f16_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_f16_tensor = nil;
        Pipeline gemm_w8a8_tensor = (c->hasTensor && c->libraryTensor)
                                        ? pipeline(c, c->libraryTensor, @"gemm_w8a8_tensor", v)
                                        : nil;
        if (gemm_w8a8_tensor && (gemm_w8a8_tensor.threadExecutionWidth != 32 || gemm_w8a8_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_w8a8_tensor = nil;
        Pipeline gemv_f16_fast = nil;
        if (!var) {
            gemv_f16_fast = pipeline(c, c->libraryFast, @"gemv_f16_fast", v);
            if (!gemv_f16_fast) return FTQ_ERROR_BACKEND;
            if (gemv_f16_fast.threadExecutionWidth != 32 || gemv_f16_fast.maxTotalThreadsPerThreadgroup < 512)
                return FTQ_ERROR_UNSUPPORTED;
        }
        if (!gemv_f32_opt || !gemv_f32_opt_rot_in || !gemv_f32_precise ||
            !gemv_f32_precise_f32_to_f16 || !gemv_f32_precise_f16_to_f32 || !gemv_f32_precise_f16_io ||
            !gemm_f32_batch8 || !gemm_f16_mma ||
            !decode_f32_stored || !decode_f32_rot_in ||
            !decode_f32_stored_T || !decode_f32_rot_in_T ||
            !decode_f16_stored || !decode_f16_rot_in ||
            !precompute_i8_row_params || !decode_i8_with_params)
            return FTQ_ERROR_BACKEND;
        if (gemv_f32_opt.threadExecutionWidth != 32 || gemv_f32_opt.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_opt_rot_in.threadExecutionWidth != 32 || gemv_f32_opt_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_precise.threadExecutionWidth != 32 || gemv_f32_precise.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f32_to_f16.threadExecutionWidth != 32 || gemv_f32_precise_f32_to_f16.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_to_f32.threadExecutionWidth != 32 || gemv_f32_precise_f16_to_f32.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_io.threadExecutionWidth != 32 || gemv_f32_precise_f16_io.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f32_batch8.threadExecutionWidth != 32 || gemm_f32_batch8.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f16_mma.threadExecutionWidth != 32 || gemm_f16_mma.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored.threadExecutionWidth != 32 || decode_f32_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in.threadExecutionWidth != 32 || decode_f32_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored_T.threadExecutionWidth != 32 || decode_f32_stored_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in_T.threadExecutionWidth != 32 || decode_f32_rot_in_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_stored.threadExecutionWidth != 32 || decode_f16_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_rot_in.threadExecutionWidth != 32 || decode_f16_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            precompute_i8_row_params.threadExecutionWidth != 32 || precompute_i8_row_params.maxTotalThreadsPerThreadgroup < 256 ||
            decode_i8_with_params.threadExecutionWidth != 32 || decode_i8_with_params.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_ERROR_UNSUPPORTED;
        pipelines = @[ gemv_f32_precise, gemv_f32_precise_f32_to_f16,
                       gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                       decode_f32_stored, decode_f32_rot_in,
                       decode_f32_stored_T, decode_f32_rot_in_T,
                       decode_f16_stored, decode_f16_rot_in,
                       precompute_i8_row_params, decode_i8_with_params,
                       gemm_f32_batch8, gemv_f32_opt, gemm_f16_mma,
                       (gemm_f16_tensor ? (id)gemm_f16_tensor : (id)[NSNull null]),
                       (gemv_f16_fast ? (id)gemv_f16_fast : (id)[NSNull null]),
                       gemv_f32_opt_rot_in,
                       (gemm_w8a8_tensor ? (id)gemm_w8a8_tensor : (id)[NSNull null]),
                       (gemv_f32_opt_s8 ? (id)gemv_f32_opt_s8 : (id)[NSNull null]),
                       (gemv_f32_opt_s16 ? (id)gemv_f32_opt_s16 : (id)[NSNull null]) ];
        c->cache[key] = pipelines;
    }
    w->gemv_f32_precise = pipelines[0];
    w->gemv_f32_precise_f32_to_f16 = pipelines[1];
    w->gemv_f32_precise_f16_to_f32 = pipelines[2];
    w->gemv_f32_precise_f16_io = pipelines[3];
    w->decode_f32_stored = pipelines[4];
    w->decode_f32_rot_in = pipelines[5];
    w->decode_f32_stored_T = pipelines[6];
    w->decode_f32_rot_in_T = pipelines[7];
    w->decode_f16_stored = pipelines[8];
    w->decode_f16_rot_in = pipelines[9];
    w->precompute_i8_row_params = pipelines[10];
    w->decode_i8_with_params = pipelines[11];
    w->gemm_f32_batch8 = pipelines[12];
    w->gemv_f32_opt[0] = pipelines[13];
    w->gemm_f16_mma = pipelines[14];
    w->gemm_f16_tensor = (pipelines[15] != [NSNull null]) ? pipelines[15] : nil;
    w->gemv_f16_fast = (pipelines[16] != [NSNull null]) ? pipelines[16] : nil;
    w->gemv_f32_opt_rot_in = pipelines[17];
    w->gemm_w8a8_tensor = (pipelines[18] != [NSNull null]) ? pipelines[18] : nil;
    w->gemv_f32_opt[1] = (pipelines[19] != [NSNull null]) ? pipelines[19] : nil;
    w->gemv_f32_opt[2] = (pipelines[20] != [NSNull null]) ? pipelines[20] : nil;
    return FTQ_OK;
}

ftq_status populate_tensor_metadata(ftq_metal_ctx *c, ftq_metal_tensor *w, const ftq_tensor &tv) {
    const uint32_t pr = w->pr, pc = w->pc;
    w->is_row_tile = (tv.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    w->scales = allocate(c, size_t(pr) * 4u);
    w->i8_params[0] = std::make_shared<I8RowParamsCache>();
    w->i8_params[1] = std::make_shared<I8RowParamsCache>();
    if (!w->scales || !w->i8_params[0] || !w->i8_params[1])
        return FTQ_ERROR_OUT_OF_MEMORY;
    const bool var = (tv.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
#endif
    w->may_have_i8_grid_overflow = false;
    w->has_actual_i8_overflow = false;
    ftq_rate_spec spec{};
    uint32_t nr = 0u;
    TileRowRate *tile_row_rates = nullptr;
    if (w->is_row_tile) {
        ftq_rate_info(tv.fmt.rate_q3, &spec);
        w->row_tile_nc = spec.nc;
        w->row_tile_fb = spec.fine_bits;
        w->row_tile_bytes = 2u * uint32_t(tv.fmt.rate_q3);
        w->row_tile_delta = (tv.fmt.fine_delta > 0.0f) ? tv.fmt.fine_delta : spec.default_delta;
        w->packed_payload_bytes = size_t(pr) * size_t(pc / FTQ_ROW_TILE_COLS) * size_t(w->row_tile_bytes);
        w->i8_grid_mode = i8_grid_none_eligible;
    } else {
        w->tile_row_rates = allocate(c, size_t(pr / 16u) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16u));
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible)
            return FTQ_ERROR_OUT_OF_MEMORY;
        nr = pr / 16u;
        uint32_t num_eligible_tile_rows = 0u;
        tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        for (uint32_t i = 0u; i < nr; ++i) {
            ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
            const float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
            const float eff_delta = delta > 0.0f ? delta : spec.default_delta;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
#else
            host_tile_row_i8_grid_eligible[i] = ftq_internal::is_tile_row_i8_grid_eligible(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta) ? 1u : 0u;
#endif
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4u, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16u) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
    }
    for (uint32_t i = 0u; i < pr; ++i)
        static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(&tv, i);
    uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
    ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &w->lutEntries);
    w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
    ftq_internal::PairLutF32 lut;
    ftq_internal::resolve_lut_f32(&tv, lut);
    w->lut32 = allocate(c, lut.entries * 2u * sizeof(float));
    if (!w->lut32 || !w->lutHalf2)
        return FTQ_ERROR_OUT_OF_MEMORY;
    auto *pairs = static_cast<float *>(w->lut32.contents);
    for (uint32_t i = 0u; i < lut.entries; ++i) {
        pairs[2u * i] = lut.a[i];
        pairs[2u * i + 1u] = lut.b[i];
    }
    if (w->is_row_tile) {
        w->fp16_mma_safe = false;
        w->w8a8_eligible = false;
        return FTQ_OK;
    }
    if (ftq_internal::is_lut_int8(tv.fmt.lut_kind)) {
        uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
        uint32_t i8_entries = 0u;
        if (!resolve_lut_i8_u16(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut, lut_i8, &i8_entries))
            return FTQ_ERROR_UNSUPPORTED;
        if (i8_entries > 0u) {
            w->lutI8 = allocate(c, size_t(i8_entries) * sizeof(uint16_t), lut_i8);
            if (!w->lutI8) return FTQ_ERROR_OUT_OF_MEMORY;
        }
    }
    w->fp16_mma_safe = check_fp16_mma_safe(lut, tile_row_rates, nr);
    w->w8a8_eligible = false;
    return specialize(c, w, var ? 0u : spec.nc, var ? 0u : spec.fine_bits, var);
}

ftq_status finalize_w8a8_eligibility(ftq_metal_ctx *c, ftq_metal_tensor *w) {
    w->w8a8_eligible = false;
    w->has_actual_i8_overflow = false;
    if (w->is_row_tile || w->i8_grid_mode != i8_grid_all_eligible || w->lutI8 == nil)
        return FTQ_OK;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    if (!w->may_have_i8_grid_overflow) {
        w->w8a8_eligible = true;
        return FTQ_OK;
    }
    const uint32_t ovf_rows = w->outSigns ? w->pr : w->fmt.rows;
    const uint32_t ovf_cols = w->inSigns ? w->pc : w->fmt.cols;
    const uint32_t ovf_tr = (ovf_rows + 15u) / 16u;
    if (ovf_tr == 0u || ovf_cols == 0u || w->lutEntries == 0u) {
        w->w8a8_eligible = true;
        return FTQ_OK;
    }
    Buffer ovf_buf = allocate(c, sizeof(uint32_t));
    if (!ovf_buf)
        return FTQ_ERROR_OUT_OF_MEMORY;
    *static_cast<uint32_t *>(ovf_buf.contents) = 0u;
    Command cmd = [c->queue commandBuffer];
    Encoder enc = [cmd computeCommandEncoder];
    if (!cmd || !enc)
        return FTQ_ERROR_BACKEND;
    const uint32_t lshift = (w->lutEntries == 1024u) ? 21u : 22u;
    const uint32_t lmask = w->lutEntries - 1u;
    const uint32_t cfg[4] = {ovf_rows, ovf_cols, lshift, lmask};
    [enc setComputePipelineState:c->checkI8ActualOverflow];
    [enc setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [enc setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [enc setBuffer:w->lutI8 offset:0 atIndex:2];
    [enc setBuffer:ovf_buf offset:0 atIndex:3];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(ovf_tr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        return FTQ_ERROR_BACKEND;
    w->has_actual_i8_overflow = (*static_cast<const uint32_t *>(ovf_buf.contents) != 0u);
    w->w8a8_eligible = !w->has_actual_i8_overflow;
    return FTQ_OK;
#else
    (void)c;
    w->w8a8_eligible = true;
    return FTQ_OK;
#endif
}
} // namespace

static ftq_status create_ctx_for_device(id<MTLDevice> dev, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!dev)
        return FTQ_ERROR_UNSUPPORTED;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_ctx> c(new (std::nothrow) ftq_metal_ctx{});
        if (!c)
            return FTQ_ERROR_OUT_OF_MEMORY;
        c->device = dev;
        c->name = c->device.name;
        c->queue = [c->device newCommandQueue];
        c->cache = [NSMutableDictionary new];
        c->scratch_pool = std::make_shared<ScratchPool>();
        c->scratch_pool->device = dev;
        MTLCompileOptions *options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError *error = nil;
        NSString *mainSource = [NSString stringWithFormat:@"%s\n%s%s", kShaderCommon, kShaderCore, kShaderGemmMoe];
        c->librarySafe = [c->device newLibraryWithSource:mainSource
                                             options:options
                                               error:&error];
        if (!c->librarySafe) {
            NSLog(@"FTQ Metal shader compilation: %@", error);
            return FTQ_ERROR_BACKEND;
        }
        c->libraryFast = [c->device newLibraryWithSource:mainSource
                                                 options:[MTLCompileOptions new] error:&error];
        if (!c->libraryFast) {
            NSLog(@"FTQ Metal fast shader compilation: %@", error);
            return FTQ_ERROR_BACKEND;
        }
        if ([c->device supportsFamily:(MTLGPUFamily)1010] && [c->device supportsFamily:(MTLGPUFamily)5002]) {
            MTLCompileOptions *tOpts = [MTLCompileOptions new];
            tOpts.languageVersion = (MTLLanguageVersion)(4u << 16);
            if (@available(macOS 15.0, *)) {
                tOpts.mathMode = MTLMathModeSafe;
                tOpts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            }
            NSString *tensorSource = [NSString stringWithFormat:@"%s\n%s", kShaderCommon, kShaderTensor];
            NSError *tErr = nil;
            id<MTLLibrary> tLib = [c->device newLibraryWithSource:tensorSource options:tOpts error:&tErr];
            if (!tLib) {
                NSLog(@"FTQ Metal tensor shader compilation with Safe math failed (%@), retrying with default math options", tErr);
                MTLCompileOptions *tFallbackOpts = [MTLCompileOptions new];
                tFallbackOpts.languageVersion = (MTLLanguageVersion)(4u << 16);
                tErr = nil;
                tLib = [c->device newLibraryWithSource:tensorSource options:tFallbackOpts error:&tErr];
            }
            if (tLib) {
                Pipeline groupedT = pipeline(c.get(), tLib, @"moe_grouped_f16_tensor");
                if (groupedT && groupedT.threadExecutionWidth == 32 && groupedT.maxTotalThreadsPerThreadgroup >= 128) {
                    c->libraryTensor = tLib;
                    c->moeGroupedF16Tensor = groupedT;
                    Pipeline groupedW8 = pipeline(c.get(), tLib, @"moe_grouped_w8a8_tensor");
                    if (groupedW8 && groupedW8.threadExecutionWidth == 32 && groupedW8.maxTotalThreadsPerThreadgroup >= 128)
                        c->moeGroupedW8A8Tensor = groupedW8;
                    c->hasTensor = true;
                }
            } else if (tErr) {
                NSLog(@"FTQ Metal tensor shader compilation: %@", tErr);
            }
        }
        c->fwht = pipeline(c.get(), c->librarySafe, @"fwht128_f32");
        c->fwht16 = pipeline(c.get(), c->librarySafe, @"fwht128_f16");
        c->fwhtColsF32 = pipeline(c.get(), c->librarySafe, @"fwht128_cols_f32");
        c->fwhtColsFromTToF16 = pipeline(c.get(), c->librarySafe, @"fwht128_batch_cols_from_T_to_f16");
        c->f16ToF32Pad = pipeline(c.get(), c->librarySafe, @"f16_to_f32_pad");
        c->f16ToF32PadFwht = pipeline(c.get(), c->librarySafe, @"f16_to_f32_pad_fwht");
        c->fwht128F32ToF16 = pipeline(c.get(), c->librarySafe, @"fwht128_f32_to_f16");
        c->f32Pad = pipeline(c.get(), c->librarySafe, @"f32_pad");
        c->f32PadFwht = pipeline(c.get(), c->librarySafe, @"f32_pad_fwht");
        c->fwht128F32Crop = pipeline(c.get(), c->librarySafe, @"fwht128_f32_crop");
        c->f32StridedPadFwhtBatch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_batch");
        c->f32StridedPadFwhtScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_scale_f16_batch");
        c->fwht128BatchF32CropStrided = pipeline(c.get(), c->librarySafe, @"fwht128_batch_f32_crop_strided");
        c->f32Copy2d = pipeline(c.get(), c->librarySafe, @"f32_copy_2d");
        c->moeFwhtPrePairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_pre_pairs_f32");
        c->moeFwhtPreUniqueF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_pre_unique_f32");
        c->moeGemmF32Pairs = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs");
        c->moeGemmF32PairsNorot = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs_norot");
        c->moeFwhtPostPairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_pairs_f32");
        c->moeZeroU32 = pipeline(c.get(), c->libraryFast, @"moe_zero_u32");
        c->moeHistPairs = pipeline(c.get(), c->libraryFast, @"moe_hist_pairs");
        c->moeScanEmitTiles = pipeline(c.get(), c->libraryFast, @"moe_scan_emit_tiles");
        c->moeScatterPairs = pipeline(c.get(), c->libraryFast, @"moe_scatter_pairs");
        c->moeRouteMapTiles = pipeline(c.get(), c->libraryFast, @"moe_route_map_tiles");
        c->moePrepSortedF16 = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16");
        c->moeZeroMissingF32 = pipeline(c.get(), c->libraryFast, @"moe_zero_missing_f32");
        c->moeGroupedF16Mma = pipeline(c.get(), c->libraryFast, @"moe_grouped_f16_mma");
        c->moeFwhtPostSortedF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_sorted_f32");
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        c->checkI8ActualOverflow = pipeline(c.get(), c->librarySafe, @"check_i8_actual_overflow");
#endif
        c->moeCache = [NSMutableDictionary new];
        // Optional unrotated single-pass activation prep (falls back to the rotation-capable kernels when absent).
        c->f32StridedPadScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_scale_f16_batch");
        c->moePrepSortedF16Norot = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16_norot");
        c->f32StridedPadFwhtScaleI8Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_scale_i8_batch");
        c->f32StridedPadScaleI8Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_scale_i8_batch");
        c->moePrepSortedI8 = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_i8");
        c->moePrepSortedI8Norot = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_i8_norot");
        c->decodeRow128F32 = pipeline(c.get(), c->librarySafe, @"decode_row128_f32");
        c->decodeRow128F16 = pipeline(c.get(), c->librarySafe, @"decode_row128_f16");
        c->getRowsRow128F32 = pipeline(c.get(), c->librarySafe, @"get_rows_row128_f32");
        c->getRowsTile16F32 = pipeline(c.get(), c->librarySafe, @"get_rows_tile16_f32");
        if (c->f32StridedPadScaleF16Batch && (c->f32StridedPadScaleF16Batch.threadExecutionWidth != 32 ||
                                              c->f32StridedPadScaleF16Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadScaleF16Batch = nil;
        if (c->moePrepSortedF16Norot && (c->moePrepSortedF16Norot.threadExecutionWidth != 32 ||
                                         c->moePrepSortedF16Norot.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedF16Norot = nil;
        if (c->f32StridedPadFwhtScaleI8Batch && (c->f32StridedPadFwhtScaleI8Batch.threadExecutionWidth != 32 ||
                                                  c->f32StridedPadFwhtScaleI8Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadFwhtScaleI8Batch = nil;
        if (c->f32StridedPadScaleI8Batch && (c->f32StridedPadScaleI8Batch.threadExecutionWidth != 32 ||
                                              c->f32StridedPadScaleI8Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadScaleI8Batch = nil;
        if (c->moePrepSortedI8 && (c->moePrepSortedI8.threadExecutionWidth != 32 ||
                                   c->moePrepSortedI8.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedI8 = nil;
        if (c->moePrepSortedI8Norot && (c->moePrepSortedI8Norot.threadExecutionWidth != 32 ||
                                        c->moePrepSortedI8Norot.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedI8Norot = nil;
        if (!c->queue || !c->fwht || !c->fwht16 || !c->fwhtColsF32 ||
            !c->fwhtColsFromTToF16 || !c->f16ToF32Pad || !c->f16ToF32PadFwht || !c->fwht128F32ToF16 ||
            !c->f32Pad || !c->f32PadFwht || !c->fwht128F32Crop ||
            !c->f32StridedPadFwhtBatch || !c->f32StridedPadFwhtScaleF16Batch || !c->fwht128BatchF32CropStrided ||
            !c->f32Copy2d || !c->moeFwhtPrePairsF32 || !c->moeFwhtPreUniqueF32 || !c->moeGemmF32Pairs || !c->moeGemmF32PairsNorot ||
            !c->moeFwhtPostPairsF32 ||
            !c->moeZeroU32 || !c->moeHistPairs || !c->moeScanEmitTiles || !c->moeScatterPairs || !c->moeRouteMapTiles ||
            !c->moePrepSortedF16 || !c->moeZeroMissingF32 || !c->moeGroupedF16Mma || !c->moeFwhtPostSortedF32 ||
            !c->decodeRow128F32 || !c->decodeRow128F16 || !c->getRowsRow128F32 || !c->getRowsTile16F32
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            || !c->checkI8ActualOverflow
#endif
            )
            return FTQ_ERROR_BACKEND;
        if (c->fwht.threadExecutionWidth != 32 || c->fwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht16.threadExecutionWidth != 32 || c->fwht16.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwhtColsF32.threadExecutionWidth != 32 || c->fwhtColsF32.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwhtColsFromTToF16.threadExecutionWidth != 32 || c->fwhtColsFromTToF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->f16ToF32PadFwht.threadExecutionWidth != 32 || c->f16ToF32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32ToF16.threadExecutionWidth != 32 || c->fwht128F32ToF16.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32PadFwht.threadExecutionWidth != 32 || c->f32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32Crop.threadExecutionWidth != 32 || c->fwht128F32Crop.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtBatch.threadExecutionWidth != 32 || c->f32StridedPadFwhtBatch.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtScaleF16Batch.threadExecutionWidth != 32 || c->f32StridedPadFwhtScaleF16Batch.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwht128BatchF32CropStrided.threadExecutionWidth != 32 || c->fwht128BatchF32CropStrided.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32Copy2d.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeFwhtPrePairsF32.threadExecutionWidth != 32 || c->moeFwhtPrePairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeFwhtPreUniqueF32.threadExecutionWidth != 32 || c->moeFwhtPreUniqueF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGemmF32Pairs.threadExecutionWidth != 32 || c->moeGemmF32Pairs.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeGemmF32PairsNorot.threadExecutionWidth != 32 || c->moeGemmF32PairsNorot.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostPairsF32.threadExecutionWidth != 32 || c->moeFwhtPostPairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeZeroU32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeHistPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScanEmitTiles.threadExecutionWidth != 32 || c->moeScanEmitTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScatterPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeRouteMapTiles.threadExecutionWidth != 32 || c->moeRouteMapTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moePrepSortedF16.threadExecutionWidth != 32 || c->moePrepSortedF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeZeroMissingF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGroupedF16Mma.threadExecutionWidth != 32 || c->moeGroupedF16Mma.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostSortedF32.threadExecutionWidth != 32 || c->moeFwhtPostSortedF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->decodeRow128F32.threadExecutionWidth != 32 || c->decodeRow128F32.maxTotalThreadsPerThreadgroup < 256 ||
            c->decodeRow128F16.threadExecutionWidth != 32 || c->decodeRow128F16.maxTotalThreadsPerThreadgroup < 256 ||
            c->getRowsRow128F32.threadExecutionWidth != 32 || c->getRowsRow128F32.maxTotalThreadsPerThreadgroup < 256 ||
            c->getRowsTile16F32.threadExecutionWidth != 32 || c->getRowsTile16F32.maxTotalThreadsPerThreadgroup < 256
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            || c->checkI8ActualOverflow.threadExecutionWidth != 32 || c->checkI8ActualOverflow.maxTotalThreadsPerThreadgroup < 256
#endif
            )
            return FTQ_ERROR_UNSUPPORTED;
        *out = c.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_create(ftq_metal_ctx **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    @autoreleasepool {
        return create_ctx_for_device(MTLCreateSystemDefaultDevice(), out);
    }
}

ftq_status ftq_metal_create_with_device(void *mtl_device, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!mtl_device)
        return FTQ_ERROR_INVALID_ARG;
    @autoreleasepool {
        id<NSObject> obj = (__bridge id<NSObject>)mtl_device;
        if (![obj conformsToProtocol:@protocol(MTLDevice)])
            return FTQ_ERROR_INVALID_ARG;
        return create_ctx_for_device((id<MTLDevice>)obj, out);
    }
}

void ftq_metal_destroy(ftq_metal_ctx *c) { delete c; }
const char *ftq_metal_device_name(const ftq_metal_ctx *c) { return c ? c->name.UTF8String : nullptr; }
void *ftq_metal_device(const ftq_metal_ctx *c) { return c ? (__bridge void *)c->device : nullptr; }
void ftq_metal_tensor_destroy(ftq_metal_tensor *w) { delete w; }
int ftq_metal_tensor_is_w8a8_eligible(const ftq_metal_tensor *w) { return (w && w->w8a8_eligible) ? 1 : 0; }

ftq_status ftq_metal_tensor_create(ftq_metal_ctx *c, const ftq_tensor *t, ftq_metal_tensor **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!c || !t)
        return FTQ_ERROR_INVALID_ARG;
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt), pc = ftq_internal::padded_cols_for(t->fmt);
    if (pr < t->fmt.rows || pc < t->fmt.cols)
        return FTQ_ERROR_BAD_SHAPE;
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK)
        return st;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_ERROR_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = t->fmt;
        w->pr = pr;
        w->pc = pc;
        st = populate_tensor_metadata(c, w.get(), *t);
        if (st != FTQ_OK)
            return st;
        w->payload = allocate(c, w->packed_payload_bytes, t->payload);
        if (t->fmt.flags & FTQ_FLAG_ROT_IN_128)
            w->inSigns = allocate(c, pc / 8, t->signs_in);
        if (t->fmt.flags & FTQ_FLAG_ROT_OUT_128)
            w->outSigns = allocate(c, pr / 8, t->signs_out);
        if (!w->payload || ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) && !w->inSigns) ||
            ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) && !w->outSigns))
            return FTQ_ERROR_OUT_OF_MEMORY;
        st = finalize_w8a8_eligibility(c, w.get());
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_tensor_from_blob_buffer(ftq_metal_ctx *c, const uint8_t hdr64[64],
                                             void *mtl_buf, size_t byte_offset,
                                             uint64_t blob_bytes,
                                             ftq_metal_tensor **out) {
    if (!out)
        return FTQ_ERROR_INVALID_ARG;
    *out = nullptr;
    if (!c || !hdr64 || !mtl_buf)
        return FTQ_ERROR_INVALID_ARG;
    if ((byte_offset & 7u) != 0u)
        return FTQ_ERROR_BAD_ALIGNMENT;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device)
            return FTQ_ERROR_INVALID_ARG;
        if (blob_bytes > buf.length || byte_offset > buf.length - blob_bytes)
            return FTQ_ERROR_CORRUPT;
        if (buf.storageMode != MTLStorageModeShared)
            return FTQ_ERROR_UNSUPPORTED; /* Requires shared/unified storage for CPU metadata parse */
        const uint8_t *base = static_cast<const uint8_t *>(buf.contents);
        if (!base)
            return FTQ_ERROR_UNSUPPORTED;
        ftq_blob_layout lay{};
        ftq_status st = ftq_blob_parse_header(hdr64, blob_bytes, &lay);
        if (st != FTQ_OK)
            return st;

        /* Build borrowed host view to reuse full validation (scales, custom LUT, var-rate offsets) */
        const uint8_t *bp = base + byte_offset;
        ftq_section_spans sp{};
        sp.payload = bp + lay.payload_offset;
        sp.payload_bytes = lay.payload_bytes;
        sp.scales = bp + lay.scales_offset;
        sp.scales_bytes = lay.scales_bytes;
        if (lay.lut_bytes) { sp.lut = bp + lay.lut_offset; sp.lut_bytes = lay.lut_bytes; }
        if (lay.signs_in_bytes) { sp.signs_in = bp + lay.signs_in_offset; sp.signs_in_bytes = lay.signs_in_bytes; }
        if (lay.signs_out_bytes) { sp.signs_out = bp + lay.signs_out_offset; sp.signs_out_bytes = lay.signs_out_bytes; }
        if (lay.row_meta_bytes) { sp.row_meta = bp + lay.row_meta_offset; sp.row_meta_bytes = lay.row_meta_bytes; }
        ftq_tensor tv{};
        st = ftq_tensor_from_sections(&lay.fmt, &sp, &tv);
        if (st != FTQ_OK)
            return st;

        uint32_t pr = ftq_internal::padded_rows_for(tv.fmt), pc = ftq_internal::padded_cols_for(tv.fmt);
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_ERROR_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = tv.fmt;
        w->pr = pr;
        w->pc = pc;
        /* Zero-copy retain of caller's MTLBuffer for payload & rotation signs! */
        w->payload = buf;
        w->payload_offset_bytes = byte_offset + size_t(lay.payload_offset);
        if (lay.signs_in_bytes) {
            w->inSigns = buf;
            w->inSignsOffset = byte_offset + size_t(lay.signs_in_offset);
        }
        if (lay.signs_out_bytes) {
            w->outSigns = buf;
            w->outSignsOffset = byte_offset + size_t(lay.signs_out_offset);
        }
        st = populate_tensor_metadata(c, w.get(), tv);
        if (st != FTQ_OK)
            return st;
        st = finalize_w8a8_eligibility(c, w.get());
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_set_encoder(ftq_metal_ctx *c, void *mtl_cmd_buf, void *mtl_compute_encoder, uint32_t is_concurrent) {
    if (!c || !mtl_cmd_buf)
        return FTQ_ERROR_INVALID_ARG;
    const void *cmd_key = mtl_cmd_buf;
    if (!mtl_compute_encoder) {
        if (c->borrowed_count.load(std::memory_order_acquire) != 0u) {
            std::lock_guard<std::mutex> bg(c->borrowed_mu);
            for (size_t i = 0u; i < ftq_metal_ctx::kBorrowedSlots; ++i) {
                if (c->borrowed_slots[i].cmd == cmd_key) {
                    c->borrowed_slots[i].cmd = nullptr;
                    c->borrowed_slots[i].enc = nil;
                    c->borrowed_slots[i].concurrent = false;
                    c->borrowed_count.fetch_sub(1u, std::memory_order_release);
                    return FTQ_OK;
                }
            }
        }
        if (c->borrowed_overflow.load(std::memory_order_acquire) != 0u && c->scratch_pool) {
            @autoreleasepool {
                Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
                if (cmd.device != c->device) return FTQ_ERROR_INVALID_ARG;
                std::lock_guard<std::mutex> g(c->scratch_pool->mu);
                FTQCmdScratchBatch *batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
                if (batch && batch->borrowedEnc != nil) {
                    batch->borrowedEnc = nil;
                    batch->borrowedConcurrent = false;
                    c->borrowed_overflow.fetch_sub(1u, std::memory_order_release);
                }
            }
        }
        return FTQ_OK;
    }
    Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
    if (cmd.device != c->device)
        return FTQ_ERROR_INVALID_ARG;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_compute_encoder;
    if (enc.device != c->device)
        return FTQ_ERROR_INVALID_ARG;
    {
        std::lock_guard<std::mutex> bg(c->borrowed_mu);
        size_t free_idx = ftq_metal_ctx::kBorrowedSlots;
        for (size_t i = 0u; i < ftq_metal_ctx::kBorrowedSlots; ++i) {
            if (c->borrowed_slots[i].cmd == cmd_key) {
                c->borrowed_slots[i].enc = enc;
                c->borrowed_slots[i].concurrent = (is_concurrent != 0u);
                return FTQ_OK;
            }
            if (free_idx == ftq_metal_ctx::kBorrowedSlots && c->borrowed_slots[i].cmd == nullptr) {
                free_idx = i;
            }
        }
        if (free_idx < ftq_metal_ctx::kBorrowedSlots) {
            c->borrowed_slots[free_idx].cmd = cmd_key;
            c->borrowed_slots[free_idx].enc = enc;
            c->borrowed_slots[free_idx].concurrent = (is_concurrent != 0u);
            c->borrowed_count.fetch_add(1u, std::memory_order_release);
            return FTQ_OK;
        }
    }
    @autoreleasepool {
        if (!c->scratch_pool)
            return FTQ_ERROR_BACKEND;
        std::shared_ptr<ScratchPool> pool = c->scratch_pool;
        bool need_handler = false;
        FTQCmdScratchBatch *batch = nil;
        {
            std::lock_guard<std::mutex> g(pool->mu);
            batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
            if (!batch) {
                batch = [FTQCmdScratchBatch new];
                objc_setAssociatedObject(cmd, &kCmdScratchBatchKey, batch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                need_handler = true;
            }
            if (batch->borrowedEnc == nil) {
                c->borrowed_overflow.fetch_add(1u, std::memory_order_release);
            }
            batch->borrowedEnc = enc;
            batch->borrowedConcurrent = (is_concurrent != 0u);
        }
        if (need_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                pool->recycleBatch(batch);
            }];
        }
        return FTQ_OK;
    }
}

/* ---------- Internal bridge accessors for the fused epilogue TU (ftq_metal_epilogue.mm) ---------- */
namespace ftq_metal_bridge {

id<MTLDevice> ctx_device(const ftq_metal_ctx *c) {
    return c ? c->device : nil;
}

id ctx_lifetime_anchor(const ftq_metal_ctx *c) {
    return c ? (id)c->cache : nil;
}

id ctx_get_epilogue_state(const ftq_metal_ctx *c) {
    if (!c) return nil;
    const void *p = c->epilogue_fast_ptr.load(std::memory_order_acquire);
    return p ? (__bridge id)p : nil;
}

void ctx_set_epilogue_state(const ftq_metal_ctx *c, id state) {
    if (!c || !state) return;
    std::lock_guard<std::mutex> guard(const_cast<ftq_metal_ctx *>(c)->lock);
    if (!c->epilogue_state_owner) {
        c->epilogue_state_owner = state;
        c->epilogue_fast_ptr.store((__bridge const void *)state, std::memory_order_release);
    }
}

bool ctx_has_tensor_ops(const ftq_metal_ctx *c) {
    return c && c->hasTensor && c->libraryTensor != nil;
}

id<MTLComputePipelineState> ctx_pipeline(const ftq_metal_ctx *c, CtxPipe which) {
    if (!c) return nil;
    switch (which) {
        case CtxPipe::f32_strided_pad_fwht_batch: return c->f32StridedPadFwhtBatch;
        case CtxPipe::f32_strided_pad_fwht_scale_f16_batch: return c->f32StridedPadFwhtScaleF16Batch;
        case CtxPipe::f32_strided_pad_scale_f16_batch: return c->f32StridedPadScaleF16Batch;
        case CtxPipe::f32_strided_pad_fwht_scale_i8_batch: return c->f32StridedPadFwhtScaleI8Batch;
        case CtxPipe::f32_strided_pad_scale_i8_batch: return c->f32StridedPadScaleI8Batch;
        case CtxPipe::moe_zero_u32: return c->moeZeroU32;
        case CtxPipe::moe_hist_pairs: return c->moeHistPairs;
        case CtxPipe::moe_scan_emit_tiles: return c->moeScanEmitTiles;
        case CtxPipe::moe_scatter_pairs: return c->moeScatterPairs;
        case CtxPipe::moe_prep_sorted_f16: return c->moePrepSortedF16;
        case CtxPipe::moe_prep_sorted_f16_norot: return c->moePrepSortedF16Norot;
        case CtxPipe::moe_prep_sorted_i8: return c->moePrepSortedI8;
        case CtxPipe::moe_prep_sorted_i8_norot: return c->moePrepSortedI8Norot;
        case CtxPipe::moe_zero_missing_f32: return c->moeZeroMissingF32;
        case CtxPipe::moe_route_map_tiles: return c->moeRouteMapTiles;
        case CtxPipe::moe_fwht_pre_unique_f32: return c->moeFwhtPreUniqueF32;
    }
    return nil;
}

bool tensor_view(const ftq_metal_ctx *c, const ftq_metal_tensor *w, TensorView *out) {
    if (!c || !w || w->owner != c || !out) return false;
    out->payload = w->payload;
    out->tile_row_rates = w->tile_row_rates;
    out->scales = w->scales;
    out->lut_half2 = w->lutHalf2;
    out->lut_i8 = w->lutI8;
    out->in_signs = w->inSigns;
    out->out_signs = w->outSigns;
    out->payload_offset_bytes = w->payload_offset_bytes;
    out->in_signs_offset = w->inSignsOffset;
    out->out_signs_offset = w->outSignsOffset;
    out->fmt = w->fmt;
    out->pr = w->pr;
    out->pc = w->pc;
    out->lut_entries = w->lutEntries;
    out->fp16_mma_safe = w->fp16_mma_safe;
    out->w8a8_eligible = w->w8a8_eligible;
    return true;
}

bool moe_table_view(const ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, MoeTableView *out) {
    if (!c || !tbl || tbl->owner != c || !out) return false;
    out->blob = tbl->blob_buf;
    out->slots = tbl->slots_buf;
    out->row_rates_pool = tbl->row_rates_pool;
    out->scales_pool = tbl->scales_pool;
    out->lut_half2_pool = tbl->lut_half2_pool;
    out->lut_i8_pool = tbl->lut_i8_pool;
    out->max_slots = tbl->max_slots;
    out->rows = tbl->rows;
    out->cols = tbl->cols;
    out->pr_max = tbl->pr_max;
    out->pc_max = tbl->pc_max;
    out->has_rot_in = tbl->has_rot_in;
    out->has_rot_out = tbl->has_rot_out;
    out->shared_rot_in = tbl->shared_rot_in;
    out->shared_rot_out = tbl->shared_rot_out;
    out->shared_signs_in_off = tbl->shared_signs_in_off;
    out->shared_signs_out_off = tbl->shared_signs_out_off;
    out->all_fp16_mma_safe = tbl->all_fp16_mma_safe;
    out->all_w8a8_eligible = tbl->all_w8a8_eligible;
    out->single_builtin_lut = tbl->single_builtin_lut;
    out->builtin_lut_kind = tbl->builtin_lut_kind;
    out->builtin_lut_id = tbl->builtin_lut_id;
    out->builtin_lut_version = tbl->builtin_lut_version;
    out->uniform_rate = false;
    out->u_nc = 0u;
    out->u_fine_bits = 0u;
    out->u_lut_entries = 0u;
    if (tbl->uniform_rate && tbl->max_slots > 0u && tbl->slots_buf &&
        tbl->slots_buf.storageMode == MTLStorageModeShared && tbl->slots_buf.length >= sizeof(MetalMoeSlot)) {
        const MetalMoeSlot *s0 = static_cast<const MetalMoeSlot *>(tbl->slots_buf.contents);
        out->uniform_rate = true;
        out->u_nc = s0->nc;
        out->u_fine_bits = s0->fine_bits;
        out->u_lut_entries = s0->lut_mask + 1u;
    }
    return true;
}

id<MTLBuffer> checkout_scratch(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd, size_t bytes) {
    return ftq_metal_internal::checkout_scratch(c, cmd, bytes);
}

id<MTLComputeCommandEncoder> acquire_encoder(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd,
                                            bool *out_owned, bool *out_concurrent) {
    return ftq_metal_internal::acquire_encoder(c, cmd, out_owned, out_concurrent);
}

const char *shader_source(ShaderPart part) {
    switch (part) {
        case ShaderPart::common: return kShaderCommon;
        case ShaderPart::core: return kShaderCore;
        case ShaderPart::gemm_moe: return kShaderGemmMoe;
        case ShaderPart::tensor: return kShaderTensor;
    }
    return nullptr;
}

MoeGroupedPlan resolve_moe_grouped_plan(const ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, uint32_t flags,
                                        uint32_t n_tokens, uint32_t n_pairs) {
    MoeGroupedPlan out{};
    if (!c || !tbl || tbl->owner != c || tbl->max_slots == 0u) return out;
    if (!(n_pairs > tbl->max_slots || n_tokens >= 16u)) return out;
    id<MTLComputePipelineState> w8a8_pipe =
        tbl->uniform_rate ? tbl->moe_grouped_w8a8_tensor_uniform : c->moeGroupedW8A8Tensor;
    const bool use_w8a8 =
        ((flags & FTQ_GEMM_ALLOW_W8A8) != 0u) && c->hasTensor && (w8a8_pipe != nil) &&
        tbl->all_w8a8_eligible && (tbl->pc_max <= ftq_metal_internal::kMaxMetalW8A8K) &&
        (c->moePrepSortedI8 != nil);
    const bool use_fp16_grouped =
        (!use_w8a8) && ((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && tbl->all_fp16_mma_safe;
    id<MTLComputePipelineState> grouped_pipe = nil;
    bool use_tensor_grouped = false;
    if (use_w8a8) {
        grouped_pipe = w8a8_pipe;
        use_tensor_grouped = true;
    } else if (use_fp16_grouped) {
        grouped_pipe =
            tbl->uniform_rate
                ? (tbl->moe_grouped_tensor_uniform ? tbl->moe_grouped_tensor_uniform : tbl->moe_grouped_mma_uniform)
                : (c->moeGroupedF16Tensor ? c->moeGroupedF16Tensor : c->moeGroupedF16Mma);
        use_tensor_grouped =
            (grouped_pipe == tbl->moe_grouped_tensor_uniform || grouped_pipe == c->moeGroupedF16Tensor);
    }
    if (!grouped_pipe) return out;
    out.grouped = true;
    out.use_w8a8 = use_w8a8;
    out.use_tensor_grouped = use_tensor_grouped;
    out.grouped_pipe = grouped_pipe;
    out.tile_m =
        (use_tensor_grouped && c->device.maxThreadgroupMemoryLength >= 18432u && n_pairs > 22u * tbl->max_slots)
            ? 64u
            : 32u;
    return out;
}

} // namespace ftq_metal_bridge
