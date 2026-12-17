// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// MoE tables over zero-copy expert blobs, and the uniform-rate MoE pipeline cache (function-constant
// specialized decode GEMV / grouped MMA / grouped tensor kernels).
#include "ftq_metal_internal.hpp"

using namespace ftq_metal_internal;

namespace {
ftq_status specialize_moe(ftq_metal_ctx *c, uint16_t nc, uint16_t fb, uint32_t lutEntries, bool use_clut,
                          Pipeline *out_gemv, Pipeline *out_gemv_norot,
                          Pipeline *out_gemv_norot_r4_s4, Pipeline *out_gemv_norot_r4_s8,
                          Pipeline *out_mma, Pipeline *out_tensor,
                          Pipeline *out_w8a8_tensor) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = lutEntries == 1024u ? 21u : 22u, mask = lutEntries - 1u;
    bool var = false;
    uint32_t tiles = 0u;
    NSNumber *key = @((uint64_t(use_clut ? 1u : 0u) << 28) | (uint64_t(lutEntries) << 12) | (uint64_t(nc) << 4) | fb);
    NSArray *pipelines = c->moeCache[key];
    if (!pipelines) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        Pipeline moe_gemv_uniform =
            pipeline(c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_clut" : @"moe_gemv_f32_uniform", v);
        Pipeline moe_gemv_uniform_norot = pipeline(
            c, c->libraryFast, use_clut ? @"moe_gemv_f32_uniform_norot_clut" : @"moe_gemv_f32_uniform_norot", v);
        Pipeline moe_gemv_norot_r4_s4 = use_clut
                                            ? nil
                                            : pipeline(c, c->libraryFast, @"moe_gemv_f32_uniform_norot_r4_s4", v);
        Pipeline moe_gemv_norot_r4_s8 = use_clut
                                            ? nil
                                            : pipeline(c, c->libraryFast, @"moe_gemv_f32_uniform_norot_r4_s8", v);
        if (moe_gemv_norot_r4_s4 && moe_gemv_norot_r4_s4.maxTotalThreadsPerThreadgroup < 128)
            moe_gemv_norot_r4_s4 = nil;
        if (moe_gemv_norot_r4_s8 && moe_gemv_norot_r4_s8.maxTotalThreadsPerThreadgroup < 256)
            moe_gemv_norot_r4_s8 = nil;
        Pipeline moe_mma_uniform  = pipeline(c, c->libraryFast, @"moe_grouped_f16_mma_uniform", v);
        Pipeline moe_tensor_uniform = (c->hasTensor && c->libraryTensor)
                                          ? pipeline(c, c->libraryTensor, @"moe_grouped_f16_tensor_uniform", v)
                                          : nil;
        if (moe_tensor_uniform && (moe_tensor_uniform.threadExecutionWidth != 32 || moe_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_tensor_uniform = nil;
        Pipeline moe_w8a8_tensor_uniform = (c->hasTensor && c->libraryTensor)
                                               ? pipeline(c, c->libraryTensor, @"moe_grouped_w8a8_tensor_uniform", v)
                                               : nil;
        if (moe_w8a8_tensor_uniform && (moe_w8a8_tensor_uniform.threadExecutionWidth != 32 || moe_w8a8_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_w8a8_tensor_uniform = nil;
        if (!moe_gemv_uniform || !moe_gemv_uniform_norot || !moe_mma_uniform) return FTQ_ERROR_BACKEND;
        if (moe_gemv_uniform.threadExecutionWidth != 32 || moe_gemv_uniform.maxTotalThreadsPerThreadgroup < 128 ||
            moe_gemv_uniform_norot.threadExecutionWidth != 32 || moe_gemv_uniform_norot.maxTotalThreadsPerThreadgroup < 128 ||
            moe_mma_uniform.threadExecutionWidth != 32 || moe_mma_uniform.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_ERROR_UNSUPPORTED;
        pipelines = @[ moe_gemv_uniform, moe_mma_uniform, (moe_tensor_uniform ? (id)moe_tensor_uniform : (id)[NSNull null]),
                       moe_gemv_uniform_norot, (moe_w8a8_tensor_uniform ? (id)moe_w8a8_tensor_uniform : (id)[NSNull null]),
                       (moe_gemv_norot_r4_s4 ? (id)moe_gemv_norot_r4_s4 : (id)[NSNull null]),
                       (moe_gemv_norot_r4_s8 ? (id)moe_gemv_norot_r4_s8 : (id)[NSNull null]) ];
        c->moeCache[key] = pipelines;
    }
    *out_gemv = pipelines[0];
    *out_mma  = pipelines[1];
    *out_tensor = (pipelines[2] != [NSNull null]) ? pipelines[2] : nil;
    *out_gemv_norot = pipelines[3];
    *out_w8a8_tensor = (pipelines[4] != [NSNull null]) ? pipelines[4] : nil;
    *out_gemv_norot_r4_s4 = (pipelines[5] != [NSNull null]) ? pipelines[5] : nil;
    *out_gemv_norot_r4_s8 = (pipelines[6] != [NSNull null]) ? pipelines[6] : nil;
    return FTQ_OK;
}
} // namespace

ftq_status ftq_metal_moe_table_from_blob_buffer(
    ftq_metal_ctx *c, uint32_t n_slots, const uint8_t *host_headers64,
    void *mtl_buf, size_t base_byte_offset, uint64_t blob_stride_bytes,
    ftq_metal_moe_table **out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!c || n_slots == 0u || !host_headers64 || !mtl_buf) return FTQ_ERROR_INVALID_ARG;
    if ((base_byte_offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_ERROR_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared) return FTQ_ERROR_UNSUPPORTED;
        const uint8_t *base_ptr = static_cast<const uint8_t *>(buf.contents);
        if (!base_ptr) return FTQ_ERROR_UNSUPPORTED;
        if (base_byte_offset > buf.length) return FTQ_ERROR_BUFFER_TOO_SMALL;

        std::unique_ptr<ftq_metal_moe_table> tbl(new (std::nothrow) ftq_metal_moe_table{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = n_slots;
        tbl->blob_buf = buf;

        std::vector<MetalMoeSlot> h_slots(n_slots);
        std::vector<TileRowRate> h_rates;
        std::vector<float> h_scales;
        std::vector<float> h_luts;
        std::vector<uint32_t> h_luts_h2;
        std::vector<uint16_t> h_luts_i8;
        struct BuiltinLutKey {
            uint8_t kind;
            uint16_t id;
            uint16_t version;
            uint64_t off_elems;
            uint64_t i8_off_elems;
        };
        std::vector<BuiltinLutKey> builtin_luts;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        struct OvfProbeSlot {
            uint32_t slot;
            uint32_t ovf_rows;
            uint32_t ovf_cols;
        };
        std::vector<OvfProbeSlot> ovf_slots;
#endif
        uint64_t running_off = 0ull;
        bool uniform_rate = true;
        bool has_custom_lut = false;
        bool all_fp16_mma_safe = true;
        bool all_w8a8_eligible = true;
        bool shared_rot_in = (n_slots > 0u);
        bool shared_rot_out = (n_slots > 0u);
        uint64_t shared_sin_off = 0ull;
        uint64_t shared_sout_off = 0ull;
        uint64_t shared_sin_bytes = 0ull;
        uint64_t shared_sout_bytes = 0ull;
        uint16_t u_nc = 0u, u_fb = 0u;
        uint32_t u_lut_entries = 0u;

        for (uint32_t e = 0u; e < n_slots; ++e) {
            ftq_blob_layout lay{};
            ftq_status st = ftq_internal::parse_blob_header_bounded(
                host_headers64 + size_t(e) * 64u, blob_stride_bytes, &lay);
            if (st != FTQ_OK) return st;

            uint64_t rel_off = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
                rel_off = uint64_t(e) * blob_stride_bytes;
            } else {
                rel_off = running_off;
                if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_ERROR_BAD_SHAPE;
                running_off += lay.blob_bytes;
            }
            if (rel_off > UINT64_MAX - base_byte_offset) return FTQ_ERROR_BUFFER_TOO_SMALL;
            const uint64_t end_base = base_byte_offset + rel_off;
            if (end_base > buf.length || lay.blob_bytes > buf.length - end_base) {
                return FTQ_ERROR_BUFFER_TOO_SMALL;
            }
            const size_t blob_off = size_t(base_byte_offset + rel_off);
            if ((blob_off & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;

            const uint8_t *bp = base_ptr + blob_off;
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
            if (st != FTQ_OK) return st;
            if ((tv.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;

            if (e == 0u) {
                tbl->rows = tv.fmt.rows;
                tbl->cols = tv.fmt.cols;
            } else if (tv.fmt.rows != tbl->rows || tv.fmt.cols != tbl->cols) {
                return FTQ_ERROR_BAD_SHAPE;
            }
            const uint32_t pr = ftq_internal::padded_rows_for(tv.fmt);
            const uint32_t pc = ftq_internal::padded_cols_for(tv.fmt);
            if (pr < tv.fmt.rows || pc < tv.fmt.cols) return FTQ_ERROR_BAD_SHAPE;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (tv.fmt.flags & FTQ_FLAG_ROT_IN_128) tbl->has_rot_in = true;
            if (tv.fmt.flags & FTQ_FLAG_ROT_OUT_128) tbl->has_rot_out = true;
            if (lay.signs_in_bytes == 0ull || (tv.fmt.flags & FTQ_FLAG_ROT_IN_128) == 0u) {
                shared_rot_in = false;
            } else if (e == 0u) {
                shared_sin_off = uint64_t(blob_off + size_t(lay.signs_in_offset));
                shared_sin_bytes = lay.signs_in_bytes;
            } else if (shared_rot_in) {
                if (lay.signs_in_bytes != shared_sin_bytes ||
                    std::memcmp(bp + lay.signs_in_offset, base_ptr + shared_sin_off, size_t(shared_sin_bytes)) != 0) {
                    shared_rot_in = false;
                }
            }
            if (lay.signs_out_bytes == 0ull || (tv.fmt.flags & FTQ_FLAG_ROT_OUT_128) == 0u) {
                shared_rot_out = false;
            } else if (e == 0u) {
                shared_sout_off = uint64_t(blob_off + size_t(lay.signs_out_offset));
                shared_sout_bytes = lay.signs_out_bytes;
            } else if (shared_rot_out) {
                if (lay.signs_out_bytes != shared_sout_bytes ||
                    std::memcmp(bp + lay.signs_out_offset, base_ptr + shared_sout_off, size_t(shared_sout_bytes)) != 0) {
                    shared_rot_out = false;
                }
            }

            const size_t scales_off_elems = h_scales.size();
            h_scales.resize(scales_off_elems + size_t(pr));
            for (uint32_t r = 0u; r < pr; ++r) {
                float sv = ftq_internal::load_row_scale(&tv, r);
                if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
                h_scales[scales_off_elems + r] = sv;
            }

            const bool var = (tv.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u;
            const size_t row_rates_off_elems = h_rates.size();
            const uint32_t nr = pr / 16u;
            h_rates.resize(row_rates_off_elems + size_t(nr));
            ftq_rate_spec spec{};
            if (!var) ftq_rate_info(tv.fmt.rate_q3, &spec);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
                tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
            bool slot_may_ovf = false;
#endif
            bool slot_w8a8_eligible = ftq_internal::is_lut_int8(tv.fmt.lut_kind);
            uint64_t packed_payload = 0ull;
            for (uint32_t i = 0u; i < nr; ++i) {
                ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
                float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
                if (!std::isfinite(delta) || delta < 0.0f) return FTQ_ERROR_CORRUPT;
                float eff_delta = delta > 0.0f ? delta : spec.default_delta;
                if (slot_w8a8_eligible) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                    auto cls = ftq_internal::classify_tile_row_i8_grid(
                        tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
                    if (cls == ftq_internal::I8GridClass::off_grid) {
                        slot_w8a8_eligible = false;
                    } else if (cls == ftq_internal::I8GridClass::grid_may_overflow) {
                        slot_may_ovf = true;
                    }
#else
                    if (!ftq_internal::is_tile_row_i8_grid_eligible(
                            tv.fmt.lut_kind, spec.fine_bits, eff_delta)) {
                        slot_w8a8_eligible = false;
                    }
#endif
                }
                h_rates[row_rates_off_elems + i] = {packed_payload / 4ull, eff_delta, spec.nc, spec.fine_bits};
                packed_payload += uint64_t(pc / 16u) * spec.tile_bytes;
            }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
            if (slot_w8a8_eligible && slot_may_ovf) {
                ovf_slots.push_back({e, lay.signs_out_bytes ? pr : lay.fmt.rows, lay.signs_in_bytes ? pc : lay.fmt.cols});
            }
#endif

            uint64_t lut_off_elems = 0ull;
            uint64_t lut_i8_off_elems = 0ull;
            ftq_internal::PairLutF32 lut{};
            ftq_internal::resolve_lut_f32(&tv, lut);
            if (!check_fp16_mma_safe(lut, &h_rates[row_rates_off_elems], nr)) {
                all_fp16_mma_safe = false;
            }
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
            uint32_t lut_h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &lut_h2_entries);
            const bool custom_lut = (tv.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;
            if (custom_lut) has_custom_lut = true;
            bool found_builtin = false;
            if (!custom_lut) {
                for (const BuiltinLutKey &bk : builtin_luts) {
                    if (bk.kind == tv.fmt.lut_kind && bk.id == tv.fmt.lut_id && bk.version == tv.fmt.lut_version) {
                        lut_off_elems = bk.off_elems;
                        lut_i8_off_elems = bk.i8_off_elems;
                        found_builtin = true;
                        break;
                    }
                }
            }
            if (!found_builtin) {
                lut_off_elems = uint64_t(h_luts.size() / 2u);
                if (ftq_internal::is_lut_int8(tv.fmt.lut_kind)) {
                    uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
                    uint32_t lut_i8_entries = 0u;
                    if (!resolve_lut_i8_u16(tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version,
                                            tv.lut, lut_i8, &lut_i8_entries)) {
                        return FTQ_ERROR_UNSUPPORTED;
                    }
                    lut_i8_off_elems = uint64_t(h_luts_i8.size());
                    h_luts_i8.insert(h_luts_i8.end(), lut_i8, lut_i8 + lut_i8_entries);
                }
                if (!custom_lut) {
                    builtin_luts.push_back(
                        {tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, lut_off_elems, lut_i8_off_elems});
                }
                const size_t old_sz = h_luts.size();
                h_luts.resize(old_sz + size_t(lut.entries) * 2u);
                for (uint32_t i = 0u; i < lut.entries; ++i) {
                    h_luts[old_sz + 2u * i] = lut.a[i];
                    h_luts[old_sz + 2u * i + 1u] = lut.b[i];
                }
                const size_t old_h2 = h_luts_h2.size();
                h_luts_h2.resize(old_h2 + size_t(lut_h2_entries));
                for (uint32_t i = 0u; i < lut_h2_entries; ++i) {
                    h_luts_h2[old_h2 + i] = lut_h2[i];
                }
            }
            all_w8a8_eligible = all_w8a8_eligible && slot_w8a8_eligible;

            if (var) {
                uniform_rate = false;
            } else if (e == 0u) {
                u_nc = spec.nc;
                u_fb = spec.fine_bits;
                u_lut_entries = lut.entries;
            } else if (spec.nc != u_nc || spec.fine_bits != u_fb || lut.entries != u_lut_entries) {
                uniform_rate = false;
            }

            MetalMoeSlot sl{};
            sl.payload_off_words = uint64_t(blob_off + size_t(lay.payload_offset)) / 4ull;
            sl.scales_off_elems = uint64_t(scales_off_elems);
            sl.row_rates_off_elems = uint64_t(row_rates_off_elems);
            sl.lut_off_elems = lut_off_elems;
            sl.lut_half2_off_elems = lut_off_elems;
            sl.lut_i8_off_elems = lut_i8_off_elems;
            sl.signs_in_off_bytes = lay.signs_in_bytes ? uint64_t(blob_off + size_t(lay.signs_in_offset)) : 0ull;
            sl.signs_out_off_bytes = lay.signs_out_bytes ? uint64_t(blob_off + size_t(lay.signs_out_offset)) : 0ull;
            sl.pr = pr;
            sl.pc = pc;
            sl.flags = tv.fmt.flags & FTQ_FLAG_ROT_BOTH_128;
            sl.lut_shift = (lut.entries == 1024u) ? 21u : 22u;
            sl.lut_mask = lut.entries - 1u;
            sl.nc = var ? 0u : spec.nc;
            sl.fine_bits = var ? 0u : spec.fine_bits;
            sl.is_var = var ? 1u : 0u;
            sl.valid = 1u;
            h_slots[e] = sl;
        }

        tbl->uniform_rate = uniform_rate;
        if (!has_custom_lut && builtin_luts.size() == 1u) {
            tbl->single_builtin_lut = true;
            tbl->builtin_lut_kind = builtin_luts[0].kind;
            tbl->builtin_lut_id = builtin_luts[0].id;
            tbl->builtin_lut_version = builtin_luts[0].version;
        }
        tbl->all_fp16_mma_safe = all_fp16_mma_safe;
        tbl->shared_rot_in = shared_rot_in;
        tbl->shared_rot_out = shared_rot_out;
        tbl->shared_signs_in_off = shared_rot_in ? shared_sin_off : 0ull;
        tbl->shared_signs_out_off = shared_rot_out ? shared_sout_off : 0ull;
        if (uniform_rate) {
            tbl->u_nc = u_nc;
            tbl->u_fb = u_fb;
            tbl->u_lut_entries = u_lut_entries;
            const bool use_clut = (u_nc < 32u || u_fb <= 4u) &&
                                  (h_luts_h2.size() * sizeof(uint32_t) <= 65536u);
            Pipeline gemv_u = nil, gemv_u_norot = nil, gemv_u_norot_r4_s4 = nil, gemv_u_norot_r4_s8 = nil,
                     mma_u = nil, tensor_u = nil, w8a8_tensor_u = nil;
            ftq_status sp_st = specialize_moe(c, u_nc, u_fb, u_lut_entries, use_clut, &gemv_u, &gemv_u_norot,
                                              &gemv_u_norot_r4_s4, &gemv_u_norot_r4_s8, &mma_u,
                                              &tensor_u, &w8a8_tensor_u);
            if (sp_st != FTQ_OK) return sp_st;
            tbl->moe_gemv_uniform = gemv_u;
            tbl->moe_gemv_uniform_norot = gemv_u_norot;
            tbl->moe_gemv_uniform_norot_r4_s4 = gemv_u_norot_r4_s4;
            tbl->moe_gemv_uniform_norot_r4_s8 = gemv_u_norot_r4_s8;
            tbl->moe_grouped_mma_uniform = mma_u;
            tbl->moe_grouped_tensor_uniform = tensor_u;
            tbl->moe_grouped_w8a8_tensor_uniform = w8a8_tensor_u;
        }

        tbl->slots_buf = allocate(c, h_slots.size() * sizeof(MetalMoeSlot), h_slots.data());
        tbl->row_rates_pool = allocate(c, h_rates.size() * sizeof(TileRowRate), h_rates.data());
        tbl->scales_pool = allocate(c, h_scales.size() * sizeof(float), h_scales.data());
        tbl->lut_pool = allocate(c, h_luts.size() * sizeof(float), h_luts.data());
        tbl->lut_half2_pool = allocate(c, h_luts_h2.size() * sizeof(uint32_t), h_luts_h2.data());
        if (!h_luts_i8.empty()) {
            tbl->lut_i8_pool = allocate(c, h_luts_i8.size() * sizeof(uint16_t), h_luts_i8.data());
            if (!tbl->lut_i8_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        tbl->all_w8a8_eligible = all_w8a8_eligible && (tbl->lut_i8_pool != nil);
        if (!tbl->slots_buf || !tbl->row_rates_pool || !tbl->scales_pool ||
            !tbl->lut_pool || !tbl->lut_half2_pool) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        if (tbl->all_w8a8_eligible && !ovf_slots.empty()) {
            Buffer ovf_buf = allocate(c, ovf_slots.size() * sizeof(uint32_t));
            if (!ovf_buf) return FTQ_ERROR_OUT_OF_MEMORY;
            std::memset(ovf_buf.contents, 0, ovf_slots.size() * sizeof(uint32_t));
            Command cmd = [c->queue commandBuffer];
            Encoder enc = [cmd computeCommandEncoder];
            if (!cmd || !enc) return FTQ_ERROR_BACKEND;
            [enc setComputePipelineState:c->checkI8ActualOverflow];
            bool any_dispatched = false;
            for (size_t k = 0u; k < ovf_slots.size(); ++k) {
                const OvfProbeSlot &ps = ovf_slots[k];
                const MetalMoeSlot &sl = h_slots[ps.slot];
                const uint32_t ovf_tr = (ps.ovf_rows + 15u) / 16u;
                if (ovf_tr == 0u || ps.ovf_cols == 0u) continue;
                const uint32_t cfg[4] = {ps.ovf_rows, ps.ovf_cols, sl.lut_shift, sl.lut_mask};
                [enc setBuffer:tbl->blob_buf offset:size_t(sl.payload_off_words) * 4u atIndex:0];
                [enc setBuffer:tbl->row_rates_pool offset:size_t(sl.row_rates_off_elems) * sizeof(TileRowRate) atIndex:1];
                [enc setBuffer:tbl->lut_i8_pool offset:size_t(sl.lut_i8_off_elems) * sizeof(uint16_t) atIndex:2];
                [enc setBuffer:ovf_buf offset:k * sizeof(uint32_t) atIndex:3];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(ovf_tr, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                any_dispatched = true;
            }
            [enc endEncoding];
            if (any_dispatched) {
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) return FTQ_ERROR_BACKEND;
                const auto *flags = static_cast<const uint32_t *>(ovf_buf.contents);
                for (size_t k = 0u; k < ovf_slots.size(); ++k) {
                    if (flags[k] != 0u) {
                        tbl->all_w8a8_eligible = false;
                        break;
                    }
                }
            }
        }
#endif

        *out_table = tbl.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_moe_table_create_dynamic(
    ftq_metal_ctx *c, const ftq_moe_class_desc *weight_class,
    uint32_t max_slots, void *mtl_buf, ftq_metal_moe_table **out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!c || !weight_class || max_slots == 0u || !mtl_buf) return FTQ_ERROR_INVALID_ARG;
    if (weight_class->struct_size < sizeof(ftq_moe_class_desc) || weight_class->struct_size > 4096u) {
        return FTQ_ERROR_ABI_MISMATCH;
    }
    const uint8_t *raw_cls = reinterpret_cast<const uint8_t *>(weight_class);
    for (uint32_t i = sizeof(ftq_moe_class_desc); i < weight_class->struct_size; ++i) {
        if (raw_cls[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    if (weight_class->reserved[0] != 0u || weight_class->reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (weight_class->rows == 0u || weight_class->cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    if (weight_class->flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (weight_class->scale_kind != FTQ_SCALE_FP16 && weight_class->scale_kind != FTQ_SCALE_FP32) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (weight_class->lut_id != FTQ_LUT_ID_GAUSS_FIB || weight_class->lut_version != FTQ_LUT_VER_V1) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    const void *raw_lut = ftq_builtin_lut_resolve(weight_class->lut_kind, weight_class->lut_id, weight_class->lut_version);
    if (!raw_lut) return FTQ_ERROR_UNSUPPORTED;
    ftq_rate_spec spec{};
    ftq_status st = ftq_rate_info(weight_class->rate_q3, &spec);
    if (st != FTQ_OK) return st;

    ftq_format fmt{};
    ftq_format_init(&fmt, weight_class->rows, weight_class->cols, weight_class->rate_q3);
    fmt.flags = 0u;
    fmt.lut_kind = weight_class->lut_kind;
    fmt.scale_kind = weight_class->scale_kind;
    fmt.lut_id = weight_class->lut_id;
    fmt.lut_version = weight_class->lut_version;
    const uint32_t pr = ftq_internal::padded_rows_for(fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t nr = pr / 16u;

    size_t total_scales_elems = 0u, total_rates_elems = 0u, total_slots_elems = 0u;
    if (!ftq_internal::safe_mul_size(size_t(max_slots), size_t(pr), &total_scales_elems) ||
        !ftq_internal::safe_mul_size(size_t(max_slots), size_t(nr), &total_rates_elems) ||
        !ftq_internal::safe_mul_size(size_t(max_slots), sizeof(MetalMoeSlot), &total_slots_elems)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_ERROR_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared || !buf.contents) return FTQ_ERROR_UNSUPPORTED;

        std::unique_ptr<ftq_metal_moe_table> tbl(new (std::nothrow) ftq_metal_moe_table{});
        if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = max_slots;
        tbl->rows = weight_class->rows;
        tbl->cols = weight_class->cols;
        tbl->pr_max = pr;
        tbl->pc_max = pc;
        tbl->has_rot_in = false;
        tbl->has_rot_out = false;
        tbl->shared_rot_in = false;
        tbl->shared_rot_out = false;
        tbl->uniform_rate = true;
        tbl->single_builtin_lut = true;
        tbl->is_dynamic = true;
        tbl->builtin_lut_kind = weight_class->lut_kind;
        tbl->builtin_lut_id = weight_class->lut_id;
        tbl->builtin_lut_version = weight_class->lut_version;
        tbl->u_nc = spec.nc;
        tbl->u_fb = spec.fine_bits;
        tbl->n_row_rates_per_slot = nr;
        tbl->weight_class = *weight_class;
        tbl->weight_class.struct_size = (uint32_t)sizeof(ftq_moe_class_desc);
        tbl->blob_buf = buf;

        ftq_internal::PairLutF32 lut{};
        ftq_internal::resolve_lut_f32_from_raw(weight_class->lut_kind, raw_lut, lut);
        tbl->u_lut_entries = lut.entries;

        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        uint32_t lut_h2_entries = 0u;
        ftq_internal::resolve_lut_half2_u32(weight_class->lut_kind, raw_lut, lut_h2, &lut_h2_entries);

        size_t total_rates_bytes = 0u, total_scales_bytes = 0u;
        if (!ftq_internal::safe_mul_size(total_rates_elems, sizeof(TileRowRate), &total_rates_bytes) ||
            !ftq_internal::safe_mul_size(total_scales_elems, sizeof(float), &total_scales_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        const uint32_t lut_shift = (lut.entries == 1024u) ? 21u : 22u;
        const uint32_t lut_mask = lut.entries - 1u;

        tbl->slots_buf = allocate(c, total_slots_elems);
        tbl->row_rates_pool = allocate(c, total_rates_bytes);
        tbl->scales_pool = allocate(c, total_scales_bytes);
        tbl->lut_pool = allocate(c, size_t(lut.entries) * 2u * sizeof(float), lut.ab);
        tbl->lut_half2_pool = allocate(c, size_t(lut_h2_entries) * sizeof(uint32_t), lut_h2);
        if (!tbl->slots_buf || !tbl->slots_buf.contents ||
            !tbl->row_rates_pool || !tbl->row_rates_pool.contents ||
            !tbl->scales_pool || !tbl->scales_pool.contents ||
            !tbl->lut_pool || !tbl->lut_half2_pool) {
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        std::memset(tbl->scales_pool.contents, 0, total_scales_bytes);

        auto *rates_dst = static_cast<TileRowRate *>(tbl->row_rates_pool.contents);
        uint64_t packed_payload = 0ull;
        for (uint32_t i = 0u; i < nr; ++i) {
            rates_dst[i] = {packed_payload / 4ull, spec.default_delta, spec.nc, spec.fine_bits};
            packed_payload += uint64_t(pc / 16u) * spec.tile_bytes;
        }
        for (uint32_t s = 1u; s < max_slots; ++s) {
            std::memcpy(rates_dst + size_t(s) * nr, rates_dst, size_t(nr) * sizeof(TileRowRate));
        }

        tbl->all_fp16_mma_safe = check_fp16_mma_safe(lut, rates_dst, nr);
        tbl->all_w8a8_eligible = (spec.fine_bits == 0u) && ftq_internal::is_lut_int8(weight_class->lut_kind);

        auto *slots_dst = static_cast<MetalMoeSlot *>(tbl->slots_buf.contents);
        for (uint32_t s = 0u; s < max_slots; ++s) {
            MetalMoeSlot &sl = slots_dst[s];
            sl = MetalMoeSlot{};
            sl.scales_off_elems = uint64_t(s) * uint64_t(pr);
            sl.row_rates_off_elems = uint64_t(s) * uint64_t(nr);
            sl.pr = pr;
            sl.pc = pc;
            sl.lut_shift = lut_shift;
            sl.lut_mask = lut_mask;
            sl.nc = spec.nc;
            sl.fine_bits = spec.fine_bits;
        }

        const bool use_clut = (spec.nc < 32u || spec.fine_bits <= 4u) &&
                              (size_t(lut_h2_entries) * sizeof(uint32_t) <= 65536u);
        Pipeline gemv_u = nil, gemv_u_norot = nil, gemv_u_norot_r4_s4 = nil, gemv_u_norot_r4_s8 = nil,
                 mma_u = nil, tensor_u = nil, w8a8_tensor_u = nil;
        st = specialize_moe(c, spec.nc, spec.fine_bits, lut.entries, use_clut, &gemv_u, &gemv_u_norot,
                            &gemv_u_norot_r4_s4, &gemv_u_norot_r4_s8, &mma_u,
                            &tensor_u, &w8a8_tensor_u);
        if (st != FTQ_OK) return st;
        tbl->moe_gemv_uniform = gemv_u;
        tbl->moe_gemv_uniform_norot = gemv_u_norot;
        tbl->moe_gemv_uniform_norot_r4_s4 = gemv_u_norot_r4_s4;
        tbl->moe_gemv_uniform_norot_r4_s8 = gemv_u_norot_r4_s8;
        tbl->moe_grouped_mma_uniform = mma_u;
        tbl->moe_grouped_tensor_uniform = tensor_u;
        tbl->moe_grouped_w8a8_tensor_uniform = w8a8_tensor_u;

        if (ftq_internal::is_lut_int8(weight_class->lut_kind)) {
            uint16_t lut_i8[FTQ_LUT_MAX_ENTRIES];
            uint32_t lut_i8_entries = 0u;
            if (!resolve_lut_i8_u16(weight_class->lut_kind, weight_class->lut_id, weight_class->lut_version,
                                    raw_lut, lut_i8, &lut_i8_entries)) {
                return FTQ_ERROR_UNSUPPORTED;
            }
            tbl->lut_i8_pool = allocate(c, size_t(lut_i8_entries) * sizeof(uint16_t), lut_i8);
            if (!tbl->lut_i8_pool) return FTQ_ERROR_OUT_OF_MEMORY;
        }
        tbl->all_w8a8_eligible = tbl->all_w8a8_eligible && (tbl->lut_i8_pool != nil);

        *out_table = tbl.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_moe_table_update_slot(
    ftq_metal_moe_table *tbl, uint32_t slot,
    const uint8_t hdr64[64], size_t byte_offset, uint64_t max_blob_bytes) {
    if (!tbl || !tbl->is_dynamic || slot >= tbl->max_slots) return FTQ_ERROR_INVALID_ARG;
    auto *slots = static_cast<MetalMoeSlot *>(tbl->slots_buf.contents);
    if (!slots) return FTQ_ERROR_BACKEND;

    if (hdr64 == nullptr) {
        slots[slot].valid = 0u;
        return FTQ_OK;
    }

    if ((byte_offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (byte_offset > tbl->blob_buf.length) return FTQ_ERROR_BUFFER_TOO_SMALL;
    const uint64_t avail = uint64_t(tbl->blob_buf.length - byte_offset);
    const uint64_t bound = (max_blob_bytes == 0ull) ? avail : std::min<uint64_t>(avail, max_blob_bytes);

    ftq_blob_layout lay{};
    ftq_status st = ftq_blob_parse_header_bounded(hdr64, bound, &lay);
    if (st != FTQ_OK) return st;

    const ftq_moe_class_desc &wc = tbl->weight_class;
    if (lay.fmt.rows != wc.rows || lay.fmt.cols != wc.cols || lay.fmt.flags != wc.flags ||
        lay.fmt.rate_q3 != wc.rate_q3 || lay.fmt.lut_kind != wc.lut_kind ||
        lay.fmt.scale_kind != wc.scale_kind || lay.fmt.lut_id != wc.lut_id ||
        lay.fmt.lut_version != wc.lut_version) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    const uint32_t pr = tbl->pr_max;
    const uint32_t nr = tbl->n_row_rates_per_slot;
    const float eff_delta = (lay.fmt.fine_delta > 0.0f) ? lay.fmt.fine_delta : 0.0f;
    ftq_rate_spec spec{};
    ftq_rate_info(wc.rate_q3, &spec);
    const float resolved_delta = (eff_delta > 0.0f) ? eff_delta : spec.default_delta;
    if (tbl->all_fp16_mma_safe && spec.fine_bits > 0u && resolved_delta != spec.default_delta) {
        const void *raw_lut = ftq_builtin_lut_resolve(wc.lut_kind, wc.lut_id, wc.lut_version);
        ftq_internal::PairLutF32 lut{};
        ftq_internal::resolve_lut_f32_from_raw(wc.lut_kind, raw_lut, lut);
        TileRowRate chk{0ull, resolved_delta, spec.nc, spec.fine_bits};
        if (!check_fp16_mma_safe(lut, &chk, 1u)) return FTQ_ERROR_UNSUPPORTED;
    }

    const auto *base_ptr = static_cast<const uint8_t *>(tbl->blob_buf.contents);
    const uint8_t *scales_src = base_ptr + byte_offset + size_t(lay.scales_offset);

    /* Validate all scales upfront so any corrupt error leaves existing slot state untouched. */
    if (wc.scale_kind == FTQ_SCALE_FP32) {
        for (uint32_t r = 0u; r < pr; ++r) {
            float sv = 0.0f;
            std::memcpy(&sv, scales_src + size_t(r) * sizeof(float), sizeof(float));
            if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
        }
    } else {
        for (uint32_t r = 0u; r < pr; ++r) {
            uint16_t hv = 0u;
            std::memcpy(&hv, scales_src + size_t(r) * sizeof(uint16_t), sizeof(uint16_t));
            float sv = ftq_internal::fp16_to_fp32(hv);
            if (!std::isfinite(sv) || sv < 0.0f) return FTQ_ERROR_CORRUPT;
        }
    }

    slots[slot].valid = 0u;

    float *scales_dst = static_cast<float *>(tbl->scales_pool.contents) + size_t(slot) * size_t(pr);
    if (wc.scale_kind == FTQ_SCALE_FP32) {
        for (uint32_t r = 0u; r < pr; ++r) {
            float sv = 0.0f;
            std::memcpy(&sv, scales_src + size_t(r) * sizeof(float), sizeof(float));
            scales_dst[r] = sv;
        }
    } else {
        for (uint32_t r = 0u; r < pr; ++r) {
            uint16_t hv = 0u;
            std::memcpy(&hv, scales_src + size_t(r) * sizeof(uint16_t), sizeof(uint16_t));
            scales_dst[r] = ftq_internal::fp16_to_fp32(hv);
        }
    }

    TileRowRate *rates_dst = static_cast<TileRowRate *>(tbl->row_rates_pool.contents) + size_t(slot) * size_t(nr);
    if (rates_dst[0].fine_delta != resolved_delta) {
        for (uint32_t i = 0u; i < nr; ++i) rates_dst[i].fine_delta = resolved_delta;
    }

    slots[slot].payload_off_words = uint64_t(byte_offset + size_t(lay.payload_offset)) / 4ull;
    slots[slot].valid = 1u;
    return FTQ_OK;
}

void ftq_metal_moe_table_destroy(ftq_metal_moe_table *tbl) { delete tbl; }
int ftq_metal_moe_table_is_w8a8_eligible(const ftq_metal_moe_table *tbl) {
    return (tbl && tbl->all_w8a8_eligible) ? 1 : 0;
}

int ftq_metal_moe_table_has_shared_rot_in(const ftq_metal_moe_table *tbl) {
    return (tbl && tbl->shared_rot_in) ? 1 : 0;
}

int ftq_metal_moe_table_has_shared_rot_out(const ftq_metal_moe_table *tbl) {
    return (tbl && tbl->shared_rot_out) ? 1 : 0;
}

ftq_status ftq_metal_moe_table_shared_signs_in(const ftq_metal_moe_table *tbl,
                                               void **out_mtl_buf, size_t *out_byte_offset) {
    if (!tbl || !out_mtl_buf || !out_byte_offset) return FTQ_ERROR_INVALID_ARG;
    *out_mtl_buf = nullptr;
    *out_byte_offset = 0u;
    if (!tbl->shared_rot_in || !tbl->blob_buf) return FTQ_ERROR_UNSUPPORTED;
    *out_mtl_buf = (__bridge void *)tbl->blob_buf;
    *out_byte_offset = size_t(tbl->shared_signs_in_off);
    return FTQ_OK;
}

ftq_status ftq_metal_moe_table_shared_signs_out(const ftq_metal_moe_table *tbl,
                                                void **out_mtl_buf, size_t *out_byte_offset) {
    if (!tbl || !out_mtl_buf || !out_byte_offset) return FTQ_ERROR_INVALID_ARG;
    *out_mtl_buf = nullptr;
    *out_byte_offset = 0u;
    if (!tbl->shared_rot_out || !tbl->blob_buf) return FTQ_ERROR_UNSUPPORTED;
    *out_mtl_buf = (__bridge void *)tbl->blob_buf;
    *out_byte_offset = size_t(tbl->shared_signs_out_off);
    return FTQ_OK;
}
