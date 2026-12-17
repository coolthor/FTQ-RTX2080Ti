// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ftq_vulkan_internal;

namespace ftq_vulkan_internal {

ftq_status validate_vk_epilogue_header(const ftq_epilogue_desc *ep, bool is_moe) {
    if (!ep) return FTQ_ERROR_INVALID_ARG;
    if (ep->struct_size < 64u || ep->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const auto *raw = reinterpret_cast<const uint8_t *>(ep);
    for (uint32_t i = 64u; i < ep->struct_size; ++i) {
        if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t known_flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED |
                                 (is_moe ? 0u : FTQ_EPILOGUE_EXT_UP);
    if ((ep->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((ep->flags & FTQ_EPILOGUE_PACKED_SWAPPED) && !(ep->flags & FTQ_EPILOGUE_PACKED_GATE_UP)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((ep->flags & FTQ_EPILOGUE_EXT_UP) != 0u) {
        if ((ep->flags & (FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED)) != 0u ||
            ep->glu_op == FTQ_GLU_NONE || ep->bias_kind == FTQ_BIAS_NONE ||
            ep->gate_bias_kind != FTQ_BIAS_NONE) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }
    if (ep->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
    if (ep->glu_op == FTQ_GLU_SITU &&
        !(std::isfinite(ep->glu_alpha) && ep->glu_alpha > 0.0f &&
          std::isfinite(ep->glu_limit) && ep->glu_limit >= 0.0f)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (ep->bias_dtype != 0u && ep->bias_dtype != FTQ_ACT_DTYPE_FP32) return FTQ_ERROR_UNSUPPORTED;
    if (ep->bias_kind > FTQ_BIAS_EXPERT || ep->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
    if (!is_moe && (ep->bias_kind == FTQ_BIAS_EXPERT || ep->gate_bias_kind == FTQ_BIAS_EXPERT)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_vk_bias_spec(
    const ftq_vulkan_ctx *ctx, uint32_t kind, ftq_vulkan_buffer buf,
    uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint32_t n_tokens, uint32_t top_k, uint32_t n_expert_entries,
    bool is_moe, ResolvedVkBias *out) {
    (void)ctx;
    *out = ResolvedVkBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (buf.buffer != VK_NULL_HANDLE || buf.offset != 0u || buf.size != 0u ||
            row_stride != 0ull || tok_stride != 0ull) {
            return FTQ_ERROR_INVALID_ARG;
        }
        return FTQ_OK;
    }
    if (buf.buffer == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
    if ((buf.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    out->buf = buf;

    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_bytes = min_row_b;
        return (out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_row_b / sizeof(float)) > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->row_stride_bytes = eff_row_b;
    out->row_stride_elems = static_cast<uint32_t>(eff_row_b / sizeof(float));

    if (kind == FTQ_BIAS_EXPERT) {
        if (!is_moe) return FTQ_ERROR_UNSUPPORTED;
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        if (n_expert_entries > 1u && uint64_t(n_expert_entries - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_expert_entries > 1u ? uint64_t(n_expert_entries - 1u) * eff_row_b : 0ull) + min_row_b;
        return (out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }

    if (!is_moe) {
        if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->tok_stride_bytes = eff_row_b;
        out->tok_stride_elems = out->row_stride_elems;
        if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        out->span_bytes = (n_tokens > 1u ? uint64_t(n_tokens - 1u) * eff_row_b : 0ull) + min_row_b;
        return (out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
    }

    if (uint64_t(top_k) > UINT64_MAX / eff_row_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t min_tok_b = uint64_t(top_k) * eff_row_b;
    const uint64_t eff_tok_b = (tok_stride == 0ull) ? min_tok_b : tok_stride;
    if (eff_tok_b < min_tok_b) return FTQ_ERROR_INVALID_ARG;
    if ((eff_tok_b / sizeof(float)) > uint64_t(UINT32_MAX)) return FTQ_ERROR_BAD_SHAPE;
    out->tok_stride_bytes = eff_tok_b;
    out->tok_stride_elems = static_cast<uint32_t>(eff_tok_b / sizeof(float));
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    const uint64_t tail_b = uint64_t(top_k - 1u) * eff_row_b + min_row_b;
    if (n_tokens > 1u && uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_b) / eff_tok_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->span_bytes = uint64_t(n_tokens - 1u) * eff_tok_b + tail_b;
    return (out->span_bytes > buf.size) ? FTQ_ERROR_BUFFER_TOO_SMALL : FTQ_OK;
}

ftq_status encode_vk_copy_pad_2d(
    ftq_vulkan_encoder *enc, ftq_vulkan_buffer src, uint32_t src_stride_elems,
    ftq_vulkan_buffer dst, uint32_t dst_stride_elems,
    uint32_t copy_cols, uint32_t dst_cols, uint32_t n_rows, bool is_f16) {
    if (n_rows == 0u || dst_cols == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    const size_t elem_sz = is_f16 ? sizeof(uint16_t) : sizeof(float);
    uint64_t src_span = (n_rows > 1u ? uint64_t(n_rows - 1u) * src_stride_elems * elem_sz : 0ull) +
                        uint64_t(copy_cols) * elem_sz;
    uint64_t dst_span = (n_rows > 1u ? uint64_t(n_rows - 1u) * dst_stride_elems * elem_sz : 0ull) +
                        uint64_t(dst_cols) * elem_sz;
    SsboBinding b_src{}, b_dst{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, src, std::max<uint64_t>(src_span, elem_sz), elem_sz, &b_src));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, dst, dst_span, elem_sz, &b_dst));

    struct Push {
        uint32_t src_off_elems;
        uint32_t dst_off_elems;
        uint32_t src_stride_elems;
        uint32_t dst_stride_elems;
        uint32_t copy_cols;
        uint32_t dst_cols;
        uint32_t n_rows;
    } push{};
    push.src_off_elems = static_cast<uint32_t>(b_src.byte_delta / elem_sz);
    push.dst_off_elems = static_cast<uint32_t>(b_dst.byte_delta / elem_sz);
    push.src_stride_elems = src_stride_elems;
    push.dst_stride_elems = dst_stride_elems;
    push.copy_cols = copy_cols;
    push.dst_cols = dst_cols;
    push.n_rows = n_rows;

    VkDescriptorBufferInfo binds[2] = {b_src.info, b_dst.info};
    return encoder_bind_and_dispatch(
        enc, is_f16 ? ShaderId::CopyPad2DF16 : ShaderId::CopyPad2DF32, LayoutKind::Core8,
        nullptr, 0u, binds, 2u, &push, sizeof(push),
        (dst_cols + 255u) / 256u, n_rows, 1u);
}

ftq_status encode_vk_epilogue_dispatch(
    ftq_vulkan_encoder *enc, const ftq_epilogue_desc *ep,
    bool is_moe, uint32_t out_rows, uint32_t n_tokens, uint32_t top_k,
    uint32_t n_slots, uint32_t n_logical,
    ftq_vulkan_buffer y_up, uint32_t up_row_s, uint32_t up_tok_s,
    ftq_vulkan_buffer y_gate, uint32_t gate_row_s, uint32_t gate_tok_s,
    const ResolvedVkBias &bias, const ResolvedVkBias &gbias,
    ftq_vulkan_buffer ids, uint32_t ids_slot_s, uint32_t ids_tok_s,
    ftq_vulkan_buffer e2s, ftq_vulkan_buffer slot_meta,
    ftq_vulkan_buffer y_out, uint32_t out_row_s, uint32_t out_tok_s) {
    if (out_rows == 0u || n_tokens == 0u || (is_moe && top_k == 0u)) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;

    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };

    SsboBinding b_up{}, b_gate{}, b_bias{}, b_gbias{}, b_ids{}, b_e2s{}, b_smeta{}, b_out{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_up, y_up.size, 4u, &b_up));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(y_gate, y_gate.size, &b_gate));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(bias.buf, bias.span_bytes, &b_bias));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(gbias.buf, gbias.span_bytes, &b_gbias));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(ids, ids.size, &b_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, e2s.size, &b_e2s));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(slot_meta, slot_meta.size, &b_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_out, y_out.size, 4u, &b_out));

    struct Push {
        uint32_t up_off_elems;
        uint32_t gate_off_elems;
        uint32_t out_off_elems;
        uint32_t bias_off_elems;
        uint32_t gbias_off_elems;
        uint32_t ids_off_elems;
        uint32_t e2s_off_elems;
        uint32_t up_row_s;
        uint32_t up_tok_s;
        uint32_t gate_row_s;
        uint32_t gate_tok_s;
        uint32_t out_row_s;
        uint32_t out_tok_s;
        uint32_t bias_row_s;
        uint32_t bias_tok_s;
        uint32_t gbias_row_s;
        uint32_t gbias_tok_s;
        uint32_t ids_slot_s;
        uint32_t ids_tok_s;
        uint32_t out_rows;
        uint32_t n_tokens;
        uint32_t top_k;
        uint32_t glu_op;
        uint32_t ep_flags;
        uint32_t bias_kind;
        uint32_t gbias_kind;
        uint32_t n_slots;
        uint32_t n_logical;
        float    glu_alpha;
        float    glu_limit;
    } push{};
    static_assert(sizeof(push) <= 128u, "epilogue push constants <= 128 B");

    push.up_off_elems    = b_up.byte_delta / 4u;
    push.gate_off_elems  = b_gate.byte_delta / 4u;
    push.out_off_elems   = b_out.byte_delta / 4u;
    push.bias_off_elems  = b_bias.byte_delta / 4u;
    push.gbias_off_elems = b_gbias.byte_delta / 4u;
    push.ids_off_elems   = b_ids.byte_delta / 4u;
    push.e2s_off_elems   = b_e2s.byte_delta / 4u;
    push.up_row_s   = up_row_s;
    push.up_tok_s   = up_tok_s;
    push.gate_row_s = gate_row_s;
    push.gate_tok_s = gate_tok_s;
    push.out_row_s  = out_row_s;
    push.out_tok_s  = out_tok_s;
    push.bias_row_s = bias.row_stride_elems;
    push.bias_tok_s = bias.tok_stride_elems;
    push.gbias_row_s = gbias.row_stride_elems;
    push.gbias_tok_s = gbias.tok_stride_elems;
    push.ids_slot_s = ids_slot_s;
    push.ids_tok_s  = ids_tok_s;
    push.out_rows   = out_rows;
    push.n_tokens   = n_tokens;
    push.top_k      = is_moe ? top_k : 1u;
    push.glu_op     = ep->glu_op;
    push.ep_flags   = (ep->flags & 7u) | (is_moe ? 0x80000000u : 0u);
    push.bias_kind  = ep->bias_kind;
    push.gbias_kind = ep->gate_bias_kind;
    push.n_slots    = n_slots;
    push.n_logical  = n_logical;
    push.glu_alpha  = ep->glu_alpha;
    push.glu_limit  = ep->glu_limit;

    VkDescriptorBufferInfo binds[8] = {
        b_up.info, b_gate.info, b_bias.info, b_gbias.info,
        b_ids.info, b_e2s.info, b_smeta.info, b_out.info
    };
    const uint32_t entries = is_moe ? (n_tokens * top_k) : n_tokens;
    return encoder_bind_and_dispatch(
        enc, ShaderId::Epilogue, LayoutKind::Core8,
        nullptr, 0u, binds, 8u, &push, sizeof(push),
        (out_rows + 255u) / 256u, entries, 1u);
}

} // namespace ftq_vulkan_internal

namespace {

ftq_status dispatch_gemv_or_gemm_raw(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, uint32_t batch,
    ftq_vulkan_buffer x_eff, uint32_t x_stride_elems, uint32_t eff_cols,
    ftq_vulkan_buffer y_dst, uint32_t y_stride_elems, bool is_f16_io) {
    ftq_vulkan_ctx *ctx = enc->owner;
    SsboBinding b_blob{}, b_lut{}, b_x{}, b_y{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, w->blob_buf, w->blob_buf.size, 8u, &b_blob));
    if (w->is_custom_lut) {
        b_lut = b_blob;
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
            ctx->builtin_lut_buf.size, 4u, &b_lut));
    }
    const size_t elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x_eff, x_eff.size, elem_sz, &b_x));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_dst, y_dst.size, elem_sz, &b_y));

    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;
    const uint32_t rt_spec = w->is_row_tile ? 1u : 0u;
    const uint32_t nc_mode = (!w->is_var_rate && !w->is_row_tile && w->static_nc == 32u) ? 1u : 0u;
    const uint32_t fb_mode = (!w->is_var_rate && !w->is_row_tile && w->static_fb <= 2u) ? w->static_fb : 3u;
    const uint32_t shfl_x = (sg32 != 0u && ctx->info.vendor_id != 0x106Bu) ? 1u : 0u;
    const uint32_t out_rows = w->has_rot_out ? w->pr : w->fmt.rows;
    const uint32_t lut_off = w->is_custom_lut
        ? (b_blob.byte_delta + static_cast<uint32_t>(w->lut_rel_off))
        : builtin_lut_u32_offset(w->fmt.lut_kind);

    if (is_f16_io || batch <= 8u) {
        uint32_t spec_batch = 1u;
        if (batch > 4u) spec_batch = 8u;
        else if (batch > 2u) spec_batch = 4u;
        else if (batch > 1u) spec_batch = 2u;

        struct Push {
            uint32_t payload_byte_off;
            uint32_t scales_byte_off;
            uint32_t lut_byte_off;
            uint32_t row_meta_byte_off;
            uint32_t x_off_elems;
            uint32_t x_stride_elems;
            uint32_t y_off_elems;
            uint32_t y_stride_elems;
            uint32_t rows;
            uint32_t cols;
            uint32_t padded_tiles_per_row;
            uint32_t flags;
            uint32_t static_nc;
            uint32_t static_fb;
            float    static_fine_delta;
            uint32_t lut_shift;
            uint32_t lut_mask;
            uint32_t scale_kind;
            uint32_t lut_kind;
            uint32_t batch_m;
        } push{};
        push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
        push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
        push.lut_byte_off = lut_off;
        push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
        push.x_off_elems = static_cast<uint32_t>(b_x.byte_delta / elem_sz);
        push.x_stride_elems = x_stride_elems;
        push.y_off_elems = static_cast<uint32_t>(b_y.byte_delta / elem_sz);
        push.y_stride_elems = y_stride_elems;
        push.rows = out_rows;
        push.cols = eff_cols;
        push.padded_tiles_per_row = w->is_row_tile ? (w->pc / 128u) : (w->pc / 16u);
        push.flags = w->fmt.flags;
        push.static_nc = w->static_nc;
        push.static_fb = w->static_fb;
        push.static_fine_delta = w->static_fine_delta;
        push.lut_shift = w->lut_shift;
        push.lut_mask = w->lut_mask;
        push.scale_kind = w->fmt.scale_kind;
        push.lut_kind = w->fmt.lut_kind;
        push.batch_m = batch;

        uint32_t specs[6] = {sg32, rt_spec, spec_batch, nc_mode, fb_mode, shfl_x};
        VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_x.info, b_y.info};
        uint32_t gy = w->is_row_tile ? out_rows : (w->pr / 16u);
        return encoder_bind_and_dispatch(
            enc, is_f16_io ? ShaderId::GemvF16 : ShaderId::GemvF32, LayoutKind::Core8,
            specs, 6u, binds, 4u, &push, sizeof(push), 1u, gy, 1u);
    }

    struct PushGemm {
        uint32_t payload_byte_off;
        uint32_t scales_byte_off;
        uint32_t lut_byte_off;
        uint32_t row_meta_byte_off;
        uint32_t x_off_elems;
        uint32_t x_stride_elems;
        uint32_t y_off_elems;
        uint32_t y_stride_elems;
        uint32_t rows;
        uint32_t cols;
        uint32_t padded_tiles_per_row;
        uint32_t padded_tile_rows;
        uint32_t flags;
        uint32_t static_nc;
        uint32_t static_fb;
        float    static_fine_delta;
        uint32_t lut_shift;
        uint32_t lut_mask;
        uint32_t scale_kind;
        uint32_t lut_kind;
        uint32_t batch_m;
        uint32_t pad0;
    } push{};
    push.payload_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->payload_rel_off);
    push.scales_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->scales_rel_off);
    push.lut_byte_off = lut_off;
    push.row_meta_byte_off = b_blob.byte_delta + static_cast<uint32_t>(w->row_meta_rel_off);
    push.x_off_elems = b_x.byte_delta / 4u;
    push.x_stride_elems = x_stride_elems;
    push.y_off_elems = b_y.byte_delta / 4u;
    push.y_stride_elems = y_stride_elems;
    push.rows = out_rows;
    push.cols = eff_cols;
    push.padded_tiles_per_row = w->is_row_tile ? (w->pc / 128u) : (w->pc / 16u);
    push.padded_tile_rows = w->pr / 16u;
    push.flags = w->fmt.flags;
    push.static_nc = w->static_nc;
    push.static_fb = w->static_fb;
    push.static_fine_delta = w->static_fine_delta;
    push.lut_shift = w->lut_shift;
    push.lut_mask = w->lut_mask;
    push.scale_kind = w->fmt.scale_kind;
    push.lut_kind = w->fmt.lut_kind;
    push.batch_m = batch;

    const uint32_t tile_m32 = (batch <= 32u) ? 1u : 0u;
    uint32_t specs[5] = {sg32, rt_spec, nc_mode, fb_mode, tile_m32};
    VkDescriptorBufferInfo binds[4] = {b_blob.info, b_lut.info, b_x.info, b_y.info};
    uint32_t gx = tile_m32 ? ((batch + 31u) / 32u) : ((batch + 63u) / 64u);
    uint32_t gy = w->is_row_tile ? ((out_rows + 63u) / 64u) : (((w->pr / 16u) + 3u) / 4u);
    return encoder_bind_and_dispatch(
        enc, ShaderId::GemmTiledF32, LayoutKind::Core8,
        specs, 5u, binds, 4u, &push, sizeof(push), gx, gy, 1u);
}

ftq_status encode_dense_single_branch(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, uint32_t batch,
    ftq_vulkan_buffer x, uint32_t x_stride_elems,
    ftq_vulkan_buffer y, uint32_t y_stride_elems,
    bool is_f16_io, bool x_y_alias) {
    const size_t elem_sz = is_f16_io ? sizeof(uint16_t) : sizeof(float);
    ftq_vulkan_buffer x_use = x;
    uint32_t x_s = x_stride_elems;
    uint32_t eff_cols = w->fmt.cols;

    if (w->has_rot_in) {
        ftq_vulkan_buffer x_rot{};
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, static_cast<VkDeviceSize>(batch) * w->pc * elem_sz, 16u, &x_rot));
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, x, x_stride_elems, x_rot, w->pc, w->fmt.cols, w->pc, batch, is_f16_io));
        encoder_compute_barrier(enc);
        ftq_vulkan_buffer signs_in = ftq_vulkan_buffer_make(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_in_rel_off, w->signs_in_bytes);
        if (is_f16_io) {
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_fwht128_batch_f16(enc, x_rot, batch, w->pc, signs_in, 1));
        } else {
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_fwht128_batch_f32(enc, x_rot, batch, w->pc, signs_in, 1));
        }
        encoder_compute_barrier(enc);
        x_use = x_rot;
        x_s = w->pc;
        eff_cols = w->pc;
    }

    const bool need_y_scratch = w->has_rot_out || x_y_alias;
    ftq_vulkan_buffer y_use = y;
    uint32_t y_s = y_stride_elems;
    uint32_t scratch_y_cols = w->has_rot_out ? w->pr : w->fmt.rows;
    if (need_y_scratch) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, static_cast<VkDeviceSize>(batch) * scratch_y_cols * elem_sz, 16u, &y_use));
        y_s = scratch_y_cols;
    }

    FTQ_VK_RETURN_IF_ERR(dispatch_gemv_or_gemm_raw(
        enc, w, batch, x_use, x_s, eff_cols, y_use, y_s, is_f16_io));

    if (w->has_rot_out) {
        encoder_compute_barrier(enc);
        ftq_vulkan_buffer signs_out = ftq_vulkan_buffer_make(
            w->blob_buf.buffer, w->blob_buf.offset + w->signs_out_rel_off, w->signs_out_bytes);
        if (is_f16_io) {
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_fwht128_batch_f16(enc, y_use, batch, w->pr, signs_out, 0));
        } else {
            FTQ_VK_RETURN_IF_ERR(ftq_vulkan_encode_fwht128_batch_f32(enc, y_use, batch, w->pr, signs_out, 0));
        }
        encoder_compute_barrier(enc);
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, y_use, w->pr, y, y_stride_elems, w->fmt.rows, w->fmt.rows, batch, is_f16_io));
    } else if (x_y_alias) {
        encoder_compute_barrier(enc);
        FTQ_VK_RETURN_IF_ERR(encode_vk_copy_pad_2d(
            enc, y_use, scratch_y_cols, y, y_stride_elems, w->fmt.rows, w->fmt.rows, batch, is_f16_io));
    }
    return FTQ_OK;
}

} // namespace

extern "C" {

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemv_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    return ftq_vulkan_encode_gemm_f32(enc, w, 1u, x, 0, y, 0, FTQ_GEMM_DEFAULT);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemv_f16(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    if (!ctx->info.active_features.storage_buffer_16bit ||
        !ctx->info.active_features.shader_float16) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    uint64_t x_span = 0u, y_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, x, 1u, w->fmt.cols, sizeof(uint16_t), 0, sizeof(uint16_t), &x_span));
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, y, 1u, w->fmt.rows, sizeof(uint16_t), 0, sizeof(uint16_t), &y_span));
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(w->blob_buf, y, y_span));
    bool x_y_alias = (x.buffer == y.buffer && ftq_internal::byte_ranges_overlap(x.offset, x_span, y.offset, y_span));
    return encode_dense_single_branch(enc, w, 1u, x, w->fmt.cols, y, w->fmt.rows, true, x_y_alias);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemm_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     uint32_t batch,
                                                     ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
                                                     ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
                                                     uint32_t gemm_flags) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    ftq_vulkan_ctx *ctx = enc->owner;
    uint64_t x_span = 0u, y_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, x, batch ? batch : 1u, w->fmt.cols, sizeof(float), x_row_stride_bytes, 4u, &x_span));
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, y, batch ? batch : 1u, w->fmt.rows, sizeof(float), y_row_stride_bytes, 4u, &y_span));
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(w->blob_buf, y, y_span));
    if (batch == 0u) return FTQ_OK;

    const uint32_t xs = (x_row_stride_bytes == 0) ? w->fmt.cols : static_cast<uint32_t>(x_row_stride_bytes / 4u);
    const uint32_t ys = (y_row_stride_bytes == 0) ? w->fmt.rows : static_cast<uint32_t>(y_row_stride_bytes / 4u);
    bool x_y_alias = (x.buffer == y.buffer && ftq_internal::byte_ranges_overlap(x.offset, x_span, y.offset, y_span));
    return encode_dense_single_branch(enc, w, batch, x, xs, y, ys, false, x_y_alias);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemm_f32_with_epilogue(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, const ftq_vulkan_tensor *w_gate,
    uint32_t batch,
    ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
    ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue_desc *epilogue,
    ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    if (!enc || !enc->recording || !w || w->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    if (!epilogue) return FTQ_ERROR_INVALID_ARG;
    FTQ_VK_RETURN_IF_ERR(validate_vk_epilogue_header(epilogue, false));
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;

    const bool is_glu = (epilogue->glu_op != FTQ_GLU_NONE);
    const bool packed = (epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
    const bool ext_up = (epilogue->flags & FTQ_EPILOGUE_EXT_UP) != 0u;

    if (!is_glu) {
        if (w_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE ||
            packed || ext_up) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (packed || ext_up) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if (packed && (w->fmt.rows & 1u) != 0u) return FTQ_ERROR_BAD_SHAPE;
    } else {
        if (!w_gate || w_gate->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    const uint32_t out_rows = packed ? (w->fmt.rows / 2u) : w->fmt.rows;
    ftq_vulkan_ctx *ctx = enc->owner;
    const uint32_t check_rows = batch ? batch : 1u;

    uint64_t x_span = 0u, y_span = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, x, check_rows, w->fmt.cols, sizeof(float), x_row_stride_bytes, 4u, &x_span));
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(ctx, y, check_rows, out_rows, sizeof(float), y_row_stride_bytes, 4u, &y_span));
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(w->blob_buf, y, y_span));
    if (w_gate) FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(w_gate->blob_buf, y, y_span));

    ResolvedVkBias rb{}, rgb{};
    FTQ_VK_RETURN_IF_ERR(validate_vk_bias_spec(
        ctx, epilogue->bias_kind, bias, epilogue->bias_row_stride_bytes, 0ull,
        out_rows, check_rows, 1u, 0u, false, &rb));
    FTQ_VK_RETURN_IF_ERR(validate_vk_bias_spec(
        ctx, epilogue->gate_bias_kind, gate_bias, epilogue->gate_bias_row_stride_bytes, 0ull,
        out_rows, check_rows, 1u, 0u, false, &rgb));

    const uint64_t eff_y_row_b = (y_row_stride_bytes == 0) ? uint64_t(out_rows) * sizeof(float) : uint64_t(y_row_stride_bytes);
    if (rb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y.offset, y_span)) {
        if (!(rb.buf.offset == y.offset && rb.kind == FTQ_BIAS_FULL && !is_glu && rb.row_stride_bytes == eff_y_row_b)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (rgb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rgb.buf.offset, rgb.span_bytes, y.offset, y_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (batch == 0u) return FTQ_OK;

    const uint32_t xs = (x_row_stride_bytes == 0) ? w->fmt.cols : static_cast<uint32_t>(x_row_stride_bytes / 4u);
    const uint32_t ys = (y_row_stride_bytes == 0) ? out_rows : static_cast<uint32_t>(y_row_stride_bytes / 4u);

    if (!is_glu && epilogue->bias_kind == FTQ_BIAS_NONE) {
        bool x_y_alias = (x.buffer == y.buffer && ftq_internal::byte_ranges_overlap(x.offset, x_span, y.offset, y_span));
        return encode_dense_single_branch(enc, w, batch, x, xs, y, ys, false, x_y_alias);
    }

    // Fast path when !is_glu: compute W*x directly into scratch (if bias aliases y or x aliases y) or y, then epilogue add
    bool need_tmp_up = is_glu ||
        (rb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y.offset, y_span)) ||
        (x.buffer == y.buffer && ftq_internal::byte_ranges_overlap(x.offset, x_span, y.offset, y_span));

    ftq_vulkan_buffer y_up_buf = y;
    uint32_t y_up_s = ys;
    if (need_tmp_up) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, static_cast<VkDeviceSize>(batch) * w->fmt.rows * sizeof(float), 16u, &y_up_buf));
        y_up_s = w->fmt.rows;
    }
    FTQ_VK_RETURN_IF_ERR(encode_dense_single_branch(
        enc, w, batch, x, xs, y_up_buf, y_up_s, false, false));

    ftq_vulkan_buffer y_gate_buf = ftq_vulkan_buffer_null();
    uint32_t y_gate_s = out_rows;
    if (w_gate != nullptr) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, static_cast<VkDeviceSize>(batch) * out_rows * sizeof(float), 16u, &y_gate_buf));
        FTQ_VK_RETURN_IF_ERR(encode_dense_single_branch(
            enc, w_gate, batch, x, xs, y_gate_buf, y_gate_s, false, false));
    }

    encoder_compute_barrier(enc);
    return encode_vk_epilogue_dispatch(
        enc, epilogue, false, out_rows, batch, 1u, 0u, 0u,
        y_up_buf, y_up_s, y_up_s,
        y_gate_buf, y_gate_s, y_gate_s,
        rb, rgb,
        ftq_vulkan_buffer_null(), 0u, 0u,
        ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(),
        y, ys, ys);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_gemv_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              const float *x, float *y) {
    if (!ctx || !w || w->owner != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    VulkanBuffer dx, dy;
    FTQ_VK_RETURN_IF_ERR(upload_to_device_buffer(
        ctx, x, size_t(w->fmt.cols) * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dx));
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, size_t(w->fmt.rows) * sizeof(float),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false, dy));

    struct Args {
        const ftq_vulkan_tensor *w;
        VkBuffer x, y;
        VkDeviceSize xsz, ysz;
    } args{w, dx.buffer, dy.buffer, dx.size, dy.size};

    FTQ_VK_RETURN_IF_ERR(run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
        auto *a = static_cast<Args *>(u);
        return ftq_vulkan_encode_gemv_f32(
            enc, a->w, ftq_vulkan_buffer_make(a->x, 0u, a->xsz), ftq_vulkan_buffer_make(a->y, 0u, a->ysz));
    }, &args));
    return download_from_device_buffer(ctx, dy, 0u, y, dy.size);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_gemv_f16(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              const uint16_t *x, uint16_t *y) {
    if (!ctx || !w || w->owner != ctx || !x || !y) return FTQ_ERROR_INVALID_ARG;
    if (!ctx->info.active_features.storage_buffer_16bit ||
        !ctx->info.active_features.shader_float16) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    VulkanBuffer dx, dy;
    FTQ_VK_RETURN_IF_ERR(upload_to_device_buffer(
        ctx, x, size_t(w->fmt.cols) * sizeof(uint16_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dx));
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, size_t(w->fmt.rows) * sizeof(uint16_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false, dy));

    struct Args {
        const ftq_vulkan_tensor *w;
        VkBuffer x, y;
        VkDeviceSize xsz, ysz;
    } args{w, dx.buffer, dy.buffer, dx.size, dy.size};

    FTQ_VK_RETURN_IF_ERR(run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
        auto *a = static_cast<Args *>(u);
        return ftq_vulkan_encode_gemv_f16(
            enc, a->w, ftq_vulkan_buffer_make(a->x, 0u, a->xsz), ftq_vulkan_buffer_make(a->y, 0u, a->ysz));
    }, &args));
    return download_from_device_buffer(ctx, dy, 0u, y, dy.size);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_gemm_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              uint32_t batch,
                                              const float *x, ptrdiff_t x_row_stride_bytes,
                                              float *y, ptrdiff_t y_row_stride_bytes,
                                              uint32_t gemm_flags) {
    if (!ctx || !w || w->owner != ctx) return FTQ_ERROR_INVALID_ARG;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if (batch > 0u && (!x || !y)) return FTQ_ERROR_INVALID_ARG;
    if (x_row_stride_bytes > 0) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
            x_row_stride_bytes, sizeof(float), w->fmt.cols, batch ? batch : 1u));
    }
    if (y_row_stride_bytes > 0) {
        FTQ_VK_RETURN_IF_ERR(ftq_internal::validate_row_stride_bytes(
            y_row_stride_bytes, sizeof(float), w->fmt.rows, batch ? batch : 1u));
    }
    if (batch == 0u) return FTQ_OK;

    const size_t x_rs = x_row_stride_bytes ? size_t(x_row_stride_bytes) : size_t(w->fmt.cols) * sizeof(float);
    const size_t y_rs = y_row_stride_bytes ? size_t(y_row_stride_bytes) : size_t(w->fmt.rows) * sizeof(float);
    const size_t x_span = (batch - 1u) * x_rs + size_t(w->fmt.cols) * sizeof(float);
    const size_t y_span = (batch - 1u) * y_rs + size_t(w->fmt.rows) * sizeof(float);

    VulkanBuffer dx, dy;
    FTQ_VK_RETURN_IF_ERR(upload_to_device_buffer(ctx, x, x_span, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dx));
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, y_span,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, false, dy));

    struct Args {
        const ftq_vulkan_tensor *w;
        uint32_t batch;
        VkBuffer x, y;
        VkDeviceSize xsz, ysz;
        ptrdiff_t xs, ys;
        uint32_t flags;
    } args{w, batch, dx.buffer, dy.buffer, dx.size, dy.size, x_row_stride_bytes, y_row_stride_bytes, gemm_flags};

    FTQ_VK_RETURN_IF_ERR(run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
        auto *a = static_cast<Args *>(u);
        return ftq_vulkan_encode_gemm_f32(
            enc, a->w, a->batch,
            ftq_vulkan_buffer_make(a->x, 0u, a->xsz), a->xs,
            ftq_vulkan_buffer_make(a->y, 0u, a->ysz), a->ys, a->flags);
    }, &args));
    return download_from_device_buffer(ctx, dy, 0u, y, dy.size);
}

} // extern "C"
