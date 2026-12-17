// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

using namespace ftq_vulkan_internal;

namespace {

ftq_status encode_fwht_batch_impl(ftq_vulkan_encoder *enc,
                                  ftq_vulkan_buffer data,
                                  uint32_t batch, uint32_t padded_width,
                                  ftq_vulkan_buffer signs, int pre_sign,
                                  bool is_f16) {
    if (!enc || !enc->recording) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;
    if (is_f16 && (!ctx->info.active_features.storage_buffer_16bit ||
                   !ctx->info.active_features.shader_float16)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (padded_width == 0u || (padded_width % FTQ_FWHT_BLOCK) != 0u) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (batch == 0u) {
        if (data.buffer == VK_NULL_HANDLE) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    size_t elem_size = is_f16 ? sizeof(uint16_t) : sizeof(float);
    uint64_t data_bytes = 0u;
    FTQ_VK_RETURN_IF_ERR(validate_2d_buffer_span(
        ctx, data, batch, padded_width, elem_size, 0, elem_size, &data_bytes));

    bool has_signs = (signs.buffer != VK_NULL_HANDLE);
    if (!has_signs && (signs.offset != 0u || signs.size != 0u)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    SsboBinding b_data{}, b_signs{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, data, data_bytes, elem_size, &b_data));
    if (has_signs) {
        uint64_t signs_bytes = padded_width / 8u;
        if (data.buffer == signs.buffer &&
            ftq_internal::byte_ranges_overlap(data.offset, data_bytes, signs.offset, signs_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, signs, signs_bytes, 1u, &b_signs));
    } else {
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
            ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
            ctx->dummy_buf.size, 4u, &b_signs));
    }

    uint32_t blocks_per_line = padded_width / 128u;
    uint32_t spec = use_sg32_vk(ctx) ? 1u : 0u;
    struct Push {
        uint32_t data_off_elems;
        uint32_t signs_byte_off;
        uint32_t step;
        uint32_t line_stride;
        uint32_t flags;
        uint32_t lines;
        uint32_t blocks_per_line;
        uint32_t pad0;
    } push{};
    static_assert(sizeof(push) <= 128u && (sizeof(push) % 4u) == 0u, "Fwht128 push");
    push.data_off_elems = static_cast<uint32_t>(b_data.byte_delta / elem_size);
    push.signs_byte_off = has_signs ? b_signs.byte_delta : 0u;
    push.step = 1u;
    push.line_stride = padded_width;
    push.flags = (pre_sign ? 1u : 0u) | (has_signs ? 2u : 0u);
    push.lines = batch;
    push.blocks_per_line = blocks_per_line;

    VkDescriptorBufferInfo binds[2] = {b_data.info, b_signs.info};
    uint32_t gx = (batch == 1u)
        ? std::min((blocks_per_line + 7u) / 8u, ctx->max_workgroup_count[0])
        : blocks_per_line;
    uint32_t gy = (batch == 1u)
        ? 1u
        : std::min((batch + 7u) / 8u, ctx->max_workgroup_count[1]);
    return encoder_bind_and_dispatch(
        enc, is_f16 ? ShaderId::Fwht128F16 : ShaderId::Fwht128F32, LayoutKind::Core8,
        &spec, 1u, binds, 2u, &push, sizeof(push), gx, gy, 1u);
}

} // namespace

extern "C" {

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_fwht128_batch_f32(ftq_vulkan_encoder *enc,
                                                              ftq_vulkan_buffer data,
                                                              uint32_t batch, uint32_t padded_width,
                                                              ftq_vulkan_buffer signs, int pre_sign) {
    return encode_fwht_batch_impl(enc, data, batch, padded_width, signs, pre_sign, false);
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_fwht128_batch_f16(ftq_vulkan_encoder *enc,
                                                              ftq_vulkan_buffer data,
                                                              uint32_t batch, uint32_t padded_width,
                                                              ftq_vulkan_buffer signs, int pre_sign) {
    return encode_fwht_batch_impl(enc, data, batch, padded_width, signs, pre_sign, true);
}

} // extern "C"
