// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_vulkan_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

using namespace ftq_vulkan_internal;

namespace {

struct ValidatedMoeDesc {
    uint32_t n_tokens = 0;
    uint32_t top_k = 0;
    uint32_t n_x_slots = 1;
    uint32_t n_logical_experts = 0;
    uint32_t n_pairs = 0;
    uint32_t ids_slot_s = 1;
    uint32_t ids_tok_s = 1;
    uint32_t x_slot_s = 0;
    uint32_t x_tok_s = 0;
    uint32_t y_slot_s = 0;
    uint32_t y_tok_s = 0;
    uint64_t ids_span = 0;
    uint64_t e2s_span = 0;
    uint64_t x_span = 0;
    uint64_t y_span = 0;
};

ftq_status validate_moe_desc_and_buffers(
    const ftq_vulkan_ctx *ctx, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc, uint32_t out_rows,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s,
    ftq_vulkan_buffer x, ftq_vulkan_buffer y,
    bool check_buffers, ValidatedMoeDesc *out) {
    (void)ctx;
    if (!tbl || !desc || !out) return FTQ_ERROR_INVALID_ARG;
    if (desc->struct_size < 72u || desc->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const auto *raw = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = 72u; i < desc->struct_size; ++i) {
        if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    if ((desc->flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16 | FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if ((desc->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u && !tbl->shared_rot_out) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->top_k == 0u || desc->n_x_slots == 0u || (desc->top_k % desc->n_x_slots) != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (uint64_t(desc->n_tokens) > UINT32_MAX / desc->top_k) return FTQ_ERROR_BAD_SHAPE;

    ValidatedMoeDesc v{};
    v.n_tokens = desc->n_tokens;
    v.top_k = desc->top_k;
    v.n_x_slots = desc->n_x_slots;
    v.n_logical_experts = desc->n_logical_experts;
    v.n_pairs = v.n_tokens * v.top_k;

    if ((desc->ids_slot_stride_bytes & 3ull) != 0ull || (desc->ids_token_stride_bytes & 3ull) != 0ull ||
        (desc->x_slot_stride_bytes & 3ull) != 0ull || (desc->x_token_stride_bytes & 3ull) != 0ull ||
        (desc->y_slot_stride_bytes & 3ull) != 0ull || (desc->y_token_stride_bytes & 3ull) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : sizeof(int32_t);
    if (ids_slot_b < sizeof(int32_t) || uint64_t(v.top_k) > UINT64_MAX / ids_slot_b) return FTQ_ERROR_BAD_SHAPE;
    const uint64_t min_ids_tok_b = uint64_t(v.top_k) * ids_slot_b;
    const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : min_ids_tok_b;
    if (ids_tok_b < min_ids_tok_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t min_x_slot_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : min_x_slot_b;
    if (x_slot_b < min_x_slot_b || uint64_t(v.n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_ERROR_INVALID_ARG;
    const uint64_t min_x_tok_b = uint64_t(v.n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : min_x_tok_b;
    if (x_tok_b < min_x_tok_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t min_y_slot_b = uint64_t(out_rows) * sizeof(float);
    const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : min_y_slot_b;
    if (y_slot_b < min_y_slot_b || uint64_t(v.top_k) > UINT64_MAX / y_slot_b) return FTQ_ERROR_INVALID_ARG;
    const uint64_t min_y_tok_b = uint64_t(v.top_k) * y_slot_b;
    const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : min_y_tok_b;
    if (y_tok_b < min_y_tok_b) return FTQ_ERROR_INVALID_ARG;

    v.ids_slot_s = static_cast<uint32_t>(ids_slot_b / 4ull);
    v.ids_tok_s  = static_cast<uint32_t>(ids_tok_b / 4ull);
    v.x_slot_s   = static_cast<uint32_t>(x_slot_b / 4ull);
    v.x_tok_s    = static_cast<uint32_t>(x_tok_b / 4ull);
    v.y_slot_s   = static_cast<uint32_t>(y_slot_b / 4ull);
    v.y_tok_s    = static_cast<uint32_t>(y_tok_b / 4ull);

    if (v.n_tokens > 0u) {
        v.ids_span = uint64_t(v.n_tokens - 1u) * ids_tok_b + uint64_t(v.top_k - 1u) * ids_slot_b + sizeof(int32_t);
        v.x_span   = uint64_t(v.n_tokens - 1u) * x_tok_b + uint64_t(v.n_x_slots - 1u) * x_slot_b + min_x_slot_b;
        v.y_span   = uint64_t(v.n_tokens - 1u) * y_tok_b + uint64_t(v.top_k - 1u) * y_slot_b + min_y_slot_b;
    }
    if (v.n_logical_experts > 0u) {
        v.e2s_span = uint64_t(v.n_logical_experts) * sizeof(int32_t);
    }

    if (check_buffers) {
        if (v.n_logical_experts > 0u) {
            if (e2s.buffer == VK_NULL_HANDLE || (e2s.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
            if (v.e2s_span > e2s.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        } else if (e2s.buffer != VK_NULL_HANDLE || e2s.offset != 0u || e2s.size != 0u) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (v.n_tokens > 0u) {
            if (ids.buffer == VK_NULL_HANDLE || (ids.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
            if (x.buffer == VK_NULL_HANDLE || (x.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
            if (y.buffer == VK_NULL_HANDLE || (y.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
            if (v.ids_span > ids.size || v.x_span > x.size || v.y_span > y.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
            FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(tbl->blob_buf, y, v.y_span));
        }
    }
    *out = v;
    return FTQ_OK;
}

ftq_status dispatch_moe_table_gemm(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl, const ValidatedMoeDesc &v,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s, ftq_vulkan_buffer x,
    ftq_vulkan_buffer y_dst, uint32_t y_slot_s, uint32_t y_tok_s, uint32_t y_span_bytes,
    bool keep_rot_out, ftq_vulkan_buffer *out_totals = nullptr) {
    (void)y_span_bytes;
    if (out_totals) *out_totals = ftq_vulkan_buffer_null();
    if (v.n_pairs == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    const uint32_t sg32 = use_sg32_vk(ctx) ? 1u : 0u;
    const bool use_gemv = (v.n_pairs <= tbl->n_slots * 8u);
    const uint32_t tile_m = use_gemv ? 8u : 32u;

    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };

    // Routing scratch: totals (16B) + sorted_pair + m_tiles
    ftq_vulkan_buffer b_totals{}, b_sorted{}, b_tiles{};
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, 16u, 16u, &b_totals));
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, uint64_t(v.n_pairs) * 4ull, 16u, &b_sorted));
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(enc, uint64_t(v.n_pairs) * 16ull, 16u, &b_tiles));

    SsboBinding sb_ids{}, sb_e2s{}, sb_smeta{}, sb_sorted{}, sb_tiles{}, sb_totals{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids, v.ids_span, 4u, &sb_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, v.e2s_span, &sb_e2s));
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_sorted, b_sorted.size, 16u, &sb_sorted));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_tiles, b_tiles.size, 16u, &sb_tiles));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_totals, 16u, 16u, &sb_totals));

    struct RoutePush {
        uint32_t ids_off_elems;
        uint32_t e2s_off_elems;
        uint32_t sorted_off_elems;
        uint32_t tiles_off_uvec4;
        uint32_t totals_off_elems;
        uint32_t n_pairs;
        uint32_t top_k;
        uint32_t n_slots;
        uint32_t n_logical;
        uint32_t ids_slot_s;
        uint32_t ids_tok_s;
        uint32_t tile_m;
    } rpush{};
    rpush.ids_off_elems = sb_ids.byte_delta / 4u;
    rpush.e2s_off_elems = sb_e2s.byte_delta / 4u;
    rpush.sorted_off_elems = sb_sorted.byte_delta / 4u;
    rpush.tiles_off_uvec4 = sb_tiles.byte_delta / 16u;
    rpush.totals_off_elems = sb_totals.byte_delta / 4u;
    rpush.n_pairs = v.n_pairs;
    rpush.top_k = v.top_k;
    rpush.n_slots = tbl->n_slots;
    rpush.n_logical = v.n_logical_experts;
    rpush.ids_slot_s = v.ids_slot_s;
    rpush.ids_tok_s = v.ids_tok_s;
    rpush.tile_m = tile_m;

    VkDescriptorBufferInfo rbinds[6] = {
        sb_ids.info, sb_e2s.info, sb_smeta.info, sb_sorted.info, sb_tiles.info, sb_totals.info
    };
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, ShaderId::MoeRouteMap, LayoutKind::Core8,
        nullptr, 0u, rbinds, 6u, &rpush, sizeof(rpush), 1u, 1u, 1u));
    encoder_compute_barrier(enc);
    if (out_totals) *out_totals = b_totals;

    SsboBinding sb_blob{}, sb_lut{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, tbl->blob_buf, tbl->blob_buf.size, 8u, &sb_blob));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
        ctx, ftq_vulkan_buffer_make(ctx->builtin_lut_buf.buffer, 0u, ctx->builtin_lut_buf.size),
        ctx->builtin_lut_buf.size, 4u, &sb_lut));

    ftq_vulkan_buffer x_use = x;
    if (tbl->any_rot_in) {
        ftq_vulkan_buffer b_xrot{};
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * tbl->pc_max * sizeof(float), 16u, &b_xrot));
        SsboBinding sb_x{}, sb_xrot{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x, v.x_span, 4u, &sb_x));
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, b_xrot, b_xrot.size, 16u, &sb_xrot));

        struct PrePush {
            uint32_t sorted_off_elems;
            uint32_t totals_off_elems;
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t x_off_elems;
            uint32_t x_rot_off_elems;
            uint32_t top_k;
            uint32_t n_x_slots;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t x_slot_s;
            uint32_t x_tok_s;
            uint32_t valid_cols;
            uint32_t pc_max;
        } ppush{};
        ppush.sorted_off_elems = sb_sorted.byte_delta / 4u;
        ppush.totals_off_elems = sb_totals.byte_delta / 4u;
        ppush.ids_off_elems = sb_ids.byte_delta / 4u;
        ppush.e2s_off_elems = sb_e2s.byte_delta / 4u;
        ppush.x_off_elems = sb_x.byte_delta / 4u;
        ppush.x_rot_off_elems = sb_xrot.byte_delta / 4u;
        ppush.top_k = v.top_k;
        ppush.n_x_slots = v.n_x_slots;
        ppush.n_slots = tbl->n_slots;
        ppush.n_logical = v.n_logical_experts;
        ppush.ids_slot_s = v.ids_slot_s;
        ppush.ids_tok_s = v.ids_tok_s;
        ppush.x_slot_s = v.x_slot_s;
        ppush.x_tok_s = v.x_tok_s;
        ppush.valid_cols = tbl->cols;
        ppush.pc_max = tbl->pc_max;

        VkDescriptorBufferInfo pbinds[8] = {
            sb_blob.info, sb_sorted.info, sb_totals.info, sb_ids.info,
            sb_e2s.info, sb_smeta.info, sb_x.info, sb_xrot.info
        };
        FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
            enc, ShaderId::MoeFwhtPre, LayoutKind::Core8,
            &sg32, 1u, pbinds, 8u, &ppush, sizeof(ppush),
            tbl->pc_max / 128u, (v.n_pairs + 3u) / 4u, 1u));
        encoder_compute_barrier(enc);
    if (out_totals) *out_totals = b_totals;
        x_use = b_xrot;
    }

    const bool do_post_rot = tbl->any_rot_out && !keep_rot_out;
    ftq_vulkan_buffer y_use = y_dst;
    if (do_post_rot) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * tbl->pr_max * sizeof(float), 16u, &y_use));
    }

    SsboBinding sb_xu{}, sb_yu{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, x_use, tbl->any_rot_in ? x_use.size : v.x_span, 4u, &sb_xu));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_use, y_use.size, 4u, &sb_yu));

    struct GemmPush {
        uint32_t tiles_off_uvec4;
        uint32_t totals_off_elems;
        uint32_t sorted_off_elems;
        uint32_t x_off_elems;
        uint32_t y_off_elems;
        uint32_t top_k;
        uint32_t n_x_slots;
        uint32_t valid_cols;
        uint32_t pc_max;
        uint32_t pr_max;
        uint32_t x_slot_s;
        uint32_t x_tok_s;
        uint32_t y_slot_s;
        uint32_t y_tok_s;
    } gpush{};
    gpush.tiles_off_uvec4 = sb_tiles.byte_delta / 16u;
    gpush.totals_off_elems = sb_totals.byte_delta / 4u;
    gpush.sorted_off_elems = sb_sorted.byte_delta / 4u;
    gpush.x_off_elems = sb_xu.byte_delta / 4u;
    gpush.y_off_elems = sb_yu.byte_delta / 4u;
    gpush.top_k = v.top_k;
    gpush.n_x_slots = v.n_x_slots;
    gpush.valid_cols = tbl->cols;
    gpush.pc_max = tbl->pc_max;
    gpush.pr_max = tbl->pr_max;
    gpush.x_slot_s = v.x_slot_s;
    gpush.x_tok_s = v.x_tok_s;
    gpush.y_slot_s = y_slot_s;
    gpush.y_tok_s = y_tok_s;

    const uint32_t shfl_x = (sg32 != 0u && ctx->info.vendor_id != 0x106Bu) ? 1u : 0u;
    uint32_t gspecs[4] = {sg32, tbl->any_rot_in ? 1u : 0u, do_post_rot ? 1u : 0u, shfl_x};
    VkDescriptorBufferInfo gbinds[8] = {
        sb_blob.info, sb_lut.info, sb_smeta.info, sb_tiles.info,
        sb_totals.info, sb_sorted.info, sb_xu.info, sb_yu.info
    };
    const uint32_t max_tiles = std::min(v.n_pairs, tbl->n_slots + v.n_pairs / tile_m);
    const uint32_t gy = use_gemv ? (tbl->pr_max / 16u) : ((tbl->pr_max + 31u) / 32u);
    FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
        enc, use_gemv ? ShaderId::MoeGemv : ShaderId::MoeGemm, LayoutKind::Core8,
        gspecs, use_gemv ? 4u : 3u, gbinds, 8u, &gpush, sizeof(gpush), max_tiles, gy, 1u));

    if (do_post_rot) {
        encoder_compute_barrier(enc);
    if (out_totals) *out_totals = b_totals;
        SsboBinding sb_yout{};
        FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_dst, y_dst.size, 4u, &sb_yout));

        struct PostPush {
            uint32_t sorted_off_elems;
            uint32_t totals_off_elems;
            uint32_t ids_off_elems;
            uint32_t e2s_off_elems;
            uint32_t y_rot_off_elems;
            uint32_t y_out_off_elems;
            uint32_t top_k;
            uint32_t n_slots;
            uint32_t n_logical;
            uint32_t ids_slot_s;
            uint32_t ids_tok_s;
            uint32_t y_slot_s;
            uint32_t y_tok_s;
            uint32_t pr_max;
        } opush{};
        opush.sorted_off_elems = sb_sorted.byte_delta / 4u;
        opush.totals_off_elems = sb_totals.byte_delta / 4u;
        opush.ids_off_elems = sb_ids.byte_delta / 4u;
        opush.e2s_off_elems = sb_e2s.byte_delta / 4u;
        opush.y_rot_off_elems = sb_yu.byte_delta / 4u;
        opush.y_out_off_elems = sb_yout.byte_delta / 4u;
        opush.top_k = v.top_k;
        opush.n_slots = tbl->n_slots;
        opush.n_logical = v.n_logical_experts;
        opush.ids_slot_s = v.ids_slot_s;
        opush.ids_tok_s = v.ids_tok_s;
        opush.y_slot_s = y_slot_s;
        opush.y_tok_s = y_tok_s;
        opush.pr_max = tbl->pr_max;

        VkDescriptorBufferInfo obinds[8] = {
            sb_blob.info, sb_sorted.info, sb_totals.info, sb_ids.info,
            sb_e2s.info, sb_smeta.info, sb_yu.info, sb_yout.info
        };
        FTQ_VK_RETURN_IF_ERR(encoder_bind_and_dispatch(
            enc, ShaderId::MoeFwhtPost, LayoutKind::Core8,
            &sg32, 1u, obinds, 8u, &opush, sizeof(opush),
            tbl->pr_max / 128u, (v.n_pairs + 3u) / 4u, 1u));
    }
    return FTQ_OK;
}

ftq_status dispatch_moe_zero_missing(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl, const ValidatedMoeDesc &v,
    uint32_t out_rows, ftq_vulkan_buffer ids, ftq_vulkan_buffer e2s,
    ftq_vulkan_buffer y_dst, uint32_t y_slot_s, uint32_t y_tok_s,
    ftq_vulkan_buffer totals_guard = ftq_vulkan_buffer_null()) {
    if (v.n_pairs == 0u || out_rows == 0u) return FTQ_OK;
    ftq_vulkan_ctx *ctx = enc->owner;
    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };
    SsboBinding sb_ids{}, sb_e2s{}, sb_smeta{}, sb_y{}, sb_totals{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids, v.ids_span, 4u, &sb_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(e2s, v.e2s_span, &sb_e2s));
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y_dst, y_dst.size, 4u, &sb_y));
    const bool has_guard = (totals_guard.buffer != VK_NULL_HANDLE);
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(totals_guard, has_guard ? 16u : 4u, &sb_totals));
    struct ZeroPush {
        uint32_t ids_off_elems, e2s_off_elems, y_off_elems;
        uint32_t top_k, n_tokens, n_slots, n_logical, out_rows;
        uint32_t ids_slot_s, ids_tok_s, y_slot_s, y_tok_s;
        uint32_t totals_off_elems, has_totals_guard;
    } zpush{
        sb_ids.byte_delta / 4u, sb_e2s.byte_delta / 4u, sb_y.byte_delta / 4u,
        v.top_k, v.n_tokens, tbl->n_slots, v.n_logical_experts, out_rows,
        v.ids_slot_s, v.ids_tok_s, y_slot_s, y_tok_s,
        has_guard ? static_cast<uint32_t>(sb_totals.byte_delta / 4u) : 0u, has_guard ? 1u : 0u
    };
    VkDescriptorBufferInfo zbinds[5] = {sb_ids.info, sb_e2s.info, sb_smeta.info, sb_y.info, sb_totals.info};
    return encoder_bind_and_dispatch(
        enc, ShaderId::MoeZeroMissing, LayoutKind::Core8,
        nullptr, 0u, zbinds, 5u, &zpush, sizeof(zpush),
        (out_rows + 255u) / 256u, v.n_pairs, 1u);
}

} // namespace

extern "C" {

FTQ_VULKAN_API ftq_status ftq_vulkan_moe_workspace_size(
    const ftq_vulkan_ctx *ctx, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc, size_t *out_bytes, size_t *out_align) {
    if (!ctx || !tbl || tbl->owner != ctx || !desc || !out_bytes || !out_align) {
        return FTQ_ERROR_INVALID_ARG;
    }
    ValidatedMoeDesc v{};
    FTQ_VK_RETURN_IF_ERR(validate_moe_desc_and_buffers(
        ctx, tbl, desc, tbl->rows, ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(),
        ftq_vulkan_buffer_null(), ftq_vulkan_buffer_null(), false, &v));
    *out_align = static_cast<size_t>(std::max<uint64_t>(ctx->info.min_storage_buffer_offset_alignment, 16u));
    size_t bytes = 1024u;
    bytes += size_t(v.n_pairs) * 32u;
    if (tbl->any_rot_in)  bytes += size_t(v.n_pairs) * size_t(tbl->pc_max) * sizeof(float) + 256u;
    if (tbl->any_rot_out) bytes += size_t(v.n_pairs) * size_t(tbl->pr_max) * sizeof(float) + 256u;
    // Extra capacity for weighted_reduce tmp_y or dual/packed epilogue branch outputs
    bytes += size_t(v.n_pairs) * size_t(tbl->rows) * 2u * sizeof(float) + 512u;
    *out_bytes = bytes;
    return FTQ_OK;
}

FTQ_VULKAN_API ftq_status ftq_vulkan_moe_table_from_blob_buffer(
    ftq_vulkan_ctx *ctx, uint32_t n_slots, const uint8_t *host_headers64,
    ftq_vulkan_buffer blob_buf, uint64_t blob_stride_bytes,
    ftq_vulkan_moe_table **out_table) {
    if (!out_table) return FTQ_ERROR_INVALID_ARG;
    *out_table = nullptr;
    if (!ctx || n_slots == 0u || !host_headers64 || blob_buf.buffer == VK_NULL_HANDLE) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if ((blob_buf.offset & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_ERROR_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    }

    SsboBinding base_bind{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, blob_buf, 64u, 8u, &base_bind));

    std::unique_ptr<ftq_vulkan_moe_table> tbl(new (std::nothrow) ftq_vulkan_moe_table());
    if (!tbl) return FTQ_ERROR_OUT_OF_MEMORY;
    tbl->owner = ctx;
    tbl->n_slots = n_slots;
    tbl->slot_valid.resize(n_slots, 1u);
    tbl->slot_blob_offsets.resize(n_slots, 0u);
    tbl->slot_blob_bytes.resize(n_slots, 0u);

    std::vector<GpuMoeSlotMeta> metas(n_slots);
    uint64_t running_off = 0ull;
    bool all_w8a8 = true;
    bool all_sin_present = true;
    bool all_sout_present = true;
    uint64_t shared_sin_bytes = 0ull;
    uint64_t shared_sout_bytes = 0ull;

    for (uint32_t e = 0u; e < n_slots; ++e) {
        uint64_t rel_off = 0ull;
        if (blob_stride_bytes > 0ull) {
            if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_ERROR_BAD_SHAPE;
            rel_off = uint64_t(e) * blob_stride_bytes;
        } else {
            rel_off = running_off;
        }
        if (rel_off > blob_buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        const uint64_t max_b = blob_stride_bytes > 0ull
            ? std::min<uint64_t>(blob_stride_bytes, blob_buf.size - rel_off)
            : (blob_buf.size - rel_off);
        ftq_blob_layout lay{};
        FTQ_VK_RETURN_IF_ERR(ftq_blob_parse_header_bounded(
            host_headers64 + size_t(e) * 64u, max_b, &lay));
        if ((lay.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) return FTQ_ERROR_UNSUPPORTED;
        if ((rel_off & 7u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        if (blob_stride_bytes == 0ull) {
            if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_ERROR_BAD_SHAPE;
            running_off += lay.blob_bytes;
        }
        if (rel_off + lay.blob_bytes > blob_buf.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
        if (uint64_t(base_bind.byte_delta) + rel_off + lay.blob_bytes > uint64_t(UINT32_MAX)) {
            return FTQ_ERROR_BAD_SHAPE;
        }

        if (e == 0u) {
            tbl->rows = lay.fmt.rows;
            tbl->cols = lay.fmt.cols;
        } else if (lay.fmt.rows != tbl->rows || lay.fmt.cols != tbl->cols) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        const uint32_t pr = ftq_internal::padded_rows_for(lay.fmt);
        const uint32_t pc = ftq_internal::padded_cols_for(lay.fmt);
        if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
        tbl->pr_max = std::max(tbl->pr_max, pr);
        tbl->pc_max = std::max(tbl->pc_max, pc);

        tbl->slot_blob_offsets[e] = rel_off;
        tbl->slot_blob_bytes[e] = lay.blob_bytes;

        const bool sin = (lay.fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u && lay.signs_in_bytes > 0ull;
        const bool sout = (lay.fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u && lay.signs_out_bytes > 0ull;
        if (sin) {
            tbl->any_rot_in = true;
            if (e == 0u) shared_sin_bytes = lay.signs_in_bytes;
            else if (lay.signs_in_bytes != shared_sin_bytes) all_sin_present = false;
        } else {
            all_sin_present = false;
        }
        if (sout) {
            tbl->any_rot_out = true;
            if (e == 0u) shared_sout_bytes = lay.signs_out_bytes;
            else if (lay.signs_out_bytes != shared_sout_bytes) all_sout_present = false;
        } else {
            all_sout_present = false;
        }

        ftq_rate_spec rs{};
        FTQ_VK_RETURN_IF_ERR(ftq_rate_info(lay.fmt.rate_q3, &rs));
        const float eff_fd = (lay.fmt.fine_delta != 0.0f) ? lay.fmt.fine_delta : rs.default_delta;
        const uint32_t lut_entries = ftq_internal::lut_entry_count(lay.fmt.lut_kind);
        const uint32_t blob_base = base_bind.byte_delta + static_cast<uint32_t>(rel_off);
        const bool is_custom = (lay.fmt.flags & FTQ_FLAG_CUSTOM_LUT) != 0u;

        if (!ftq_internal::is_lut_int8(lay.fmt.lut_kind) ||
            (lay.fmt.flags & FTQ_FLAG_VAR_RATE) != 0u ||
            !ftq_internal::is_tile_row_i8_grid_eligible(lay.fmt.lut_kind, rs.fine_bits, eff_fd, nullptr)) {
            all_w8a8 = false;
        }

        GpuMoeSlotMeta &m = metas[e];
        m.payload_word_off = static_cast<uint32_t>((uint64_t(blob_base) + lay.payload_offset) >> 2u);
        m.scales_byte_off  = blob_base + static_cast<uint32_t>(lay.scales_offset);
        m.lut_byte_off     = is_custom ? (blob_base + static_cast<uint32_t>(lay.lut_offset))
                                       : builtin_lut_u32_offset(lay.fmt.lut_kind);
        m.signs_in_byte_off  = lay.signs_in_bytes ? (blob_base + static_cast<uint32_t>(lay.signs_in_offset)) : 0u;
        m.signs_out_byte_off = lay.signs_out_bytes ? (blob_base + static_cast<uint32_t>(lay.signs_out_offset)) : 0u;
        m.row_meta_byte_off  = lay.row_meta_bytes ? (blob_base + static_cast<uint32_t>(lay.row_meta_offset)) : 0u;
        m.rows = lay.fmt.rows;
        m.cols = lay.fmt.cols;
        m.pr   = pr;
        m.pc   = pc;
        m.meta_flags = (lay.fmt.flags & 0xFFFFu) |
                       (static_cast<uint32_t>(lay.fmt.lut_kind & 0xFu) << 16u) |
                       (static_cast<uint32_t>(lay.fmt.scale_kind & 0xFu) << 20u) |
                       0x80000000u;
        m.static_nc = rs.nc;
        m.static_fb = rs.fine_bits;
        std::memcpy(&m.static_fine_delta_bits, &eff_fd, sizeof(float));
        m.lut_shift = (lut_entries == 1024u) ? 21u : 22u;
        m.lut_mask  = lut_entries - 1u;
    }

    const uint64_t total_span = (blob_stride_bytes > 0ull)
        ? (uint64_t(n_slots - 1u) * blob_stride_bytes + tbl->slot_blob_bytes.back())
        : running_off;
    if (total_span > ctx->info.max_storage_buffer_range) return FTQ_ERROR_BAD_SHAPE;
    tbl->blob_buf = ftq_vulkan_buffer_make(blob_buf.buffer, blob_buf.offset, total_span);
    tbl->w8a8_eligible = all_w8a8;

    // Upload slot_meta_buf in host-visible coherent + device-local-preferred SSBO (no queue submit required!)
    FTQ_VK_RETURN_IF_ERR(alloc_buffer(
        ctx, VkDeviceSize(n_slots) * sizeof(GpuMoeSlotMeta),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        true, tbl->slot_meta_buf));
    std::memcpy(tbl->slot_meta_buf.mapped, metas.data(), size_t(n_slots) * sizeof(GpuMoeSlotMeta));

    if (n_slots == 1u) {
        tbl->shared_rot_in = all_sin_present;
        tbl->shared_rot_out = all_sout_present;
    } else if ((all_sin_present || all_sout_present) &&
               !ctx->is_external && ctx->sync_cmd_pool != VK_NULL_HANDLE && ctx->compute_queue != VK_NULL_HANDLE) {
        VulkanBuffer flags_buf;
        FTQ_VK_RETURN_IF_ERR(alloc_buffer(
            ctx, 8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true, flags_buf));
        std::memset(flags_buf.mapped, 0, 8u);

        struct CheckArgs {
            ftq_vulkan_moe_table *t;
            VkBuffer fbuf;
            bool check_in, check_out;
            uint32_t sin_b, sout_b;
        } args{
            tbl.get(), flags_buf.buffer, all_sin_present, all_sout_present,
            static_cast<uint32_t>(shared_sin_bytes), static_cast<uint32_t>(shared_sout_bytes)
        };
        FTQ_VK_RETURN_IF_ERR(run_sync_encode(ctx, [](ftq_vulkan_encoder *enc, void *u) -> ftq_status {
            auto *a = static_cast<CheckArgs *>(u);
            ftq_vulkan_ctx *c = a->t->owner;
            SsboBinding sb_blob{}, sb_meta{}, sb_flags{};
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(c, a->t->blob_buf, a->t->blob_buf.size, 8u, &sb_blob));
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                c, ftq_vulkan_buffer_make(a->t->slot_meta_buf.buffer, 0u, a->t->slot_meta_buf.size),
                a->t->slot_meta_buf.size, 16u, &sb_meta));
            FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(
                c, ftq_vulkan_buffer_make(a->fbuf, 0u, 8u), 8u, 4u, &sb_flags));
            struct Push {
                uint32_t n_slots, check_in, check_out, signs_in_bytes, signs_out_bytes;
            } push{a->t->n_slots, a->check_in ? 1u : 0u, a->check_out ? 1u : 0u, a->sin_b, a->sout_b};
            VkDescriptorBufferInfo binds[3] = {sb_blob.info, sb_meta.info, sb_flags.info};
            return encoder_bind_and_dispatch(
                enc, ShaderId::MoeCheckSharedSigns, LayoutKind::Core8,
                nullptr, 0u, binds, 3u, &push, sizeof(push), 1u, 1u, 1u);
        }, &args));
        const auto *fl = static_cast<const uint32_t *>(flags_buf.mapped);
        tbl->shared_rot_in = all_sin_present && (fl[0] == 0u);
        tbl->shared_rot_out = all_sout_present && (fl[1] == 0u);
    }

    *out_table = tbl.release();
    return FTQ_OK;
}

FTQ_VULKAN_API void ftq_vulkan_moe_table_destroy(ftq_vulkan_moe_table *tbl) {
    if (!tbl) return;
    tbl->slot_meta_buf.release();
    delete tbl;
}

FTQ_VULKAN_API int ftq_vulkan_moe_table_is_w8a8_eligible(const ftq_vulkan_moe_table *tbl) {
    return (tbl && tbl->w8a8_eligible) ? 1 : 0;
}

FTQ_VULKAN_API int ftq_vulkan_moe_table_has_shared_rot_in(const ftq_vulkan_moe_table *tbl) {
    return (tbl && tbl->shared_rot_in) ? 1 : 0;
}

FTQ_VULKAN_API int ftq_vulkan_moe_table_has_shared_rot_out(const ftq_vulkan_moe_table *tbl) {
    return (tbl && tbl->shared_rot_out) ? 1 : 0;
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer y) {
    if (!enc || !enc->recording || !tbl || tbl->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
    const bool keep_rot_out = desc && ((desc->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u);
    const uint32_t out_rows = keep_rot_out ? tbl->pr_max : tbl->rows;
    ValidatedMoeDesc v{};
    FTQ_VK_RETURN_IF_ERR(validate_moe_desc_and_buffers(
        enc->owner, tbl, desc, out_rows, ids, expert_to_slot, x, y, true, &v));
    if (v.n_tokens == 0u) return FTQ_OK;
    ftq_vulkan_buffer b_totals{};
    FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
        enc, tbl, v, ids, expert_to_slot, x, y, v.y_slot_s, v.y_tok_s,
        static_cast<uint32_t>(v.y_span), keep_rot_out, &b_totals));
    if ((desc->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(enc, tbl, v, out_rows, ids, expert_to_slot, y, v.y_slot_s, v.y_tok_s, b_totals));
    }
    return FTQ_OK;
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl, const ftq_vulkan_moe_table *tbl_gate,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue_desc *epilogue,
    ftq_vulkan_buffer y) {
    if (!enc || !enc->recording || !tbl || tbl->owner != enc->owner || !desc || !epilogue) return FTQ_ERROR_INVALID_ARG;
    if ((desc->flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) return FTQ_ERROR_UNSUPPORTED;
    FTQ_VK_RETURN_IF_ERR(validate_vk_epilogue_header(epilogue, true));

    const bool is_glu = (epilogue->glu_op != FTQ_GLU_NONE);
    const bool packed = (epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
    if (!is_glu) {
        if (tbl_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE || packed) return FTQ_ERROR_INVALID_ARG;
    } else if (packed) {
        if (tbl_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((tbl->rows & 1u) != 0u) return FTQ_ERROR_BAD_SHAPE;
    } else {
        if (!tbl_gate || tbl_gate->owner != enc->owner) return FTQ_ERROR_INVALID_ARG;
        if (tbl_gate->rows != tbl->rows || tbl_gate->cols != tbl->cols || tbl_gate->n_slots != tbl->n_slots) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }

    const uint32_t out_rows = packed ? (tbl->rows / 2u) : tbl->rows;
    ValidatedMoeDesc v{};
    FTQ_VK_RETURN_IF_ERR(validate_moe_desc_and_buffers(
        enc->owner, tbl, desc, out_rows, ids, expert_to_slot, x, y, true, &v));
    if (tbl_gate && v.n_tokens > 0u) {
        FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(tbl_gate->blob_buf, y, v.y_span));
    }

    const uint32_t n_expert_entries = (v.n_logical_experts > 0u) ? v.n_logical_experts : tbl->n_slots;
    ResolvedVkBias rb{}, rgb{};
    FTQ_VK_RETURN_IF_ERR(validate_vk_bias_spec(
        enc->owner, epilogue->bias_kind, bias,
        epilogue->bias_row_stride_bytes, epilogue->bias_token_stride_bytes,
        out_rows, v.n_tokens ? v.n_tokens : 1u, v.top_k, n_expert_entries, true, &rb));
    FTQ_VK_RETURN_IF_ERR(validate_vk_bias_spec(
        enc->owner, epilogue->gate_bias_kind, gate_bias,
        epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
        out_rows, v.n_tokens ? v.n_tokens : 1u, v.top_k, n_expert_entries, true, &rgb));

    if (rb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y.offset, v.y_span)) {
        if (!(rb.buf.offset == y.offset && rb.kind == FTQ_BIAS_FULL && !is_glu &&
              rb.row_stride_elems == v.y_slot_s && rb.tok_stride_elems == v.y_tok_s)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (rgb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rgb.buf.offset, rgb.span_bytes, y.offset, v.y_span)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (v.n_tokens == 0u) return FTQ_OK;

    if (!is_glu && epilogue->bias_kind == FTQ_BIAS_NONE) {
        ftq_vulkan_buffer b_totals{};
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
            enc, tbl, v, ids, expert_to_slot, x, y, v.y_slot_s, v.y_tok_s,
            static_cast<uint32_t>(v.y_span), false, &b_totals));
        if ((desc->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
            FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(enc, tbl, v, out_rows, ids, expert_to_slot, y, v.y_slot_s, v.y_tok_s, b_totals));
        }
        return FTQ_OK;
    }

    bool need_tmp_up = is_glu ||
        (rb.buf.buffer == y.buffer && ftq_internal::byte_ranges_overlap(rb.buf.offset, rb.span_bytes, y.offset, v.y_span));
    ftq_vulkan_buffer y_up = y;
    uint32_t y_up_slot_s = v.y_slot_s;
    uint32_t y_up_tok_s  = v.y_tok_s;
    if (need_tmp_up) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * tbl->rows * sizeof(float), 16u, &y_up));
        y_up_slot_s = tbl->rows;
        y_up_tok_s  = v.top_k * tbl->rows;
    }
    ftq_vulkan_buffer b_totals{};
    FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
        enc, tbl, v, ids, expert_to_slot, x, y_up, y_up_slot_s, y_up_tok_s,
        static_cast<uint32_t>(y_up.size), false, &b_totals));

    ftq_vulkan_buffer y_gate = ftq_vulkan_buffer_null();
    uint32_t y_gate_slot_s = out_rows;
    uint32_t y_gate_tok_s  = v.top_k * out_rows;
    if (tbl_gate != nullptr) {
        FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
            enc, uint64_t(v.n_pairs) * out_rows * sizeof(float), 16u, &y_gate));
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
            enc, tbl_gate, v, ids, expert_to_slot, x, y_gate, y_gate_slot_s, y_gate_tok_s,
            static_cast<uint32_t>(y_gate.size), false));
    }

    encoder_compute_barrier(enc);
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(encode_vk_epilogue_dispatch(
        enc, epilogue, true, out_rows, v.n_tokens, v.top_k, tbl->n_slots, v.n_logical_experts,
        y_up, y_up_slot_s, y_up_tok_s,
        y_gate, y_gate_slot_s, y_gate_tok_s,
        rb, rgb,
        ids, v.ids_slot_s, v.ids_tok_s,
        expert_to_slot, smeta_buf,
        y, v.y_slot_s, v.y_tok_s));
    if ((desc->flags & FTQ_MOE_SKIP_MISSING) == 0u) {
        FTQ_VK_RETURN_IF_ERR(dispatch_moe_zero_missing(
            enc, tbl, v, out_rows, ids, expert_to_slot, y, v.y_slot_s, v.y_tok_s,
            (tbl_gate == nullptr) ? b_totals : ftq_vulkan_buffer_null()));
    }
    return FTQ_OK;
}

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    ftq_vulkan_buffer residual, uint64_t residual_row_stride_bytes,
    ftq_vulkan_buffer y, uint64_t y_row_stride_bytes) {
    if (!enc || !enc->recording || !tbl || tbl->owner != enc->owner || !desc) return FTQ_ERROR_INVALID_ARG;
    ftq_vulkan_ctx *ctx = enc->owner;

    // Validate desc with internal tight y layout first
    if (desc->y_slot_stride_bytes != 0ull || desc->y_token_stride_bytes != 0ull ||
        (desc->flags & (FTQ_MOE_SKIP_MISSING | FTQ_MOE_KEEP_ROT_OUT)) != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    ftq_moe_gemm_desc tmp_desc = *desc;
    tmp_desc.y_slot_stride_bytes = 0u;
    tmp_desc.y_token_stride_bytes = 0u;
    ValidatedMoeDesc v{};
    FTQ_VK_RETURN_IF_ERR(validate_moe_desc_and_buffers(
        ctx, tbl, &tmp_desc, tbl->rows, ids, expert_to_slot, x,
        ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, UINT64_MAX / 2u), false, &v));

    if (v.n_logical_experts > 0u) {
        if (expert_to_slot.buffer == VK_NULL_HANDLE || (expert_to_slot.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
        if (v.e2s_span > expert_to_slot.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
    } else if (expert_to_slot.buffer != VK_NULL_HANDLE || expert_to_slot.offset != 0u || expert_to_slot.size != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if ((probs_slot_stride_bytes & 3ull) != 0ull || (probs_token_stride_bytes & 3ull) != 0ull ||
        (residual_row_stride_bytes & 3ull) != 0ull || (y_row_stride_bytes & 3ull) != 0ull) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const uint64_t p_slot_b = probs_slot_stride_bytes ? probs_slot_stride_bytes : sizeof(float);
    const uint64_t min_ptok_b = uint64_t(v.top_k) * p_slot_b;
    const uint64_t p_tok_b = probs_token_stride_bytes ? probs_token_stride_bytes : min_ptok_b;
    if (p_slot_b < sizeof(float) || p_tok_b < min_ptok_b) return FTQ_ERROR_INVALID_ARG;

    const uint64_t min_row_b = uint64_t(tbl->rows) * sizeof(float);
    const uint64_t res_row_b = residual_row_stride_bytes ? residual_row_stride_bytes : min_row_b;
    const uint64_t y_row_b   = y_row_stride_bytes ? y_row_stride_bytes : min_row_b;
    if (y_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;

    const bool has_res = (residual.buffer != VK_NULL_HANDLE);
    if (!has_res && (residual.offset != 0u || residual.size != 0u || residual_row_stride_bytes != 0ull)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (has_res && res_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;

    if (v.n_tokens == 0u) return FTQ_OK;

    if (ids.buffer == VK_NULL_HANDLE || (ids.offset & 3u) != 0u || v.ids_span > ids.size) return FTQ_ERROR_INVALID_ARG;
    if (x.buffer == VK_NULL_HANDLE || (x.offset & 3u) != 0u || v.x_span > x.size) return FTQ_ERROR_INVALID_ARG;
    if (probs.buffer == VK_NULL_HANDLE || (probs.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (y.buffer == VK_NULL_HANDLE || (y.offset & 3u) != 0u) return FTQ_ERROR_INVALID_ARG;

    const uint64_t p_span = uint64_t(v.n_tokens - 1u) * p_tok_b + uint64_t(v.top_k - 1u) * p_slot_b + sizeof(float);
    const uint64_t y_span = uint64_t(v.n_tokens - 1u) * y_row_b + min_row_b;
    if (p_span > probs.size || y_span > y.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
    FTQ_VK_RETURN_IF_ERR(check_blob_dst_overlap_vk(tbl->blob_buf, y, y_span));
    if (has_res) {
        if ((residual.offset & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
        const uint64_t res_span = uint64_t(v.n_tokens - 1u) * res_row_b + min_row_b;
        if (res_span > residual.size) return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    ftq_vulkan_buffer tmp_y{};
    FTQ_VK_RETURN_IF_ERR(encoder_checkout_scratch(
        enc, uint64_t(v.n_pairs) * tbl->rows * sizeof(float), 16u, &tmp_y));
    FTQ_VK_RETURN_IF_ERR(dispatch_moe_table_gemm(
        enc, tbl, v, ids, expert_to_slot, x, tmp_y, tbl->rows, v.top_k * tbl->rows,
        static_cast<uint32_t>(tmp_y.size), false));

    encoder_compute_barrier(enc);

    auto bind_or_dummy = [&](ftq_vulkan_buffer b, uint64_t span, SsboBinding *out_b) -> ftq_status {
        if (b.buffer == VK_NULL_HANDLE) {
            return make_ssbo_binding(
                ctx, ftq_vulkan_buffer_make(ctx->dummy_buf.buffer, 0u, ctx->dummy_buf.size),
                ctx->dummy_buf.size, 4u, out_b);
        }
        return make_ssbo_binding(ctx, b, std::max<uint64_t>(span, 4u), 4u, out_b);
    };

    SsboBinding sb_tmpy{}, sb_probs{}, sb_res{}, sb_ids{}, sb_e2s{}, sb_smeta{}, sb_y{};
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, tmp_y, tmp_y.size, 16u, &sb_tmpy));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, probs, p_span, 4u, &sb_probs));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(residual, has_res ? residual.size : 4u, &sb_res));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, ids, v.ids_span, 4u, &sb_ids));
    FTQ_VK_RETURN_IF_ERR(bind_or_dummy(expert_to_slot, v.e2s_span, &sb_e2s));
    ftq_vulkan_buffer smeta_buf = ftq_vulkan_buffer_make(tbl->slot_meta_buf.buffer, 0u, tbl->slot_meta_buf.size);
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, smeta_buf, smeta_buf.size, 16u, &sb_smeta));
    FTQ_VK_RETURN_IF_ERR(make_ssbo_binding(ctx, y, y_span, 4u, &sb_y));

    struct RedPush {
        uint32_t tmp_y_off_elems;
        uint32_t probs_off_elems;
        uint32_t res_off_elems;
        uint32_t ids_off_elems;
        uint32_t e2s_off_elems;
        uint32_t y_off_elems;
        uint32_t rows;
        uint32_t n_tokens;
        uint32_t top_k;
        uint32_t n_slots;
        uint32_t n_logical;
        uint32_t ids_slot_s;
        uint32_t ids_tok_s;
        uint32_t probs_slot_s;
        uint32_t probs_tok_s;
        uint32_t res_row_s;
        uint32_t y_row_s;
        uint32_t has_residual;
    } rpush{};
    rpush.tmp_y_off_elems = sb_tmpy.byte_delta / 4u;
    rpush.probs_off_elems = sb_probs.byte_delta / 4u;
    rpush.res_off_elems   = sb_res.byte_delta / 4u;
    rpush.ids_off_elems   = sb_ids.byte_delta / 4u;
    rpush.e2s_off_elems   = sb_e2s.byte_delta / 4u;
    rpush.y_off_elems     = sb_y.byte_delta / 4u;
    rpush.rows     = tbl->rows;
    rpush.n_tokens = v.n_tokens;
    rpush.top_k    = v.top_k;
    rpush.n_slots  = tbl->n_slots;
    rpush.n_logical = v.n_logical_experts;
    rpush.ids_slot_s = v.ids_slot_s;
    rpush.ids_tok_s  = v.ids_tok_s;
    rpush.probs_slot_s = static_cast<uint32_t>(p_slot_b / 4ull);
    rpush.probs_tok_s  = static_cast<uint32_t>(p_tok_b / 4ull);
    rpush.res_row_s    = static_cast<uint32_t>(res_row_b / 4ull);
    rpush.y_row_s      = static_cast<uint32_t>(y_row_b / 4ull);
    rpush.has_residual = has_res ? 1u : 0u;

    VkDescriptorBufferInfo rbinds[7] = {
        sb_tmpy.info, sb_probs.info, sb_res.info, sb_ids.info,
        sb_e2s.info, sb_smeta.info, sb_y.info
    };
    return encoder_bind_and_dispatch(
        enc, ShaderId::MoeWeightedReduce, LayoutKind::Core8,
        nullptr, 0u, rbinds, 7u, &rpush, sizeof(rpush),
        (tbl->rows + 255u) / 256u, v.n_tokens, 1u);
}

} // extern "C"
