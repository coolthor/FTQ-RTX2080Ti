// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_webgpu_internal.hpp"

#include <cmath>
#include <cstring>
#include <vector>

using namespace ftq_webgpu_internal;

namespace {

struct ResolvedBias {
    uint32_t kind = FTQ_BIAS_NONE;
    uint64_t row_b = 0ull;
    uint64_t span_b = 0ull;
};

ftq_status validate_epilogue_header(const ftq_epilogue_desc *ep) {
    static_assert(sizeof(ftq_epilogue_desc) == 64u, "ftq_epilogue_desc must be 64 bytes");
    if (ep->struct_size < 64u || ep->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const auto *raw = reinterpret_cast<const uint8_t *>(ep);
    for (uint32_t i = 64u; i < ep->struct_size; ++i) {
        if (raw[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t known_flags =
        FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED | FTQ_EPILOGUE_EXT_UP;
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
    if (ep->bias_kind > FTQ_BIAS_FULL || ep->gate_bias_kind > FTQ_BIAS_FULL) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_bias_spec(uint32_t kind, bool has_ptr, uint64_t row_stride, uint64_t tok_stride,
                              uint32_t out_rows, uint32_t batch, ResolvedBias *out) {
    *out = ResolvedBias{};
    out->kind = kind;
    if (kind == FTQ_BIAS_NONE) {
        if (has_ptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (!has_ptr) return FTQ_ERROR_INVALID_ARG;
    const uint64_t min_row_b = uint64_t(out_rows) * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        out->span_b = min_row_b;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull || (tok_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint64_t eff_row_b = (row_stride == 0ull) ? min_row_b : row_stride;
    if (eff_row_b < min_row_b) return FTQ_ERROR_INVALID_ARG;
    if (tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
    if (batch > 1u && uint64_t(batch - 1u) > (UINT64_MAX - min_row_b) / eff_row_b) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    out->row_b = eff_row_b;
    out->span_b = (batch > 1u ? uint64_t(batch - 1u) * eff_row_b : 0ull) + min_row_b;
    return ((out->span_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) ? FTQ_ERROR_BAD_SHAPE : FTQ_OK;
}

float resolved_alpha(const ftq_epilogue_desc *ep) {
    if (ep->glu_op == FTQ_GLU_SWIGLU_OAI && ep->glu_alpha == 0.0f) return 1.702f;
    return ep->glu_alpha;
}

float resolved_limit(const ftq_epilogue_desc *ep) {
    if ((ep->glu_op == FTQ_GLU_SWIGLU_OAI || ep->glu_op == FTQ_GLU_SWIGLU_CLAMP) && ep->glu_limit == 0.0f) {
        return 7.0f;
    }
    return ep->glu_limit;
}

bool check_tensor_overlap(const ftq_webgpu_tensor *w, WGPUBuffer buf) {
    return buf == w->payload || buf == w->scales || buf == w->lut_h2 ||
           (w->signs_in && buf == w->signs_in) || (w->signs_out && buf == w->signs_out) ||
           (w->row_rates && buf == w->row_rates);
}

} // namespace

extern "C" {

ftq_status ftq_webgpu_encode_gemm_f32_with_epilogue(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const ftq_webgpu_tensor *w_gate,
    WGPUCommandEncoder enc, uint32_t batch,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_bias, size_t off_bias,
    WGPUBuffer buf_gate_bias, size_t off_gate_bias,
    const ftq_epilogue_desc *epilogue,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    if (!epilogue) {
        if (w_gate || buf_bias || buf_gate_bias) return FTQ_ERROR_INVALID_ARG;
        return ftq_webgpu_encode_gemm_f32(ctx, w, enc, batch, buf_x, off_x, x_row_stride_bytes,
                                          buf_y, off_y, y_row_stride_bytes, gemm_flags);
    }
    if (!ctx || !w || w->owner != ctx || !enc) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;

    ftq_status vs = validate_epilogue_header(epilogue);
    if (vs != FTQ_OK) return vs;

    const uint32_t glu_op = epilogue->glu_op;
    const bool is_packed = (epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPILOGUE_PACKED_SWAPPED) != 0u;
    const bool is_ext_up = (epilogue->flags & FTQ_EPILOGUE_EXT_UP) != 0u;
    const bool glu = (glu_op != FTQ_GLU_NONE) && !is_ext_up;
    const bool dual = glu && !is_packed;

    uint32_t out_rows = w->fmt.rows;
    if (!glu) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate || epilogue->gate_bias_kind != FTQ_BIAS_NONE || buf_gate_bias) return FTQ_ERROR_INVALID_ARG;
    } else if (is_packed) {
        if (w_gate) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
        // Packed GLU splits by 16-row tile boundary (or decodes full padded matrix if ROT_OUT or non-16-aligned).
    } else {
        if (!w_gate || w_gate->owner != ctx) return FTQ_ERROR_INVALID_ARG;
        if (w_gate->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    const uint32_t cols = w->fmt.cols;
    const ptrdiff_t eff_xs = (x_row_stride_bytes == 0) ? ptrdiff_t(size_t(cols) * 4u) : x_row_stride_bytes;
    const ptrdiff_t eff_ys = (y_row_stride_bytes == 0) ? ptrdiff_t(size_t(out_rows) * 4u) : y_row_stride_bytes;
    vs = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), cols, batch);
    if (vs != FTQ_OK) return vs;
    vs = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, batch);
    if (vs != FTQ_OK) return vs;
    if (uint64_t(eff_xs / ptrdiff_t(sizeof(float))) > uint64_t(UINT32_MAX) ||
        uint64_t(eff_ys / ptrdiff_t(sizeof(float))) > uint64_t(UINT32_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    if (!buf_bias && off_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    if (!buf_gate_bias && off_gate_bias != 0u) return FTQ_ERROR_INVALID_ARG;
    ResolvedBias rb{}, rgb{};
    vs = validate_bias_spec(epilogue->bias_kind, buf_bias != nullptr, epilogue->bias_row_stride_bytes,
                            epilogue->bias_token_stride_bytes, out_rows, batch, &rb);
    if (vs != FTQ_OK) return vs;
    vs = validate_bias_spec(epilogue->gate_bias_kind, buf_gate_bias != nullptr,
                            epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
                            out_rows, batch, &rgb);
    if (vs != FTQ_OK) return vs;
    if ((rb.row_b / sizeof(float)) > uint64_t(UINT32_MAX) ||
        (rgb.row_b / sizeof(float)) > uint64_t(UINT32_MAX)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    if (batch == 0u) return FTQ_OK;
    if (!buf_x || !buf_y || !has_storage_usage(buf_x) || !has_storage_usage(buf_y)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (buf_bias && !has_storage_usage(buf_bias)) return FTQ_ERROR_INVALID_ARG;
    if (buf_gate_bias && !has_storage_usage(buf_gate_bias)) return FTQ_ERROR_INVALID_ARG;
    if ((off_x & 3u) != 0u || (off_y & 3u) != 0u || (off_bias & 3u) != 0u || (off_gate_bias & 3u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (check_tensor_overlap(w, buf_y) || (dual && check_tensor_overlap(w_gate, buf_y))) {
        return FTQ_ERROR_INVALID_ARG;
    }

    size_t span_x = 0u, span_y = 0u;
    if (!compute_2d_span(batch, cols, sizeof(float), eff_xs, &span_x) ||
        !compute_2d_span(batch, out_rows, sizeof(float), eff_ys, &span_y)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    const uint64_t x_sz = wgpuBufferGetSize(buf_x);
    const uint64_t y_sz = wgpuBufferGetSize(buf_y);
    if (off_x > x_sz || span_x > x_sz - off_x || off_y > y_sz || span_y > y_sz - off_y) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    if (buf_bias) {
        const uint64_t b_sz = wgpuBufferGetSize(buf_bias);
        if (off_bias > b_sz || rb.span_b > b_sz - off_bias) return FTQ_ERROR_BUFFER_TOO_SMALL;
    }
    if (buf_gate_bias) {
        const uint64_t gb_sz = wgpuBufferGetSize(buf_gate_bias);
        if (off_gate_bias > gb_sz || rgb.span_b > gb_sz - off_gate_bias) return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    const bool bias_is_y_overlap =
        buf_bias && (buf_bias == buf_y) && ftq_internal::byte_ranges_overlap(off_bias, rb.span_b, off_y, span_y);
    if (bias_is_y_overlap) {
        if (!(off_bias == off_y && rb.kind == FTQ_BIAS_FULL && (is_ext_up ? FTQ_GLU_NONE : glu_op) == FTQ_GLU_NONE &&
              rb.row_b == uint64_t(eff_ys))) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (buf_gate_bias && (buf_gate_bias == buf_y) &&
        ftq_internal::byte_ranges_overlap(off_gate_bias, rgb.span_b, off_y, span_y)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    if (!glu && !is_ext_up && rb.kind == FTQ_BIAS_NONE) {
        return ftq_webgpu_encode_gemm_f32(ctx, w, enc, batch, buf_x, off_x, x_row_stride_bytes,
                                          buf_y, off_y, y_row_stride_bytes, gemm_flags);
    }

    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    const uint64_t branch_bytes = uint64_t(batch) * uint64_t(out_rows) * sizeof(float);
    if (branch_bytes > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;

    // Compute GEMM intermediate buffers into scratch so bias==y or x==y never alias during epilogue.
    WGPUBuffer u_tmp = nullptr;
    WGPUBuffer g_tmp = nullptr;
    WGPUBuffer bias_scratch = nullptr;
    WGPUBuffer gbias_scratch = nullptr;
    size_t u_off = 0u, g_off = 0u;
    uint32_t ld_u_elems = out_rows, ld_g_elems = out_rows;

    ftq_status st = FTQ_OK;
    if (is_packed) {
        const bool fast_slice = !w->signs_out && ((out_rows % 16u) == 0u);
        if (fast_slice) {
            u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
            g_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
            if (!u_tmp || !g_tmp) {
                if (u_tmp) wgpuBufferRelease(u_tmp);
                if (g_tmp) wgpuBufferRelease(g_tmp);
                return FTQ_ERROR_OUT_OF_MEMORY;
            }
            const uint32_t half_tiles = out_rows / 16u;
            const uint32_t u_tr_off = is_swapped ? 0u : half_tiles;
            const uint32_t g_tr_off = is_swapped ? half_tiles : 0u;
            st = encode_gemm_f32_slice(ctx, w, enc, batch, u_tr_off, out_rows,
                                       buf_x, off_x, eff_xs, u_tmp, 0u, 0, gemm_flags, false);
            if (st == FTQ_OK) {
                st = encode_gemm_f32_slice(ctx, w, enc, batch, g_tr_off, out_rows,
                                           buf_x, off_x, eff_xs, g_tmp, 0u, 0, gemm_flags, false);
            }
        } else {
            // Full packed GEMM [batch, 2*out_rows] into one scratch buffer, then split via offsets!
            const uint64_t full_bytes = uint64_t(batch) * uint64_t(w->fmt.rows) * sizeof(float);
            if (full_bytes > max_lim) return FTQ_ERROR_BUFFER_TOO_SMALL;
            u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, full_bytes, nullptr);
            if (!u_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
            st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, w->fmt.rows,
                                       buf_x, off_x, eff_xs, u_tmp, 0u, 0, gemm_flags, false);
            g_tmp = u_tmp;
            wgpuBufferAddRef(g_tmp);
            ld_u_elems = w->fmt.rows;
            ld_g_elems = w->fmt.rows;
            const size_t half_b = size_t(out_rows) * sizeof(float);
            u_off = is_swapped ? 0u : half_b;
            g_off = is_swapped ? half_b : 0u;
        }
    } else if (dual) {
        u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        g_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        if (!u_tmp || !g_tmp) {
            if (u_tmp) wgpuBufferRelease(u_tmp);
            if (g_tmp) wgpuBufferRelease(g_tmp);
            return FTQ_ERROR_OUT_OF_MEMORY;
        }
        st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, out_rows,
                                   buf_x, off_x, eff_xs, u_tmp, 0u, 0, gemm_flags, false);
        if (st == FTQ_OK) {
            st = encode_gemm_f32_slice(ctx, w_gate, enc, batch, 0u, out_rows,
                                       buf_x, off_x, eff_xs, g_tmp, 0u, 0, gemm_flags, false);
        }
    } else {
        u_tmp = create_buffer(ctx, WGPUBufferUsage_Storage, branch_bytes, nullptr);
        if (!u_tmp) return FTQ_ERROR_OUT_OF_MEMORY;
        st = encode_gemm_f32_slice(ctx, w, enc, batch, 0u, out_rows,
                                   buf_x, off_x, eff_xs, u_tmp, 0u, 0, gemm_flags, false);
    }

    WGPUBuffer bias_bind = (buf_bias && !bias_is_y_overlap) ? buf_bias : ctx->dummy_u32;
    WGPUBuffer gbias_bind = buf_gate_bias ? buf_gate_bias : ctx->dummy_u32;
    uint32_t bias_row_elems = uint32_t(rb.row_b / sizeof(float));
    uint32_t gbias_row_elems = uint32_t(rgb.row_b / sizeof(float));

    const uint32_t align = ctx->limits.minStorageBufferOffsetAlignment;
    const uint64_t max_bind = ctx->limits.maxStorageBufferBindingSize;
    AlignedBinding ab_u{}, ab_g{0ull, 16ull, 0u}, ab_b{0ull, 16ull, 0u}, ab_gb{0ull, 16ull, 0u}, ab_y{};

    // Stage non-overlapping same-WGPUBuffer bias/gate_bias into scratch to avoid RO+RW conflict on buf_y.
    if (st == FTQ_OK && buf_bias && !bias_is_y_overlap && buf_bias == buf_y) {
        const uint32_t b_rows = (rb.kind == FTQ_BIAS_BCAST) ? 1u : batch;
        const uint64_t b_tight = uint64_t(b_rows) * uint64_t(out_rows) * sizeof(float);
        if (b_tight > max_lim) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        } else {
            bias_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, b_tight, nullptr);
            if (!bias_scratch) {
                st = FTQ_ERROR_OUT_OF_MEMORY;
            } else {
                const uint32_t src_ld = (rb.kind == FTQ_BIAS_BCAST) ? out_rows : bias_row_elems;
                st = encode_f32_strided_pad(ctx, enc, buf_bias, off_bias, src_ld,
                                            bias_scratch, 0u, out_rows, b_rows, out_rows, out_rows);
                bias_bind = bias_scratch;
                bias_row_elems = out_rows;
                ab_b = AlignedBinding{0ull, b_tight, 0u};
            }
        }
    }
    if (st == FTQ_OK && buf_gate_bias && buf_gate_bias == buf_y) {
        const uint32_t gb_rows = (rgb.kind == FTQ_BIAS_BCAST) ? 1u : batch;
        const uint64_t gb_tight = uint64_t(gb_rows) * uint64_t(out_rows) * sizeof(float);
        if (gb_tight > max_lim) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        } else {
            gbias_scratch = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, gb_tight, nullptr);
            if (!gbias_scratch) {
                st = FTQ_ERROR_OUT_OF_MEMORY;
            } else {
                const uint32_t src_ld = (rgb.kind == FTQ_BIAS_BCAST) ? out_rows : gbias_row_elems;
                st = encode_f32_strided_pad(ctx, enc, buf_gate_bias, off_gate_bias, src_ld,
                                            gbias_scratch, 0u, out_rows, gb_rows, out_rows, out_rows);
                gbias_bind = gbias_scratch;
                gbias_row_elems = out_rows;
                ab_gb = AlignedBinding{0ull, gb_tight, 0u};
            }
        }
    }

    if (st == FTQ_OK) {
        const uint64_t u_span = uint64_t(batch - 1u) * uint64_t(ld_u_elems) * 4ull + uint64_t(out_rows) * 4ull;
        if (!make_aligned_binding(u_off, u_span, wgpuBufferGetSize(u_tmp), align, 4u, max_bind, &ab_u) ||
            !make_aligned_binding(off_y, span_y, y_sz, align, 4u, max_bind, &ab_y)) {
            st = FTQ_ERROR_BUFFER_TOO_SMALL;
        }
        if (st == FTQ_OK && g_tmp) {
            const uint64_t g_span = uint64_t(batch - 1u) * uint64_t(ld_g_elems) * 4ull + uint64_t(out_rows) * 4ull;
            if (!make_aligned_binding(g_off, g_span, wgpuBufferGetSize(g_tmp), align, 4u, max_bind, &ab_g)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
        if (st == FTQ_OK && buf_bias && !bias_is_y_overlap && !bias_scratch) {
            if (!make_aligned_binding(off_bias, rb.span_b, wgpuBufferGetSize(buf_bias), align, 4u, max_bind, &ab_b)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }
        if (st == FTQ_OK && buf_gate_bias && !gbias_scratch) {
            if (!make_aligned_binding(off_gate_bias, rgb.span_b, wgpuBufferGetSize(buf_gate_bias), align, 4u, max_bind, &ab_gb)) {
                st = FTQ_ERROR_BUFFER_TOO_SMALL;
            }
        }

        if (st == FTQ_OK) {
            UniformEpilogueCfg ecfg{};
            ecfg.glu_op = glu_op;
            ecfg.glu_alpha = resolved_alpha(epilogue);
            ecfg.glu_limit = resolved_limit(epilogue);
            ecfg.bias_kind = rb.kind;
            ecfg.gbias_kind = rgb.kind;
            ecfg.out_rows = out_rows;
            ecfg.batch = batch;
            ecfg.has_gate = glu ? 1u : 0u;
            ecfg.ld_u_elems = ld_u_elems;
            ecfg.ld_g_elems = ld_g_elems;
            ecfg.ld_y_elems = uint32_t(eff_ys / ptrdiff_t(sizeof(float)));
            ecfg.bias_row_elems = bias_row_elems;
            ecfg.gbias_row_elems = gbias_row_elems;
            ecfg.u_word_shift = ab_u.elem_shift;
            ecfg.g_word_shift = ab_g.elem_shift;
            ecfg.bias_word_shift = ab_b.elem_shift;
            ecfg.gbias_word_shift = ab_gb.elem_shift;
            ecfg.y_word_shift = ab_y.elem_shift;
            ecfg.u_from_y = 0u;
            ecfg.ext_up = is_ext_up ? 1u : 0u;

            const uint32_t kind = bias_is_y_overlap ? kPipeEpilogueInplace : kPipeEpilogueApply;
            CachedPipeline cp{};
            st = get_pipeline(ctx, PipelineKey{kind, 0, 0, 0, 0, 0, 0}, &cp);
            if (st == FTQ_OK) {
                WGPUBuffer ubuf = create_uniform_buffer(ctx, ecfg);
                if (!ubuf) {
                    st = FTQ_ERROR_OUT_OF_MEMORY;
                } else {
                    uint32_t gy = 1u, gz = 1u;
                    if (!plan_grid_1d((uint64_t(batch) + 3ull) / 4ull,
                                      ctx->limits.maxComputeWorkgroupsPerDimension, &gy, &gz)) {
                        st = FTQ_ERROR_BAD_SHAPE;
                    } else {
                        WGPUBuffer bufs[6] = {
                            u_tmp,
                            g_tmp ? g_tmp : ctx->dummy_u32,
                            bias_bind,
                            gbias_bind,
                            buf_y,
                            ubuf,
                        };
                        uint64_t offs[6] = {ab_u.offset, ab_g.offset, ab_b.offset, ab_gb.offset, ab_y.offset, 0ull};
                        uint64_t szs[6] = {ab_u.size, ab_g.size, ab_b.size, ab_gb.size, ab_y.size, sizeof(ecfg)};
                        st = dispatch_compute(ctx, enc, cp, bufs, offs, szs, 6u,
                                              (out_rows + 63u) / 64u, gy, gz);
                    }
                    wgpuBufferRelease(ubuf);
                }
            }
        }
    }

    if (bias_scratch) wgpuBufferRelease(bias_scratch);
    if (gbias_scratch) wgpuBufferRelease(gbias_scratch);
    if (u_tmp) wgpuBufferRelease(u_tmp);
    if (g_tmp) wgpuBufferRelease(g_tmp);
    return st;
}

ftq_status ftq_webgpu_gemm_f32_with_epilogue(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const ftq_webgpu_tensor *w_gate,
    uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    const void *bias, const void *gate_bias,
    const ftq_epilogue_desc *epilogue,
    float *y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags) {
    if (!epilogue) {
        if (w_gate || bias || gate_bias) return FTQ_ERROR_INVALID_ARG;
        return ftq_webgpu_gemm_f32(ctx, w, batch, x, x_row_stride_bytes, y, y_row_stride_bytes, gemm_flags);
    }
    if (!ctx || !w || w->owner != ctx) return FTQ_ERROR_INVALID_ARG;
    if (w->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_ERROR_UNSUPPORTED;

    ftq_status vs = validate_epilogue_header(epilogue);
    if (vs != FTQ_OK) return vs;

    const bool is_packed = (epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
    const bool is_ext_up = (epilogue->flags & FTQ_EPILOGUE_EXT_UP) != 0u;
    const bool glu = (epilogue->glu_op != FTQ_GLU_NONE) && !is_ext_up;
    uint32_t out_rows = w->fmt.rows;
    if (glu && is_packed) {
        if (w_gate) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
    } else if (glu) {
        if (!w_gate || w_gate->owner != ctx) return FTQ_ERROR_INVALID_ARG;
        if (w_gate->is_row_tile) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    } else {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate || epilogue->gate_bias_kind != FTQ_BIAS_NONE || gate_bias) return FTQ_ERROR_INVALID_ARG;
    }

    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_ERROR_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_ERROR_BAD_ALIGNMENT;
    const ptrdiff_t eff_xs = (x_row_stride_bytes == 0) ? ptrdiff_t(size_t(w->fmt.cols) * 4u) : x_row_stride_bytes;
    const ptrdiff_t eff_ys = (y_row_stride_bytes == 0) ? ptrdiff_t(size_t(out_rows) * 4u) : y_row_stride_bytes;
    vs = ftq_internal::validate_row_stride_bytes(eff_xs, sizeof(float), w->fmt.cols, batch);
    if (vs != FTQ_OK) return vs;
    vs = ftq_internal::validate_row_stride_bytes(eff_ys, sizeof(float), out_rows, batch);
    if (vs != FTQ_OK) return vs;

    ResolvedBias rb{}, rgb{};
    vs = validate_bias_spec(epilogue->bias_kind, bias != nullptr, epilogue->bias_row_stride_bytes,
                            epilogue->bias_token_stride_bytes, out_rows, batch, &rb);
    if (vs != FTQ_OK) return vs;
    vs = validate_bias_spec(epilogue->gate_bias_kind, gate_bias != nullptr,
                            epilogue->gate_bias_row_stride_bytes, epilogue->gate_bias_token_stride_bytes,
                            out_rows, batch, &rgb);
    if (vs != FTQ_OK) return vs;

    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;

    const uint64_t x_bytes = uint64_t(batch) * uint64_t(w->fmt.cols) * sizeof(float);
    const uint64_t y_bytes = uint64_t(batch) * uint64_t(out_rows) * sizeof(float);
    const uint64_t b_tight_bytes = bias
        ? uint64_t((rb.kind == FTQ_BIAS_BCAST) ? 1u : batch) * uint64_t(out_rows) * sizeof(float)
        : 0ull;
    const uint64_t gb_tight_bytes = gate_bias
        ? uint64_t((rgb.kind == FTQ_BIAS_BCAST) ? 1u : batch) * uint64_t(out_rows) * sizeof(float)
        : 0ull;
    const uint64_t max_lim = std::min(ctx->limits.maxBufferSize, ctx->limits.maxStorageBufferBindingSize);
    if (x_bytes > max_lim || y_bytes > max_lim || b_tight_bytes > max_lim || gb_tight_bytes > max_lim) {
        return FTQ_ERROR_BUFFER_TOO_SMALL;
    }

    auto pack_host_2d = [](const void *src, uint32_t nrows, uint32_t ncols, uint64_t row_b, std::vector<float> &out) {
        out.resize(size_t(nrows) * ncols);
        const auto *s8 = static_cast<const uint8_t *>(src);
        for (uint32_t r = 0u; r < nrows; ++r) {
            std::memcpy(out.data() + size_t(r) * ncols, s8 + size_t(r) * size_t(row_b), size_t(ncols) * sizeof(float));
        }
    };

    const bool bias_is_y =
        bias && ftq_internal::ranges_overlap(bias, rb.span_b, y, uint64_t(batch - 1u) * uint64_t(eff_ys) + uint64_t(out_rows) * 4ull);
    if (bias_is_y) {
        if (!(bias == y && rb.kind == FTQ_BIAS_FULL && (is_ext_up ? FTQ_GLU_NONE : epilogue->glu_op) == FTQ_GLU_NONE &&
              rb.row_b == uint64_t(eff_ys))) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    if (gate_bias && ftq_internal::ranges_overlap(gate_bias, rgb.span_b, y, uint64_t(batch - 1u) * uint64_t(eff_ys) + uint64_t(out_rows) * 4ull)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    std::vector<float> x_tight_v, b_tight_v, gb_tight_v;
    pack_host_2d(x, batch, w->fmt.cols, uint64_t(eff_xs), x_tight_v);

    if (bias) {
        if (rb.kind == FTQ_BIAS_BCAST) {
            b_tight_v.resize(out_rows);
            std::memcpy(b_tight_v.data(), bias, size_t(out_rows) * sizeof(float));
        } else {
            pack_host_2d(bias, batch, out_rows, rb.row_b, b_tight_v);
        }
    }
    if (gate_bias) {
        if (rgb.kind == FTQ_BIAS_BCAST) {
            gb_tight_v.resize(out_rows);
            std::memcpy(gb_tight_v.data(), gate_bias, size_t(out_rows) * sizeof(float));
        } else {
            pack_host_2d(gate_bias, batch, out_rows, rgb.row_b, gb_tight_v);
        }
    }

    ScopedErrorGuard err_guard(ctx->device);
    WGPUBuffer bx = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, x_bytes, x_tight_v.data());
    WGPUBuffer by = create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                  y_bytes, bias_is_y ? b_tight_v.data() : nullptr);
    WGPUBuffer stg = create_buffer(ctx, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, y_bytes, nullptr);
    WGPUBuffer bb = (bias && !bias_is_y)
        ? create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                        uint64_t(b_tight_v.size()) * sizeof(float), b_tight_v.data())
        : nullptr;
    WGPUBuffer bgb = gate_bias
        ? create_buffer(ctx, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                        uint64_t(gb_tight_v.size()) * sizeof(float), gb_tight_v.data())
        : nullptr;

    if (!bx || !by || !stg || (bias && !bias_is_y && !bb) || (gate_bias && !bgb)) {
        if (bx) wgpuBufferRelease(bx);
        if (by) wgpuBufferRelease(by);
        if (stg) wgpuBufferRelease(stg);
        if (bb) wgpuBufferRelease(bb);
        if (bgb) wgpuBufferRelease(bgb);
        return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_epilogue_desc tight_ep = *epilogue;
    tight_ep.struct_size = static_cast<uint32_t>(sizeof(ftq_epilogue_desc));
    tight_ep.bias_row_stride_bytes = 0ull;
    tight_ep.bias_token_stride_bytes = 0ull;
    tight_ep.gate_bias_row_stride_bytes = 0ull;
    tight_ep.gate_bias_token_stride_bytes = 0ull;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(ctx->device, nullptr);
    ftq_status st = enc
        ? ftq_webgpu_encode_gemm_f32_with_epilogue(
              ctx, w, w_gate, enc, batch, bx, 0u, 0,
              bias_is_y ? by : bb, 0u, bgb, 0u, &tight_ep, by, 0u, 0, gemm_flags)
        : FTQ_ERROR_BACKEND;
    if (st == FTQ_OK) {
        wgpuCommandEncoderCopyBufferToBuffer(enc, by, 0u, stg, 0u, y_bytes);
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
        if (eff_ys == ptrdiff_t(size_t(out_rows) * sizeof(float))) {
            st = provider_map_read_sync(ctx->device, stg, 0u, size_t(y_bytes), y);
        } else {
            std::vector<float> y_tmp(size_t(batch) * size_t(out_rows));
            st = provider_map_read_sync(ctx->device, stg, 0u, size_t(y_bytes), y_tmp.data());
            if (st == FTQ_OK) {
                auto *d8 = reinterpret_cast<uint8_t *>(y);
                for (uint32_t m = 0u; m < batch; ++m) {
                    std::memcpy(d8 + size_t(m) * size_t(eff_ys),
                                y_tmp.data() + size_t(m) * out_rows, size_t(out_rows) * sizeof(float));
                }
            }
        }
    }

    const ftq_status scope_st = err_guard.finish();
    if (st == FTQ_OK && scope_st != FTQ_OK) st = scope_st;
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by);
    wgpuBufferRelease(stg);
    if (bb) wgpuBufferRelease(bb);
    if (bgb) wgpuBufferRelease(bgb);
    return st;
}

} // extern "C"
