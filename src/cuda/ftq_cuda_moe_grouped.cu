// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace ftq_cuda_internal;

namespace {

constexpr unsigned kGroupedWarps = 4u;
constexpr unsigned kGroupedThreads = kGroupedWarps * 32u;
constexpr unsigned kEntryTile = 8u;

__device__ __forceinline__ uint16_t ld_le16_u8(const uint8_t *p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ld_le32_u8(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ uint64_t ld_le64_u8(const uint8_t *p) {
    return uint64_t(ld_le32_u8(p)) | (uint64_t(ld_le32_u8(p + 4)) << 32);
}

__device__ __forceinline__ float apply_grouped_glu_f32(uint32_t glu_op, float g, float u) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + expf(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g *
                   (1.0f + tanhf(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f)) * u;
        default:
            return u;
    }
}

__device__ __forceinline__ uint32_t parse_and_check_ftq1_header(
    const uint8_t *base,
    uint32_t cls_rows, uint32_t cls_cols, uint32_t cls_flags,
    uint16_t cls_rate_q3, uint8_t cls_lut_kind, uint8_t cls_scale_kind,
    uint16_t cls_lut_id, uint16_t cls_lut_version,
    uint64_t need_payload_bytes, uint64_t need_scales_bytes, float default_delta,
    const uint8_t **out_payload, const uint8_t **out_scales, float *out_fine_delta) {
    if ((reinterpret_cast<uintptr_t>(base) & 3u) != 0u) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 0u) != FTQ_MAGIC_U32) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 4u) != FTQ_FORMAT_VERSION) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 8u) != sizeof(ftq_format)) return FTQ_MOE_STATUS_BAD_HEADER;
    if (ld_le32_u8(base + 12u) != FTQ_ABI_VERSION) return FTQ_MOE_STATUS_BAD_HEADER;

    uint32_t rows = ld_le32_u8(base + 16u);
    uint32_t cols = ld_le32_u8(base + 20u);
    uint32_t flags = ld_le32_u8(base + 24u);
    uint16_t rate_q3 = ld_le16_u8(base + 28u);
    uint8_t lut_kind = base[30u];
    uint8_t scale_kind = base[31u];
    uint32_t fd_bits = ld_le32_u8(base + 32u);
    uint16_t lut_id = ld_le16_u8(base + 36u);
    uint16_t lut_ver = ld_le16_u8(base + 38u);
    uint64_t payload_bytes = ld_le64_u8(base + 40u);
    uint64_t scales_bytes = ld_le64_u8(base + 48u);
    uint32_t flags_ext = ld_le32_u8(base + 60u);

    if (rows != cls_rows || cols != cls_cols || flags != cls_flags ||
        rate_q3 != cls_rate_q3 || lut_kind != cls_lut_kind || scale_kind != cls_scale_kind ||
        lut_id != cls_lut_id || lut_ver != cls_lut_version || flags_ext != 0u) {
        return FTQ_MOE_STATUS_CLASS_MISMATCH;
    }
    if (payload_bytes != need_payload_bytes || scales_bytes != need_scales_bytes) {
        return FTQ_MOE_STATUS_BAD_HEADER;
    }
    const bool fd_bad = ((fd_bits & 0x7f800000u) == 0x7f800000u) ||
                        ((fd_bits & 0x80000000u) != 0u && (fd_bits & 0x7fffffffu) != 0u);
    if (fd_bad) return FTQ_MOE_STATUS_BAD_HEADER;

    *out_payload = base + 64u;
    *out_scales = base + 64u + ((need_payload_bytes + 15ull) & ~15ull);
    *out_fine_delta = ((fd_bits & 0x7fffffffu) != 0u) ? __uint_as_float(fd_bits) : default_delta;
    return 0u;
}

template<int NC_STATIC, int FB_STATIC>
__device__ __forceinline__ void accumulate_tile_warp(
    const uint8_t *payload_base, size_t tr_byte_offset, unsigned tc, unsigned tile_bytes,
    unsigned nc, unsigned n_coarse, unsigned fb, float fine_delta, float half_range,
    const uint32_t *lut_sm, unsigned lut_shift, unsigned lut_mask,
    unsigned lane, unsigned r0, unsigned i,
    const float (&x_sm)[kEntryTile][64], unsigned tc_rel, unsigned cnt,
    float (&acc)[4][kEntryTile]) {
    const uint32_t *words = reinterpret_cast<const uint32_t *>(
        payload_base + tr_byte_offset + size_t(tc) * size_t(tile_bytes));
    uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
    FineWarpWords fw = fb ? load_fine_warp_t<FB_STATIC>(words + n_coarse, fb, lane) : FineWarpWords{};
    const unsigned x_off = tc_rel * 16u + 2u * i;
    #pragma unroll
    for (unsigned k = 0u; k < 4u; ++k) {
        unsigned r = r0 + 4u * k;
        unsigned s = extract_state_warp_t<NC_STATIC>(w_lane, nc, n_coarse, 8u * r + i);
        unsigned ca = 0u, cb = 0u;
        if (fb) unpack_fine_pair_warp_t<FB_STATIC>(fw, fb, r, i, ca, cb);
        float2 w2 = emit_smem_f32(lut_sm, s, lut_shift, lut_mask);
        if (fb) {
            w2.x = fmaf(fine_delta, float(ca) - half_range, w2.x);
            w2.y = fmaf(fine_delta, float(cb) - half_range, w2.y);
        }
        #pragma unroll
        for (unsigned m = 0u; m < kEntryTile; ++m) {
            if (m < cnt) {
                acc[k][m] = fmaf(w2.x, x_sm[m][x_off], fmaf(w2.y, x_sm[m][x_off + 1u], acc[k][m]));
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, bool SCALE_FP16, int GLU_OP>
__global__ void __launch_bounds__(128) moe_grouped_blobs_f32_kernel(
    const void *const *d_group_ptrs,
    const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts,
    const int32_t *d_n_groups,
    const int32_t *d_entry_tok,
    const int32_t *d_entry_dst,
    const float *d_x,
    float *d_y,
    uint32_t *d_status,
    const uint32_t *d_lut_h2,
    unsigned lut_shift,
    unsigned lut_mask,
    uint32_t max_groups,
    uint32_t max_entries,
    uint32_t x_rows,
    uint32_t y_rows,
    uint32_t skip_missing,
    uint32_t rows,
    uint32_t cols,
    uint32_t pr,
    uint32_t pc,
    uint32_t nc_dyn,
    uint32_t fb_dyn,
    uint32_t tile_bytes,
    float default_delta,
    uint16_t rate_q3,
    uint8_t lut_kind,
    uint8_t scale_kind,
    uint16_t lut_id,
    uint16_t lut_version,
    uint64_t blob_offset_bytes,
    uint64_t gate_blob_offset_bytes,
    uint64_t need_payload_bytes,
    uint64_t need_scales_bytes,
    size_t x_stride_floats,
    size_t y_stride_floats) {
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float x_sm[kEntryTile][64];
    __shared__ int32_t sm_tok[kEntryTile];
    __shared__ int32_t sm_dst[kEntryTile];
    __shared__ const uint8_t *sm_pl[2];
    __shared__ const uint8_t *sm_sc[2];
    __shared__ float sm_fd[2];
    __shared__ uint32_t sm_hdr_err;
    __shared__ uint32_t sm_zero_only;
    __shared__ int32_t sm_start;
    __shared__ int32_t sm_end;

    const unsigned tid = threadIdx.x;
    const unsigned warp = tid >> 5;
    const unsigned lane = tid & 31u;
    const unsigned r0 = lane >> 3;
    const unsigned i = lane & 7u;

    {
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(d_lut_h2);
        uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
        const unsigned n_vec = (lut_mask + 1u) >> 2;
        for (unsigned idx = tid; idx < n_vec; idx += kGroupedThreads) {
            dst_lut[idx] = src_lut[idx];
        }
    }
    __syncthreads();

    uint32_t n_groups = max_groups;
    if (d_n_groups) {
        int32_t raw_ng = *d_n_groups;
        n_groups = (raw_ng <= 0) ? 0u : min(uint32_t(raw_ng), max_groups);
    }
    if (n_groups == 0u) return;

    const unsigned tr = blockIdx.y * kGroupedWarps + warp;
    const unsigned tr_total = pr >> 4;
    const bool active_warp = (tr < tr_total);
    const unsigned tpr = pc >> 4;
    const unsigned nc = (NC_STATIC > 0) ? unsigned(NC_STATIC) : nc_dyn;
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const unsigned n_coarse = nc >> 1;
    const float half_range = fb ? (0.5f * float((1u << fb) - 1u)) : 0.0f;
    const size_t tr_byte_offset = size_t(tr) * size_t(tpr) * size_t(tile_bytes);

    for (uint64_t g = blockIdx.x; g < uint64_t(n_groups); g += uint64_t(gridDim.x)) {
        __syncthreads();
        if (tid == 0u) {
            sm_hdr_err = 0u;
            sm_zero_only = 0u;
            sm_start = 0;
            sm_end = 0;
            int32_t st = d_group_starts[g];
            int32_t en = d_group_starts[g + 1u];
            if (st < 0 || en < st || uint32_t(en) > max_entries) {
                if (d_status) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
                sm_hdr_err = FTQ_MOE_STATUS_OOB_INDEX;
            } else if (en > st) {
                const void *gp = d_group_ptrs[g];
                const void *ggp = (GLU_OP != FTQ_GLU_NONE)
                    ? (d_gate_group_ptrs ? d_gate_group_ptrs[g] : gp)
                    : nullptr;
                if (gp == nullptr || (GLU_OP != FTQ_GLU_NONE && ggp == nullptr)) {
                    if (!skip_missing) {
                        sm_zero_only = 1u;
                        sm_start = st;
                        sm_end = en;
                    }
                } else {
                    const uint8_t *base_u = reinterpret_cast<const uint8_t *>(gp) + blob_offset_bytes;
                    uint32_t err = parse_and_check_ftq1_header(
                        base_u, rows, cols, 0u, rate_q3, lut_kind, scale_kind, lut_id, lut_version,
                        need_payload_bytes, need_scales_bytes, default_delta,
                        &sm_pl[0], &sm_sc[0], &sm_fd[0]);
                    if (GLU_OP != FTQ_GLU_NONE && err == 0u) {
                        const uint8_t *base_g = reinterpret_cast<const uint8_t *>(ggp) + gate_blob_offset_bytes;
                        err = parse_and_check_ftq1_header(
                            base_g, rows, cols, 0u, rate_q3, lut_kind, scale_kind, lut_id, lut_version,
                            need_payload_bytes, need_scales_bytes, default_delta,
                            &sm_pl[1], &sm_sc[1], &sm_fd[1]);
                    }
                    if (err != 0u) {
                        if (d_status) atomicOr(d_status, err);
                        sm_hdr_err = err;
                        if (!skip_missing) {
                            sm_zero_only = 1u;
                            sm_start = st;
                            sm_end = en;
                        }
                    } else {
                        sm_start = st;
                        sm_end = en;
                    }
                }
            }
        }
        __syncthreads();
        if (sm_end <= sm_start) continue;

        for (int32_t e0 = sm_start; e0 < sm_end; e0 += int32_t(kEntryTile)) {
            const unsigned cnt = min(kEntryTile, unsigned(sm_end - e0));
            __syncthreads();
            if (tid < cnt) {
                int32_t eid = e0 + int32_t(tid);
                int32_t tok = d_entry_tok ? d_entry_tok[eid] : eid;
                int32_t dst = d_entry_dst ? d_entry_dst[eid] : eid;
                bool tok_bad = (tok < 0) || (x_rows > 0u && uint32_t(tok) >= x_rows);
                bool dst_bad = (dst < 0) || (y_rows > 0u && uint32_t(dst) >= y_rows);
                if (tok_bad || dst_bad) {
                    if (d_status) atomicOr(d_status, FTQ_MOE_STATUS_OOB_INDEX);
                }
                sm_tok[tid] = (sm_zero_only != 0u || tok_bad || dst_bad) ? -1 : tok;
                sm_dst[tid] = (!dst_bad && ((sm_zero_only == 0u && !tok_bad) || !skip_missing)) ? dst : -1;
            }
            __syncthreads();

            if (sm_zero_only != 0u) {
                if (active_warp && i == 0u) {
                    #pragma unroll
                    for (unsigned k = 0u; k < 4u; ++k) {
                        unsigned row = tr * 16u + r0 + 4u * k;
                        if (row < rows) {
                            #pragma unroll
                            for (unsigned m = 0u; m < kEntryTile; ++m) {
                                if (m < cnt && sm_dst[m] >= 0) {
                                    d_y[size_t(sm_dst[m]) * y_stride_floats + row] = 0.0f;
                                }
                            }
                        }
                    }
                }
                continue;
            }

            const uint8_t *pl_up = sm_pl[0];
            const uint8_t *sc_up = sm_sc[0];
            const float fd_up = sm_fd[0];
            const uint8_t *pl_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_pl[1] : nullptr;
            const uint8_t *sc_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_sc[1] : nullptr;
            const float fd_gate = (GLU_OP != FTQ_GLU_NONE) ? sm_fd[1] : 0.0f;

            float acc_up[4][kEntryTile];
            float acc_gate[4][kEntryTile];
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                #pragma unroll
                for (unsigned m = 0u; m < kEntryTile; ++m) {
                    acc_up[k][m] = 0.0f;
                    if constexpr (GLU_OP != FTQ_GLU_NONE) acc_gate[k][m] = 0.0f;
                }
            }

            for (uint64_t k0 = 0u; k0 < uint64_t(pc); k0 += 64u) {
                __syncthreads();
                for (unsigned idx = tid; idx < cnt * 64u; idx += kGroupedThreads) {
                    unsigned m = idx >> 6;
                    unsigned c_loc = idx & 63u;
                    uint64_t col = k0 + uint64_t(c_loc);
                    int32_t tok = sm_tok[m];
                    x_sm[m][c_loc] = (tok >= 0 && col < uint64_t(cols)) ? d_x[size_t(tok) * x_stride_floats + size_t(col)] : 0.0f;
                }
                __syncthreads();

                if (active_warp) {
                    const unsigned tc_base = unsigned(k0 >> 4);
                    #pragma unroll
                    for (unsigned tc_rel = 0u; tc_rel < 4u; ++tc_rel) {
                        unsigned tc = tc_base + tc_rel;
                        if (tc < tpr) {
                            accumulate_tile_warp<NC_STATIC, FB_STATIC>(
                                pl_up, tr_byte_offset, tc, tile_bytes,
                                nc, n_coarse, fb, fd_up, half_range,
                                lut_sm, lut_shift, lut_mask, lane, r0, i,
                                x_sm, tc_rel, cnt, acc_up);
                            if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                accumulate_tile_warp<NC_STATIC, FB_STATIC>(
                                    pl_gate, tr_byte_offset, tc, tile_bytes,
                                    nc, n_coarse, fb, fd_gate, half_range,
                                    lut_sm, lut_shift, lut_mask, lane, r0, i,
                                    x_sm, tc_rel, cnt, acc_gate);
                            }
                        }
                    }
                }
            }

            if (active_warp) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    unsigned row = tr * 16u + r0 + 4u * k;
                    float sc_u = 0.0f;
                    float sc_g = 0.0f;
                    if (i == 0u && row < rows) {
                        sc_u = SCALE_FP16
                            ? read_value(reinterpret_cast<const uint16_t *>(sc_up)[row])
                            : reinterpret_cast<const float *>(sc_up)[row];
                        if constexpr (GLU_OP != FTQ_GLU_NONE) {
                            sc_g = SCALE_FP16
                                ? read_value(reinterpret_cast<const uint16_t *>(sc_gate)[row])
                                : reinterpret_cast<const float *>(sc_gate)[row];
                        }
                    }
                    #pragma unroll
                    for (unsigned m = 0u; m < kEntryTile; ++m) {
                        if (m < cnt) {
                            float vu = acc_up[k][m];
                            #pragma unroll
                            for (int d = 4; d >= 1; d >>= 1) {
                                vu += __shfl_xor_sync(full, vu, d);
                            }
                            float vg = 0.0f;
                            if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                vg = acc_gate[k][m];
                                #pragma unroll
                                for (int d = 4; d >= 1; d >>= 1) {
                                    vg += __shfl_xor_sync(full, vg, d);
                                }
                            }
                            if (i == 0u && row < rows) {
                                int32_t dst = sm_dst[m];
                                if (dst >= 0) {
                                    float out_v = 0.0f;
                                    if (sm_tok[m] >= 0) {
                                        float u_scaled = vu * sc_u;
                                        out_v = u_scaled;
                                        if constexpr (GLU_OP != FTQ_GLU_NONE) {
                                            float g_scaled = vg * sc_g;
                                            out_v = apply_grouped_glu_f32(unsigned(GLU_OP), g_scaled, u_scaled);
                                        }
                                    }
                                    d_y[size_t(dst) * y_stride_floats + row] = out_v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

ftq_status check_unknown_tail_zero(const void *p, size_t base_sz, size_t max_sz, uint32_t declared_sz) {
    if (declared_sz < base_sz || declared_sz > max_sz) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *bytes = reinterpret_cast<const uint8_t *>(p);
    for (size_t i = base_sz; i < declared_sz; ++i) {
        if (bytes[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    return FTQ_OK;
}

ftq_status validate_grouped_args(
    ftq_cuda_ctx *ctx,
    const ftq_moe_grouped_desc *desc,
    const ftq_epilogue_desc *epilogue,
    ftq_rate_spec *out_spec,
    uint32_t *out_glu_op) {
    static_assert(sizeof(ftq_moe_grouped_desc) == 104u, "ftq_moe_grouped_desc ABI");
    if (!ctx || !desc) return FTQ_ERROR_INVALID_ARG;
    FTQ_RETURN_IF_ERROR(check_unknown_tail_zero(desc, sizeof(ftq_moe_grouped_desc), 4096u, desc->struct_size));
    if (desc->reserved[0] != 0u || desc->reserved[1] != 0u || desc->reserved[2] != 0u) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->flags & ~(FTQ_GEMM_ALLOW_FP16 | FTQ_GEMM_ALLOW_W8A8 | FTQ_MOE_SKIP_MISSING)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (desc->max_entries > uint32_t(INT32_MAX - 8)) return FTQ_ERROR_INVALID_ARG;
    if ((desc->blob_offset_bytes & 7u) != 0u || (desc->gate_blob_offset_bytes & 7u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }

    const ftq_moe_class_desc &wc = desc->weight_class;
    if (wc.struct_size != sizeof(ftq_moe_class_desc)) return FTQ_ERROR_ABI_MISMATCH;
    if (wc.reserved[0] != 0u || wc.reserved[1] != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (wc.flags != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (wc.rows == 0u || wc.cols == 0u) return FTQ_ERROR_BAD_SHAPE;
    FTQ_RETURN_IF_ERROR(ftq_rate_info(wc.rate_q3, out_spec));
    if (wc.lut_kind > 3u || wc.lut_id != FTQ_LUT_ID_GAUSS_FIB || wc.lut_version != FTQ_LUT_VER_V1) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (wc.scale_kind != FTQ_SCALE_FP16 && wc.scale_kind != FTQ_SCALE_FP32) {
        return FTQ_ERROR_UNSUPPORTED;
    }

    if ((desc->x_row_stride_bytes & 3u) != 0u || (desc->y_row_stride_bytes & 3u) != 0u) {
        return FTQ_ERROR_BAD_ALIGNMENT;
    }
    if (desc->x_row_stride_bytes != 0u && desc->x_row_stride_bytes < uint64_t(wc.cols) * sizeof(float)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (desc->y_row_stride_bytes != 0u && desc->y_row_stride_bytes < uint64_t(wc.rows) * sizeof(float)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    uint32_t glu_op = FTQ_GLU_NONE;
    if (epilogue) {
        FTQ_RETURN_IF_ERROR(check_unknown_tail_zero(epilogue, sizeof(ftq_epilogue_desc), 4096u, epilogue->struct_size));
        if (epilogue->flags != FTQ_EPILOGUE_DEFAULT) return FTQ_ERROR_UNSUPPORTED;
        if (epilogue->bias_kind != FTQ_BIAS_NONE || epilogue->gate_bias_kind != FTQ_BIAS_NONE) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (epilogue->bias_dtype != 0u && epilogue->bias_dtype != FTQ_ACT_DTYPE_FP32) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        if (epilogue->bias_row_stride_bytes != 0u || epilogue->bias_token_stride_bytes != 0u ||
            epilogue->gate_bias_row_stride_bytes != 0u || epilogue->gate_bias_token_stride_bytes != 0u) {
            return FTQ_ERROR_UNSUPPORTED;
        }
        glu_op = epilogue->glu_op;
        if (glu_op != FTQ_GLU_NONE && glu_op != FTQ_GLU_SWIGLU &&
            glu_op != FTQ_GLU_GEGLU && glu_op != FTQ_GLU_GEGLU_ERF) {
            return FTQ_ERROR_UNSUPPORTED;
        }
    }
    if (glu_op == FTQ_GLU_NONE && desc->gate_blob_offset_bytes != 0u) {
        return FTQ_ERROR_INVALID_ARG;
    }
    *out_glu_op = glu_op;
    return FTQ_OK;
}

template<int NC_STATIC, int FB_STATIC, bool SCALE_FP16, int GLU_OP>
void launch_grouped_kernel(
    dim3 grid, cudaStream_t stream,
    const void *const *d_group_ptrs, const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts, const int32_t *d_n_groups,
    const int32_t *d_entry_tok, const int32_t *d_entry_dst,
    const float *d_x, float *d_y, uint32_t *d_status,
    const BuiltinLutCacheEntry *lut,
    const ftq_moe_grouped_desc *desc, const ftq_rate_spec &spec,
    uint32_t x_rows_eff, uint32_t y_rows_eff,
    uint32_t pr, uint32_t pc,
    uint64_t need_payload_bytes, uint64_t need_scales_bytes,
    size_t x_stride_floats, size_t y_stride_floats) {
    const ftq_moe_class_desc &wc = desc->weight_class;
    const uint32_t skip_missing = (desc->flags & FTQ_MOE_SKIP_MISSING) ? 1u : 0u;
    moe_grouped_blobs_f32_kernel<NC_STATIC, FB_STATIC, SCALE_FP16, GLU_OP><<<grid, kGroupedThreads, 0, stream>>>(
        d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
        d_x, d_y, d_status, lut->lut_h2.p, lut->lut_shift, lut->lut_mask,
        desc->max_groups, desc->max_entries, x_rows_eff, y_rows_eff, skip_missing, wc.rows, wc.cols, pr, pc,
        spec.nc, spec.fine_bits, spec.tile_bytes, spec.default_delta,
        wc.rate_q3, wc.lut_kind, wc.scale_kind, wc.lut_id, wc.lut_version,
        desc->blob_offset_bytes, desc->gate_blob_offset_bytes,
        need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
}

template<bool SCALE_FP16, int GLU_OP>
void dispatch_grouped_rate(
    dim3 grid, cudaStream_t stream,
    const void *const *d_group_ptrs, const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts, const int32_t *d_n_groups,
    const int32_t *d_entry_tok, const int32_t *d_entry_dst,
    const float *d_x, float *d_y, uint32_t *d_status,
    const BuiltinLutCacheEntry *lut,
    const ftq_moe_grouped_desc *desc, const ftq_rate_spec &spec,
    uint32_t x_rows_eff, uint32_t y_rows_eff,
    uint32_t pr, uint32_t pc,
    uint64_t need_payload_bytes, uint64_t need_scales_bytes,
    size_t x_stride_floats, size_t y_stride_floats) {
    if (spec.nc == 32u && spec.fine_bits == 0u) {
        launch_grouped_kernel<32, 0, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc,
            need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
    } else if (spec.nc == 34u && spec.fine_bits == 0u) {
        launch_grouped_kernel<34, 0, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc,
            need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
    } else if (spec.nc == 32u && spec.fine_bits == 1u) {
        launch_grouped_kernel<32, 1, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc,
            need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
    } else if (spec.nc == 32u && spec.fine_bits == 2u) {
        launch_grouped_kernel<32, 2, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc,
            need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
    } else {
        launch_grouped_kernel<0, -1, SCALE_FP16, GLU_OP>(
            grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups, d_entry_tok, d_entry_dst,
            d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc,
            need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
    }
}

} // namespace

extern "C" {

ftq_status ftq_cuda_moe_grouped_workspace_size(
    ftq_cuda_ctx *ctx,
    const ftq_moe_grouped_desc *desc,
    const ftq_epilogue_desc *epilogue,
    size_t *out_bytes,
    size_t *out_align) {
    if (!out_bytes || !out_align) return FTQ_ERROR_INVALID_ARG;
    *out_bytes = 0u;
    *out_align = 0u;
    ftq_rate_spec spec{};
    uint32_t glu_op = FTQ_GLU_NONE;
    FTQ_RETURN_IF_ERROR(validate_grouped_args(ctx, desc, epilogue, &spec, &glu_op));
    *out_align = 16u;
    return FTQ_OK;
}

ftq_status ftq_cuda_moe_grouped_gemm_f32_device(
    ftq_cuda_ctx *ctx,
    const ftq_moe_grouped_desc *desc,
    const ftq_epilogue_desc *epilogue,
    const void *const *d_group_ptrs,
    const void *const *d_gate_group_ptrs,
    const int32_t *d_group_starts,
    const int32_t *d_n_groups,
    const int32_t *d_entry_tok,
    const int32_t *d_entry_dst,
    const float *d_x,
    float *d_y,
    void * /*d_workspace*/,
    size_t /*workspace_bytes*/,
    uint32_t *d_status,
    void *cuda_stream) {
    ftq_rate_spec spec{};
    uint32_t glu_op = FTQ_GLU_NONE;
    FTQ_RETURN_IF_ERROR(validate_grouped_args(ctx, desc, epilogue, &spec, &glu_op));
    if (d_status && (reinterpret_cast<uintptr_t>(d_status) & 3u) != 0u) return FTQ_ERROR_BAD_ALIGNMENT;
    if (glu_op == FTQ_GLU_NONE && d_gate_group_ptrs != nullptr) return FTQ_ERROR_INVALID_ARG;
    if (glu_op != FTQ_GLU_NONE &&
        (d_gate_group_ptrs == nullptr || d_gate_group_ptrs == d_group_ptrs) &&
        desc->gate_blob_offset_bytes == desc->blob_offset_bytes) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (desc->max_groups == 0u || desc->max_entries == 0u) return FTQ_OK;
    if (d_entry_tok != nullptr && desc->x_rows == 0u) return FTQ_ERROR_INVALID_ARG;
    if (d_entry_dst != nullptr && desc->y_rows == 0u) return FTQ_ERROR_INVALID_ARG;
    if (!d_group_ptrs || !d_group_starts || !d_x || !d_y) return FTQ_ERROR_INVALID_ARG;

    const ftq_moe_class_desc &wc = desc->weight_class;
    ftq_format cls_fmt{};
    cls_fmt.rows = wc.rows;
    cls_fmt.cols = wc.cols;
    cls_fmt.flags = wc.flags;
    const uint32_t pr = ftq_internal::padded_rows_for(cls_fmt);
    const uint32_t pc = ftq_internal::padded_cols_for(cls_fmt);
    if (pr == 0u || pc == 0u) return FTQ_ERROR_BAD_SHAPE;
    const uint32_t tr_total = pr >> 4;
    const uint32_t row_blocks = (tr_total + kGroupedWarps - 1u) / kGroupedWarps;
    if (row_blocks == 0u || row_blocks > 65535u) return FTQ_ERROR_BAD_SHAPE;

    const uint64_t need_payload_bytes = uint64_t(pr / 16u) * uint64_t(pc / 16u) * uint64_t(spec.tile_bytes);
    const uint64_t need_scales_bytes = uint64_t(pr) * uint64_t(wc.scale_kind == FTQ_SCALE_FP32 ? 4u : 2u);
    const size_t x_stride_bytes = desc->x_row_stride_bytes ? size_t(desc->x_row_stride_bytes) : size_t(wc.cols) * sizeof(float);
    const size_t y_stride_bytes = desc->y_row_stride_bytes ? size_t(desc->y_row_stride_bytes) : size_t(wc.rows) * sizeof(float);
    const size_t x_stride_floats = x_stride_bytes / sizeof(float);
    const size_t y_stride_floats = y_stride_bytes / sizeof(float);
    const uint32_t x_rows_eff = (desc->x_rows > 0u) ? desc->x_rows : desc->max_entries;
    const uint32_t y_rows_eff = (desc->y_rows > 0u) ? desc->y_rows : desc->max_entries;
    {
        size_t tmp_span = 0u, need_x_bytes = size_t(wc.cols) * sizeof(float), need_y_bytes = size_t(wc.rows) * sizeof(float);
        if (x_rows_eff > 1u && (!ftq_internal::safe_mul_size(size_t(x_rows_eff - 1u), x_stride_bytes, &tmp_span) ||
                                tmp_span > SIZE_MAX - need_x_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
        if (y_rows_eff > 1u && (!ftq_internal::safe_mul_size(size_t(y_rows_eff - 1u), y_stride_bytes, &tmp_span) ||
                                tmp_span > SIZE_MAX - need_y_bytes)) {
            return FTQ_ERROR_INVALID_ARG;
        }
    }
    const uint64_t need_min_blob = 64ull + need_payload_bytes + need_scales_bytes;
    if (desc->blob_offset_bytes > UINT64_MAX - need_min_blob) return FTQ_ERROR_INVALID_ARG;
    if (glu_op != FTQ_GLU_NONE && desc->gate_blob_offset_bytes > UINT64_MAX - need_min_blob) return FTQ_ERROR_INVALID_ARG;

    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const BuiltinLutCacheEntry *lut = nullptr;
    FTQ_RETURN_IF_ERROR(get_builtin_lut_entry_nocapture(
        ctx, wc.lut_kind, wc.lut_id, wc.lut_version, stream, &lut));

    const uint32_t grid_x = (desc->grid_groups > 0u) ? std::min(desc->grid_groups, desc->max_groups) : desc->max_groups;
    dim3 grid(grid_x, row_blocks, 1u);

    const bool sc_fp16 = (wc.scale_kind == FTQ_SCALE_FP16);
    if (sc_fp16) {
        if (glu_op == FTQ_GLU_NONE) {
            dispatch_grouped_rate<true, FTQ_GLU_NONE>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else if (glu_op == FTQ_GLU_SWIGLU) {
            dispatch_grouped_rate<true, FTQ_GLU_SWIGLU>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else if (glu_op == FTQ_GLU_GEGLU) {
            dispatch_grouped_rate<true, FTQ_GLU_GEGLU>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else {
            dispatch_grouped_rate<true, FTQ_GLU_GEGLU_ERF>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        }
    } else {
        if (glu_op == FTQ_GLU_NONE) {
            dispatch_grouped_rate<false, FTQ_GLU_NONE>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else if (glu_op == FTQ_GLU_SWIGLU) {
            dispatch_grouped_rate<false, FTQ_GLU_SWIGLU>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else if (glu_op == FTQ_GLU_GEGLU) {
            dispatch_grouped_rate<false, FTQ_GLU_GEGLU>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        } else {
            dispatch_grouped_rate<false, FTQ_GLU_GEGLU_ERF>(grid, stream, d_group_ptrs, d_gate_group_ptrs, d_group_starts, d_n_groups,
                d_entry_tok, d_entry_dst, d_x, d_y, d_status, lut, desc, spec, x_rows_eff, y_rows_eff, pr, pc, need_payload_bytes, need_scales_bytes, x_stride_floats, y_stride_floats);
        }
    }
    return status(cudaGetLastError());
}

} // extern "C"
