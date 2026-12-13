// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

template<int NC, int FB, int LutBits, bool FullTile, bool SplitK = false, int H2_WARPS = 4, class X, class Y>
__global__ void __launch_bounds__(H2_WARPS * 32) gemv_h2(
    Weights w, const X *x, unsigned nx, Y *y, unsigned ny,
    float *splitk_partials = nullptr, uint32_t *splitk_counters = nullptr) {
    constexpr bool IsF32 = std::is_same<X, float>::value;
    __shared__ uint4 lut_vectors[FTQ_LUT_MAX_ENTRIES * sizeof(uint32_t) / sizeof(uint4)];
    const uint32_t *lut = reinterpret_cast<const uint32_t *>(lut_vectors);
    using FineSm = typename std::conditional<IsF32, FineStorageH2<0>, FineStorageH2<FB>>::type;
    __shared__ FineSm fs;
    __shared__ float partials[H2_WARPS][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    const unsigned tr = blockIdx.x;
    const bool tr_valid = (tr * 16u < ny);
    TileRowRate rate{};
    if constexpr (FullTile) {
        rate = w.fixed;
        rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
        if constexpr (LutBits > 0) {
            w.lut_shift = 31 - LutBits;
            w.lut_mask = (1u << LutBits) - 1u;
        }
    } else {
        if (tr_valid) rate = tile_row_rate(w, tr);
    }
    unsigned fb = (FB < 0) ? rate.fine_bits : unsigned(FB);
    unsigned nc = (NC > 0) ? unsigned(NC) : rate.nc;
    unsigned tw = (FB < 0 || NC == 0) ? (rate.tile_bytes / 4u) : unsigned(NC / 2 + 8 * FB);
    const uint4 *src = reinterpret_cast<const uint4 *>(w.lut_h2);
    unsigned vectors = (w.lut_mask + 1u) * sizeof(uint32_t) / sizeof(uint4);
    for (unsigned i = tid; i < vectors; i += unsigned(H2_WARPS) * 32u) lut_vectors[i] = src[i];
    if constexpr (!IsF32 && FB != 0) {
        if constexpr (FB < 0) {
            init_fine_tables_h2(fs.ft, 1u, tid);
            init_fine_tables_h2(fs.ft, 2u, tid);
            init_fine_tables_h2(fs.ft, 3u, tid);
            init_fine_tables_h2(fs.ft, 4u, tid);
        } else {
            init_fine_tables_h2(fs.ft, fb, tid);
        }
    }
    __syncthreads();

    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16u;
    unsigned first_beg = warp * 2u;
    unsigned first_end = tiles;
    if constexpr (SplitK) {
        const unsigned pairs = tiles >> 1u;
        const unsigned pair_beg = (pairs * blockIdx.y) / gridDim.y;
        const unsigned pair_end = (pairs * (blockIdx.y + 1u)) / gridDim.y;
        first_beg = (pair_beg << 1u) + warp * 2u;
        first_end = pair_end << 1u;
    }
    float coarse = 0.0f, low = 0.0f, high = 0.0f;
    if (tr_valid) {
        for (unsigned first = first_beg; first < first_end; first += unsigned(H2_WARPS) * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            if constexpr (FullTile) {
                unsigned states[8];
                Planes planes;
                if constexpr (IsF32 && NC > 0 && FB >= 0) {
                    load_tile_pair_coalesced<NC, FB>(base, first, lane, r, nullptr, states, planes);
                } else {
#if __CUDA_ARCH__ == 890
                    if constexpr (NC == 32 && FB == 4) {
                        const uint32_t *pair = base + size_t(first) * tw + lane;
                        uint32_t a = pair[0], b = pair[32], c = pair[64];
                        uint32_t curr = lane < 16u ? a : b;
                        planes.lo = __shfl_xor_sync(full, lane < 16u ? c : a, 16);
                        planes.hi = lane < 16u ? b : c;
                        unsigned prev_lane = (lane & 16u) | ((r - 1u) & 15u);
                        uint32_t prev = __shfl_sync(full, curr, prev_lane);
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i)
                            states[i] = __funnelshift_r(curr, prev, 28u - 4u * i) & 0xffffu;
                    } else
#endif
                    {
                        planes = load_planes(tile + nc / 2u, fb, r);
                        load_states_halfwarp<NC, true>(base, tw, first, tiles, r, nc, states);
                    }
                }
                if constexpr (IsF32) {
                    dot_tile_f32_fast<FB, true>(x + tc * 16u, 16u, lut, states, planes, fb, w, coarse, low, high);
                } else {
                    dot_tile_h2<FB, true>(x + tc * 16u, 16u, lut, fs, states, planes, fb, w, coarse, low, high);
                }
            } else {
                unsigned states[8];
                Planes planes{};
                if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
                load_states_halfwarp<NC, false>(base, tw, first, tiles, r, nc, states);
                if (tc < tiles && tc * 16u < nx) {
                    if constexpr (IsF32) {
                        dot_tile_f32_fast<FB, false>(x + tc * 16u, nx - tc * 16u, lut, states, planes, fb, w,
                                                     coarse, low, high);
                    } else {
                        dot_tile_h2<FB, false>(x + tc * 16u, nx - tc * 16u, lut, fs, states, planes, fb, w,
                                               coarse, low, high);
                    }
                }
            }
        }
        if (fb) coarse += (IsF32 ? 0.5f * rate.fine_delta : rate.fine_delta) * (low + (fb >= 4u ? 16.0f : 4.0f) * high);
        coarse += __shfl_xor_sync(full, coarse, 16);
    }
    if (lane < 16u) partials[warp][r] = tr_valid ? coarse : 0.0f;
    __syncthreads();
    if constexpr (SplitK) {
        if (splitk_partials && splitk_counters) {
            __shared__ unsigned is_last_cta;
            if (warp == 0u && lane < 16u) {
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
                splitk_partials[(size_t(tr) * gridDim.y + blockIdx.y) * 16u + r] = sum;
            }
            __syncthreads();
            if (tid == 0u) {
                __threadfence();
                unsigned old = atomicAdd(&splitk_counters[tr], 1u);
                bool last = (old == gridDim.y - 1u);
                if (last) atomicExch(&splitk_counters[tr], 0u);
                is_last_cta = last ? 1u : 0u;
            }
            __syncthreads();
            if (is_last_cta && warp == 0u && lane < 16u) {
                unsigned row = tr * 16u + r;
                if (row < ny) {
                    const float *p_tr = splitk_partials + size_t(tr) * gridDim.y * 16u + r;
                    float total = 0.0f;
                    for (unsigned sk = 0u; sk < gridDim.y; ++sk) {
                        total += __ldcg(p_tr + size_t(sk) * 16u);
                    }
                    write_value(y + row, total * w.scales[row]);
                }
            }
            return;
        }
    }
    if (tr_valid && warp == 0u && lane < 16u) {
        unsigned row = tr * 16u + r;
        if (row < ny) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < H2_WARPS; ++k) sum += partials[k][r];
            float val = sum * w.scales[row];
            if constexpr (SplitK) {
                if constexpr (std::is_same<Y, float>::value) {
                    atomicAdd(reinterpret_cast<float *>(y + row), val);
                }
            } else {
                write_value(y + row, val);
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, bool FullTile, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_f16_mma(
    Weights w, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales,
    size_t x_scale_stride_elems, bool ieee_f64_epilogue) {
    static_assert(N_CHUNKS == 1 || N_CHUNKS == 2 || N_CHUNKS == 4, "N_CHUNKS must be 1, 2, or 4");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    constexpr unsigned PARTIAL_M = (BM < 16u) ? BM : 16u;
    constexpr unsigned CH_STEP = (N_CHUNKS < 2) ? unsigned(N_CHUNKS) : 2u;
    constexpr unsigned PASSES = unsigned(N_CHUNKS) / CH_STEP;
    struct SharedMma {
        uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
        float partials[WARPS][16][PARTIAL_M];
    };
    __shared__ SharedMma sh;
    load_lut_h2_smem<gemv_threads>(sh.lut_sm, w);

    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    TileRowRate rate{};
    unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
    size_t row_off = 0u;
    unsigned tile_bytes = 0u;
    float fine_delta = 0.0f;
    if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
        row_off = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
        fine_delta = w.fixed.fine_delta;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
        nc_dyn = rate.nc;
        fb_dyn = rate.fine_bits;
        n_coarse = rate.nc >> 1;
        row_off = rate.byte_offset;
        tile_bytes = rate.tile_bytes;
        fine_delta = rate.fine_delta;
    }
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
    unsigned tiles = w.pc / 16u;

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        float c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
        }

        for (unsigned tc = warp; tc < tiles; tc += WARPS) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, n_coarse, lane);
            FineWarpWords fw{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw = load_fine_warp_t<FB_STATIC>(
                    words + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * gid + t);
            unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * (gid + 8u) + t);
            unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * gid + (t + 4u));
            unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, nc_dyn, n_coarse, 8u * (gid + 8u) + (t + 4u));

            uint32_t a0 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s0, fw, fb, gid,      t,      w.lut_shift, w.lut_mask, fine_delta, half_range);
            uint32_t a1 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s1, fw, fb, gid + 8u, t,      w.lut_shift, w.lut_mask, fine_delta, half_range);
            uint32_t a2 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s2, fw, fb, gid,      t + 4u, w.lut_shift, w.lut_mask, fine_delta, half_range);
            uint32_t a3 = decode_mma_a_pair_h2<FB_STATIC>(sh.lut_sm, s3, fw, fb, gid + 8u, t + 4u, w.lut_shift, w.lut_mask, fine_delta, half_range);

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                uint64_t m_tok = m0 + uint64_t(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_tok < uint64_t(batch)) {
                    const uint16_t *xm = x + ptrdiff_t(m_tok) * ld_x;
                    if constexpr (FullTile) {
                        b0 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t);
                        b1 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t + 8u);
                    } else {
                        b0 = load_h2_guarded(xm, tc * 16u + 2u * t, nx);
                        b1 = load_h2_guarded(xm, tc * 16u + 2u * t + 8u, nx);
                    }
                }
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (unsigned pass = 0u; pass < PASSES; ++pass) {
            __syncthreads();
            #pragma unroll
            for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
                unsigned ch = pass * CH_STEP + sub;
                unsigned m_off = sub * 8u;
                sh.partials[warp][gid][m_off + 2u * t]          = c[ch][0];
                sh.partials[warp][gid][m_off + 2u * t + 1u]     = c[ch][1];
                sh.partials[warp][gid + 8u][m_off + 2u * t]     = c[ch][2];
                sh.partials[warp][gid + 8u][m_off + 2u * t + 1u]= c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned row = blockIdx.x * 16u + r_loc;
                uint64_t m_glob = m0 + uint64_t(pass) * 16u + m_loc;
                if (m_glob < uint64_t(batch) && row < ny) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += sh.partials[k][r_loc][m_loc];
                    if (std::is_same<Y, double>::value || ieee_f64_epilogue) {
                        double v_d = __dmul_rn(f32_to_f64_ieee(sum), f32_to_f64_ieee(w.scales[row]));
                        if (x_scales) v_d = __dmul_rn(v_d, f32_to_f64_ieee(x_scales[size_t(m_glob) * x_scale_stride_elems]));
                        write_epilogue_value(y + ptrdiff_t(m_glob) * ld_y + row, v_d);
                    } else {
                        float sx = x_scales ? x_scales[size_t(m_glob) * x_scale_stride_elems] : 1.0f;
                        write_value(y + ptrdiff_t(m_glob) * ld_y + row, sum * w.scales[row] * sx);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template<int NC_STATIC, int FB_STATIC, bool FullTile, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_w8a8_mma(
    Weights w, uint32_t batch, const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    Y *y, ptrdiff_t ld_y, unsigned ny, bool ieee_f64_epilogue) {
    static_assert(N_CHUNKS == 1 || N_CHUNKS == 2 || N_CHUNKS == 4 || N_CHUNKS == 8,
                  "N_CHUNKS must be 1, 2, 4, or 8");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    constexpr unsigned PARTIAL_M = (BM < 16u) ? BM : 16u;
    constexpr unsigned CH_STEP = (N_CHUNKS < 2) ? unsigned(N_CHUNKS) : 2u;
    constexpr unsigned PASSES = unsigned(N_CHUNKS) / CH_STEP;
    struct SharedW8A8Mma {
        uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
        int32_t partials[WARPS][16][PARTIAL_M];
    };
    __shared__ SharedW8A8Mma sh;
    load_lut_i8_signed_smem<gemv_threads>(sh.lut_signed, w);

    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    TileRowRate rate{};
    unsigned nc_dyn = 0u, fb_dyn = 0u, n_coarse = 0u;
    size_t row_off = 0u;
    unsigned tile_bytes = 0u;
    float fine_delta = 0.0f;
    if constexpr (NC_STATIC > 0 && FB_STATIC >= 0) {
        row_off = size_t(blockIdx.x) * w.tile_row_pitch_bytes;
        tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
        fine_delta = w.fixed.fine_delta;
    } else {
        rate = tile_row_rate(w, blockIdx.x);
        nc_dyn = rate.nc;
        fb_dyn = rate.fine_bits;
        n_coarse = rate.nc >> 1;
        row_off = rate.byte_offset;
        tile_bytes = rate.tile_bytes;
        fine_delta = rate.fine_delta;
    }
    const unsigned fb = (FB_STATIC >= 0) ? unsigned(FB_STATIC) : fb_dyn;
    const int half_step = fb ? __float2int_rn(fine_delta * 32.0f) : 0;
    const int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
    unsigned tiles = w.pc / 16u;

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        int32_t c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
        }

        for (unsigned tc2 = warp * 2u; tc2 < tiles; tc2 += WARPS * 2u) {
            const uint32_t *words0 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2) * tile_bytes);
            uint32_t w_lane0 = load_coarse_word_warp_t<NC_STATIC>(words0, n_coarse, lane);
            FineWarpWords fw0{};
            if constexpr (FB_STATIC != 0) {
                if (fb) fw0 = load_fine_warp_t<FB_STATIC>(
                    words0 + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
            }
            unsigned s0_lo = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * gid + 2u * t);
            unsigned s0_hi = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * gid + 2u * t + 1u);
            unsigned s1_lo = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t);
            unsigned s1_hi = extract_state_warp_t<NC_STATIC>(w_lane0, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

            uint16_t p0_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s0_lo, fw0, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p0_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s0_hi, fw0, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s1_lo, fw0, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint16_t p1_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                sh.lut_signed, s1_hi, fw0, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
            uint32_t a0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
            uint32_t a1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);

            uint32_t a2 = 0u, a3 = 0u;
            if (FullTile || (tc2 + 1u < tiles)) {
                const uint32_t *words1 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2 + 1u) * tile_bytes);
                uint32_t w_lane1 = load_coarse_word_warp_t<NC_STATIC>(words1, n_coarse, lane);
                FineWarpWords fw1{};
                if constexpr (FB_STATIC != 0) {
                    if (fb) fw1 = load_fine_warp_t<FB_STATIC>(
                        words1 + ((NC_STATIC > 0) ? unsigned(NC_STATIC >> 1) : n_coarse), fb, lane);
                }
                unsigned s2_lo = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * gid + 2u * t);
                unsigned s2_hi = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * gid + 2u * t + 1u);
                unsigned s3_lo = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t);
                unsigned s3_hi = extract_state_warp_t<NC_STATIC>(w_lane1, nc_dyn, n_coarse, 8u * (gid + 8u) + 2u * t + 1u);

                uint16_t p2_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                    sh.lut_signed, s2_lo, fw1, fb, gid, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p2_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                    sh.lut_signed, s2_hi, fw1, fb, gid, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_lo = decode_mma_i8_pair_u16<FB_STATIC>(
                    sh.lut_signed, s3_lo, fw1, fb, gid + 8u, 2u * t, w.lut_shift, w.lut_mask, half_step, lf_m1);
                uint16_t p3_hi = decode_mma_i8_pair_u16<FB_STATIC>(
                    sh.lut_signed, s3_hi, fw1, fb, gid + 8u, 2u * t + 1u, w.lut_shift, w.lut_mask, half_step, lf_m1);
                a2 = uint32_t(p2_lo) | (uint32_t(p2_hi) << 16);
                a3 = uint32_t(p3_lo) | (uint32_t(p3_hi) << 16);
            }

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                uint64_t m_tok = m0 + uint64_t(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_tok < uint64_t(batch)) {
                    const int8_t *qm = q_x + size_t(m_tok) * qx_row_stride_bytes + tc2 * 16u + 4u * t;
                    b0 = *reinterpret_cast<const uint32_t *>(qm);
                    b1 = *reinterpret_cast<const uint32_t *>(qm + 16u);
                }
                mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
            }
        }

        #pragma unroll
        for (unsigned pass = 0u; pass < PASSES; ++pass) {
            __syncthreads();
            #pragma unroll
            for (unsigned sub = 0u; sub < CH_STEP; ++sub) {
                unsigned ch = pass * CH_STEP + sub;
                unsigned m_off = sub * 8u;
                sh.partials[warp][gid][m_off + 2u * t]           = c[ch][0];
                sh.partials[warp][gid][m_off + 2u * t + 1u]      = c[ch][1];
                sh.partials[warp][gid + 8u][m_off + 2u * t]      = c[ch][2];
                sh.partials[warp][gid + 8u][m_off + 2u * t + 1u] = c[ch][3];
            }
            __syncthreads();
            if (tid < 16u * PARTIAL_M) {
                unsigned r_loc = tid / PARTIAL_M;
                unsigned m_loc = tid % PARTIAL_M;
                unsigned row = blockIdx.x * 16u + r_loc;
                uint64_t m_glob = m0 + uint64_t(pass) * 16u + m_loc;
                if (m_glob < uint64_t(batch) && row < ny) {
                    int64_t sum = 0;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += int64_t(sh.partials[k][r_loc][m_loc]);
                    if (std::is_same<Y, double>::value || ieee_f64_epilogue) {
                        double v_d = __dmul_rn(
                            __dmul_rn(
                                __dmul_rn(double(sum), double(ftq_internal::FTQ_INT8_DYADIC_SCALE)),
                                f32_to_f64_ieee(w.scales[row])),
                            f32_to_f64_ieee(x_scales[size_t(m_glob) * x_scale_stride_elems]));
                        if (x_scale_post) {
                            v_d = __dmul_rn(v_d, f32_to_f64_ieee(x_scale_post[size_t(m_glob) * x_scale_post_stride_elems]));
                        }
                        write_epilogue_value(y + ptrdiff_t(m_glob) * ld_y + row, v_d);
                    } else {
                        float sx = x_scales[size_t(m_glob) * x_scale_stride_elems];
                        if (x_scale_post) sx *= x_scale_post[size_t(m_glob) * x_scale_post_stride_elems];
                        float v_f = float(sum) * ftq_internal::FTQ_INT8_DYADIC_SCALE * w.scales[row] * sx;
                        write_value(y + ptrdiff_t(m_glob) * ld_y + row, v_f);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// BN=128 (8 warps x 16 rows) direct-tile MMA kernels: no partials smem or epilogue barriers.
template<int N_CHUNKS, class Y>
static __device__ __forceinline__ void write_w8a8_mma_chunks(
    const int32_t (&c)[N_CHUNKS][4], uint64_t m_base, uint32_t batch,
    unsigned row0, unsigned row1, unsigned ny, float ws0, float ws1,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    Y *y, ptrdiff_t ld_y, unsigned t) {
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        const uint64_t m_even = m_base + uint64_t(ch) * 8u + 2u * t;
        const uint64_t m_odd  = m_even + 1u;
        if (m_even < uint64_t(batch)) {
            float sx = x_scales[size_t(m_even) * x_scale_stride_elems];
            if (x_scale_post) sx *= x_scale_post[size_t(m_even) * x_scale_post_stride_elems];
            if (row0 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row0, float(c[ch][0]) * ws0 * sx);
            if (row1 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row1, float(c[ch][2]) * ws1 * sx);
        }
        if (m_odd < uint64_t(batch)) {
            float sx = x_scales[size_t(m_odd) * x_scale_stride_elems];
            if (x_scale_post) sx *= x_scale_post[size_t(m_odd) * x_scale_post_stride_elems];
            if (row0 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row0, float(c[ch][1]) * ws0 * sx);
            if (row1 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row1, float(c[ch][3]) * ws1 * sx);
        }
    }
}

template<int NC_STATIC, int FB_STATIC>
static __device__ __forceinline__ void decode_w8_tile_pairs(
    const uint32_t *words, const uint16_t *lut_signed, unsigned fb,
    unsigned lut_shift, unsigned lut_mask, int fine_base, int fine_step,
    unsigned lane, unsigned gid, unsigned t, uint32_t &out0, uint32_t &out1) {
    uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
    FineRowWords fr0{}, fr1{};
    if constexpr (FB_STATIC != 0) {
        FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
        fr0 = load_fine_row_warp_t<FB_STATIC, false>(fw, fb, gid, t >= 2u);
        fr1 = load_fine_row_warp_t<FB_STATIC, false>(fw, fb, gid + 8u, t >= 2u);
    }
    unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
    extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + 2u * t, s0_lo, s0_hi);
    extract_state_pair_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
    uint16_t p0_lo = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s0_lo, fr0, fb, 2u * t,      lut_shift, lut_mask, fine_base, fine_step);
    uint16_t p0_hi = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s0_hi, fr0, fb, 2u * t + 1u, lut_shift, lut_mask, fine_base, fine_step);
    uint16_t p1_lo = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s1_lo, fr1, fb, 2u * t,      lut_shift, lut_mask, fine_base, fine_step);
    uint16_t p1_hi = decode_mma_i8_pair_fast_u16<FB_STATIC>(lut_signed, s1_hi, fr1, fb, 2u * t + 1u, lut_shift, lut_mask, fine_base, fine_step);
    out0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
    out1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);
}

template<int NC_STATIC, int FB_STATIC, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256) gemm_f16_mma_bn128(
    Weights w, unsigned pr, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales,
    size_t x_scale_stride_elems) {
    static_assert(N_CHUNKS == 4, "N_CHUNKS must be 4");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    load_lut_h2_smem<gemv_threads>(lut_sm, w);

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned tr = blockIdx.x * WARPS + warp;
    if (tr >= (pr >> 4u)) return;

    const unsigned gid = lane >> 2, t = lane & 3u;
    const size_t row_off = size_t(tr) * w.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const float fine_delta = w.fixed.fine_delta;
    const float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
    const unsigned tiles = w.pc / 16u;
    const unsigned row0 = tr * 16u + gid;
    const unsigned row1 = row0 + 8u;
    const float ws0 = (row0 < ny) ? w.scales[row0] : 0.0f;
    const float ws1 = (row1 < ny) ? w.scales[row1] : 0.0f;
    const __half2 delta_h2 = __float2half2_rn(fine_delta);
    const __half2 bias_h2 = __float2half2_rn(-fine_delta * half_range);

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        float c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
        }
        for (unsigned tc = 0u; tc < tiles; ++tc) {
            const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
            uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
            FineRowWords fr0{}, fr1{};
            if constexpr (FB_STATIC != 0) {
                FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
                fr0 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid);
                fr1 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid + 8u);
            }
            unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + t);
            unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + t);
            unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + (t + 4u));
            unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + (t + 4u));

            uint32_t a0 = decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s0, fr0, fb, t,      w.lut_shift, w.lut_mask, delta_h2, bias_h2);
            uint32_t a1 = decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s1, fr1, fb, t,      w.lut_shift, w.lut_mask, delta_h2, bias_h2);
            uint32_t a2 = decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s2, fr0, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
            uint32_t a3 = decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s3, fr1, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);

            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                uint64_t m_tok = m0 + uint64_t(ch) * 8u + gid;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_tok < uint64_t(batch)) {
                    const uint16_t *xm = x + ptrdiff_t(m_tok) * ld_x;
                    b0 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t);
                    b1 = *reinterpret_cast<const uint32_t *>(xm + tc * 16u + 2u * t + 8u);
                }
                mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            const uint64_t m_even = m0 + uint64_t(ch) * 8u + 2u * t;
            const uint64_t m_odd  = m_even + 1u;
            if (m_even < uint64_t(batch)) {
                const float sx = x_scales ? x_scales[size_t(m_even) * x_scale_stride_elems] : 1.0f;
                if (row0 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row0, c[ch][0] * ws0 * sx);
                if (row1 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row1, c[ch][2] * ws1 * sx);
            }
            if (m_odd < uint64_t(batch)) {
                const float sx = x_scales ? x_scales[size_t(m_odd) * x_scale_stride_elems] : 1.0f;
                if (row0 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row0, c[ch][1] * ws0 * sx);
                if (row1 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row1, c[ch][3] * ws1 * sx);
            }
        }
    }
}

// BN=128, BM=64 (8 N-warps x 8 M-chunks, K_STEP=64): zero sm_a, <=22 KB SMEM, 4 CTAs/SM.
template<int NC_STATIC, int FB_STATIC, bool F16Acc, class Y>
__global__ void __launch_bounds__(256, 2) gemm_f16_mma_bn128_bm64(
    Weights w, unsigned pr, uint32_t batch, const uint16_t *x, ptrdiff_t ld_x,
    Y *y, ptrdiff_t ld_y, unsigned ny, const float *x_scales,
    size_t x_scale_stride_elems) {
    constexpr int N_CHUNKS = 8;
    constexpr unsigned BM = 64u;
    using FineH2Sm = typename std::conditional<(FB_STATIC >= 1 && FB_STATIC <= 3), FineStorageH2<FB_STATIC>, FineStorageH2<0>>::type;
    __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ FineH2Sm fs_h2;
    __shared__ uint32_t sm_b[2][64][33];

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned tr = blockIdx.x * WARPS + warp;
    const unsigned total_tr = pr >> 4u;
    const bool active_n = (tr < total_tr);
    const size_t row_off = size_t(tr) * w.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const float fine_delta = w.fixed.fine_delta;
    const float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
    const unsigned tiles = w.pc / 16u;
    const unsigned row0 = tr * 16u + gid, row1 = row0 + 8u;
    const float ws0 = (active_n && row0 < ny) ? w.scales[row0] : 0.0f;
    const float ws1 = (active_n && row1 < ny) ? w.scales[row1] : 0.0f;
    const __half2 delta_h2 = __float2half2_rn(fine_delta);
    const __half2 bias_h2 = __float2half2_rn(-fine_delta * half_range);
    const unsigned b_row = tid >> 2, b_seg = tid & 3u;

    if constexpr (FB_STATIC >= 1 && FB_STATIC <= 3) {
        init_fine_tables_h2(fs_h2.ft, fb, tid, fine_delta);
    }
    load_lut_h2_smem<gemv_threads>(lut_sm, w);

    auto load_b = [&](unsigned stage, uint64_t m0, unsigned k0) {
        const uint64_t m_tok = m0 + b_row;
        uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
        if (m_tok < uint64_t(batch)) {
            const uint16_t *xp = x + ptrdiff_t(m_tok) * ld_x + k0 + b_seg * 16u;
            bv0 = *reinterpret_cast<const uint4 *>(xp);
            bv1 = *reinterpret_cast<const uint4 *>(xp + 8u);
        }
        sm_b[stage][b_row][b_seg * 8u + 0u] = bv0.x;
        sm_b[stage][b_row][b_seg * 8u + 1u] = bv0.y;
        sm_b[stage][b_row][b_seg * 8u + 2u] = bv0.z;
        sm_b[stage][b_row][b_seg * 8u + 3u] = bv0.w;
        sm_b[stage][b_row][b_seg * 8u + 4u] = bv1.x;
        sm_b[stage][b_row][b_seg * 8u + 5u] = bv1.y;
        sm_b[stage][b_row][b_seg * 8u + 6u] = bv1.z;
        sm_b[stage][b_row][b_seg * 8u + 7u] = bv1.w;
    };

    auto dec_a = [&](unsigned s, FineRowWords fr, unsigned idx) -> uint32_t {
        if constexpr (FB_STATIC >= 1 && FB_STATIC <= 3) {
            return decode_mma_a_pair_h2_lut<FB_STATIC>(lut_sm, fs_h2, s, fr, fb, idx, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
        } else {
            return decode_mma_a_pair_h2_fast<FB_STATIC>(lut_sm, s, fr, fb, idx, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
        }
    };

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        __syncthreads();
        float c[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
        }
        unsigned cur = 0u;
        load_b(0u, m0, 0u);
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
        if constexpr (F16Acc) {
            uint32_t h0[N_CHUNKS], h1[N_CHUNKS];
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) { h0[ch] = 0u; h1[ch] = 0u; }
            for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
                const unsigned next = cur ^ 1u;
                if (k0 + 64u < w.pc) load_b(next, m0, k0 + 64u);
                if (active_n) {
                    const unsigned tc_beg = k0 >> 4;
                    #pragma unroll
                    for (unsigned k_sub = 0u; k_sub < 4u; ++k_sub) {
                        const unsigned tc = tc_beg + k_sub;
                        if (tc >= tiles) break;
                        const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
                        uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB_STATIC != 0) {
                            FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
                            fr0 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid);
                            fr1 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid + 8u);
                        }
                        unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = dec_a(s0, fr0, t);
                        uint32_t a1 = dec_a(s1, fr1, t);
                        uint32_t a2 = dec_a(s2, fr0, t + 4u);
                        uint32_t a3 = dec_a(s3, fr1, t + 4u);
                        const unsigned b_off = k_sub * 8u + t;
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k16_f16_f16(h0[ch], h1[ch], a0, a1, a2, a3,
                                                 sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                    if (((k0 & 192u) == 192u) || (k0 + 64u >= w.pc)) {
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            float2 p0 = __half22float2(as_half2(h0[ch]));
                            float2 p1 = __half22float2(as_half2(h1[ch]));
                            c[ch][0] += p0.x; c[ch][1] += p0.y;
                            c[ch][2] += p1.x; c[ch][3] += p1.y;
                            h0[ch] = 0u; h1[ch] = 0u;
                        }
                    }
                }
                if (k0 + 64u < w.pc) {
                    __syncthreads();
                    cur = next;
                }
            }
        } else
#endif
        {
            for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
                const unsigned next = cur ^ 1u;
                if (k0 + 64u < w.pc) load_b(next, m0, k0 + 64u);
                if (active_n) {
                    const unsigned tc_beg = k0 >> 4;
                    #pragma unroll
                    for (unsigned k_sub = 0u; k_sub < 4u; ++k_sub) {
                        const unsigned tc = tc_beg + k_sub;
                        if (tc >= tiles) break;
                        const uint32_t *words = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc) * tile_bytes);
                        uint32_t w_lane = load_coarse_word_warp_t<NC_STATIC>(words, 0u, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB_STATIC != 0) {
                            FineWarpWords fw = load_fine_warp_t<FB_STATIC>(words + unsigned(NC_STATIC >> 1), fb, lane);
                            fr0 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid);
                            fr1 = load_fine_row_warp_t<FB_STATIC, true>(fw, fb, gid + 8u);
                        }
                        unsigned s0 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC_STATIC>(w_lane, 0u, 0u, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = dec_a(s0, fr0, t);
                        uint32_t a1 = dec_a(s1, fr1, t);
                        uint32_t a2 = dec_a(s2, fr0, t + 4u);
                        uint32_t a3 = dec_a(s3, fr1, t + 4u);
                        const unsigned b_off = k_sub * 8u + t;
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3,
                                                 sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                        }
                    }
                }
                if (k0 + 64u < w.pc) {
                    __syncthreads();
                    cur = next;
                }
            }
        }
        if (active_n) {
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const uint64_t m_even = m0 + uint64_t(ch) * 8u + 2u * t;
                const uint64_t m_odd  = m_even + 1u;
                if (m_even < uint64_t(batch)) {
                    const float sx = x_scales ? x_scales[size_t(m_even) * x_scale_stride_elems] : 1.0f;
                    if (row0 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row0, c[ch][0] * ws0 * sx);
                    if (row1 < ny) write_value(y + ptrdiff_t(m_even) * ld_y + row1, c[ch][2] * ws1 * sx);
                }
                if (m_odd < uint64_t(batch)) {
                    const float sx = x_scales ? x_scales[size_t(m_odd) * x_scale_stride_elems] : 1.0f;
                    if (row0 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row0, c[ch][1] * ws0 * sx);
                    if (row1 < ny) write_value(y + ptrdiff_t(m_odd) * ld_y + row1, c[ch][3] * ws1 * sx);
                }
            }
        }
    }
}

template<int NC_STATIC, int FB_STATIC, int N_CHUNKS, class Y>
__global__ void __launch_bounds__(256, 2) gemm_w8a8_mma_bn128(
    Weights w, unsigned pr, uint32_t batch, const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    Y *y, ptrdiff_t ld_y, unsigned ny) {
    static_assert(N_CHUNKS == 4 || N_CHUNKS == 8, "N_CHUNKS must be 4 or 8");
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    using SmB = typename std::conditional<(N_CHUNKS == 8), uint32_t[2][64][17], uint32_t[1]>::type;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ FineI8Storage<FB_STATIC> fi;
    __shared__ SmB sm_b;
    load_lut_i8_signed_smem<gemv_threads>(lut_signed, w);

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned tr = blockIdx.x * WARPS + warp;
    const bool active_n = (tr < (pr >> 4u));
    if constexpr (N_CHUNKS == 4) {
        if (!active_n) return;
    }

    const unsigned gid = lane >> 2, t = lane & 3u;
    const size_t row_off = size_t(tr) * w.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const float fine_delta = w.fixed.fine_delta;
    const int half_step = fb ? __float2int_rn(fine_delta * 32.0f) : 0;
    const int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
    const int fine_base = -lf_m1 * half_step;
    const int fine_step = 2 * half_step;
    init_fine_i8_lut(fi, fb, fine_base, fine_step);
    __syncthreads();
    const unsigned tiles = w.pc / 16u;
    const unsigned row0 = tr * 16u + gid;
    const unsigned row1 = row0 + 8u;
    const float ws0 = (active_n && row0 < ny) ? (w.scales[row0] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
    const float ws1 = (active_n && row1 < ny) ? (w.scales[row1] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;

    if constexpr (N_CHUNKS == 8) {
        const unsigned b_row = tid >> 2, b_q4 = tid & 3u;
        auto load_b = [&](unsigned stage, uint64_t m0, unsigned k0) {
            const uint64_t m_tok = m0 + b_row;
            uint4 bv = make_uint4(0u, 0u, 0u, 0u);
            if (m_tok < uint64_t(batch)) {
                bv = *reinterpret_cast<const uint4 *>(
                    q_x + size_t(m_tok) * qx_row_stride_bytes + k0 + b_q4 * 16u);
            }
            reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[stage][b_row][b_q4 * 4u + 0u] = bv.x;
            reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[stage][b_row][b_q4 * 4u + 1u] = bv.y;
            reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[stage][b_row][b_q4 * 4u + 2u] = bv.z;
            reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[stage][b_row][b_q4 * 4u + 3u] = bv.w;
        };
        for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
            __syncthreads();
            int32_t c[N_CHUNKS][4];
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) { c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0; }
            unsigned cur = 0u;
            load_b(0u, m0, 0u);
            __syncthreads();
            for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
                const unsigned next = cur ^ 1u;
                if (k0 + 64u < w.pc) load_b(next, m0, k0 + 64u);
                if (active_n) {
                    const unsigned tc_beg = k0 >> 4;
                    #pragma unroll
                    for (unsigned k_sub = 0u; k_sub < 4u; k_sub += 2u) {
                        const unsigned tc2 = tc_beg + k_sub;
                        const uint32_t *words0 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2) * tile_bytes);
                        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                        decode_w8_tile_pair_2x<NC_STATIC, FB_STATIC>(
                            words0, lut_signed, fi, fb, w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a0, a1, a2, a3);
                        const unsigned b_off = (k_sub << 2) + t;
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            const unsigned m_loc = unsigned(ch) * 8u + gid;
                            mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3,
                                                reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[cur][m_loc][b_off],
                                                reinterpret_cast<uint32_t (*)[64][17]>(sm_b)[cur][m_loc][b_off + 4u]);
                        }
                    }
                }
                if (k0 + 64u < w.pc) {
                    __syncthreads();
                    cur = next;
                }
            }
            if (active_n) {
                write_w8a8_mma_chunks(c, m0, batch, row0, row1, ny, ws0, ws1,
                                      x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems,
                                      y, ld_y, t);
            }
        }
    } else {
        for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
            int32_t c[N_CHUNKS][4];
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
            }
            for (unsigned tc2 = 0u; tc2 < tiles; tc2 += 2u) {
                const uint32_t *words0 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc2) * tile_bytes);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                decode_w8_tile_pair_2x<NC_STATIC, FB_STATIC>(
                    words0, lut_signed, fi, fb, w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a0, a1, a2, a3);

                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    uint64_t m_tok = m0 + uint64_t(ch) * 8u + gid;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (m_tok < uint64_t(batch)) {
                        const int8_t *qm = q_x + size_t(m_tok) * qx_row_stride_bytes + tc2 * 16u + 4u * t;
                        b0 = *reinterpret_cast<const uint32_t *>(qm);
                        b1 = *reinterpret_cast<const uint32_t *>(qm + 16u);
                    }
                    mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
                }
            }
            write_w8a8_mma_chunks(c, m0, batch, row0, row1, ny, ws0, ws1,
                                  x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems,
                                  y, ld_y, t);
        }
    }
}

// BN=128, BM=128, K_STEP=64: 2x sm_b reuse, 2x fewer barriers, coalesced W8 decode, double buffered.
template<int NC_STATIC, int FB_STATIC, class Y>
__global__ void __launch_bounds__(256) gemm_w8a8_mma_bm128(
    Weights w, unsigned pr, uint32_t batch, const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    Y *y, ptrdiff_t ld_y, unsigned ny) {
    constexpr int N_CHUNKS = 8;
    constexpr unsigned BM = 128u;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ FineI8Storage<FB_STATIC> fi;
    __shared__ uint32_t sm_a[2][4][2][16][17];
    __shared__ uint32_t sm_b[2][128][17];
    load_lut_i8_signed_smem<gemv_threads>(lut_signed, w);

    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const unsigned gid = lane >> 2, t = lane & 3u;
    const unsigned w_n = warp & 3u, w_k = warp >> 2, w_m = w_k;
    const unsigned tr0 = blockIdx.x * 8u + w_n * 2u;
    const unsigned tr1 = tr0 + 1u;
    const unsigned total_tr = pr >> 4u;
    const bool active_n0 = (tr0 < total_tr);
    const bool active_n1 = (tr1 < total_tr);
    const size_t row_off0 = size_t(tr0) * w.tile_row_pitch_bytes;
    const size_t row_off1 = size_t(tr1) * w.tile_row_pitch_bytes;
    constexpr unsigned tile_bytes = unsigned((NC_STATIC / 2) + 8 * FB_STATIC) * 4u;
    const unsigned fb = unsigned(FB_STATIC);
    const float fine_delta = w.fixed.fine_delta;
    const int half_step = fb ? __float2int_rn(fine_delta * 32.0f) : 0;
    const int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
    const int fine_base = -lf_m1 * half_step;
    const int fine_step = 2 * half_step;
    init_fine_i8_lut(fi, fb, fine_base, fine_step);
    __syncthreads();
    const unsigned tiles = w.pc / 16u;
    const unsigned row0_0 = tr0 * 16u + gid, row1_0 = row0_0 + 8u;
    const unsigned row0_1 = tr1 * 16u + gid, row1_1 = row0_1 + 8u;
    const float ws0_0 = (active_n0 && row0_0 < ny) ? (w.scales[row0_0] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
    const float ws1_0 = (active_n0 && row1_0 < ny) ? (w.scales[row1_0] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
    const float ws0_1 = (active_n1 && row0_1 < ny) ? (w.scales[row0_1] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
    const float ws1_1 = (active_n1 && row1_1 < ny) ? (w.scales[row1_1] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
    const unsigned b_row0 = tid >> 2, b_q4 = tid & 3u;

    auto load_stage = [&](unsigned stage, unsigned tc4, uint64_t m0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const unsigned b_row = b_row0 + unsigned(p) * 64u;
            const uint64_t m_tok = m0 + b_row;
            uint4 bvec = make_uint4(0u, 0u, 0u, 0u);
            if (m_tok < uint64_t(batch)) {
                bvec = *reinterpret_cast<const uint4 *>(
                    q_x + size_t(m_tok) * qx_row_stride_bytes + tc4 * 16u + b_q4 * 16u);
            }
            sm_b[stage][b_row][b_q4 * 4u + 0u] = bvec.x;
            sm_b[stage][b_row][b_q4 * 4u + 1u] = bvec.y;
            sm_b[stage][b_row][b_q4 * 4u + 2u] = bvec.z;
            sm_b[stage][b_row][b_q4 * 4u + 3u] = bvec.w;
        }
        auto load_a_pair = [&](unsigned sub_n, size_t row_off) {
            const unsigned tc_pair = tc4 + w_k * 2u;
            const uint32_t *words0 = reinterpret_cast<const uint32_t *>(w.payload + row_off + size_t(tc_pair) * tile_bytes);
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            decode_w8_tile_pair_2x<NC_STATIC, FB_STATIC>(
                words0, lut_signed, fi, fb, w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a0, a1, a2, a3);
            const unsigned col_base = w_k * 8u;
            sm_a[stage][w_n][sub_n][gid][col_base + t]           = a0;
            sm_a[stage][w_n][sub_n][gid + 8u][col_base + t]      = a1;
            sm_a[stage][w_n][sub_n][gid][col_base + t + 4u]      = a2;
            sm_a[stage][w_n][sub_n][gid + 8u][col_base + t + 4u] = a3;
        };
        if (active_n0) load_a_pair(0u, row_off0);
        if (active_n1) load_a_pair(1u, row_off1);
    };

    for (uint64_t m0 = uint64_t(blockIdx.y) * BM; m0 < uint64_t(batch); m0 += uint64_t(gridDim.y) * BM) {
        __syncthreads();
        int32_t c0[N_CHUNKS][4], c1[N_CHUNKS][4];
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            c0[ch][0] = 0; c0[ch][1] = 0; c0[ch][2] = 0; c0[ch][3] = 0;
            c1[ch][0] = 0; c1[ch][1] = 0; c1[ch][2] = 0; c1[ch][3] = 0;
        }
        unsigned cur = 0u;
        load_stage(0u, 0u, m0);
        __syncthreads();

        for (unsigned tc4 = 0u; tc4 < tiles; tc4 += 4u) {
            const unsigned next = cur ^ 1u;
            if (tc4 + 4u < tiles) load_stage(next, tc4 + 4u, m0);
            if (active_n0 || active_n1) {
                #pragma unroll
                for (int k_sub = 0; k_sub < 2; ++k_sub) {
                    const unsigned k_col = unsigned(k_sub) * 8u;
                    uint32_t a00 = active_n0 ? sm_a[cur][w_n][0][gid][k_col + t] : 0u;
                    uint32_t a01 = active_n0 ? sm_a[cur][w_n][0][gid + 8u][k_col + t] : 0u;
                    uint32_t a02 = active_n0 ? sm_a[cur][w_n][0][gid][k_col + 4u + t] : 0u;
                    uint32_t a03 = active_n0 ? sm_a[cur][w_n][0][gid + 8u][k_col + 4u + t] : 0u;
                    uint32_t a10 = active_n1 ? sm_a[cur][w_n][1][gid][k_col + t] : 0u;
                    uint32_t a11 = active_n1 ? sm_a[cur][w_n][1][gid + 8u][k_col + t] : 0u;
                    uint32_t a12 = active_n1 ? sm_a[cur][w_n][1][gid][k_col + 4u + t] : 0u;
                    uint32_t a13 = active_n1 ? sm_a[cur][w_n][1][gid + 8u][k_col + 4u + t] : 0u;
                    #pragma unroll
                    for (int ch = 0; ch < N_CHUNKS; ++ch) {
                        const unsigned m_loc = w_m * 64u + unsigned(ch) * 8u + gid;
                        const uint32_t b0 = sm_b[cur][m_loc][k_col + t];
                        const uint32_t b1 = sm_b[cur][m_loc][k_col + 4u + t];
                        if (active_n0) mma_m16n8k32_s8_s32(c0[ch][0], c0[ch][1], c0[ch][2], c0[ch][3], a00, a01, a02, a03, b0, b1);
                        if (active_n1) mma_m16n8k32_s8_s32(c1[ch][0], c1[ch][1], c1[ch][2], c1[ch][3], a10, a11, a12, a13, b0, b1);
                    }
                }
            }
            if (tc4 + 4u < tiles) {
                __syncthreads();
                cur = next;
            }
        }
        if (active_n0) {
            write_w8a8_mma_chunks(c0, m0 + uint64_t(w_m) * 64u, batch, row0_0, row1_0, ny, ws0_0, ws1_0,
                                  x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, t);
        }
        if (active_n1) {
            write_w8a8_mma_chunks(c1, m0 + uint64_t(w_m) * 64u, batch, row0_1, row1_1, ny, ws0_1, ws1_1,
                                  x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, t);
        }
    }
}

template<bool SplitK, int H2_WARPS, class X, class Y>
ftq_status dispatch_gemv_h2_rate(Weights v, dim3 g, const X *x, unsigned nx,
                                 Y *y, unsigned ny, cudaStream_t stream,
                                 float *splitk_partials = nullptr, uint32_t *splitk_counters = nullptr) {
    if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_E_UNSUPPORTED;
    #define GEMV_H2_LAUNCH(NC_V, FB_V, LB_V) \
        gemv_h2<NC_V, FB_V, LB_V, true, SplitK, H2_WARPS><<<g, unsigned(H2_WARPS) * 32u, 0, stream>>>( \
            v, x, nx, y, ny, splitk_partials, splitk_counters)
    #define GEMV_H2_CASE(NC_V, FB_V) \
        case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
            if (v.lut_mask == 511u) GEMV_H2_LAUNCH(NC_V, FB_V, 9); \
            else GEMV_H2_LAUNCH(NC_V, FB_V, 10); \
            break
    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
        FTQ_RATE20_CASES(GEMV_H2_CASE);
        default:
            if (v.fixed.fine_bits == 0u) GEMV_H2_LAUNCH(0, 0, 0);
            else GEMV_H2_LAUNCH(0, -1, 0);
            break;
    }
    #undef GEMV_H2_CASE
    #undef GEMV_H2_LAUNCH
    return status(cudaGetLastError());
}

template<class X, class Y>
ftq_status launch_gemv_h2(Weights v, unsigned pr, const X *x, unsigned nx,
                          Y *y, unsigned ny, cudaStream_t stream,
                          unsigned sm_count = 0u, ftq_cuda_ctx *ctx = nullptr) {
    const bool full_aligned = !v.rates && nx == v.pc && (v.pc % 32 == 0) &&
                              ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    if (!full_aligned) {
        gemv_h2<0, -1, 0, false, false, 4><<<pr / 16u, 128u, 0, stream>>>(v, x, nx, y, ny);
        return status(cudaGetLastError());
    }
    const unsigned tr_count = pr / 16u;
    if constexpr (std::is_same<Y, float>::value) {
        if (sm_count > 0u) {
            const unsigned pairs = v.pc / 32u;
            const unsigned rem = tr_count % sm_count;
            const bool ring_ok = ctx && ctx->splitk_partials.p && ctx->splitk_counters.p &&
                                 tr_count <= ftq_cuda_ctx::splitk_max_tr;
            const bool bad_tail = std::is_same<X, float>::value && ring_ok &&
                                  (tr_count > sm_count) && (rem > 0u) && (rem <= sm_count / 3u) && (pairs >= 64u);
            const bool want_splitk = std::is_same<X, float>::value
                ? ((tr_count < sm_count || bad_tail) && pairs >= 32u)
                : (tr_count < sm_count * 3u && pairs >= 16u && tr_count * pairs >= 2048u);
            if (want_splitk) {
                const unsigned want = std::is_same<X, float>::value
                    ? ((tr_count < sm_count) ? ((sm_count * 4u + tr_count - 1u) / tr_count) : 2u)
                    : ((sm_count * 4u + tr_count - 1u) / tr_count);
                const unsigned max_sk = std::is_same<X, float>::value
                    ? ((tr_count < sm_count / 4u) ? 8u : 4u)
                    : 8u;
                const unsigned split_k = std::min<unsigned>({want, pairs / 8u, max_sk});
                if (split_k >= 2u) {
                    if (ctx && ctx->splitk_partials.p && ctx->splitk_counters.p &&
                        tr_count <= ftq_cuda_ctx::splitk_max_tr && split_k <= ftq_cuda_ctx::splitk_max_k) {
                        const uint32_t slot = ctx->splitk_ring.fetch_add(1u, std::memory_order_relaxed) &
                                              (ftq_cuda_ctx::splitk_ring_slots - 1u);
                        constexpr size_t slot_p_elems =
                            size_t(ftq_cuda_ctx::splitk_max_tr) * ftq_cuda_ctx::splitk_max_k * 16u;
                        constexpr size_t slot_c_elems = size_t(ftq_cuda_ctx::splitk_max_tr);
                        float *slot_p = ctx->splitk_partials.p + size_t(slot) * slot_p_elems;
                        uint32_t *slot_c = ctx->splitk_counters.p + size_t(slot) * slot_c_elems;
                        return dispatch_gemv_h2_rate<true, 4>(
                            v, dim3(tr_count, split_k), x, nx, y, ny, stream, slot_p, slot_c);
                    }
                    FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(y, 0, size_t(ny) * sizeof(float), stream));
                    return dispatch_gemv_h2_rate<true, 4>(v, dim3(tr_count, split_k), x, nx, y, ny, stream);
                }
            }
        }
    }
    if constexpr (std::is_same<X, float>::value) {
        const bool use_w8 = (v.pc >= 1024u) && (sm_count == 0u || tr_count <= sm_count * 6u);
        if (use_w8) return dispatch_gemv_h2_rate<false, 8>(v, dim3(tr_count), x, nx, y, ny, stream);
    }
    return dispatch_gemv_h2_rate<false, 4>(v, dim3(tr_count), x, nx, y, ny, stream);
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_f16_mma(Weights v, unsigned pr, uint32_t batch,
                               const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                               Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                               const float *x_scales = nullptr,
                               size_t x_scale_stride_elems = 1u,
                               bool ieee_f64_epilogue = false) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM));
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_aligned = !v.rates && nx == v.pc &&
                              ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
                              ((ld_x & 1) == 0);
    if (!full_aligned) {
        gemm_f16_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
            v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    } else {
        if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_E_UNSUPPORTED;
        #define MMA_CASE(NC_V, FB_V) \
            case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
                gemm_f16_mma<NC_V, FB_V, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue); \
                break
        switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
            FTQ_RATE14_CASES(MMA_CASE);
            default:
                if constexpr (std::is_same<Y, float>::value) {
                    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
                        FTQ_RATE6_EXTRA_CASES(MMA_CASE);
                        default:
                            if (v.fixed.fine_bits == 0u) gemm_f16_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
                            else gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
                            break;
                    }
                } else {
                    if (v.fixed.fine_bits == 0u) gemm_f16_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
                    else gemm_f16_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, x, ld_x, nx, y, ld_y, ny, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
                }
                break;
        }
        #undef MMA_CASE
    }
    return status(cudaGetLastError());
}

template<class Y>
bool try_launch_gemm_f16_bn128(Weights v, unsigned pr, uint32_t batch,
                               const uint16_t *x, ptrdiff_t ld_x,
                               Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                               const float *x_scales, size_t x_scale_stride_elems,
                               ftq_status *out_status) {
    constexpr unsigned BM = 32u;
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + BM - 1u) / BM);
    const dim3 g((pr + 127u) / 128u, unsigned(gy));
    #define BN128_F16_CASE(NC_V, FB_V) \
        case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
            gemm_f16_mma_bn128<NC_V, FB_V, 4><<<g, gemv_threads, 0, stream>>>( \
                v, pr, batch, x, ld_x, y, ld_y, ny, x_scales, x_scale_stride_elems); \
            *out_status = status(cudaGetLastError()); \
            return true
    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
        FTQ_RATE20_CASES(BN128_F16_CASE);
        default: return false;
    }
    #undef BN128_F16_CASE
}

template<class Y>
bool try_launch_gemm_f16_bn128_bm64(Weights v, unsigned pr, uint32_t batch,
                                    const uint16_t *x, ptrdiff_t ld_x,
                                    Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                                    const float *x_scales, size_t x_scale_stride_elems,
                                    bool f16_acc_safe, ftq_status *out_status) {
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + 63u) / 64u);
    const dim3 g((pr + 127u) / 128u, unsigned(gy));
    #define BM64_F16_CASE(NC_V, FB_V) \
        case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
            if (f16_acc_safe) { \
                gemm_f16_mma_bn128_bm64<NC_V, FB_V, true><<<g, gemv_threads, 0, stream>>>( \
                    v, pr, batch, x, ld_x, y, ld_y, ny, x_scales, x_scale_stride_elems); \
            } else { \
                gemm_f16_mma_bn128_bm64<NC_V, FB_V, false><<<g, gemv_threads, 0, stream>>>( \
                    v, pr, batch, x, ld_x, y, ld_y, ny, x_scales, x_scale_stride_elems); \
            } \
            *out_status = status(cudaGetLastError()); \
            return true
    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
        FTQ_RATE20_CASES(BM64_F16_CASE);
        default: return false;
    }
    #undef BM64_F16_CASE
}

template<class Y>
ftq_status launch_gemm_f16(Weights v, unsigned pr, uint32_t batch,
                           const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
                           Y *y, ptrdiff_t ld_y, unsigned ny, bool allow_mma, cudaStream_t stream,
                           const float *x_scales = nullptr,
                           size_t x_scale_stride_elems = 1u,
                           bool ieee_f64_epilogue = false,
                           bool f16_acc_safe = false) {
    constexpr int y_kind = std::is_same<Y, double>::value ? 2 : (std::is_same<Y, uint16_t>::value ? 1 : 0);
    if (!allow_mma) {
        return launch_gemm_f16_bm2_strided(v, pr, batch, x, ld_x, nx, y, ld_y, ny, y_kind, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    if constexpr (std::is_same<Y, uint16_t>::value) {
        if (batch <= 2u) return launch_gemm_f16_bm2_strided(v, pr, batch, x, ld_x, nx, y, ld_y, ny, y_kind, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    if (batch <= 8u)  return launch_gemm_f16_mma<1>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    if (batch <= 16u) return launch_gemm_f16_mma<2>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    if constexpr (std::is_same<Y, float>::value) {
        if (!ieee_f64_epilogue && !v.rates && nx == v.pc && (v.pc % 32u) == 0u &&
            ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) && ((ld_x & 1) == 0)) {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((ld_x & 7) == 0);
            if (aligned16 && batch >= 64u && (v.pc % 64u) == 0u &&
                (((pr + 127u) / 128u) * ((uint64_t(batch) + 63u) / 64u)) >= 64u) {
                ftq_status bm_st = FTQ_OK;
                if (try_launch_gemm_f16_bn128_bm64(v, pr, batch, x, ld_x, y, ld_y, ny, stream, x_scales, x_scale_stride_elems, f16_acc_safe, &bm_st)) {
                    return bm_st;
                }
            }
            if ((((pr + 127u) / 128u) * ((batch + 31u) / 32u)) >= 128u) {
                ftq_status bn_st = FTQ_OK;
                if (try_launch_gemm_f16_bn128(v, pr, batch, x, ld_x, y, ld_y, ny, stream, x_scales, x_scale_stride_elems, &bn_st)) {
                    return bn_st;
                }
            }
        }
    }
    return launch_gemm_f16_mma<4>(v, pr, batch, x, ld_x, nx, y, ld_y, ny, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
}

template<int N_CHUNKS, class Y>
ftq_status launch_gemm_w8a8_mma(Weights v, unsigned pr, uint32_t batch,
                                const int8_t *q_x, size_t qx_row_stride_bytes,
                                const float *x_scales, size_t x_scale_stride_elems,
                                const float *x_scale_post, size_t x_scale_post_stride_elems,
                                Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                                bool ieee_f64_epilogue = false) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + uint64_t(BM) - 1u) / uint64_t(BM));
    const dim3 g(pr / 16u, unsigned(gy));
    const bool full_tile = !v.rates && ((v.pc % 32u) == 0u);
    if (!full_tile) {
        if (!v.rates && v.fixed.fine_bits == 0u) {
            gemm_w8a8_mma<0, 0, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
                v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
        } else {
            gemm_w8a8_mma<0, -1, false, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(
                v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
        }
    } else {
        if (v.fixed.nc == 32u && v.fixed.fine_bits > 6u) return FTQ_E_UNSUPPORTED;
        #define W8_CASE(NC_V, FB_V) \
            case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
                gemm_w8a8_mma<NC_V, FB_V, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue); \
                break
        switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
            FTQ_RATE14_CASES(W8_CASE);
            default:
                if constexpr (std::is_same<Y, float>::value) {
                    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
                        FTQ_RATE6_EXTRA_CASES(W8_CASE);
                        default:
                            if (v.fixed.fine_bits == 0u) gemm_w8a8_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
                            else gemm_w8a8_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
                            break;
                    }
                } else {
                    if (v.fixed.fine_bits == 0u) gemm_w8a8_mma<0, 0, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
                    else gemm_w8a8_mma<0, -1, true, N_CHUNKS><<<g, gemv_threads, 0, stream>>>(v, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, ieee_f64_epilogue);
                }
                break;
        }
        #undef W8_CASE
    }
    return status(cudaGetLastError());
}

template<int N_CHUNKS, class Y>
bool try_launch_gemm_w8a8_bn128(Weights v, unsigned pr, uint32_t batch,
                                const int8_t *q_x, size_t qx_row_stride_bytes,
                                const float *x_scales, size_t x_scale_stride_elems,
                                const float *x_scale_post, size_t x_scale_post_stride_elems,
                                Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                                ftq_status *out_status) {
    constexpr unsigned BM = unsigned(N_CHUNKS) * 8u;
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + BM - 1u) / BM);
    const dim3 g((pr + 127u) / 128u, unsigned(gy));
    #define BN128_W8_CASE(NC_V, FB_V) \
        case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
            gemm_w8a8_mma_bn128<NC_V, FB_V, N_CHUNKS><<<g, gemv_threads, 0, stream>>>( \
                v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, \
                x_scale_post, x_scale_post_stride_elems, y, ld_y, ny); \
            *out_status = status(cudaGetLastError()); \
            return true
    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
        FTQ_RATE20_CASES(BN128_W8_CASE);
        default: return false;
    }
    #undef BN128_W8_CASE
}

template<class Y>
bool try_launch_gemm_w8a8_bm128(Weights v, unsigned pr, uint32_t batch,
                                const int8_t *q_x, size_t qx_row_stride_bytes,
                                const float *x_scales, size_t x_scale_stride_elems,
                                const float *x_scale_post, size_t x_scale_post_stride_elems,
                                Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                                ftq_status *out_status) {
    const uint64_t gy = std::min<uint64_t>(65535u, (uint64_t(batch) + 127u) / 128u);
    const dim3 g((pr + 127u) / 128u, unsigned(gy));
    #define BM128_W8_CASE(NC_V, FB_V) \
        case ((unsigned(NC_V) << 4) | unsigned(FB_V)): \
            gemm_w8a8_mma_bm128<NC_V, FB_V><<<g, gemv_threads, 0, stream>>>( \
                v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, \
                x_scale_post, x_scale_post_stride_elems, y, ld_y, ny); \
            *out_status = status(cudaGetLastError()); \
            return true
    switch ((v.fixed.nc << 4) | v.fixed.fine_bits) {
        FTQ_RATE20_CASES(BM128_W8_CASE);
        default: return false;
    }
#undef BM128_W8_CASE
}
template<class Y>
ftq_status launch_gemm_w8a8(Weights v, unsigned pr, uint32_t batch,
                            const int8_t *q_x, size_t qx_row_stride_bytes, const float *x_scales,
                            Y *y, ptrdiff_t ld_y, unsigned ny, cudaStream_t stream,
                            size_t x_scale_stride_elems = 1u,
                            const float *x_scale_post = nullptr,
                            size_t x_scale_post_stride_elems = 1u,
                            bool ieee_f64_epilogue = false) {
    if (batch <= 8u)  return launch_gemm_w8a8_mma<1>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, ieee_f64_epilogue);
    if (batch <= 16u) return launch_gemm_w8a8_mma<2>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, ieee_f64_epilogue);
    if (batch <= 32u) return launch_gemm_w8a8_mma<4>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, ieee_f64_epilogue);
    if constexpr (std::is_same<Y, float>::value) {
        if (!ieee_f64_epilogue && !v.rates && (v.pc % 32u) == 0u && v.pc <= 65536u) {
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(q_x) & 15u) == 0u) && ((qx_row_stride_bytes & 15u) == 0u);
            if (aligned16 && batch >= 64u && (v.pc % 64u) == 0u && (((pr + 127u) / 128u) * ((uint64_t(batch) + 127u) / 128u)) >= 128u) {
                ftq_status bm_st = FTQ_OK;
                if (try_launch_gemm_w8a8_bm128(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, &bm_st)) {
                    return bm_st;
                }
            }
            if (aligned16 && batch >= 64u && (v.pc % 64u) == 0u && pr <= 3584u) {
                ftq_status bn64_st = FTQ_OK;
                if (try_launch_gemm_w8a8_bn64_bm64(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, &bn64_st)) {
                    return bn64_st;
                }
            }
            if (aligned16 && batch >= 64u && (v.pc % 64u) == 0u && (((pr + 127u) / 128u) * ((uint64_t(batch) + 63u) / 64u)) >= 64u) {
                ftq_status bm64_st = FTQ_OK;
                if (try_launch_gemm_w8a8_bn128<8>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, &bm64_st)) {
                    return bm64_st;
                }
            }
            if ((((pr + 127u) / 128u) * ((uint64_t(batch) + 31u) / 32u)) >= 128u) {
                ftq_status bn_st = FTQ_OK;
                if (try_launch_gemm_w8a8_bn128<4>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, &bn_st)) {
                    return bn_st;
                }
            }
        }
    }
    return launch_gemm_w8a8_mma<8>(v, pr, batch, q_x, qx_row_stride_bytes, x_scales, x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, y, ld_y, ny, stream, ieee_f64_epilogue);
}

} // namespace

namespace ftq_cuda_internal {

ftq_status launch_gemm_w8a8_strided(
    Weights v, unsigned pr, uint32_t batch,
    const int8_t *q_x, size_t qx_row_stride_bytes,
    const float *x_scales, size_t x_scale_stride_elems,
    const float *x_scale_post, size_t x_scale_post_stride_elems,
    void *y, ptrdiff_t ld_y, unsigned ny, bool y_is_f64, cudaStream_t stream) {
    if (y_is_f64) {
        return launch_gemm_w8a8(v, pr, batch, q_x, qx_row_stride_bytes, x_scales,
                                static_cast<double *>(y), ld_y, ny, stream,
                                x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, true);
    }
    return launch_gemm_w8a8(v, pr, batch, q_x, qx_row_stride_bytes, x_scales,
                            static_cast<float *>(y), ld_y, ny, stream,
                            x_scale_stride_elems, x_scale_post, x_scale_post_stride_elems, true);
}

ftq_status launch_gemm_f16_strided(
    Weights v, unsigned pr, uint32_t batch,
    const uint16_t *x, ptrdiff_t ld_x, unsigned nx,
    void *y, ptrdiff_t ld_y, unsigned ny, bool allow_mma, cudaStream_t stream,
    const float *x_scales, size_t x_scale_stride_elems, bool ieee_f64_epilogue, bool y_is_f64) {
    if (y_is_f64) {
        return launch_gemm_f16(v, pr, batch, x, ld_x, nx, static_cast<double *>(y), ld_y, ny,
                               allow_mma, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
    }
    return launch_gemm_f16(v, pr, batch, x, ld_x, nx, static_cast<float *>(y), ld_y, ny,
                           allow_mma, stream, x_scales, x_scale_stride_elems, ieee_f64_epilogue);
}

static bool mul_align256_size(size_t a, size_t b, size_t elem_size, size_t *out) {
    size_t elems = 0, bytes = 0;
    return ftq_internal::safe_mul_size(a, b, &elems) &&
           ftq_internal::safe_mul_size(elems, elem_size, &bytes) &&
           align256_size(bytes, out);
}

} // namespace ftq_cuda_internal

extern "C" {

ftq_status ftq_cuda_gemv_f32(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                             const float *x, float *y) {
    if (!x || !y) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    Buffer<float> dx, dy;
    FTQ_RETURN_IF_ERROR(dx.alloc(w->pc));
    FTQ_RETURN_IF_ERROR(dy.alloc(w->pr));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(dx.p, x, size_t(w->fmt.cols) * sizeof(float), cudaMemcpyHostToDevice));
    if (w->pc != w->fmt.cols)
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(dx.p + w->fmt.cols, 0, size_t(w->pc - w->fmt.cols) * sizeof(float)));
    if (w->signs_in_ptr)
        FTQ_RETURN_IF_ERROR(transform_rows(dx.p, w->pc / 128, 1, w->pc / 128, w->signs_in_ptr, true, nullptr));
    FTQ_RETURN_IF_ERROR(launch_gemv(w->view(), w->pr, dx.p, w->pc, dy.p, w->pr, nullptr));
    if (w->signs_out_ptr)
        FTQ_RETURN_IF_ERROR(transform_rows(dy.p, w->pr / 128, 1, w->pr / 128, w->signs_out_ptr, false, nullptr));
    FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(y, dy.p, size_t(w->fmt.rows) * sizeof(float), cudaMemcpyDeviceToHost));
    FTQ_RETURN_IF_ERROR(dx.release());
    return dy.release();
}

ftq_status ftq_cuda_gemv_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    const uint16_t *x, uint16_t *y, void *cuda_stream) {
    if (!x || !y) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    bool overlap = ftq_internal::ranges_overlap(x, (uint64_t)w->fmt.cols * sizeof(uint16_t),
                                                y, (uint64_t)w->fmt.rows * sizeof(uint16_t));
    if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        return w->fp16_mma_safe
            ? launch_gemv_h2(w->view(), w->pr, x, w->fmt.cols, y, w->fmt.rows, stream, ctx->sm_count, ctx)
            : launch_gemv(w->view(), w->pr, x, w->fmt.cols, y, w->fmt.rows, stream, ctx->sm_count);
    }

    // signs_in only (common for MLP down/o_proj or input-rotated weights) without overlap: 2 launches, no intermediate FP32 buffer.
    if (w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        uint16_t *packed = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&packed), size_t(w->pc) * sizeof(uint16_t), stream));
        auto enqueue_in = [&]() -> ftq_status {
            size_t in_blocks = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre(
                x, w->fmt.cols, packed, in_blocks, in_blocks, w->signs_in_ptr, stream));
            return w->fp16_mma_safe
                ? launch_gemv_h2(w->view(), w->pr, packed, w->pc, y, w->fmt.rows, stream, ctx->sm_count, ctx)
                : launch_gemv(w->view(), w->pr, packed, w->pc, y, w->fmt.rows, stream, ctx->sm_count);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = free_scratch_async(ctx, packed, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    // Remaining cases (signs_out or x/y overlap): single stream-ordered scratch allocation + fused pre/post FWHT.
    void *tmp_raw = nullptr;
    size_t out_bytes = size_t(w->pr) * sizeof(float);
    size_t packed_bytes = w->signs_in_ptr ? size_t(w->pc) * sizeof(uint16_t) : 0u;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, out_bytes + packed_bytes, stream));
    float *out = static_cast<float *>(tmp_raw);
    auto enqueue = [&]() -> ftq_status {
        const uint16_t *input = x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            uint16_t *packed = reinterpret_cast<uint16_t *>(out + w->pr);
            size_t in_blocks = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre(
                x, nx, packed, in_blocks, in_blocks, w->signs_in_ptr, stream));
            input = packed;
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(w->fp16_mma_safe
            ? launch_gemv_h2(w->view(), w->pr, input, nx, out, w->pr, stream, ctx->sm_count, ctx)
            : launch_gemv(w->view(), w->pr, input, nx, out, w->pr, stream, ctx->sm_count));
        if (w->signs_out_ptr) {
            size_t out_blocks = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f16_post(
                out, y, w->fmt.rows, out_blocks, out_blocks, w->signs_out_ptr, stream);
        }
        return launch_convert_f32_to_f16_1d(out, w->fmt.rows, y, w->fmt.rows, stream);
    };
    ftq_status result = enqueue();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_gemm_f16_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    uint32_t batch,
                                    const uint16_t *d_x, ptrdiff_t x_row_stride_bytes,
                                    uint16_t *d_y, ptrdiff_t y_row_stride_bytes,
                                    uint32_t gemm_flags, void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_E_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((x_row_stride_bytes & 1) != 0 || (y_row_stride_bytes & 1) != 0) return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(uint16_t)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(uint16_t)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 0u) return FTQ_OK;
    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;
    if (!d_x || !d_y) return FTQ_E_INVALID_ARG;
    if (batch == 1u) return ftq_cuda_gemv_f16_device(ctx, w, d_x, d_y, cuda_stream);

    size_t span_x_elems = 0, span_y_elems = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x), &span_x_elems) ||
        span_x_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y), &span_y_elems) ||
        span_y_elems > SIZE_MAX - size_t(w->fmt.rows)) {
        return FTQ_E_BAD_SHAPE;
    }
    span_x_elems += size_t(w->fmt.cols);
    span_y_elems += size_t(w->fmt.rows);
    if (span_x_elems > UINT64_MAX / sizeof(uint16_t) || span_y_elems > UINT64_MAX / sizeof(uint16_t)) {
        return FTQ_E_BAD_SHAPE;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const bool overlap = ftq_internal::ranges_overlap(d_x, uint64_t(span_x_elems) * sizeof(uint16_t),
                                                      d_y, uint64_t(span_y_elems) * sizeof(uint16_t));
    const unsigned k_pad32 = (w->pc + 31u) & ~31u;
    if (k_pad32 < w->pc) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((gemm_flags & FTQ_GEMM_ALLOW_W8A8) != 0u) &&
                           ftq_cuda_tensor_is_w8a8_eligible(w) && (k_pad32 <= 1048576u);

    if (want_w8a8) {
        size_t qx_aligned = 0, xsc_aligned = 0, packed_aligned = 0, out_aligned = 0, total_bytes = 0;
        const bool need_f32_out = (w->signs_out_ptr != nullptr) || overlap;
        if (!mul_align256_size(size_t(batch), size_t(k_pad32), 1u, &qx_aligned) ||
            !mul_align256_size(size_t(batch), 1u, sizeof(float), &xsc_aligned) ||
            (w->signs_in_ptr && !mul_align256_size(size_t(batch), size_t(w->pc), sizeof(float), &packed_aligned)) ||
            (need_f32_out && !mul_align256_size(size_t(batch), size_t(w->pr), sizeof(float), &out_aligned)) ||
            !ftq_internal::safe_add_size(qx_aligned, xsc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, packed_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cursor = static_cast<uint8_t *>(tmp_raw);
        int8_t *q_x = reinterpret_cast<int8_t *>(cursor); cursor += qx_aligned;
        float *x_scales = reinterpret_cast<float *>(cursor); cursor += xsc_aligned;
        float *packed_f32 = packed_aligned ? reinterpret_cast<float *>(cursor) : nullptr; cursor += packed_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cursor) : nullptr;

        auto enqueue = [&]() -> ftq_status {
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f16_to_f32_pre_batch(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, stream));
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_quantize_f16_to_i8_rows(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f16_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_convert_2d_f32_to_f16(
                out, w->pr, d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    const bool allow_mma = (ctx->prop.major >= 8 && w->fp16_mma_safe);
    if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        return launch_gemm_f16(w->view(), w->pr, batch, d_x, ld_x, w->fmt.cols, d_y, ld_y, w->fmt.rows, allow_mma, stream);
    }

    size_t packed_elems = 0, packed_bytes = 0;
    if (w->signs_in_ptr) {
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &packed_elems) ||
            !ftq_internal::safe_mul_size(packed_elems, sizeof(uint16_t), &packed_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }
    }

    if (w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
        uint16_t *packed = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, reinterpret_cast<void **>(&packed), packed_bytes, stream));
        auto enqueue_in = [&]() -> ftq_status {
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre_batch(
                d_x, ld_x, w->fmt.cols, packed, batch, in_bpr, w->signs_in_ptr, stream));
            return launch_gemm_f16(w->view(), w->pr, batch, packed, ptrdiff_t(w->pc), w->pc,
                                   d_y, ld_y, w->fmt.rows, allow_mma, stream);
        };
        ftq_status result = enqueue_in();
        ftq_status cleanup = free_scratch_async(ctx, packed, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    size_t out_elems = 0, out_bytes = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &out_elems) ||
        !ftq_internal::safe_mul_size(out_elems, sizeof(float), &out_bytes) ||
        out_bytes > SIZE_MAX - packed_bytes) {
        return FTQ_E_BAD_SHAPE;
    }

    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, out_bytes + packed_bytes, stream));
    float *out = static_cast<float *>(tmp_raw);
    auto enqueue = [&]() -> ftq_status {
        const uint16_t *input = d_x;
        ptrdiff_t in_ld = ld_x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            uint16_t *packed = reinterpret_cast<uint16_t *>(out + out_elems);
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f16_pad_copy_pre_batch(
                d_x, ld_x, nx, packed, batch, in_bpr, w->signs_in_ptr, stream));
            input = packed;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, input, in_ld, nx,
                                            out, ptrdiff_t(w->pr), w->pr, allow_mma, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f16_post_batch(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
        }
        return launch_convert_2d_f32_to_f16(
            out, w->pr, d_y, ld_y, batch, w->fmt.rows, stream);
    };
    ftq_status result = enqueue();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_gemm_f32_device(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                                    uint32_t batch,
                                    const float *d_x, ptrdiff_t x_row_stride_bytes,
                                    float *d_y, ptrdiff_t y_row_stride_bytes,
                                    uint32_t gemm_flags, void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u) return FTQ_E_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0) return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;
    if (batch == 0u) return FTQ_OK;
    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;
    if (!d_x || !d_y) return FTQ_E_INVALID_ARG;

    size_t span_x_elems = 0, span_y_elems = 0;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_x), &span_x_elems) ||
        span_x_elems > SIZE_MAX - size_t(w->fmt.cols) ||
        !ftq_internal::safe_mul_size(size_t(batch - 1u), size_t(ld_y), &span_y_elems) ||
        span_y_elems > SIZE_MAX - size_t(w->fmt.rows)) {
        return FTQ_E_BAD_SHAPE;
    }
    span_x_elems += size_t(w->fmt.cols);
    span_y_elems += size_t(w->fmt.rows);
    if (span_x_elems > UINT64_MAX / sizeof(float) || span_y_elems > UINT64_MAX / sizeof(float)) {
        return FTQ_E_BAD_SHAPE;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const bool overlap = ftq_internal::ranges_overlap(d_x, uint64_t(span_x_elems) * sizeof(float),
                                                      d_y, uint64_t(span_y_elems) * sizeof(float));

    if (batch == 1u) {
        const bool fast_b1 = ((gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u) && w->fp16_mma_safe;
        if (!w->signs_in_ptr && !w->signs_out_ptr && !overlap) {
            return fast_b1
                ? launch_gemv_h2(w->view(), w->pr, d_x, w->fmt.cols, d_y, w->fmt.rows, stream, ctx->sm_count, ctx)
                : launch_gemv(w->view(), w->pr, d_x, w->fmt.cols, d_y, w->fmt.rows, stream, ctx->sm_count);
        }
        const bool need_out = (w->signs_out_ptr != nullptr) || overlap;
        size_t out_aligned = 0u, packed_aligned = 0u;
        if (need_out && !align256_size(size_t(w->pr) * sizeof(float), &out_aligned)) return FTQ_E_BAD_SHAPE;
        if (w->signs_in_ptr && !align256_size(size_t(w->pc) * sizeof(float), &packed_aligned)) return FTQ_E_BAD_SHAPE;
        size_t total_bytes = 0u;
        if (!ftq_internal::safe_add_size(out_aligned, packed_aligned, &total_bytes)) return FTQ_E_BAD_SHAPE;
        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        float *out = out_aligned ? static_cast<float *>(tmp_raw) : nullptr;
        float *packed = packed_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + out_aligned) : nullptr;
        auto enqueue_b1 = [&]() -> ftq_status {
            const float *in_p = d_x;
            unsigned nx = w->fmt.cols;
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                    d_x, ld_x, w->fmt.cols, packed, 1u, in_bpr, w->signs_in_ptr, nullptr, stream));
                in_p = packed;
                nx = w->pc;
            }
            FTQ_RETURN_IF_ERROR(fast_b1
                ? launch_gemv_h2(w->view(), w->pr, in_p, nx,
                                 need_out ? out : d_y,
                                 need_out ? w->pr : w->fmt.rows, stream, ctx->sm_count, ctx)
                : launch_gemv(w->view(), w->pr, in_p, nx,
                              need_out ? out : d_y,
                              need_out ? w->pr : w->fmt.rows, stream, ctx->sm_count));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, 1u, out_bpr, w->signs_out_ptr, stream);
            } else if (overlap) {
                return launch_copy_2d_f32(
                    out, ptrdiff_t(w->pr), d_y, ld_y, 1u, w->fmt.rows, stream);
            }
            return FTQ_OK;
        };
        ftq_status res = enqueue_b1();
        ftq_status cl = free_scratch_async(ctx, tmp_raw, stream);
        return res == FTQ_OK ? cl : res;
    }

    const unsigned k_pad32 = (w->pc + 31u) & ~31u;
    if (k_pad32 < w->pc) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((gemm_flags & FTQ_GEMM_ALLOW_W8A8) != 0u) &&
                           ftq_cuda_tensor_is_w8a8_eligible(w) && (k_pad32 <= 1048576u);
    const bool allow_f16_mma = (!want_w8a8) && ((gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u) &&
                               (ctx->prop.major >= 8) && w->fp16_mma_safe;
    const bool need_f32_out = (w->signs_out_ptr != nullptr) || overlap;

    if (want_w8a8) {
        size_t qx_aligned = 0, xsc_aligned = 0, packed_aligned = 0, out_aligned = 0, total_bytes = 0;
        if (!mul_align256_size(size_t(batch), size_t(k_pad32), 1u, &qx_aligned) ||
            !mul_align256_size(size_t(batch), 1u, sizeof(float), &xsc_aligned) ||
            (w->signs_in_ptr && !mul_align256_size(size_t(batch), size_t(w->pc), sizeof(float), &packed_aligned)) ||
            (need_f32_out && !mul_align256_size(size_t(batch), size_t(w->pr), sizeof(float), &out_aligned)) ||
            !ftq_internal::safe_add_size(qx_aligned, xsc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, packed_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cursor = static_cast<uint8_t *>(tmp_raw);
        int8_t *q_x = reinterpret_cast<int8_t *>(cursor); cursor += qx_aligned;
        float *x_scales = reinterpret_cast<float *>(cursor); cursor += xsc_aligned;
        float *packed_f32 = packed_aligned ? reinterpret_cast<float *>(cursor) : nullptr; cursor += packed_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cursor) : nullptr;

        auto enqueue = [&]() -> ftq_status {
            if (w->signs_in_ptr) {
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                    d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr, stream));
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    packed_f32, ptrdiff_t(w->pc), w->pc, k_pad32, batch, q_x, x_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_quantize_f32_to_i8_rows(
                    d_x, ld_x, w->fmt.cols, k_pad32, batch, q_x, x_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                        d_y, ld_y, w->fmt.rows, stream);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8(w->view(), w->pr, batch, q_x, k_pad32, x_scales,
                                                 out, ptrdiff_t(w->pr), w->pr, stream));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    if (allow_f16_mma) {
        const unsigned in_cols = w->signs_in_ptr ? w->pc : w->fmt.cols;
        size_t x16_aligned = 0, f16_sc_aligned = 0, out_aligned = 0, total_bytes = 0;
        if (!mul_align256_size(size_t(batch), size_t(in_cols), sizeof(uint16_t), &x16_aligned) ||
            !mul_align256_size(size_t(batch), 1u, sizeof(float), &f16_sc_aligned) ||
            (need_f32_out && !mul_align256_size(size_t(batch), size_t(w->pr), sizeof(float), &out_aligned)) ||
            !ftq_internal::safe_add_size(x16_aligned, f16_sc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, f16_sc_aligned, &total_bytes) ||
            !ftq_internal::safe_add_size(total_bytes, out_aligned, &total_bytes)) {
            return FTQ_E_BAD_SHAPE;
        }
        const size_t f16_inv_aligned = f16_sc_aligned;

        void *tmp_raw = nullptr;
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
        uint8_t *cur16 = static_cast<uint8_t *>(tmp_raw);
        uint16_t *x16 = reinterpret_cast<uint16_t *>(cur16); cur16 += x16_aligned;
        float *f16_scales = reinterpret_cast<float *>(cur16); cur16 += f16_sc_aligned;
        float *f16_inv_scales = reinterpret_cast<float *>(cur16); cur16 += f16_inv_aligned;
        float *out = out_aligned ? reinterpret_cast<float *>(cur16) : nullptr;

        auto enqueue_f16 = [&]() -> ftq_status {
            const bool f16_acc_safe = (w->signs_in_ptr == nullptr);
            if (w->signs_in_ptr) {
                FTQ_RETURN_IF_ERROR(launch_compute_fp16_row_scales_f32(
                    d_x, ld_x, w->fmt.cols, batch, 5789.0f, f16_scales, f16_inv_scales, stream));
                size_t in_bpr = size_t(w->pc / 128u);
                FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f16(
                    d_x, ld_x, w->fmt.cols, x16, batch, in_bpr, w->signs_in_ptr, f16_inv_scales, stream));
            } else {
                FTQ_RETURN_IF_ERROR(launch_prep_f32_to_f16_rows(
                    d_x, ld_x, in_cols, batch, 8.0f, x16, f16_scales, stream));
            }

            if (!need_f32_out) {
                return launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                       d_y, ld_y, w->fmt.rows, true, stream, f16_scales, 1u, false, f16_acc_safe);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_f16(w->view(), w->pr, batch, x16, ptrdiff_t(in_cols), in_cols,
                                                out, ptrdiff_t(w->pr), w->pr, true, stream, f16_scales, 1u, false, f16_acc_safe));
            if (w->signs_out_ptr) {
                size_t out_bpr = size_t(w->pr / 128u);
                return launch_fwht_f32_to_f32_post_batch(
                    out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
            }
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        };
        ftq_status result = enqueue_f16();
        ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
        return result == FTQ_OK ? cleanup : result;
    }

    /* Strict pure-F32 path (flags == 0 or fallback when ALLOW_FP16 is unset) */
    const unsigned ny_out = need_f32_out ? w->pr : w->fmt.rows;

    if (!w->signs_in_ptr && !need_f32_out) {
        return launch_gemm_f32_simt_strided(
            w->view(), w->pr, batch, d_x, ld_x, w->fmt.cols, 0,
            d_y, ld_y, w->fmt.rows, nullptr, 1u, false, false, stream);
    }

    size_t packed_aligned = 0, out_aligned = 0, total_bytes = 0;
    if ((w->signs_in_ptr && !mul_align256_size(size_t(batch), size_t(w->pc), sizeof(float), &packed_aligned)) ||
        (need_f32_out && !mul_align256_size(size_t(batch), size_t(w->pr), sizeof(float), &out_aligned)) ||
        !ftq_internal::safe_add_size(packed_aligned, out_aligned, &total_bytes)) {
        return FTQ_E_BAD_SHAPE;
    }
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_bytes, stream));
    float *packed_f32 = packed_aligned ? static_cast<float *>(tmp_raw) : nullptr;
    float *out = out_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + packed_aligned) : nullptr;

    auto enqueue_simt = [&]() -> ftq_status {
        const float *in_p = d_x;
        ptrdiff_t in_ld = ld_x;
        unsigned nx = w->fmt.cols;
        if (w->signs_in_ptr) {
            size_t in_bpr = size_t(w->pc / 128u);
            FTQ_RETURN_IF_ERROR(launch_fwht_f32_pre_batch_f32(
                d_x, ld_x, w->fmt.cols, packed_f32, batch, in_bpr, w->signs_in_ptr, nullptr, stream));
            in_p = packed_f32;
            in_ld = ptrdiff_t(w->pc);
            nx = w->pc;
        }
        FTQ_RETURN_IF_ERROR(launch_gemm_f32_simt_strided(
            w->view(), w->pr, batch, in_p, in_ld, nx, 0,
            need_f32_out ? out : d_y,
            need_f32_out ? ptrdiff_t(w->pr) : ld_y,
            ny_out, nullptr, 1u, false, false, stream));
        if (w->signs_out_ptr) {
            size_t out_bpr = size_t(w->pr / 128u);
            return launch_fwht_f32_to_f32_post_batch(
                out, d_y, ld_y, w->fmt.rows, batch, out_bpr, w->signs_out_ptr, stream);
        } else if (overlap) {
            return launch_copy_2d_f32(
                out, ptrdiff_t(w->pr), d_y, ld_y, batch, w->fmt.rows, stream);
        }
        return FTQ_OK;
    };
    ftq_status result = enqueue_simt();
    ftq_status cleanup = free_scratch_async(ctx, tmp_raw, stream);
    return result == FTQ_OK ? cleanup : result;
}

ftq_status ftq_cuda_bench_gemv(ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w,
                               uint32_t iters, double *best_us, double *out_payload_gbytes_per_sec) {
    if (!iters || !best_us || !out_payload_gbytes_per_sec) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    size_t target = std::max(size_t(512) << 20, size_t(ctx->prop.l2CacheSize) * 2);
    size_t copies = std::max<size_t>(2, 1 + (target - 1) / w->packed_payload_bytes);
    // Visit one copy per 256-byte region before visiting a neighbor.
    // Otherwise a tiny tensor can share an L2 line with the previous sample.
    size_t lanes = 1 + 255 / w->packed_payload_bytes;
    copies = ((copies + lanes - 1) / lanes) * lanes;
    if (copies > SIZE_MAX / w->payload_storage_bytes) return FTQ_E_OUT_OF_MEMORY;
    Buffer<uint8_t> pool;
    Buffer<uint16_t> x, y;
    FTQ_RETURN_IF_ERROR(pool.alloc(copies * w->payload_storage_bytes));
    if (!w->rates.p && w->tile_row_pitch_bytes > w->tile_row_width_bytes) {
        /* Copy only valid bytes per tile-row so borrowed pitched buffers never over-read the last row. */
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemset(pool.p, 0, w->payload_storage_bytes));
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy2D(pool.p, w->tile_row_pitch_bytes, w->payload_ptr, w->tile_row_pitch_bytes,
                                              w->tile_row_width_bytes, w->pr / 16, cudaMemcpyDeviceToDevice));
    } else {
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(pool.p, w->payload_ptr, w->readable_payload_bytes, cudaMemcpyDeviceToDevice));
    }
    // Double initialized copies on each pass, even for very small tensors.
    for (size_t used = 1; used < copies;) {
        size_t take = std::min(used, copies - used);
        FTQ_CUDA_RETURN_IF_ERROR(cudaMemcpy(
            pool.p + used * w->payload_storage_bytes, pool.p,
            take * w->payload_storage_bytes, cudaMemcpyDeviceToDevice));
        used += take;
    }
    std::unique_ptr<uint16_t[]> ones(new (std::nothrow) uint16_t[w->pc]);
    if (!ones) return FTQ_E_OUT_OF_MEMORY;
    std::fill_n(ones.get(), w->pc, uint16_t(0x3c00));
    FTQ_RETURN_IF_ERROR(x.upload(ones.get(), w->pc));
    FTQ_RETURN_IF_ERROR(y.alloc(w->pr));
    struct Event {
        cudaEvent_t e = nullptr;
        ftq_status release() {
            cudaEvent_t owned = e;
            e = nullptr;
            return owned ? status(cudaEventDestroy(owned)) : FTQ_OK;
        }
        ~Event() { (void)release(); }
    } start, stop;
    FTQ_CUDA_RETURN_IF_ERROR(cudaEventCreate(&start.e));
    FTQ_CUDA_RETURN_IF_ERROR(cudaEventCreate(&stop.e));
    Weights v = w->view();
    double best = std::numeric_limits<double>::infinity();
    const size_t regions = copies / lanes;
    // For tiny matrices, keep walking the cold pool across batches instead of
    // submitting millions of launches around a single pair of events.
    const size_t batchCopies = std::min<size_t>(copies, 1024);
    size_t slot = 0;
    for (uint64_t batch = 0; batch < uint64_t(iters) + 2; ++batch) {
        if (batch >= 2) FTQ_CUDA_RETURN_IF_ERROR(cudaEventRecord(start.e));
        for (size_t i = 0; i < batchCopies; ++i) {
            size_t copy = (slot % regions) * lanes + slot / regions;
            v.payload = pool.p + copy * w->payload_storage_bytes;
            if (++slot == copies) slot = 0;
            FTQ_RETURN_IF_ERROR(launch_gemv(v, w->pr, x.p, w->pc, y.p, w->pr, nullptr));
        }
        if (batch < 2) continue;
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventRecord(stop.e));
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventSynchronize(stop.e));
        float ms;
        FTQ_CUDA_RETURN_IF_ERROR(cudaEventElapsedTime(&ms, start.e, stop.e));
        if (ms > 0) best = std::min(best, double(ms) * 1000 / batchCopies);
    }
    if (!std::isfinite(best)) return FTQ_E_BACKEND;
    FTQ_RETURN_IF_ERROR(stop.release());
    FTQ_RETURN_IF_ERROR(start.release());
    FTQ_RETURN_IF_ERROR(y.release());
    FTQ_RETURN_IF_ERROR(x.release());
    FTQ_RETURN_IF_ERROR(pool.release());
    *best_us = best;
    *out_payload_gbytes_per_sec = double(w->packed_payload_bytes) / (best * 1000);
    return FTQ_OK;
}

} // extern "C"
