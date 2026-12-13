// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

static __device__ __forceinline__ long long llrint_rn_f64(double d) {
    long long v;
    asm("cvt.rni.s64.f64 %0, %1;" : "=l"(v) : "d"(d));
    return v;
}

template<class T>
static __device__ __forceinline__ double promote_to_f64_ieee(T v) {
    if constexpr (std::is_same<T, float>::value) {
        return f32_to_f64_ieee(v);
    } else if constexpr (std::is_same<T, uint16_t>::value) {
        return f32_to_f64_ieee(__half2float(__ushort_as_half(v)));
    } else {
        return double(int(v));
    }
}

static __device__ __forceinline__ int8_t quantize_scalar_f64(double val_d, double amax_d) {
    long long q = llrint_rn_f64(__ddiv_rn(__dmul_rn(127.0, val_d), amax_d));
    if (q > 127ll) q = 127ll;
    if (q < -127ll) q = -127ll;
    return static_cast<int8_t>(q);
}

/* Logical-domain IEEE binary64 per-token symmetric INT8 quantizer (immune to --use_fast_math FTZ). */
template<class SrcT>
__global__ void __launch_bounds__(256) quantize_log_i8_kernel(
    const SrcT *d_x, ptrdiff_t ld_x, uint32_t batch, uint32_t cols,
    int8_t *d_qx, float *d_x_scales) {
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ double sm_warp_mx[WARPS];
    __shared__ int sm_warp_bad[WARPS];
    __shared__ double sm_amax_d;
    __shared__ int sm_bad;

    const bool can_u32 = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(d_qx) & 3u) == 0u);

    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const SrcT *x_row = d_x + ptrdiff_t(m) * ld_x;
        double local_mx = 0.0;
        bool local_bad = false;
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            double xd = promote_to_f64_ieee(x_row[c]);
            if (!isfinite(xd)) {
                local_bad = true;
            } else {
                double ax = fabs(xd);
                if (ax > local_mx) local_mx = ax;
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            double other = shfl_xor_f64(local_mx, d);
            if (other > local_mx) local_mx = other;
        }
        int warp_bad = __any_sync(full, local_bad) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_bad[warp] = warp_bad;
        }
        __syncthreads();

        if (tid < 32u) {
            double mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0;
            int any_bad = (tid < WARPS) ? sm_warp_bad[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                double other = shfl_xor_f64(mx, d);
                if (other > mx) mx = other;
                any_bad |= __shfl_xor_sync(full, any_bad, d);
            }
            if (tid == 0u) {
                if (any_bad) {
                    sm_bad = 1;
                    sm_amax_d = 1.0;
                    d_x_scales[m] = __uint_as_float(0x7fc00000u);
                } else if (mx == 0.0) {
                    sm_bad = 1;
                    sm_amax_d = 1.0;
                    d_x_scales[m] = 0.0f;
                } else {
                    sm_bad = 0;
                    sm_amax_d = mx;
                    d_x_scales[m] = f64_to_f32_ieee(__ddiv_rn(mx, 127.0));
                }
            }
        }
        __syncthreads();

        int8_t *q_row = d_qx + size_t(m) * size_t(cols);
        const int is_bad = sm_bad;
        const double amax_d = sm_amax_d;
        if (can_u32) {
            for (size_t c4 = size_t(tid) * 4u; c4 < size_t(cols); c4 += size_t(gemv_threads) * 4u) {
                uint32_t packed = 0u;
                if (!is_bad) {
                    #pragma unroll
                    for (unsigned k = 0u; k < 4u; ++k) {
                        int8_t q = quantize_scalar_f64(promote_to_f64_ieee(x_row[c4 + k]), amax_d);
                        packed |= uint32_t(uint8_t(q)) << (8u * k);
                    }
                }
                *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
            }
        } else {
            for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
                q_row[c] = is_bad ? int8_t(0) : quantize_scalar_f64(promote_to_f64_ieee(x_row[c]), amax_d);
            }
        }
        __syncthreads();
    }
}

/* Stored-domain IEEE binary64 unnormalized 7-stage FWHT-128 + per-token symmetric INT8 quantizer.
 * Used identically for quantize_x_i8_device(ROT_IN) and Path 2a requantization (SrcT = int8_t).
 * One 256-thread CTA processes row m; 1/sqrt(128) is applied solely to row scales after q rounding. */
template<class SrcT>
__global__ void __launch_bounds__(256) quantize_rot128_i8_kernel(
    const SrcT *d_x, ptrdiff_t ld_x, uint32_t batch, uint32_t valid_cols, uint32_t padded_cols,
    const uint8_t *signs_in, int8_t *d_qx, float *d_x_scales) {
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const size_t blocks_per_row = size_t(padded_cols / 128u);
    __shared__ double sm_warp_mx[WARPS];
    __shared__ int sm_warp_bad[WARPS];
    __shared__ double sm_amax_d;
    __shared__ int sm_bad;

    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const SrcT *x_row = d_x + ptrdiff_t(m) * ld_x;
        double local_mx = 0.0;
        bool local_bad = false;
        double cached_u[4];

        for (size_t sb = warp; sb < blocks_per_row; sb += WARPS) {
            size_t col_base = sb * 128u;
            double a[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * unsigned(k);
                size_t col = col_base + i;
                double v = (col < size_t(valid_cols)) ? promote_to_f64_ieee(x_row[col]) : 0.0;
                if (!isfinite(v)) {
                    local_bad = true;
                    v = 0.0;
                }
                if (signs_in && ((signs_in[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) v = -v;
                a[k] = v;
            }
            fwht128_warp_unnorm_f64(a, lane);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                double ax = fabs(a[k]);
                if (ax > local_mx) local_mx = ax;
                cached_u[k] = a[k];
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            double other = shfl_xor_f64(local_mx, d);
            if (other > local_mx) local_mx = other;
        }
        int warp_bad = __any_sync(full, local_bad) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_bad[warp] = warp_bad;
        }
        __syncthreads();

        if (tid < 32u) {
            double mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0;
            int any_bad = (tid < WARPS) ? sm_warp_bad[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                double other = shfl_xor_f64(mx, d);
                if (other > mx) mx = other;
                any_bad |= __shfl_xor_sync(full, any_bad, d);
            }
            if (tid == 0u) {
                if (any_bad) {
                    sm_bad = 1;
                    sm_amax_d = 1.0;
                    d_x_scales[m] = __uint_as_float(0x7fc00000u);
                } else if (mx == 0.0) {
                    sm_bad = 1;
                    sm_amax_d = 1.0;
                    d_x_scales[m] = 0.0f;
                } else {
                    sm_bad = 0;
                    sm_amax_d = mx;
                    d_x_scales[m] = f64_to_f32_ieee(__ddiv_rn(__dmul_rn(mx, FTQ_INV_SQRT128_F64), 127.0));
                }
            }
        }
        __syncthreads();

        int8_t *q_row = d_qx + size_t(m) * size_t(padded_cols);
        const int is_bad = sm_bad;
        const double amax_d = sm_amax_d;
        if (blocks_per_row <= WARPS) {
            if (warp < blocks_per_row) {
                size_t col_base = size_t(warp) * 128u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    unsigned i = lane + 32u * unsigned(k);
                    q_row[col_base + i] = is_bad ? int8_t(0) : quantize_scalar_f64(cached_u[k], amax_d);
                }
            }
        } else {
            for (size_t sb = warp; sb < blocks_per_row; sb += WARPS) {
                size_t col_base = sb * 128u;
                double a[4];
                if (!is_bad) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        unsigned i = lane + 32u * unsigned(k);
                        size_t col = col_base + i;
                        double v = (col < size_t(valid_cols)) ? promote_to_f64_ieee(x_row[col]) : 0.0;
                        if (signs_in && ((signs_in[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) v = -v;
                        a[k] = v;
                    }
                    fwht128_warp_unnorm_f64(a, lane);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    unsigned i = lane + 32u * unsigned(k);
                    q_row[col_base + i] = is_bad ? int8_t(0) : quantize_scalar_f64(a[k], amax_d);
                }
            }
        }
        __syncthreads();
    }
}

/* Native W8A8 repack: copies [0, effective_cols) per row from byte-strided/unaligned d_qx
 * and zeroes [effective_cols, k_pad32) into 32B-aligned workspace rows. */
__global__ void repack_qx_i8_kernel(
    const int8_t *d_qx, size_t qx_row_stride_bytes, uint32_t batch,
    uint32_t effective_cols, unsigned k_pad32, int8_t *q_pad) {
    unsigned tid = threadIdx.x;
    for (uint64_t m = blockIdx.x; m < uint64_t(batch); m += gridDim.x) {
        const int8_t *src = d_qx + size_t(m) * qx_row_stride_bytes;
        int8_t *dst = q_pad + size_t(m) * size_t(k_pad32);
        for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            uint32_t packed = 0u;
            #pragma unroll
            for (unsigned k = 0u; k < 4u; ++k) {
                size_t col = c4 + k;
                if (col < size_t(effective_cols)) {
                    packed |= uint32_t(uint8_t(src[col])) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(dst + c4) = packed;
        }
    }
}

__global__ void convert_2d_i8_to_f16_kernel(
    const int8_t *src, size_t row_stride_bytes, uint32_t batch,
    uint32_t valid_cols, uint16_t *dst) {
    size_t total = size_t(batch) * size_t(valid_cols);
    for (size_t idx = size_t(blockIdx.x) * threads + threadIdx.x; idx < total;
         idx += size_t(gridDim.x) * threads) {
        size_t m = idx / valid_cols;
        size_t c = idx - m * valid_cols;
        write_value(dst + idx, float(int(src[m * row_stride_bytes + c])));
    }
}

__global__ void fwht_i8_to_f16_pre_batch_kernel(
    const int8_t *src, size_t row_stride_bytes, unsigned valid_cols,
    uint16_t *dst_f16, uint32_t batch, size_t blocks_per_row, const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const int8_t *x_row = src + m * row_stride_bytes;
        uint16_t *dst_blk = dst_f16 + b * 128u;
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * unsigned(k);
            size_t col = col_base + i;
            float v = (col < size_t(valid_cols)) ? float(int(x_row[col])) : 0.0f;
            if (signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) v = -v;
            a[k] = v;
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & unsigned(d)) ? (v - a[k]) : (a[k] + v);
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * unsigned(k);
            write_value(dst_blk + i, a[k] * 0.08838834764831844f);
        }
    }
}

__global__ void fwht_i8_to_f64_pre_batch_kernel(
    const int8_t *src, size_t row_stride_bytes, unsigned valid_cols,
    double *dst_f64, uint32_t batch, size_t blocks_per_row, const uint8_t *signs) {
    unsigned lane = threadIdx.x & 31u;
    size_t total_blocks = size_t(batch) * blocks_per_row;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        size_t m = b / blocks_per_row;
        size_t sb = b - m * blocks_per_row;
        size_t col_base = sb * 128u;
        const int8_t *x_row = src + m * row_stride_bytes;
        double *dst_blk = dst_f64 + b * 128u;
        double a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * unsigned(k);
            size_t col = col_base + i;
            double v = (col < size_t(valid_cols)) ? double(int(x_row[col])) : 0.0;
            if (signs && ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u)) v = -v;
            a[k] = v;
        }
        fwht128_warp_unnorm_f64(a, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * unsigned(k);
            dst_blk[i] = __dmul_rn(a[k], FTQ_INV_SQRT128_F64);
        }
    }
}

inline bool strided_span_bytes(uint32_t batch, size_t row_stride_bytes, size_t valid_bytes, uint64_t *out_bytes) {
    if (batch == 0u) {
        *out_bytes = 0u;
        return true;
    }
    size_t tail = 0u, span = 0u;
    if (!ftq_internal::safe_mul_size(size_t(batch - 1u), row_stride_bytes, &tail) ||
        !ftq_internal::safe_add_size(tail, valid_bytes, &span) ||
        tail > size_t(PTRDIFF_MAX) - valid_bytes) {
        return false;
    }
    *out_bytes = uint64_t(span);
    return true;
}

template<class X>
static __device__ __forceinline__ double read_simt_x_f64(X v) {
    if constexpr (std::is_same<X, int8_t>::value) return double(int(v));
    else if constexpr (std::is_same<X, float>::value) return f32_to_f64_ieee(v);
    else return v;
}

// Explicit IEEE operations keep scalar decode independent of --use_fast_math
template<class X, class Acc, class Y>
__global__ void __launch_bounds__(256) gemm_f32_simt_kernel(
    Weights w, uint32_t batch, const X *d_x, ptrdiff_t ld_x, unsigned nx,
    Y *d_y, ptrdiff_t ld_y, unsigned ny,
    const float *x_scales, size_t x_scale_stride_elems) {
    constexpr unsigned BM = 16u;
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ Acc partials[WARPS][BM][16];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    unsigned tr = blockIdx.x;
    if (tr * 16u >= ny) return;

    unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
    const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
    uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
    for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
    __syncthreads();

    TileRowRate rate = tile_row_rate(w, tr);
    unsigned fb = rate.fine_bits;
    unsigned nc = rate.nc;
    unsigned tw = rate.tile_bytes / 4u;
    const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    unsigned tiles = w.pc / 16u;
    float center = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

    for (uint64_t m_base = uint64_t(blockIdx.y) * BM; m_base < uint64_t(batch); m_base += uint64_t(gridDim.y) * BM) {
        uint32_t cnt = min(BM, uint32_t(uint64_t(batch) - m_base));
        Acc acc[BM];
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] = Acc(0);

        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx) {
                unsigned valid = min(16u, nx - tc * 16u);
                if constexpr (std::is_same<Acc, double>::value) {
                    double wx[8], wy[8];
                    const double delta_d = f32_to_f64_ieee(rate.fine_delta);
                    const double center_d = double(center);
                    #pragma unroll
                    for (unsigned i = 0u; i < 8u; ++i) {
                        float2 c2 = emit(lut_sm, states[i], w.lut_shift, w.lut_mask);
                        wx[i] = f32_to_f64_ieee(c2.x);
                        wy[i] = f32_to_f64_ieee(c2.y);
                        if (fb) {
                            wx[i] = __dadd_rn(wx[i], __dmul_rn(delta_d, double(fine_code(planes, fb, 2u * i)) - center_d));
                            wy[i] = __dadd_rn(wy[i], __dmul_rn(delta_d, double(fine_code(planes, fb, 2u * i + 1u)) - center_d));
                        }
                    }
                    #pragma unroll
                    for (unsigned m = 0u; m < BM; ++m) {
                        if (m < cnt) {
                            const X *xm = d_x + size_t(m_base + m) * size_t(ld_x) + tc * 16u;
                            #pragma unroll
                            for (unsigned i = 0u; i < 8u; ++i) {
                                if (2u * i < valid) acc[m] = __dadd_rn(acc[m], __dmul_rn(wx[i], read_simt_x_f64(xm[2u * i])));
                                if (2u * i + 1u < valid) acc[m] = __dadd_rn(acc[m], __dmul_rn(wy[i], read_simt_x_f64(xm[2u * i + 1u])));
                            }
                        }
                    }
                } else {
                    float2 w2[8];
                    #pragma unroll
                    for (unsigned i = 0u; i < 8u; ++i) {
                        w2[i] = emit(lut_sm, states[i], w.lut_shift, w.lut_mask);
                        if (fb) {
                            w2[i].x += rate.fine_delta * (float(fine_code(planes, fb, 2u * i)) - center);
                            w2[i].y += rate.fine_delta * (float(fine_code(planes, fb, 2u * i + 1u)) - center);
                        }
                    }
                    #pragma unroll
                    for (unsigned m = 0u; m < BM; ++m) {
                        if (m < cnt) {
                            const X *xm = d_x + size_t(m_base + m) * size_t(ld_x) + tc * 16u;
                            #pragma unroll
                            for (unsigned i = 0u; i < 8u; ++i) {
                                if (2u * i < valid) acc[m] = fmaf(w2[i].x, xm[2u * i], acc[m]);
                                if (2u * i + 1u < valid) acc[m] = fmaf(w2[i].y, xm[2u * i + 1u], acc[m]);
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) {
            if constexpr (std::is_same<Acc, double>::value) acc[m] = __dadd_rn(acc[m], shfl_xor_f64(acc[m], 16));
            else acc[m] += __shfl_xor_sync(full, acc[m], 16);
        }
        __syncthreads();
        if (lane < 16u) {
            #pragma unroll
            for (unsigned m = 0u; m < BM; ++m) partials[warp][m][r] = acc[m];
        }
        __syncthreads();
        if (tid < BM * 16u) {
            unsigned m = tid >> 4;
            unsigned r_out = tid & 15u;
            unsigned row = tr * 16u + r_out;
            if (m < cnt && row < ny) {
                uint64_t m_glob = m_base + m;
                if constexpr (std::is_same<Acc, double>::value) {
                    double sum = 0.0;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum = __dadd_rn(sum, partials[k][m][r_out]);
                    double v_d = __dmul_rn(sum, f32_to_f64_ieee(w.scales[row]));
                    if (x_scales) v_d = __dmul_rn(v_d, f32_to_f64_ieee(x_scales[size_t(m_glob) * x_scale_stride_elems]));
                    write_epilogue_value(d_y + size_t(m_glob) * size_t(ld_y) + row, v_d);
                } else {
                    float sum = 0.0f;
                    #pragma unroll
                    for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][m][r_out];
                    d_y[size_t(m_glob) * size_t(ld_y) + row] = Y(sum * w.scales[row]);
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

namespace ftq_cuda_internal {

ftq_status launch_gemm_f32_simt_strided(
    Weights v, unsigned pr, uint32_t batch,
    const void *d_x, ptrdiff_t ld_x, unsigned nx, int x_kind,
    void *d_y, ptrdiff_t ld_y, unsigned ny,
    const float *x_scales, size_t x_scale_stride_elems,
    bool acc_f64, bool y_is_f64, cudaStream_t stream) {
    const unsigned gy_simt = unsigned(std::min<uint64_t>(65535u, (uint64_t(batch) + 15u) / 16u));
    const dim3 g_simt((ny + 15u) / 16u, gy_simt);
    if (!acc_f64 && x_kind == 0 && !y_is_f64) {
        gemm_f32_simt_kernel<float, float, float><<<g_simt, gemv_threads, 0, stream>>>(
            v, batch, static_cast<const float *>(d_x), ld_x, nx,
            static_cast<float *>(d_y), ld_y, ny, x_scales, x_scale_stride_elems);
        return status(cudaGetLastError());
    }
    if (x_kind == 1) {
        if (y_is_f64) {
            gemm_f32_simt_kernel<int8_t, double, double><<<g_simt, gemv_threads, 0, stream>>>(
                v, batch, static_cast<const int8_t *>(d_x), ld_x, nx,
                static_cast<double *>(d_y), ld_y, ny, x_scales, x_scale_stride_elems);
        } else {
            gemm_f32_simt_kernel<int8_t, double, float><<<g_simt, gemv_threads, 0, stream>>>(
                v, batch, static_cast<const int8_t *>(d_x), ld_x, nx,
                static_cast<float *>(d_y), ld_y, ny, x_scales, x_scale_stride_elems);
        }
        return status(cudaGetLastError());
    }
    if (x_kind == 2) {
        if (y_is_f64) {
            gemm_f32_simt_kernel<double, double, double><<<g_simt, gemv_threads, 0, stream>>>(
                v, batch, static_cast<const double *>(d_x), ld_x, nx,
                static_cast<double *>(d_y), ld_y, ny, x_scales, x_scale_stride_elems);
        } else {
            gemm_f32_simt_kernel<double, double, float><<<g_simt, gemv_threads, 0, stream>>>(
                v, batch, static_cast<const double *>(d_x), ld_x, nx,
                static_cast<float *>(d_y), ld_y, ny, x_scales, x_scale_stride_elems);
        }
        return status(cudaGetLastError());
    }
    return FTQ_E_INVALID_ARG;
}

} // namespace ftq_cuda_internal

extern "C" {

ftq_status ftq_cuda_quantize_x_i8_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w_rot_ref,
    uint32_t batch, uint32_t cols,
    const void *d_x, uint32_t x_dtype, ptrdiff_t x_row_stride_bytes,
    int8_t *d_qx, float *d_x_scales, ftq_act_i8_desc *act_out_desc,
    void *cuda_stream) {
    if (!ctx) return FTQ_E_INVALID_ARG;
    DeviceGuard guard;
    if (w_rot_ref) {
        FTQ_RETURN_IF_ERROR(bind(ctx, w_rot_ref, guard));
    } else {
        FTQ_RETURN_IF_ERROR(guard.enter(ctx->device));
    }
    if (cols == 0u || (w_rot_ref && cols != w_rot_ref->fmt.cols)) return FTQ_E_BAD_SHAPE;

    size_t elem_bytes = 0u;
    if (x_dtype == FTQ_ACT_DTYPE_FP32) elem_bytes = sizeof(float);
    else if (x_dtype == FTQ_ACT_DTYPE_FP16) elem_bytes = sizeof(uint16_t);
    else return FTQ_E_UNSUPPORTED;

    if (x_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((size_t(x_row_stride_bytes) % elem_bytes) != 0u) return FTQ_E_BAD_ALIGNMENT;
    size_t min_x_bytes = 0u;
    if (!ftq_internal::safe_mul_size(size_t(cols), elem_bytes, &min_x_bytes)) return FTQ_E_BAD_SHAPE;
    if (x_row_stride_bytes != 0 && size_t(x_row_stride_bytes) < min_x_bytes) return FTQ_E_INVALID_ARG;

    const bool apply_rot = (w_rot_ref != nullptr) && ((w_rot_ref->fmt.flags & FTQ_F_ROT_IN_128) != 0u);
    const uint32_t out_cols = apply_rot ? w_rot_ref->pc : cols;
    const uint32_t out_domain = apply_rot ? FTQ_ACT_DOMAIN_STORED : FTQ_ACT_DOMAIN_LOGICAL;
    if (out_cols < cols) return FTQ_E_BAD_SHAPE;
    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;

    const size_t eff_x_stride_bytes = x_row_stride_bytes ? size_t(x_row_stride_bytes) : min_x_bytes;
    uint64_t span_x = 0u, span_qx = 0u, span_xs = 0u;
    if (!strided_span_bytes(batch, eff_x_stride_bytes, min_x_bytes, &span_x) ||
        !strided_span_bytes(batch, size_t(out_cols), size_t(out_cols), &span_qx) ||
        !strided_span_bytes(batch, sizeof(float), sizeof(float), &span_xs)) {
        return FTQ_E_BAD_SHAPE;
    }

    uint32_t caller_cap = 0u;
    if (act_out_desc) {
        caller_cap = act_out_desc->struct_size;
        if (caller_cap < uint32_t(sizeof(ftq_act_i8_desc)) || caller_cap > 4096u) {
            return FTQ_E_ABI_MISMATCH;
        }
    }

    auto commit_out_desc = [&]() {
        if (act_out_desc) {
            if (caller_cap > uint32_t(sizeof(ftq_act_i8_desc))) {
                std::memset(reinterpret_cast<uint8_t *>(act_out_desc) + sizeof(ftq_act_i8_desc), 0,
                            size_t(caller_cap) - sizeof(ftq_act_i8_desc));
            }
            ftq_act_i8_desc_init(act_out_desc);
            act_out_desc->domain = out_domain;
        }
    };

    if (batch == 0u) {
        commit_out_desc();
        return FTQ_OK;
    }

    if (!d_x || !d_qx || !d_x_scales) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_x) % elem_bytes) != 0u ||
        (reinterpret_cast<uintptr_t>(d_x_scales) & 3u) != 0u) {
        return FTQ_E_BAD_ALIGNMENT;
    }
    if (ftq_internal::ranges_overlap(d_x, span_x, d_qx, span_qx) ||
        ftq_internal::ranges_overlap(d_x, span_x, d_x_scales, span_xs) ||
        ftq_internal::ranges_overlap(d_qx, span_qx, d_x_scales, span_xs)) {
        return FTQ_E_INVALID_ARG;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const ptrdiff_t ld_x = ptrdiff_t(eff_x_stride_bytes / elem_bytes);
    if (apply_rot) {
        if (x_dtype == FTQ_ACT_DTYPE_FP32) {
            quantize_rot128_i8_kernel<float><<<grid(batch), gemv_threads, 0, stream>>>(
                static_cast<const float *>(d_x), ld_x, batch, cols, out_cols,
                w_rot_ref->signs_in_ptr, d_qx, d_x_scales);
        } else {
            quantize_rot128_i8_kernel<uint16_t><<<grid(batch), gemv_threads, 0, stream>>>(
                static_cast<const uint16_t *>(d_x), ld_x, batch, cols, out_cols,
                w_rot_ref->signs_in_ptr, d_qx, d_x_scales);
        }
    } else {
        if (x_dtype == FTQ_ACT_DTYPE_FP32) {
            quantize_log_i8_kernel<float><<<grid(batch), gemv_threads, 0, stream>>>(
                static_cast<const float *>(d_x), ld_x, batch, cols, d_qx, d_x_scales);
        } else {
            quantize_log_i8_kernel<uint16_t><<<grid(batch), gemv_threads, 0, stream>>>(
                static_cast<const uint16_t *>(d_x), ld_x, batch, cols, d_qx, d_x_scales);
        }
    }
    FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    commit_out_desc();
    return FTQ_OK;
}

ftq_status ftq_cuda_gemm_i8_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_tensor *w, uint32_t batch,
    const int8_t *d_qx, const float *d_x_scales, const ftq_act_i8_desc *act,
    float *d_y, ptrdiff_t y_row_stride_bytes, uint32_t gemm_flags, void *cuda_stream) {
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind(ctx, w, guard));
    if (!act) return FTQ_E_INVALID_ARG;
    if (act->struct_size < uint32_t(sizeof(ftq_act_i8_desc)) || act->struct_size > 4096u) {
        return FTQ_E_ABI_MISMATCH;
    }
    const uint8_t *act_bytes = reinterpret_cast<const uint8_t *>(act);
    for (uint32_t i = uint32_t(sizeof(ftq_act_i8_desc)); i < act->struct_size; ++i) {
        if (act_bytes[i] != 0u) return FTQ_E_UNSUPPORTED;
    }
    if (act->domain != FTQ_ACT_DOMAIN_LOGICAL && act->domain != FTQ_ACT_DOMAIN_STORED) {
        return FTQ_E_UNSUPPORTED;
    }
    if (act->group_size != 0u || act->scale_kind != FTQ_SCALE_FP32) {
        return FTQ_E_UNSUPPORTED;
    }

    const bool has_rot_in = (w->fmt.flags & FTQ_F_ROT_IN_128) != 0u;
    const uint32_t domain_cols = (act->domain == FTQ_ACT_DOMAIN_STORED) ? w->pc : w->fmt.cols;
    const uint32_t effective_cols = (act->domain == FTQ_ACT_DOMAIN_STORED && has_rot_in) ? w->pc : w->fmt.cols;
    const uint64_t k_pad32_u64 = (uint64_t(w->pc) + 31ull) & ~31ull;

    if (act->q_row_stride_bytes != 0u && act->q_row_stride_bytes < uint64_t(domain_cols)) {
        return FTQ_E_INVALID_ARG;
    }
    if (act->q_row_stride_bytes > uint64_t(SIZE_MAX)) return FTQ_E_BAD_SHAPE;
    const size_t eff_q_stride_bytes = act->q_row_stride_bytes ? size_t(act->q_row_stride_bytes) : size_t(domain_cols);

    if (act->scale_row_stride_bytes != 0u && (act->scale_row_stride_bytes & 3u) != 0u) {
        return FTQ_E_BAD_ALIGNMENT;
    }
    if (act->scale_row_stride_bytes > uint64_t(SIZE_MAX)) return FTQ_E_BAD_SHAPE;
    const size_t eff_xs_stride_elems = act->scale_row_stride_bytes ? size_t(act->scale_row_stride_bytes / 4u) : 1u;

    if (y_row_stride_bytes < 0) return FTQ_E_INVALID_ARG;
    if ((y_row_stride_bytes & 3) != 0) return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_y < ptrdiff_t(w->fmt.rows)) return FTQ_E_INVALID_ARG;

    const uint32_t allowed = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16 | FTQ_GEMM_STRICT_INT8;
    if ((gemm_flags & ~allowed) != 0u) return FTQ_E_UNSUPPORTED;
    const bool strict_i8 = (gemm_flags & FTQ_GEMM_STRICT_INT8) != 0u;
    const bool allow_w8 = (gemm_flags & FTQ_GEMM_ALLOW_W8A8) != 0u;
    const bool allow_fp16 = (gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u;
    if (strict_i8 && !allow_w8) return FTQ_E_INVALID_ARG;

    if (batch > UINT32_MAX - 15u) return FTQ_E_BAD_SHAPE;
    uint64_t span_qx = 0u, span_xs = 0u, span_y = 0u;
    if (!strided_span_bytes(batch, eff_q_stride_bytes, size_t(domain_cols), &span_qx) ||
        !strided_span_bytes(batch, eff_xs_stride_elems * sizeof(float), sizeof(float), &span_xs) ||
        !strided_span_bytes(batch, size_t(ld_y) * sizeof(float), size_t(w->fmt.rows) * sizeof(float), &span_y)) {
        return FTQ_E_BAD_SHAPE;
    }

    const bool domain_matched = (act->domain == FTQ_ACT_DOMAIN_STORED) || !has_rot_in;
    const bool w8_elig = ftq_cuda_tensor_is_w8a8_eligible(w) && (k_pad32_u64 <= 1048576ull);
    const bool native_eligible = w8_elig && domain_matched;
    const bool use_native = allow_w8 && native_eligible;
    if (strict_i8 && !native_eligible) return FTQ_E_UNSUPPORTED;

    if (batch == 0u) return FTQ_OK;

    if (!d_qx || !d_x_scales || !d_y) return FTQ_E_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(d_x_scales) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_y) & 3u) != 0u) {
        return FTQ_E_BAD_ALIGNMENT;
    }

    const bool overlap_y = ftq_internal::ranges_overlap(d_qx, span_qx, d_y, span_y) ||
                           ftq_internal::ranges_overlap(d_x_scales, span_xs, d_y, span_y);
    const bool need_f64_rot_out = (w->signs_out_ptr != nullptr);
    const bool need_f32_alias_out = (!need_f64_rot_out) && overlap_y;
    const bool use_path_2a = (!use_native) && allow_w8 && (!domain_matched) && w8_elig;
    const bool use_path_2b = (!use_native) && (!use_path_2a) && allow_fp16 && (ctx->prop.major >= 8) && w->fp16_mma_safe;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);
    const unsigned ny_out = need_f64_rot_out ? w->pr : w->fmt.rows;
    const ptrdiff_t out_ld = need_f64_rot_out ? ptrdiff_t(w->pr)
                                              : (need_f32_alias_out ? ptrdiff_t(w->fmt.rows) : ld_y);

    const unsigned k_pad32 = (use_native || use_path_2a) ? unsigned(k_pad32_u64) : 0u;
    size_t in_buf_aligned = 0u, rot_sc_aligned = 0u, out_aligned = 0u;
    bool need_repack = false;
    if (use_native) {
        const bool zero_copy = ((reinterpret_cast<uintptr_t>(d_qx) & 3u) == 0u) &&
                               ((eff_q_stride_bytes & 3u) == 0u) &&
                               (effective_cols == k_pad32);
        need_repack = !zero_copy;
        if (need_repack) {
            size_t qb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(batch), size_t(k_pad32), &qb) ||
                !align256_size(qb, &in_buf_aligned)) {
                return FTQ_E_BAD_SHAPE;
            }
        }
    } else if (use_path_2a) {
        size_t qb = 0u, scb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(k_pad32), &qb) ||
            !align256_size(qb, &in_buf_aligned) ||
            !ftq_internal::safe_mul_size(size_t(batch), sizeof(float), &scb) ||
            !align256_size(scb, &rot_sc_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    } else if (use_path_2b) {
        const unsigned nx_16 = domain_matched ? effective_cols : w->pc;
        size_t elems = 0u, bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(nx_16), &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(uint16_t), &bytes) ||
            !align256_size(bytes, &in_buf_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    } else if (!domain_matched) {
        /* Path 2c (LOGICAL + ROT_IN) transforms to IEEE binary64[batch, w->pc]. */
        size_t elems = 0u, bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pc), &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(double), &bytes) ||
            !align256_size(bytes, &in_buf_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    }

    if (need_f64_rot_out) {
        size_t elems = 0u, bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->pr), &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(double), &bytes) ||
            !align256_size(bytes, &out_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    } else if (need_f32_alias_out) {
        size_t elems = 0u, bytes = 0u;
        if (!ftq_internal::safe_mul_size(size_t(batch), size_t(w->fmt.rows), &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(float), &bytes) ||
            !align256_size(bytes, &out_aligned)) {
            return FTQ_E_BAD_SHAPE;
        }
    }

    size_t total_scratch = 0u;
    if (!ftq_internal::safe_add_size(in_buf_aligned, rot_sc_aligned, &total_scratch) ||
        !ftq_internal::safe_add_size(total_scratch, out_aligned, &total_scratch)) {
        return FTQ_E_BAD_SHAPE;
    }

    void *tmp_raw = nullptr;
    if (total_scratch > 0u) {
        FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_scratch, stream));
    }
    uint8_t *cursor = static_cast<uint8_t *>(tmp_raw);
    uint8_t *in_buf = in_buf_aligned ? cursor : nullptr;
    cursor += in_buf_aligned;
    float *rot_sc = rot_sc_aligned ? reinterpret_cast<float *>(cursor) : nullptr;
    cursor += rot_sc_aligned;
    void *out_ptr = (need_f64_rot_out || need_f32_alias_out) ? static_cast<void *>(cursor) : static_cast<void *>(d_y);

    auto enqueue = [&]() -> ftq_status {
        if (use_native) {
            const int8_t *q_in = d_qx;
            size_t q_stride = eff_q_stride_bytes;
            if (need_repack) {
                int8_t *q_pad = reinterpret_cast<int8_t *>(in_buf);
                repack_qx_i8_kernel<<<grid(batch), gemv_threads, 0, stream>>>(
                    d_qx, eff_q_stride_bytes, batch, effective_cols, k_pad32, q_pad);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
                q_in = q_pad;
                q_stride = size_t(k_pad32);
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8_strided(
                w->view(), w->pr, batch, q_in, q_stride,
                d_x_scales, eff_xs_stride_elems, nullptr, 1u,
                out_ptr, out_ld, ny_out, need_f64_rot_out, stream));
        } else if (use_path_2a) {
            int8_t *q_rot = reinterpret_cast<int8_t *>(in_buf);
            quantize_rot128_i8_kernel<int8_t><<<grid(batch), gemv_threads, 0, stream>>>(
                d_qx, ptrdiff_t(eff_q_stride_bytes), batch, w->fmt.cols, w->pc,
                w->signs_in_ptr, q_rot, rot_sc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_RETURN_IF_ERROR(launch_gemm_w8a8_strided(
                w->view(), w->pr, batch, q_rot, size_t(w->pc),
                rot_sc, 1u, d_x_scales, eff_xs_stride_elems,
                out_ptr, out_ld, ny_out, need_f64_rot_out, stream));
        } else if (use_path_2b) {
            uint16_t *x16 = reinterpret_cast<uint16_t *>(in_buf);
            const unsigned nx_16 = domain_matched ? effective_cols : w->pc;
            if (!domain_matched) {
                size_t total_blocks = size_t(batch) * size_t(w->pc / 128u);
                fwht_i8_to_f16_pre_batch_kernel<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    d_qx, eff_q_stride_bytes, w->fmt.cols, x16, batch, size_t(w->pc / 128u), w->signs_in_ptr);
            } else {
                size_t total = size_t(batch) * size_t(nx_16);
                convert_2d_i8_to_f16_kernel<<<grid((total + threads - 1u) / threads), threads, 0, stream>>>(
                    d_qx, eff_q_stride_bytes, batch, nx_16, x16);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            FTQ_RETURN_IF_ERROR(launch_gemm_f16_strided(
                w->view(), w->pr, batch, x16, ptrdiff_t(nx_16), nx_16,
                out_ptr, out_ld, ny_out, /*allow_mma=*/true, stream,
                d_x_scales, eff_xs_stride_elems, /*ieee_f64_epilogue=*/true, need_f64_rot_out));
        } else {
            const void *x_simt = d_qx;
            ptrdiff_t ld_simt = ptrdiff_t(eff_q_stride_bytes);
            unsigned nx_simt = effective_cols;
            int x_kind = 1; /* int8_t */
            if (!domain_matched) {
                double *x64 = reinterpret_cast<double *>(in_buf);
                size_t total_blocks = size_t(batch) * size_t(w->pc / 128u);
                fwht_i8_to_f64_pre_batch_kernel<<<grid((total_blocks + 3u) / 4u), threads, 0, stream>>>(
                    d_qx, eff_q_stride_bytes, w->fmt.cols, x64, batch, size_t(w->pc / 128u), w->signs_in_ptr);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
                x_simt = x64;
                ld_simt = ptrdiff_t(w->pc);
                nx_simt = w->pc;
                x_kind = 2; /* double */
            }
            FTQ_RETURN_IF_ERROR(launch_gemm_f32_simt_strided(
                w->view(), w->pr, batch, x_simt, ld_simt, nx_simt, x_kind,
                out_ptr, out_ld, ny_out, d_x_scales, eff_xs_stride_elems,
                /*acc_f64=*/true, need_f64_rot_out, stream));
        }

        if (need_f64_rot_out) {
            return launch_fwht_f64_to_f32_post_batch(
                static_cast<const double *>(out_ptr), d_y, ld_y, w->fmt.rows,
                batch, size_t(w->pr / 128u), w->signs_out_ptr, stream);
        }
        if (need_f32_alias_out) {
            return launch_copy_2d_f32(
                static_cast<const float *>(out_ptr), ptrdiff_t(w->fmt.rows),
                d_y, ld_y, batch, w->fmt.rows, stream);
        }
        return FTQ_OK;
    };

    ftq_status result = enqueue();
    ftq_status cleanup = tmp_raw ? free_scratch_async(ctx, tmp_raw, stream) : FTQ_OK;
    return result == FTQ_OK ? cleanup : result;
}

} // extern "C"
