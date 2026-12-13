// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_cuda_internal.cuh"

using namespace ftq_cuda_internal;

namespace {

struct MoeTileDesc {
    uint32_t slot;
    uint32_t pair_begin;
    uint32_t count;
    uint32_t pad;
};

/* ---------- MoE Prefill Grouped Planner & Kernels ---------- */

__device__ __forceinline__ uint8_t select_slot_bucket(
    uint32_t slot, uint32_t count, bool want_w8a8, bool allow_f16_mma,
    bool all_w8_fast, bool all_f16_fast,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok) {
    if (all_w8_fast) return 0u;
    if (all_f16_fast) return 1u;
    if (want_w8a8 && d_slot_w8a8_ok[slot] && count >= 8u) return 0u;
    if (allow_f16_mma && d_slot_fp16_mma_ok[slot] && count >= 5u) return 1u;
    return 2u;
}

__device__ __forceinline__ uint32_t bucket_tile_m(uint8_t b, uint32_t mma_tile_m) {
    return (b == 2u) ? 16u : mma_tile_m;
}

__device__ __forceinline__ uint32_t block_inclusive_scan_256(
    uint32_t val, uint32_t *sm_warp, unsigned warp, unsigned lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= unsigned(off)) val += n;
    }
    if (lane == 31u) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        uint32_t wt = (lane < 8u) ? sm_warp[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= unsigned(off)) wt += n;
        }
        if (lane < 8u) sm_warp[lane] = wt;
    }
    __syncthreads();
    return ((warp > 0u) ? sm_warp[warp - 1u] : 0u) + val;
}

__device__ __forceinline__ uint64_t block_inclusive_scan_256_u64(
    uint64_t val, uint64_t *sm_warp, unsigned warp, unsigned lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint64_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= unsigned(off)) val += n;
    }
    if (lane == 31u) sm_warp[warp] = val;
    __syncthreads();
    if (warp == 0u) {
        uint64_t wt = (lane < 8u) ? sm_warp[lane] : 0ull;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint64_t n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= unsigned(off)) wt += n;
        }
        if (lane < 8u) sm_warp[lane] = wt;
    }
    __syncthreads();
    return ((warp > 0u) ? sm_warp[warp - 1u] : 0ull) + val;
}

/* Fast single-CTA histogram + parallel exclusive scan + pair scatter + tile emission for max_slots <= 1024. */
__global__ void __launch_bounds__(256) moe_plan_tiles_small_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts, uint32_t mma_tile_m,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma, bool all_w8_fast, bool all_f16_fast,
    uint8_t *d_slot_bucket,
    uint32_t *d_pair_ids, uint32_t *d_pair_slots,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    __shared__ uint32_t sm_counts[1024];
    __shared__ uint32_t sm_offs[1024];
    __shared__ uint32_t sm_tile_offs[1024];
    __shared__ uint8_t sm_bucket[1024];
    __shared__ uint32_t sm_b_beg[3];
    __shared__ uint32_t sm_warp[8];
    __shared__ uint64_t sm_warp64[8];
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool ids_contig = (ids_tok_stride == ptrdiff_t(top_k) * ids_slot_stride);

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        sm_counts[e] = 0u;
    }
    __syncthreads();

    int16_t my_slots[16];
    unsigned my_n = 0u;
    for (uint32_t p = tid; p < n_pairs; p += 256u) {
        int32_t id_val = ids_contig
            ? d_ids[ptrdiff_t(p) * ids_slot_stride]
            : d_ids[ptrdiff_t(p / top_k) * ids_tok_stride + ptrdiff_t(p % top_k) * ids_slot_stride];
        int32_t slot = resolve_moe_slot(id_val, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (n_pairs <= 4096u) my_slots[my_n++] = int16_t(slot);
        if (slot >= 0) atomicAdd(&sm_counts[slot], 1u);
    }
    __syncthreads();

    uint32_t p_acc = 0u;
    uint32_t bt[3] = {0u, 0u, 0u};
    const bool fast_single_bucket = all_w8_fast || all_f16_fast;
    const uint8_t fast_b = all_w8_fast ? 0u : 1u;
    const uint32_t fast_tm = bucket_tile_m(fast_b, mma_tile_m);
    for (uint32_t base = 0u; base < max_slots; base += 256u) {
        uint32_t e = base + tid;
        bool act = (e < max_slots);
        uint32_t c = act ? sm_counts[e] : 0u;
        if (fast_single_bucket) {
            uint32_t nt = (act && c) ? ((c + fast_tm - 1u) / fast_tm) : 0u;
            uint64_t packed = (uint64_t(nt) << 32) | uint64_t(c);
            uint64_t inc_p = block_inclusive_scan_256_u64(packed, sm_warp64, warp, lane);
            uint64_t chunk_p = sm_warp64[7];
            __syncthreads();
            uint32_t inc_c = uint32_t(inc_p);
            uint32_t inc_t = uint32_t(inc_p >> 32);
            if (act) {
                sm_offs[e] = p_acc + inc_c - c;
                sm_bucket[e] = fast_b;
                sm_tile_offs[e] = bt[fast_b] + inc_t - nt;
            }
            p_acc += uint32_t(chunk_p);
            bt[fast_b] += uint32_t(chunk_p >> 32);
        } else {
            uint8_t b = act ? select_slot_bucket(e, c, want_w8a8, allow_f16_mma, false, false,
                                                 d_slot_w8a8_ok, d_slot_fp16_mma_ok) : 0u;
            uint32_t tm = bucket_tile_m(b, mma_tile_m);
            uint32_t nt = (act && c) ? ((c + tm - 1u) / tm) : 0u;

            uint32_t inc_c = block_inclusive_scan_256(c, sm_warp, warp, lane);
            uint32_t chunk_c = sm_warp[7];
            __syncthreads();
            uint32_t inc_0 = block_inclusive_scan_256((b == 0u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_0 = sm_warp[7];
            __syncthreads();
            uint32_t inc_1 = block_inclusive_scan_256((b == 1u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_1 = sm_warp[7];
            __syncthreads();
            uint32_t inc_2 = block_inclusive_scan_256((b == 2u) ? nt : 0u, sm_warp, warp, lane);
            uint32_t chunk_2 = sm_warp[7];
            __syncthreads();

            if (act) {
                sm_offs[e] = p_acc + inc_c - c;
                sm_bucket[e] = b;
                uint32_t t_off = (b == 0u) ? (bt[0] + inc_0 - nt)
                                           : ((b == 1u) ? (bt[1] + inc_1 - nt) : (bt[2] + inc_2 - nt));
                sm_tile_offs[e] = t_off;
            }
            p_acc += chunk_c;
            bt[0] += chunk_0;
            bt[1] += chunk_1;
            bt[2] += chunk_2;
        }
    }
    if (tid == 0u) {
        *d_num_valid = p_acc;
        sm_b_beg[0] = 0u;
        sm_b_beg[1] = bt[0];
        sm_b_beg[2] = bt[0] + bt[1];
        for (int b = 0; b < 3; ++b) {
            d_bucket_begin[b] = sm_b_beg[b];
            d_bucket_count[b] = bt[b];
        }
    }
    __syncthreads();

    /* Temporarily reuse sm_offs as atomic scatter cursors, keeping sm_counts intact! */
    my_n = 0u;
    for (uint32_t p = tid; p < n_pairs; p += 256u) {
        int32_t slot;
        if (n_pairs <= 4096u) {
            slot = int32_t(my_slots[my_n++]);
        } else {
            int32_t id_val = ids_contig
                ? d_ids[ptrdiff_t(p) * ids_slot_stride]
                : d_ids[ptrdiff_t(p / top_k) * ids_tok_stride + ptrdiff_t(p % top_k) * ids_slot_stride];
            slot = resolve_moe_slot(id_val, d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        }
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&sm_offs[slot], 1u);
            d_pair_ids[pos] = p;
            if (d_pair_slots) d_pair_slots[pos] = uint32_t(slot);
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < max_slots; e += 256u) {
        d_slot_bucket[e] = sm_bucket[e];
        uint32_t c = sm_counts[e];
        if (!c) continue;
        uint8_t b = sm_bucket[e];
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = sm_offs[e] - c;
        uint32_t t_base = sm_b_beg[b] + sm_tile_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[t_base + k] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

/* General multi-CTA fallback planner for max_slots > 1024 */
__global__ void moe_hist_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid, uint32_t *d_counts) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) atomicAdd(&d_counts[slot], 1u);
    }
}

__global__ void moe_scan_emit_large_kernel(
    uint32_t max_slots, uint32_t mma_tile_m, const uint32_t *d_counts,
    const uint8_t *d_slot_w8a8_ok, const uint8_t *d_slot_fp16_mma_ok,
    bool want_w8a8, bool allow_f16_mma, bool all_w8_fast, bool all_f16_fast,
    uint32_t *d_offs, uint32_t *d_cursors,
    uint8_t *d_slot_bucket,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count, uint32_t *d_num_valid) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    uint32_t bt[3] = {0u, 0u, 0u};
    uint32_t p_acc = 0u;
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        d_offs[e] = p_acc;
        d_cursors[e] = p_acc;
        p_acc += c;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast,
                                       d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        d_slot_bucket[e] = b;
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
        bt[b] += c ? ((c + tm - 1u) / tm) : 0u;
    }
    *d_num_valid = p_acc;
    uint32_t b_beg[3] = {0u, bt[0], bt[0] + bt[1]};
    uint32_t b_cur[3] = {b_beg[0], b_beg[1], b_beg[2]};
    for (int b = 0; b < 3; ++b) {
        d_bucket_begin[b] = b_beg[b];
        d_bucket_count[b] = bt[b];
    }
    for (uint32_t e = 0u; e < max_slots; ++e) {
        uint32_t c = d_counts[e];
        if (!c) continue;
        uint8_t b = select_slot_bucket(e, c, want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast,
                                       d_slot_w8a8_ok, d_slot_fp16_mma_ok);
        uint32_t tm = bucket_tile_m(b, mma_tile_m);
        uint32_t nt = (c + tm - 1u) / tm;
        uint32_t p_base = d_offs[e];
        for (uint32_t k = 0u; k < nt; ++k) {
            uint32_t cnt = min(tm, c - k * tm);
            d_tiles[b_cur[b]++] = {e, p_base + k * tm, cnt, 0u};
        }
    }
}

__global__ void moe_scatter_large_kernel(
    uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    uint32_t *d_cursors, uint32_t *d_pair_ids, uint32_t *d_pair_slots) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < uint64_t(n_pairs);
         p += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) {
            uint32_t pos = atomicAdd(&d_cursors[slot], 1u);
            d_pair_ids[pos] = uint32_t(p);
            if (d_pair_slots) d_pair_slots[pos] = uint32_t(slot);
        }
    }
}

__global__ void moe_zero_skipped_f32_kernel(
    const uint32_t *d_num_valid, uint32_t n_pairs, uint32_t top_k, uint32_t max_slots, uint32_t n_logical_experts,
    const int32_t *d_ids, ptrdiff_t ids_slot_stride, ptrdiff_t ids_tok_stride,
    const int32_t *d_expert_to_slot, const uint8_t *d_slot_valid,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    if (*d_num_valid == n_pairs) return;
    for (uint64_t p = blockIdx.x; p < uint64_t(n_pairs); p += gridDim.x) {
        uint32_t t = uint32_t(p / top_k);
        uint32_t s = uint32_t(p - uint64_t(t) * top_k);
        int32_t slot = resolve_moe_slot(d_ids[ptrdiff_t(t) * ids_tok_stride + ptrdiff_t(s) * ids_slot_stride],
                                        d_expert_to_slot, n_logical_experts, max_slots, d_slot_valid);
        if (slot >= 0) continue;
        float *y_slot = d_y + ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride;
        for (size_t r = threadIdx.x; r < size_t(rows); r += blockDim.x) y_slot[r] = 0.0f;
    }
}

/* Activation preparation kernels (unique unrotated OR sorted rotated-in) */
__global__ void __launch_bounds__(256) moe_compute_fp16_scales_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, float safe_limit,
    float *d_scales, float *d_inv_scales) {
    if (d_bucket_count[1] == 0u) return;
    uint64_t n_rows = uint64_t(n_tokens) * uint64_t(n_x_slots);
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    for (uint64_t row_id = blockIdx.x; row_id < n_rows; row_id += gridDim.x) {
        uint64_t t = row_id / n_x_slots;
        uint64_t sx = row_id - t * n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        float local_mx = 0.0f;
        bool local_nf = false;
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nf[warp] = warp_nf;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nf |= __shfl_xor_sync(full, any_nf, d);
            }
            if (tid == 0u) {
                float sc = 1.0f, inv = 1.0f;
                if (!any_nf) fp16_row_scale_from_amax(mx, safe_limit, sc, inv);
                d_scales[row_id] = sc;
                d_inv_scales[row_id] = inv;
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_f16_fused_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, float safe_limit, float *d_scales, uint16_t *d_x16) {
    if (d_bucket_count[1] == 0u) return;
    uint32_t row_id = blockIdx.x;
    uint32_t n_rows = n_tokens * n_x_slots;
    if (row_id >= n_rows) return;
    uint32_t t = row_id / n_x_slots;
    uint32_t sx = row_id - t * n_x_slots;
    const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool vec4 = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);

    float local_mx = 0.0f;
    bool local_nf = false;
    if (vec4) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
        const size_t n4 = cols >> 2;
        for (size_t i = tid; i < n4; i += gemv_threads) {
            float4 v = x4[i];
            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) local_nf = true;
            else local_mx = fmaxf(local_mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (!isfinite(v)) local_nf = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    int warp_nf = __any_sync(full, local_nf) ? 1 : 0;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nf[WARPS];
    __shared__ float sm_inv;
    if (lane == 0u) {
        sm_warp_mx[warp] = local_mx;
        sm_warp_nf[warp] = warp_nf;
    }
    __syncthreads();
    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        int any_nf = (tid < WARPS) ? sm_warp_nf[tid] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            any_nf |= __shfl_xor_sync(full, any_nf, d);
        }
        if (tid == 0u) {
            float sc = 1.0f, inv = 1.0f;
            if (!any_nf) fp16_row_scale_from_amax(mx, safe_limit, sc, inv);
            d_scales[row_id] = sc;
            sm_inv = inv;
        }
    }
    __syncthreads();
    const float inv = sm_inv;
    uint16_t *dst_row = d_x16 + size_t(row_id) * cols;
    if (vec4 && ((reinterpret_cast<uintptr_t>(dst_row) & 7u) == 0u)) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
        uint2 *dst4 = reinterpret_cast<uint2 *>(dst_row);
        const size_t n4 = cols >> 2;
        for (size_t i = tid; i < n4; i += gemv_threads) {
            float4 v = x4[i];
            dst4[i] = make_uint2(pack_pair(v.x * inv, v.y * inv), pack_pair(v.z * inv, v.w * inv));
        }
    } else {
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            write_value(dst_row + c, x_row[c] * inv);
        }
    }
}

__global__ void __launch_bounds__(256) moe_prep_unique_i8_kernel(
    const uint32_t *d_bucket_count,
    uint32_t n_tokens, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned k_pad32, int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t row_id = blockIdx.x;
    uint32_t n_rows = n_tokens * n_x_slots;
    if (row_id >= n_rows) return;
    uint32_t t = row_id / n_x_slots;
    uint32_t sx = row_id - t * n_x_slots;
    const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const bool vec4 = ((cols & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u);

    float local_mx = 0.0f;
    bool local_nan = false;
    if (vec4) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
        const size_t n4 = cols >> 2;
        for (size_t i = tid; i < n4; i += gemv_threads) {
            float4 v = x4[i];
            if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) local_nan = true;
            else local_mx = fmaxf(local_mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (size_t c = tid; c < size_t(cols); c += gemv_threads) {
            float v = x_row[c];
            if (isnan(v)) local_nan = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
    int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
    __shared__ float sm_warp_mx[WARPS];
    __shared__ int sm_warp_nan[WARPS];
    __shared__ float sm_inv;
    __shared__ int sm_has_nan;
    if (lane == 0u) {
        sm_warp_mx[warp] = local_mx;
        sm_warp_nan[warp] = warp_nan;
    }
    __syncthreads();
    if (tid < 32u) {
        float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
        int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
        #pragma unroll
        for (int d = WARPS / 2; d > 0; d >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
            any_nan |= __shfl_xor_sync(full, any_nan, d);
        }
        if (tid == 0u) {
            sm_has_nan = any_nan;
            if (any_nan) {
                x_scales[row_id] = __uint_as_float(0x7fc00000u);
                sm_inv = 0.0f;
            } else {
                float scale = __fdiv_rn(mx, 127.0f);
                x_scales[row_id] = scale;
                sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
            }
        }
    }
    __syncthreads();
    const float inv = sm_has_nan ? 0.0f : sm_inv;
    int8_t *q_row = q_x + size_t(row_id) * k_pad32;
    if (vec4 && !sm_has_nan) {
        const float4 *x4 = reinterpret_cast<const float4 *>(x_row);
        const size_t n4 = cols >> 2;
        for (size_t i = tid; i < size_t(k_pad32 >> 2); i += gemv_threads) {
            uint32_t packed = 0u;
            if (i < n4) {
                float4 v = x4[i];
                int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
                int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
                packed = uint32_t(uint8_t(int8_t(q0))) |
                         (uint32_t(uint8_t(int8_t(q1))) << 8) |
                         (uint32_t(uint8_t(int8_t(q2))) << 16) |
                         (uint32_t(uint8_t(int8_t(q3))) << 24);
            }
            reinterpret_cast<uint32_t *>(q_row)[i] = packed;
        }
    } else {
        for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    size_t col = c4 + k;
                    int q = 0;
                    if (col < size_t(cols)) {
                        q = __float2int_rn(x_row[col] * inv);
                        q = max(-127, min(127, q));
                    }
                    packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
        }
    }
}

__global__ void moe_prep_sorted_rot_in_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint8_t *d_slot_bucket,
    uint32_t top_k, uint32_t n_x_slots,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    unsigned cols, unsigned pc_max,
    const float *d_f16_inv_scales, float *d_x_rot_f32, uint16_t *d_x_rot_f16) {
    uint32_t n_valid = *d_num_valid;
    const bool write_f32 = (d_x_rot_f32 != nullptr) && ((d_bucket_count[0] | d_bucket_count[2]) != 0u);
    const bool write_f16 = (d_x_rot_f16 != nullptr) && (d_bucket_count[1] != 0u);
    if (!write_f32 && !write_f16) return;
    size_t bpr = size_t(pc_max / 128u);
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t col_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t bucket = d_slot_bucket[slot];
        const bool need_f32 = write_f32 && (bucket != 1u);
        const bool need_f16 = write_f16 && (bucket == 1u);
        if (!need_f32 && !need_f16) continue;
        const uint8_t *signs = d_signs_in[slot];
        unsigned target_pc = signs ? d_experts[slot].pc : ((cols + 15u) & ~15u);
        if (col_base >= target_pc) continue;

        uint32_t p = d_pair_ids[pos];
        uint32_t t = p / top_k;
        uint32_t s = p - t * top_k;
        uint32_t sx = s % n_x_slots;
        const float *x_row = d_x + ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride;
        const size_t xr_in = size_t(t) * n_x_slots + size_t(sx);
        const float f16_inv = (need_f16 && d_f16_inv_scales) ? d_f16_inv_scales[xr_in] : 1.0f;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                unsigned i = lane + 32u * k;
                size_t col = col_base + i;
                if (col < target_pc) {
                    float v = (col < cols) ? x_row[col] : 0.0f;
                    if (need_f32) d_x_rot_f32[size_t(pos) * pc_max + col] = v;
                    if (need_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col, v * f16_inv);
                }
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t col = col_base + i;
            a[k] = ((col < cols) ? x_row[col] : 0.0f) * f16_inv;
            if ((signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u) a[k] = -a[k];
        }
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            float val = a[k] * 0.08838834764831844f;
            if (need_f32) d_x_rot_f32[size_t(pos) * pc_max + col_base + i] = val;
            if (need_f16) write_value(d_x_rot_f16 + size_t(pos) * pc_max + col_base + i, val);
        }
    }
}

__global__ void __launch_bounds__(256) moe_quantize_sorted_i8_kernel(
    const uint32_t *d_num_valid, const uint32_t *d_bucket_count, const uint8_t *d_slot_bucket,
    const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_in, const Weights *d_experts,
    const float *d_x_rot_f32, unsigned pc_max, unsigned cols, unsigned k_pad32,
    int8_t *q_x, float *x_scales) {
    if (d_bucket_count[0] == 0u) return;
    uint32_t n_valid = *d_num_valid;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    for (uint64_t pos = blockIdx.x; pos < uint64_t(n_valid); pos += gridDim.x) {
        uint32_t slot = d_pair_slots[pos];
        if (d_slot_bucket[slot] != 0u) continue;
        unsigned vcols = d_signs_in[slot] ? d_experts[slot].pc : cols;
        const float *x_row = d_x_rot_f32 + size_t(pos) * pc_max;
        float local_mx = 0.0f;
        bool local_nan = false;
        for (size_t c = tid; c < size_t(vcols); c += gemv_threads) {
            float v = x_row[c];
            if (isnan(v)) local_nan = true;
            else local_mx = fmaxf(local_mx, fabsf(v));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) local_mx = fmaxf(local_mx, __shfl_xor_sync(full, local_mx, d));
        int warp_nan = __any_sync(full, local_nan) ? 1 : 0;
        __shared__ float sm_warp_mx[WARPS];
        __shared__ int sm_warp_nan[WARPS];
        __shared__ float sm_inv;
        __shared__ int sm_has_nan;
        if (lane == 0u) {
            sm_warp_mx[warp] = local_mx;
            sm_warp_nan[warp] = warp_nan;
        }
        __syncthreads();
        if (tid < 32u) {
            float mx = (tid < WARPS) ? sm_warp_mx[tid] : 0.0f;
            int any_nan = (tid < WARPS) ? sm_warp_nan[tid] : 0;
            #pragma unroll
            for (int d = WARPS / 2; d > 0; d >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(full, mx, d));
                any_nan |= __shfl_xor_sync(full, any_nan, d);
            }
            if (tid == 0u) {
                sm_has_nan = any_nan;
                if (any_nan) {
                    x_scales[pos] = __uint_as_float(0x7fc00000u);
                    sm_inv = 0.0f;
                } else {
                    float scale = __fdiv_rn(mx, 127.0f);
                    x_scales[pos] = scale;
                    sm_inv = (mx > 0.0f) ? __fdiv_rn(127.0f, mx) : 0.0f;
                }
            }
        }
        __syncthreads();
        const float inv = sm_has_nan ? 0.0f : sm_inv;
        int8_t *q_row = q_x + size_t(pos) * k_pad32;
        for (size_t c4 = size_t(tid) * 4u; c4 < size_t(k_pad32); c4 += size_t(gemv_threads) * 4u) {
            uint32_t packed = 0u;
            if (!sm_has_nan) {
                #pragma unroll
                for (unsigned k = 0u; k < 4u; ++k) {
                    size_t col = c4 + k;
                    int q = 0;
                    if (col < size_t(vcols)) {
                        q = __float2int_rn(x_row[col] * inv);
                        q = max(-127, min(127, q));
                    }
                    packed |= uint32_t(uint8_t(int8_t(q))) << (8u * k);
                }
            }
            *reinterpret_cast<uint32_t *>(q_row + c4) = packed;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ size_t moe_x_row_index(
    uint32_t pos, uint32_t p, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted) {
    if (x_is_sorted) return size_t(pos);
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    return size_t(t) * n_x_slots + size_t(s % n_x_slots);
}

__device__ __forceinline__ void moe_write_y_f32(
    uint32_t pos, uint32_t p, uint32_t top_k,
    unsigned row, unsigned pr_max, float val,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride) {
    if (d_y_rot) {
        d_y_rot[size_t(pos) * pr_max + row] = val;
        return;
    }
    uint32_t t = p / top_k;
    uint32_t s = p - t * top_k;
    d_y[ptrdiff_t(t) * y_token_stride + ptrdiff_t(s) * y_slot_stride + row] = val;
}

template<int NC, int FB, int M_TILE>
__global__ void __launch_bounds__(256, (M_TILE <= 32) ? 3 : 2) moe_grouped_f16_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, unsigned cols, const float *d_x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = M_TILE / 8;
    alignas(16) __shared__ uint32_t lut_sm[FTQ_LUT_MAX_ENTRIES];
    alignas(16) __shared__ uint32_t sm_b[2][M_TILE][32];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ size_t sm_x_rows[M_TILE];

    uint32_t num_tiles = d_bucket_count[1];
    if (blockIdx.x >= num_tiles) return;
    uint32_t beg = d_bucket_begin[1];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    unsigned tr = blockIdx.y * WARPS + warp;

    MoeTileDesc td = d_tiles[beg + blockIdx.x];
    unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
    if (blockIdx.y * 128u >= ny) return;

    Weights w = d_experts[td.slot];
    {
        const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.lut_h2);
        uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
        const unsigned n_vec = (w.lut_mask + 1u) >> 2;
        for (unsigned i = tid; i < n_vec; i += gemv_threads) dst_lut[i] = src_lut[i];
    }
    if (tid < td.count) {
        uint32_t p = d_pair_ids[td.pair_begin + tid];
        uint32_t t_idx = p / top_k;
        uint32_t s_idx = p - t_idx * top_k;
        sm_x_rows[tid] = moe_x_row_index(td.pair_begin + tid, p, top_k, n_x_slots, x_is_sorted);
        size_t xr_in = size_t(t_idx) * n_x_slots + size_t(s_idx % n_x_slots);
        sm_x_scales[tid] = d_x_scales ? d_x_scales[xr_in] : 1.0f;
        sm_y_ptrs[tid] = d_y_rot ? (d_y_rot + size_t(td.pair_begin + tid) * pr_max)
                                 : (d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(s_idx) * y_slot_stride);
    }
    __syncthreads();

    const unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;
    const bool fast_x16 = (nx_row == w.pc) && ((x16_stride & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(d_x16) & 15u) == 0u);
    auto load_x16_u4 = [&](size_t x_row_idx, unsigned col_off) -> uint4 {
        if (col_off >= nx_row) return make_uint4(0u, 0u, 0u, 0u);
        const uint16_t *xp = d_x16 + x_row_idx * x16_stride + col_off;
        if (fast_x16 || (col_off + 8u <= nx_row && (reinterpret_cast<uintptr_t>(xp) & 15u) == 0u)) {
            return *reinterpret_cast<const uint4 *>(xp);
        }
        uint16_t arr[8];
        #pragma unroll
        for (unsigned q = 0u; q < 8u; ++q) arr[q] = (col_off + q < nx_row) ? xp[q] : 0u;
        return *reinterpret_cast<const uint4 *>(arr);
    };
    auto load_b = [&](unsigned stage, unsigned k0) {
        if constexpr (M_TILE == 32) {
            const unsigned b_row = tid >> 3;
            const unsigned b_seg = tid & 7u;
            const uint4 bv = (b_row < td.count)
                ? load_x16_u4(sm_x_rows[b_row], k0 + b_seg * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&sm_b[stage][b_row][(b_seg ^ (b_row & 7u)) * 4u]) = bv;
        } else {
            const unsigned b_row = tid >> 2;
            const unsigned b_seg = tid & 3u;
            uint4 bv0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 bv1 = make_uint4(0u, 0u, 0u, 0u);
            if (b_row < td.count) {
                const size_t x_row_idx = sm_x_rows[b_row];
                const unsigned col0 = k0 + b_seg * 16u;
                bv0 = load_x16_u4(x_row_idx, col0);
                bv1 = load_x16_u4(x_row_idx, col0 + 8u);
            }
            *reinterpret_cast<uint4 *>(&sm_b[stage][b_row][((b_seg * 2u) ^ (b_row & 7u)) * 4u]) = bv0;
            *reinterpret_cast<uint4 *>(&sm_b[stage][b_row][((b_seg * 2u + 1u) ^ (b_row & 7u)) * 4u]) = bv1;
        }
    };

    unsigned cur = 0u;
    load_b(0u, 0u);
    __syncthreads();

    const bool active_n = (tr * 16u < ny);
    TileRowRate rate{};
    unsigned fb = (FB >= 0) ? unsigned(FB) : 0u;
    unsigned nc = (NC > 0) ? unsigned(NC) : 0u;
    unsigned n_coarse = nc >> 1;
    unsigned tw = (NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : 0u;
    __half2 delta_h2 = __float2half2_rn(w.fixed.fine_delta);
    __half2 bias_h2 = __float2half2_rn(-w.fixed.fine_delta * (fb ? 0.5f * float((1u << fb) - 1u) : 0.0f));
    const uint32_t *row_words = nullptr;
    if (active_n) {
        if constexpr (NC > 0 || FB >= 0) {
            rate = w.fixed;
            rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
        } else {
            rate = tile_row_rate(w, tr);
            fb = rate.fine_bits;
            nc = rate.nc;
            n_coarse = nc >> 1;
            tw = rate.tile_bytes / 4u;
            float half_range = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;
            delta_h2 = __float2half2_rn(rate.fine_delta);
            bias_h2 = __float2half2_rn(-rate.fine_delta * half_range);
        }
        row_words = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    }

    const unsigned tiles = w.pc / 16u;
    const unsigned active_chunks = (td.count + 7u) >> 3;
    const unsigned b_sw = gid << 2;
    float c[N_CHUNKS][4];
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        c[ch][0] = 0.0f; c[ch][1] = 0.0f; c[ch][2] = 0.0f; c[ch][3] = 0.0f;
    }

    auto run_k_loop = [&](auto f16_acc_tag) {
        constexpr bool F16Acc = decltype(f16_acc_tag)::value;
        uint32_t h0[N_CHUNKS], h1[N_CHUNKS];
        if constexpr (F16Acc) {
            #pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) { h0[ch] = 0u; h1[ch] = 0u; }
        }
        for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
            const unsigned next = cur ^ 1u;
            if (k0 + 64u < w.pc) load_b(next, k0 + 64u);
            if (active_n) {
                const unsigned tc_beg = k0 >> 4;
                const unsigned tc_k_end = min(tiles, tc_beg + 4u);
                auto run_mma_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, unsigned tc_rel) {
                    const unsigned b_c0 = ((tc_rel * 8u) ^ b_sw) + t;
                    const unsigned b_c1 = ((tc_rel * 8u + 4u) ^ b_sw) + t;
                    #pragma unroll
                    for (int ch = 0; ch < N_CHUNKS; ++ch) {
                        if (unsigned(ch) >= active_chunks) break;
                        const unsigned m_loc = unsigned(ch) * 8u + gid;
                        const uint32_t b0 = sm_b[cur][m_loc][b_c0];
                        const uint32_t b1 = sm_b[cur][m_loc][b_c1];
                        if constexpr (F16Acc) {
                            mma_m16n8k16_f16_f16(h0[ch], h1[ch], a0, a1, a2, a3, b0, b1);
                        } else {
                            mma_m16n8k16_f16_f32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                };
                for (unsigned tc2 = tc_beg; tc2 < tc_k_end; tc2 += 2u) {
                    if constexpr (NC > 0 && FB >= 0) {
                        constexpr unsigned N_C = unsigned(NC >> 1);
                        constexpr unsigned TW = N_C + 8u * unsigned(FB);
                        constexpr unsigned TW2 = TW * 2u;
                        static_assert(TW2 <= 128u, "Tile pair exceeds register 4-load capacity");
                        if (tc2 + 1u < tiles) {
                            const uint32_t *words0 = row_words + size_t(tc2) * tw;
                            const uint32_t v0 = (TW2 >= 32u || lane < TW2) ? words0[lane] : 0u;
                            uint32_t v1 = 0u, v2 = 0u, v3 = 0u;
                            if constexpr (TW2 > 32u) v1 = (TW2 >= 64u || (32u + lane) < TW2) ? words0[32u + lane] : 0u;
                            if constexpr (TW2 > 64u) v2 = (TW2 >= 96u || (64u + lane) < TW2) ? words0[64u + lane] : 0u;
                            if constexpr (TW2 > 96u) v3 = (TW2 >= 128u || (96u + lane) < TW2) ? words0[96u + lane] : 0u;
                            auto fetch = [&](unsigned idx) -> uint32_t {
                                if constexpr (TW2 <= 32u) {
                                    return __shfl_sync(full, v0, idx & 31u);
                                } else if constexpr (TW2 <= 64u) {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    return (idx < 32u) ? r0 : r1;
                                } else if constexpr (TW2 <= 96u) {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    return (idx < 32u) ? r0 : ((idx < 64u) ? r1 : r2);
                                } else {
                                    const uint32_t r0 = __shfl_sync(full, v0, idx & 31u);
                                    const uint32_t r1 = __shfl_sync(full, v1, idx & 31u);
                                    const uint32_t r2 = __shfl_sync(full, v2, idx & 31u);
                                    const uint32_t r3 = __shfl_sync(full, v3, idx & 31u);
                                    if (idx < 64u) return (idx < 32u) ? r0 : r1;
                                    return (idx < 96u) ? r2 : r3;
                                }
                            };
                            auto emit_tile = [&](uint32_t w_lane, unsigned f_base, unsigned tc_rel) {
                                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                                {
                                    FineRowWords fr0{};
                                    if constexpr (FB != 0) {
                                        unsigned f_off = f_base;
                                        if constexpr ((FB & 4) != 0) {
                                            fr0.lh_lo = fetch(f_off + gid);
                                            fr0.lh_hi = fetch(f_off + 16u + gid);
                                            f_off += 32u;
                                        }
                                        if constexpr ((FB & 2) != 0) {
                                            fr0.two = fetch(f_off + gid);
                                            f_off += 16u;
                                        }
                                        if constexpr ((FB & 1) != 0) {
                                            const uint32_t ow0 = fetch(f_off + (gid >> 1));
                                            fr0.one = (gid & 1u) ? (ow0 >> 16) : (ow0 & 0xffffu);
                                        }
                                    }
                                    a0 = decode_mma_a_pair_h2_fast<FB>(lut_sm, extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + t), fr0, fb, t, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                                    a2 = decode_mma_a_pair_h2_fast<FB>(lut_sm, extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + (t + 4u)), fr0, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                                }
                                {
                                    FineRowWords fr1{};
                                    if constexpr (FB != 0) {
                                        unsigned f_off = f_base;
                                        if constexpr ((FB & 4) != 0) {
                                            fr1.lh_lo = fetch(f_off + 8u + gid);
                                            fr1.lh_hi = fetch(f_off + 24u + gid);
                                            f_off += 32u;
                                        }
                                        if constexpr ((FB & 2) != 0) {
                                            fr1.two = fetch(f_off + 8u + gid);
                                            f_off += 16u;
                                        }
                                        if constexpr ((FB & 1) != 0) {
                                            const uint32_t ow1 = fetch(f_off + ((gid + 8u) >> 1));
                                            fr1.one = (gid & 1u) ? (ow1 >> 16) : (ow1 & 0xffffu);
                                        }
                                    }
                                    a1 = decode_mma_a_pair_h2_fast<FB>(lut_sm, extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t), fr1, fb, t, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                                    a3 = decode_mma_a_pair_h2_fast<FB>(lut_sm, extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u)), fr1, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                                }
                                run_mma_tile(a0, a1, a2, a3, tc_rel);
                            };
                            #pragma unroll 1
                            for (unsigned sub = 0u; sub < 2u; ++sub) {
                                const uint32_t w_lane_sub = (sub == 0u) ? v0 : fetch(min(TW + lane, TW2 - 1u));
                                emit_tile(w_lane_sub, (sub == 0u) ? N_C : (TW + N_C), (tc2 - tc_beg) + sub);
                            }
                            continue;
                        }
                    }
                    const unsigned tc_pair_end = min(tiles, tc2 + 2u);
                    for (unsigned tc = tc2; tc < tc_pair_end; ++tc) {
                        const uint32_t *words = row_words + size_t(tc) * tw;
                        uint32_t w_lane = load_coarse_word_warp_t<NC>(words, n_coarse, lane);
                        FineRowWords fr0{}, fr1{};
                        if constexpr (FB != 0) {
                            if (fb) {
                                FineWarpWords fw = load_fine_warp_t<FB>(words + n_coarse, fb, lane);
                                fr0 = load_fine_row_warp_t<FB, true>(fw, fb, gid);
                                fr1 = load_fine_row_warp_t<FB, true>(fw, fb, gid + 8u);
                            }
                        }
                        unsigned s0 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + t);
                        unsigned s1 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + t);
                        unsigned s2 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + (t + 4u));
                        unsigned s3 = extract_state_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + (t + 4u));
                        uint32_t a0 = decode_mma_a_pair_h2_fast<FB>(lut_sm, s0, fr0, fb, t,      w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                        uint32_t a1 = decode_mma_a_pair_h2_fast<FB>(lut_sm, s1, fr1, fb, t,      w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                        uint32_t a2 = decode_mma_a_pair_h2_fast<FB>(lut_sm, s2, fr0, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                        uint32_t a3 = decode_mma_a_pair_h2_fast<FB>(lut_sm, s3, fr1, fb, t + 4u, w.lut_shift, w.lut_mask, delta_h2, bias_h2);
                        run_mma_tile(a0, a1, a2, a3, tc - tc_beg);
                    }
                }
                if constexpr (F16Acc) {
                    if (((k0 & 192u) == 192u) || (k0 + 64u >= w.pc)) {
                        #pragma unroll
                        for (int ch = 0; ch < N_CHUNKS; ++ch) {
                            if (unsigned(ch) >= active_chunks) break;
                            float2 p0 = __half22float2(as_half2(h0[ch]));
                            float2 p1 = __half22float2(as_half2(h1[ch]));
                            c[ch][0] += p0.x; c[ch][1] += p0.y;
                            c[ch][2] += p1.x; c[ch][3] += p1.y;
                            h0[ch] = 0u; h1[ch] = 0u;
                        }
                    }
                }
            }
            if (k0 + 64u < w.pc) {
                __syncthreads();
                cur = next;
            }
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if (!x_is_sorted) run_k_loop(std::true_type{});
    else run_k_loop(std::false_type{});
#else
    run_k_loop(std::false_type{});
#endif
    if (active_n) {
        const unsigned row0 = tr * 16u + gid;
        const unsigned row1 = row0 + 8u;
        const float ws0 = (row0 < ny) ? w.scales[row0] : 0.0f;
        const float ws1 = (row1 < ny) ? w.scales[row1] : 0.0f;
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            if (unsigned(ch) >= active_chunks) break;
            const unsigned m_even = unsigned(ch) * 8u + 2u * t;
            const unsigned m_odd = m_even + 1u;
            if (m_even < td.count) {
                const float xs = sm_x_scales[m_even];
                float *yp = sm_y_ptrs[m_even];
                if (row0 < ny) yp[row0] = c[ch][0] * ws0 * xs;
                if (row1 < ny) yp[row1] = c[ch][2] * ws1 * xs;
            }
            if (m_odd < td.count) {
                const float xs = sm_x_scales[m_odd];
                float *yp = sm_y_ptrs[m_odd];
                if (row0 < ny) yp[row0] = c[ch][1] * ws0 * xs;
                if (row1 < ny) yp[row1] = c[ch][3] * ws1 * xs;
            }
        }
    }
}

template<int NC, int FB, int M_TILE>
__global__ void __launch_bounds__(256, 2) moe_grouped_w8a8_mma_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *q_x, unsigned k_pad32, const float *x_scales,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr int N_CHUNKS = M_TILE / 8;
    __shared__ uint16_t lut_signed[FTQ_LUT_MAX_ENTRIES * 4u];
    __shared__ FineI8Storage<FB> fi;
    __shared__ uint32_t sm_b[2][M_TILE][17];
    __shared__ float *sm_y_ptrs[M_TILE];
    __shared__ float sm_x_scales[M_TILE];
    __shared__ size_t sm_x_rows[M_TILE];

    uint32_t num_tiles = d_bucket_count[0];
    if (blockIdx.x >= num_tiles) return;
    uint32_t beg = d_bucket_begin[0];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    unsigned gid = lane >> 2, t = lane & 3u;
    unsigned tr = blockIdx.y * WARPS + warp;
    const unsigned xb_row = tid >> 2;
    const unsigned xb_q4 = tid & 3u;

    MoeTileDesc td = d_tiles[beg + blockIdx.x];
    unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
    if (blockIdx.y * 128u >= ny) return;

    Weights w = d_experts[td.slot];
    {
        unsigned entries = w.lut_mask + 1u;
        for (unsigned m = tid; m < entries; m += gemv_threads) {
            uint16_t raw = w.lut_i8[m];
            int qa = int(raw & 0xFFu);
            int qb = int(raw >> 8);
            lut_signed[(m << 2) | 0u] = pack_i8x2(qa, qb);
            lut_signed[(m << 2) | 1u] = pack_i8x2(-qa, qb);
            lut_signed[(m << 2) | 2u] = pack_i8x2(qa, -qb);
            lut_signed[(m << 2) | 3u] = pack_i8x2(-qa, -qb);
        }
    }
    if constexpr (FB == 1 || FB == 2) {
        const int hs = __float2int_rn(w.fixed.fine_delta * 32.0f);
        const int lf_m1 = int((1u << unsigned(FB)) - 1u);
        init_fine_i8_lut(fi, unsigned(FB), -lf_m1 * hs, 2 * hs);
    }
    if (tid < td.count) {
        uint32_t p = d_pair_ids[td.pair_begin + tid];
        size_t xr = moe_x_row_index(td.pair_begin + tid, p, top_k, n_x_slots, x_is_sorted);
        sm_x_rows[tid] = xr;
        sm_x_scales[tid] = x_scales[xr];
        if (d_y_rot) {
            sm_y_ptrs[tid] = d_y_rot + size_t(td.pair_begin + tid) * pr_max;
        } else {
            uint32_t t_idx = p / top_k;
            uint32_t s_idx = p - t_idx * top_k;
            sm_y_ptrs[tid] = d_y + ptrdiff_t(t_idx) * y_token_stride + ptrdiff_t(s_idx) * y_slot_stride;
        }
    }
    __syncthreads();

    auto load_b = [&](unsigned stage, unsigned k0) {
        if (xb_row >= unsigned(M_TILE)) return;
        uint4 bv = make_uint4(0u, 0u, 0u, 0u);
        if (xb_row < td.count && k0 + xb_q4 * 16u < k_pad32) {
            bv = *reinterpret_cast<const uint4 *>(
                q_x + sm_x_rows[xb_row] * k_pad32 + k0 + xb_q4 * 16u);
        }
        sm_b[stage][xb_row][xb_q4 * 4u + 0u] = bv.x;
        sm_b[stage][xb_row][xb_q4 * 4u + 1u] = bv.y;
        sm_b[stage][xb_row][xb_q4 * 4u + 2u] = bv.z;
        sm_b[stage][xb_row][xb_q4 * 4u + 3u] = bv.w;
    };

    unsigned cur = 0u;
    load_b(0u, 0u);
    __syncthreads();

    const bool active_n = (tr * 16u < ny);
    TileRowRate rate{};
    unsigned fb = (FB >= 0) ? unsigned(FB) : 0u;
    unsigned nc = (NC > 0) ? unsigned(NC) : 0u;
    unsigned n_coarse = nc >> 1;
    unsigned tw = (NC > 0 && FB >= 0) ? unsigned(NC / 2 + 8 * FB) : 0u;
    int half_step = fb ? __float2int_rn(w.fixed.fine_delta * 32.0f) : 0;
    int lf_m1 = fb ? int((1u << fb) - 1u) : 0;
    int fine_base = -lf_m1 * half_step;
    int fine_step = 2 * half_step;
    const uint32_t *row_words = nullptr;
    if (active_n) {
        if constexpr (NC > 0 || FB >= 0) {
            rate = w.fixed;
            rate.byte_offset = size_t(tr) * w.tile_row_pitch_bytes;
        } else {
            rate = tile_row_rate(w, tr);
            fb = rate.fine_bits;
            nc = rate.nc;
            n_coarse = nc >> 1;
            tw = rate.tile_bytes / 4u;
            half_step = fb ? __float2int_rn(rate.fine_delta * 32.0f) : 0;
            lf_m1 = fb ? int((1u << fb) - 1u) : 0;
            fine_base = -lf_m1 * half_step;
            fine_step = 2 * half_step;
        }
        row_words = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
    }

    const unsigned tiles = w.pc / 16u;
    const unsigned active_chunks = (td.count + 7u) >> 3;
    int32_t c[N_CHUNKS][4];
    #pragma unroll
    for (int ch = 0; ch < N_CHUNKS; ++ch) { c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0; }

    for (unsigned k0 = 0u; k0 < w.pc; k0 += 64u) {
        const unsigned next = cur ^ 1u;
        if (k0 + 64u < w.pc) load_b(next, k0 + 64u);
        if (active_n) {
            const unsigned tc_beg = k0 >> 4;
            const unsigned tc_end = min(tiles, tc_beg + 4u);
            for (unsigned tc2 = tc_beg; tc2 < tc_end; tc2 += 2u) {
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if constexpr (NC > 0 && FB >= 0 && FB <= 2) {
                    if (tc2 + 1u < tiles) {
                        decode_w8_tile_pair_2x<NC, FB>(row_words + size_t(tc2) * tw, lut_signed, fi, fb,
                                                       w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t,
                                                       a0, a1, a2, a3);
                    } else {
                        decode_w8_tile_pairs_fast<NC, FB>(row_words + size_t(tc2) * tw, lut_signed, fi, fb,
                                                          w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a0, a1);
                    }
                } else if constexpr (NC > 0 && FB >= 0) {
                    decode_w8_tile_pairs_fast<NC, FB>(row_words + size_t(tc2) * tw, lut_signed, fi, fb,
                                                      w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a0, a1);
                    if (tc2 + 1u < tiles) {
                        decode_w8_tile_pairs_fast<NC, FB>(row_words + size_t(tc2 + 1u) * tw, lut_signed, fi, fb,
                                                          w.lut_shift, w.lut_mask, fine_base, fine_step, lane, gid, t, a2, a3);
                    }
                } else {
                    auto dec_dyn = [&](const uint32_t *words, uint32_t &o0, uint32_t &o1) {
                        uint32_t w_lane = load_coarse_word_warp_t<NC>(words, n_coarse, lane);
                        FineRowWords fr0{}, fr1{};
                        if (fb) {
                            FineWarpWords fw = load_fine_warp_t<FB>(words + n_coarse, fb, lane);
                            fr0 = load_fine_row_warp_t<FB, false>(fw, fb, gid, t >= 2u);
                            fr1 = load_fine_row_warp_t<FB, false>(fw, fb, gid + 8u, t >= 2u);
                        }
                        unsigned s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
                        extract_state_pair_warp_t<NC>(w_lane, nc, n_coarse, 8u * gid + 2u * t, s0_lo, s0_hi);
                        extract_state_pair_warp_t<NC>(w_lane, nc, n_coarse, 8u * (gid + 8u) + 2u * t, s1_lo, s1_hi);
                        uint16_t p0_lo = decode_mma_i8_pair_fast_u16<FB>(lut_signed, s0_lo, fr0, fb, 2u * t,      w.lut_shift, w.lut_mask, fine_base, fine_step);
                        uint16_t p0_hi = decode_mma_i8_pair_fast_u16<FB>(lut_signed, s0_hi, fr0, fb, 2u * t + 1u, w.lut_shift, w.lut_mask, fine_base, fine_step);
                        uint16_t p1_lo = decode_mma_i8_pair_fast_u16<FB>(lut_signed, s1_lo, fr1, fb, 2u * t,      w.lut_shift, w.lut_mask, fine_base, fine_step);
                        uint16_t p1_hi = decode_mma_i8_pair_fast_u16<FB>(lut_signed, s1_hi, fr1, fb, 2u * t + 1u, w.lut_shift, w.lut_mask, fine_base, fine_step);
                        o0 = uint32_t(p0_lo) | (uint32_t(p0_hi) << 16);
                        o1 = uint32_t(p1_lo) | (uint32_t(p1_hi) << 16);
                    };
                    dec_dyn(row_words + size_t(tc2) * tw, a0, a1);
                    if (tc2 + 1u < tiles) dec_dyn(row_words + size_t(tc2 + 1u) * tw, a2, a3);
                }
                const unsigned b_off = ((tc2 - tc_beg) << 2) + t;
                #pragma unroll
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    if (unsigned(ch) >= active_chunks) break;
                    unsigned m_loc = unsigned(ch) * 8u + gid;
                    mma_m16n8k32_s8_s32(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3,
                                        sm_b[cur][m_loc][b_off], sm_b[cur][m_loc][b_off + 4u]);
                }
            }
        }
        if (k0 + 64u < w.pc) {
            __syncthreads();
            cur = next;
        }
    }
    if (active_n) {
        const unsigned row0 = tr * 16u + gid;
        const unsigned row1 = row0 + 8u;
        const float ws0 = (row0 < ny) ? (w.scales[row0] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
        const float ws1 = (row1 < ny) ? (w.scales[row1] * ftq_internal::FTQ_INT8_DYADIC_SCALE) : 0.0f;
        #pragma unroll
        for (int ch = 0; ch < N_CHUNKS; ++ch) {
            if (unsigned(ch) >= active_chunks) break;
            const unsigned m_even = unsigned(ch) * 8u + 2u * t;
            const unsigned m_odd = m_even + 1u;
            if (m_even < td.count) {
                const float xs = sm_x_scales[m_even];
                float *yp = sm_y_ptrs[m_even];
                if (row0 < ny) yp[row0] = float(c[ch][0]) * ws0 * xs;
                if (row1 < ny) yp[row1] = float(c[ch][2]) * ws1 * xs;
            }
            if (m_odd < td.count) {
                const float xs = sm_x_scales[m_odd];
                float *yp = sm_y_ptrs[m_odd];
                if (row0 < ny) yp[row0] = float(c[ch][1]) * ws0 * xs;
                if (row1 < ny) yp[row1] = float(c[ch][3]) * ws1 * xs;
            }
        }
    }
}

template<int M_TILE>
void launch_moe_grouped_w8a8_m(
    const ftq_cuda_moe_table *tbl, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *d_qx, unsigned k_pad32, const float *d_xsc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, cudaStream_t stream) {
    #define MOE_W8_LAUNCH(NC_V, FB_V) \
        moe_grouped_w8a8_mma_kernel<NC_V, FB_V, M_TILE><<<g_tiles, gemv_threads, 0, stream>>>( \
            tbl->d_experts.p, tbl->d_expert_pr.p, d_tiles, d_bucket_begin, d_bucket_count, \
            d_pair_ids, top_k, n_x_slots, x_is_sorted, d_qx, k_pad32, d_xsc, \
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows)
    #define MOE_W8_CASE(NC_V, FB_V) case ((unsigned(NC_V) << 4) | unsigned(FB_V)): MOE_W8_LAUNCH(NC_V, FB_V); break
    if (!tbl->uniform_fixed) {
        MOE_W8_LAUNCH(0, -1);
    } else {
        switch ((tbl->uniform_nc << 4) | tbl->uniform_fb) {
            MOE_W8_CASE(24, 0); MOE_W8_CASE(28, 0);
            MOE_W8_CASE(32, 0); MOE_W8_CASE(32, 1); MOE_W8_CASE(32, 2); MOE_W8_CASE(32, 3);
            MOE_W8_CASE(32, 4); MOE_W8_CASE(32, 5); MOE_W8_CASE(32, 6);
            MOE_W8_CASE(36, 0); MOE_W8_CASE(36, 2); MOE_W8_CASE(38, 1);
            MOE_W8_CASE(40, 0); MOE_W8_CASE(40, 1); MOE_W8_CASE(40, 2);
            MOE_W8_CASE(40, 3); MOE_W8_CASE(40, 4); MOE_W8_CASE(40, 5);
            MOE_W8_CASE(42, 0); MOE_W8_CASE(44, 0);
            default:
                if (tbl->uniform_fb == 0u) MOE_W8_LAUNCH(0, 0);
                else MOE_W8_LAUNCH(0, -1);
                break;
        }
    }
    #undef MOE_W8_CASE
    #undef MOE_W8_LAUNCH
}

void launch_moe_grouped_w8a8(
    const ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *d_qx, unsigned k_pad32, const float *d_xsc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, cudaStream_t stream) {
    if (mma_tile_m <= 32u) {
        launch_moe_grouped_w8a8_m<32>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                      top_k, n_x_slots, x_is_sorted, d_qx, k_pad32, d_xsc,
                                      d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
    } else {
        launch_moe_grouped_w8a8_m<64>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                      top_k, n_x_slots, x_is_sorted, d_qx, k_pad32, d_xsc,
                                      d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
    }
}

template<int M_TILE>
void launch_moe_grouped_f16_m(
    const ftq_cuda_moe_table *tbl, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, const float *d_f16_sc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, cudaStream_t stream) {
    #define MOE_F16_LAUNCH(NC_V, FB_V) \
        moe_grouped_f16_mma_kernel<NC_V, FB_V, M_TILE><<<g_tiles, gemv_threads, 0, stream>>>( \
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p, \
            d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids, top_k, n_x_slots, x_is_sorted, \
            d_x16, x16_stride, tbl->cols, d_f16_sc, \
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows)
    #define MOE_F16_CASE(NC_V, FB_V) case ((unsigned(NC_V) << 4) | unsigned(FB_V)): MOE_F16_LAUNCH(NC_V, FB_V); break
    if (!tbl->uniform_fixed) {
        MOE_F16_LAUNCH(0, -1);
    } else {
        switch ((tbl->uniform_nc << 4) | tbl->uniform_fb) {
            MOE_F16_CASE(24, 0); MOE_F16_CASE(28, 0);
            MOE_F16_CASE(32, 0); MOE_F16_CASE(32, 1); MOE_F16_CASE(32, 2); MOE_F16_CASE(32, 3);
            MOE_F16_CASE(32, 4); MOE_F16_CASE(32, 5); MOE_F16_CASE(32, 6);
            MOE_F16_CASE(36, 0); MOE_F16_CASE(36, 2); MOE_F16_CASE(38, 1);
            MOE_F16_CASE(40, 0); MOE_F16_CASE(40, 1); MOE_F16_CASE(40, 2);
            MOE_F16_CASE(40, 3); MOE_F16_CASE(40, 4); MOE_F16_CASE(40, 5);
            MOE_F16_CASE(42, 0); MOE_F16_CASE(44, 0);
            default:
                if (tbl->uniform_fb == 0u) MOE_F16_LAUNCH(0, 0);
                else MOE_F16_LAUNCH(0, -1);
                break;
        }
    }
    #undef MOE_F16_CASE
    #undef MOE_F16_LAUNCH
}

void launch_moe_grouped_f16(
    const ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const uint16_t *d_x16, unsigned x16_stride, const float *d_f16_sc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, cudaStream_t stream) {
    if (mma_tile_m <= 32u) {
        launch_moe_grouped_f16_m<32>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                     top_k, n_x_slots, x_is_sorted, d_x16, x16_stride, d_f16_sc,
                                     d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
    } else {
        launch_moe_grouped_f16_m<64>(tbl, g_tiles, d_tiles, d_bucket_begin, d_bucket_count, d_pair_ids,
                                     top_k, n_x_slots, x_is_sorted, d_x16, x16_stride, d_f16_sc,
                                     d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
    }
}

__global__ void __launch_bounds__(256) moe_grouped_simt_f32_kernel(
    const Weights *d_experts, const unsigned *d_expert_pr, const uint8_t * const *d_signs_in,
    const MoeTileDesc *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride, unsigned cols,
    float *d_y_rot, unsigned pr_max, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    constexpr unsigned BM = 16u;
    __shared__ float2 lut_sm[FTQ_LUT_MAX_ENTRIES];
    __shared__ float partials[WARPS][BM][16];
    __shared__ uint32_t sm_pids[BM];
    __shared__ size_t sm_x_offs[BM];

    uint32_t num_tiles = d_bucket_count[2];
    if (blockIdx.y >= num_tiles) return;
    uint32_t beg = d_bucket_begin[2];
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = lane & 15u;
    uint32_t prev_slot = UINT32_MAX;

    for (uint64_t tile_idx = blockIdx.y; tile_idx < uint64_t(num_tiles); tile_idx += gridDim.y) {
        __syncthreads();
        MoeTileDesc td = d_tiles[beg + tile_idx];
        unsigned ny = d_y_rot ? d_expert_pr[td.slot] : rows;
        if (blockIdx.x * 16u >= ny) continue;

        Weights w = d_experts[td.slot];
        if (td.slot != prev_slot) {
            unsigned vectors = (w.lut_mask + 1u) * sizeof(float2) / sizeof(uint4);
            const uint4 *src_lut = reinterpret_cast<const uint4 *>(w.precise);
            uint4 *dst_lut = reinterpret_cast<uint4 *>(lut_sm);
            for (unsigned i = tid; i < vectors; i += gemv_threads) dst_lut[i] = src_lut[i];
            prev_slot = td.slot;
        }
        if (tid < td.count) {
            uint32_t p = d_pair_ids[td.pair_begin + tid];
            sm_pids[tid] = p;
            if (x_is_sorted) {
                sm_x_offs[tid] = size_t(td.pair_begin + tid) * size_t(x_token_stride);
            } else {
                uint32_t t = p / top_k;
                uint32_t s = p - t * top_k;
                uint32_t sx = s % n_x_slots;
                sm_x_offs[tid] = size_t(ptrdiff_t(t) * x_token_stride + ptrdiff_t(sx) * x_slot_stride);
            }
        }
        __syncthreads();

        TileRowRate rate = tile_row_rate(w, blockIdx.x);
        unsigned fb = rate.fine_bits;
        unsigned nc = rate.nc;
        unsigned tw = rate.tile_bytes / 4u;
        const uint32_t *base = reinterpret_cast<const uint32_t *>(w.payload + rate.byte_offset);
        unsigned tiles = w.pc / 16u;
        unsigned nx_row = (x_is_sorted && d_signs_in[td.slot]) ? w.pc : cols;
        float center = fb ? 0.5f * float((1u << fb) - 1u) : 0.0f;

        float acc[BM];
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] = 0.0f;

        for (unsigned first = warp * 2u; first < tiles; first += WARPS * 2u) {
            unsigned tc = first + (lane >> 4);
            const uint32_t *tile = base + size_t(tc) * tw;
            unsigned states[8];
            Planes planes{};
            if (tc < tiles) planes = load_planes(tile + nc / 2u, fb, r);
            load_states_halfwarp<0, false>(base, tw, first, tiles, r, nc, states);
            if (tc < tiles && tc * 16u < nx_row) {
                unsigned valid = min(16u, nx_row - tc * 16u);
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
                    if (m < td.count) {
                        const float *xm = d_x + sm_x_offs[m] + tc * 16u;
                        #pragma unroll
                        for (unsigned i = 0u; i < 8u; ++i) {
                            if (2u * i < valid) acc[m] = fmaf(w2[i].x, xm[2u * i], acc[m]);
                            if (2u * i + 1u < valid) acc[m] = fmaf(w2[i].y, xm[2u * i + 1u], acc[m]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (unsigned m = 0u; m < BM; ++m) acc[m] += __shfl_xor_sync(full, acc[m], 16);
        __syncthreads();
        if (lane < 16u) {
            #pragma unroll
            for (unsigned m = 0u; m < BM; ++m) partials[warp][m][r] = acc[m];
        }
        __syncthreads();
        if (tid < BM * 16u) {
            unsigned m = tid >> 4;
            unsigned r_out = tid & 15u;
            unsigned row = blockIdx.x * 16u + r_out;
            if (m < td.count && row < ny) {
                float sum = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < WARPS; ++k) sum += partials[k][m][r_out];
                moe_write_y_f32(td.pair_begin + m, sm_pids[m], top_k,
                                row, pr_max, sum * w.scales[row],
                                d_y_rot, d_y, y_slot_stride, y_token_stride);
            }
        }
    }
}

__global__ void moe_fwht_post_sorted_f32_kernel(
    const uint32_t *d_num_valid, uint32_t top_k,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    const uint8_t * const *d_signs_out,
    const float *d_y_rot, unsigned pr_max,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, unsigned rows) {
    uint32_t n_valid = *d_num_valid;
    size_t bpr = (size_t(pr_max) + 127u) / 128u;
    size_t total_blocks = size_t(n_valid) * bpr;
    unsigned lane = threadIdx.x & 31u;
    for (size_t b = size_t(blockIdx.x) * 4u + (threadIdx.x >> 5); b < total_blocks;
         b += size_t(gridDim.x) * 4u) {
        uint32_t pos = uint32_t(b / bpr);
        size_t sb = b - size_t(pos) * bpr;
        size_t row_base = sb * 128u;
        uint32_t slot = d_pair_slots[pos];
        const uint8_t *signs = d_signs_out[slot];
        if (row_base >= rows && !signs) continue;
        uint32_t p = d_pair_ids[pos];
        float *y_slot = d_y + ptrdiff_t(p / top_k) * y_token_stride + ptrdiff_t(p % top_k) * y_slot_stride;
        const float *in_blk = d_y_rot + size_t(pos) * pr_max + row_base;
        if (!signs) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                size_t row = row_base + lane + 32u * k;
                if (row < rows) y_slot[row] = in_blk[lane + 32u * k];
            }
            continue;
        }
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) a[k] = in_blk[lane + 32u * k];
        #pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v = __shfl_xor_sync(full, a[k], d);
                a[k] = (lane & d) ? v - a[k] : a[k] + v;
            }
        }
        butterfly(a[0], a[1]);
        butterfly(a[2], a[3]);
        butterfly(a[0], a[2]);
        butterfly(a[1], a[3]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unsigned i = lane + 32u * k;
            size_t row = row_base + i;
            if (row < rows) {
                bool neg = (signs[sb * 16u + i / 8u] >> (i & 7u)) & 1u;
                y_slot[row] = a[k] * (neg ? -0.08838834764831844f : 0.08838834764831844f);
            }
        }
    }
}

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound, uint32_t mma_tile_m,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint8_t *d_slot_bucket,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream);


static_assert(sizeof(ftq_moe_gemm_desc) == 72u, "ftq_moe_gemm_desc v1 layout must remain 72 bytes");

ftq_status run_moe_grouped_dispatch(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    uint32_t n_max_active, uint32_t max_tiles_bound, uint32_t mma_tile_m,
    uint32_t top_k, uint32_t n_x_slots,
    uint32_t n_tokens, bool overlap,
    const float *d_x, ptrdiff_t x_slot_stride, ptrdiff_t x_token_stride,
    float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride,
    bool want_w8a8, bool need_f16_mma, bool need_simt,
    MoeTileDesc *d_tiles, uint32_t *d_bucket_begin, uint32_t *d_bucket_count,
    const uint32_t *d_num_valid, const uint8_t *d_slot_bucket,
    const uint32_t *d_pair_ids, const uint32_t *d_pair_slots,
    uint8_t *work_cursor, size_t x_pre_aligned, size_t qx_aligned, size_t xsc_aligned,
    size_t x16_aligned, size_t f16_sc_aligned, size_t f16_inv_aligned,
    size_t y_rot_aligned, unsigned k_pad32, cudaStream_t stream) {
    float *d_x_rot_f32 = x_pre_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += x_pre_aligned;
    int8_t *d_qx = qx_aligned ? reinterpret_cast<int8_t *>(work_cursor) : nullptr; work_cursor += qx_aligned;
    float *d_xsc = xsc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += xsc_aligned;
    uint16_t *d_x16 = x16_aligned ? reinterpret_cast<uint16_t *>(work_cursor) : nullptr; work_cursor += x16_aligned;
    float *d_f16_sc = f16_sc_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_sc_aligned;
    float *d_f16_inv = f16_inv_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr; work_cursor += f16_inv_aligned;
    float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(work_cursor) : nullptr;

    const bool write_rot_out = (tbl->has_rot_out || overlap);
    const bool x_is_sorted = tbl->has_rot_in;

    if (need_f16_mma && tbl->has_rot_in) {
        size_t n_x_rows = size_t(n_tokens) * size_t(n_x_slots);
        moe_compute_fp16_scales_kernel<<<grid(n_x_rows), gemv_threads, 0, stream>>>(
            d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride,
            tbl->cols, 5789.0f, d_f16_sc, d_f16_inv);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (tbl->has_rot_in) {
        size_t total_blks = size_t(n_max_active) * size_t(tbl->pc_max / 128u);
        moe_prep_sorted_rot_in_kernel<<<grid((total_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, d_bucket_count, d_slot_bucket, top_k, n_x_slots,
            d_pair_ids, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
            d_x, x_slot_stride, x_token_stride, tbl->cols, tbl->pc_max,
            d_f16_inv, d_x_rot_f32, d_x16);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        if (want_w8a8) {
            unsigned qblocks = std::min<unsigned>(n_max_active, 65535u);
            moe_quantize_sorted_i8_kernel<<<qblocks, gemv_threads, 0, stream>>>(
                d_num_valid, d_bucket_count, d_slot_bucket, d_pair_slots, tbl->d_signs_in.p, tbl->d_experts.p,
                d_x_rot_f32, tbl->pc_max, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    } else {
        uint32_t n_u = n_tokens * n_x_slots;
        if (want_w8a8) {
            moe_prep_unique_i8_kernel<<<dim3(n_u), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, k_pad32, d_qx, d_xsc);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        if (need_f16_mma) {
            moe_prep_unique_f16_fused_kernel<<<dim3(n_u), gemv_threads, 0, stream>>>(
                d_bucket_count, n_tokens, n_x_slots, d_x, x_slot_stride, x_token_stride, tbl->cols, 8.0f, d_f16_sc, d_x16);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
    }

    const unsigned tr_out = (write_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
    const unsigned gy_cap_simt = std::max<unsigned>(1u, uint32_t(ctx->sm_count) * 4u);
    const unsigned gy_tiles_simt = std::max(1u, std::min<unsigned>(max_tiles_bound, std::min<unsigned>(gy_cap_simt, 65535u)));
    const dim3 g_tiles_simt(tr_out, gy_tiles_simt);

    const unsigned nr_blocks = std::max(1u, (tr_out + 7u) / 8u);
    const dim3 g_tiles_mma(max_tiles_bound, nr_blocks);

    if (want_w8a8) {
        launch_moe_grouped_w8a8(
            tbl, mma_tile_m, g_tiles_mma, d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_qx, k_pad32, d_xsc,
            d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_f16_mma) {
        launch_moe_grouped_f16(
            tbl, mma_tile_m, g_tiles_mma, d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            d_x16, x_is_sorted ? tbl->pc_max : tbl->cols, d_f16_sc,
            d_y_rot, d_y, y_slot_stride, y_token_stride, stream);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    if (need_simt) {
        const float *simt_x = x_is_sorted ? d_x_rot_f32 : d_x;
        ptrdiff_t simt_x_slot_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_slot_stride;
        ptrdiff_t simt_x_tok_s = x_is_sorted ? ptrdiff_t(tbl->pc_max) : x_token_stride;
        moe_grouped_simt_f32_kernel<<<g_tiles_simt, gemv_threads, 0, stream>>>(
            tbl->d_experts.p, tbl->d_expert_pr.p, tbl->d_signs_in.p,
            d_tiles, d_bucket_begin, d_bucket_count,
            d_pair_ids, top_k, n_x_slots, x_is_sorted,
            simt_x, simt_x_slot_s, simt_x_tok_s, tbl->cols,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }

    if (write_rot_out) {
        size_t total_out_blks = size_t(n_max_active) * ((size_t(tbl->pr_max) + 127u) / 128u);
        moe_fwht_post_sorted_f32_kernel<<<grid((total_out_blks + 3u) / 4u), threads, 0, stream>>>(
            d_num_valid, top_k,
            d_pair_ids, d_pair_slots, tbl->d_signs_out.p,
            d_y_rot, tbl->pr_max, d_y, y_slot_stride, y_token_stride, tbl->rows);
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
    }
    return FTQ_OK;
}

} // namespace

extern "C" {

ftq_status ftq_cuda_moe_gemm_f32_device(
    ftq_cuda_ctx *ctx, const ftq_cuda_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    const int32_t *d_ids, const int32_t *d_expert_to_slot,
    const float *d_x, float *d_y, void *cuda_stream) {
    if (!desc) return FTQ_E_INVALID_ARG;
    if (desc->struct_size < sizeof(ftq_moe_gemm_desc) || desc->struct_size > 4096u) {
        return FTQ_E_ABI_MISMATCH;
    }
    const uint8_t *raw_desc = reinterpret_cast<const uint8_t *>(desc);
    for (uint32_t i = sizeof(ftq_moe_gemm_desc); i < desc->struct_size; ++i) {
        if (raw_desc[i] != 0u) return FTQ_E_UNSUPPORTED;
    }
    const uint32_t flags = desc->flags;
    if ((flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_MOE_SKIP_MISSING | FTQ_GEMM_ALLOW_FP16)) != 0u) {
        return FTQ_E_UNSUPPORTED;
    }
    DeviceGuard guard;
    FTQ_RETURN_IF_ERROR(bind_moe(ctx, tbl, guard));

    if ((d_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_E_INVALID_ARG;
    if ((desc->ids_slot_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->ids_token_stride_bytes % sizeof(int32_t)) != 0ull ||
        (desc->x_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->x_token_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_slot_stride_bytes % sizeof(float)) != 0ull ||
        (desc->y_token_stride_bytes % sizeof(float)) != 0ull) {
        return FTQ_E_BAD_ALIGNMENT;
    }

    const uint32_t n_tokens = desc->n_tokens;
    const uint32_t top_k = desc->top_k;
    const uint32_t n_x_slots = desc->n_x_slots;
    const uint32_t n_logical_experts = desc->n_logical_experts;
    if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
    if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_E_INVALID_ARG;
    if (!d_ids || !d_x || !d_y) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_b = desc->ids_slot_stride_bytes ? desc->ids_slot_stride_bytes : uint64_t(sizeof(int32_t));
    if (uint64_t(top_k) > UINT64_MAX / ids_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t ids_tok_min_b = uint64_t(top_k) * ids_slot_b;
    const uint64_t ids_tok_b = desc->ids_token_stride_bytes ? desc->ids_token_stride_bytes : ids_tok_min_b;
    if (ids_tok_b < ids_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t x_slot_min_b = uint64_t(tbl->cols) * sizeof(float);
    const uint64_t x_slot_b = desc->x_slot_stride_bytes ? desc->x_slot_stride_bytes : x_slot_min_b;
    if (x_slot_b < x_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(n_x_slots) > UINT64_MAX / x_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t x_tok_min_b = uint64_t(n_x_slots) * x_slot_b;
    const uint64_t x_tok_b = desc->x_token_stride_bytes ? desc->x_token_stride_bytes : x_tok_min_b;
    if (x_tok_b < x_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t y_slot_min_b = uint64_t(tbl->rows) * sizeof(float);
    const uint64_t y_slot_b = desc->y_slot_stride_bytes ? desc->y_slot_stride_bytes : y_slot_min_b;
    if (y_slot_b < y_slot_min_b) return FTQ_E_INVALID_ARG;
    if (uint64_t(top_k) > UINT64_MAX / y_slot_b) return FTQ_E_BAD_SHAPE;
    const uint64_t y_tok_min_b = uint64_t(top_k) * y_slot_b;
    const uint64_t y_tok_b = desc->y_token_stride_bytes ? desc->y_token_stride_bytes : y_tok_min_b;
    if (y_tok_b < y_tok_min_b) return FTQ_E_INVALID_ARG;

    const uint64_t ids_slot_e = ids_slot_b / sizeof(int32_t);
    const uint64_t ids_tok_e = ids_tok_b / sizeof(int32_t);
    const uint64_t x_slot_e = x_slot_b / sizeof(float);
    const uint64_t x_tok_e = x_tok_b / sizeof(float);
    const uint64_t y_slot_e = y_slot_b / sizeof(float);
    const uint64_t y_tok_e = y_tok_b / sizeof(float);
    if (ids_slot_e > uint64_t(PTRDIFF_MAX) || ids_tok_e > uint64_t(PTRDIFF_MAX) ||
        x_slot_e > uint64_t(PTRDIFF_MAX) || x_tok_e > uint64_t(PTRDIFF_MAX) ||
        y_slot_e > uint64_t(PTRDIFF_MAX) || y_tok_e > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
    uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
    uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
    if ((n_tokens > 1u &&
         (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
          uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b))) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
    const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
    if ((uint64_t(n_tokens - 1u) * ids_tok_e + uint64_t(top_k - 1u) * ids_slot_e) > uint64_t(PTRDIFF_MAX) ||
        (span_x_b / sizeof(float)) > uint64_t(PTRDIFF_MAX) ||
        (span_y_b / sizeof(float)) > uint64_t(PTRDIFF_MAX)) {
        return FTQ_E_BAD_SHAPE;
    }

    const ptrdiff_t ids_slot_s = ptrdiff_t(ids_slot_e);
    const ptrdiff_t ids_tok_s = ptrdiff_t(ids_tok_e);
    const ptrdiff_t x_slot_s = ptrdiff_t(x_slot_e);
    const ptrdiff_t x_tok_s = ptrdiff_t(x_tok_e);
    const ptrdiff_t y_slot_s = ptrdiff_t(y_slot_e);
    const ptrdiff_t y_tok_s = ptrdiff_t(y_tok_e);

    size_t n_pairs_sz = 0u;
    if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) || n_pairs_sz > (UINT32_MAX - 256u)) {
        return FTQ_E_BAD_SHAPE;
    }
    const uint32_t n_pairs = uint32_t(n_pairs_sz);
    const bool overlap = ftq_internal::ranges_overlap(d_x, span_x_b, d_y, span_y_b);
    const bool skip_missing = (flags & FTQ_MOE_SKIP_MISSING) != 0u;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream);

    /* Fast Decode Path (n_tokens <= 4, n_pairs <= 64, non-overlapping): pure-F32 direct fused GEMV. */
    if (n_tokens <= 4u && n_pairs <= 64u && !overlap) {
        size_t x_rot_aligned = 0u, y_rot_aligned = 0u;
        if (tbl->has_rot_in) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb) ||
                !align256_size(xb, &x_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        if (tbl->has_rot_out) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb) ||
                !align256_size(yb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
        }
        size_t total_b = 0u;
        if (!ftq_internal::safe_add_size(x_rot_aligned, y_rot_aligned, &total_b)) return FTQ_E_BAD_SHAPE;
        void *tmp_raw = nullptr;
        if (total_b > 0u) FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
        float *d_x_rot = x_rot_aligned ? static_cast<float *>(tmp_raw) : nullptr;
        float *d_y_rot = y_rot_aligned ? reinterpret_cast<float *>(static_cast<uint8_t *>(tmp_raw) + x_rot_aligned) : nullptr;

        auto enqueue_dec = [&]() -> ftq_status {
            if (tbl->has_rot_in) {
                launch_moe_fwht_pre_pairs_f32(
                    tbl, n_pairs, top_k, n_x_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    d_x, x_slot_s, x_tok_s, d_x_rot, stream);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            unsigned tr_dec = (tbl->has_rot_out ? tbl->pr_max : ((tbl->rows + 15u) & ~15u)) / 16u;
            if (((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && tbl->all_fp16_mma_safe) {
                launch_moe_gemv_h2(
                    tbl, tr_dec, n_pairs, top_k, n_x_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    d_x, x_slot_s, x_tok_s, d_x_rot,
                    d_y, y_slot_s, y_tok_s, d_y_rot,
                    skip_missing, uint32_t(ctx->sm_count), stream);
            } else {
                launch_moe_gemv_f32(
                    tbl, tr_dec, n_pairs, top_k, n_x_slots, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    d_x, x_slot_s, x_tok_s, d_x_rot,
                    d_y, y_slot_s, y_tok_s, d_y_rot,
                    skip_missing, stream);
            }
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            if (tbl->has_rot_out) {
                launch_moe_fwht_post_pairs_f32(
                    tbl, n_pairs, top_k, n_logical_experts,
                    d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot,
                    d_y_rot, d_y, y_slot_s, y_tok_s, skip_missing, stream);
                FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
            }
            return FTQ_OK;
        };
        ftq_status res = enqueue_dec();
        ftq_status cl = tmp_raw ? free_scratch_async(ctx, tmp_raw, stream) : FTQ_OK;
        return res == FTQ_OK ? cl : res;
    }

    /* Prefill Grouped Path (zero host sync): 3-tier W8A8 -> FP16 MMA -> F32 SIMT per slot */
    const unsigned k_pad32 = (tbl->pc_max + 31u) & ~31u;
    if (k_pad32 < tbl->pc_max) return FTQ_E_BAD_SHAPE;
    const bool want_w8a8 = ((flags & FTQ_GEMM_ALLOW_W8A8) != 0u) && (tbl->sm_major >= 8) &&
                           (k_pad32 <= 1048576u) && tbl->any_w8a8_eligible && (n_pairs >= 16u);
    const bool allow_f16_mma = ((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && (tbl->sm_major >= 8) &&
                               tbl->any_fp16_mma_safe && (n_pairs >= 5u);
    const bool all_w8_fast = want_w8a8 && tbl->all_w8a8_eligible;
    const bool all_f16_fast = (!want_w8a8) && allow_f16_mma && tbl->all_fp16_mma_safe;
    const bool need_f16_mma = allow_f16_mma && !all_w8_fast;
    const bool need_simt = !(all_w8_fast || all_f16_fast);
    const bool large_slots = (tbl->max_slots > 1024u);
    const uint32_t mma_tile_m = (uint64_t(n_pairs) <= uint64_t(tbl->max_slots) * 22u) ? 32u : 64u;
    const uint32_t min_tile_m = (all_w8_fast || all_f16_fast) ? mma_tile_m : 16u;
    const uint64_t max_tiles_u64 = std::min<uint64_t>(
        uint64_t(n_pairs),
        uint64_t(n_pairs / min_tile_m) + uint64_t(std::min<uint32_t>(tbl->max_slots, n_pairs)));
    const uint32_t max_tiles = uint32_t(std::max<uint64_t>(1ull, max_tiles_u64));

    const bool need_pair_slots = tbl->has_rot_in || tbl->has_rot_out || overlap;
    size_t meta_aligned = 0u, slot_bucket_aligned = 0u, pids_aligned = 0u, pslots_aligned = 0u, tiles_aligned = 0u, lg_aux_aligned = 0u;
    size_t x_pre_aligned = 0u, qx_aligned = 0u, xsc_aligned = 0u, x16_aligned = 0u;
    size_t f16_sc_aligned = 0u, f16_inv_aligned = 0u, y_rot_aligned = 0u;
    if (!align256_size(8u * sizeof(uint32_t), &meta_aligned) ||
        !align256_size(size_t(tbl->max_slots), &slot_bucket_aligned) ||
        !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pids_aligned) ||
        (need_pair_slots && !align256_size(size_t(n_pairs) * sizeof(uint32_t), &pslots_aligned)) ||
        !align256_size(size_t(max_tiles) * sizeof(MoeTileDesc), &tiles_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    if (large_slots && !align256_size(size_t(tbl->max_slots) * 3u * sizeof(uint32_t), &lg_aux_aligned)) {
        return FTQ_E_BAD_SHAPE;
    }
    const size_t x_rows_cap = tbl->has_rot_in ? size_t(n_pairs) : (size_t(n_tokens) * size_t(n_x_slots));
    const unsigned x16_stride = tbl->has_rot_in ? tbl->pc_max : tbl->cols;
    if (tbl->has_rot_in && (want_w8a8 || need_simt)) {
        size_t xb = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(tbl->pc_max) * sizeof(float), &xb) ||
            !align256_size(xb, &x_pre_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (want_w8a8) {
        size_t qxe = 0u;
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(k_pad32), &qxe) ||
            !align256_size(qxe, &qx_aligned) ||
            !align256_size(x_rows_cap * sizeof(float), &xsc_aligned)) return FTQ_E_BAD_SHAPE;
    }
    if (need_f16_mma) {
        size_t x16e = 0u, f16_sc_b = 0u;
        const size_t n_x_rows_u = size_t(n_tokens) * size_t(n_x_slots);
        if (!ftq_internal::safe_mul_size(x_rows_cap, size_t(x16_stride) * sizeof(uint16_t), &x16e) ||
            !align256_size(x16e, &x16_aligned) ||
            !ftq_internal::safe_mul_size(n_x_rows_u, sizeof(float), &f16_sc_b) ||
            !align256_size(f16_sc_b, &f16_sc_aligned)) return FTQ_E_BAD_SHAPE;
        f16_inv_aligned = f16_sc_aligned;
    }
    if (tbl->has_rot_out || overlap) {
        size_t yrb = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max) * sizeof(float), &yrb) ||
            !align256_size(yrb, &y_rot_aligned)) return FTQ_E_BAD_SHAPE;
    }

    size_t total_b = 0u;
    size_t parts[] = {meta_aligned, slot_bucket_aligned, pids_aligned, pslots_aligned, tiles_aligned, lg_aux_aligned,
                      x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned, y_rot_aligned};
    for (size_t sz : parts) {
        if (!ftq_internal::safe_add_size(total_b, sz, &total_b)) return FTQ_E_BAD_SHAPE;
    }
    void *tmp_raw = nullptr;
    FTQ_RETURN_IF_ERROR(alloc_scratch_async(ctx, &tmp_raw, total_b, stream));
    uint8_t *cur = static_cast<uint8_t *>(tmp_raw);
    uint32_t *d_meta = reinterpret_cast<uint32_t *>(cur); cur += meta_aligned;
    uint32_t *d_bucket_begin = d_meta;
    uint32_t *d_bucket_count = d_meta + 3;
    uint32_t *d_num_valid = d_meta + 6;
    uint8_t *d_slot_bucket = cur; cur += slot_bucket_aligned;
    uint32_t *d_pair_ids = reinterpret_cast<uint32_t *>(cur); cur += pids_aligned;
    uint32_t *d_pair_slots = pslots_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += pslots_aligned;
    MoeTileDesc *d_tiles = reinterpret_cast<MoeTileDesc *>(cur); cur += tiles_aligned;
    uint32_t *d_lg_aux = lg_aux_aligned ? reinterpret_cast<uint32_t *>(cur) : nullptr; cur += lg_aux_aligned;

    auto enqueue_grp = [&]() -> ftq_status {
        if (!large_slots) {
            moe_plan_tiles_small_kernel<<<1u, 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts, mma_tile_m,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast,
                d_slot_bucket, d_pair_ids, d_pair_slots, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
        } else {
            uint32_t *d_cnt = d_lg_aux;
            uint32_t *d_offs = d_lg_aux + tbl->max_slots;
            uint32_t *d_curs = d_lg_aux + size_t(tbl->max_slots) * 2u;
            FTQ_CUDA_RETURN_IF_ERROR(cudaMemsetAsync(d_cnt, 0, size_t(tbl->max_slots) * sizeof(uint32_t), stream));
            moe_hist_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_cnt);
            moe_scan_emit_large_kernel<<<1u, 1u, 0, stream>>>(
                tbl->max_slots, mma_tile_m, d_cnt, tbl->d_slot_w8a8_ok.p, tbl->d_slot_fp16_mma_ok.p,
                want_w8a8, allow_f16_mma, all_w8_fast, all_f16_fast, d_offs, d_curs, d_slot_bucket, d_tiles, d_bucket_begin, d_bucket_count, d_num_valid);
            moe_scatter_large_kernel<<<grid((size_t(n_pairs) + 255u) / 256u), 256u, 0, stream>>>(
                n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p, d_curs, d_pair_ids, d_pair_slots);
        }
        FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());

        FTQ_RETURN_IF_ERROR(run_moe_grouped_dispatch(
            ctx, tbl, n_pairs, max_tiles, mma_tile_m, top_k, n_x_slots, n_tokens, overlap,
            d_x, x_slot_s, x_tok_s, d_y, y_slot_s, y_tok_s,
            want_w8a8, need_f16_mma, need_simt, d_tiles, d_bucket_begin, d_bucket_count,
            d_num_valid, d_slot_bucket, d_pair_ids, d_pair_slots,
            cur, x_pre_aligned, qx_aligned, xsc_aligned, x16_aligned, f16_sc_aligned, f16_inv_aligned,
            y_rot_aligned, k_pad32, stream));

        if (!skip_missing) {
            const unsigned z_blocks = std::max<unsigned>(1u, std::min<unsigned>(n_pairs, uint32_t(ctx->sm_count) * 2u));
            moe_zero_skipped_f32_kernel<<<z_blocks, threads, 0, stream>>>(
                d_num_valid, n_pairs, top_k, tbl->max_slots, n_logical_experts,
                d_ids, ids_slot_s, ids_tok_s, d_expert_to_slot, tbl->d_slot_valid.p,
                d_y, y_slot_s, y_tok_s, tbl->rows);
            FTQ_CUDA_RETURN_IF_ERROR(cudaGetLastError());
        }
        return FTQ_OK;
    };
    ftq_status res = enqueue_grp();
    ftq_status cl = free_scratch_async(ctx, tmp_raw, stream);
    return res == FTQ_OK ? cl : res;
}

} // extern "C"
