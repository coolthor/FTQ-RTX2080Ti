// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend. The shader is embedded so clients need no bundle resources.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq_metal.h"
#include "ftq_internal.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;

// Mirrors TileRowRate in MSL. Offsets are in 32-bit words, including for variable-rate tile rows.
struct TileRowRate {
    uint64_t word_offset;
    float fine_delta;
    uint16_t nc, fine_bits;
};
static_assert(sizeof(TileRowRate) == 16);

struct alignas(16) I8RowParam {
    float dst_scale;
    float rscale;
    float inv;
    uint32_t is_grid;
};
static_assert(sizeof(I8RowParam) == 16);

constexpr char shader[] = R"FTQ(
#include <metal_stdlib>
using namespace metal;
constant ushort static_nc [[function_constant(0)]];
constant ushort static_fine_bits [[function_constant(1)]];
constant bool variable_rate [[function_constant(2)]];
struct TileRowRate { ulong word_offset; float fine_delta; ushort nc, fine_bits; };
struct I8RowParam { float dst_scale; float rscale; float inv; uint is_grid; };
constant uint lut_shift [[function_constant(3)]];
constant uint lut_mask [[function_constant(4)]];
constant uint tiles_per_row [[function_constant(5)]];


inline uint state32(uint curr, uint prev, uint p) {
    uint shift = 28 - 4*p;
    return ushort(p < 3 ? (prev << (4 + 4*p)) | (curr >> shift) : curr >> shift);
}

inline uint ring_state(device const uint *tile, uint r, uint p, uint nc) {
    uint last = (((8*r+p+1)*nc) >> 3) - 1;
    uint wi = last >> 5, shift = 31 - (last & 31);
    uint v = tile[wi] >> shift;
    if (shift > 16) v |= tile[wi ? wi-1 : nc/2-1] << (32-shift);
    return ushort(v);
}

struct RingRowPlan {
    uint w0_idx, w1_idx, w2_idx;
    uint use_bc_mask;
    uint shifts[8];
};

inline RingRowPlan make_ring_row_plan(uint r, uint nc) {
    RingRowPlan p{};
    uint words = nc >> 1;
    int start_bit = int(r * nc + (nc >> 3)) - 16;
    uint first_bit = (start_bit < 0) ? uint(start_bit + int(words * 32u)) : uint(start_bit);
    p.w0_idx = first_bit >> 5;
    p.w1_idx = p.w0_idx + 1u; if (p.w1_idx >= words) p.w1_idx -= words;
    p.w2_idx = p.w0_idx + 2u; if (p.w2_idx >= words) p.w2_idx -= words;
    int origin = (start_bit < 0) ? -32 : int(p.w0_idx * 32u);
    p.use_bc_mask = 0u;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        int sbit = int(((8u * r + i + 1u) * nc) >> 3) - 16;
        uint pos = uint(sbit - origin);
        if (pos > 48u) {
            p.use_bc_mask |= (1u << i);
            p.shifts[i] = 80u - pos;
        } else {
            p.shifts[i] = 48u - pos;
        }
    }
    return p;
}

inline void load_tile_row_states_planned(device const uint *tile, uint r, uint prev_lane, uint nc,
                                         thread const RingRowPlan &rp, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc <= 44u) {
        uint w0 = tile[rp.w0_idx], w1 = tile[rp.w1_idx], w2 = tile[rp.w2_idx];
        ulong ab = (ulong(w0) << 32) | ulong(w1);
        ulong bc = (ab << 32) | ulong(w2);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) {
            ulong src = ((rp.use_bc_mask >> p) & 1u) ? bc : ab;
            st[p] = ushort(src >> rp.shifts[p]);
        }
    } else {
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
}

inline void load_tile_row_states(device const uint *tile, uint r, uint prev_lane, uint nc, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc <= 44u) {
        RingRowPlan rp = make_ring_row_plan(r, nc);
        load_tile_row_states_planned(tile, r, prev_lane, nc, rp, st);
    } else {
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
}

// Extract two adjacent centered fine codes from each plane, low-order planes first.
inline float2 unpack_centered_fine_code_pair(device const uint *a, uint r, uint p, uint fb) {
    uint2 u(0);
    if (fb & 4) {
        uint v = a[16*(p/4)+r] >> (8*(p%4));
        u = uint2(v, v >> 4) & 15u;
        a += 32;
    }
    if (fb & 2) {
        uint v = a[r] >> (4*p);
        u |= (uint2(v, v >> 2) & 3u) << (fb & 4);
        a += 16;
    }
    if (fb & 1) {
        uint v = ((device const ushort *)a)[r] >> (2*p);
        u |= (uint2(v, v >> 1) & 1u) << (fb & 6);
    }
    return float2(u) - float((1u << fb)-1)*0.5f;
}

inline void decode_row_pairs_from_words(device const float2 *lut, thread const uint st[8],
                                        device const uint *plane, uint r, uint fb, float delta,
                                        thread float2 pairs[8]) {
    #pragma clang fp contract(off)
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb & 4u) {
        f4_lo = plane[r];
        f4_hi = plane[16u + r];
        plane += 32;
    }
    if (fb & 2u) {
        f2_w = plane[r];
        plane += 16;
    }
    if (fb & 1u) {
        f1_m = ((device const ushort *)plane)[r];
    }
    float bias = float((1u << fb) - 1u) * 0.5f;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint2 signs = uint2(h << 16, h) & 0x80000000u;
        float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
        if (fb) {
            uint2 u(0);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            v += (float2(u) - bias) * float2(delta);
        }
        pairs[p] = v;
    }
}

inline float2 decode_pair(device const float2 *lut, uint state, device const uint *plane,
                          uint r, uint p, uint fb, float delta) {
    #pragma clang fp contract(off)
    uint h = state * 0x61C88647u;
    uint2 signs = uint2(h << 16, h) & 0x80000000u;
    float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
    return fb ? v + unpack_centered_fine_code_pair(plane,r,p,fb) * float2(delta) : v;
}

inline float2 decode_pair_tg(threadgroup const float2 *lut, uint state, device const uint *plane,
                             uint r, uint p, uint fb, float delta) {
    #pragma clang fp contract(off)
    uint h = state * 0x61C88647u;
    uint2 signs = uint2(h << 16, h) & 0x80000000u;
    float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
    return fb ? v + unpack_centered_fine_code_pair(plane,r,p,fb) * float2(delta) : v;
}

inline float2 fine_1b_f2(uint m, half4 xv0, half4 xv1, half4 xv2, half4 xv3,
                         threadgroup const half4 *f1_tg4) {
    float4 acc = fma(float4(f1_tg4[m & 15u]), float4(xv0), float4(0.0f));
    acc = fma(float4(f1_tg4[(m >> 4) & 15u]), float4(xv1), acc);
    acc = fma(float4(f1_tg4[(m >> 8) & 15u]), float4(xv2), acc);
    acc = fma(float4(f1_tg4[(m >> 12) & 15u]), float4(xv3), acc);
    return acc.xy + acc.zw;
}

inline float2 fine_2b_f2(uint w, thread const half2 xh[8], threadgroup const half2 *f2_tg) {
    float2 acc = float2(0.0f);
    for (uint p = 0; p < 8u; p++) {
        acc = fma(float2(f2_tg[(w >> (4u * p)) & 15u]), float2(xh[p]), acc);
    }
    return acc;
}

inline float2 fine_4b_f2(uint lo, uint hi, thread const half2 xh[8]) {
    float2 acc = float2(0.0f);
    for (uint p = 0; p < 4u; ++p) {
        uint b = lo >> (8u * p);
        acc = fma(float2(uint2(b, b >> 4u) & 15u) - 7.5f, float2(xh[p]), acc);
    }
    for (uint p = 0; p < 4u; ++p) {
        uint b = hi >> (8u * p);
        acc = fma(float2(uint2(b, b >> 4u) & 15u) - 7.5f, float2(xh[4u + p]), acc);
    }
    return acc;
}

// Each half SIMD-group owns one tile, with one lane per row.
// Accumulates in FP32 to prevent pre-scale half overflow on high-magnitude inputs.
template<typename X, typename Y>
inline void fast_gemv(device const uint *payload, device const TileRowRate *tile_row_rates, device const uint4 *lut_buf,
                      device const float *stored_row_scales, device const X *x, device Y *y,
                      uint group, uint sg, uint lane, threadgroup uint4 *table, threadgroup half4 *f1_tg4,
                      threadgroup half2 *f2_tg, threadgroup float partial[16][16]) {
    uint tid = 32*sg + lane, r = lane & 15;
    uint fb = static_fine_bits, nc = static_nc;
    uint stride_words = nc/2 + 8*fb;
    device const uint *base = payload + ulong(group)*tiles_per_row*stride_words;
    if (tid <= lut_mask/4) table[tid] = lut_buf[tid];
    if ((fb & 1) && tid < 16)
        f1_tg4[tid] = half4(uint4(tid, tid>>1, tid>>2, tid>>3) & 1u) - 0.5h;
    if ((fb & 2) && tid < 16)
        f2_tg[tid] = half2(uint2(tid, tid>>2) & 3u) - 1.5h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *lut2 = (threadgroup const uint *)table;
    uint prev_lane = (lane & 16) | ((r-1) & 15);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 44u) rp = make_ring_row_plan(r, nc);
    float coarse = 0, lo = 0, hi = 0;
    for (uint k = 2*sg + lane/16; k < tiles_per_row; k += 32) {
        device const uint *tile = base + ulong(k)*stride_words;
        device const uint *plane = tile + nc/2;
        uint st[8];
        load_tile_row_states_planned(tile, r, prev_lane, nc, rp, st);
        device const X *xp = x + 4*k;
        half4 a = half4(xp[0]), b = half4(xp[1]), c = half4(xp[2]), d = half4(xp[3]);
        half2 xh[8] = {a.xy,a.zw,b.xy,b.zw,c.xy,c.zw,d.xy,d.zw};
        float2 hc(0);
        #pragma unroll
        for (uint p = 0; p < 8; ++p) {
            uint h = st[p] * 0x61C88647u;
            uint v = lut2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            hc = fma(float2(as_type<half2>(v)), float2(xh[p]), hc);
        }
        coarse += hc.x + hc.y;
        if (fb & 4) {
            float2 v = fine_4b_f2(plane[r], plane[16+r], xh);
            lo += v.x + v.y;
            plane += 32;
        }
        if (fb & 2) {
            float2 v = fine_2b_f2(plane[r], xh, f2_tg);
            if (fb == 6) hi += v.x + v.y;
            else lo += v.x + v.y;
            plane += 16;
        }
        if (fb & 1) {
            uint m = ((device const ushort *)plane)[r];
            float2 v = fine_1b_f2(m,a,b,c,d,f1_tg4);
            if (fb == 1) lo += v.x + v.y;
            else hi += v.x + v.y;
        }
    }
    float total = coarse;
    if (fb) total += tile_row_rates[group].fine_delta * (lo + (fb == 3 ? 4.f : 16.f)*hi);
    total += simd_shuffle_xor(total, 16);
    if (lane < 16) partial[sg][r] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 16) {
        float sum = 0;
        for (uint i = 0; i < 16; ++i) sum += partial[i][r];
        y[16*group+r] = Y(sum*stored_row_scales[16*group+r]);
    }
}

kernel void gemv_f32_fast(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                          device const uint4 *lut_buf [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                          device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half4 f1_tg4[16];
    threadgroup half2 f2_tg[16];
    threadgroup float partial[16][16];
    fast_gemv(payload, tile_row_rates, lut_buf, stored_row_scales, x, y, group, sg, lane, table, f1_tg4, f2_tg, partial);
}

kernel void gemv_f16_fast(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                          device const uint4 *lut_buf [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                          device const half4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 table[256];
    threadgroup half4 f1_tg4[16];
    threadgroup half2 f2_tg[16];
    threadgroup float partial[16][16];
    fast_gemv(payload, tile_row_rates, lut_buf, stored_row_scales, x, y, group, sg, lane, table, f1_tg4, f2_tg, partial);
}

inline void decode_row_pairs_from_words_tg(threadgroup const float2 *lut, thread const uint st[8],
                                           device const uint *plane, uint r, uint fb, float delta,
                                           thread float2 pairs[8]) {
    #pragma clang fp contract(off)
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb & 4u) {
        f4_lo = plane[r];
        f4_hi = plane[16u + r];
        plane += 32;
    }
    if (fb & 2u) {
        f2_w = plane[r];
        plane += 16;
    }
    if (fb & 1u) {
        f1_m = ((device const ushort *)plane)[r];
    }
    float bias = float((1u << fb) - 1u) * 0.5f;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint2 signs = uint2(h << 16, h) & 0x80000000u;
        float2 v = as_type<float2>(as_type<uint2>(lut[(h >> lut_shift) & lut_mask]) ^ signs);
        if (fb) {
            uint2 u(0);
            if (fb & 4u) {
                uint w = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(w, w >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w = f2_w >> (4u * p);
                u |= (uint2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint w = f1_m >> (2u * p);
                u |= (uint2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            v += (float2(u) - bias) * float2(delta);
        }
        pairs[p] = v;
    }
}

template<typename X, typename Y>
inline void precise_gemv(device const uint *payload, device const TileRowRate *tile_row_rates,
                         device const float *stored_row_scales, device const X *x, device Y *y,
                         uint2 cfg, device const float2 *lut32,
                         uint group, uint sg, uint lane,
                         threadgroup float2 *lut_tg, threadgroup float partial[8][16]) {
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 256u) lut_tg[i] = lut32[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = lane & 15u;
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint prev_lane = (lane & 16u) | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 44u) rp = make_ring_row_plan(r, nc);
    float total = 0.0f;
    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(k) * stride_words;
        uint st[8];
        load_tile_row_states_planned(tile, r, prev_lane, nc, rp, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(lut_tg, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        device const X *xp = x + 4u * k;
        float4 a = float4(xp[0]), b = float4(xp[1]), c = float4(xp[2]), d = float4(xp[3]);
        total += dot(a.xy, pairs[0]) + dot(a.zw, pairs[1]) + dot(b.xy, pairs[2]) + dot(b.zw, pairs[3])
               + dot(c.xy, pairs[4]) + dot(c.zw, pairs[5]) + dot(d.xy, pairs[6]) + dot(d.zw, pairs[7]);
    }
    total += simd_shuffle_xor(total, 16);
    if (lane < 16u) partial[sg][r] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            for (uint i = 0; i < 8u; ++i) sum += partial[i][r];
            y[outRow] = Y(sum * stored_row_scales[outRow]);
        }
    }
}

kernel void gemv_f32_precise(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                             device const float *stored_row_scales [[buffer(3)]],
                             device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                             constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f32_to_f16(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                        device const float *stored_row_scales [[buffer(3)]],
                                        device const float4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                                        constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f16_to_f32(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                        device const float *stored_row_scales [[buffer(3)]],
                                        device const half4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                                        constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

kernel void gemv_f32_precise_f16_io(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                    device const float *stored_row_scales [[buffer(3)]],
                                    device const half4 *x [[buffer(4)]], device half *y [[buffer(5)]],
                                    constant uint2 &cfg [[buffer(6)]], device const float2 *lut32 [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][16];
    precise_gemv(payload, tile_row_rates, stored_row_scales, x, y, cfg, lut32, group, sg, lane, lut_tg, partial);
}

// Coalesced stored-domain decode: 128 threads/TG process 16 rows x 128 cols (8 tiles).
kernel void decode_f32_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device float *out [[buffer(4)]], constant uint &tiles [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < tiles) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        uint outRow = group.y * 16u + r;
        float rs = stored_row_scales[outRow];
        uint cbase = 16u * t;
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) {
            tg[r][cbase + 2u * p]      = pairs[p].x * rs;
            tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = tiles * 16u;
    uint col = group.x * 128u + tid;
    if (col < pc) {
        ulong base_col = ulong(group.y * 16u) * pc + col;
        for (uint rr = 0; rr < 16u; ++rr) {
            out[base_col + ulong(rr) * pc] = tg[rr][tid];
        }
    }
}

inline float4 fwht128_step_f32(float4 v, uint lane) {
    for (ushort h = 1; h < 32; h <<= 1) {
        float4 other = simd_shuffle_xor(v, h);
        v = (lane & h) ? other - v : v + other;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    return v * 0.08838834764831844f;
}

inline float4 load_fwht128_signs(device const uchar *signs, uint block_base, uint lane) {
    float4 sign(1.0f);
    uint index = block_base + lane;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
    }
    return sign;
}

// Fused decode + inSigns row-FWHT outputting FP16 [out_rows, out_cols].
kernel void decode_f16_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device const uchar *in_signs [[buffer(4)]], device half *out [[buffer(5)]],
                              constant uint4 &cfg [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_elems}
    threadgroup float2 tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        uint outRow = group.y * 16u + rr;
        if (outRow < cfg.y) {
            float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            ulong row_base = ulong(outRow) * cfg.w;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint col = blk_col + lane + 32u * j;
                if (col < cfg.z) out[row_base + col] = half(v[j]);
            }
        }
    }
}

// Fused decode + inSigns row-FWHT outputting transposed [pc, pr] FP32 for contiguous column-FWHT.
kernel void decode_f32_rot_in_T(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device const uchar *in_signs [[buffer(4)]], device float *out_T [[buffer(5)]],
                                constant uint2 &dims [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    // dims = {tiles, pr}
    threadgroup float2 tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
        v = fwht128_step_f32(v, lane) * sign;
        tg[rr][lane] = v.x; tg[rr][lane + 32u] = v.y; tg[rr][lane + 64u] = v.z; tg[rr][lane + 96u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pr = dims.y, row_base = group.y * 16u;
    uint c_local = tid >> 2, r4 = (tid & 3u) * 4u;
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
        uint c = pass * 32u + c_local;
        uint col = blk_col + c;
        ((device float4 *)(out_T + ulong(col) * pr + row_base + r4))[0] =
            float4(tg[r4][c], tg[r4 + 1u][c], tg[r4 + 2u][c], tg[r4 + 3u][c]);
    }
}

// Coalesced stored-domain decode outputting transposed [pc, pr] FP32 for contiguous column-FWHT.
kernel void decode_f32_stored_T(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device float *out_T [[buffer(4)]], constant uint2 &dims [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    // dims = {tiles, pr}
    threadgroup float2 tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < dims.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
        float rs = stored_row_scales[group.y * 16u + r];
        uint cbase = 16u * t;
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) {
            tg[r][cbase + 2u * p]      = pairs[p].x * rs;
            tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = dims.x * 16u, pr = dims.y;
    uint blk_col = group.x * 128u, row_base = group.y * 16u;
    uint c_local = tid >> 2, r4 = (tid & 3u) * 4u;
    #pragma unroll
    for (uint pass = 0; pass < 4u; ++pass) {
        uint c = pass * 32u + c_local;
        uint col = blk_col + c;
        if (col < pc) {
            ((device float4 *)(out_T + ulong(col) * pr + row_base + r4))[0] =
                float4(tg[r4][c], tg[r4 + 1u][c], tg[r4 + 2u][c], tg[r4 + 3u][c]);
        }
    }
}

// Contiguous-load FWHT128 over transposed [pc, pr] scratch -> fused coalesced FP16 output [out_rows, out_cols].
kernel void fwht128_batch_cols_from_T_to_f16(device const float *data_T [[buffer(0)]], device const uchar *out_signs [[buffer(1)]],
                                             device half *out [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                             constant uint &pr [[buffer(4)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {pc, out_rows, out_cols, dst_stride_elems}
    threadgroup half tg_h[128][34];
    uint row_base = group.x * 128u, col_base = group.y * 32u;
    float4 sign = load_fwht128_signs(out_signs, row_base, lane);
    for (uint k = 0; k < 8u; ++k) {
        uint c = 8u * sg + k;
        if (col_base + c < cfg.x) {
            device const float *src_c = data_T + ulong(col_base + c) * pr + row_base;
            float4 v(src_c[lane], src_c[lane + 32u], src_c[lane + 64u], src_c[lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            tg_h[lane][c]        = half(v.x);
            tg_h[lane + 32u][c]  = half(v.y);
            tg_h[lane + 64u][c]  = half(v.z);
            tg_h[lane + 96u][c]  = half(v.w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = col_base + lane;
    if (col < cfg.z) {
        uint max_r = (cfg.y > row_base) ? min(128u, cfg.y - row_base) : 0u;
        for (uint r = sg; r < max_r; r += 4u)
            out[ulong(row_base + r) * cfg.w + col] = tg_h[r][lane];
    }
}

// Fused decode + inSigns row-FWHT outputting full [pr, pc] FP32 for subsequent outSigns column-FWHT or CPU memcpy.
kernel void decode_f32_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device const uchar *in_signs [[buffer(4)]], device float *out [[buffer(5)]],
                              constant uint &tiles [[buffer(6)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 tg_lut[1024];
    threadgroup float tg[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
    uint st[8];
    load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
    float2 pairs[8];
    decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
    float rs = stored_row_scales[group.y * 16u + r];
    uint cbase = 16u * t;
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) {
        tg[r][cbase + 2u * p]      = pairs[p].x * rs;
        tg[r][cbase + 2u * p + 1u] = pairs[p].y * rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pc = tiles * 16u;
    uint blk_col = group.x * 128u;
    float4 sign = load_fwht128_signs(in_signs, blk_col, lane);
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        uint rr = 4u * sg + k;
        uint outRow = group.y * 16u + rr;
        float4 v(tg[rr][lane], tg[rr][lane + 32u], tg[rr][lane + 64u], tg[rr][lane + 96u]);
        v = fwht128_step_f32(v, lane) * sign;
        ulong row_base = ulong(outRow) * pc + blk_col + lane;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) out[row_base + 32u * j] = v[j];
    }
}

// Coalesced column-wise FWHT128 over 128 rows x 32 contiguous columns per TG -> out [pr, pc] float.
kernel void fwht128_cols_f32(device float *data [[buffer(0)]], device const uchar *out_signs [[buffer(1)]],
                             constant uint &pc [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg[32][129];
    uint row_base = group.x * 128u, col_base = group.y * 32u;
    if (col_base + lane < pc) {
        for (uint r = sg; r < 128u; r += 4u)
            tg[lane][r] = data[ulong(row_base + r) * pc + col_base + lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 sign = load_fwht128_signs(out_signs, row_base, lane);
    for (uint k = 0; k < 8u; ++k) {
        uint c = 8u * sg + k;
        if (col_base + c < pc) {
            float4 v(tg[c][lane], tg[c][lane + 32u], tg[c][lane + 64u], tg[c][lane + 96u]);
            v = fwht128_step_f32(v, lane) * sign;
            tg[c][lane] = v.x; tg[c][lane + 32u] = v.y; tg[c][lane + 64u] = v.z; tg[c][lane + 96u] = v.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (col_base + lane < pc) {
        for (uint r = sg; r < 128u; r += 4u)
            data[ulong(row_base + r) * pc + col_base + lane] = tg[lane][r];
    }
}

// group.x selects a block along the transformed dimension (or batch/blocks with 8 simdgroups/TG).
// cfg = {step, lineStride, preSign_and_hasSigns_flags (bit0: preSign, bit1: hasSigns), lines}, blocks_per_line.
kernel void fwht128_f32(device float *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                        constant uint4 &cfg [[buffer(2)]], constant uint &blocks_per_line [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint bx, by;
    if (cfg.w == 1u) {
        bx = group.x * 8u + sg; by = 0u;
        if (bx >= blocks_per_line) return;
    } else {
        bx = group.x; by = group.y * 8u + sg;
        if (by >= cfg.w) return;
    }
    uint index = bx * 128u + lane;
    device float *a = data + ulong(by) * cfg.y + ulong(index) * cfg.x;
    bool pre_sign = (cfg.z & 1u) != 0u, has_signs = (cfg.z & 2u) != 0u;
    float4 v, sign = float4(1.0f);
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (has_signs) sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
        v[j] = a[ulong(j) * 32u * cfg.x];
    }
    if (has_signs && pre_sign) v *= sign;
    v = fwht128_step_f32(v, lane);
    if (has_signs && !pre_sign) v *= sign;
    for (uint j = 0; j < 4u; ++j) a[ulong(j) * 32u * cfg.x] = v[j];
}

kernel void fwht128_f16(device half *data [[buffer(0)]], device const uchar *signs [[buffer(1)]],
                        constant uint4 &cfg [[buffer(2)]], constant uint &blocks_per_line [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint bx, by;
    if (cfg.w == 1u) {
        bx = group.x * 8u + sg; by = 0u;
        if (bx >= blocks_per_line) return;
    } else {
        bx = group.x; by = group.y * 8u + sg;
        if (by >= cfg.w) return;
    }
    uint index = bx * 128u + lane;
    device half *a = data + ulong(by) * cfg.y + ulong(index) * cfg.x;
    bool pre_sign = (cfg.z & 1u) != 0u, has_signs = (cfg.z & 2u) != 0u;
    float4 v, sign = float4(1.0f);
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (has_signs) sign[j] = ((signs[i >> 3] >> (i & 7u)) & 1u) ? -1.0f : 1.0f;
        v[j] = float(a[ulong(j) * 32u * cfg.x]);
    }
    if (has_signs && pre_sign) v *= sign;
    v = fwht128_step_f32(v, lane);
    if (has_signs && !pre_sign) v *= sign;
    for (uint j = 0; j < 4u; ++j) a[ulong(j) * 32u * cfg.x] = half(v[j]);
}

// Fused f16 input pad + preSign + FWHT128 for GEMV activation vector (batch=1).
kernel void f16_to_f32_pad_fwht(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v, sign = load_fwht128_signs(signs, bx * 128u, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? float(src[i]) : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) dst[index + 32u * j] = v[j];
}

// Fused postSign FWHT128 + crop + f32->f16 conversion for GEMV output vector (batch=1).
kernel void fwht128_f32_to_f16(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                               device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v(src[index], src[index + 32u], src[index + 64u], src[index + 96u]);
    float4 sign = load_fwht128_signs(signs, bx * 128u, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) dst[i] = half(v[j]);
    }
}

// Precompute per-row INT8 quantization params (run once per tensor per decode mode) so runtime dequant_i8 is 1-pass.
kernel void precompute_i8_row_params(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                     device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                     device const uchar *tile_row_i8_grid_eligible [[buffer(4)]],
                                     device I8RowParam *out_params [[buffer(5)]],
                                     constant uint4 &cfg [[buffer(6)]], constant uint2 &flags [[buffer(7)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {tiles, out_rows, out_cols, pad}; flags = {i8_grid_mode, may_have_overflow}
    threadgroup float2 tg_lut[1024];
    threadgroup float mx_tg[16][16];
    threadgroup uint ovf_tg[16][16];
    uint tid = 32u * sg + lane, r = lane & 15u;
    uint outRow = group * 16u + r;
    bool eligible = (flags.x != 0u) && (flags.x == 1u || tile_row_i8_grid_eligible[group] != 0u);
    if (eligible && flags.y == 0u) {
        if (sg == 0u && lane < 16u && outRow < cfg.y) {
            float rs = stored_row_scales[outRow];
            out_params[outRow] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        }
        return;
    }
    for (uint i = tid; i <= lut_mask; i += 256u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint half_sg = 2u * sg + (lane >> 4), prev_lane = (lane & 16u) | ((r - 1u) & 15u);
    uint valid_tiles = (cfg.z + 15u) / 16u;
    float rs = (outRow < cfg.y) ? stored_row_scales[outRow] : 0.0f;
    float mx = 0.0f;
    uint ovf = 0u;
    for (uint tc = half_sg; tc < valid_tiles; tc += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, prev_lane, nc, st);
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            uint col_base = tc * 16u;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                uint col0 = col_base + 2u * p;
                if (col0 < cfg.z) {
                    if (eligible) {
                        float qx = rint(pairs[p].x * 64.0f);
                        if (qx < -127.0f || qx > 127.0f) ovf = 1u;
                    }
                    mx = max(mx, abs(pairs[p].x * rs));
                }
                if (col0 + 1u < cfg.z) {
                    if (eligible) {
                        float qy = rint(pairs[p].y * 64.0f);
                        if (qy < -127.0f || qy > 127.0f) ovf = 1u;
                    }
                    mx = max(mx, abs(pairs[p].y * rs));
                }
            }
        }
    }
    mx_tg[half_sg][r] = mx;
    ovf_tg[half_sg][r] = ovf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && outRow < cfg.y) {
        float m = 0.0f;
        uint o = 0u;
        for (uint i = 0; i < 16u; ++i) {
            m = max(m, mx_tg[i][r]);
            o |= ovf_tg[i][r];
        }
        if (eligible && o == 0u) {
            out_params[outRow] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        } else {
            float sc = m / 127.0f, inv = sc > 0.0f ? 127.0f / m : 0.0f;
            out_params[outRow] = I8RowParam{sc, rs, inv, 0u};
        }
    }
}

// Single-pass coalesced INT8 dequant using precomputed per-row params (zero temp buffers, writes q8 + dst_row_scales).
kernel void decode_i8_with_params(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                  device const float2 *lut [[buffer(2)]], device const I8RowParam *params [[buffer(3)]],
                                  device char *out_q [[buffer(4)]], device float *dst_row_scales [[buffer(5)]],
                                  constant uint4 &cfg [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_bytes}
    threadgroup float2 tg_lut[1024];
    threadgroup char tg_q[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < cfg.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        uint outRow = group.y * 16u + r;
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            I8RowParam prm = params[outRow];
            if (group.x == 0u && t == 0u) dst_row_scales[outRow] = prm.dst_scale;
            uint cbase = 16u * t;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                float qx = prm.is_grid ? rint(pairs[p].x * 64.0f) : rint((pairs[p].x * prm.rscale) * prm.inv);
                float qy = prm.is_grid ? rint(pairs[p].y * 64.0f) : rint((pairs[p].y * prm.rscale) * prm.inv);
                tg_q[r][cbase + 2u * p]      = char(clamp(qx, -127.0f, 127.0f));
                tg_q[r][cbase + 2u * p + 1u] = char(clamp(qy, -127.0f, 127.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = group.x * 128u + tid;
    if (col < cfg.z) {
        uint max_r = (cfg.y > group.y * 16u) ? min(16u, cfg.y - group.y * 16u) : 0u;
        ulong base_col = ulong(group.y * 16u) * cfg.w + col;
        for (uint rr = 0; rr < max_r; ++rr) {
            out_q[base_col + ulong(rr) * cfg.w] = tg_q[rr][tid];
        }
    }
}

// Coalesced single-pass stored-domain decode directly to FP16 [out_rows, out_cols] (8 tiles = 128 cols x 16 rows per TG).
kernel void decode_f16_stored(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                              device const float2 *lut [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                              device half *out [[buffer(4)]], constant uint4 &cfg [[buffer(5)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    // cfg = {tiles, out_rows, out_cols, dst_stride_elems}
    threadgroup float2 tg_lut[1024];
    threadgroup half tg_h[16][132];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 128u) tg_lut[i] = lut[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TileRowRate row = tile_row_rates[group.y];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc/2 + 8*fb;
    uint t = 2u * sg + (lane >> 4), r = lane & 15u;
    uint tc = group.x * 8u + t;
    if (tc < cfg.x) {
        device const uint *tile = payload + row.word_offset + ulong(tc) * stride_words;
        uint st[8];
        load_tile_row_states(tile, r, (lane & 16u) | ((r - 1u) & 15u), nc, st);
        uint outRow = group.y * 16u + r;
        if (outRow < cfg.y) {
            float2 pairs[8];
            decode_row_pairs_from_words_tg(tg_lut, st, tile + nc/2, r, fb, row.fine_delta, pairs);
            float rs = stored_row_scales[outRow];
            uint cbase = 16u * t;
            #pragma unroll
            for (uint p = 0; p < 8u; ++p) {
                tg_h[r][cbase + 2u * p]      = half(pairs[p].x * rs);
                tg_h[r][cbase + 2u * p + 1u] = half(pairs[p].y * rs);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col = group.x * 128u + tid;
    if (col < cfg.z) {
        uint max_r = (cfg.y > group.y * 16u) ? min(16u, cfg.y - group.y * 16u) : 0u;
        ulong base_col = ulong(group.y * 16u) * cfg.w + col;
        for (uint rr = 0; rr < max_r; ++rr) {
            out[base_col + ulong(rr) * cfg.w] = tg_h[rr][tid];
        }
    }
}

kernel void f16_to_f32_pad(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant uint2 &cfg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    // cfg = {valid_n, padded_n}
    if (gid < cfg.y) dst[gid] = gid < cfg.x ? float(src[gid]) : 0.0f;
}

// Fused f32 input pad + optional preSign + FWHT128 for GEMV activation vector (batch=1).
kernel void f32_pad_fwht(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                         device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v, sign = load_fwht128_signs(signs, bx * 128u, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? src[i] : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) dst[index + 32u * j] = v[j];
}

kernel void f32_pad(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                    constant uint2 &cfg [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    // cfg = {valid_n, padded_n}
    if (gid < cfg.y) dst[gid] = gid < cfg.x ? src[gid] : 0.0f;
}

// Fused postSign FWHT128 + crop for FP32 GEMV output vector (batch=1).
kernel void fwht128_f32_crop(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                             device const uchar *signs [[buffer(2)]], constant uint2 &cfg [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_n, padded_n}
    uint bx = group * 8u + sg;
    if (bx >= (cfg.y >> 7)) return;
    uint index = bx * 128u + lane;
    float4 v(src[index], src[index + 32u], src[index + 64u], src[index + 96u]);
    float4 sign = load_fwht128_signs(signs, bx * 128u, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) dst[i] = v[j];
    }
}
)FTQ";
} // namespace

enum I8GridMode : uint8_t {
    i8_grid_none_eligible = 0u,
    i8_grid_all_eligible = 1u,
    i8_grid_mixed = 2u,
};

struct ScratchPool {
    std::mutex mu;
    id<MTLDevice> device = nil;
    std::vector<Buffer> free_bufs;
    size_t cached_bytes = 0;
    static constexpr size_t kMaxCachedBytes = 512ull << 20;

    Buffer acquire(size_t bytes) {
        if (!bytes || !device || bytes > device.maxBufferLength) return nil;
        {
            std::lock_guard<std::mutex> g(mu);
            size_t best_idx = free_bufs.size();
            size_t best_len = SIZE_MAX;
            for (size_t i = 0; i < free_bufs.size(); ++i) {
                size_t len = free_bufs[i].length;
                if (len >= bytes && len <= bytes * 2 && len < best_len) {
                    best_len = len;
                    best_idx = i;
                }
            }
            if (best_idx < free_bufs.size()) {
                Buffer buf = free_bufs[best_idx];
                free_bufs.erase(free_bufs.begin() + ptrdiff_t(best_idx));
                cached_bytes -= best_len;
                return buf;
            }
        }
        return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }

    void recycle(Buffer buf) {
        if (!buf) return;
        size_t len = buf.length;
        if (len > kMaxCachedBytes) return;
        std::lock_guard<std::mutex> g(mu);
        while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
            cached_bytes -= free_bufs.front().length;
            free_bufs.erase(free_bufs.begin());
        }
        free_bufs.push_back(buf);
        cached_bytes += len;
    }
};

struct I8RowParamsCache {
    std::atomic<bool> ready{false};
    std::mutex mu;
    bool inflight = false;
    Buffer buf;
};

struct InflightClaimToken {
    std::shared_ptr<I8RowParamsCache> cache;
    ~InflightClaimToken() {
        if (cache && !cache->ready.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(cache->mu);
            if (!cache->ready.load(std::memory_order_relaxed)) cache->inflight = false;
        }
    }
};

struct ftq_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> librarySafe, libraryFast;
    NSString *name;
    Pipeline fwht, fwht16, fwhtColsF32, fwhtColsFromTToF16, f16ToF32Pad, f16ToF32PadFwht, fwht128F32ToF16,
             f32Pad, f32PadFwht, fwht128F32Crop;
    NSMutableDictionary<NSNumber *, NSArray *> *cache;
    std::mutex lock;
    std::shared_ptr<ScratchPool> scratch_pool;
};

struct ftq_metal_tensor {
    const ftq_metal_ctx *owner;
    ftq_format fmt;
    uint32_t pr, pc;
    size_t packed_payload_bytes;
    size_t payload_offset_bytes, inSignsOffset, outSignsOffset;
    uint8_t i8_grid_mode; /* i8_grid_none_eligible / i8_grid_all_eligible / i8_grid_mixed */
    bool may_have_i8_grid_overflow;
    Buffer payload, tile_row_rates, tile_row_i8_grid_eligible, scales, lut32, lutHalf2, inSigns, outSigns;
    float maxLut;
    uint32_t lutEntries;
    Pipeline gemv_f32_default, gemv_f16_fast, gemv_f32_precise, gemv_f32_precise_f32_to_f16,
             gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
             decode_f32_stored, decode_f32_rot_in, decode_f32_stored_T, decode_f32_rot_in_T,
             decode_f16_stored, decode_f16_rot_in,
             precompute_i8_row_params, decode_i8_with_params;
    mutable std::shared_ptr<I8RowParamsCache> i8_params[2]; /* 0: DEFAULT (fmt.rows x fmt.cols), 1: PADDED (pr x pc) */
};

namespace {
Pipeline pipeline(ftq_metal_ctx *c, id<MTLLibrary> library, NSString *name, MTLFunctionConstantValues *constants = nil) {
    NSError *error = nil;
    id<MTLFunction> fn = constants
                             ? [library newFunctionWithName:name constantValues:constants error:&error]
                             : [library newFunctionWithName:name];
    Pipeline p = fn ? [c->device newComputePipelineStateWithFunction:fn error:&error] : nil;
    if (!p)
        NSLog(@"FTQ Metal pipeline %@: %@", name, error);
    return p;
}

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
        Pipeline gemv_f32_default = gemv_f32_precise, gemv_f16_fast = nil;
        if (!var) {
            gemv_f32_default = pipeline(c, c->libraryFast, @"gemv_f32_fast", v);
            gemv_f16_fast = pipeline(c, c->libraryFast, @"gemv_f16_fast", v);
            if (!gemv_f16_fast) return FTQ_E_BACKEND;
            if (gemv_f16_fast.threadExecutionWidth != 32 || gemv_f16_fast.maxTotalThreadsPerThreadgroup < 512)
                return FTQ_E_UNSUPPORTED;
        }
        if (!gemv_f32_default || !gemv_f32_precise || !gemv_f32_precise_f32_to_f16 ||
            !gemv_f32_precise_f16_to_f32 || !gemv_f32_precise_f16_io ||
            !decode_f32_stored || !decode_f32_rot_in ||
            !decode_f32_stored_T || !decode_f32_rot_in_T ||
            !decode_f16_stored || !decode_f16_rot_in ||
            !precompute_i8_row_params || !decode_i8_with_params)
            return FTQ_E_BACKEND;
        if (gemv_f32_default.threadExecutionWidth != 32 || gemv_f32_default.maxTotalThreadsPerThreadgroup < (!var ? 512u : 256u) ||
            gemv_f32_precise.threadExecutionWidth != 32 || gemv_f32_precise.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f32_to_f16.threadExecutionWidth != 32 || gemv_f32_precise_f32_to_f16.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_to_f32.threadExecutionWidth != 32 || gemv_f32_precise_f16_to_f32.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_io.threadExecutionWidth != 32 || gemv_f32_precise_f16_io.maxTotalThreadsPerThreadgroup < 256 ||
            decode_f32_stored.threadExecutionWidth != 32 || decode_f32_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in.threadExecutionWidth != 32 || decode_f32_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored_T.threadExecutionWidth != 32 || decode_f32_stored_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in_T.threadExecutionWidth != 32 || decode_f32_rot_in_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_stored.threadExecutionWidth != 32 || decode_f16_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_rot_in.threadExecutionWidth != 32 || decode_f16_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            precompute_i8_row_params.threadExecutionWidth != 32 || precompute_i8_row_params.maxTotalThreadsPerThreadgroup < 256 ||
            decode_i8_with_params.threadExecutionWidth != 32 || decode_i8_with_params.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_E_UNSUPPORTED;
        pipelines = gemv_f16_fast
                        ? @[ gemv_f32_default, gemv_f32_precise, gemv_f32_precise_f32_to_f16,
                             gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                             decode_f32_stored, decode_f32_rot_in,
                             decode_f32_stored_T, decode_f32_rot_in_T,
                             decode_f16_stored, decode_f16_rot_in,
                             precompute_i8_row_params, decode_i8_with_params, gemv_f16_fast ]
                        : @[ gemv_f32_default, gemv_f32_precise, gemv_f32_precise_f32_to_f16,
                             gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                             decode_f32_stored, decode_f32_rot_in,
                             decode_f32_stored_T, decode_f32_rot_in_T,
                             decode_f16_stored, decode_f16_rot_in,
                             precompute_i8_row_params, decode_i8_with_params ];
        c->cache[key] = pipelines;
    }
    w->gemv_f32_default = pipelines[0];
    w->gemv_f32_precise = pipelines[1];
    w->gemv_f32_precise_f32_to_f16 = pipelines[2];
    w->gemv_f32_precise_f16_to_f32 = pipelines[3];
    w->gemv_f32_precise_f16_io = pipelines[4];
    w->decode_f32_stored = pipelines[5];
    w->decode_f32_rot_in = pipelines[6];
    w->decode_f32_stored_T = pipelines[7];
    w->decode_f32_rot_in_T = pipelines[8];
    w->decode_f16_stored = pipelines[9];
    w->decode_f16_rot_in = pipelines[10];
    w->precompute_i8_row_params = pipelines[11];
    w->decode_i8_with_params = pipelines[12];
    w->gemv_f16_fast = pipelines.count == 14 ? pipelines[13] : nil;
    return FTQ_OK;
}

Buffer allocate(ftq_metal_ctx *c, size_t bytes, const void *source = nullptr) {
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
        [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
            pool->recycle(buf);
        }];
    }
    return buf;
}

ftq_status finish(Command cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? FTQ_OK : FTQ_E_BACKEND;
}

void dispatch(Encoder e, size_t x, size_t y, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [e endEncoding];
}

bool rotate(ftq_metal_ctx *c, Command cmd, Buffer data, Buffer signs, size_t signsOffset, uint32_t length, uint32_t lines,
            uint32_t step, uint32_t lineStride, bool preSign) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t blocks_per_line = length / 128u;
    uint32_t flags = (preSign ? 1u : 0u) | (signs ? 2u : 0u);
    uint32_t cfg[4] = {step, lineStride, flags, lines};
    [e setComputePipelineState:c->fwht];
    [e setBuffer:data offset:0 atIndex:0];
    [e setBuffer:(signs ? signs : data) offset:(signs ? signsOffset : 0) atIndex:1];
    [e setBytes:cfg length:sizeof(cfg) atIndex:2];
    [e setBytes:&blocks_per_line length:sizeof(blocks_per_line) atIndex:3];
    if (lines == 1u) {
        dispatch(e, (blocks_per_line + 7u) / 8u, 1u, 256u);
    } else {
        dispatch(e, blocks_per_line, (lines + 7u) / 8u, 256u);
    }
    return true;
}

bool encode_stored_matrix_decode_f32(Command cmd, const ftq_metal_tensor *w, Buffer out) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    [e setComputePipelineState:w->decode_f32_stored];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:out offset:0 atIndex:4];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:5];
    dispatch(e, (tiles + 7u) / 8u, w->pr / 16u, 128u);
    return true;
}

bool encode_rot_in_matrix_decode_f32(Command cmd, const ftq_metal_tensor *w, Buffer out) {
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t tiles = w->pc / 16;
    [e setComputePipelineState:w->decode_f32_rot_in];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
    [e setBuffer:out offset:0 atIndex:5];
    [e setBytes:&tiles length:sizeof(tiles) atIndex:6];
    dispatch(e, w->pc / 128u, w->pr / 16u, 128u);
    return true;
}

struct GemvWork {
    Buffer input, x, y;
    bool halfSafe;
};

bool prepare(ftq_metal_ctx *c, const ftq_metal_tensor *w, GemvWork &b, const float *input) {
    b.x = allocate(c, size_t(w->pc) * 4);
    b.y = allocate(c, size_t(w->pr) * 4);
    b.input = w->inSigns ? allocate(c, b.x.length) : b.x;
    if (!b.input || !b.x || !b.y)
        return false;
    auto *padded = static_cast<float *>(b.input.contents);
    std::fill(padded + w->fmt.cols, padded + w->pc, 0.0f);
    if (input)
        memcpy(b.input.contents, input, size_t(w->fmt.cols) * 4);
    else
        std::fill_n(static_cast<float *>(b.input.contents), w->fmt.cols, 1.0f);
    // Bound the eight local half FMAs, including possible FWHT amplification.
    float peak = 0;
    for (uint32_t i = 0; i < w->fmt.cols; ++i) peak = std::max(peak, std::fabs(padded[i]));
    float limit = 65000.f / (8.f * std::max(7.5f, w->maxLut));
    b.halfSafe = peak >= 0x1p-14f && peak <= limit / (w->inSigns ? 11.314f : 1.f);
    return true;
}

bool gemv(ftq_metal_ctx *c, Command cmd, const ftq_metal_tensor *w, const GemvWork &b, Buffer payload,
          size_t offset, bool preciseOnly) {
    if (w->inSigns) {
        id<MTLBlitCommandEncoder> copy = [cmd blitCommandEncoder];
        if (!copy)
            return false;
        [copy copyFromBuffer:b.input sourceOffset:0 toBuffer:b.x destinationOffset:0 size:b.x.length];
        [copy endEncoding];
        if (!rotate(c, cmd, b.x, w->inSigns, w->inSignsOffset, w->pc, 1, 1, 0, true))
            return false;
    }
    Encoder e = [cmd computeCommandEncoder];
    if (!e)
        return false;
    uint32_t cfg[2] = {w->pc / 16, w->pr};
    id<MTLComputePipelineState> pso = (!preciseOnly && b.halfSafe) ? w->gemv_f32_default : w->gemv_f32_precise;
    const unsigned gemv_threads = (pso == w->gemv_f32_precise) ? 256u : 512u;
    [e setComputePipelineState:pso];
    [e setBuffer:payload offset:offset atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:b.x offset:0 atIndex:4];
    [e setBuffer:b.y offset:0 atIndex:5];
    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
    [e setBuffer:w->lut32 offset:0 atIndex:7];
    dispatch(e, w->pr / 16, 1, gemv_threads);
    return !w->outSigns || rotate(c, cmd, b.y, w->outSigns, w->outSignsOffset, w->pr, 1, 1, 0, false);
}

Buffer matrix(ftq_metal_ctx *c, const ftq_metal_tensor *w) {
    size_t elements = size_t(w->pr) * w->pc;
    return elements <= c->device.maxBufferLength / 4 ? allocate(c, elements * 4) : nil;
}
} // namespace

static ftq_status create_ctx_for_device(id<MTLDevice> dev, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!dev)
        return FTQ_E_UNSUPPORTED;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_ctx> c(new (std::nothrow) ftq_metal_ctx{});
        if (!c)
            return FTQ_E_OUT_OF_MEMORY;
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
        c->librarySafe = [c->device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                             options:options
                                               error:&error];
        if (!c->librarySafe) {
            NSLog(@"FTQ Metal shader compilation: %@", error);
            return FTQ_E_BACKEND;
        }
        c->libraryFast = [c->device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                 options:[MTLCompileOptions new] error:&error];
        if (!c->libraryFast) {
            NSLog(@"FTQ Metal fast shader compilation: %@", error);
            return FTQ_E_BACKEND;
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
        if (!c->queue || !c->fwht || !c->fwht16 || !c->fwhtColsF32 ||
            !c->fwhtColsFromTToF16 || !c->f16ToF32Pad || !c->f16ToF32PadFwht || !c->fwht128F32ToF16 ||
            !c->f32Pad || !c->f32PadFwht || !c->fwht128F32Crop)
            return FTQ_E_BACKEND;
        if (c->fwht.threadExecutionWidth != 32 || c->fwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht16.threadExecutionWidth != 32 || c->fwht16.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwhtColsF32.threadExecutionWidth != 32 || c->fwhtColsF32.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwhtColsFromTToF16.threadExecutionWidth != 32 || c->fwhtColsFromTToF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->f16ToF32PadFwht.threadExecutionWidth != 32 || c->f16ToF32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32ToF16.threadExecutionWidth != 32 || c->fwht128F32ToF16.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32PadFwht.threadExecutionWidth != 32 || c->f32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32Crop.threadExecutionWidth != 32 || c->fwht128F32Crop.maxTotalThreadsPerThreadgroup < 256)
            return FTQ_E_UNSUPPORTED;
        *out = c.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_create(ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    @autoreleasepool {
        return create_ctx_for_device(MTLCreateSystemDefaultDevice(), out);
    }
}

ftq_status ftq_metal_create_with_device(void *mtl_device, ftq_metal_ctx **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!mtl_device)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        id<NSObject> obj = (__bridge id<NSObject>)mtl_device;
        if (![obj conformsToProtocol:@protocol(MTLDevice)])
            return FTQ_E_INVALID_ARG;
        return create_ctx_for_device((id<MTLDevice>)obj, out);
    }
}

void ftq_metal_destroy(ftq_metal_ctx *c) { delete c; }
const char *ftq_metal_device_name(const ftq_metal_ctx *c) { return c ? c->name.UTF8String : nullptr; }
void *ftq_metal_device(const ftq_metal_ctx *c) { return c ? (__bridge void *)c->device : nullptr; }
void ftq_metal_tensor_destroy(ftq_metal_tensor *w) { delete w; }

ftq_status ftq_metal_tensor_create(ftq_metal_ctx *c, const ftq_tensor *t, ftq_metal_tensor **out) {
    if (!out)
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!c || !t)
        return FTQ_E_INVALID_ARG;
    uint32_t pr = ftq_internal::padded_rows_for(t->fmt), pc = ftq_internal::padded_cols_for(t->fmt);
    if (pr < t->fmt.rows || pc < t->fmt.cols)
        return FTQ_E_BAD_SHAPE;
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK)
        return st;
    @autoreleasepool {
        std::unique_ptr<ftq_metal_tensor> w(new (std::nothrow) ftq_metal_tensor{});
        if (!w)
            return FTQ_E_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = t->fmt;
        w->pr = pr;
        w->pc = pc;
        w->tile_row_rates = allocate(c, size_t(pr / 16) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16));
        w->scales = allocate(c, size_t(pr) * 4);
        w->i8_params[0] = std::make_shared<I8RowParamsCache>();
        w->i8_params[1] = std::make_shared<I8RowParamsCache>();
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible || !w->scales || !w->i8_params[0] || !w->i8_params[1])
            return FTQ_E_OUT_OF_MEMORY;
        bool var = (t->fmt.flags & FTQ_F_VAR_RATE) != 0;
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
        w->may_have_i8_grid_overflow = false;
        uint32_t nr = pr / 16, num_eligible_tile_rows = 0;
        auto *tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        ftq_rate_spec spec{};
        for (uint32_t i = 0; i < nr; ++i) {
            ftq_rate_info(var ? t->row_meta[i].rate_q3 : t->fmt.rate_q3, &spec);
            float delta = var ? t->row_meta[i].fine_delta : t->fmt.fine_delta;
            float eff_delta = delta > 0 ? delta : spec.default_delta;
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
        w->payload = allocate(c, w->packed_payload_bytes, t->payload);
        for (uint32_t i = 0; i < pr; ++i)
            static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(t, i);
        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        ftq_internal::resolve_lut_half2_u32(t->fmt.lut_kind, t->lut, lut_h2, &w->lutEntries);
        w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
        ftq_internal::PairLutF32 lut;
        ftq_internal::resolve_lut_f32(t, lut);
        w->lut32 = allocate(c, lut.entries * 2 * sizeof(float));
        if (!w->lut32)
            return FTQ_E_OUT_OF_MEMORY;
        auto *pairs = static_cast<float *>(w->lut32.contents);
        for (uint32_t i = 0; i < lut.entries; ++i) {
            pairs[2*i] = lut.a[i];
            pairs[2*i+1] = lut.b[i];
            w->maxLut = std::max(w->maxLut, std::max(lut.a[i], lut.b[i]));
        }
        if (t->fmt.flags & FTQ_F_ROT_IN_128)
            w->inSigns = allocate(c, pc / 8, t->signs_in);
        if (t->fmt.flags & FTQ_F_ROT_OUT_128)
            w->outSigns = allocate(c, pr / 8, t->signs_out);
        if (!w->payload || !w->lut32 || !w->lutHalf2 || ((t->fmt.flags & FTQ_F_ROT_IN_128) && !w->inSigns) ||
            ((t->fmt.flags & FTQ_F_ROT_OUT_128) && !w->outSigns))
            return FTQ_E_OUT_OF_MEMORY;
        st = specialize(c, w.get(), var ? 0 : spec.nc, var ? 0 : spec.fine_bits, var);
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
        return FTQ_E_INVALID_ARG;
    *out = nullptr;
    if (!c || !hdr64 || !mtl_buf)
        return FTQ_E_INVALID_ARG;
    if ((byte_offset & 7u) != 0u)
        return FTQ_E_BAD_ALIGNMENT;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (blob_bytes > buf.length || byte_offset > buf.length - blob_bytes)
            return FTQ_E_CORRUPT;
        if (buf.storageMode != MTLStorageModeShared)
            return FTQ_E_UNSUPPORTED; /* Requires shared/unified storage for CPU metadata parse */
        const uint8_t *base = static_cast<const uint8_t *>(buf.contents);
        if (!base)
            return FTQ_E_UNSUPPORTED;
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
            return FTQ_E_OUT_OF_MEMORY;
        w->owner = c;
        w->fmt = tv.fmt;
        w->pr = pr;
        w->pc = pc;
        w->tile_row_rates = allocate(c, size_t(pr / 16) * sizeof(TileRowRate));
        w->tile_row_i8_grid_eligible = allocate(c, size_t(pr / 16));
        w->scales = allocate(c, size_t(pr) * 4);
        w->i8_params[0] = std::make_shared<I8RowParamsCache>();
        w->i8_params[1] = std::make_shared<I8RowParamsCache>();
        if (!w->tile_row_rates || !w->tile_row_i8_grid_eligible || !w->scales || !w->i8_params[0] || !w->i8_params[1])
            return FTQ_E_OUT_OF_MEMORY;
        bool var = (tv.fmt.flags & FTQ_F_VAR_RATE) != 0;
        const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
            tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, tv.lut);
        w->may_have_i8_grid_overflow = false;
        uint32_t nr = pr / 16, num_eligible_tile_rows = 0;
        auto *tile_row_rates = static_cast<TileRowRate *>(w->tile_row_rates.contents);
        auto *host_tile_row_i8_grid_eligible = static_cast<uint8_t *>(w->tile_row_i8_grid_eligible.contents);
        ftq_rate_spec spec{};
        for (uint32_t i = 0; i < nr; ++i) {
            ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
            float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
            float eff_delta = delta > 0 ? delta : spec.default_delta;
            auto cls = ftq_internal::classify_tile_row_i8_grid(
                tv.fmt.lut_kind, spec.fine_bits, eff_delta, max_lut_abs_i8);
            host_tile_row_i8_grid_eligible[i] = (cls != ftq_internal::I8GridClass::off_grid) ? 1u : 0u;
            if (cls == ftq_internal::I8GridClass::grid_may_overflow) w->may_have_i8_grid_overflow = true;
            num_eligible_tile_rows += host_tile_row_i8_grid_eligible[i];
            tile_row_rates[i] = {w->packed_payload_bytes / 4, eff_delta, spec.nc, spec.fine_bits};
            w->packed_payload_bytes += size_t(pc / 16) * spec.tile_bytes;
        }
        w->i8_grid_mode = (num_eligible_tile_rows == nr)
                              ? i8_grid_all_eligible
                              : (num_eligible_tile_rows == 0u ? i8_grid_none_eligible : i8_grid_mixed);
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
        for (uint32_t i = 0; i < pr; ++i)
            static_cast<float *>(w->scales.contents)[i] = ftq_internal::load_row_scale(&tv, i);
        uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
        ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &w->lutEntries);
        w->lutHalf2 = allocate(c, w->lutEntries * sizeof(uint32_t), lut_h2);
        ftq_internal::PairLutF32 lut;
        ftq_internal::resolve_lut_f32(&tv, lut);
        w->lut32 = allocate(c, lut.entries * 2 * sizeof(float));
        if (!w->lut32 || !w->lutHalf2)
            return FTQ_E_OUT_OF_MEMORY;
        auto *pairs = static_cast<float *>(w->lut32.contents);
        for (uint32_t i = 0; i < lut.entries; ++i) {
            pairs[2*i] = lut.a[i];
            pairs[2*i+1] = lut.b[i];
            w->maxLut = std::max(w->maxLut, std::max(lut.a[i], lut.b[i]));
        }
        st = specialize(c, w.get(), var ? 0 : spec.nc, var ? 0 : spec.fine_bits, var);
        if (st != FTQ_OK)
            return st;
        *out = w.release();
        return FTQ_OK;
    }
}

ftq_status ftq_metal_gemv_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, const float *x, float *y) {
    if (!c || !w || w->owner != c || !x || !y)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        GemvWork b{};
        if (!prepare(c, w, b, x))
            return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        /* Always use true FP32 accumulation on the FP32 API to avoid half4 cancellation loss. */
        if (!gemv(c, cmd, w, b, w->payload, w->payload_offset_bytes, true))
            return FTQ_E_BACKEND;
        ftq_status st = finish(cmd);
        if (st == FTQ_OK)
            memcpy(y, b.y.contents, size_t(w->fmt.rows) * 4);
        return st;
    }
}

static bool check_mtl_span(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off, size_t len, size_t align) {
    if (!buf || buf.device != dev) return false;
    if (align > 1u && (off % align) != 0u) return false;
    if (len > buf.length || off > buf.length - len) return false;
    return true;
}

static bool compute_2d_span(uint32_t nrows, uint32_t ncols, size_t elem_bytes,
                            ptrdiff_t stride_bytes, size_t *out_span) {
    if (nrows == 0u || ncols == 0u) { *out_span = 0u; return true; }
    size_t row_bytes = 0, prev_span = 0;
    if (!ftq_internal::safe_mul_size((size_t)ncols, elem_bytes, &row_bytes)) return false;
    if (nrows > 1u) {
        if (!ftq_internal::safe_mul_size((size_t)(nrows - 1u), (size_t)stride_bytes, &prev_span)) return false;
    }
    return ftq_internal::safe_add_size(prev_span, row_bytes, out_span);
}

ftq_status ftq_metal_encode_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                     void *mtl_cmd_buf,
                                     void *mtl_buf_x, size_t off_x,
                                     void *mtl_buf_y, size_t off_y) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_x || !mtl_buf_y)
        return FTQ_E_INVALID_ARG;
    size_t x_bytes = 0, y_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)w->fmt.cols, sizeof(uint16_t), &x_bytes) ||
        !ftq_internal::safe_mul_size((size_t)w->fmt.rows, sizeof(uint16_t), &y_bytes))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_x & 1u) != 0u || (off_y & 1u) != 0u)
            return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 2u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 2u))
            return FTQ_E_BUFFER_TOO_SMALL;
        bool overlap = (bx == by) &&
                       ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_bytes,
                                                         (uint64_t)off_y, (uint64_t)y_bytes);
        if (w->gemv_f16_fast != nil && !w->inSigns && !w->outSigns && !overlap &&
            w->pc == w->fmt.cols && w->pr == w->fmt.rows &&
            (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u) &&
            check_mtl_span(by, c->device, off_y, size_t(w->pr) * 2u, 2u)) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f16_fast];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            dispatch(e, w->pr / 16, 1, 512);
            return FTQ_OK;
        }
        uint32_t cfg[2] = {w->pc / 16u, w->outSigns ? w->pr : w->fmt.rows};
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u)) {
            if (!w->outSigns) {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise_f16_io];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:by offset:off_y atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch(e, w->pr / 16, 1, 256);
                return FTQ_OK;
            }
            Buffer yf = checkout_scratch(c, cmd, size_t(w->pr) * 4u);
            if (!yf) return FTQ_E_OUT_OF_MEMORY;
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise_f16_to_f32];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:yf offset:0 atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch(e, w->pr / 16, 1, 256);
            }
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32ToF16];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                dispatch(e, (w->pr / 128u + 7u) / 8u, 1u, 256u);
            }
            return FTQ_OK;
        }
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * 4u);
        if (!xf) return FTQ_E_OUT_OF_MEMORY;
        Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * 4u) : nil;
        if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f16ToF32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                dispatch(e, (w->pc / 128u + 7u) / 8u, 1u, 256u);
            } else {
                [e setComputePipelineState:c->f16ToF32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                dispatch(e, (w->pc + 255) / 256, 1, 256);
            }
        }
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:(w->outSigns ? w->gemv_f32_precise : w->gemv_f32_precise_f32_to_f16)];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0 : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            dispatch(e, w->pr / 16, 1, 256);
        }
        if (w->outSigns) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32ToF16];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            dispatch(e, (w->pr / 128u + 7u) / 8u, 1u, 256u);
        }
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_gemv_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                     void *mtl_cmd_buf,
                                     void *mtl_buf_x, size_t off_x,
                                     void *mtl_buf_y, size_t off_y) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_x || !mtl_buf_y)
        return FTQ_E_INVALID_ARG;
    size_t x_bytes = 0, y_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)w->fmt.cols, sizeof(float), &x_bytes) ||
        !ftq_internal::safe_mul_size((size_t)w->fmt.rows, sizeof(float), &y_bytes))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (cmd.device != c->device || bx.device != c->device || by.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u)
            return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_bytes, 4u) ||
            !check_mtl_span(by, c->device, off_y, y_bytes, 4u))
            return FTQ_E_BUFFER_TOO_SMALL;
        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_bytes,
                                                               (uint64_t)off_y, (uint64_t)y_bytes);
        const bool aligned_x16 = (off_x & 15u) == 0u;
        const uint32_t cfg[2] = {w->pc / 16u, w->outSigns ? w->pr : w->fmt.rows};

        // Fast direct path: consume bx directly without extra padding/rotation when 16B aligned and non-overlapping.
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && aligned_x16 &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * sizeof(float), 16u)) {
            if (!w->outSigns) {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:by offset:off_y atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch(e, w->pr / 16u, 1u, 256u);
                return FTQ_OK;
            }
            Buffer yf = checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float));
            if (!yf) return FTQ_E_OUT_OF_MEMORY;
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:yf offset:0 atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch(e, w->pr / 16u, 1u, 256u);
            }
            {
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32Crop];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                dispatch(e, (w->pr / 128u + 7u) / 8u, 1u, 256u);
            }
            return FTQ_OK;
        }

        // Stage/rotate x into 16B-aligned scratch when padding, input rotation, or x/y aliasing is present.
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * sizeof(float));
        if (!xf) return FTQ_E_OUT_OF_MEMORY;
        Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
        if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                dispatch(e, (w->pc / 128u + 7u) / 8u, 1u, 256u);
            } else {
                [e setComputePipelineState:c->f32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                dispatch(e, (w->pc + 255u) / 256u, 1u, 256u);
            }
        }
        {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f32_precise];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0 : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            dispatch(e, w->pr / 16u, 1u, 256u);
        }
        if (w->outSigns) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32Crop];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            dispatch(e, (w->pr / 128u + 7u) / 8u, 1u, 256u);
        }
        return FTQ_OK;
    }
}

ftq_status ftq_metal_gemv_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w, const uint16_t *x, uint16_t *y) {
    if (!c || !w || w->owner != c || !x || !y)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Buffer bx = allocate(c, size_t(w->pc) * sizeof(uint16_t));
        Buffer by = allocate(c, size_t(w->pr) * sizeof(uint16_t));
        if (!bx || !by)
            return FTQ_E_OUT_OF_MEMORY;
        auto *xp = static_cast<uint16_t *>(bx.contents);
        memcpy(xp, x, size_t(w->fmt.cols) * sizeof(uint16_t));
        if (w->pc > w->fmt.cols)
            std::fill(xp + w->fmt.cols, xp + w->pc, uint16_t(0));
        Command cmd = [c->queue commandBuffer];
        ftq_status st = ftq_metal_encode_gemv_f16(c, w, (__bridge void *)cmd,
                                                  (__bridge void *)bx, 0,
                                                  (__bridge void *)by, 0);
        if (st != FTQ_OK) return st;
        st = finish(cmd);
        if (st == FTQ_OK)
            memcpy(y, by.contents, size_t(w->fmt.rows) * sizeof(uint16_t));
        return st;
    }
}

static Buffer prepare_i8_row_params_async(ftq_metal_ctx *c, const ftq_metal_tensor *w, Command cmd,
                                         bool padded, ftq_status *out_err) {
    const std::shared_ptr<I8RowParamsCache> &cache = w->i8_params[padded ? 1 : 0];
    if (cache->ready.load(std::memory_order_acquire))
        return cache->buf;

    const size_t param_bytes = size_t(w->pr) * sizeof(I8RowParam);
    if (!param_bytes || param_bytes > c->device.maxBufferLength) {
        *out_err = FTQ_E_OUT_OF_MEMORY;
        return nil;
    }
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;

    /* Fast path: when every tile row is guaranteed overflow-safe INT8 grid, populate on CPU (~2 us, zero GPU wait). */
    if (w->i8_grid_mode == i8_grid_all_eligible && !w->may_have_i8_grid_overflow) {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModeShared];
        if (!pbuf) {
            *out_err = FTQ_E_OUT_OF_MEMORY;
            return nil;
        }
        const auto *rscales = static_cast<const float *>(w->scales.contents);
        auto *dst = static_cast<I8RowParam *>(pbuf.contents);
        for (uint32_t r = 0; r < out_rows; ++r) {
            const float rs = rscales[r];
            dst[r] = I8RowParam{rs * 0.015625f, rs, 64.0f, 1u};
        }
        cache->buf = pbuf;
        cache->ready.store(true, std::memory_order_release);
        return cache->buf;
    }

    /* Otherwise encode precompute pass directly into caller's MTLCommandBuffer (zero commit/wait blocking). */
    Buffer target = nil;
    bool claim_cache = false;
    {
        std::lock_guard<std::mutex> guard(cache->mu);
        if (cache->ready.load(std::memory_order_relaxed))
            return cache->buf;
        if (!cache->inflight) {
            Buffer pbuf = [c->device newBufferWithLength:param_bytes options:MTLResourceStorageModePrivate];
            if (!pbuf) {
                *out_err = FTQ_E_OUT_OF_MEMORY;
                return nil;
            }
            cache->buf = pbuf;
            cache->inflight = true;
            claim_cache = true;
            target = pbuf;
        }
    }
    if (!target) {
        target = checkout_scratch(c, cmd, param_bytes);
        if (!target) {
            *out_err = FTQ_E_OUT_OF_MEMORY;
            return nil;
        }
    }

    Encoder e = [cmd computeCommandEncoder];
    if (!e) {
        if (claim_cache) {
            std::lock_guard<std::mutex> guard(cache->mu);
            cache->inflight = false;
            cache->buf = nil;
        }
        *out_err = FTQ_E_BACKEND;
        return nil;
    }
    uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, 0u};
    uint32_t flags[2] = {uint32_t(w->i8_grid_mode), w->may_have_i8_grid_overflow ? 1u : 0u};
    [e setComputePipelineState:w->precompute_i8_row_params];
    [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lut32 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:w->tile_row_i8_grid_eligible offset:0 atIndex:4];
    [e setBuffer:target offset:0 atIndex:5];
    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
    [e setBytes:flags length:sizeof(flags) atIndex:7];
    dispatch(e, w->pr / 16u, 1u, 256u);

    if (claim_cache) {
        auto claim = std::make_shared<InflightClaimToken>(InflightClaimToken{cache});
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            if (cb.status == MTLCommandBufferStatusCompleted) {
                claim->cache->ready.store(true, std::memory_order_release);
            }
        }];
    }
    return target;
}

ftq_status ftq_metal_encode_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_q8, size_t off_q8,
                                       ptrdiff_t dst_row_stride_bytes,
                                       void *mtl_buf_scales, size_t off_scales,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_q8 || !mtl_buf_scales)
        return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    if ((uint64_t)dst_row_stride_bytes > UINT32_MAX) return FTQ_E_BAD_SHAPE;
    size_t q8_span = 0, sc_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(int8_t), dst_row_stride_bytes, &q8_span) ||
        !ftq_internal::safe_mul_size((size_t)out_rows, sizeof(float), &sc_span))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bq = (__bridge id<MTLBuffer>)mtl_buf_q8;
        id<MTLBuffer> bs = (__bridge id<MTLBuffer>)mtl_buf_scales;
        if (cmd.device != c->device || bq.device != c->device || bs.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_scales & 3u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bq, c->device, off_q8, q8_span, 1u) ||
            !check_mtl_span(bs, c->device, off_scales, sc_span, 4u))
            return FTQ_E_BUFFER_TOO_SMALL;
        if (bq == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_q8, (uint64_t)q8_span,
                                                          (uint64_t)off_scales, (uint64_t)sc_span))
            return FTQ_E_INVALID_ARG;
        ftq_status err = FTQ_OK;
        Buffer params = prepare_i8_row_params_async(c, w, cmd, padded, &err);
        if (!params) return err;
        Encoder e = [cmd computeCommandEncoder];
        if (!e) return FTQ_E_BACKEND;
        uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, (uint32_t)dst_row_stride_bytes};
        [e setComputePipelineState:w->decode_i8_with_params];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
        [e setBuffer:w->lut32 offset:0 atIndex:2];
        [e setBuffer:params offset:0 atIndex:3];
        [e setBuffer:bq offset:off_q8 atIndex:4];
        [e setBuffer:bs offset:off_scales atIndex:5];
        [e setBytes:cfg length:sizeof(cfg) atIndex:6];
        dispatch(e, (w->pc / 16u + 7u) / 8u, w->pr / 16u, 128u);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_decode_f16(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                       void *mtl_cmd_buf,
                                       void *mtl_buf_f16, size_t off_f16,
                                       ptrdiff_t dst_row_stride_bytes,
                                       uint32_t decode_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf || !mtl_buf_f16)
        return FTQ_E_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
    const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
    ftq_status st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), out_cols, out_rows);
    if (st != FTQ_OK) return st;
    const uint64_t stride_elems_64 = (uint64_t)(dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t));
    if (stride_elems_64 > UINT32_MAX) return FTQ_E_BAD_SHAPE;
    const uint32_t stride_elems = (uint32_t)stride_elems_64;
    size_t f16_span = 0;
    if (!compute_2d_span(out_rows, out_cols, sizeof(uint16_t), dst_row_stride_bytes, &f16_span))
        return FTQ_E_BAD_SHAPE;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bf = (__bridge id<MTLBuffer>)mtl_buf_f16;
        if (cmd.device != c->device || bf.device != c->device) return FTQ_E_INVALID_ARG;
        if ((off_f16 & 1u) != 0u) return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bf, c->device, off_f16, f16_span, 2u))
            return FTQ_E_BUFFER_TOO_SMALL;
        if (keep_rot || (!w->inSigns && !w->outSigns)) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_stored];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bf offset:off_f16 atIndex:4];
            [e setBytes:cfg length:sizeof(cfg) atIndex:5];
            dispatch(e, (tiles + 7u) / 8u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        if (w->inSigns && !w->outSigns) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t tiles = w->pc / 16u;
            uint32_t cfg[4] = {tiles, out_rows, out_cols, stride_elems};
            [e setComputePipelineState:w->decode_f16_rot_in];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lut32 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
            [e setBuffer:bf offset:off_f16 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            dispatch(e, w->pc / 128u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        size_t elements = size_t(w->pr) * w->pc;
        Buffer a_T = (elements <= c->device.maxBufferLength / 4u)
                         ? checkout_scratch(c, cmd, elements * 4u)
                         : nil;
        if (!a_T) return FTQ_E_OUT_OF_MEMORY;
        {
            Encoder de = [cmd computeCommandEncoder];
            if (!de) return FTQ_E_BACKEND;
            uint32_t dims[2] = {w->pc / 16u, w->pr};
            if (w->inSigns) {
                [de setComputePipelineState:w->decode_f32_rot_in_T];
                [de setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [de setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [de setBuffer:w->lut32 offset:0 atIndex:2];
                [de setBuffer:w->scales offset:0 atIndex:3];
                [de setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
                [de setBuffer:a_T offset:0 atIndex:5];
                [de setBytes:dims length:sizeof(dims) atIndex:6];
            } else {
                [de setComputePipelineState:w->decode_f32_stored_T];
                [de setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [de setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [de setBuffer:w->lut32 offset:0 atIndex:2];
                [de setBuffer:w->scales offset:0 atIndex:3];
                [de setBuffer:a_T offset:0 atIndex:4];
                [de setBytes:dims length:sizeof(dims) atIndex:5];
            }
            dispatch(de, (dims[0] + 7u) / 8u, w->pr / 16u, 128u);
        }
        Encoder e = [cmd computeCommandEncoder];
        if (!e) return FTQ_E_BACKEND;
        uint32_t cfg[4] = {w->pc, out_rows, out_cols, stride_elems};
        uint32_t pr = w->pr;
        [e setComputePipelineState:c->fwhtColsFromTToF16];
        [e setBuffer:a_T offset:0 atIndex:0];
        [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
        [e setBuffer:bf offset:off_f16 atIndex:2];
        [e setBytes:cfg length:sizeof(cfg) atIndex:3];
        [e setBytes:&pr length:sizeof(pr) atIndex:4];
        dispatch(e, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
        return FTQ_OK;
    }
}

static ftq_status encode_fwht128_batch_impl(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                           void *mtl_buf_data, size_t off_data,
                                           uint32_t batch, uint32_t padded_width,
                                           void *mtl_buf_signs, size_t off_signs,
                                           int pre_sign, size_t elem_bytes, Pipeline pipe) {
    if (!c || !mtl_cmd_buf || !mtl_buf_data)
        return FTQ_E_INVALID_ARG;
    if (batch == 0u || padded_width == 0u || (padded_width & 127u) != 0u)
        return FTQ_E_BAD_SHAPE;
    if (!mtl_buf_signs && off_signs != 0u)
        return FTQ_E_INVALID_ARG;
    size_t total_elems = 0u, data_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)padded_width, &total_elems) ||
        !ftq_internal::safe_mul_size(total_elems, elem_bytes, &data_bytes))
        return FTQ_E_BAD_SHAPE;
    if ((off_data & (elem_bytes - 1u)) != 0u)
        return FTQ_E_BAD_ALIGNMENT;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        id<MTLBuffer> bd = (__bridge id<MTLBuffer>)mtl_buf_data;
        id<MTLBuffer> bs = mtl_buf_signs ? (__bridge id<MTLBuffer>)mtl_buf_signs : nil;
        if (cmd.device != c->device || bd.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (!check_mtl_span(bd, c->device, off_data, data_bytes, elem_bytes))
            return FTQ_E_BUFFER_TOO_SMALL;
        const size_t sign_bytes = (size_t)(padded_width / 8u);
        if (bs) {
            if (bs.device != c->device)
                return FTQ_E_INVALID_ARG;
            if (!check_mtl_span(bs, c->device, off_signs, sign_bytes, 1u))
                return FTQ_E_BUFFER_TOO_SMALL;
            if (bd == bs && ftq_internal::byte_ranges_overlap((uint64_t)off_data, (uint64_t)data_bytes,
                                                              (uint64_t)off_signs, (uint64_t)sign_bytes))
                return FTQ_E_INVALID_ARG;
        }
        Encoder e = [cmd computeCommandEncoder];
        if (!e)
            return FTQ_E_BACKEND;
        uint32_t blocks_per_line = padded_width / 128u;
        uint32_t flags = (pre_sign ? 1u : 0u) | (bs ? 2u : 0u);
        uint32_t cfg[4] = {1u, padded_width, flags, batch};
        [e setComputePipelineState:pipe];
        [e setBuffer:bd offset:off_data atIndex:0];
        [e setBuffer:(bs ? bs : bd) offset:(bs ? off_signs : off_data) atIndex:1];
        [e setBytes:cfg length:sizeof(cfg) atIndex:2];
        [e setBytes:&blocks_per_line length:sizeof(blocks_per_line) atIndex:3];
        if (batch == 1u) {
            dispatch(e, (blocks_per_line + 7u) / 8u, 1u, 256u);
        } else {
            dispatch(e, blocks_per_line, (batch + 7u) / 8u, 256u);
        }
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_E_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(float), c->fwht);
}

ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_metal_ctx *c, void *mtl_cmd_buf,
                                              void *mtl_buf_data, size_t off_data,
                                              uint32_t batch, uint32_t padded_width,
                                              void *mtl_buf_signs, size_t off_signs,
                                              int pre_sign) {
    if (!c) return FTQ_E_INVALID_ARG;
    return encode_fwht128_batch_impl(c, mtl_cmd_buf, mtl_buf_data, off_data, batch, padded_width,
                                     mtl_buf_signs, off_signs, pre_sign, sizeof(uint16_t), c->fwht16);
}

ftq_status ftq_metal_decode_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w, float *dst, uint32_t flags) {
    if (!c || !w || w->owner != c || !dst)
        return FTQ_E_INVALID_ARG;
    if ((flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u)
        return FTQ_E_UNSUPPORTED;
    const bool keep_rot = (flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    const bool padded   = (flags & FTQ_DECODE_PADDED) != 0u;
    if (padded && !keep_rot) return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Buffer a = matrix(c, w);
        if (!a)
            return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        bool ok = (!keep_rot && w->inSigns) ? encode_rot_in_matrix_decode_f32(cmd, w, a)
                                            : encode_stored_matrix_decode_f32(cmd, w, a);
        if (!ok)
            return FTQ_E_BACKEND;
        if (!keep_rot && w->outSigns) {
            Encoder e = [cmd computeCommandEncoder];
            if (!e) return FTQ_E_BACKEND;
            uint32_t pc = w->pc;
            [e setComputePipelineState:c->fwhtColsF32];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
            [e setBytes:&pc length:sizeof(pc) atIndex:2];
            dispatch(e, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
        }
        ftq_status st = finish(cmd);
        if (st != FTQ_OK)
            return st;
        auto *src = static_cast<const float *>(a.contents);
        const uint32_t out_rows = padded ? w->pr : w->fmt.rows;
        const uint32_t out_cols = padded ? w->pc : w->fmt.cols;
        for (uint32_t r = 0; r < out_rows; ++r)
            memcpy(dst + size_t(r) * out_cols, src + size_t(r) * w->pc, size_t(out_cols) * 4);
        return FTQ_OK;
    }
}

ftq_status ftq_metal_dequant_i8(ftq_metal_ctx *c, const ftq_metal_tensor *w, int8_t *dst, float *scales) {
    if (!c || !w || w->owner != c || !dst || !scales)
        return FTQ_E_INVALID_ARG;
    const uint32_t out_rows = w->fmt.rows;
    const uint32_t out_cols = w->fmt.cols;
    @autoreleasepool {
        Buffer q = allocate(c, size_t(out_rows) * out_cols);
        Buffer sc = allocate(c, size_t(out_rows) * sizeof(float));
        if (!q || !sc) return FTQ_E_OUT_OF_MEMORY;
        Command cmd = [c->queue commandBuffer];
        ftq_status st = ftq_metal_encode_dequant_i8(c, w, (__bridge void *)cmd,
                                                    (__bridge void *)q, 0, ptrdiff_t(out_cols),
                                                    (__bridge void *)sc, 0, FTQ_DECODE_DEFAULT);
        if (st != FTQ_OK) return st;
        st = finish(cmd);
        if (st == FTQ_OK) {
            memcpy(dst, q.contents, size_t(out_rows) * out_cols);
            memcpy(scales, sc.contents, size_t(out_rows) * sizeof(float));
        }
        return st;
    }
}

ftq_status ftq_metal_bench_gemv(ftq_metal_ctx *c, const ftq_metal_tensor *w, uint32_t iters, double *out_us,
                                double *out_payload_gbytes_per_sec) {
    if (!c || !w || w->owner != c || !iters || !out_us || !out_payload_gbytes_per_sec)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        const size_t bytes = w->packed_payload_bytes;
        const size_t coldBytes = 768ull << 20;
        const size_t count = std::max<size_t>(2, (coldBytes + bytes - 1) / bytes);
        // Pack small copies together to keep the number of Metal resources bounded.
        size_t perSlab =
            std::max<size_t>(1, std::min<size_t>(64ull << 20, c->device.maxBufferLength) / bytes);
        NSMutableArray<id<MTLBuffer>> *slabs = [NSMutableArray new];
        for (size_t i = 0; i < count; i += perSlab) {
            size_t n = std::min(perSlab, count - i);
            Buffer slab = allocate(c, n * bytes);
            if (!slab)
                return FTQ_E_OUT_OF_MEMORY;
            char *p = static_cast<char *>(slab.contents);
            memcpy(p, static_cast<const char *>(w->payload.contents) + w->payload_offset_bytes, bytes);
            for (size_t filled = 1; filled < n; filled *= 2)
                memcpy(p + filled * bytes, p, std::min(filled, n - filled) * bytes);
            [slabs addObject:slab];
        }
        // Measure the fused GEMV kernel directly in the stored (rotated) weight domain.
        const bool half = w->gemv_f16_fast != nil;
        const size_t elementBytes = half ? sizeof(uint16_t) : sizeof(float);
        Buffer x = allocate(c, w->pc * elementBytes), y = allocate(c, w->pr * elementBytes);
        if (!x || !y) return FTQ_E_OUT_OF_MEMORY;
        if (half) std::fill_n(static_cast<uint16_t *>(x.contents), w->fmt.cols, uint16_t(0x3c00));
        else std::fill_n(static_cast<float *>(x.contents), w->fmt.cols, 1.f);
        double best = std::numeric_limits<double>::infinity();
        uint32_t cfg[2] = {w->pc / 16u, w->pr};
        uint32_t batches = std::max(4u, std::min(iters, 16u));
        // Four cold sweeps give a sustained layer workload in a single command
        // buffer. Cap its encoding size for tiny tensors and continue from the
        // next slot across batches. Reuse always follows a full pool traversal.
        const size_t batchCopies = 4 * std::min<size_t>(count, 1024);
        size_t slot = 0;
        for (uint32_t batch = 0; batch < batches + 2; ++batch) {
            @autoreleasepool {
                Command cmd = [c->queue commandBuffer];
                Encoder e = [cmd computeCommandEncoder];
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:(half ? w->gemv_f16_fast : w->gemv_f32_default)];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:x offset:0 atIndex:4];
                [e setBuffer:y offset:0 atIndex:5];
                if (!half) {
                    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                    [e setBuffer:w->lut32 offset:0 atIndex:7];
                }
                const unsigned bench_threads = half ? 512u : 256u;
                for (size_t i = 0; i < batchCopies; ++i) {
                    [e setBuffer:slabs[slot / perSlab] offset:(slot % perSlab)*bytes atIndex:0];
                    if (++slot == count) slot = 0;
                    [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1)
                      threadsPerThreadgroup:MTLSizeMake(bench_threads, 1, 1)];
                }
                [e endEncoding];
                ftq_status st = finish(cmd);
                if (st != FTQ_OK) return st;
                if (batch >= 2) {
                    double us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / batchCopies;
                    if (!(us > 0) || !std::isfinite(us)) return FTQ_E_BACKEND;
                    best = std::min(best, us);
                }
            }
        }
        *out_us = best;
        *out_payload_gbytes_per_sec = double(bytes) / (best * 1000.0);
        return FTQ_OK;
    }
}
