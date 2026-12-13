// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// FTQ Apple Metal backend. The shader is embedded so clients need no bundle resources.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#include "ftq/ftq_metal.h"
#include "ftq_internal.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

@interface FTQCmdScratchBatch : NSObject {
@public
    std::vector<id<MTLBuffer>> bufs;
    id<MTLComputeCommandEncoder> borrowedEnc;
    bool borrowedConcurrent;
}
@end
@implementation FTQCmdScratchBatch
@end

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

struct MetalMoeSlot {
    uint64_t payload_off_words;
    uint64_t scales_off_elems;
    uint64_t row_rates_off_elems;
    uint64_t lut_off_elems;
    uint64_t lut_half2_off_elems;
    uint64_t signs_in_off_bytes;
    uint64_t signs_out_off_bytes;
    uint32_t pr;
    uint32_t pc;
    uint32_t flags;
    uint32_t lut_shift;
    uint32_t lut_mask;
    uint16_t nc;
    uint16_t fine_bits;
    uint8_t  is_var;
    uint8_t  valid;
    uint16_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(MetalMoeSlot) == 88);

struct MetalMoeTile {
    uint32_t slot;
    uint32_t pos_start;
    uint32_t m_len;
    uint32_t pad;
};
static_assert(sizeof(MetalMoeTile) == 16);

struct MetalMoeArgs {
    uint32_t n_pairs;
    uint32_t top_k;
    uint32_t n_x_slots;
    uint32_t n_slots;
    uint32_t n_logical_experts;
    uint32_t valid_rows;
    uint32_t valid_cols;
    uint32_t flags;
    uint64_t ids_slot_s;
    uint64_t ids_tok_s;
    uint64_t x_slot_s;
    uint64_t x_tok_s;
    uint64_t y_slot_s;
    uint64_t y_tok_s;
    uint32_t x_is_rot_buf;
    uint32_t y_is_rot_buf;
    uint32_t pc_max;
    uint32_t pr_max;
    uint32_t max_m_tiles;
    uint32_t pad2;
};
static_assert(sizeof(MetalMoeArgs) == 104);

constexpr char shader_common[] = R"FTQ(
#include <metal_stdlib>
using namespace metal;
constant ushort static_nc [[function_constant(0)]];
constant ushort static_fine_bits [[function_constant(1)]];
constant bool variable_rate [[function_constant(2)]];
struct TileRowRate { ulong word_offset; float fine_delta; ushort nc, fine_bits; };
struct I8RowParam { float dst_scale; float rscale; float inv; uint is_grid; };
struct MetalMoeSlot {
    ulong payload_off_words;
    ulong scales_off_elems;
    ulong row_rates_off_elems;
    ulong lut_off_elems;
    ulong lut_half2_off_elems;
    ulong signs_in_off_bytes;
    ulong signs_out_off_bytes;
    uint  pr;
    uint  pc;
    uint  flags;
    uint  lut_shift;
    uint  lut_mask;
    ushort nc;
    ushort fine_bits;
    uchar is_var;
    uchar valid;
    ushort pad0;
    uint  pad1;
};
struct MetalMoeTile {
    uint slot;
    uint pos_start;
    uint m_len;
    uint pad;
};
struct MetalMoeArgs {
    uint  n_pairs;
    uint  top_k;
    uint  n_x_slots;
    uint  n_slots;
    uint  n_logical_experts;
    uint  valid_rows;
    uint  valid_cols;
    uint  flags;
    ulong ids_slot_s;
    ulong ids_tok_s;
    ulong x_slot_s;
    ulong x_tok_s;
    ulong y_slot_s;
    ulong y_tok_s;
    uint  x_is_rot_buf;
    uint  y_is_rot_buf;
    uint  pc_max;
    uint  pr_max;
    uint  max_m_tiles;
    uint  pad2;
};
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

// Row r owns ring bits [r*nc, (r+1)*nc) of a 16*nc-bit tile ring. Since ((8r+p+1)*nc)>>3 == r*nc + (((p+1)*nc)>>3),
// all 8 states of a row live in one (16 + nc)-bit window starting at bit r*nc - 16, at lane-independent offsets.
struct RingRowPlan {
    uchar w0_idx, w1_idx, w2_idx, shift;
};

inline RingRowPlan make_ring_row_plan(uint r, uint nc) {
    RingRowPlan p{};
    uint words = nc >> 1;
    uint ring_bits = 16u * nc;
    uint start = r * nc + ring_bits - 16u;
    if (start >= ring_bits) start -= ring_bits;
    uint w0 = start >> 5;
    uint w1 = w0 + 1u; if (w1 >= words) w1 -= words;
    uint w2 = w1 + 1u; if (w2 >= words) w2 -= words;
    p.w0_idx = uchar(w0);
    p.w1_idx = uchar(w1);
    p.w2_idx = uchar(w2);
    p.shift = uchar(start & 31u);
    return p;
}

// Extract window bits [s, s + 16) counted from the MSB of hi:lo (s <= 48).
inline uint window_extract16(uint hi, uint lo, uint s) {
    if (s <= 16u) return (hi >> (16u - s)) & 0xFFFFu;
    if (s >= 32u) return (lo >> (48u - s)) & 0xFFFFu;
    return ((hi << (s - 16u)) | (lo >> (48u - s))) & 0xFFFFu;
}

inline void ring_window_states(uint w0, uint w1, uint w2, uint b, uint nc, thread uint st[8]) {
    // Shift-safe funnel: (w >> 1) >> (31 - b) is 0 when b == 0.
    uint hi = (w0 << b) | ((w1 >> 1u) >> (31u - b));
    uint lo = (w1 << b) | ((w2 >> 1u) >> (31u - b));
    #pragma unroll
    for (uint p = 0; p < 8u; ++p) st[p] = window_extract16(hi, lo, ((p + 1u) * nc) >> 3);
}

inline void load_tile_row_states_planned(device const uint *tile, uint r, uint half_base, uint prev_lane, uint nc,
                                         thread const RingRowPlan &rp, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc < 32u) {
        uint words = nc >> 1;
        uint my_w0 = (r < words) ? tile[r] : 0u;
        uint w0 = simd_shuffle(my_w0, half_base | uint(rp.w0_idx));
        uint w1 = simd_shuffle(my_w0, half_base | uint(rp.w1_idx));
        uint w2 = simd_shuffle(my_w0, half_base | uint(rp.w2_idx));
        ring_window_states(w0, w1, w2, rp.shift, nc, st);
    } else if (nc <= 48u) {
        ring_window_states(tile[rp.w0_idx], tile[rp.w1_idx], tile[rp.w2_idx], rp.shift, nc, st);
    } else {
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = ring_state(tile, r, p, nc);
    }
}

inline void decode_tile_to_half_sm(device const uint *tile, uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, float delta,
                                   thread const RingRowPlan &rp, threadgroup const uint *lut_tg,
                                   uint lshift, uint lmask, threadgroup uint *w_tg_u32) {
    uint st[8];
    load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    device const uint *plane = tile + nc / 2u;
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
    uint outw[8];
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        uint v_packed = lut_tg[(h >> lshift) & lmask] ^ (h & 0x80008000u);
        if (fb) {
            float2 v = float2(as_type<half2>(v_packed));
            uint2 u(0u);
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
            outw[p] = as_type<uint>(half2(v));
        } else {
            outw[p] = v_packed;
        }
    }
    // Two 16 B stores per lane (w_tg_u32 is 16 B aligned) instead of eight 4 B stores at a 64 B row stride.
    threadgroup uint4 *w4 = (threadgroup uint4 *)w_tg_u32;
    w4[0] = uint4(outw[0], outw[1], outw[2], outw[3]);
    w4[1] = uint4(outw[4], outw[5], outw[6], outw[7]);
}
)FTQ";

constexpr char shader_main[] = R"FTQ(
#include <metal_simdgroup_matrix>

inline void load_tile_row_states(device const uint *tile, uint r, uint prev_lane, uint nc, thread uint st[8]) {
    if (nc == 32u) {
        uint curr = tile[r];
        uint prev = simd_shuffle(curr, prev_lane);
        #pragma unroll
        for (uint p = 0; p < 8u; ++p) st[p] = state32(curr, prev, p);
    } else if (nc <= 48u) {
        RingRowPlan rp = make_ring_row_plan(r, nc);
        load_tile_row_states_planned(tile, r, prev_lane & 16u, prev_lane, nc, rp, st);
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
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r-1) & 15);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    float coarse = 0, lo = 0, hi = 0;
    for (uint k = 2*sg + lane/16; k < tiles_per_row; k += 32) {
        device const uint *tile = base + ulong(k)*stride_words;
        device const uint *plane = tile + nc/2;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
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

inline void decode_row_pairs_from_words_dyn_tg(threadgroup const float2 *lut,
                                                   uint shift, uint mask,
                                                   thread const uint st[8],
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
        float2 v = as_type<float2>(as_type<uint2>(lut[(h >> shift) & mask]) ^ signs);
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

inline void decode_row_pairs_from_words_tg(threadgroup const float2 *lut, thread const uint st[8],
                                           device const uint *plane, uint r, uint fb, float delta,
                                           thread float2 pairs[8]) {
    decode_row_pairs_from_words_dyn_tg(lut, lut_shift, lut_mask, st, plane, r, fb, delta, pairs);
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
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    float total = 0.0f;
    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 16u) {
        device const uint *tile = payload + row.word_offset + ulong(k) * stride_words;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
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

// M=1 GEMV row accumulators. Within a tile row, fine_delta and the code bias are constant, so
//   sum_k (coarse + fine_delta * (u - bias)) * x == sum_k coarse * x + fine_delta * sum_k (u * x - bias * x).
// Compile-time fb == 1 / fb == 3 use this factored form: the tile's coarse dot and raw fine-code dots carry no
// per-pair bias subtract, fine_delta multiply or multi-plane shift/OR assembly; the bias is folded once per tile
// (bounded cancellation, FP32 error stays ~1e-7) and fine_delta once per K chain in gemv_row_acc_finish. 1-bit
// planes accumulate the signed dot sum (2 * u1 - 1) * x, which needs no x sum. Other rates keep the fused per-pair
// FMA, which measured faster on M5 Ultra (factored fb 2 / 4 / 6 were 0.5-3% slower: no ALU win, more live state).
struct GemvRowAcc {
    float c;   // coarse dot (plus the fused fine term on non-factored rates)
    float f;   // factored centered fine-code dot (fine_delta not applied)
};

inline GemvRowAcc gemv_row_acc_zero() {
    GemvRowAcc a;
    a.c = 0.0f;
    a.f = 0.0f;
    return a;
}

inline bool gemv_fine_factored(uint fb, bool fb_static) {
    return fb_static && (fb == 1u || fb == 3u);
}

inline float gemv_row_acc_finish(thread const GemvRowAcc &a, uint fb, bool fb_static, float fine_delta) {
    return gemv_fine_factored(fb, fb_static) ? fma(fine_delta, a.f, a.c) : a.c;
}

inline float2 signed_bit_pair(uint m, float2 xp) {
    return select(-xp, xp, bool2((m & 1u) != 0u, (m & 2u) != 0u));
}

// Accumulates one 16-col tile of row r into a (xv = the tile's 16 x values). fb_static marks a compile-time fine
// rate (variable-rate rows use the fused generic path).
template <typename LutPtr>
inline void eval_tile_row_acc_f32(device const uint *tile, LutPtr lut2,
                                  uint r, uint half_base, uint prev_lane,
                                  uint nc, uint fb, bool fb_static, float fine_delta,
                                  thread const RingRowPlan &rp,
                                  uint lshift, uint lmask,
                                  thread const float4 *xv, thread GemvRowAcc &a) {
    uint st[8];
    load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb) {
        device const uint *plane = tile + (nc >> 1);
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
    }
    bool factored = gemv_fine_factored(fb, fb_static);
    float bias = fb ? float((1u << fb) - 1u) * 0.5f : 0.0f;
    // hf: fb == 3 2-bit plane dot; hs: 1-bit plane signed dot.
    float2 hc(0.0f), hf(0.0f), hs(0.0f);
    #pragma unroll
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * 0x61C88647u;
        float2 w = float2(as_type<half2>(lut2[(h >> lshift) & lmask] ^ (h & 0x80008000u)));
        float2 xp = (p & 1u) ? xv[p >> 1].zw : xv[p >> 1].xy;
        if (factored && fb == 1u) {
            hs += signed_bit_pair(f1_m >> (2u * p), xp);
        } else if (fb && !factored) {
            uint2 u(0u);
            if (fb & 4u) {
                uint b = (p < 4u ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uint2(b, b >> 4u) & 15u;
            }
            if (fb & 2u) {
                uint w2 = f2_w >> (4u * p);
                u |= (uint2(w2, w2 >> 2u) & 3u) << (fb & 4u);
            }
            if (fb & 1u) {
                uint m = f1_m >> (2u * p);
                u |= (uint2(m, m >> 1u) & 1u) << (fb & 6u);
            }
            w = fma(float2(u) - bias, fine_delta, w);
        }
        hc = fma(w, xp, hc);
    }
    a.c += hc.x + hc.y;
    if (factored) {
        if (fb == 1u) {
            a.f = fma(0.5f, hs.x + hs.y, a.f);
        } else {
            // fb == 3 measured faster with its plane dots in a second pass (fb == 1 inside the coarse pass).
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                float2 xp = (p & 1u) ? xv[p >> 1].zw : xv[p >> 1].xy;
                uint w2 = f2_w >> (4u * p);
                hf = fma(float2(uint2(w2, w2 >> 2u) & 3u), xp, hf);
                hs += signed_bit_pair(f1_m >> (2u * p), xp);
            }
            float4 xs4 = (xv[0] + xv[1]) + (xv[2] + xv[3]);
            float xs = (xs4.x + xs4.y) + (xs4.z + xs4.w);
            a.f += fma(-1.5f, xs, hf.x + hf.y) + 2.0f * (hs.x + hs.y);
        }
    }
}

template <typename LutPtr, typename XPtr>
inline void eval_tile_row_xptr_acc(device const uint *tile, LutPtr lut2,
                                   uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, bool fb_static, float fine_delta,
                                   thread const RingRowPlan &rp,
                                   uint lshift, uint lmask,
                                   XPtr xp, thread GemvRowAcc &a) {
    float4 xv[4] = {xp[0], xp[1], xp[2], xp[3]};
    eval_tile_row_acc_f32(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta, rp, lshift, lmask, xv, a);
}

template <typename LutPtr>
inline void eval_tile_row_xvec_acc(device const uint *tile, LutPtr lut2,
                                   uint r, uint half_base, uint prev_lane,
                                   uint nc, uint fb, bool fb_static, float fine_delta,
                                   thread const RingRowPlan &rp,
                                   uint lshift, uint lmask,
                                   device const float *x_src, uint c0, uint x_limit, thread GemvRowAcc &a) {
    float4 xv[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint base = c0 + 4u * j;
        xv[j] = float4((base + 0u < x_limit) ? x_src[base + 0u] : 0.0f,
                       (base + 1u < x_limit) ? x_src[base + 1u] : 0.0f,
                       (base + 2u < x_limit) ? x_src[base + 2u] : 0.0f,
                       (base + 3u < x_limit) ? x_src[base + 3u] : 0.0f);
    }
    eval_tile_row_acc_f32(tile, lut2, r, half_base, prev_lane, nc, fb, fb_static, fine_delta, rp, lshift, lmask, xv, a);
}

// Fast overflow-safe F32 GEMV: 1 tile-row/TG, NSG = 4..16 SGs split K (host sizes NSG so each half-SG walks a short
// K chain, hiding DRAM latency), 4 KB half2 LUT, factored coarse + fine accumulation (GemvRowAcc).
template <typename LutPtr>
inline void gemv_f32_opt_body(device const uint *payload, device const TileRowRate *tile_row_rates, LutPtr lut2,
                              device const float *stored_row_scales, device const float4 *x, device float *y,
                              constant uint2 &cfg, threadgroup float (*partial)[16],
                              uint group, uint sg, uint lane, uint nsg) {
    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    uint total_nr = (cfg.y + 15u) / 16u;
    if (group >= total_nr) return;

    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc;
    uint fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    GemvRowAcc ra = gemv_row_acc_zero();
    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 2u * nsg) {
        device const uint *tile = payload + row.word_offset + ulong(k) * stride_words;
        eval_tile_row_xptr_acc(tile, lut2, r, half_base, prev_lane, nc, fb, !variable_rate, row.fine_delta,
                               rp, lut_shift, lut_mask, x + 4u * k, ra);
    }
    float acc = gemv_row_acc_finish(ra, fb, !variable_rate, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (lane < 16u) partial[sg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            for (uint i = 0u; i < nsg; ++i) sum += partial[i][r];
            y[outRow] = sum * stored_row_scales[outRow];
        }
    }
}

kernel void gemv_f32_opt(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                         device const uint4 *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                         device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                         constant uint2 &cfg [[buffer(6)]],
                         uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 32u * nsg) table[i] = lut_half2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gemv_f32_opt_body(payload, tile_row_rates, (threadgroup const uint *)table, stored_row_scales, x, y, cfg, partial,
                      group, sg, lane, nsg);
}

// Same GEMV reading the half2 LUT through the constant address space (no 4 KB threadgroup copy or startup barrier).
// Host selects it for static-rate tensors with fine_bits <= 1, where it measured faster on M5 Ultra; with more fine
// bits the threadgroup LUT stays faster.
kernel void gemv_f32_opt_const_lut(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                   constant uint *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                   device const float4 *x [[buffer(4)]], device float *y [[buffer(5)]],
                                   constant uint2 &cfg [[buffer(6)]],
                                   uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[16][16];
    gemv_f32_opt_body(payload, tile_row_rates, lut_half2, stored_row_scales, x, y, cfg, partial, group, sg, lane, nsg);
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
    float4 av = abs(v);
    float bmax = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
    bool extreme = (bmax > 1e34f);
    if (extreme) v *= 0.00390625f;
    for (ushort h = 1; h < 32; h <<= 1) {
        float4 other = simd_shuffle_xor(v, h);
        v = (lane & h) ? other - v : v + other;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw);
    return v * (extreme ? (256.0f * 0.08838834764831844f) : 0.08838834764831844f);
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

// Fused FWHT128_in + F32 GEMV: 1 tile-row/TG, NSG = 4..16 SGs; each chunk rotates NSG 128-col blocks into X_sm
// (one block per SG) and then all half-SGs consume the chunk's NSG*8 tiles.
kernel void gemv_f32_opt_rot_in(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                                device const uint4 *lut_half2 [[buffer(2)]], device const float *stored_row_scales [[buffer(3)]],
                                device const float *x [[buffer(4)]], device const uchar *in_signs [[buffer(5)]],
                                device float *y [[buffer(6)]], constant uint4 &cfg [[buffer(7)]],
                                threadgroup float4 *x_sm4 [[threadgroup(0)]],
                                uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    // cfg = {k_tiles, out_rows_lim, valid_cols, pc}; x_sm4 holds NSG rotated 128-col blocks (host-sized).
    uint total_nr = (cfg.y + 15u) / 16u;
    if (group >= total_nr) return;

    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    threadgroup float *x_sm = (threadgroup float *)x_sm4;
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 32u * nsg) table[i] = lut_half2[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *lut2 = (threadgroup const uint *)table;

    uint r = lane & 15u;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    TileRowRate row = tile_row_rates[group];
    uint nc = variable_rate ? row.nc : static_nc;
    uint fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    device const uint *tile_base = payload + row.word_offset;
    GemvRowAcc ra = gemv_row_acc_zero();
    for (uint b0 = 0u, n_blocks = cfg.w >> 7; b0 < n_blocks; b0 += nsg) {
        uint bx = b0 + sg;
        if (bx < n_blocks) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < cfg.z) ? x[i] : 0.0f;
            }
            v = fwht128_step_f32(v * load_fwht128_signs(in_signs, blk_off, lane), lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                x_sm[sg * 128u + lane + 32u * j] = v[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_base = b0 * 8u;
        uint k_end = min(k_base + 8u * nsg, cfg.x);
        for (uint k = k_base + 2u * sg + (lane >> 4); k < k_end; k += 2u * nsg) {
            device const uint *tile = tile_base + ulong(k) * stride_words;
            eval_tile_row_xptr_acc(tile, lut2, r, half_base, prev_lane, nc, fb, !variable_rate, row.fine_delta,
                                   rp, lut_shift, lut_mask, (threadgroup const float4 *)(x_sm + (k - k_base) * 16u), ra);
        }
        if (b0 + nsg < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float acc = gemv_row_acc_finish(ra, fb, !variable_rate, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (lane < 16u) partial[sg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group + r;
        if (outRow < cfg.y) {
            float sum = 0.0f;
            for (uint i = 0u; i < nsg; ++i) sum += partial[i][r];
            y[outRow] = sum * stored_row_scales[outRow];
        }
    }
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

// Batched strided input pad + preSign + FWHT128 for GEMM_F32 (batch >= 2).
kernel void f32_strided_pad_fwht_batch(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                       device const uchar *signs [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                       constant ulong &ld_src [[buffer(4)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, pad}
    uint bx = group.x;
    uint b  = group.y * 8u + sg;
    if (bx >= (cfg.y >> 7) || b >= cfg.z) return;
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    device const float *srow = src + ulong(b) * ld_src;
    device float *drow = dst + ulong(b) * cfg.y;
    float4 v, sign = load_fwht128_signs(signs, blk_off, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < cfg.x) ? srow[i] : 0.0f;
    }
    v = fwht128_step_f32(v * sign, lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) drow[index + 32u * j] = v[j];
}

// Batched postSign FWHT128 + crop to strided FP32 output for GEMM_F32.
kernel void fwht128_batch_f32_crop_strided(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                           device const uchar *signs [[buffer(2)]], constant uint4 &cfg [[buffer(3)]],
                                           constant ulong &ld_dst [[buffer(4)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_rows, pr, batch, pad}
    uint bx = group.x;
    uint b  = group.y * 8u + sg;
    if (bx >= (cfg.y >> 7) || b >= cfg.z) return;
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    device const float *srow = src + ulong(b) * cfg.y;
    device float *drow = dst + ulong(b) * ld_dst;
    float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
    float4 sign = load_fwht128_signs(signs, blk_off, lane);
    v = fwht128_step_f32(v, lane) * sign;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        if (i < cfg.x) drow[i] = v[j];
    }
}

// 2D strided FP32 copy helper for overlapping src/dst in GEMM_F32.
kernel void f32_copy_2d(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                        constant uint2 &dims [[buffer(2)]], constant ulong2 &strides [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    // dims = {cols, rows}, strides = {ld_src, ld_dst}
    if (gid.x < dims.x && gid.y < dims.y) {
        dst[ulong(gid.y) * strides.y + gid.x] = src[ulong(gid.y) * strides.x + gid.x];
    }
}

template<uint M_CAP>
inline void gemm_f32_batch_impl(device const uint *tile_base, device const float *stored_row_scales,
                                device const float *x, device float *y, device const float2 *lut32,
                                constant uint4 &cfg, constant ulong2 &strides,
                                uint r, uint half_base, uint nc, uint fb, uint stride_words,
                                uint prev_lane, thread const RingRowPlan &rp, float row_delta,
                                uint m_base, uint m_cnt, uint sg, uint lane, uint2 group,
                                threadgroup float2 *lut_tg, threadgroup float (*partial)[8][16]) {
    (void)lut32;
    const uint lim = (M_CAP > 0u) ? M_CAP : m_cnt;
    float acc[M_CAP > 0u ? M_CAP : 8u];
    for (uint m = 0u; m < lim; ++m) acc[m] = 0.0f;
    ulong ld_x = strides.x, ld_y = strides.y;

    for (uint k = 2u * sg + (lane >> 4); k < cfg.x; k += 16u) {
        device const uint *tile = tile_base + ulong(k) * stride_words;
        uint st[8];
        load_tile_row_states_planned(tile, r, half_base, prev_lane, nc, rp, st);
        float2 pairs[8];
        decode_row_pairs_from_words_tg(lut_tg, st, tile + nc / 2u, r, fb, row_delta, pairs);

        uint c_idx = k * 16u + r;
        float xm[M_CAP > 0u ? M_CAP : 8u];
        for (uint m = 0u; m < lim; ++m) {
            xm[m] = (c_idx < cfg.y) ? x[ulong(m_base + m) * ld_x + c_idx] : 0.0f;
        }
        for (uint m = 0u; m < lim; ++m) {
            float s = 0.0f;
            float xv = xm[m];
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                float x0 = simd_shuffle(xv, half_base | (2u * p));
                float x1 = simd_shuffle(xv, half_base | (2u * p + 1u));
                s += x0 * pairs[p].x + x1 * pairs[p].y;
            }
            acc[m] += s;
        }
    }
    for (uint m = 0u; m < lim; ++m) {
        acc[m] += simd_shuffle_xor(acc[m], 16u);
        if (lane < 16u) partial[sg][m][r] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        uint outRow = 16u * group.x + r;
        if (outRow < cfg.z) {
            float rs = stored_row_scales[outRow];
            for (uint m = 0u; m < lim; ++m) {
                float sum = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) sum += partial[i][m][r];
                y[ulong(m_base + m) * ld_y + outRow] = sum * rs;
            }
        }
    }
}

// Fused pure-FP32 batched dense GEMM kernel (16 output rows x up to 8 batch vectors per TG).
kernel void gemm_f32_batch8(device const uint *payload [[buffer(0)]], device const TileRowRate *tile_row_rates [[buffer(1)]],
                            device const float *stored_row_scales [[buffer(2)]],
                            device const float *x [[buffer(3)]], device float *y [[buffer(4)]],
                            device const float2 *lut32 [[buffer(5)]],
                            constant uint4 &cfg [[buffer(6)]], constant ulong2 &strides [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {tiles, valid_cols, out_rows_limit, batch}; strides = {ld_x_elems, ld_y_elems}
    threadgroup float2 lut_tg[1024];
    threadgroup float partial[8][8][16];
    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask; i += 256u) lut_tg[i] = lut32[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = lane & 15u;
    uint half_base = lane & 16u;
    TileRowRate row = tile_row_rates[group.x];
    uint nc = variable_rate ? row.nc : static_nc, fb = variable_rate ? row.fine_bits : static_fine_bits;
    uint stride_words = nc / 2u + 8u * fb;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    uint m_base = group.y * 8u;
    uint m_cnt  = min(8u, cfg.w - m_base);
    device const uint *tile_base = payload + row.word_offset;
    if (m_cnt == 8u) {
        gemm_f32_batch_impl<8u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 8u, sg, lane, group, lut_tg, partial);
    } else if (m_cnt == 4u) {
        gemm_f32_batch_impl<4u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 4u, sg, lane, group, lut_tg, partial);
    } else if (m_cnt == 2u) {
        gemm_f32_batch_impl<2u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, 2u, sg, lane, group, lut_tg, partial);
    } else {
        gemm_f32_batch_impl<0u>(tile_base, stored_row_scales, x, y, lut32, cfg, strides,
                                r, half_base, nc, fb, stride_words, prev_lane, rp, row.fine_delta,
                                m_base, m_cnt, sg, lane, group, lut_tg, partial);
    }
}

// Unrotated variant of prep_scaled_f16_row for pc <= 4096: a single DRAM pass keeps the row (<= 8 float4 per
// thread) in registers between the max-abs reduction and the scaled half4 store, with no threadgroup row buffer.
inline void prep_scaled_f16_row_norot(device const float *srow, device half *drow, device float *dst_scale,
                                      uint valid_cols, uint pc, uint sg, uint lane, threadgroup float *sg_max) {
    uint tid = 32u * sg + lane;
    float lmax = 0.0f;
    float4 vals[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        float4 v(0.0f);
        if (c0 < pc) {
            v = float4((c0 + 0u < valid_cols) ? srow[c0 + 0u] : 0.0f,
                       (c0 + 1u < valid_cols) ? srow[c0 + 1u] : 0.0f,
                       (c0 + 2u < valid_cols) ? srow[c0 + 2u] : 0.0f,
                       (c0 + 3u < valid_cols) ? srow[c0 + 3u] : 0.0f);
        }
        vals[j] = v;
        lmax = max(lmax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float scale = (rmax > 0.0f && isfinite(rmax)) ? (rmax / 256.0f) : 1.0f;
    float inv   = (rmax > 0.0f && isfinite(rmax)) ? (256.0f / rmax) : 0.0f;
    if (tid == 0u) *dst_scale = scale;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint c0 = 4u * (tid + 128u * j);
        if (c0 < pc) *(device half4 *)(drow + c0) = half4(vals[j] * inv);
    }
}

// Convert strided [batch, valid_cols] float (with optional FWHT128_in) to scaled half [batch, pc] + float x_scale[batch].
inline void prep_scaled_f16_row(device const float *srow, device half *drow, device float *dst_scale,
                                device const uchar *signs, uint valid_cols, uint pc, bool rot_in,
                                uint sg, uint lane, threadgroup float *row_buf, threadgroup float *sg_max) {
    uint tid = 32u * sg + lane;
    uint n_blocks = pc >> 7;
    float lmax = 0.0f;

    if (pc <= 4096u) {
        if (rot_in) {
            for (uint bx = sg; bx < n_blocks; bx += 4u) {
                uint blk_off = bx * 128u;
                uint index = blk_off + lane;
                float4 v;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint i = index + 32u * j;
                    v[j] = (i < valid_cols) ? srow[i] : 0.0f;
                }
                v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane);
                lmax = max(lmax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    row_buf[index + 32u * j] = v[j];
                }
            }
        } else {
            for (uint i = tid; i < pc; i += 128u) {
                float val = (i < valid_cols) ? srow[i] : 0.0f;
                lmax = max(lmax, fabs(val));
                row_buf[i] = val;
            }
        }
        float sm = simd_max(lmax);
        if (lane == 0u) sg_max[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
        float scale = (rmax > 0.0f && isfinite(rmax)) ? (rmax / 256.0f) : 1.0f;
        float inv   = (rmax > 0.0f && isfinite(rmax)) ? (256.0f / rmax) : 0.0f;
        if (tid == 0u) *dst_scale = scale;
        for (uint idx = tid; idx < (pc >> 2); idx += 128u) {
            uint c0 = 4u * idx;
            float4 vf(row_buf[c0], row_buf[c0 + 1u], row_buf[c0 + 2u], row_buf[c0 + 3u]);
            *(device half4 *)(drow + c0) = half4(vf * inv);
        }
        return;
    }

    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane);
            lmax = max(lmax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        }
    } else {
        for (uint i = tid; i < pc; i += 128u) {
            float val = (i < valid_cols) ? srow[i] : 0.0f;
            lmax = max(lmax, fabs(val));
        }
    }
    float sm = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    float scale = (rmax > 0.0f && isfinite(rmax)) ? (rmax / 256.0f) : 1.0f;
    float inv   = (rmax > 0.0f && isfinite(rmax)) ? (256.0f / rmax) : 0.0f;
    if (tid == 0u) *dst_scale = scale;
    if (rot_in) {
        for (uint bx = sg; bx < n_blocks; bx += 4u) {
            uint blk_off = bx * 128u;
            uint index = blk_off + lane;
            float4 v;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint i = index + 32u * j;
                v[j] = (i < valid_cols) ? srow[i] : 0.0f;
            }
            v = fwht128_step_f32(v * load_fwht128_signs(signs, blk_off, lane), lane) * inv;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                drow[index + 32u * j] = half(v[j]);
            }
        }
    } else {
        for (uint i = tid; i < pc; i += 128u) {
            float val = (i < valid_cols) ? srow[i] : 0.0f;
            drow[i] = half(val * inv);
        }
    }
}

// Convert strided [batch, valid_cols] float (with optional FWHT128_in) to scaled half [batch, pc] + float x_scale[batch].
// Dispatched with 1 TG (128 threads) per batch row.
kernel void f32_strided_pad_fwht_scale_f16_batch(device const float *src [[buffer(0)]],
                                                 device half *dst_f16 [[buffer(1)]],
                                                 device float *dst_scales [[buffer(2)]],
                                                 device const uchar *signs [[buffer(3)]],
                                                 constant uint4 &cfg [[buffer(4)]],
                                                 constant ulong &ld_src [[buffer(5)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, rot_in_flag}
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup float row_buf[4096];
    threadgroup float sg_max[4];
    prep_scaled_f16_row(src + ulong(b) * ld_src, dst_f16 + ulong(b) * cfg.y, &dst_scales[b],
                        signs, cfg.x, cfg.y, cfg.w != 0u, sg, lane, row_buf, sg_max);
}

// Unrotated pc <= 4096 variant of f32_strided_pad_fwht_scale_f16_batch (1 TG of 128 threads per batch row).
kernel void f32_strided_pad_scale_f16_batch(device const float *src [[buffer(0)]],
                                            device half *dst_f16 [[buffer(1)]],
                                            device float *dst_scales [[buffer(2)]],
                                            constant uint4 &cfg [[buffer(4)]],
                                            constant ulong &ld_src [[buffer(5)]],
                                            uint group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {valid_cols, pc, batch, unused}
    uint b = group;
    if (b >= cfg.z) return;
    threadgroup float sg_max[4];
    prep_scaled_f16_row_norot(src + ulong(b) * ld_src, dst_f16 + ulong(b) * cfg.y, &dst_scales[b],
                              cfg.x, cfg.y, sg, lane, sg_max);
}

// Simdgroup MMA dense GEMM kernel: 128 threads (4 SGs), TM=32 x TN=64 x TK=32.
kernel void gemm_f16_mma(device const uint *payload [[buffer(0)]],
                         device const TileRowRate *tile_row_rates [[buffer(1)]],
                         device const uint4 *lut_half2 [[buffer(2)]],
                         device const float *stored_row_scales [[buffer(3)]],
                         device const half *x_f16 [[buffer(4)]],
                         device const float *x_scales [[buffer(5)]],
                         device float *y [[buffer(6)]],
                         constant uint4 &cfg [[buffer(7)]],
                         constant uint2 &dims_pad [[buffer(8)]],
                         constant ulong &ld_y [[buffer(9)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {k_tiles, pr_valid_rows_for_write, batch, unused}, dims_pad = {pc, pr}
    threadgroup uchar smem[12288];
    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm = (threadgroup half *)(smem + 4096u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 4096u + 5120u);

    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 128u) {
        lut_tg4[i] = lut_half2[i];
    }

    uint m_base = group.y * 32u;
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        nc = variable_rate ? row.nc : static_nc;
        fb = variable_rate ? row.fine_bits : static_fine_bits;
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    threadgroup uint *w_tg_u32 = (threadgroup uint *)(W_sm + (16u * sg + r) * 40u + half_id * 16u);

    for (uint k0 = 0u; k0 < k_tiles; k0 += 2u) {
        if (k0 > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint k = k0 + half_id;
        if (valid_tr && k < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg_u32);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg_u32[p] = 0u;
        }

        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = tid + it * 128u;
            uint xm = idx >> 3u;
            uint xk = (idx & 7u) * 4u;
            uint mg = m_base + xm;
            uint kg = k0 * 16u + xk;
            half4 hv = (mg < cfg.z && kg < pc)
                           ? *(device const half4 *)(x_f16 + ulong(mg) * pc + kg)
                           : half4(0.0h);
            *(threadgroup half4 *)(X_sm + xm * 40u + xk) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], b[4];
            simdgroup_load(a[0], X_sm + (16u * sg_m + 0u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(a[1], X_sm + (16u * sg_m + 8u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(b[0], W_sm + (32u * sg_n + 0u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_sm + (32u * sg_n + 8u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[2], W_sm + (32u * sg_n + 16u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[3], W_sm + (32u * sg_n + 24u) * 40u + kk, 40u, ulong2(0, 0), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni],
                            C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint mg = m_base + m;
        uint ng = n_base + n;
        if (mg < cfg.z && ng < cfg.y) {
            y[ulong(mg) * ld_y + ng] = C_sm[idx] * stored_row_scales[ng] * x_scales[mg];
        }
    }
}

inline int moe_resolve_slot(int32_t raw_id, device const int32_t *expert_to_slot,
                            constant MetalMoeArgs &ma, device const MetalMoeSlot *slots) {
    int32_t slot = raw_id;
    if (ma.n_logical_experts > 0u) {
        if (raw_id < 0 || uint(raw_id) >= ma.n_logical_experts) return -1;
        slot = expert_to_slot[raw_id];
    }
    if (slot < 0 || uint(slot) >= ma.n_slots) return -1;
    if (slots[slot].valid == 0u) return -1;
    return slot;
}

kernel void moe_fwht_pre_pairs_f32(device const int32_t *ids [[buffer(0)]],
                                   device const int32_t *expert_to_slot [[buffer(1)]],
                                   device const MetalMoeSlot *slots [[buffer(2)]],
                                   device const uchar *signs_base [[buffer(3)]],
                                   device const float *x [[buffer(4)]],
                                   device float *x_rot [[buffer(5)]],
                                   constant MetalMoeArgs &ma [[buffer(6)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint p  = group.y * 8u + sg;
    uint bx = group.x;
    if (p >= ma.n_pairs) return;
    uint t  = p / ma.top_k;
    uint s  = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot < 0) return;

    MetalMoeSlot sl = slots[slot];
    uint blk_off = bx * 128u;
    if (blk_off >= sl.pc) return;
    uint index = blk_off + lane;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device float *drow = x_rot + ulong(p) * ma.pc_max;
    float4 v;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint i = index + 32u * j;
        v[j] = (i < ma.valid_cols) ? srow[i] : 0.0f;
    }
    if ((sl.flags & 1u) != 0u) {
        device const uchar *sin = signs_base + sl.signs_in_off_bytes;
        float4 sign = load_fwht128_signs(sin, blk_off, lane);
        v = fwht128_step_f32(v * sign, lane);
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) drow[index + 32u * j] = v[j];
}

// Split-K MoE GEMV body: 1 tile-row/TG, NSG = 4..16 SGs per TG (host-sized). allow_rot enables the fused
// FWHT128_in branch, which stages NSG rotated 128-col blocks in x_sm (NSG * 512 B, host-sized).
inline void moe_gemv_eval_impl(device const uint *payload_words,
                               device const TileRowRate *row_rates_pool,
                               device const float *scales_pool,
                               device const uint *lut_half2_pool,
                               device const MetalMoeSlot *slots,
                               device const int32_t *ids,
                               device const int32_t *expert_to_slot,
                               device const float *x,
                               device float *y,
                               device const uchar *signs_base,
                               constant MetalMoeArgs &ma,
                               threadgroup uint4 *table,
                               threadgroup float *x_sm,
                               threadgroup float (*partial)[16],
                               uint2 group, uint sg, uint lane, uint nsg, bool allow_rot,
                               bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    uint p = group.y;
    if (p >= ma.n_pairs) return;
    uint t  = p / ma.top_k;
    uint s  = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);

    uint r = lane & 15u;
    uint outRow = 16u * group.x + r;
    device float *y_dst = ma.y_is_rot_buf
                              ? (y + ulong(p) * ma.pr_max)
                              : (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    if (slot < 0) {
        if (!ma.y_is_rot_buf && ((ma.flags & 2u) == 0u) && sg == 0u && lane < 16u && outRow < ma.valid_rows) {
            y_dst[outRow] = 0.0f;
        }
        return;
    }

    MetalMoeSlot sl = slots[slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    if (16u * group.x >= active_rows) return;

    uint tid = 32u * sg + lane;
    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    device const uint4 *slot_lut4 = (device const uint4 *)(lut_half2_pool + sl.lut_half2_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += 32u * nsg) table[i] = slot_lut4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const uint *lut2 = (threadgroup const uint *)table;

    TileRowRate row = row_rates_pool[sl.row_rates_off_elems + group.x];
    uint nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
    uint fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
    uint stride_words = nc / 2u + 8u * fb;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);
    RingRowPlan rp{};
    if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);

    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const float *x_src = ma.x_is_rot_buf
                                    ? (x + ulong(p) * ma.pc_max)
                                    : (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    uint k_tiles = sl.pc / 16u;
    uint x_limit = ma.x_is_rot_buf ? sl.pc : ma.valid_cols;
    bool aligned_x16 = (ulong(x_src) & 15ull) == 0ull;
    GemvRowAcc ra = gemv_row_acc_zero();
    if (allow_rot && !ma.x_is_rot_buf && ((sl.flags & 1u) != 0u)) {
        device const uchar *sin = signs_base + sl.signs_in_off_bytes;
        for (uint b0 = 0u, n_blocks = sl.pc >> 7; b0 < n_blocks; b0 += nsg) {
            uint bx = b0 + sg;
            if (bx < n_blocks) {
                uint blk_off = bx * 128u;
                uint index = blk_off + lane;
                float4 v;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint i = index + 32u * j;
                    v[j] = (i < ma.valid_cols) ? x_src[i] : 0.0f;
                }
                v = fwht128_step_f32(v * load_fwht128_signs(sin, blk_off, lane), lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    x_sm[sg * 128u + lane + 32u * j] = v[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k_base = b0 * 8u;
            uint k_end = min(k_base + 8u * nsg, k_tiles);
            for (uint k = k_base + 2u * sg + (lane >> 4); k < k_end; k += 2u * nsg) {
                device const uint *tile = slot_payload + row.word_offset + ulong(k) * stride_words;
                eval_tile_row_xptr_acc(tile, lut2, r, half_base, prev_lane, nc, fb, uniform, row.fine_delta,
                                       rp, lshift, lmask, (threadgroup const float4 *)(x_sm + (k - k_base) * 16u), ra);
            }
            if (b0 + nsg < n_blocks) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k = 2u * sg + (lane >> 4); k < k_tiles; k += 2u * nsg) {
            device const uint *tile = slot_payload + row.word_offset + ulong(k) * stride_words;
            uint c0 = k * 16u;
            if (aligned_x16 && c0 + 16u <= x_limit) {
                eval_tile_row_xptr_acc(tile, lut2, r, half_base, prev_lane, nc, fb, uniform, row.fine_delta,
                                       rp, lshift, lmask, (device const float4 *)(x_src + c0), ra);
            } else {
                eval_tile_row_xvec_acc(tile, lut2, r, half_base, prev_lane, nc, fb, uniform, row.fine_delta,
                                       rp, lshift, lmask, x_src, c0, x_limit, ra);
            }
        }
    }
    float acc = gemv_row_acc_finish(ra, fb, uniform, row.fine_delta);
    acc += simd_shuffle_xor(acc, 16u);
    if (lane < 16u) partial[sg][r] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u && outRow < active_rows) {
        float sum = 0.0f;
        for (uint i = 0u; i < nsg; ++i) sum += partial[i][r];
        y_dst[outRow] = sum * scales_pool[sl.scales_off_elems + outRow];
    }
}

// NSG == 4 (the common case once the grid already holds >= 4096 SGs) is inlined with a literal so the
// split-K stride, LUT copy and reduction compile to constants as in the fixed 4-SG kernel.
#define FTQ_MOE_GEMV_CALL(X_SM, ALLOW_ROT, UNIFORM, NC, FB, LS, LM)                                              \
    if (nsg == 4u) {                                                                                          \
        moe_gemv_eval_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids, expert_to_slot, \
                           x, y, signs_base, ma, table, X_SM, partial, group, sg, lane, 4u, ALLOW_ROT,          \
                           UNIFORM, NC, FB, LS, LM);                                                            \
    } else {                                                                                                  \
        moe_gemv_eval_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots, ids, expert_to_slot, \
                           x, y, signs_base, ma, table, X_SM, partial, group, sg, lane, nsg, ALLOW_ROT,         \
                           UNIFORM, NC, FB, LS, LM);                                                            \
    }

#define FTQ_MOE_GEMV_ARGS                                                                                   \
    device const uint *payload_words [[buffer(0)]], device const TileRowRate *row_rates_pool [[buffer(1)]], \
    device const float *scales_pool [[buffer(2)]], device const uint *lut_half2_pool [[buffer(3)]],         \
    device const MetalMoeSlot *slots [[buffer(4)]], device const int32_t *ids [[buffer(5)]],                \
    device const int32_t *expert_to_slot [[buffer(6)]], device const float *x [[buffer(7)]],                \
    device float *y [[buffer(8)]], constant MetalMoeArgs &ma [[buffer(9)]],                                 \
    device const uchar *signs_base [[buffer(10)]], uint2 group [[threadgroup_position_in_grid]],            \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                    \
    uint nsg [[simdgroups_per_threadgroup]]

// Rotation-capable kernels: x_sm4 holds NSG rotated 128-col blocks (host sets NSG * 512 B at threadgroup(0)).
kernel void moe_gemm_f32_pairs(FTQ_MOE_GEMV_ARGS, threadgroup float4 *x_sm4 [[threadgroup(0)]]) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL((threadgroup float *)x_sm4, true, false, 0u, 0u, 0u, 0u)
}

kernel void moe_gemv_f32_uniform(FTQ_MOE_GEMV_ARGS, threadgroup float4 *x_sm4 [[threadgroup(0)]]) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL((threadgroup float *)x_sm4, true, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}

// No-rotation kernels (valid whenever the input FWHT is not fused): no x_sm staging buffer.
kernel void moe_gemm_f32_pairs_norot(FTQ_MOE_GEMV_ARGS) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(nullptr, false, false, 0u, 0u, 0u, 0u)
}

kernel void moe_gemv_f32_uniform_norot(FTQ_MOE_GEMV_ARGS) {
    threadgroup uint4 table[256];
    threadgroup float partial[16][16];
    FTQ_MOE_GEMV_CALL(nullptr, false, true, static_nc, static_fine_bits, lut_shift, lut_mask)
}
#undef FTQ_MOE_GEMV_ARGS
#undef FTQ_MOE_GEMV_CALL

kernel void moe_zero_u32(device uint *buf [[buffer(0)]],
                         constant uint &n [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) buf[gid] = 0u;
}

kernel void moe_hist_pairs(device const int32_t *ids [[buffer(0)]],
                           device const int32_t *expert_to_slot [[buffer(1)]],
                           device const MetalMoeSlot *slots [[buffer(2)]],
                           device atomic_uint *slot_count [[buffer(3)]],
                           constant MetalMoeArgs &ma [[buffer(4)]],
                           uint p [[thread_position_in_grid]]) {
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot >= 0) {
        atomic_fetch_add_explicit(&slot_count[slot], 1u, memory_order_relaxed);
    }
}

// 1 TG of 256 threads computes exclusive prefix sum, resets cursors, and emits 32-token MetalMoeTiles.
kernel void moe_scan_emit_tiles(device const uint *slot_count [[buffer(0)]],
                                device uint *slot_off [[buffer(1)]],
                                device uint *slot_cursor [[buffer(2)]],
                                device MetalMoeTile *m_tiles [[buffer(3)]],
                                device uint *totals [[buffer(4)]],
                                constant MetalMoeArgs &ma [[buffer(5)]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_pos[8];
    threadgroup uint sg_til[8];
    uint tid = 32u * sg + lane;
    uint run_pos = 0u;
    uint run_til = 0u;
    for (uint base = 0u; base < ma.n_slots; base += 256u) {
        uint e = base + tid;
        uint c = (e < ma.n_slots) ? slot_count[e] : 0u;
        uint nt = (c > 0u) ? ((c + 31u) / 32u) : 0u;
        uint ep = simd_prefix_exclusive_sum(c);
        uint et = simd_prefix_exclusive_sum(nt);
        if (lane == 31u) {
            sg_pos[sg] = ep + c;
            sg_til[sg] = et + nt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off_pos = 0u, sg_off_til = 0u, chunk_pos = 0u, chunk_til = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (i < sg) {
                sg_off_pos += sg_pos[i];
                sg_off_til += sg_til[i];
            }
            chunk_pos += sg_pos[i];
            chunk_til += sg_til[i];
        }
        uint pos0 = run_pos + sg_off_pos + ep;
        uint til0 = run_til + sg_off_til + et;
        if (e < ma.n_slots) {
            slot_off[e] = pos0;
            slot_cursor[e] = 0u;
            for (uint k = 0u; k < nt; ++k) {
                uint rem = c - 32u * k;
                m_tiles[til0 + k] = {e, pos0 + 32u * k, min(32u, rem), 0u};
            }
        }
        run_pos += chunk_pos;
        run_til += chunk_til;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        totals[0] = run_til;
        totals[1] = run_pos;
    }
}

kernel void moe_scatter_pairs(device const int32_t *ids [[buffer(0)]],
                              device const int32_t *expert_to_slot [[buffer(1)]],
                              device const MetalMoeSlot *slots [[buffer(2)]],
                              device const uint *slot_off [[buffer(3)]],
                              device atomic_uint *slot_cursor [[buffer(4)]],
                              device uint *sorted_pair [[buffer(5)]],
                              constant MetalMoeArgs &ma [[buffer(6)]],
                              uint p [[thread_position_in_grid]]) {
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    if (slot >= 0) {
        uint idx = slot_off[slot] + atomic_fetch_add_explicit(&slot_cursor[slot], 1u, memory_order_relaxed);
        sorted_pair[idx] = p;
    }
}

// Fused single-TG routing for n_slots <= 256 (256..1024 threads, multiple of 32): zero + histogram + exclusive scan
// + 32-token tile emit + scatter in one dispatch. Matches moe_zero_u32 + moe_hist_pairs + moe_scan_emit_tiles + moe_scatter_pairs,
// including slot-ordered m_tiles and totals = {n_tiles, n_valid}; missing pairs (slot < 0) are skipped.
kernel void moe_route_map_tiles(device const int32_t *ids [[buffer(0)]],
                                device const int32_t *expert_to_slot [[buffer(1)]],
                                device const MetalMoeSlot *slots [[buffer(2)]],
                                device uint *sorted_pair [[buffer(3)]],
                                device MetalMoeTile *m_tiles [[buffer(4)]],
                                device uint *totals [[buffer(5)]],
                                constant MetalMoeArgs &ma [[buffer(6)]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint n_threads [[threads_per_threadgroup]]) {
    threadgroup atomic_uint tg_count[256];
    threadgroup atomic_uint tg_cursor[256];
    threadgroup uint tg_off[256];
    threadgroup uint sg_pos[8];
    threadgroup uint sg_til[8];
    uint tid = 32u * sg + lane;
    if (tid < 256u) {
        atomic_store_explicit(&tg_count[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_cursor[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += n_threads) {
        uint t = p / ma.top_k;
        uint s = p - t * ma.top_k;
        int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
        int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
        if (slot >= 0) atomic_fetch_add_explicit(&tg_count[slot], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exclusive scan over the 256 slot counters by the first 8 SGs.
    uint c = (tid < ma.n_slots) ? atomic_load_explicit(&tg_count[tid], memory_order_relaxed) : 0u;
    uint nt = (c + 31u) / 32u;
    uint ep = simd_prefix_exclusive_sum(c);
    uint et = simd_prefix_exclusive_sum(nt);
    if (sg < 8u && lane == 31u) {
        sg_pos[sg] = ep + c;
        sg_til[sg] = et + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint pos0 = ep, til0 = et, n_valid = 0u, n_tiles = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            if (i < sg) {
                pos0 += sg_pos[i];
                til0 += sg_til[i];
            }
            n_valid += sg_pos[i];
            n_tiles += sg_til[i];
        }
        tg_off[tid] = pos0;
        for (uint k = 0u; k < nt; ++k) {
            m_tiles[til0 + k] = {tid, pos0 + 32u * k, min(32u, c - 32u * k), 0u};
        }
        if (tid == 0u) {
            totals[0] = n_tiles;
            totals[1] = n_valid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < ma.n_pairs; p += n_threads) {
        uint t = p / ma.top_k;
        uint s = p - t * ma.top_k;
        int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
        int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
        if (slot >= 0) {
            sorted_pair[tg_off[slot] + atomic_fetch_add_explicit(&tg_cursor[slot], 1u, memory_order_relaxed)] = p;
        }
    }
}

// 1 TG (128 threads) per sorted pair pos in [0, n_valid).
kernel void moe_prep_sorted_f16(device const uint *sorted_pair [[buffer(0)]],
                                device const uint *totals [[buffer(1)]],
                                device const int32_t *ids [[buffer(2)]],
                                device const int32_t *expert_to_slot [[buffer(3)]],
                                device const MetalMoeSlot *slots [[buffer(4)]],
                                device const uchar *signs_base [[buffer(5)]],
                                device const float *x [[buffer(6)]],
                                device half *x_sorted_f16 [[buffer(7)]],
                                device float *x_scales [[buffer(8)]],
                                constant MetalMoeArgs &ma [[buffer(9)]],
                                uint pos [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    MetalMoeSlot sl = slots[slot];
    bool rot_in = (sl.flags & 1u) != 0u;
    device const uchar *sin = signs_base + sl.signs_in_off_bytes;
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    device half *drow = x_sorted_f16 + ulong(pos) * ma.pc_max;
    threadgroup float row_buf[4096];
    threadgroup float sg_max[4];
    prep_scaled_f16_row(srow, drow, &x_scales[pos], sin, ma.valid_cols, sl.pc, rot_in,
                        sg, lane, row_buf, sg_max);
}

// Unrotated pc_max <= 4096 variant of moe_prep_sorted_f16 (1 TG of 128 threads per sorted pair pos).
kernel void moe_prep_sorted_f16_norot(device const uint *sorted_pair [[buffer(0)]],
                                      device const uint *totals [[buffer(1)]],
                                      device const int32_t *ids [[buffer(2)]],
                                      device const int32_t *expert_to_slot [[buffer(3)]],
                                      device const MetalMoeSlot *slots [[buffer(4)]],
                                      device const float *x [[buffer(6)]],
                                      device half *x_sorted_f16 [[buffer(7)]],
                                      device float *x_scales [[buffer(8)]],
                                      constant MetalMoeArgs &ma [[buffer(9)]],
                                      uint pos [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint n_valid = totals[1];
    if (pos >= n_valid) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    uint sx = s % ma.n_x_slots;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    device const float *srow = (device const float *)((device const uchar *)x + ulong(t) * ma.x_tok_s + ulong(sx) * ma.x_slot_s);
    threadgroup float sg_max[4];
    prep_scaled_f16_row_norot(srow, x_sorted_f16 + ulong(pos) * ma.pc_max, &x_scales[pos], ma.valid_cols,
                              slots[slot].pc, sg, lane, sg_max);
}

kernel void moe_zero_missing_f32(device const int32_t *ids [[buffer(0)]],
                                 device const int32_t *expert_to_slot [[buffer(1)]],
                                 device const MetalMoeSlot *slots [[buffer(2)]],
                                 device float *y [[buffer(3)]],
                                 constant MetalMoeArgs &ma [[buffer(4)]],
                                 device const uint *totals [[buffer(5)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (totals[1] == ma.n_pairs) return;
    uint row = gid.x;
    uint p = gid.y;
    if (p >= ma.n_pairs || row >= ma.valid_rows) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    if (moe_resolve_slot(raw_id, expert_to_slot, ma, slots) < 0) {
        device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
        drow[row] = 0.0f;
    }
}

inline void moe_grouped_f16_mma_impl(device const uint *payload_words,
                                     device const TileRowRate *row_rates_pool,
                                     device const float *scales_pool,
                                     device const uint *lut_half2_pool,
                                     device const MetalMoeSlot *slots,
                                     device const MetalMoeTile *m_tiles,
                                     device const uint *totals,
                                     device const uint *sorted_pair,
                                     device const half *x_sorted_f16,
                                     device const float *x_scales,
                                     device float *y,
                                     constant MetalMoeArgs &ma,
                                     threadgroup uchar *smem,
                                     uint2 group, uint sg, uint lane,
                                     bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows) return;

    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm = (threadgroup half *)(smem + 4096u);
    threadgroup half *X_sm = (threadgroup half *)(smem + 4096u + 5120u);

    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    uint tid = 32u * sg + lane;
    device const uint4 *slot_lut4 = (device const uint4 *)(lut_half2_pool + sl.lut_half2_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += 128u) {
        lut_tg4[i] = slot_lut4[i];
    }

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
        fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = sg >> 1;
    uint sg_n = sg & 1u;
    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    threadgroup uint *w_tg_u32 = (threadgroup uint *)(W_sm + (16u * sg + r) * 40u + half_id * 16u);

    for (uint k0 = 0u; k0 < k_tiles; k0 += 2u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k = k0 + half_id;
        if (valid_tr && k < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(k) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, lshift, lmask, w_tg_u32);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg_u32[p] = 0u;
        }

        #pragma unroll
        for (uint it = 0u; it < 2u; ++it) {
            uint idx = tid + it * 128u;
            uint xm = idx >> 3u;
            uint xk = (idx & 7u) * 4u;
            uint kg = k0 * 16u + xk;
            half4 hv = (xm < mt.m_len && kg < sl.pc)
                           ? *(device const half4 *)(x_sorted_f16 + ulong(mt.pos_start + xm) * ma.pc_max + kg)
                           : half4(0.0h);
            *(threadgroup half4 *)(X_sm + xm * 40u + xk) = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a[2], b[4];
            simdgroup_load(a[0], X_sm + (16u * sg_m + 0u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(a[1], X_sm + (16u * sg_m + 8u) * 40u + kk, 40u, ulong2(0, 0), false);
            simdgroup_load(b[0], W_sm + (32u * sg_n + 0u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[1], W_sm + (32u * sg_n + 8u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[2], W_sm + (32u * sg_n + 16u) * 40u + kk, 40u, ulong2(0, 0), true);
            simdgroup_load(b[3], W_sm + (32u * sg_n + 24u) * 40u + kk, 40u, ulong2(0, 0), true);
            #pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    threadgroup uint *tg_pairs = (threadgroup uint *)(smem + 8192u);
    threadgroup float *tg_xsc = (threadgroup float *)(smem + 8192u + 128u);
    if (tid < mt.m_len) {
        if (!ma.y_is_rot_buf) tg_pairs[tid] = sorted_pair[mt.pos_start + tid];
        tg_xsc[tid] = x_scales[mt.pos_start + tid];
    }
    #pragma unroll
    for (uint mi = 0u; mi < 2u; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni],
                            C_sm + (16u * sg_m + 8u * mi) * 64u + (32u * sg_n + 8u * ni),
                            64u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 2048u; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (m < mt.m_len && ng < active_rows) {
            float val = C_sm[idx] * scales_pool[sl.scales_off_elems + ng] * tg_xsc[m];
            if (ma.y_is_rot_buf) {
                y[ulong(mt.pos_start + m) * ma.pr_max + ng] = val;
            } else {
                uint p = tg_pairs[m];
                uint t = p / ma.top_k;
                uint s = p % ma.top_k;
                device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
                drow[ng] = val;
            }
        }
    }
}

kernel void moe_grouped_f16_mma(device const uint *payload_words [[buffer(0)]],
                                device const TileRowRate *row_rates_pool [[buffer(1)]],
                                device const float *scales_pool [[buffer(2)]],
                                device const uint *lut_half2_pool [[buffer(3)]],
                                device const MetalMoeSlot *slots [[buffer(4)]],
                                device const MetalMoeTile *m_tiles [[buffer(5)]],
                                device const uint *totals [[buffer(6)]],
                                device const uint *sorted_pair [[buffer(7)]],
                                device const half *x_sorted_f16 [[buffer(8)]],
                                device const float *x_scales [[buffer(9)]],
                                device float *y [[buffer(10)]],
                                constant MetalMoeArgs &ma [[buffer(11)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_mma_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                             m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                             group, sg, lane, false, 0u, 0u, 0u, 0u);
}

kernel void moe_grouped_f16_mma_uniform(device const uint *payload_words [[buffer(0)]],
                                        device const TileRowRate *row_rates_pool [[buffer(1)]],
                                        device const float *scales_pool [[buffer(2)]],
                                        device const uint *lut_half2_pool [[buffer(3)]],
                                        device const MetalMoeSlot *slots [[buffer(4)]],
                                        device const MetalMoeTile *m_tiles [[buffer(5)]],
                                        device const uint *totals [[buffer(6)]],
                                        device const uint *sorted_pair [[buffer(7)]],
                                        device const half *x_sorted_f16 [[buffer(8)]],
                                        device const float *x_scales [[buffer(9)]],
                                        device float *y [[buffer(10)]],
                                        constant MetalMoeArgs &ma [[buffer(11)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_mma_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                             m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                             group, sg, lane, true, static_nc, static_fine_bits, lut_shift, lut_mask);
}

kernel void moe_fwht_post_sorted_f32(device const uint *sorted_pair [[buffer(0)]],
                                     device const uint *totals [[buffer(1)]],
                                     device const int32_t *ids [[buffer(2)]],
                                     device const int32_t *expert_to_slot [[buffer(3)]],
                                     device const MetalMoeSlot *slots [[buffer(4)]],
                                     device const uchar *signs_base [[buffer(5)]],
                                     device const float *y_rot [[buffer(6)]],
                                     device float *y [[buffer(7)]],
                                     constant MetalMoeArgs &ma [[buffer(8)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    uint pos = group.y * 8u + sg;
    uint bx  = group.x;
    if (pos >= totals[1]) return;
    uint p = sorted_pair[pos];
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    MetalMoeSlot sl = slots[slot];
    device const float *srow = y_rot + ulong(pos) * ma.pr_max;
    device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;
    if ((sl.flags & 2u) != 0u) {
        if (blk_off >= sl.pr) return;
        float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
        float4 sign = load_fwht128_signs(signs_base + sl.signs_out_off_bytes, blk_off, lane);
        v = fwht128_step_f32(v, lane) * sign;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = v[j];
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = srow[i];
        }
    }
}

kernel void moe_fwht_post_pairs_f32(device const int32_t *ids [[buffer(0)]],
                                    device const int32_t *expert_to_slot [[buffer(1)]],
                                    device const MetalMoeSlot *slots [[buffer(2)]],
                                    device const uchar *signs_base [[buffer(3)]],
                                    device const float *y_rot [[buffer(4)]],
                                    device float *y [[buffer(5)]],
                                    constant MetalMoeArgs &ma [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint p  = group.y * 8u + sg;
    uint bx = group.x;
    if (p >= ma.n_pairs) return;
    uint t = p / ma.top_k;
    uint s = p % ma.top_k;
    int32_t raw_id = *(device const int32_t *)((device const uchar *)ids + ulong(t) * ma.ids_tok_s + ulong(s) * ma.ids_slot_s);
    int slot = moe_resolve_slot(raw_id, expert_to_slot, ma, slots);
    device float *drow = (device float *)((device uchar *)y + ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s);
    uint blk_off = bx * 128u;
    uint index = blk_off + lane;

    if (slot < 0) {
        if ((ma.flags & 2u) == 0u) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint i = index + 32u * j;
                if (i < ma.valid_rows) drow[i] = 0.0f;
            }
        }
        return;
    }

    MetalMoeSlot sl = slots[slot];
    device const float *srow = y_rot + ulong(p) * ma.pr_max;
    if ((sl.flags & 2u) != 0u) {
        if (blk_off >= sl.pr) return;
        float4 v(srow[index], srow[index + 32u], srow[index + 64u], srow[index + 96u]);
        device const uchar *sout = signs_base + sl.signs_out_off_bytes;
        float4 sign = load_fwht128_signs(sout, blk_off, lane);
        v = fwht128_step_f32(v, lane) * sign;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = v[j];
        }
    } else {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            uint i = index + 32u * j;
            if (i < ma.valid_rows) drow[i] = srow[i];
        }
    }
}
)FTQ";

constexpr char shader_tensor[] = R"FTQ(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// Metal 4 tensor matmul2d dense GEMM: 128 threads (4 SGs), TM=64 x TN=64 x TK=32.
kernel void gemm_f16_tensor(device const uint *payload [[buffer(0)]],
                            device const TileRowRate *tile_row_rates [[buffer(1)]],
                            device const uint4 *lut_half2 [[buffer(2)]],
                            device const float *stored_row_scales [[buffer(3)]],
                            device const half *x_f16 [[buffer(4)]],
                            device const float *x_scales [[buffer(5)]],
                            device float *y [[buffer(6)]],
                            constant uint4 &cfg [[buffer(7)]],
                            constant uint2 &dims_pad [[buffer(8)]],
                            constant ulong &ld_y [[buffer(9)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    // cfg = {k_tiles, pr_valid_rows_for_write, batch, unused}, dims_pad = {pc, pr}
    threadgroup uchar smem[16384];
    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm0 = (threadgroup half *)(smem + 4096u);
    threadgroup half *W_sm1 = (threadgroup half *)(smem + 8192u);

    uint m_base = group.y * 64u;
    if (m_base >= cfg.z) return;

    uint tid = 32u * sg + lane;
    for (uint i = tid; i <= lut_mask / 4u; i += 128u) {
        lut_tg4[i] = lut_half2[i];
    }

    uint valid_m = min(64u, cfg.z - m_base);
    uint n_base = group.x * 64u;
    uint active_nr = (dims_pad.y + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);

    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = tile_row_rates[tr];
        nc = variable_rate ? row.nc : static_nc;
        fb = variable_rate ? row.fine_bits : static_fine_bits;
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint pc = dims_pad.x;
    uint k_tiles = cfg.x;
    device const uint *tile_base = payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_f16 + ulong(m_base) * pc);

    matmul2d<
        matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), int(valid_m)), array<int, 2>({1, int(pc)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        threadgroup uint *w_tg0 = (threadgroup uint *)(W_sm0 + (16u * sg + r) * 32u + half_id * 16u);
        if (valid_tr && half_id < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(half_id) * stride_words, r, half_base, prev_lane,
                                   nc, fb, row.fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg0);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg0[p] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup half *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup half *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) {
            uint k_next = next_k0 + half_id;
            threadgroup uint *w_tg_next = (threadgroup uint *)(w_next + (16u * sg + r) * 32u + half_id * 16u);
            if (valid_tr && k_next < k_tiles) {
                decode_tile_to_half_sm(tile_base + ulong(k_next) * stride_words, r, half_base, prev_lane,
                                       nc, fb, row.fine_delta, rp, lut_tg, lut_shift, lut_mask, w_tg_next);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) w_tg_next[p] = 0u;
            }
        }

        uint k_rem = min(32u, pc - k0 * 16u);
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), int(valid_m)), array<int, 2>({1, int(pc)}));
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *C_sm = (threadgroup float *)smem;
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(valid_m)), array<int, 2>({1, 64}));
    cT.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = valid_m * 64u;
    for (uint idx = tid; idx < total_out; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < cfg.y) {
            y[ulong(m_base + m) * ld_y + ng] = C_sm[idx] * stored_row_scales[ng] * x_scales[m_base + m];
        }
    }
}

// Grouped MoE main loop for one TM x 64 output tile (TM = 16 or 32 token rows, 4 SGs, K step 32) with
// double-buffered FP16 weight decode; leaves the FP32 accumulator in C_sm (row stride 64).
template <int TM>
inline void moe_grouped_tensor_tile(device const uint *tile_base, uint stride_words, bool valid_tr, float fine_delta,
                                    uint nc, uint fb, thread const RingRowPlan &rp,
                                    threadgroup const uint *lut_tg, uint lshift, uint lmask,
                                    threadgroup half *W_sm0, threadgroup half *W_sm1,
                                    device half *x_ptr, uint pc, uint pc_max, uint m_len, uint k_tiles,
                                    uint sg, uint r, uint half_id, uint half_base, uint prev_lane,
                                    threadgroup float *C_sm) {
    matmul2d<
        matmul2d_descriptor(
            TM, 64, static_cast<int>(dynamic_extent), false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto tX_desc = tensor(x_ptr, dextents<int32_t, 2>(int(pc), int(m_len)), array<int, 2>({1, int(pc_max)}));
    auto tW_desc = tensor(W_sm0, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_desc), decltype(tW_desc), float>();

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_tiles > 0u) {
        threadgroup uint *w_tg0 = (threadgroup uint *)(W_sm0 + (16u * sg + r) * 32u + half_id * 16u);
        if (valid_tr && half_id < k_tiles) {
            decode_tile_to_half_sm(tile_base + ulong(half_id) * stride_words, r, half_base, prev_lane,
                                   nc, fb, fine_delta, rp, lut_tg, lshift, lmask, w_tg0);
        } else {
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) w_tg0[p] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k0 = 0u, buf = 0u; k0 < k_tiles; k0 += 2u, buf ^= 1u) {
        threadgroup half *w_cur = (buf == 0u) ? W_sm0 : W_sm1;
        threadgroup half *w_next = (buf == 0u) ? W_sm1 : W_sm0;
        uint next_k0 = k0 + 2u;
        if (next_k0 < k_tiles) {
            uint k_next = next_k0 + half_id;
            threadgroup uint *w_tg_next = (threadgroup uint *)(w_next + (16u * sg + r) * 32u + half_id * 16u);
            if (valid_tr && k_next < k_tiles) {
                decode_tile_to_half_sm(tile_base + ulong(k_next) * stride_words, r, half_base, prev_lane,
                                       nc, fb, fine_delta, rp, lut_tg, lshift, lmask, w_tg_next);
            } else {
                #pragma unroll
                for (uint p = 0u; p < 8u; ++p) w_tg_next[p] = 0u;
            }
        }

        uint k_rem = min(32u, pc - k0 * 16u);
        auto tW = tensor(w_cur, dextents<int32_t, 2>(int(k_rem), 64), array<int, 2>({1, 32}));
        auto tX = tensor(x_ptr + k0 * 16u, dextents<int32_t, 2>(int(k_rem), int(m_len)), array<int, 2>({1, int(pc_max)}));
        mm.run(tX, tW, cT);

        if (next_k0 < k_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tC = tensor(C_sm, dextents<int32_t, 2>(64, int(m_len)), array<int, 2>({1, 64}));
    cT.store(tC);
}

inline void moe_grouped_f16_tensor_impl(device const uint *payload_words,
                                        device const TileRowRate *row_rates_pool,
                                        device const float *scales_pool,
                                        device const uint *lut_half2_pool,
                                        device const MetalMoeSlot *slots,
                                        device const MetalMoeTile *m_tiles,
                                        device const uint *totals,
                                        device const uint *sorted_pair,
                                        device const half *x_sorted_f16,
                                        device const float *x_scales,
                                        device float *y,
                                        constant MetalMoeArgs &ma,
                                        threadgroup uchar *smem,
                                        uint2 group, uint sg, uint lane,
                                        bool uniform, ushort u_nc, ushort u_fb, uint u_lshift, uint u_lmask) {
    if (group.y >= totals[0]) return;
    MetalMoeTile mt = m_tiles[group.y];
    MetalMoeSlot sl = slots[mt.slot];
    uint active_rows = ((sl.flags & 2u) != 0u) ? sl.pr : ma.valid_rows;
    uint n_base = group.x * 64u;
    if (n_base >= active_rows || mt.m_len == 0u) return;

    threadgroup uint4 *lut_tg4 = (threadgroup uint4 *)smem;
    threadgroup const uint *lut_tg = (threadgroup const uint *)smem;
    threadgroup half *W_sm0 = (threadgroup half *)(smem + 4096u);
    threadgroup half *W_sm1 = (threadgroup half *)(smem + 8192u);

    uint lmask = uniform ? u_lmask : sl.lut_mask;
    uint lshift = uniform ? u_lshift : sl.lut_shift;
    uint tid = 32u * sg + lane;
    device const uint4 *slot_lut4 = (device const uint4 *)(lut_half2_pool + sl.lut_half2_off_elems);
    for (uint i = tid; i <= lmask / 4u; i += 128u) {
        lut_tg4[i] = slot_lut4[i];
    }

    uint active_nr = (active_rows + 15u) / 16u;
    uint tr = group.x * 4u + sg;
    bool valid_tr = (tr < active_nr);
    uint r = lane & 15u;
    uint half_id = lane >> 4;
    uint half_base = lane & 16u;
    uint prev_lane = half_base | ((r - 1u) & 15u);

    TileRowRate row{};
    uint nc = 0u, fb = 0u, stride_words = 0u;
    RingRowPlan rp{};
    if (valid_tr) {
        row = row_rates_pool[sl.row_rates_off_elems + tr];
        nc = uniform ? u_nc : (sl.is_var ? row.nc : sl.nc);
        fb = uniform ? u_fb : (sl.is_var ? row.fine_bits : sl.fine_bits);
        stride_words = nc / 2u + 8u * fb;
        if (nc != 32u && nc <= 48u) rp = make_ring_row_plan(r, nc);
    }

    uint k_tiles = sl.pc / 16u;
    device const uint *slot_payload = payload_words + sl.payload_off_words;
    device const uint *tile_base = slot_payload + (valid_tr ? row.word_offset : 0ull);
    device half *x_ptr = (device half *)(x_sorted_f16 + ulong(mt.pos_start) * ma.pc_max);
    threadgroup float *C_sm = (threadgroup float *)smem;

    // One 32 x 64 matmul per K step when the tile holds more than 16 tokens, else a 16 x 64 one (TG-uniform branch).
    if (mt.m_len > 16u) {
        moe_grouped_tensor_tile<32>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                    W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                    sg, r, half_id, half_base, prev_lane, C_sm);
    } else {
        moe_grouped_tensor_tile<16>(tile_base, stride_words, valid_tr, row.fine_delta, nc, fb, rp, lut_tg, lshift, lmask,
                                    W_sm0, W_sm1, x_ptr, sl.pc, ma.pc_max, mt.m_len, k_tiles,
                                    sg, r, half_id, half_base, prev_lane, C_sm);
    }

    // Per-token output row byte offsets and activation scales (W_sm1 is free once the main loop is done).
    threadgroup ulong *tg_yoff = (threadgroup ulong *)(smem + 8192u);
    threadgroup float *tg_xsc = (threadgroup float *)(smem + 8192u + 256u);
    if (tid < mt.m_len) {
        uint pos = mt.pos_start + tid;
        if (ma.y_is_rot_buf) {
            tg_yoff[tid] = ulong(pos) * ma.pr_max * sizeof(float);
        } else {
            uint p = sorted_pair[pos];
            uint t = p / ma.top_k;
            uint s = p - t * ma.top_k;
            tg_yoff[tid] = ulong(t) * ma.y_tok_s + ulong(s) * ma.y_slot_s;
        }
        tg_xsc[tid] = x_scales[pos];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_out = mt.m_len * 64u;
    for (uint idx = tid; idx < total_out; idx += 128u) {
        uint m = idx >> 6u;
        uint n = idx & 63u;
        uint ng = n_base + n;
        if (ng < active_rows) {
            float val = C_sm[idx] * scales_pool[sl.scales_off_elems + ng] * tg_xsc[m];
            device float *drow = (device float *)((device uchar *)y + tg_yoff[m]);
            drow[ng] = val;
        }
    }
}

kernel void moe_grouped_f16_tensor(device const uint *payload_words [[buffer(0)]],
                                   device const TileRowRate *row_rates_pool [[buffer(1)]],
                                   device const float *scales_pool [[buffer(2)]],
                                   device const uint *lut_half2_pool [[buffer(3)]],
                                   device const MetalMoeSlot *slots [[buffer(4)]],
                                   device const MetalMoeTile *m_tiles [[buffer(5)]],
                                   device const uint *totals [[buffer(6)]],
                                   device const uint *sorted_pair [[buffer(7)]],
                                   device const half *x_sorted_f16 [[buffer(8)]],
                                   device const float *x_scales [[buffer(9)]],
                                   device float *y [[buffer(10)]],
                                   constant MetalMoeArgs &ma [[buffer(11)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                                m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                                group, sg, lane, false, 0u, 0u, 0u, 0u);
}

kernel void moe_grouped_f16_tensor_uniform(device const uint *payload_words [[buffer(0)]],
                                           device const TileRowRate *row_rates_pool [[buffer(1)]],
                                           device const float *scales_pool [[buffer(2)]],
                                           device const uint *lut_half2_pool [[buffer(3)]],
                                           device const MetalMoeSlot *slots [[buffer(4)]],
                                           device const MetalMoeTile *m_tiles [[buffer(5)]],
                                           device const uint *totals [[buffer(6)]],
                                           device const uint *sorted_pair [[buffer(7)]],
                                           device const half *x_sorted_f16 [[buffer(8)]],
                                           device const float *x_scales [[buffer(9)]],
                                           device float *y [[buffer(10)]],
                                           constant MetalMoeArgs &ma [[buffer(11)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar smem[12288];
    moe_grouped_f16_tensor_impl(payload_words, row_rates_pool, scales_pool, lut_half2_pool, slots,
                                m_tiles, totals, sorted_pair, x_sorted_f16, x_scales, y, ma, smem,
                                group, sg, lane, true, static_nc, static_fine_bits, lut_shift, lut_mask);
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

    void recycleBatch(FTQCmdScratchBatch *batch) {
        if (!batch) return;
        std::vector<Buffer> local;
        {
            std::lock_guard<std::mutex> g(mu);
            local.swap(batch->bufs);
        }
        if (local.empty()) return;
        std::lock_guard<std::mutex> g(mu);
        for (const Buffer &buf : local) {
            if (!buf) continue;
            size_t len = buf.length;
            if (len > kMaxCachedBytes) continue;
            while (!free_bufs.empty() && cached_bytes + len > kMaxCachedBytes) {
                cached_bytes -= free_bufs.front().length;
                free_bufs.erase(free_bufs.begin());
            }
            free_bufs.push_back(buf);
            cached_bytes += len;
        }
    }
};

static char kCmdScratchBatchKey = 0;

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
    id<MTLLibrary> librarySafe, libraryFast, libraryTensor;
    bool hasTensor;
    NSString *name;
    Pipeline fwht, fwht16, fwhtColsF32, fwhtColsFromTToF16, f16ToF32Pad, f16ToF32PadFwht, fwht128F32ToF16,
             f32Pad, f32PadFwht, fwht128F32Crop, f32StridedPadFwhtBatch, f32StridedPadFwhtScaleF16Batch,
             fwht128BatchF32CropStrided, f32Copy2d,
             moeFwhtPrePairsF32, moeGemmF32Pairs, moeFwhtPostPairsF32,
             moeZeroU32, moeHistPairs, moeScanEmitTiles, moeScatterPairs,
             moePrepSortedF16, moeZeroMissingF32, moeGroupedF16Mma, moeGroupedF16Tensor, moeFwhtPostSortedF32,
             f32StridedPadScaleF16Batch, moePrepSortedF16Norot, moeGemmF32PairsNorot, moeRouteMapTiles;
    NSMutableDictionary<NSNumber *, NSArray *> *cache;
    NSMutableDictionary<NSNumber *, NSArray *> *moeCache;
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
    Pipeline gemv_f32_default, gemv_f16_fast, gemv_f32_opt, gemv_f32_opt_rot_in, gemv_f32_precise,
             gemv_f32_precise_f32_to_f16, gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
             gemm_f32_batch8, gemm_f16_mma, gemm_f16_tensor,
             decode_f32_stored, decode_f32_rot_in, decode_f32_stored_T, decode_f32_rot_in_T,
             decode_f16_stored, decode_f16_rot_in,
             precompute_i8_row_params, decode_i8_with_params;
    mutable std::shared_ptr<I8RowParamsCache> i8_params[2]; /* 0: DEFAULT (fmt.rows x fmt.cols), 1: PADDED (pr x pc) */
};

struct ftq_metal_moe_table {
    const ftq_metal_ctx *owner;
    uint32_t max_slots, rows, cols, pr_max, pc_max;
    bool has_rot_in, has_rot_out, uniform_rate;
    Buffer blob_buf, slots_buf, row_rates_pool, scales_pool, lut_pool, lut_half2_pool;
    Pipeline moe_gemv_uniform, moe_gemv_uniform_norot, moe_grouped_mma_uniform, moe_grouped_tensor_uniform;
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
        // Constant-address-space LUT measured faster for static fine_bits <= 1 (see gemv_f32_opt_const_lut).
        Pipeline gemv_f32_opt =
            pipeline(c, c->librarySafe, (!var && fb <= 1u) ? @"gemv_f32_opt_const_lut" : @"gemv_f32_opt", v);
        Pipeline gemv_f32_opt_rot_in = pipeline(c, c->librarySafe, @"gemv_f32_opt_rot_in", v);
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
        Pipeline gemm_f32_batch8 = pipeline(c, c->librarySafe, @"gemm_f32_batch8", v);
        Pipeline gemm_f16_mma = pipeline(c, c->libraryFast, @"gemm_f16_mma", v);
        Pipeline gemm_f16_tensor = (c->hasTensor && c->libraryTensor)
                                       ? pipeline(c, c->libraryTensor, @"gemm_f16_tensor", v)
                                       : nil;
        if (gemm_f16_tensor && (gemm_f16_tensor.threadExecutionWidth != 32 || gemm_f16_tensor.maxTotalThreadsPerThreadgroup < 128))
            gemm_f16_tensor = nil;
        Pipeline gemv_f32_default = gemv_f32_precise, gemv_f16_fast = nil;
        if (!var) {
            gemv_f32_default = pipeline(c, c->libraryFast, @"gemv_f32_fast", v);
            gemv_f16_fast = pipeline(c, c->libraryFast, @"gemv_f16_fast", v);
            if (!gemv_f16_fast) return FTQ_E_BACKEND;
            if (gemv_f16_fast.threadExecutionWidth != 32 || gemv_f16_fast.maxTotalThreadsPerThreadgroup < 512)
                return FTQ_E_UNSUPPORTED;
        }
        if (!gemv_f32_default || !gemv_f32_opt || !gemv_f32_opt_rot_in || !gemv_f32_precise ||
            !gemv_f32_precise_f32_to_f16 || !gemv_f32_precise_f16_to_f32 || !gemv_f32_precise_f16_io ||
            !gemm_f32_batch8 || !gemm_f16_mma ||
            !decode_f32_stored || !decode_f32_rot_in ||
            !decode_f32_stored_T || !decode_f32_rot_in_T ||
            !decode_f16_stored || !decode_f16_rot_in ||
            !precompute_i8_row_params || !decode_i8_with_params)
            return FTQ_E_BACKEND;
        if (gemv_f32_default.threadExecutionWidth != 32 || gemv_f32_default.maxTotalThreadsPerThreadgroup < (!var ? 512u : 256u) ||
            gemv_f32_opt.threadExecutionWidth != 32 || gemv_f32_opt.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_opt_rot_in.threadExecutionWidth != 32 || gemv_f32_opt_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            gemv_f32_precise.threadExecutionWidth != 32 || gemv_f32_precise.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f32_to_f16.threadExecutionWidth != 32 || gemv_f32_precise_f32_to_f16.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_to_f32.threadExecutionWidth != 32 || gemv_f32_precise_f16_to_f32.maxTotalThreadsPerThreadgroup < 256 ||
            gemv_f32_precise_f16_io.threadExecutionWidth != 32 || gemv_f32_precise_f16_io.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f32_batch8.threadExecutionWidth != 32 || gemm_f32_batch8.maxTotalThreadsPerThreadgroup < 256 ||
            gemm_f16_mma.threadExecutionWidth != 32 || gemm_f16_mma.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored.threadExecutionWidth != 32 || decode_f32_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in.threadExecutionWidth != 32 || decode_f32_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_stored_T.threadExecutionWidth != 32 || decode_f32_stored_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f32_rot_in_T.threadExecutionWidth != 32 || decode_f32_rot_in_T.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_stored.threadExecutionWidth != 32 || decode_f16_stored.maxTotalThreadsPerThreadgroup < 128 ||
            decode_f16_rot_in.threadExecutionWidth != 32 || decode_f16_rot_in.maxTotalThreadsPerThreadgroup < 128 ||
            precompute_i8_row_params.threadExecutionWidth != 32 || precompute_i8_row_params.maxTotalThreadsPerThreadgroup < 256 ||
            decode_i8_with_params.threadExecutionWidth != 32 || decode_i8_with_params.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_E_UNSUPPORTED;
        pipelines = @[ gemv_f32_default, gemv_f32_precise, gemv_f32_precise_f32_to_f16,
                       gemv_f32_precise_f16_to_f32, gemv_f32_precise_f16_io,
                       decode_f32_stored, decode_f32_rot_in,
                       decode_f32_stored_T, decode_f32_rot_in_T,
                       decode_f16_stored, decode_f16_rot_in,
                       precompute_i8_row_params, decode_i8_with_params,
                       gemm_f32_batch8, gemv_f32_opt, gemm_f16_mma,
                       (gemm_f16_tensor ? (id)gemm_f16_tensor : (id)[NSNull null]),
                       (gemv_f16_fast ? (id)gemv_f16_fast : (id)[NSNull null]),
                       gemv_f32_opt_rot_in ];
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
    w->gemm_f32_batch8 = pipelines[13];
    w->gemv_f32_opt = pipelines[14];
    w->gemm_f16_mma = pipelines[15];
    w->gemm_f16_tensor = (pipelines[16] != [NSNull null]) ? pipelines[16] : nil;
    w->gemv_f16_fast = (pipelines[17] != [NSNull null]) ? pipelines[17] : nil;
    w->gemv_f32_opt_rot_in = pipelines[18];
    return FTQ_OK;
}

ftq_status specialize_moe(ftq_metal_ctx *c, uint16_t nc, uint16_t fb, uint32_t lutEntries,
                          Pipeline *out_gemv, Pipeline *out_gemv_norot, Pipeline *out_mma, Pipeline *out_tensor) {
    std::lock_guard<std::mutex> guard(c->lock);
    uint32_t shift = lutEntries == 1024u ? 21u : 22u, mask = lutEntries - 1u;
    bool var = false;
    uint32_t tiles = 0u;
    NSNumber *key = @((uint64_t(lutEntries) << 12) | (uint64_t(nc) << 4) | fb);
    NSArray *pipelines = c->moeCache[key];
    if (!pipelines) {
        MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
        [v setConstantValue:&nc type:MTLDataTypeUShort atIndex:0];
        [v setConstantValue:&fb type:MTLDataTypeUShort atIndex:1];
        [v setConstantValue:&var type:MTLDataTypeBool atIndex:2];
        [v setConstantValue:&shift type:MTLDataTypeUInt atIndex:3];
        [v setConstantValue:&mask type:MTLDataTypeUInt atIndex:4];
        [v setConstantValue:&tiles type:MTLDataTypeUInt atIndex:5];
        Pipeline moe_gemv_uniform = pipeline(c, c->librarySafe, @"moe_gemv_f32_uniform", v);
        Pipeline moe_gemv_uniform_norot = pipeline(c, c->librarySafe, @"moe_gemv_f32_uniform_norot", v);
        Pipeline moe_mma_uniform  = pipeline(c, c->libraryFast, @"moe_grouped_f16_mma_uniform", v);
        Pipeline moe_tensor_uniform = (c->hasTensor && c->libraryTensor)
                                          ? pipeline(c, c->libraryTensor, @"moe_grouped_f16_tensor_uniform", v)
                                          : nil;
        if (moe_tensor_uniform && (moe_tensor_uniform.threadExecutionWidth != 32 || moe_tensor_uniform.maxTotalThreadsPerThreadgroup < 128))
            moe_tensor_uniform = nil;
        if (!moe_gemv_uniform || !moe_gemv_uniform_norot || !moe_mma_uniform) return FTQ_E_BACKEND;
        if (moe_gemv_uniform.threadExecutionWidth != 32 || moe_gemv_uniform.maxTotalThreadsPerThreadgroup < 128 ||
            moe_gemv_uniform_norot.threadExecutionWidth != 32 || moe_gemv_uniform_norot.maxTotalThreadsPerThreadgroup < 128 ||
            moe_mma_uniform.threadExecutionWidth != 32 || moe_mma_uniform.maxTotalThreadsPerThreadgroup < 128)
            return FTQ_E_UNSUPPORTED;
        pipelines = @[ moe_gemv_uniform, moe_mma_uniform, (moe_tensor_uniform ? (id)moe_tensor_uniform : (id)[NSNull null]),
                       moe_gemv_uniform_norot ];
        c->moeCache[key] = pipelines;
    }
    *out_gemv = pipelines[0];
    *out_mma  = pipelines[1];
    *out_tensor = (pipelines[2] != [NSNull null]) ? pipelines[2] : nil;
    *out_gemv_norot = pipelines[3];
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
        bool need_handler = false;
        FTQCmdScratchBatch *batch = nil;
        {
            std::lock_guard<std::mutex> g(pool->mu);
            batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
            if (!batch) {
                batch = [FTQCmdScratchBatch new];
                objc_setAssociatedObject(cmd, &kCmdScratchBatchKey, batch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                need_handler = true;
            }
            batch->bufs.push_back(buf);
        }
        if (need_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                pool->recycleBatch(batch);
            }];
        }
    }
    return buf;
}

Encoder acquire_encoder(const ftq_metal_ctx *c, Command cmd, bool *out_owned, bool *out_concurrent) {
    if (c && c->scratch_pool && cmd) {
        std::lock_guard<std::mutex> g(c->scratch_pool->mu);
        FTQCmdScratchBatch *batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
        if (batch && batch->borrowedEnc != nil) {
            *out_owned = false;
            *out_concurrent = batch->borrowedConcurrent;
            return batch->borrowedEnc;
        }
    }
    *out_owned = true;
    *out_concurrent = false;
    return [cmd computeCommandEncoder];
}

inline void stage_barrier(Encoder e, bool concurrent, id<MTLResource> r0, id<MTLResource> r1 = nil) {
    if (!concurrent) return;
    if (r0 && r1) {
        id<MTLResource> res[2] = {r0, r1};
        [e memoryBarrierWithResources:res count:2u];
    } else if (r0) {
        [e memoryBarrierWithResources:&r0 count:1u];
    }
}

ftq_status finish(Command cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? FTQ_OK : FTQ_E_BACKEND;
}

void dispatch_end(Encoder e, bool owned, size_t x, size_t y, unsigned threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    if (owned) [e endEncoding];
}

// Threads per TG for the split-K GEMV kernels: grow SGs per TG until the grid holds about kGemvTargetSgs SGs
// (memory-level parallelism for the latency-bound M=1 chain), keeping >= 2 tiles per half-SG, 4..16 SGs, and
// the pipeline limit.
// Threads per TG for the split-K GEMV kernels: grow SGs per TG until the grid holds about target_sgs SGs
// (memory-level parallelism for the latency-bound M=1 chain), keeping >= min_tiles_per_sg tiles per half-SG,
// 4..16 SGs, and the pipeline limit.
unsigned split_k_threads(Pipeline p, uint32_t k_tiles, uint32_t groups, uint32_t target_sgs, uint32_t min_tiles_per_sg) {
    const uint32_t g = std::max<uint32_t>(groups, 1u);
    uint32_t want = (target_sgs + g - 1u) / g;
    uint32_t nsg = std::clamp<uint32_t>(std::min<uint32_t>(want, k_tiles / min_tiles_per_sg), 4u, 16u);
    nsg = std::min<uint32_t>(nsg, uint32_t(p.maxTotalThreadsPerThreadgroup / 32u));
    return 32u * std::max<uint32_t>(nsg, 1u);
}

// Dense M=1 GEMV (gemv_f32_opt*): about 2048 SGs, >= 2 tiles per half-SG (2048 beat 1024 by 5-20% on M5 Ultra).
unsigned gemv_split_threads(Pipeline p, uint32_t k_tiles, uint32_t groups) {
    return split_k_threads(p, k_tiles, groups, 2048u, 4u);
}

// MoE decode GEMV: each TG is one (pair, tile-row); about 4096 SGs, >= 1 tile per half-SG.
unsigned moe_gemv_split_threads(Pipeline p, uint32_t k_tiles, uint32_t groups) {
    return split_k_threads(p, k_tiles, groups, 4096u, 2u);
}

void dispatch(Encoder e, size_t x, size_t y, unsigned threads) {
    dispatch_end(e, true, x, y, threads);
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
    const bool use_opt = (preciseOnly || !b.halfSafe);
    id<MTLComputePipelineState> pso = use_opt ? w->gemv_f32_opt : w->gemv_f32_default;
    const unsigned gemv_threads = use_opt ? 128u : 512u;
    const uint32_t gemv_groups = w->pr / 16u;
    [e setComputePipelineState:pso];
    [e setBuffer:payload offset:offset atIndex:0];
    [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
    [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
    [e setBuffer:w->scales offset:0 atIndex:3];
    [e setBuffer:b.x offset:0 atIndex:4];
    [e setBuffer:b.y offset:0 atIndex:5];
    [e setBytes:cfg length:sizeof(cfg) atIndex:6];
    if (!use_opt) [e setBuffer:w->lut32 offset:0 atIndex:7];
    dispatch(e, gemv_groups, 1, gemv_threads);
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
        NSString *mainSource = [NSString stringWithFormat:@"%s\n%s", shader_common, shader_main];
        c->librarySafe = [c->device newLibraryWithSource:mainSource
                                             options:options
                                               error:&error];
        if (!c->librarySafe) {
            NSLog(@"FTQ Metal shader compilation: %@", error);
            return FTQ_E_BACKEND;
        }
        c->libraryFast = [c->device newLibraryWithSource:mainSource
                                                 options:[MTLCompileOptions new] error:&error];
        if (!c->libraryFast) {
            NSLog(@"FTQ Metal fast shader compilation: %@", error);
            return FTQ_E_BACKEND;
        }
        if ([c->device supportsFamily:(MTLGPUFamily)1010] && [c->device supportsFamily:(MTLGPUFamily)5002]) {
            MTLCompileOptions *tOpts = [MTLCompileOptions new];
            tOpts.languageVersion = (MTLLanguageVersion)(4u << 16);
            NSString *tensorSource = [NSString stringWithFormat:@"%s\n%s", shader_common, shader_tensor];
            NSError *tErr = nil;
            id<MTLLibrary> tLib = [c->device newLibraryWithSource:tensorSource options:tOpts error:&tErr];
            if (tLib) {
                Pipeline groupedT = pipeline(c.get(), tLib, @"moe_grouped_f16_tensor");
                if (groupedT && groupedT.threadExecutionWidth == 32 && groupedT.maxTotalThreadsPerThreadgroup >= 128) {
                    c->libraryTensor = tLib;
                    c->moeGroupedF16Tensor = groupedT;
                    c->hasTensor = true;
                }
            } else if (tErr) {
                NSLog(@"FTQ Metal tensor shader compilation: %@", tErr);
            }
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
        c->f32StridedPadFwhtBatch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_batch");
        c->f32StridedPadFwhtScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_fwht_scale_f16_batch");
        c->fwht128BatchF32CropStrided = pipeline(c.get(), c->librarySafe, @"fwht128_batch_f32_crop_strided");
        c->f32Copy2d = pipeline(c.get(), c->librarySafe, @"f32_copy_2d");
        c->moeFwhtPrePairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_pre_pairs_f32");
        c->moeGemmF32Pairs = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs");
        c->moeGemmF32PairsNorot = pipeline(c.get(), c->librarySafe, @"moe_gemm_f32_pairs_norot");
        c->moeFwhtPostPairsF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_pairs_f32");
        c->moeZeroU32 = pipeline(c.get(), c->libraryFast, @"moe_zero_u32");
        c->moeHistPairs = pipeline(c.get(), c->libraryFast, @"moe_hist_pairs");
        c->moeScanEmitTiles = pipeline(c.get(), c->libraryFast, @"moe_scan_emit_tiles");
        c->moeScatterPairs = pipeline(c.get(), c->libraryFast, @"moe_scatter_pairs");
        c->moeRouteMapTiles = pipeline(c.get(), c->libraryFast, @"moe_route_map_tiles");
        c->moePrepSortedF16 = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16");
        c->moeZeroMissingF32 = pipeline(c.get(), c->libraryFast, @"moe_zero_missing_f32");
        c->moeGroupedF16Mma = pipeline(c.get(), c->libraryFast, @"moe_grouped_f16_mma");
        c->moeFwhtPostSortedF32 = pipeline(c.get(), c->librarySafe, @"moe_fwht_post_sorted_f32");
        c->moeCache = [NSMutableDictionary new];
        // Optional unrotated single-pass activation prep (falls back to the rotation-capable kernels when absent).
        c->f32StridedPadScaleF16Batch = pipeline(c.get(), c->librarySafe, @"f32_strided_pad_scale_f16_batch");
        c->moePrepSortedF16Norot = pipeline(c.get(), c->librarySafe, @"moe_prep_sorted_f16_norot");
        if (c->f32StridedPadScaleF16Batch && (c->f32StridedPadScaleF16Batch.threadExecutionWidth != 32 ||
                                              c->f32StridedPadScaleF16Batch.maxTotalThreadsPerThreadgroup < 128))
            c->f32StridedPadScaleF16Batch = nil;
        if (c->moePrepSortedF16Norot && (c->moePrepSortedF16Norot.threadExecutionWidth != 32 ||
                                         c->moePrepSortedF16Norot.maxTotalThreadsPerThreadgroup < 128))
            c->moePrepSortedF16Norot = nil;
        if (!c->queue || !c->fwht || !c->fwht16 || !c->fwhtColsF32 ||
            !c->fwhtColsFromTToF16 || !c->f16ToF32Pad || !c->f16ToF32PadFwht || !c->fwht128F32ToF16 ||
            !c->f32Pad || !c->f32PadFwht || !c->fwht128F32Crop ||
            !c->f32StridedPadFwhtBatch || !c->f32StridedPadFwhtScaleF16Batch || !c->fwht128BatchF32CropStrided ||
            !c->f32Copy2d || !c->moeFwhtPrePairsF32 || !c->moeGemmF32Pairs || !c->moeGemmF32PairsNorot ||
            !c->moeFwhtPostPairsF32 ||
            !c->moeZeroU32 || !c->moeHistPairs || !c->moeScanEmitTiles || !c->moeScatterPairs || !c->moeRouteMapTiles ||
            !c->moePrepSortedF16 || !c->moeZeroMissingF32 || !c->moeGroupedF16Mma || !c->moeFwhtPostSortedF32)
            return FTQ_E_BACKEND;
        if (c->fwht.threadExecutionWidth != 32 || c->fwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht16.threadExecutionWidth != 32 || c->fwht16.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwhtColsF32.threadExecutionWidth != 32 || c->fwhtColsF32.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwhtColsFromTToF16.threadExecutionWidth != 32 || c->fwhtColsFromTToF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->f16ToF32PadFwht.threadExecutionWidth != 32 || c->f16ToF32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32ToF16.threadExecutionWidth != 32 || c->fwht128F32ToF16.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32PadFwht.threadExecutionWidth != 32 || c->f32PadFwht.maxTotalThreadsPerThreadgroup < 256 ||
            c->fwht128F32Crop.threadExecutionWidth != 32 || c->fwht128F32Crop.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtBatch.threadExecutionWidth != 32 || c->f32StridedPadFwhtBatch.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32StridedPadFwhtScaleF16Batch.threadExecutionWidth != 32 || c->f32StridedPadFwhtScaleF16Batch.maxTotalThreadsPerThreadgroup < 128 ||
            c->fwht128BatchF32CropStrided.threadExecutionWidth != 32 || c->fwht128BatchF32CropStrided.maxTotalThreadsPerThreadgroup < 256 ||
            c->f32Copy2d.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeFwhtPrePairsF32.threadExecutionWidth != 32 || c->moeFwhtPrePairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGemmF32Pairs.threadExecutionWidth != 32 || c->moeGemmF32Pairs.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeGemmF32PairsNorot.threadExecutionWidth != 32 || c->moeGemmF32PairsNorot.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostPairsF32.threadExecutionWidth != 32 || c->moeFwhtPostPairsF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeZeroU32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeHistPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScanEmitTiles.threadExecutionWidth != 32 || c->moeScanEmitTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeScatterPairs.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeRouteMapTiles.threadExecutionWidth != 32 || c->moeRouteMapTiles.maxTotalThreadsPerThreadgroup < 256 ||
            c->moePrepSortedF16.threadExecutionWidth != 32 || c->moePrepSortedF16.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeZeroMissingF32.maxTotalThreadsPerThreadgroup < 256 ||
            c->moeGroupedF16Mma.threadExecutionWidth != 32 || c->moeGroupedF16Mma.maxTotalThreadsPerThreadgroup < 128 ||
            c->moeFwhtPostSortedF32.threadExecutionWidth != 32 || c->moeFwhtPostSortedF32.maxTotalThreadsPerThreadgroup < 256)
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

ftq_status ftq_metal_set_encoder(ftq_metal_ctx *c, void *mtl_cmd_buf, void *mtl_compute_encoder, uint32_t is_concurrent) {
    if (!c || !mtl_cmd_buf)
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        if (cmd.device != c->device)
            return FTQ_E_INVALID_ARG;
        id<MTLComputeCommandEncoder> enc =
            mtl_compute_encoder ? (__bridge id<MTLComputeCommandEncoder>)mtl_compute_encoder : nil;
        if (enc && enc.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (!c->scratch_pool)
            return FTQ_E_BACKEND;
        std::shared_ptr<ScratchPool> pool = c->scratch_pool;
        bool need_handler = false;
        FTQCmdScratchBatch *batch = nil;
        {
            std::lock_guard<std::mutex> g(pool->mu);
            batch = (FTQCmdScratchBatch *)objc_getAssociatedObject(cmd, &kCmdScratchBatchKey);
            if (!enc) {
                if (batch) {
                    batch->borrowedEnc = nil;
                    batch->borrowedConcurrent = false;
                }
                return FTQ_OK;
            }
            if (!batch) {
                batch = [FTQCmdScratchBatch new];
                objc_setAssociatedObject(cmd, &kCmdScratchBatchKey, batch, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                need_handler = true;
            }
            batch->borrowedEnc = enc;
            batch->borrowedConcurrent = (is_concurrent != 0u);
        }
        if (need_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer>) {
                pool->recycleBatch(batch);
            }];
        }
        return FTQ_OK;
    }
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
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f16_fast];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            dispatch_end(e, enc_owned, w->pr / 16, 1, 512);
            return FTQ_OK;
        }
        uint32_t cfg[2] = {w->pc / 16u, w->outSigns ? w->pr : w->fmt.rows};
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && (off_x & 7u) == 0u &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * 2u, 8u)) {
            if (!w->outSigns) {
                bool enc_owned = true, enc_conc = false;
                Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
                if (!e) return FTQ_E_BACKEND;
                [e setComputePipelineState:w->gemv_f32_precise_f16_io];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:bx offset:off_x atIndex:4];
                [e setBuffer:by offset:off_y atIndex:5];
                [e setBytes:cfg length:sizeof(cfg) atIndex:6];
                [e setBuffer:w->lut32 offset:0 atIndex:7];
                dispatch_end(e, enc_owned, w->pr / 16, 1, 256);
                return FTQ_OK;
            }
            Buffer yf = checkout_scratch(c, cmd, size_t(w->pr) * 4u);
            if (!yf) return FTQ_E_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f32_precise_f16_to_f32];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:yf offset:0 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32ToF16];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            dispatch_end(e, enc_owned, (w->pr / 128u + 7u) / 8u, 1u, 256u);
            return FTQ_OK;
        }
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * 4u);
        if (!xf) return FTQ_E_OUT_OF_MEMORY;
        Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * 4u) : nil;
        if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;
        {
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f16ToF32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pc / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [e setComputePipelineState:c->f16ToF32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((w->pc + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        stage_barrier(e, enc_conc, xf);
        {
            [e setComputePipelineState:(w->outSigns ? w->gemv_f32_precise : w->gemv_f32_precise_f32_to_f16)];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0 : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBuffer:w->lut32 offset:0 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        if (w->outSigns) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32ToF16];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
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
        const uint32_t out_rows_lim = w->outSigns ? w->pr : w->fmt.rows;
        const uint32_t cfg[2] = {w->pc / 16u, out_rows_lim};
        const uint32_t gemv_groups = (out_rows_lim + 15u) / 16u;

        // Fast direct path: consume bx directly without extra padding/rotation when 16B aligned and non-overlapping.
        if (!w->inSigns && !overlap && w->pc == w->fmt.cols && aligned_x16 &&
            check_mtl_span(bx, c->device, off_x, size_t(w->pc) * sizeof(float), 16u)) {
            Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
            if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;
            [e setComputePipelineState:w->gemv_f32_opt];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0u : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(gemv_split_threads(w->gemv_f32_opt, cfg[0], gemv_groups), 1u, 1u)];
            if (w->outSigns) {
                stage_barrier(e, enc_conc, yf);
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32Crop];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        // Fused FWHT128_in + GEMV fast path when input/output do not alias (no intermediate xf scratch or barrier).
        if (w->inSigns && !overlap && w->gemv_f32_opt_rot_in) {
            Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
            if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;
            const uint32_t rcfg[4] = {w->pc / 16u, out_rows_lim, w->fmt.cols, w->pc};
            [e setComputePipelineState:w->gemv_f32_opt_rot_in];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:5];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0u : off_y) atIndex:6];
            [e setBytes:rcfg length:sizeof(rcfg) atIndex:7];
            const unsigned rot_threads = gemv_split_threads(w->gemv_f32_opt_rot_in, rcfg[0], gemv_groups);
            [e setThreadgroupMemoryLength:(rot_threads / 32u) * 128u * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(rot_threads, 1u, 1u)];
            if (w->outSigns) {
                stage_barrier(e, enc_conc, yf);
                uint32_t ocfg[2] = {w->fmt.rows, w->pr};
                [e setComputePipelineState:c->fwht128F32Crop];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        // Stage/rotate x into 16B-aligned scratch when padding, input rotation, or x/y aliasing is present.
        Buffer xf = checkout_scratch(c, cmd, size_t(w->pc) * sizeof(float));
        if (!xf) return FTQ_E_OUT_OF_MEMORY;
        Buffer yf = w->outSigns ? checkout_scratch(c, cmd, size_t(w->pr) * sizeof(float)) : nil;
        if (w->outSigns && !yf) return FTQ_E_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;
        {
            uint32_t xcfg[2] = {w->fmt.cols, w->pc};
            if (w->inSigns) {
                [e setComputePipelineState:c->f32PadFwht];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->pc / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else {
                [e setComputePipelineState:c->f32Pad];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:xf offset:0 atIndex:1];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake((w->pc + 255u) / 256u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }
        stage_barrier(e, enc_conc, xf);
        {
            [e setComputePipelineState:w->gemv_f32_opt];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
            [e setBuffer:w->scales offset:0 atIndex:3];
            [e setBuffer:xf offset:0 atIndex:4];
            [e setBuffer:(w->outSigns ? yf : by) offset:(w->outSigns ? 0u : off_y) atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(gemv_groups, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(gemv_split_threads(w->gemv_f32_opt, cfg[0], gemv_groups), 1u, 1u)];
        }
        if (w->outSigns) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[2] = {w->fmt.rows, w->pr};
            [e setComputePipelineState:c->fwht128F32Crop];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((w->pr / 128u + 7u) / 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

ftq_status ftq_metal_encode_gemm_f32(ftq_metal_ctx *c, const ftq_metal_tensor *w,
                                     void *mtl_cmd_buf, uint32_t batch,
                                     void *mtl_buf_x, size_t off_x,
                                     ptrdiff_t x_row_stride_bytes,
                                     void *mtl_buf_y, size_t off_y,
                                     ptrdiff_t y_row_stride_bytes,
                                     uint32_t gemm_flags) {
    if (!c || !w || w->owner != c || !mtl_cmd_buf)
        return FTQ_E_INVALID_ARG;
    if ((gemm_flags & ~(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)) != 0u)
        return FTQ_E_UNSUPPORTED;
    if (x_row_stride_bytes < 0 || y_row_stride_bytes < 0)
        return FTQ_E_INVALID_ARG;
    if ((x_row_stride_bytes & 3) != 0 || (y_row_stride_bytes & 3) != 0)
        return FTQ_E_BAD_ALIGNMENT;
    const ptrdiff_t ld_x = (x_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.cols)
                                                     : (x_row_stride_bytes / ptrdiff_t(sizeof(float)));
    const ptrdiff_t ld_y = (y_row_stride_bytes == 0) ? ptrdiff_t(w->fmt.rows)
                                                     : (y_row_stride_bytes / ptrdiff_t(sizeof(float)));
    if (ld_x < ptrdiff_t(w->fmt.cols) || ld_y < ptrdiff_t(w->fmt.rows))
        return FTQ_E_INVALID_ARG;
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        if (cmd.device != c->device)
            return FTQ_E_INVALID_ARG;
        if (batch == 0u)
            return FTQ_OK;
        if (batch > UINT32_MAX - 15u)
            return FTQ_E_BAD_SHAPE;
        if (!mtl_buf_x || !mtl_buf_y)
            return FTQ_E_INVALID_ARG;

        size_t x_span = 0u, y_span = 0u;
        if (!compute_2d_span(batch, w->fmt.cols, sizeof(float), ptrdiff_t(ld_x) * ptrdiff_t(sizeof(float)), &x_span) ||
            !compute_2d_span(batch, w->fmt.rows, sizeof(float), ptrdiff_t(ld_y) * ptrdiff_t(sizeof(float)), &y_span))
            return FTQ_E_BAD_SHAPE;

        id<MTLBuffer> bx = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (bx.device != c->device || by.device != c->device)
            return FTQ_E_INVALID_ARG;
        if ((off_x & 3u) != 0u || (off_y & 3u) != 0u)
            return FTQ_E_BAD_ALIGNMENT;
        if (!check_mtl_span(bx, c->device, off_x, x_span, 4u) ||
            !check_mtl_span(by, c->device, off_y, y_span, 4u))
            return FTQ_E_BUFFER_TOO_SMALL;

        if (batch == 1u) {
            return ftq_metal_encode_gemv_f32(c, w, mtl_cmd_buf, mtl_buf_x, off_x, mtl_buf_y, off_y);
        }

        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, (uint64_t)x_span,
                                                               (uint64_t)off_y, (uint64_t)y_span);
        const bool need_y_scratch = (w->outSigns != nil) || overlap;
        const bool use_mma = (batch > 8u) && ((gemm_flags & FTQ_GEMM_ALLOW_FP16) != 0u);
        const uint32_t yf_row_stride = w->outSigns ? w->pr : w->fmt.rows;

        Buffer yf = nil;
        if (need_y_scratch) {
            size_t yf_elems = 0u, yf_bytes = 0u;
            if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)yf_row_stride, &yf_elems) ||
                !ftq_internal::safe_mul_size(yf_elems, sizeof(float), &yf_bytes))
                return FTQ_E_BAD_SHAPE;
            yf = checkout_scratch(c, cmd, yf_bytes);
            if (!yf) return FTQ_E_OUT_OF_MEMORY;
        }

        if (use_mma) {
            size_t xf_elems = 0u, xf_bytes = 0u, xs_bytes = 0u;
            if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->pc, &xf_elems) ||
                !ftq_internal::safe_mul_size(xf_elems, sizeof(uint16_t), &xf_bytes) ||
                !ftq_internal::safe_mul_size((size_t)batch, sizeof(float), &xs_bytes))
                return FTQ_E_BAD_SHAPE;
            Buffer x_f16 = checkout_scratch(c, cmd, xf_bytes);
            Buffer x_scales = checkout_scratch(c, cmd, xs_bytes);
            if (!x_f16 || !x_scales) return FTQ_E_OUT_OF_MEMORY;

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;
            {
                uint32_t xcfg[4] = {w->fmt.cols, w->pc, batch, w->inSigns ? 1u : 0u};
                uint64_t ld_x_u64 = (uint64_t)ld_x;
                const bool prep_norot = !w->inSigns && w->pc <= 4096u && c->f32StridedPadScaleF16Batch;
                [e setComputePipelineState:(prep_norot ? c->f32StridedPadScaleF16Batch : c->f32StridedPadFwhtScaleF16Batch)];
                [e setBuffer:bx offset:off_x atIndex:0];
                [e setBuffer:x_f16 offset:0 atIndex:1];
                [e setBuffer:x_scales offset:0 atIndex:2];
                [e setBuffer:(w->inSigns ? w->inSigns : bx) offset:(w->inSigns ? w->inSignsOffset : off_x) atIndex:3];
                [e setBytes:xcfg length:sizeof(xcfg) atIndex:4];
                [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(batch, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            stage_barrier(e, enc_conc, x_f16, x_scales);
            {
                uint32_t out_rows_lim = w->outSigns ? w->pr : w->fmt.rows;
                uint32_t cfg[4] = {w->pc / 16u, out_rows_lim, batch, 0u};
                uint32_t dims_pad[2] = {w->pc, w->pr};
                uint64_t ld_y_u64 = need_y_scratch ? (uint64_t)yf_row_stride : (uint64_t)ld_y;
                const bool use_tensor = (w->gemm_f16_tensor != nil);
                const uint32_t tile_m = use_tensor ? 64u : 32u;
                [e setComputePipelineState:(use_tensor ? w->gemm_f16_tensor : w->gemm_f16_mma)];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lutHalf2 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:x_f16 offset:0 atIndex:4];
                [e setBuffer:x_scales offset:0 atIndex:5];
                [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:6];
                [e setBytes:cfg length:sizeof(cfg) atIndex:7];
                [e setBytes:dims_pad length:sizeof(dims_pad) atIndex:8];
                [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake((out_rows_lim + 63u) / 64u, (batch + tile_m - 1u) / tile_m, 1u)
                  threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            if (w->outSigns) {
                stage_barrier(e, enc_conc, yf);
                uint32_t ocfg[4] = {w->fmt.rows, w->pr, batch, 0u};
                uint64_t ld_y_u64 = (uint64_t)ld_y;
                [e setComputePipelineState:c->fwht128BatchF32CropStrided];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
                [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
                [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(w->pr / 128u, (batch + 7u) / 8u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            } else if (overlap) {
                stage_barrier(e, enc_conc, yf);
                uint32_t dims[2] = {w->fmt.rows, batch};
                uint64_t strides[2] = {(uint64_t)yf_row_stride, (uint64_t)ld_y};
                [e setComputePipelineState:c->f32Copy2d];
                [e setBuffer:yf offset:0 atIndex:0];
                [e setBuffer:by offset:off_y atIndex:1];
                [e setBytes:dims length:sizeof(dims) atIndex:2];
                [e setBytes:strides length:sizeof(strides) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 15u) / 16u, (batch + 15u) / 16u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        Buffer xf = nil;
        if (w->inSigns) {
            size_t xf_elems = 0u, xf_bytes = 0u;
            if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->pc, &xf_elems) ||
                !ftq_internal::safe_mul_size(xf_elems, sizeof(float), &xf_bytes))
                return FTQ_E_BAD_SHAPE;
            xf = checkout_scratch(c, cmd, xf_bytes);
            if (!xf) return FTQ_E_OUT_OF_MEMORY;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;
        if (w->inSigns) {
            uint32_t xcfg[4] = {w->fmt.cols, w->pc, batch, 0u};
            uint64_t ld_x_u64 = (uint64_t)ld_x;
            [e setComputePipelineState:c->f32StridedPadFwhtBatch];
            [e setBuffer:bx offset:off_x atIndex:0];
            [e setBuffer:xf offset:0 atIndex:1];
            [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:2];
            [e setBytes:xcfg length:sizeof(xcfg) atIndex:3];
            [e setBytes:&ld_x_u64 length:sizeof(ld_x_u64) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(w->pc / 128u, (batch + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            stage_barrier(e, enc_conc, xf);
        }
        {
            uint32_t cfg[4] = {
                w->pc / 16u,
                w->inSigns ? w->pc : w->fmt.cols,
                w->outSigns ? w->pr : w->fmt.rows,
                batch,
            };
            uint64_t strides[2] = {
                w->inSigns ? (uint64_t)w->pc : (uint64_t)ld_x,
                need_y_scratch ? (uint64_t)yf_row_stride : (uint64_t)ld_y,
            };
            [e setComputePipelineState:w->gemm_f32_batch8];
            [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
            [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
            [e setBuffer:w->scales offset:0 atIndex:2];
            [e setBuffer:(xf ? xf : bx) offset:(xf ? 0u : off_x) atIndex:3];
            [e setBuffer:(yf ? yf : by) offset:(yf ? 0u : off_y) atIndex:4];
            [e setBuffer:w->lut32 offset:0 atIndex:5];
            [e setBytes:cfg length:sizeof(cfg) atIndex:6];
            [e setBytes:strides length:sizeof(strides) atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 16u, (batch + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        if (w->outSigns) {
            stage_barrier(e, enc_conc, yf);
            uint32_t ocfg[4] = {w->fmt.rows, w->pr, batch, 0u};
            uint64_t ld_y_u64 = (uint64_t)ld_y;
            [e setComputePipelineState:c->fwht128BatchF32CropStrided];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:2];
            [e setBytes:ocfg length:sizeof(ocfg) atIndex:3];
            [e setBytes:&ld_y_u64 length:sizeof(ld_y_u64) atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(w->pr / 128u, (batch + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (overlap) {
            stage_barrier(e, enc_conc, yf);
            uint32_t dims[2] = {w->fmt.rows, batch};
            uint64_t strides[2] = {(uint64_t)yf_row_stride, (uint64_t)ld_y};
            [e setComputePipelineState:c->f32Copy2d];
            [e setBuffer:yf offset:0 atIndex:0];
            [e setBuffer:by offset:off_y atIndex:1];
            [e setBytes:dims length:sizeof(dims) atIndex:2];
            [e setBytes:strides length:sizeof(strides) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((w->fmt.rows + 15u) / 16u, (batch + 15u) / 16u, 1u)
              threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        }
        if (enc_owned) [e endEncoding];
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
                                         bool padded, ftq_status *out_err,
                                         bool *out_ran_gpu_precompute = nullptr) {
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = false;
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

    bool enc_owned = true, enc_conc = false;
    Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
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
    dispatch_end(e, enc_owned, w->pr / 16u, 1u, 256u);
    if (out_ran_gpu_precompute) *out_ran_gpu_precompute = true;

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
        bool ran_gpu_precompute = false;
        Buffer params = prepare_i8_row_params_async(c, w, cmd, padded, &err, &ran_gpu_precompute);
        if (!params) return err;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;
        if (ran_gpu_precompute) stage_barrier(e, enc_conc, params);
        uint32_t cfg[4] = {w->pc / 16u, out_rows, out_cols, (uint32_t)dst_row_stride_bytes};
        [e setComputePipelineState:w->decode_i8_with_params];
        [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
        [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
        [e setBuffer:w->lut32 offset:0 atIndex:2];
        [e setBuffer:params offset:0 atIndex:3];
        [e setBuffer:bq offset:off_q8 atIndex:4];
        [e setBuffer:bs offset:off_scales atIndex:5];
        [e setBytes:cfg length:sizeof(cfg) atIndex:6];
        dispatch_end(e, enc_owned, (w->pc / 16u + 7u) / 8u, w->pr / 16u, 128u);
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
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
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
            dispatch_end(e, enc_owned, (tiles + 7u) / 8u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        if (w->inSigns && !w->outSigns) {
            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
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
            dispatch_end(e, enc_owned, w->pc / 128u, w->pr / 16u, 128u);
            return FTQ_OK;
        }
        size_t elements = size_t(w->pr) * w->pc;
        Buffer a_T = (elements <= c->device.maxBufferLength / 4u)
                         ? checkout_scratch(c, cmd, elements * 4u)
                         : nil;
        if (!a_T) return FTQ_E_OUT_OF_MEMORY;
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;
        {
            uint32_t dims[2] = {w->pc / 16u, w->pr};
            if (w->inSigns) {
                [e setComputePipelineState:w->decode_f32_rot_in_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:w->inSigns offset:w->inSignsOffset atIndex:4];
                [e setBuffer:a_T offset:0 atIndex:5];
                [e setBytes:dims length:sizeof(dims) atIndex:6];
            } else {
                [e setComputePipelineState:w->decode_f32_stored_T];
                [e setBuffer:w->payload offset:w->payload_offset_bytes atIndex:0];
                [e setBuffer:w->tile_row_rates offset:0 atIndex:1];
                [e setBuffer:w->lut32 offset:0 atIndex:2];
                [e setBuffer:w->scales offset:0 atIndex:3];
                [e setBuffer:a_T offset:0 atIndex:4];
                [e setBytes:dims length:sizeof(dims) atIndex:5];
            }
            [e dispatchThreadgroups:MTLSizeMake((dims[0] + 7u) / 8u, w->pr / 16u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        stage_barrier(e, enc_conc, a_T);
        uint32_t cfg[4] = {w->pc, out_rows, out_cols, stride_elems};
        uint32_t pr = w->pr;
        [e setComputePipelineState:c->fwhtColsFromTToF16];
        [e setBuffer:a_T offset:0 atIndex:0];
        [e setBuffer:w->outSigns offset:w->outSignsOffset atIndex:1];
        [e setBuffer:bf offset:off_f16 atIndex:2];
        [e setBytes:cfg length:sizeof(cfg) atIndex:3];
        [e setBytes:&pr length:sizeof(pr) atIndex:4];
        dispatch_end(e, enc_owned, w->pr / 128u, (w->pc + 31u) / 32u, 128u);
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
        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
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
            dispatch_end(e, enc_owned, (blocks_per_line + 7u) / 8u, 1u, 256u);
        } else {
            dispatch_end(e, enc_owned, blocks_per_line, (batch + 7u) / 8u, 256u);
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

ftq_status ftq_metal_moe_table_from_blob_buffer(
    ftq_metal_ctx *c, uint32_t n_slots, const uint8_t *host_headers64,
    void *mtl_buf, size_t base_byte_offset, uint64_t blob_stride_bytes,
    ftq_metal_moe_table **out_table) {
    if (!out_table) return FTQ_E_INVALID_ARG;
    *out_table = nullptr;
    if (!c || n_slots == 0u || !host_headers64 || !mtl_buf) return FTQ_E_INVALID_ARG;
    if ((base_byte_offset & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;
    if (blob_stride_bytes != 0ull) {
        if (blob_stride_bytes < 64ull) return FTQ_E_INVALID_ARG;
        if ((blob_stride_bytes & 7ull) != 0ull) return FTQ_E_BAD_ALIGNMENT;
    }
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buf;
        if (buf.device != c->device) return FTQ_E_INVALID_ARG;
        if (buf.storageMode != MTLStorageModeShared) return FTQ_E_UNSUPPORTED;
        const uint8_t *base_ptr = static_cast<const uint8_t *>(buf.contents);
        if (!base_ptr) return FTQ_E_UNSUPPORTED;
        if (base_byte_offset > buf.length) return FTQ_E_BUFFER_TOO_SMALL;

        std::unique_ptr<ftq_metal_moe_table> tbl(new (std::nothrow) ftq_metal_moe_table{});
        if (!tbl) return FTQ_E_OUT_OF_MEMORY;
        tbl->owner = c;
        tbl->max_slots = n_slots;
        tbl->blob_buf = buf;

        std::vector<MetalMoeSlot> h_slots(n_slots);
        std::vector<TileRowRate> h_rates;
        std::vector<float> h_scales;
        std::vector<float> h_luts;
        std::vector<uint32_t> h_luts_h2;
        struct BuiltinLutKey {
            uint8_t kind;
            uint16_t id;
            uint16_t version;
            uint64_t off_elems;
        };
        std::vector<BuiltinLutKey> builtin_luts;
        uint64_t running_off = 0ull;
        bool uniform_rate = true;
        uint16_t u_nc = 0u, u_fb = 0u;
        uint32_t u_lut_entries = 0u;

        for (uint32_t e = 0u; e < n_slots; ++e) {
            ftq_blob_layout lay{};
            ftq_status st = ftq_internal::parse_blob_header_bounded(
                host_headers64 + size_t(e) * 64u, blob_stride_bytes, &lay);
            if (st != FTQ_OK) return st;

            uint64_t rel_off = 0ull;
            if (blob_stride_bytes > 0ull) {
                if (uint64_t(e) > UINT64_MAX / blob_stride_bytes) return FTQ_E_BAD_SHAPE;
                rel_off = uint64_t(e) * blob_stride_bytes;
            } else {
                rel_off = running_off;
                if (lay.blob_bytes > UINT64_MAX - running_off) return FTQ_E_BAD_SHAPE;
                running_off += lay.blob_bytes;
            }
            if (rel_off > UINT64_MAX - base_byte_offset) return FTQ_E_BUFFER_TOO_SMALL;
            const uint64_t end_base = base_byte_offset + rel_off;
            if (end_base > buf.length || lay.blob_bytes > buf.length - end_base) {
                return FTQ_E_BUFFER_TOO_SMALL;
            }
            const size_t blob_off = size_t(base_byte_offset + rel_off);
            if ((blob_off & 7u) != 0u) return FTQ_E_BAD_ALIGNMENT;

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

            if (e == 0u) {
                tbl->rows = tv.fmt.rows;
                tbl->cols = tv.fmt.cols;
            } else if (tv.fmt.rows != tbl->rows || tv.fmt.cols != tbl->cols) {
                return FTQ_E_BAD_SHAPE;
            }
            const uint32_t pr = ftq_internal::padded_rows_for(tv.fmt);
            const uint32_t pc = ftq_internal::padded_cols_for(tv.fmt);
            if (pr < tv.fmt.rows || pc < tv.fmt.cols) return FTQ_E_BAD_SHAPE;
            tbl->pr_max = std::max(tbl->pr_max, pr);
            tbl->pc_max = std::max(tbl->pc_max, pc);
            if (tv.fmt.flags & FTQ_F_ROT_IN_128) tbl->has_rot_in = true;
            if (tv.fmt.flags & FTQ_F_ROT_OUT_128) tbl->has_rot_out = true;

            const size_t scales_off_elems = h_scales.size();
            h_scales.resize(scales_off_elems + size_t(pr));
            for (uint32_t r = 0u; r < pr; ++r) {
                float sv = ftq_internal::load_row_scale(&tv, r);
                if (!std::isfinite(sv) || sv < 0.0f) return FTQ_E_CORRUPT;
                h_scales[scales_off_elems + r] = sv;
            }

            const bool var = (tv.fmt.flags & FTQ_F_VAR_RATE) != 0u;
            const size_t row_rates_off_elems = h_rates.size();
            const uint32_t nr = pr / 16u;
            h_rates.resize(row_rates_off_elems + size_t(nr));
            ftq_rate_spec spec{};
            if (!var) ftq_rate_info(tv.fmt.rate_q3, &spec);
            uint64_t packed_payload = 0ull;
            for (uint32_t i = 0u; i < nr; ++i) {
                ftq_rate_info(var ? tv.row_meta[i].rate_q3 : tv.fmt.rate_q3, &spec);
                float delta = var ? tv.row_meta[i].fine_delta : tv.fmt.fine_delta;
                if (!std::isfinite(delta) || delta < 0.0f) return FTQ_E_CORRUPT;
                float eff_delta = delta > 0.0f ? delta : spec.default_delta;
                h_rates[row_rates_off_elems + i] = {packed_payload / 4ull, eff_delta, spec.nc, spec.fine_bits};
                packed_payload += uint64_t(pc / 16u) * spec.tile_bytes;
            }

            uint64_t lut_off_elems = 0ull;
            ftq_internal::PairLutF32 lut{};
            ftq_internal::resolve_lut_f32(&tv, lut);
            uint32_t lut_h2[FTQ_LUT_MAX_ENTRIES];
            uint32_t lut_h2_entries = 0u;
            ftq_internal::resolve_lut_half2_u32(tv.fmt.lut_kind, tv.lut, lut_h2, &lut_h2_entries);
            const bool custom_lut = (tv.fmt.flags & FTQ_F_CUSTOM_LUT) != 0u;
            bool found_builtin = false;
            if (!custom_lut) {
                for (const BuiltinLutKey &bk : builtin_luts) {
                    if (bk.kind == tv.fmt.lut_kind && bk.id == tv.fmt.lut_id && bk.version == tv.fmt.lut_version) {
                        lut_off_elems = bk.off_elems;
                        found_builtin = true;
                        break;
                    }
                }
            }
            if (!found_builtin) {
                lut_off_elems = uint64_t(h_luts.size() / 2u);
                if (!custom_lut) {
                    builtin_luts.push_back({tv.fmt.lut_kind, tv.fmt.lut_id, tv.fmt.lut_version, lut_off_elems});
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
            sl.signs_in_off_bytes = lay.signs_in_bytes ? uint64_t(blob_off + size_t(lay.signs_in_offset)) : 0ull;
            sl.signs_out_off_bytes = lay.signs_out_bytes ? uint64_t(blob_off + size_t(lay.signs_out_offset)) : 0ull;
            sl.pr = pr;
            sl.pc = pc;
            sl.flags = tv.fmt.flags & FTQ_F_ROT_BOTH_128;
            sl.lut_shift = (lut.entries == 1024u) ? 21u : 22u;
            sl.lut_mask = lut.entries - 1u;
            sl.nc = var ? 0u : spec.nc;
            sl.fine_bits = var ? 0u : spec.fine_bits;
            sl.is_var = var ? 1u : 0u;
            sl.valid = 1u;
            h_slots[e] = sl;
        }

        tbl->uniform_rate = uniform_rate;
        if (uniform_rate) {
            Pipeline gemv_u = nil, gemv_u_norot = nil, mma_u = nil, tensor_u = nil;
            ftq_status sp_st = specialize_moe(c, u_nc, u_fb, u_lut_entries, &gemv_u, &gemv_u_norot, &mma_u, &tensor_u);
            if (sp_st != FTQ_OK) return sp_st;
            tbl->moe_gemv_uniform = gemv_u;
            tbl->moe_gemv_uniform_norot = gemv_u_norot;
            tbl->moe_grouped_mma_uniform = mma_u;
            tbl->moe_grouped_tensor_uniform = tensor_u;
        }

        tbl->slots_buf = allocate(c, h_slots.size() * sizeof(MetalMoeSlot), h_slots.data());
        tbl->row_rates_pool = allocate(c, h_rates.size() * sizeof(TileRowRate), h_rates.data());
        tbl->scales_pool = allocate(c, h_scales.size() * sizeof(float), h_scales.data());
        tbl->lut_pool = allocate(c, h_luts.size() * sizeof(float), h_luts.data());
        tbl->lut_half2_pool = allocate(c, h_luts_h2.size() * sizeof(uint32_t), h_luts_h2.data());
        if (!tbl->slots_buf || !tbl->row_rates_pool || !tbl->scales_pool ||
            !tbl->lut_pool || !tbl->lut_half2_pool) {
            return FTQ_E_OUT_OF_MEMORY;
        }

        *out_table = tbl.release();
        return FTQ_OK;
    }
}

void ftq_metal_moe_table_destroy(ftq_metal_moe_table *tbl) { delete tbl; }

ftq_status ftq_metal_encode_moe_gemm_f32(
    ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, void *mtl_cmd_buf,
    const ftq_moe_gemm_desc *desc,
    void *mtl_buf_ids, size_t off_ids,
    void *mtl_buf_expert_to_slot, size_t off_expert_to_slot,
    void *mtl_buf_x, size_t off_x,
    void *mtl_buf_y, size_t off_y) {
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
    if (!c || !tbl || tbl->owner != c || !mtl_cmd_buf) return FTQ_E_INVALID_ARG;
    if ((mtl_buf_expert_to_slot != nullptr) != (desc->n_logical_experts != 0u)) return FTQ_E_INVALID_ARG;
    if (!mtl_buf_expert_to_slot && off_expert_to_slot != 0u) return FTQ_E_INVALID_ARG;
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
    @autoreleasepool {
        Command cmd = (__bridge id<MTLCommandBuffer>)mtl_cmd_buf;
        if (cmd.device != c->device) return FTQ_E_INVALID_ARG;
        if (n_tokens == 0u || top_k == 0u) return FTQ_OK;
        if (n_x_slots == 0u || (top_k % n_x_slots) != 0u) return FTQ_E_INVALID_ARG;
        if (!mtl_buf_ids || !mtl_buf_x || !mtl_buf_y) return FTQ_E_INVALID_ARG;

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

        const uint64_t tail_ids_b = uint64_t(top_k - 1u) * ids_slot_b + sizeof(int32_t);
        const uint64_t tail_x_b = uint64_t(n_x_slots - 1u) * x_slot_b + x_slot_min_b;
        const uint64_t tail_y_b = uint64_t(top_k - 1u) * y_slot_b + y_slot_min_b;
        if (n_tokens > 1u &&
            (uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_ids_b) / ids_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_x_b) / x_tok_b ||
             uint64_t(n_tokens - 1u) > (UINT64_MAX - tail_y_b) / y_tok_b)) {
            return FTQ_E_BAD_SHAPE;
        }
        const uint64_t span_ids_b = uint64_t(n_tokens - 1u) * ids_tok_b + tail_ids_b;
        const uint64_t span_x_b = uint64_t(n_tokens - 1u) * x_tok_b + tail_x_b;
        const uint64_t span_y_b = uint64_t(n_tokens - 1u) * y_tok_b + tail_y_b;
        if (span_ids_b > SIZE_MAX || span_x_b > SIZE_MAX || span_y_b > SIZE_MAX) {
            return FTQ_E_BAD_SHAPE;
        }

        size_t n_pairs_sz = 0u;
        if (!ftq_internal::safe_mul_size(size_t(n_tokens), size_t(top_k), &n_pairs_sz) ||
            n_pairs_sz > (UINT32_MAX - 256u)) {
            return FTQ_E_BAD_SHAPE;
        }
        const uint32_t n_pairs = uint32_t(n_pairs_sz);

        id<MTLBuffer> bids = (__bridge id<MTLBuffer>)mtl_buf_ids;
        id<MTLBuffer> be2s = mtl_buf_expert_to_slot ? (__bridge id<MTLBuffer>)mtl_buf_expert_to_slot : nil;
        id<MTLBuffer> bx   = (__bridge id<MTLBuffer>)mtl_buf_x;
        id<MTLBuffer> by   = (__bridge id<MTLBuffer>)mtl_buf_y;
        if (bids.device != c->device || bx.device != c->device || by.device != c->device ||
            (be2s && be2s.device != c->device)) {
            return FTQ_E_INVALID_ARG;
        }
        if ((off_ids & 3u) != 0u || (off_x & 3u) != 0u || (off_y & 3u) != 0u ||
            (be2s && (off_expert_to_slot & 3u) != 0u)) {
            return FTQ_E_BAD_ALIGNMENT;
        }
        if (!check_mtl_span(bids, c->device, off_ids, size_t(span_ids_b), 4u) ||
            !check_mtl_span(bx, c->device, off_x, size_t(span_x_b), 4u) ||
            !check_mtl_span(by, c->device, off_y, size_t(span_y_b), 4u)) {
            return FTQ_E_BUFFER_TOO_SMALL;
        }
        size_t e2s_bytes = 0u;
        if (be2s) {
            if (!ftq_internal::safe_mul_size(size_t(n_logical_experts), sizeof(int32_t), &e2s_bytes))
                return FTQ_E_BAD_SHAPE;
            if (!check_mtl_span(be2s, c->device, off_expert_to_slot, e2s_bytes, 4u))
                return FTQ_E_BUFFER_TOO_SMALL;
        }

        const bool overlap = (bx == by) &&
                             ftq_internal::byte_ranges_overlap((uint64_t)off_x, span_x_b,
                                                               (uint64_t)off_y, span_y_b);
        const bool y_aliases_routing =
            ((by == bids) && ftq_internal::byte_ranges_overlap((uint64_t)off_y, span_y_b, (uint64_t)off_ids, span_ids_b)) ||
            (be2s && (by == be2s) && ftq_internal::byte_ranges_overlap((uint64_t)off_y, span_y_b, (uint64_t)off_expert_to_slot, (uint64_t)e2s_bytes));
        if (y_aliases_routing) return FTQ_E_INVALID_ARG;
        const bool need_y_buf = tbl->has_rot_out || overlap;

        const bool use_grouped_mma =
            ((flags & FTQ_GEMM_ALLOW_FP16) != 0u) && (n_pairs > tbl->max_slots || n_tokens >= 16u);
        const bool fuse_moe_rot_in = (!use_grouped_mma && tbl->has_rot_in && !overlap);
        const uint32_t max_m_tiles =
            use_grouped_mma ? std::min<uint32_t>(n_pairs, (n_pairs / 32u) + std::min<uint32_t>(n_pairs, tbl->max_slots))
                            : 0u;

        MetalMoeArgs ma{};
        ma.n_pairs = n_pairs;
        ma.top_k = top_k;
        ma.n_x_slots = n_x_slots;
        ma.n_slots = tbl->max_slots;
        ma.n_logical_experts = n_logical_experts;
        ma.valid_rows = tbl->rows;
        ma.valid_cols = tbl->cols;
        ma.flags = flags;
        ma.ids_slot_s = ids_slot_b;
        ma.ids_tok_s = ids_tok_b;
        ma.x_slot_s = x_slot_b;
        ma.x_tok_s = x_tok_b;
        ma.y_slot_s = y_slot_b;
        ma.y_tok_s = y_tok_b;
        ma.x_is_rot_buf = (!use_grouped_mma && tbl->has_rot_in && !fuse_moe_rot_in) ? 1u : 0u;
        ma.y_is_rot_buf = need_y_buf ? 1u : 0u;
        ma.pc_max = tbl->pc_max;
        ma.pr_max = tbl->pr_max;
        ma.max_m_tiles = max_m_tiles;

        id<MTLBuffer> e2s_bind = be2s ? be2s : bids;
        const size_t  e2s_off  = be2s ? off_expert_to_slot : off_ids;

        if (use_grouped_mma) {
            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
            const size_t off_slot_count = 0u;
            const size_t off_slot_off   = align256(off_slot_count + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_slot_cur   = align256(off_slot_off + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_totals     = align256(off_slot_cur + size_t(tbl->max_slots) * sizeof(uint32_t));
            const size_t off_sorted     = align256(off_totals + 16u);
            const size_t off_mtiles     = align256(off_sorted + size_t(n_pairs) * sizeof(uint32_t));
            const size_t off_xscales    = align256(off_mtiles + size_t(max_m_tiles) * sizeof(MetalMoeTile));
            const size_t work_bytes     = align256(off_xscales + size_t(n_pairs) * sizeof(float));

            size_t xf_elems = 0u, xf_bytes = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xf_elems) ||
                !ftq_internal::safe_mul_size(xf_elems, sizeof(uint16_t), &xf_bytes))
                return FTQ_E_BAD_SHAPE;

            Buffer work = checkout_scratch(c, cmd, work_bytes);
            Buffer x_sorted_f16 = checkout_scratch(c, cmd, xf_bytes);
            if (!work || !x_sorted_f16) return FTQ_E_OUT_OF_MEMORY;

            Buffer y_rot = nil;
            if (need_y_buf) {
                size_t ye = 0u, yb = 0u;
                if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                    !ftq_internal::safe_mul_size(ye, sizeof(float), &yb))
                    return FTQ_E_BAD_SHAPE;
                y_rot = checkout_scratch(c, cmd, yb);
                if (!y_rot) return FTQ_E_OUT_OF_MEMORY;
            }

            bool enc_owned = true, enc_conc = false;
            Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
            if (!e) return FTQ_E_BACKEND;

            if (tbl->max_slots <= 256u && n_pairs <= 65536u) {
                // Single-TG fused routing (zero + histogram + scan + tile emit + scatter), 1024 threads when allowed.
                [e setComputePipelineState:c->moeRouteMapTiles];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_sorted atIndex:3];
                [e setBuffer:work offset:off_mtiles atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                const unsigned route_threads = std::clamp<unsigned>(
                    unsigned(c->moeRouteMapTiles.maxTotalThreadsPerThreadgroup) & ~31u, 256u, 1024u);
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(route_threads, 1u, 1u)];
                stage_barrier(e, enc_conc, work);
            } else {
                [e setComputePipelineState:c->moeZeroU32];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBytes:&ma.n_slots length:sizeof(ma.n_slots) atIndex:1];
                [e dispatchThreadgroups:MTLSizeMake((tbl->max_slots + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->moeHistPairs];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_count atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->moeScanEmitTiles];
                [e setBuffer:work offset:off_slot_count atIndex:0];
                [e setBuffer:work offset:off_slot_off atIndex:1];
                [e setBuffer:work offset:off_slot_cur atIndex:2];
                [e setBuffer:work offset:off_mtiles atIndex:3];
                [e setBuffer:work offset:off_totals atIndex:4];
                [e setBytes:&ma length:sizeof(ma) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);

                [e setComputePipelineState:c->moeScatterPairs];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                [e setBuffer:work offset:off_slot_off atIndex:3];
                [e setBuffer:work offset:off_slot_cur atIndex:4];
                [e setBuffer:work offset:off_sorted atIndex:5];
                [e setBytes:&ma length:sizeof(ma) atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake((n_pairs + 255u) / 256u, 1u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                stage_barrier(e, enc_conc, work);
            }

            const bool prep_norot = !tbl->has_rot_in && tbl->pc_max <= 4096u && c->moePrepSortedF16Norot;
            [e setComputePipelineState:(prep_norot ? c->moePrepSortedF16Norot : c->moePrepSortedF16)];
            [e setBuffer:work offset:off_sorted atIndex:0];
            [e setBuffer:work offset:off_totals atIndex:1];
            [e setBuffer:bids offset:off_ids atIndex:2];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:5];
            [e setBuffer:bx offset:off_x atIndex:6];
            [e setBuffer:x_sorted_f16 offset:0 atIndex:7];
            [e setBuffer:work offset:off_xscales atIndex:8];
            [e setBytes:&ma length:sizeof(ma) atIndex:9];
            [e dispatchThreadgroups:MTLSizeMake(n_pairs, 1u, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            stage_barrier(e, enc_conc, work, x_sorted_f16);

            if ((flags & FTQ_MOE_SKIP_MISSING) == 0u) {
                [e setComputePipelineState:c->moeZeroMissingF32];
                [e setBuffer:bids offset:off_ids atIndex:0];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
                [e setBuffer:by offset:off_y atIndex:3];
                [e setBytes:&ma length:sizeof(ma) atIndex:4];
                [e setBuffer:work offset:off_totals atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake((tbl->rows + 15u) / 16u, (n_pairs + 15u) / 16u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
                if (!need_y_buf) stage_barrier(e, enc_conc, by);
            }

            Pipeline grouped_pipe =
                tbl->uniform_rate
                    ? (tbl->moe_grouped_tensor_uniform ? tbl->moe_grouped_tensor_uniform : tbl->moe_grouped_mma_uniform)
                    : (c->moeGroupedF16Tensor ? c->moeGroupedF16Tensor : c->moeGroupedF16Mma);
            [e setComputePipelineState:grouped_pipe];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
            [e setBuffer:tbl->row_rates_pool offset:0 atIndex:1];
            [e setBuffer:tbl->scales_pool offset:0 atIndex:2];
            [e setBuffer:tbl->lut_half2_pool offset:0 atIndex:3];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
            [e setBuffer:work offset:off_mtiles atIndex:5];
            [e setBuffer:work offset:off_totals atIndex:6];
            [e setBuffer:work offset:off_sorted atIndex:7];
            [e setBuffer:x_sorted_f16 offset:0 atIndex:8];
            [e setBuffer:work offset:off_xscales atIndex:9];
            [e setBuffer:(y_rot ? y_rot : by) offset:(y_rot ? 0u : off_y) atIndex:10];
            [e setBytes:&ma length:sizeof(ma) atIndex:11];
            [e dispatchThreadgroups:MTLSizeMake((tbl->pr_max + 63u) / 64u, max_m_tiles, 1u)
              threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            if (need_y_buf) {
                stage_barrier(e, enc_conc, y_rot, ((flags & FTQ_MOE_SKIP_MISSING) == 0u) ? by : nil);
                const uint32_t post_blocks = tbl->has_rot_out ? (tbl->pr_max / 128u) : ((tbl->rows + 127u) / 128u);
                [e setComputePipelineState:c->moeFwhtPostSortedF32];
                [e setBuffer:work offset:off_sorted atIndex:0];
                [e setBuffer:work offset:off_totals atIndex:1];
                [e setBuffer:bids offset:off_ids atIndex:2];
                [e setBuffer:e2s_bind offset:e2s_off atIndex:3];
                [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
                [e setBuffer:tbl->blob_buf offset:0 atIndex:5];
                [e setBuffer:y_rot offset:0 atIndex:6];
                [e setBuffer:by offset:off_y atIndex:7];
                [e setBytes:&ma length:sizeof(ma) atIndex:8];
                [e dispatchThreadgroups:MTLSizeMake(post_blocks, (n_pairs + 7u) / 8u, 1u)
                  threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            if (enc_owned) [e endEncoding];
            return FTQ_OK;
        }

        Buffer x_rot = nil, y_rot = nil;
        if (tbl->has_rot_in && !fuse_moe_rot_in) {
            size_t xe = 0u, xb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pc_max), &xe) ||
                !ftq_internal::safe_mul_size(xe, sizeof(float), &xb))
                return FTQ_E_BAD_SHAPE;
            x_rot = checkout_scratch(c, cmd, xb);
            if (!x_rot) return FTQ_E_OUT_OF_MEMORY;
        }
        if (need_y_buf) {
            size_t ye = 0u, yb = 0u;
            if (!ftq_internal::safe_mul_size(size_t(n_pairs), size_t(tbl->pr_max), &ye) ||
                !ftq_internal::safe_mul_size(ye, sizeof(float), &yb))
                return FTQ_E_BAD_SHAPE;
            y_rot = checkout_scratch(c, cmd, yb);
            if (!y_rot) return FTQ_E_OUT_OF_MEMORY;
        }

        bool enc_owned = true, enc_conc = false;
        Encoder e = acquire_encoder(c, cmd, &enc_owned, &enc_conc);
        if (!e) return FTQ_E_BACKEND;

        if (tbl->has_rot_in && !fuse_moe_rot_in) {
            [e setComputePipelineState:c->moeFwhtPrePairsF32];
            [e setBuffer:bids offset:off_ids atIndex:0];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:3];
            [e setBuffer:bx offset:off_x atIndex:4];
            [e setBuffer:x_rot offset:0 atIndex:5];
            [e setBytes:&ma length:sizeof(ma) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(tbl->pc_max / 128u, (n_pairs + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            stage_barrier(e, enc_conc, x_rot);
        }

        {
            const uint32_t gemv_x = (tbl->pr_max + 15u) / 16u;
            Pipeline gemv_pipe = fuse_moe_rot_in
                                     ? (tbl->uniform_rate ? tbl->moe_gemv_uniform : c->moeGemmF32Pairs)
                                     : (tbl->uniform_rate ? tbl->moe_gemv_uniform_norot : c->moeGemmF32PairsNorot);
            const unsigned gemv_threads = moe_gemv_split_threads(gemv_pipe, tbl->pc_max / 16u, gemv_x * n_pairs);
            [e setComputePipelineState:gemv_pipe];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:0];
            [e setBuffer:tbl->row_rates_pool offset:0 atIndex:1];
            [e setBuffer:tbl->scales_pool offset:0 atIndex:2];
            [e setBuffer:tbl->lut_half2_pool offset:0 atIndex:3];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:4];
            [e setBuffer:bids offset:off_ids atIndex:5];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:6];
            [e setBuffer:(x_rot ? x_rot : bx) offset:(x_rot ? 0u : off_x) atIndex:7];
            [e setBuffer:(y_rot ? y_rot : by) offset:(y_rot ? 0u : off_y) atIndex:8];
            [e setBytes:&ma length:sizeof(ma) atIndex:9];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:10];
            if (fuse_moe_rot_in) [e setThreadgroupMemoryLength:(gemv_threads / 32u) * 128u * sizeof(float) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(gemv_x, n_pairs, 1u)
              threadsPerThreadgroup:MTLSizeMake(gemv_threads, 1u, 1u)];
        }

        if (need_y_buf) {
            stage_barrier(e, enc_conc, y_rot);
            const uint32_t post_blocks = tbl->has_rot_out ? (tbl->pr_max / 128u) : ((tbl->rows + 127u) / 128u);
            [e setComputePipelineState:c->moeFwhtPostPairsF32];
            [e setBuffer:bids offset:off_ids atIndex:0];
            [e setBuffer:e2s_bind offset:e2s_off atIndex:1];
            [e setBuffer:tbl->slots_buf offset:0 atIndex:2];
            [e setBuffer:tbl->blob_buf offset:0 atIndex:3];
            [e setBuffer:y_rot offset:0 atIndex:4];
            [e setBuffer:by offset:off_y atIndex:5];
            [e setBytes:&ma length:sizeof(ma) atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(post_blocks, (n_pairs + 7u) / 8u, 1u)
              threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        if (enc_owned) [e endEncoding];
        return FTQ_OK;
    }
}

/* ---------- Internal bridge accessors for the fused epilogue TU (ftq_metal_epilogue.mm) ---------- */
#include "ftq_metal_bridge.hpp"

namespace ftq_metal_bridge {

id<MTLDevice> ctx_device(const ftq_metal_ctx *c) {
    return c ? c->device : nil;
}

id ctx_lifetime_anchor(const ftq_metal_ctx *c) {
    return c ? (id)c->cache : nil;
}

bool ctx_has_tensor_ops(const ftq_metal_ctx *c) {
    return c && c->hasTensor && c->libraryTensor != nil;
}

id<MTLComputePipelineState> ctx_pipeline(const ftq_metal_ctx *c, CtxPipe which) {
    if (!c) return nil;
    switch (which) {
        case CtxPipe::f32_strided_pad_fwht_batch: return c->f32StridedPadFwhtBatch;
        case CtxPipe::f32_strided_pad_fwht_scale_f16_batch: return c->f32StridedPadFwhtScaleF16Batch;
        case CtxPipe::f32_strided_pad_scale_f16_batch: return c->f32StridedPadScaleF16Batch;
        case CtxPipe::moe_zero_u32: return c->moeZeroU32;
        case CtxPipe::moe_hist_pairs: return c->moeHistPairs;
        case CtxPipe::moe_scan_emit_tiles: return c->moeScanEmitTiles;
        case CtxPipe::moe_scatter_pairs: return c->moeScatterPairs;
        case CtxPipe::moe_prep_sorted_f16: return c->moePrepSortedF16;
        case CtxPipe::moe_prep_sorted_f16_norot: return c->moePrepSortedF16Norot;
        case CtxPipe::moe_zero_missing_f32: return c->moeZeroMissingF32;
        case CtxPipe::moe_route_map_tiles: return c->moeRouteMapTiles;
    }
    return nil;
}

bool tensor_view(const ftq_metal_ctx *c, const ftq_metal_tensor *w, TensorView *out) {
    if (!c || !w || w->owner != c || !out) return false;
    out->payload = w->payload;
    out->tile_row_rates = w->tile_row_rates;
    out->scales = w->scales;
    out->lut_half2 = w->lutHalf2;
    out->in_signs = w->inSigns;
    out->out_signs = w->outSigns;
    out->payload_offset_bytes = w->payload_offset_bytes;
    out->in_signs_offset = w->inSignsOffset;
    out->out_signs_offset = w->outSignsOffset;
    out->fmt = w->fmt;
    out->pr = w->pr;
    out->pc = w->pc;
    out->lut_entries = w->lutEntries;
    return true;
}

bool moe_table_view(const ftq_metal_ctx *c, const ftq_metal_moe_table *tbl, MoeTableView *out) {
    if (!c || !tbl || tbl->owner != c || !out) return false;
    out->blob = tbl->blob_buf;
    out->slots = tbl->slots_buf;
    out->row_rates_pool = tbl->row_rates_pool;
    out->scales_pool = tbl->scales_pool;
    out->lut_half2_pool = tbl->lut_half2_pool;
    out->max_slots = tbl->max_slots;
    out->rows = tbl->rows;
    out->cols = tbl->cols;
    out->pr_max = tbl->pr_max;
    out->pc_max = tbl->pc_max;
    out->has_rot_in = tbl->has_rot_in;
    out->has_rot_out = tbl->has_rot_out;
    out->uniform_rate = false;
    out->u_nc = 0u;
    out->u_fine_bits = 0u;
    out->u_lut_entries = 0u;
    if (tbl->uniform_rate && tbl->max_slots > 0u && tbl->slots_buf &&
        tbl->slots_buf.storageMode == MTLStorageModeShared && tbl->slots_buf.length >= sizeof(MetalMoeSlot)) {
        const MetalMoeSlot *s0 = static_cast<const MetalMoeSlot *>(tbl->slots_buf.contents);
        out->uniform_rate = true;
        out->u_nc = s0->nc;
        out->u_fine_bits = s0->fine_bits;
        out->u_lut_entries = s0->lut_mask + 1u;
    }
    return true;
}

id<MTLBuffer> checkout_scratch(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd, size_t bytes) {
    return ::checkout_scratch(c, cmd, bytes);
}

id<MTLComputeCommandEncoder> acquire_encoder(const ftq_metal_ctx *c, id<MTLCommandBuffer> cmd,
                                            bool *out_owned, bool *out_concurrent) {
    return ::acquire_encoder(c, cmd, out_owned, out_concurrent);
}

const char *shader_source(ShaderPart part) {
    switch (part) {
        case ShaderPart::common: return shader_common;
        case ShaderPart::main: return shader_main;
        case ShaderPart::tensor: return shader_tensor;
    }
    return nullptr;
}

} // namespace ftq_metal_bridge
