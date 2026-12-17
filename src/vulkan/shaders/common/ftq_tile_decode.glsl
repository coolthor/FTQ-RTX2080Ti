// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_TILE_DECODE_GLSL
#define FTQ_TILE_DECODE_GLSL

#include "ftq_common.glsl"

// Shared helpers for reading FTQ blob sections from BlobBuf (uint blob[])
// All byte offsets passed in push constants are multiples of 4 bytes (since .ftq sections are 16B-aligned
// and blob_buf.offset is >= 8B-aligned, aligned down to minStorageBufferOffsetAlignment >= 4).

float ftq_read_scale(uint scales_byte_off, uint scale_kind, uint r) {
    uint w_base = scales_byte_off >> 2u;
    if (scale_kind == FTQ_SCALE_FP32) {
        return uintBitsToFloat(blob[w_base + r]);
    }
    uint w = blob[w_base + (r >> 1u)];
    uint h = ((r & 1u) != 0u) ? (w >> 16u) : (w & 0xFFFFu);
    return fp16_bits_to_f32(h);
}

void ftq_read_row_meta_checked(uint blob_words, uint row_meta_byte_off, uint payload_word_off,
                               uint tr, uint check_tiles,
                               out uint abs_row_word_off, out float fine_delta, out uint nc, out uint fb,
                               out bool row_valid) {
    uint base = (row_meta_byte_off >> 2u) + tr * 4u;
    if (blob_words < 4u || base > blob_words - 4u) {
        abs_row_word_off = 0u;
        fine_delta = 0.0;
        nc = 32u;
        fb = 0u;
        row_valid = false;
        return;
    }
    uint lo = blob[base + 0u];
    uint hi = blob[base + 1u];
    uint rel_word_off = (lo >> 2u) | (hi << 30u);
    uint fd_u = blob[base + 2u];
    fine_delta = uintBitsToFloat(fd_u);
    uint word3 = blob[base + 3u];
    uint rate_q3 = word3 & 0xFFFFu;
    bool fd_nan_inf = (fd_u & 0x7F800000u) == 0x7F800000u;
    bool fd_neg = ((fd_u & 0x80000000u) != 0u) && ((fd_u & 0x7FFFFFFFu) != 0u);
    if ((hi >> 2u) != 0u || (lo & 3u) != 0u || (word3 >> 16u) != 0u ||
        fd_nan_inf || fd_neg || rate_q3 < 8u || rate_q3 > 64u) {
        abs_row_word_off = 0u;
        fine_delta = 0.0;
        nc = 32u;
        fb = 0u;
        row_valid = false;
        return;
    }
    fb = (rate_q3 < 24u) ? 0u : ((rate_q3 - 16u) >> 3u);
    nc = (rate_q3 - 8u * fb) << 1u;
    uint stride_w = (nc >> 1u) + 8u * fb;
    if (rel_word_off > blob_words || payload_word_off > blob_words - rel_word_off) {
        abs_row_word_off = 0u;
        fine_delta = 0.0;
        nc = 32u;
        fb = 0u;
        row_valid = false;
        return;
    }
    uint start_w = payload_word_off + rel_word_off;
    uint avail_w = blob_words - start_w;
    if (stride_w == 0u || check_tiles > avail_w / stride_w) {
        abs_row_word_off = 0u;
        fine_delta = 0.0;
        nc = 32u;
        fb = 0u;
        row_valid = false;
        return;
    }
    abs_row_word_off = start_w;
    row_valid = true;
}

void ftq_read_row_meta(uint row_meta_byte_off, uint tr,
                       out uint rel_word_off, out float fine_delta, out uint nc, out uint fb) {
    uint base = (row_meta_byte_off >> 2u) + tr * 4u;
    uint lo = blob[base + 0u];
    uint hi = blob[base + 1u];
    rel_word_off = (lo >> 2u) | (hi << 30u);
    fine_delta = uintBitsToFloat(blob[base + 2u]);
    uint rate_q3 = blob[base + 3u] & 0xFFFFu;
    if (rate_q3 < 8u || rate_q3 > 64u) {
        rel_word_off = 0u;
        fine_delta = 0.0;
        nc = 32u;
        fb = 0u;
        return;
    }
    fb = (rate_q3 < 24u) ? 0u : ((rate_q3 - 16u) >> 3u);
    nc = (rate_q3 - 8u * fb) << 1u;
}

float ftq_load_sign_bit_at(uint signs_byte_off, uint i) {
    uint byte_idx = signs_byte_off + (i >> 3u);
    uint w = blob[byte_idx >> 2u];
    uint b = (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
    return ((b >> (i & 7u)) & 1u) != 0u ? -1.0 : 1.0;
}

vec4 ftq_load_fwht128_signs(uint signs_byte_off, uint block_base, uint lane) {
    vec4 s;
    for (uint j = 0u; j < 4u; ++j) {
        s[j] = ftq_load_sign_bit_at(signs_byte_off, block_base + lane + 32u * j);
    }
    return s;
}

// Extract 16-bit trellis state directly from BlobBuf for row r in [0..15], pair p in [0..7].
uint ftq_ring_state_blob(uint tile_w, uint r, uint p, uint nc) {
    uint last = (((8u * r + p + 1u) * nc) >> 3u) - 1u;
    uint wi = last >> 5u;
    uint shift = 31u - (last & 31u);
    uint v = blob[tile_w + wi] >> shift;
    if (shift > 16u) {
        uint prev_wi = (wi != 0u) ? (wi - 1u) : ((nc >> 1u) - 1u);
        v |= blob[tile_w + prev_wi] << (32u - shift);
    }
    return v & 0xFFFFu;
}

// Load all 8 coarse states for row r using subgroup shuffle when subgroupSize == 32 & nc == 32,
// else planned 3-word window or generic ring.
void ftq_load_tile_row_states(uint tile_w, uint r, uint nc, bool use_sg32, out uint st[8]) {
#ifndef FTQ_NO_SUBGROUP
    if (nc == 32u && use_sg32) {
        uint lane = gl_SubgroupInvocationID;
        uint half_base = lane & 16u;
        uint prev_lane = half_base | ((r - 1u) & 15u);
        uint curr = blob[tile_w + r];
        uint prev = subgroupShuffle(curr, prev_lane);
        for (uint p = 0u; p < 8u; ++p) {
            st[p] = state32(curr, prev, p);
        }
    } else
#endif
    if (nc <= 48u) {
        RingRowPlan rp = make_ring_row_plan(r, nc);
        uint w0 = blob[tile_w + rp.w0_idx];
        uint w1 = blob[tile_w + rp.w1_idx];
        uint w2 = blob[tile_w + rp.w2_idx];
        uint hi = funnel_hi32(w0, w1, rp.shift);
        uint lo = funnel_hi32(w1, w2, rp.shift);
        for (uint p = 0u; p < 8u; ++p) {
            st[p] = window_extract16(hi, lo, ((p + 1u) * nc) >> 3u);
        }
    } else {
        for (uint p = 0u; p < 8u; ++p) {
            st[p] = ftq_ring_state_blob(tile_w, r, p, nc);
        }
    }
}

void ftq_load_fine_words(uint plane_w, uint r, uint fb,
                         out uint f4_lo, out uint f4_hi, out uint f2_w, out uint f1_m) {
    f4_lo = 0u;
    f4_hi = 0u;
    f2_w = 0u;
    f1_m = 0u;
    if ((fb & 4u) != 0u) {
        f4_lo = blob[plane_w + r];
        f4_hi = blob[plane_w + 16u + r];
        plane_w += 32u;
    }
    if ((fb & 2u) != 0u) {
        f2_w = blob[plane_w + r];
        plane_w += 16u;
    }
    if ((fb & 1u) != 0u) {
        uint w = blob[plane_w + (r >> 1u)];
        f1_m = ((r & 1u) != 0u) ? (w >> 16u) : (w & 0xFFFFu);
    }
}

// Decode 8 pairs into precise FP32 vec2[8] using sm_lut_h2[1024].
// Note: requires `shared uint sm_lut_h2[1024];` in the including shader.
void ftq_decode_row_pairs_f32(uint tile_w, uint r, uint nc, uint fb, float fine_delta,
                              uint lut_shift, uint lut_mask, bool use_sg32,
                              out vec2 pairs[8]) {
    uint st[8];
    ftq_load_tile_row_states(tile_w, r, nc, use_sg32, st);

    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb != 0u) {
        ftq_load_fine_words(tile_w + (nc >> 1u), r, fb, f4_lo, f4_hi, f2_w, f1_m);
    }
    precise float bias = float((1u << fb) - 1u) * 0.5;
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * FTQ_FIB_HASH;
        uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        precise vec2 v = unpackHalf2x16(packed_h2);
        if (fb != 0u) {
            uvec2 u = uvec2(0u);
            if ((fb & 4u) != 0u) {
                uint w = ((p < 4u) ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uvec2(w, w >> 4u) & 15u;
            }
            if ((fb & 2u) != 0u) {
                uint w = f2_w >> (4u * p);
                u |= (uvec2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if ((fb & 1u) != 0u) {
                uint w = f1_m >> (2u * p);
                u |= (uvec2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            precise vec2 diff = vec2(u) - vec2(bias);
            precise vec2 add_f = diff * vec2(fine_delta);
            v = v + add_f;
        }
        pairs[p] = v;
    }
}

// Uniform-safe decode for 8 pairs with compile-time fine-bits specialization.
// spec_fb_mode: 0 = fb==0, 1 = fb==1, 2 = fb==2, >=3 = generic fb.
void ftq_decode_pairs_uniform_guard_fb(uint tile_w, bool tile_valid, uint r, uint nc, uint fb, uint spec_fb_mode,
                                       float fine_delta, uint lut_shift, uint lut_mask, bool use_sg32,
                                       out vec2 pairs[8]) {
    uint st[8];
#ifndef FTQ_NO_SUBGROUP
    if (nc == 32u && use_sg32) {
        uint lane = gl_SubgroupInvocationID;
        uint half_base = lane & 16u;
        uint prev_lane = half_base | ((r - 1u) & 15u);
        uint curr = tile_valid ? blob[tile_w + r] : 0u;
        uint prev = subgroupShuffle(curr, prev_lane);
        for (uint p = 0u; p < 8u; ++p) {
            st[p] = state32(curr, prev, p);
        }
    } else
#endif
    if (tile_valid) {
        ftq_load_tile_row_states(tile_w, r, nc, false, st);
    } else {
        for (uint p = 0u; p < 8u; ++p) st[p] = 0u;
    }

    if (!tile_valid) {
        for (uint p = 0u; p < 8u; ++p) pairs[p] = vec2(0.0);
        return;
    }

    if (spec_fb_mode == 0u) {
        for (uint p = 0u; p < 8u; ++p) {
            uint h = st[p] * FTQ_FIB_HASH;
            uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            precise vec2 v = unpackHalf2x16(packed_h2);
            pairs[p] = v;
        }
        return;
    }

    if (spec_fb_mode == 1u) {
        uint plane_w = tile_w + (nc >> 1u);
        uint w16_pair = blob[plane_w + (r >> 1u)];
        uint f1_m = ((r & 1u) != 0u) ? (w16_pair >> 16u) : (w16_pair & 0xFFFFu);
        precise float bias = 0.5;
        for (uint p = 0u; p < 8u; ++p) {
            uint h = st[p] * FTQ_FIB_HASH;
            uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            precise vec2 v = unpackHalf2x16(packed_h2);
            uint fw = f1_m >> (2u * p);
            uvec2 u = uvec2(fw, fw >> 1u) & 1u;
            precise vec2 diff = vec2(u) - vec2(bias);
            precise vec2 add_f = diff * vec2(fine_delta);
            pairs[p] = v + add_f;
        }
        return;
    }

    if (spec_fb_mode == 2u) {
        uint f2_w = blob[tile_w + (nc >> 1u) + r];
        precise float bias = 1.5;
        for (uint p = 0u; p < 8u; ++p) {
            uint h = st[p] * FTQ_FIB_HASH;
            uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
            precise vec2 v = unpackHalf2x16(packed_h2);
            uint fw = f2_w >> (4u * p);
            uvec2 u = uvec2(fw, fw >> 2u) & 3u;
            precise vec2 diff = vec2(u) - vec2(bias);
            precise vec2 add_f = diff * vec2(fine_delta);
            pairs[p] = v + add_f;
        }
        return;
    }

    uint f4_lo = 0u, f4_hi = 0u, f2_w = 0u, f1_m = 0u;
    if (fb != 0u) {
        ftq_load_fine_words(tile_w + (nc >> 1u), r, fb, f4_lo, f4_hi, f2_w, f1_m);
    }
    precise float bias = float((1u << fb) - 1u) * 0.5;
    for (uint p = 0u; p < 8u; ++p) {
        uint h = st[p] * FTQ_FIB_HASH;
        uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
        precise vec2 v = unpackHalf2x16(packed_h2);
        if (fb != 0u) {
            uvec2 u = uvec2(0u);
            if ((fb & 4u) != 0u) {
                uint w = ((p < 4u) ? f4_lo : f4_hi) >> (8u * (p & 3u));
                u = uvec2(w, w >> 4u) & 15u;
            }
            if ((fb & 2u) != 0u) {
                uint w = f2_w >> (4u * p);
                u |= (uvec2(w, w >> 2u) & 3u) << (fb & 4u);
            }
            if ((fb & 1u) != 0u) {
                uint w = f1_m >> (2u * p);
                u |= (uvec2(w, w >> 1u) & 1u) << (fb & 6u);
            }
            precise vec2 diff = vec2(u) - vec2(bias);
            precise vec2 add_f = diff * vec2(fine_delta);
            v = v + add_f;
        }
        pairs[p] = v;
    }
}

// Uniform-safe decode for 8 pairs (handles tiles_per_row tail inside 32-lane subgroup cleanly).
void ftq_decode_pairs_uniform_guard(uint tile_w, bool tile_valid, uint r, uint nc, uint fb, float fine_delta,
                                    uint lut_shift, uint lut_mask, bool use_sg32,
                                    out vec2 pairs[8]) {
    ftq_decode_pairs_uniform_guard_fb(tile_w, tile_valid, r, nc, fb, 3u, fine_delta,
                                      lut_shift, lut_mask, use_sg32, pairs);
}

#endif // FTQ_TILE_DECODE_GLSL
