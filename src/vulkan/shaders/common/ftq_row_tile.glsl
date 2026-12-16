// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
#ifndef FTQ_ROW_TILE_GLSL
#define FTQ_ROW_TILE_GLSL

uint ftq_read_blob_u8(uint byte_off) {
    uint w = blob[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint ftq_read_blob_u16_unaligned(uint byte_off) {
    return ftq_read_blob_u8(byte_off) | (ftq_read_blob_u8(byte_off + 1u) << 8u);
}

uint ftq_read_blob_u32_unaligned(uint byte_off) {
    return ftq_read_blob_u8(byte_off) |
           (ftq_read_blob_u8(byte_off + 1u) << 8u) |
           (ftq_read_blob_u8(byte_off + 2u) << 16u) |
           (ftq_read_blob_u8(byte_off + 3u) << 24u);
}

uint ftq_row128_unpack_fine(uint fine_byte_off, uint g, uint c16, uint fb) {
    if (fb == 1u) return (ftq_read_blob_u16_unaligned(fine_byte_off + 2u * g) >> c16) & 1u;
    if (fb == 2u) return (ftq_read_blob_u32_unaligned(fine_byte_off + 4u * g) >> (2u * c16)) & 3u;
    if (fb == 3u) {
        uint lo2 = (ftq_read_blob_u32_unaligned(fine_byte_off + 4u * g) >> (2u * c16)) & 3u;
        uint b1 = (ftq_read_blob_u16_unaligned(fine_byte_off + 32u + 2u * g) >> c16) & 1u;
        return lo2 | (b1 << 2u);
    }
    uint f4 = (ftq_read_blob_u32_unaligned(fine_byte_off + ((c16 < 8u) ? 0u : 32u) + 4u * g) >> (4u * (c16 & 7u))) & 15u;
    if (fb == 4u) return f4;
    if (fb == 5u) return f4 | (((ftq_read_blob_u16_unaligned(fine_byte_off + 64u + 2u * g) >> c16) & 1u) << 4u);
    return f4 | (((ftq_read_blob_u32_unaligned(fine_byte_off + 64u + 4u * g) >> (2u * c16)) & 3u) << 4u);
}

vec2 ftq_row128_decode_pair(uint tile_byte_off, uint g, uint pair_in_grp,
                            uint nc, uint fb, float fine_delta,
                            uint lut_shift, uint lut_mask) {
    uint total_bits = 8u * nc;
    uint j = g * 8u + pair_in_grp;
    uint end_b = ((j + 1u) * nc) >> 3u;
    uint start = (end_b >= 16u) ? (end_b - 16u) : (total_bits + end_b - 16u);
    uint i0 = start >> 3u;
    uint bi = start & 7u;
    uint i1 = (i0 + 1u == nc) ? 0u : (i0 + 1u);
    uint i2 = (i1 + 1u == nc) ? 0u : (i1 + 1u);
    uint w24 = (ftq_read_blob_u8(tile_byte_off + i0) << 16u) |
               (ftq_read_blob_u8(tile_byte_off + i1) << 8u) |
               ftq_read_blob_u8(tile_byte_off + i2);
    uint state = (w24 >> (8u - bi)) & 0xFFFFu;
    uint h = state * FTQ_FIB_HASH;
    uint packed_h2 = sm_lut_h2[(h >> lut_shift) & lut_mask] ^ (h & 0x80008000u);
    precise vec2 v = unpackHalf2x16(packed_h2);
    if (fb != 0u) {
        uint fine_byte_off = tile_byte_off + nc;
        precise float fcenter = 0.5 * float((1u << fb) - 1u);
        uint u0 = ftq_row128_unpack_fine(fine_byte_off, g, 2u * pair_in_grp + 0u, fb);
        uint u1 = ftq_row128_unpack_fine(fine_byte_off, g, 2u * pair_in_grp + 1u, fb);
        v += (vec2(float(u0), float(u1)) - vec2(fcenter)) * vec2(fine_delta);
    }
    return v;
}

#endif // FTQ_ROW_TILE_GLSL
