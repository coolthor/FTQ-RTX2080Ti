// Subgroup register-only ROW_TILE get_rows_f32 (zero shared memory, zero barriers).
// Prepended with ftq_common.wgsl. Note: no `enable subgroups;` for Naga v29 compatibility.

struct GetRowsSgCfg {
    rows: u32,
    cols: u32,
    pc: u32,
    nc: u32,
    fb: u32,
    tile_bytes: u32,
    fine_delta: f32,
    lut_shift: u32,
    lut_mask: u32,
    rot_in: u32,
    dst_stride_elems: u32,
    n_rows_gather: u32,
    ids_word_shift: u32,
    dst_word_shift: u32,
    gx_tiles: u32,
    total_wg: u32,
};

@group(0) @binding(0) var<storage, read> payload: array<u32>;
@group(0) @binding(1) var<storage, read> tile_row_rates: array<TileRowRate>;
@group(0) @binding(2) var<storage, read> lut_h2: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> signs_in: array<u32>;
@group(0) @binding(5) var<storage, read> row_ids: array<i32>;
@group(0) @binding(6) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(7) var<uniform> cfg: GetRowsSgCfg;

fn load_u8_sg(byte_off: u32) -> u32 {
    return (payload[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
fn load_u16_sg(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) { return payload[wi] & 0xFFFFu; }
    if (sh <= 16u) { return (payload[wi] >> sh) & 0xFFFFu; }
    return ((payload[wi] >> 24u) | (payload[wi + 1u] << 8u)) & 0xFFFFu;
}
fn load_u32_sg(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) { return payload[wi]; }
    return (payload[wi] >> sh) | (payload[wi + 1u] << (32u - sh));
}

fn decode_row_tile_pair_sg(tile_byte_base: u32, j: u32, nc: u32, fb: u32, rs: f32) -> vec2<f32> {
    let ring_bits = 8u * nc;
    let end_bit = ((j + 1u) * nc) >> 3u;
    let start = select(ring_bits + end_bit - 16u, end_bit - 16u, end_bit >= 16u);
    let i0 = start >> 3u;
    let bi = start & 7u;
    let i1 = select(i0 + 1u, 0u, i0 + 1u == nc);
    let i2 = select(i1 + 1u, 0u, i1 + 1u == nc);
    let w24 = (load_u8_sg(tile_byte_base + i0) << 16u) |
              (load_u8_sg(tile_byte_base + i1) << 8u) |
              load_u8_sg(tile_byte_base + i2);
    let state = (w24 >> (8u - bi)) & 0xFFFFu;
    let h = state * 0x61C88647u;
    let idx = (h >> cfg.lut_shift) & cfg.lut_mask;
    var pair = unpack2x16float(lut_h2[idx] ^ (h & 0x80008000u));
    if (fb != 0u) {
        let g = j >> 3u;
        let p = j & 7u;
        var fbyte = tile_byte_base + nc;
        var u = vec2<u32>(0u);
        if ((fb & 4u) != 0u) {
            let w = load_u32_sg(fbyte + select(32u + 4u * g, 4u * g, p < 4u)) >> (8u * (p & 3u));
            u = vec2<u32>(w & 15u, (w >> 4u) & 15u);
            fbyte += 64u;
        }
        if ((fb & 2u) != 0u) {
            let w = load_u32_sg(fbyte + 4u * g) >> (4u * p);
            u |= vec2<u32>(w & 3u, (w >> 2u) & 3u) << vec2<u32>(fb & 4u);
            fbyte += 32u;
        }
        if ((fb & 1u) != 0u) {
            let w = load_u16_sg(fbyte + 2u * g) >> (2u * p);
            u |= vec2<u32>(w & 1u, (w >> 1u) & 1u) << vec2<u32>(fb & 6u);
        }
        let bias = f32((1u << fb) - 1u) * 0.5;
        pair += (vec2<f32>(u) - vec2<f32>(bias)) * cfg.fine_delta;
    }
    return pair * rs;
}

fn sg_xor_gr4(v: vec4<f32>, mask: u32) -> vec4<f32> {
    return vec4<f32>(
        subgroupShuffleXor(v.x, mask),
        subgroupShuffleXor(v.y, mask),
        subgroupShuffleXor(v.z, mask),
        subgroupShuffleXor(v.w, mask)
    );
}

@compute @workgroup_size(128, 1, 1)
fn get_rows_row_tile_f32_sg(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let wg_lin = wg.y * nwg.x + wg.x;
    if (wg_lin >= cfg.total_wg) {
        return;
    }
    let sg_id = tid >> 5u;
    let lane = tid & 31u;
    let blk = wg_lin % cfg.gx_tiles;
    let out_idx = 4u * (wg_lin / cfg.gx_tiles) + sg_id;
    let is_active = out_idx < cfg.n_rows_gather;

    var raw_id = -1;
    if (is_active) {
        raw_id = row_ids[cfg.ids_word_shift + out_idx];
    }
    let valid_row = is_active && (raw_id >= 0) && (u32(raw_id) < cfg.rows);
    let src_row = select(0u, u32(raw_id), valid_row);

    var v = vec4<f32>(0.0);
    if (valid_row) {
        let tiles_per_row = cfg.pc >> 7u;
        let tile_byte_base = (src_row * tiles_per_row + blk) * cfg.tile_bytes;
        let rs = scales[src_row];
        let p0 = decode_row_tile_pair_sg(tile_byte_base, lane, cfg.nc, cfg.fb, rs);
        let p1 = decode_row_tile_pair_sg(tile_byte_base, lane + 32u, cfg.nc, cfg.fb, rs);
        v = vec4<f32>(p0.x, p0.y, p1.x, p1.y);
    }

    if (cfg.rot_in != 0u) {
        let au = bitcast<vec4<u32>>(v) & vec4<u32>(0x7FFFFFFFu);
        let umax = subgroupMax(max(max(au.x, au.y), max(au.z, au.w)));
        let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
        let tiny = (umax > 0u) && (umax < 0x05800000u);
        if (extreme) {
            v *= 0.00390625;
        } else if (tiny) {
            v = vec4<f32>(
                ldexp_pow2_f32(v.x, 64), ldexp_pow2_f32(v.y, 64),
                ldexp_pow2_f32(v.z, 64), ldexp_pow2_f32(v.w, 64)
            );
        }
        v = vec4<f32>(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        for (var h = 1u; h < 32u; h <<= 1u) {
            let o = sg_xor_gr4(v, h);
            v = select(v + o, o - v, (lane & h) != 0u);
        }
        v = vec4<f32>(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        v *= norm;
        if (tiny) {
            v = vec4<f32>(
                ldexp_pow2_f32(v.x, -64), ldexp_pow2_f32(v.y, -64),
                ldexp_pow2_f32(v.z, -64), ldexp_pow2_f32(v.w, -64)
            );
        }
        let base_sw = (128u * blk) >> 5u;
        let sw0 = signs_in[base_sw + (lane >> 4u)] >> (2u * (lane & 15u));
        let sw1 = signs_in[base_sw + 2u + (lane >> 4u)] >> (2u * (lane & 15u));
        let sb = vec4<u32>(sw0 & 1u, (sw0 >> 1u) & 1u, sw1 & 1u, (sw1 >> 1u) & 1u) << vec4<u32>(31u);
        v = bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sb);
    }

    if (is_active) {
        let out_base = cfg.dst_word_shift + out_idx * cfg.dst_stride_elems + 128u * blk;
        let c0 = 128u * blk + 2u * lane;
        let c1 = c0 + 64u;
        let o = select(vec4<f32>(0.0), v, valid_row);
        if (c0 < cfg.cols) { dst_buf[out_base + 2u * lane] = o.x; }
        if (c0 + 1u < cfg.cols) { dst_buf[out_base + 2u * lane + 1u] = o.y; }
        if (c1 < cfg.cols) { dst_buf[out_base + 2u * lane + 64u] = o.z; }
        if (c1 + 1u < cfg.cols) { dst_buf[out_base + 2u * lane + 65u] = o.w; }
    }
}
