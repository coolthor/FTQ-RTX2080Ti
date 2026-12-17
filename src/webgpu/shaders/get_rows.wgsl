// Device-side row gather: get_rows_row_tile_f32 (1x128) & get_rows_tile16_f32 (16x16)

struct GetRowsCfg {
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
@group(0) @binding(7) var<uniform> cfg: GetRowsCfg;

var<workgroup> smem_gr: array<array<f32, 128>, 4>;
var<workgroup> smem_gr_umax: array<array<u32, 64>, 4>;

fn load_u8_p(byte_off: u32) -> u32 {
    return (payload[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
fn load_u16_p(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) { return payload[wi] & 0xFFFFu; }
    if (sh <= 16u) { return (payload[wi] >> sh) & 0xFFFFu; }
    return ((payload[wi] >> 24u) | (payload[wi + 1u] << 8u)) & 0xFFFFu;
}
fn load_u32_p(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) { return payload[wi]; }
    return (payload[wi] >> sh) | (payload[wi + 1u] << (32u - sh));
}

fn finish_row_128_and_store(
    ty: u32, j: u32, blk: u32, out_idx: u32, valid_row: bool, is_active: bool
) {
    if (cfg.rot_in != 0u) {
        let a0 = smem_gr[ty][j];
        let a1 = smem_gr[ty][j + 64u];
        let lumax = select(0u, max(bitcast<u32>(a0) & 0x7FFFFFFFu, bitcast<u32>(a1) & 0x7FFFFFFFu), is_active && valid_row);
        smem_gr_umax[ty][j] = lumax;
        workgroupBarrier();
        if (j < 32u) { smem_gr_umax[ty][j] = max(smem_gr_umax[ty][j], smem_gr_umax[ty][j + 32u]); }
        workgroupBarrier();
        if (j < 16u) { smem_gr_umax[ty][j] = max(smem_gr_umax[ty][j], smem_gr_umax[ty][j + 16u]); }
        workgroupBarrier();
        if (j < 8u) { smem_gr_umax[ty][j] = max(smem_gr_umax[ty][j], smem_gr_umax[ty][j + 8u]); }
        workgroupBarrier();
        if (j < 4u) { smem_gr_umax[ty][j] = max(smem_gr_umax[ty][j], smem_gr_umax[ty][j + 4u]); }
        workgroupBarrier();
        if (j < 2u) { smem_gr_umax[ty][j] = max(smem_gr_umax[ty][j], smem_gr_umax[ty][j + 2u]); }
        workgroupBarrier();
        let umax = max(smem_gr_umax[ty][0u], smem_gr_umax[ty][1u]);
        let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
        let tiny = (umax > 0u) && (umax < 0x05800000u);
        if (extreme) {
            smem_gr[ty][j] = a0 * 0.00390625;
            smem_gr[ty][j + 64u] = a1 * 0.00390625;
        } else if (tiny) {
            smem_gr[ty][j] = ldexp_pow2_f32(a0, 64);
            smem_gr[ty][j + 64u] = ldexp_pow2_f32(a1, 64);
        }
        workgroupBarrier();

        for (var s = 0u; s < 7u; s++) {
            let step = 1u << s;
            let i0 = ((j >> s) << (s + 1u)) | (j & (step - 1u));
            let i1 = i0 | step;
            let a = smem_gr[ty][i0];
            let b = smem_gr[ty][i1];
            workgroupBarrier();
            smem_gr[ty][i0] = a + b;
            smem_gr[ty][i1] = a - b;
            workgroupBarrier();
        }
        if (is_active) {
            let out_base = cfg.dst_word_shift + out_idx * cfg.dst_stride_elems;
            let g0 = 128u * blk + j;
            let g1 = 128u * blk + j + 64u;
            if (valid_row) {
                let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
                var o0 = smem_gr[ty][j] * norm;
                var o1 = smem_gr[ty][j + 64u] * norm;
                if (tiny) {
                    o0 = ldexp_pow2_f32(o0, -64);
                    o1 = ldexp_pow2_f32(o1, -64);
                }
                let s0 = (signs_in[g0 >> 5u] >> (g0 & 31u)) & 1u;
                let s1 = (signs_in[g1 >> 5u] >> (g1 & 31u)) & 1u;
                o0 = bitcast<f32>(bitcast<u32>(o0) ^ (s0 << 31u));
                o1 = bitcast<f32>(bitcast<u32>(o1) ^ (s1 << 31u));
                if (g0 < cfg.cols) { dst_buf[out_base + g0] = o0; }
                if (g1 < cfg.cols) { dst_buf[out_base + g1] = o1; }
            } else {
                if (g0 < cfg.cols) { dst_buf[out_base + g0] = 0.0; }
                if (g1 < cfg.cols) { dst_buf[out_base + g1] = 0.0; }
            }
        }
    } else if (is_active) {
        let out_base = cfg.dst_word_shift + out_idx * cfg.dst_stride_elems;
        let c0 = 128u * blk + 2u * j;
        if (c0 < cfg.cols) { dst_buf[out_base + c0] = select(0.0, smem_gr[ty][2u * j], valid_row); }
        if (c0 + 1u < cfg.cols) { dst_buf[out_base + c0 + 1u] = select(0.0, smem_gr[ty][2u * j + 1u], valid_row); }
    }
}

@compute @workgroup_size(64, 4, 1)
fn get_rows_row_tile_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let wg_lin = wg.y * nwg.x + wg.x;
    if (wg_lin >= cfg.total_wg) {
        return;
    }
    let j = lid.x;
    let ty = lid.y;
    let blk = wg_lin % cfg.gx_tiles;
    let out_idx = 4u * (wg_lin / cfg.gx_tiles) + ty;
    let is_active = out_idx < cfg.n_rows_gather;

    var raw_id = -1;
    if (is_active) {
        raw_id = row_ids[cfg.ids_word_shift + out_idx];
    }
    let valid_row = is_active && (raw_id >= 0) && (u32(raw_id) < cfg.rows);
    let src_row = select(0u, u32(raw_id), valid_row);

    var v0 = 0.0;
    var v1 = 0.0;
    if (valid_row) {
        let tiles_per_row = cfg.pc >> 7u;
        let tile_byte_base = (src_row * tiles_per_row + blk) * cfg.tile_bytes;
        let nc = cfg.nc;
        let fb = cfg.fb;
        let ring_bits = 8u * nc;
        let end_bit = ((j + 1u) * nc) >> 3u;
        let start = select(ring_bits + end_bit - 16u, end_bit - 16u, end_bit >= 16u);
        let i0 = start >> 3u;
        let bi = start & 7u;
        let i1 = select(i0 + 1u, 0u, i0 + 1u == nc);
        let i2 = select(i1 + 1u, 0u, i1 + 1u == nc);
        let w24 = (load_u8_p(tile_byte_base + i0) << 16u) |
                  (load_u8_p(tile_byte_base + i1) << 8u) |
                  load_u8_p(tile_byte_base + i2);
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
                let w = load_u32_p(fbyte + select(32u + 4u * g, 4u * g, p < 4u)) >> (8u * (p & 3u));
                u = vec2<u32>(w & 15u, (w >> 4u) & 15u);
                fbyte += 64u;
            }
            if ((fb & 2u) != 0u) {
                let w = load_u32_p(fbyte + 4u * g) >> (4u * p);
                u |= vec2<u32>(w & 3u, (w >> 2u) & 3u) << vec2<u32>(fb & 4u);
                fbyte += 32u;
            }
            if ((fb & 1u) != 0u) {
                let w = load_u16_p(fbyte + 2u * g) >> (2u * p);
                u |= vec2<u32>(w & 1u, (w >> 1u) & 1u) << vec2<u32>(fb & 6u);
            }
            let bias = f32((1u << fb) - 1u) * 0.5;
            pair += (vec2<f32>(u) - vec2<f32>(bias)) * cfg.fine_delta;
        }
        let rs = scales[src_row];
        v0 = pair.x * rs;
        v1 = pair.y * rs;
    }

    smem_gr[ty][2u * j] = v0;
    smem_gr[ty][2u * j + 1u] = v1;
    workgroupBarrier();
    finish_row_128_and_store(ty, j, blk, out_idx, valid_row, is_active);
}

@compute @workgroup_size(64, 4, 1)
fn get_rows_tile16_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let wg_lin = wg.y * nwg.x + wg.x;
    if (wg_lin >= cfg.total_wg) {
        return;
    }
    let j = lid.x; // 0..63 pairs across 128 cols (tile k_in_blk = j >> 3, pair p = j & 7)
    let ty = lid.y;
    let blk = wg_lin % cfg.gx_tiles; // 0..(pc+127)/128 - 1
    let out_idx = 4u * (wg_lin / cfg.gx_tiles) + ty;
    let is_active = out_idx < cfg.n_rows_gather;

    var raw_id = -1;
    if (is_active) {
        raw_id = row_ids[cfg.ids_word_shift + out_idx];
    }
    let valid_row = is_active && (raw_id >= 0) && (u32(raw_id) < cfg.rows);
    let src_row = select(0u, u32(raw_id), valid_row);
    let tr = src_row >> 4u;
    let r = src_row & 15u;

    let tiles_per_row = cfg.pc >> 4u;
    let k = 8u * blk + (j >> 3u);
    let p = j & 7u;
    let tile_ok = valid_row && (k < tiles_per_row);

    var v0 = 0.0;
    var v1 = 0.0;
    if (tile_ok) {
        let rate = tile_row_rates[tr];
        let nc = rate.nc;
        let fb = rate.fine_bits;
        let stride_words = (nc >> 1u) + 8u * fb;
        let tile_base = rate.word_offset + k * stride_words;

        var state = 0u;
        if (nc == 32u) {
            let curr = payload[tile_base + r];
            let prev = payload[tile_base + ((r + 15u) & 15u)];
            state = state32(curr, prev, p);
        } else {
            let rp = make_ring_row_plan(r, nc);
            let hi = funnel_hi32(payload[tile_base + rp.w0_idx], payload[tile_base + rp.w1_idx], rp.shift);
            let lo = funnel_hi32(payload[tile_base + rp.w1_idx], payload[tile_base + rp.w2_idx], rp.shift);
            state = window_extract16(hi, lo, ((p + 1u) * nc) >> 3u);
        }

        let h = state * 0x61C88647u;
        let idx = (h >> cfg.lut_shift) & cfg.lut_mask;
        var pair = unpack2x16float(lut_h2[idx] ^ (h & 0x80008000u));

        if (fb != 0u) {
            var plane = tile_base + (nc >> 1u);
            var u = vec2<u32>(0u);
            if ((fb & 4u) != 0u) {
                let w = payload[plane + select(16u + r, r, p < 4u)] >> (8u * (p & 3u));
                u = vec2<u32>(w & 15u, (w >> 4u) & 15u);
                plane += 32u;
            }
            if ((fb & 2u) != 0u) {
                let w = payload[plane + r] >> (4u * p);
                u |= vec2<u32>(w & 3u, (w >> 2u) & 3u) << vec2<u32>(fb & 4u);
                plane += 16u;
            }
            if ((fb & 1u) != 0u) {
                let f1_m = (payload[plane + (r >> 1u)] >> (16u * (r & 1u))) & 0xFFFFu;
                let w = f1_m >> (2u * p);
                u |= vec2<u32>(w & 1u, (w >> 1u) & 1u) << vec2<u32>(fb & 6u);
            }
            let bias = f32((1u << fb) - 1u) * 0.5;
            pair += (vec2<f32>(u) - vec2<f32>(bias)) * rate.fine_delta;
        }
        let rs = scales[src_row];
        v0 = pair.x * rs;
        v1 = pair.y * rs;
    }

    smem_gr[ty][2u * j] = v0;
    smem_gr[ty][2u * j + 1u] = v1;
    workgroupBarrier();
    finish_row_128_and_store(ty, j, blk, out_idx, valid_row, is_active);
}
