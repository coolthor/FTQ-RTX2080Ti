// Decode kernels: 16x16 stored (f32 & f16), 1x128 row-tile (f32 & f16)

struct DecodeCfg {
    tiles_per_row: u32,
    valid_rows: u32,
    valid_cols: u32,
    pr: u32,
    pc: u32,
    out_stride_elems: u32,
    out_elem_shift: u32,
    keep_rotated: u32,
    lut_shift: u32,
    lut_mask: u32,
    nc: u32,
    fb: u32,
    tile_bytes: u32,
    fine_delta: f32,
    rot_in: u32,
    pad0: u32,
};

@group(0) @binding(0) var<storage, read> payload: array<u32>;
@group(0) @binding(1) var<storage, read> tile_row_rates: array<TileRowRate>;
@group(0) @binding(2) var<storage, read> lut_h2: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> signs_in: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(6) var<uniform> cfg: DecodeCfg;

var<workgroup> smem_cw: array<array<u32, 16>, 8>;
var<workgroup> smem_fwht: array<array<f32, 128>, 16>;
var<workgroup> smem_umax: array<u32, 16>;

fn load_u8_payload(byte_off: u32) -> u32 {
    let w = payload[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn load_u16_payload(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) {
        return payload[wi] & 0xFFFFu;
    }
    if (sh <= 16u) {
        return (payload[wi] >> sh) & 0xFFFFu;
    }
    return ((payload[wi] >> 24u) | (payload[wi + 1u] << 8u)) & 0xFFFFu;
}

fn load_u32_payload(byte_off: u32) -> u32 {
    let wi = byte_off >> 2u;
    let sh = (byte_off & 3u) * 8u;
    if (sh == 0u) {
        return payload[wi];
    }
    return (payload[wi] >> sh) | (payload[wi + 1u] << (32u - sh));
}

fn decode_row_pairs_tile16(
    tile_word_base: u32, r: u32, ty: u32,
    nc: u32, fb: u32, delta: f32,
    use_smem_prev: bool
) -> array<vec2<f32>, 8> {
    var st: array<u32, 8>;
    if (nc == 32u) {
        let curr = payload[tile_word_base + r];
        if (use_smem_prev) {
            smem_cw[ty][r] = curr;
            workgroupBarrier();
            let prev = smem_cw[ty][(r + 15u) & 15u];
            for (var p = 0u; p < 8u; p++) {
                st[p] = state32(curr, prev, p);
            }
        } else {
            let prev = payload[tile_word_base + ((r + 15u) & 15u)];
            for (var p = 0u; p < 8u; p++) {
                st[p] = state32(curr, prev, p);
            }
        }
    } else {
        if (use_smem_prev) {
            workgroupBarrier();
        }
        let rp = make_ring_row_plan(r, nc);
        let w0 = payload[tile_word_base + rp.w0_idx];
        let w1 = payload[tile_word_base + rp.w1_idx];
        let w2 = payload[tile_word_base + rp.w2_idx];
        let hi = funnel_hi32(w0, w1, rp.shift);
        let lo = funnel_hi32(w1, w2, rp.shift);
        for (var p = 0u; p < 8u; p++) {
            st[p] = window_extract16(hi, lo, ((p + 1u) * nc) >> 3u);
        }
    }

    var f4_lo = 0u;
    var f4_hi = 0u;
    var f2_w = 0u;
    var f1_m = 0u;
    if (fb != 0u) {
        var plane = tile_word_base + (nc >> 1u);
        if ((fb & 4u) != 0u) {
            f4_lo = payload[plane + r];
            f4_hi = payload[plane + 16u + r];
            plane += 32u;
        }
        if ((fb & 2u) != 0u) {
            f2_w = payload[plane + r];
            plane += 16u;
        }
        if ((fb & 1u) != 0u) {
            f1_m = (payload[plane + (r >> 1u)] >> (16u * (r & 1u))) & 0xFFFFu;
        }
    }

    let bias = f32((1u << fb) - 1u) * 0.5;
    var pairs: array<vec2<f32>, 8>;
    for (var p = 0u; p < 8u; p++) {
        let h = st[p] * 0x61C88647u;
        let idx = (h >> cfg.lut_shift) & cfg.lut_mask;
        var v = unpack2x16float(lut_h2[idx] ^ (h & 0x80008000u));
        if (fb != 0u) {
            var u = vec2<u32>(0u);
            if ((fb & 4u) != 0u) {
                let w = select(f4_hi, f4_lo, p < 4u) >> (8u * (p & 3u));
                u = vec2<u32>(w & 15u, (w >> 4u) & 15u);
            }
            if ((fb & 2u) != 0u) {
                let w = f2_w >> (4u * p);
                u |= vec2<u32>(w & 3u, (w >> 2u) & 3u) << vec2<u32>(fb & 4u);
            }
            if ((fb & 1u) != 0u) {
                let w = f1_m >> (2u * p);
                u |= vec2<u32>(w & 1u, (w >> 1u) & 1u) << vec2<u32>(fb & 6u);
            }
            v += (vec2<f32>(u) - vec2<f32>(bias)) * delta;
        }
        pairs[p] = v;
    }
    return pairs;
}

@compute @workgroup_size(16, 8, 1)
fn decode_f32_stored(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let r = lid.x;
    let ty = lid.y;
    let wg_y = wg.z * nwg.y + wg.y;
    let tr_ok = wg_y < (cfg.pr >> 4u);
    let tr = select(0u, wg_y, tr_ok);
    let row = 16u * tr + r;
    let k = 8u * wg.x + ty;
    let rate = tile_row_rates[tr];
    let stride_words = (rate.nc >> 1u) + 8u * rate.fine_bits;
    let tile_ok = tr_ok && (k < cfg.tiles_per_row);

    let tile_base = rate.word_offset + select(0u, k * stride_words, tile_ok);
    let pairs = decode_row_pairs_tile16(tile_base, r, ty, rate.nc, rate.fine_bits, rate.fine_delta, true);

    let rs = scales[row];
    let base_c = 16u * ty;
    for (var p = 0u; p < 8u; p++) {
        let v = pairs[p] * rs;
        smem_fwht[r][base_c + 2u * p] = v.x;
        smem_fwht[r][base_c + 2u * p + 1u] = v.y;
    }
    workgroupBarrier();

    let tid = ty * 16u + r;
    let out_col = 128u * wg.x + tid;
    if (tr_ok && out_col < cfg.valid_cols) {
        let row0 = 16u * tr;
        let row_lim = min(16u, cfg.valid_rows - min(cfg.valid_rows, row0));
        for (var rr = 0u; rr < row_lim; rr++) {
            let out_row = row0 + rr;
            out_buf[cfg.out_elem_shift + out_row * cfg.out_stride_elems + out_col] = bitcast<u32>(smem_fwht[rr][tid]);
        }
    }
}

@compute @workgroup_size(16, 8, 1)
fn decode_f16_stored_aligned(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let r = lid.x;
    let ty = lid.y;
    let wg_y = wg.z * nwg.y + wg.y;
    let tr_ok = wg_y < (cfg.pr >> 4u);
    let tr = select(0u, wg_y, tr_ok);
    let row = 16u * tr + r;
    let k = 8u * wg.x + ty;
    let rate = tile_row_rates[tr];
    let stride_words = (rate.nc >> 1u) + 8u * rate.fine_bits;
    let tile_ok = tr_ok && (k < cfg.tiles_per_row);

    let tile_base = rate.word_offset + select(0u, k * stride_words, tile_ok);
    let pairs = decode_row_pairs_tile16(tile_base, r, ty, rate.nc, rate.fine_bits, rate.fine_delta, true);

    let rs = scales[row];
    let base_c = 16u * ty;
    for (var p = 0u; p < 8u; p++) {
        let v = pairs[p] * rs;
        smem_fwht[r][base_c + 2u * p] = v.x;
        smem_fwht[r][base_c + 2u * p + 1u] = v.y;
    }
    workgroupBarrier();

    let tid = ty * 16u + r;
    let pair_c = tid & 63u;
    let half_sel = tid >> 6u;
    let col0 = 128u * wg.x + 2u * pair_c;
    if (tr_ok && col0 + 1u < cfg.valid_cols) {
        let row0 = 16u * tr;
        let row_stride = cfg.out_stride_elems >> 1u;
        let col_word = (cfg.out_elem_shift >> 1u) + (col0 >> 1u);
        for (var pass_idx = 0u; pass_idx < 8u; pass_idx++) {
            let rr = pass_idx * 2u + half_sel;
            let out_row = row0 + rr;
            if (out_row < cfg.valid_rows) {
                let pck = pack_f16_ieee(vec2<f32>(smem_fwht[rr][2u * pair_c], smem_fwht[rr][2u * pair_c + 1u]));
                out_buf[out_row * row_stride + col_word] = pck;
            }
        }
    }
}

// Decodes 16 rows x 128 cols (8 K-tiles) per workgroup and applies inverse input FWHT-128.
// Workgroup: 16 rows (lid.x) x 8 K-tiles (lid.y) = 128 threads.
// Each thread holds 16 cols of one K-tile, writes to smem_fwht[r][16*ty + 0..15],
// then for each row (2 rows per pass_idx? Better: 16 threads per row? No, 8 threads per row:
// 128 / 8 = 16 cols/thread!).
@compute @workgroup_size(16, 8, 1)
fn decode_f32_rot_in(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let r = lid.x;
    let ty = lid.y;
    let wg_y = wg.z * nwg.y + wg.y;
    let tr_ok = wg_y < (cfg.pr >> 4u);
    let tr = select(0u, wg_y, tr_ok);
    let row = 16u * tr + r;
    let blk128 = wg.x;
    let k = 8u * blk128 + ty;
    let rate = tile_row_rates[tr];
    let stride_words = (rate.nc >> 1u) + 8u * rate.fine_bits;
    let tile_base = rate.word_offset + select(0u, k * stride_words, tr_ok && (k < cfg.tiles_per_row));

    let pairs = decode_row_pairs_tile16(tile_base, r, ty, rate.nc, rate.fine_bits, rate.fine_delta, true);
    let rs = scales[row];
    let base_c = 16u * ty;
    for (var p = 0u; p < 8u; p++) {
        let v = pairs[p] * rs;
        smem_fwht[r][base_c + 2u * p] = v.x;
        smem_fwht[r][base_c + 2u * p + 1u] = v.y;
    }
    workgroupBarrier();

    // Process 2 rows at a time with 64 threads each (128 threads = 2 rows x 64 pairs)!
    let tid = ty * 16u + r;
    let pair_tid = tid & 63u;
    let half_sel = tid >> 6u; // 0 or 1
    let c_blk_base = 128u * blk128;

    for (var pass_idx = 0u; pass_idx < 8u; pass_idx++) {
        let row_in_tile = pass_idx * 2u + half_sel;
        let out_row = 16u * tr + row_in_tile;

        // Reduce max exponent safely across the 64 threads of this row.
        let v0 = smem_fwht[row_in_tile][pair_tid];
        let v1 = smem_fwht[row_in_tile][pair_tid + 64u];
        let local_umax = max(bitcast<u32>(v0) & 0x7FFFFFFFu, bitcast<u32>(v1) & 0x7FFFFFFFu);
        // Use smem_cw[0..1][0..15] or smem_umax? Let's reduce via smem_fwht not clobbered, or reuse smem_cw!
        // smem_cw has 8*16 = 128 u32s! Use smem_cw[half_sel * 4 + (pair_tid>>4)][pair_tid & 15]!
        let cw_r = half_sel * 4u + (pair_tid >> 4u);
        let cw_c = pair_tid & 15u;
        smem_cw[cw_r][cw_c] = local_umax;
        workgroupBarrier();
        if (pair_tid < 32u) {
            let b_r = half_sel * 4u + ((pair_tid + 32u) >> 4u);
            let b_c = (pair_tid + 32u) & 15u;
            smem_cw[cw_r][cw_c] = max(smem_cw[cw_r][cw_c], smem_cw[b_r][b_c]);
        }
        workgroupBarrier();
        if (pair_tid < 16u) {
            let b_r = half_sel * 4u + ((pair_tid + 16u) >> 4u);
            let b_c = (pair_tid + 16u) & 15u;
            smem_cw[cw_r][cw_c] = max(smem_cw[cw_r][cw_c], smem_cw[b_r][b_c]);
        }
        workgroupBarrier();
        if (pair_tid == 0u) {
            var mx = 0u;
            let row0 = half_sel * 4u;
            for (var q = 0u; q < 16u; q++) {
                mx = max(mx, smem_cw[row0][q]);
            }
            smem_umax[half_sel] = mx;
        }
        workgroupBarrier();

        let umax = smem_umax[half_sel];
        let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
        let tiny = (umax > 0u) && (umax < 0x05800000u);
        if (extreme) {
            smem_fwht[row_in_tile][pair_tid] = v0 * 0.00390625;
            smem_fwht[row_in_tile][pair_tid + 64u] = v1 * 0.00390625;
        } else if (tiny) {
            smem_fwht[row_in_tile][pair_tid] = ldexp_pow2_f32(v0, 64);
            smem_fwht[row_in_tile][pair_tid + 64u] = ldexp_pow2_f32(v1, 64);
        }
        workgroupBarrier();

        for (var s = 0u; s < 7u; s++) {
            let step = 1u << s;
            let i0 = ((pair_tid >> s) << (s + 1u)) | (pair_tid & (step - 1u));
            let i1 = i0 | step;
            let a = smem_fwht[row_in_tile][i0];
            let b = smem_fwht[row_in_tile][i1];
            workgroupBarrier();
            smem_fwht[row_in_tile][i0] = a + b;
            smem_fwht[row_in_tile][i1] = a - b;
            workgroupBarrier();
        }

        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        var o0 = smem_fwht[row_in_tile][pair_tid] * norm;
        var o1 = smem_fwht[row_in_tile][pair_tid + 64u] * norm;
        if (tiny) {
            o0 = ldexp_pow2_f32(o0, -64);
            o1 = ldexp_pow2_f32(o1, -64);
        }
        let g0 = c_blk_base + pair_tid;
        let g1 = c_blk_base + pair_tid + 64u;
        if (cfg.rot_in != 0u) {
            let s0 = (signs_in[g0 >> 5u] >> (g0 & 31u)) & 1u;
            let s1 = (signs_in[g1 >> 5u] >> (g1 & 31u)) & 1u;
            o0 = bitcast<f32>(bitcast<u32>(o0) ^ (s0 << 31u));
            o1 = bitcast<f32>(bitcast<u32>(o1) ^ (s1 << 31u));
        }
        if (tr_ok && out_row < cfg.valid_rows) {
            let out_base = cfg.out_elem_shift + out_row * cfg.out_stride_elems;
            if (g0 < cfg.valid_cols) {
                out_buf[out_base + g0] = bitcast<u32>(o0);
            }
            if (g1 < cfg.valid_cols) {
                out_buf[out_base + g1] = bitcast<u32>(o1);
            }
        }
        workgroupBarrier();
    }
}

// 1x128 Row-Tile decode to F32: 4 rows per workgroup (64 pairs per row).
@compute @workgroup_size(64, 4, 1)
fn decode_row_tile_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let j = lid.x; // 0..63 pairs
    let ty = lid.y; // 0..3
    let blk = wg.x; // 0..pc/128 - 1
    let row = 4u * (wg.z * nwg.y + wg.y) + ty;
    let in_bounds = row < cfg.valid_rows;

    let tiles_per_row = cfg.pc >> 7u;
    let tile_idx = select(0u, row * tiles_per_row + blk, in_bounds);
    let tile_byte_base = tile_idx * cfg.tile_bytes;
    let nc = cfg.nc;
    let fb = cfg.fb;

    var v0 = 0.0;
    var v1 = 0.0;
    if (in_bounds) {
        let ring_bits = 8u * nc;
        let end_bit = ((j + 1u) * nc) >> 3u;
        let start = select(ring_bits + end_bit - 16u, end_bit - 16u, end_bit >= 16u);
        let i0 = start >> 3u;
        let bi = start & 7u;
        let i1 = select(i0 + 1u, 0u, i0 + 1u == nc);
        let i2 = select(i1 + 1u, 0u, i1 + 1u == nc);
        let b0 = load_u8_payload(tile_byte_base + i0);
        let b1 = load_u8_payload(tile_byte_base + i1);
        let b2 = load_u8_payload(tile_byte_base + i2);
        let w24 = (b0 << 16u) | (b1 << 8u) | b2;
        let state = (w24 >> (8u - bi)) & 0xFFFFu;
        let h = state * 0x61C88647u;
        let idx = (h >> cfg.lut_shift) & cfg.lut_mask;
        var pair = unpack2x16float(lut_h2[idx] ^ (h & 0x80008000u));

        if (fb != 0u) {
            let g = j >> 3u;       // group 0..7 (16 cols)
            let p = j & 7u;        // pair 0..7 within group
            var fbyte = tile_byte_base + nc;
            var u = vec2<u32>(0u);
            if ((fb & 4u) != 0u) {
                let w = load_u32_payload(fbyte + select(32u + 4u * g, 4u * g, p < 4u)) >> (8u * (p & 3u));
                u = vec2<u32>(w & 15u, (w >> 4u) & 15u);
                fbyte += 64u;
            }
            if ((fb & 2u) != 0u) {
                let w = load_u32_payload(fbyte + 4u * g) >> (4u * p);
                u |= vec2<u32>(w & 3u, (w >> 2u) & 3u) << vec2<u32>(fb & 4u);
                fbyte += 32u;
            }
            if ((fb & 1u) != 0u) {
                let w = load_u16_payload(fbyte + 2u * g) >> (2u * p);
                u |= vec2<u32>(w & 1u, (w >> 1u) & 1u) << vec2<u32>(fb & 6u);
            }
            let bias = f32((1u << fb) - 1u) * 0.5;
            pair += (vec2<f32>(u) - vec2<f32>(bias)) * cfg.fine_delta;
        }
        let rs = scales[row];
        v0 = pair.x * rs;
        v1 = pair.y * rs;
    }

    smem_fwht[ty][2u * j] = v0;
    smem_fwht[ty][2u * j + 1u] = v1;
    workgroupBarrier();

    if (cfg.rot_in != 0u) {
        let a0 = smem_fwht[ty][j];
        let a1 = smem_fwht[ty][j + 64u];
        let lumax = max(bitcast<u32>(a0) & 0x7FFFFFFFu, bitcast<u32>(a1) & 0x7FFFFFFFu);
        // Reduce max across j=0..63 via smem_fwht[4 + ty][j].
        smem_fwht[4u + ty][j] = bitcast<f32>(lumax);
        workgroupBarrier();
        if (j < 32u) {
            let m0 = bitcast<u32>(smem_fwht[4u + ty][j]);
            let m1 = bitcast<u32>(smem_fwht[4u + ty][j + 32u]);
            smem_fwht[4u + ty][j] = bitcast<f32>(max(m0, m1));
        }
        workgroupBarrier();
        if (j < 16u) {
            let m0 = bitcast<u32>(smem_fwht[4u + ty][j]);
            let m1 = bitcast<u32>(smem_fwht[4u + ty][j + 16u]);
            smem_fwht[4u + ty][j] = bitcast<f32>(max(m0, m1));
        }
        workgroupBarrier();
        if (j < 8u) {
            let m0 = bitcast<u32>(smem_fwht[4u + ty][j]);
            let m1 = bitcast<u32>(smem_fwht[4u + ty][j + 8u]);
            smem_fwht[4u + ty][j] = bitcast<f32>(max(m0, m1));
        }
        workgroupBarrier();
        if (j == 0u) {
            var mx = 0u;
            for (var q = 0u; q < 8u; q++) {
                mx = max(mx, bitcast<u32>(smem_fwht[4u + ty][q]));
            }
            smem_umax[ty] = mx;
        }
        workgroupBarrier();

        let umax = smem_umax[ty];
        let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
        let tiny = (umax > 0u) && (umax < 0x05800000u);
        if (extreme) {
            smem_fwht[ty][j] = a0 * 0.00390625;
            smem_fwht[ty][j + 64u] = a1 * 0.00390625;
        } else if (tiny) {
            smem_fwht[ty][j] = ldexp_pow2_f32(a0, 64);
            smem_fwht[ty][j + 64u] = ldexp_pow2_f32(a1, 64);
        }
        workgroupBarrier();

        for (var s = 0u; s < 7u; s++) {
            let step = 1u << s;
            let i0 = ((j >> s) << (s + 1u)) | (j & (step - 1u));
            let i1 = i0 | step;
            let a = smem_fwht[ty][i0];
            let b = smem_fwht[ty][i1];
            workgroupBarrier();
            smem_fwht[ty][i0] = a + b;
            smem_fwht[ty][i1] = a - b;
            workgroupBarrier();
        }
        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        var o0 = smem_fwht[ty][j] * norm;
        var o1 = smem_fwht[ty][j + 64u] * norm;
        if (tiny) {
            o0 = ldexp_pow2_f32(o0, -64);
            o1 = ldexp_pow2_f32(o1, -64);
        }
        let g0 = 128u * blk + j;
        let g1 = 128u * blk + j + 64u;
        let s0 = (signs_in[g0 >> 5u] >> (g0 & 31u)) & 1u;
        let s1 = (signs_in[g1 >> 5u] >> (g1 & 31u)) & 1u;
        o0 = bitcast<f32>(bitcast<u32>(o0) ^ (s0 << 31u));
        o1 = bitcast<f32>(bitcast<u32>(o1) ^ (s1 << 31u));
        if (in_bounds) {
            let out_base = cfg.out_elem_shift + row * cfg.out_stride_elems;
            if (g0 < cfg.valid_cols) { out_buf[out_base + g0] = bitcast<u32>(o0); }
            if (g1 < cfg.valid_cols) { out_buf[out_base + g1] = bitcast<u32>(o1); }
        }
    } else if (in_bounds) {
        let out_base = cfg.out_elem_shift + row * cfg.out_stride_elems;
        let c0 = 128u * blk + 2u * j;
        if (c0 < cfg.valid_cols) { out_buf[out_base + c0] = bitcast<u32>(v0); }
        if (c0 + 1u < cfg.valid_cols) { out_buf[out_base + c0 + 1u] = bitcast<u32>(v1); }
    }
}
