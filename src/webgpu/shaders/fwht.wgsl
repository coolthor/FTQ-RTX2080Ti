// Batched FWHT-128 (f32, f16) and column-wise FWHT-128 (f32)

struct FwhtCfg {
    batch: u32,
    padded_width: u32,
    blocks_per_line: u32,
    line_stride_elems: u32,
    pre_sign: u32,
    has_signs: u32,
    data_word_shift: u32,
    signs_word_shift: u32,
};

@group(0) @binding(0) var<storage, read_write> data_buf: array<u32>;
@group(0) @binding(1) var<storage, read> signs_buf: array<u32>;
@group(0) @binding(2) var<uniform> cfg: FwhtCfg;

// 4 blocks of 128 elements per workgroup (256 threads: 64 threads per block)
var<workgroup> smem_f: array<array<f32, 128>, 4>;
var<workgroup> smem_m: array<array<u32, 64>, 4>;
var<workgroup> smem_col: array<array<f32, 17>, 128>;
var<workgroup> smem_col_m: array<u32, 16>;

@compute @workgroup_size(64, 4, 1)
fn fwht128_batch_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let j = lid.x; // 0..63
    let ty = lid.y; // 0..3
    let global_blk = (wg.y * nwg.x + wg.x) * 4u + ty;
    let total_blocks = cfg.batch * cfg.blocks_per_line;
    let is_active = global_blk < total_blocks;

    let line = global_blk / cfg.blocks_per_line;
    let blk_in_line = global_blk % cfg.blocks_per_line;
    let w_off = blk_in_line * 128u;
    let data_base = cfg.data_word_shift + line * cfg.line_stride_elems + w_off;

    var v0 = 0.0;
    var v1 = 0.0;
    if (is_active) {
        v0 = bitcast<f32>(data_buf[data_base + j]);
        v1 = bitcast<f32>(data_buf[data_base + j + 64u]);
        if (cfg.pre_sign != 0u && cfg.has_signs != 0u) {
            let g0 = w_off + j;
            let g1 = w_off + j + 64u;
            let s0 = (signs_buf[cfg.signs_word_shift + (g0 >> 5u)] >> (g0 & 31u)) & 1u;
            let s1 = (signs_buf[cfg.signs_word_shift + (g1 >> 5u)] >> (g1 & 31u)) & 1u;
            v0 = bitcast<f32>(bitcast<u32>(v0) ^ (s0 << 31u));
            v1 = bitcast<f32>(bitcast<u32>(v1) ^ (s1 << 31u));
        }
    }

    let lumax = select(0u, max(bitcast<u32>(v0) & 0x7FFFFFFFu, bitcast<u32>(v1) & 0x7FFFFFFFu), is_active);
    smem_m[ty][j] = lumax;
    workgroupBarrier();
    if (j < 32u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 32u]); }
    workgroupBarrier();
    if (j < 16u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 16u]); }
    workgroupBarrier();
    if (j < 8u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 8u]); }
    workgroupBarrier();
    if (j < 4u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 4u]); }
    workgroupBarrier();
    if (j < 2u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 2u]); }
    workgroupBarrier();
    let umax = max(smem_m[ty][0u], smem_m[ty][1u]);
    let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
    let tiny = (umax > 0u) && (umax < 0x05800000u);

    if (extreme) {
        v0 *= 0.00390625;
        v1 *= 0.00390625;
    } else if (tiny) {
        v0 = ldexp_pow2_f32(v0, 64);
        v1 = ldexp_pow2_f32(v1, 64);
    }

    smem_f[ty][j] = v0;
    smem_f[ty][j + 64u] = v1;
    workgroupBarrier();

    for (var s = 0u; s < 7u; s++) {
        let step = 1u << s;
        let i0 = ((j >> s) << (s + 1u)) | (j & (step - 1u));
        let i1 = i0 | step;
        let a = smem_f[ty][i0];
        let b = smem_f[ty][i1];
        workgroupBarrier();
        smem_f[ty][i0] = a + b;
        smem_f[ty][i1] = a - b;
        workgroupBarrier();
    }

    if (is_active) {
        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        var o0 = smem_f[ty][j] * norm;
        var o1 = smem_f[ty][j + 64u] * norm;
        if (tiny) {
            o0 = ldexp_pow2_f32(o0, -64);
            o1 = ldexp_pow2_f32(o1, -64);
        }
        if (cfg.pre_sign == 0u && cfg.has_signs != 0u) {
            let g0 = w_off + j;
            let g1 = w_off + j + 64u;
            let s0 = (signs_buf[cfg.signs_word_shift + (g0 >> 5u)] >> (g0 & 31u)) & 1u;
            let s1 = (signs_buf[cfg.signs_word_shift + (g1 >> 5u)] >> (g1 & 31u)) & 1u;
            o0 = bitcast<f32>(bitcast<u32>(o0) ^ (s0 << 31u));
            o1 = bitcast<f32>(bitcast<u32>(o1) ^ (s1 << 31u));
        }
        data_buf[data_base + j] = bitcast<u32>(o0);
        data_buf[data_base + j + 64u] = bitcast<u32>(o1);
    }
}

@compute @workgroup_size(64, 4, 1)
fn fwht128_batch_f16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let j = lid.x;
    let ty = lid.y;
    let global_blk = (wg.y * nwg.x + wg.x) * 4u + ty;
    let total_blocks = cfg.batch * cfg.blocks_per_line;
    let is_active = global_blk < total_blocks;

    let line = global_blk / cfg.blocks_per_line;
    let blk_in_line = global_blk % cfg.blocks_per_line;
    let w_off = blk_in_line * 128u;
    // data_word_shift is in u32 words (requires 4B alignment; host stages if 2 mod 4).
    let data_base_u32 = cfg.data_word_shift + ((line * cfg.line_stride_elems + w_off) >> 1u);

    var p = vec2<f32>(0.0);
    if (is_active) {
        p = unpack2x16float(data_buf[data_base_u32 + j]);
        if (cfg.pre_sign != 0u && cfg.has_signs != 0u) {
            let g0 = w_off + 2u * j;
            let g1 = g0 + 1u;
            let s0 = (signs_buf[cfg.signs_word_shift + (g0 >> 5u)] >> (g0 & 31u)) & 1u;
            let s1 = (signs_buf[cfg.signs_word_shift + (g1 >> 5u)] >> (g1 & 31u)) & 1u;
            p.x = bitcast<f32>(bitcast<u32>(p.x) ^ (s0 << 31u));
            p.y = bitcast<f32>(bitcast<u32>(p.y) ^ (s1 << 31u));
        }
    }

    let lumax = select(0u, max(bitcast<u32>(p.x) & 0x7FFFFFFFu, bitcast<u32>(p.y) & 0x7FFFFFFFu), is_active);
    smem_m[ty][j] = lumax;
    workgroupBarrier();
    if (j < 32u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 32u]); }
    workgroupBarrier();
    if (j < 16u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 16u]); }
    workgroupBarrier();
    if (j < 8u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 8u]); }
    workgroupBarrier();
    if (j < 4u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 4u]); }
    workgroupBarrier();
    if (j < 2u) { smem_m[ty][j] = max(smem_m[ty][j], smem_m[ty][j + 2u]); }
    workgroupBarrier();
    let umax = max(smem_m[ty][0u], smem_m[ty][1u]);
    let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
    let tiny = (umax > 0u) && (umax < 0x05800000u);

    if (extreme) { p *= 0.00390625; }
    else if (tiny) {
        p.x = ldexp_pow2_f32(p.x, 64);
        p.y = ldexp_pow2_f32(p.y, 64);
    }

    smem_f[ty][2u * j] = p.x;
    smem_f[ty][2u * j + 1u] = p.y;
    workgroupBarrier();

    for (var s = 0u; s < 7u; s++) {
        let step = 1u << s;
        let i0 = ((j >> s) << (s + 1u)) | (j & (step - 1u));
        let i1 = i0 | step;
        let a = smem_f[ty][i0];
        let b = smem_f[ty][i1];
        workgroupBarrier();
        smem_f[ty][i0] = a + b;
        smem_f[ty][i1] = a - b;
        workgroupBarrier();
    }

    if (is_active) {
        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        var o = vec2<f32>(smem_f[ty][2u * j], smem_f[ty][2u * j + 1u]) * norm;
        if (tiny) {
            o.x = ldexp_pow2_f32(o.x, -64);
            o.y = ldexp_pow2_f32(o.y, -64);
        }
        if (cfg.pre_sign == 0u && cfg.has_signs != 0u) {
            let g0 = w_off + 2u * j;
            let g1 = g0 + 1u;
            let s0 = (signs_buf[cfg.signs_word_shift + (g0 >> 5u)] >> (g0 & 31u)) & 1u;
            let s1 = (signs_buf[cfg.signs_word_shift + (g1 >> 5u)] >> (g1 & 31u)) & 1u;
            o.x = bitcast<f32>(bitcast<u32>(o.x) ^ (s0 << 31u));
            o.y = bitcast<f32>(bitcast<u32>(o.y) ^ (s1 << 31u));
        }
        data_buf[data_base_u32 + j] = pack_f16_ieee(o);
    }
}

// Column-wise inverse FWHT-128 for decoded matrix [pr, pc]:
// Grid: ( (pc + 15)/16, gy, gz ), workgroup (16, 16, 1)
// Note: cfg.batch = pr, cfg.padded_width = pc, cfg.line_stride_elems = pc.
@compute @workgroup_size(16, 16, 1)
fn fwht128_cols_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tx = lid.x; // column within 16-col tile
    let ty = lid.y; // 0..15, handles 8 rows: ty + 16*k
    let col = wg.x * 16u + tx;
    let row_blk = wg.z * nwg.y + wg.y;
    let row_ok = row_blk < (cfg.batch >> 7u);
    let row_base = select(0u, row_blk * 128u, row_ok);
    let col_ok = col < cfg.padded_width;

    var col_max = 0u;
    for (var k = 0u; k < 8u; k++) {
        let r_local = ty + 16u * k;
        var val = 0.0;
        if (col_ok && row_ok) {
            val = bitcast<f32>(data_buf[cfg.data_word_shift + (row_base + r_local) * cfg.line_stride_elems + col]);
        }
        smem_col[r_local][tx] = val;
        col_max = max(col_max, bitcast<u32>(val) & 0x7FFFFFFFu);
    }
    // Reduce col_max across ty=0..15 per tx using smem_col_m or smem_f[0..3][0..15]?
    // Wait: smem_f has 4*128 = 512 f32s; use smem_f[0][ty * 16u + tx] = bitcast<f32>(col_max)?
    // Wait: 16*16 = 256! smem_f[0][0..127] + smem_f[1][0..127] is 256 slots!
    // Even simpler: use smem_m[0..3][0..63] = 256 u32s!
    smem_m[ty >> 2u][(ty & 3u) * 16u + tx] = col_max;
    workgroupBarrier();
    if (ty == 0u) {
        var mx = 0u;
        for (var q = 0u; q < 16u; q++) {
            mx = max(mx, smem_m[q >> 2u][(q & 3u) * 16u + tx]);
        }
        smem_col_m[tx] = mx;
    }
    workgroupBarrier();

    let umax = smem_col_m[tx];
    let extreme = (umax > 0x78000000u) && (umax < 0x7F800000u);
    let tiny = (umax > 0u) && (umax < 0x05800000u);
    if (extreme) {
        for (var k = 0u; k < 8u; k++) {
            smem_col[ty + 16u * k][tx] *= 0.00390625;
        }
    } else if (tiny) {
        for (var k = 0u; k < 8u; k++) {
            smem_col[ty + 16u * k][tx] = ldexp_pow2_f32(smem_col[ty + 16u * k][tx], 64);
        }
    }
    workgroupBarrier();

    // 7 butterfly stages: 16 ty threads handle 4 pairs each (0..3) => 64 pairs total!
    for (var s = 0u; s < 7u; s++) {
        let step = 1u << s;
        var a_vals: array<f32, 4>;
        var b_vals: array<f32, 4>;
        var i0_arr: array<u32, 4>;
        var i1_arr: array<u32, 4>;
        for (var q = 0u; q < 4u; q++) {
            let j = ty + 16u * q;
            let i0 = ((j >> s) << (s + 1u)) | (j & (step - 1u));
            let i1 = i0 | step;
            i0_arr[q] = i0;
            i1_arr[q] = i1;
            a_vals[q] = smem_col[i0][tx];
            b_vals[q] = smem_col[i1][tx];
        }
        workgroupBarrier();
        for (var q = 0u; q < 4u; q++) {
            smem_col[i0_arr[q]][tx] = a_vals[q] + b_vals[q];
            smem_col[i1_arr[q]][tx] = a_vals[q] - b_vals[q];
        }
        workgroupBarrier();
    }

    if (col_ok && row_ok) {
        let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
        for (var k = 0u; k < 8u; k++) {
            let r_local = ty + 16u * k;
            var o = smem_col[r_local][tx] * norm;
            if (tiny) {
                o = ldexp_pow2_f32(o, -64);
            }
            if (cfg.has_signs != 0u) {
                let g = row_base + r_local;
                let sg = (signs_buf[cfg.signs_word_shift + (g >> 5u)] >> (g & 31u)) & 1u;
                o = bitcast<f32>(bitcast<u32>(o) ^ (sg << 31u));
            }
            data_buf[cfg.data_word_shift + (row_base + r_local) * cfg.line_stride_elems + col] = bitcast<u32>(o);
        }
    }
}
