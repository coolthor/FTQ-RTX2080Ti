// Subgroup register-only FWHT-128 kernels (zero workgroup barriers, zero shared memory).
// Prepended with ftq_common.wgsl. Note: no `enable subgroups;` for Naga v29 compatibility.

struct FwhtSgCfg {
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
@group(0) @binding(2) var<uniform> cfg: FwhtSgCfg;

fn sg_xor_f4(v: vec4<f32>, mask: u32) -> vec4<f32> {
    return vec4<f32>(
        subgroupShuffleXor(v.x, mask),
        subgroupShuffleXor(v.y, mask),
        subgroupShuffleXor(v.z, mask),
        subgroupShuffleXor(v.w, mask)
    );
}

// Element layout [lane, lane+32, lane+64, lane+96]: bits [4:0]=lane, bit5=y/w, bit6=z/w.
fn fwht128_step_f32_sg(v_in: vec4<f32>, lane: u32) -> vec4<f32> {
    var v = v_in;
    let au = bitcast<vec4<u32>>(v) & vec4<u32>(0x7FFFFFFFu);
    let lmx = max(max(au.x, au.y), max(au.z, au.w));
    let umax = subgroupMax(lmx);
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

    for (var h = 1u; h < 32u; h <<= 1u) {
        let o = sg_xor_f4(v, h);
        v = select(v + o, o - v, (lane & h) != 0u);
    }
    v = vec4<f32>(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = vec4<f32>(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);

    let norm = select(0.08838834764831844, 256.0 * 0.08838834764831844, extreme);
    v *= norm;
    if (tiny) {
        v = vec4<f32>(
            ldexp_pow2_f32(v.x, -64), ldexp_pow2_f32(v.y, -64),
            ldexp_pow2_f32(v.z, -64), ldexp_pow2_f32(v.w, -64)
        );
    }
    return v;
}

// Element layout [2*lane, 2*lane+1, 2*lane+64, 2*lane+65]: bit0=x/y & z/w, bits [5:1]=lane, bit6=z/w.
fn fwht128_step_pair_sg(v_in: vec4<f32>, lane: u32) -> vec4<f32> {
    var v = v_in;
    let au = bitcast<vec4<u32>>(v) & vec4<u32>(0x7FFFFFFFu);
    let lmx = max(max(au.x, au.y), max(au.z, au.w));
    let umax = subgroupMax(lmx);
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
        let o = sg_xor_f4(v, h);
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
    return v;
}

@compute @workgroup_size(128, 1, 1)
fn fwht128_batch_f32_sg(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let sg_id = tid >> 5u;
    let lane = tid & 31u;
    let global_blk = (wg.y * nwg.x + wg.x) * 4u + sg_id;
    let total_blocks = cfg.batch * cfg.blocks_per_line;
    let is_active = global_blk < total_blocks;

    let line = global_blk / cfg.blocks_per_line;
    let blk_in_line = global_blk % cfg.blocks_per_line;
    let w_off = blk_in_line * 128u;
    let data_base = cfg.data_word_shift + line * cfg.line_stride_elems + w_off;

    var v = vec4<f32>(0.0);
    if (is_active) {
        v = vec4<f32>(
            bitcast<f32>(data_buf[data_base + lane]),
            bitcast<f32>(data_buf[data_base + lane + 32u]),
            bitcast<f32>(data_buf[data_base + lane + 64u]),
            bitcast<f32>(data_buf[data_base + lane + 96u])
        );
        if (cfg.pre_sign != 0u && cfg.has_signs != 0u) {
            // w_off is multiple of 128 (4 u32 words): lane + 0,32,64,96 land in 4 consecutive sign words.
            let base_sw = cfg.signs_word_shift + (w_off >> 5u);
            let s0 = (signs_buf[base_sw + 0u] >> lane) & 1u;
            let s1 = (signs_buf[base_sw + 1u] >> lane) & 1u;
            let s2 = (signs_buf[base_sw + 2u] >> lane) & 1u;
            let s3 = (signs_buf[base_sw + 3u] >> lane) & 1u;
            let sb = vec4<u32>(s0, s1, s2, s3) << vec4<u32>(31u);
            v = bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sb);
        }
    }

    v = fwht128_step_f32_sg(v, lane);

    if (is_active) {
        if (cfg.pre_sign == 0u && cfg.has_signs != 0u) {
            let base_sw = cfg.signs_word_shift + (w_off >> 5u);
            let s0 = (signs_buf[base_sw + 0u] >> lane) & 1u;
            let s1 = (signs_buf[base_sw + 1u] >> lane) & 1u;
            let s2 = (signs_buf[base_sw + 2u] >> lane) & 1u;
            let s3 = (signs_buf[base_sw + 3u] >> lane) & 1u;
            let sb = vec4<u32>(s0, s1, s2, s3) << vec4<u32>(31u);
            v = bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sb);
        }
        data_buf[data_base + lane] = bitcast<u32>(v.x);
        data_buf[data_base + lane + 32u] = bitcast<u32>(v.y);
        data_buf[data_base + lane + 64u] = bitcast<u32>(v.z);
        data_buf[data_base + lane + 96u] = bitcast<u32>(v.w);
    }
}

@compute @workgroup_size(128, 1, 1)
fn fwht128_batch_f16_sg(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let sg_id = tid >> 5u;
    let lane = tid & 31u;
    let global_blk = (wg.y * nwg.x + wg.x) * 4u + sg_id;
    let total_blocks = cfg.batch * cfg.blocks_per_line;
    let is_active = global_blk < total_blocks;

    let line = global_blk / cfg.blocks_per_line;
    let blk_in_line = global_blk % cfg.blocks_per_line;
    let w_off = blk_in_line * 128u;
    let data_base_u32 = cfg.data_word_shift + ((line * cfg.line_stride_elems + w_off) >> 1u);

    var v = vec4<f32>(0.0);
    if (is_active) {
        let p0 = unpack2x16float(data_buf[data_base_u32 + lane]);
        let p1 = unpack2x16float(data_buf[data_base_u32 + lane + 32u]);
        v = vec4<f32>(p0.x, p0.y, p1.x, p1.y);
        if (cfg.pre_sign != 0u && cfg.has_signs != 0u) {
            let base_sw = cfg.signs_word_shift + (w_off >> 5u);
            let sw0 = signs_buf[base_sw + (lane >> 4u)] >> (2u * (lane & 15u));
            let sw1 = signs_buf[base_sw + 2u + (lane >> 4u)] >> (2u * (lane & 15u));
            let sb = vec4<u32>(sw0 & 1u, (sw0 >> 1u) & 1u, sw1 & 1u, (sw1 >> 1u) & 1u) << vec4<u32>(31u);
            v = bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sb);
        }
    }

    v = fwht128_step_pair_sg(v, lane);

    if (is_active) {
        if (cfg.pre_sign == 0u && cfg.has_signs != 0u) {
            let base_sw = cfg.signs_word_shift + (w_off >> 5u);
            let sw0 = signs_buf[base_sw + (lane >> 4u)] >> (2u * (lane & 15u));
            let sw1 = signs_buf[base_sw + 2u + (lane >> 4u)] >> (2u * (lane & 15u));
            let sb = vec4<u32>(sw0 & 1u, (sw0 >> 1u) & 1u, sw1 & 1u, (sw1 >> 1u) & 1u) << vec4<u32>(31u);
            v = bitcast<vec4<f32>>(bitcast<vec4<u32>>(v) ^ sb);
        }
        data_buf[data_base_u32 + lane] = pack_f16_ieee(v.xy);
        data_buf[data_base_u32 + lane + 32u] = pack_f16_ieee(v.zw);
    }
}
