// Utility kernels: F32<->F16 padded conversion and race-free strided F32->F16 packing

struct ConvertCfg {
    rows: u32,
    cols: u32,
    src_stride_elems: u32,
    dst_stride_elems: u32,
    src_elem_shift: u32,
    dst_elem_shift: u32,
    total_u32_words: u32,
    pad0: u32,
};

@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<u32>;
@group(0) @binding(2) var<uniform> cfg: ConvertCfg;

fn pack_f16_ieee_scalar_special(x: f32) -> vec2<u32> {
    let u = bitcast<u32>(x);
    let sign16 = (u >> 16u) & 0x8000u;
    let ab = u & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) {
        return vec2<u32>(0u, sign16 | 0x7E00u);
    }
    if (ab >= 0x477FF000u) {
        return vec2<u32>(0u, sign16 | 0x7C00u);
    }
    if (ab > 0x477FE000u) {
        return vec2<u32>(0u, sign16 | 0x7BFFu);
    }
    return vec2<u32>(u, 0u);
}

fn pack_f16_ieee(v: vec2<f32>) -> u32 {
    let s0 = pack_f16_ieee_scalar_special(v.x);
    let s1 = pack_f16_ieee_scalar_special(v.y);
    let safe_v = vec2<f32>(bitcast<f32>(s0.x), bitcast<f32>(s1.x));
    return pack2x16float(safe_v) | s0.y | (s1.y << 16u);
}

// Race-free F32 [rows, cols] -> F16 [rows, cols] with arbitrary 2B-aligned offset/stride.
// Each thread owns ONE output u32 word in [0, total_u32_words), reading the 2 corresponding F32 elements
// (or preserving existing halfword outside [0, rows x cols) at the boundary).
@compute @workgroup_size(256, 1, 1)
fn pack_f32_to_f16_strided(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    let wi = (wg.y * nwg.x + wg.x) * 256u + lid;
    if (wi >= cfg.total_u32_words) {
        return;
    }
    let base_u16 = wi * 2u;
    let existing = dst_buf[wi];
    var h_lo = existing & 0xFFFFu;
    var h_hi = (existing >> 16u) & 0xFFFFu;

    if (base_u16 >= cfg.dst_elem_shift) {
        let rel0 = base_u16 - cfg.dst_elem_shift;
        let r0 = rel0 / cfg.dst_stride_elems;
        let c0 = rel0 % cfg.dst_stride_elems;
        if (r0 < cfg.rows && c0 < cfg.cols) {
            let v0 = bitcast<f32>(src_buf[cfg.src_elem_shift + r0 * cfg.src_stride_elems + c0]);
            h_lo = pack_f16_ieee(vec2<f32>(v0, 0.0)) & 0xFFFFu;
        }
    }
    let u16_1 = base_u16 + 1u;
    if (u16_1 >= cfg.dst_elem_shift) {
        let rel1 = u16_1 - cfg.dst_elem_shift;
        let r1 = rel1 / cfg.dst_stride_elems;
        let c1 = rel1 % cfg.dst_stride_elems;
        if (r1 < cfg.rows && c1 < cfg.cols) {
            let v1 = bitcast<f32>(src_buf[cfg.src_elem_shift + r1 * cfg.src_stride_elems + c1]);
            h_hi = pack_f16_ieee(vec2<f32>(v1, 0.0)) & 0xFFFFu;
        }
    }
    dst_buf[wi] = h_lo | (h_hi << 16u);
}

// Convert F16 [rows, cols] (with arbitrary 2B-aligned offset) -> tightly padded F32 [rows, dst_stride_elems] (zero-padded).
@compute @workgroup_size(64, 4, 1)
fn f16_to_f32_pad(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let c = wg.x * 64u + lid.x;
    let r = (wg.z * nwg.y + wg.y) * 4u + lid.y;
    if (r >= cfg.rows || c >= cfg.dst_stride_elems) {
        return;
    }
    var val = 0.0;
    if (c < cfg.cols) {
        let u16_idx = cfg.src_elem_shift + r * cfg.src_stride_elems + c;
        let w = src_buf[u16_idx >> 1u];
        let p = unpack2x16float(w);
        val = select(p.x, p.y, (u16_idx & 1u) != 0u);
    }
    dst_buf[cfg.dst_elem_shift + r * cfg.dst_stride_elems + c] = bitcast<u32>(val);
}

// Copy/zero-pad strided F32 [rows, cols] -> strided F32 [rows, dst_stride_elems] (for rotations & crop).
// Writes only columns < cfg.total_u32_words (dst_cols_lim) so caller padding in stride gap is never clobbered.
@compute @workgroup_size(64, 4, 1)
fn f32_strided_pad(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let c = wg.x * 64u + lid.x;
    let r = (wg.z * nwg.y + wg.y) * 4u + lid.y;
    if (r >= cfg.rows || c >= cfg.total_u32_words) {
        return;
    }
    var val = 0u;
    if (c < cfg.cols) {
        val = src_buf[cfg.src_elem_shift + r * cfg.src_stride_elems + c];
    }
    dst_buf[cfg.dst_elem_shift + r * cfg.dst_stride_elems + c] = val;
}
