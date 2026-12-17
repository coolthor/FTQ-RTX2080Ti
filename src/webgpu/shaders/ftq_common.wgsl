// FTQ WebGPU Common WGSL Prelude (pure u32/f32, portable across Naga & Tint)

struct TileRowRate {
    word_offset: u32,
    fine_delta: f32,
    nc: u32,
    fine_bits: u32,
};

struct RingRowPlan {
    w0_idx: u32,
    w1_idx: u32,
    w2_idx: u32,
    shift: u32,
};

fn ldexp_pow2_f32(x: f32, delta_exp: i32) -> f32 {
    let u = bitcast<u32>(x);
    let sign = u & 0x80000000u;
    var exp = i32((u >> 23u) & 0xFFu);
    var mant = u & 0x007FFFFFu;
    if (exp == 255 || (exp == 0 && mant == 0u)) {
        return x;
    }
    if (exp == 0) {
        let lz = i32(countLeadingZeros(mant)) - 8;
        mant = (mant << u32(lz)) & 0x007FFFFFu;
        exp = 1 - lz;
    }
    let new_exp = exp + delta_exp;
    if (new_exp >= 255) {
        return bitcast<f32>(sign | 0x7F800000u);
    }
    if (new_exp > 0) {
        return bitcast<f32>(sign | (u32(new_exp) << 23u) | mant);
    }
    let shift = u32(1 - new_exp);
    if (shift > 25u) {
        return bitcast<f32>(sign);
    }
    let full_mant = 0x00800000u | mant;
    let half_bit = 1u << (shift - 1u);
    let rem_mask = (1u << shift) - 1u;
    let rem = full_mant & rem_mask;
    var rounded = full_mant >> shift;
    if (rem > half_bit || (rem == half_bit && (rounded & 1u) != 0u)) {
        rounded += 1u;
    }
    return bitcast<f32>(sign | rounded);
}

fn funnel_hi32(w0: u32, w1: u32, b: u32) -> u32 {
    if (b == 0u) {
        return w0;
    }
    return (w0 << b) | (w1 >> (32u - b));
}

fn make_ring_row_plan(r: u32, nc: u32) -> RingRowPlan {
    let words = nc >> 1u;
    let ring_bits = 16u * nc;
    var start = r * nc + ring_bits - 16u;
    if (start >= ring_bits) {
        start -= ring_bits;
    }
    let w0 = start >> 5u;
    var w1 = w0 + 1u;
    if (w1 >= words) { w1 -= words; }
    var w2 = w1 + 1u;
    if (w2 >= words) { w2 -= words; }
    return RingRowPlan(w0, w1, w2, start & 31u);
}

fn window_extract16(hi: u32, lo: u32, s: u32) -> u32 {
    if (s <= 16u) {
        return (hi >> (16u - s)) & 0xFFFFu;
    }
    if (s >= 32u) {
        return (lo >> (48u - s)) & 0xFFFFu;
    }
    return ((hi << (s - 16u)) | (lo >> (48u - s))) & 0xFFFFu;
}

fn state32(curr: u32, prev: u32, p: u32) -> u32 {
    let shift = 28u - 4u * p;
    let lo = curr >> shift;
    let hi = select(0u, prev << (4u + 4u * p), p < 3u);
    return (hi | lo) & 0xFFFFu;
}

fn emit_pair_f32(lut_h2: u32, state: u32) -> vec2<f32> {
    let h = state * 0x61C88647u;
    return unpack2x16float(lut_h2 ^ (h & 0x80008000u));
}

fn fine2_centered_f2(w2: u32) -> vec2<f32> {
    return unpack2x16float(0x64006400u | (w2 & 3u) | ((w2 & 12u) << 14u)) - vec2<f32>(1025.5);
}

fn fine4_centered_f2(b: u32) -> vec2<f32> {
    return unpack2x16float(0x64006400u | (b & 15u) | ((b & 240u) << 12u)) - vec2<f32>(1031.5);
}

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
