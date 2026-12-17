// Subgroup M=1 Dense GEMV WGSL kernels (F32 & direct F16 I/O, optional SMEM LUT).
// Prepended with ftq_common.wgsl. Note: no `enable subgroups;` for Naga v29 compatibility.

override STATIC_NC: u32 = 32u;
override STATIC_FB: u32 = 0u;
override VAR_RATE: bool = false;
override USE_SMEM_LUT: bool = true;
override USE_F16_IO: bool = false;

struct GemvSgCfg {
    tiles_per_row: u32,
    out_rows_lim: u32,
    valid_cols: u32,
    x_elem_shift: u32,
    y_elem_shift: u32,
    lut_shift: u32,
    lut_mask: u32,
    pad0: u32,
};

@group(0) @binding(0) var<storage, read> payload: array<u32>;
@group(0) @binding(1) var<storage, read> tile_row_rates: array<TileRowRate>;
@group(0) @binding(2) var<storage, read> lut_h2: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> y_buf: array<u32>;
@group(0) @binding(6) var<uniform> cfg: GemvSgCfg;

var<workgroup> lut_tg: array<u32, 1024>;
var<workgroup> partial: array<array<f32, 16>, 16>;

fn lut_lookup_u32(idx: u32) -> u32 {
    if (USE_SMEM_LUT) {
        return lut_tg[idx];
    }
    return lut_h2[idx];
}

fn load_x_pair(k: u32, half: u32, p: u32, full_tile: bool) -> vec2<f32> {
    let p_global = 4u * half + p;
    let col0 = 16u * k + 2u * p_global;
    if (USE_F16_IO) {
        let word_idx = (cfg.x_elem_shift >> 1u) + (col0 >> 1u);
        if (full_tile || col0 + 1u < cfg.valid_cols) {
            return unpack2x16float(x_buf[word_idx]);
        }
        if (col0 < cfg.valid_cols) {
            return vec2<f32>(unpack2x16float(x_buf[word_idx]).x, 0.0);
        }
        return vec2<f32>(0.0);
    } else {
        let base = cfg.x_elem_shift + col0;
        if (full_tile || col0 + 1u < cfg.valid_cols) {
            return vec2<f32>(bitcast<f32>(x_buf[base]), bitcast<f32>(x_buf[base + 1u]));
        }
        var x0 = 0.0;
        if (col0 < cfg.valid_cols) { x0 = bitcast<f32>(x_buf[base]); }
        return vec2<f32>(x0, 0.0);
    }
}

fn gemv_sg_eval_k(
    tile_base: u32, r: u32, half: u32, sg_lane: u32,
    nc: u32, fb: u32, fine_delta: f32, k: u32,
    acc_c_in: f32, acc_f_in: f32
) -> vec2<f32> {
    var st: array<u32, 4>;
    if (nc == 32u) {
        let curr = payload[tile_base + r];
        let prev = subgroupShuffle(curr, (sg_lane & ~15u) | ((sg_lane + 15u) & 15u));
        let p_base = 4u * half;
        for (var p = 0u; p < 4u; p++) {
            st[p] = state32(curr, prev, p_base + p);
        }
    } else {
        let rp = make_ring_row_plan(r, nc);
        let w0 = payload[tile_base + rp.w0_idx];
        let w1 = payload[tile_base + rp.w1_idx];
        let w2 = payload[tile_base + rp.w2_idx];
        let hi = funnel_hi32(w0, w1, rp.shift);
        let lo = funnel_hi32(w1, w2, rp.shift);
        let p_base = 4u * half;
        for (var p = 0u; p < 4u; p++) {
            st[p] = window_extract16(hi, lo, ((p_base + p + 1u) * nc) >> 3u);
        }
    }

    var f4_w = 0u;
    var f2_w = 0u;
    var f1_m = 0u;
    if (fb != 0u) {
        var plane = tile_base + (nc >> 1u);
        if ((fb & 4u) != 0u) {
            f4_w = payload[plane + 16u * half + r];
            plane += 32u;
        }
        if ((fb & 2u) != 0u) {
            f2_w = payload[plane + r] >> (16u * half);
            plane += 16u;
        }
        if ((fb & 1u) != 0u) {
            f1_m = ((payload[plane + (r >> 1u)] >> (16u * (r & 1u))) >> (8u * half)) & 0xFFu;
        }
    }

    let full_tile = (16u * k + 16u) <= cfg.valid_cols;
    let factored1 = (!VAR_RATE) && (STATIC_FB == 1u);
    let bias = select(0.0, f32((1u << fb) - 1u) * 0.5, fb != 0u);
    var hc = vec2<f32>(0.0);
    var hf = vec2<f32>(0.0);

    for (var p = 0u; p < 4u; p++) {
        let h = st[p] * 0x61C88647u;
        var w = unpack2x16float(lut_lookup_u32((h >> cfg.lut_shift) & cfg.lut_mask) ^ (h & 0x80008000u));
        let xp = load_x_pair(k, half, p, full_tile);

        if (factored1) {
            let m = f1_m >> (2u * p);
            hf += select(-xp, xp, vec2<bool>((m & 1u) != 0u, (m & 2u) != 0u));
        } else if (!VAR_RATE && STATIC_FB >= 2u) {
            var vf = vec2<f32>(0.0);
            if (STATIC_FB == 2u) {
                vf = fine2_centered_f2(f2_w >> (4u * p));
            } else if (STATIC_FB == 3u) {
                let m = f1_m >> (2u * p);
                vf = fine2_centered_f2(f2_w >> (4u * p)) +
                     select(vec2<f32>(-2.0), vec2<f32>(2.0), vec2<bool>((m & 1u) != 0u, (m & 2u) != 0u));
            } else {
                vf = fine4_centered_f2(f4_w >> (8u * p));
                if (STATIC_FB == 5u) {
                    let m = f1_m >> (2u * p);
                    vf += select(vec2<f32>(-8.0), vec2<f32>(8.0), vec2<bool>((m & 1u) != 0u, (m & 2u) != 0u));
                } else if (STATIC_FB == 6u) {
                    vf = fma(vec2<f32>(16.0), fine2_centered_f2(f2_w >> (4u * p)), vf);
                }
            }
            w = fma(vec2<f32>(fine_delta), vf, w);
        } else if (fb != 0u) {
            var u = vec2<u32>(0u);
            if ((fb & 4u) != 0u) {
                let b = f4_w >> (8u * p);
                u = vec2<u32>(b & 15u, (b >> 4u) & 15u);
            }
            if ((fb & 2u) != 0u) {
                let w2 = f2_w >> (4u * p);
                u |= vec2<u32>(w2 & 3u, (w2 >> 2u) & 3u) << vec2<u32>(fb & 4u);
            }
            if ((fb & 1u) != 0u) {
                let m = f1_m >> (2u * p);
                u |= vec2<u32>(m & 1u, (m >> 1u) & 1u) << vec2<u32>(fb & 6u);
            }
            w = fma(vec2<f32>(u) - vec2<f32>(bias), vec2<f32>(fine_delta), w);
        }
        hc = fma(w, xp, hc);
    }

    var ac = acc_c_in + hc.x + hc.y;
    var af = acc_f_in;
    if (factored1) {
        af = fma(0.5, hf.x + hf.y, af);
    }
    return vec2<f32>(ac, af);
}

fn gemv_sg_run(tid: u32, sg_lane: u32, n_sg: u32, tr_raw: u32) {
    if (USE_SMEM_LUT) {
        let lut_len = cfg.lut_mask + 1u;
        let wg_threads = n_sg * 32u;
        for (var i = tid; i < lut_len; i += wg_threads) {
            lut_tg[i] = lut_h2[i];
        }
        workgroupBarrier();
    }

    let tr_ok = tr_raw < ((cfg.out_rows_lim + 15u) >> 4u);
    let tr = select(0u, tr_raw, tr_ok);
    let sg_id = tid >> 5u;
    let lane = tid & 31u;
    let r = lane & 15u;
    let half = lane >> 4u;

    let row = tile_row_rates[tr];
    let nc = select(STATIC_NC, row.nc, VAR_RATE);
    let fb = select(STATIC_FB, row.fine_bits, VAR_RATE);
    let stride_words = (nc >> 1u) + 8u * fb;

    var acc = vec2<f32>(0.0);
    let k_iters = (cfg.tiles_per_row + n_sg - 1u) / n_sg;
    for (var it = 0u; it < k_iters; it++) {
        let k = it * n_sg + sg_id;
        let is_active = tr_ok && (k < cfg.tiles_per_row);
        let tb = row.word_offset + select(0u, k * stride_words, is_active);
        let res = gemv_sg_eval_k(tb, r, half, sg_lane, nc, fb, row.fine_delta, k, acc.x, acc.y);
        if (is_active) {
            acc = res;
        }
    }

    var total = acc.x;
    if (!VAR_RATE && STATIC_FB == 1u) {
        total = fma(row.fine_delta, acc.y, acc.x);
    }
    let merged = total + subgroupShuffleXor(total, 16u);
    if (half == 0u) {
        partial[sg_id][r] = merged;
    }
    workgroupBarrier();

    let out_row = 16u * tr + r;
    var y_val = 0.0;
    if (tr_ok && sg_id == 0u && half == 0u && out_row < cfg.out_rows_lim) {
        var sum = 0.0;
        for (var s = 0u; s < n_sg; s++) {
            sum += partial[s][r];
        }
        y_val = sum * scales[out_row];
    }
    let y_next = subgroupShuffleDown(y_val, 1u);
    if (tr_ok && sg_id == 0u) {
        if (USE_F16_IO) {
            if (half == 0u && (r & 1u) == 0u && (out_row + 1u) < cfg.out_rows_lim) {
                y_buf[(cfg.y_elem_shift >> 1u) + (out_row >> 1u)] = pack_f16_ieee(vec2<f32>(y_val, y_next));
            }
        } else {
            if (half == 0u && out_row < cfg.out_rows_lim) {
                y_buf[cfg.y_elem_shift + out_row] = bitcast<u32>(y_val);
            }
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn gemv_sg_wg256(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32
) {
    gemv_sg_run(tid, sg_lane, 8u, wg.y * nwg.x + wg.x);
}

@compute @workgroup_size(512, 1, 1)
fn gemv_sg_wg512(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32
) {
    gemv_sg_run(tid, sg_lane, 16u, wg.y * nwg.x + wg.x);
}
