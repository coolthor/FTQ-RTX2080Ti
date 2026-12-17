// M=1 Dense GEMV WGSL kernels (baseline + workgroup-specialized 128/256)

override STATIC_NC: u32 = 32u;
override STATIC_FB: u32 = 0u;
override VAR_RATE: bool = false;

struct GemvCfg {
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
@group(0) @binding(4) var<storage, read> x_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(6) var<uniform> cfg: GemvCfg;

var<workgroup> lut_tg: array<u32, 1024>;
var<workgroup> cw_sm: array<array<array<u32, 16>, 16>, 2>;
var<workgroup> partial: array<array<f32, 16>, 16>;

fn gemv_eval_k(
    tile_base: u32, r: u32, team: u32, buf_idx: u32, nc: u32, fb: u32,
    fine_delta: f32, k: u32,
    acc_c_in: f32, acc_f_in: f32
) -> vec2<f32> {
    var st: array<u32, 8>;
    if (nc == 32u) {
        let curr = payload[tile_base + r];
        cw_sm[buf_idx][team][r] = curr;
        workgroupBarrier();
        let prev = cw_sm[buf_idx][team][(r + 15u) & 15u];
        for (var p = 0u; p < 8u; p++) {
            st[p] = state32(curr, prev, p);
        }
    } else {
        workgroupBarrier();
        let rp = make_ring_row_plan(r, nc);
        let w0 = payload[tile_base + rp.w0_idx];
        let w1 = payload[tile_base + rp.w1_idx];
        let w2 = payload[tile_base + rp.w2_idx];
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
        var plane = tile_base + (nc >> 1u);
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

    // Load 16 x values (branch-free in the common valid_cols == pc case).
    let x_base = cfg.x_elem_shift + 16u * k;
    var xv: array<vec4<f32>, 4>;
    if (16u * k + 16u <= cfg.valid_cols) {
        for (var j = 0u; j < 4u; j++) {
            let xb = x_base + 4u * j;
            xv[j] = vec4<f32>(x_buf[xb], x_buf[xb + 1u], x_buf[xb + 2u], x_buf[xb + 3u]);
        }
    } else {
        for (var j = 0u; j < 4u; j++) {
            let c0 = 16u * k + 4u * j;
            var x0 = 0.0;
            var x1 = 0.0;
            var x2 = 0.0;
            var x3 = 0.0;
            if (c0 + 0u < cfg.valid_cols) { x0 = x_buf[cfg.x_elem_shift + c0 + 0u]; }
            if (c0 + 1u < cfg.valid_cols) { x1 = x_buf[cfg.x_elem_shift + c0 + 1u]; }
            if (c0 + 2u < cfg.valid_cols) { x2 = x_buf[cfg.x_elem_shift + c0 + 2u]; }
            if (c0 + 3u < cfg.valid_cols) { x3 = x_buf[cfg.x_elem_shift + c0 + 3u]; }
            xv[j] = vec4<f32>(x0, x1, x2, x3);
        }
    }

    let factored1 = (!VAR_RATE) && (STATIC_FB == 1u);
    let bias = select(0.0, f32((1u << fb) - 1u) * 0.5, fb != 0u);
    var hc = vec2<f32>(0.0);
    var hf = vec2<f32>(0.0);

    for (var p = 0u; p < 8u; p++) {
        let h = st[p] * 0x61C88647u;
        var w = unpack2x16float(lut_tg[(h >> cfg.lut_shift) & cfg.lut_mask] ^ (h & 0x80008000u));
        let v4 = xv[p >> 1u];
        let xp = select(v4.xy, v4.zw, (p & 1u) != 0u);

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
                let b = select(f4_hi, f4_lo, p < 4u) >> (8u * (p & 3u));
                vf = fine4_centered_f2(b);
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
                let b = select(f4_hi, f4_lo, p < 4u) >> (8u * (p & 3u));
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

fn gemv_run_teams(tid: u32, n_teams: u32, tr_raw: u32) {
    let lut_len = cfg.lut_mask + 1u;
    let wg_threads = n_teams * 16u;
    for (var i = tid; i < lut_len; i += wg_threads) {
        lut_tg[i] = lut_h2[i];
    }
    workgroupBarrier();

    let tr_ok = tr_raw < ((cfg.out_rows_lim + 15u) >> 4u);
    let tr = select(0u, tr_raw, tr_ok);
    let r = tid & 15u;
    let team = tid >> 4u;
    let row = tile_row_rates[tr];
    let nc = select(STATIC_NC, row.nc, VAR_RATE);
    let fb = select(STATIC_FB, row.fine_bits, VAR_RATE);
    let stride_words = (nc >> 1u) + 8u * fb;

    var acc = vec2<f32>(0.0);
    // Keep uniform iteration count across all teams when nc==32 uses workgroupBarrier inside gemv_eval_k!
    let k_iters = (cfg.tiles_per_row + n_teams - 1u) / n_teams;
    for (var it = 0u; it < k_iters; it++) {
        let k = it * n_teams + team;
        let is_active = tr_ok && (k < cfg.tiles_per_row);
        let tb = row.word_offset + select(0u, k * stride_words, is_active);
        let res = gemv_eval_k(tb, r, team, it & 1u, nc, fb, row.fine_delta, k, acc.x, acc.y);
        if (is_active) {
            acc = res;
        }
    }

    var total = acc.x;
    if (!VAR_RATE && STATIC_FB == 1u) {
        total = fma(row.fine_delta, acc.y, acc.x);
    }
    partial[team][r] = total;
    workgroupBarrier();

    if (tr_ok && team == 0u) {
        let out_row = 16u * tr + r;
        if (out_row < cfg.out_rows_lim) {
            var sum = 0.0;
            for (var t = 0u; t < n_teams; t++) {
                sum += partial[t][r];
            }
            y_buf[cfg.y_elem_shift + out_row] = sum * scales[out_row];
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn gemv_f32_wg128(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    gemv_run_teams(tid, 8u, wg.y * nwg.x + wg.x);
}

@compute @workgroup_size(256, 1, 1)
fn gemv_f32_wg256(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    gemv_run_teams(tid, 16u, wg.y * nwg.x + wg.x);
}
