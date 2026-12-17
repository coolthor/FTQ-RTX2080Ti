// Dense GEMM WGSL kernels:
//   1. gemm_f32_fused: fused dequant + GEMM (16 rows x 8 tokens per workgroup, 128 threads)
//   2. gemm_f32_tiled: 2-stage tiled GEMM (64x64x16, 256 threads, 4x4 register blocking)

override STATIC_NC: u32 = 32u;
override STATIC_FB: u32 = 0u;
override VAR_RATE: bool = false;

struct GemmCfg {
    tiles_per_row: u32,
    valid_cols: u32,
    out_rows_lim: u32,
    batch: u32,
    ld_x_elems: u32,
    ld_y_elems: u32,
    x_word_shift: u32,
    y_word_shift: u32,
    lut_shift: u32,
    lut_mask: u32,
    row_tile_off: u32,
    use_f16_io: u32,
};

@group(0) @binding(0) var<storage, read> payload: array<u32>;
@group(0) @binding(1) var<storage, read> tile_row_rates: array<TileRowRate>;
@group(0) @binding(2) var<storage, read> lut_h2: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(6) var<uniform> cfg: GemmCfg;

// Shared memory for fused GEMM (4096 B LUT + 512 B cw + 4096 B x_sm + 4096 B partial = 12800 B / 12.5 KiB)
var<workgroup> lut_tg: array<u32, 1024>;
var<workgroup> cw_sm: array<array<u32, 16>, 8>;
var<workgroup> x_sm: array<array<array<f32, 16>, 8>, 8>; // [team][m][col_in_tile]
var<workgroup> partial: array<array<array<f32, 16>, 8>, 8>; // [team][m][r]

@compute @workgroup_size(128, 1, 1)
fn gemm_f32_fused(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let lut_len = cfg.lut_mask + 1u;
    for (var i = tid; i < lut_len; i += 128u) {
        lut_tg[i] = lut_h2[i];
    }
    workgroupBarrier();

    let tr = cfg.row_tile_off + wg.x;
    let r = tid & 15u;
    let team = tid >> 4u; // 0..7
    let row = tile_row_rates[tr];
    let nc = select(STATIC_NC, row.nc, VAR_RATE);
    let fb = select(STATIC_FB, row.fine_bits, VAR_RATE);
    let stride_words = (nc >> 1u) + 8u * fb;

    let m_base = (wg.z * nwg.y + wg.y) * 8u;
    let m_cnt = select(0u, min(8u, cfg.batch - m_base), m_base < cfg.batch);
    let bias = select(0.0, f32((1u << fb) - 1u) * 0.5, fb != 0u);

    var acc: array<f32, 8>;
    for (var m = 0u; m < 8u; m++) {
        acc[m] = 0.0;
    }

    let k_iters = (cfg.tiles_per_row + 7u) / 8u;
    for (var it = 0u; it < k_iters; it++) {
        let k = it * 8u + team;
        let is_active = k < cfg.tiles_per_row;
        let tile_base = row.word_offset + select(0u, k * stride_words, is_active);

        var st: array<u32, 8>;
        if (nc == 32u) {
            let curr = payload[tile_base + r];
            cw_sm[team][r] = curr;
            workgroupBarrier();
            let prev = cw_sm[team][(r + 15u) & 15u];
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

        // Cooperatively load x[m_base..m_base+m_cnt, 16*k + r] into x_sm[team][m][r].
        let c_idx = 16u * k + r;
        let c_ok = is_active && (c_idx < cfg.valid_cols);
        for (var m = 0u; m < m_cnt; m++) {
            var xv = 0.0;
            if (c_ok) {
                xv = x_buf[cfg.x_word_shift + (m_base + m) * cfg.ld_x_elems + c_idx];
            }
            x_sm[team][m][r] = xv;
        }
        workgroupBarrier();

        if (is_active) {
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

            var pairs: array<vec2<f32>, 8>;
            for (var p = 0u; p < 8u; p++) {
                let h = st[p] * 0x61C88647u;
                var w = unpack2x16float(lut_tg[(h >> cfg.lut_shift) & cfg.lut_mask] ^ (h & 0x80008000u));
                if (fb != 0u) {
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
                    w = fma(vec2<f32>(u) - vec2<f32>(bias), vec2<f32>(row.fine_delta), w);
                }
                pairs[p] = w;
            }

            for (var m = 0u; m < m_cnt; m++) {
                var s = 0.0;
                for (var p = 0u; p < 8u; p++) {
                    let x0 = x_sm[team][m][2u * p];
                    let x1 = x_sm[team][m][2u * p + 1u];
                    s = fma(pairs[p].x, x0, s);
                    s = fma(pairs[p].y, x1, s);
                }
                acc[m] += s;
            }
        }
        workgroupBarrier();
    }

    for (var m = 0u; m < m_cnt; m++) {
        partial[team][m][r] = acc[m];
    }
    workgroupBarrier();

    if (team == 0u) {
        let local_out_row = 16u * wg.x + r;
        if (local_out_row < cfg.out_rows_lim) {
            let scale_row = 16u * tr + r;
            let rs = scales[scale_row];
            for (var m = 0u; m < m_cnt; m++) {
                var sum = 0.0;
                for (var t = 0u; t < 8u; t++) {
                    sum += partial[t][m][r];
                }
                y_buf[cfg.y_word_shift + (m_base + m) * cfg.ld_y_elems + local_out_row] = sum * rs;
            }
        }
    }
}

// 2-stage tiled F32 GEMM: Y[M, N] = X[M, K] * W_decoded[N, K]^T
// Note: here binding(0) = W_decoded (F32 [N, K]), binding(4) = X (F32 [M, K]), binding(5) = Y (F32 [M, N]).
// Wait: let's keep a separate bind group layout or reuse bindings cleanly:
// Binding 0: w_dec (read, f32), Binding 1: x_buf (read, f32), Binding 2: y_buf (read_write, f32), Binding 3: cfg.
// Put gemm_tiled in its own shader or separate entry point? Putting gemm_tiled in epilogue or separate gemm_tiled.wgsl avoids binding mismatch!
