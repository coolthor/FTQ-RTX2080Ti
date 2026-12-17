enable f16;

// 2-stage tiled mixed F32-activation / F16-weight GEMM: Y[M, N] = X[M, K] * W_dec_f16[N, K]^T
// Tile: BM=64, BN=64, BK=16, workgroup (16, 16, 1) = 256 threads, FP32 accumulation.
// Requires even ld_w_elems and even w_word_shift (in f16 elements).

struct TiledGemmCfg {
    M: u32,
    N: u32,
    K: u32,
    ld_w_elems: u32,
    ld_x_elems: u32,
    ld_y_elems: u32,
    w_word_shift: u32,
    x_word_shift: u32,
    y_word_shift: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read> w_dec_u32: array<u32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> cfg: TiledGemmCfg;

var<workgroup> As: array<array<f32, 17>, 64>; // [64 M][16 K + 1 pad]
var<workgroup> Bs: array<array<f16, 18>, 64>; // [64 N][16 K + 2 pad] (32-bit aligned rows)

@compute @workgroup_size(16, 16, 1)
fn gemm_f16_tiled_64x64(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tx = lid.x; // 0..15 -> 4 N cols
    let ty = lid.y; // 0..15 -> 4 M rows
    let tid = ty * 16u + tx;

    let m_tile = (wg.z * nwg.y + wg.y) * 64u;
    let n_tile = wg.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    let load_r = tid >> 2u;       // 0..63
    let load_k = (tid & 3u) * 4u; // 0, 4, 8, 12

    for (var k0 = 0u; k0 < cfg.K; k0 += 16u) {
        let gm = m_tile + load_r;
        let gn = n_tile + load_r;
        let gk = k0 + load_k;
        if (gm < cfg.M && gk + 3u < cfg.K) {
            let xbase = cfg.x_word_shift + gm * cfg.ld_x_elems + gk;
            As[load_r][load_k + 0u] = x_buf[xbase + 0u];
            As[load_r][load_k + 1u] = x_buf[xbase + 1u];
            As[load_r][load_k + 2u] = x_buf[xbase + 2u];
            As[load_r][load_k + 3u] = x_buf[xbase + 3u];
        } else {
            for (var j = 0u; j < 4u; j++) {
                var va = 0.0;
                if ((gm < cfg.M) && (gk + j < cfg.K)) {
                    va = x_buf[cfg.x_word_shift + gm * cfg.ld_x_elems + gk + j];
                }
                As[load_r][load_k + j] = va;
            }
        }
        if (gn < cfg.N && gk + 3u < cfg.K) {
            let wbase = (cfg.w_word_shift >> 1u) + gn * (cfg.ld_w_elems >> 1u) + (gk >> 1u);
            let p0 = unpack2x16float(w_dec_u32[wbase + 0u]);
            let p1 = unpack2x16float(w_dec_u32[wbase + 1u]);
            Bs[load_r][load_k + 0u] = f16(p0.x);
            Bs[load_r][load_k + 1u] = f16(p0.y);
            Bs[load_r][load_k + 2u] = f16(p1.x);
            Bs[load_r][load_k + 3u] = f16(p1.y);
        } else {
            var v0 = 0.0h;
            var v1 = 0.0h;
            var v2 = 0.0h;
            var v3 = 0.0h;
            if (gn < cfg.N) {
                let wbase = (cfg.w_word_shift >> 1u) + gn * (cfg.ld_w_elems >> 1u) + (gk >> 1u);
                if (gk < cfg.K) {
                    let p0 = unpack2x16float(w_dec_u32[wbase + 0u]);
                    v0 = f16(p0.x);
                    if (gk + 1u < cfg.K) { v1 = f16(p0.y); }
                }
                if (gk + 2u < cfg.K) {
                    let p1 = unpack2x16float(w_dec_u32[wbase + 1u]);
                    v2 = f16(p1.x);
                    if (gk + 3u < cfg.K) { v3 = f16(p1.y); }
                }
            }
            Bs[load_r][load_k + 0u] = v0;
            Bs[load_r][load_k + 1u] = v1;
            Bs[load_r][load_k + 2u] = v2;
            Bs[load_r][load_k + 3u] = v3;
        }
        workgroupBarrier();

        let mr = ty * 4u;
        let nr = tx * 4u;
        for (var kk = 0u; kk < 16u; kk++) {
            let b_vec = vec4<f32>(
                f32(Bs[nr + 0u][kk]), f32(Bs[nr + 1u][kk]),
                f32(Bs[nr + 2u][kk]), f32(Bs[nr + 3u][kk])
            );
            acc[0] = fma(vec4<f32>(As[mr + 0u][kk]), b_vec, acc[0]);
            acc[1] = fma(vec4<f32>(As[mr + 1u][kk]), b_vec, acc[1]);
            acc[2] = fma(vec4<f32>(As[mr + 2u][kk]), b_vec, acc[2]);
            acc[3] = fma(vec4<f32>(As[mr + 3u][kk]), b_vec, acc[3]);
        }
        workgroupBarrier();
    }

    let mr = ty * 4u;
    let nr = tx * 4u;
    for (var i = 0u; i < 4u; i++) {
        let gm = m_tile + mr + i;
        if (gm < cfg.M) {
            let ybase = cfg.y_word_shift + gm * cfg.ld_y_elems + n_tile + nr;
            if (n_tile + nr + 0u < cfg.N) { y_buf[ybase + 0u] = acc[i].x; }
            if (n_tile + nr + 1u < cfg.N) { y_buf[ybase + 1u] = acc[i].y; }
            if (n_tile + nr + 2u < cfg.N) { y_buf[ybase + 2u] = acc[i].z; }
            if (n_tile + nr + 3u < cfg.N) { y_buf[ybase + 3u] = acc[i].w; }
        }
    }
}
