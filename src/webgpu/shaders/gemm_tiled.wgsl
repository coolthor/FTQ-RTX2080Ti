// 2-stage high-throughput tiled F32 GEMM: Y[M, N] = X[M, K] * W_dec[N, K]^T
// Tile: BM=64, BN=64, BK=16, workgroup (16, 16, 1) = 256 threads, each thread computes 4x4 outputs.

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

@group(0) @binding(0) var<storage, read> w_dec: array<f32>;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> cfg: TiledGemmCfg;

var<workgroup> As: array<array<f32, 17>, 64>; // [64 M][16 K + 1 pad]
var<workgroup> Bs: array<array<f32, 17>, 64>; // [64 N][16 K + 1 pad]

@compute @workgroup_size(16, 16, 1)
fn gemm_f32_tiled(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tx = lid.x; // 0..15 -> 4 N cols (4*tx .. 4*tx+3)
    let ty = lid.y; // 0..15 -> 4 M rows (4*ty .. 4*ty+3)
    let tid = ty * 16u + tx;

    let m_tile = (wg.z * nwg.y + wg.y) * 64u;
    let n_tile = wg.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    // 256 threads load 64x16 = 1024 floats = 4 loads/thread for As and 4 loads/thread for Bs!
    // Map tid -> (row_in_64 = tid >> 2u, col_vec4_k = (tid & 3u) * 4u)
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
            let wbase = cfg.w_word_shift + gn * cfg.ld_w_elems + gk;
            Bs[load_r][load_k + 0u] = w_dec[wbase + 0u];
            Bs[load_r][load_k + 1u] = w_dec[wbase + 1u];
            Bs[load_r][load_k + 2u] = w_dec[wbase + 2u];
            Bs[load_r][load_k + 3u] = w_dec[wbase + 3u];
        } else {
            for (var j = 0u; j < 4u; j++) {
                var vb = 0.0;
                if ((gn < cfg.N) && (gk + j < cfg.K)) {
                    vb = w_dec[cfg.w_word_shift + gn * cfg.ld_w_elems + gk + j];
                }
                Bs[load_r][load_k + j] = vb;
            }
        }
        workgroupBarrier();

        let mr = ty * 4u;
        let nr = tx * 4u;
        for (var kk = 0u; kk < 16u; kk++) {
            let b_vec = vec4<f32>(
                Bs[nr + 0u][kk], Bs[nr + 1u][kk], Bs[nr + 2u][kk], Bs[nr + 3u][kk]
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
