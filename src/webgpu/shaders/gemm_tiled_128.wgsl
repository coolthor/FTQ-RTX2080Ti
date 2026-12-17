// 2-stage high-throughput tiled F32 GEMM: Y[M, N] = X[M, K] * W_dec[N, K]^T
// Tile: BM=128, BN=128, BK=16, workgroup (16, 16, 1) = 256 threads, each thread computes 8x8 outputs.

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

var<workgroup> As128: array<array<f32, 17>, 128>; // [128 M][16 K + 1 pad]
var<workgroup> Bs128: array<array<f32, 17>, 128>; // [128 N][16 K + 1 pad]

@compute @workgroup_size(16, 16, 1)
fn gemm_f32_tiled_128x128(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tx = lid.x; // 0..15
    let ty = lid.y; // 0..15
    let tid = ty * 16u + tx;

    let m_tile = (wg.z * nwg.y + wg.y) * 128u;
    let n_tile = wg.x * 128u;

    var c00: array<vec4<f32>, 4>;
    var c01: array<vec4<f32>, 4>;
    var c10: array<vec4<f32>, 4>;
    var c11: array<vec4<f32>, 4>;
    for (var i = 0u; i < 4u; i++) {
        c00[i] = vec4<f32>(0.0);
        c01[i] = vec4<f32>(0.0);
        c10[i] = vec4<f32>(0.0);
        c11[i] = vec4<f32>(0.0);
    }

    // 256 threads load 128x16 = 2048 floats = 8 floats/thread (two row halves r and r+64).
    let load_r0 = tid >> 2u;       // 0..63
    let load_k = (tid & 3u) * 4u;  // 0, 4, 8, 12

    let mr0 = ty * 4u;
    let mr1 = mr0 + 64u;
    let nr0 = tx * 4u;
    let nr1 = nr0 + 64u;

    for (var k0 = 0u; k0 < cfg.K; k0 += 16u) {
        let gk = k0 + load_k;
        let full_k = (gk + 3u < cfg.K);

        // Load X tile [128 M, 16 K]
        for (var h = 0u; h < 2u; h++) {
            let sr = load_r0 + h * 64u;
            let gm = m_tile + sr;
            if (gm < cfg.M && full_k) {
                let xbase = cfg.x_word_shift + gm * cfg.ld_x_elems + gk;
                As128[sr][load_k + 0u] = x_buf[xbase + 0u];
                As128[sr][load_k + 1u] = x_buf[xbase + 1u];
                As128[sr][load_k + 2u] = x_buf[xbase + 2u];
                As128[sr][load_k + 3u] = x_buf[xbase + 3u];
            } else {
                for (var j = 0u; j < 4u; j++) {
                    var va = 0.0;
                    if ((gm < cfg.M) && (gk + j < cfg.K)) {
                        va = x_buf[cfg.x_word_shift + gm * cfg.ld_x_elems + gk + j];
                    }
                    As128[sr][load_k + j] = va;
                }
            }
        }

        // Load W_dec tile [128 N, 16 K]
        for (var h = 0u; h < 2u; h++) {
            let sr = load_r0 + h * 64u;
            let gn = n_tile + sr;
            if (gn < cfg.N && full_k) {
                let wbase = cfg.w_word_shift + gn * cfg.ld_w_elems + gk;
                Bs128[sr][load_k + 0u] = w_dec[wbase + 0u];
                Bs128[sr][load_k + 1u] = w_dec[wbase + 1u];
                Bs128[sr][load_k + 2u] = w_dec[wbase + 2u];
                Bs128[sr][load_k + 3u] = w_dec[wbase + 3u];
            } else {
                for (var j = 0u; j < 4u; j++) {
                    var vb = 0.0;
                    if ((gn < cfg.N) && (gk + j < cfg.K)) {
                        vb = w_dec[cfg.w_word_shift + gn * cfg.ld_w_elems + gk + j];
                    }
                    Bs128[sr][load_k + j] = vb;
                }
            }
        }

        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk++) {
            let a0 = vec4<f32>(
                As128[mr0 + 0u][kk], As128[mr0 + 1u][kk], As128[mr0 + 2u][kk], As128[mr0 + 3u][kk]
            );
            let a1 = vec4<f32>(
                As128[mr1 + 0u][kk], As128[mr1 + 1u][kk], As128[mr1 + 2u][kk], As128[mr1 + 3u][kk]
            );
            let b0 = vec4<f32>(
                Bs128[nr0 + 0u][kk], Bs128[nr0 + 1u][kk], Bs128[nr0 + 2u][kk], Bs128[nr0 + 3u][kk]
            );
            let b1 = vec4<f32>(
                Bs128[nr1 + 0u][kk], Bs128[nr1 + 1u][kk], Bs128[nr1 + 2u][kk], Bs128[nr1 + 3u][kk]
            );

            c00[0] = fma(vec4<f32>(a0.x), b0, c00[0]);
            c00[1] = fma(vec4<f32>(a0.y), b0, c00[1]);
            c00[2] = fma(vec4<f32>(a0.z), b0, c00[2]);
            c00[3] = fma(vec4<f32>(a0.w), b0, c00[3]);

            c01[0] = fma(vec4<f32>(a0.x), b1, c01[0]);
            c01[1] = fma(vec4<f32>(a0.y), b1, c01[1]);
            c01[2] = fma(vec4<f32>(a0.z), b1, c01[2]);
            c01[3] = fma(vec4<f32>(a0.w), b1, c01[3]);

            c10[0] = fma(vec4<f32>(a1.x), b0, c10[0]);
            c10[1] = fma(vec4<f32>(a1.y), b0, c10[1]);
            c10[2] = fma(vec4<f32>(a1.z), b0, c10[2]);
            c10[3] = fma(vec4<f32>(a1.w), b0, c10[3]);

            c11[0] = fma(vec4<f32>(a1.x), b1, c11[0]);
            c11[1] = fma(vec4<f32>(a1.y), b1, c11[1]);
            c11[2] = fma(vec4<f32>(a1.z), b1, c11[2]);
            c11[3] = fma(vec4<f32>(a1.w), b1, c11[3]);
        }

        workgroupBarrier();
    }

    for (var i = 0u; i < 4u; i++) {
        let gm0 = m_tile + mr0 + i;
        if (gm0 < cfg.M) {
            let ybase0 = cfg.y_word_shift + gm0 * cfg.ld_y_elems + n_tile;
            let c0 = ybase0 + nr0;
            if (n_tile + nr0 + 0u < cfg.N) { y_buf[c0 + 0u] = c00[i].x; }
            if (n_tile + nr0 + 1u < cfg.N) { y_buf[c0 + 1u] = c00[i].y; }
            if (n_tile + nr0 + 2u < cfg.N) { y_buf[c0 + 2u] = c00[i].z; }
            if (n_tile + nr0 + 3u < cfg.N) { y_buf[c0 + 3u] = c00[i].w; }
            let c1 = ybase0 + nr1;
            if (n_tile + nr1 + 0u < cfg.N) { y_buf[c1 + 0u] = c01[i].x; }
            if (n_tile + nr1 + 1u < cfg.N) { y_buf[c1 + 1u] = c01[i].y; }
            if (n_tile + nr1 + 2u < cfg.N) { y_buf[c1 + 2u] = c01[i].z; }
            if (n_tile + nr1 + 3u < cfg.N) { y_buf[c1 + 3u] = c01[i].w; }
        }
        let gm1 = m_tile + mr1 + i;
        if (gm1 < cfg.M) {
            let ybase1 = cfg.y_word_shift + gm1 * cfg.ld_y_elems + n_tile;
            let c0 = ybase1 + nr0;
            if (n_tile + nr0 + 0u < cfg.N) { y_buf[c0 + 0u] = c10[i].x; }
            if (n_tile + nr0 + 1u < cfg.N) { y_buf[c0 + 1u] = c10[i].y; }
            if (n_tile + nr0 + 2u < cfg.N) { y_buf[c0 + 2u] = c10[i].z; }
            if (n_tile + nr0 + 3u < cfg.N) { y_buf[c0 + 3u] = c10[i].w; }
            let c1 = ybase1 + nr1;
            if (n_tile + nr1 + 0u < cfg.N) { y_buf[c1 + 0u] = c11[i].x; }
            if (n_tile + nr1 + 1u < cfg.N) { y_buf[c1 + 1u] = c11[i].y; }
            if (n_tile + nr1 + 2u < cfg.N) { y_buf[c1 + 2u] = c11[i].z; }
            if (n_tile + nr1 + 3u < cfg.N) { y_buf[c1 + 3u] = c11[i].w; }
        }
    }
}
