// Epilogue, bias/residual add, GLU variants, and F32<->F16 padding/packing helpers

struct EpilogueCfg {
    glu_op: u32,
    glu_alpha: f32,
    glu_limit: f32,
    bias_kind: u32,
    gbias_kind: u32,
    out_rows: u32,
    batch: u32,
    has_gate: u32,
    ld_u_elems: u32,
    ld_g_elems: u32,
    ld_y_elems: u32,
    bias_row_elems: u32,
    gbias_row_elems: u32,
    u_word_shift: u32,
    g_word_shift: u32,
    bias_word_shift: u32,
    gbias_word_shift: u32,
    y_word_shift: u32,
    u_from_y: u32,
    ext_up: u32,
};

@group(0) @binding(0) var<storage, read> u_buf: array<f32>;
@group(0) @binding(1) var<storage, read> g_buf: array<f32>;
@group(0) @binding(2) var<storage, read> bias_buf: array<f32>;
@group(0) @binding(3) var<storage, read> gbias_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(5) var<uniform> cfg: EpilogueCfg;

fn safe_exp(x: f32) -> f32 {
    return exp(clamp(x, -80.0, 80.0));
}

fn safe_tanh(x: f32) -> f32 {
    if (x > 15.0) { return 1.0; }
    if (x < -15.0) { return -1.0; }
    return tanh(x);
}

fn ep_erf(x: f32) -> f32 {
    let ax = abs(x);
    let t = 1.0 / fma(0.3275911, ax, 1.0);
    let poly = t * fma(t, fma(t, fma(t, fma(t, 1.061405429, -1.453152027), 1.421413741), -0.284496736), 0.254829592);
    let r = 1.0 - poly * exp(-min(ax * ax, 80.0));
    return select(-r, r, x >= 0.0);
}

fn ep_glu(op: u32, g_in: f32, u_in: f32, alpha: f32, limit: f32) -> f32 {
    var g = g_in;
    var u = u_in;
    switch (op) {
        case 1u: {
            return (g / (1.0 + safe_exp(-g))) * u;
        }
        case 2u: {
            return 0.5 * g * (1.0 + safe_tanh(0.79788456080286535588 * g * (1.0 + 0.044715 * g * g))) * u;
        }
        case 3u: {
            return 0.5 * g * (1.0 + ep_erf(g * 0.70710678118654752440)) * u;
        }
        case 4u: {
            g = min(g, limit);
            u = clamp(u, -limit, limit);
            return (g / (1.0 + safe_exp(-g * alpha))) * (1.0 + u);
        }
        case 5u: {
            g = min(g, limit);
            u = clamp(u, -limit, limit);
            return (g / (1.0 + safe_exp(-g))) * u;
        }
        case 6u: {
            let act = (alpha * safe_tanh(g * (1.0 / alpha))) * (1.0 / (1.0 + safe_exp(-g)));
            let lin = select(u, limit * safe_tanh(u * (1.0 / limit)), limit > 0.0);
            return act * lin;
        }
        default: {
            return u;
        }
    }
}

fn load_bias(is_gate: bool, kind: u32, row_elems: u32, word_shift: u32, m: u32, r: u32) -> f32 {
    if (kind == 0u) { return 0.0; }
    let idx = word_shift + select(m * row_elems + r, r, kind == 1u);
    if (is_gate) {
        return gbias_buf[idx];
    }
    return bias_buf[idx];
}

@compute @workgroup_size(64, 4, 1)
fn epilogue_apply(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let r = wg.x * 64u + lid.x;
    let m = (wg.z * nwg.y + wg.y) * 4u + lid.y;
    if (r >= cfg.out_rows || m >= cfg.batch) {
        return;
    }

    let y_idx = cfg.y_word_shift + m * cfg.ld_y_elems + r;
    var u_val = 0.0;
    if (cfg.u_from_y != 0u) {
        u_val = y_buf[y_idx];
    } else {
        u_val = u_buf[cfg.u_word_shift + m * cfg.ld_u_elems + r];
    }
    let b_val = load_bias(false, cfg.bias_kind, cfg.bias_row_elems, cfg.bias_word_shift, m, r);

    if (cfg.ext_up != 0u) {
        // EXT_UP: w computes gate (in u_val), bias supplies external up (b_val)
        y_buf[y_idx] = ep_glu(cfg.glu_op, u_val, b_val, cfg.glu_alpha, cfg.glu_limit);
    } else if (cfg.has_gate != 0u) {
        let g_val = g_buf[cfg.g_word_shift + m * cfg.ld_g_elems + r] +
                    load_bias(true, cfg.gbias_kind, cfg.gbias_row_elems, cfg.gbias_word_shift, m, r);
        y_buf[y_idx] = ep_glu(cfg.glu_op, g_val, u_val + b_val, cfg.glu_alpha, cfg.glu_limit);
    } else {
        y_buf[y_idx] = u_val + b_val;
    }
}

// Single read_write y_buf path when bias == y (in-place residual add, zero aliased read+read_write bindings!).
@compute @workgroup_size(64, 4, 1)
fn epilogue_apply_inplace(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let r = wg.x * 64u + lid.x;
    let m = (wg.z * nwg.y + wg.y) * 4u + lid.y;
    if (r >= cfg.out_rows || m >= cfg.batch) {
        return;
    }
    let y_idx = cfg.y_word_shift + m * cfg.ld_y_elems + r;
    let u_val = u_buf[cfg.u_word_shift + m * cfg.ld_u_elems + r];
    let b_val = y_buf[y_idx];
    if (cfg.ext_up != 0u) {
        y_buf[y_idx] = ep_glu(cfg.glu_op, u_val, b_val, cfg.glu_alpha, cfg.glu_limit);
    } else {
        y_buf[y_idx] = u_val + b_val;
    }
}
