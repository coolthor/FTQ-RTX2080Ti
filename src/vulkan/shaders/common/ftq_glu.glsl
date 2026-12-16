// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_GLU_GLSL
#define FTQ_GLU_GLSL

const uint FTQ_GLU_NONE         = 0u;
const uint FTQ_GLU_SWIGLU       = 1u;
const uint FTQ_GLU_GEGLU        = 2u;
const uint FTQ_GLU_GEGLU_ERF    = 3u;
const uint FTQ_GLU_SWIGLU_OAI   = 4u;
const uint FTQ_GLU_SWIGLU_CLAMP = 5u;
const uint FTQ_GLU_SITU         = 6u;

float ftq_sigmoid_f32(float x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    float e = exp(x);
    return e / (1.0 + e);
}

float ftq_tanh_safe(float x) {
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    return tanh(x);
}

float ftq_erf_approx(float x) {
    float s = (x < 0.0) ? -1.0 : 1.0;
    float ax = abs(x);
    if (ax > 5.5) return s;
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * exp(-ax * ax);
    return s * y;
}

float ftq_apply_glu(uint glu_op, float gate, float up, float alpha, float limit) {
    if (glu_op == FTQ_GLU_SWIGLU) {
        return gate * ftq_sigmoid_f32(gate) * up;
    }
    if (glu_op == FTQ_GLU_GEGLU) {
        const float kSqrt2OverPi = 0.7978845608028654;
        float inner = kSqrt2OverPi * (gate + 0.044715 * gate * gate * gate);
        return 0.5 * gate * (1.0 + ftq_tanh_safe(inner)) * up;
    }
    if (glu_op == FTQ_GLU_GEGLU_ERF) {
        const float kInvSqrt2 = 0.7071067811865475;
        return 0.5 * gate * (1.0 + ftq_erf_approx(gate * kInvSqrt2)) * up;
    }
    if (glu_op == FTQ_GLU_SWIGLU_OAI) {
        float a = (alpha != 0.0) ? alpha : 1.702;
        float l = (limit != 0.0) ? limit : 7.0;
        float xg = min(gate, l);
        float xu = clamp(up, -l, l);
        return xg * ftq_sigmoid_f32(a * xg) * (xu + 1.0);
    }
    if (glu_op == FTQ_GLU_SWIGLU_CLAMP) {
        float l = (limit != 0.0) ? limit : 7.0;
        float xg = min(gate, l);
        float xu = clamp(up, -l, l);
        return xg * ftq_sigmoid_f32(xg) * xu;
    }
    if (glu_op == FTQ_GLU_SITU) {
        float act = (alpha * ftq_tanh_safe(gate / alpha)) * ftq_sigmoid_f32(gate);
        float lin = (limit > 0.0) ? (limit * ftq_tanh_safe(up / limit)) : up;
        return act * lin;
    }
    return up;
}

#endif // FTQ_GLU_GLSL
