// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_FWHT_GLSL
#define FTQ_FWHT_GLSL

#include "ftq_common.glsl"

// Shared-memory fallback for 128-point FWHT when subgroupSize != 32.
// Requires `shared float sm_fwht[8][128];` in the including shader.
vec4 fwht128_step_smem(vec4 v, uint grp, uint lane) {
    uvec4 au = floatBitsToUint(v) & 0x7FFFFFFFu;
    uint local_max = max(max(au.x, au.y), max(au.z, au.w));
    sm_fwht[grp][lane] = uintBitsToFloat(local_max);
    barrier();
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (lane < s) {
            uint a = floatBitsToUint(sm_fwht[grp][lane]);
            uint b = floatBitsToUint(sm_fwht[grp][lane + s]);
            sm_fwht[grp][lane] = uintBitsToFloat(max(a, b));
        }
        barrier();
    }
    uint umax = floatBitsToUint(sm_fwht[grp][0]);
    barrier();

    bool extreme = (umax > 0x78000000u && umax < 0x7F800000u);
    bool tiny = (umax > 0u && umax < 0x05800000u);
    if (extreme) {
        v *= 0.00390625;
    } else if (tiny) {
        v = vec4(ldexp_pow2_f32(v.x, 64), ldexp_pow2_f32(v.y, 64),
                 ldexp_pow2_f32(v.z, 64), ldexp_pow2_f32(v.w, 64));
    }

    sm_fwht[grp][lane + 0u]  = v.x;
    sm_fwht[grp][lane + 32u] = v.y;
    sm_fwht[grp][lane + 64u] = v.z;
    sm_fwht[grp][lane + 96u] = v.w;
    barrier();

    for (uint h = 1u; h < 128u; h <<= 1u) {
        for (uint p = 0u; p < 2u; ++p) {
            uint idx_pair = lane + 32u * p;
            uint blk = idx_pair / h;
            uint off = idx_pair % h;
            uint j0 = blk * (h << 1u) + off;
            uint j1 = j0 + h;
            float a = sm_fwht[grp][j0];
            float b = sm_fwht[grp][j1];
            sm_fwht[grp][j0] = a + b;
            sm_fwht[grp][j1] = a - b;
        }
        barrier();
    }

    vec4 outv = vec4(sm_fwht[grp][lane + 0u],
                     sm_fwht[grp][lane + 32u],
                     sm_fwht[grp][lane + 64u],
                     sm_fwht[grp][lane + 96u]);
    barrier();

    outv *= (extreme ? (256.0 * 0.08838834764831844) : 0.08838834764831844);
    if (tiny) {
        outv = vec4(ldexp_pow2_f32(outv.x, -64), ldexp_pow2_f32(outv.y, -64),
                    ldexp_pow2_f32(outv.z, -64), ldexp_pow2_f32(outv.w, -64));
    }
    return outv;
}

#endif // FTQ_FWHT_GLSL
