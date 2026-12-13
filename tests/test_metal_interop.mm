// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

// End-to-end Apple Metal zero-copy & async MTLCommandBuffer interop tests
// (validates the exact integration path used by llama.cpp / external runtimes).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define MCHECK(cond, msg)                                                                   \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

uint16_t f32_to_f16(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

} // namespace

int ftq_test_metal_interop(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
                std::printf("[SKIP] 6b. Metal zero-copy interop skipped (no GPU, FTQ_ALLOW_NO_GPU=1)\n");
                return 0;
            }
            MCHECK(false, "MTLCreateSystemDefaultDevice returned nil");
        }

        /* 1. ftq_metal_create_with_device validation + valid creation */
        ftq_metal_ctx *ctx = nullptr;
        MCHECK(ftq_metal_create_with_device(nullptr, &ctx) == FTQ_E_INVALID_ARG, "create_with_device NULL device");
        NSObject *not_dev = [NSObject new];
        MCHECK(ftq_metal_create_with_device((__bridge void *)not_dev, &ctx) == FTQ_E_INVALID_ARG,
               "create_with_device non-MTLDevice rejected");
        MCHECK(ftq_metal_create_with_device((__bridge void *)dev, &ctx) == FTQ_OK && ctx != nullptr,
               "create_with_device valid MTLDevice");
        MCHECK(ftq_metal_device(ctx) == (__bridge void *)dev, "ftq_metal_device returns same MTLDevice");

        /* Deterministic test weights and activations */
        const uint32_t R = 17u, C = 19u, PR = 128u, PC = 128u, B = 4u;
        std::vector<float> W((size_t)R * C);
        for (size_t i = 0; i < W.size(); ++i)
            W[i] = 0.35f * std::sin((float)(i * 7 + 3)) + 0.15f * std::cos((float)(i * 13 + 1));

        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;
        eo.fit_custom_lut = 1u;
        auto enc = ftq::encode_f32(W.data(), R, C, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                   &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        auto tv = enc.view();

        /* Serialize to .ftq blob and place at non-zero offset (256B) in a shared MTLBuffer */
        uint64_t blob_bytes = 0;
        MCHECK(ftq_blob_size(&tv, &blob_bytes) == FTQ_OK, "blob_size");
        std::vector<uint8_t> blob(blob_bytes, 0);
        MCHECK(ftq_blob_write(&tv, blob.data(), blob_bytes, &blob_bytes) == FTQ_OK, "blob_write");

        ftq_blob_layout lay{};
        MCHECK(ftq_blob_parse_header(blob.data(), blob_bytes, &lay) == FTQ_OK, "blob_parse_header");

        const size_t kBlobOff = 256u;
        id<MTLBuffer> shared_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes + 64u)
                                                     options:MTLResourceStorageModeShared];
        MCHECK(shared_blob != nil, "alloc shared_blob");
        std::memcpy((uint8_t *)shared_blob.contents + kBlobOff, blob.data(), blob_bytes);

        /* Reject MTLStorageModePrivate buffer */
        id<MTLBuffer> priv_blob = [dev newBufferWithLength:(kBlobOff + blob_bytes)
                                                   options:MTLResourceStorageModePrivate];
        MCHECK(priv_blob != nil, "alloc priv_blob");
        ftq_metal_tensor *mt_bad = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)priv_blob,
                                                 kBlobOff, blob_bytes, &mt_bad) == FTQ_E_UNSUPPORTED,
               "Private MTLBuffer rejected by from_blob_buffer");

        /* Zero-copy wrap from shared MTLBuffer at non-zero byte offset */
        ftq_metal_tensor *mt_blob = nullptr;
        MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, blob.data(), (__bridge void *)shared_blob,
                                                 kBlobOff, blob_bytes, &mt_blob) == FTQ_OK,
               "ftq_metal_tensor_from_blob_buffer");

        /* Also test variable-rate zero-copy wrap (tile-row 0 q3=16 on-grid; tile-row 1 q3=32 off-grid due to fine_delta=0.1f, not rate_q3=32) */
        {
            std::vector<float> Wv(32u * 32u);
            for (size_t i = 0; i < Wv.size(); ++i) Wv[i] = 0.25f * std::sin((float)(i * 5 + 2));
            uint16_t tile_row_rates_q3[2] = {16u, 32u};
            ftq_encode_opts vo{};
            ftq_encode_opts_init(&vo);
            vo.quality = FTQ_QUALITY_FAST;
            vo.row_rates_q3 = tile_row_rates_q3;
            auto enc_v = ftq::encode_f32(Wv.data(), 32u, 32u, 32u, FTQ_F_VAR_RATE, FTQ_QUALITY_FAST,
                                         &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_v.row_meta[0].fine_delta = 0.0f; /* q3=16: exact INT8 grid */
            enc_v.row_meta[1].fine_delta = 0.1f; /* off-grid because fine_delta=0.1f (not rate_q3=32) */
            auto tvv = enc_v.view();
            uint64_t vb_sz = 0;
            MCHECK(ftq_blob_size(&tvv, &vb_sz) == FTQ_OK, "var blob_size");
            std::vector<uint8_t> vb(vb_sz);
            MCHECK(ftq_blob_write(&tvv, vb.data(), vb_sz, &vb_sz) == FTQ_OK, "var blob_write");
            id<MTLBuffer> vbuf = [dev newBufferWithBytes:vb.data() length:vb_sz options:MTLResourceStorageModeShared];
            ftq_metal_tensor *mt_v = nullptr;
            MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, vb.data(), (__bridge void *)vbuf, 0u, vb_sz, &mt_v) == FTQ_OK,
                   "var-rate from_blob_buffer");
            std::vector<int8_t> cq(32u * 32u), gq(32u * 32u);
            std::vector<float> cs(32u), gs(32u);
            MCHECK(ftq_dequant_i8(&tvv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq_i8");
            MCHECK(ftq_metal_dequant_i8(ctx, mt_v, gq.data(), gs.data()) == FTQ_OK, "metal var blob dq_i8");
            MCHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Metal var-rate blob dq_i8 bit-identical");
            ftq_metal_tensor_destroy(mt_v);
        }

        /* Prepare inputs & outputs on caller-owned MTLBuffers for single-CommandBuffer async test */
        std::vector<float> X((size_t)B * C);
        for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::cos((float)(i * 11 + 5));

        id<MTLBuffer> bx16 = [dev newBufferWithLength:C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by16 = [dev newBufferWithLength:R * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        for (uint32_t c = 0; c < C; ++c) ((uint16_t *)bx16.contents)[c] = f32_to_f16(X[c]);

        id<MTLBuffer> bq8_pad = [dev newBufferWithLength:(size_t)PR * PC options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc_pad = [dev newBufferWithLength:(size_t)PR * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_unrot = [dev newBufferWithLength:(size_t)R * C * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bf16_pad = [dev newBufferWithLength:(size_t)PR * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_rot_f16 = [dev newBufferWithLength:(size_t)B * PC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx_nosign_f32 = [dev newBufferWithLength:(size_t)B * PC * sizeof(float) options:MTLResourceStorageModeShared];

        std::memset(bx_rot_f32.contents, 0, (size_t)B * PC * sizeof(float));
        std::memset(bx_rot_f16.contents, 0, (size_t)B * PC * sizeof(uint16_t));
        std::memset(bx_nosign_f32.contents, 0, (size_t)B * PC * sizeof(float));
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                float v = X[(size_t)b * C + c];
                ((float *)bx_rot_f32.contents)[(size_t)b * PC + c] = v;
                ((uint16_t *)bx_rot_f16.contents)[(size_t)b * PC + c] = f32_to_f16(v);
                ((float *)bx_nosign_f32.contents)[(size_t)b * PC + c] = v;
            }
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        MCHECK(cmd != nil, "caller commandBuffer");

        /* Chain 6 async Metal encodes into a single caller MTLCommandBuffer (zero intermediate waits) */
        MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_blob, (__bridge void *)cmd,
                                         (__bridge void *)bx16, 0u, (__bridge void *)by16, 0u) == FTQ_OK,
               "encode_gemv_f16");
        MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bq8_pad, 0u, (ptrdiff_t)PC,
                                           (__bridge void *)bsc_pad, 0u, FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_dequant_i8 PADDED");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_unrot, 0u, (ptrdiff_t)(C * sizeof(uint16_t)),
                                           FTQ_DECODE_DEFAULT) == FTQ_OK,
               "encode_decode_f16 DEFAULT");
        MCHECK(ftq_metal_encode_decode_f16(ctx, mt_blob, (__bridge void *)cmd,
                                           (__bridge void *)bf16_pad, 0u, (ptrdiff_t)(PC * sizeof(uint16_t)),
                                           FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK,
               "encode_decode_f16 KEEP_ROTATED|PADDED");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f32 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f16(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f16, 0u, B, PC,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_in_offset,
                                                  1) == FTQ_OK,
               "encode_fwht128_batch_f16 signed");
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_nosign_f32, 0u, B, PC,
                                                  nullptr, 0u, 1) == FTQ_OK,
               "encode_fwht128_batch_f32 unsigned (NULL signs)");

        /* Overlap check on fwht128 must fail cleanly without corrupting cmd */
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd,
                                                  (__bridge void *)bx_rot_f32, 0u, B, PC,
                                                  (__bridge void *)bx_rot_f32, 0u, 1) == FTQ_E_INVALID_ARG,
               "encode_fwht128_batch_f32 rejects overlapping data/signs");

        [cmd commit];
        [cmd waitUntilCompleted];
        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "async MTLCommandBuffer completed");

        /* Verify 1: encode_gemv_f16 vs CPU ftq_gemv_f32 */
        std::vector<float> cpu_y(R);
        MCHECK(ftq_gemv_f32(&tv, X.data(), cpu_y.data(), nullptr) == FTQ_OK, "cpu gemv");
        double gerr = 0.0, gnorm = 0.0;
        for (uint32_t r = 0; r < R; ++r) {
            double d = f16_to_f32(((const uint16_t *)by16.contents)[r]) - cpu_y[r];
            gerr += d * d;
            gnorm += (double)cpu_y[r] * cpu_y[r];
        }
        MCHECK(std::sqrt(gerr / (gnorm + 1e-30)) < 2e-3, "Metal encode_gemv_f16 matches CPU GEMV");

        /* Verify 2: encode_dequant_i8(PADDED) bit-exact vs CPU */
        std::vector<int8_t> cpu_q8((size_t)PR * PC);
        std::vector<float> cpu_sc(PR);
        MCHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)PC, cpu_sc.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dq_i8 PADDED");
        MCHECK(std::memcmp(cpu_q8.data(), bq8_pad.contents, cpu_q8.size()) == 0,
               "Metal encode_dequant_i8 PADDED bit-identical to CPU");
        for (uint32_t r = 0; r < PR; ++r)
            MCHECK(std::fabs(cpu_sc[r] - ((const float *)bsc_pad.contents)[r]) <= 1e-6f * (1.0f + std::fabs(cpu_sc[r])),
                   "Metal encode_dequant_i8 PADDED scales match CPU");

        /* Verify 3: encode_decode_f16 (DEFAULT + KEEP_ROTATED|PADDED) vs CPU ftq_decode_f16 */
        std::vector<uint16_t> cpu_f16_unrot((size_t)R * C), cpu_f16_pad((size_t)PR * PC);
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_unrot.data(), (ptrdiff_t)(C * sizeof(uint16_t)), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
               "cpu dec f16 default");
        MCHECK(ftq_decode_f16(&tv, 0, 0, cpu_f16_pad.data(), (ptrdiff_t)(PC * sizeof(uint16_t)),
                              FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK,
               "cpu dec f16 padded");
        for (size_t i = 0; i < cpu_f16_unrot.size(); ++i)
            MCHECK(std::fabs(f16_to_f32(cpu_f16_unrot[i]) - f16_to_f32(((const uint16_t *)bf16_unrot.contents)[i])) <= 2e-3f,
                   "Metal encode_decode_f16 DEFAULT matches CPU");
        MCHECK(std::memcmp(cpu_f16_pad.data(), bf16_pad.contents, cpu_f16_pad.size() * sizeof(uint16_t)) == 0,
               "Metal encode_decode_f16 KEEP_ROTATED|PADDED bit-identical to CPU");

        /* Verify 4: batch FWHT-128 (f32, f16, unsigned) vs CPU ftq_fwht128_f32 */
        std::vector<float> cpu_xrot((size_t)B * PC, 0.0f), cpu_xnosign((size_t)B * PC, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < C; ++c) {
                cpu_xrot[(size_t)b * PC + c] = X[(size_t)b * C + c];
                cpu_xnosign[(size_t)b * PC + c] = X[(size_t)b * C + c];
            }
            ftq_fwht128_f32(cpu_xrot.data() + (size_t)b * PC, PC / 128u, tv.signs_in, 1);
            ftq_fwht128_f32(cpu_xnosign.data() + (size_t)b * PC, PC / 128u, nullptr, 1);
        }
        for (size_t i = 0; i < cpu_xrot.size(); ++i) {
            MCHECK(std::fabs(cpu_xrot[i] - ((const float *)bx_rot_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 matches CPU");
            MCHECK(std::fabs(cpu_xrot[i] - f16_to_f32(((const uint16_t *)bx_rot_f16.contents)[i])) < 3e-3f,
                   "Metal encode_fwht128_batch_f16 matches CPU");
            MCHECK(std::fabs(cpu_xnosign[i] - ((const float *)bx_nosign_f32.contents)[i]) < 1e-5f,
                   "Metal encode_fwht128_batch_f32 NULL-signs matches CPU");
        }

        /* Verify 5: End-to-end rotated Prefill GEMM:
         *   X_rot (Metal FWHT_in) * (Q8_pad * sc_pad)^T -> Y_rot -> Metal iFWHT_out -> crop == CPU ftq_gemm_f32 */
        id<MTLBuffer> by_rot = [dev newBufferWithLength:(size_t)B * PR * sizeof(float) options:MTLResourceStorageModeShared];
        const auto *xr = static_cast<const float *>(bx_rot_f32.contents);
        const auto *q8 = static_cast<const int8_t *>(bq8_pad.contents);
        const auto *sc = static_cast<const float *>(bsc_pad.contents);
        auto *yr = static_cast<float *>(by_rot.contents);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < PR; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < PC; ++c)
                    acc += (double)xr[(size_t)b * PC + c] * (double)q8[(size_t)r * PC + c];
                yr[(size_t)b * PR + r] = (float)(acc * (double)sc[r]);
            }
        }
        id<MTLCommandBuffer> cmd2 = [q commandBuffer];
        MCHECK(ftq_metal_encode_fwht128_batch_f32(ctx, (__bridge void *)cmd2,
                                                  (__bridge void *)by_rot, 0u, B, PR,
                                                  (__bridge void *)shared_blob, kBlobOff + lay.signs_out_offset,
                                                  0) == FTQ_OK,
               "encode_fwht128_batch_f32 output inverse rotation");
        [cmd2 commit];
        [cmd2 waitUntilCompleted];
        MCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "cmd2 completed");

        std::vector<float> cpu_Y((size_t)B * R);
        MCHECK(ftq_gemm_f32(&tv, B, X.data(), (ptrdiff_t)(C * sizeof(float)),
                            cpu_Y.data(), (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK,
               "cpu gemm_f32");
        double perr = 0.0, pnorm = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t r = 0; r < R; ++r) {
                double d = yr[(size_t)b * PR + r] - cpu_Y[(size_t)b * R + r];
                perr += d * d;
                pnorm += (double)cpu_Y[(size_t)b * R + r] * cpu_Y[(size_t)b * R + r];
            }
        }
        MCHECK(std::sqrt(perr / (pnorm + 1e-30)) < 1e-4, "Metal end-to-end rotated Prefill GEMM matches CPU GEMM");

        ftq_metal_tensor_destroy(mt_blob);

        /* Verify 6: Fractional nc=36/40/44 parity (encode_gemv_f16, gemv_f32, decode_f16, dequant_i8) */
        {
            ftq::ThreadPool pool_f(8);
            const uint16_t frac_rates[] = {18u, 20u, 22u, 26u, 28u, 36u, 44u};
            const uint32_t shapes[][2] = {{128u, 128u}, {33u, 51u}};
            for (const auto &sh : shapes) {
                const uint32_t SR = sh[0], SC = sh[1];
                std::vector<float> SW((size_t)SR * SC), SX(SC);
                for (size_t i = 0; i < SW.size(); ++i) SW[i] = 0.25f * std::sin((float)(i * 17 + 3));
                for (uint32_t c = 0; c < SC; ++c) SX[c] = 0.35f * std::cos((float)(c * 9 + 1));

                id<MTLBuffer> s_bx16 = [dev newBufferWithLength:SC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_by16 = [dev newBufferWithLength:SR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bf16 = [dev newBufferWithLength:(size_t)SR * SC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bq8 = [dev newBufferWithLength:(size_t)SR * SC options:MTLResourceStorageModeShared];
                id<MTLBuffer> s_bsc = [dev newBufferWithLength:SR * sizeof(float) options:MTLResourceStorageModeShared];
                std::vector<float> SX_f16(SC);
                for (uint32_t c = 0; c < SC; ++c) {
                    uint16_t h = f32_to_f16(SX[c]);
                    ((uint16_t *)s_bx16.contents)[c] = h;
                    SX_f16[c] = f16_to_f32(h);
                }

                for (uint16_t q3 : frac_rates) {
                    ftq::OwnedTensor enc = ftq::encode_f32(SW.data(), SR, SC, q3, 0u, FTQ_QUALITY_FAST,
                                                           &pool_f, nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
                    auto tv_f = enc.view();
                    ftq_metal_tensor *mt_f = nullptr;
                    MCHECK(ftq_metal_tensor_create(ctx, &tv_f, &mt_f) == FTQ_OK, "frac tensor_create");

                    std::vector<float> g_y32(SR), c_y32(SR);
                    MCHECK(ftq_metal_gemv_f32(ctx, mt_f, SX.data(), g_y32.data()) == FTQ_OK, "frac metal gemv_f32");
                    MCHECK(ftq_gemv_f32(&tv_f, SX.data(), c_y32.data(), nullptr) == FTQ_OK, "frac cpu gemv_f32");
                    for (uint32_t r = 0; r < SR; ++r)
                        MCHECK(std::fabs(g_y32[r] - c_y32[r]) <= 1e-4f * (1.0f + std::fabs(c_y32[r])),
                               "frac metal gemv_f32 matches CPU");

                    id<MTLCommandBuffer> cbuf = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_f, (__bridge void *)cbuf,
                                                     (__bridge void *)s_bx16, 0u,
                                                     (__bridge void *)s_by16, 0u) == FTQ_OK, "frac encode_gemv_f16");
                    MCHECK(ftq_metal_encode_decode_f16(ctx, mt_f, (__bridge void *)cbuf,
                                                       (__bridge void *)s_bf16, 0u, (ptrdiff_t)(SC * sizeof(uint16_t)),
                                                       FTQ_DECODE_DEFAULT) == FTQ_OK, "frac encode_decode_f16");
                    MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_f, (__bridge void *)cbuf,
                                                       (__bridge void *)s_bq8, 0u, (ptrdiff_t)SC,
                                                       (__bridge void *)s_bsc, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK,
                           "frac encode_dequant_i8");
                    [cbuf commit];
                    [cbuf waitUntilCompleted];
                    MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "frac cbuf completed");

                    std::vector<float> c_yf16(SR);
                    MCHECK(ftq_gemv_f32(&tv_f, SX_f16.data(), c_yf16.data(), nullptr) == FTQ_OK, "frac cpu gemv_f32 f16x");
                    for (uint32_t r = 0; r < SR; ++r) {
                        float gy = f16_to_f32(((const uint16_t *)s_by16.contents)[r]);
                        MCHECK(std::fabs(gy - c_yf16[r]) <= 3e-3f * (1.0f + std::fabs(c_yf16[r])),
                               "frac metal encode_gemv_f16 matches CPU");
                    }

                    std::vector<uint16_t> c_f16((size_t)SR * SC);
                    MCHECK(ftq_decode_f16(&tv_f, 0, 0, c_f16.data(), (ptrdiff_t)(SC * sizeof(uint16_t)),
                                          FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "frac cpu decode_f16");
                    MCHECK(std::memcmp(c_f16.data(), s_bf16.contents, c_f16.size() * sizeof(uint16_t)) == 0,
                           "frac metal encode_decode_f16 bit-exact to CPU");

                    std::vector<int8_t> c_q8((size_t)SR * SC);
                    std::vector<float> c_sc(SR);
                    MCHECK(ftq_dequant_i8(&tv_f, 0, 0, c_q8.data(), (ptrdiff_t)SC, c_sc.data(),
                                          FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "frac cpu dequant_i8");
                    MCHECK(std::memcmp(c_q8.data(), s_bq8.contents, c_q8.size()) == 0,
                           "frac metal encode_dequant_i8 bit-exact to CPU");
                    for (uint32_t r = 0; r < SR; ++r)
                        MCHECK(std::fabs(c_sc[r] - ((const float *)s_bsc.contents)[r]) <= 1e-6f * (1.0f + std::fabs(c_sc[r])),
                               "frac metal dequant_i8 scales match CPU");

                    ftq_metal_tensor_destroy(mt_f);
                }
            }
        }

        /* Verify 7: Odd-shape 17x19 rotated encode_gemv_f16 + x=10000.0f FP16 accumulation overflow test */
        {
            const uint32_t OR = 17u, OC = 19u;
            std::vector<float> OW((size_t)OR * OC);
            for (size_t i = 0; i < OW.size(); ++i) OW[i] = 1e-3f * std::sin((float)(i * 13 + 7));
            std::vector<float> OX(OC, 10000.0f);
            OX[0] = -10000.0f;
            OX[OC - 1u] = 10000.0f;

            id<MTLBuffer> obx = [dev newBufferWithLength:OC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> oby = [dev newBufferWithLength:OR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            std::vector<float> OX_f16(OC);
            for (uint32_t c = 0; c < OC; ++c) {
                uint16_t h = f32_to_f16(OX[c]);
                ((uint16_t *)obx.contents)[c] = h;
                OX_f16[c] = f16_to_f32(h);
            }

            const uint32_t rot_cases[] = {FTQ_F_ROT_IN_128, FTQ_F_ROT_OUT_128, FTQ_F_ROT_BOTH_128};
            for (uint32_t rf : rot_cases) {
                ftq::OwnedTensor enc = ftq::encode_f32(OW.data(), OR, OC, 32u, rf, FTQ_QUALITY_FAST,
                                                       nullptr, nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_o = enc.view();
                ftq_metal_tensor *mt_o = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_o, &mt_o) == FTQ_OK, "odd rot tensor_create");

                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_o, (__bridge void *)cbuf,
                                                 (__bridge void *)obx, 0u, (__bridge void *)oby, 0u) == FTQ_OK,
                       "odd rot encode_gemv_f16");
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "odd rot cbuf completed");

                std::vector<float> c_y(OR);
                MCHECK(ftq_gemv_f32(&tv_o, OX_f16.data(), c_y.data(), nullptr) == FTQ_OK, "odd rot cpu gemv");
                for (uint32_t r = 0; r < OR; ++r) {
                    float gy = f16_to_f32(((const uint16_t *)oby.contents)[r]);
                    MCHECK(std::isfinite(gy) &&
                           std::fabs(gy - c_y[r]) <= 5e-3f * (1.0f + std::fabs(c_y[r])),
                           "odd 17x19 rotated x=10000 encode_gemv_f16 overflow-safe & matches CPU");
                }
                ftq_metal_tensor_destroy(mt_o);
            }
        }

        /* Verify 8: Metal encode_dequant_i8 FP16_1024, fine_delta=4 overflow, VAR_RATE & concurrent reuse */
        {
            const uint32_t DR = 33u, DC = 131u;
            const uint32_t DPR = 128u, DPC = 256u;
            std::vector<float> DW((size_t)DR * DC);
            for (size_t i = 0; i < DW.size(); ++i) DW[i] = 0.6f * std::cos((float)(i * 23 + 11));

            auto check_dequant_parity = [&](const ftq::OwnedTensor &enc, uint32_t dflags, const char *label) -> int {
                auto tv_d = enc.view();
                const uint32_t out_r = (dflags & FTQ_DECODE_PADDED) ? DPR : DR;
                const uint32_t out_c = (dflags & FTQ_DECODE_PADDED) ? DPC : DC;
                ftq_metal_tensor *mt_d = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_d, &mt_d) == FTQ_OK, label);

                id<MTLBuffer> bq = [dev newBufferWithLength:(size_t)out_r * out_c options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)out_r * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_d, (__bridge void *)cbuf,
                                                   (__bridge void *)bq, 0u, (ptrdiff_t)out_c,
                                                   (__bridge void *)bs, 0u, dflags) == FTQ_OK, label);
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, label);

                std::vector<int8_t> cq((size_t)out_r * out_c);
                std::vector<float> cs(out_r);
                MCHECK(ftq_dequant_i8(&tv_d, 0, 0, cq.data(), (ptrdiff_t)out_c, cs.data(), dflags, nullptr) == FTQ_OK, label);
                for (uint32_t r = 0; r < out_r; ++r) {
                    float ms = ((const float *)bs.contents)[r];
                    MCHECK(std::fabs(cs[r] - ms) <= 1e-5f * (1.0f + std::fabs(cs[r])), label);
                    const int8_t *mq = (const int8_t *)bq.contents + (size_t)r * out_c;
                    for (uint32_t c = 0; c < out_c; ++c) {
                        if (std::abs((int)cq[(size_t)r * out_c + c] - (int)mq[c]) > 1) {
                            std::fprintf(stderr, "FAIL [%s] r=%u c=%u cpu=%d metal=%d\n",
                                         label, r, c, (int)cq[(size_t)r * out_c + c], (int)mq[c]);
                            ftq_metal_tensor_destroy(mt_d);
                            return 1;
                        }
                    }
                }
                ftq_metal_tensor_destroy(mt_d);
                return 0;
            };

            /* 8a: FP16_1024 + ROT_BOTH_128 + non-multiple dims */
            ftq::OwnedTensor enc_f16 = ftq::encode_f32(DW.data(), DR, DC, 32u, FTQ_F_ROT_BOTH_128,
                                                       FTQ_QUALITY_FAST, nullptr, nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
            if (check_dequant_parity(enc_f16, FTQ_DECODE_DEFAULT, "Metal dq_i8 FP16_1024 DEFAULT") != 0) return 1;
            if (check_dequant_parity(enc_f16, FTQ_DECODE_PADDED, "Metal dq_i8 FP16_1024 PADDED") != 0) return 1;

            /* 8b: INT8_1024 with fine_delta=4.0f causing grid overflow -> absmax fallback */
            ftq::OwnedTensor enc_ov = ftq::encode_f32(DW.data(), DR, DC, 24u, 0u,
                                                      FTQ_QUALITY_FAST, nullptr, nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            enc_ov.fmt.fine_delta = 4.0f;
            if (check_dequant_parity(enc_ov, FTQ_DECODE_DEFAULT, "Metal dq_i8 fine_delta=4 overflow") != 0) return 1;

            /* 8c: Mixed FTQ_F_VAR_RATE tile rows (nc=32/40/32 + fb=0/1/4) */
            ftq_encode_opts vopts{};
            ftq_encode_opts_init(&vopts);
            vopts.quality = FTQ_QUALITY_FAST;
            const uint16_t r_rates[8] = {16u, 20u, 28u, 48u, 16u, 20u, 28u, 48u}; /* DPR/16 = 8 tile rows */
            vopts.row_rates_q3 = r_rates;
            ftq::OwnedTensor enc_vr = ftq::encode_f32(DW.data(), DR, DC, 28u, FTQ_F_VAR_RATE,
                                                      FTQ_QUALITY_FAST, nullptr, &vopts, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            if (check_dequant_parity(enc_vr, FTQ_DECODE_DEFAULT, "Metal dq_i8 VAR_RATE") != 0) return 1;

            /* 8d: Concurrent multi-threaded encode_dequant_i8 on shared ftq_metal_tensor */
            auto tv_c = enc_f16.view();
            ftq_metal_tensor *mt_shared = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv_c, &mt_shared) == FTQ_OK, "concurrent mt_shared");
            std::vector<int8_t> ref_def((size_t)DR * DC), ref_pad((size_t)DPR * DPC);
            std::vector<float> sc_def(DR), sc_pad(DPR);
            MCHECK(ftq_dequant_i8(&tv_c, 0, 0, ref_def.data(), (ptrdiff_t)DC, sc_def.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "ref def");
            MCHECK(ftq_dequant_i8(&tv_c, 0, 0, ref_pad.data(), (ptrdiff_t)DPC, sc_pad.data(), FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "ref pad");

            std::atomic<int> mt_fail{0};
            std::vector<std::thread> workers;
            for (int tid = 0; tid < 4; ++tid) {
                workers.emplace_back([&, tid] {
                    const uint32_t df = (tid % 2 == 0) ? FTQ_DECODE_DEFAULT : FTQ_DECODE_PADDED;
                    const uint32_t orows = (df & FTQ_DECODE_PADDED) ? DPR : DR;
                    const uint32_t ocols = (df & FTQ_DECODE_PADDED) ? DPC : DC;
                    id<MTLBuffer> tbq = [dev newBufferWithLength:(size_t)orows * ocols options:MTLResourceStorageModeShared];
                    id<MTLBuffer> tbs = [dev newBufferWithLength:(size_t)orows * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> tcmd = [q commandBuffer];
                    if (ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)tcmd,
                                                    (__bridge void *)tbq, 0u, (ptrdiff_t)ocols,
                                                    (__bridge void *)tbs, 0u, df) != FTQ_OK) {
                        mt_fail.store(1);
                        return;
                    }
                    [tcmd commit];
                    [tcmd waitUntilCompleted];
                    if (tcmd.status != MTLCommandBufferStatusCompleted) {
                        mt_fail.store(1);
                        return;
                    }
                    const auto &rq = (df & FTQ_DECODE_PADDED) ? ref_pad : ref_def;
                    const auto &rs = (df & FTQ_DECODE_PADDED) ? sc_pad : sc_def;
                    for (uint32_t r = 0; r < orows; ++r) {
                        if (std::fabs(rs[r] - ((const float *)tbs.contents)[r]) > 1e-5f * (1.0f + std::fabs(rs[r])))
                            mt_fail.store(1);
                        const int8_t *mq = (const int8_t *)tbq.contents + (size_t)r * ocols;
                        for (uint32_t c = 0; c < ocols; ++c) {
                            if (std::abs((int)rq[(size_t)r * ocols + c] - (int)mq[c]) > 1) mt_fail.store(1);
                        }
                    }
                });
            }
            for (auto &w : workers) w.join();
            /* 8e: Deterministic steady-state reuse & two encode_dequant_i8 ops in one MTLCommandBuffer */
            {
                id<MTLBuffer> rq1 = [dev newBufferWithLength:(size_t)DR * DC options:MTLResourceStorageModeShared];
                id<MTLBuffer> rs1 = [dev newBufferWithLength:DR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> rq2 = [dev newBufferWithLength:(size_t)DR * DC options:MTLResourceStorageModeShared];
                id<MTLBuffer> rs2 = [dev newBufferWithLength:DR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd_r = [q commandBuffer];
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)cmd_r,
                                                   (__bridge void *)rq1, 0u, (ptrdiff_t)DC,
                                                   (__bridge void *)rs1, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK, "steady 1");
                MCHECK(ftq_metal_encode_dequant_i8(ctx, mt_shared, (__bridge void *)cmd_r,
                                                   (__bridge void *)rq2, 0u, (ptrdiff_t)DC,
                                                   (__bridge void *)rs2, 0u, FTQ_DECODE_DEFAULT) == FTQ_OK, "steady 2");
                [cmd_r commit];
                [cmd_r waitUntilCompleted];
                MCHECK(cmd_r.status == MTLCommandBufferStatusCompleted, "steady double dequant completed");
                MCHECK(std::memcmp(rq1.contents, rq2.contents, (size_t)DR * DC) == 0,
                       "Steady-state double dequant_i8 in one command buffer matches bit-for-bit");
                for (uint32_t r = 0; r < DR; ++r) {
                    MCHECK(((const float *)rs1.contents)[r] == ((const float *)rs2.contents)[r],
                           "Steady-state double dequant_i8 scales identical");
                    MCHECK(std::fabs(sc_def[r] - ((const float *)rs1.contents)[r]) <= 1e-5f * (1.0f + std::fabs(sc_def[r])),
                           "Steady-state dequant_i8 scale matches CPU");
                }
            }
            ftq_metal_tensor_destroy(mt_shared);
            MCHECK(mt_fail.load() == 0, "Concurrent multi-threaded encode_dequant_i8 shared tensor parity");
        }

        /* Verify 9 (H1): Untested Metal decode kernels across ALL 3 rotations (ROT_IN, ROT_OUT, ROT_BOTH)
         * Covering decode_f16_rot_in, decode_f32_stored_T + fwht128_batch_cols_from_T_to_f16,
         * decode_f32_rot_in, and fwht128_cols_f32 on 145x147 and non-128-multiple ROT_OUT 129x131. */
        {
            ftq::ThreadPool pool_r(8);
            struct RotDecSpec { uint32_t R, C, flags; uint16_t q3; };
            const RotDecSpec rspecs[] = {
                {145u, 147u, FTQ_F_ROT_IN_128,   32u},
                {145u, 147u, FTQ_F_ROT_OUT_128,  32u},
                {145u, 147u, FTQ_F_ROT_BOTH_128, 32u},
                {129u, 131u, FTQ_F_ROT_OUT_128,  40u}, /* pc=144, padded width not multiple of 128 */
                {129u, 131u, FTQ_F_ROT_IN_128,   28u}, /* nc=40 fractional rotated */
            };
            for (const auto &rs : rspecs) {
                std::vector<float> RW((size_t)rs.R * rs.C);
                for (size_t i = 0; i < RW.size(); ++i) RW[i] = 0.5f * std::sin((float)(i * 19 + 5));
                ftq::OwnedTensor enc = ftq::encode_f32(RW.data(), rs.R, rs.C, rs.q3, rs.flags, FTQ_QUALITY_FAST,
                                                       &pool_r, nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_r = enc.view();
                ftq_metal_tensor *mt_r = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_r, &mt_r) == FTQ_OK, "rot dec tensor_create");

                std::vector<float> c_f32((size_t)rs.R * rs.C), m_f32((size_t)rs.R * rs.C);
                MCHECK(ftq_decode_f32(&tv_r, 0, 0, c_f32.data(), (ptrdiff_t)(rs.C * sizeof(float)),
                                      FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rot decode_f32");
                MCHECK(ftq_metal_decode_f32(ctx, mt_r, m_f32.data(), FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "metal rot decode_f32 DEFAULT");
                for (size_t i = 0; i < c_f32.size(); ++i)
                    MCHECK(std::fabs(c_f32[i] - m_f32[i]) <= 2e-5f * (1.0f + std::fabs(c_f32[i])),
                           "Metal decode_f32 DEFAULT matches CPU across all rotation modes");

                id<MTLBuffer> bf16 = [dev newBufferWithLength:(size_t)rs.R * rs.C * sizeof(uint16_t)
                                                      options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cbuf = [q commandBuffer];
                MCHECK(ftq_metal_encode_decode_f16(ctx, mt_r, (__bridge void *)cbuf,
                                                   (__bridge void *)bf16, 0u, (ptrdiff_t)(rs.C * sizeof(uint16_t)),
                                                   FTQ_DECODE_DEFAULT) == FTQ_OK,
                       "metal rot encode_decode_f16 DEFAULT");
                [cbuf commit];
                [cbuf waitUntilCompleted];
                MCHECK(cbuf.status == MTLCommandBufferStatusCompleted, "rot decode_f16 cbuf completed");

                std::vector<uint16_t> c_f16((size_t)rs.R * rs.C);
                MCHECK(ftq_decode_f16(&tv_r, 0, 0, c_f16.data(), (ptrdiff_t)(rs.C * sizeof(uint16_t)),
                                      FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rot decode_f16 DEFAULT");
                for (size_t i = 0; i < c_f16.size(); ++i)
                    MCHECK(std::fabs(f16_to_f32(c_f16[i]) - f16_to_f32(((const uint16_t *)bf16.contents)[i])) <= 2e-3f,
                           "Metal encode_decode_f16 DEFAULT matches CPU across all rotation modes");

                /* Also verify ftq_metal_encode_gemv_f32 across all rotation modes & large dynamic range */
                std::vector<float> rx(rs.C), cy32(rs.R), my32(rs.R);
                for (uint32_t c = 0; c < rs.C; ++c) rx[c] = (c % 17u == 0u) ? 70000.0f : (0.4f * std::sin((float)(c * 5 + 3)));
                MCHECK(ftq_gemv_f32(&tv_r, rx.data(), cy32.data(), nullptr) == FTQ_OK, "cpu gemv_f32 for encode_gemv_f32");
                MCHECK(ftq_metal_gemv_f32(ctx, mt_r, rx.data(), my32.data()) == FTQ_OK, "metal sync gemv_f32 for encode_gemv_f32");
                id<MTLBuffer> bx32 = [dev newBufferWithBytes:rx.data() length:rs.C * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by32 = [dev newBufferWithLength:rs.R * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_xy = [dev newBufferWithLength:std::max(rs.R, rs.C) * sizeof(float) + 4u
                                                   options:MTLResourceStorageModeShared];
                std::memcpy(b_xy.contents, rx.data(), rs.C * sizeof(float));

                id<MTLCommandBuffer> cbuf32 = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)bx32, 0u, (__bridge void *)by32, 0u) == FTQ_OK,
                       "encode_gemv_f32 normal");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)b_xy, 0u, (__bridge void *)b_xy, 0u) == FTQ_OK,
                       "encode_gemv_f32 overlap");
                /* Misaligned and out-of-bounds error checks must not taint cbuf32 */
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)b_xy, 2u, (__bridge void *)by32, 0u) == FTQ_E_BAD_ALIGNMENT,
                       "encode_gemv_f32 rejects unaligned off_x");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_r, (__bridge void *)cbuf32,
                                                 (__bridge void *)bx32, 4u, (__bridge void *)by32, 0u) == FTQ_E_BUFFER_TOO_SMALL,
                       "encode_gemv_f32 rejects oob off_x");
                [cbuf32 commit];
                [cbuf32 waitUntilCompleted];
                MCHECK(cbuf32.status == MTLCommandBufferStatusCompleted, "encode_gemv_f32 cbuf completed");
                double err32 = 0.0, err_ov = 0.0, norm32 = 0.0;
                for (uint32_t r = 0; r < rs.R; ++r) {
                    float gy = ((const float *)by32.contents)[r];
                    float goy = ((const float *)b_xy.contents)[r];
                    MCHECK(std::isfinite(gy) && gy == my32[r],
                           "encode_gemv_f32 bit-exact with ftq_metal_gemv_f32 without FP16 clamping");
                    MCHECK(std::isfinite(goy) && goy == my32[r],
                           "encode_gemv_f32 overlap bit-exact with ftq_metal_gemv_f32");
                    double d1 = (double)gy - cy32[r];
                    double d2 = (double)goy - cy32[r];
                    err32 += d1 * d1;
                    err_ov += d2 * d2;
                    norm32 += (double)cy32[r] * cy32[r];
                }
                MCHECK(std::sqrt(err32 / (norm32 + 1e-30)) < 1e-5,
                       "encode_gemv_f32 matches CPU gemv_f32 L2 rel_err < 1e-5");
                MCHECK(std::sqrt(err_ov / (norm32 + 1e-30)) < 1e-5,
                       "encode_gemv_f32 overlap matches CPU gemv_f32 L2 rel_err < 1e-5");

                ftq_metal_tensor_destroy(mt_r);
            }
        }

        /* Verify 10 (N1 + N2): Concurrent ScratchPool stress test & unrotated nc=32/36/40/44 x=10000 overflow test */
        {
            ftq::ThreadPool pool_c(8);
            /* N1: Concurrent threads sharing ScratchPool across rotated encode_gemv_f16 and ROT_BOTH decode_f16 */
            const uint32_t CR = 145u, CC = 147u;
            std::vector<float> CW((size_t)CR * CC), CX(CC);
            for (size_t i = 0; i < CW.size(); ++i) CW[i] = 0.3f * std::sin((float)(i * 29 + 1));
            for (uint32_t c = 0; c < CC; ++c) CX[c] = 0.4f * std::cos((float)(c * 13 + 7));
            ftq::OwnedTensor enc_s = ftq::encode_f32(CW.data(), CR, CC, 32u, FTQ_F_ROT_BOTH_128,
                                                     FTQ_QUALITY_FAST, &pool_c, nullptr, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
            auto tv_s = enc_s.view();
            ftq_metal_tensor *mt_s = nullptr;
            MCHECK(ftq_metal_tensor_create(ctx, &tv_s, &mt_s) == FTQ_OK, "scratch pool concurrent tensor");

            std::vector<float> CX_f16(CC);
            std::vector<uint16_t> CX_h16(CC);
            for (uint32_t c = 0; c < CC; ++c) {
                CX_h16[c] = f32_to_f16(CX[c]);
                CX_f16[c] = f16_to_f32(CX_h16[c]);
            }
            std::vector<float> cy_ref(CR);
            std::vector<uint16_t> cf16_ref((size_t)CR * CC);
            MCHECK(ftq_gemv_f32(&tv_s, CX_f16.data(), cy_ref.data(), nullptr) == FTQ_OK, "sp ref gemv");
            MCHECK(ftq_decode_f16(&tv_s, 0, 0, cf16_ref.data(), (ptrdiff_t)(CC * sizeof(uint16_t)),
                                  FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "sp ref dec_f16");

            std::atomic<int> sp_fail{0};
            std::vector<std::thread> sp_workers;
            for (int tid = 0; tid < 4; ++tid) {
                sp_workers.emplace_back([&, tid] {
                    id<MTLBuffer> bx = [dev newBufferWithBytes:CX_h16.data() length:CC * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:CR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bf = [dev newBufferWithLength:(size_t)CR * CC * sizeof(uint16_t)
                                                       options:MTLResourceStorageModeShared];
                    for (int iter = 0; iter < 3; ++iter) {
                        id<MTLCommandBuffer> cbuf = [q commandBuffer];
                        if ((tid + iter) % 2 == 0) {
                            if (ftq_metal_encode_gemv_f16(ctx, mt_s, (__bridge void *)cbuf,
                                                          (__bridge void *)bx, 0u, (__bridge void *)by, 0u) != FTQ_OK)
                                sp_fail.store(1);
                        } else {
                            if (ftq_metal_encode_decode_f16(ctx, mt_s, (__bridge void *)cbuf,
                                                            (__bridge void *)bf, 0u, (ptrdiff_t)(CC * sizeof(uint16_t)),
                                                            FTQ_DECODE_DEFAULT) != FTQ_OK)
                                sp_fail.store(1);
                        }
                        [cbuf commit];
                        [cbuf waitUntilCompleted];
                        if (cbuf.status != MTLCommandBufferStatusCompleted) {
                            sp_fail.store(1);
                            continue;
                        }
                        if ((tid + iter) % 2 == 0) {
                            for (uint32_t r = 0; r < CR; ++r) {
                                float gy = f16_to_f32(((const uint16_t *)by.contents)[r]);
                                if (std::fabs(gy - cy_ref[r]) > 3e-3f * (1.0f + std::fabs(cy_ref[r]))) sp_fail.store(1);
                            }
                        } else {
                            for (size_t i = 0; i < cf16_ref.size(); ++i) {
                                if (std::fabs(f16_to_f32(cf16_ref[i]) - f16_to_f32(((const uint16_t *)bf.contents)[i])) > 2e-3f)
                                    sp_fail.store(1);
                            }
                        }
                    }
                });
            }
            for (auto &w : sp_workers) w.join();
            ftq_metal_tensor_destroy(mt_s);
            MCHECK(sp_fail.load() == 0, "Concurrent ScratchPool rotated gemv_f16 & decode_f16 parity");

            /* N2: Unrotated 128x128 x=10000.0f overflow-safety test across nc=32/36/40/44 */
            const uint32_t UR = 128u, UC = 128u;
            std::vector<float> UW((size_t)UR * UC);
            for (size_t i = 0; i < UW.size(); ++i) UW[i] = 1e-3f * std::cos((float)(i * 7 + 3));
            std::vector<float> UX(UC, 10000.0f);
            for (uint32_t c = 0; c < UC; c += 2u) UX[c] = -10000.0f;
            id<MTLBuffer> ubx = [dev newBufferWithLength:UC * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> uby = [dev newBufferWithLength:UR * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> ubx32 = [dev newBufferWithLength:(UC + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> uby32 = [dev newBufferWithLength:(UR + 8u) * sizeof(float) options:MTLResourceStorageModeShared];
            std::memcpy((uint8_t *)ubx32.contents + 16u, UX.data(), UC * sizeof(float));
            std::vector<float> UX_f16(UC);
            for (uint32_t c = 0; c < UC; ++c) {
                uint16_t h = f32_to_f16(UX[c]);
                ((uint16_t *)ubx.contents)[c] = h;
                UX_f16[c] = f16_to_f32(h);
            }
            const uint16_t u_rates[] = {16u, 18u, 20u, 22u, 28u, 32u, 44u};
            for (uint16_t q3 : u_rates) {
                ftq::OwnedTensor enc_u = ftq::encode_f32(UW.data(), UR, UC, q3, 0u, FTQ_QUALITY_FAST,
                                                         &pool_c, nullptr, FTQ_LUT_FP16_1024, FTQ_SCALE_FP16);
                auto tv_u = enc_u.view();
                ftq_metal_tensor *mt_u = nullptr;
                MCHECK(ftq_metal_tensor_create(ctx, &tv_u, &mt_u) == FTQ_OK, "unrot 128x128 fast gemv create");
                id<MTLCommandBuffer> ucmd = [q commandBuffer];
                MCHECK(ftq_metal_encode_gemv_f16(ctx, mt_u, (__bridge void *)ucmd,
                                                 (__bridge void *)ubx, 0u, (__bridge void *)uby, 0u) == FTQ_OK,
                       "unrot 128x128 fast encode_gemv_f16");
                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_u, (__bridge void *)ucmd,
                                                 (__bridge void *)ubx32, 16u, (__bridge void *)uby32, 0u) == FTQ_OK,
                       "unrot 128x128 direct zero-scratch encode_gemv_f32");
                [ucmd commit];
                [ucmd waitUntilCompleted];
                MCHECK(ucmd.status == MTLCommandBufferStatusCompleted, "unrot 128x128 cmd completed");

                std::vector<float> cy_u(UR), cy_u32(UR), my_u32(UR);
                MCHECK(ftq_gemv_f32(&tv_u, UX_f16.data(), cy_u.data(), nullptr) == FTQ_OK, "unrot cpu gemv");
                MCHECK(ftq_gemv_f32(&tv_u, UX.data(), cy_u32.data(), nullptr) == FTQ_OK, "unrot cpu gemv f32");
                MCHECK(ftq_metal_gemv_f32(ctx, mt_u, UX.data(), my_u32.data()) == FTQ_OK, "unrot metal gemv f32");
                for (uint32_t r = 0; r < UR; ++r) {
                    float gy = f16_to_f32(((const uint16_t *)uby.contents)[r]);
                    float gy32 = ((const float *)uby32.contents)[r];
                    MCHECK(std::isfinite(gy) &&
                           std::fabs(gy - cy_u[r]) <= 5e-3f * (1.0f + std::fabs(cy_u[r])),
                           "unrotated 128x128 fast encode_gemv_f16 nc=32/36/40/44 overflow-safe & matches CPU");
                    MCHECK(std::isfinite(gy32) && gy32 == my_u32[r] &&
                           std::fabs(gy32 - cy_u32[r]) <= 1e-4f * (1.0f + std::fabs(cy_u32[r])),
                           "unrotated 128x128 direct encode_gemv_f32 matches Metal/CPU gemv_f32");
                }
                ftq_metal_tensor_destroy(mt_u);
            }
        }

        /* 12. Stage 2: ftq_metal_encode_gemm_f32 contracts, strides, overlap, extreme FWHT, flags */
        {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            MCHECK(q != nil, "stage2 gemm cmd queue");

            const uint32_t GR = 139u, GC = 163u;
            std::vector<float> GW((size_t)GR * GC);
            for (size_t i = 0; i < GW.size(); ++i)
                GW[i] = 0.25f * std::sin((float)(i * 11 + 5)) - 0.12f * std::cos((float)(i * 17 + 3));

            for (uint32_t rot : {0u, (uint32_t)FTQ_F_ROT_BOTH_128}) {
                ftq_encode_opts ge{};
                ftq_encode_opts_init(&ge);
                ge.quality = FTQ_QUALITY_FAST;
                auto g_enc = ftq::encode_f32(GW.data(), GR, GC, 32u, rot, FTQ_QUALITY_FAST, &pool, &ge);
                auto g_tv = g_enc.view();
                uint64_t g_sz = 0;
                MCHECK(ftq_blob_size(&g_tv, &g_sz) == FTQ_OK, "gemm blob_size");
                std::vector<uint8_t> g_blob(g_sz);
                MCHECK(ftq_blob_write(&g_tv, g_blob.data(), g_sz, &g_sz) == FTQ_OK, "gemm blob_write");

                id<MTLBuffer> gw_buf = [dev newBufferWithLength:g_sz options:MTLResourceStorageModeShared];
                std::memcpy(gw_buf.contents, g_blob.data(), g_sz);
                ftq_metal_tensor *mt_g = nullptr;
                MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, g_blob.data(), (__bridge void *)gw_buf, 0u, g_sz, &mt_g) == FTQ_OK,
                       "gemm metal tensor from blob");

                const uint32_t kMaxB = 64u;
                const uint32_t ld_x = GC + 13u; /* 176 floats (704B), strided */
                const uint32_t ld_y = GR + 17u; /* 156 floats (624B), strided */
                const uint32_t max_floats = std::max(kMaxB * ld_x, kMaxB * ld_y) + 32u;
                id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> bxy = [dev newBufferWithLength:(size_t)max_floats * sizeof(float)
                                                    options:MTLResourceStorageModeShared];

                /* Error contracts */
                {
                    id<MTLCommandBuffer> ec = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_MOE_SKIP_MISSING) == FTQ_E_UNSUPPORTED,
                           "gemm rejects FTQ_MOE_SKIP_MISSING");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_STRICT_INT8) == FTQ_E_UNSUPPORTED,
                           "gemm rejects FTQ_GEMM_STRICT_INT8");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     (1u << 15)) == FTQ_E_UNSUPPORTED,
                           "gemm rejects unknown flag bits");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, (ptrdiff_t)(GC * sizeof(float)) + 2,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_E_BAD_ALIGNMENT,
                           "gemm rejects unaligned x_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, (ptrdiff_t)(GR * sizeof(float)) + 2,
                                                     FTQ_GEMM_DEFAULT) == FTQ_E_BAD_ALIGNMENT,
                           "gemm rejects unaligned y_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, -4,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_E_INVALID_ARG,
                           "gemm rejects negative x_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 1u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, (ptrdiff_t)(GR * sizeof(float)) - 4,
                                                     FTQ_GEMM_DEFAULT) == FTQ_E_INVALID_ARG,
                           "gemm rejects short y_row_stride_bytes");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, 0u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_OK,
                           "gemm batch=0 succeeds as no-op");
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)ec, UINT32_MAX - 14u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_E_BAD_SHAPE,
                           "gemm huge batch fails with FTQ_E_BAD_SHAPE");
                }

                /* batch = {1, 4, 35, 64}, strided ld_x/ld_y, flags, plus x == y overlap */
                for (uint32_t batch : {1u, 4u, 35u, 64u}) {
                    std::vector<float> hx((size_t)batch * ld_x, -99.0f);
                    for (uint32_t b = 0; b < batch; ++b) {
                        for (uint32_t c = 0; c < GC; ++c)
                            hx[(size_t)b * ld_x + c] = 0.4f * std::cos((float)((b + 1) * 29 + c * 5)) - 0.1f;
                    }
                    for (uint32_t gemm_flags :
                         {FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16, (uint32_t)FTQ_GEMM_ALLOW_W8A8}) {
                        std::memcpy(bx.contents, hx.data(), hx.size() * sizeof(float));
                        std::memset(by.contents, 0xA5, (size_t)batch * ld_y * sizeof(float));
                        std::memcpy(bxy.contents, hx.data(), hx.size() * sizeof(float));

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_gemm_f32(
                                   ctx, mt_g, (__bridge void *)cmd, batch,
                                   (__bridge void *)bx, 0u, (ptrdiff_t)(ld_x * sizeof(float)),
                                   (__bridge void *)by, 0u, (ptrdiff_t)(ld_y * sizeof(float)),
                                   gemm_flags) == FTQ_OK,
                               "encode_gemm_f32 strided ok");
                        MCHECK(ftq_metal_encode_gemm_f32(
                                   ctx, mt_g, (__bridge void *)cmd, batch,
                                   (__bridge void *)bxy, 0u, (ptrdiff_t)(ld_x * sizeof(float)),
                                   (__bridge void *)bxy, 0u, (ptrdiff_t)(ld_y * sizeof(float)),
                                   gemm_flags) == FTQ_OK,
                               "encode_gemm_f32 x==y overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "gemm cmd completed");

                        const float *gy = (const float *)by.contents;
                        const float *gy_ov = (const float *)bxy.contents;
                        float rel_tol = (gemm_flags == FTQ_GEMM_DEFAULT) ? 2e-4f : 5e-2f;
                        float abs_tol = (gemm_flags == FTQ_GEMM_DEFAULT) ? 1e-4f : 2e-2f;
                        for (uint32_t b = 0; b < batch; ++b) {
                            std::vector<float> cy(GR, 0.0f);
                            MCHECK(ftq_gemv_f32(&g_tv, hx.data() + (size_t)b * ld_x, cy.data(), nullptr) == FTQ_OK,
                                   "cpu gemv ref");
                            for (uint32_t r = 0; r < GR; ++r) {
                                float v = gy[(size_t)b * ld_y + r];
                                float v_ov = gy_ov[(size_t)b * ld_y + r];
                                MCHECK(std::isfinite(v) && v == v_ov, "gemm x==y overlap matches separate");
                                MCHECK(std::fabs(v - cy[r]) <= abs_tol + rel_tol * std::fabs(cy[r]),
                                       "gemm matches CPU ftq_gemv_f32 within flag tolerance");
                            }
                        }
                    }
                }

                /* Extreme coherent inputs (70000.0f and 2^122) under FWHT without overflow */
                if (rot == FTQ_F_ROT_BOTH_128) {
                    const float two_122 = std::ldexp(1.0f, 122);
                    std::vector<float> ex((size_t)2u * GC, 0.0f);
                    for (uint32_t c = 0; c < GC; ++c) {
                        ex[c] = 70000.0f;
                        ex[GC + c] = two_122;
                    }
                    std::memcpy(bx.contents, ex.data(), ex.size() * sizeof(float));
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_g, (__bridge void *)cmd, 2u,
                                                     (__bridge void *)bx, 0u, 0,
                                                     (__bridge void *)by, 0u, 0,
                                                     FTQ_GEMM_DEFAULT) == FTQ_OK,
                           "gemm extreme coherent inputs");
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "gemm extreme cmd completed");
                    const float *gy = (const float *)by.contents;
                    for (uint32_t b = 0; b < 2u; ++b) {
                        std::vector<float> cy(GR, 0.0f);
                        MCHECK(ftq_gemv_f32(&g_tv, ex.data() + (size_t)b * GC, cy.data(), nullptr) == FTQ_OK,
                               "cpu ref extreme");
                        for (uint32_t r = 0; r < GR; ++r) {
                            float v = gy[(size_t)b * GR + r];
                            MCHECK(std::isfinite(v), "gemm extreme finite (no FLT_MAX FWHT overflow)");
                            MCHECK(std::fabs(v - cy[r]) <= 1e-3f * (1.0f + std::fabs(cy[r])),
                                   "gemm extreme relative accuracy");
                        }
                    }
                }

                ftq_metal_tensor_destroy(mt_g);
            }
        }

        /* 13. Stage 2: ftq_metal_moe_table + ftq_metal_encode_moe_gemm_f32 */
        {
            id<MTLCommandQueue> q = [dev newCommandQueue];
            MCHECK(q != nil, "stage2 moe cmd queue");

            const uint32_t MR = 135u, MC = 141u;
            const uint32_t n_slots = 16u;
            const uint32_t n_logical = 20u;
            ftq::ThreadPool moe_pool(4);

            const uint8_t luts[4] = {
                FTQ_LUT_INT8_512,
                FTQ_LUT_FP16_512,
                FTQ_LUT_INT8_1024,
                FTQ_LUT_FP16_1024,
            };
            const uint32_t rots[4] = {
                0u,
                (uint32_t)FTQ_F_ROT_IN_128,
                (uint32_t)FTQ_F_ROT_OUT_128,
                (uint32_t)FTQ_F_ROT_BOTH_128,
            };

            const uint32_t max_tr = (((MR + 127u) / 128u) * 128u) / 16u;
            std::vector<uint16_t> vr_rates(max_tr, 24u);
            for (uint32_t tr = 0; tr < max_tr; ++tr)
                vr_rates[tr] = (uint16_t)(16u + (tr % 4u) * 8u); /* 2.0 .. 5.0 bpw mixed tile rows */

            std::vector<ftq::OwnedTensor> slot_tensors;
            std::vector<std::vector<uint8_t>> slot_blobs(n_slots);
            std::vector<uint8_t> host_headers(n_slots * 64u, 0u);
            uint64_t max_blob_sz = 0u;
            uint64_t total_tight_sz = 0u;

            for (uint32_t s = 0; s < n_slots; ++s) {
                std::vector<float> sw((size_t)MR * MC);
                for (size_t i = 0; i < sw.size(); ++i)
                    sw[i] = 0.3f * std::sin((float)(i * 7 + s * 19 + 1));

                ftq_encode_opts se{};
                ftq_encode_opts_init(&se);
                se.quality = FTQ_QUALITY_FAST;
                uint8_t lut_kind = luts[s % 4u];
                uint32_t flags = rots[(s / 4u) % 4u];
                uint16_t n_code = 32u;
                if (s == 1u || s == 9u) {
                    se.fit_custom_lut = 1u; /* custom LUT slots */
                }
                if (s == 2u || s == 10u) {
                    flags |= FTQ_F_VAR_RATE;
                    se.row_rates_q3 = vr_rates.data();
                    n_code = 28u;
                }
                if (s == 3u) {
                    /* 6.0 bpw FP16_1024 slot */
                    lut_kind = FTQ_LUT_FP16_1024;
                    n_code = 48u;
                }
                slot_tensors.push_back(
                    ftq::encode_f32(sw.data(), MR, MC, n_code, flags, FTQ_QUALITY_FAST, &moe_pool, &se, lut_kind,
                                    FTQ_SCALE_FP16));
                auto stv = slot_tensors.back().view();
                uint64_t bsz = 0u;
                MCHECK(ftq_blob_size(&stv, &bsz) == FTQ_OK, "moe slot blob_size");
                slot_blobs[s].resize(bsz);
                MCHECK(ftq_blob_write(&stv, slot_blobs[s].data(), bsz, &bsz) == FTQ_OK, "moe slot blob_write");
                std::memcpy(host_headers.data() + (size_t)s * 64u, slot_blobs[s].data(), 64u);
                if (bsz > max_blob_sz)
                    max_blob_sz = bsz;
                uint64_t aligned_bsz = (bsz + 63u) & ~uint64_t(63u);
                total_tight_sz += aligned_bsz;
            }

            const uint64_t strided_stride = (max_blob_sz + 63u) & ~uint64_t(63u);
            id<MTLBuffer> strided_buf = [dev newBufferWithLength:(size_t)(n_slots * strided_stride + 256u)
                                                        options:MTLResourceStorageModeShared];
            for (uint32_t s = 0; s < n_slots; ++s) {
                std::memcpy((uint8_t *)strided_buf.contents + 256u + (size_t)s * strided_stride,
                            slot_blobs[s].data(), slot_blobs[s].size());
            }

            id<MTLBuffer> tight_buf = [dev newBufferWithLength:(size_t)(total_tight_sz + 128u)
                                                      options:MTLResourceStorageModeShared];
            {
                uint64_t cur = 128u;
                for (uint32_t s = 0; s < n_slots; ++s) {
                    std::memcpy((uint8_t *)tight_buf.contents + cur, slot_blobs[s].data(), slot_blobs[s].size());
                    cur += slot_blobs[s].size();
                }
            }

            /* Table creation error contracts */
            {
                ftq_metal_moe_table *bad_tbl = nullptr;
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, n_slots, host_headers.data(), (__bridge void *)strided_buf, 260u,
                           strided_stride, &bad_tbl) == FTQ_E_BAD_ALIGNMENT,
                       "moe table rejects unaligned base offset");

                std::vector<float> tiny_w((size_t)17u * 19u, 0.25f);
                ftq_encode_opts te{};
                ftq_encode_opts_init(&te);
                te.quality = FTQ_QUALITY_FAST;
                auto tiny_enc = ftq::encode_f32(tiny_w.data(), 17u, 19u, 24u, 0u, FTQ_QUALITY_FAST, &moe_pool, &te);
                auto tiny_tv = tiny_enc.view();
                uint64_t tiny_sz = 0u;
                MCHECK(ftq_blob_size(&tiny_tv, &tiny_sz) == FTQ_OK, "tiny blob size");
                std::vector<uint8_t> tiny_blob(tiny_sz);
                MCHECK(ftq_blob_write(&tiny_tv, tiny_blob.data(), tiny_sz, &tiny_sz) == FTQ_OK, "tiny blob write");

                id<MTLBuffer> bad_shape_buf = [dev newBufferWithLength:(size_t)(256u + 2u * strided_stride)
                                                              options:MTLResourceStorageModeShared];
                std::memcpy((uint8_t *)bad_shape_buf.contents + 256u, slot_blobs[0].data(), slot_blobs[0].size());
                std::memcpy((uint8_t *)bad_shape_buf.contents + 256u + strided_stride, tiny_blob.data(), tiny_blob.size());
                std::vector<uint8_t> bad_hdrs(2u * 64u);
                std::memcpy(bad_hdrs.data(), host_headers.data(), 64u);
                std::memcpy(bad_hdrs.data() + 64u, tiny_blob.data(), 64u);
                ftq_status bad_shape_st = ftq_metal_moe_table_from_blob_buffer(
                    ctx, 2u, bad_hdrs.data(), (__bridge void *)bad_shape_buf, 256u, strided_stride, &bad_tbl);
                MCHECK(bad_shape_st == FTQ_E_BAD_SHAPE, "moe table rejects mismatched slot shape");

                /* P1-1 wrap-around regression: slots 0 and 1 fit completely, slot 2 starts past buf.length */
                const uint64_t wrap_stride = strided_stride + 64u;
                id<MTLBuffer> short_strided_buf = [dev newBufferWithLength:(size_t)(2u * wrap_stride - 8u)
                                                                  options:MTLResourceStorageModeShared];
                std::memcpy((uint8_t *)short_strided_buf.contents, slot_blobs[0].data(), slot_blobs[0].size());
                std::memcpy((uint8_t *)short_strided_buf.contents + wrap_stride, slot_blobs[1].data(), slot_blobs[1].size());
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, 3u, host_headers.data(), (__bridge void *)short_strided_buf, 0u,
                           wrap_stride, &bad_tbl) == FTQ_E_BUFFER_TOO_SMALL,
                       "moe table rejects strided slots starting past buffer length (no wraparound)");
            }

            ftq_metal_moe_table *tbl_strided = nullptr;
            ftq_metal_moe_table *tbl_tight = nullptr;
            MCHECK(ftq_metal_moe_table_from_blob_buffer(
                       ctx, n_slots, host_headers.data(), (__bridge void *)strided_buf, 256u,
                       strided_stride, &tbl_strided) == FTQ_OK && tbl_strided != nullptr,
                   "moe table strided created");
            MCHECK(ftq_metal_moe_table_from_blob_buffer(
                       ctx, n_slots, host_headers.data(), (__bridge void *)tight_buf, 128u,
                       0u, &tbl_tight) == FTQ_OK && tbl_tight != nullptr,
                   "moe table tight (blob_stride_bytes==0) created");

            const uint32_t n_tokens = 3u, top_k = 4u;
            /* Routing ids: mix valid slots, out-of-range, negative id, missing logical slot (-1) */
            int32_t h_ids[n_tokens * top_k] = {
                0,  3,  19, -1,   /* logical 19 -> slot -1 (missing), -1 -> invalid id; slot 3 = 6bpw FP16_1024 */
                5,  18, 25, 7,    /* all valid slots (5, 18->15, 7) have ROT_IN_128 for 2^122 coherent FWHT test; 25 -> >= n_logical */
                1,  2,  9,  14,   /* custom LUT + var-rate + ROT_OUT + ROT_BOTH with 2^-42 underflow test */
            };
            int32_t h_e2s[n_logical];
            for (uint32_t e = 0; e < n_logical; ++e)
                h_e2s[e] = (e < 16u) ? (int32_t)e : (e == 18u ? 15 : -1);

            id<MTLBuffer> b_ids = [dev newBufferWithLength:sizeof(h_ids) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_e2s = [dev newBufferWithLength:sizeof(h_e2s) options:MTLResourceStorageModeShared];
            std::memcpy(b_ids.contents, h_ids, sizeof(h_ids));
            std::memcpy(b_e2s.contents, h_e2s, sizeof(h_e2s));

            /* Descriptor error contracts */
            {
                id<MTLBuffer> bx = [dev newBufferWithLength:sizeof(float) * MC * n_tokens * top_k
                                                   options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:sizeof(float) * MR * n_tokens * top_k
                                                   options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> ec = [q commandBuffer];
                ftq_moe_gemm_desc d{};
                d.struct_size = sizeof(d) - 4u;
                d.n_tokens = n_tokens;
                d.top_k = top_k;
                d.n_x_slots = 1u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_ABI_MISMATCH,
                       "moe rejects small struct_size");
                d.struct_size = sizeof(d);
                d.flags = FTQ_GEMM_STRICT_INT8;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_UNSUPPORTED,
                       "moe rejects FTQ_GEMM_STRICT_INT8");
                d.flags = FTQ_GEMM_DEFAULT;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)by, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_INVALID_ARG,
                       "moe rejects y aliasing ids");

                struct ExtendedDesc {
                    ftq_moe_gemm_desc base;
                    uint64_t tail = 1u;
                } ext{};
                ext.base.struct_size = sizeof(ext);
                ext.base.n_tokens = n_tokens;
                ext.base.top_k = top_k;
                ext.base.n_x_slots = 1u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &ext.base,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_UNSUPPORTED,
                       "moe rejects non-zero extended tail");

                d = {};
                d.struct_size = sizeof(d);
                d.n_tokens = n_tokens;
                d.top_k = top_k;
                d.n_x_slots = 1u;
                d.n_logical_experts = n_logical;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, nullptr, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_INVALID_ARG,
                       "moe rejects e2s==nullptr with n_logical_experts!=0");
                d.n_logical_experts = 0u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(
                           ctx, tbl_strided, (__bridge void *)ec, &d,
                           (__bridge void *)b_ids, 0u, (__bridge void *)b_e2s, 0u,
                           (__bridge void *)bx, 0u, (__bridge void *)by, 0u) == FTQ_E_INVALID_ARG,
                       "moe rejects e2s!=nullptr with n_logical_experts==0");
            }

            /* Run both tables (strided & tight), n_x_slots={1, top_k}, SKIP_MISSING={0, 1}, and d_x==d_y */
            for (int use_tight = 0; use_tight < 2; ++use_tight) {
                ftq_metal_moe_table *tbl = use_tight ? tbl_tight : tbl_strided;
                for (uint32_t nx : {1u, top_k}) {
                    for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                        const uint32_t ld_x_slot = MC + 9u;
                        const uint32_t ld_x_tok = nx * ld_x_slot + 5u;
                        const uint32_t ld_y_slot = MR + 7u;
                        const uint32_t ld_y_tok = top_k * ld_y_slot + 3u;
                        const float kSentinel = -777.25f;

                        std::vector<float> hx((size_t)n_tokens * ld_x_tok, 0.0f);
                        for (uint32_t t = 0; t < n_tokens; ++t) {
                            for (uint32_t s = 0; s < nx; ++s) {
                                float *xp = hx.data() + (size_t)t * ld_x_tok + (size_t)s * ld_x_slot;
                                for (uint32_t c = 0; c < MC; ++c)
                                    xp[c] = 0.25f * std::sin((float)(t * 31 + s * 13 + c * 3));
                                /* Extreme underflow / overflow isolation on token 1 vs token 2 */
                                if (t == 1u && s == (nx > 1u ? 1u : 0u)) {
                                    for (uint32_t c = 0; c < MC; ++c)
                                        xp[c] = std::ldexp(1.0f, 122);
                                } else if (t == 2u) {
                                    for (uint32_t c = 0; c < MC; ++c)
                                        xp[c] = std::ldexp(1.0f, -42);
                                }
                            }
                        }

                        const size_t max_bytes = std::max(hx.size(), (size_t)n_tokens * ld_y_tok) * sizeof(float) + 256u;
                        id<MTLBuffer> bx = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> by = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bxy = [dev newBufferWithLength:max_bytes options:MTLResourceStorageModeShared];
                        std::memcpy(bx.contents, hx.data(), hx.size() * sizeof(float));
                        std::memcpy(bxy.contents, hx.data(), hx.size() * sizeof(float));
                        std::vector<float> init_y((size_t)n_tokens * ld_y_tok, kSentinel);
                        std::memcpy(by.contents, init_y.data(), init_y.size() * sizeof(float));

                        ftq_moe_gemm_desc d{};
                        d.struct_size = sizeof(d);
                        d.flags = skip;
                        d.n_tokens = n_tokens;
                        d.top_k = top_k;
                        d.n_x_slots = nx;
                        d.n_logical_experts = n_logical;
                        d.ids_slot_stride_bytes = sizeof(int32_t);
                        d.ids_token_stride_bytes = top_k * sizeof(int32_t);
                        d.x_token_stride_bytes = ld_x_tok * sizeof(float);
                        d.x_slot_stride_bytes = ld_x_slot * sizeof(float);
                        d.y_token_stride_bytes = ld_y_tok * sizeof(float);
                        d.y_slot_stride_bytes = ld_y_slot * sizeof(float);

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, tbl, (__bridge void *)cmd, &d,
                                   (__bridge void *)b_ids, 0u,
                                   (__bridge void *)b_e2s, 0u,
                                   (__bridge void *)bx, 0u,
                                   (__bridge void *)by, 0u) == FTQ_OK,
                               "encode_moe_gemm_f32 ok");
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, tbl, (__bridge void *)cmd, &d,
                                   (__bridge void *)b_ids, 0u,
                                   (__bridge void *)b_e2s, 0u,
                                   (__bridge void *)bxy, 0u,
                                   (__bridge void *)bxy, 0u) == FTQ_OK,
                               "encode_moe_gemm_f32 overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "moe cmd completed");

                        const float *gy = (const float *)by.contents;
                        const float *gy_ov = (const float *)bxy.contents;
                        for (uint32_t t = 0; t < n_tokens; ++t) {
                            for (uint32_t k = 0; k < top_k; ++k) {
                                int32_t lid = h_ids[t * top_k + k];
                                int32_t slot = (lid >= 0 && (uint32_t)lid < n_logical) ? h_e2s[lid] : -1;
                                const float *yp = gy + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                const float *yp_ov = gy_ov + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                if (slot < 0 || (uint32_t)slot >= n_slots) {
                                    for (uint32_t r = 0; r < MR; ++r) {
                                        if (skip) {
                                            MCHECK(yp[r] == kSentinel, "SKIP_MISSING preserves destination");
                                        } else {
                                            MCHECK(yp[r] == 0.0f && yp_ov[r] == 0.0f, "missing slot zeros destination");
                                        }
                                    }
                                    continue;
                                }
                                uint32_t xslot = (nx == 1u) ? 0u : k;
                                const float *xp = hx.data() + (size_t)t * ld_x_tok + (size_t)xslot * ld_x_slot;
                                auto stv = slot_tensors[slot].view();
                                std::vector<float> cy(MR, 0.0f);
                                MCHECK(ftq_gemv_f32(&stv, xp, cy.data(), nullptr) == FTQ_OK, "moe cpu ref");
                                for (uint32_t r = 0; r < MR; ++r) {
                                    MCHECK(std::isfinite(yp[r]) && yp[r] == yp_ov[r],
                                           "moe d_x==d_y overlap matches separate");
                                    if (t == 2u) {
                                        /* Underflow isolation check: 2^-42 stays non-zero proportional to CPU ref */
                                        MCHECK(std::fabs(yp[r] - cy[r]) <= 1e-4f * std::fabs(cy[r]) + 1e-18f,
                                               "moe 2^-42 underflow isolation");
                                    } else {
                                        MCHECK(std::fabs(yp[r] - cy[r]) <= 1e-3f * (1.0f + std::fabs(cy[r])),
                                               "moe output matches CPU ftq_gemv_f32");
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /* Grouped MoE MMA path: n_tokens = 64 (rot/non-rot, mixed & uniform rate, skip/zero, overlap, extreme mag) */
            {
                const uint32_t gn_tokens = 64u, gtop_k = 4u;
                std::vector<int32_t> gh_ids(gn_tokens * gtop_k);
                for (uint32_t t = 0; t < gn_tokens; ++t) {
                    for (uint32_t k = 0; k < gtop_k; ++k) {
                        if (t % 17u == 0u && k == 3u) gh_ids[t * gtop_k + k] = (t == 0u) ? 19 : -1;
                        else gh_ids[t * gtop_k + k] = (int32_t)((t * 5u + k * 3u) % 19u);
                    }
                }
                id<MTLBuffer> gb_ids = [dev newBufferWithLength:gh_ids.size() * sizeof(int32_t)
                                                       options:MTLResourceStorageModeShared];
                std::memcpy(gb_ids.contents, gh_ids.data(), gh_ids.size() * sizeof(int32_t));

                /* Also test a uniform-rate MoE table (all slots fixed rate 3.0bpw + ROT_BOTH_128) */
                const uint32_t u_slots = 4u;
                std::vector<ftq::OwnedTensor> u_tensors;
                std::vector<std::vector<uint8_t>> u_blobs;
                std::vector<uint8_t> u_headers(u_slots * 64u);
                size_t u_total = 128u;
                for (uint32_t e = 0; e < u_slots; ++e) {
                    std::vector<float> EW((size_t)MR * MC);
                    for (size_t i = 0; i < EW.size(); ++i)
                        EW[i] = 0.22f * std::sin((float)((e + 1) * 19 + i * 7)) - 0.1f * std::cos((float)(i * 11 + e));
                    ftq_encode_opts ee{};
                    ftq_encode_opts_init(&ee);
                    ee.quality = FTQ_QUALITY_FAST;
                    auto t_enc = ftq::encode_f32(EW.data(), MR, MC, 24u, FTQ_F_ROT_BOTH_128,
                                                 FTQ_QUALITY_FAST, &pool, &ee, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16);
                    auto tv_e = t_enc.view();
                    uint64_t sz_e = 0u;
                    MCHECK(ftq_blob_size(&tv_e, &sz_e) == FTQ_OK, "uniform moe blob_size");
                    std::vector<uint8_t> b_e(sz_e);
                    MCHECK(ftq_blob_write(&tv_e, b_e.data(), sz_e, &sz_e) == FTQ_OK, "uniform moe blob_write");
                    std::memcpy(u_headers.data() + (size_t)e * 64u, b_e.data(), 64u);
                    u_total += sz_e;
                    u_tensors.push_back(std::move(t_enc));
                    u_blobs.push_back(std::move(b_e));
                }
                id<MTLBuffer> u_buf = [dev newBufferWithLength:u_total options:MTLResourceStorageModeShared];
                size_t u_off = 128u;
                for (uint32_t e = 0; e < u_slots; ++e) {
                    std::memcpy((uint8_t *)u_buf.contents + u_off, u_blobs[e].data(), u_blobs[e].size());
                    u_off += u_blobs[e].size();
                }
                ftq_metal_moe_table *tbl_uniform = nullptr;
                MCHECK(ftq_metal_moe_table_from_blob_buffer(
                           ctx, u_slots, u_headers.data(), (__bridge void *)u_buf, 128u, 0u, &tbl_uniform) == FTQ_OK &&
                           tbl_uniform != nullptr,
                       "uniform moe table created");

                for (int mode = 0; mode < 2; ++mode) {
                    ftq_metal_moe_table *mt = (mode == 0) ? tbl_strided : tbl_uniform;
                    uint32_t cur_slots = (mode == 0) ? n_slots : u_slots;
                    std::vector<int32_t> cur_ids = gh_ids;
                    if (mode == 1) {
                        for (int32_t &id : cur_ids) id = (id < 0) ? -1 : (id % (int32_t)u_slots);
                        std::memcpy(gb_ids.contents, cur_ids.data(), cur_ids.size() * sizeof(int32_t));
                    }
                    std::vector<std::vector<float>> cpu_refs((size_t)gn_tokens * gtop_k);
                    std::vector<uint8_t> has_cpu_ref((size_t)gn_tokens * gtop_k, 0u);
                    for (uint32_t skip : {0u, (uint32_t)FTQ_MOE_SKIP_MISSING}) {
                        const uint32_t nx = 1u;
                        const uint32_t ld_x_slot = MC + 4u;
                        const uint32_t ld_x_tok = nx * ld_x_slot;
                        const uint32_t ld_y_slot = MR + 5u;
                        const uint32_t ld_y_tok = gtop_k * ld_y_slot;
                        const float kSentinel = -555.5f;

                        std::vector<float> hx((size_t)gn_tokens * ld_x_tok, 0.0f);
                        for (uint32_t t = 0; t < gn_tokens; ++t) {
                            float *xp = hx.data() + (size_t)t * ld_x_tok;
                            if (t == 1u) {
                                for (uint32_t c = 0; c < MC; ++c) xp[c] = std::ldexp(1.0f, 118);
                            } else if (t == 2u) {
                                for (uint32_t c = 0; c < MC; ++c) xp[c] = std::ldexp(1.0f, -42);
                            } else {
                                for (uint32_t c = 0; c < MC; ++c)
                                    xp[c] = 0.25f * std::sin((float)(t * 17 + c * 3)) + 0.05f;
                            }
                        }

                        const size_t bytes_x = hx.size() * sizeof(float);
                        const size_t bytes_y = (size_t)gn_tokens * ld_y_tok * sizeof(float);
                        const size_t bytes_xy = std::max(bytes_x, bytes_y) + 256u;
                        id<MTLBuffer> gbx = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gby = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        id<MTLBuffer> gbxy = [dev newBufferWithLength:bytes_xy options:MTLResourceStorageModeShared];
                        std::memcpy(gbx.contents, hx.data(), bytes_x);
                        std::memcpy(gbxy.contents, hx.data(), bytes_x);
                        std::vector<float> ginit((size_t)gn_tokens * ld_y_tok, kSentinel);
                        std::memcpy(gby.contents, ginit.data(), bytes_y);

                        ftq_moe_gemm_desc d{};
                        d.struct_size = sizeof(d);
                        d.flags = skip | FTQ_GEMM_ALLOW_FP16;
                        d.n_tokens = gn_tokens;
                        d.top_k = gtop_k;
                        d.n_x_slots = nx;
                        d.n_logical_experts = (mode == 0) ? n_logical : 0u;
                        d.ids_slot_stride_bytes = sizeof(int32_t);
                        d.ids_token_stride_bytes = gtop_k * sizeof(int32_t);
                        d.x_token_stride_bytes = ld_x_tok * sizeof(float);
                        d.x_slot_stride_bytes = ld_x_slot * sizeof(float);
                        d.y_token_stride_bytes = ld_y_tok * sizeof(float);
                        d.y_slot_stride_bytes = ld_y_slot * sizeof(float);

                        id<MTLCommandBuffer> cmd = [q commandBuffer];
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, mt, (__bridge void *)cmd, &d,
                                   (__bridge void *)gb_ids, 0u,
                                   (mode == 0) ? (__bridge void *)b_e2s : nullptr, 0u,
                                   (__bridge void *)gbx, 0u, (__bridge void *)gby, 0u) == FTQ_OK,
                               "grouped moe mma ok");
                        MCHECK(ftq_metal_encode_moe_gemm_f32(
                                   ctx, mt, (__bridge void *)cmd, &d,
                                   (__bridge void *)gb_ids, 0u,
                                   (mode == 0) ? (__bridge void *)b_e2s : nullptr, 0u,
                                   (__bridge void *)gbxy, 0u, (__bridge void *)gbxy, 0u) == FTQ_OK,
                               "grouped moe mma overlap ok");
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "grouped moe cmd completed");

                        const float *gy = (const float *)gby.contents;
                        const float *gy_ov = (const float *)gbxy.contents;
                        for (uint32_t t = 0; t < gn_tokens; ++t) {
                            for (uint32_t k = 0; k < gtop_k; ++k) {
                                int32_t lid = cur_ids[t * gtop_k + k];
                                int32_t slot = (mode == 0)
                                                   ? ((lid >= 0 && (uint32_t)lid < n_logical) ? h_e2s[lid] : -1)
                                                   : ((lid >= 0 && (uint32_t)lid < cur_slots) ? lid : -1);
                                const float *yp = gy + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                const float *yp_ov = gy_ov + (size_t)t * ld_y_tok + (size_t)k * ld_y_slot;
                                if (slot < 0 || (uint32_t)slot >= cur_slots) {
                                    for (uint32_t r = 0; r < MR; ++r) {
                                        if (skip) MCHECK(yp[r] == kSentinel, "grouped moe SKIP_MISSING preserves y");
                                        else MCHECK(yp[r] == 0.0f && yp_ov[r] == 0.0f, "grouped moe zeros missing y");
                                    }
                                    continue;
                                }
                                const size_t pair_idx = (size_t)t * gtop_k + k;
                                if (!has_cpu_ref[pair_idx]) {
                                    const float *xp = hx.data() + (size_t)t * ld_x_tok;
                                    auto stv = (mode == 0) ? slot_tensors[slot].view() : u_tensors[slot].view();
                                    cpu_refs[pair_idx].assign(MR, 0.0f);
                                    MCHECK(ftq_gemv_f32(&stv, xp, cpu_refs[pair_idx].data(), nullptr) == FTQ_OK,
                                           "grouped moe cpu ref");
                                    has_cpu_ref[pair_idx] = 1u;
                                }
                                const std::vector<float> &cy = cpu_refs[pair_idx];
                                float tol_scale = (t == 1u) ? std::ldexp(1.0f, 118) : 0.0f;
                                for (uint32_t r = 0; r < MR; ++r) {
                                    MCHECK(std::isfinite(yp[r]) && yp[r] == yp_ov[r],
                                           "grouped moe x==y overlap matches separate");
                                    const float tol = 2e-2f + 5e-2f * std::fabs(cy[r]) + 5e-3f * tol_scale;
                                    MCHECK(std::fabs(yp[r] - cy[r]) <= tol,
                                           "grouped moe output matches CPU ref within FP16 tol");
                                }
                            }
                        }
                    }
                }
                ftq_metal_moe_table_destroy(tbl_uniform);
            }

            /* 14. Concurrent compute encoder borrowing (GEMV + GEMM + non-grouped & grouped MoE in one encoder) */
            {
                auto ce_tv = slot_tensors[15].view(); /* FTQ_F_ROT_BOTH_128 */
                uint64_t ce_sz = 0u;
                MCHECK(ftq_blob_size(&ce_tv, &ce_sz) == FTQ_OK, "conc blob_size");
                std::vector<uint8_t> ce_blob(ce_sz);
                MCHECK(ftq_blob_write(&ce_tv, ce_blob.data(), ce_sz, &ce_sz) == FTQ_OK, "conc blob_write");
                id<MTLBuffer> ce_wbuf = [dev newBufferWithLength:ce_sz options:MTLResourceStorageModeShared];
                std::memcpy(ce_wbuf.contents, ce_blob.data(), ce_sz);
                ftq_metal_tensor *mt_ce = nullptr;
                MCHECK(ftq_metal_tensor_from_blob_buffer(ctx, ce_blob.data(), (__bridge void *)ce_wbuf, 0u, ce_sz, &mt_ce) == FTQ_OK,
                       "conc metal tensor");

                const uint32_t cb = 20u;
                std::vector<float> hx_c((size_t)cb * MC);
                for (uint32_t t = 0; t < cb; ++t)
                    for (uint32_t c = 0; c < MC; ++c)
                        hx_c[(size_t)t * MC + c] = 0.2f * std::sin((float)(t * 11 + c * 5)) + 0.03f;
                std::vector<int32_t> hids_c((size_t)cb * top_k);
                for (uint32_t t = 0; t < cb; ++t)
                    for (uint32_t k = 0; k < top_k; ++k)
                        hids_c[(size_t)t * top_k + k] = (int32_t)((t * 3u + k) % 16u);

                id<MTLBuffer> bx_c = [dev newBufferWithLength:hx_c.size() * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_gv = [dev newBufferWithLength:MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_gm = [dev newBufferWithLength:(size_t)cb * MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> bids_c = [dev newBufferWithLength:hids_c.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_m1 = [dev newBufferWithLength:(size_t)2u * top_k * MR * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> by_mg = [dev newBufferWithLength:(size_t)cb * top_k * MR * sizeof(float) options:MTLResourceStorageModeShared];
                std::memcpy(bx_c.contents, hx_c.data(), hx_c.size() * sizeof(float));
                std::memcpy(bids_c.contents, hids_c.data(), hids_c.size() * sizeof(int32_t));

                id<MTLCommandBuffer> cmd = [q commandBuffer];
                id<MTLComputeCommandEncoder> conc_enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                MCHECK(conc_enc != nil, "concurrent compute encoder");
                MCHECK(ftq_metal_set_encoder(nullptr, (__bridge void *)cmd, (__bridge void *)conc_enc, 1u) == FTQ_E_INVALID_ARG,
                       "set_encoder rejects null ctx");
                MCHECK(ftq_metal_set_encoder(ctx, (__bridge void *)cmd, (__bridge void *)conc_enc, 1u) == FTQ_OK,
                       "set_encoder binds concurrent encoder");

                MCHECK(ftq_metal_encode_gemv_f32(ctx, mt_ce, (__bridge void *)cmd,
                                                 (__bridge void *)bx_c, 0u, (__bridge void *)by_gv, 0u) == FTQ_OK,
                       "conc gemv");
                MCHECK(ftq_metal_encode_gemm_f32(ctx, mt_ce, (__bridge void *)cmd, cb,
                                                 (__bridge void *)bx_c, 0u, 0, (__bridge void *)by_gm, 0u, 0,
                                                 FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
                       "conc gemm");

                ftq_moe_gemm_desc d_m1{};
                d_m1.struct_size = sizeof(d_m1);
                d_m1.n_tokens = 2u;
                d_m1.top_k = top_k;
                d_m1.n_x_slots = 1u;
                MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl_strided, (__bridge void *)cmd, &d_m1,
                                                     (__bridge void *)bids_c, 0u, nullptr, 0u,
                                                     (__bridge void *)bx_c, 0u, (__bridge void *)by_m1, 0u) == FTQ_OK,
                       "conc moe decode");

                ftq_moe_gemm_desc d_mg = d_m1;
                d_mg.flags = FTQ_GEMM_ALLOW_FP16;
                d_mg.n_tokens = cb;
                MCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl_strided, (__bridge void *)cmd, &d_mg,
                                                     (__bridge void *)bids_c, 0u, nullptr, 0u,
                                                     (__bridge void *)bx_c, 0u, (__bridge void *)by_mg, 0u) == FTQ_OK,
                       "conc moe grouped");

                MCHECK(ftq_metal_set_encoder(ctx, (__bridge void *)cmd, nullptr, 0u) == FTQ_OK,
                       "set_encoder clears concurrent encoder");
                [conc_enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                MCHECK(cmd.status == MTLCommandBufferStatusCompleted, "concurrent multi-op cmd completed");

                std::vector<float> cy_gv(MR, 0.0f);
                MCHECK(ftq_gemv_f32(&ce_tv, hx_c.data(), cy_gv.data(), nullptr) == FTQ_OK, "conc gv cpu");
                const float *pgv = (const float *)by_gv.contents;
                const float *pgm = (const float *)by_gm.contents;
                const float *pm1 = (const float *)by_m1.contents;
                const float *pmg = (const float *)by_mg.contents;
                for (uint32_t r = 0; r < MR; ++r) {
                    MCHECK(std::fabs(pgv[r] - cy_gv[r]) <= 1e-3f * (1.0f + std::fabs(cy_gv[r])), "conc gv parity");
                }
                for (uint32_t t = 0; t < cb; ++t) {
                    std::vector<float> cy(MR, 0.0f);
                    MCHECK(ftq_gemv_f32(&ce_tv, hx_c.data() + (size_t)t * MC, cy.data(), nullptr) == FTQ_OK, "conc gm cpu");
                    for (uint32_t r = 0; r < MR; ++r) {
                        MCHECK(std::fabs(pgm[(size_t)t * MR + r] - cy[r]) <= 2e-2f + 5e-2f * std::fabs(cy[r]), "conc gm parity");
                    }
                    int32_t slot0 = hids_c[(size_t)t * top_k];
                    auto stv = slot_tensors[slot0].view();
                    MCHECK(ftq_gemv_f32(&stv, hx_c.data() + (size_t)t * MC, cy.data(), nullptr) == FTQ_OK, "conc moe cpu");
                    for (uint32_t r = 0; r < MR; ++r) {
                        MCHECK(std::fabs(pmg[((size_t)t * top_k) * MR + r] - cy[r]) <= 2e-2f + 5e-2f * std::fabs(cy[r]),
                               "conc grouped moe parity");
                        if (t < 2u) {
                            MCHECK(std::fabs(pm1[((size_t)t * top_k) * MR + r] - cy[r]) <= 1e-3f * (1.0f + std::fabs(cy[r])),
                                   "conc decode moe parity");
                        }
                    }
                }
                ftq_metal_tensor_destroy(mt_ce);
            }

            ftq_metal_moe_table_destroy(tbl_strided);
            ftq_metal_moe_table_destroy(tbl_tight);
        }

        ftq_metal_destroy(ctx);
        std::printf("[PASS] 6b. Metal zero-copy interop & regression suite (frac nc36/40/44, all rot decode, ScratchPool/dequant concurrency, overflow) verified\n");
        return 0;
    }
}
