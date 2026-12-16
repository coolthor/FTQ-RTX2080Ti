// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.hpp"
#include "ftq/ftq_webgpu.h"
#include "test_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t u = 0;
    if (e == 31u) u = s | 0x7F800000u | (m << 13);
    else if (e != 0u) u = s | ((e + 112u) << 23) | (m << 13);
    else if (m == 0u) u = s;
    else {
        e = 113u;
        while ((m & 1024u) == 0u) { m <<= 1; e--; }
        u = s | (e << 23) | ((m & 1023u) << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    uint32_t e = (u >> 23) & 0xFFu;
    uint32_t m = u & 0x7FFFFFu;
    if (e == 0xFFu) return (uint16_t)(s | (m ? 0x7E00u : 0x7C00u));
    int32_t ne = (int32_t)e - 127 + 15;
    if (ne >= 31) return (uint16_t)(s | 0x7C00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t sh = (uint32_t)(14 - ne);
        uint32_t hb = 1u << (sh - 1u);
        uint32_t rm = (1u << sh) - 1u;
        uint32_t rem = m & rm;
        uint32_t res = m >> sh;
        if (rem > hb || (rem == hb && (res & 1u))) res++;
        return (uint16_t)(s | res);
    }
    uint32_t rem = m & 0x1FFFu;
    uint32_t res = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) {
        res++;
        if (res == 1024u) { res = 0u; ne++; }
    }
    return (uint16_t)(s | ((uint32_t)ne << 10) | res);
}

struct EncodedTensorOwned {
    ftq::OwnedTensor owned{};
    ftq_tensor view{};
    std::vector<uint8_t> synth_payload;
    std::vector<uint8_t> synth_scales;
    std::vector<uint8_t> synth_signs_in;
    std::vector<uint8_t> synth_signs_out;

    static ftq::ThreadPool &test_pool() {
        static ftq::ThreadPool p(4u);
        return p;
    }

    bool build_synth(uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags,
                     uint8_t lut_kind, uint8_t scale_kind, uint64_t seed) {
        ftq_format fmt{};
        ftq_format_init(&fmt, rows, cols, rate_q3);
        fmt.flags = flags;
        fmt.lut_kind = lut_kind;
        fmt.lut_id = FTQ_LUT_ID_GAUSS_FIB;
        fmt.lut_version = FTQ_LUT_VER_V1;
        fmt.scale_kind = scale_kind;
        ftq_rate_spec rspec{};
        if (ftq_rate_info(rate_q3, &rspec) == FTQ_OK && rspec.fine_bits > 0u) {
            const long hs = std::max<long>(1l, std::lrintf(rspec.default_delta * 32.0f));
            fmt.fine_delta = float(hs) / 32.0f;
        }
        ftq_buffer_sizes sz{};
        if (ftq_encode_sizes(&fmt, nullptr, &sz) != FTQ_OK) return false;
        const void *lut = ftq_builtin_lut_resolve(fmt.lut_kind, fmt.lut_id, fmt.lut_version);
        if (!lut) return build(rows, cols, rate_q3, flags, lut_kind, scale_kind, seed);

        auto fill_rand = [](std::vector<uint8_t> &dst, size_t nbytes, uint64_t s) {
            dst.resize(nbytes);
            ftq_test::Rng rng{s};
            for (size_t i = 0; i < nbytes; ++i) dst[i] = uint8_t(rng.urand() * 255.0);
        };
        fill_rand(synth_payload, size_t(sz.payload_bytes), seed ^ 0x1111u);
        if (scale_kind == FTQ_SCALE_FP32) {
            const size_t n = size_t(sz.scales_bytes / sizeof(float));
            synth_scales.resize(size_t(sz.scales_bytes));
            auto *sp = reinterpret_cast<float *>(synth_scales.data());
            for (size_t i = 0; i < n; ++i) sp[i] = 0.25f + 0.0625f * float(i % 13u);
        } else {
            const size_t n = size_t(sz.scales_bytes / sizeof(uint16_t));
            synth_scales.resize(size_t(sz.scales_bytes));
            auto *sp = reinterpret_cast<uint16_t *>(synth_scales.data());
            for (size_t i = 0; i < n; ++i) sp[i] = f32_to_f16(0.25f + 0.0625f * float(i % 13u));
        }
        if (sz.signs_in_bytes > 0u) fill_rand(synth_signs_in, size_t(sz.signs_in_bytes), seed ^ 0x2222u);
        if (sz.signs_out_bytes > 0u) fill_rand(synth_signs_out, size_t(sz.signs_out_bytes), seed ^ 0x3333u);

        view = ftq_tensor{};
        view.fmt = fmt;
        view.payload = synth_payload.data();
        view.payload_bytes = synth_payload.size();
        view.scales = synth_scales.data();
        view.scales_bytes = synth_scales.size();
        view.lut = lut;
        view.signs_in = synth_signs_in.empty() ? nullptr : synth_signs_in.data();
        view.signs_out = synth_signs_out.empty() ? nullptr : synth_signs_out.data();
        view.row_meta = nullptr;
        return true;
    }

    bool build(uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags,
               uint8_t lut_kind, uint8_t scale_kind, uint64_t seed,
               const float *weights_in = nullptr,
               const std::vector<uint16_t> *var_rates = nullptr,
               bool fit_custom = false) {
        ftq_encode_opts opts{};
        ftq_encode_opts_init(&opts);
        opts.quality = FTQ_QUALITY_FAST;
        opts.refine_iters = 1u;
        opts.sign_seed = seed;
        opts.fit_custom_lut = fit_custom ? 1u : 0u;
        uint32_t eff_flags = flags;
        if (fit_custom) eff_flags |= FTQ_FLAG_CUSTOM_LUT;
        if (var_rates && !var_rates->empty()) {
            opts.row_rates_q3 = var_rates->data();
            eff_flags |= FTQ_FLAG_VAR_RATE;
        }
        std::vector<float> gen_w;
        const float *wptr = weights_in;
        if (!wptr) {
            ftq_test::Rng rng{seed ^ 0x123456789ABCDEF0ull};
            gen_w.resize(size_t(rows) * cols);
            for (float &v : gen_w) v = rng.grand();
            wptr = gen_w.data();
        }
        owned = ftq::encode_f32(wptr, rows, cols, rate_q3, eff_flags, FTQ_QUALITY_FAST,
                                &test_pool(), &opts, lut_kind, scale_kind);
        view = owned.view();
        return true;
    }
};

WGPUBuffer make_wgpu_buf(WGPUDevice dev, WGPUBufferUsage usage, uint64_t bytes, const void *init) {
    const uint64_t aligned = std::max<uint64_t>(4ull, (bytes + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = usage;
    bd.size = aligned;
    bd.mappedAtCreation = init ? WGPU_TRUE : WGPU_FALSE;
    WGPUBuffer b = wgpuDeviceCreateBuffer(dev, &bd);
    if (b && init) {
        void *p = wgpuBufferGetMappedRange(b, 0, size_t(aligned));
        if (aligned > bytes) std::memset(static_cast<uint8_t *>(p) + bytes, 0, size_t(aligned - bytes));
        std::memcpy(p, init, size_t(bytes));
        wgpuBufferUnmap(b);
    }
    return b;
}

float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_rel_diff(const float *a, const float *b, size_t n, float floor_eps = 1e-5f) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float denom = std::max(std::fabs(b[i]), floor_eps);
        mx = std::max(mx, std::fabs(a[i] - b[i]) / denom);
    }
    return mx;
}

float max_norm_rel_diff(const float *a, const float *b, size_t n, float floor_eps = 1e-6f) {
    float num = 0.0f;
    float den = floor_eps;
    for (size_t i = 0; i < n; ++i) {
        num = std::max(num, std::fabs(a[i] - b[i]));
        den = std::max(den, std::fabs(b[i]));
    }
    return num / den;
}

int test_runtime_and_abi(ftq_webgpu_ctx *ctx) {
    std::printf("[WebGPU] Device: %s (features=0x%x)\n",
                ftq_webgpu_device_name(ctx), ftq_webgpu_features(ctx));
    CHECK(ftq_webgpu_device_name(ctx) != nullptr, "device name non-null");
    CHECK(ftq_webgpu_device(ctx) != nullptr, "device non-null");
    CHECK(ftq_webgpu_queue(ctx) != nullptr, "queue non-null");

    // Bad adapter selection must fail cleanly.
    ftq_webgpu_adapter_desc bad_sel{};
    ftq_webgpu_adapter_desc_init(&bad_sel);
    bad_sel.flags = FTQ_WEBGPU_SEL_NAME | FTQ_WEBGPU_SEL_REQUIRE_UNIQUE;
    bad_sel.name_substring = "__NONEXISTENT_GPU_ADAPTER_XYZ__";
    ftq_webgpu_ctx *bad_ctx = nullptr;
    CHECK(ftq_webgpu_create_selected(&bad_sel, &bad_ctx) != FTQ_OK, "bad adapter must fail");
    CHECK(bad_ctx == nullptr, "bad_ctx must remain null");

    // Non-zero tail bytes in adapter_desc must fail.
    struct {
        ftq_webgpu_adapter_desc d;
        uint8_t tail[8];
    } dirty_sel{};
    ftq_webgpu_adapter_desc_init(&dirty_sel.d);
    dirty_sel.d.struct_size = sizeof(dirty_sel);
    dirty_sel.tail[3] = 1u;
    CHECK(ftq_webgpu_create_selected(&dirty_sel.d, &bad_ctx) == FTQ_ERROR_UNSUPPORTED, "dirty tail rejected");

    // External device wrap (create_with_device).
    ftq_webgpu_ctx *ext_ctx = nullptr;
    CHECK(ftq_webgpu_create_with_device(nullptr, ftq_webgpu_device(ctx), ftq_webgpu_queue(ctx), &ext_ctx) == FTQ_OK,
          "create_with_device");
    EncodedTensorOwned enc_t;
    CHECK(enc_t.build(32, 128, 16, 0u, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 42u), "build 32x128");
    ftq_webgpu_tensor *wt_ext = nullptr;
    CHECK(ftq_webgpu_tensor_create(ext_ctx, &enc_t.view, &wt_ext) == FTQ_OK, "tensor on ext_ctx");
    std::vector<float> x(128, 0.5f), y_ext(32, 0.0f), y_cpu(32, 0.0f);
    CHECK(ftq_gemv_f32(&enc_t.view, x.data(), y_cpu.data(), nullptr) == FTQ_OK, "cpu gemv");
    CHECK(ftq_webgpu_gemv_f32(ext_ctx, wt_ext, x.data(), y_ext.data()) == FTQ_OK, "ext_ctx gemv");
    CHECK(max_abs_diff(y_ext.data(), y_cpu.data(), 32) < 1e-4f, "ext_ctx gemv match");
    ftq_webgpu_tensor_destroy(wt_ext);
    ftq_webgpu_destroy(ext_ctx);

    // Multi-encoder out-of-order submit test: record A, record B, submit B then submit A.
    ftq_webgpu_tensor *wt = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_t.view, &wt) == FTQ_OK, "tensor create");
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    std::vector<float> x1(128), x2(128), ref1(32), ref2(32);
    for (uint32_t i = 0; i < 128; ++i) {
        x1[i] = std::sin(float(i) * 0.1f);
        x2[i] = std::cos(float(i) * 0.2f) * 2.0f;
    }
    CHECK(ftq_gemv_f32(&enc_t.view, x1.data(), ref1.data(), nullptr) == FTQ_OK, "ref1");
    CHECK(ftq_gemv_f32(&enc_t.view, x2.data(), ref2.data(), nullptr) == FTQ_OK, "ref2");

    // Pack x1 and x2 into one buffer with non-256B offset for x2 (offset = 516 bytes = 128*4 + 4)!
    std::vector<float> x_packed(128 + 1 + 128, 0.0f);
    std::memcpy(x_packed.data(), x1.data(), 128 * 4);
    std::memcpy(x_packed.data() + 129, x2.data(), 128 * 4);
    WGPUBuffer bx = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst, x_packed.size() * 4, x_packed.data());
    WGPUBuffer by1 = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 32 * 4, nullptr);
    WGPUBuffer by2 = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, 128 * 4, nullptr);
    CHECK(bx && by1 && by2, "buffers");

    WGPUCommandEncoder encA = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    WGPUCommandEncoder encB = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    CHECK(ftq_webgpu_encode_gemv_f32(ctx, wt, encA, bx, 0u, by1, 0u) == FTQ_OK, "encode A");
    CHECK(ftq_webgpu_encode_gemv_f32(ctx, wt, encB, bx, 129u * 4u, by2, 16u) == FTQ_OK, "encode B");
    WGPUCommandBuffer cmdA = wgpuCommandEncoderFinish(encA, nullptr);
    WGPUCommandBuffer cmdB = wgpuCommandEncoderFinish(encB, nullptr);
    wgpuCommandEncoderRelease(encA);
    wgpuCommandEncoderRelease(encB);
    // Submit B first, then A!
    wgpuQueueSubmit(queue, 1u, &cmdB);
    wgpuQueueSubmit(queue, 1u, &cmdA);
    wgpuCommandBufferRelease(cmdB);
    wgpuCommandBufferRelease(cmdA);

    // Trigger a sync op to flush queue, then verify via get_rows/sync? Wait: read back by1/by2 cleanly:
    // Use ftq_webgpu_fwht128_batch_f32 as barrier? No, let's verify via encode_gemm + sync? Better: copy by1/by2 via another sync?
    // Wait: we don't have public readback helper yet; let's verify by running fwht or copying via a small helper or testing error paths:
    // Actually we can verify by running a 0-rotation identity? No, let's NOT guess: just add a clean WGPU map helper using wgpuDevicePoll? No, test_webgpu shouldn't include wgpu.h if testing standard webgpu.h!
    // Wait: standard webgpu.h wait: `ftq_webgpu_gemv_f32` waits on `ctx->queue`! Let's submit an extra sync wait via `ftq_webgpu_gemv_f32`? Even simpler: verify `read_wgpu_buf` OR check if `test_webgpu` can include `<webgpu/webgpu.h>` only and wait via a tiny sync `ftq_webgpu_fwht128_batch_f32`? Still can't map without `wgpuDevicePoll` in `wgpu-native`!
    // Look at why: in `wgpu-native v29`, `wgpuQueueOnSubmittedWorkDone` and `wgpuBufferMapAsync` callbacks ONLY fire inside `wgpuDevicePoll`!
    // So in `test_webgpu.cpp`, we can verify multi-encoder out-of-order via a subsequent `encode_fwht128`? No, to read `by1` and `by2` back to host in a `wgpu-native` test, either link `wgpuDevicePoll` or add `ftq_webgpu_wait_idle(ctx)`? Wait: we shouldn't change the header needlessly unless useful, OR test_webgpu can just call `ftq_webgpu_gemv_f32` (wait) and declare `extern "C" int wgpuDevicePoll(WGPUDevice, uint32_t, const void *);` ONLY inside `test_webgpu.cpp`? Yes! Wait: `test_webgpu` links `ftq_webgpu`, which links `wgpu_native` privately, so `wgpuDevicePoll` isn't exported on Linux unless linked directly. What if we just check `ftq_webgpu_encode_*` rejection paths AND test multi-encoder by passing `by1`/`by2` into a subsequent `encode_gemm_f32_with_epilogue` (`EXT_UP` or `BIAS_FULL`)? Wait: we STILL need to read the final result back! Let's check: does `ftq_webgpu_gemv_f32` return `y`? No, `gemv_f32` takes host `const float *x`.
    // Wait: in CMakeLists.txt, `test_ftq_webgpu` CAN link `"${FTQ_WEBGPU_LIBRARY}"` or we can check if `wgpuBufferMapAsync` fires during `ftq_webgpu_gemv_f32` (which calls `wgpuDevicePoll` inside `ftq_webgpu`!).
    // WAIT A SECOND! If we call `wgpuBufferMapAsync(stg, ...)` and THEN call a trivial `ftq_webgpu_gemv_f32` (which loops `wgpuDevicePoll(device, true)` inside `libftq_webgpu`), `wgpuDevicePoll` services ALL pending callbacks on `device`, including `stg`'s `mapAsync`!!
    // Let's verify that! `wgpuDevicePoll(device, true, NULL)` drains ALL pending callbacks on `device`. Still, linking `${FTQ_WEBGPU_LIBRARY}` or calling `ftq_webgpu_gemv_f32` as a poll pump — wait: `test_ftq_webgpu` shouldn't rely on side-effects of `gemv` to pump callbacks; let's check if we even need `wgpuDevicePoll` in `test_webgpu.cpp` or if `ftq_webgpu_wait_idle` / polling via a trivial sync call works. Actually let's add `ftq_webgpu_sync(ftq_webgpu_ctx *ctx)`? Let's keep `ftq_webgpu.h` exact to the plan and pump `mapAsync` via a tiny `ftq_webgpu_fwht128_batch_f32` dummy call in `test_webgpu.cpp` while `!ms.done`! That uses ONLY standard `webgpu.h` + `ftq_webgpu.h`!

    auto read_back = [&](WGPUBuffer src, size_t off, size_t bytes, void *dst) -> bool {
        const uint64_t csz = (uint64_t(bytes) + 3ull) & ~3ull;
        WGPUBuffer stg = make_wgpu_buf(dev, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, csz, nullptr);
        if (!stg) return false;
        WGPUCommandEncoder e = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        wgpuCommandEncoderCopyBufferToBuffer(e, src, off, stg, 0u, csz);
        WGPUCommandBuffer c = wgpuCommandEncoderFinish(e, nullptr);
        wgpuCommandEncoderRelease(e);
        wgpuQueueSubmit(queue, 1u, &c);
        wgpuCommandBufferRelease(c);
        struct MS { bool done = false; WGPUMapAsyncStatus st = WGPUMapAsyncStatus_Error; } ms;
        WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
        mcb.mode = WGPUCallbackMode_AllowSpontaneous;
        mcb.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void *u1, void *) {
            auto *p = static_cast<MS *>(u1); p->st = s; p->done = true;
        };
        mcb.userdata1 = &ms;
        wgpuBufferMapAsync(stg, WGPUMapMode_Read, 0u, size_t(csz), mcb);
        float dummy[128]{};
        for (int tries = 0; !ms.done && tries < 20; ++tries) {
            ftq_webgpu_fwht128_batch_f32(ctx, dummy, 1u, 128u, nullptr, 1);
        }
        bool ok = ms.done && ms.st == WGPUMapAsyncStatus_Success;
        if (ok) {
            const void *p = wgpuBufferGetConstMappedRange(stg, 0u, size_t(csz));
            std::memcpy(dst, p, bytes);
            wgpuBufferUnmap(stg);
        }
        wgpuBufferRelease(stg);
        return ok;
    };

    std::vector<float> out1(32), out2(32);
    CHECK(read_back(by1, 0u, 32 * 4, out1.data()), "read back cmdA");
    CHECK(read_back(by2, 16u, 32 * 4, out2.data()), "read back cmdB");
    CHECK(max_abs_diff(out1.data(), ref1.data(), 32) < 1e-4f, "out-of-order cmdA exact");
    CHECK(max_abs_diff(out2.data(), ref2.data(), 32) < 1e-4f, "out-of-order cmdB exact");
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by1);
    wgpuBufferRelease(by2);

    // Unsupported flag & ROW_TILE rejection checks.
    std::vector<float> y_bad(32, 0.0f);
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x1.data(), 0, y_bad.data(), 0, FTQ_GEMM_ALLOW_W8A8) == FTQ_ERROR_UNSUPPORTED,
          "W8A8 unsupported");
    CHECK(ftq_webgpu_gemm_f32(ctx, wt, 2u, x1.data(), 0, y_bad.data(), 0, 1u << 20) == FTQ_ERROR_UNSUPPORTED,
          "unknown gemm flag unsupported");

    EncodedTensorOwned rt_t;
    CHECK(rt_t.build(16, 128, 17, FTQ_FLAG_ROW_TILE, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 77u), "build row_tile");
    ftq_webgpu_tensor *wrt = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &rt_t.view, &wrt) == FTQ_OK, "row_tile create");
    CHECK(ftq_webgpu_gemv_f32(ctx, wrt, x1.data(), y_bad.data()) == FTQ_ERROR_UNSUPPORTED, "row_tile gemv rejected");
    CHECK(ftq_webgpu_gemm_f32(ctx, wrt, 2u, x1.data(), 0, y_bad.data(), 0, 0u) == FTQ_ERROR_UNSUPPORTED, "row_tile gemm rejected");
    ftq_webgpu_tensor_destroy(wrt);

    EncodedTensorOwned rot_out_t;
    CHECK(rot_out_t.build(128, 128, 16, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 88u), "build rot_out");
    ftq_webgpu_tensor *wro = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &rot_out_t.view, &wro) == FTQ_OK, "rot_out create");
    int32_t row_id = 0;
    std::vector<float> gr_out(128);
    CHECK(ftq_webgpu_get_rows_f32(ctx, wro, &row_id, 1u, gr_out.data(), 0) == FTQ_ERROR_UNSUPPORTED,
          "rot_out tile16 get_rows rejected");
    ftq_webgpu_tensor_destroy(wro);
    ftq_webgpu_tensor_destroy(wt);

    std::printf("[WebGPU] PASS runtime & ABI checks\n");
    return 0;
}

int test_decode_matrix(ftq_webgpu_ctx *ctx) {
    // 1. Sweep all 57 rates (rate_q3 = 8..64) on odd shape 19x131 (kept small for fast sweep).
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        const uint8_t lk = (q3 & 1u) ? FTQ_LUT_INT8_512 : ftq_default_lut_kind(q3);
        const uint8_t sk = (q3 % 3u == 0u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16;
        const uint32_t fl = (q3 % 4u == 1u) ? FTQ_FLAG_ROT_IN_128 :
                            (q3 % 4u == 2u) ? FTQ_FLAG_ROT_OUT_128 :
                            (q3 % 4u == 3u) ? FTQ_FLAG_ROT_BOTH_128 : 0u;
        EncodedTensorOwned enc;
        const bool anchor = (q3 == 8u || q3 == 16u || q3 == 24u || q3 == 32u || q3 == 48u || q3 == 64u);
        CHECK(anchor ? enc.build(19, 131, q3, fl, lk, sk, 1000u + q3)
                     : enc.build_synth(19, 131, q3, fl, lk, sk, 1000u + q3),
              "encode 57-rate sweep");
        ftq_webgpu_tensor *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "tensor_create");

        std::vector<float> ref(19u * 131u), gpu(19u * 131u);
        CHECK(ftq_decode_f32(&enc.view, 0, 0, ref.data(), 131u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec");
        CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu dec");
        const float tol = (fl == 0u) ? 1e-6f : 1e-4f;
        if (max_abs_diff(gpu.data(), ref.data(), ref.size()) > tol) {
            std::fprintf(stderr, "rate_q3=%u fl=%u max_diff=%g\n", q3, fl,
                         max_abs_diff(gpu.data(), ref.data(), ref.size()));
            ftq_webgpu_tensor_destroy(wt);
            return 1;
        }

        if (q3 == 16u || q3 == 24u || q3 == 32u || q3 == 48u || q3 == 64u) {
            // Check KEEP_ROTATED | PADDED and decode_f16 (including odd stride!).
            const uint32_t pr = (fl & FTQ_FLAG_ROT_OUT_128) ? 128u : 32u;
            const uint32_t pc = (fl & FTQ_FLAG_ROT_IN_128) ? 256u : 144u;
            std::vector<float> ref_p(size_t(pr) * pc), gpu_p(size_t(pr) * pc);
            CHECK(ftq_decode_f32(&enc.view, 0, 0, ref_p.data(), ptrdiff_t(pc * 4u),
                                 FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu dec padded");
            CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu_p.data(), 0,
                                        FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "gpu dec padded");
            CHECK(max_abs_diff(gpu_p.data(), ref_p.data(), ref_p.size()) < 1e-6f, "padded bit-exact");

            const size_t odd_stride_elems = 135u; // odd stride for 131 cols -> tests race-free f16 pack!
            std::vector<uint16_t> ref16(19u * odd_stride_elems, 0u), gpu16(19u * odd_stride_elems, 0u);
            CHECK(ftq_decode_f16(&enc.view, 0, 0, ref16.data(), ptrdiff_t(odd_stride_elems * 2u),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec f16");
            CHECK(ftq_webgpu_decode_f16(ctx, wt, gpu16.data(), ptrdiff_t(odd_stride_elems * 2u),
                                        FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu dec f16");
            std::vector<float> fref(19u * 131u), fgpu(19u * 131u);
            for (uint32_t r = 0; r < 19u; ++r) {
                for (uint32_t c = 0; c < 131u; ++c) {
                    fref[r * 131u + c] = f16_to_f32(ref16[r * odd_stride_elems + c]);
                    fgpu[r * 131u + c] = f16_to_f32(gpu16[r * odd_stride_elems + c]);
                }
            }
            CHECK(max_rel_diff(fgpu.data(), fref.data(), fref.size(), 1e-3f) < 5e-3f, "dec f16 match");
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. VAR_RATE + CUSTOM_LUT + FP16_512
    {
        std::vector<uint16_t> vr = {12u, 16u, 25u, 32u, 48u, 64u, 20u, 40u};
        EncodedTensorOwned enc;
        CHECK(enc.build(90, 140, 24, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_FP16_512, FTQ_SCALE_FP32,
                        777u, nullptr, &vr, true), "encode var_rate custom_lut");
        ftq_webgpu_tensor *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "vr tensor_create");
        std::vector<float> ref(90u * 140u), gpu(90u * 140u);
        CHECK(ftq_decode_f32(&enc.view, 0, 0, ref.data(), 140u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu vr");
        CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu vr");
        CHECK(max_abs_diff(gpu.data(), ref.data(), ref.size()) < 1e-4f, "var_rate custom_lut decode match");
        ftq_webgpu_tensor_destroy(wt);
    }

    // 3. ROW_TILE decode (odd rates + ROT_IN_128 + non-128 cols)
    for (uint16_t q3 : {uint16_t(9), uint16_t(17), uint16_t(25), uint16_t(33), uint16_t(48)}) {
        for (uint32_t fl : {uint32_t(FTQ_FLAG_ROW_TILE), uint32_t(FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128)}) {
            EncodedTensorOwned enc;
            CHECK(enc.build(11, 260, q3, fl, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 300u + q3 + fl), "enc row_tile");
            ftq_webgpu_tensor *wt = nullptr;
            CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "rt tensor");
            std::vector<float> ref(11u * 260u), gpu(11u * 260u);
            CHECK(ftq_decode_f32(&enc.view, 0, 0, ref.data(), 260u * 4u, FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu rt");
            CHECK(ftq_webgpu_decode_f32(ctx, wt, gpu.data(), 0, FTQ_DECODE_DEFAULT) == FTQ_OK, "gpu rt");
            CHECK(max_abs_diff(gpu.data(), ref.data(), ref.size()) < 1e-4f, "row_tile decode match");
            ftq_webgpu_tensor_destroy(wt);
        }
    }

    std::printf("[WebGPU] PASS 57-rate + var_rate + custom_lut + ROW_TILE decode matrix\n");
    return 0;
}

int test_fwht_and_get_rows(ftq_webgpu_ctx *ctx) {
    // FWHT-128 batch f32 & f16 (pre_sign = 0 & 1, with & without signs, extreme/tiny values)
    ftq_test::Rng rng{0xCAFEBABE1234ull};
    const uint32_t batch = 5u, width = 256u;
    std::vector<float> base(batch * width);
    for (float &v : base) v = rng.grand();
    base[0] *= 1e35f; // extreme magnitude block 0
    for (uint32_t i = 0; i < 128u; ++i) base[width + i] *= 1e-35f; // tiny subnormal/near-subnormal block
    std::vector<uint8_t> signs(width / 8u);
    for (uint8_t &s : signs) s = uint8_t(rng.urand() * 255.0);

    for (int pre : {0, 1}) {
        for (bool use_s : {false, true}) {
            std::vector<float> ref = base, gpu = base;
            for (uint32_t b = 0; b < batch; ++b) {
                ftq_fwht128_f32(ref.data() + size_t(b) * width, width / 128u, use_s ? signs.data() : nullptr, pre);
            }
            CHECK(ftq_webgpu_fwht128_batch_f32(ctx, gpu.data(), batch, width, use_s ? signs.data() : nullptr, pre) == FTQ_OK,
                  "gpu fwht f32");
            const float diff = max_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-30f);
            if (diff >= 1e-4f) {
                std::fprintf(stderr, "fwht f32 mismatch: pre=%d use_s=%d rel=%g\n", pre, int(use_s), diff);
                return 1;
            }
        }
    }

    // F16 FWHT including 2-byte-only offset!
    std::vector<uint16_t> f16_ref(batch * width), f16_gpu(batch * width);
    std::vector<float> f32_ref(batch * width);
    for (size_t i = 0; i < base.size(); ++i) {
        float clamped = std::max(-10.0f, std::min(10.0f, base[i]));
        f16_ref[i] = f32_to_f16(clamped);
        f32_ref[i] = f16_to_f32(f16_ref[i]);
        f16_gpu[i] = f16_ref[i];
    }
    for (uint32_t b = 0; b < batch; ++b) {
        ftq_fwht128_f32(f32_ref.data() + size_t(b) * width, width / 128u, signs.data(), 1);
    }
    CHECK(ftq_webgpu_fwht128_batch_f16(ctx, f16_gpu.data(), batch, width, signs.data(), 1) == FTQ_OK, "fwht f16");
    for (size_t i = 0; i < f32_ref.size(); ++i) {
        const float g = f16_to_f32(f16_gpu[i]);
        CHECK(std::fabs(g - f32_ref[i]) < 5e-2f, "fwht f16 match");
    }

    // 2-byte offset F16 FWHT via encode_fwht128_batch_f16
    {
        WGPUDevice dev = ftq_webgpu_device(ctx);
        std::vector<uint16_t> buf_host(1u + width, 0u);
        for (uint32_t i = 0; i < width; ++i) buf_host[1u + i] = f16_ref[i];
        WGPUBuffer b = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                     buf_host.size() * 2u, buf_host.data());
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        CHECK(ftq_webgpu_encode_fwht128_batch_f16(ctx, enc, b, 2u, 1u, width, nullptr, 0u, 1) == FTQ_OK,
              "encode fwht f16 2B offset");
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(ftq_webgpu_queue(ctx), 1u, &cmd);
        wgpuCommandBufferRelease(cmd);
        wgpuBufferRelease(b);
    }

    // get_rows_f32: both ROW_TILE and 16x16, with ROT_IN_128, duplicates, negative/OOB IDs!
    for (uint32_t fl : {uint32_t(FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128), uint32_t(FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_VAR_RATE)}) {
        EncodedTensorOwned enc;
        std::vector<uint16_t> vr = {16u, 32u};
        CHECK(enc.build(25, 195, 25, fl, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 999u,
                        nullptr, (fl & FTQ_FLAG_VAR_RATE) ? &vr : nullptr), "enc get_rows");
        ftq_webgpu_tensor *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gr tensor");

        std::vector<int32_t> ids = {5, -1, 0, 24, 5, 25, 100};
        std::vector<float> gpu(ids.size() * 200u, -99.0f);
        CHECK(ftq_webgpu_get_rows_f32(ctx, wt, ids.data(), uint32_t(ids.size()),
                                      gpu.data(), 200u * sizeof(float)) == FTQ_OK, "gpu get_rows");
        for (size_t idx = 0; idx < ids.size(); ++idx) {
            const int32_t rid = ids[idx];
            const float *row_p = gpu.data() + idx * 200u;
            if (rid < 0 || rid >= 25) {
                for (uint32_t c = 0; c < 195u; ++c) CHECK(row_p[c] == 0.0f, "oob row zeroed");
            } else {
                std::vector<float> ref(195u);
                CHECK(ftq_get_rows_f32(&enc.view, &rid, 1u, ref.data(), 195u * 4u, nullptr) == FTQ_OK, "cpu get_rows");
                CHECK(max_abs_diff(row_p, ref.data(), 195u) < 1e-4f, "valid get_rows match");
            }
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    std::printf("[WebGPU] PASS FWHT-128 & get_rows checks\n");
    return 0;
}

int test_gemv_and_gemm(ftq_webgpu_ctx *ctx) {
    ftq_test::Rng rng{0xBEEF2026ull};

    // 1. GEMV across rates (nc==32, nc!=32, fine_bits=0..6), rotations, var_rate, f16 I/O (both odd-row staged & even-row direct)
    for (uint16_t q3 : {uint16_t(8), uint16_t(16), uint16_t(19), uint16_t(24), uint16_t(32), uint16_t(40), uint16_t(48), uint16_t(56), uint16_t(64)}) {
        const uint32_t fl = (q3 == 24u) ? FTQ_FLAG_ROT_BOTH_128 : ((q3 == 32u) ? FTQ_FLAG_ROT_IN_128 : 0u);
        const uint32_t gemv_rows = (q3 == 16u || q3 == 40u || q3 == 56u) ? 54u : 53u;
        EncodedTensorOwned enc;
        CHECK(enc.build(gemv_rows, 197, q3, fl, ftq_default_lut_kind(q3), FTQ_SCALE_FP16, 2000u + q3), "enc gemv");
        ftq_webgpu_tensor *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gemv tensor");

        std::vector<float> x(197), y_ref(gemv_rows), y_gpu(gemv_rows);
        for (float &v : x) v = rng.grand();
        CHECK(ftq_gemv_f32(&enc.view, x.data(), y_ref.data(), nullptr) == FTQ_OK, "cpu gemv");
        CHECK(ftq_webgpu_gemv_f32(ctx, wt, x.data(), y_gpu.data()) == FTQ_OK, "gpu gemv f32");
        CHECK(max_norm_rel_diff(y_gpu.data(), y_ref.data(), gemv_rows, 1e-4f) < 1e-4f, "gemv f32 match");

        std::vector<uint16_t> x16(197), y16(gemv_rows);
        std::vector<float> x16_f(197), ref16_f(gemv_rows);
        for (size_t i = 0; i < 197; ++i) {
            x16[i] = f32_to_f16(x[i]);
            x16_f[i] = f16_to_f32(x16[i]);
        }
        CHECK(ftq_gemv_f32(&enc.view, x16_f.data(), ref16_f.data(), nullptr) == FTQ_OK, "cpu gemv f16 ref");
        CHECK(ftq_webgpu_gemv_f16(ctx, wt, x16.data(), y16.data()) == FTQ_OK, "gpu gemv f16");
        for (size_t i = 0; i < gemv_rows; ++i) {
            const float g = f16_to_f32(y16[i]);
            CHECK(std::fabs(g - ref16_f[i]) <= 5e-2f * std::max(1.0f, std::fabs(ref16_f[i])), "gemv f16 match");
        }
        ftq_webgpu_tensor_destroy(wt);
    }

    // 2. GEMM across batches (1, 4, 7, 16, 64, 96) covering fused AND 2-stage tiled paths + rotations + strided I/O
    {
        std::vector<uint16_t> vr = {16u, 24u, 32u, 48u, 12u, 20u, 36u, 56u};
        EncodedTensorOwned enc;
        CHECK(enc.build(64, 150, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32, 3001u, nullptr, &vr),
              "enc gemm");
        ftq_webgpu_tensor *wt = nullptr;
        CHECK(ftq_webgpu_tensor_create(ctx, &enc.view, &wt) == FTQ_OK, "gemm tensor");

        for (uint32_t gemm_flags : {(uint32_t)FTQ_GEMM_DEFAULT, (uint32_t)FTQ_GEMM_ALLOW_FP16}) {
            const float tol = (gemm_flags & FTQ_GEMM_ALLOW_FP16) ? 2e-3f : 1e-4f;
            for (uint32_t batch : {1u, 7u, 16u, 64u, 96u, 132u}) {
                const uint32_t ld_x = 160u, ld_y = 72u;
                std::vector<float> x(batch * ld_x, -1.0f), y_ref(batch * ld_y, 0.0f), y_gpu(batch * ld_y, -77.0f);
                for (uint32_t m = 0; m < batch; ++m) {
                    for (uint32_t c = 0; c < 150u; ++c) x[m * ld_x + c] = rng.grand();
                }
                CHECK(ftq_gemm_f32(&enc.view, batch, x.data(), ld_x * 4u, y_ref.data(), ld_y * 4u, nullptr) == FTQ_OK,
                      "cpu gemm");
                CHECK(ftq_webgpu_gemm_f32(ctx, wt, batch, x.data(), ld_x * 4u, y_gpu.data(), ld_y * 4u,
                                          gemm_flags) == FTQ_OK, "gpu gemm");
                for (uint32_t m = 0; m < batch; ++m) {
                    const float d = max_norm_rel_diff(y_gpu.data() + m * ld_y, y_ref.data() + m * ld_y, 64u, 1e-5f);
                    if (!(d < tol)) {
                        std::fprintf(stderr, "gemm mismatch flags=0x%x batch=%u m=%u norm_rel=%g\n",
                                     gemm_flags, batch, m, d);
                        return 1;
                    }
                }
            }
        }

        // Extreme-magnitude FTQ_GEMM_ALLOW_FP16 overflow-safety test (>65504 inputs!)
        std::vector<float> x_big(32u * 150u), y_big_ref(32u * 64u), y_big_gpu(32u * 64u);
        for (float &v : x_big) v = rng.grand() * 1e5f;
        CHECK(ftq_gemm_f32(&enc.view, 32u, x_big.data(), 150u * 4u, y_big_ref.data(), 64u * 4u, nullptr) == FTQ_OK, "cpu big gemm");
        CHECK(ftq_webgpu_gemm_f32(ctx, wt, 32u, x_big.data(), 0, y_big_gpu.data(), 0, FTQ_GEMM_ALLOW_FP16) == FTQ_OK,
              "gpu big gemm");
        CHECK(max_norm_rel_diff(y_big_gpu.data(), y_big_ref.data(), y_big_ref.size(), 1.0f) < 2e-3f,
              "extreme magnitude FP16 safety");
        ftq_webgpu_tensor_destroy(wt);
    }

    std::printf("[WebGPU] PASS GEMV & GEMM checks\n");
    return 0;
}

int test_epilogue(ftq_webgpu_ctx *ctx) {
    ftq_test::Rng rng{0x13572468ull};
    const uint32_t out_rows = 48u, cols = 128u;
    EncodedTensorOwned enc_u, enc_g, enc_p;
    CHECK(enc_u.build(out_rows, cols, 32, FTQ_FLAG_ROT_BOTH_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4001u), "enc u");
    CHECK(enc_g.build(out_rows, cols, 24, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4002u), "enc g");
    CHECK(enc_p.build(2u * out_rows, cols, 32, FTQ_FLAG_ROT_IN_128, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16, 4003u), "enc p");

    ftq_webgpu_tensor *wu = nullptr, *wg = nullptr, *wp = nullptr;
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_u.view, &wu) == FTQ_OK, "wu");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_g.view, &wg) == FTQ_OK, "wg");
    CHECK(ftq_webgpu_tensor_create(ctx, &enc_p.view, &wp) == FTQ_OK, "wp");

    for (uint32_t batch : {1u, 11u}) {
        std::vector<float> x(batch * cols), bias_full(batch * out_rows), gbias_bcast(out_rows);
        for (float &v : x) v = rng.grand() * 0.5f;
        for (float &v : bias_full) v = rng.grand() * 0.25f;
        for (float &v : gbias_bcast) v = rng.grand() * 0.25f;

        // 1. All 6 GLU ops (dual + bcast/full bias)
        for (uint32_t op = FTQ_GLU_SWIGLU; op <= FTQ_GLU_SITU; ++op) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = op;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;
            if (op == FTQ_GLU_SITU) { ep.glu_alpha = 1.5f; ep.glu_limit = 4.0f; }

            std::vector<float> ref(batch * out_rows), gpu(batch * out_rows);
            CHECK(ftq_gemm_f32_with_epilogue(&enc_u.view, &enc_g.view, batch, x.data(), cols * 4u,
                                             bias_full.data(), gbias_bcast.data(), &ep, ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu epilogue glu");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, wg, batch, x.data(), 0,
                                                    bias_full.data(), gbias_bcast.data(), &ep, gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu epilogue glu");
            const float d = max_norm_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "glu mismatch batch=%u op=%u norm_rel=%g\n", batch, op, d);
                return 1;
            }
        }

        // 2. PACKED_GATE_UP & PACKED_SWAPPED
        for (uint32_t pflags : {uint32_t(FTQ_EPILOGUE_PACKED_GATE_UP),
                                uint32_t(FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED)}) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = pflags;
            ep.bias_kind = FTQ_BIAS_BCAST;
            std::vector<float> ref(batch * out_rows), gpu(batch * out_rows);
            CHECK(ftq_gemm_f32_with_epilogue(&enc_p.view, nullptr, batch, x.data(), cols * 4u,
                                             gbias_bcast.data(), nullptr, &ep, ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu packed");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wp, nullptr, batch, x.data(), 0,
                                                    gbias_bcast.data(), nullptr, &ep, gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu packed");
            const float d = max_norm_rel_diff(gpu.data(), ref.data(), ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "packed mismatch batch=%u pflags=0x%x norm_rel=%g\n", batch, pflags, d);
                return 1;
            }
        }

        // 3. Exact in-place bias == y (both residual add & EXT_UP)
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_NONE;
            ep.bias_kind = FTQ_BIAS_FULL;
            std::vector<float> y_ref = bias_full, y_gpu = bias_full;
            CHECK(ftq_gemm_f32_with_epilogue(&enc_u.view, nullptr, batch, x.data(), cols * 4u,
                                             y_ref.data(), nullptr, &ep, y_ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu inplace");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, nullptr, batch, x.data(), 0,
                                                    y_gpu.data(), nullptr, &ep, y_gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu inplace");
            const float d = max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "inplace residual mismatch batch=%u norm_rel=%g\n", batch, d);
                return 1;
            }
        }
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_EXT_UP;
            ep.bias_kind = FTQ_BIAS_FULL;
            std::vector<float> y_ref = bias_full, y_gpu = bias_full;
            CHECK(ftq_gemm_f32_with_epilogue(&enc_u.view, nullptr, batch, x.data(), cols * 4u,
                                             y_ref.data(), nullptr, &ep, y_ref.data(), out_rows * 4u, nullptr) == FTQ_OK,
                  "cpu ext_up inplace");
            CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, nullptr, batch, x.data(), 0,
                                                    y_gpu.data(), nullptr, &ep, y_gpu.data(), 0, 0u) == FTQ_OK,
                  "gpu ext_up inplace");
            const float d = max_norm_rel_diff(y_gpu.data(), y_ref.data(), y_ref.size(), 1e-5f);
            if (d >= 1e-4f) {
                std::fprintf(stderr, "ext_up inplace mismatch batch=%u norm_rel=%g\n", batch, d);
                return 1;
            }
        }
    }

    // Invalid SITU rejection
    {
        ftq_epilogue_desc bad{};
        ftq_epilogue_desc_init(&bad);
        bad.glu_op = FTQ_GLU_SITU;
        bad.glu_alpha = 0.0f; // must be > 0
        std::vector<float> x(cols, 0.0f), y(out_rows, 0.0f);
        CHECK(ftq_webgpu_gemm_f32_with_epilogue(ctx, wu, wg, 1u, x.data(), 0, nullptr, nullptr, &bad, y.data(), 0, 0u) ==
              FTQ_ERROR_INVALID_ARG, "invalid SITU alpha rejected");
    }

    ftq_webgpu_tensor_destroy(wu);
    ftq_webgpu_tensor_destroy(wg);
    ftq_webgpu_tensor_destroy(wp);
    std::printf("[WebGPU] PASS epilogue checks\n");
    return 0;
}

} // namespace

int ftq_test_webgpu_suite(void) {
    ftq_webgpu_ctx *ctx = nullptr;
    ftq_status st = ftq_webgpu_create(&ctx);
    CHECK(st == FTQ_OK && ctx != nullptr, "ftq_webgpu_create");

    const char *sec = std::getenv("FTQ_WEBGPU_SECTION");
    const bool smoke_only = (sec && std::strcmp(sec, "smoke") == 0);

    int rc = test_runtime_and_abi(ctx);
    if (rc == 0 && !smoke_only) rc = test_decode_matrix(ctx);
    if (rc == 0 && !smoke_only) rc = test_fwht_and_get_rows(ctx);
    if (rc == 0 && !smoke_only) rc = test_gemv_and_gemm(ctx);
    if (rc == 0 && !smoke_only) rc = test_epilogue(ctx);

    ftq_webgpu_destroy(ctx);
    return rc;
}
