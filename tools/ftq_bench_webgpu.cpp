// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_bench.hpp"
#include "ftq_bench_webgpu.hpp"
#include "ftq/ftq.h"
#include "ftq/ftq_webgpu.h"

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(FTQ_BENCH_HAS_METAL) || defined(FTQ_BENCH_HAS_CUDA)
#define FTQ_BENCH_HAS_NATIVE 1
#endif

namespace {

using Clock = std::chrono::steady_clock;

enum class WgpuSuite { All, Gemv, Gemm, Fwht, GetRows };

struct WgpuBenchOpts {
    std::string adapter_substr;
    WgpuSuite suite = WgpuSuite::All;
    bool compare_native = false;
    int cuda_device = 0;
    uint32_t warmup = 3u;
    uint32_t iters = 10u;
    uint32_t batch_submit = 10u;
};

float f16_to_f32_host(uint16_t h) {
    uint32_t s = uint32_t(h >> 15) << 31;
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
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

double max_rel_err_f32(const std::vector<float> &a, const std::vector<float> &b, float floor_eps = 1e-4f) {
    double num = 0.0;
    double den = double(floor_eps);
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        num = std::max(num, std::fabs(double(a[i]) - double(b[i])));
        den = std::max(den, std::fabs(double(b[i])));
    }
    return num / den;
}

double max_rel_err_f16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, float floor_eps = 1e-2f) {
    double num = 0.0;
    double den = double(floor_eps);
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = f16_to_f32_host(a[i]);
        const double vb = f16_to_f32_host(b[i]);
        num = std::max(num, std::fabs(va - vb));
        den = std::max(den, std::fabs(vb));
    }
    return num / den;
}

WGPUBuffer make_wgpu_buf(WGPUDevice dev, WGPUBufferUsage usage, uint64_t bytes, const void *init) {
    const uint64_t aligned = std::max<uint64_t>(4ull, (bytes + 3ull) & ~3ull);
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.usage = usage;
    bd.size = aligned;
    bd.mappedAtCreation = init ? WGPU_TRUE : WGPU_FALSE;
    WGPUBuffer b = wgpuDeviceCreateBuffer(dev, &bd);
    if (b && init) {
        void *p = wgpuBufferGetMappedRange(b, 0u, size_t(aligned));
        if (aligned > bytes) std::memset(static_cast<uint8_t *>(p) + bytes, 0, size_t(aligned - bytes));
        if (bytes > 0u) std::memcpy(p, init, size_t(bytes));
        wgpuBufferUnmap(b);
    }
    return b;
}

bool wait_queue_done(WGPUDevice dev, WGPUQueue queue) {
    struct QState { bool done = false; WGPUQueueWorkDoneStatus st = WGPUQueueWorkDoneStatus_Error; } qs;
    WGPUQueueWorkDoneCallbackInfo cb = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.callback = [](WGPUQueueWorkDoneStatus s, WGPUStringView, void *u1, void *) {
        auto *p = static_cast<QState *>(u1);
        p->st = s;
        p->done = true;
    };
    cb.userdata1 = &qs;
    wgpuQueueOnSubmittedWorkDone(queue, cb);
    while (!qs.done) {
        wgpuDevicePoll(dev, WGPU_TRUE, nullptr);
    }
    return qs.st == WGPUQueueWorkDoneStatus_Success;
}

bool read_wgpu_buf(WGPUDevice dev, WGPUQueue queue, WGPUBuffer src, uint64_t bytes, void *dst) {
    const uint64_t csz = std::max<uint64_t>(4ull, (bytes + 3ull) & ~3ull);
    WGPUBuffer stg = make_wgpu_buf(dev, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, csz, nullptr);
    if (!stg) return false;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
    wgpuCommandEncoderCopyBufferToBuffer(enc, src, 0u, stg, 0u, csz);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(queue, 1u, &cmd);
    wgpuCommandBufferRelease(cmd);
    if (!wait_queue_done(dev, queue)) {
        wgpuBufferRelease(stg);
        return false;
    }

    struct MState { bool done = false; WGPUMapAsyncStatus st = WGPUMapAsyncStatus_Error; } ms;
    WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mcb.mode = WGPUCallbackMode_AllowSpontaneous;
    mcb.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void *u1, void *) {
        auto *p = static_cast<MState *>(u1);
        p->st = s;
        p->done = true;
    };
    mcb.userdata1 = &ms;
    wgpuBufferMapAsync(stg, WGPUMapMode_Read, 0u, size_t(csz), mcb);
    while (!ms.done) {
        wgpuDevicePoll(dev, WGPU_TRUE, nullptr);
    }
    bool ok = (ms.st == WGPUMapAsyncStatus_Success);
    if (ok) {
        const void *p = wgpuBufferGetConstMappedRange(stg, 0u, size_t(csz));
        if (p) std::memcpy(dst, p, size_t(bytes));
        else ok = false;
        wgpuBufferUnmap(stg);
    }
    wgpuBufferRelease(stg);
    return ok;
}

template <typename EncodeOneFn>
bool run_wgpu_timed(
    WGPUDevice dev, WGPUQueue queue, bool use_ts,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters, bool measure_single_wall,
    EncodeOneFn &&encode_one, double &out_gpu_us, double &out_wall_us) {
    WGPUQuerySet qs = nullptr;
    WGPUBuffer qbuf = nullptr;
    WGPUBuffer qstg = nullptr;
    double ts_period_ns = 1.0;
    if (use_ts) {
        WGPUQuerySetDescriptor qd = WGPU_QUERY_SET_DESCRIPTOR_INIT;
        qd.type = WGPUQueryType_Timestamp;
        qd.count = 2u;
        qs = wgpuDeviceCreateQuerySet(dev, &qd);
        qbuf = make_wgpu_buf(dev, WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc, 16u, nullptr);
        qstg = make_wgpu_buf(dev, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst, 16u, nullptr);
        const float p = wgpuQueueGetTimestampPeriod(queue);
        ts_period_ns = (p > 0.0f) ? double(p) : 1.0;
        if (!qs || !qbuf || !qstg) {
            if (qs) wgpuQuerySetRelease(qs);
            if (qbuf) wgpuBufferRelease(qbuf);
            if (qstg) wgpuBufferRelease(qstg);
            qs = nullptr;
            qbuf = nullptr;
            qstg = nullptr;
        }
    }

    // Warmup
    for (uint32_t i = 0; i < warmup; ++i) {
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (encode_one(enc) != FTQ_OK) {
                wgpuCommandEncoderRelease(enc);
                if (qs) wgpuQuerySetRelease(qs);
                if (qbuf) wgpuBufferRelease(qbuf);
                if (qstg) wgpuBufferRelease(qstg);
                return false;
            }
        }
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(queue, 1u, &cmd);
        wgpuCommandBufferRelease(cmd);
        if (!wait_queue_done(dev, queue)) {
            if (qs) wgpuQuerySetRelease(qs);
            if (qbuf) wgpuBufferRelease(qbuf);
            if (qstg) wgpuBufferRelease(qstg);
            return false;
        }
    }

    std::vector<double> samples_gpu;
    samples_gpu.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        if (qs) wgpuCommandEncoderWriteTimestamp(enc, qs, 0u);
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (encode_one(enc) != FTQ_OK) {
                wgpuCommandEncoderRelease(enc);
                if (qs) wgpuQuerySetRelease(qs);
                if (qbuf) wgpuBufferRelease(qbuf);
                if (qstg) wgpuBufferRelease(qstg);
                return false;
            }
        }
        if (qs) {
            wgpuCommandEncoderWriteTimestamp(enc, qs, 1u);
            wgpuCommandEncoderResolveQuerySet(enc, qs, 0u, 2u, qbuf, 0u);
            wgpuCommandEncoderCopyBufferToBuffer(enc, qbuf, 0u, qstg, 0u, 16u);
        }
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuCommandEncoderRelease(enc);
        const auto t0 = Clock::now();
        wgpuQueueSubmit(queue, 1u, &cmd);
        wgpuCommandBufferRelease(cmd);
        if (!wait_queue_done(dev, queue)) {
            if (qs) wgpuQuerySetRelease(qs);
            if (qbuf) wgpuBufferRelease(qbuf);
            if (qstg) wgpuBufferRelease(qstg);
            return false;
        }
        const auto t1 = Clock::now();

        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (qs && qstg) {
            struct MState { bool done = false; WGPUMapAsyncStatus st = WGPUMapAsyncStatus_Error; } ms;
            WGPUBufferMapCallbackInfo mcb = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
            mcb.mode = WGPUCallbackMode_AllowSpontaneous;
            mcb.callback = [](WGPUMapAsyncStatus s, WGPUStringView, void *u1, void *) {
                auto *p = static_cast<MState *>(u1);
                p->st = s;
                p->done = true;
            };
            mcb.userdata1 = &ms;
            wgpuBufferMapAsync(qstg, WGPUMapMode_Read, 0u, 16u, mcb);
            while (!ms.done) {
                wgpuDevicePoll(dev, WGPU_TRUE, nullptr);
            }
            if (ms.st == WGPUMapAsyncStatus_Success) {
                const auto *ts = static_cast<const uint64_t *>(wgpuBufferGetConstMappedRange(qstg, 0u, 16u));
                if (ts && ts[1] > ts[0]) {
                    us = double(ts[1] - ts[0]) * ts_period_ns * 1e-3;
                }
                wgpuBufferUnmap(qstg);
            }
        }
        samples_gpu.push_back(us / double(batch_submit));
    }
    if (qs) wgpuQuerySetRelease(qs);
    if (qbuf) wgpuBufferRelease(qbuf);
    if (qstg) wgpuBufferRelease(qstg);
    out_gpu_us = ftq_bench::summarize_timings(samples_gpu).median_us;

    out_wall_us = 0.0;
    if (measure_single_wall) {
        std::vector<double> samples_wall;
        samples_wall.reserve(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
            if (encode_one(enc) != FTQ_OK) {
                wgpuCommandEncoderRelease(enc);
                return false;
            }
            WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
            wgpuCommandEncoderRelease(enc);
            wgpuQueueSubmit(queue, 1u, &cmd);
            wgpuCommandBufferRelease(cmd);
            if (!wait_queue_done(dev, queue)) return false;
            const auto t1 = Clock::now();
            samples_wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        out_wall_us = ftq_bench::summarize_timings(samples_wall).median_us;
    }
    return true;
}

const char *rot_label(uint32_t flags) {
    const bool ri = (flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool ro = (flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    if (ri && ro) return "ROT_BOTH";
    if (ri) return "ROT_IN";
    if (ro) return "ROT_OUT";
    return "UNROT";
}

int run_gemv_suite(ftq_webgpu_ctx *ctx, ftq_bench_wgpu::NativeRunner *native, const WgpuBenchOpts &opts, bool use_ts) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);

    struct GemvCase { uint32_t rows, cols, q3, flags; };
    std::vector<GemvCase> cases;
    const struct { uint32_t r, c; } shapes[] = {{4096u, 4096u}, {4096u, 14336u}, {14336u, 4096u}};
    for (auto sc : shapes) {
        for (uint32_t q3 : {16u, 24u, 32u, 48u}) {
            cases.push_back({sc.r, sc.c, q3, 0u});
        }
    }
    for (uint32_t q3 : {16u, 32u}) {
        cases.push_back({4096u, 4096u, q3, FTQ_FLAG_ROT_IN_128});
        cases.push_back({4096u, 4096u, q3, FTQ_FLAG_ROT_BOTH_128});
    }

    std::printf("\n================================================================================\n");
    std::printf("[WebGPU M=1 GEMV] device=\"%s\" batch_submit=%u warmup=%u iters=%u\n",
                ftq_webgpu_device_name(ctx), opts.batch_submit, opts.warmup, opts.iters);
    std::printf("  %11s | %4s | %8s | %3s | %8s | %8s | %8s | %8s | %7s | %8s\n",
                "shape", "bpw", "rot", "dt", "wgpu(us)", "wall(us)", "GB/s",
                native ? "nat(us)" : "nat", native ? "%nat" : "rel", "maxErr");

    for (const auto &cs : cases) {
        auto synth = ftq_bench::make_synth_ftq_tensor(
            cs.rows, cs.cols, uint16_t(cs.q3), cs.flags,
            0x10000ULL + cs.q3 + cs.rows, 0x20000ULL + cs.cols, 0x30000ULL + cs.rows);
        ftq_webgpu_tensor *wt = nullptr;
        if (ftq_webgpu_tensor_create(ctx, &synth.view, &wt) != FTQ_OK) {
            std::fprintf(stderr, "ftq_webgpu_tensor_create failed\n");
            return 1;
        }
        const uint64_t bytes_moved =
            uint64_t(synth.payload.size()) + uint64_t(synth.scales_f16.size()) * 2u +
            uint64_t(synth.signs_in.size()) + uint64_t(synth.signs_out.size()) +
            uint64_t(cs.cols) * 4u + uint64_t(cs.rows) * 4u;
        const uint64_t bytes_moved_f16 =
            uint64_t(synth.payload.size()) + uint64_t(synth.scales_f16.size()) * 2u +
            uint64_t(synth.signs_in.size()) + uint64_t(synth.signs_out.size()) +
            uint64_t(cs.cols) * 2u + uint64_t(cs.rows) * 2u;

        // F32 GEMV
        {
            auto x = ftq_bench::make_f32_vec(cs.cols, 0xABCD01u + cs.cols);
            WGPUBuffer bx = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                          x.size() * sizeof(float), x.data());
            WGPUBuffer by = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                          size_t(cs.rows) * sizeof(float), nullptr);
            double w_us = 0.0, wall_us = 0.0;
            if (!run_wgpu_timed(dev, queue, use_ts, opts.batch_submit, opts.warmup, opts.iters, true,
                                [&](WGPUCommandEncoder enc) {
                                    return ftq_webgpu_encode_gemv_f32(ctx, wt, enc, bx, 0u, by, 0u);
                                }, w_us, wall_us)) {
                std::fprintf(stderr, "WebGPU GEMV F32 timed failed\n");
                return 1;
            }
            std::vector<float> y_wgpu(cs.rows);
            // Single clean run to check exact output
            {
                WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
                if (ftq_webgpu_encode_gemv_f32(ctx, wt, enc, bx, 0u, by, 0u) != FTQ_OK) return 1;
                WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
                wgpuCommandEncoderRelease(enc);
                wgpuQueueSubmit(queue, 1u, &cmd);
                wgpuCommandBufferRelease(cmd);
                if (!wait_queue_done(dev, queue)) return 1;
                if (!read_wgpu_buf(dev, queue, by, size_t(cs.rows) * sizeof(float), y_wgpu.data())) return 1;
            }
            wgpuBufferRelease(bx);
            wgpuBufferRelease(by);

            double err = 0.0;
            ftq_bench_wgpu::NativeStats ns{};
            std::vector<float> y_nat;
            if (native && ftq_bench_wgpu::native_bench_gemv_f32(
                              *native, &synth.view, x, opts.batch_submit, opts.warmup, opts.iters, y_nat, ns) &&
                ns.supported) {
                err = max_rel_err_f32(y_wgpu, y_nat, 1e-3f);
            } else {
                std::vector<float> y_cpu(cs.rows);
                ftq_gemv_f32(&synth.view, x.data(), y_cpu.data(), nullptr);
                err = max_rel_err_f32(y_wgpu, y_cpu, 1e-3f);
            }
            if (err > 2e-3) {
                std::fprintf(stderr, "GEMV F32 error too large: %g\n", err);
                return 1;
            }
            char sh[32];
            std::snprintf(sh, sizeof(sh), "%ux%u", cs.rows, cs.cols);
            const double pct = (ns.supported && w_us > 0.0) ? (100.0 * ns.gpu_us / w_us) : 0.0;
            std::printf("  %11s | %4.2f | %8s | f32 | %8.1f | %8.1f | %8.1f | %8.1f | %6.1f%% | %8.2e\n",
                        sh, double(cs.q3) / 8.0, rot_label(cs.flags),
                        w_us, wall_us, ftq_bench::effective_gbps(bytes_moved, w_us),
                        ns.supported ? ns.gpu_us : 0.0, pct, err);
        }

        // F16 GEMV
        {
            auto x32 = ftq_bench::make_f32_vec(cs.cols, 0xABCD02u + cs.cols);
            std::vector<uint16_t> x16(cs.cols);
            std::vector<float> x16_f32(cs.cols);
            for (uint32_t i = 0; i < cs.cols; ++i) {
                x16[i] = ftq_bench::f32_to_f16_bits(x32[i]);
                x16_f32[i] = f16_to_f32_host(x16[i]);
            }
            WGPUBuffer bx = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                          x16.size() * sizeof(uint16_t), x16.data());
            WGPUBuffer by = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                          size_t(cs.rows) * sizeof(uint16_t), nullptr);
            double w_us = 0.0, wall_us = 0.0;
            if (!run_wgpu_timed(dev, queue, use_ts, opts.batch_submit, opts.warmup, opts.iters, true,
                                [&](WGPUCommandEncoder enc) {
                                    return ftq_webgpu_encode_gemv_f16(ctx, wt, enc, bx, 0u, by, 0u);
                                }, w_us, wall_us)) {
                std::fprintf(stderr, "WebGPU GEMV F16 timed failed\n");
                return 1;
            }
            std::vector<uint16_t> y16_wgpu(cs.rows);
            {
                WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
                if (ftq_webgpu_encode_gemv_f16(ctx, wt, enc, bx, 0u, by, 0u) != FTQ_OK) return 1;
                WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
                wgpuCommandEncoderRelease(enc);
                wgpuQueueSubmit(queue, 1u, &cmd);
                wgpuCommandBufferRelease(cmd);
                if (!wait_queue_done(dev, queue)) return 1;
                if (!read_wgpu_buf(dev, queue, by, size_t(cs.rows) * sizeof(uint16_t), y16_wgpu.data())) return 1;
            }
            wgpuBufferRelease(bx);
            wgpuBufferRelease(by);

            double err = 0.0;
            ftq_bench_wgpu::NativeStats ns{};
            std::vector<uint16_t> y16_nat;
            if (native && ftq_bench_wgpu::native_bench_gemv_f16(
                              *native, &synth.view, x16, opts.batch_submit, opts.warmup, opts.iters, y16_nat, ns) &&
                ns.supported) {
                err = max_rel_err_f16(y16_wgpu, y16_nat, 2e-2f);
            } else {
                std::vector<float> y_cpu(cs.rows);
                ftq_gemv_f32(&synth.view, x16_f32.data(), y_cpu.data(), nullptr);
                std::vector<float> y16_f32(cs.rows);
                for (uint32_t i = 0; i < cs.rows; ++i) y16_f32[i] = f16_to_f32_host(y16_wgpu[i]);
                err = max_rel_err_f32(y16_f32, y_cpu, 2e-2f);
            }
            if (err > 5e-2) {
                std::fprintf(stderr, "GEMV F16 error too large: %g\n", err);
                return 1;
            }
            char sh[32];
            std::snprintf(sh, sizeof(sh), "%ux%u", cs.rows, cs.cols);
            const double pct = (ns.supported && w_us > 0.0) ? (100.0 * ns.gpu_us / w_us) : 0.0;
            std::printf("  %11s | %4.2f | %8s | f16 | %8.1f | %8.1f | %8.1f | %8.1f | %6.1f%% | %8.2e\n",
                        sh, double(cs.q3) / 8.0, rot_label(cs.flags),
                        w_us, wall_us, ftq_bench::effective_gbps(bytes_moved_f16, w_us),
                        ns.supported ? ns.gpu_us : 0.0, pct, err);
        }

        ftq_webgpu_tensor_destroy(wt);
    }
    return 0;
}

int run_gemm_suite(ftq_webgpu_ctx *ctx, ftq_bench_wgpu::NativeRunner *native, const WgpuBenchOpts &opts, bool use_ts) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    const uint32_t R = 4096u, C = 4096u;
    const uint32_t batches[] = {8u, 32u, 128u, 256u, 512u};
    const uint32_t max_m = 512u;
    auto x_all = ftq_bench::make_f32_vec(size_t(max_m) * C, 0x77771111ULL);
    WGPUBuffer bx = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                  x_all.size() * sizeof(float), x_all.data());
    WGPUBuffer by = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                  size_t(max_m) * R * sizeof(float), nullptr);

    std::printf("\n================================================================================\n");
    std::printf("[WebGPU M>1 Prefill GEMM] device=\"%s\" shape=%ux%u warmup=%u iters=%u\n",
                ftq_webgpu_device_name(ctx), R, C, opts.warmup, opts.iters);
    std::printf("  %4s | %8s | %5s | %4s | %9s | %8s | %9s | %8s | %7s | %8s\n",
                "bpw", "rot", "mode", "M", "wgpu(ms)", "TFLOP/s",
                native ? "nat(ms)" : "nat", native ? "natTF" : "tf", native ? "%nat" : "rel", "maxErr");

    for (uint32_t fl : {uint32_t(0u), uint32_t(FTQ_FLAG_ROT_BOTH_128)}) {
        for (uint32_t q3 : {16u, 32u}) {
            auto synth = ftq_bench::make_synth_ftq_tensor(R, C, uint16_t(q3), fl, 0x40000ULL + q3, 0x50000ULL, 0x60000ULL);
            ftq_webgpu_tensor *wt = nullptr;
            if (ftq_webgpu_tensor_create(ctx, &synth.view, &wt) != FTQ_OK) return 1;

            for (uint32_t gflag : {uint32_t(FTQ_GEMM_DEFAULT), uint32_t(FTQ_GEMM_ALLOW_FP16)}) {
                const char *mname = (gflag == FTQ_GEMM_DEFAULT) ? "f32" : "fp16";
                for (uint32_t M : batches) {
                    const uint32_t k_sub = (M >= 128u) ? std::max(1u, opts.batch_submit / 4u) : opts.batch_submit;
                    double w_us = 0.0, wall_us = 0.0;
                    if (!run_wgpu_timed(dev, queue, use_ts, k_sub, opts.warmup, opts.iters, false,
                                        [&](WGPUCommandEncoder enc) {
                                            return ftq_webgpu_encode_gemm_f32(ctx, wt, enc, M, bx, 0u, 0, by, 0u, 0, gflag);
                                        }, w_us, wall_us)) {
                        std::fprintf(stderr, "WebGPU GEMM failed M=%u\n", M);
                        return 1;
                    }

                    std::vector<float> y_wgpu;
                    double err = -1.0;
                    if (M == 32u) {
                        y_wgpu.resize(size_t(M) * R);
                        if (!read_wgpu_buf(dev, queue, by, y_wgpu.size() * sizeof(float), y_wgpu.data())) return 1;
                    }

                    ftq_bench_wgpu::NativeStats ns{};
                    std::vector<float> y_nat;
                    if (native) {
                        std::vector<float> x_sub(x_all.begin(), x_all.begin() + size_t(M) * C);
                        if (ftq_bench_wgpu::native_bench_gemm_f32(
                                *native, &synth.view, M, x_sub, gflag, k_sub, opts.warmup, opts.iters, y_nat, ns) &&
                            ns.supported && M == 32u) {
                            err = max_rel_err_f32(y_wgpu, y_nat, 1e-3f);
                        }
                    } else if (M == 32u) {
                        std::vector<float> y_cpu(size_t(M) * R);
                        ftq_gemm_f32(&synth.view, M, x_all.data(), C * sizeof(float), y_cpu.data(), R * sizeof(float), nullptr);
                        err = max_rel_err_f32(y_wgpu, y_cpu, 1e-3f);
                    }
                    if (err > 5e-3) {
                        std::fprintf(stderr, "GEMM error too large M=%u: %g\n", M, err);
                        return 1;
                    }

                    const double flops = 2.0 * double(M) * double(R) * double(C);
                    const double tf_w = flops / (w_us * 1e6);
                    const double tf_n = (ns.supported && ns.gpu_us > 0.0) ? (flops / (ns.gpu_us * 1e6)) : 0.0;
                    const double pct = (ns.supported && w_us > 0.0) ? (100.0 * ns.gpu_us / w_us) : 0.0;
                    std::printf("  %4.2f | %8s | %5s | %4u | %9.3f | %8.2f | %9.3f | %8.2f | %6.1f%% | %8.2e\n",
                                double(q3) / 8.0, rot_label(fl), mname, M,
                                w_us * 1e-3, tf_w, ns.supported ? (ns.gpu_us * 1e-3) : 0.0, tf_n, pct,
                                err >= 0.0 ? err : 0.0);
                }
            }
            ftq_webgpu_tensor_destroy(wt);
        }
    }
    wgpuBufferRelease(bx);
    wgpuBufferRelease(by);
    return 0;
}

int run_fwht_suite(ftq_webgpu_ctx *ctx, ftq_bench_wgpu::NativeRunner *native, const WgpuBenchOpts &opts, bool use_ts) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    const uint32_t batch = 128u, width = 4096u;
    auto data = ftq_bench::make_f32_vec(size_t(batch) * width, 0x88882222ULL);
    std::vector<uint8_t> signs(width / 8u);
    ftq_bench::fill_u32_pattern(signs.data(), signs.size(), 0x99993333ULL);

    WGPUBuffer bd = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst,
                                  data.size() * sizeof(float), data.data());
    WGPUBuffer bs = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                  signs.size(), signs.data());

    // Reference check on initial copy first
    {
        WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(dev, nullptr);
        if (ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, bd, 0u, batch, width, bs, 0u, 1) != FTQ_OK) return 1;
        WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, nullptr);
        wgpuCommandEncoderRelease(enc);
        wgpuQueueSubmit(queue, 1u, &cmd);
        wgpuCommandBufferRelease(cmd);
        if (!wait_queue_done(dev, queue)) return 1;
    }
    std::vector<float> out_wgpu(data.size());
    if (!read_wgpu_buf(dev, queue, bd, data.size() * sizeof(float), out_wgpu.data())) return 1;

    double w_us = 0.0, wall_us = 0.0;
    if (!run_wgpu_timed(dev, queue, use_ts, opts.batch_submit, opts.warmup, opts.iters, false,
                        [&](WGPUCommandEncoder enc) {
                            return ftq_webgpu_encode_fwht128_batch_f32(ctx, enc, bd, 0u, batch, width, bs, 0u, 1);
                        }, w_us, wall_us)) {
        return 1;
    }
    wgpuBufferRelease(bd);
    wgpuBufferRelease(bs);

    double err = 0.0;
    ftq_bench_wgpu::NativeStats ns{};
    std::vector<float> out_nat;
    if (native && ftq_bench_wgpu::native_bench_fwht_f32(
                      *native, batch, width, data, signs, 1, opts.batch_submit, opts.warmup, opts.iters, out_nat, ns) &&
        ns.supported) {
        err = max_rel_err_f32(out_wgpu, out_nat, 1e-4f);
    } else {
        std::vector<float> ref = data;
        ftq_fwht128_f32(ref.data(), size_t(batch) * (width / 128u), signs.data(), 1);
        err = max_rel_err_f32(out_wgpu, ref, 1e-4f);
    }
    if (err > 1e-3) {
        std::fprintf(stderr, "FWHT error too large: %g\n", err);
        return 1;
    }

    const uint64_t bytes = 2ull * uint64_t(batch) * uint64_t(width) * sizeof(float);
    const double pct = (ns.supported && w_us > 0.0) ? (100.0 * ns.gpu_us / w_us) : 0.0;
    std::printf("\n================================================================================\n");
    std::printf("[WebGPU FWHT-128 F32] batch=%u width=%u pre_sign=1\n", batch, width);
    std::printf("  wgpu=%.1f us (%.1f GB/s) | nat=%.1f us (%.1f GB/s) | %%nat=%.1f%% | maxErr=%.2e\n",
                w_us, ftq_bench::effective_gbps(bytes, w_us),
                ns.supported ? ns.gpu_us : 0.0,
                ns.supported ? ftq_bench::effective_gbps(bytes, ns.gpu_us) : 0.0,
                pct, err);
    return 0;
}

int run_get_rows_suite(ftq_webgpu_ctx *ctx, ftq_bench_wgpu::NativeRunner *native, const WgpuBenchOpts &opts, bool use_ts) {
    WGPUDevice dev = ftq_webgpu_device(ctx);
    WGPUQueue queue = ftq_webgpu_queue(ctx);
    const uint32_t vocab = 32768u, dim = 4096u, n_rows = 32u;
    const uint16_t q3 = 24u;
    const uint32_t fl = FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128;

    auto synth = ftq_bench::make_synth_ftq_tensor(vocab, dim, q3, fl, 0xAAAABBBBULL, 0xCCCCDDDDULL, 0u);
    ftq_webgpu_tensor *wt = nullptr;
    if (ftq_webgpu_tensor_create(ctx, &synth.view, &wt) != FTQ_OK) return 1;
    auto ids = ftq_bench::make_row_ids(vocab, n_rows, 0x55556666ULL);

    WGPUBuffer bid = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst,
                                   ids.size() * sizeof(int32_t), ids.data());
    WGPUBuffer bdst = make_wgpu_buf(dev, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc,
                                    size_t(n_rows) * dim * sizeof(float), nullptr);

    double w_us = 0.0, wall_us = 0.0;
    if (!run_wgpu_timed(dev, queue, use_ts, opts.batch_submit, opts.warmup, opts.iters, false,
                        [&](WGPUCommandEncoder enc) {
                            return ftq_webgpu_encode_get_rows_f32(ctx, wt, enc, bid, 0u, n_rows, bdst, 0u, 0);
                        }, w_us, wall_us)) {
        return 1;
    }

    std::vector<float> out_wgpu(size_t(n_rows) * dim);
    if (!read_wgpu_buf(dev, queue, bdst, out_wgpu.size() * sizeof(float), out_wgpu.data())) return 1;
    wgpuBufferRelease(bid);
    wgpuBufferRelease(bdst);

    double err = 0.0;
    ftq_bench_wgpu::NativeStats ns{};
    std::vector<float> out_nat;
    if (native && ftq_bench_wgpu::native_bench_get_rows_f32(
                      *native, &synth.view, ids, opts.batch_submit, opts.warmup, opts.iters, out_nat, ns) &&
        ns.supported) {
        err = max_rel_err_f32(out_wgpu, out_nat, 1e-4f);
    } else {
        std::vector<float> ref(size_t(n_rows) * dim);
        ftq_get_rows_f32(&synth.view, ids.data(), n_rows, ref.data(), dim * sizeof(float), nullptr);
        err = max_rel_err_f32(out_wgpu, ref, 1e-4f);
    }
    if (err > 1e-3) {
        std::fprintf(stderr, "get_rows error too large: %g\n", err);
        return 1;
    }

    const uint64_t bytes = uint64_t(n_rows) * ((uint64_t(dim) * q3) / 8u + sizeof(uint16_t) + uint64_t(dim) * sizeof(float));
    const double pct = (ns.supported && w_us > 0.0) ? (100.0 * ns.gpu_us / w_us) : 0.0;
    std::printf("\n================================================================================\n");
    std::printf("[WebGPU ROW_TILE get_rows F32] vocab=%u dim=%u n_rows=%u rate_q3=%u (ROT_IN)\n",
                vocab, dim, n_rows, q3);
    std::printf("  wgpu=%.1f us (%.1f GB/s) | nat=%.1f us (%.1f GB/s) | %%nat=%.1f%% | maxErr=%.2e\n",
                w_us, ftq_bench::effective_gbps(bytes, w_us),
                ns.supported ? ns.gpu_us : 0.0,
                ns.supported ? ftq_bench::effective_gbps(bytes, ns.gpu_us) : 0.0,
                pct, err);

    ftq_webgpu_tensor_destroy(wt);
    return 0;
}

bool parse_args(int argc, char **argv, WgpuBenchOpts &opts) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> const char * {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--adapter") opts.adapter_substr = need("--adapter");
        else if (a == "--compare-native") opts.compare_native = true;
        else if (a == "--cuda-device") opts.cuda_device = std::atoi(need("--cuda-device"));
        else if (a == "--warmup") opts.warmup = uint32_t(std::atoi(need("--warmup")));
        else if (a == "--iters") opts.iters = uint32_t(std::atoi(need("--iters")));
        else if (a == "--batch-submit") opts.batch_submit = std::max(1, std::atoi(need("--batch-submit")));
        else if (a == "--suite") {
            std::string s = need("--suite");
            if (s == "all") opts.suite = WgpuSuite::All;
            else if (s == "gemv") opts.suite = WgpuSuite::Gemv;
            else if (s == "gemm") opts.suite = WgpuSuite::Gemm;
            else if (s == "fwht") opts.suite = WgpuSuite::Fwht;
            else if (s == "get_rows") opts.suite = WgpuSuite::GetRows;
            else { std::fprintf(stderr, "Unknown suite: %s\n", s.c_str()); return false; }
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char **argv) {
    WgpuBenchOpts opts;
    if (!parse_args(argc, argv, opts)) return 2;

    ftq_webgpu_ctx *ctx = nullptr;
    ftq_status st = FTQ_OK;
    if (!opts.adapter_substr.empty()) {
        ftq_webgpu_adapter_desc desc{};
        ftq_webgpu_adapter_desc_init(&desc);
        desc.flags = FTQ_WEBGPU_SEL_NAME;
        desc.name_substring = opts.adapter_substr.c_str();
        st = ftq_webgpu_create_selected(&desc, &ctx);
    } else {
        st = ftq_webgpu_create(&ctx);
    }
    if (st != FTQ_OK || !ctx) {
        std::fprintf(stderr, "ftq_webgpu_create failed: %s\n", ftq_strerror(st));
        return 1;
    }
    const bool use_ts = (ftq_webgpu_features(ctx) & FTQ_WEBGPU_FEAT_TIMESTAMP_QUERY) != 0u;
    std::printf("[WebGPU Bench] Device=\"%s\" features=0x%x timer=%s",
                ftq_webgpu_device_name(ctx), ftq_webgpu_features(ctx),
                use_ts ? "TimestampQuery" : "HostQueueWait");
    if (use_ts) {
        std::printf(" (period=%.3f ns/tick)", double(wgpuQueueGetTimestampPeriod(ftq_webgpu_queue(ctx))));
    }
    std::printf("\n");

    ftq_bench_wgpu::NativeRunner native;
    ftq_bench_wgpu::NativeRunner *native_ptr = nullptr;
    if (opts.compare_native) {
#if defined(FTQ_BENCH_HAS_NATIVE)
        if (!ftq_bench_wgpu::native_init(opts.cuda_device, native)) {
            std::fprintf(stderr, "Failed to initialize native runner\n");
            ftq_webgpu_destroy(ctx);
            return 1;
        }
        std::printf("[Native Bench] Backend=\"%s\" Device=\"%s\"\n",
                    native.backend_name.c_str(), native.device_name.c_str());
        native_ptr = &native;
#else
        std::printf("[Native Bench] Disabled at build time\n");
#endif
    }

    int rc = 0;
    if (rc == 0 && (opts.suite == WgpuSuite::All || opts.suite == WgpuSuite::Gemv)) {
        rc = run_gemv_suite(ctx, native_ptr, opts, use_ts);
    }
    if (rc == 0 && (opts.suite == WgpuSuite::All || opts.suite == WgpuSuite::Gemm)) {
        rc = run_gemm_suite(ctx, native_ptr, opts, use_ts);
    }
    if (rc == 0 && (opts.suite == WgpuSuite::All || opts.suite == WgpuSuite::Fwht)) {
        rc = run_fwht_suite(ctx, native_ptr, opts, use_ts);
    }
    if (rc == 0 && (opts.suite == WgpuSuite::All || opts.suite == WgpuSuite::GetRows)) {
        rc = run_get_rows_suite(ctx, native_ptr, opts, use_ts);
    }

    if (native_ptr) ftq_bench_wgpu::native_destroy(native);
    ftq_webgpu_destroy(ctx);
    return rc;
}
