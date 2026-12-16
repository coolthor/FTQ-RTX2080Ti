// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq_bench.hpp"
#include "ftq_bench_webgpu.hpp"
#include "ftq/ftq_metal.h"

#include <chrono>
#include <cstdio>
#include <cstring>

namespace {

using Clock = std::chrono::steady_clock;

struct MetalNativeImpl {
    ftq_metal_ctx *ctx = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
};

template <typename EncodeOneFn>
bool run_metal_timed(
    MetalNativeImpl *m, uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    bool measure_single_wall, EncodeOneFn &&encode_one,
    ftq_bench_wgpu::NativeStats &stats) {
    // 1. Check pass (single dispatch)
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [m->queue commandBuffer];
        const ftq_status st = encode_one(cb);
        if (st == FTQ_ERROR_UNSUPPORTED) {
            stats.supported = false;
            return true;
        }
        if (st != FTQ_OK) {
            std::fprintf(stderr, "Metal encode failed: %s\n", ftq_strerror(st));
            return false;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
    }
    stats.supported = true;

    // 2. Warmup + timed amortized GPU pass (K dispatches in one command buffer)
    for (uint32_t i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            for (uint32_t k = 0; k < batch_submit; ++k) {
                if (encode_one(cb) != FTQ_OK) return false;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
        }
    }

    std::vector<double> samples_gpu;
    samples_gpu.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            for (uint32_t k = 0; k < batch_submit; ++k) {
                if (encode_one(cb) != FTQ_OK) return false;
            }
            const auto t0 = Clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            const auto t1 = Clock::now();
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
            const CFTimeInterval dt = cb.GPUEndTime - cb.GPUStartTime;
            const double total_us = (dt > 0.0)
                ? (dt * 1e6)
                : std::chrono::duration<double, std::micro>(t1 - t0).count();
            samples_gpu.push_back(total_us / double(batch_submit));
        }
    }
    stats.gpu_us = ftq_bench::summarize_timings(samples_gpu).median_us;

    if (measure_single_wall) {
        std::vector<double> samples_wall;
        samples_wall.reserve(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            @autoreleasepool {
                const auto t0 = Clock::now();
                id<MTLCommandBuffer> cb = [m->queue commandBuffer];
                if (encode_one(cb) != FTQ_OK) return false;
                [cb commit];
                [cb waitUntilCompleted];
                const auto t1 = Clock::now();
                if (cb.status != MTLCommandBufferStatusCompleted) return false;
                samples_wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
        }
        stats.single_wall_us = ftq_bench::summarize_timings(samples_wall).median_us;
    }
    return true;
}

} // namespace

namespace ftq_bench_wgpu {

bool native_init(int /*cuda_device*/, NativeRunner &out) {
    auto *m = new MetalNativeImpl();
    if (ftq_metal_create(&m->ctx) != FTQ_OK || !m->ctx) {
        delete m;
        return false;
    }
    m->dev = (__bridge id<MTLDevice>)ftq_metal_device(m->ctx);
    m->queue = [m->dev newCommandQueue];
    if (!m->dev || !m->queue) {
        ftq_metal_destroy(m->ctx);
        delete m;
        return false;
    }
    out.impl = m;
    out.backend_name = "Metal";
    out.device_name = ftq_metal_device_name(m->ctx) ? ftq_metal_device_name(m->ctx) : "Apple Metal";
    return true;
}

void native_destroy(NativeRunner &r) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    if (m) {
        if (m->ctx) ftq_metal_destroy(m->ctx);
        delete m;
    }
    r.impl = nullptr;
}

bool native_bench_gemv_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<float> &x,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    ftq_metal_tensor *mt = nullptr;
    if (ftq_metal_tensor_create(m->ctx, w, &mt) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x.size() * sizeof(float);
    const size_t y_bytes = rows * sizeof(float);
    id<MTLBuffer> bx = [m->dev newBufferWithBytes:x.data() length:x_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [m->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    bool ok = run_metal_timed(m, batch_submit, warmup, iters, true, [&](id<MTLCommandBuffer> cb) {
        return ftq_metal_encode_gemv_f32(m->ctx, mt, (__bridge void *)cb, (__bridge void *)bx, 0, (__bridge void *)by, 0);
    }, stats);

    if (ok && stats.supported) {
        // Re-run single clean pass to capture deterministic output
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            ftq_metal_encode_gemv_f32(m->ctx, mt, (__bridge void *)cb, (__bridge void *)bx, 0, (__bridge void *)by, 0);
            [cb commit];
            [cb waitUntilCompleted];
        }
        out_y.resize(rows);
        std::memcpy(out_y.data(), [by contents], y_bytes);
    }
    ftq_metal_tensor_destroy(mt);
    return ok;
}

bool native_bench_gemv_f16(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<uint16_t> &x16,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<uint16_t> &out_y16, NativeStats &stats) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    ftq_metal_tensor *mt = nullptr;
    if (ftq_metal_tensor_create(m->ctx, w, &mt) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x16.size() * sizeof(uint16_t);
    const size_t y_bytes = rows * sizeof(uint16_t);
    id<MTLBuffer> bx = [m->dev newBufferWithBytes:x16.data() length:x_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [m->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    bool ok = run_metal_timed(m, batch_submit, warmup, iters, true, [&](id<MTLCommandBuffer> cb) {
        return ftq_metal_encode_gemv_f16(m->ctx, mt, (__bridge void *)cb, (__bridge void *)bx, 0, (__bridge void *)by, 0);
    }, stats);

    if (ok && stats.supported) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            ftq_metal_encode_gemv_f16(m->ctx, mt, (__bridge void *)cb, (__bridge void *)bx, 0, (__bridge void *)by, 0);
            [cb commit];
            [cb waitUntilCompleted];
        }
        out_y16.resize(rows);
        std::memcpy(out_y16.data(), [by contents], y_bytes);
    }
    ftq_metal_tensor_destroy(mt);
    return ok;
}

bool native_bench_gemm_f32(
    NativeRunner &r, const ftq_tensor *w, uint32_t batch,
    const std::vector<float> &x, uint32_t gemm_flags,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    ftq_metal_tensor *mt = nullptr;
    if (ftq_metal_tensor_create(m->ctx, w, &mt) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    const size_t x_bytes = x.size() * sizeof(float);
    const size_t y_bytes = size_t(batch) * rows * sizeof(float);
    id<MTLBuffer> bx = [m->dev newBufferWithBytes:x.data() length:x_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [m->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    bool ok = run_metal_timed(m, batch_submit, warmup, iters, false, [&](id<MTLCommandBuffer> cb) {
        return ftq_metal_encode_gemm_f32(m->ctx, mt, (__bridge void *)cb, batch,
                                         (__bridge void *)bx, 0, 0, (__bridge void *)by, 0, 0, gemm_flags);
    }, stats);

    if (ok && stats.supported) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            ftq_metal_encode_gemm_f32(m->ctx, mt, (__bridge void *)cb, batch,
                                      (__bridge void *)bx, 0, 0, (__bridge void *)by, 0, 0, gemm_flags);
            [cb commit];
            [cb waitUntilCompleted];
        }
        out_y.resize(size_t(batch) * rows);
        std::memcpy(out_y.data(), [by contents], y_bytes);
    }
    ftq_metal_tensor_destroy(mt);
    return ok;
}

bool native_bench_fwht_f32(
    NativeRunner &r, uint32_t batch, uint32_t width,
    const std::vector<float> &data_in, const std::vector<uint8_t> &signs, int pre_sign,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_data, NativeStats &stats) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    const size_t d_bytes = data_in.size() * sizeof(float);
    id<MTLBuffer> bd = [m->dev newBufferWithBytes:data_in.data() length:d_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = signs.empty() ? nil : [m->dev newBufferWithBytes:signs.data() length:signs.size() options:MTLResourceStorageModeShared];

    // Capture reference on fresh buffer first (FWHT is in-place)
    {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [m->queue commandBuffer];
            if (ftq_metal_encode_fwht128_batch_f32(m->ctx, (__bridge void *)cb, (__bridge void *)bd, 0,
                                                   batch, width, (__bridge void *)bs, 0, pre_sign) != FTQ_OK) {
                return false;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
        out_data.resize(data_in.size());
        std::memcpy(out_data.data(), [bd contents], d_bytes);
    }

    bool ok = run_metal_timed(m, batch_submit, warmup, iters, false, [&](id<MTLCommandBuffer> cb) {
        return ftq_metal_encode_fwht128_batch_f32(m->ctx, (__bridge void *)cb, (__bridge void *)bd, 0,
                                                  batch, width, (__bridge void *)bs, 0, pre_sign);
    }, stats);
    return ok;
}

bool native_bench_get_rows_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<int32_t> &row_ids,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_dst, NativeStats &stats) {
    auto *m = static_cast<MetalNativeImpl *>(r.impl);
    ftq_metal_tensor *mt = nullptr;
    if (ftq_metal_tensor_create(m->ctx, w, &mt) != FTQ_OK) return false;

    const uint32_t n_rows = uint32_t(row_ids.size());
    const size_t d_bytes = size_t(n_rows) * w->fmt.cols * sizeof(float);
    id<MTLBuffer> bid = [m->dev newBufferWithBytes:row_ids.data() length:row_ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bdst = [m->dev newBufferWithLength:d_bytes options:MTLResourceStorageModeShared];

    bool ok = run_metal_timed(m, batch_submit, warmup, iters, false, [&](id<MTLCommandBuffer> cb) {
        return ftq_metal_encode_get_rows_f32(m->ctx, mt, (__bridge void *)cb,
                                             (__bridge void *)bid, 0, n_rows, (__bridge void *)bdst, 0, 0);
    }, stats);

    if (ok && stats.supported) {
        out_dst.resize(size_t(n_rows) * w->fmt.cols);
        std::memcpy(out_dst.data(), [bdst contents], d_bytes);
    }
    ftq_metal_tensor_destroy(mt);
    return ok;
}

} // namespace ftq_bench_wgpu
