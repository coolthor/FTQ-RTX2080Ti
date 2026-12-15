// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bench_rowtile_moe_vs_gguf.hpp"
#include "ftq/ftq_metal.h"

namespace ftq_gguf_bench {

namespace {
using Clock = std::chrono::steady_clock;

const char *kMetalFlushSrc = R"(
#include <metal_stdlib>
using namespace metal;
kernel void bench_flush_u32(
    device uint *buf [[buffer(0)]],
    constant uint &n_words [[buffer(1)]],
    constant uint &seed [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    uint stride = 262144u;
    for (uint idx = gid; idx < n_words; idx += stride) {
        buf[idx] = (idx ^ seed) + 1u;
    }
}
)";
} // namespace

struct FtqGpuRunner::Impl {
    ftq_metal_ctx *ctx = nullptr;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> flush_pso = nil;
    id<MTLBuffer> flush_buf = nil;
    uint32_t flush_words = 0u;

    ~Impl() {
        if (ctx) ftq_metal_destroy(ctx);
    }
};

FtqGpuRunner::~FtqGpuRunner() {
    delete impl;
    impl = nullptr;
}

bool FtqGpuRunner::init(int /*gpu*/, uint32_t cold_mb) {
    impl = new Impl();
    ftq_status st = ftq_metal_create(&impl->ctx);
    if (st != FTQ_OK || !impl->ctx) {
        std::fprintf(stderr, "ftq_metal_create failed: %s\n", ftq_strerror(st));
        return false;
    }
    impl->dev = (__bridge id<MTLDevice>)ftq_metal_device(impl->ctx);
    impl->queue = [impl->dev newCommandQueue];
    if (!impl->dev || !impl->queue) {
        std::fprintf(stderr, "Failed to create Metal queue\n");
        return false;
    }
    if (cold_mb > 0u) {
        NSError *err = nil;
        id<MTLLibrary> lib = [impl->dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalFlushSrc]
                                                     options:nil
                                                       error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal flush shader compile failed\n");
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"bench_flush_u32"];
        impl->flush_pso = [impl->dev newComputePipelineStateWithFunction:fn error:&err];
        if (!impl->flush_pso) return false;
        const size_t bytes = static_cast<size_t>(cold_mb) * 1024u * 1024u;
        impl->flush_words = uint32_t(bytes / sizeof(uint32_t));
        impl->flush_buf = [impl->dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!impl->flush_buf) {
            std::fprintf(stderr, "Failed to alloc Metal %u MiB flush buffer\n", cold_mb);
            return false;
        }
    }
    return true;
}

void FtqGpuRunner::flush_gpu(uint32_t seed) {
    if (!impl || !impl->flush_buf || impl->flush_words == 0u) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl->flush_pso];
        [enc setBuffer:impl->flush_buf offset:0 atIndex:0];
        [enc setBytes:&impl->flush_words length:sizeof(impl->flush_words) atIndex:1];
        [enc setBytes:&seed length:sizeof(seed) atIndex:2];
        const NSUInteger n_threads = std::min<NSUInteger>(impl->flush_words, 262144u);
        [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256u, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

std::vector<TimingStats> FtqGpuRunner::bench_get_rows(
    const ftq_tensor &t,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_batch_rep,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> out(batches.size());
    ftq_metal_tensor *w = nullptr;
    ftq_status st = ftq_metal_tensor_create(impl->ctx, &t, &w);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_metal_tensor_create failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }

    const uint32_t max_b = *std::max_element(batches.begin(), batches.end());
    id<MTLBuffer> buf_dst = [impl->dev newBufferWithLength:static_cast<size_t>(max_b) * t.fmt.cols * sizeof(float)
                                                options:MTLResourceStorageModeShared];

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t n_rows = batches[bi];
        const auto &reps = ids_per_batch_rep[bi];
        const uint32_t n_reps = uint32_t(reps.size());
        std::vector<id<MTLBuffer>> rep_ids;
        rep_ids.reserve(n_reps);
        for (uint32_t r = 0; r < n_reps; ++r) {
            rep_ids.push_back([impl->dev newBufferWithBytes:reps[r].data()
                                                     length:reps[r].size() * sizeof(int32_t)
                                                    options:MTLResourceStorageModeShared]);
        }

        auto run_once = [&](double &out_us) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                for (uint32_t r = 0; r < n_reps; ++r) {
                    const ftq_status est = ftq_metal_encode_get_rows_f32(
                        impl->ctx, w, (__bridge void *)cb, (__bridge void *)rep_ids[r], 0, n_rows,
                        (__bridge void *)buf_dst, 0, 0);
                    if (est != FTQ_OK) {
                        std::fprintf(stderr, "ftq_metal_encode_get_rows_f32 failed: %s\n", ftq_strerror(est));
                        std::exit(2);
                    }
                }
                const auto t0 = Clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                const auto t1 = Clock::now();
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "Metal CB failed\n");
                    std::exit(2);
                }
                out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
            }
        };

        double dummy = 0.0;
        for (uint32_t i = 0; i < warmup; ++i) {
            flush_gpu(0x100u + i);
            run_once(dummy);
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flush_gpu(0x1000u + i);
            run_once(samples[i]);
        }
        out[bi] = summarize_timings(samples);
    }

    ftq_metal_tensor_destroy(w);
    return out;
}

std::vector<TimingStats> FtqGpuRunner::bench_moe_gemm(
    uint32_t n_slots,
    const MoeBlobPack &pack,
    uint32_t rows,
    uint32_t cols,
    uint32_t n_x_slots,
    uint32_t top_k,
    const std::vector<uint32_t> &tokens,
    uint32_t gemm_flags,
    bool expect_shared_in,
    bool expect_shared_out,
    const std::vector<float> &x_host,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_tok_rep,
    uint32_t warmup,
    uint32_t iters) {
    (void)cols;
    std::vector<TimingStats> out(tokens.size());
    id<MTLBuffer> buf_blobs = [impl->dev newBufferWithBytes:pack.blobs.data()
                                                     length:pack.blobs.size()
                                                    options:MTLResourceStorageModeShared];
    ftq_metal_moe_table *tbl = nullptr;
    ftq_status st = ftq_metal_moe_table_from_blob_buffer(
        impl->ctx, n_slots, pack.headers64.data(), (__bridge void *)buf_blobs, 0, 0, &tbl);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_metal_moe_table_from_blob_buffer failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    if ((ftq_metal_moe_table_has_shared_rot_in(tbl) != 0) != expect_shared_in ||
        (ftq_metal_moe_table_has_shared_rot_out(tbl) != 0) != expect_shared_out) {
        std::fprintf(stderr, "Metal shared_rot assertion failed\n");
        std::exit(2);
    }

    const uint32_t pr_max = pack.pr_max ? pack.pr_max : rows;
    const uint32_t max_tok = *std::max_element(tokens.begin(), tokens.end());
    id<MTLBuffer> buf_x = [impl->dev newBufferWithBytes:x_host.data()
                                                 length:x_host.size() * sizeof(float)
                                                options:MTLResourceStorageModeShared];
    const size_t y_bytes = static_cast<size_t>(max_tok) * top_k * std::max(rows, pr_max) * sizeof(float);
    id<MTLBuffer> buf_y = [impl->dev newBufferWithLength:y_bytes options:MTLResourceStorageModeShared];

    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const uint32_t nt = tokens[ti];
        const auto &reps = ids_per_tok_rep[ti];
        const uint32_t n_reps = uint32_t(reps.size());
        std::vector<id<MTLBuffer>> rep_ids;
        rep_ids.reserve(n_reps);
        for (uint32_t r = 0; r < n_reps; ++r) {
            rep_ids.push_back([impl->dev newBufferWithBytes:reps[r].data()
                                                     length:reps[r].size() * sizeof(int32_t)
                                                    options:MTLResourceStorageModeShared]);
        }

        ftq_moe_gemm_desc d{};
        ftq_moe_gemm_desc_init(&d);
        d.flags = gemm_flags;
        d.n_tokens = nt;
        d.top_k = top_k;
        d.n_x_slots = n_x_slots;
        if ((gemm_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) {
            d.y_slot_stride_bytes = uint64_t(pr_max) * sizeof(float);
        }

        auto run_once = [&](double &out_us) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl->queue commandBuffer];
                for (uint32_t r = 0; r < n_reps; ++r) {
                    const ftq_status est = ftq_metal_encode_moe_gemm_f32(
                        impl->ctx, tbl, (__bridge void *)cb, &d,
                        (__bridge void *)rep_ids[r], 0, nullptr, 0,
                        (__bridge void *)buf_x, 0, (__bridge void *)buf_y, 0);
                    if (est != FTQ_OK) {
                        std::fprintf(stderr, "ftq_metal_encode_moe_gemm_f32 failed: %s\n", ftq_strerror(est));
                        std::exit(2);
                    }
                }
                const auto t0 = Clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                const auto t1 = Clock::now();
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    std::fprintf(stderr, "Metal CB failed\n");
                    std::exit(2);
                }
                out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
            }
        };

        double dummy = 0.0;
        for (uint32_t i = 0; i < warmup; ++i) {
            flush_gpu(0x200u + i);
            run_once(dummy);
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flush_gpu(0x2000u + i);
            run_once(samples[i]);
        }
        out[ti] = summarize_timings(samples);
    }

    ftq_metal_moe_table_destroy(tbl);
    return out;
}

} // namespace ftq_gguf_bench
