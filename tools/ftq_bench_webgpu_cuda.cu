// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_bench.hpp"
#include "ftq_bench_webgpu.hpp"
#include "ftq/ftq_cuda.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>

namespace {

using Clock = std::chrono::steady_clock;

struct CudaNativeImpl {
    int device = 0;
    ftq_cuda_ctx *ctx = nullptr;
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
};

template <typename LaunchOneFn>
bool run_cuda_timed(
    CudaNativeImpl *c, uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    bool measure_single_wall, LaunchOneFn &&launch_one,
    ftq_bench_wgpu::NativeStats &stats) {
    cudaSetDevice(c->device);
    {
        const ftq_status st = launch_one();
        if (st == FTQ_ERROR_UNSUPPORTED) {
            stats.supported = false;
            return true;
        }
        if (st != FTQ_OK) return false;
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
    }
    stats.supported = true;

    for (uint32_t i = 0; i < warmup; ++i) {
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (launch_one() != FTQ_OK) return false;
        }
        if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
    }

    std::vector<double> samples_gpu;
    samples_gpu.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        cudaEventRecord(c->ev_start, c->stream);
        for (uint32_t k = 0; k < batch_submit; ++k) {
            if (launch_one() != FTQ_OK) return false;
        }
        cudaEventRecord(c->ev_stop, c->stream);
        if (cudaEventSynchronize(c->ev_stop) != cudaSuccess) return false;
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, c->ev_start, c->ev_stop) != cudaSuccess) return false;
        samples_gpu.push_back((double(ms) * 1000.0) / double(batch_submit));
    }
    stats.gpu_us = ftq_bench::summarize_timings(samples_gpu).median_us;

    if (measure_single_wall) {
        std::vector<double> samples_wall;
        samples_wall.reserve(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            const auto t0 = Clock::now();
            if (launch_one() != FTQ_OK) return false;
            if (cudaStreamSynchronize(c->stream) != cudaSuccess) return false;
            const auto t1 = Clock::now();
            samples_wall.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        stats.single_wall_us = ftq_bench::summarize_timings(samples_wall).median_us;
    }
    return true;
}

} // namespace

namespace ftq_bench_wgpu {

bool native_init(int cuda_device, NativeRunner &out) {
    auto *c = new CudaNativeImpl();
    c->device = cuda_device;
    if (cudaSetDevice(cuda_device) != cudaSuccess) {
        delete c;
        return false;
    }
    if (ftq_cuda_create(cuda_device, &c->ctx) != FTQ_OK || !c->ctx) {
        delete c;
        return false;
    }
    cudaGetDeviceProperties(&c->prop, cuda_device);
    cudaStreamCreate(&c->stream);
    cudaEventCreate(&c->ev_start);
    cudaEventCreate(&c->ev_stop);
    out.impl = c;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "CUDA sm_%d%d", c->prop.major, c->prop.minor);
    out.backend_name = buf;
    out.device_name = ftq_cuda_device_name(c->ctx) ? ftq_cuda_device_name(c->ctx) : c->prop.name;
    return true;
}

void native_destroy(NativeRunner &r) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    if (c) {
        cudaSetDevice(c->device);
        if (c->ev_stop) cudaEventDestroy(c->ev_stop);
        if (c->ev_start) cudaEventDestroy(c->ev_start);
        if (c->stream) cudaStreamDestroy(c->stream);
        if (c->ctx) ftq_cuda_destroy(c->ctx);
        delete c;
    }
    r.impl = nullptr;
}

bool native_bench_gemv_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<float> &x,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_cuda_tensor *ct = nullptr;
    if (ftq_cuda_tensor_create(c->ctx, w, &ct) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x.size() * sizeof(float));
    cudaMalloc(&dy, rows * sizeof(float));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    bool ok = run_cuda_timed(c, batch_submit, warmup, iters, true, [&]() {
        return ftq_cuda_gemm_f32_device(c->ctx, ct, 1u, dx, 0, dy, 0, FTQ_GEMM_DEFAULT, c->stream);
    }, stats);

    if (ok && stats.supported) {
        out_y.resize(rows);
        cudaMemcpy(out_y.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_cuda_tensor_destroy(ct);
    return ok;
}

bool native_bench_gemv_f16(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<uint16_t> &x16,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<uint16_t> &out_y16, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_cuda_tensor *ct = nullptr;
    if (ftq_cuda_tensor_create(c->ctx, w, &ct) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    uint16_t *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x16.size() * sizeof(uint16_t));
    cudaMalloc(&dy, rows * sizeof(uint16_t));
    cudaMemcpy(dx, x16.data(), x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    bool ok = run_cuda_timed(c, batch_submit, warmup, iters, true, [&]() {
        return ftq_cuda_gemv_f16_device(c->ctx, ct, dx, dy, c->stream);
    }, stats);

    if (ok && stats.supported) {
        out_y16.resize(rows);
        cudaMemcpy(out_y16.data(), dy, rows * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_cuda_tensor_destroy(ct);
    return ok;
}

bool native_bench_gemm_f32(
    NativeRunner &r, const ftq_tensor *w, uint32_t batch,
    const std::vector<float> &x, uint32_t gemm_flags,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_y, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_cuda_tensor *ct = nullptr;
    if (ftq_cuda_tensor_create(c->ctx, w, &ct) != FTQ_OK) return false;

    const size_t rows = w->fmt.rows;
    float *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x.size() * sizeof(float));
    cudaMalloc(&dy, size_t(batch) * rows * sizeof(float));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    bool ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
        return ftq_cuda_gemm_f32_device(c->ctx, ct, batch, dx, 0, dy, 0, gemm_flags, c->stream);
    }, stats);

    if (ok && stats.supported) {
        out_y.resize(size_t(batch) * rows);
        cudaMemcpy(out_y.data(), dy, size_t(batch) * rows * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(dy);
    cudaFree(dx);
    ftq_cuda_tensor_destroy(ct);
    return ok;
}

bool native_bench_fwht_f32(
    NativeRunner &r, uint32_t batch, uint32_t width,
    const std::vector<float> &data_in, const std::vector<uint8_t> &signs, int pre_sign,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_data, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    float *dd = nullptr;
    uint8_t *ds = nullptr;
    cudaMalloc(&dd, data_in.size() * sizeof(float));
    cudaMemcpy(dd, data_in.data(), data_in.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (!signs.empty()) {
        cudaMalloc(&ds, signs.size());
        cudaMemcpy(ds, signs.data(), signs.size(), cudaMemcpyHostToDevice);
    }
    if (ftq_cuda_fwht128_batch_f32_device(dd, batch, width, ds, pre_sign, c->stream) != FTQ_OK) {
        if (ds) cudaFree(ds);
        cudaFree(dd);
        return false;
    }
    cudaStreamSynchronize(c->stream);
    out_data.resize(data_in.size());
    cudaMemcpy(out_data.data(), dd, data_in.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
        return ftq_cuda_fwht128_batch_f32_device(dd, batch, width, ds, pre_sign, c->stream);
    }, stats);

    if (ds) cudaFree(ds);
    cudaFree(dd);
    return ok;
}

bool native_bench_get_rows_f32(
    NativeRunner &r, const ftq_tensor *w,
    const std::vector<int32_t> &row_ids,
    uint32_t batch_submit, uint32_t warmup, uint32_t iters,
    std::vector<float> &out_dst, NativeStats &stats) {
    auto *c = static_cast<CudaNativeImpl *>(r.impl);
    cudaSetDevice(c->device);
    ftq_cuda_tensor *ct = nullptr;
    if (ftq_cuda_tensor_create(c->ctx, w, &ct) != FTQ_OK) return false;

    const uint32_t n_rows = uint32_t(row_ids.size());
    int32_t *did = nullptr;
    float *ddst = nullptr;
    cudaMalloc(&did, row_ids.size() * sizeof(int32_t));
    cudaMalloc(&ddst, size_t(n_rows) * w->fmt.cols * sizeof(float));
    cudaMemcpy(did, row_ids.data(), row_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    bool ok = run_cuda_timed(c, batch_submit, warmup, iters, false, [&]() {
        return ftq_cuda_get_rows_f32_device(c->ctx, ct, did, n_rows, ddst, 0, c->stream);
    }, stats);

    if (ok && stats.supported) {
        out_dst.resize(size_t(n_rows) * w->fmt.cols);
        cudaMemcpy(out_dst.data(), ddst, size_t(n_rows) * w->fmt.cols * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(ddst);
    cudaFree(did);
    ftq_cuda_tensor_destroy(ct);
    return ok;
}

} // namespace ftq_bench_wgpu
