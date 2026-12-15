// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "bench_rowtile_moe_vs_gguf.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef FTQ_BENCH_USE_CUDA
#include "ftq/ftq_cuda.h"
#include "ggml-cuda.h"
#include <cuda_runtime.h>
#elif defined(FTQ_BENCH_USE_METAL)
#include "ggml-metal.h"
#else
#error "Define FTQ_BENCH_USE_CUDA or FTQ_BENCH_USE_METAL"
#endif

#include <random>

namespace ftq_gguf_bench {

namespace {
using Clock = std::chrono::steady_clock;

template <typename T>
bool parse_csv_ints(const std::string &s, std::vector<T> &out) {
    out.clear();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) return false;
        char *end = nullptr;
        const unsigned long val = std::strtoul(item.c_str(), &end, 10);
        if (!end || *end != '\0' || val == 0ul) return false;
        out.push_back(static_cast<T>(val));
    }
    return !out.empty();
}

volatile uint64_t g_cpu_sink = 0u;

void flush_cpu_cache(std::vector<uint64_t> &buf) {
    if (buf.empty()) return;
    uint64_t acc = g_cpu_sink;
    for (size_t i = 0; i < buf.size(); i += 8u) {
        buf[i] += 1u;
        acc ^= buf[i];
    }
    g_cpu_sink = acc;
}

ggml_type gguf_fallback_type(ggml_type requested, uint32_t cols) {
    const ggml_type_traits *tr = ggml_get_type_traits(requested);
    if ((cols % uint32_t(tr->blck_size)) == 0u) return requested;
    switch (requested) {
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS: return GGML_TYPE_IQ4_NL;
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:  return GGML_TYPE_Q4_0;
        case GGML_TYPE_Q4_K:   return GGML_TYPE_Q5_0;
        case GGML_TYPE_Q5_K:   return GGML_TYPE_Q5_1;
        case GGML_TYPE_Q6_K:   return GGML_TYPE_Q8_0;
        default:               return requested;
    }
}

struct ReplicatedGgufSample {
    ggml_type eff_type = GGML_TYPE_F16;
    size_t row_bytes = 0;
    double bpw = 0.0;
    std::vector<uint8_t> sample_rows; // [n_sample, row_bytes]
    uint32_t n_sample = 0;
};

ReplicatedGgufSample make_replicated_gguf_sample(ggml_type req_type, uint32_t rows, uint32_t cols, uint32_t seed) {
    const ggml_type eff = gguf_fallback_type(req_type, cols);
    const ggml_type_traits *tr = ggml_get_type_traits(eff);
    if ((cols % uint32_t(tr->blck_size)) != 0u) {
        std::fprintf(stderr, "Shape (*,%u) incompatible with %s\n", cols, ggml_type_name(eff));
        std::exit(1);
    }
    ReplicatedGgufSample out;
    out.eff_type = eff;
    out.row_bytes = ggml_row_size(eff, cols);
    out.bpw = 8.0 * double(tr->type_size) / double(tr->blck_size);
    out.n_sample = std::min<uint32_t>(rows, 256u);
    out.sample_rows.resize(static_cast<size_t>(out.n_sample) * out.row_bytes);

    std::mt19937 rng(seed ^ uint32_t(eff) * 131u);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(float(cols)));
    std::vector<float> w_sample(static_cast<size_t>(out.n_sample) * cols);
    for (float &v : w_sample) v = nd(rng);

    std::vector<float> imatrix;
    const float *ima_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(eff)) {
        imatrix.assign(cols, 1.0f);
        ima_ptr = imatrix.data();
    }
    ggml_quantize_chunk(eff, w_sample.data(), out.sample_rows.data(), 0, out.n_sample, cols, ima_ptr);
    return out;
}

void upload_replicated_2d_table(ggml_tensor *t, const ReplicatedGgufSample &s, uint32_t total_rows) {
    const size_t chunk_bytes = s.sample_rows.size();
    for (uint32_t r0 = 0; r0 < total_rows; r0 += s.n_sample) {
        const uint32_t take = std::min<uint32_t>(s.n_sample, total_rows - r0);
        ggml_backend_tensor_set(t, s.sample_rows.data(), static_cast<size_t>(r0) * s.row_bytes,
                                static_cast<size_t>(take) * s.row_bytes);
        (void)chunk_bytes;
    }
}

void upload_replicated_3d_experts(ggml_tensor *t, const ReplicatedGgufSample &s, uint32_t expert_rows, uint32_t n_experts) {
    std::vector<uint8_t> one_expert(static_cast<size_t>(expert_rows) * s.row_bytes);
    for (uint32_t r0 = 0; r0 < expert_rows; r0 += s.n_sample) {
        const uint32_t take = std::min<uint32_t>(s.n_sample, expert_rows - r0);
        std::memcpy(one_expert.data() + static_cast<size_t>(r0) * s.row_bytes,
                    s.sample_rows.data(), static_cast<size_t>(take) * s.row_bytes);
    }
    const size_t exp_bytes = one_expert.size();
    for (uint32_t e = 0; e < n_experts; ++e) {
        ggml_backend_tensor_set(t, one_expert.data(), static_cast<size_t>(e) * exp_bytes, exp_bytes);
    }
}

bool backend_supports_get_rows(ggml_backend_t backend, ggml_type t, uint32_t cols) {
    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *w = ggml_new_tensor_2d(ctx, t, cols, 32);
    ggml_tensor *ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_tensor *out = ggml_get_rows(ctx, w, ids);
    const bool ok = ggml_backend_supports_op(backend, out);
    ggml_free(ctx);
    return ok;
}

bool backend_supports_mul_mat_id(ggml_backend_t backend, ggml_type t, uint32_t rows, uint32_t cols, uint32_t E, uint32_t top_k) {
    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *w = ggml_new_tensor_3d(ctx, t, cols, rows, E);
    ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, 1, 4);
    ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, 4);
    ggml_tensor *out = ggml_mul_mat_id(ctx, w, x, ids);
    const bool ok = ggml_backend_supports_op(backend, out);
    ggml_free(ctx);
    return ok;
}

} // namespace

#ifdef FTQ_BENCH_USE_CUDA
#define CUDA_OK_OR_FALSE(expr)                                                         \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                      \
            return false;                                                              \
        }                                                                              \
    } while (0)

#define CUDA_OK_OR_EXIT(expr)                                                          \
    do {                                                                               \
        cudaError_t _e = (expr);                                                       \
        if (_e != cudaSuccess) {                                                       \
            std::fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                      \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

struct FtqGpuRunner::Impl {
    int gpu = 0;
    ftq_cuda_ctx *ctx = nullptr;
    cudaStream_t stream = nullptr;
    void *d_flush = nullptr;
    size_t flush_bytes = 0;

    ~Impl() {
        if (d_flush) cudaFree(d_flush);
        if (stream) cudaStreamDestroy(stream);
        if (ctx) ftq_cuda_destroy(ctx);
    }
};

FtqGpuRunner::~FtqGpuRunner() {
    delete impl;
    impl = nullptr;
}

bool FtqGpuRunner::init(int gpu, uint32_t cold_mb) {
    impl = new Impl();
    impl->gpu = gpu;
    const ftq_status st = ftq_cuda_create(gpu, &impl->ctx);
    if (st != FTQ_OK || !impl->ctx) {
        std::fprintf(stderr, "ftq_cuda_create(%d) failed: %s\n", gpu, ftq_strerror(st));
        return false;
    }
    CUDA_OK_OR_FALSE(cudaSetDevice(gpu));
    CUDA_OK_OR_FALSE(cudaStreamCreate(&impl->stream));
    if (cold_mb > 0u) {
        impl->flush_bytes = static_cast<size_t>(cold_mb) * 1024u * 1024u;
        CUDA_OK_OR_FALSE(cudaMalloc(&impl->d_flush, impl->flush_bytes));
    }
    return true;
}

void FtqGpuRunner::flush_gpu(uint32_t seed) {
    if (!impl || !impl->d_flush || impl->flush_bytes == 0u) return;
    CUDA_OK_OR_EXIT(cudaSetDevice(impl->gpu));
    CUDA_OK_OR_EXIT(cudaMemsetAsync(impl->d_flush, int(seed & 0xFFu), impl->flush_bytes, impl->stream));
    CUDA_OK_OR_EXIT(cudaStreamSynchronize(impl->stream));
}

std::vector<TimingStats> FtqGpuRunner::bench_get_rows(
    const ftq_tensor &t,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_batch_rep,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> out(batches.size());
    CUDA_OK_OR_EXIT(cudaSetDevice(impl->gpu));
    ftq_cuda_tensor *w = nullptr;
    ftq_status st = ftq_cuda_tensor_create(impl->ctx, &t, &w);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_cuda_tensor_create failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    const uint32_t max_b = *std::max_element(batches.begin(), batches.end());
    float *d_dst = nullptr;
    CUDA_OK_OR_EXIT(cudaMalloc(&d_dst, static_cast<size_t>(max_b) * t.fmt.cols * sizeof(float)));

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t n_rows = batches[bi];
        const auto &reps = ids_per_batch_rep[bi];
        const uint32_t n_reps = uint32_t(reps.size());
        std::vector<int32_t *> d_ids(n_reps, nullptr);
        for (uint32_t r = 0; r < n_reps; ++r) {
            CUDA_OK_OR_EXIT(cudaMalloc(&d_ids[r], reps[r].size() * sizeof(int32_t)));
            CUDA_OK_OR_EXIT(cudaMemcpy(d_ids[r], reps[r].data(), reps[r].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        auto run_once = [&](double &out_us) {
            const auto t0 = Clock::now();
            for (uint32_t r = 0; r < n_reps; ++r) {
                const ftq_status est = ftq_cuda_get_rows_f32_device(
                    impl->ctx, w, d_ids[r], n_rows, d_dst, 0, impl->stream);
                if (est != FTQ_OK) {
                    std::fprintf(stderr, "ftq_cuda_get_rows_f32_device failed: %s\n", ftq_strerror(est));
                    std::exit(2);
                }
            }
            CUDA_OK_OR_EXIT(cudaStreamSynchronize(impl->stream));
            const auto t1 = Clock::now();
            out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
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
        for (int32_t *p : d_ids) cudaFree(p);
    }
    cudaFree(d_dst);
    ftq_cuda_tensor_destroy(w);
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
    std::vector<TimingStats> out(tokens.size());
    CUDA_OK_OR_EXIT(cudaSetDevice(impl->gpu));
    uint8_t *d_blobs = nullptr;
    CUDA_OK_OR_EXIT(cudaMalloc(&d_blobs, pack.blobs.size()));
    CUDA_OK_OR_EXIT(cudaMemcpy(d_blobs, pack.blobs.data(), pack.blobs.size(), cudaMemcpyHostToDevice));

    ftq_cuda_moe_table *tbl = nullptr;
    ftq_status st = ftq_cuda_moe_table_from_device_blobs(
        impl->ctx, n_slots, pack.headers64.data(), d_blobs, 0, &tbl);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_cuda_moe_table_from_device_blobs failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    if ((ftq_cuda_moe_table_has_shared_rot_in(tbl) != 0) != expect_shared_in ||
        (ftq_cuda_moe_table_has_shared_rot_out(tbl) != 0) != expect_shared_out) {
        std::fprintf(stderr, "CUDA shared_rot assertion failed\n");
        std::exit(2);
    }

    const uint32_t pr_max = pack.pr_max ? pack.pr_max : rows;
    const uint32_t max_tok = *std::max_element(tokens.begin(), tokens.end());
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_OK_OR_EXIT(cudaMalloc(&d_x, x_host.size() * sizeof(float)));
    CUDA_OK_OR_EXIT(cudaMemcpy(d_x, x_host.data(), x_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    const size_t y_bytes = static_cast<size_t>(max_tok) * top_k * std::max(rows, pr_max) * sizeof(float);
    CUDA_OK_OR_EXIT(cudaMalloc(&d_y, y_bytes));

    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const uint32_t nt = tokens[ti];
        const auto &reps = ids_per_tok_rep[ti];
        const uint32_t n_reps = uint32_t(reps.size());
        std::vector<int32_t *> d_ids(n_reps, nullptr);
        for (uint32_t r = 0; r < n_reps; ++r) {
            CUDA_OK_OR_EXIT(cudaMalloc(&d_ids[r], reps[r].size() * sizeof(int32_t)));
            CUDA_OK_OR_EXIT(cudaMemcpy(d_ids[r], reps[r].data(), reps[r].size() * sizeof(int32_t), cudaMemcpyHostToDevice));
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
            const auto t0 = Clock::now();
            for (uint32_t r = 0; r < n_reps; ++r) {
                const ftq_status est = ftq_cuda_moe_gemm_f32_device(
                    impl->ctx, tbl, &d, d_ids[r], nullptr, d_x, d_y, impl->stream);
                if (est != FTQ_OK) {
                    std::fprintf(stderr, "ftq_cuda_moe_gemm_f32_device failed: %s\n", ftq_strerror(est));
                    std::exit(2);
                }
            }
            CUDA_OK_OR_EXIT(cudaStreamSynchronize(impl->stream));
            const auto t1 = Clock::now();
            out_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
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
        for (int32_t *p : d_ids) cudaFree(p);
    }

    cudaFree(d_y);
    cudaFree(d_x);
    ftq_cuda_moe_table_destroy(tbl);
    cudaFree(d_blobs);
    return out;
}
#endif // FTQ_BENCH_USE_CUDA

namespace {

std::vector<TimingStats> bench_ggml_get_rows_gpu(
    ggml_backend_t backend,
    FtqGpuRunner &flusher,
    ggml_type req_type,
    uint32_t vocab,
    uint32_t dim,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_batch_rep,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(batches.size());
    const auto sample = make_replicated_gguf_sample(req_type, vocab, dim, 0x7777u);
    if (!backend_supports_get_rows(backend, sample.eff_type, dim)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
            s.bpw = sample.bpw;
        }
        return res;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
    ggml_init_params ip_w{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context *ctx_w = ggml_init(ip_w);
    ggml_tensor *w = ggml_new_tensor_2d(ctx_w, sample.eff_type, dim, vocab);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (!buf_w) {
        std::fprintf(stderr, "GGML GPU table alloc failed\n");
        std::exit(1);
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    upload_replicated_2d_table(w, sample, vocab);

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t n_rows = batches[bi];
        const auto &reps = ids_per_batch_rep[bi];
        const uint32_t n_reps = uint32_t(reps.size());

        const size_t n_c_tensors = size_t(n_reps) * 4u + 8u;
        ggml_init_params ip_c{ggml_tensor_overhead() * n_c_tensors + ggml_graph_overhead_custom(n_c_tensors, false), nullptr, true};
        ggml_context *ctx_c = ggml_init(ip_c);
        ggml_cgraph *gf = ggml_new_graph_custom(ctx_c, n_c_tensors, false);
        std::vector<ggml_tensor *> t_ids(n_reps);
        for (uint32_t r = 0; r < n_reps; ++r) {
            t_ids[r] = ggml_new_tensor_1d(ctx_c, GGML_TYPE_I32, n_rows);
            ggml_tensor *y = ggml_get_rows(ctx_c, w, t_ids[r]);
            ggml_build_forward_expand(gf, y);
        }
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, backend);
        if (!buf_c) {
            std::fprintf(stderr, "GGML GPU compute alloc failed\n");
            std::exit(1);
        }
        for (uint32_t r = 0; r < n_reps; ++r) {
            ggml_backend_tensor_set(t_ids[r], reps[r].data(), 0, reps[r].size() * sizeof(int32_t));
        }

        for (uint32_t i = 0; i < warmup; ++i) {
            flusher.flush_gpu(0x300u + i);
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_backend_graph_compute(get_rows) failed\n");
                std::exit(1);
            }
            ggml_backend_synchronize(backend);
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flusher.flush_gpu(0x3000u + i);
            const auto t0 = Clock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_backend_graph_compute(get_rows) failed\n");
                std::exit(1);
            }
            ggml_backend_synchronize(backend);
            const auto t1 = Clock::now();
            samples[i] = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
        }
        res[bi] = summarize_timings(samples, table_bytes, sample.bpw);

        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

std::vector<TimingStats> bench_ggml_get_rows_cpu(
    ggml_backend_t cpu_be,
    std::vector<uint64_t> &cpu_flush_buf,
    ggml_type req_type,
    uint32_t vocab,
    uint32_t dim,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<int32_t>> &ids_per_batch,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(batches.size());
    const auto sample = make_replicated_gguf_sample(req_type, vocab, dim, 0x7777u);
    if (!backend_supports_get_rows(cpu_be, sample.eff_type, dim)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
            s.bpw = sample.bpw;
        }
        return res;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
    ggml_init_params ip_w{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context *ctx_w = ggml_init(ip_w);
    ggml_tensor *w = ggml_new_tensor_2d(ctx_w, sample.eff_type, dim, vocab);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, cpu_be);
    if (!buf_w) {
        std::fprintf(stderr, "GGML CPU table alloc failed\n");
        std::exit(1);
    }
    upload_replicated_2d_table(w, sample, vocab);

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t n_rows = batches[bi];
        const auto &ids = ids_per_batch[bi];
        ggml_init_params ip_c{ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(8, false), nullptr, true};
        ggml_context *ctx_c = ggml_init(ip_c);
        ggml_cgraph *gf = ggml_new_graph_custom(ctx_c, 8, false);
        ggml_tensor *t_ids = ggml_new_tensor_1d(ctx_c, GGML_TYPE_I32, n_rows);
        ggml_tensor *y = ggml_get_rows(ctx_c, w, t_ids);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu_be);
        ggml_backend_tensor_set(t_ids, ids.data(), 0, ids.size() * sizeof(int32_t));

        for (uint32_t i = 0; i < warmup; ++i) {
            flush_cpu_cache(cpu_flush_buf);
            if (ggml_backend_graph_compute(cpu_be, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "CPU ggml_backend_graph_compute(get_rows) failed\n");
                std::exit(1);
            }
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flush_cpu_cache(cpu_flush_buf);
            const auto t0 = Clock::now();
            if (ggml_backend_graph_compute(cpu_be, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "CPU ggml_backend_graph_compute(get_rows) failed\n");
                std::exit(1);
            }
            const auto t1 = Clock::now();
            samples[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        res[bi] = summarize_timings(samples, table_bytes, sample.bpw);
        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

std::vector<TimingStats> bench_ftq_get_rows_cpu(
    std::vector<uint64_t> &cpu_flush_buf,
    const ftq_tensor &t,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<int32_t>> &ids_per_batch,
    const ftq_exec *exec_ptr,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(batches.size());
    const uint32_t max_b = *std::max_element(batches.begin(), batches.end());
    std::vector<float> dst(static_cast<size_t>(max_b) * t.fmt.cols, 0.0f);
    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const uint32_t n_rows = batches[bi];
        const int32_t *ids = ids_per_batch[bi].data();
        for (uint32_t i = 0; i < warmup; ++i) {
            flush_cpu_cache(cpu_flush_buf);
            if (ftq_get_rows_f32(&t, ids, n_rows, dst.data(), 0, exec_ptr) != FTQ_OK) {
                std::fprintf(stderr, "CPU ftq_get_rows_f32 failed\n");
                std::exit(2);
            }
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flush_cpu_cache(cpu_flush_buf);
            const auto t0 = Clock::now();
            if (ftq_get_rows_f32(&t, ids, n_rows, dst.data(), 0, exec_ptr) != FTQ_OK) {
                std::fprintf(stderr, "CPU ftq_get_rows_f32 failed\n");
                std::exit(2);
            }
            const auto t1 = Clock::now();
            samples[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        res[bi] = summarize_timings(samples);
    }
    return res;
}

std::vector<TimingStats> bench_ggml_moe_gpu(
    ggml_backend_t backend,
    FtqGpuRunner &flusher,
    ggml_type req_type,
    uint32_t experts,
    uint32_t rows,
    uint32_t cols,
    uint32_t n_x_slots,
    uint32_t top_k,
    const std::vector<uint32_t> &tokens,
    const std::vector<float> &x_host,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_tok_rep,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(tokens.size());
    const auto sample = make_replicated_gguf_sample(req_type, rows, cols, 0x8888u);
    if (!backend_supports_mul_mat_id(backend, sample.eff_type, rows, cols, experts, top_k)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = static_cast<uint64_t>(experts) * rows * sample.row_bytes;
            s.bpw = sample.bpw;
        }
        return res;
    }

    const uint64_t moe_bytes = static_cast<uint64_t>(experts) * rows * sample.row_bytes;
    ggml_init_params ip_w{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context *ctx_w = ggml_init(ip_w);
    ggml_tensor *w = ggml_new_tensor_3d(ctx_w, sample.eff_type, cols, rows, experts);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (!buf_w) {
        std::fprintf(stderr, "GGML GPU MoE weight alloc failed\n");
        std::exit(1);
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    upload_replicated_3d_experts(w, sample, rows, experts);

    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const uint32_t nt = tokens[ti];
        const auto &reps = ids_per_tok_rep[ti];
        const uint32_t n_reps = uint32_t(reps.size());
        const size_t n_c_tensors = size_t(n_reps) * 4u + 8u;
        ggml_init_params ip_c{ggml_tensor_overhead() * n_c_tensors + ggml_graph_overhead_custom(n_c_tensors, false), nullptr, true};
        ggml_context *ctx_c = ggml_init(ip_c);
        ggml_cgraph *gf = ggml_new_graph_custom(ctx_c, n_c_tensors, false);

        ggml_tensor *tx = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, cols, n_x_slots, nt);
        std::vector<ggml_tensor *> tids(n_reps);
        for (uint32_t r = 0; r < n_reps; ++r) {
            tids[r] = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, top_k, nt);
            ggml_tensor *y = ggml_mul_mat_id(ctx_c, w, tx, tids[r]);
            ggml_build_forward_expand(gf, y);
        }
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, backend);
        if (!buf_c) {
            std::fprintf(stderr, "GGML GPU MoE compute alloc failed\n");
            std::exit(1);
        }
        ggml_backend_tensor_set(tx, x_host.data(), 0, static_cast<size_t>(nt) * n_x_slots * cols * sizeof(float));
        for (uint32_t r = 0; r < n_reps; ++r) {
            ggml_backend_tensor_set(tids[r], reps[r].data(), 0, reps[r].size() * sizeof(int32_t));
        }

        for (uint32_t i = 0; i < warmup; ++i) {
            flusher.flush_gpu(0x400u + i);
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_backend_graph_compute(mul_mat_id) failed\n");
                std::exit(1);
            }
            ggml_backend_synchronize(backend);
        }
        std::vector<double> samples(iters);
        for (uint32_t i = 0; i < iters; ++i) {
            flusher.flush_gpu(0x4000u + i);
            const auto t0 = Clock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_backend_graph_compute(mul_mat_id) failed\n");
                std::exit(1);
            }
            ggml_backend_synchronize(backend);
            const auto t1 = Clock::now();
            samples[i] = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n_reps);
        }
        res[ti] = summarize_timings(samples, moe_bytes, sample.bpw);

        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

} // namespace

void print_usage(const char *prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --suite    all | row-tile | moe-rot  (default: all)\n"
        "  --preset   qwen4 | ngram | small     (default: qwen4)\n"
        "  --vocab    N                         (override embedding vocab)\n"
        "  --dim      N                         (override embedding dim)\n"
        "  --batches  b1,b2,...                 (default: 1,8,32,128,512,2048)\n"
        "  --experts  N                         (MoE slot count, default: 64)\n"
        "  --topk     N                         (MoE top_k, default: 8)\n"
        "  --rows     N                         (MoE input-rot rows, default: 1024)\n"
        "  --cols     N                         (MoE input-rot cols, default: 2048)\n"
        "  --tokens   t1,t2,...                 (default: 1,4,16,64,256)\n"
        "  --mode     w8a8 | fp16 | f32         (FTQ MoE mode, default: w8a8)\n"
        "  --threads  N                         (CPU threads, default: 4)\n"
        "  --warmup   N                         (default: 3)\n"
        "  --iters    N                         (default: 10)\n"
        "  --cold-mb  N                         (GPU cache flush MB, default: 256)\n"
        "  --gpu      ID                        (CUDA GPU id, default: 0)\n"
        "  --skip-cpu                           (skip CPU ggml_get_rows vs FTQ comparison)\n",
        prog);
}

void run_row_tile_suite(
    ggml_backend_t gpu_be, ggml_backend_t cpu_be, FtqGpuRunner &ftq_gpu,
    const char *gpu_desc, const BenchConfig &cfg) {
    std::vector<std::vector<std::vector<int32_t>>> ids_gpu(cfg.batches.size());
    std::vector<std::vector<int32_t>> ids_cpu(cfg.batches.size());
    for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
        const uint32_t n_rows = cfg.batches[bi];
        const uint32_t reps = get_rows_reps(n_rows);
        ids_gpu[bi].resize(reps);
        for (uint32_t r = 0; r < reps; ++r) {
            ids_gpu[bi][r] = make_row_ids(cfg.vocab, n_rows, 0xCAFE0000ULL + bi * 1000u + r);
        }
        ids_cpu[bi] = ids_gpu[bi][0];
    }

    const uint32_t cpu_flush_mb = std::min<uint32_t>(cfg.cold_mb, 128u);
    std::vector<uint64_t> cpu_flush_buf((static_cast<size_t>(cpu_flush_mb) * 1024u * 1024u) / sizeof(uint64_t), 0x55AA55AAULL);
    ftq_pool *pool = nullptr;
    ftq_exec exec_mt{};
    if (!cfg.skip_cpu && cfg.threads > 1u) {
        if (ftq_pool_create(cfg.threads, &pool) != FTQ_OK) {
            std::fprintf(stderr, "ftq_pool_create failed\n");
            std::exit(1);
        }
        exec_mt.pfor = ftq_pool_parallel_for;
        exec_mt.pfor_ctx = pool;
        exec_mt.n_workers = cfg.threads;
    }

    std::printf("\n================================================================================\n");
    std::printf("[Row-Tile vs GGUF get_rows] GPU=\"%s\" vocab=%u dim=%u cold=%uMB iters=%u\n",
                gpu_desc, cfg.vocab, cfg.dim, cfg.cold_mb, cfg.iters);

    const std::vector<TimingStats> f16_gpu = bench_ggml_get_rows_gpu(
        gpu_be, ftq_gpu, GGML_TYPE_F16, cfg.vocab, cfg.dim, cfg.batches, ids_gpu, cfg.warmup, cfg.iters);
    std::vector<TimingStats> f16_cpu;
    if (!cfg.skip_cpu) {
        f16_cpu = bench_ggml_get_rows_cpu(
            cpu_be, cpu_flush_buf, GGML_TYPE_F16, cfg.vocab, cfg.dim, cfg.batches, ids_cpu, cfg.warmup, cfg.iters);
    }

    for (const GgufFtqPair &pair : kRowTilePairs) {
        if (pair.ftq_rate_q3 == 0) {
            std::printf("\n--- Baseline: GGUF F16 (16.000 bpw, %.2f MiB) ---\n", payload_mib(f16_gpu[0].bytes));
            std::printf("  %7s | %12s | %12s\n", "n_rows", "GPU F16(us)", "CPU F16(us)");
            for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
                if (cfg.skip_cpu) {
                    std::printf("  %7u | %12.2f | %12s\n", cfg.batches[bi], f16_gpu[bi].min_us, "skipped");
                } else {
                    std::printf("  %7u | %12.2f | %12.2f\n", cfg.batches[bi], f16_gpu[bi].min_us, f16_cpu[bi].min_us);
                }
            }
            continue;
        }

        const auto g_gpu = bench_ggml_get_rows_gpu(
            gpu_be, ftq_gpu, pair.gguf_type, cfg.vocab, cfg.dim, cfg.batches, ids_gpu, cfg.warmup, cfg.iters);

        auto t16 = make_synth_ftq_tensor(cfg.vocab, cfg.dim, pair.ftq_rate_q3, 0u, 0x1000u + pair.ftq_rate_q3, 0u, 0u);
        auto trt = make_synth_ftq_tensor(cfg.vocab, cfg.dim, pair.ftq_rate_q3, FTQ_FLAG_ROW_TILE, 0x2000u + pair.ftq_rate_q3, 0u, 0u);
        const auto f16x16_gpu = ftq_gpu.bench_get_rows(t16.view, cfg.batches, ids_gpu, cfg.warmup, cfg.iters);
        const auto frt_gpu = ftq_gpu.bench_get_rows(trt.view, cfg.batches, ids_gpu, cfg.warmup, cfg.iters);

        const uint64_t brt = trt.payload.size() + trt.scales_f16.size() * 2u;
        const double f_bpw = 8.0 * double(brt) / (double(cfg.vocab) * cfg.dim);
        std::printf("\n--- Pair: GGUF %s (%.2f bpw, %.2f MiB) vs FTQ q3=%u (%.3f bpw, %.2f MiB) ---\n",
                    upper_gguf_name(pair.gguf_type).c_str(), g_gpu[0].bpw, payload_mib(g_gpu[0].bytes),
                    pair.ftq_rate_q3, f_bpw, payload_mib(brt));

        std::printf("  [GPU]\n");
        std::printf("  %7s | %11s | %11s | %11s | %11s | %11s\n",
                    "n_rows", "GGUF(us)", "FTQ16x16", "FTQ-RowT", "RT vs GGUF", "RT vs 16x16");
        for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
            const double rt_us = frt_gpu[bi].min_us;
            const double x16_us = f16x16_gpu[bi].min_us;
            if (g_gpu[bi].supported) {
                std::printf("  %7u | %11.2f | %11.2f | %11.2f | %10.2fx | %10.2fx\n",
                            cfg.batches[bi], g_gpu[bi].min_us, x16_us, rt_us,
                            g_gpu[bi].min_us / std::max(1e-6, rt_us),
                            x16_us / std::max(1e-6, rt_us));
            } else {
                std::printf("  %7u | %11s | %11.2f | %11.2f | %11s | %10.2fx\n",
                            cfg.batches[bi], "N/A", x16_us, rt_us, "N/A",
                            x16_us / std::max(1e-6, rt_us));
            }
        }

        if (!cfg.skip_cpu) {
            const auto g_cpu = bench_ggml_get_rows_cpu(
                cpu_be, cpu_flush_buf, pair.gguf_type, cfg.vocab, cfg.dim, cfg.batches, ids_cpu, cfg.warmup, cfg.iters);
            const ftq_exec *ex = (cfg.threads > 1u) ? &exec_mt : nullptr;
            const auto f16x16_cpu = bench_ftq_get_rows_cpu(cpu_flush_buf, t16.view, cfg.batches, ids_cpu, ex, cfg.warmup, cfg.iters);
            const auto frt_cpu = bench_ftq_get_rows_cpu(cpu_flush_buf, trt.view, cfg.batches, ids_cpu, ex, cfg.warmup, cfg.iters);

            std::printf("  [CPU threads=%u]\n", cfg.threads);
            std::printf("  %7s | %11s | %11s | %11s | %11s | %11s\n",
                        "n_rows", "GGUF(us)", "FTQ16x16", "FTQ-RowT", "RT vs GGUF", "RT vs 16x16");
            for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
                const double rt_us = frt_cpu[bi].min_us;
                const double x16_us = f16x16_cpu[bi].min_us;
                if (g_cpu[bi].supported) {
                    std::printf("  %7u | %11.2f | %11.2f | %11.2f | %10.2fx | %10.2fx\n",
                                cfg.batches[bi], g_cpu[bi].min_us, x16_us, rt_us,
                                g_cpu[bi].min_us / std::max(1e-6, rt_us),
                                x16_us / std::max(1e-6, rt_us));
                } else {
                    std::printf("  %7u | %11s | %11.2f | %11.2f | %11s | %10.2fx\n",
                                cfg.batches[bi], "N/A", x16_us, rt_us, "N/A",
                                x16_us / std::max(1e-6, rt_us));
                }
            }
        }
    }

    if (pool) ftq_pool_destroy(pool);
}

void run_moe_suite(
    ggml_backend_t gpu_be, FtqGpuRunner &ftq_gpu,
    const char *gpu_desc, const BenchConfig &cfg) {
    const uint32_t max_tok = *std::max_element(cfg.tokens.begin(), cfg.tokens.end());
    const uint32_t gemm_flags = gemm_flags_for_mode(cfg.mode);

    auto run_subsuite = [&](const char *title, uint32_t rows, uint32_t cols, uint32_t n_x_slots, bool is_out_side) {
        std::printf("\n================================================================================\n");
        std::printf("[MoE %s vs GGUF mul_mat_id] GPU=\"%s\" E=%u top_k=%u shape=[%u,%u] n_x_slots=%u mode=%s cold=%uMB iters=%u\n",
                    title, gpu_desc, cfg.experts, cfg.top_k, rows, cols,
                    n_x_slots, mode_name(cfg.mode), cfg.cold_mb, cfg.iters);

        const auto x_host = make_f32_vec(static_cast<size_t>(max_tok) * n_x_slots * cols, is_out_side ? 0xBEEF2u : 0xBEEF1u);
        std::vector<std::vector<std::vector<int32_t>>> ids_gpu(cfg.tokens.size());
        for (size_t ti = 0; ti < cfg.tokens.size(); ++ti) {
            const uint32_t nt = cfg.tokens[ti];
            const uint32_t reps = moe_reps(nt);
            ids_gpu[ti].resize(reps);
            for (uint32_t r = 0; r < reps; ++r) {
                ids_gpu[ti][r] = make_moe_ids(nt, cfg.top_k, cfg.experts, 0xFACE0000ULL + ti * 1000u + r);
            }
        }

        const uint32_t rot_flag = is_out_side ? FTQ_FLAG_ROT_OUT_128 : FTQ_FLAG_ROT_IN_128;
        const uint32_t share_flags = gemm_flags | (is_out_side ? FTQ_MOE_KEEP_ROT_OUT : 0u);

        for (const GgufFtqPair &pair : kMoePairs) {
            const auto g_res = bench_ggml_moe_gpu(
                gpu_be, ftq_gpu, pair.gguf_type, cfg.experts, rows, cols,
                n_x_slots, cfg.top_k, cfg.tokens, x_host, ids_gpu, cfg.warmup, cfg.iters);

            const auto pk_unrot = build_moe_blob_pack(cfg.experts, rows, cols, pair.ftq_rate_q3, 0u, false, 0x3000u + pair.ftq_rate_q3);
            const auto pk_per   = build_moe_blob_pack(cfg.experts, rows, cols, pair.ftq_rate_q3, rot_flag, false, 0x4000u + pair.ftq_rate_q3);
            const auto pk_share = build_moe_blob_pack(cfg.experts, rows, cols, pair.ftq_rate_q3, rot_flag, true,  0x5000u + pair.ftq_rate_q3);

            const auto r_unrot = ftq_gpu.bench_moe_gemm(
                cfg.experts, pk_unrot, rows, cols, n_x_slots, cfg.top_k, cfg.tokens,
                gemm_flags, false, false, x_host, ids_gpu, cfg.warmup, cfg.iters);
            const auto r_per = ftq_gpu.bench_moe_gemm(
                cfg.experts, pk_per, rows, cols, n_x_slots, cfg.top_k, cfg.tokens,
                gemm_flags, false, false, x_host, ids_gpu, cfg.warmup, cfg.iters);
            const auto r_share = ftq_gpu.bench_moe_gemm(
                cfg.experts, pk_share, rows, cols, n_x_slots, cfg.top_k, cfg.tokens,
                share_flags, !is_out_side, is_out_side, x_host, ids_gpu, cfg.warmup, cfg.iters);

            const double f_bpw = 8.0 * double(pk_unrot.blobs.size()) / (double(cfg.experts) * rows * cols);
            std::printf("\n--- Pair: GGUF %s (%.2f bpw, %.2f MiB) vs FTQ q3=%u (%.3f bpw, %.2f MiB) ---\n",
                        upper_gguf_name(pair.gguf_type).c_str(), g_res[0].bpw, payload_mib(g_res[0].bytes),
                        pair.ftq_rate_q3, f_bpw, payload_mib(pk_share.blobs.size()));
            std::printf("  %6s | %10s | %10s | %10s | %10s | %11s | %11s\n",
                        "tokens", "GGUF(us)", "FTQ-unrot", "FTQ-perExp",
                        is_out_side ? "FTQ-keepRO" : "FTQ-shared",
                        "opt vs GGUF", "opt vs perE");
            for (size_t ti = 0; ti < cfg.tokens.size(); ++ti) {
                const double opt_us = r_share[ti].min_us;
                const double per_us = r_per[ti].min_us;
                if (g_res[ti].supported) {
                    std::printf("  %6u | %10.2f | %10.2f | %10.2f | %10.2f | %10.2fx | %10.2fx\n",
                                cfg.tokens[ti], g_res[ti].min_us, r_unrot[ti].min_us, per_us, opt_us,
                                g_res[ti].min_us / std::max(1e-6, opt_us),
                                per_us / std::max(1e-6, opt_us));
                } else {
                    std::printf("  %6u | %10s | %10.2f | %10.2f | %10.2f | %11s | %10.2fx\n",
                                cfg.tokens[ti], "N/A", r_unrot[ti].min_us, per_us, opt_us,
                                "N/A", per_us / std::max(1e-6, opt_us));
                }
            }
        }
    };

    run_subsuite("Shared ROT_IN (gate/up-like)", cfg.moe_rows, cfg.moe_cols, 1u, false);
    const uint32_t out_r = cfg.custom_moe_shape ? cfg.moe_rows : cfg.moe_cols;
    const uint32_t out_c = cfg.custom_moe_shape ? cfg.moe_cols : cfg.moe_rows;
    run_subsuite("Shared ROT_OUT + KEEP_ROT_OUT (down-like)", out_r, out_c, cfg.top_k, true);
}

} // namespace ftq_gguf_bench

int main(int argc, char **argv) {
    ftq_gguf_bench::BenchConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_val = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            ftq_gguf_bench::print_usage(argv[0]);
            return 0;
        } else if (a == "--suite") {
            const std::string v = need_val("--suite");
            if (v == "all") cfg.suite = ftq_gguf_bench::SuiteKind::All;
            else if (v == "row-tile") cfg.suite = ftq_gguf_bench::SuiteKind::RowTile;
            else if (v == "moe-rot") cfg.suite = ftq_gguf_bench::SuiteKind::MoeRot;
            else { std::fprintf(stderr, "Invalid --suite: %s\n", v.c_str()); return 1; }
        } else if (a == "--preset") {
            const std::string v = need_val("--preset");
            if (v == "qwen4") {
                cfg.vocab = 151936u; cfg.dim = 2048u;
                cfg.experts = 64u; cfg.top_k = 8u; cfg.moe_rows = 1024u; cfg.moe_cols = 2048u;
            } else if (v == "ngram") {
                cfg.vocab = 262144u; cfg.dim = 512u;
                cfg.experts = 64u; cfg.top_k = 8u; cfg.moe_rows = 1024u; cfg.moe_cols = 2048u;
            } else if (v == "small") {
                cfg.vocab = 32768u; cfg.dim = 1024u;
                cfg.experts = 16u; cfg.top_k = 4u; cfg.moe_rows = 512u; cfg.moe_cols = 1024u;
            } else {
                std::fprintf(stderr, "Invalid --preset: %s\n", v.c_str()); return 1;
            }
        } else if (a == "--vocab") {
            cfg.vocab = uint32_t(std::strtoul(need_val("--vocab").c_str(), nullptr, 10));
        } else if (a == "--dim") {
            cfg.dim = uint32_t(std::strtoul(need_val("--dim").c_str(), nullptr, 10));
        } else if (a == "--batches") {
            if (!ftq_gguf_bench::parse_csv_ints(need_val("--batches"), cfg.batches)) {
                std::fprintf(stderr, "Invalid --batches\n"); return 1;
            }
        } else if (a == "--experts") {
            cfg.experts = uint32_t(std::strtoul(need_val("--experts").c_str(), nullptr, 10));
        } else if (a == "--topk") {
            cfg.top_k = uint32_t(std::strtoul(need_val("--topk").c_str(), nullptr, 10));
        } else if (a == "--rows") {
            cfg.moe_rows = uint32_t(std::strtoul(need_val("--rows").c_str(), nullptr, 10));
            cfg.custom_moe_shape = true;
        } else if (a == "--cols") {
            cfg.moe_cols = uint32_t(std::strtoul(need_val("--cols").c_str(), nullptr, 10));
            cfg.custom_moe_shape = true;
        } else if (a == "--tokens") {
            if (!ftq_gguf_bench::parse_csv_ints(need_val("--tokens"), cfg.tokens)) {
                std::fprintf(stderr, "Invalid --tokens\n"); return 1;
            }
        } else if (a == "--mode") {
            const std::string v = need_val("--mode");
            if (v == "w8a8") cfg.mode = ftq_gguf_bench::GemmMode::W8A8;
            else if (v == "fp16") cfg.mode = ftq_gguf_bench::GemmMode::Fp16;
            else if (v == "f32") cfg.mode = ftq_gguf_bench::GemmMode::F32;
            else { std::fprintf(stderr, "Invalid --mode: %s\n", v.c_str()); return 1; }
        } else if (a == "--threads") {
            cfg.threads = std::max<uint32_t>(1u, uint32_t(std::strtoul(need_val("--threads").c_str(), nullptr, 10)));
        } else if (a == "--warmup") {
            cfg.warmup = uint32_t(std::strtoul(need_val("--warmup").c_str(), nullptr, 10));
        } else if (a == "--iters") {
            cfg.iters = std::max<uint32_t>(1u, uint32_t(std::strtoul(need_val("--iters").c_str(), nullptr, 10)));
        } else if (a == "--cold-mb") {
            cfg.cold_mb = uint32_t(std::strtoul(need_val("--cold-mb").c_str(), nullptr, 10));
        } else if (a == "--gpu") {
            cfg.gpu = std::atoi(need_val("--gpu").c_str());
        } else if (a == "--skip-cpu") {
            cfg.skip_cpu = true;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            ftq_gguf_bench::print_usage(argv[0]);
            return 1;
        }
    }

    ggml_cpu_init();
#ifdef FTQ_BENCH_USE_CUDA
    ggml_backend_t gpu_be = ggml_backend_cuda_init(cfg.gpu);
    if (!gpu_be) {
        std::fprintf(stderr, "Failed to initialize ggml CUDA backend %d\n", cfg.gpu);
        return 1;
    }
    char gpu_desc[256] = {};
    ggml_backend_cuda_get_device_description(cfg.gpu, gpu_desc, sizeof(gpu_desc));
#else
    ggml_backend_t gpu_be = ggml_backend_metal_init();
    if (!gpu_be) {
        std::fprintf(stderr, "Failed to initialize ggml Metal backend\n");
        return 1;
    }
    char gpu_desc[256] = {};
    if (ggml_backend_dev_t dev = ggml_backend_get_device(gpu_be)) {
        const char *d = ggml_backend_dev_description(dev);
        std::snprintf(gpu_desc, sizeof(gpu_desc), "%s", (d && *d) ? d : ggml_backend_name(gpu_be));
    } else {
        std::snprintf(gpu_desc, sizeof(gpu_desc), "%s", ggml_backend_name(gpu_be));
    }
#endif

    ggml_backend_t cpu_be = nullptr;
    if (!cfg.skip_cpu) {
        cpu_be = ggml_backend_cpu_init();
        if (!cpu_be) {
            std::fprintf(stderr, "Failed to initialize ggml CPU backend\n");
            return 1;
        }
        ggml_backend_cpu_set_n_threads(cpu_be, int(cfg.threads));
    }

    ftq_gguf_bench::FtqGpuRunner ftq_gpu;
    if (!ftq_gpu.init(cfg.gpu, cfg.cold_mb)) {
        return 1;
    }

    std::printf("FTQ vs GGUF Benchmark (version=%s, mode=%s, cold_mb=%u, threads=%u, warmup=%u, iters=%u)\n",
                ftq_version_string(), ftq_gguf_bench::mode_name(cfg.mode),
                cfg.cold_mb, cfg.threads, cfg.warmup, cfg.iters);

    if (cfg.suite == ftq_gguf_bench::SuiteKind::All || cfg.suite == ftq_gguf_bench::SuiteKind::RowTile) {
        ftq_gguf_bench::run_row_tile_suite(gpu_be, cpu_be, ftq_gpu, gpu_desc, cfg);
    }
    if (cfg.suite == ftq_gguf_bench::SuiteKind::All || cfg.suite == ftq_gguf_bench::SuiteKind::MoeRot) {
        ftq_gguf_bench::run_moe_suite(gpu_be, ftq_gpu, gpu_desc, cfg);
    }

    if (cpu_be) ggml_backend_free(cpu_be);
    ggml_backend_free(gpu_be);
    return 0;
}
