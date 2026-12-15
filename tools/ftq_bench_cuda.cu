// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_bench.hpp"
#include "ftq/ftq_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_err));                                    \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

#define CUDA_CHECK_EXIT(expr)                                                          \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,       \
                         cudaGetErrorString(_err));                                    \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)

__global__ void bench_flush_l2_kernel(uint32_t *buf, uint32_t n_words, uint32_t seed) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (; idx < n_words; idx += stride) {
        buf[idx] = (idx ^ seed) + 1u;
    }
}

__global__ void bench_gather_f16_to_f32_kernel(
    const __half *table, const int32_t *row_ids, float *dst, uint32_t vocab, uint32_t dim) {
    const uint32_t row = blockIdx.x;
    const int32_t rid = row_ids[row];
    float *out = dst + size_t(row) * size_t(dim);
    if (rid < 0 || uint32_t(rid) >= vocab) {
        for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) out[c] = 0.0f;
        return;
    }
    const __half *src = table + size_t(rid) * size_t(dim);
    for (uint32_t c = threadIdx.x; c < dim; c += blockDim.x) {
        out[c] = __half2float(src[c]);
    }
}

struct CudaBenchEnv {
    ftq_cuda_ctx *ctx = nullptr;
    cudaDeviceProp prop{};
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    uint32_t *d_flush = nullptr;
    uint32_t flush_words = 0u;

    ~CudaBenchEnv() {
        if (d_flush) cudaFree(d_flush);
        if (ev_stop) cudaEventDestroy(ev_stop);
        if (ev_start) cudaEventDestroy(ev_start);
        if (stream) cudaStreamDestroy(stream);
        if (ctx) ftq_cuda_destroy(ctx);
    }
};

int init_cuda_env(const ftq_bench::BenchConfig &cfg, CudaBenchEnv &env) {
    const ftq_status st = ftq_cuda_create(cfg.gpu, &env.ctx);
    if (st != FTQ_OK || !env.ctx) {
        std::fprintf(stderr, "ftq_cuda_create(%d) failed: %s\n", cfg.gpu, ftq_strerror(st));
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(cfg.gpu));
    CUDA_CHECK(cudaGetDeviceProperties(&env.prop, cfg.gpu));
    CUDA_CHECK(cudaStreamCreate(&env.stream));
    CUDA_CHECK(cudaEventCreate(&env.ev_start));
    CUDA_CHECK(cudaEventCreate(&env.ev_stop));
    if (cfg.cold_mb > 0u) {
        const size_t bytes = size_t(cfg.cold_mb) * 1024u * 1024u;
        env.flush_words = uint32_t(bytes / sizeof(uint32_t));
        CUDA_CHECK(cudaMalloc(&env.d_flush, bytes));
    }
    return 0;
}

void flush_cuda_l2(CudaBenchEnv &env, uint32_t iter_seed) {
    if (!env.d_flush || env.flush_words == 0u) return;
    const uint32_t blocks = std::min<uint32_t>((env.flush_words + 255u) / 256u, 2048u);
    bench_flush_l2_kernel<<<blocks, 256u, 0, env.stream>>>(env.d_flush, env.flush_words, iter_seed);
    CUDA_CHECK_EXIT(cudaGetLastError());
}

template <typename LaunchFn>
ftq_bench::TimingStats bench_cuda_op(
    CudaBenchEnv &env, uint32_t warmup, uint32_t iters, LaunchFn &&launch_fn) {
    for (uint32_t i = 0; i < warmup; ++i) {
        flush_cuda_l2(env, 0x100u + i);
        const ftq_status st = launch_fn();
        if (st != FTQ_OK) {
            std::fprintf(stderr, "CUDA op failed during warmup: %s\n", ftq_strerror(st));
            std::exit(2);
        }
        CUDA_CHECK_EXIT(cudaStreamSynchronize(env.stream));
    }
    std::vector<double> samples;
    samples.reserve(iters);
    for (uint32_t i = 0; i < iters; ++i) {
        flush_cuda_l2(env, 0x1000u + i);
        CUDA_CHECK_EXIT(cudaEventRecord(env.ev_start, env.stream));
        const ftq_status st = launch_fn();
        if (st != FTQ_OK) {
            std::fprintf(stderr, "CUDA op failed: %s\n", ftq_strerror(st));
            std::exit(2);
        }
        CUDA_CHECK_EXIT(cudaEventRecord(env.ev_stop, env.stream));
        CUDA_CHECK_EXIT(cudaEventSynchronize(env.ev_stop));
        float ms = 0.0f;
        CUDA_CHECK_EXIT(cudaEventElapsedTime(&ms, env.ev_start, env.ev_stop));
        samples.push_back(double(ms) * 1000.0);
    }
    return ftq_bench::summarize_timings(samples);
}

int run_cuda_row_tile(CudaBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint64_t fp16_bytes = uint64_t(cfg.vocab) * cfg.dim * sizeof(uint16_t);
    std::vector<uint16_t> h_fp16(size_t(cfg.vocab) * cfg.dim);
    for (size_t i = 0; i < h_fp16.size(); ++i) {
        h_fp16[i] = ftq_bench::f32_to_f16_bits(float((i % 29u) - 14) * 0.03125f);
    }

    __half *d_fp16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp16, size_t(fp16_bytes)));
    CUDA_CHECK(cudaMemcpy(d_fp16, h_fp16.data(), size_t(fp16_bytes), cudaMemcpyHostToDevice));
    { std::vector<uint16_t>().swap(h_fp16); }

    const uint32_t max_batch = *std::max_element(cfg.batches.begin(), cfg.batches.end());
    float *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_dst, size_t(max_batch) * cfg.dim * sizeof(float)));

    std::vector<int32_t *> d_ids_vec;
    for (uint32_t b : cfg.batches) {
        auto h_ids = ftq_bench::make_row_ids(cfg.vocab, b, 0xCAFE0000ULL + b);
        int32_t *did = nullptr;
        CUDA_CHECK(cudaMalloc(&did, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(did, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        d_ids_vec.push_back(did);
    }

    const char *dev_order = std::getenv("CUDA_DEVICE_ORDER");
    std::printf("\n================================================================================\n");
    std::printf("[CUDA Row-Tile Gather] gpu=%d \"%s\" (sm_%d%d, CUDA_DEVICE_ORDER=%s) vocab=%u dim=%u cold_flush=%uMB iters=%u\n",
                cfg.gpu, env.prop.name, env.prop.major, env.prop.minor,
                dev_order ? dev_order : "<unset>", cfg.vocab, cfg.dim, cfg.cold_mb, cfg.iters);
    std::printf("  FP16 table footprint: %.2f MiB\n", ftq_bench::payload_mib(fp16_bytes));

    for (uint16_t q3 : cfg.rates_q3) {
        auto h16 = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, 0u, 0x1000u + q3, 0u, 0u);
        auto hrt = ftq_bench::make_synth_ftq_tensor(cfg.vocab, cfg.dim, q3, FTQ_FLAG_ROW_TILE, 0x2000u + q3, 0u, 0u);
        ftq_cuda_tensor *w16 = nullptr;
        ftq_cuda_tensor *wrt = nullptr;
        ftq_status st = ftq_cuda_tensor_create(env.ctx, &h16.view, &w16);
        if (st != FTQ_OK) {
            std::fprintf(stderr, "ftq_cuda_tensor_create(16x16) failed: %s\n", ftq_strerror(st));
            return 1;
        }
        st = ftq_cuda_tensor_create(env.ctx, &hrt.view, &wrt);
        if (st != FTQ_OK) {
            std::fprintf(stderr, "ftq_cuda_tensor_create(row_tile) failed: %s\n", ftq_strerror(st));
            ftq_cuda_tensor_destroy(w16);
            return 1;
        }

        const uint64_t b16 = h16.payload.size() + h16.scales_f16.size() * 2u;
        const uint64_t brt = hrt.payload.size() + hrt.scales_f16.size() * 2u;
        std::printf("\n--- rate_q3=%u (%.3f bpw) | 16x16=%.2f MiB | row-tile=%.2f MiB (%.2fx vs FP16) ---\n",
                    q3, double(q3) / 8.0, ftq_bench::payload_mib(b16), ftq_bench::payload_mib(brt),
                    double(fp16_bytes) / double(brt));
        std::printf("  %7s | %10s | %10s | %10s | %9s | %9s | %10s\n",
                    "n_rows", "FP16(us)", "16x16(us)", "RowT(us)", "vs 16x16", "vs FP16", "RT GB/s");

        for (size_t bi = 0; bi < cfg.batches.size(); ++bi) {
            const uint32_t n_rows = cfg.batches[bi];
            const int32_t *did = d_ids_vec[bi];
            const auto s_fp16 = bench_cuda_op(env, cfg.warmup, cfg.iters, [&]() -> ftq_status {
                bench_gather_f16_to_f32_kernel<<<n_rows, 256u, 0, env.stream>>>(
                    d_fp16, did, d_dst, cfg.vocab, cfg.dim);
                return (cudaGetLastError() == cudaSuccess) ? FTQ_OK : FTQ_ERROR_BACKEND;
            });
            const auto s_16 = bench_cuda_op(env, cfg.warmup, cfg.iters, [&]() -> ftq_status {
                return ftq_cuda_get_rows_f32_device(env.ctx, w16, did, n_rows, d_dst, 0, env.stream);
            });
            const auto s_rt = bench_cuda_op(env, cfg.warmup, cfg.iters, [&]() -> ftq_status {
                return ftq_cuda_get_rows_f32_device(env.ctx, wrt, did, n_rows, d_dst, 0, env.stream);
            });
            const uint64_t row_bytes = uint64_t(n_rows) * ((uint64_t(cfg.dim) * q3) / 8u + sizeof(uint16_t) + uint64_t(cfg.dim) * sizeof(float));
            std::printf("  %7u | %10.1f | %10.1f | %10.1f | %8.2fx | %8.2fx | %9.1f\n",
                        n_rows, s_fp16.min_us, s_16.min_us, s_rt.min_us,
                        s_16.min_us / std::max(1e-6, s_rt.min_us),
                        s_fp16.min_us / std::max(1e-6, s_rt.min_us),
                        ftq_bench::effective_gbps(row_bytes, s_rt.min_us));
        }

        ftq_cuda_tensor_destroy(wrt);
        ftq_cuda_tensor_destroy(w16);
    }

    for (int32_t *p : d_ids_vec) cudaFree(p);
    cudaFree(d_dst);
    cudaFree(d_fp16);
    return 0;
}

int run_cuda_moe_rot(CudaBenchEnv &env, const ftq_bench::BenchConfig &cfg) {
    const uint32_t max_tok = *std::max_element(cfg.tokens.begin(), cfg.tokens.end());
    const uint32_t gemm_flags = ftq_bench::gemm_flags_for_mode(cfg.mode);
    const char *dev_order = std::getenv("CUDA_DEVICE_ORDER");

    auto run_subsuite = [&](const char *title, uint32_t rows, uint32_t cols, uint32_t n_x_slots, bool is_out_side) -> int {
        std::printf("\n================================================================================\n");
        std::printf("[CUDA MoE %s] gpu=%d \"%s\" (sm_%d%d, CUDA_DEVICE_ORDER=%s) E=%u top_k=%u shape=[%u,%u] n_x_slots=%u mode=%s cold=%uMB iters=%u\n",
                    title, cfg.gpu, env.prop.name, env.prop.major, env.prop.minor,
                    dev_order ? dev_order : "<unset>", cfg.experts, cfg.top_k, rows, cols,
                    n_x_slots, ftq_bench::mode_name(cfg.mode), cfg.cold_mb, cfg.iters);

        const uint32_t pr_max = ((rows + 127u) / 128u) * 128u;
        const size_t x_bytes = size_t(max_tok) * n_x_slots * cols * sizeof(float);
        const size_t y_bytes = size_t(max_tok) * cfg.top_k * std::max(rows, pr_max) * sizeof(float);
        auto x_host = ftq_bench::make_f32_vec(x_bytes / sizeof(float), is_out_side ? 0xBEEF2u : 0xBEEF1u);

        float *d_x = nullptr;
        float *d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, x_bytes));
        CUDA_CHECK(cudaMalloc(&d_y, y_bytes));
        CUDA_CHECK(cudaMemcpy(d_x, x_host.data(), x_bytes, cudaMemcpyHostToDevice));

        std::vector<int32_t *> d_ids_vec;
        for (uint32_t nt : cfg.tokens) {
            auto h_ids = ftq_bench::make_moe_ids(nt, cfg.top_k, cfg.experts, 0xFACE0000ULL + nt);
            int32_t *did = nullptr;
            CUDA_CHECK(cudaMalloc(&did, h_ids.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(did, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            d_ids_vec.push_back(did);
        }

        const uint32_t rot_flag = is_out_side ? FTQ_FLAG_ROT_OUT_128 : FTQ_FLAG_ROT_IN_128;

        for (uint16_t q3 : cfg.moe_rates_q3) {
            auto pack_unrot = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, 0u, false, 0x3000u + q3);
            auto pack_per   = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, rot_flag, false, 0x4000u + q3);
            auto pack_share = ftq_bench::build_moe_blob_pack(cfg.experts, rows, cols, q3, rot_flag, true,  0x5000u + q3);

            auto create_tbl = [&](const ftq_bench::MoeBlobPack &pk, uint8_t **out_d_blobs, ftq_cuda_moe_table **out_tbl) -> int {
                CUDA_CHECK(cudaMalloc(out_d_blobs, pk.blobs.size()));
                CUDA_CHECK(cudaMemcpy(*out_d_blobs, pk.blobs.data(), pk.blobs.size(), cudaMemcpyHostToDevice));
                const ftq_status st = ftq_cuda_moe_table_from_device_blobs(
                    env.ctx, cfg.experts, pk.headers64.data(), *out_d_blobs, 0, out_tbl);
                if (st != FTQ_OK) {
                    std::fprintf(stderr, "ftq_cuda_moe_table_from_device_blobs failed: %s\n", ftq_strerror(st));
                    return 1;
                }
                return 0;
            };

            uint8_t *d_unrot = nullptr, *d_per = nullptr, *d_share = nullptr;
            ftq_cuda_moe_table *t_unrot = nullptr, *t_per = nullptr, *t_share = nullptr;
            if (create_tbl(pack_unrot, &d_unrot, &t_unrot) != 0 ||
                create_tbl(pack_per, &d_per, &t_per) != 0 ||
                create_tbl(pack_share, &d_share, &t_share) != 0) {
                return 1;
            }

            if (is_out_side) {
                if (ftq_cuda_moe_table_has_shared_rot_out(t_per) != 0 ||
                    ftq_cuda_moe_table_has_shared_rot_out(t_share) != 1) {
                    std::fprintf(stderr, "CUDA shared_rot_out introspection mismatch\n");
                    return 1;
                }
            } else {
                if (ftq_cuda_moe_table_has_shared_rot_in(t_per) != 0 ||
                    ftq_cuda_moe_table_has_shared_rot_in(t_share) != 1) {
                    std::fprintf(stderr, "CUDA shared_rot_in introspection mismatch\n");
                    return 1;
                }
            }

            std::printf("\n--- rate_q3=%u (%.3f bpw) ---\n", q3, double(q3) / 8.0);
            std::printf("  %6s | %10s | %10s | %10s | %10s | %9s | %10s\n",
                        "tokens", "unrot(us)", "perExp(us)",
                        is_out_side ? "keepRO(us)" : "shared(us)",
                        "vs perExp", "vs unrot", "RotSaved%");

            for (size_t ti = 0; ti < cfg.tokens.size(); ++ti) {
                const uint32_t nt = cfg.tokens[ti];
                const int32_t *did = d_ids_vec[ti];

                auto run_tbl = [&](const ftq_cuda_moe_table *tbl, uint32_t extra_flags) {
                    ftq_moe_gemm_desc d{};
                    ftq_moe_gemm_desc_init(&d);
                    d.flags = gemm_flags | extra_flags;
                    d.n_tokens = nt;
                    d.top_k = cfg.top_k;
                    d.n_x_slots = n_x_slots;
                    if ((extra_flags & FTQ_MOE_KEEP_ROT_OUT) != 0u) {
                        d.y_slot_stride_bytes = uint64_t(pr_max) * sizeof(float);
                    }
                    return bench_cuda_op(env, cfg.warmup, cfg.iters, [&]() -> ftq_status {
                        return ftq_cuda_moe_gemm_f32_device(
                            env.ctx, tbl, &d, did, nullptr, d_x, d_y, env.stream);
                    });
                };

                const auto s_unrot = run_tbl(t_unrot, 0u);
                const auto s_per   = run_tbl(t_per, 0u);
                const auto s_share = run_tbl(t_share, is_out_side ? FTQ_MOE_KEEP_ROT_OUT : 0u);

                const double ov_per = s_per.min_us - s_unrot.min_us;
                const double saved_pct = (ov_per > 1.0)
                    ? (100.0 * (s_per.min_us - s_share.min_us) / ov_per)
                    : 0.0;
                const double vs_unrot_pct = 100.0 * (s_share.min_us - s_unrot.min_us) / std::max(1e-6, s_unrot.min_us);
                std::printf("  %6u | %10.1f | %10.1f | %10.1f | %9.2fx | %+8.1f%% | %9.1f%%\n",
                            nt, s_unrot.min_us, s_per.min_us, s_share.min_us,
                            s_per.min_us / std::max(1e-6, s_share.min_us),
                            vs_unrot_pct, saved_pct);
            }

            ftq_cuda_moe_table_destroy(t_share);
            ftq_cuda_moe_table_destroy(t_per);
            ftq_cuda_moe_table_destroy(t_unrot);
            cudaFree(d_share);
            cudaFree(d_per);
            cudaFree(d_unrot);
        }

        for (int32_t *p : d_ids_vec) cudaFree(p);
        cudaFree(d_y);
        cudaFree(d_x);
        return 0;
    };

    if (run_subsuite("Shared ROT_IN (gate/up-like)", cfg.moe_rows, cfg.moe_cols, 1u, false) != 0) return 1;
    const uint32_t out_r = cfg.custom_moe_shape ? cfg.moe_rows : cfg.moe_cols;
    const uint32_t out_c = cfg.custom_moe_shape ? cfg.moe_cols : cfg.moe_rows;
    if (run_subsuite("Shared ROT_OUT + KEEP_ROT_OUT (down-like)", out_r, out_c, cfg.top_k, true) != 0) return 1;
    return 0;
}

} // namespace

namespace ftq_bench {

int run_cuda_benchmarks(const BenchConfig &cfg) {
    CudaBenchEnv env;
    if (init_cuda_env(cfg, env) != 0) return 1;
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::RowTile) {
        if (run_cuda_row_tile(env, cfg) != 0) return 1;
    }
    if (cfg.suite == SuiteKind::All || cfg.suite == SuiteKind::MoeRot) {
        if (run_cuda_moe_rot(env, cfg) != 0) return 1;
    }
    return 0;
}

} // namespace ftq_bench
