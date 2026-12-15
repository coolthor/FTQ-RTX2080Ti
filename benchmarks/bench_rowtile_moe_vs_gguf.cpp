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

#include <fstream>
#include <map>
#include <numeric>
#include <random>

namespace ftq_gguf_bench {

namespace {
using Clock = std::chrono::steady_clock;

struct ColSpec {
    std::string header;
    int width;
    bool left;
};

void print_rule(const std::vector<ColSpec> &cols) {
    std::putchar('+');
    for (const auto &c : cols) {
        for (int i = 0; i < c.width + 2; ++i) std::putchar('-');
        std::putchar('+');
    }
    std::putchar('\n');
}

void print_row(const std::vector<ColSpec> &cols, const std::vector<std::string> &vals) {
    std::putchar('|');
    for (size_t i = 0; i < cols.size(); ++i) {
        std::printf(" %*s |", cols[i].left ? -cols[i].width : cols[i].width, vals[i].c_str());
    }
    std::putchar('\n');
}

std::string fmt_d(double v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmt_signed(double v, int prec) {
    std::ostringstream oss;
    oss << std::showpos << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmt_us(double v) {
    std::ostringstream oss;
    if (v >= 1000.0) {
        oss << std::fixed << std::setprecision(2) << (v / 1000.0) << " ms";
    } else {
        oss << std::fixed << std::setprecision(1) << v << " us";
    }
    return oss.str();
}

std::string fmt_x(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v << 'x';
    return oss.str();
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return bool(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

std::string read_meta_value(const std::string &dir, const std::string &key) {
    std::ifstream ifs(dir + "/meta.txt");
    if (!ifs) return "";
    const std::string prefix = key + "=";
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(prefix, 0) == 0) return line.substr(prefix.size());
    }
    return "";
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

std::vector<float> make_or_load_weights(
    uint32_t rows, uint32_t cols, bool outlier, uint32_t seed, const std::string &blobs_dir) {
    std::vector<float> w(static_cast<size_t>(rows) * cols);
    if (!blobs_dir.empty()) {
        const std::string wpath = blobs_dir + "/w_" + std::to_string(rows) + "x" + std::to_string(cols) + ".f32";
        std::vector<uint8_t> raw;
        const size_t want_bytes = w.size() * sizeof(float);
        if (!read_file_bytes(wpath, raw) || raw.size() != want_bytes) {
            std::fprintf(stderr, "Missing or invalid weights file: %s\n", wpath.c_str());
            std::exit(1);
        }
        std::memcpy(w.data(), raw.data(), want_bytes);
        return w;
    }
    const uint32_t shape_seed = seed ^ uint32_t(uint64_t(rows) * 1000003ull + uint64_t(cols) * 9176ull);
    std::mt19937 rng(shape_seed);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(float(cols)));
    for (float &v : w) v = nd(rng);
    if (outlier) {
        std::vector<uint32_t> col_idx(cols);
        std::iota(col_idx.begin(), col_idx.end(), 0u);
        std::shuffle(col_idx.begin(), col_idx.end(), rng);
        const uint32_t n_out = std::max<uint32_t>(1u, cols / 100u);
        for (uint32_t i = 0; i < n_out; ++i) {
            const uint32_t c = col_idx[i];
            for (uint32_t r = 0; r < rows; ++r) w[size_t(r) * cols + c] *= 10.0f;
        }
    }
    return w;
}

struct QualityEval {
    double bpw = 0.0;
    double sig = 0.0;
    double err = 0.0;
    double sqnr_db() const { return 10.0 * std::log10((sig + 1e-30) / (err + 1e-30)); }
    double nmse() const { return err / (sig + 1e-30); }
};

QualityEval eval_sig_err(const std::vector<float> &ref, const std::vector<float> &approx, double bpw) {
    QualityEval ev{};
    ev.bpw = bpw;
    double s = 0.0, e = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = double(ref[i]);
        const double d = a - double(approx[i]);
        s += a * a;
        e += d * d;
    }
    ev.sig = s;
    ev.err = e;
    return ev;
}

struct GgufQuantizedSample {
    ggml_type eff_type = GGML_TYPE_F16;
    size_t row_bytes = 0;
    uint32_t n_sample = 0;
    std::vector<uint8_t> data;
    QualityEval q;
};

GgufQuantizedSample prepare_gguf_sample(
    const std::vector<float> &w_ref, uint32_t rows, uint32_t cols, ggml_type req_type) {
    const ggml_type eff = gguf_fallback_type(req_type, cols);
    const ggml_type_traits *tr = ggml_get_type_traits(eff);
    if ((cols % uint32_t(tr->blck_size)) != 0u) {
        std::fprintf(stderr, "Shape (*,%u) incompatible with %s\n", cols, ggml_type_name(eff));
        std::exit(1);
    }
    GgufQuantizedSample out;
    out.eff_type = eff;
    out.row_bytes = ggml_row_size(eff, cols);
    out.n_sample = rows;
    out.data.resize(static_cast<size_t>(rows) * out.row_bytes);

    std::vector<float> imatrix;
    const float *ima_ptr = nullptr;
    if (ggml_quantize_requires_imatrix(eff)) {
        imatrix.assign(cols, 1.0f);
        ima_ptr = imatrix.data();
    }
    ggml_quantize_chunk(eff, w_ref.data(), out.data.data(), 0, rows, cols, ima_ptr);

    std::vector<float> decoded(w_ref.size());
    for (uint32_t r = 0; r < rows; ++r) {
        tr->to_float(out.data.data() + size_t(r) * out.row_bytes, decoded.data() + size_t(r) * cols, int64_t(cols));
    }
    const double bpw = 8.0 * double(tr->type_size) / double(tr->blck_size);
    out.q = eval_sig_err(w_ref, decoded, bpw);
    return out;
}

struct FtqEncodedSample {
    std::vector<uint8_t> blob;
    ftq_tensor view{};
    QualityEval q;
};

FtqEncodedSample load_or_encode_ftq_sample(
    const std::string &blobs_dir, const std::string &tag,
    uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags, uint32_t quality,
    uint64_t sign_seed, const std::vector<float> &w_ref, ftq_pool *pool, uint32_t threads) {
    FtqEncodedSample out;
    if (!blobs_dir.empty()) {
        const std::string bpath = blobs_dir + "/ftq_" + tag + "_r" + std::to_string(rate_q3) + "_" +
                                  std::to_string(rows) + "x" + std::to_string(cols) + ".ftq";
        if (!read_file_bytes(bpath, out.blob)) {
            std::fprintf(stderr, "Missing FTQ blob: %s\n", bpath.c_str());
            std::exit(1);
        }
        if (ftq_blob_read(out.blob.data(), out.blob.size(), &out.view) != FTQ_OK ||
            out.view.fmt.rows != rows || out.view.fmt.cols != cols) {
            std::fprintf(stderr, "Invalid or shape-mismatched FTQ blob: %s\n", bpath.c_str());
            std::exit(1);
        }
    } else {
        ftq_format fmt{};
        ftq_format_init(&fmt, rows, cols, rate_q3);
        fmt.flags = flags;
        fmt.lut_kind = ftq_default_lut_kind(rate_q3);
        fmt.lut_id = FTQ_LUT_ID_GAUSS_FIB;
        fmt.lut_version = FTQ_LUT_VER_V1;
        fmt.scale_kind = FTQ_SCALE_FP16;

        ftq_encode_opts opts{};
        ftq_encode_opts_init(&opts);
        opts.quality = quality;
        opts.sign_seed = sign_seed;

        ftq_buffer_sizes sz{};
        if (ftq_encode_sizes(&fmt, nullptr, &sz) != FTQ_OK) {
            std::fprintf(stderr, "ftq_encode_sizes failed\n");
            std::exit(2);
        }
        std::vector<uint8_t> payload(static_cast<size_t>(sz.payload_bytes));
        std::vector<uint8_t> scales(static_cast<size_t>(sz.scales_bytes));
        std::vector<uint8_t> signs_in(static_cast<size_t>(sz.signs_in_bytes));
        std::vector<uint8_t> signs_out(static_cast<size_t>(sz.signs_out_bytes));

        ftq_encode_out eout{};
        eout.payload = payload.data();
        eout.payload_cap = payload.size();
        eout.scales = scales.data();
        eout.scales_cap = scales.size();
        eout.signs_in = signs_in.empty() ? nullptr : signs_in.data();
        eout.signs_in_cap = signs_in.size();
        eout.signs_out = signs_out.empty() ? nullptr : signs_out.data();
        eout.signs_out_cap = signs_out.size();

        size_t enc_ws_b = 0, enc_ws_a = 64;
        ftq_workspace_size(FTQ_OP_ENCODE, &fmt, &opts, threads, &enc_ws_b, &enc_ws_a);
        std::vector<uint8_t> ws_raw(enc_ws_b + 64u);
        const uintptr_t p = reinterpret_cast<uintptr_t>(ws_raw.data());
        void *ws_aligned = reinterpret_cast<void *>((p + 63u) & ~uintptr_t(63u));
        ftq_exec ex{ws_aligned, ws_raw.size() - (uintptr_t(ws_aligned) - p),
                    pool ? ftq_pool_parallel_for : nullptr, pool, threads};

        if (ftq_encode_f32(&fmt, &opts, w_ref.data(), ptrdiff_t(cols) * sizeof(float), &eout, &ex) != FTQ_OK) {
            std::fprintf(stderr, "ftq_encode_f32 failed\n");
            std::exit(2);
        }
        ftq_format dec_fmt = fmt;
        dec_fmt.fine_delta = eout.fitted_fine_delta;
        ftq_tensor tv{};
        tv.fmt = dec_fmt;
        tv.payload = payload.data();
        tv.payload_bytes = eout.payload_bytes;
        tv.scales = scales.data();
        tv.scales_bytes = eout.scales_bytes;
        tv.lut = ftq_builtin_lut_resolve(dec_fmt.lut_kind, dec_fmt.lut_id, dec_fmt.lut_version);
        tv.signs_in = eout.signs_in;
        tv.signs_out = eout.signs_out;
        out.blob = serialize_ftq_blob(tv);
        if (ftq_blob_read(out.blob.data(), out.blob.size(), &out.view) != FTQ_OK) {
            std::fprintf(stderr, "ftq_blob_read failed after encode\n");
            std::exit(2);
        }
    }

    size_t dec_ws_b = 0, dec_ws_a = 64;
    ftq_workspace_size(FTQ_OP_DECODE, &out.view.fmt, nullptr, threads, &dec_ws_b, &dec_ws_a);
    std::vector<uint8_t> ws_raw(dec_ws_b + 64u);
    const uintptr_t p = reinterpret_cast<uintptr_t>(ws_raw.data());
    void *ws_aligned = reinterpret_cast<void *>((p + 63u) & ~uintptr_t(63u));
    ftq_exec ex{ws_aligned, ws_raw.size() - (uintptr_t(ws_aligned) - p),
                pool ? ftq_pool_parallel_for : nullptr, pool, threads};

    std::vector<float> decoded(w_ref.size());
    ftq_status st = FTQ_OK;
    if ((out.view.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u) {
        std::vector<int32_t> all_ids(rows);
        std::iota(all_ids.begin(), all_ids.end(), 0);
        st = ftq_get_rows_f32(&out.view, all_ids.data(), rows, decoded.data(), 0, &ex);
    } else {
        st = ftq_decode_f32(&out.view, 0, 0, decoded.data(), ptrdiff_t(cols) * sizeof(float), FTQ_DECODE_DEFAULT, &ex);
    }
    if (st != FTQ_OK) {
        std::fprintf(stderr, "FTQ sample decode failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    const double bpw = 8.0 * double(out.blob.size()) / (double(rows) * cols);
    out.q = eval_sig_err(w_ref, decoded, bpw);
    return out;
}

void upload_replicated_2d_table(ggml_tensor *t, const GgufQuantizedSample &s, uint32_t total_rows) {
    for (uint32_t r0 = 0; r0 < total_rows; r0 += s.n_sample) {
        const uint32_t take = std::min<uint32_t>(s.n_sample, total_rows - r0);
        ggml_backend_tensor_set(t, s.data.data(), static_cast<size_t>(r0) * s.row_bytes,
                                static_cast<size_t>(take) * s.row_bytes);
    }
}

void upload_replicated_3d_experts(ggml_tensor *t, const GgufQuantizedSample &s, uint32_t n_experts) {
    const size_t exp_bytes = s.data.size();
    for (uint32_t e = 0; e < n_experts; ++e) {
        ggml_backend_tensor_set(t, s.data.data(), static_cast<size_t>(e) * exp_bytes, exp_bytes);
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
    (void)cols;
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
    const GgufQuantizedSample &sample,
    uint32_t vocab,
    uint32_t dim,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<std::vector<int32_t>>> &ids_per_batch_rep,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(batches.size());
    const uint64_t table_bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
    if (!backend_supports_get_rows(backend, sample.eff_type, dim)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = table_bytes;
            s.bpw = sample.q.bpw;
        }
        return res;
    }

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
        res[bi] = summarize_timings(samples, table_bytes, sample.q.bpw);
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
    const GgufQuantizedSample &sample,
    uint32_t vocab,
    uint32_t dim,
    const std::vector<uint32_t> &batches,
    const std::vector<std::vector<int32_t>> &ids_per_batch,
    uint32_t warmup,
    uint32_t iters) {
    std::vector<TimingStats> res(batches.size());
    const uint64_t table_bytes = static_cast<uint64_t>(vocab) * sample.row_bytes;
    if (!backend_supports_get_rows(cpu_be, sample.eff_type, dim)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = table_bytes;
            s.bpw = sample.q.bpw;
        }
        return res;
    }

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
        res[bi] = summarize_timings(samples, table_bytes, sample.q.bpw);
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
    const GgufQuantizedSample &sample,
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
    const uint64_t moe_bytes = static_cast<uint64_t>(experts) * rows * sample.row_bytes;
    if (!backend_supports_mul_mat_id(backend, sample.eff_type, rows, cols, experts, top_k)) {
        for (auto &s : res) {
            s.supported = false;
            s.bytes = moe_bytes;
            s.bpw = sample.q.bpw;
        }
        return res;
    }

    ggml_init_params ip_w{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context *ctx_w = ggml_init(ip_w);
    ggml_tensor *w = ggml_new_tensor_3d(ctx_w, sample.eff_type, cols, rows, experts);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
    if (!buf_w) {
        std::fprintf(stderr, "GGML GPU MoE weight alloc failed\n");
        std::exit(1);
    }
    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    upload_replicated_3d_experts(w, sample, experts);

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
        res[ti] = summarize_timings(samples, moe_bytes, sample.q.bpw);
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
        "  --suite     embed | ngram | moe | all       (default: all)\n"
        "  --blobs-dir DIR                           (load GPU-EXACT blobs from prep_rowtile_exact_gpu.py)\n"
        "  --dist      gaussian | outlier            (default: gaussian)\n"
        "  --quality   fast | balanced | exact       (CPU encode fallback when --blobs-dir unset, default: fast)\n"
        "  --rot-in / --no-rot-in                    (ROT_IN_128 for embed/ngram, default: OFF)\n"
        "  --prefill   M                             (default: 512 for embed/ngram, 256 for moe)\n"
        "  --vocab     N                             (override vocab: default 151936 embed / 262144 ngram)\n"
        "  --dim       N                             (override dim: default 2048 embed / 512 ngram)\n"
        "  --experts   N                             (MoE slots, default: 64)\n"
        "  --topk      N                             (MoE top_k, default: 8)\n"
        "  --rows      N                             (MoE gate/up rows, default: 1024)\n"
        "  --cols      N                             (MoE gate/up cols, default: 2048)\n"
        "  --mode      w8a8 | fp16 | f32             (FTQ MoE compute mode, default: w8a8)\n"
        "  --threads   N                             (CPU threads, default: 4)\n"
        "  --warmup    N                             (default: 3)\n"
        "  --iters     N                             (default: 10)\n"
        "  --cold-mb   N                             (GPU L2/SLC flush MB, default: 256)\n"
        "  --gpu       ID                            (CUDA device id, default: 0)\n"
        "  --skip-cpu                                (skip CPU get_rows timing)\n",
        prog);
}

void run_lookup_suite(
    const char *label, uint32_t vocab, uint32_t dim, uint32_t prefill_m,
    ggml_backend_t gpu_be, ggml_backend_t cpu_be, FtqGpuRunner &ftq_gpu,
    const char *gpu_desc, const std::string &dist_label, bool outlier, bool rot_in_on,
    const BenchConfig &cfg) {
    const uint32_t sample_rows = 1024u;
    const auto w_sample = make_or_load_weights(sample_rows, dim, outlier, cfg.seed, cfg.blobs_dir);

    const std::vector<uint32_t> batches = {1u, prefill_m};
    std::vector<std::vector<std::vector<int32_t>>> ids_gpu(2);
    std::vector<std::vector<int32_t>> ids_cpu(2);
    for (size_t bi = 0; bi < 2; ++bi) {
        const uint32_t nr = batches[bi];
        const uint32_t reps = get_rows_reps(nr);
        ids_gpu[bi].resize(reps);
        for (uint32_t r = 0; r < reps; ++r) {
            ids_gpu[bi][r] = make_row_ids(vocab, nr, 0xCAFE0000ULL + bi * 1000u + r);
        }
        ids_cpu[bi] = ids_gpu[bi][0];
    }

    ftq_pool *pool = nullptr;
    ftq_exec exec_mt{};
    if (ftq_pool_create(cfg.threads, &pool) != FTQ_OK) {
        std::fprintf(stderr, "ftq_pool_create failed\n");
        std::exit(1);
    }
    exec_mt.pfor = ftq_pool_parallel_for;
    exec_mt.pfor_ctx = pool;
    exec_mt.n_workers = cfg.threads;

    const uint32_t cpu_flush_mb = std::min<uint32_t>(cfg.cold_mb, 128u);
    std::vector<uint64_t> cpu_flush_buf((static_cast<size_t>(cpu_flush_mb) * 1024u * 1024u) / sizeof(uint64_t), 0x55AA55AAULL);

    struct LookupFtqCache {
        std::string name;
        double f_bpw = 0.0;
        double sq16 = 0.0;
        double sqrt = 0.0;
        double rt_nmse = 0.0;
        double gpu_16_1 = 0.0, gpu_16_m = 0.0;
        double gpu_rt_1 = 0.0, gpu_rt_m = 0.0;
        double cpu_rt_1 = 0.0, cpu_rt_m = 0.0;
    };
    std::map<uint16_t, LookupFtqCache> ftq_cache;

    struct LookupRow {
        std::string g_name, f_name;
        double g_bpw = 0.0, f_bpw = 0.0;
        double g_sqnr = 0.0, sq16 = 0.0, sqrt = 0.0, mse_red_pct = 0.0;
        bool g_ok = true;
        double g_m1 = 0.0, f_m1 = 0.0, g_mm = 0.0, f_mm = 0.0, f16_mm = 0.0;
        double cpu_g_1 = 0.0, cpu_f_1 = 0.0, cpu_g_m = 0.0, cpu_f_m = 0.0;
        bool cpu_ok = true;
    };
    std::vector<LookupRow> rows;

    const uint32_t flags_16 = rot_in_on ? FTQ_FLAG_ROT_IN_128 : 0u;
    const uint32_t flags_rt = FTQ_FLAG_ROW_TILE | flags_16;
    const std::string src_label = cfg.blobs_dir.empty()
        ? (cfg.quality == FTQ_QUALITY_EXACT ? "cpu-exact" : (cfg.quality == FTQ_QUALITY_BALANCED ? "cpu-balanced" : "cpu-fast"))
        : "gpu-exact-blobs";

    for (const GgufFtqPair &pair : kPairs) {
        if (ftq_cache.find(pair.ftq_rate_q3) == ftq_cache.end()) {
            const auto s16 = load_or_encode_ftq_sample(
                cfg.blobs_dir, "16", sample_rows, dim, pair.ftq_rate_q3, flags_16, cfg.quality,
                0x243F6A8885A308D3ULL, w_sample, pool, cfg.threads);
            const auto srt = load_or_encode_ftq_sample(
                cfg.blobs_dir, "rt", sample_rows, dim, pair.ftq_rate_q3, flags_rt, cfg.quality,
                0x243F6A8885A308D3ULL, w_sample, pool, cfg.threads);

            const auto full_16 = replicate_ftq_rows(s16.view, vocab);
            const auto full_rt = replicate_ftq_rows(srt.view, vocab);
            uint64_t full_rt_bytes = 0;
            ftq_blob_size(&full_rt.view, &full_rt_bytes);

            const auto t16_gpu = ftq_gpu.bench_get_rows(full_16.view, batches, ids_gpu, cfg.warmup, cfg.iters);
            const auto trt_gpu = ftq_gpu.bench_get_rows(full_rt.view, batches, ids_gpu, cfg.warmup, cfg.iters);

            LookupFtqCache fc;
            fc.name = ftq_short_name(pair.ftq_rate_q3, "_RT");
            fc.f_bpw = 8.0 * double(full_rt_bytes) / (double(vocab) * dim);
            fc.sq16 = s16.q.sqnr_db();
            fc.sqrt = srt.q.sqnr_db();
            fc.rt_nmse = srt.q.nmse();
            fc.gpu_16_1 = t16_gpu[0].min_us;
            fc.gpu_16_m = t16_gpu[1].min_us;
            fc.gpu_rt_1 = trt_gpu[0].min_us;
            fc.gpu_rt_m = trt_gpu[1].min_us;

            if (!cfg.skip_cpu) {
                const auto trt_cpu = bench_ftq_get_rows_cpu(
                    cpu_flush_buf, full_rt.view, batches, ids_cpu, &exec_mt, cfg.warmup, cfg.iters);
                fc.cpu_rt_1 = trt_cpu[0].min_us;
                fc.cpu_rt_m = trt_cpu[1].min_us;
            }
            ftq_cache.emplace(pair.ftq_rate_q3, std::move(fc));
        }

        const auto g_sample = prepare_gguf_sample(w_sample, sample_rows, dim, pair.gguf_type);
        const auto g_gpu = bench_ggml_get_rows_gpu(
            gpu_be, ftq_gpu, g_sample, vocab, dim, batches, ids_gpu, cfg.warmup, cfg.iters);

        const LookupFtqCache &fc = ftq_cache.at(pair.ftq_rate_q3);
        LookupRow r;
        r.g_name = upper_gguf_name(g_sample.eff_type);
        r.f_name = fc.name;
        r.g_bpw = g_sample.q.bpw;
        r.f_bpw = fc.f_bpw;
        r.g_sqnr = g_sample.q.sqnr_db();
        r.sq16 = fc.sq16;
        r.sqrt = fc.sqrt;
        r.mse_red_pct = 100.0 * (1.0 - fc.rt_nmse / g_sample.q.nmse());
        r.g_ok = g_gpu[0].supported && g_gpu[1].supported;
        r.g_m1 = g_gpu[0].min_us;
        r.g_mm = g_gpu[1].min_us;
        r.f_m1 = fc.gpu_rt_1;
        r.f_mm = fc.gpu_rt_m;
        r.f16_mm = fc.gpu_16_m;
        if (!cfg.skip_cpu) {
            const auto g_cpu = bench_ggml_get_rows_cpu(
                cpu_be, cpu_flush_buf, g_sample, vocab, dim, batches, ids_cpu, cfg.warmup, cfg.iters);
            r.cpu_ok = g_cpu[0].supported && g_cpu[1].supported;
            r.cpu_g_1 = g_cpu[0].min_us;
            r.cpu_g_m = g_cpu[1].min_us;
            r.cpu_f_1 = fc.cpu_rt_1;
            r.cpu_f_m = fc.cpu_rt_m;
        } else {
            r.cpu_ok = false;
        }
        rows.push_back(std::move(r));
    }

#ifdef FTQ_BENCH_USE_METAL
    const char *be_name = "Metal";
#else
    const char *be_name = "CUDA";
#endif
    std::printf("\nBenchmark: %s (%s) | Suite: %s (vocab=%u, dim=%u) | Dist: %s | Source: %s | RotIn=%s | Batch M=%u | Cold=%uMB\n",
                gpu_desc, be_name, label, vocab, dim, dist_label.c_str(), src_label.c_str(),
                rot_in_on ? "ON" : "OFF", prefill_m, cfg.cold_mb);

    const std::string h_gm = "GGUF M=" + std::to_string(prefill_m);
    const std::string h_fm = "FTQ M=" + std::to_string(prefill_m);
    const std::string h_mx = "M=" + std::to_string(prefill_m) + " x";
    const std::vector<ColSpec> cols = {
        {"GGUF", 7, true},
        {"FTQ", 16, true},
        {"G-BPW", 5, false},
        {"F-BPW", 5, false},
        {"G-SQNR", 6, false},
        {"16-SQNR", 7, false},
        {"RT-SQNR", 7, false},
        {"dSQNR", 6, false},
        {"MSE Red", 7, false},
        {"GGUF M=1", 9, false},
        {"FTQ M=1", 9, false},
        {"M=1 x", 6, false},
        {h_gm, 9, false},
        {h_fm, 9, false},
        {h_mx, 6, false},
        {"vs 16x16", 8, false},
    };
    print_rule(cols);
    std::vector<std::string> headers;
    for (const auto &c : cols) headers.push_back(c.header);
    print_row(cols, headers);
    print_rule(cols);

    double sum_dsqnr = 0.0, sum_d16 = 0.0, sum_log_mse = 0.0;
    double sum_log_m1 = 0.0, sum_log_mm = 0.0, sum_log_16m = 0.0;
    double sum_log_cpu1 = 0.0, sum_log_cpum = 0.0;
    int n_g = 0, n_cpu = 0;

    for (const LookupRow &r : rows) {
        const double dsqnr = r.sqrt - r.g_sqnr;
        const double d16 = r.sqrt - r.sq16;
        sum_dsqnr += dsqnr;
        sum_d16 += d16;
        sum_log_mse += std::log(std::pow(10.0, -dsqnr / 10.0));
        sum_log_16m += std::log(r.f16_mm / r.f_mm);
        if (r.g_ok) {
            sum_log_m1 += std::log(r.g_m1 / r.f_m1);
            sum_log_mm += std::log(r.g_mm / r.f_mm);
            ++n_g;
        }
        if (r.cpu_ok) {
            sum_log_cpu1 += std::log(r.cpu_g_1 / r.cpu_f_1);
            sum_log_cpum += std::log(r.cpu_g_m / r.cpu_f_m);
            ++n_cpu;
        }
        print_row(cols, {
            r.g_name,
            r.f_name,
            fmt_d(r.g_bpw, 3),
            fmt_d(r.f_bpw, 3),
            fmt_d(r.g_sqnr, 2),
            fmt_d(r.sq16, 2),
            fmt_d(r.sqrt, 2),
            fmt_signed(dsqnr, 2),
            fmt_signed(r.mse_red_pct, 1) + "%",
            r.g_ok ? fmt_us(r.g_m1) : "N/A",
            fmt_us(r.f_m1),
            r.g_ok ? fmt_x(r.g_m1 / r.f_m1) : "N/A",
            r.g_ok ? fmt_us(r.g_mm) : "N/A",
            fmt_us(r.f_mm),
            r.g_ok ? fmt_x(r.g_mm / r.f_mm) : "N/A",
            fmt_x(r.f16_mm / r.f_mm),
        });
    }
    print_rule(cols);

    const double n = double(rows.size());
    const double geomean_nmse_ratio = std::exp(sum_log_mse / n);
    std::printf("Units: SQNR/dSQNR in dB (exact on [%u, %u] sample), GGUF/FTQ latencies per lookup in cold VRAM ([%u, %u]). vs 16x16 = FTQ 16x16 / FTQ Row-Tile at M=%u.\n",
                sample_rows, dim, vocab, dim, prefill_m);
    std::printf("Summary: Mean dSQNR (RT-GGUF) = %+.2f dB (RT vs 16x16 = %+.2f dB) | Geomean MSE Ratio = %.2fx lower (-%.1f%%) | GPU Speedup: M=1 %.2fx, M=%u %.2fx (vs 16x16 M=%u: %.2fx)\n",
                sum_dsqnr / n, sum_d16 / n, 1.0 / geomean_nmse_ratio, (1.0 - geomean_nmse_ratio) * 100.0,
                n_g ? std::exp(sum_log_m1 / n_g) : 0.0, prefill_m, n_g ? std::exp(sum_log_mm / n_g) : 0.0,
                prefill_m, std::exp(sum_log_16m / n));
    if (n_cpu > 0) {
        std::printf("CPU (threads=%u) Geomean Speedup vs GGUF get_rows: M=1 %.2fx, M=%u %.2fx\n",
                    cfg.threads, n_cpu ? std::exp(sum_log_cpu1 / n_cpu) : 0.0,
                    prefill_m, n_cpu ? std::exp(sum_log_cpum / n_cpu) : 0.0);
    }
    std::fflush(stdout);

    ftq_pool_destroy(pool);
}

void run_moe_suite(
    uint32_t prefill_m, ggml_backend_t gpu_be, FtqGpuRunner &ftq_gpu,
    const char *gpu_desc, const std::string &dist_label, bool outlier, const BenchConfig &cfg) {
    ftq_pool *pool = nullptr;
    if (ftq_pool_create(cfg.threads, &pool) != FTQ_OK) {
        std::fprintf(stderr, "ftq_pool_create failed\n");
        std::exit(1);
    }

    const uint32_t gemm_flags = gemm_flags_for_mode(cfg.mode);
    const std::string src_label = cfg.blobs_dir.empty()
        ? (cfg.quality == FTQ_QUALITY_EXACT ? "cpu-exact" : (cfg.quality == FTQ_QUALITY_BALANCED ? "cpu-balanced" : "cpu-fast"))
        : "gpu-exact-blobs";

    auto run_subsuite = [&](const char *title, const char *rot_tag, uint32_t rows, uint32_t cols, uint32_t n_x_slots, bool is_out_side) {
        const auto w_sample = make_or_load_weights(rows, cols, outlier, cfg.seed, cfg.blobs_dir);
        const std::vector<uint32_t> tokens = {1u, prefill_m};
        const auto x_host = make_f32_vec(static_cast<size_t>(prefill_m) * n_x_slots * cols, is_out_side ? 0xBEEF2u : 0xBEEF1u);
        std::vector<std::vector<std::vector<int32_t>>> ids_gpu(2);
        for (size_t ti = 0; ti < 2; ++ti) {
            const uint32_t nt = tokens[ti];
            const uint32_t reps = moe_reps(nt);
            ids_gpu[ti].resize(reps);
            for (uint32_t r = 0; r < reps; ++r) {
                ids_gpu[ti][r] = make_moe_ids(nt, cfg.top_k, cfg.experts, 0xFACE0000ULL + ti * 1000u + r);
            }
        }

        const uint32_t rot_flag = is_out_side ? FTQ_FLAG_ROT_OUT_128 : FTQ_FLAG_ROT_IN_128;
        const uint32_t share_flags = gemm_flags | (is_out_side ? FTQ_MOE_KEEP_ROT_OUT : 0u);
        const uint64_t sseed = is_out_side ? 0xDEAD2222ULL : 0xDEAD1111ULL;

        struct MoeFtqCache {
            std::string name;
            double f_bpw = 0.0, sq_unrot = 0.0, sq_rot = 0.0, nmse_rot = 0.0;
            double per_1 = 0.0, per_m = 0.0, opt_1 = 0.0, opt_m = 0.0;
        };
        std::map<uint16_t, MoeFtqCache> ftq_cache;

        struct MoeRow {
            std::string g_name, f_name;
            double g_bpw = 0.0, f_bpw = 0.0, g_sqnr = 0.0, u_sqnr = 0.0, r_sqnr = 0.0, mse_red_pct = 0.0;
            bool g_ok = true;
            double g_1 = 0.0, opt_1 = 0.0, per_1 = 0.0;
            double g_m = 0.0, opt_m = 0.0, per_m = 0.0;
        };
        std::vector<MoeRow> out_rows;

        for (const GgufFtqPair &pair : kPairs) {
            if (ftq_cache.find(pair.ftq_rate_q3) == ftq_cache.end()) {
                const auto su = load_or_encode_ftq_sample(
                    cfg.blobs_dir, "unrot", rows, cols, pair.ftq_rate_q3, 0u, cfg.quality,
                    is_out_side ? 0x2222u : 0x1111u, w_sample, pool, cfg.threads);
                const auto sr = load_or_encode_ftq_sample(
                    cfg.blobs_dir, rot_tag, rows, cols, pair.ftq_rate_q3, rot_flag, cfg.quality,
                    sseed, w_sample, pool, cfg.threads);

                const auto pk_per = make_moe_pack_from_blob(sr.blob, cfg.experts, false);
                const auto pk_sh  = make_moe_pack_from_blob(sr.blob, cfg.experts, true);

                const auto t_per = ftq_gpu.bench_moe_gemm(
                    cfg.experts, pk_per, rows, cols, n_x_slots, cfg.top_k, tokens,
                    gemm_flags, false, false, x_host, ids_gpu, cfg.warmup, cfg.iters);
                const auto t_sh = ftq_gpu.bench_moe_gemm(
                    cfg.experts, pk_sh, rows, cols, n_x_slots, cfg.top_k, tokens,
                    share_flags, !is_out_side, is_out_side, x_host, ids_gpu, cfg.warmup, cfg.iters);

                MoeFtqCache fc;
                fc.name = ftq_short_name(pair.ftq_rate_q3, is_out_side ? "_KRO" : "_SH");
                fc.f_bpw = sr.q.bpw;
                fc.sq_unrot = su.q.sqnr_db();
                fc.sq_rot = sr.q.sqnr_db();
                fc.nmse_rot = sr.q.nmse();
                fc.per_1 = t_per[0].min_us;
                fc.per_m = t_per[1].min_us;
                fc.opt_1 = t_sh[0].min_us;
                fc.opt_m = t_sh[1].min_us;
                ftq_cache.emplace(pair.ftq_rate_q3, std::move(fc));
            }

            const auto g_sample = prepare_gguf_sample(w_sample, rows, cols, pair.gguf_type);
            const auto g_res = bench_ggml_moe_gpu(
                gpu_be, ftq_gpu, g_sample, cfg.experts, rows, cols,
                n_x_slots, cfg.top_k, tokens, x_host, ids_gpu, cfg.warmup, cfg.iters);

            const MoeFtqCache &fc = ftq_cache.at(pair.ftq_rate_q3);
            MoeRow r;
            r.g_name = upper_gguf_name(g_sample.eff_type);
            r.f_name = fc.name;
            r.g_bpw = g_sample.q.bpw;
            r.f_bpw = fc.f_bpw;
            r.g_sqnr = g_sample.q.sqnr_db();
            r.u_sqnr = fc.sq_unrot;
            r.r_sqnr = fc.sq_rot;
            r.mse_red_pct = 100.0 * (1.0 - fc.nmse_rot / g_sample.q.nmse());
            r.g_ok = g_res[0].supported && g_res[1].supported;
            r.g_1 = g_res[0].min_us;
            r.g_m = g_res[1].min_us;
            r.opt_1 = fc.opt_1;
            r.opt_m = fc.opt_m;
            r.per_1 = fc.per_1;
            r.per_m = fc.per_m;
            out_rows.push_back(std::move(r));
        }

#ifdef FTQ_BENCH_USE_METAL
        const char *be_name = "Metal";
#else
        const char *be_name = "CUDA";
#endif
        std::printf("\nBenchmark: %s (%s) | Suite: %s (E=%u top%u, [%u,%u]) | Dist: %s | Source: %s | Mode: %s | Prefill M=%u | Cold=%uMB\n",
                    gpu_desc, be_name, title, cfg.experts, cfg.top_k, rows, cols,
                    dist_label.c_str(), src_label.c_str(), mode_name(cfg.mode), prefill_m, cfg.cold_mb);

        const std::string h_opt = is_out_side ? "FTQ-keepRO" : "FTQ-shared";
        const std::string h_gm = "GGUF M=" + std::to_string(prefill_m);
        const std::string h_mx = "M=" + std::to_string(prefill_m) + " x";
        const std::vector<ColSpec> tcols = {
            {"GGUF", 7, true},
            {"FTQ", 16, true},
            {"G-BPW", 5, false},
            {"F-BPW", 5, false},
            {"G-SQNR", 6, false},
            {"U-SQNR", 6, false},
            {"R-SQNR", 6, false},
            {"dSQNR", 6, false},
            {"MSE Red", 7, false},
            {"GGUF M=1", 8, false},
            {h_opt, 10, false},
            {"M=1 x", 6, false},
            {"vs perE", 7, false},
            {h_gm, 9, false},
            {h_opt + " M", 12, false},
            {h_mx, 6, false},
            {"M vs pE", 7, false},
        };
        print_rule(tcols);
        std::vector<std::string> headers;
        for (const auto &c : tcols) headers.push_back(c.header);
        print_row(tcols, headers);
        print_rule(tcols);

        double sum_dsqnr = 0.0, sum_log_mse = 0.0;
        double sum_log_g1 = 0.0, sum_log_gm = 0.0, sum_log_p1 = 0.0, sum_log_pm = 0.0;
        int n_g = 0;

        for (const MoeRow &r : out_rows) {
            const double dsqnr = r.r_sqnr - r.g_sqnr;
            sum_dsqnr += dsqnr;
            sum_log_mse += std::log(std::pow(10.0, -dsqnr / 10.0));
            sum_log_p1 += std::log(r.per_1 / r.opt_1);
            sum_log_pm += std::log(r.per_m / r.opt_m);
            if (r.g_ok) {
                sum_log_g1 += std::log(r.g_1 / r.opt_1);
                sum_log_gm += std::log(r.g_m / r.opt_m);
                ++n_g;
            }
            print_row(tcols, {
                r.g_name,
                r.f_name,
                fmt_d(r.g_bpw, 3),
                fmt_d(r.f_bpw, 3),
                fmt_d(r.g_sqnr, 2),
                fmt_d(r.u_sqnr, 2),
                fmt_d(r.r_sqnr, 2),
                fmt_signed(dsqnr, 2),
                fmt_signed(r.mse_red_pct, 1) + "%",
                r.g_ok ? fmt_us(r.g_1) : "N/A",
                fmt_us(r.opt_1),
                r.g_ok ? fmt_x(r.g_1 / r.opt_1) : "N/A",
                fmt_x(r.per_1 / r.opt_1),
                r.g_ok ? fmt_us(r.g_m) : "N/A",
                fmt_us(r.opt_m),
                r.g_ok ? fmt_x(r.g_m / r.opt_m) : "N/A",
                fmt_x(r.per_m / r.opt_m),
            });
        }
        print_rule(tcols);

        const double n = double(out_rows.size());
        const double geomean_nmse = std::exp(sum_log_mse / n);
        std::printf("Units: SQNR/dSQNR in dB (U=unrot, R=shared rot, dSQNR=R-G), latencies in cold VRAM per routed MoE call.\n");
        std::printf("Summary: Mean dSQNR = %+.2f dB | Geomean MSE Ratio = %.2fx lower (-%.1f%%) | Speedup vs GGUF: M=1 %.2fx, M=%u %.2fx | vs per-expert: M=1 %.2fx, M=%u %.2fx\n",
                    sum_dsqnr / n, 1.0 / geomean_nmse, (1.0 - geomean_nmse) * 100.0,
                    n_g ? std::exp(sum_log_g1 / n_g) : 0.0, prefill_m, n_g ? std::exp(sum_log_gm / n_g) : 0.0,
                    std::exp(sum_log_p1 / n), prefill_m, std::exp(sum_log_pm / n));
        std::fflush(stdout);
    };

    run_subsuite("MoE Shared ROT_IN (gate/up)", "rotin", cfg.moe_rows, cfg.moe_cols, 1u, false);
    const uint32_t out_r = cfg.custom_moe_shape ? cfg.moe_rows : cfg.moe_cols;
    const uint32_t out_c = cfg.custom_moe_shape ? cfg.moe_cols : cfg.moe_rows;
    run_subsuite("MoE Shared ROT_OUT + KEEP_ROT_OUT (down)", "rotout", out_r, out_c, cfg.top_k, true);

    ftq_pool_destroy(pool);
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
            else if (v == "embed") cfg.suite = ftq_gguf_bench::SuiteKind::Embed;
            else if (v == "ngram") cfg.suite = ftq_gguf_bench::SuiteKind::Ngram;
            else if (v == "moe") cfg.suite = ftq_gguf_bench::SuiteKind::Moe;
            else { std::fprintf(stderr, "Invalid --suite: %s\n", v.c_str()); return 1; }
        } else if (a == "--blobs-dir") {
            cfg.blobs_dir = need_val("--blobs-dir");
        } else if (a == "--dist") {
            const std::string v = need_val("--dist");
            if (v != "gaussian" && v != "outlier") {
                std::fprintf(stderr, "Invalid --dist: %s\n", v.c_str()); return 1;
            }
            cfg.dist = v;
        } else if (a == "--quality") {
            const std::string v = need_val("--quality");
            if (v == "fast") cfg.quality = FTQ_QUALITY_FAST;
            else if (v == "balanced") cfg.quality = FTQ_QUALITY_BALANCED;
            else if (v == "exact") cfg.quality = FTQ_QUALITY_EXACT;
            else { std::fprintf(stderr, "Invalid --quality: %s\n", v.c_str()); return 1; }
        } else if (a == "--rot-in") {
            cfg.rot_in = true;
        } else if (a == "--no-rot-in") {
            cfg.rot_in = false;
        } else if (a == "--prefill") {
            cfg.prefill = uint32_t(std::strtoul(need_val("--prefill").c_str(), nullptr, 10));
        } else if (a == "--vocab") {
            cfg.vocab = uint32_t(std::strtoul(need_val("--vocab").c_str(), nullptr, 10));
        } else if (a == "--dim") {
            cfg.dim = uint32_t(std::strtoul(need_val("--dim").c_str(), nullptr, 10));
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

    if (!cfg.blobs_dir.empty() && cfg.suite == ftq_gguf_bench::SuiteKind::All) {
        std::fprintf(stderr, "When --blobs-dir is set, pass --suite embed, --suite ngram, or --suite moe.\n");
        return 1;
    }

    std::string dist_label = (cfg.dist == "outlier") ? "outlier(1%x10)" : "gaussian";
    bool outlier = (cfg.dist == "outlier");
    bool rot_in_on = cfg.rot_in;
    if (!cfg.blobs_dir.empty()) {
        const std::string meta_dist = ftq_gguf_bench::read_meta_value(cfg.blobs_dir, "dist");
        if (meta_dist == "outlier") {
            dist_label = "outlier(1%x10)";
            outlier = true;
        } else if (meta_dist == "gaussian") {
            dist_label = "gaussian";
            outlier = false;
        }
        const std::string meta_rot = ftq_gguf_bench::read_meta_value(cfg.blobs_dir, "rot_in");
        if (meta_rot == "1" || meta_rot == "true") rot_in_on = true;
        else if (meta_rot == "0" || meta_rot == "false") rot_in_on = false;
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

    if (cfg.suite == ftq_gguf_bench::SuiteKind::All || cfg.suite == ftq_gguf_bench::SuiteKind::Embed) {
        const uint32_t v = cfg.vocab ? cfg.vocab : 151936u;
        const uint32_t d = cfg.dim ? cfg.dim : 2048u;
        const uint32_t m = cfg.prefill ? cfg.prefill : 512u;
        ftq_gguf_bench::run_lookup_suite("Row-Tile Embed", v, d, m, gpu_be, cpu_be, ftq_gpu, gpu_desc, dist_label, outlier, rot_in_on, cfg);
    }
    if (cfg.suite == ftq_gguf_bench::SuiteKind::All || cfg.suite == ftq_gguf_bench::SuiteKind::Ngram) {
        const uint32_t v = cfg.vocab ? cfg.vocab : 262144u;
        const uint32_t d = cfg.dim ? cfg.dim : 512u;
        const uint32_t m = cfg.prefill ? cfg.prefill : 512u;
        ftq_gguf_bench::run_lookup_suite("Row-Tile N-gram", v, d, m, gpu_be, cpu_be, ftq_gpu, gpu_desc, dist_label, outlier, rot_in_on, cfg);
    }
    if (cfg.suite == ftq_gguf_bench::SuiteKind::All || cfg.suite == ftq_gguf_bench::SuiteKind::Moe) {
        const uint32_t m = cfg.prefill ? cfg.prefill : 256u;
        ftq_gguf_bench::run_moe_suite(m, gpu_be, ftq_gpu, gpu_desc, dist_label, outlier, cfg);
    }

    if (cpu_be) ggml_backend_free(cpu_be);
    ggml_backend_free(gpu_be);
    return 0;
}
