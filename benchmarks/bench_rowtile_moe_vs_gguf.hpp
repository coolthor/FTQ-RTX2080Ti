// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_BENCH_ROWTILE_MOE_VS_GGUF_HPP
#define FTQ_BENCH_ROWTILE_MOE_VS_GGUF_HPP

#include "ftq/ftq.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace ftq_gguf_bench {

enum class SuiteKind { All, RowTile, MoeRot };
enum class GemmMode { W8A8, Fp16, F32 };

struct BenchConfig {
    SuiteKind suite = SuiteKind::All;
    GemmMode mode = GemmMode::W8A8;

    uint32_t vocab = 151936u;
    uint32_t dim = 2048u;
    std::vector<uint32_t> batches = {1u, 8u, 32u, 128u, 512u, 2048u};

    uint32_t experts = 64u;
    uint32_t top_k = 8u;
    uint32_t moe_rows = 1024u;
    uint32_t moe_cols = 2048u;
    std::vector<uint32_t> tokens = {1u, 4u, 16u, 64u, 256u};
    bool custom_moe_shape = false;

    uint32_t threads = 4u;
    uint32_t warmup = 3u;
    uint32_t iters = 10u;
    uint32_t cold_mb = 256u;
    int gpu = 0;
    bool skip_cpu = false;
};

struct GgufFtqPair {
    ggml_type gguf_type;
    uint16_t ftq_rate_q3;
};

constexpr GgufFtqPair kRowTilePairs[] = {
    {GGML_TYPE_IQ2_XXS, 16},
    {GGML_TYPE_Q2_K,    21},
    {GGML_TYPE_IQ3_XXS, 24},
    {GGML_TYPE_Q3_K,    27},
    {GGML_TYPE_Q4_0,    36},
    {GGML_TYPE_Q4_K,    36},
    {GGML_TYPE_Q5_K,    44},
    {GGML_TYPE_Q6_K,    52},
    {GGML_TYPE_Q8_0,    64},
    {GGML_TYPE_F16,     0}, // F16 reference baseline (no FTQ pairing)
};

constexpr GgufFtqPair kMoePairs[] = {
    {GGML_TYPE_Q2_K,    21},
    {GGML_TYPE_IQ3_XXS, 24},
    {GGML_TYPE_Q3_K,    27},
    {GGML_TYPE_Q4_K,    36},
    {GGML_TYPE_Q6_K,    52},
    {GGML_TYPE_Q8_0,    64},
};

struct TimingStats {
    bool supported = true;
    double min_us = 0.0;
    double median_us = 0.0;
    uint64_t bytes = 0u;
    double bpw = 0.0;
};

inline TimingStats summarize_timings(std::vector<double> &samples_us, uint64_t bytes = 0u, double bpw = 0.0) {
    TimingStats s{};
    if (samples_us.empty()) {
        s.supported = false;
        return s;
    }
    std::sort(samples_us.begin(), samples_us.end());
    s.min_us = samples_us.front();
    const size_t n = samples_us.size();
    s.median_us = (n & 1u) ? samples_us[n / 2u]
                           : 0.5 * (samples_us[n / 2u - 1u] + samples_us[n / 2u]);
    s.bytes = bytes;
    s.bpw = bpw;
    return s;
}

inline uint32_t gemm_flags_for_mode(GemmMode m) {
    switch (m) {
        case GemmMode::W8A8: return FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
        case GemmMode::Fp16: return FTQ_GEMM_ALLOW_FP16;
        case GemmMode::F32:  return FTQ_GEMM_DEFAULT;
    }
    return FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
}

inline const char *mode_name(GemmMode m) {
    switch (m) {
        case GemmMode::W8A8: return "w8a8";
        case GemmMode::Fp16: return "fp16";
        case GemmMode::F32:  return "f32";
    }
    return "w8a8";
}

inline std::string upper_gguf_name(ggml_type t) {
    std::string s = ggml_type_name(t);
    for (char &ch : s) {
        if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
    }
    return s;
}

inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t mant = u & 0x007FFFFFu;
    const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

inline void fill_pattern(uint8_t *dst, size_t bytes, uint64_t seed) {
    uint64_t rng = seed ^ 0xA0761D6478BD642FULL;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        const uint64_t v = splitmix64(rng);
        std::memcpy(dst + i, &v, 8);
    }
    if (i < bytes) {
        const uint64_t v = splitmix64(rng);
        std::memcpy(dst + i, &v, bytes - i);
    }
}

struct SynthFtqTensor {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint16_t> scales_f16;
    std::vector<uint8_t> signs_in;
    std::vector<uint8_t> signs_out;
    ftq_tensor view{};
};

inline SynthFtqTensor make_synth_ftq_tensor(
    uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags,
    uint64_t payload_seed, uint64_t signs_in_seed, uint64_t signs_out_seed) {
    SynthFtqTensor t;
    ftq_format_init(&t.fmt, rows, cols, rate_q3);
    t.fmt.flags = flags;
    t.fmt.lut_kind = ftq_default_lut_kind(rate_q3);
    t.fmt.lut_id = FTQ_LUT_ID_GAUSS_FIB;
    t.fmt.lut_version = FTQ_LUT_VER_V1;
    t.fmt.scale_kind = FTQ_SCALE_FP16;

    ftq_rate_spec rspec{};
    if (ftq_rate_info(rate_q3, &rspec) == FTQ_OK && rspec.fine_bits > 0u &&
        (t.fmt.lut_kind == FTQ_LUT_INT8_1024 || t.fmt.lut_kind == FTQ_LUT_INT8_512)) {
        const long hs = std::max<long>(1l, std::lrintf(rspec.default_delta * 32.0f));
        t.fmt.fine_delta = float(hs) / 32.0f;
    }

    ftq_buffer_sizes sz{};
    const ftq_status st = ftq_encode_sizes(&t.fmt, nullptr, &sz);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_encode_sizes failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }

    t.payload.resize(static_cast<size_t>(sz.payload_bytes));
    fill_pattern(t.payload.data(), t.payload.size(), payload_seed);

    t.scales_f16.resize(static_cast<size_t>(sz.scales_bytes / sizeof(uint16_t)));
    for (size_t i = 0; i < t.scales_f16.size(); ++i) {
        t.scales_f16[i] = f32_to_f16_bits(0.25f + 0.0625f * float(i % 13u));
    }

    if (sz.signs_in_bytes > 0) {
        t.signs_in.resize(static_cast<size_t>(sz.signs_in_bytes));
        fill_pattern(t.signs_in.data(), t.signs_in.size(), signs_in_seed);
    }
    if (sz.signs_out_bytes > 0) {
        t.signs_out.resize(static_cast<size_t>(sz.signs_out_bytes));
        fill_pattern(t.signs_out.data(), t.signs_out.size(), signs_out_seed);
    }

    t.view.fmt = t.fmt;
    t.view.payload = t.payload.data();
    t.view.payload_bytes = t.payload.size();
    t.view.scales = t.scales_f16.data();
    t.view.scales_bytes = t.scales_f16.size() * sizeof(uint16_t);
    t.view.lut = ftq_builtin_lut_resolve(t.fmt.lut_kind, t.fmt.lut_id, t.fmt.lut_version);
    t.view.signs_in = t.signs_in.empty() ? nullptr : t.signs_in.data();
    t.view.signs_out = t.signs_out.empty() ? nullptr : t.signs_out.data();
    t.view.row_meta = nullptr;
    return t;
}

inline std::vector<uint8_t> serialize_ftq_blob(const ftq_tensor &tv) {
    uint64_t bsz = 0;
    ftq_status st = ftq_blob_size(&tv, &bsz);
    if (st != FTQ_OK) {
        std::fprintf(stderr, "ftq_blob_size failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    std::vector<uint8_t> out(static_cast<size_t>(bsz));
    uint64_t written = 0;
    st = ftq_blob_write(&tv, out.data(), bsz, &written);
    if (st != FTQ_OK || written != bsz) {
        std::fprintf(stderr, "ftq_blob_write failed: %s\n", ftq_strerror(st));
        std::exit(2);
    }
    return out;
}

struct MoeBlobPack {
    std::vector<uint8_t> blobs;
    std::vector<uint8_t> headers64;
    uint32_t pr_max = 0;
    uint32_t pc_max = 0;
};

inline MoeBlobPack build_moe_blob_pack(
    uint32_t n_slots, uint32_t rows, uint32_t cols, uint16_t rate_q3,
    uint32_t flags, bool share_signs, uint64_t seed_base) {
    MoeBlobPack pack;
    pack.headers64.resize(static_cast<size_t>(n_slots) * 64u);
    for (uint32_t s = 0; s < n_slots; ++s) {
        const uint64_t p_seed = seed_base ^ (uint64_t(s + 1u) * 0x517CC1B727220A95ULL);
        const uint64_t si_seed = share_signs ? (seed_base ^ 0x1111222233334444ULL) : p_seed;
        const uint64_t so_seed = share_signs ? (seed_base ^ 0x5555666677778888ULL) : (p_seed ^ 0x9999AAAABBBBCCCCULL);
        SynthFtqTensor t = make_synth_ftq_tensor(rows, cols, rate_q3, flags, p_seed, si_seed, so_seed);
        ftq_buffer_sizes sz{};
        ftq_encode_sizes(&t.fmt, nullptr, &sz);
        if (sz.padded_rows > pack.pr_max) pack.pr_max = sz.padded_rows;
        if (sz.padded_cols > pack.pc_max) pack.pc_max = sz.padded_cols;
        std::vector<uint8_t> blob = serialize_ftq_blob(t.view);
        std::memcpy(pack.headers64.data() + size_t(s) * 64u, blob.data(), 64u);
        pack.blobs.insert(pack.blobs.end(), blob.begin(), blob.end());
    }
    return pack;
}

inline std::vector<int32_t> make_row_ids(uint32_t vocab, uint32_t n_rows, uint64_t seed) {
    std::vector<int32_t> ids(n_rows);
    uint64_t rng = seed ^ 0x243F6A8885A308D3ULL;
    for (uint32_t i = 0; i < n_rows; ++i) {
        ids[i] = int32_t(splitmix64(rng) % uint64_t(vocab));
    }
    return ids;
}

inline std::vector<int32_t> make_moe_ids(uint32_t n_tokens, uint32_t top_k, uint32_t n_experts, uint64_t seed) {
    std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
    uint64_t rng = seed ^ 0x13198A2E03707344ULL;
    const uint32_t step = (n_experts > top_k) ? std::max<uint32_t>(1u, (n_experts - 1u) / top_k) : 1u;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t base = uint32_t(splitmix64(rng) % n_experts);
        for (uint32_t k = 0; k < top_k; ++k) {
            ids[size_t(t) * top_k + k] = int32_t((base + k * step) % n_experts);
        }
    }
    return ids;
}

inline std::vector<float> make_f32_vec(size_t n, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t rng = seed ^ 0xA4093822299F31D0ULL;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = uint32_t(splitmix64(rng) >> 40);
        v[i] = (float(r) * (1.0f / 16777216.0f)) - 0.5f;
    }
    return v;
}

inline uint32_t get_rows_reps(uint32_t n_rows) {
    if (n_rows <= 32u) return 32u;
    if (n_rows <= 128u) return 16u;
    if (n_rows <= 512u) return 8u;
    return 4u;
}

inline uint32_t moe_reps(uint32_t n_tokens) {
    if (n_tokens <= 4u) return 16u;
    if (n_tokens <= 64u) return 4u;
    return 2u;
}

inline double payload_mib(uint64_t bytes) {
    return double(bytes) / (1024.0 * 1024.0);
}

struct FtqGpuRunner {
    struct Impl;
    Impl *impl = nullptr;

    ~FtqGpuRunner();
    bool init(int gpu, uint32_t cold_mb);
    void flush_gpu(uint32_t seed);

    std::vector<TimingStats> bench_get_rows(
        const ftq_tensor &t,
        const std::vector<uint32_t> &batches,
        const std::vector<std::vector<std::vector<int32_t>>> &ids_per_batch_rep,
        uint32_t warmup,
        uint32_t iters);

    std::vector<TimingStats> bench_moe_gemm(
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
        uint32_t iters);
};

} // namespace ftq_gguf_bench

#endif // FTQ_BENCH_ROWTILE_MOE_VS_GGUF_HPP
