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
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace ftq_gguf_bench {

enum class SuiteKind { All, Embed, Ngram, Moe };
enum class GemmMode { W8A8, Fp16, F32 };

struct BenchConfig {
    SuiteKind suite = SuiteKind::All;
    GemmMode mode = GemmMode::W8A8;

    uint32_t prefill = 0u; // 0 = auto (512 for embed/ngram, 256 for moe)
    uint32_t vocab = 0u;   // 0 = auto (151936 for embed, 262144 for ngram)
    uint32_t dim = 0u;     // 0 = auto (2048 for embed, 512 for ngram)

    uint32_t experts = 64u;
    uint32_t top_k = 8u;
    uint32_t moe_rows = 1024u;
    uint32_t moe_cols = 2048u;
    bool custom_moe_shape = false;

    std::string blobs_dir;
    std::string dist = "gaussian";
    uint32_t quality = FTQ_QUALITY_FAST;
    bool rot_in = false;
    uint32_t seed = 42u;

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

constexpr GgufFtqPair kPairs[] = {
    {GGML_TYPE_IQ1_S,   12},
    {GGML_TYPE_IQ1_M,   14},
    {GGML_TYPE_IQ2_XXS, 16},
    {GGML_TYPE_IQ2_XS,  18},
    {GGML_TYPE_IQ2_S,   20},
    {GGML_TYPE_Q2_K,    21},
    {GGML_TYPE_IQ3_XXS, 24},
    {GGML_TYPE_IQ3_S,   27},
    {GGML_TYPE_Q3_K,    27},
    {GGML_TYPE_IQ4_XS,  34},
    {GGML_TYPE_Q4_0,    36},
    {GGML_TYPE_IQ4_NL,  36},
    {GGML_TYPE_Q4_K,    36},
    {GGML_TYPE_Q5_0,    44},
    {GGML_TYPE_Q5_K,    44},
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

inline std::string ftq_short_name(uint16_t rate_q3, const char *suffix = "") {
    std::ostringstream oss;
    oss << "FTQ_" << std::fixed << std::setprecision(3) << (double(rate_q3) / 8.0) << "_"
        << (rate_q3 >= FTQ_DEFAULT_FP16_LUT_MIN_RATE_Q3 ? "F16" : "I8") << suffix;
    return oss.str();
}

inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct OwnedReplicatedFtq {
    ftq_format fmt{};
    std::vector<uint8_t> payload;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> custom_lut;
    std::vector<uint8_t> signs_in;
    std::vector<uint8_t> signs_out;
    ftq_tensor view{};
};

inline OwnedReplicatedFtq replicate_ftq_rows(const ftq_tensor &src, uint32_t target_rows) {
    OwnedReplicatedFtq out;
    out.fmt = src.fmt;
    out.fmt.rows = target_rows;

    ftq_buffer_sizes src_sz{}, dst_sz{};
    if (ftq_encode_sizes(&src.fmt, nullptr, &src_sz) != FTQ_OK ||
        ftq_encode_sizes(&out.fmt, nullptr, &dst_sz) != FTQ_OK) {
        std::fprintf(stderr, "ftq_encode_sizes failed in replicate_ftq_rows\n");
        std::exit(2);
    }

    const bool row_tile = (src.fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t src_tr = row_tile ? src_sz.padded_rows : (src_sz.padded_rows / FTQ_TILE_DIM);
    const uint32_t dst_tr = row_tile ? dst_sz.padded_rows : (dst_sz.padded_rows / FTQ_TILE_DIM);
    const size_t src_tr_bytes = static_cast<size_t>(src.payload_bytes) / src_tr;
    out.payload.resize(static_cast<size_t>(dst_sz.payload_bytes));
    for (uint32_t tr = 0; tr < dst_tr; ++tr) {
        std::memcpy(out.payload.data() + size_t(tr) * src_tr_bytes,
                    src.payload + size_t(tr % src_tr) * src_tr_bytes,
                    src_tr_bytes);
    }

    const size_t scale_elem_bytes = (src.fmt.scale_kind == FTQ_SCALE_FP32) ? 4u : 2u;
    const size_t src_scale_bytes = static_cast<size_t>(src.scales_bytes);
    out.scales.resize(static_cast<size_t>(dst_sz.scales_bytes));
    const size_t copy_rows_bytes = static_cast<size_t>(src.fmt.rows) * scale_elem_bytes;
    for (size_t off = 0; off < out.scales.size(); off += copy_rows_bytes) {
        const size_t take = std::min(copy_rows_bytes, out.scales.size() - off);
        std::memcpy(out.scales.data() + off,
                    static_cast<const uint8_t *>(src.scales),
                    std::min(take, src_scale_bytes));
    }

    const void *lut_ptr = nullptr;
    if (src.fmt.flags & FTQ_FLAG_CUSTOM_LUT) {
        const size_t lbytes = ftq_lut_byte_size(src.fmt.lut_kind);
        out.custom_lut.resize(lbytes);
        std::memcpy(out.custom_lut.data(), src.lut, lbytes);
        lut_ptr = out.custom_lut.data();
    } else {
        lut_ptr = ftq_builtin_lut_resolve(out.fmt.lut_kind, out.fmt.lut_id, out.fmt.lut_version);
    }

    if (dst_sz.signs_in_bytes > 0u && src.signs_in) {
        out.signs_in.assign(src.signs_in, src.signs_in + src_sz.signs_in_bytes);
    }
    if (dst_sz.signs_out_bytes > 0u && src.signs_out) {
        out.signs_out.resize(static_cast<size_t>(dst_sz.signs_out_bytes));
        for (size_t off = 0; off < out.signs_out.size(); off += size_t(src_sz.signs_out_bytes)) {
            const size_t take = std::min(size_t(src_sz.signs_out_bytes), out.signs_out.size() - off);
            std::memcpy(out.signs_out.data() + off, src.signs_out, take);
        }
    }

    out.view.fmt = out.fmt;
    out.view.payload = out.payload.data();
    out.view.payload_bytes = out.payload.size();
    out.view.scales = out.scales.data();
    out.view.scales_bytes = out.scales.size();
    out.view.lut = lut_ptr;
    out.view.signs_in = out.signs_in.empty() ? nullptr : out.signs_in.data();
    out.view.signs_out = out.signs_out.empty() ? nullptr : out.signs_out.data();
    out.view.row_meta = nullptr;

    if (ftq_tensor_validate(&out.view) != FTQ_OK) {
        std::fprintf(stderr, "replicate_ftq_rows produced invalid tensor\n");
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

inline std::vector<uint8_t> serialize_ftq_blob(const ftq_tensor &tv) {
    uint64_t bsz = 0;
    if (ftq_blob_size(&tv, &bsz) != FTQ_OK) {
        std::fprintf(stderr, "ftq_blob_size failed\n");
        std::exit(2);
    }
    std::vector<uint8_t> out(static_cast<size_t>(bsz));
    uint64_t written = 0;
    if (ftq_blob_write(&tv, out.data(), bsz, &written) != FTQ_OK || written != bsz) {
        std::fprintf(stderr, "ftq_blob_write failed\n");
        std::exit(2);
    }
    return out;
}

inline MoeBlobPack make_moe_pack_from_blob(
    const std::vector<uint8_t> &base_blob, uint32_t n_slots, bool share_signs) {
    ftq_tensor tv{};
    if (ftq_blob_read(base_blob.data(), base_blob.size(), &tv) != FTQ_OK) {
        std::fprintf(stderr, "ftq_blob_read failed in make_moe_pack_from_blob\n");
        std::exit(2);
    }
    ftq_buffer_sizes sz{};
    ftq_encode_sizes(&tv.fmt, nullptr, &sz);

    MoeBlobPack pack;
    pack.pr_max = sz.padded_rows;
    pack.pc_max = sz.padded_cols;
    pack.headers64.resize(static_cast<size_t>(n_slots) * 64u);

    std::vector<uint8_t> flipped_in, flipped_out;
    std::vector<uint8_t> alt_blob = base_blob;
    if (!share_signs) {
        ftq_tensor tv_alt = tv;
        if (sz.signs_in_bytes > 0u && tv.signs_in) {
            flipped_in.assign(tv.signs_in, tv.signs_in + sz.signs_in_bytes);
            flipped_in[0] ^= 0x01u;
            tv_alt.signs_in = flipped_in.data();
        }
        if (sz.signs_out_bytes > 0u && tv.signs_out) {
            flipped_out.assign(tv.signs_out, tv.signs_out + sz.signs_out_bytes);
            flipped_out[0] ^= 0x01u;
            tv_alt.signs_out = flipped_out.data();
        }
        alt_blob = serialize_ftq_blob(tv_alt);
    }

    for (uint32_t s = 0; s < n_slots; ++s) {
        const std::vector<uint8_t> &src = (!share_signs && (s & 1u)) ? alt_blob : base_blob;
        std::memcpy(pack.headers64.data() + size_t(s) * 64u, src.data(), 64u);
        pack.blobs.insert(pack.blobs.end(), src.begin(), src.end());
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
