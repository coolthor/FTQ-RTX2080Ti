// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_moe(void) {
    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "moe cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "moe stream create");

    /* 9b. MoE ftq_cuda_moe_table_from_device_blobs & ftq_cuda_moe_gemm_f32_device */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        /* Build 16 heterogeneous experts (R=64, C=128) covering all LUTs, rates, var-rate, custom, rotations, overflow, and large fine_delta */
        const uint32_t E = 16u, R = 64u, C = 128u;
        std::vector<SynthTensor> synth_holders;
        std::vector<ftq::OwnedTensor> enc_holders;
        synth_holders.reserve(8);
        enc_holders.reserve(16);
        std::vector<ftq_tensor> slot_views(E);
        std::vector<bool> slot_is_w8a8(E, false);
        std::vector<bool> slot_is_fp16_safe(E, true);
        std::vector<float> W((size_t)R * C);
        std::mt19937 rng_m(9001u);
        std::normal_distribution<float> nd_m(0.0f, 0.25f);

        for (uint32_t e = 0; e < E; ++e) {
            for (float &v : W) v = nd_m(rng_m);
            if (e < 4u) {
                const uint16_t rs[4] = {16u, 22u, 32u, 44u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, rs[e], 0u, FTQ_QUALITY_FAST, &pool, &eo,
                                                      (e == 1u) ? FTQ_LUT_INT8_512 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 7u) {
                const uint32_t rots[3] = {FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, rots[e - 4u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e < 10u) {
                const uint32_t rflags[3] = {0u, FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 40u, rflags[e - 7u], FTQ_QUALITY_FAST,
                                                      &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = false; /* FP16 LUT tier */
            } else if (e == 10u) {
                uint16_t mix_q3[4] = {16u, 32u, 44u, 22u};
                ftq_encode_opts vo = eo;
                vo.row_rates_q3 = mix_q3;
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, 32u, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST,
                                                      &pool, &vo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            } else if (e == 11u) {
                synth_holders.push_back(make_synth_tensor(R, C, 32u, FTQ_LUT_INT8_1024, 0.1f, 95, 700u + e));
                slot_views[e] = synth_holders.back().view; /* off-grid custom LUT -> !w8a8 */
                slot_is_w8a8[e] = false;
            } else if (e == 12u) {
                /* Crafted +159 overflow expert: fine_delta=1.0 (half_step=32), lut=127, scale=2.0 -> 159 * (1/64) * 2.0 = +4.96875 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u); /* nc=40, fb=1 */
                st.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_INT8_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                st.fmt.fine_delta = 1.0f;
#else
                st.fmt.fine_delta = 0.13f; /* Off-grid non-W8A8 fallback when payload overflow verification is OFF */
#endif
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                ftq_rate_spec sp28{};
                ftq_rate_info(28u, &sp28);
                st.payload.assign(bsz.payload_bytes, 0u);
                uint16_t log_bit = 0x0004u; /* col 2 = +159 */
                std::memcpy(st.payload.data() + size_t(sp28.coarse_words) * 4u, &log_bit, 2);
                /* Fill tiles beyond (0,0) and LUT entries beyond state 0 with well-conditioned zero-mean data */
                uint64_t rng12 = 0x517cc1b727220a95ULL;
                for (size_t i = size_t(sp28.tile_bytes); i < st.payload.size(); ++i) {
                    rng12 ^= rng12 >> 12;
                    rng12 ^= rng12 << 25;
                    rng12 ^= rng12 >> 27;
                    st.payload[i] = uint8_t((rng12 * 0x2545F4914F6CDD1DULL) >> 56);
                }
                st.custom_lut.resize(bsz.lut_bytes);
                std::fill_n(st.custom_lut.begin(), std::min<size_t>(4u, bsz.lut_bytes), uint8_t(127u));
                for (size_t i = 4u; i < bsz.lut_bytes; ++i) {
                    st.custom_lut[i] = uint8_t((i * 37u + 11u) % 128u); /* Positive-quadrant INT8 magnitudes [0..127] */
                }
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 2.0f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false; /* overflow disables W8A8 -> falls back to FP16/F32 without clipping */
            } else if (e == 13u) {
                /* Large normalized fine_delta (>65504) -> forces F32 SIMT tier even under ALLOW_W8A8 | ALLOW_FP16 */
                synth_holders.emplace_back();
                SynthTensor &st = synth_holders.back();
                ftq_format_init(&st.fmt, R, C, 28u);
                st.fmt.flags = FTQ_FLAG_CUSTOM_LUT;
                st.fmt.lut_kind = FTQ_LUT_FP16_1024;
                st.fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                st.fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                st.fmt.scale_kind = FTQ_SCALE_FP32;
                st.fmt.fine_delta = 160000.0f;
                ftq_buffer_sizes bsz{};
                ftq_encode_sizes(&st.fmt, nullptr, &bsz);
                st.payload.assign(bsz.payload_bytes, 0u);
                st.custom_lut.assign(bsz.lut_bytes, 0u);
                st.scales.resize(size_t(R) * 4u);
                for (uint32_t r = 0; r < R; ++r) {
                    float sc = 1e-4f;
                    std::memcpy(st.scales.data() + size_t(r) * 4u, &sc, 4);
                }
                st.view.fmt = st.fmt;
                st.view.payload = st.payload.data();
                st.view.payload_bytes = st.payload.size();
                st.view.scales = st.scales.data();
                st.view.scales_bytes = st.scales.size();
                st.view.lut = st.custom_lut.data();
                slot_views[e] = st.view;
                slot_is_w8a8[e] = false;
                slot_is_fp16_safe[e] = false; /* pure F32 SIMT tier */
            } else {
                const uint32_t fls[2] = {FTQ_FLAG_ROT_BOTH_128, 0u};
                enc_holders.push_back(ftq::encode_f32(W.data(), R, C, (e == 14u) ? 22u : 32u, fls[e - 14u],
                                                      FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                slot_views[e] = enc_holders.back().view();
                slot_is_w8a8[e] = true;
            }
        }

        std::vector<std::vector<uint8_t>> blobs(E);
        std::vector<uint8_t> h_headers(size_t(E) * 64u, 0u);
        size_t max_blob_sz = 0, tight_total_sz = 0;
        for (uint32_t e = 0; e < E; ++e) {
            if (serialize_blob(slot_views[e], blobs[e]) != 0) return 1;
            CCHECK((blobs[e].size() & 7u) == 0u, "hetero blob_bytes must be 8B aligned for tight packing");
            std::memcpy(h_headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
            max_blob_sz = std::max(max_blob_sz, blobs[e].size());
            tight_total_sz += blobs[e].size();
        }

        const uint64_t padded_stride = ((uint64_t(max_blob_sz) + 128ull + 63ull) & ~63ull);
        std::vector<uint8_t> h_strided(size_t(E) * size_t(padded_stride), 0xA5u);
        std::vector<uint8_t> h_tight(tight_total_sz, 0u);
        size_t cur_tight = 0;
        for (uint32_t e = 0; e < E; ++e) {
            std::memcpy(h_strided.data() + size_t(e) * size_t(padded_stride), blobs[e].data(), blobs[e].size());
            std::memcpy(h_tight.data() + cur_tight, blobs[e].data(), blobs[e].size());
            cur_tight += blobs[e].size();
        }

        uint8_t *d_strided = nullptr, *d_tight = nullptr;
        CCHECK(cudaMalloc(&d_strided, h_strided.size()) == cudaSuccess, "moe malloc strided");
        CCHECK(cudaMalloc(&d_tight, h_tight.size()) == cudaSuccess, "moe malloc tight");
        CCHECK(cudaMemcpyAsync(d_strided, h_strided.data(), h_strided.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d strided");
        CCHECK(cudaMemcpyAsync(d_tight, h_tight.data(), h_tight.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d tight");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe h2d sync");

        ftq_cuda_moe_table *tbl_strided = nullptr, *tbl_tight = nullptr;
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_strided, padded_stride, &tbl_strided) == FTQ_OK, "moe table strided");
        CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, h_headers.data(), d_tight, 0ull, &tbl_tight) == FTQ_OK, "moe table tight");

        /* Check ABI/argument validation errors on moe_gemm_f32_device */
        {
            struct ExtDesc {
                ftq_moe_gemm_desc d{};
                uint8_t extra[8]{};
            } ext;
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.n_tokens = 0u;
            ext.d.top_k = 0u;
            ext.d.n_x_slots = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe zero n_tokens");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc) - 4u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_ERROR_ABI_MISMATCH, "moe small struct_size -> ABI_MISMATCH");
            ext.d.struct_size = sizeof(ExtDesc);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_OK, "moe larger struct zero tail -> OK");
            ext.extra[3] = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_ERROR_UNSUPPORTED, "moe non-zero tail -> UNSUPPORTED");
            ext.d.struct_size = sizeof(ftq_moe_gemm_desc);
            ext.d.flags = (1u << 9);
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, nullptr, nullptr, nullptr, nullptr, stream) == FTQ_ERROR_UNSUPPORTED, "moe unknown flag -> UNSUPPORTED");
            ext.d.flags = 0u;
            ext.d.n_tokens = 2u;
            ext.d.top_k = 4u;
            ext.d.n_x_slots = 3u;
            int32_t dummy_i = 0;
            float dummy_f = 0.0f;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_ERROR_INVALID_ARG, "moe non-divisor n_x_slots -> INVALID_ARG");
            ext.d.n_x_slots = 1u;
            ext.d.n_logical_experts = 0u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, &dummy_i, &dummy_f, &dummy_f, stream) == FTQ_ERROR_INVALID_ARG, "moe map!=null with n_logical==0 -> INVALID_ARG");
            ext.d.ids_slot_stride_bytes = 2ull;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_ERROR_BAD_ALIGNMENT, "moe ids alignment -> BAD_ALIGNMENT");
            ext.d.ids_slot_stride_bytes = 0ull;
            ext.d.n_tokens = UINT32_MAX;
            ext.d.top_k = 2u;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_strided, &ext.d, &dummy_i, nullptr, &dummy_f, &dummy_f, stream) == FTQ_ERROR_BAD_SHAPE, "moe n_pairs overflow -> BAD_SHAPE");
        }

        auto run_moe_case = [&](ftq_cuda_moe_table *tbl, const std::vector<ftq_tensor> &views,
                                uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                                uint32_t n_logical_experts, const int32_t *h_e2s,
                                const std::vector<int32_t> &route_pattern,
                                uint64_t ids_slot_b, uint64_t ids_tok_b,
                                uint64_t x_slot_b, uint64_t x_tok_b,
                                uint64_t y_slot_b, uint64_t y_tok_b,
                                uint32_t flags, float x_scale, double tol,
                                bool use_large_on_non_w8_only, bool check_overflow159,
                                const char *tag) -> int {
            const uint32_t rows = views[0].fmt.rows, cols = views[0].fmt.cols;
            const uint64_t eff_ids_slot_e = (ids_slot_b ? ids_slot_b : sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_ids_tok_e  = (ids_tok_b  ? ids_tok_b  : uint64_t(top_k) * eff_ids_slot_e * sizeof(int32_t)) / sizeof(int32_t);
            const uint64_t eff_x_slot_e   = (x_slot_b   ? x_slot_b   : uint64_t(cols) * sizeof(float)) / sizeof(float);
            const uint64_t eff_x_tok_e    = (x_tok_b    ? x_tok_b    : uint64_t(n_x_slots) * eff_x_slot_e * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_slot_e   = (y_slot_b   ? y_slot_b   : uint64_t(rows) * sizeof(float)) / sizeof(float);
            const uint64_t eff_y_tok_e    = (y_tok_b    ? y_tok_b    : uint64_t(top_k) * eff_y_slot_e * sizeof(float)) / sizeof(float);

            std::vector<int32_t> h_ids(size_t(n_tokens) * size_t(eff_ids_tok_e) + 8u, -999);
            std::vector<float> h_x(size_t(n_tokens) * size_t(eff_x_tok_e) + 8u, 0.0f);
            std::vector<float> h_y(size_t(n_tokens) * size_t(eff_y_tok_e) + 8u, -1234.5f);
            std::vector<float> ref_y(size_t(n_tokens) * size_t(top_k) * rows, -1234.5f);
            std::vector<int32_t> resolved_slot(size_t(n_tokens) * top_k, -1);

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                    for (uint32_t c = 0; c < cols; ++c) {
                        float v = 0.0f;
                        if (check_overflow159 && c == 2u) {
                            v = x_scale;
                        } else if (!check_overflow159) {
                            v = x_scale * (0.55f * std::sin(float(c * 5u + t * 11u + xs * 7u + 1u)) +
                                           0.25f * std::cos(float(c * 3u + t * 17u)));
                        }
                        h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e + c] = v;
                    }
                }
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t id = route_pattern[(size_t(t) * top_k + s) % route_pattern.size()];
                    h_ids[size_t(t) * eff_ids_tok_e + size_t(s) * eff_ids_slot_e] = id;
                    int32_t slot = id;
                    if (h_e2s) {
                        slot = (id >= 0 && uint32_t(id) < n_logical_experts) ? h_e2s[id] : -1;
                    }
                    if (slot < 0 || uint32_t(slot) >= uint32_t(views.size())) {
                        slot = -1;
                    }
                    resolved_slot[size_t(t) * top_k + s] = slot;
                    if (slot >= 0) {
                        uint32_t xs = s % n_x_slots;
                        const float *xp = &h_x[size_t(t) * eff_x_tok_e + size_t(xs) * eff_x_slot_e];
                        CCHECK(ftq_gemv_f32(&views[slot], xp, &ref_y[(size_t(t) * top_k + s) * rows], nullptr) == FTQ_OK, tag);
                    } else if (!(flags & FTQ_MOE_SKIP_MISSING)) {
                        std::fill_n(&ref_y[(size_t(t) * top_k + s) * rows], rows, 0.0f);
                    }
                }
            }
            (void)use_large_on_non_w8_only;

            int32_t *d_ids = nullptr, *d_e2s = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe malloc ids");
            CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "moe malloc x");
            CCHECK(cudaMalloc(&d_y, h_y.size() * sizeof(float)) == cudaSuccess, "moe malloc y");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d ids");
            CCHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d x");
            CCHECK(cudaMemcpyAsync(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d y");
            if (h_e2s && n_logical_experts > 0u) {
                CCHECK(cudaMalloc(&d_e2s, n_logical_experts * sizeof(int32_t)) == cudaSuccess, "moe malloc e2s");
                CCHECK(cudaMemcpyAsync(d_e2s, h_e2s, n_logical_experts * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe h2d e2s");
            }

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = flags;
            desc.n_tokens = n_tokens;
            desc.top_k = top_k;
            desc.n_x_slots = n_x_slots;
            desc.n_logical_experts = h_e2s ? n_logical_experts : 0u;
            desc.ids_slot_stride_bytes = ids_slot_b;
            desc.ids_token_stride_bytes = ids_tok_b;
            desc.x_slot_stride_bytes = x_slot_b;
            desc.x_token_stride_bytes = x_tok_b;
            desc.y_slot_stride_bytes = y_slot_b;
            desc.y_token_stride_bytes = y_tok_b;

            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl, &desc, d_ids, d_e2s, d_x, d_y, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe d2h y");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe sync");

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t slot = resolved_slot[size_t(t) * top_k + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = h_y[size_t(t) * eff_y_tok_e + size_t(s) * eff_y_slot_e + r];
                        float rv = ref_y[(size_t(t) * top_k + s) * rows + r];
                        CCHECK(std::isfinite(gv), tag);
                        if (slot < 0) {
                            CCHECK(gv == rv, tag); /* either exact 0.0f or preserved -1234.5f */
                        } else if (check_overflow159 && r == 0u) {
                            CCHECK(std::fabs(gv - 4.96875f) < 1e-2f, "moe overflow +159 avoids clipping");
                        } else {
                            double d = double(gv) - double(rv);
                            err2 += d * d;
                            norm2 += double(rv) * double(rv);
                        }
                    }
                    if (slot >= 0 && !check_overflow159) {
                        double rel = std::sqrt(err2 / (norm2 + 1e-12));
                        if (rel >= tol) {
                            std::fprintf(stderr, "FAIL detail [%s] t=%u s=%u slot=%d rel=%.6e tol=%.3e\n", tag, t, s, slot, rel, tol);
                        }
                        CCHECK(rel < tol, tag);
                    }
                }
            }

            if (d_e2s) cudaFree(d_e2s);
            cudaFree(d_y);
            cudaFree(d_x);
            cudaFree(d_ids);
            return 0;
        };

        /* Strided + tight table across all 4 flag combos, n_x_slots={1,2,4}, indirection, non-tight strides, SKIP_MISSING, overflow +159 */
        std::vector<int32_t> h_e2s(24, -1);
        for (uint32_t e = 0; e < E; ++e) h_e2s[e] = int32_t(e);
        h_e2s[16] = 0; /* duplicate alias */
        h_e2s[17] = 12; /* overflow slot alias */
        h_e2s[18] = -1; /* mapped missing */
        h_e2s[19] = 13; /* large fine_delta slot */
        std::vector<int32_t> route_mix = {
            0, 7, 13, 12,   1, -1, 16, 23,   4, 8, 10, 11,   2, 5, 6, 9,
            14, 15, 18, 19, 3, 3, 17, 100
        };
        std::vector<int32_t> route_all_neg = {-1, -5, 99, 18};
        std::vector<int32_t> route_non_w8 = {7, 8, 9, 11, 12, 13, -1, 19};
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        std::vector<int32_t> route_ovf159 = {12, 17, -1, 12};
#endif

        /* 1) FTQ_GEMM_DEFAULT (pure F32) with |x| = 70000 (>65504) on strided & tight tables */
        for (uint32_t B : {1u, 5u, 40u}) {
            if (run_moe_case(tbl_strided, slot_views, B, 4u, 2u, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, false, false, "moe strided pure-f32 >65504") != 0) return 1;
        }
        if (run_moe_case(tbl_tight, slot_views, 16u, 4u, 1u, 0u, nullptr,
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                         8ull, 40ull, (C + 4u) * sizeof(float), 0ull, (R + 3u) * sizeof(float), 0ull,
                         FTQ_GEMM_DEFAULT | FTQ_MOE_SKIP_MISSING, 70000.0f, 1e-4, false, false, "moe tight non-tight strides skip_missing") != 0) return 1;

        /* 2) FTQ_GEMM_ALLOW_FP16 */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 4u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 1.0f, 4e-3, false, false, "moe allow_fp16") != 0) return 1;

        /* 3) FTQ_GEMM_ALLOW_W8A8 WITHOUT ALLOW_FP16: non-W8 slots fall back to pure-F32 (survive |x|>65504!) */
        if (run_moe_case(tbl_strided, slot_views, 35u, 4u, 2u, 24u, h_e2s.data(), route_non_w8,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 70000.0f, 1e-4, true, false, "moe allow_w8a8 -> f32 fallback >65504") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 2u, 24u, h_e2s.data(), route_mix,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8, 1.0f, 2e-2, false, false, "moe allow_w8a8 hetero") != 0) return 1;

        /* 4) FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16 3-tier dispatch across M = 1,2,4,5,16,40,65 & all n_x_slots={1,2,4} */
        for (uint32_t B : {1u, 2u, 4u, 5u, 16u, 40u, 65u}) {
            uint32_t nx = (B == 1u) ? 1u : ((B == 4u || B == 40u) ? 2u : 4u);
            if (run_moe_case(tbl_strided, slot_views, B, 4u, nx, 24u, h_e2s.data(), route_mix,
                             0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe 3-tier M sweep") != 0) return 1;
        }
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        if (run_moe_case(tbl_strided, slot_views, 40u, 4u, 1u, 24u, h_e2s.data(), route_ovf159,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 1e-2, false, true, "moe +159 ovf slot") != 0) return 1;
#endif
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_GEMM_DEFAULT, 1.0f, 1e-4, false, false, "moe all-neg zeroing") != 0) return 1;
        if (run_moe_case(tbl_strided, slot_views, 5u, 4u, 2u, 24u, h_e2s.data(), route_all_neg,
                         0, 0, 0, 0, 0, 0, FTQ_MOE_SKIP_MISSING, 1.0f, 1e-4, false, false, "moe all-neg skip_missing") != 0) return 1;

        ftq_cuda_moe_table_destroy(tbl_strided);
        ftq_cuda_moe_table_destroy(tbl_tight);
        cudaFree(d_strided);
        cudaFree(d_tight);

        /* 5) Odd shape (137, 195) with rotations + M = 5, 35 */
        {
            const uint32_t OR = 137u, OC = 195u, OE = 4u;
            std::vector<float> Wo((size_t)OR * OC);
            std::vector<ftq::OwnedTensor> eodd;
            std::vector<ftq_tensor> vodd(OE);
            const uint32_t oflags[4] = {0u, FTQ_FLAG_ROT_IN_128, FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128};
            std::vector<uint8_t> oheaders(size_t(OE) * 64u);
            std::vector<std::vector<uint8_t>> oblobs(OE);
            size_t omax = 0;
            for (uint32_t e = 0; e < OE; ++e) {
                for (float &v : Wo) v = nd_m(rng_m);
                eodd.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, oflags[e], FTQ_QUALITY_FAST,
                                               &pool, &eo, (e == 2u) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                vodd[e] = eodd.back().view();
                if (serialize_blob(vodd[e], oblobs[e]) != 0) return 1;
                std::memcpy(oheaders.data() + size_t(e) * 64u, oblobs[e].data(), 64u);
                omax = std::max(omax, oblobs[e].size());
            }
            const uint64_t ostride = (uint64_t(omax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_odd(size_t(OE) * size_t(ostride), 0u);
            for (uint32_t e = 0; e < OE; ++e) std::memcpy(h_odd.data() + size_t(e) * size_t(ostride), oblobs[e].data(), oblobs[e].size());
            uint8_t *d_odd = nullptr;
            CCHECK(cudaMalloc(&d_odd, h_odd.size()) == cudaSuccess, "odd malloc");
            CCHECK(cudaMemcpyAsync(d_odd, h_odd.data(), h_odd.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "odd h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "odd sync");
            ftq_cuda_moe_table *tbl_odd = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, OE, oheaders.data(), d_odd, ostride, &tbl_odd) == FTQ_OK, "odd moe table");
            for (uint32_t B : {5u, 35u}) {
                if (run_moe_case(tbl_odd, vodd, B, 4u, 2u, 0u, nullptr, {0, 1, 2, 3, 3, -1, 0, 2},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 2e-2, false, false, "moe odd 137x195 rot") != 0) return 1;
            }
            /* MoE ROT_IN coherent +/-6000 & +/-2^122 (>= 5 pairs per slot -> genuinely hits bucket 1 FP16 MMA!) */
            {
                const uint32_t B = 20u, K = 2u; /* 40 pairs across 4 slots => 10 pairs/slot >= 5 */
                std::vector<int32_t> h_ids(B * K);
                std::vector<float> h_x((size_t)B * OC, 0.0f), h_y((size_t)B * K * OR, -1.0f), ref_y((size_t)B * K * OR, 0.0f);
                for (uint32_t t = 0; t < B; ++t) {
                    const uint8_t *sg = vodd[3].signs_in; /* slot 3 has ROT_BOTH_128 */
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = sg ? (((sg[c / 8u] >> (c & 7u)) & 1u) != 0u) : ((c & 1u) != 0u);
                        float amp = (t == 0u) ? 0.5f : 6000.0f;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    for (uint32_t s = 0; s < K; ++s) {
                        int32_t slot = int32_t((t * K + s) & 3u);
                        h_ids[(size_t)t * K + s] = slot;
                        CCHECK(ftq_gemv_f32(&vodd[slot], &h_x[(size_t)t * OC], &ref_y[((size_t)t * K + s) * OR], nullptr) == FTQ_OK, "moe coherent ref");
                    }
                }
                int32_t *d_ids_c = nullptr;
                float *d_x_c = nullptr, *d_y_c = nullptr;
                CCHECK(cudaMalloc(&d_ids_c, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "moe coh malloc ids");
                CCHECK(cudaMalloc(&d_x_c, h_x.size() * sizeof(float)) == cudaSuccess, "moe coh malloc x");
                CCHECK(cudaMalloc(&d_y_c, h_y.size() * sizeof(float)) == cudaSuccess, "moe coh malloc y");
                CCHECK(cudaMemcpyAsync(d_ids_c, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_c, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe coh h2d x");
                ftq_moe_gemm_desc d_coh{};
                d_coh.struct_size = sizeof(d_coh);
                d_coh.flags = FTQ_GEMM_ALLOW_FP16;
                d_coh.n_tokens = B;
                d_coh.top_k = K;
                d_coh.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_odd, &d_coh, d_ids_c, nullptr, d_x_c, d_y_c, stream) == FTQ_OK, "moe coherent allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_c, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe coh d2h y");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe coh sync");
                for (uint32_t p = 0; p < B * K; ++p) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < OR; ++r) {
                        float gv = h_y[(size_t)p * OR + r];
                        CCHECK(std::isfinite(gv), "moe coherent finite");
                        double rv = double(ref_y[(size_t)p * OR + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe coherent rel_err");
                }
                cudaFree(d_y_c); cudaFree(d_x_c); cudaFree(d_ids_c);
            }
            /* MoE unrotated >65504 (unique_f16 path, 10 pairs/slot >= 5) + MoE rotated +/-2^122 extreme scale */
            {
                const uint32_t UE = 2u, UB = 10u, UK = 2u; /* 20 pairs across 2 slots => 10 pairs/slot */
                std::vector<ftq::OwnedTensor> eun;
                std::vector<ftq_tensor> vun(UE);
                std::vector<std::vector<uint8_t>> ublobs(UE);
                std::vector<uint8_t> uheaders(UE * 64u);
                size_t umax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    eun.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, 0u, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vun[e] = eun.back().view();
                    if (serialize_blob(vun[e], ublobs[e]) != 0) return 1;
                    std::memcpy(uheaders.data() + size_t(e) * 64u, ublobs[e].data(), 64u);
                    umax = std::max(umax, ublobs[e].size());
                }
                const uint64_t ustride = (uint64_t(umax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_un(UE * size_t(ustride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_un.data() + size_t(e) * size_t(ustride), ublobs[e].data(), ublobs[e].size());
                uint8_t *d_un = nullptr;
                CCHECK(cudaMalloc(&d_un, h_un.size()) == cudaSuccess, "unrot moe malloc");
                CCHECK(cudaMemcpyAsync(d_un, h_un.data(), h_un.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "unrot moe h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "unrot moe sync");
                ftq_cuda_moe_table *tbl_un = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, uheaders.data(), d_un, ustride, &tbl_un) == FTQ_OK, "unrot moe tbl");
                if (run_moe_case(tbl_un, vun, UB, UK, 1u, 0u, nullptr, {0, 1},
                                 0, 0, 0, 0, 0, 0, FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, false, false, "moe unrot 70000 allow_fp16") != 0) return 1;
                ftq_cuda_moe_table_destroy(tbl_un);
                cudaFree(d_un);

                /* Rotated +/-2^122 extreme MoE test against double decoded reference */
                std::vector<ftq::OwnedTensor> erot_ex;
                std::vector<ftq_tensor> vrot_ex(UE);
                std::vector<std::vector<float>> w_dec_ex(UE, std::vector<float>((size_t)OR * OC));
                std::vector<std::vector<uint8_t>> rblobs(UE);
                std::vector<uint8_t> rheaders(UE * 64u);
                size_t rmax = 0u;
                for (uint32_t e = 0; e < UE; ++e) {
                    for (float &v : Wo) v = 1e-4f * nd_m(rng_m);
                    erot_ex.push_back(ftq::encode_f32(Wo.data(), OR, OC, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    vrot_ex[e] = erot_ex.back().view();
                    CCHECK(ftq_decode_f32(&vrot_ex[e], 0, 0, w_dec_ex[e].data(), OC * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode rot ex");
                    if (serialize_blob(vrot_ex[e], rblobs[e]) != 0) return 1;
                    std::memcpy(rheaders.data() + size_t(e) * 64u, rblobs[e].data(), 64u);
                    rmax = std::max(rmax, rblobs[e].size());
                }
                const uint64_t rstride = (uint64_t(rmax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_rex(UE * size_t(rstride), 0u);
                for (uint32_t e = 0; e < UE; ++e) std::memcpy(h_rex.data() + size_t(e) * size_t(rstride), rblobs[e].data(), rblobs[e].size());
                uint8_t *d_rex = nullptr;
                CCHECK(cudaMalloc(&d_rex, h_rex.size()) == cudaSuccess, "rot ex malloc");
                CCHECK(cudaMemcpyAsync(d_rex, h_rex.data(), h_rex.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync");
                ftq_cuda_moe_table *tbl_rex = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, UE, rheaders.data(), d_rex, rstride, &tbl_rex) == FTQ_OK, "rot ex tbl");

                std::vector<int32_t> h_ids(UB * UK);
                std::vector<float> h_x((size_t)UB * OC), h_y((size_t)UB * UK * OR, 0.0f);
                const float amp_ex = std::ldexp(1.0f, 122);
                const uint8_t *sg_ex = vrot_ex[1].signs_in;
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t c = 0; c < OC; ++c) {
                        bool neg = ((sg_ex[c / 8u] >> (c & 7u)) & 1u) != 0u;
                        float amp = (t == 0u) ? 0.5f : amp_ex;
                        h_x[(size_t)t * OC + c] = neg ? -amp : amp;
                    }
                    h_ids[(size_t)t * UK + 0u] = 0;
                    h_ids[(size_t)t * UK + 1u] = 1;
                }
                int32_t *d_ids_ex = nullptr; float *d_x_ex = nullptr, *d_y_ex = nullptr;
                CCHECK(cudaMalloc(&d_ids_ex, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "rot ex ids");
                CCHECK(cudaMalloc(&d_x_ex, h_x.size() * sizeof(float)) == cudaSuccess, "rot ex x");
                CCHECK(cudaMalloc(&d_y_ex, h_y.size() * sizeof(float)) == cudaSuccess, "rot ex y");
                CCHECK(cudaMemcpyAsync(d_ids_ex, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_ex, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "rot ex h2d x");
                ftq_moe_gemm_desc d_ex{};
                d_ex.struct_size = sizeof(d_ex);
                d_ex.flags = FTQ_GEMM_ALLOW_FP16;
                d_ex.n_tokens = UB; d_ex.top_k = UK; d_ex.n_x_slots = 1u;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_rex, &d_ex, d_ids_ex, nullptr, d_x_ex, d_y_ex, stream) == FTQ_OK, "moe 2^122 allow_fp16");
                CCHECK(cudaMemcpyAsync(h_y.data(), d_y_ex, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "rot ex d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "rot ex sync2");
                for (uint32_t t = 0; t < UB; ++t) {
                    for (uint32_t s = 0; s < UK; ++s) {
                        uint32_t slot = uint32_t(h_ids[(size_t)t * UK + s]);
                        double err2 = 0.0, norm2 = 0.0;
                        for (uint32_t r = 0; r < OR; ++r) {
                            double rv = 0.0;
                            for (uint32_t c = 0; c < OC; ++c) rv += double(w_dec_ex[slot][(size_t)r * OC + c]) * double(h_x[(size_t)t * OC + c]);
                            float gv = h_y[((size_t)t * UK + s) * OR + r];
                            CCHECK(std::isfinite(gv), "moe 2^122 finite");
                            double d = double(gv) - rv;
                            err2 += d * d;
                            norm2 += rv * rv;
                        }
                        CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe 2^122 rel_err");
                    }
                }
                cudaFree(d_y_ex); cudaFree(d_x_ex); cudaFree(d_ids_ex);
                ftq_cuda_moe_table_destroy(tbl_rex);
                cudaFree(d_rex);
            }
            /* Mixed-bucket (bucket 2 F32 + bucket 1 FP16 + bucket 0 W8A8) extreme-magnitude isolation test */
            {
                const uint32_t ME = 3u, MR = 32u, MC = 256u, MB = 18u, MK = 2u;
                std::vector<float> Wm((size_t)MR * MC);
                std::vector<ftq::OwnedTensor> em;
                std::vector<ftq_tensor> vm(ME);
                std::vector<std::vector<uint8_t>> mblobs(ME);
                std::vector<uint8_t> mheaders(size_t(ME) * 64u);
                size_t mmax = 0u;
                /* Slot 0: F32 expert (3 pairs < 5 -> bucket 2), exact 0 in block 0 [0..127] and ~2^40 in block 1 [128..255];
                 * Slot 1: FP16 expert (7 pairs >= 5 -> bucket 1, FP16 LUT forces bucket 1, scale ~1e-4);
                 * Slot 2: W8A8 expert (26 pairs >= 16 -> bucket 0, INT8 LUT). */
                std::vector<int8_t> z_lut(1024u * 2u, 64);
                z_lut[0] = 0; z_lut[1] = 0;
                std::vector<uint8_t> z_pl((MR / 16u) * (MC / 16u) * 64u, 0u);
                for (uint32_t tr = 0u; tr < MR / 16u; ++tr) {
                    for (uint32_t tc = 8u; tc < MC / 16u; ++tc) {
                        uint8_t *tp = z_pl.data() + ((size_t)tr * (MC / 16u) + tc) * 64u;
                        for (uint32_t b = 0u; b < 64u; ++b) tp[b] = uint8_t(((tr + tc + b) & 127u) | 1u);
                    }
                }
                std::vector<float> z_scales(MR, std::ldexp(1.0f, 40));
                std::vector<uint8_t> z_si(MC / 8u, 0x5Au);
                ftq_format z_fmt{};
                ftq_format_init(&z_fmt, MR, MC, 16u);
                z_fmt.flags = FTQ_FLAG_ROT_IN_128 | FTQ_FLAG_CUSTOM_LUT;
                z_fmt.lut_kind = FTQ_LUT_INT8_1024;
                z_fmt.lut_id = FTQ_LUT_ID_CUSTOM;
                z_fmt.lut_version = FTQ_LUT_VER_CUSTOM;
                z_fmt.scale_kind = FTQ_SCALE_FP32;
                ftq_tensor tv0{};
                tv0.fmt = z_fmt;
                tv0.payload = z_pl.data(); tv0.payload_bytes = z_pl.size();
                tv0.scales = z_scales.data(); tv0.scales_bytes = z_scales.size() * sizeof(float);
                tv0.lut = z_lut.data();
                tv0.signs_in = z_si.data();
                vm[0] = tv0;
                if (serialize_blob(vm[0], mblobs[0]) != 0) return 1;
                std::memcpy(mheaders.data(), mblobs[0].data(), 64u);
                mmax = std::max(mmax, mblobs[0].size());

                for (uint32_t e = 1u; e < ME; ++e) {
                    for (float &v : Wm) v = 1e-4f * nd_m(rng_m);
                    uint8_t lk = (e == 1u) ? FTQ_LUT_FP16_1024 : FTQ_LUT_INT8_1024;
                    em.push_back(ftq::encode_f32(Wm.data(), MR, MC, 32u, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo, lk, FTQ_SCALE_FP32));
                    vm[e] = em.back().view();
                    if (serialize_blob(vm[e], mblobs[e]) != 0) return 1;
                    std::memcpy(mheaders.data() + size_t(e) * 64u, mblobs[e].data(), 64u);
                    mmax = std::max(mmax, mblobs[e].size());
                }
                const uint64_t mstride = (uint64_t(mmax) + 63ull) & ~63ull;
                std::vector<uint8_t> h_mb(size_t(ME) * size_t(mstride), 0u);
                for (uint32_t e = 0; e < ME; ++e) std::memcpy(h_mb.data() + size_t(e) * size_t(mstride), mblobs[e].data(), mblobs[e].size());
                uint8_t *d_mb = nullptr;
                CCHECK(cudaMalloc(&d_mb, h_mb.size()) == cudaSuccess, "mix bucket malloc");
                CCHECK(cudaMemcpyAsync(d_mb, h_mb.data(), h_mb.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "mix bucket h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "mix bucket sync");
                ftq_cuda_moe_table *tbl_mb = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, ME, mheaders.data(), d_mb, mstride, &tbl_mb) == FTQ_OK, "mix bucket tbl");

                std::vector<int32_t> h_ids((size_t)MB * MK);
                for (uint32_t t = 0; t < MB; ++t) {
                    /* Token 0..2 route slot 0 (3 pairs -> F32 bucket 2) and slot 1; Token 3..6 route slot 1 & slot 2;
                     * Token 7..17 route slot 2 & slot 2 (slot 0: 3 pairs [F32], slot 1: 7 pairs [FP16], slot 2: 26 pairs [W8A8]). */
                    h_ids[(size_t)t * MK + 0u] = (t < 3u) ? 0 : 2;
                    h_ids[(size_t)t * MK + 1u] = (t < 7u) ? 1 : 2;
                }
                std::vector<float> h_x((size_t)MB * MC, 0.0f);
                const float big = std::ldexp(1.0f, 122), small = std::ldexp(1.0f, -42);
                for (uint32_t t = 0; t < MB; ++t) {
                    const uint8_t *sg = vm[0].signs_in;
                    for (uint32_t c = 0; c < MC; ++c) {
                        bool neg = ((sg[c / 8u] >> (c & 7u)) & 1u) != 0u;
                        if (t == 0u) {
                            /* Mixed row: col 0 triggers f16_inv = 2^-110 if pre-scaled, which would flush 2^-42 in block 1 to 0! */
                            h_x[(size_t)t * MC + c] = (c < 128u) ? ((c == 0u) ? big : 0.0f)
                                                                 : ((neg ? -small : small) * (1.0f + 0.1f * float(c & 7u)));
                        } else {
                            float amp = (t & 1u) ? 0.5f : 0.25f;
                            h_x[(size_t)t * MC + c] = (neg ? -amp : amp) * std::cos(float(c + t));
                        }
                    }
                }
                std::vector<float> ref_y((size_t)MB * MK * MR, 0.0f), gpu_y(ref_y.size(), 0.0f);
                int32_t *d_ids_m = nullptr; float *d_x_m = nullptr, *d_y_m = nullptr, *d_ref_m = nullptr;
                CCHECK(cudaMalloc(&d_ids_m, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "mix ids");
                CCHECK(cudaMalloc(&d_x_m, h_x.size() * sizeof(float)) == cudaSuccess, "mix x");
                CCHECK(cudaMalloc(&d_y_m, gpu_y.size() * sizeof(float)) == cudaSuccess, "mix y");
                CCHECK(cudaMalloc(&d_ref_m, ref_y.size() * sizeof(float)) == cudaSuccess, "mix ref");
                CCHECK(cudaMemcpyAsync(d_ids_m, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "mix h2d ids");
                CCHECK(cudaMemcpyAsync(d_x_m, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "mix h2d x");

                ftq_moe_gemm_desc d_m{};
                d_m.struct_size = sizeof(d_m);
                d_m.n_tokens = MB; d_m.top_k = MK; d_m.n_x_slots = 1u;
                d_m.flags = FTQ_GEMM_DEFAULT;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_mb, &d_m, d_ids_m, nullptr, d_x_m, d_ref_m, stream) == FTQ_OK, "mix ref f32");
                d_m.flags = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_mb, &d_m, d_ids_m, nullptr, d_x_m, d_y_m, stream) == FTQ_OK, "mix 3bucket");
                CCHECK(cudaMemcpyAsync(ref_y.data(), d_ref_m, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "mix d2h ref");
                CCHECK(cudaMemcpyAsync(gpu_y.data(), d_y_m, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "mix d2h y");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "mix sync");

                for (uint32_t t = 0; t < MB; ++t) {
                    for (uint32_t s = 0; s < MK; ++s) {
                        int32_t slot = h_ids[(size_t)t * MK + s];
                        double err2 = 0.0, norm2 = 0.0;
                        float max_abs = 0.0f;
                        for (uint32_t r = 0; r < MR; ++r) {
                            float rv = ref_y[((size_t)t * MK + s) * MR + r];
                            float gv = gpu_y[((size_t)t * MK + s) * MR + r];
                            CCHECK(std::isfinite(gv), "mix bucket finite");
                            max_abs = std::max(max_abs, std::fabs(gv));
                            double d = double(gv) - double(rv);
                            err2 += d * d;
                            norm2 += double(rv) * double(rv);
                        }
                        if (slot == 0) {
                            /* Bucket 2 F32 route must match F32 reference accurately and NEVER underflow block 1 to zero! */
                            CCHECK(max_abs > 1e-3f, "mix bucket F32 small-component must not underflow to 0");
                            CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 1e-5, "mix bucket F32 exactness");
                        } else {
                            CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 2.5e-2, "mix bucket fp16/w8a8 rel_err");
                        }
                    }
                }
                cudaFree(d_ref_m); cudaFree(d_y_m); cudaFree(d_x_m); cudaFree(d_ids_m);
                ftq_cuda_moe_table_destroy(tbl_mb);
                cudaFree(d_mb);
            }
            ftq_cuda_moe_table_destroy(tbl_odd);
            cudaFree(d_odd);
        }

        /* 6) Aliased d_x == d_y (in-place overlap with ROT_OUT & -1 IDs on square 128x128) */
        {
            const uint32_t SR = 128u, SC = 128u, SE = 4u, B = 5u, TK = 4u;
            std::vector<float> Ws((size_t)SR * SC);
            std::vector<ftq::OwnedTensor> esq;
            std::vector<ftq_tensor> vsq(SE);
            std::vector<uint8_t> sheaders(size_t(SE) * 64u);
            std::vector<std::vector<uint8_t>> sblobs(SE);
            size_t smax = 0;
            const uint32_t sflags[4] = {FTQ_FLAG_ROT_OUT_128, FTQ_FLAG_ROT_BOTH_128, 0u, FTQ_FLAG_ROT_IN_128};
            for (uint32_t e = 0; e < SE; ++e) {
                for (float &v : Ws) v = nd_m(rng_m);
                esq.push_back(ftq::encode_f32(Ws.data(), SR, SC, 32u, sflags[e], FTQ_QUALITY_FAST,
                                              &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP16));
                vsq[e] = esq.back().view();
                if (serialize_blob(vsq[e], sblobs[e]) != 0) return 1;
                std::memcpy(sheaders.data() + size_t(e) * 64u, sblobs[e].data(), 64u);
                smax = std::max(smax, sblobs[e].size());
            }
            const uint64_t sstride = (uint64_t(smax) + 63ull) & ~63ull;
            std::vector<uint8_t> h_sq(size_t(SE) * size_t(sstride), 0u);
            for (uint32_t e = 0; e < SE; ++e) std::memcpy(h_sq.data() + size_t(e) * size_t(sstride), sblobs[e].data(), sblobs[e].size());
            uint8_t *d_sq = nullptr;
            CCHECK(cudaMalloc(&d_sq, h_sq.size()) == cudaSuccess, "sq malloc");
            CCHECK(cudaMemcpyAsync(d_sq, h_sq.data(), h_sq.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            ftq_cuda_moe_table *tbl_sq = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, SE, sheaders.data(), d_sq, sstride, &tbl_sq) == FTQ_OK, "sq moe table");

            std::vector<int32_t> h_ids(size_t(B) * TK);
            std::vector<float> h_buf(size_t(B) * TK * SC), h_out(h_buf.size()), ref_out(h_buf.size(), 0.0f);
            for (size_t i = 0; i < h_buf.size(); ++i) h_buf[i] = 0.4f * std::sin(float(i * 7u + 3u));
            const int32_t pat[4] = {0, -1, 1, 3};
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = pat[(t + s) & 3u];
                    h_ids[size_t(t) * TK + s] = id;
                    if (id >= 0) {
                        CCHECK(ftq_gemv_f32(&vsq[id], &h_buf[(size_t(t) * TK + s) * SC],
                                            &ref_out[(size_t(t) * TK + s) * SR], nullptr) == FTQ_OK, "sq cpu ref");
                    }
                }
            }
            int32_t *d_ids = nullptr;
            float *d_buf = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "sq ids");
            CCHECK(cudaMalloc(&d_buf, h_buf.size() * sizeof(float)) == cudaSuccess, "sq buf");
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d ids");
            CCHECK(cudaMemcpyAsync(d_buf, h_buf.data(), h_buf.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "sq h2d buf");

            ftq_moe_gemm_desc desc{};
            desc.struct_size = sizeof(desc);
            desc.flags = FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16;
            desc.n_tokens = B;
            desc.top_k = TK;
            desc.n_x_slots = TK;
            CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_sq, &desc, d_ids, nullptr, d_buf, d_buf, stream) == FTQ_OK, "sq moe inplace");
            CCHECK(cudaMemcpyAsync(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "sq d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sq sync");
            for (uint32_t t = 0; t < B; ++t) {
                for (uint32_t s = 0; s < TK; ++s) {
                    int32_t id = h_ids[size_t(t) * TK + s];
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < SR; ++r) {
                        float gv = h_out[(size_t(t) * TK + s) * SR + r];
                        float rv = ref_out[(size_t(t) * TK + s) * SR + r];
                        if (id < 0) CCHECK(gv == 0.0f, "sq inplace neg id zero");
                        double d = double(gv) - double(rv);
                        err2 += d * d;
                        norm2 += double(rv) * double(rv);
                    }
                    if (id >= 0) CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 2e-2, "sq moe inplace parity");
                }
            }
            cudaFree(d_buf);
            cudaFree(d_ids);
            ftq_cuda_moe_table_destroy(tbl_sq);
            cudaFree(d_sq);
        }

        /* 7) Fused MoE epilogue: ftq_cuda_moe_gemm_f32_device_with_epilogue vs CPU per-pair ftq_gemm_f32_with_epilogue */
        {
            ftq::ThreadPool pool_ex(2);
            ftq_encode_opts eo_ex{};
            ftq_encode_opts_init(&eo_ex);
            eo_ex.quality = FTQ_QUALITY_FAST;
            std::mt19937 rng_ex(0x5A17C0DEu);
            std::normal_distribution<float> nd_ex(0.0f, 0.25f);

            auto build_moe_table = [&](uint32_t n_slots, uint32_t rows, uint32_t cols,
                                       const std::vector<uint16_t> &rates, uint32_t flags,
                                       std::vector<ftq::OwnedTensor> &out_ot,
                                       std::vector<ftq_tensor> &out_tv,
                                       uint8_t **out_d_blobs,
                                       ftq_cuda_moe_table **out_tbl) -> int {
                out_ot.clear();
                out_tv.resize(n_slots);
                std::vector<std::vector<uint8_t>> blobs(n_slots);
                std::vector<uint8_t> headers(size_t(n_slots) * 64u);
                size_t max_b = 0u;
                std::vector<float> W((size_t)rows * cols);
                for (uint32_t e = 0u; e < n_slots; ++e) {
                    for (float &v : W) v = nd_ex(rng_ex);
                    out_ot.push_back(ftq::encode_f32(W.data(), rows, cols, rates[e], flags, FTQ_QUALITY_FAST,
                                                     &pool_ex, &eo_ex, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32));
                    out_tv[e] = out_ot.back().view();
                    if (serialize_blob(out_tv[e], blobs[e]) != 0) return 1;
                    std::memcpy(headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
                    max_b = std::max(max_b, blobs[e].size());
                }
                const uint64_t stride = (uint64_t(max_b) + 63ull) & ~63ull;
                std::vector<uint8_t> h_buf(size_t(n_slots) * size_t(stride), 0u);
                for (uint32_t e = 0u; e < n_slots; ++e) {
                    std::memcpy(h_buf.data() + size_t(e) * size_t(stride), blobs[e].data(), blobs[e].size());
                }
                CCHECK(cudaMalloc(out_d_blobs, h_buf.size()) == cudaSuccess, "moe ex blobs malloc");
                CCHECK(cudaMemcpyAsync(*out_d_blobs, h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "moe ex blobs h2d");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe ex blobs sync");
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, n_slots, headers.data(), *out_d_blobs, stride, out_tbl) == FTQ_OK, "moe ex tbl");
                return 0;
            };

            auto run_moe_with_epilogue = [&](const ftq_cuda_moe_table *tbl_u, const ftq_cuda_moe_table *tbl_g,
                                             const std::vector<ftq_tensor> &tv_u, const std::vector<ftq_tensor> *tv_g,
                                             uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
                                             uint32_t n_logical_experts, const std::vector<int32_t> *h_e2s,
                                             const std::vector<int32_t> &h_ids,
                                             uint32_t out_rows, uint32_t cols,
                                             const ftq_epilogue_desc &ep, uint32_t gemm_flags,
                                             bool inplace_bias, double tol, const char *tag) -> int {
                const uint32_t n_slots = uint32_t(tv_u.size());
                const uint32_t n_exp = (n_logical_experts > 0u) ? n_logical_experts : n_slots;
                std::vector<float> h_x((size_t)n_tokens * n_x_slots * cols);
                for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.3f * std::sin(float(i * 5u + 2u));

                auto bias_elems_for = [&](uint32_t kind) -> size_t {
                    if (kind == FTQ_BIAS_NONE) return 1u;
                    if (kind == FTQ_BIAS_BCAST) return out_rows;
                    if (kind == FTQ_BIAS_EXPERT) return size_t(n_exp) * out_rows;
                    return size_t(n_tokens) * top_k * out_rows;
                };
                std::vector<float> h_bias(bias_elems_for(ep.bias_kind), 0.0f);
                std::vector<float> h_gbias(bias_elems_for(ep.gate_bias_kind), 0.0f);
                for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = 0.15f * std::cos(float(i * 7u + 1u));
                for (size_t i = 0; i < h_gbias.size(); ++i) h_gbias[i] = -0.12f * std::sin(float(i * 11u + 3u));

                const float kSentinel = -42.5f;
                std::vector<float> ref_y((size_t)n_tokens * top_k * out_rows, kSentinel);
                std::vector<float> gpu_y((size_t)n_tokens * top_k * out_rows, kSentinel);
                if (inplace_bias) {
                    ref_y = h_bias;
                    gpu_y = h_bias;
                }

                for (uint32_t t = 0u; t < n_tokens; ++t) {
                    for (uint32_t s = 0u; s < top_k; ++s) {
                        int32_t raw_id = h_ids[(size_t)t * top_k + s];
                        int32_t slot = raw_id;
                        if (raw_id < 0) slot = -1;
                        else if (h_e2s) slot = (uint32_t(raw_id) < n_logical_experts) ? (*h_e2s)[raw_id] : -1;
                        if (slot < 0 || uint32_t(slot) >= n_slots) {
                            if (!(gemm_flags & FTQ_MOE_SKIP_MISSING)) {
                                std::fill_n(&ref_y[((size_t)t * top_k + s) * out_rows], out_rows, 0.0f);
                            }
                            continue;
                        }
                        ftq_epilogue_desc pair_ep = ep;
                        const void *pb = nullptr;
                        if (ep.bias_kind == FTQ_BIAS_BCAST) {
                            pb = h_bias.data();
                        } else if (ep.bias_kind == FTQ_BIAS_EXPERT) {
                            pair_ep.bias_kind = FTQ_BIAS_FULL;
                            pair_ep.bias_row_stride_bytes = 0u;
                            pb = h_bias.data() + size_t(raw_id) * out_rows;
                        } else if (ep.bias_kind == FTQ_BIAS_FULL) {
                            pair_ep.bias_row_stride_bytes = 0u;
                            pair_ep.bias_token_stride_bytes = 0u;
                            pb = inplace_bias ? (&ref_y[((size_t)t * top_k + s) * out_rows])
                                              : (&h_bias[((size_t)t * top_k + s) * out_rows]);
                        }
                        const void *pgb = nullptr;
                        if (ep.gate_bias_kind == FTQ_BIAS_BCAST) {
                            pgb = h_gbias.data();
                        } else if (ep.gate_bias_kind == FTQ_BIAS_EXPERT) {
                            pair_ep.gate_bias_kind = FTQ_BIAS_FULL;
                            pair_ep.gate_bias_row_stride_bytes = 0u;
                            pgb = h_gbias.data() + size_t(raw_id) * out_rows;
                        } else if (ep.gate_bias_kind == FTQ_BIAS_FULL) {
                            pair_ep.gate_bias_row_stride_bytes = 0u;
                            pair_ep.gate_bias_token_stride_bytes = 0u;
                            pgb = h_gbias.data() + ((size_t)t * top_k + s) * out_rows;
                        }
                        const float *px = &h_x[((size_t)t * n_x_slots + (s % n_x_slots)) * cols];
                        float *py = &ref_y[((size_t)t * top_k + s) * out_rows];
                        const ftq_tensor *pwg = tv_g ? &(*tv_g)[slot] : nullptr;
                        CCHECK(ftq_gemm_f32_with_epilogue(&tv_u[slot], pwg, 1u, px, ptrdiff_t(cols * sizeof(float)),
                                                          pb, pgb, &pair_ep, py, ptrdiff_t(out_rows * sizeof(float)), nullptr) == FTQ_OK, tag);
                    }
                }

                int32_t *d_ids = nullptr, *d_e2s = nullptr;
                float *d_x = nullptr, *d_y = nullptr, *d_b = nullptr, *d_gb = nullptr;
                CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&d_y, gpu_y.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&d_b, h_bias.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&d_gb, h_gbias.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(d_y, gpu_y.data(), gpu_y.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(d_b, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(d_gb, h_gbias.data(), h_gbias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                if (h_e2s) {
                    CCHECK(cudaMalloc(&d_e2s, h_e2s->size() * sizeof(int32_t)) == cudaSuccess, tag);
                    CCHECK(cudaMemcpyAsync(d_e2s, h_e2s->data(), h_e2s->size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                }

                ftq_moe_gemm_desc d{};
                d.struct_size = sizeof(d);
                d.flags = gemm_flags;
                d.n_tokens = n_tokens;
                d.top_k = top_k;
                d.n_x_slots = n_x_slots;
                d.n_logical_experts = n_logical_experts;
                const void *db_ptr = (ep.bias_kind == FTQ_BIAS_NONE) ? nullptr
                                   : (inplace_bias ? static_cast<const void *>(d_y) : static_cast<const void *>(d_b));
                const void *dgb_ptr = (ep.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr : static_cast<const void *>(d_gb);

                CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, tbl_g, &d, d_ids, d_e2s, d_x, db_ptr, dgb_ptr, &ep, d_y, stream) == FTQ_OK, tag);
                CCHECK(cudaMemcpyAsync(gpu_y.data(), d_y, gpu_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);

                for (uint32_t p = 0u; p < n_tokens * top_k; ++p) {
                    int32_t raw_id = h_ids[p];
                    int32_t slot = raw_id;
                    if (raw_id < 0) slot = -1;
                    else if (h_e2s) slot = (uint32_t(raw_id) < n_logical_experts) ? (*h_e2s)[raw_id] : -1;
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0u; r < out_rows; ++r) {
                        float gv = gpu_y[(size_t)p * out_rows + r];
                        float rv = ref_y[(size_t)p * out_rows + r];
                        if (slot < 0 || uint32_t(slot) >= n_slots) {
                            CCHECK(gv == rv, tag);
                        } else {
                            CCHECK(std::isfinite(gv), tag);
                            double diff = double(gv) - double(rv);
                            err2 += diff * diff;
                            norm2 += double(rv) * double(rv);
                        }
                    }
                    if (slot >= 0 && uint32_t(slot) < n_slots) {
                        CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
                    }
                }

                if (d_e2s) cudaFree(d_e2s);
                cudaFree(d_gb); cudaFree(d_b); cudaFree(d_y); cudaFree(d_x); cudaFree(d_ids);
                return 0;
            };

            /* 7a. PACKED_GATE_UP + SWIGLU on (512->1024) & (768->1536) for n_tokens=1 and n_tokens=16 */
            for (uint32_t out_r : {512u, 768u}) {
                const uint32_t cols = 256u, n_slots = 4u;
                std::vector<ftq::OwnedTensor> ot_p;
                std::vector<ftq_tensor> tv_p;
                uint8_t *d_bp = nullptr;
                ftq_cuda_moe_table *tbl_p = nullptr;
                if (build_moe_table(n_slots, 2u * out_r, cols, {32u, 32u, 32u, 32u}, 0u, ot_p, tv_p, &d_bp, &tbl_p) != 0) return 1;

                ftq_epilogue_desc ep{};
                ftq_epilogue_desc_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                std::vector<int32_t> ids1 = {0, 2, -1, 3};
                if (run_moe_with_epilogue(tbl_p, nullptr, tv_p, nullptr, 1u, 4u, 1u, 0u, nullptr, ids1,
                                          out_r, cols, ep, 0u, false, 1e-4, "moe ex packed swiglu M=1") != 0) return 1;
                ep.flags |= FTQ_EPILOGUE_PACKED_SWAPPED;
                if (run_moe_with_epilogue(tbl_p, nullptr, tv_p, nullptr, 1u, 4u, 1u, 0u, nullptr, ids1,
                                          out_r, cols, ep, FTQ_MOE_SKIP_MISSING, false, 1e-4, "moe ex packed swapped skip M=1") != 0) return 1;

                std::vector<int32_t> ids16(16u * 4u);
                for (uint32_t i = 0; i < 64u; ++i) ids16[i] = (i % 7u == 0u) ? -1 : int32_t(i % n_slots);
                ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                if (run_moe_with_epilogue(tbl_p, nullptr, tv_p, nullptr, 16u, 4u, 1u, 0u, nullptr, ids16,
                                          out_r, cols, ep, FTQ_GEMM_ALLOW_FP16, false, 5e-3, "moe ex packed swiglu M=16 fp16") != 0) return 1;

                ftq_cuda_moe_table_destroy(tbl_p);
                cudaFree(d_bp);
            }

            /* 7b. Dual tbl_gate + tbl (mixed rates) + BIAS_EXPERT + d_expert_to_slot + negative/missing slots + inplace bias==y */
            {
                const uint32_t out_r = 64u, cols = 256u, n_slots = 4u, n_log = 6u;
                std::vector<ftq::OwnedTensor> ot_u, ot_g, ot_rot_p;
                std::vector<ftq_tensor> tv_u, tv_g, tv_rot_p;
                uint8_t *d_bu = nullptr, *d_bg = nullptr, *d_brot = nullptr;
                ftq_cuda_moe_table *tbl_u = nullptr, *tbl_g = nullptr, *tbl_rot_p = nullptr;
                if (build_moe_table(n_slots, out_r, cols, {32u, 40u, 32u, 36u}, 0u, ot_u, tv_u, &d_bu, &tbl_u) != 0) return 1;
                if (build_moe_table(n_slots, out_r, cols, {40u, 32u, 32u, 32u}, 0u, ot_g, tv_g, &d_bg, &tbl_g) != 0) return 1;
                if (build_moe_table(2u, 256u, 128u, {32u, 32u}, FTQ_FLAG_ROT_BOTH_128, ot_rot_p, tv_rot_p, &d_brot, &tbl_rot_p) != 0) return 1;

                const std::vector<int32_t> e2s = {2, -1, 0, 3, -1, 1}; /* logical experts 1 & 4 missing */
                const std::vector<int32_t> ids1 = {0, 1, 5, -2};
                std::vector<int32_t> ids16(16u * 4u);
                for (uint32_t i = 0; i < 64u; ++i) ids16[i] = (i % 9u == 0u) ? 4 : int32_t(i % n_log);

                /* Negative validation tests */
                {
                    ftq_moe_gemm_desc d{}; d.struct_size = sizeof(d); d.n_tokens = 1u; d.top_k = 4u; d.n_x_slots = 1u;
                    ftq_epilogue_desc ep{}; ftq_epilogue_desc_init(&ep);
                    ep.glu_op = FTQ_GLU_SWIGLU;
                    int32_t *dummy_i = nullptr; float *dummy_f = nullptr;
                    CCHECK(cudaMalloc(&dummy_i, 16u * sizeof(int32_t)) == cudaSuccess, "moe neg i");
                    CCHECK(cudaMalloc(&dummy_f, 1024u * sizeof(float)) == cudaSuccess, "moe neg f");
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, tbl_g, &d, dummy_i, nullptr, dummy_f, nullptr, nullptr, nullptr, dummy_f, stream) == FTQ_ERROR_INVALID_ARG, "moe null ep tbl_gate");
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, nullptr, &d, dummy_i, nullptr, dummy_f, nullptr, nullptr, &ep, dummy_f, stream) == FTQ_ERROR_INVALID_ARG, "moe dual missing tbl_gate");
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, tbl_rot_p, &d, dummy_i, nullptr, dummy_f, nullptr, nullptr, &ep, dummy_f, stream) == FTQ_ERROR_BAD_SHAPE, "moe dual tbl_gate mismatch");
                    ep.struct_size = 60u;
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, tbl_g, &d, dummy_i, nullptr, dummy_f, nullptr, nullptr, &ep, dummy_f, stream) == FTQ_ERROR_ABI_MISMATCH, "moe ep bad struct_size");
                    ftq_epilogue_desc_init(&ep); ep.bias_kind = FTQ_BIAS_BCAST;
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_u, nullptr, &d, dummy_i, nullptr, dummy_f, dummy_f, nullptr, &ep, dummy_f, stream) == FTQ_ERROR_INVALID_ARG, "moe bcast bias==y");
                    cudaFree(dummy_f); cudaFree(dummy_i);
                }

                /* Dual tbl_gate + tbl + SWIGLU + BIAS_EXPERT */
                ftq_epilogue_desc ep{};
                ftq_epilogue_desc_init(&ep);
                ep.glu_op = FTQ_GLU_SWIGLU;
                ep.bias_kind = FTQ_BIAS_EXPERT;
                ep.gate_bias_kind = FTQ_BIAS_EXPERT;
                if (run_moe_with_epilogue(tbl_u, tbl_g, tv_u, &tv_g, 1u, 4u, 1u, n_log, &e2s, ids1,
                                          out_r, cols, ep, 0u, false, 1e-4, "moe ex dual expert bias M=1") != 0) return 1;
                if (run_moe_with_epilogue(tbl_u, tbl_g, tv_u, &tv_g, 1u, 4u, 1u, n_log, &e2s, ids1,
                                          out_r, cols, ep, FTQ_MOE_SKIP_MISSING, false, 1e-4, "moe ex dual expert bias skip M=1") != 0) return 1;
                if (run_moe_with_epilogue(tbl_u, tbl_g, tv_u, &tv_g, 16u, 4u, 1u, n_log, &e2s, ids16,
                                          out_r, cols, ep, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, false, 3e-2, "moe ex dual expert bias M=16") != 0) return 1;

                /* GLU_NONE + BIAS_EXPERT & inplace bias==y */
                ftq_epilogue_desc_init(&ep);
                ep.bias_kind = FTQ_BIAS_EXPERT;
                if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, 1u, 4u, 1u, n_log, &e2s, ids1,
                                          out_r, cols, ep, 0u, false, 1e-4, "moe ex bias_expert M=1") != 0) return 1;
                ep.bias_kind = FTQ_BIAS_FULL;
                if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, 1u, 4u, 1u, n_log, &e2s, ids1,
                                          out_r, cols, ep, 0u, true, 1e-4, "moe ex bias==y M=1") != 0) return 1;
                if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, 16u, 4u, 1u, n_log, &e2s, ids16,
                                          out_r, cols, ep, FTQ_GEMM_ALLOW_FP16, true, 3e-3, "moe ex bias==y M=16") != 0) return 1;

                /* Rotated MoE packed GLU fallback */
                ftq_epilogue_desc_init(&ep);
                ep.glu_op = FTQ_GLU_GEGLU;
                ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                ep.bias_kind = FTQ_BIAS_BCAST;
                ep.gate_bias_kind = FTQ_BIAS_EXPERT;
                const std::vector<int32_t> rids1 = {0, -1, 1, 0};
                if (run_moe_with_epilogue(tbl_rot_p, nullptr, tv_rot_p, nullptr, 1u, 4u, 1u, 0u, nullptr, rids1,
                                          128u, 128u, ep, 0u, false, 1e-4, "moe ex rot packed geglu M=1") != 0) return 1;

                ftq_cuda_moe_table_destroy(tbl_rot_p); cudaFree(d_brot);
                ftq_cuda_moe_table_destroy(tbl_g); cudaFree(d_bg);
                ftq_cuda_moe_table_destroy(tbl_u); cudaFree(d_bu);
            }

            /* 7c. Fast MoE Decode (T = 1..4, dp4a INT8 / half2) and fused packed gate/up + GLU grouped Prefill (T = 48) */
            {
                const uint32_t out_r = 64u, cols = 256u, n_slots = 4u, n_log = 6u, K = 4u;
                const uint32_t W8 = FTQ_GEMM_ALLOW_W8A8, H2 = FTQ_GEMM_ALLOW_FP16, SKIP = FTQ_MOE_SKIP_MISSING;
                std::vector<ftq::OwnedTensor> ot_u, ot_g, ot_p32, ot_p16, ot_p22;
                std::vector<ftq_tensor> tv_u, tv_g, tv_p32, tv_p16, tv_p22;
                uint8_t *d_bu = nullptr, *d_bg = nullptr, *d_b32 = nullptr, *d_b16 = nullptr, *d_b22 = nullptr;
                ftq_cuda_moe_table *tbl_u = nullptr, *tbl_g = nullptr, *tbl_p32 = nullptr, *tbl_p16 = nullptr, *tbl_p22 = nullptr;
                if (build_moe_table(n_slots, out_r, cols, {32u, 32u, 32u, 32u}, 0u, ot_u, tv_u, &d_bu, &tbl_u) != 0) return 1;
                if (build_moe_table(n_slots, out_r, cols, {32u, 32u, 32u, 32u}, 0u, ot_g, tv_g, &d_bg, &tbl_g) != 0) return 1;
                if (build_moe_table(n_slots, 2u * out_r, cols, {32u, 32u, 32u, 32u}, 0u, ot_p32, tv_p32, &d_b32, &tbl_p32) != 0) return 1;
                if (build_moe_table(n_slots, 2u * out_r, cols, {16u, 16u, 16u, 16u}, 0u, ot_p16, tv_p16, &d_b16, &tbl_p16) != 0) return 1;
                if (build_moe_table(n_slots, 2u * out_r, cols, {22u, 22u, 22u, 22u}, 0u, ot_p22, tv_p22, &d_b22, &tbl_p22) != 0) return 1;

                const std::vector<int32_t> e2s = {2, -1, 0, 3, -1, 1}; /* logical experts 1 & 4 missing */
                auto make_ids = [&](uint32_t T, bool logical) {
                    std::vector<int32_t> ids(size_t(T) * K);
                    for (uint32_t i = 0; i < ids.size(); ++i) {
                        if (logical) ids[i] = int32_t((i * 5u + 1u) % n_log);
                        else ids[i] = (i % 7u == 3u) ? -1 : int32_t((i * 3u + i / K) % n_slots);
                    }
                    return ids;
                };

                ftq_epilogue_desc ep{};
                for (uint32_t T = 1u; T <= 4u; ++T) {
                    const std::vector<int32_t> ids = make_ids(T, false);
                    const std::vector<int32_t> lids = make_ids(T, true);
                    for (uint32_t fl : {W8, H2}) {
                        const double tol = 3e-3;
                        /* Plain MoE decode (no epilogue work) routes through ftq_cuda_moe_gemm_f32_device */
                        ftq_epilogue_desc_init(&ep);
                        if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl, false, tol, "moe fast dec plain") != 0) return 1;
                        if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl | SKIP, false, tol, "moe fast dec plain skip") != 0) return 1;
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl, false, tol, "moe fast dec bcast") != 0) return 1;
                        ep.bias_kind = FTQ_BIAS_EXPERT;
                        if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, T, K, 1u, n_log, &e2s, lids,
                                                  out_r, cols, ep, fl | SKIP, false, tol, "moe fast dec expert e2s skip") != 0) return 1;
                        ep.bias_kind = FTQ_BIAS_FULL;
                        if (run_moe_with_epilogue(tbl_u, nullptr, tv_u, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl, true, tol, "moe fast dec bias==y") != 0) return 1;

                        ftq_epilogue_desc_init(&ep);
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        ep.gate_bias_kind = FTQ_BIAS_EXPERT;
                        if (run_moe_with_epilogue(tbl_p32, nullptr, tv_p32, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl, false, tol, "moe fast dec packed glu") != 0) return 1;
                        ep.glu_op = FTQ_GLU_GEGLU;
                        ep.flags |= FTQ_EPILOGUE_PACKED_SWAPPED;
                        ep.bias_kind = FTQ_BIAS_FULL;
                        ep.gate_bias_kind = FTQ_BIAS_BCAST;
                        if (run_moe_with_epilogue(tbl_p32, nullptr, tv_p32, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                  out_r, cols, ep, fl | SKIP, false, tol, "moe fast dec packed swapped skip") != 0) return 1;
                        ep.glu_op = FTQ_GLU_SWIGLU_OAI;
                        ep.glu_alpha = 1.5f;
                        ep.glu_limit = 5.0f;
                        ep.flags = FTQ_EPILOGUE_DEFAULT;
                        ep.bias_kind = FTQ_BIAS_EXPERT;
                        ep.gate_bias_kind = FTQ_BIAS_EXPERT;
                        if (run_moe_with_epilogue(tbl_u, tbl_g, tv_u, &tv_g, T, K, 1u, n_log, &e2s, lids,
                                                  out_r, cols, ep, fl, false, tol, "moe fast dec dual expert e2s") != 0) return 1;
                    }
                }

                /* Prefill T = 48 (192 pairs, all slots eligible): fused packed GLU on W8A8 (32/2, 32/0) and FP16 (44/0) */
                {
                    const uint32_t T = 48u;
                    const std::vector<int32_t> ids = make_ids(T, false);
                    const std::vector<int32_t> lids = make_ids(T, true);
                    struct PfCase { ftq_cuda_moe_table *tbl; const std::vector<ftq_tensor> *tv; uint32_t flags; double tol; const char *tag; };
                    const PfCase cases[] = {
                        {tbl_p32, &tv_p32, W8, 1.5e-2, "moe pf glu w8a8 32/2"},
                        {tbl_p16, &tv_p16, W8, 1.5e-2, "moe pf glu w8a8 32/0"},
                        {tbl_p22, &tv_p22, H2, 3e-3, "moe pf glu fp16 44/0"},
                        {tbl_p32, &tv_p32, H2, 3e-3, "moe pf glu w8a8 off fp16 32/2"},
                        {tbl_p32, &tv_p32, W8 | H2, 1.5e-2, "moe pf glu w8a8|fp16 32/2"},
                        {tbl_p32, &tv_p32, 0u, 1e-4, "moe pf glu default f32 fallback"},
                    };
                    for (const PfCase &pc : cases) {
                        for (int variant = 0; variant < 4; ++variant) {
                            ftq_epilogue_desc_init(&ep);
                            ep.glu_op = (variant & 1) ? FTQ_GLU_SWIGLU_CLAMP : FTQ_GLU_SWIGLU;
                            if (variant & 1) ep.glu_limit = 4.0f;
                            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | ((variant & 1) ? FTQ_EPILOGUE_PACKED_SWAPPED : 0u);
                            ep.bias_kind = (variant & 2) ? FTQ_BIAS_EXPERT : FTQ_BIAS_BCAST;
                            ep.gate_bias_kind = (variant & 2) ? FTQ_BIAS_BCAST : FTQ_BIAS_EXPERT;
                            const uint32_t fl = pc.flags | ((variant == 3) ? SKIP : 0u);
                            if (variant < 2) {
                                if (run_moe_with_epilogue(pc.tbl, nullptr, *pc.tv, nullptr, T, K, 1u, 0u, nullptr, ids,
                                                          out_r, cols, ep, fl, false, pc.tol, pc.tag) != 0) return 1;
                            } else {
                                if (run_moe_with_epilogue(pc.tbl, nullptr, *pc.tv, nullptr, T, K, 1u, n_log, &e2s, lids,
                                                          out_r, cols, ep, fl, false, pc.tol, pc.tag) != 0) return 1;
                            }
                        }
                    }
                    /* T = 16 (64 pairs <= 22 * slots) selects the M_TILE = 32 fused W8A8 kernel */
                    {
                        const std::vector<int32_t> ids16 = make_ids(16u, false);
                        ftq_epilogue_desc_init(&ep);
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        ep.gate_bias_kind = FTQ_BIAS_EXPERT;
                        for (const PfCase &pc : {cases[0], cases[1]}) {
                            if (run_moe_with_epilogue(pc.tbl, nullptr, *pc.tv, nullptr, 16u, K, 1u, 0u, nullptr, ids16,
                                                      out_r, cols, ep, pc.flags, false, pc.tol, "moe pf glu w8a8 T=16 m32") != 0) return 1;
                        }
                    }
                    /* Unsupported FULL bias declines the fused route and takes the general fallback */
                    ftq_epilogue_desc_init(&ep);
                    ep.glu_op = FTQ_GLU_SWIGLU;
                    ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                    ep.bias_kind = FTQ_BIAS_FULL;
                    if (run_moe_with_epilogue(tbl_p32, nullptr, tv_p32, nullptr, T, K, 1u, 0u, nullptr, ids,
                                              out_r, cols, ep, W8, false, 1.5e-2, "moe pf glu full bias fallback") != 0) return 1;
                }

                /* Tall packed table (out_rows 512): decode at T = 4 selects the two-row-tile (TRC = 2) fast kernel */
                {
                    const uint32_t out_t = 512u;
                    std::vector<ftq::OwnedTensor> ot_t;
                    std::vector<ftq_tensor> tv_t;
                    uint8_t *d_bt = nullptr;
                    ftq_cuda_moe_table *tbl_t = nullptr;
                    if (build_moe_table(n_slots, 2u * out_t, cols, {32u, 32u, 32u, 32u}, 0u, ot_t, tv_t, &d_bt, &tbl_t) != 0) return 1;
                    const std::vector<int32_t> ids4 = make_ids(4u, false);
                    for (uint32_t fl : {W8, H2}) {
                        const double tol = 3e-3;
                        ftq_epilogue_desc_init(&ep);
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        if (run_moe_with_epilogue(tbl_t, nullptr, tv_t, nullptr, 4u, K, 1u, 0u, nullptr, ids4,
                                                  out_t, cols, ep, fl, false, tol, "moe fast dec tall packed glu") != 0) return 1;
                        ftq_epilogue_desc_init(&ep);
                        ep.bias_kind = FTQ_BIAS_BCAST;
                        if (run_moe_with_epilogue(tbl_t, nullptr, tv_t, nullptr, 4u, K, 1u, 0u, nullptr, ids4,
                                                  2u * out_t, cols, ep, fl | SKIP, false, tol, "moe fast dec tall bcast skip") != 0) return 1;
                    }
                    ftq_cuda_moe_table_destroy(tbl_t);
                    cudaFree(d_bt);
                }

                /* ROT_IN-only packed table at T = 48: the fused prefill consumes sorted, rotated activations */
                {
                    std::vector<ftq::OwnedTensor> ot_r;
                    std::vector<ftq_tensor> tv_r;
                    uint8_t *d_br = nullptr;
                    ftq_cuda_moe_table *tbl_r = nullptr;
                    if (build_moe_table(n_slots, 2u * out_r, cols, {32u, 32u, 32u, 32u}, FTQ_FLAG_ROT_IN_128, ot_r, tv_r, &d_br, &tbl_r) != 0) return 1;
                    const std::vector<int32_t> ids48 = make_ids(48u, false);
                    /* Rotated W8A8 GLU error matches the unfused grouped route (max per-pair ~2e-2), hence 2.5e-2 */
                    for (uint32_t fl : {W8, H2, W8 | SKIP}) {
                        const double tol = (fl & W8) ? 2.5e-2 : 3e-3;
                        ftq_epilogue_desc_init(&ep);
                        ep.glu_op = FTQ_GLU_SWIGLU;
                        ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED;
                        ep.bias_kind = FTQ_BIAS_EXPERT;
                        ep.gate_bias_kind = FTQ_BIAS_BCAST;
                        if (run_moe_with_epilogue(tbl_r, nullptr, tv_r, nullptr, 48u, K, 1u, 0u, nullptr, ids48,
                                                  out_r, cols, ep, fl, false, tol, "moe pf glu rot_in") != 0) return 1;
                    }
                    ftq_cuda_moe_table_destroy(tbl_r);
                    cudaFree(d_br);
                }

                /* Packed-GLU prefill table eligibility checks (nullptr, eligible W8A8, mixed slots, FP16 LUT, ROT_OUT, rows % 32 != 0) */
                {
                    int cur_dev = 0;
                    cudaDeviceProp prop{};
                    CCHECK(cudaGetDevice(&cur_dev) == cudaSuccess, "packed glu elig dev");
                    CCHECK(cudaGetDeviceProperties(&prop, cur_dev) == cudaSuccess, "packed glu elig prop");
                    const int expect_ok = (prop.major >= 8) ? 1 : 0;
                    CCHECK(ftq_cuda_moe_table_is_packed_glu_prefill_eligible(nullptr) == 0, "packed glu elig nullptr");
                    CCHECK(ftq_cuda_moe_table_is_packed_glu_prefill_eligible(tbl_p32) == expect_ok, "packed glu elig tbl_p32");

                    auto check_inelig = [&](uint32_t er, uint32_t ec, uint16_t erate, uint32_t eflags, uint8_t elut, const char *tag) -> int {
                        std::vector<float> ew(size_t(er) * ec, 0.1f);
                        ftq::OwnedTensor eot = ftq::encode_f32(ew.data(), er, ec, erate, eflags, FTQ_QUALITY_FAST,
                                                               &pool_ex, &eo_ex, elut, FTQ_SCALE_FP32);
                        std::vector<uint8_t> eblob;
                        if (serialize_blob(eot.view(), eblob) != 0) return 1;
                        uint8_t *d_eb = nullptr;
                        ftq_cuda_moe_table *etbl = nullptr;
                        int rc = 1;
                        if (cudaMalloc(&d_eb, eblob.size()) == cudaSuccess &&
                            cudaMemcpy(d_eb, eblob.data(), eblob.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                            ftq_cuda_moe_table_from_device_blobs(ctx, 1u, eblob.data(), d_eb, eblob.size(), &etbl) == FTQ_OK &&
                            ftq_cuda_moe_table_is_packed_glu_prefill_eligible(etbl) == 0) {
                            rc = 0;
                        }
                        if (etbl) ftq_cuda_moe_table_destroy(etbl);
                        if (d_eb) cudaFree(d_eb);
                        CCHECK(rc == 0, tag);
                        return rc;
                    };
                    if (check_inelig(64u, 128u, 40u, 0u, FTQ_LUT_FP16_1024, "packed glu inelig fp16 lut") != 0) return 1;
                    if (check_inelig(64u, 128u, 32u, FTQ_FLAG_ROT_OUT_128, FTQ_LUT_INT8_1024, "packed glu inelig rot_out") != 0) return 1;
                    if (check_inelig(48u, 128u, 32u, 0u, FTQ_LUT_INT8_1024, "packed glu inelig rows%32!=0") != 0) return 1;

                    /* Mixed 2-slot table: slot 0 W8A8-eligible, slot 1 FP16 LUT -> ineligible */
                    std::vector<float> mw(size_t(64u) * 128u, 0.1f);
                    ftq::OwnedTensor mt0 = ftq::encode_f32(mw.data(), 64u, 128u, 32u, 0u, FTQ_QUALITY_FAST,
                                                           &pool_ex, &eo_ex, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                    ftq::OwnedTensor mt1 = ftq::encode_f32(mw.data(), 64u, 128u, 40u, 0u, FTQ_QUALITY_FAST,
                                                           &pool_ex, &eo_ex, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);
                    std::vector<uint8_t> mb0, mb1;
                    if (serialize_blob(mt0.view(), mb0) != 0 || serialize_blob(mt1.view(), mb1) != 0 ||
                        mb0.size() < 64u || mb1.size() < 64u) return 1;
                    std::vector<uint8_t> mheaders(128u);
                    std::memcpy(mheaders.data(), mb0.data(), 64u);
                    std::memcpy(mheaders.data() + 64u, mb1.data(), 64u);
                    std::vector<uint8_t> mjoined;
                    mjoined.reserve(mb0.size() + mb1.size());
                    mjoined.insert(mjoined.end(), mb0.begin(), mb0.end());
                    mjoined.insert(mjoined.end(), mb1.begin(), mb1.end());
                    uint8_t *d_mj = nullptr;
                    ftq_cuda_moe_table *mtbl = nullptr;
                    int mix_rc = 1;
                    if (cudaMalloc(&d_mj, mjoined.size()) == cudaSuccess &&
                        cudaMemcpy(d_mj, mjoined.data(), mjoined.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                        ftq_cuda_moe_table_from_device_blobs(ctx, 2u, mheaders.data(), d_mj, 0ull, &mtbl) == FTQ_OK &&
                        ftq_cuda_moe_table_is_packed_glu_prefill_eligible(mtbl) == 0) {
                        mix_rc = 0;
                    }
                    if (mtbl) ftq_cuda_moe_table_destroy(mtbl);
                    if (d_mj) cudaFree(d_mj);
                    CCHECK(mix_rc == 0, "packed glu inelig mixed slots");
                }

                ftq_cuda_moe_table_destroy(tbl_p22); cudaFree(d_b22);
                ftq_cuda_moe_table_destroy(tbl_p16); cudaFree(d_b16);
                ftq_cuda_moe_table_destroy(tbl_p32); cudaFree(d_b32);
                ftq_cuda_moe_table_destroy(tbl_g); cudaFree(d_bg);
                ftq_cuda_moe_table_destroy(tbl_u); cudaFree(d_bu);
            }

            /* P1-1 regression: FB=2 with fine_delta=2.0 (step=128 > 85) must not carry across bytes in pf_fine_i8x4<2> */
            {
                const uint32_t R_fb = 32u, out_fb = 16u, C_fb = 64u, T_fb = 32u;
                ftq_format fmt_fb{};
                ftq_format_init(&fmt_fb, R_fb, C_fb, 32u); /* nc=32, fb=2 */
                fmt_fb.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_fb.lut_kind = FTQ_LUT_INT8_1024;
                fmt_fb.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_fb.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_fb.scale_kind = FTQ_SCALE_FP32;
                fmt_fb.fine_delta = 2.0f;
                ftq_buffer_sizes bsz{};
                CCHECK(ftq_encode_sizes(&fmt_fb, nullptr, &bsz) == FTQ_OK, "fb2 enc sizes");
                std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                ftq_rate_spec sp32{};
                CCHECK(ftq_rate_info(32u, &sp32) == FTQ_OK && sp32.nc == 32u && sp32.fine_bits == 2u, "fb2 rate32");
                const size_t n_tiles = bsz.payload_bytes / sp32.tile_bytes;
                for (size_t ti = 0; ti < n_tiles; ++ti) {
                    std::memset(pay.data() + ti * sp32.tile_bytes + size_t(sp32.coarse_words) * 4u,
                                0xAAu, size_t(sp32.fine_words) * 4u); /* fine code=2 -> +64/64 = +1.0 */
                }
                std::vector<float> sc(R_fb, 1.0f);
                std::vector<int8_t> clut(bsz.lut_bytes, 0); /* coarse=0 -> total weight exactly +64 -> 1.0 */
                ftq_section_spans sp{};
                sp.payload = pay.data(); sp.payload_bytes = pay.size();
                sp.scales = sc.data(); sp.scales_bytes = sc.size() * sizeof(float);
                sp.lut = clut.data(); sp.lut_bytes = clut.size();
                ftq_tensor tv_fb{};
                CCHECK(ftq_tensor_from_sections(&fmt_fb, &sp, &tv_fb) == FTQ_OK, "fb2 tv");
                uint64_t blob_bytes = 0u, written = 0u;
                CCHECK(ftq_blob_size(&tv_fb, &blob_bytes) == FTQ_OK, "fb2 blob size");
                std::vector<uint8_t> blob(blob_bytes);
                CCHECK(ftq_blob_write(&tv_fb, blob.data(), blob.size(), &written) == FTQ_OK, "fb2 blob write");
                uint8_t *d_blob = nullptr;
                CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess, "fb2 malloc");
                CCHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "fb2 h2d");
                ftq_cuda_moe_table *tbl_fb = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), d_blob, blob_bytes, &tbl_fb) == FTQ_OK, "fb2 tbl");

                std::vector<float> hx(size_t(T_fb) * C_fb, 1.0f), hy_plain(size_t(T_fb) * R_fb), hy_glu(size_t(T_fb) * out_fb);
                std::vector<int32_t> ids_fb(T_fb, 0);
                float *dx = nullptr, *dy = nullptr;
                int32_t *dids = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "fb2 dx");
                CCHECK(cudaMalloc(&dy, size_t(T_fb) * R_fb * sizeof(float)) == cudaSuccess, "fb2 dy");
                CCHECK(cudaMalloc(&dids, ids_fb.size() * sizeof(int32_t)) == cudaSuccess, "fb2 dids");
                CCHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "fb2 hx");
                CCHECK(cudaMemcpy(dids, ids_fb.data(), ids_fb.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "fb2 dids h2d");

                ftq_moe_gemm_desc mdesc{};
                mdesc.struct_size = sizeof(ftq_moe_gemm_desc);
                mdesc.n_tokens = T_fb;
                mdesc.top_k = 1u;
                mdesc.n_x_slots = 1u;
                mdesc.ids_slot_stride_bytes = sizeof(int32_t);
                mdesc.ids_token_stride_bytes = sizeof(int32_t);
                mdesc.x_slot_stride_bytes = size_t(C_fb) * sizeof(float);
                mdesc.x_token_stride_bytes = size_t(C_fb) * sizeof(float);
                mdesc.y_slot_stride_bytes = size_t(R_fb) * sizeof(float);
                mdesc.y_token_stride_bytes = size_t(R_fb) * sizeof(float);
                mdesc.flags = FTQ_GEMM_ALLOW_W8A8;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_fb, &mdesc, dids, nullptr, dx, dy, stream) == FTQ_OK, "fb2 plain");
                CCHECK(cudaMemcpyAsync(hy_plain.data(), dy, hy_plain.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb2 d2h plain");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fb2 sync plain");
                for (float v : hy_plain) CCHECK(std::fabs(v - float(C_fb)) < 1e-3f, "fb2 step128 plain exact");

                ftq_epilogue_desc ep_fb{};
                ftq_epilogue_desc_init(&ep_fb);
                ep_fb.glu_op = FTQ_GLU_SWIGLU;
                ep_fb.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                mdesc.y_slot_stride_bytes = size_t(out_fb) * sizeof(float);
                mdesc.y_token_stride_bytes = size_t(out_fb) * sizeof(float);
                CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_fb, nullptr, &mdesc, dids, nullptr, dx,
                                                                  nullptr, nullptr, &ep_fb, dy, stream) == FTQ_OK, "fb2 glu");
                CCHECK(cudaMemcpyAsync(hy_glu.data(), dy, hy_glu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "fb2 d2h glu");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fb2 sync glu");
                const float exp_glu = (float(C_fb) / (1.0f + std::exp(-float(C_fb)))) * float(C_fb);
                for (float v : hy_glu) CCHECK(std::fabs(v - exp_glu) <= 1e-3f * exp_glu, "fb2 step128 glu exact");

                cudaFree(dids); cudaFree(dy); cudaFree(dx);
                ftq_cuda_moe_table_destroy(tbl_fb);
                cudaFree(d_blob);
            }

            /* P1-3 regression: K=133152 (> 133120 W8A8 single-warp INT32 limit) must fall back cleanly without INT32 wrap */
            {
                const uint32_t R_k = 16u, C_k = 133152u, T_k = 16u;
                ftq_format fmt_k{};
                ftq_format_init(&fmt_k, R_k, C_k, 16u); /* nc=32, fb=0 */
                fmt_k.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_k.lut_kind = FTQ_LUT_INT8_512;
                fmt_k.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_k.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_k.scale_kind = FTQ_SCALE_FP32;
                ftq_buffer_sizes bsz{};
                CCHECK(ftq_encode_sizes(&fmt_k, nullptr, &bsz) == FTQ_OK, "k133152 enc sizes");
                std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                std::vector<float> sc(R_k, 1.0f);
                std::vector<int8_t> clut(bsz.lut_bytes, 0);
                clut[0] = 127; clut[1] = 127;
                ftq_section_spans sp{};
                sp.payload = pay.data(); sp.payload_bytes = pay.size();
                sp.scales = sc.data(); sp.scales_bytes = sc.size() * sizeof(float);
                sp.lut = clut.data(); sp.lut_bytes = clut.size();
                ftq_tensor tv_k{};
                CCHECK(ftq_tensor_from_sections(&fmt_k, &sp, &tv_k) == FTQ_OK, "k133152 tv");
                uint64_t blob_bytes = 0u, written = 0u;
                CCHECK(ftq_blob_size(&tv_k, &blob_bytes) == FTQ_OK, "k133152 blob size");
                std::vector<uint8_t> blob(blob_bytes);
                CCHECK(ftq_blob_write(&tv_k, blob.data(), blob.size(), &written) == FTQ_OK, "k133152 blob write");
                uint8_t *d_blob = nullptr;
                CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess, "k133152 malloc");
                CCHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "k133152 h2d");
                ftq_cuda_moe_table *tbl_k = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), d_blob, blob_bytes, &tbl_k) == FTQ_OK, "k133152 tbl");

                std::vector<float> hx(size_t(T_k) * C_k, 1.0f), hy(size_t(T_k) * R_k);
                std::vector<int32_t> ids_k(T_k, 0);
                float *dx = nullptr, *dy = nullptr;
                int32_t *dids = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "k133152 dx");
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "k133152 dy");
                CCHECK(cudaMalloc(&dids, ids_k.size() * sizeof(int32_t)) == cudaSuccess, "k133152 dids");
                CCHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "k133152 hx");
                CCHECK(cudaMemcpy(dids, ids_k.data(), ids_k.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "k133152 dids");

                ftq_moe_gemm_desc mdesc{};
                mdesc.struct_size = sizeof(ftq_moe_gemm_desc);
                mdesc.n_tokens = T_k;
                mdesc.top_k = 1u;
                mdesc.n_x_slots = 1u;
                mdesc.ids_slot_stride_bytes = sizeof(int32_t);
                mdesc.ids_token_stride_bytes = sizeof(int32_t);
                mdesc.x_slot_stride_bytes = size_t(C_k) * sizeof(float);
                mdesc.x_token_stride_bytes = size_t(C_k) * sizeof(float);
                mdesc.y_slot_stride_bytes = size_t(R_k) * sizeof(float);
                mdesc.y_token_stride_bytes = size_t(R_k) * sizeof(float);
                const float expected = float(C_k) * (127.0f / 64.0f);
                for (uint32_t fl : {uint32_t(FTQ_GEMM_ALLOW_W8A8), uint32_t(FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16)}) {
                    mdesc.flags = fl;
                    CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_k, &mdesc, dids, nullptr, dx, dy, stream) == FTQ_OK, "k133152 gemm");
                    CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "k133152 d2h");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "k133152 sync");
                    for (float v : hy) {
                        CCHECK(std::fabs(v - expected) <= 5e-3f * expected, "k133152 positive non-wrapped output");
                    }
                }
                cudaFree(dids); cudaFree(dy); cudaFree(dx);
                ftq_cuda_moe_table_destroy(tbl_k);
                cudaFree(d_blob);
            }

            /* Regression M1: FTQ_VERIFY_I8_OVERFLOW=OFF MoE W8A8 coarse+fine (+127 + 1) saturates to +127 (no -128 wrap) */
            {
                const uint32_t R_sat = 32u, out_sat = 16u, C_sat = 64u, T_sat = 32u;
                for (uint16_t rq3 : {uint16_t(24u), uint16_t(32u)}) {
                    ftq_format fmt_s{};
                    ftq_format_init(&fmt_s, R_sat, C_sat, rq3);
                    fmt_s.flags = FTQ_FLAG_CUSTOM_LUT;
                    fmt_s.lut_kind = FTQ_LUT_INT8_1024;
                    fmt_s.lut_id = FTQ_LUT_ID_CUSTOM;
                    fmt_s.lut_version = FTQ_LUT_VER_CUSTOM;
                    fmt_s.scale_kind = FTQ_SCALE_FP32;
                    fmt_s.fine_delta = 1.0f / 32.0f; /* half_step = 1 */
                    ftq_buffer_sizes bsz{};
                    CCHECK(ftq_encode_sizes(&fmt_s, nullptr, &bsz) == FTQ_OK, "moe sat127 sizes");
                    ftq_rate_spec spr{};
                    CCHECK(ftq_rate_info(rq3, &spr) == FTQ_OK, "moe sat127 rate");
                    std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                    const size_t n_tiles = bsz.payload_bytes / spr.tile_bytes;
                    for (size_t ti = 0; ti < n_tiles; ++ti) {
                        std::memset(pay.data() + ti * spr.tile_bytes + size_t(spr.coarse_words) * 4u,
                                    0xFFu, size_t(spr.fine_words) * 4u);
                    }
                    std::vector<float> sc(R_sat, 64.0f);
                    std::vector<int8_t> clut(bsz.lut_bytes, 127);
                    ftq_section_spans sp{};
                    sp.payload = pay.data(); sp.payload_bytes = pay.size();
                    sp.scales = sc.data(); sp.scales_bytes = sc.size() * sizeof(float);
                    sp.lut = clut.data(); sp.lut_bytes = clut.size();
                    ftq_tensor tv_s{};
                    CCHECK(ftq_tensor_from_sections(&fmt_s, &sp, &tv_s) == FTQ_OK, "moe sat127 tv");
                    std::vector<uint8_t> blob;
                    if (serialize_blob(tv_s, blob) != 0) return 1;
                    uint8_t *d_blob = nullptr;
                    CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess, "moe sat127 malloc");
                    CCHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "moe sat127 h2d");
                    ftq_cuda_moe_table *tbl_s = nullptr;
                    CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), d_blob, blob.size(), &tbl_s) == FTQ_OK, "moe sat127 tbl");

                    std::vector<float> hx(size_t(T_sat) * C_sat, 1.0f);
                    std::vector<float> hy_plain(size_t(T_sat) * R_sat), hy_glu(size_t(T_sat) * out_sat);
                    std::vector<int32_t> ids_s(T_sat, 0);
                    float *dx = nullptr, *dy = nullptr;
                    int32_t *dids = nullptr;
                    CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "moe sat127 dx");
                    CCHECK(cudaMalloc(&dy, size_t(T_sat) * R_sat * sizeof(float)) == cudaSuccess, "moe sat127 dy");
                    CCHECK(cudaMalloc(&dids, ids_s.size() * sizeof(int32_t)) == cudaSuccess, "moe sat127 dids");
                    CCHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "moe sat127 hx");
                    CCHECK(cudaMemcpy(dids, ids_s.data(), ids_s.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "moe sat127 ids");

                    ftq_moe_gemm_desc mdesc{};
                    mdesc.struct_size = sizeof(ftq_moe_gemm_desc);
                    mdesc.n_tokens = T_sat;
                    mdesc.top_k = 1u;
                    mdesc.n_x_slots = 1u;
                    mdesc.ids_slot_stride_bytes = sizeof(int32_t);
                    mdesc.ids_token_stride_bytes = sizeof(int32_t);
                    mdesc.x_slot_stride_bytes = size_t(C_sat) * sizeof(float);
                    mdesc.x_token_stride_bytes = size_t(C_sat) * sizeof(float);
                    mdesc.y_slot_stride_bytes = size_t(R_sat) * sizeof(float);
                    mdesc.y_token_stride_bytes = size_t(R_sat) * sizeof(float);
                    mdesc.flags = FTQ_GEMM_ALLOW_W8A8;
                    CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_s, &mdesc, dids, nullptr, dx, dy, stream) == FTQ_OK, "moe sat127 plain");
                    CCHECK(cudaMemcpyAsync(hy_plain.data(), dy, hy_plain.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe sat127 d2h plain");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe sat127 sync plain");

#if !defined(FTQ_VERIFY_I8_OVERFLOW)
                    const float expected = 127.0f * float(C_sat);
#else
                    const float expected = float(127 + ((rq3 == 24u) ? 1 : 3)) * float(C_sat);
#endif
                    for (float v : hy_plain) {
                        CCHECK(std::isfinite(v) && v > 0.0f, "moe sat127 plain positive");
                        CCHECK(std::fabs(v - expected) <= 1e-2f * expected, "moe sat127 plain exact");
                    }

                    ftq_epilogue_desc ep_s{};
                    ftq_epilogue_desc_init(&ep_s);
                    ep_s.glu_op = FTQ_GLU_SWIGLU;
                    ep_s.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                    mdesc.y_slot_stride_bytes = size_t(out_sat) * sizeof(float);
                    mdesc.y_token_stride_bytes = size_t(out_sat) * sizeof(float);
                    CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_s, nullptr, &mdesc, dids, nullptr, dx,
                                                                      nullptr, nullptr, &ep_s, dy, stream) == FTQ_OK, "moe sat127 glu");
                    CCHECK(cudaMemcpyAsync(hy_glu.data(), dy, hy_glu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe sat127 d2h glu");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe sat127 sync glu");
                    const float exp_glu = (expected / (1.0f + std::exp(-expected))) * expected;
                    for (float v : hy_glu) {
                        CCHECK(std::isfinite(v) && v > 0.0f, "moe sat127 glu positive");
                        CCHECK(std::fabs(v - exp_glu) <= 2e-2f * exp_glu, "moe sat127 glu exact");
                    }
                    cudaFree(dids); cudaFree(dy); cudaFree(dx);
                    ftq_cuda_moe_table_destroy(tbl_s);
                    cudaFree(d_blob);
                }
            }

            /* Regression M2: sm_89 grouped MoE FP16 accumulation overflow guard (K=256, max_abs_w=64, x=8 -> >65504) */
            {
                const uint32_t R_ovf = 64u, C_ovf = 256u, T_ovf = 64u;
                ftq_format fmt_ovf{};
                ftq_format_init(&fmt_ovf, R_ovf, C_ovf, FTQ_BPW_2_000); /* nc=32, fb=0 */
                fmt_ovf.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_ovf.lut_kind = FTQ_LUT_FP16_1024;
                fmt_ovf.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_ovf.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_ovf.scale_kind = FTQ_SCALE_FP32;
                ftq_buffer_sizes bsz{};
                CCHECK(ftq_encode_sizes(&fmt_ovf, nullptr, &bsz) == FTQ_OK, "moe f16 ovf sizes");
                std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                std::vector<uint8_t> clut(bsz.lut_bytes, 0u);
                const uint16_t h64 = f32_to_f16(64.0f);
                for (size_t off = 0; off + 2u <= clut.size(); off += 2u) std::memcpy(clut.data() + off, &h64, 2u);
                std::vector<float> sc(R_ovf);
                for (uint32_t r = 0u; r < R_ovf; ++r) sc[r] = 0.5f + 0.01f * float(r % 13u);
                ftq_section_spans sp{};
                sp.payload = pay.data(); sp.payload_bytes = pay.size();
                sp.scales = sc.data(); sp.scales_bytes = sc.size() * sizeof(float);
                sp.lut = clut.data(); sp.lut_bytes = clut.size();
                ftq_tensor tv_ovf{};
                CCHECK(ftq_tensor_from_sections(&fmt_ovf, &sp, &tv_ovf) == FTQ_OK, "moe f16 ovf tv");
                std::vector<uint8_t> blob;
                if (serialize_blob(tv_ovf, blob) != 0) return 1;
                uint8_t *d_blob = nullptr;
                CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess, "moe f16 ovf malloc");
                CCHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "moe f16 ovf h2d");
                ftq_cuda_moe_table *tbl_ovf = nullptr;
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), d_blob, blob.size(), &tbl_ovf) == FTQ_OK, "moe f16 ovf tbl");

                std::vector<float> hx(size_t(T_ovf) * C_ovf), hy(size_t(T_ovf) * R_ovf, 0.0f), ref_y(size_t(T_ovf) * R_ovf, 0.0f);
                for (uint32_t m = 0u; m < T_ovf; ++m) {
                    const float xv = (m & 1u) ? 7.5f : 8.0f;
                    for (uint32_t c = 0u; c < C_ovf; ++c) hx[size_t(m) * C_ovf + c] = xv;
                }
                CCHECK(ftq_gemm_f32(&tv_ovf, T_ovf, hx.data(), ptrdiff_t(C_ovf * sizeof(float)),
                                    ref_y.data(), ptrdiff_t(R_ovf * sizeof(float)), nullptr) == FTQ_OK, "moe f16 ovf cpu ref");

                std::vector<int32_t> ids_ovf(T_ovf, 0);
                float *dx = nullptr, *dy = nullptr;
                int32_t *dids = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "moe f16 ovf dx");
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "moe f16 ovf dy");
                CCHECK(cudaMalloc(&dids, ids_ovf.size() * sizeof(int32_t)) == cudaSuccess, "moe f16 ovf dids");
                CCHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "moe f16 ovf hx");
                CCHECK(cudaMemcpy(dids, ids_ovf.data(), ids_ovf.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "moe f16 ovf ids");

                ftq_moe_gemm_desc mdesc{};
                mdesc.struct_size = sizeof(ftq_moe_gemm_desc);
                mdesc.n_tokens = T_ovf;
                mdesc.top_k = 1u;
                mdesc.n_x_slots = 1u;
                mdesc.ids_slot_stride_bytes = sizeof(int32_t);
                mdesc.ids_token_stride_bytes = sizeof(int32_t);
                mdesc.x_slot_stride_bytes = size_t(C_ovf) * sizeof(float);
                mdesc.x_token_stride_bytes = size_t(C_ovf) * sizeof(float);
                mdesc.y_slot_stride_bytes = size_t(R_ovf) * sizeof(float);
                mdesc.y_token_stride_bytes = size_t(R_ovf) * sizeof(float);
                mdesc.flags = FTQ_GEMM_ALLOW_FP16;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_ovf, &mdesc, dids, nullptr, dx, dy, stream) == FTQ_OK, "moe f16 ovf gemm");
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "moe f16 ovf d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe f16 ovf sync");

                for (uint32_t m = 0u; m < T_ovf; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0u; r < R_ovf; ++r) {
                        float gv = hy[size_t(m) * R_ovf + r];
                        CCHECK(std::isfinite(gv), "moe f16 ovf finite");
                        double rv = double(ref_y[size_t(m) * R_ovf + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "moe f16 ovf matches CPU ref");
                }
                cudaFree(dids); cudaFree(dy); cudaFree(dx);
                ftq_cuda_moe_table_destroy(tbl_ovf);
                cudaFree(d_blob);
            }

            /* Regression M3: MoE W8A8 extreme w_scale FTZ (2^-124) & complementary scale (2^120 * 2^-100) */
            {
                const uint32_t R_ex = 32u, out_ex = 16u, C_ex = 64u, T_ex = 32u;
                ftq_format fmt_ex{};
                ftq_format_init(&fmt_ex, R_ex, C_ex, 16u);
                fmt_ex.flags = FTQ_FLAG_CUSTOM_LUT;
                fmt_ex.lut_kind = FTQ_LUT_INT8_1024;
                fmt_ex.lut_id = FTQ_LUT_ID_CUSTOM;
                fmt_ex.lut_version = FTQ_LUT_VER_CUSTOM;
                fmt_ex.scale_kind = FTQ_SCALE_FP32;
                ftq_buffer_sizes bsz{};
                CCHECK(ftq_encode_sizes(&fmt_ex, nullptr, &bsz) == FTQ_OK, "moe w8a8 ex sizes");
                std::vector<uint8_t> pay(bsz.payload_bytes, 0u);
                std::vector<int8_t> clut(bsz.lut_bytes, 64); /* +1.0 */

                const struct { float w_sc; float x_v; bool test_glu; const char *tag; } cases[2] = {
                    {std::ldexp(1.0f, -124), 1.0f, false, "moe w8a8 tiny w_scale 2^-124"},
                    {std::ldexp(1.0f, 120), std::ldexp(1.0f, -100), true, "moe w8a8 comp scales 2^120 * 2^-100"},
                };
                for (const auto &cs_ex : cases) {
                    std::vector<float> sc(R_ex, cs_ex.w_sc);
                    ftq_section_spans sp{};
                    sp.payload = pay.data(); sp.payload_bytes = pay.size();
                    sp.scales = sc.data(); sp.scales_bytes = sc.size() * sizeof(float);
                    sp.lut = clut.data(); sp.lut_bytes = clut.size();
                    ftq_tensor tv_ex{};
                    CCHECK(ftq_tensor_from_sections(&fmt_ex, &sp, &tv_ex) == FTQ_OK, cs_ex.tag);
                    std::vector<uint8_t> blob;
                    if (serialize_blob(tv_ex, blob) != 0) return 1;
                    uint8_t *d_blob = nullptr;
                    CCHECK(cudaMalloc(&d_blob, blob.size()) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, cs_ex.tag);
                    ftq_cuda_moe_table *tbl_ex = nullptr;
                    CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), d_blob, blob.size(), &tbl_ex) == FTQ_OK, cs_ex.tag);

                    std::vector<float> hx(size_t(T_ex) * C_ex, cs_ex.x_v);
                    std::vector<float> hy_plain(size_t(T_ex) * R_ex), hy_glu(size_t(T_ex) * out_ex);
                    std::vector<int32_t> ids_ex(T_ex, 0);
                    float *dx = nullptr, *dy = nullptr;
                    int32_t *dids = nullptr;
                    CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMalloc(&dy, size_t(T_ex) * R_ex * sizeof(float)) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMalloc(&dids, ids_ex.size() * sizeof(int32_t)) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaMemcpy(dids, ids_ex.data(), ids_ex.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, cs_ex.tag);

                    ftq_moe_gemm_desc mdesc{};
                    mdesc.struct_size = sizeof(ftq_moe_gemm_desc);
                    mdesc.n_tokens = T_ex;
                    mdesc.top_k = 1u;
                    mdesc.n_x_slots = 1u;
                    mdesc.ids_slot_stride_bytes = sizeof(int32_t);
                    mdesc.ids_token_stride_bytes = sizeof(int32_t);
                    mdesc.x_slot_stride_bytes = size_t(C_ex) * sizeof(float);
                    mdesc.x_token_stride_bytes = size_t(C_ex) * sizeof(float);
                    mdesc.y_slot_stride_bytes = size_t(R_ex) * sizeof(float);
                    mdesc.y_token_stride_bytes = size_t(R_ex) * sizeof(float);
                    mdesc.flags = FTQ_GEMM_ALLOW_W8A8;
                    CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_ex, &mdesc, dids, nullptr, dx, dy, stream) == FTQ_OK, cs_ex.tag);
                    CCHECK(cudaMemcpyAsync(hy_plain.data(), dy, hy_plain.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, cs_ex.tag);
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, cs_ex.tag);

                    const double expected = double(C_ex) * double(cs_ex.w_sc) * double(cs_ex.x_v);
                    for (float v : hy_plain) {
                        CCHECK(std::isfinite(v) && v > 0.0f, cs_ex.tag);
                        CCHECK(std::fabs(double(v) - expected) <= 2e-2 * expected, cs_ex.tag);
                    }
                    if (cs_ex.test_glu) {
                        ftq_epilogue_desc ep_ex{};
                        ftq_epilogue_desc_init(&ep_ex);
                        ep_ex.glu_op = FTQ_GLU_SWIGLU;
                        ep_ex.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                        mdesc.y_slot_stride_bytes = size_t(out_ex) * sizeof(float);
                        mdesc.y_token_stride_bytes = size_t(out_ex) * sizeof(float);
                        CCHECK(ftq_cuda_moe_gemm_f32_device_with_epilogue(ctx, tbl_ex, nullptr, &mdesc, dids, nullptr, dx,
                                                                          nullptr, nullptr, &ep_ex, dy, stream) == FTQ_OK, cs_ex.tag);
                        CCHECK(cudaMemcpyAsync(hy_glu.data(), dy, hy_glu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, cs_ex.tag);
                        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, cs_ex.tag);
                        const double exp_glu = (expected / (1.0 + std::exp(-expected))) * expected;
                        for (float v : hy_glu) {
                            CCHECK(std::isfinite(v) && v > 0.0f, cs_ex.tag);
                            CCHECK(std::fabs(double(v) - exp_glu) <= 3e-2 * exp_glu, cs_ex.tag);
                        }
                    }
                    cudaFree(dids); cudaFree(dy); cudaFree(dx);
                    ftq_cuda_moe_table_destroy(tbl_ex);
                    cudaFree(d_blob);
                }
            }
        }
    }

    /* 9b. CUDA MoE Shared Hidden-Side Rotation (shared_rot_in/out + FTQ_MOE_KEEP_ROT_OUT) */
    {
        const uint32_t E = 3u, Rm = 128u, Km = 128u;
        const uint16_t q3m = 24u;
        ftq::ThreadPool pool(4);
        auto make_tbl = [&](bool share_seed, std::vector<ftq::OwnedTensor> &host_slots,
                            uint8_t **out_dblobs, ftq_cuda_moe_table **out_tbl) -> int {
            std::vector<uint8_t> headers(E * 64u, 0u);
            std::vector<std::vector<uint8_t>> blobs(E);
            uint64_t total = 0u;
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<float> w((size_t)Rm * Km);
                for (size_t i = 0; i < w.size(); ++i)
                    w[i] = 0.25f * std::sin((float)(i * 11 + e * 37 + 1));
                ftq_encode_opts eo{};
                ftq_encode_opts_init(&eo);
                eo.quality = FTQ_QUALITY_FAST;
                eo.sign_seed = 0x123456789ABCDEF0ULL ^ ((share_seed || e + 1u < E) ? 0ULL : 1ULL);
                host_slots.push_back(ftq::encode_f32(w.data(), Rm, Km, q3m, FTQ_FLAG_ROT_BOTH_128, FTQ_QUALITY_FAST, &pool, &eo));
                if (serialize_blob(host_slots.back().view(), blobs[e]) != 0) return 1;
                std::memcpy(headers.data() + e * 64u, blobs[e].data(), 64u);
                total += blobs[e].size();
            }
            CCHECK(cudaMalloc(out_dblobs, size_t(total)) == cudaSuccess, "9b dblobs malloc");
            size_t cur = 0u;
            for (uint32_t e = 0; e < E; ++e) {
                CCHECK(cudaMemcpy(*out_dblobs + cur, blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice) == cudaSuccess, "9b h2d");
                cur += blobs[e].size();
            }
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E, headers.data(), *out_dblobs, 0u, out_tbl) == FTQ_OK, "9b tbl");
            return 0;
        };
        std::vector<ftq::OwnedTensor> sh_slots, unsh_slots;
        uint8_t *d_sh = nullptr, *d_unsh = nullptr;
        ftq_cuda_moe_table *tbl_sh = nullptr, *tbl_unsh = nullptr;
        if (make_tbl(true, sh_slots, &d_sh, &tbl_sh) != 0) return 1;
        if (make_tbl(false, unsh_slots, &d_unsh, &tbl_unsh) != 0) return 1;

        CCHECK(ftq_cuda_moe_table_has_shared_rot_in(tbl_sh) == 1 && ftq_cuda_moe_table_has_shared_rot_out(tbl_sh) == 1,
               "cuda shared MoE table detects shared_rot_in/out");
        CCHECK(ftq_cuda_moe_table_has_shared_rot_in(tbl_unsh) == 0 && ftq_cuda_moe_table_has_shared_rot_out(tbl_unsh) == 0,
               "cuda unshared MoE table does not report shared_rot_in/out");
        const uint8_t *d_sin = nullptr, *d_sout = nullptr, *d_bad = nullptr;
        CCHECK(ftq_cuda_moe_table_shared_signs_in(tbl_sh, &d_sin) == FTQ_OK && d_sin != nullptr, "cuda shared_signs_in");
        CCHECK(ftq_cuda_moe_table_shared_signs_out(tbl_sh, &d_sout) == FTQ_OK && d_sout != nullptr, "cuda shared_signs_out");
        CCHECK(ftq_cuda_moe_table_shared_signs_in(tbl_unsh, &d_bad) == FTQ_ERROR_UNSUPPORTED && d_bad == nullptr,
               "cuda unshared shared_signs_in returns UNSUPPORTED");

        for (uint32_t T : {1u, 24u}) {
            const uint32_t TOPK = 2u;
            std::vector<int32_t> h_ids((size_t)T * TOPK);
            for (uint32_t t = 0; t < T; ++t) {
                h_ids[(size_t)t * TOPK + 0u] = int32_t(t % E);
                h_ids[(size_t)t * TOPK + 1u] = int32_t((t + 1u) % E);
            }
            std::vector<float> h_x((size_t)T * Km), hy_norm((size_t)T * TOPK * Rm), hy_keep((size_t)T * TOPK * Rm);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.2f * std::cos((float)(i * 5 + 3));
            int32_t *dids = nullptr;
            float *dx = nullptr, *dy_norm = nullptr, *dy_keep = nullptr;
            CCHECK(cudaMalloc(&dids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, "9b dids");
            CCHECK(cudaMalloc(&dx, h_x.size() * sizeof(float)) == cudaSuccess, "9b dx");
            CCHECK(cudaMalloc(&dy_norm, hy_norm.size() * sizeof(float)) == cudaSuccess, "9b dy_norm");
            CCHECK(cudaMalloc(&dy_keep, hy_keep.size() * sizeof(float)) == cudaSuccess, "9b dy_keep");
            CCHECK(cudaMemcpy(dids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "9b ids h2d");
            CCHECK(cudaMemcpy(dx, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "9b x h2d");

            for (uint32_t fl_gemm : {(uint32_t)0u, (uint32_t)FTQ_GEMM_ALLOW_FP16, (uint32_t)FTQ_GEMM_ALLOW_W8A8}) {
                if (T == 1u && fl_gemm == FTQ_GEMM_ALLOW_W8A8) continue;
                ftq_moe_gemm_desc d{};
                d.struct_size = sizeof(d);
                d.n_tokens = T;
                d.top_k = TOPK;
                d.n_x_slots = 1u;
                d.ids_slot_stride_bytes = sizeof(int32_t);
                d.ids_token_stride_bytes = TOPK * sizeof(int32_t);
                d.x_slot_stride_bytes = 0u;
                d.x_token_stride_bytes = Km * sizeof(float);
                d.y_slot_stride_bytes = Rm * sizeof(float);
                d.y_token_stride_bytes = TOPK * Rm * sizeof(float);
                d.flags = fl_gemm;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_sh, &d, dids, nullptr, dx, dy_norm, stream) == FTQ_OK, "9b norm");
                d.flags = fl_gemm | FTQ_MOE_KEEP_ROT_OUT;
                CCHECK(ftq_cuda_moe_gemm_f32_device(ctx, tbl_sh, &d, dids, nullptr, dx, dy_keep, stream) == FTQ_OK, "9b keep");
                CCHECK(ftq_cuda_fwht128_batch_f32_device(dy_keep, T * TOPK, Rm, d_sout, 0, stream) == FTQ_OK, "9b post fwht");
                CCHECK(cudaMemcpyAsync(hy_norm.data(), dy_norm, hy_norm.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9b d2h1");
                CCHECK(cudaMemcpyAsync(hy_keep.data(), dy_keep, hy_keep.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "9b d2h2");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "9b sync");

                const float tol = (fl_gemm == 0u) ? 2e-3f : 2e-2f;
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t s = 0; s < TOPK; ++s) {
                        auto tv = sh_slots[(size_t)h_ids[(size_t)t * TOPK + s]].view();
                        std::vector<float> cpu_ref(Rm, 0.0f);
                        CCHECK(ftq_gemv_f32(&tv, h_x.data() + (size_t)t * Km, cpu_ref.data(), nullptr) == FTQ_OK, "9b cpu ref");
                        const float *gn = hy_norm.data() + ((size_t)t * TOPK + s) * Rm;
                        const float *gk = hy_keep.data() + ((size_t)t * TOPK + s) * Rm;
                        for (uint32_t r = 0; r < Rm; ++r) {
                            CCHECK(std::fabs(gn[r] - cpu_ref[r]) <= tol * (1.0f + std::fabs(cpu_ref[r])), "9b norm vs cpu");
                            CCHECK(std::fabs(gk[r] - gn[r]) <= 2e-3f * (1.0f + std::fabs(gn[r])), "9b keep_rot_out parity");
                        }
                    }
                }
            }
            cudaFree(dy_keep); cudaFree(dy_norm); cudaFree(dx); cudaFree(dids);
        }
        ftq_cuda_moe_table_destroy(tbl_unsh);
        ftq_cuda_moe_table_destroy(tbl_sh);
        cudaFree(d_unsh);
        cudaFree(d_sh);
    }

    /* 9c: ftq_cuda_moe_gemm_f32_weighted_reduce parity, SplitZ, missing experts, inplace residual, validation */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        const uint32_t E_wr = 8u;
        const struct RateCase { uint16_t rate; uint32_t lut; uint32_t R; uint32_t C; uint32_t TK; uint32_t B; uint32_t nx; bool e2s; bool res; bool inplace; bool strided; const char *tag; } wr_cases[] = {
            {16u, FTQ_LUT_INT8_1024, 64u, 256u, 4u, 1u, 1u, false, false, false, false, "wr r16 small splitz null_res"},
            {17u, FTQ_LUT_INT8_1024, 32u, 128u, 4u, 1u, 1u, false, false, false, false, "wr r17 non Rate20"},
            {22u, FTQ_LUT_INT8_512,  64u, 512u, 8u, 1u, 1u, true,  true,  false, false, "wr r22 lut512 top8 e2s oop_res"},
            {24u, FTQ_LUT_INT8_1024, 48u, 255u, 2u, 2u, 1u, false, true,  false, false, "wr r24 fb1 tail"},
            {32u, FTQ_LUT_INT8_1024, 64u, 512u, 4u, 3u, 4u, false, true,  true,  true,  "wr r32 M=3 nx4 strided inplace"},
            {40u, FTQ_LUT_FP16_1024, 48u, 255u, 2u, 2u, 1u, false, true,  false, false, "wr r40 fb3 tail"},
            {44u, FTQ_LUT_FP16_1024, 64u, 256u, 4u, 2u, 1u, true,  true,  false, false, "wr r44 fp16lut M=2"},
            {48u, FTQ_LUT_FP16_1024, 48u, 160u, 2u, 2u, 1u, false, true,  true,  false, "wr r48 top2 generic non32"},
            {56u, FTQ_LUT_INT8_1024, 32u, 128u, 4u, 1u, 1u, false, false, false, false, "wr r56 fb5"},
            {64u, FTQ_LUT_FP16_1024, 64u, 256u, 4u, 1u, 1u, false, false, false, false, "wr r64 fb6"},
        };
        for (const auto &rc : wr_cases) {
            std::vector<float> W((size_t)rc.R * rc.C);
            std::mt19937 rng_w(4242u + rc.rate);
            std::normal_distribution<float> nd_w(0.0f, 0.25f);
            std::vector<ftq::OwnedTensor> holders;
            std::vector<ftq_tensor> views(E_wr);
            std::vector<uint8_t> headers(size_t(E_wr) * 64u);
            std::vector<std::vector<uint8_t>> blobs(E_wr);
            size_t max_b = 0u;
            for (uint32_t e = 0; e < E_wr; ++e) {
                for (float &v : W) v = nd_w(rng_w);
                holders.push_back(ftq::encode_f32(W.data(), rc.R, rc.C, rc.rate, 0u, FTQ_QUALITY_FAST,
                                                  &pool, &eo, rc.lut, FTQ_SCALE_FP32));
                views[e] = holders.back().view();
                if (serialize_blob(views[e], blobs[e]) != 0) return 1;
                std::memcpy(headers.data() + size_t(e) * 64u, blobs[e].data(), 64u);
                max_b = std::max(max_b, blobs[e].size());
            }
            const uint64_t bstride = (uint64_t(max_b) + 63ull) & ~63ull;
            std::vector<uint8_t> h_blobs(size_t(E_wr) * size_t(bstride), 0u);
            for (uint32_t e = 0; e < E_wr; ++e) std::memcpy(h_blobs.data() + size_t(e) * size_t(bstride), blobs[e].data(), blobs[e].size());
            uint8_t *d_blobs = nullptr;
            CCHECK(cudaMalloc(&d_blobs, h_blobs.size()) == cudaSuccess, rc.tag);
            CCHECK(cudaMemcpyAsync(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, rc.tag);
            ftq_cuda_moe_table *tbl = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, E_wr, headers.data(), d_blobs, bstride, &tbl) == FTQ_OK, rc.tag);

            const uint32_t n_log = rc.e2s ? (E_wr + 2u) : 0u;
            std::vector<int32_t> h_e2s(n_log);
            for (uint32_t l = 0; l < n_log; ++l) h_e2s[l] = (l < E_wr) ? int32_t(E_wr - 1u - l) : -1;

            const uint32_t x_s_e = rc.strided ? (rc.C + 4u) : rc.C;
            const uint32_t x_t_e = rc.nx * x_s_e;
            const uint32_t p_s_e = rc.strided ? 2u : 1u;
            const uint32_t p_t_e = rc.TK * p_s_e + (rc.strided ? 1u : 0u);
            const uint32_t y_r_e = rc.strided ? (rc.R + 3u) : rc.R;
            const uint32_t res_r_e = (rc.inplace || !rc.strided) ? y_r_e : (rc.R + 5u);

            std::vector<int32_t> h_ids((size_t)rc.B * rc.TK);
            std::vector<float> h_x((size_t)rc.B * x_t_e, 0.0f), h_p((size_t)rc.B * p_t_e, 0.0f);
            std::vector<float> h_res(rc.res ? (size_t)rc.B * res_r_e : 0u, 0.0f), h_y((size_t)rc.B * y_r_e, 0.0f);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.3f * std::sin(float(i * 7u + 1u));
            for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = 0.2f * std::cos(float(i * 5u + 3u));
            for (uint32_t t = 0; t < rc.B; ++t) {
                for (uint32_t s = 0; s < rc.TK; ++s) {
                    if (t == 0u && s == 1u) h_ids[size_t(t) * rc.TK + s] = -1;
                    else if (rc.e2s && t == 0u && s == 2u) h_ids[size_t(t) * rc.TK + s] = int32_t(E_wr); /* unmapped -> -1 */
                    else h_ids[size_t(t) * rc.TK + s] = int32_t((t * 3u + s) % E_wr);
                    h_p[size_t(t) * p_t_e + size_t(s) * p_s_e] = 0.1f + 0.05f * float(s);
                }
            }

            std::vector<float> h_ref((size_t)rc.B * rc.R, 0.0f);
            for (uint32_t t = 0; t < rc.B; ++t) {
                if (rc.res) {
                    for (uint32_t r = 0; r < rc.R; ++r) h_ref[size_t(t) * rc.R + r] = h_res[size_t(t) * res_r_e + r];
                }
                for (uint32_t s = 0; s < rc.TK; ++s) {
                    int32_t raw_id = h_ids[size_t(t) * rc.TK + s];
                    int32_t slot = (raw_id < 0) ? -1 : (rc.e2s ? ((uint32_t(raw_id) < n_log) ? h_e2s[raw_id] : -1)
                                                               : ((uint32_t(raw_id) < E_wr) ? raw_id : -1));
                    if (slot < 0) continue;
                    std::vector<float> tmp_r(rc.R, 0.0f);
                    const float *xp = h_x.data() + size_t(t) * x_t_e + size_t(s % rc.nx) * x_s_e;
                    CCHECK(ftq_gemv_f32(&views[slot], xp, tmp_r.data(), nullptr) == FTQ_OK, rc.tag);
                    const float pr = h_p[size_t(t) * p_t_e + size_t(s) * p_s_e];
                    for (uint32_t r = 0; r < rc.R; ++r) h_ref[size_t(t) * rc.R + r] += pr * tmp_r[r];
                }
            }

            int32_t *d_ids = nullptr, *d_e2s = nullptr;
            float *d_x = nullptr, *d_p = nullptr, *d_res = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)) == cudaSuccess, rc.tag);
            if (rc.e2s) CCHECK(cudaMalloc(&d_e2s, h_e2s.size() * sizeof(int32_t)) == cudaSuccess, rc.tag);
            CCHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, rc.tag);
            CCHECK(cudaMalloc(&d_p, h_p.size() * sizeof(float)) == cudaSuccess, rc.tag);
            CCHECK(cudaMalloc(&d_y, h_y.size() * sizeof(float)) == cudaSuccess, rc.tag);
            CCHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
            if (rc.e2s) CCHECK(cudaMemcpyAsync(d_e2s, h_e2s.data(), h_e2s.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
            CCHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
            CCHECK(cudaMemcpyAsync(d_p, h_p.data(), h_p.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
            if (rc.res) {
                if (rc.inplace) {
                    d_res = d_y;
                    CCHECK(cudaMemcpyAsync(d_y, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
                } else {
                    CCHECK(cudaMalloc(&d_res, h_res.size() * sizeof(float)) == cudaSuccess, rc.tag);
                    CCHECK(cudaMemcpyAsync(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, rc.tag);
                }
            }

            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.n_tokens = rc.B;
            d.top_k = rc.TK;
            d.n_x_slots = rc.nx;
            d.n_logical_experts = n_log;
            d.x_slot_stride_bytes = rc.strided ? (uint64_t(x_s_e) * sizeof(float)) : 0ull;
            d.x_token_stride_bytes = rc.strided ? (uint64_t(x_t_e) * sizeof(float)) : 0ull;
            const uint64_t ps_b = rc.strided ? (uint64_t(p_s_e) * sizeof(float)) : 0ull;
            const uint64_t pt_b = (rc.B > 1u && rc.strided) ? (uint64_t(p_t_e) * sizeof(float)) : 0ull;
            const uint64_t y_rb = rc.strided ? (uint64_t(y_r_e) * sizeof(float)) : 0ull;
            const uint64_t res_rb = (rc.res && rc.strided) ? (uint64_t(res_r_e) * sizeof(float)) : 0ull;

            CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                       ctx, tbl, &d, d_ids, d_e2s, d_x, d_p, ps_b, pt_b, d_res, res_rb, d_y, y_rb, stream) == FTQ_OK, rc.tag);
            /* Error check: overlap d_y and d_x must fail with INVALID_ARG */
            CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                       ctx, tbl, &d, d_ids, d_e2s, d_y, d_p, ps_b, pt_b, nullptr, 0ull, d_y, y_rb, stream) == FTQ_ERROR_INVALID_ARG, "wr overlap");
            CCHECK(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, rc.tag);
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, rc.tag);

            double e2 = 0.0, n2 = 0.0;
            for (uint32_t t = 0; t < rc.B; ++t) {
                for (uint32_t r = 0; r < rc.R; ++r) {
                    const float gv = h_y[size_t(t) * y_r_e + r];
                    const float rv = h_ref[size_t(t) * rc.R + r];
                    CCHECK(std::isfinite(gv), rc.tag);
                    double diff = double(gv) - double(rv);
                    e2 += diff * diff;
                    n2 += double(rv) * double(rv);
                }
            }
            CCHECK(std::sqrt(e2 / (n2 + 1e-12)) < 5e-3, rc.tag);

            if (rc.res && !rc.inplace) cudaFree(d_res);
            cudaFree(d_y); cudaFree(d_p); cudaFree(d_x);
            if (d_e2s) cudaFree(d_e2s);
            cudaFree(d_ids);
            ftq_cuda_moe_table_destroy(tbl);
            cudaFree(d_blobs);
        }

        /* Rotated MoE table must return FTQ_ERROR_UNSUPPORTED cleanly */
        {
            std::vector<float> W((size_t)128u * 128u, 0.1f);
            auto er = ftq::encode_f32(W.data(), 128u, 128u, 32u, FTQ_FLAG_ROT_IN_128, FTQ_QUALITY_FAST,
                                      &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            std::vector<uint8_t> br;
            if (serialize_blob(er.view(), br) != 0) return 1;
            uint8_t *d_br = nullptr;
            int32_t *d_id = nullptr;
            float *d_x = nullptr, *d_p = nullptr, *d_y = nullptr;
            CCHECK(cudaMalloc(&d_br, br.size()) == cudaSuccess, "wr rot");
            CCHECK(cudaMalloc(&d_id, 2 * sizeof(int32_t)) == cudaSuccess, "wr rot id");
            CCHECK(cudaMalloc(&d_x, 128 * sizeof(float)) == cudaSuccess, "wr rot x");
            CCHECK(cudaMalloc(&d_p, 2 * sizeof(float)) == cudaSuccess, "wr rot p");
            CCHECK(cudaMalloc(&d_y, 128 * sizeof(float)) == cudaSuccess, "wr rot y");
            CCHECK(cudaMemcpyAsync(d_br, br.data(), br.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess, "wr rot h2d");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "wr rot sync");
            ftq_cuda_moe_table *tbl_r = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, br.data(), d_br, 0ull, &tbl_r) == FTQ_OK, "wr rot tbl");
            ftq_moe_gemm_desc d{};
            d.struct_size = sizeof(d);
            d.n_tokens = 1u; d.top_k = 2u; d.n_x_slots = 1u;
            CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                       ctx, tbl_r, &d, d_id, nullptr, d_x, d_p, 0ull, 0ull, nullptr, 0ull, d_y, 0ull, stream) == FTQ_ERROR_UNSUPPORTED,
                   "wr rot unsupported");
            ftq_cuda_moe_table_destroy(tbl_r);
            cudaFree(d_y); cudaFree(d_p); cudaFree(d_x); cudaFree(d_id); cudaFree(d_br);
        }
    }

    /* Check reductions and ABI handling with deterministic weights. */
    {
        constexpr uint32_t rows = 16u, cols = 64u;
        bool regressions_ok = true;
        for (uint16_t rate : {16u, 64u}) {
            ftq_tensor w{};
            ftq_format_init(&w.fmt, rows, cols, rate);
            w.fmt.scale_kind = FTQ_SCALE_FP32;
            std::vector<uint8_t> payload(rows * cols * rate / 64u, 85u);
            std::vector<float> scales(rows, rate == 16u ? 1e20f : 0.01f);
            w.payload = payload.data();
            w.payload_bytes = payload.size();
            w.scales = scales.data();
            w.scales_bytes = scales.size() * sizeof(float);
            w.lut = ftq_builtin_lut_resolve(w.fmt.lut_kind, w.fmt.lut_id, w.fmt.lut_version);

            std::vector<uint8_t> blob;
            if (serialize_blob(w, blob) != 0) return 1;
            std::vector<float> x(cols, rate == 64u ? 1e36f : 0.0f);
            if (rate == 16u) {
                std::fill_n(x.data(), 16u, 1e20f);
                std::fill_n(x.data() + 32u, 16u, -1e20f);
            }
            std::vector<float> weights(rows * cols);
            CCHECK(ftq_decode_f32(&w, 0u, 0u, weights.data(), cols * sizeof(float), 0u, nullptr) == FTQ_OK,
                   "wr extremes reference");

            uint8_t *db = nullptr;
            float *dx = nullptr, *dy = nullptr, *dp = nullptr;
            int32_t *di = nullptr;
            const float probs[] = {1.0f, 1.0f};
            const int32_t ids[] = {0, -1};
            CCHECK(cudaMalloc(&db, blob.size()) == cudaSuccess, "wr extremes db");
            CCHECK(cudaMalloc(&dx, 2u * cols * sizeof(float)) == cudaSuccess, "wr extremes dx");
            CCHECK(cudaMalloc(&dy, 2u * rows * sizeof(float)) == cudaSuccess, "wr extremes dy");
            CCHECK(cudaMalloc(&dp, sizeof(probs)) == cudaSuccess, "wr extremes dp");
            CCHECK(cudaMalloc(&di, sizeof(ids)) == cudaSuccess, "wr extremes di");
            CCHECK(cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "wr extremes blob");
            CCHECK(cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "wr extremes x");
            CCHECK(cudaMemcpy(dp, probs, sizeof(probs), cudaMemcpyHostToDevice) == cudaSuccess, "wr extremes probs");
            CCHECK(cudaMemcpy(di, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess, "wr extremes ids");
            ftq_cuda_moe_table *tbl = nullptr;
            CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), db, 0u, &tbl) == FTQ_OK, "wr extremes table");

            ftq_moe_gemm_desc desc;
            ftq_moe_gemm_desc_init(&desc);
            desc.n_tokens = desc.n_x_slots = 1u;
            for (uint32_t top_k : {1u, 2u}) {
                desc.top_k = top_k;
                CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                           ctx, tbl, &desc, di, nullptr, dx, dp, 0u, 0u, nullptr, 0u, dy, 0u, stream) == FTQ_OK,
                       "wr extremes launch");
                float result[rows];
                CCHECK(cudaMemcpyAsync(result, dy, sizeof(result), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                       "wr extremes d2h");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "wr extremes sync");
                for (uint32_t r = 0u; r < rows; ++r) {
                    double ref = 0.0;
                    for (uint32_t c = 0u; c < cols; ++c) ref += double(weights[r * cols + c]) * double(x[c]);
                    if (!(std::fabs(double(result[r]) - ref) <= 0.001 * (1.0 + std::fabs(ref)))) {
                        std::fprintf(stderr, "wr extremes rate=%u top_k=%u row=%u actual=%g expected=%g\n",
                                     unsigned(rate), top_k, r, double(result[r]), ref);
                        regressions_ok = false;
                        break;
                    }
                }
            }

            desc.flags = FTQ_MOE_SKIP_MISSING;
            const ftq_status skip_st = ftq_cuda_moe_gemm_f32_weighted_reduce(
                ctx, tbl, &desc, di, nullptr, dx, dp, 0u, 0u, nullptr, 0u, dy, 0u, stream);
            if (skip_st != FTQ_ERROR_UNSUPPORTED) {
                std::fprintf(stderr, "wr skip_missing status=%d expected=%d\n", int(skip_st), int(FTQ_ERROR_UNSUPPORTED));
                regressions_ok = false;
            }
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "wr skip_missing sync");

            if (rate == 16u) {
                /* Opposite expert contributions each exceed FP32, but cancel across SplitZ CTAs. */
                std::vector<float> opposing_x(2u * cols, 1e20f);
                std::fill_n(opposing_x.data() + cols, cols, -1e20f);
                const int32_t opposing_ids[] = {0, 0};
                CCHECK(cudaMemcpy(dx, opposing_x.data(), opposing_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                       "wr opposing x");
                CCHECK(cudaMemcpy(di, opposing_ids, sizeof(opposing_ids), cudaMemcpyHostToDevice) == cudaSuccess,
                       "wr opposing ids");
                desc.flags = FTQ_GEMM_DEFAULT;
                desc.n_x_slots = 2u;
                std::vector<float> residual(rows, 1.25f);
                CCHECK(cudaMemcpy(dy + rows, residual.data(), rows * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                       "wr opposing residual");
                for (bool has_residual : {false, true}) {
                    CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                               ctx, tbl, &desc, di, nullptr, dx, dp, 0u, 0u, has_residual ? dy + rows : nullptr, 0u,
                               dy, 0u, stream) == FTQ_OK, "wr opposing launch");
                    float opposing[rows];
                    CCHECK(cudaMemcpyAsync(opposing, dy, sizeof(opposing), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                           "wr opposing d2h");
                    CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "wr opposing sync");
                    const float expected = has_residual ? residual[0] : 0.0f;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        if (opposing[r] == expected) continue;
                        std::fprintf(stderr, "wr opposing row=%u actual=%g expected=%g\n", r, double(opposing[r]), expected);
                        regressions_ok = false;
                        break;
                    }
                }

                /* One short, ordinary input with a zero-extended routing descriptor. Output aliases activation
                 * to force the epilogue fallback through its internal copy of the routing descriptor. */
                std::fill(x.begin(), x.end(), 0.0f);
                CCHECK(cudaMemcpy(dx, x.data(), cols * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                       "moe extended fallback x");
                struct ExtendedDesc { ftq_moe_gemm_desc d; uint8_t tail[256]; } ext{};
                ftq_moe_gemm_desc_init(&ext.d);
                ext.d.struct_size = sizeof(ext);
                ext.d.n_tokens = ext.d.top_k = ext.d.n_x_slots = 1u;
                ftq_epilogue_desc ep;
                ftq_epilogue_desc_init(&ep);
                ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
                ep.glu_op = FTQ_GLU_SWIGLU;
                const ftq_status ext_st = ftq_cuda_moe_gemm_f32_device_with_epilogue(
                    ctx, tbl, nullptr, &ext.d, di, nullptr, dx, nullptr, nullptr, &ep, dx, stream);
                if (ext_st != FTQ_OK) {
                    std::fprintf(stderr, "moe extended fallback status=%d expected=%d\n", int(ext_st), int(FTQ_OK));
                    regressions_ok = false;
                }
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "moe extended fallback sync");
            }

            ftq_cuda_moe_table_destroy(tbl);
            cudaFree(db);
            if (rate == 16u) {
                ftq_row_meta row_meta{};
                row_meta.rate_q3 = rate;
                w.fmt.flags = FTQ_FLAG_VAR_RATE;
                w.row_meta = &row_meta;
                if (serialize_blob(w, blob) != 0) return 1;
                CCHECK(cudaMalloc(&db, blob.size()) == cudaSuccess, "wr var-rate db");
                CCHECK(cudaMemcpy(db, blob.data(), blob.size(), cudaMemcpyHostToDevice) == cudaSuccess, "wr var-rate blob");
                CCHECK(ftq_cuda_moe_table_from_device_blobs(ctx, 1u, blob.data(), db, 0u, &tbl) == FTQ_OK,
                       "wr var-rate table");
                desc.flags = FTQ_GEMM_DEFAULT;
                CCHECK(ftq_cuda_moe_gemm_f32_weighted_reduce(
                           ctx, tbl, &desc, di, nullptr, dx, dp, 0u, 0u, nullptr, 0u, dy, 0u, stream) == FTQ_ERROR_UNSUPPORTED,
                       "wr var-rate restriction");
                ftq_cuda_moe_table_destroy(tbl);
                cudaFree(db);
            }
            cudaFree(di);
            cudaFree(dp);
            cudaFree(dy);
            cudaFree(dx);
        }
        CCHECK(regressions_ok, "weighted and epilogue regressions");
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 9. Stage 2 ftq_cuda_gemm_f32_device & MoE (heterogeneous, 3-tier, routing, tight/strided, overlap, +159, odd, _with_epilogue) verified\n");
    return 0;
}

