// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_gemm_f32(void) {
    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "s2 cuda_create");
    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "s2 stream create");

    /* 9a. Dense ftq_cuda_gemm_f32_device: ABI/flag errors, >65504 pure-F32, 3-tier flags, strides */
    {
        ftq::ThreadPool pool(2);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        auto run_dense_f32 = [&](const ftq_tensor &tv, uint32_t batch, ptrdiff_t x_stride_b,
                                 ptrdiff_t y_stride_b, uint32_t flags, float x_scale,
                                 double tol, const char *tag) -> int {
            const uint32_t R = tv.fmt.rows, C = tv.fmt.cols;
            const ptrdiff_t ld_x = x_stride_b ? (x_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(C);
            const ptrdiff_t ld_y = y_stride_b ? (y_stride_b / ptrdiff_t(sizeof(float))) : ptrdiff_t(R);
            ftq_cuda_tensor *ct = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, tag);

            const size_t x_elems = batch ? (size_t(batch - 1u) * size_t(ld_x) + C) : 1u;
            const size_t y_elems = batch ? (size_t(batch - 1u) * size_t(ld_y) + R) : 1u;
            std::vector<float> hx(x_elems, 0.0f), hy(y_elems, -777.0f), ref_y((size_t)batch * R, 0.0f);
            for (uint32_t m = 0; m < batch; ++m) {
                std::vector<float> xm(C);
                for (uint32_t c = 0; c < C; ++c) {
                    float v = x_scale * (0.6f * std::sin(float(c * 7u + m * 13u + 1u)) +
                                         0.4f * ((c & 1u) ? 1.0f : -1.0f));
                    hx[size_t(m) * size_t(ld_x) + c] = v;
                    xm[c] = v;
                }
                CCHECK(ftq_gemv_f32(&tv, xm.data(), ref_y.data() + size_t(m) * R, nullptr) == FTQ_OK, tag);
            }

            float *dx = nullptr, *dy = nullptr;
            CCHECK(cudaMalloc(&dx, x_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dx");
            CCHECK(cudaMalloc(&dy, y_elems * sizeof(float)) == cudaSuccess, "d_f32 malloc dy");
            CCHECK(cudaMemcpyAsync(dx, hx.data(), x_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "d_f32 h2d");
            CCHECK(cudaMemsetAsync(dy, 0, y_elems * sizeof(float), stream) == cudaSuccess, "d_f32 zero dy");
            CCHECK(ftq_cuda_gemm_f32_device(ctx, ct, batch, dx, x_stride_b, dy, y_stride_b, flags, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy.data(), dy, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d_f32 d2h");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "d_f32 sync");

            for (uint32_t m = 0; m < batch; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < R; ++r) {
                    float gv = hy[size_t(m) * size_t(ld_y) + r];
                    CCHECK(std::isfinite(gv), tag);
                    double rv = double(ref_y[size_t(m) * R + r]);
                    double d = double(gv) - rv;
                    err2 += d * d;
                    norm2 += rv * rv;
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
            }

            cudaFree(dy);
            cudaFree(dx);
            ftq_cuda_tensor_destroy(ct);
            return 0;
        };

        /* Pure-F32 (>65504 |x| & |y| with FP32 scales) + contract error codes */
        {
            const uint32_t R = 96u, C = 128u;
            std::vector<float> W((size_t)R * C), W_rb((size_t)128u * 128u);
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = 2.5f * std::sin(float(i * 11u + 3u)) + 0.5f * ((i & 1u) ? 1.0f : -1.0f);
            }
            for (size_t i = 0; i < W_rb.size(); ++i) {
                W_rb[i] = 2.5f * std::sin(float(i * 11u + 3u)) + 0.5f * ((i & 1u) ? 1.0f : -1.0f);
            }
            auto enc_u = ftq::encode_f32(W.data(), R, C, 32u, 0u, FTQ_QUALITY_FAST,
                                         &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_rb = ftq::encode_f32(W_rb.data(), 128u, 128u, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                          &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
            auto enc_fp16lut = ftq::encode_f32(W.data(), R, C, 44u, 0u, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            auto enc_rb_fp16 = ftq::encode_f32(W_rb.data(), 128u, 128u, 44u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                               &pool, &eo, FTQ_LUT_FP16_1024, FTQ_SCALE_FP32);

            /* Error contract checks */
            {
                ftq_cuda_tensor *ct_err = nullptr;
                ftq_tensor tv_err = enc_u.view();
                CCHECK(ftq_cuda_tensor_create(ctx, &tv_err, &ct_err) == FTQ_OK, "err ct");
                float *dummy = nullptr;
                uint16_t *dummy16 = nullptr;
                CCHECK(cudaMalloc(&dummy, 256u * sizeof(float)) == cudaSuccess, "err malloc");
                dummy16 = reinterpret_cast<uint16_t *>(dummy);
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 0, dummy, 0, FTQ_MOE_SKIP_MISSING, stream) == FTQ_E_UNSUPPORTED, "f32 dense skip_missing -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, 2u, dummy16, 0, dummy16, 0, FTQ_MOE_SKIP_MISSING, stream) == FTQ_E_UNSUPPORTED, "f16 dense skip_missing -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 0, dummy, 0, (1u << 10), stream) == FTQ_E_UNSUPPORTED, "f32 unknown flag -> UNSUPPORTED");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, 3, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_ALIGNMENT, "f32 unaligned stride -> BAD_ALIGNMENT");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, 2u, dummy16, 1, dummy16, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_ALIGNMENT, "f16 unaligned stride -> BAD_ALIGNMENT");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, -4, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_INVALID_ARG, "f32 negative stride -> INVALID_ARG");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, 2u, dummy, ptrdiff_t((C - 1u) * sizeof(float)), dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_INVALID_ARG, "f32 short stride -> INVALID_ARG");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, UINT32_MAX, dummy, 0, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f32 max batch -> BAD_SHAPE");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_err, UINT32_MAX - 14u, dummy, 0, dummy, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f32 wrap batch -> BAD_SHAPE");
                CCHECK(ftq_cuda_gemm_f16_device(ctx, ct_err, UINT32_MAX - 14u, dummy16, 0, dummy16, 0, FTQ_GEMM_DEFAULT, stream) == FTQ_E_BAD_SHAPE, "f16 wrap batch -> BAD_SHAPE");
                cudaFree(dummy);
                ftq_cuda_tensor_destroy(ct_err);
            }

            const ptrdiff_t xs_nt = ptrdiff_t((C + 3u) * sizeof(float));
            const ptrdiff_t ys_nt = ptrdiff_t((R + 5u) * sizeof(float));
            for (uint32_t B : {1u, 4u, 35u}) {
                if (run_dense_f32(enc_u.view(), B, xs_nt, ys_nt, FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, "dense f32 default >65504 unrot") != 0) return 1;
                if (run_dense_f32(enc_rb.view(), B, ptrdiff_t((128u + 3u) * sizeof(float)), ptrdiff_t((128u + 5u) * sizeof(float)),
                                  FTQ_GEMM_DEFAULT, 70000.0f, 1e-4, "dense f32 default >65504 rot_both") != 0) return 1;
            }
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_FP16, 1.0f, 3e-3, "dense f32 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 unrot 70000 allow_fp16") != 0) return 1;
            if (run_dense_f32(enc_u.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8, 1.0f, 2e-2, "dense f32 allow_w8a8 int8") != 0) return 1;
            /* ALLOW_W8A8 WITHOUT ALLOW_FP16 on FP16-LUT tensor MUST fall back to pure-F32 (no Inf on >65504!) */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8, 70000.0f, 1e-4, "dense f32 allow_w8a8->f32 fallback >65504") != 0) return 1;
            /* ALLOW_W8A8 | ALLOW_FP16 on FP16-LUT tensor falls back cleanly to FP16 MMA */
            if (run_dense_f32(enc_fp16lut.view(), 35u, xs_nt, ys_nt, FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 1.0f, 3e-3, "dense f32 w8a8|fp16->fp16 fallback") != 0) return 1;
            /* ROT_IN domain check: sign-aligned +/-6000 reaches ~67882 (>65504 FP16 max) post-FWHT,
             * and large values (+/-70000) must all stay finite via automatic power-of-two scaling / F32 / W8A8. */
            auto run_coherent_f32 = [&](const ftq_tensor &tv, uint32_t flags, float amp, double tol, const char *tag) -> int {
                const uint32_t B = 35u, D = tv.fmt.cols, O = tv.fmt.rows;
                const ptrdiff_t xs_c = ptrdiff_t((D + 3u) * sizeof(float));
                const ptrdiff_t ys_c = ptrdiff_t((O + 5u) * sizeof(float));
                const size_t ld_x = size_t(xs_c) / sizeof(float), ld_y = size_t(ys_c) / sizeof(float);
                std::vector<float> hx((size_t)B * ld_x, 0.0f), hy((size_t)B * ld_y, -1.0f), ref((size_t)B * O, 0.0f);
                for (uint32_t m = 0; m < B; ++m) {
                    for (uint32_t c = 0; c < D; ++c) {
                        bool neg = tv.signs_in ? (((tv.signs_in[c / 8u] >> (c & 7u)) & 1u) != 0u) : ((c & 1u) != 0u);
                        float scale_m = (m == 0u) ? 0.25f : amp; /* mix small normal row + coherent extreme rows */
                        hx[(size_t)m * ld_x + c] = neg ? -scale_m : scale_m;
                    }
                    CCHECK(ftq_gemv_f32(&tv, &hx[(size_t)m * ld_x], &ref[(size_t)m * O], nullptr) == FTQ_OK, tag);
                }
                ftq_cuda_tensor *ct = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv, &ct) == FTQ_OK, tag);
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, tag);
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct, B, dx, xs_c, dy, ys_c, flags, stream) == FTQ_OK, tag);
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);
                for (uint32_t m = 0; m < B; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < O; ++r) {
                        float gv = hy[(size_t)m * ld_y + r];
                        CCHECK(std::isfinite(gv), tag);
                        double rv = double(ref[(size_t)m * O + r]);
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
                }
                cudaFree(dy); cudaFree(dx);
                ftq_cuda_tensor_destroy(ct);
                return 0;
            };
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both coherent 6000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_FP16, 70000.0f, 3e-3, "dense f32 rot_both coherent 70000 allow_fp16") != 0) return 1;
            if (run_coherent_f32(enc_rb.view(), FTQ_GEMM_ALLOW_W8A8, 6000.0f, 2e-2, "dense f32 rot_both coherent 6000 allow_w8a8") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_GEMM_ALLOW_W8A8, 6000.0f, 1e-4, "dense f32 rot_both fp16lut allow_w8a8->f32") != 0) return 1;
            if (run_coherent_f32(enc_rb_fp16.view(), FTQ_GEMM_ALLOW_W8A8 | FTQ_GEMM_ALLOW_FP16, 6000.0f, 3e-3, "dense f32 rot_both fp16lut w8a8|fp16->fp16") != 0) return 1;
            /* Extreme +/-2^122 coherent input (unscaled butterfly sum 128 * 2^122 = Inf in F32) checked against double matmul */
            {
                std::vector<float> W_tiny(128u * 128u);
                for (size_t i = 0; i < W_tiny.size(); ++i) W_tiny[i] = 1e-4f * W_rb[i];
                auto enc_tiny = ftq::encode_f32(W_tiny.data(), 128u, 128u, 32u, FTQ_F_ROT_BOTH_128, FTQ_QUALITY_FAST,
                                                &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
                const ftq_tensor tv_t = enc_tiny.view();
                std::vector<float> wd(128u * 128u);
                CCHECK(ftq_decode_f32(&tv_t, 0, 0, wd.data(), 128u * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "decode tiny");
                const uint32_t B_ex = 10u;
                std::vector<float> hx((size_t)B_ex * 128u), hy((size_t)B_ex * 128u, 0.0f);
                const float amp_ex = std::ldexp(1.0f, 122);
                for (uint32_t m = 0; m < B_ex; ++m) {
                    for (uint32_t c = 0; c < 128u; ++c) {
                        bool neg = (((tv_t.signs_in[c / 8u] >> (c & 7u)) & 1u) != 0u);
                        float amp = (m == 0u) ? 0.5f : amp_ex;
                        hx[(size_t)m * 128u + c] = neg ? -amp : amp;
                    }
                }
                ftq_cuda_tensor *ct_ex = nullptr;
                CCHECK(ftq_cuda_tensor_create(ctx, &tv_t, &ct_ex) == FTQ_OK, "ct extreme");
                float *dx = nullptr, *dy = nullptr;
                CCHECK(cudaMalloc(&dx, hx.size() * sizeof(float)) == cudaSuccess, "dx extreme");
                CCHECK(cudaMalloc(&dy, hy.size() * sizeof(float)) == cudaSuccess, "dy extreme");
                CCHECK(cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, "h2d extreme");
                CCHECK(ftq_cuda_gemm_f32_device(ctx, ct_ex, B_ex, dx, 0, dy, 0, FTQ_GEMM_ALLOW_FP16, stream) == FTQ_OK, "dense 2^122 allow_fp16");
                CCHECK(cudaMemcpyAsync(hy.data(), dy, hy.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, "d2h extreme");
                CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync extreme");
                for (uint32_t m = 0; m < B_ex; ++m) {
                    double err2 = 0.0, norm2 = 0.0;
                    for (uint32_t r = 0; r < 128u; ++r) {
                        double rv = 0.0;
                        for (uint32_t c = 0; c < 128u; ++c) rv += double(wd[(size_t)r * 128u + c]) * double(hx[(size_t)m * 128u + c]);
                        float gv = hy[(size_t)m * 128u + r];
                        CCHECK(std::isfinite(gv), "dense 2^122 finite");
                        double d = double(gv) - rv;
                        err2 += d * d;
                        norm2 += rv * rv;
                    }
                    CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < 3e-3, "dense 2^122 rel_err");
                }
                cudaFree(dy); cudaFree(dx);
                ftq_cuda_tensor_destroy(ct_ex);
            }
        }
    }

    /* 9b. Fused epilogue: ftq_gemm_f32_ex (CPU) & ftq_cuda_gemm_f32_device_ex parity + ABI checks */
    {
        ftq::ThreadPool pool(8);
        ftq_encode_opts eo{};
        ftq_encode_opts_init(&eo);
        eo.quality = FTQ_QUALITY_FAST;

        const uint32_t C = 1024u;
        const uint32_t R_small = 64u;   /* Hits SplitK for M=1 on multi-SM GPUs */
        const uint32_t R_large = 256u;  /* Large out_rows */
        const uint32_t R_odd   = 24u;   /* out_rows % 16 != 0 -> fallback for packed GLU */
        const uint32_t R_rot   = 128u;

        auto make_rand_w = [&](uint32_t rows, uint32_t cols, uint16_t rate_q3, uint32_t flags, uint64_t seed) {
            std::vector<float> W((size_t)rows * cols);
            std::mt19937 rng(uint32_t(seed ^ 0x9E3779B9u));
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (float &v : W) v = nd(rng);
            return ftq::encode_f32(W.data(), rows, cols, rate_q3, flags, FTQ_QUALITY_FAST,
                                   &pool, &eo, FTQ_LUT_INT8_1024, FTQ_SCALE_FP32);
        };

        auto w_small      = make_rand_w(R_small, C, 32u, 0u, 11);
        auto w_small_g    = make_rand_w(R_small, C, 40u, 0u, 12); /* Different rate for mixed-rate dual */
        auto w_small_p    = make_rand_w(2u * R_small, C, 32u, 0u, 13);
        auto w_large      = make_rand_w(R_large, C, 32u, 0u, 14);
        auto w_large_p    = make_rand_w(2u * R_large, C, 32u, 0u, 15);
        auto w_odd_p      = make_rand_w(2u * R_odd, C, 32u, 0u, 16);
        auto w_rot        = make_rand_w(R_rot, R_rot, 32u, FTQ_F_ROT_BOTH_128, 17);
        auto w_rot_p      = make_rand_w(2u * R_rot, R_rot, 32u, FTQ_F_ROT_BOTH_128, 18);

        ftq_cuda_tensor *cw_small = nullptr, *cw_small_g = nullptr, *cw_small_p = nullptr;
        ftq_cuda_tensor *cw_large = nullptr, *cw_large_p = nullptr, *cw_odd_p = nullptr;
        ftq_cuda_tensor *cw_rot = nullptr, *cw_rot_p = nullptr;
        auto create_ct = [&](const ftq::OwnedTensor &ot, ftq_cuda_tensor **out) -> int {
            ftq_tensor tv = ot.view();
            CCHECK(ftq_cuda_tensor_create(ctx, &tv, out) == FTQ_OK, "ex ct create");
            return 0;
        };
        if (create_ct(w_small, &cw_small) || create_ct(w_small_g, &cw_small_g) ||
            create_ct(w_small_p, &cw_small_p) || create_ct(w_large, &cw_large) ||
            create_ct(w_large_p, &cw_large_p) || create_ct(w_odd_p, &cw_odd_p) ||
            create_ct(w_rot, &cw_rot) || create_ct(w_rot_p, &cw_rot_p)) return 1;

        /* Negative ABI and validation checks on CPU and CUDA */
        {
            std::vector<float> hx(C, 0.5f), hy(R_small, 0.0f), hb(R_small, 0.1f);
            float *dx = nullptr, *dy = nullptr, *db = nullptr;
            CCHECK(cudaMalloc(&dx, 2u * C * sizeof(float)) == cudaSuccess, "ex neg malloc dx");
            CCHECK(cudaMalloc(&dy, 2u * R_small * sizeof(float)) == cudaSuccess, "ex neg malloc dy");
            CCHECK(cudaMalloc(&db, 2u * R_small * sizeof(float)) == cudaSuccess, "ex neg malloc db");
            const ftq_tensor tw = w_small.view();
            auto w_odd_shape = make_rand_w(15u, C, 32u, 0u, 99);
            const ftq_tensor tw_odd = w_odd_shape.view();
            ftq_cuda_tensor *cw_bad_shape = nullptr;
            CCHECK(ftq_cuda_tensor_create(ctx, &tw_odd, &cw_bad_shape) == FTQ_OK, "ex odd ct");

            /* epilogue == NULL requires w_gate == bias == gate_bias == NULL */
            CCHECK(ftq_gemm_f32_ex(&tw, &tw, 1u, hx.data(), C * 4u, nullptr, nullptr, nullptr, hy.data(), R_small * 4u, nullptr) == FTQ_E_INVALID_ARG, "cpu null ep w_gate");
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, hb.data(), nullptr, nullptr, hy.data(), R_small * 4u, nullptr) == FTQ_E_INVALID_ARG, "cpu null ep bias");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, cw_small, 1u, dx, 0, nullptr, nullptr, nullptr, dy, 0, 0u, stream) == FTQ_E_INVALID_ARG, "gpu null ep w_gate");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, db, nullptr, nullptr, dy, 0, 0u, stream) == FTQ_E_INVALID_ARG, "gpu null ep bias");

            /* struct_size ABI mismatch & dirty tail */
            struct { ftq_epilogue_desc d; uint32_t extra; } ext{};
            ftq_epilogue_desc_init(&ext.d);
            ext.d.struct_size = 63u;
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_E_ABI_MISMATCH, "cpu small struct_size");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_E_ABI_MISMATCH, "gpu small struct_size");
            ext.d.struct_size = 4097u;
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_E_ABI_MISMATCH, "cpu big struct_size");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_E_ABI_MISMATCH, "gpu big struct_size");
            ext.d.struct_size = sizeof(ext);
            ext.extra = 1u;
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &ext.d, hy.data(), R_small * 4u, nullptr) == FTQ_E_UNSUPPORTED, "cpu dirty tail");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, nullptr, nullptr, &ext.d, dy, 0, 0u, stream) == FTQ_E_UNSUPPORTED, "gpu dirty tail");

            /* Unknown flags, swapped without packed, bad glu_op, bad dtype, EXPERT on dense */
            ftq_epilogue_desc bad{};
            auto check_both = [&](ftq_status expect, const ftq_tensor *wg, const void *hb_p, const ftq_cuda_tensor *cwg, const void *db_p, ptrdiff_t y_str_cpu, ptrdiff_t y_str_gpu, const char *msg) -> int {
                CCHECK(ftq_gemm_f32_ex(&tw, wg, 1u, hx.data(), C * 4u, hb_p, nullptr, &bad, hy.data(), y_str_cpu, nullptr) == expect, msg);
                CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, cwg, 1u, dx, 0, db_p, nullptr, &bad, dy, y_str_gpu, 0u, stream) == expect, msg);
                return 0;
            };
            ftq_epilogue_desc_init(&bad); bad.flags = (1u << 5);
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "unknown flag")) return 1;
            ftq_epilogue_desc_init(&bad); bad.flags = FTQ_EPILOGUE_PACKED_SWAPPED;
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "swapped without packed")) return 1;
            ftq_epilogue_desc_init(&bad); bad.glu_op = 99u;
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "bad glu_op")) return 1;
            ftq_epilogue_desc_init(&bad); bad.bias_dtype = FTQ_ACT_DTYPE_FP16;
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "bad bias_dtype")) return 1;
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_EXPERT;
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "expert bias on dense")) return 1;
            ftq_epilogue_desc_init(&bad); bad.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
            if (check_both(FTQ_E_UNSUPPORTED, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "packed with glu_none")) return 1;

            /* Invalid args & bad shapes */
            ftq_epilogue_desc_init(&bad); bad.glu_op = FTQ_GLU_SWIGLU;
            if (check_both(FTQ_E_INVALID_ARG, nullptr, nullptr, nullptr, nullptr, R_small * 4u, 0, "dual missing w_gate")) return 1;
            if (check_both(FTQ_E_BAD_SHAPE, &tw_odd, nullptr, cw_bad_shape, nullptr, R_small * 4u, 0, "dual w_gate bad shape")) return 1;
            bad.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
            CCHECK(ftq_gemm_f32_ex(&tw_odd, nullptr, 1u, hx.data(), C * 4u, nullptr, nullptr, &bad, hy.data(), 8u * 4u, nullptr) == FTQ_E_BAD_SHAPE, "cpu packed odd rows");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_bad_shape, nullptr, 1u, dx, 0, nullptr, nullptr, &bad, dy, 0, 0u, stream) == FTQ_E_BAD_SHAPE, "gpu packed odd rows");
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_BCAST; bad.bias_row_stride_bytes = R_small * 4u;
            if (check_both(FTQ_E_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "bcast non-zero stride")) return 1;
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_token_stride_bytes = R_small * 4u;
            if (check_both(FTQ_E_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "dense non-zero token stride")) return 1;
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_row_stride_bytes = (R_small - 1u) * 4u;
            if (check_both(FTQ_E_INVALID_ARG, nullptr, hb.data(), nullptr, db, R_small * 4u, 0, "dense short bias row stride")) return 1;

            /* bias == y aliasing rules */
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_BCAST;
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, hy.data(), nullptr, &bad, hy.data(), R_small * 4u, nullptr) == FTQ_E_INVALID_ARG, "cpu bcast bias==y");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, dy, nullptr, &bad, dy, 0, 0u, stream) == FTQ_E_INVALID_ARG, "gpu bcast bias==y");
            ftq_epilogue_desc_init(&bad); bad.bias_kind = FTQ_BIAS_FULL; bad.bias_row_stride_bytes = (R_small + 4u) * 4u;
            CCHECK(ftq_gemm_f32_ex(&tw, nullptr, 1u, hx.data(), C * 4u, hy.data(), nullptr, &bad, hy.data(), R_small * 4u, nullptr) == FTQ_E_INVALID_ARG, "cpu bias==y stride mismatch");
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw_small, nullptr, 1u, dx, 0, dy, nullptr, &bad, dy, 0, 0u, stream) == FTQ_E_INVALID_ARG, "gpu bias==y stride mismatch");

            ftq_cuda_tensor_destroy(cw_bad_shape);
            cudaFree(db); cudaFree(dy); cudaFree(dx);
        }

        auto run_ex_parity = [&](const ftq::OwnedTensor &w_ot, const ftq::OwnedTensor *wg_ot,
                                 ftq_cuda_tensor *cw, ftq_cuda_tensor *cwg,
                                 uint32_t M, uint32_t out_rows, const ftq_epilogue_desc &ep,
                                 uint32_t gemm_flags, bool inplace_bias, bool alias_xy,
                                 double tol, const char *tag) -> int {
            const ftq_tensor tw = w_ot.view();
            const ftq_tensor twg = wg_ot ? wg_ot->view() : ftq_tensor{};
            const uint32_t in_cols = tw.fmt.cols;
            const size_t x_stride = size_t(in_cols) * sizeof(float);
            const size_t y_stride = size_t(out_rows) * sizeof(float);
            const size_t buf_elems = std::max(size_t(M) * in_cols, size_t(M) * out_rows);

            std::vector<float> hx(buf_elems), hy_cpu(buf_elems), hy_gpu(buf_elems, -999.0f);
            std::vector<float> h_bias(size_t(M) * out_rows), h_gbias(size_t(M) * out_rows);
            for (size_t i = 0; i < buf_elems; ++i) hx[i] = 0.35f * std::sin(float(i * 7u + 5u));
            for (size_t i = 0; i < h_bias.size(); ++i) h_bias[i] = 0.2f * std::cos(float(i * 11u + 3u));
            for (size_t i = 0; i < h_gbias.size(); ++i) h_gbias[i] = -0.15f * std::sin(float(i * 13u + 1u));

            if (inplace_bias) {
                std::copy(h_bias.begin(), h_bias.end(), hy_cpu.begin());
            } else if (alias_xy) {
                std::copy(hx.begin(), hx.end(), hy_cpu.begin());
            }

            const void *cpu_b = (ep.bias_kind == FTQ_BIAS_NONE) ? nullptr
                              : (inplace_bias ? static_cast<const void *>(hy_cpu.data())
                                              : static_cast<const void *>(h_bias.data()));
            const void *cpu_gb = (ep.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr
                               : static_cast<const void *>(h_gbias.data());
            const float *cpu_x = alias_xy ? hy_cpu.data() : hx.data();
            CCHECK(ftq_gemm_f32_ex(&tw, wg_ot ? &twg : nullptr, M, cpu_x, ptrdiff_t(x_stride),
                                   cpu_b, cpu_gb, &ep, hy_cpu.data(), ptrdiff_t(y_stride), nullptr) == FTQ_OK, tag);

            float *dx = nullptr, *dy = nullptr, *db = nullptr, *dgb = nullptr;
            CCHECK(cudaMalloc(&dx, buf_elems * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dy, buf_elems * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&db, h_bias.size() * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMalloc(&dgb, h_gbias.size() * sizeof(float)) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(dx, hx.data(), buf_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            if (inplace_bias) {
                CCHECK(cudaMemcpyAsync(dy, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            } else if (alias_xy) {
                CCHECK(cudaMemcpyAsync(dy, hx.data(), buf_elems * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            } else {
                CCHECK(cudaMemsetAsync(dy, 0, buf_elems * sizeof(float), stream) == cudaSuccess, tag);
            }
            CCHECK(cudaMemcpyAsync(db, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);
            CCHECK(cudaMemcpyAsync(dgb, h_gbias.data(), h_gbias.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess, tag);

            const void *gpu_b = (ep.bias_kind == FTQ_BIAS_NONE) ? nullptr
                              : (inplace_bias ? static_cast<const void *>(dy)
                                              : static_cast<const void *>(db));
            const void *gpu_gb = (ep.gate_bias_kind == FTQ_BIAS_NONE) ? nullptr
                               : static_cast<const void *>(dgb);
            const float *gpu_x = alias_xy ? dy : dx;
            CCHECK(ftq_cuda_gemm_f32_device_ex(ctx, cw, cwg, M, gpu_x, 0, gpu_b, gpu_gb, &ep, dy, 0, gemm_flags, stream) == FTQ_OK, tag);
            CCHECK(cudaMemcpyAsync(hy_gpu.data(), dy, size_t(M) * out_rows * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess, tag);
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, tag);

            for (uint32_t m = 0; m < M; ++m) {
                double err2 = 0.0, norm2 = 0.0;
                for (uint32_t r = 0; r < out_rows; ++r) {
                    float gv = hy_gpu[size_t(m) * out_rows + r];
                    float rv = hy_cpu[size_t(m) * out_rows + r];
                    CCHECK(std::isfinite(gv) && std::isfinite(rv), tag);
                    double d = double(gv) - double(rv);
                    err2 += d * d;
                    norm2 += double(rv) * double(rv);
                }
                CCHECK(std::sqrt(err2 / (norm2 + 1e-12)) < tol, tag);
            }

            cudaFree(dgb); cudaFree(db); cudaFree(dy); cudaFree(dx);
            return 0;
        };

        /* Bias-only tests: BCAST, FULL, inplace bias==y, x==y alias, M=1 (SplitK + large) & M=16, ROT_BOTH */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.bias_kind = FTQ_BIAS_BCAST;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 small bcast") != 0) return 1;
            if (run_ex_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, 0u, false, false, 1e-4, "ex M=1 large bcast") != 0) return 1;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, 0u, false, false, 1e-4, "ex M=16 small bcast f32") != 0) return 1;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, FTQ_GEMM_ALLOW_FP16, false, true, 3e-3, "ex M=16 x==y bcast fp16") != 0) return 1;

            ep.bias_kind = FTQ_BIAS_FULL;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 small full") != 0) return 1;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 1u, R_small, ep, 0u, true, false, 1e-4, "ex M=1 small bias==y splitk") != 0) return 1;
            if (run_ex_parity(w_large, nullptr, cw_large, nullptr, 1u, R_large, ep, 0u, true, false, 1e-4, "ex M=1 large bias==y") != 0) return 1;
            if (run_ex_parity(w_small, nullptr, cw_small, nullptr, 16u, R_small, ep, FTQ_GEMM_ALLOW_W8A8, true, false, 2.5e-2, "ex M=16 bias==y w8a8") != 0) return 1;
            if (run_ex_parity(w_rot, nullptr, cw_rot, nullptr, 16u, R_rot, ep, FTQ_GEMM_ALLOW_FP16, true, false, 3e-3, "ex M=16 rot bias==y") != 0) return 1;
        }

        /* GLU tests: all 5 GLU ops, packed normal/swapped, dual same/mixed rate, odd out_rows, M=1 & M=16, ROT_BOTH, x==y */
        for (uint32_t glu : {FTQ_GLU_SWIGLU, FTQ_GLU_GEGLU, FTQ_GLU_GEGLU_ERF, FTQ_GLU_SWIGLU_OAI, FTQ_GLU_SWIGLU_CLAMP}) {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = glu;
            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP;
            ep.bias_kind = FTQ_BIAS_BCAST;
            ep.gate_bias_kind = FTQ_BIAS_FULL;
            if (glu == FTQ_GLU_SWIGLU_OAI) { ep.glu_alpha = 1.5f; ep.glu_limit = 5.0f; }
            if (glu == FTQ_GLU_SWIGLU_CLAMP) { ep.glu_limit = 4.0f; }
            if (run_ex_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 packed glu") != 0) return 1;
            if (run_ex_parity(w_large_p, nullptr, cw_large_p, nullptr, 1u, R_large, ep, 0u, false, false, 1e-4, "ex M=1 large packed glu") != 0) return 1;
            if (run_ex_parity(w_small_p, nullptr, cw_small_p, nullptr, 16u, R_small, ep, FTQ_GEMM_ALLOW_FP16, false, false, 5e-3, "ex M=16 packed glu fp16") != 0) return 1;
        }
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED;
            ep.bias_kind = FTQ_BIAS_FULL;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;
            if (run_ex_parity(w_small_p, nullptr, cw_small_p, nullptr, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 packed swapped") != 0) return 1;
            if (run_ex_parity(w_odd_p, nullptr, cw_odd_p, nullptr, 1u, R_odd, ep, 0u, false, true, 1e-4, "ex M=1 odd out_rows x==y") != 0) return 1;
            if (run_ex_parity(w_rot_p, nullptr, cw_rot_p, nullptr, 16u, R_rot, ep, FTQ_GEMM_ALLOW_FP16, false, false, 5e-3, "ex M=16 rot packed swapped") != 0) return 1;

            /* Dual w_gate + w (mixed rates!) */
            ep.flags = FTQ_EPILOGUE_DEFAULT;
            if (run_ex_parity(w_small, &w_small_g, cw_small, cw_small_g, 1u, R_small, ep, 0u, false, false, 1e-4, "ex M=1 dual mixed rate") != 0) return 1;
            if (run_ex_parity(w_small, &w_small_g, cw_small, cw_small_g, 16u, R_small, ep, FTQ_GEMM_ALLOW_W8A8, false, true, 3e-2, "ex M=16 dual mixed w8a8 x==y") != 0) return 1;
        }

        ftq_cuda_tensor_destroy(cw_rot_p);
        ftq_cuda_tensor_destroy(cw_rot);
        ftq_cuda_tensor_destroy(cw_odd_p);
        ftq_cuda_tensor_destroy(cw_large_p);
        ftq_cuda_tensor_destroy(cw_large);
        ftq_cuda_tensor_destroy(cw_small_p);
        ftq_cuda_tensor_destroy(cw_small_g);
        ftq_cuda_tensor_destroy(cw_small);
    }

    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    std::printf("[PASS] 9a. Stage 2 dense ftq_cuda_gemm_f32_device & _ex verified\n");
    return 0;
}
