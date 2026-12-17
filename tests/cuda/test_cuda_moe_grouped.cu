// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_cuda_common.cuh"

using namespace ftq_cuda_test;

int ftq_test_cuda_moe_grouped(void) {
    ftq_cuda_ctx *ctx = nullptr;
    CCHECK(ftq_cuda_create(0, &ctx) == FTQ_OK && ctx != nullptr, "grouped moe cuda_create");
    CCHECK(ftq_cuda_warmup(ctx) == FTQ_OK, "cuda_warmup");

    cudaStream_t stream = nullptr;
    CCHECK(cudaStreamCreate(&stream) == cudaSuccess, "stream create");
    ftq::ThreadPool pool(2);

    /* Negative validation checks */
    {
        ftq_moe_grouped_desc bad{};
        ftq_moe_grouped_desc_init(&bad);
        bad.max_groups = 2u;
        bad.max_entries = 2u;
        bad.weight_class.rows = 32u;
        bad.weight_class.cols = 64u;
        bad.weight_class.flags = FTQ_FLAG_ROT_IN_128;
        size_t wb = 123u, wa = 456u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, nullptr, &wb, &wa) == FTQ_ERROR_UNSUPPORTED &&
               wb == 0u && wa == 0u,
               "reject rotated weight_class and zero outputs");
        bad.weight_class.flags = 0u;

        bad.weight_class.struct_size = sizeof(ftq_moe_class_desc) + 4u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, nullptr, &wb, &wa) == FTQ_ERROR_ABI_MISMATCH,
               "reject embedded weight_class struct_size != 32");
        bad.weight_class.struct_size = sizeof(ftq_moe_class_desc);

        bad.reserved[0] = 1u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, nullptr, &wb, &wa) == FTQ_ERROR_UNSUPPORTED,
               "reject non-zero reserved in grouped desc");
        bad.reserved[0] = 0u;

        bad.blob_offset_bytes = 4u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, nullptr, &wb, &wa) == FTQ_ERROR_BAD_ALIGNMENT,
               "reject unaligned blob_offset_bytes");
        bad.blob_offset_bytes = 0u;

        bad.gate_blob_offset_bytes = 16u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, nullptr, &wb, &wa) == FTQ_ERROR_INVALID_ARG,
               "reject gate_blob_offset_bytes with FTQ_GLU_NONE");
        bad.gate_blob_offset_bytes = 0u;

        ftq_epilogue_desc bep{};
        ftq_epilogue_desc_init(&bep);
        bep.bias_kind = FTQ_BIAS_BCAST;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &bad, &bep, &wb, &wa) == FTQ_ERROR_UNSUPPORTED,
               "reject bias in v1 grouped");

        const void *dummy_ptr = nullptr;
        int32_t dummy_i32 = 0;
        float dummy_f32 = 0.0f;
        const void **dummy_ptrs = reinterpret_cast<const void **>(&dummy_ptr);
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(
                   ctx, &bad, nullptr, dummy_ptrs, dummy_ptrs, &dummy_i32, nullptr, nullptr, nullptr,
                   &dummy_f32, &dummy_f32, nullptr, 0u, nullptr, stream) == FTQ_ERROR_INVALID_ARG,
               "reject d_gate_group_ptrs with FTQ_GLU_NONE");

        ftq_epilogue_desc swi{};
        ftq_epilogue_desc_init(&swi);
        swi.glu_op = FTQ_GLU_SWIGLU;
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(
                   ctx, &bad, &swi, dummy_ptrs, nullptr, &dummy_i32, nullptr, nullptr, nullptr,
                   &dummy_f32, &dummy_f32, nullptr, 0u, nullptr, stream) == FTQ_ERROR_INVALID_ARG,
               "reject gate/up aliasing when d_gate_group_ptrs==nullptr and equal offsets");

        bad.y_rows = 2u;
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(
                   ctx, &bad, nullptr, dummy_ptrs, nullptr, &dummy_i32, nullptr, &dummy_i32, nullptr,
                   &dummy_f32, &dummy_f32, nullptr, 0u, nullptr, stream) == FTQ_ERROR_INVALID_ARG,
               "reject x_rows == 0 with non-null d_entry_tok");
        bad.x_rows = 2u;
        bad.y_rows = 0u;
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(
                   ctx, &bad, nullptr, dummy_ptrs, nullptr, &dummy_i32, nullptr, nullptr, &dummy_i32,
                   &dummy_f32, &dummy_f32, nullptr, 0u, nullptr, stream) == FTQ_ERROR_INVALID_ARG,
               "reject y_rows == 0 with non-null d_entry_dst");
    }

    const uint32_t R = 70u, C = 140u; /* non-multiple of 16 to test padding guards */
    const uint32_t G = 6u;
    const uint16_t rate = FTQ_BPW_2_125;

    std::vector<ftq::OwnedTensor> hold_g, hold_u;
    std::vector<ftq_tensor> views_g, views_u;
    std::vector<std::vector<uint8_t>> blobs_g(G), blobs_u(G);
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<float> Wg((size_t)R * C), Wu((size_t)R * C);
        for (float &v : Wg) v = nd(rng);
        for (float &v : Wu) v = nd(rng);
        hold_g.push_back(ftq::encode_f32(Wg.data(), R, C, rate, 0u, FTQ_QUALITY_FAST, &pool));
        hold_u.push_back(ftq::encode_f32(Wu.data(), R, C, rate, 0u, FTQ_QUALITY_FAST, &pool));
        auto tvg = hold_g.back().view();
        auto tvu = hold_u.back().view();
        uint64_t sg = 0u, su = 0u;
        CCHECK(ftq_blob_size(&tvg, &sg) == FTQ_OK && ftq_blob_size(&tvu, &su) == FTQ_OK, "blob_size");
        blobs_g[g].resize(sg);
        blobs_u[g].resize(su);
        CCHECK(ftq_blob_write(&tvg, blobs_g[g].data(), sg, &sg) == FTQ_OK &&
               ftq_blob_write(&tvu, blobs_u[g].data(), su, &su) == FTQ_OK, "blob_write");
        ftq_tensor tg{}, tu{};
        CCHECK(ftq_blob_read_nocrc(blobs_g[g].data(), sg, &tg) == FTQ_OK &&
               ftq_blob_read_nocrc(blobs_u[g].data(), su, &tu) == FTQ_OK, "blob_read_nocrc");
        views_g.push_back(tg);
        views_u.push_back(tu);
    }

    const size_t blob_sz = blobs_u[0].size();
    const size_t slot_stride = (blob_sz * 2u + 63u) & ~size_t(63u);
    uint8_t *d_arena = nullptr;
    CCHECK(cudaMalloc(&d_arena, G * slot_stride) == cudaSuccess, "malloc d_arena");
    for (uint32_t g = 0; g < G; ++g) {
        CCHECK(cudaMemcpy(d_arena + size_t(g) * slot_stride, blobs_g[g].data(), blob_sz, cudaMemcpyHostToDevice) == cudaSuccess, "cpy g");
        CCHECK(cudaMemcpy(d_arena + size_t(g) * slot_stride + ((blob_sz + 15u) & ~size_t(15u)), blobs_u[g].data(), blob_sz, cudaMemcpyHostToDevice) == cudaSuccess, "cpy u");
    }

    ftq_moe_class_desc cls{};
    CCHECK(ftq_moe_class_desc_from_header(blobs_u[0].data(), &cls) == FTQ_OK, "class_desc_from_header");

    /* Cases (a)-(e): Single & Dual-SwiGLU, NULL group ptr skip, d_n_groups + grid_groups striding, pinned PCIe host pointer */
    {
        const uint32_t max_entries = 12u, T = 5u;
        std::vector<float> h_x((size_t)T * C);
        for (float &v : h_x) v = nd(rng);
        /* Group 0: 3 entries; Group 1: NULL pointer (skip); Group 2: empty; Group 3: 4 entries (mapped pinned host!); Group 4: 2 entries; Group 5: masked out by d_n_groups=5 */
        std::vector<int32_t> h_starts = {0, 3, 5, 5, 9, 11, 12};
        std::vector<int32_t> h_tok = {0, 2, 4, 1, 3, 0, 1, 2, 3, 4, 0, 2};
        std::vector<int32_t> h_dst = {1, 4, 0, 10, 11, 3, 2, 5, 6, 7, 8, 9};
        const size_t y_rows = 12u;

        void *h_pinned_g = nullptr, *h_pinned_u = nullptr;
        CCHECK(cudaHostAlloc(&h_pinned_g, blob_sz, cudaHostAllocMapped) == cudaSuccess, "hostAlloc g");
        CCHECK(cudaHostAlloc(&h_pinned_u, blob_sz, cudaHostAllocMapped) == cudaSuccess, "hostAlloc u");
        std::memcpy(h_pinned_g, blobs_g[3].data(), blob_sz);
        std::memcpy(h_pinned_u, blobs_u[3].data(), blob_sz);
        void *d_map_g = nullptr, *d_map_u = nullptr;
        CCHECK(cudaHostGetDevicePointer(&d_map_g, h_pinned_g, 0) == cudaSuccess, "getDevPtr g");
        CCHECK(cudaHostGetDevicePointer(&d_map_u, h_pinned_u, 0) == cudaSuccess, "getDevPtr u");

        std::vector<const void *> h_ptrs_u(G), h_ptrs_g(G);
        for (uint32_t g = 0; g < G; ++g) {
            if (g == 1u) {
                h_ptrs_u[g] = nullptr;
                h_ptrs_g[g] = nullptr;
            } else if (g == 3u) {
                h_ptrs_u[g] = d_map_u;
                h_ptrs_g[g] = d_map_g;
            } else {
                h_ptrs_u[g] = d_arena + size_t(g) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
                h_ptrs_g[g] = d_arena + size_t(g) * slot_stride;
            }
        }

        const void **d_ptrs_u = nullptr, **d_ptrs_g = nullptr;
        int32_t *d_starts = nullptr, *d_ng = nullptr, *d_tok = nullptr, *d_dst = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        uint32_t *d_status = nullptr;
        CCHECK(cudaMalloc(&d_ptrs_u, G * sizeof(void *)) == cudaSuccess, "d_ptrs_u");
        CCHECK(cudaMalloc(&d_ptrs_g, G * sizeof(void *)) == cudaSuccess, "d_ptrs_g");
        CCHECK(cudaMalloc(&d_starts, (G + 1u) * sizeof(int32_t)) == cudaSuccess, "d_starts");
        CCHECK(cudaMalloc(&d_ng, sizeof(int32_t)) == cudaSuccess, "d_ng");
        CCHECK(cudaMalloc(&d_tok, max_entries * sizeof(int32_t)) == cudaSuccess, "d_tok");
        CCHECK(cudaMalloc(&d_dst, max_entries * sizeof(int32_t)) == cudaSuccess, "d_dst");
        CCHECK(cudaMalloc(&d_x, (size_t)T * C * sizeof(float)) == cudaSuccess, "d_x");
        CCHECK(cudaMalloc(&d_y, y_rows * R * sizeof(float)) == cudaSuccess, "d_y");
        CCHECK(cudaMalloc(&d_status, sizeof(uint32_t)) == cudaSuccess, "d_status");

        int32_t h_ng = 5;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cu pu");
        CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cu pg");
        CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu st");
        CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu ng");
        CCHECK(cudaMemcpy(d_tok, h_tok.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu tk");
        CCHECK(cudaMemcpy(d_dst, h_dst.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cu ds");
        CCHECK(cudaMemcpy(d_x, h_x.data(), (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cu x");

        /* (a) Single matrix with grid_groups = 2 < max_groups + default zeroing on missing Group 1 */
        ftq_moe_grouped_desc gd{};
        ftq_moe_grouped_desc_init(&gd);
        gd.max_groups = G;
        gd.max_entries = max_entries;
        gd.grid_groups = 2u;
        gd.x_rows = T;
        gd.y_rows = uint32_t(y_rows);
        gd.weight_class = cls;

        size_t ws_b = 0u, ws_a = 0u;
        CCHECK(ftq_cuda_moe_grouped_workspace_size(ctx, &gd, nullptr, &ws_b, &ws_a) == FTQ_OK, "ws_size single");
        std::vector<float> h_y_init(y_rows * R, 7.5f);
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y sentinel");
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, nullptr, d_ptrs_u, nullptr, d_starts, d_ng,
                                                    d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
               "launch single grouped");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single");
        uint32_t h_st = 99u;
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && h_st == 0u, "status clean");

        std::vector<float> h_y(y_rows * R);
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h single");
        for (int32_t g = 0; g < h_ng; ++g) {
            for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                if (g == 1) {
                    for (uint32_t r = 0; r < R; ++r) {
                        CCHECK(h_y[(size_t)h_dst[e] * R + r] == 0.0f, "default zero missing group");
                    }
                    continue;
                }
                std::vector<float> ref(R, 0.0f);
                CCHECK(ftq_gemv_f32(&views_u[g], &h_x[(size_t)h_tok[e] * C], ref.data(), nullptr) == FTQ_OK, "cpu ref single");
                for (uint32_t r = 0; r < R; ++r) {
                    float got = h_y[(size_t)h_dst[e] * R + r];
                    CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "single grouped parity");
                }
            }
        }
        /* Group 5 was masked by d_n_groups = 5, so dst 9 retains 7.5f; re-run with FTQ_MOE_SKIP_MISSING leaves Group 1 untouched */
        CCHECK(h_y[9u * R] == 7.5f, "masked group untouched");
        {
            ftq_moe_grouped_desc gd_skip = gd;
            gd_skip.flags = FTQ_MOE_SKIP_MISSING;
            CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "prefill y sentinel skip");
            CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd_skip, nullptr, d_ptrs_u, nullptr, d_starts, d_ng,
                                                        d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
                   "launch single grouped skip");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single skip");
            CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h skip");
            for (int32_t e = h_starts[1]; e < h_starts[2]; ++e) {
                for (uint32_t r = 0; r < R; ++r) {
                    CCHECK(h_y[(size_t)h_dst[e] * R + r] == 7.5f, "SKIP_MISSING leaves y untouched");
                }
            }
        }

        /* (b) Dual SwiGLU with explicit d_gate_group_ptrs */
        ftq_epilogue_desc ep{};
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, &ep, d_ptrs_u, d_ptrs_g, d_starts, d_ng,
                                                    d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
               "launch dual swiglu");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync dual");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h dual");
        for (int32_t g = 0; g < h_ng; ++g) {
            if (g == 1) continue;
            for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                std::vector<float> ref(R, 0.0f);
                CCHECK(ftq_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                                  ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                  ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref dual");
                for (uint32_t r = 0; r < R; ++r) {
                    float got = h_y[(size_t)h_dst[e] * R + r];
                    CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "dual swiglu parity");
                }
            }
        }

        /* (f) CUDA Graph capture + replay with mutated d_starts / d_ptrs */
        const auto h_starts_orig = h_starts;
        const int32_t h_ng_orig = h_ng;
        const auto h_ptrs_u_orig = h_ptrs_u;
        const auto h_ptrs_g_orig = h_ptrs_g;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CCHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) == cudaSuccess, "begin capture");
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, &ep, d_ptrs_u, d_ptrs_g, d_starts, d_ng,
                                                    d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
               "capture grouped swiglu");
        CCHECK(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end capture");
        CCHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");

        /* Mutate d_ptrs & d_starts BEFORE replay: swap expert 0 and expert 4, shrink d_ng = 2 (group 0 has 1 entry -> dst 0) */
        h_ptrs_u[0] = d_arena + size_t(4u) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
        h_ptrs_g[0] = d_arena + size_t(4u) * slot_stride;
        h_starts[0] = 0; h_starts[1] = 1; h_starts[2] = 1;
        h_ng = 2;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "mut pu");
        CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "mut pg");
        CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "mut st");
        CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "mut ng");
        CCHECK(cudaMemsetAsync(d_y, 0, y_rows * R * sizeof(float), stream) == cudaSuccess, "zero y graph");
        CCHECK(cudaGraphLaunch(gexec, stream) == cudaSuccess, "graph launch");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync graph");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h graph");
        {
            std::vector<float> ref(R, 0.0f);
            CCHECK(ftq_gemm_f32_with_epilogue(&views_u[4], &views_g[4], 1u, &h_x[(size_t)h_tok[0] * C],
                                              ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                              ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref graph");
            for (uint32_t r = 0; r < R; ++r) {
                float got = h_y[(size_t)h_dst[0] * R + r];
                CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "graph mutated replay parity");
            }
        }
        cudaGraphExecDestroy(gexec);
        cudaGraphDestroy(graph);

        /* (f2) Single-array dual-SwiGLU (d_gate_group_ptrs == nullptr, constant byte offsets from d_group_ptrs) */
        {
            std::vector<const void *> h_slot_base(G, nullptr);
            for (uint32_t g = 0; g < G; ++g) {
                if (g != 1u && g != 3u) h_slot_base[g] = d_arena + size_t(g) * slot_stride;
            }
            CCHECK(cudaMemcpy(d_ptrs_u, h_slot_base.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr base");
            h_starts[0] = 0; h_starts[1] = 3; h_starts[2] = 5; h_starts[3] = 5; h_starts[4] = 5; h_starts[5] = 7; h_starts[6] = 7;
            h_ng = 6;
            CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr st");
            CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "single-arr ng");
            ftq_moe_grouped_desc gd_pack = gd;
            gd_pack.blob_offset_bytes = (blob_sz + 15u) & ~size_t(15u);
            gd_pack.gate_blob_offset_bytes = 0u;
            CCHECK(cudaMemsetAsync(d_y, 0, y_rows * R * sizeof(float), stream) == cudaSuccess, "zero y single-arr");
            CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd_pack, &ep, d_ptrs_u, nullptr, d_starts, d_ng,
                                                        d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
                   "launch single-array dual swiglu");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync single-arr");
            CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h single-arr");
            for (int32_t g : {0, 4}) {
                for (int32_t e = h_starts[g]; e < h_starts[g + 1]; ++e) {
                    std::vector<float> ref(R, 0.0f);
                    CCHECK(ftq_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                                      ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                                      ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref single-arr");
                    for (uint32_t r = 0; r < R; ++r) {
                        float got = h_y[(size_t)h_dst[e] * R + r];
                        CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "single-arr dual swiglu parity");
                    }
                }
            }
            /* Restore original starts/ng/ptrs for test (g) */
            h_starts = h_starts_orig;
            h_ng = h_ng_orig;
            h_ptrs_u = h_ptrs_u_orig;
            h_ptrs_g = h_ptrs_g_orig;
            CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "restore pu");
            CCHECK(cudaMemcpy(d_ptrs_g, h_ptrs_g.data(), G * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "restore pg");
            CCHECK(cudaMemcpy(d_starts, h_starts.data(), (G + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "restore st");
            CCHECK(cudaMemcpy(d_ng, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "restore ng");
        }

        /* (g) Header/class mismatch, BAD_HEADER, and OOB_INDEX status flags + default zeroing */
        std::vector<float> Wbad((size_t)R * C, 0.2f);
        auto ebad = ftq::encode_f32(Wbad.data(), R, C, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST, &pool);
        auto tvb = ebad.view();
        uint64_t sbad = 0u;
        ftq_blob_size(&tvb, &sbad);
        std::vector<uint8_t> bbad(sbad);
        ftq_blob_write(&tvb, bbad.data(), sbad, &sbad);
        uint8_t *d_bad = nullptr;
        CCHECK(cudaMalloc(&d_bad, sbad) == cudaSuccess, "d_bad");
        CCHECK(cudaMemcpy(d_bad, bbad.data(), sbad, cudaMemcpyHostToDevice) == cudaSuccess, "cpy d_bad");
        h_ptrs_u[0] = d_bad;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "set d_bad");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y mismatch");
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st mismatch");
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, nullptr, d_ptrs_u, nullptr, d_starts, d_ng,
                                                    d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
               "launch mismatch");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync mismatch");
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "read mismatch status");
        CCHECK((h_st & FTQ_MOE_STATUS_CLASS_MISMATCH) != 0u, "d_status recorded CLASS_MISMATCH");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h mismatch");
        for (int32_t e = h_starts[0]; e < h_starts[1]; ++e) {
            CCHECK(h_y[(size_t)h_dst[e] * R] == 0.0f, "default zeroes class-mismatched group dst");
        }

        std::vector<uint8_t> bcorrupt = blobs_u[0];
        uint32_t neg_bits = 0xbf800000u; /* -1.0f */
        std::memcpy(bcorrupt.data() + 32u, &neg_bits, sizeof(neg_bits));
        uint8_t *d_corrupt = nullptr;
        CCHECK(cudaMalloc(&d_corrupt, bcorrupt.size()) == cudaSuccess, "d_corrupt");
        CCHECK(cudaMemcpy(d_corrupt, bcorrupt.data(), bcorrupt.size(), cudaMemcpyHostToDevice) == cudaSuccess, "cpy d_corrupt");
        h_ptrs_u[0] = d_corrupt;
        CCHECK(cudaMemcpy(d_ptrs_u, h_ptrs_u.data(), sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "set d_corrupt");
        std::vector<int32_t> h_tok_oob = h_tok, h_dst_oob = h_dst;
        h_tok_oob[9] = int32_t(T);
        h_dst_oob[10] = int32_t(y_rows);
        CCHECK(cudaMemcpy(d_tok, h_tok_oob.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "oob tok");
        CCHECK(cudaMemcpy(d_dst, h_dst_oob.data(), max_entries * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "oob dst");
        CCHECK(cudaMemsetAsync(d_status, 0, sizeof(uint32_t), stream) == cudaSuccess, "zero st corrupt/oob");
        CCHECK(cudaMemcpyAsync(d_y, h_y_init.data(), y_rows * R * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
               "prefill y corrupt");
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, nullptr, d_ptrs_u, nullptr, d_starts, d_ng,
                                                    d_tok, d_dst, d_x, d_y, nullptr, ws_b, d_status, stream) == FTQ_OK,
               "launch bad_header + oob");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync bad_header + oob");
        CCHECK(cudaMemcpy(&h_st, d_status, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "read st corrupt/oob");
        CCHECK((h_st & FTQ_MOE_STATUS_BAD_HEADER) != 0u && (h_st & FTQ_MOE_STATUS_OOB_INDEX) != 0u,
               "d_status recorded BAD_HEADER and OOB_INDEX");
        CCHECK(cudaMemcpy(h_y.data(), d_y, y_rows * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h corrupt");
        CCHECK(h_y[size_t(h_dst[9]) * R] == 0.0f, "bad tok zeroes valid dst");

        cudaFree(d_corrupt);
        cudaFree(d_bad);
        cudaFree(d_ptrs_u); cudaFree(d_ptrs_g);
        cudaFree(d_starts); cudaFree(d_ng);
        cudaFree(d_tok); cudaFree(d_dst);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_status);
        cudaFreeHost(h_pinned_g); cudaFreeHost(h_pinned_u);
    }

    /* (h) Large prefill batch (T=512, top_k=8 -> 4096 entries across E=64) */
    {
        const uint32_t E_big = 64u, T_big = 512u, TOPK_big = 8u;
        const uint32_t N_ent = T_big * TOPK_big;
        std::vector<float> h_x((size_t)T_big * C);
        for (float &v : h_x) v = nd(rng);
        std::vector<int32_t> h_starts(E_big + 1u), h_tok(N_ent), h_dst(N_ent);
        uint32_t cur = 0u;
        for (uint32_t g = 0; g < E_big; ++g) {
            h_starts[g] = int32_t(cur);
            for (uint32_t c = 0; c < N_ent / E_big; ++c) {
                h_tok[cur] = int32_t((cur * 17u) % T_big);
                h_dst[cur] = int32_t(cur);
                ++cur;
            }
        }
        h_starts[E_big] = int32_t(cur);

        std::vector<const void *> h_pu(E_big), h_pg(E_big);
        for (uint32_t g = 0; g < E_big; ++g) {
            uint32_t sg = g % G;
            h_pu[g] = d_arena + size_t(sg) * slot_stride + ((blob_sz + 15u) & ~size_t(15u));
            h_pg[g] = d_arena + size_t(sg) * slot_stride;
        }
        const void **d_pu = nullptr, **d_pg = nullptr;
        int32_t *d_st = nullptr, *d_tk = nullptr, *d_ds = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        CCHECK(cudaMalloc(&d_pu, E_big * sizeof(void *)) == cudaSuccess, "big pu");
        CCHECK(cudaMalloc(&d_pg, E_big * sizeof(void *)) == cudaSuccess, "big pg");
        CCHECK(cudaMalloc(&d_st, (E_big + 1u) * sizeof(int32_t)) == cudaSuccess, "big st");
        CCHECK(cudaMalloc(&d_tk, N_ent * sizeof(int32_t)) == cudaSuccess, "big tk");
        CCHECK(cudaMalloc(&d_ds, N_ent * sizeof(int32_t)) == cudaSuccess, "big ds");
        CCHECK(cudaMalloc(&d_x, (size_t)T_big * C * sizeof(float)) == cudaSuccess, "big x");
        CCHECK(cudaMalloc(&d_y, (size_t)N_ent * R * sizeof(float)) == cudaSuccess, "big y");
        CCHECK(cudaMemcpy(d_pu, h_pu.data(), E_big * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cbig pu");
        CCHECK(cudaMemcpy(d_pg, h_pg.data(), E_big * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess, "cbig pg");
        CCHECK(cudaMemcpy(d_st, h_starts.data(), (E_big + 1u) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig st");
        CCHECK(cudaMemcpy(d_tk, h_tok.data(), N_ent * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig tk");
        CCHECK(cudaMemcpy(d_ds, h_dst.data(), N_ent * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "cbig ds");
        CCHECK(cudaMemcpy(d_x, h_x.data(), (size_t)T_big * C * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "cbig x");

        ftq_moe_grouped_desc gd{};
        ftq_moe_grouped_desc_init(&gd);
        gd.max_groups = E_big;
        gd.max_entries = N_ent;
        gd.x_rows = T_big;
        gd.y_rows = N_ent;
        gd.weight_class = cls;
        ftq_epilogue_desc ep{};
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;
        CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(ctx, &gd, &ep, d_pu, d_pg, d_st, nullptr,
                                                    d_tk, d_ds, d_x, d_y, nullptr, 0u, nullptr, stream) == FTQ_OK,
               "launch big prefill grouped");
        CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sync big prefill");
        std::vector<float> h_y((size_t)N_ent * R);
        CCHECK(cudaMemcpy(h_y.data(), d_y, (size_t)N_ent * R * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "d2h big");
        /* Spot check 8 distributed entries */
        for (uint32_t e = 0; e < N_ent; e += N_ent / 8u) {
            uint32_t g = (e / (N_ent / E_big)) % G;
            std::vector<float> ref(R, 0.0f);
            CCHECK(ftq_gemm_f32_with_epilogue(&views_u[g], &views_g[g], 1u, &h_x[(size_t)h_tok[e] * C],
                                              ptrdiff_t(C * sizeof(float)), nullptr, nullptr, &ep,
                                              ref.data(), ptrdiff_t(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ref big");
            for (uint32_t r = 0; r < R; ++r) {
                float got = h_y[(size_t)h_dst[e] * R + r];
                CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "big prefill grouped parity");
            }
        }
        cudaFree(d_pu); cudaFree(d_pg); cudaFree(d_st); cudaFree(d_tk); cudaFree(d_ds);
        cudaFree(d_x); cudaFree(d_y);
    }

    /* (i) Rate, scale_kind, GLU variant, strided I/O & NULL tok/dst sweep (<32,0>, <32,1>, <32,2>, generic <38,0>, FP32 scales) */
    {
        struct GroupedCase {
            uint16_t rate_q3;
            uint8_t scale_kind;
            uint32_t glu_op;
            bool null_tok_dst;
            bool strided;
        };
        const GroupedCase cases[] = {
            {FTQ_BPW_2_000, FTQ_SCALE_FP16, FTQ_GLU_SWIGLU, false, true},
            {FTQ_BPW_3_000, FTQ_SCALE_FP16, FTQ_GLU_GEGLU, true, false},
            {FTQ_BPW_4_000, FTQ_SCALE_FP32, FTQ_GLU_GEGLU_ERF, false, true},
            {FTQ_BPW_2_500, FTQ_SCALE_FP32, FTQ_GLU_NONE, true, false},
        };
        const uint32_t Rs = 48u, Cs = 96u, Gs = 2u, Ts = 3u;
        const size_t x_stride_f = Cs + 16u, y_stride_f = Rs + 16u;
        for (const GroupedCase &gc : cases) {
            std::vector<ftq::OwnedTensor> oh_u, oh_g;
            std::vector<ftq_tensor> tv_u(Gs), tv_g(Gs);
            std::vector<std::vector<uint8_t>> bu(Gs), bg(Gs);
            std::vector<uint8_t *> du(Gs, nullptr), dg(Gs, nullptr);
            for (uint32_t g = 0; g < Gs; ++g) {
                std::vector<float> Wu((size_t)Rs * Cs), Wg((size_t)Rs * Cs);
                for (float &v : Wu) v = nd(rng);
                for (float &v : Wg) v = nd(rng);
                oh_u.push_back(ftq::encode_f32(Wu.data(), Rs, Cs, gc.rate_q3, 0u, FTQ_QUALITY_FAST, &pool,
                                               nullptr, FTQ_LUT_DEFAULT, gc.scale_kind));
                oh_g.push_back(ftq::encode_f32(Wg.data(), Rs, Cs, gc.rate_q3, 0u, FTQ_QUALITY_FAST, &pool,
                                               nullptr, FTQ_LUT_DEFAULT, gc.scale_kind));
                auto tu = oh_u.back().view();
                auto tg = oh_g.back().view();
                uint64_t su = 0u, sg = 0u;
                CCHECK(ftq_blob_size(&tu, &su) == FTQ_OK && ftq_blob_size(&tg, &sg) == FTQ_OK, "sweep blob_size");
                bu[g].resize(su);
                bg[g].resize(sg);
                CCHECK(ftq_blob_write(&tu, bu[g].data(), su, &su) == FTQ_OK &&
                       ftq_blob_write(&tg, bg[g].data(), sg, &sg) == FTQ_OK, "sweep blob_write");
                CCHECK(ftq_blob_read_nocrc(bu[g].data(), su, &tv_u[g]) == FTQ_OK &&
                       ftq_blob_read_nocrc(bg[g].data(), sg, &tv_g[g]) == FTQ_OK, "sweep blob_read");
                CCHECK(cudaMalloc(&du[g], su) == cudaSuccess && cudaMalloc(&dg[g], sg) == cudaSuccess, "sweep malloc");
                CCHECK(cudaMemcpy(du[g], bu[g].data(), su, cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dg[g], bg[g].data(), sg, cudaMemcpyHostToDevice) == cudaSuccess, "sweep h2d");
            }
            const void *h_pu[2] = {du[0], du[1]};
            const void *h_pg[2] = {dg[0], dg[1]};
            const int32_t h_st[3] = {0, 2, 3};
            const int32_t h_tk[3] = {0, 2, 1};
            const int32_t h_ds[3] = {2, 0, 1};
            const size_t xf = gc.strided ? x_stride_f : size_t(Cs);
            const size_t yf = gc.strided ? y_stride_f : size_t(Rs);
            std::vector<float> h_x((size_t)Ts * xf, 0.0f);
            for (uint32_t t = 0; t < Ts; ++t) {
                for (uint32_t c = 0; c < Cs; ++c) h_x[(size_t)t * xf + c] = nd(rng);
            }
            const void **d_pu = nullptr, **d_pg = nullptr;
            int32_t *d_st = nullptr, *d_tk = nullptr, *d_ds = nullptr;
            float *d_x = nullptr, *d_y = nullptr;
            uint32_t *d_stat = nullptr;
            CCHECK(cudaMalloc(&d_pu, 2 * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_pg, 2 * sizeof(void *)) == cudaSuccess &&
                   cudaMalloc(&d_st, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_tk, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_ds, 3 * sizeof(int32_t)) == cudaSuccess &&
                   cudaMalloc(&d_x, (size_t)Ts * xf * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_y, (size_t)Ts * yf * sizeof(float)) == cudaSuccess &&
                   cudaMalloc(&d_stat, sizeof(uint32_t)) == cudaSuccess, "sweep dev malloc");
            CCHECK(cudaMemcpy(d_pu, h_pu, 2 * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_pg, h_pg, 2 * sizeof(void *), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_st, h_st, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_tk, h_tk, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_ds, h_ds, 3 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_x, h_x.data(), (size_t)Ts * xf * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
                   "sweep dev h2d");
            CCHECK(cudaMemsetAsync(d_stat, 0, sizeof(uint32_t), stream) == cudaSuccess &&
                   cudaMemsetAsync(d_y, 0, (size_t)Ts * yf * sizeof(float), stream) == cudaSuccess, "sweep zero");

            ftq_moe_grouped_desc gds{};
            ftq_moe_grouped_desc_init(&gds);
            gds.max_groups = Gs;
            gds.max_entries = 3u;
            gds.x_rows = gc.null_tok_dst ? 0u : Ts;
            gds.y_rows = gc.null_tok_dst ? 0u : Ts;
            gds.x_row_stride_bytes = gc.strided ? uint64_t(xf * sizeof(float)) : 0u;
            gds.y_row_stride_bytes = gc.strided ? uint64_t(yf * sizeof(float)) : 0u;
            CCHECK(ftq_moe_class_desc_from_header(bu[0].data(), &gds.weight_class) == FTQ_OK, "sweep class");

            ftq_epilogue_desc eps{};
            ftq_epilogue_desc_init(&eps);
            eps.glu_op = gc.glu_op;
            const bool dual_glu = (gc.glu_op != FTQ_GLU_NONE);
            CCHECK(ftq_cuda_moe_grouped_gemm_f32_device(
                       ctx, &gds, dual_glu ? &eps : nullptr, d_pu, dual_glu ? d_pg : nullptr, d_st, nullptr,
                       gc.null_tok_dst ? nullptr : d_tk, gc.null_tok_dst ? nullptr : d_ds,
                       d_x, d_y, nullptr, 0u, d_stat, stream) == FTQ_OK,
                   "sweep launch");
            CCHECK(cudaStreamSynchronize(stream) == cudaSuccess, "sweep sync");
            uint32_t st_out = 99u;
            CCHECK(cudaMemcpy(&st_out, d_stat, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess && st_out == 0u,
                   "sweep clean status");
            std::vector<float> h_y((size_t)Ts * yf);
            CCHECK(cudaMemcpy(h_y.data(), d_y, (size_t)Ts * yf * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "sweep d2h");
            for (uint32_t g = 0; g < Gs; ++g) {
                for (int32_t e = h_st[g]; e < h_st[g + 1]; ++e) {
                    int32_t tok = gc.null_tok_dst ? e : h_tk[e];
                    int32_t dst = gc.null_tok_dst ? e : h_ds[e];
                    std::vector<float> ref(Rs, 0.0f);
                    if (dual_glu) {
                        CCHECK(ftq_gemm_f32_with_epilogue(&tv_u[g], &tv_g[g], 1u, &h_x[(size_t)tok * xf],
                                                          ptrdiff_t(xf * sizeof(float)), nullptr, nullptr, &eps,
                                                          ref.data(), ptrdiff_t(Rs * sizeof(float)), nullptr) == FTQ_OK,
                               "sweep cpu ep ref");
                    } else {
                        CCHECK(ftq_gemv_f32(&tv_u[g], &h_x[(size_t)tok * xf], ref.data(), nullptr) == FTQ_OK, "sweep cpu ref");
                    }
                    for (uint32_t r = 0; r < Rs; ++r) {
                        float got = h_y[(size_t)dst * yf + r];
                        CCHECK(std::fabs(got - ref[r]) <= 1e-4f * (1.0f + std::fabs(ref[r])), "sweep parity");
                    }
                }
            }
            for (uint32_t g = 0; g < Gs; ++g) { cudaFree(du[g]); cudaFree(dg[g]); }
            cudaFree(d_pu); cudaFree(d_pg); cudaFree(d_st); cudaFree(d_tk); cudaFree(d_ds);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_stat);
        }
    }

    cudaFree(d_arena);
    cudaStreamDestroy(stream);
    ftq_cuda_destroy(ctx);
    printf("[PASS] CUDA warmup & pointer-driven grouped MoE (single, dual-SwiGLU, PCIe mapped host, CUDA Graph capture, T=512 prefill) verified\n");
    return 0;
}
