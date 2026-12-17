// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ftq/ftq.hpp"
#include "ftq/ftq_metal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define MDCHECK(cond, msg)                                                                  \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);            \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

int ftq_test_metal_moe_dynamic(void) {
    @autoreleasepool {
        ftq_metal_ctx *ctx = nullptr;
        ftq_status st = ftq_metal_create(&ctx);
        if (st == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
            std::printf("[SKIP] Metal dynamic MoE test skipped (no Metal GPU)\n");
            return 0;
        }
        MDCHECK(st == FTQ_OK && ctx != nullptr, "ftq_metal_create");
        id<MTLDevice> dev = (__bridge id<MTLDevice>)ftq_metal_device(ctx);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        MDCHECK(dev != nil && queue != nil, "MTLDevice / queue");

        ftq::ThreadPool pool(4);
        const uint32_t E = 6u, SLOTS = 4u, R = 64u, C = 128u, T = 4u, TOPK = 2u;
        const uint16_t rate = FTQ_BPW_2_125;

        auto make_blobs = [&](uint32_t seed_base, uint32_t rows, uint32_t cols,
                              std::vector<std::vector<uint8_t>> &blobs,
                              std::vector<ftq_tensor> &views, std::vector<ftq::OwnedTensor> &holders) {
            blobs.resize(E);
            views.resize(E);
            holders.clear();
            holders.reserve(E);
            for (uint32_t e = 0; e < E; ++e) {
                std::vector<float> W((size_t)rows * cols);
                for (size_t i = 0; i < W.size(); ++i) {
                    W[i] = 0.25f * std::sin((float)(i * 11u + (e + seed_base) * 97u + 3u));
                }
                holders.push_back(ftq::encode_f32(W.data(), rows, cols, rate, 0u, FTQ_QUALITY_FAST, &pool));
                auto tv = holders.back().view();
                uint64_t bsz = 0u;
                ftq_blob_size(&tv, &bsz);
                blobs[e].resize(bsz);
                ftq_blob_write(&tv, blobs[e].data(), bsz, &bsz);
                ftq_blob_read_nocrc(blobs[e].data(), bsz, &views[e]);
            }
        };

        std::vector<ftq::OwnedTensor> hold_g, hold_u, hold_d;
        std::vector<std::vector<uint8_t>> blobs_g, blobs_u, blobs_d;
        std::vector<ftq_tensor> views_g, views_u, views_d;
        make_blobs(10u, R, C, blobs_g, views_g, hold_g);
        make_blobs(100u, R, C, blobs_u, views_u, hold_u);
        make_blobs(200u, C, R, blobs_d, views_d, hold_d);

        const uint64_t blob_b_gu = blobs_g[0].size();
        const uint64_t blob_b_d = blobs_d[0].size();
        const uint64_t slot_stride = (blob_b_gu * 2ull + blob_b_d + 255ull) & ~255ull;
        id<MTLBuffer> arena = [dev newBufferWithLength:SLOTS * slot_stride options:MTLResourceStorageModeShared];
        MDCHECK(arena != nil, "arena MTLBuffer");

        ftq_moe_class_desc cls_gu{}, cls_dn{};
        MDCHECK(ftq_moe_class_desc_from_header(blobs_g[0].data(), &cls_gu) == FTQ_OK, "cls_gu");
        MDCHECK(ftq_moe_class_desc_from_header(blobs_d[0].data(), &cls_dn) == FTQ_OK, "cls_dn");

        /* Negative class validation */
        ftq_moe_class_desc bad_cls = cls_gu;
        bad_cls.flags = FTQ_FLAG_ROT_IN_128;
        ftq_metal_moe_table *bad_tbl = nullptr;
        MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &bad_cls, SLOTS, (__bridge void *)arena, &bad_tbl) == FTQ_ERROR_UNSUPPORTED,
                "reject rotated dynamic class");

        ftq_metal_moe_table *tbl_g = nullptr, *tbl_u = nullptr, *tbl_d = nullptr;
        MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &cls_gu, SLOTS, (__bridge void *)arena, &tbl_g) == FTQ_OK, "dyn tbl_g");
        MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &cls_gu, SLOTS, (__bridge void *)arena, &tbl_u) == FTQ_OK, "dyn tbl_u");
        MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &cls_dn, SLOTS, (__bridge void *)arena, &tbl_d) == FTQ_OK, "dyn tbl_d");
        MDCHECK(ftq_metal_moe_table_is_w8a8_eligible(tbl_g) == 1, "dyn 2.125 bpw w8a8 eligible");

        /* Reject class mismatch in update_slot */
        {
            std::vector<float> Wbad((size_t)R * C, 0.1f);
            auto ebad = ftq::encode_f32(Wbad.data(), R, C, FTQ_BPW_4_000, 0u, FTQ_QUALITY_FAST, &pool);
            auto tv_bad = ebad.view();
            uint64_t bsz = 0u;
            ftq_blob_size(&tv_bad, &bsz);
            std::vector<uint8_t> bbad(bsz);
            ftq_blob_write(&tv_bad, bbad.data(), bsz, &bsz);
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_g, 0u, bbad.data(), 0u, bsz) == FTQ_ERROR_UNSUPPORTED,
                    "reject rate mismatch in update_slot");
        }

        /* Encode BEFORE populating slots (mirrors Strata segmented arena pre-encoding) */
        std::vector<float> h_x((size_t)T * C);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.4f * std::cos((float)(i * 5u + 1u));
        std::vector<int32_t> h_ids = {0, 3, 2, 5, 1, 4, 3, 0}; /* [T, TOPK] */
        std::vector<float> h_probs = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};
        std::vector<float> h_res((size_t)T * C, 0.125f);
        /* Map logical experts: 0->slot0, 1->-1(miss), 2->slot1, 3->slot2, 4->-1(miss), 5->slot3 */
        std::vector<int32_t> h_e2s = {0, -1, 1, 2, -1, 3};

        id<MTLBuffer> bx = [dev newBufferWithBytes:h_x.data() length:h_x.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bids = [dev newBufferWithBytes:h_ids.data() length:h_ids.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bprobs = [dev newBufferWithBytes:h_probs.data() length:h_probs.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bres = [dev newBufferWithBytes:h_res.data() length:h_res.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> be2s = [dev newBufferWithBytes:h_e2s.data() length:h_e2s.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bh = [dev newBufferWithLength:(size_t)T * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:(size_t)T * C * sizeof(float) options:MTLResourceStorageModeShared];

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        ftq_moe_gemm_desc gd{};
        ftq_moe_gemm_desc_init(&gd);
        gd.flags = FTQ_GEMM_ALLOW_FP16 | FTQ_GEMM_ALLOW_W8A8;
        gd.n_tokens = T;
        gd.top_k = TOPK;
        gd.n_x_slots = 1u;
        gd.n_logical_experts = E;

        ftq_epilogue_desc ep{};
        ftq_epilogue_desc_init(&ep);
        ep.glu_op = FTQ_GLU_SWIGLU;

        MDCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                    ctx, tbl_u, tbl_g, (__bridge void *)cmd, &gd,
                    (__bridge void *)bids, 0u, (__bridge void *)be2s, 0u,
                    (__bridge void *)bx, 0u, nullptr, 0u, nullptr, 0u, &ep,
                    (__bridge void *)bh, 0u) == FTQ_OK,
                "encode dynamic dual-swiglu before populate");

        ftq_moe_gemm_desc dd = gd;
        dd.n_x_slots = TOPK;
        dd.flags = FTQ_GEMM_ALLOW_FP16;
        MDCHECK(ftq_metal_encode_moe_gemm_f32_weighted_reduce(
                    ctx, tbl_d, (__bridge void *)cmd, &dd,
                    (__bridge void *)bids, 0u, (__bridge void *)be2s, 0u,
                    (__bridge void *)bh, 0u, (__bridge void *)bprobs, 0u, 0u, 0u,
                    (__bridge void *)bres, 0u, 0u, (__bridge void *)by, 0u, 0u) == FTQ_OK,
                "encode dynamic weighted_reduce before populate");

        /* Populate slots concurrently from 2 threads after command buffer encoding (before commit) */
        const uint32_t slot_exp[4] = {0u, 2u, 3u, 5u};
        std::atomic<int> update_err{0};
        auto populate_pair = [&](uint32_t s_begin, uint32_t s_end) {
            uint8_t *ap = static_cast<uint8_t *>(arena.contents);
            for (uint32_t s = s_begin; s < s_end; ++s) {
                uint32_t e = slot_exp[s];
                size_t off_g = size_t(s) * size_t(slot_stride);
                size_t off_u = off_g + size_t(blob_b_gu);
                size_t off_d = off_u + size_t(blob_b_gu);
                std::memcpy(ap + off_g, blobs_g[e].data(), blob_b_gu);
                std::memcpy(ap + off_u, blobs_u[e].data(), blob_b_gu);
                std::memcpy(ap + off_d, blobs_d[e].data(), blob_b_d);
                if (ftq_metal_moe_table_update_slot(tbl_g, s, blobs_g[e].data(), off_g, blob_b_gu) != FTQ_OK) {
                    update_err.fetch_add(1, std::memory_order_relaxed);
                }
                if (ftq_metal_moe_table_update_slot(tbl_u, s, blobs_u[e].data(), off_u, blob_b_gu) != FTQ_OK) {
                    update_err.fetch_add(1, std::memory_order_relaxed);
                }
                if (ftq_metal_moe_table_update_slot(tbl_d, s, blobs_d[e].data(), off_d, blob_b_d) != FTQ_OK) {
                    update_err.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        std::thread t0(populate_pair, 0u, 2u);
        std::thread t1(populate_pair, 2u, 4u);
        t0.join();
        t1.join();
        MDCHECK(update_err.load() == 0, "concurrent update_slot succeeded");

        [cmd commit];
        [cmd waitUntilCompleted];
        MDCHECK(cmd.status == MTLCommandBufferStatusCompleted, "dynamic MoE cmd completed");

        /* CPU reference */
        const float *gpu_y = static_cast<const float *>(by.contents);
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> ref_row(h_res.begin() + (size_t)t * C, h_res.begin() + (size_t)(t + 1u) * C);
            for (uint32_t s = 0; s < TOPK; ++s) {
                int32_t eid = h_ids[(size_t)t * TOPK + s];
                if (h_e2s[eid] < 0) continue;
                std::vector<float> h_cpu(R), d_cpu(C);
                MDCHECK(ftq_gemm_f32_with_epilogue(&views_u[eid], &views_g[eid], 1u,
                                                   h_x.data() + (size_t)t * C, (ptrdiff_t)(C * sizeof(float)),
                                                   nullptr, nullptr, &ep, h_cpu.data(),
                                                   (ptrdiff_t)(R * sizeof(float)), nullptr) == FTQ_OK, "cpu ep");
                MDCHECK(ftq_gemm_f32(&views_d[eid], 1u, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)),
                                     d_cpu.data(), (ptrdiff_t)(C * sizeof(float)), nullptr) == FTQ_OK, "cpu dn");
                float p = h_probs[(size_t)t * TOPK + s];
                for (uint32_t c = 0; c < C; ++c) ref_row[c] += p * d_cpu[c];
            }
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double d = double(gpu_y[(size_t)t * C + c]) - double(ref_row[c]);
                err2 += d * d;
                norm2 += double(ref_row[c]) * double(ref_row[c]);
            }
            double rel = std::sqrt(err2 / (norm2 + 1e-30));
            MDCHECK(rel < 1e-2, "dynamic Metal MoE matches CPU reference");
        }

        /* Test slot eviction + replacement */
        MDCHECK(ftq_metal_moe_table_update_slot(tbl_g, 0u, nullptr, 0u, 0u) == FTQ_OK, "evict slot 0 g");
        MDCHECK(ftq_metal_moe_table_update_slot(tbl_u, 0u, nullptr, 0u, 0u) == FTQ_OK, "evict slot 0 u");
        MDCHECK(ftq_metal_moe_table_update_slot(tbl_d, 0u, nullptr, 0u, 0u) == FTQ_OK, "evict slot 0 d");
        /* Replace slot 0 with expert 1, and update e2s[1] = 0, e2s[0] = -1 */
        {
            uint8_t *ap = static_cast<uint8_t *>(arena.contents);
            std::memcpy(ap + 0u, blobs_g[1].data(), blob_b_gu);
            std::memcpy(ap + blob_b_gu, blobs_u[1].data(), blob_b_gu);
            std::memcpy(ap + 2u * blob_b_gu, blobs_d[1].data(), blob_b_d);
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_g, 0u, blobs_g[1].data(), 0u, blob_b_gu) == FTQ_OK, "refill slot 0 g");
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_u, 0u, blobs_u[1].data(), blob_b_gu, blob_b_gu) == FTQ_OK, "refill slot 0 u");
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_d, 0u, blobs_d[1].data(), 2u * blob_b_gu, blob_b_d) == FTQ_OK, "refill slot 0 d");
            auto *e2s_ptr = static_cast<int32_t *>(be2s.contents);
            e2s_ptr[0] = -1;
            e2s_ptr[1] = 0;
            h_e2s[0] = -1;
            h_e2s[1] = 0;
        }
        id<MTLCommandBuffer> cmd2 = [queue commandBuffer];
        MDCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                    ctx, tbl_u, tbl_g, (__bridge void *)cmd2, &gd,
                    (__bridge void *)bids, 0u, (__bridge void *)be2s, 0u,
                    (__bridge void *)bx, 0u, nullptr, 0u, nullptr, 0u, &ep,
                    (__bridge void *)bh, 0u) == FTQ_OK, "encode round 2 ep");
        MDCHECK(ftq_metal_encode_moe_gemm_f32_weighted_reduce(
                    ctx, tbl_d, (__bridge void *)cmd2, &dd,
                    (__bridge void *)bids, 0u, (__bridge void *)be2s, 0u,
                    (__bridge void *)bh, 0u, (__bridge void *)bprobs, 0u, 0u, 0u,
                    (__bridge void *)bres, 0u, 0u, (__bridge void *)by, 0u, 0u) == FTQ_OK, "encode round 2 red");
        [cmd2 commit];
        [cmd2 waitUntilCompleted];
        MDCHECK(cmd2.status == MTLCommandBufferStatusCompleted, "dynamic MoE cmd2 completed");
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> ref_row(h_res.begin() + (size_t)t * C, h_res.begin() + (size_t)(t + 1u) * C);
            for (uint32_t s = 0; s < TOPK; ++s) {
                int32_t eid = h_ids[(size_t)t * TOPK + s];
                if (h_e2s[eid] < 0) continue;
                std::vector<float> h_cpu(R), d_cpu(C);
                ftq_gemm_f32_with_epilogue(&views_u[eid], &views_g[eid], 1u,
                                           h_x.data() + (size_t)t * C, (ptrdiff_t)(C * sizeof(float)),
                                           nullptr, nullptr, &ep, h_cpu.data(),
                                           (ptrdiff_t)(R * sizeof(float)), nullptr);
                ftq_gemm_f32(&views_d[eid], 1u, h_cpu.data(), (ptrdiff_t)(R * sizeof(float)),
                             d_cpu.data(), (ptrdiff_t)(C * sizeof(float)), nullptr);
                float p = h_probs[(size_t)t * TOPK + s];
                for (uint32_t c = 0; c < C; ++c) ref_row[c] += p * d_cpu[c];
            }
            double err2 = 0.0, norm2 = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                double d = double(gpu_y[(size_t)t * C + c]) - double(ref_row[c]);
                err2 += d * d;
                norm2 += double(ref_row[c]) * double(ref_row[c]);
            }
            double rel = std::sqrt(err2 / (norm2 + 1e-30));
            MDCHECK(rel < 1e-2, "replaced dynamic Metal MoE matches CPU reference");
        }

        /* Reject corrupt scale in update_slot AND confirm previous slot remains intact */
        {
            const uint32_t guard_slot = 0u;
            ftq_blob_layout lay1{};
            MDCHECK(ftq_blob_parse_header_bounded(blobs_u[1].data(), blob_b_gu, &lay1) == FTQ_OK, "parse blob1");
            id<MTLBuffer> arena_corrupt = [dev newBufferWithLength:blob_b_gu options:MTLResourceStorageModeShared];
            ftq_metal_moe_table *tbl_chk = nullptr;
            MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &cls_gu, 1u, (__bridge void *)arena_corrupt, &tbl_chk) == FTQ_OK, "tbl_chk");
            std::memcpy(arena_corrupt.contents, blobs_u[0].data(), blob_b_gu);
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_chk, 0u, blobs_u[0].data(), 0u, blob_b_gu) == FTQ_OK, "init tbl_chk");
            std::vector<uint8_t> corrupt_blob = blobs_u[1];
            uint16_t neg_fp16 = 0xbc00u; /* -1.0 in FP16 */
            std::memcpy(corrupt_blob.data() + lay1.scales_offset, &neg_fp16, sizeof(neg_fp16));
            std::memcpy(arena_corrupt.contents, corrupt_blob.data(), blob_b_gu);
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_chk, 0u, corrupt_blob.data(), 0u, blob_b_gu) == FTQ_ERROR_CORRUPT,
                    "corrupt scale rejected");
            /* Restore arena contents to original blob 0 and verify slot 0 still computes valid GEMM without re-updating */
            std::memcpy(arena_corrupt.contents, blobs_u[0].data(), blob_b_gu);
            id<MTLBuffer> chk_id = [dev newBufferWithBytes:&guard_slot length:sizeof(int32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> chk_y = [dev newBufferWithLength:(size_t)R * sizeof(float) options:MTLResourceStorageModeShared];
            ftq_moe_gemm_desc cd{};
            ftq_moe_gemm_desc_init(&cd);
            cd.n_tokens = 1u; cd.top_k = 1u; cd.n_x_slots = 1u;
            id<MTLCommandBuffer> ccmd = [queue commandBuffer];
            MDCHECK(ftq_metal_encode_moe_gemm_f32(ctx, tbl_chk, (__bridge void *)ccmd, &cd,
                                                  (__bridge void *)chk_id, 0u, nullptr, 0u,
                                                  (__bridge void *)bx, 0u, (__bridge void *)chk_y, 0u) == FTQ_OK,
                    "slot still valid after corrupt update_slot");
            [ccmd commit]; [ccmd waitUntilCompleted];
            std::vector<float> ref0(R);
            MDCHECK(ftq_gemv_f32(&views_u[0], h_x.data(), ref0.data(), nullptr) == FTQ_OK, "cpu ref0");
            const float *got0 = static_cast<const float *>(chk_y.contents);
            for (uint32_t r = 0; r < R; ++r) {
                MDCHECK(std::fabs(got0[r] - ref0[r]) <= 1e-2f * (1.0f + std::fabs(ref0[r])), "unchanged slot after corrupt err");
            }
            ftq_metal_moe_table_destroy(tbl_chk);
        }

        /* One-sided eviction in dual-GLU (evict slot 0 on tbl_g only while tbl_u[0] stays valid):
         * verify both decode GEMV (T=4) and grouped prefill (T=20, ALLOW_FP16|ALLOW_W8A8),
         * plus default zeroing vs FTQ_MOE_SKIP_MISSING. */
        {
            MDCHECK(ftq_metal_moe_table_update_slot(tbl_g, 0u, nullptr, 0u, 0u) == FTQ_OK, "one-sided evict tbl_g slot 0");
            const uint32_t T_pre = 20u;
            std::vector<float> h_xp((size_t)T_pre * C);
            for (size_t i = 0; i < h_xp.size(); ++i) h_xp[i] = 0.3f * std::sin((float)(i * 7u + 3u));
            std::vector<int32_t> h_idp((size_t)T_pre * TOPK);
            for (uint32_t t = 0; t < T_pre; ++t) {
                h_idp[(size_t)t * TOPK] = (t % 2u == 0u) ? 1 : 3; /* expert 1 maps to slot 0 (one-sided evicted!) */
                h_idp[(size_t)t * TOPK + 1u] = 2;
            }
            id<MTLBuffer> bxp = [dev newBufferWithBytes:h_xp.data() length:h_xp.size() * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bidp = [dev newBufferWithBytes:h_idp.data() length:h_idp.size() * sizeof(int32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bhp_zero = [dev newBufferWithLength:(size_t)T_pre * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bhp_skip = [dev newBufferWithLength:(size_t)T_pre * TOPK * R * sizeof(float) options:MTLResourceStorageModeShared];
            auto fill_sent = [](id<MTLBuffer> b, size_t n, float v) {
                float *p = static_cast<float *>(b.contents);
                for (size_t i = 0; i < n; ++i) p[i] = v;
            };
            fill_sent(bh, (size_t)T * TOPK * R, 9.25f);
            fill_sent(bhp_zero, (size_t)T_pre * TOPK * R, 9.25f);
            fill_sent(bhp_skip, (size_t)T_pre * TOPK * R, 9.25f);

            ftq_moe_gemm_desc gp_zero = gd;
            gp_zero.n_tokens = T_pre;
            gp_zero.flags = FTQ_GEMM_ALLOW_FP16 | FTQ_GEMM_ALLOW_W8A8;
            ftq_moe_gemm_desc gp_skip = gp_zero;
            gp_skip.flags |= FTQ_MOE_SKIP_MISSING;

            id<MTLCommandBuffer> c3 = [queue commandBuffer];
            /* Decode GEMV T=4 */
            MDCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                        ctx, tbl_u, tbl_g, (__bridge void *)c3, &gd,
                        (__bridge void *)bids, 0u, (__bridge void *)be2s, 0u,
                        (__bridge void *)bx, 0u, nullptr, 0u, nullptr, 0u, &ep,
                        (__bridge void *)bh, 0u) == FTQ_OK, "decode one-sided evict");
            /* Grouped prefill T=20 default zero */
            MDCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                        ctx, tbl_u, tbl_g, (__bridge void *)c3, &gp_zero,
                        (__bridge void *)bidp, 0u, (__bridge void *)be2s, 0u,
                        (__bridge void *)bxp, 0u, nullptr, 0u, nullptr, 0u, &ep,
                        (__bridge void *)bhp_zero, 0u) == FTQ_OK, "grouped one-sided evict zero");
            /* Grouped prefill T=20 SKIP_MISSING */
            MDCHECK(ftq_metal_encode_moe_gemm_f32_with_epilogue(
                        ctx, tbl_u, tbl_g, (__bridge void *)c3, &gp_skip,
                        (__bridge void *)bidp, 0u, (__bridge void *)be2s, 0u,
                        (__bridge void *)bxp, 0u, nullptr, 0u, nullptr, 0u, &ep,
                        (__bridge void *)bhp_skip, 0u) == FTQ_OK, "grouped one-sided evict skip");
            [c3 commit]; [c3 waitUntilCompleted];
            MDCHECK(c3.status == MTLCommandBufferStatusCompleted, "one-sided evict cmd completed");

            const float *hd = static_cast<const float *>(bh.contents);
            const float *hz = static_cast<const float *>(bhp_zero.contents);
            const float *hs = static_cast<const float *>(bhp_skip.contents);
            /* Decode pair (t=2,s=1 -> expert 4 missing; t=2,s=0 -> expert 1 maps to one-sided slot 0) */
            for (uint32_t p = 0; p < T * TOPK; ++p) {
                if (h_ids[p] == 1) {
                    for (uint32_t r = 0; r < R; ++r) {
                        MDCHECK(hd[(size_t)p * R + r] == 0.0f, "decode zeroed one-sided missing");
                    }
                }
            }
            for (uint32_t t = 0; t < T_pre; ++t) {
                uint32_t p0 = t * TOPK;
                if (h_idp[p0] == 1) {
                    for (uint32_t r = 0; r < R; ++r) {
                        MDCHECK(hz[(size_t)p0 * R + r] == 0.0f, "grouped zeroed one-sided missing");
                        MDCHECK(hs[(size_t)p0 * R + r] == 9.25f, "grouped SKIP_MISSING untouched on one-sided");
                    }
                }
            }
        }

        /* Fine-bits rate (3.0 bpw -> custom fine_delta rewrite & FP16 rejection), 4.0 bpw, and FP32 scales */
        {
            const uint32_t R2 = 32u, C2 = 64u;
            struct DynSweep { uint16_t rate; uint8_t skind; float custom_fd; bool expect_fp16_reject; };
            const DynSweep sweeps[] = {
                {FTQ_BPW_3_000, FTQ_SCALE_FP16, 1.375f, false},
                {FTQ_BPW_3_000, FTQ_SCALE_FP16, 131072.0f, true},
                {FTQ_BPW_4_000, FTQ_SCALE_FP32, 0.0f, false},
            };
            std::vector<float> W((size_t)R2 * C2);
            for (size_t i = 0; i < W.size(); ++i) W[i] = 0.2f * std::sin((float)(i * 13u + 5u));
            std::vector<float> x2(C2);
            for (size_t i = 0; i < C2; ++i) x2[i] = 0.5f * std::cos((float)(i * 3u + 2u));
            id<MTLBuffer> bx2 = [dev newBufferWithBytes:x2.data() length:C2 * sizeof(float) options:MTLResourceStorageModeShared];
            id<MTLBuffer> by2 = [dev newBufferWithLength:R2 * sizeof(float) options:MTLResourceStorageModeShared];
            int32_t id0 = 0;
            id<MTLBuffer> bid0 = [dev newBufferWithBytes:&id0 length:sizeof(int32_t) options:MTLResourceStorageModeShared];

            for (const DynSweep &sw : sweeps) {
                auto ow = ftq::encode_f32(W.data(), R2, C2, sw.rate, 0u, FTQ_QUALITY_FAST, &pool,
                                          nullptr, FTQ_LUT_DEFAULT, sw.skind);
                auto tv = ow.view();
                uint64_t bsz = 0u;
                ftq_blob_size(&tv, &bsz);
                std::vector<uint8_t> bbuf(bsz);
                ftq_blob_write(&tv, bbuf.data(), bsz, &bsz);
                if (sw.custom_fd > 0.0f) {
                    uint32_t fd_bits = 0u;
                    std::memcpy(&fd_bits, &sw.custom_fd, sizeof(fd_bits));
                    std::memcpy(bbuf.data() + 32u, &fd_bits, sizeof(fd_bits));
                }
                ftq_tensor tv_check{};
                MDCHECK(ftq_blob_read_nocrc(bbuf.data(), bsz, &tv_check) == FTQ_OK, "sweep blob read");
                ftq_moe_class_desc cls2{};
                MDCHECK(ftq_moe_class_desc_from_header(bbuf.data(), &cls2) == FTQ_OK, "sweep cls2");
                id<MTLBuffer> a2 = [dev newBufferWithBytes:bbuf.data() length:bsz options:MTLResourceStorageModeShared];
                ftq_metal_moe_table *t2 = nullptr;
                MDCHECK(ftq_metal_moe_table_create_dynamic(ctx, &cls2, 1u, (__bridge void *)a2, &t2) == FTQ_OK, "sweep dyn tbl");
                ftq_status ust = ftq_metal_moe_table_update_slot(t2, 0u, bbuf.data(), 0u, bsz);
                if (sw.expect_fp16_reject) {
                    MDCHECK(ust == FTQ_ERROR_UNSUPPORTED, "reject FP16-unsafe fine_delta");
                    ftq_metal_moe_table_destroy(t2);
                    continue;
                }
                MDCHECK(ust == FTQ_OK, "sweep update_slot");
                ftq_moe_gemm_desc d2{};
                ftq_moe_gemm_desc_init(&d2);
                d2.n_tokens = 1u; d2.top_k = 1u; d2.n_x_slots = 1u;
                id<MTLCommandBuffer> c2 = [queue commandBuffer];
                MDCHECK(ftq_metal_encode_moe_gemm_f32(ctx, t2, (__bridge void *)c2, &d2,
                                                      (__bridge void *)bid0, 0u, nullptr, 0u,
                                                      (__bridge void *)bx2, 0u, (__bridge void *)by2, 0u) == FTQ_OK, "sweep gemm");
                [c2 commit]; [c2 waitUntilCompleted];
                std::vector<float> ref2(R2);
                MDCHECK(ftq_gemv_f32(&tv_check, x2.data(), ref2.data(), nullptr) == FTQ_OK, "sweep cpu ref");
                const float *got2 = static_cast<const float *>(by2.contents);
                for (uint32_t r = 0; r < R2; ++r) {
                    MDCHECK(std::fabs(got2[r] - ref2[r]) <= 1e-2f * (1.0f + std::fabs(ref2[r])), "sweep dyn parity");
                }
                ftq_metal_moe_table_destroy(t2);
            }
        }

        ftq_metal_moe_table_destroy(tbl_g);
        ftq_metal_moe_table_destroy(tbl_u);
        ftq_metal_moe_table_destroy(tbl_d);
        ftq_metal_destroy(ctx);
        std::printf("[PASS] Metal dynamic MoE table (pre-encode, concurrent update, evict/replace, SwiGLU + weighted_reduce) verified\n");
        return 0;
    }
}
