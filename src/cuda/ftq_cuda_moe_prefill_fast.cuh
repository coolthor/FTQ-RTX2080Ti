// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#ifndef FTQ_CUDA_MOE_PREFILL_FAST_CUH
#define FTQ_CUDA_MOE_PREFILL_FAST_CUH

/*
 * Fast grouped MoE Prefill kernels (W8A8 INT8 MMA and FP16 MMA) with:
 *   - register-only fine-bit decode (no shared-memory fine tables),
 *   - cp.async double-buffered, 16B-aligned, bank-conflict-free activation tiles,
 *   - optional fused packed gate/up + GLU epilogue (halves output traffic, no separate GLU kernel).
 *
 * These launchers consume an ALREADY PLANNED and ALREADY PREPARED grouped Prefill state, i.e. the
 * scratch produced by the existing grouped planner (sorted pair ids, per-bucket tile descriptors)
 * and activation preparation kernels (INT8 rows + scales for bucket 0, FP16 rows + scales for
 * bucket 1). Bucket 0 = W8A8 MMA, bucket 1 = FP16 MMA, bucket 2 = F32 SIMT.
 *
 * Only the launcher prototypes and plain-old-data argument structs live here; every device helper is
 * private to ftq_cuda_moe_prefill_fast.cu, so including this header next to
 * `using namespace ftq_cuda_internal;` introduces no name clashes.
 */

#include "ftq_cuda_internal.cuh"

#include <cstddef>
#include <cstdint>

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility push(hidden)
#endif

namespace ftq_cuda_internal {

/* Shared tile descriptor {slot, pair_begin, count, pad} used by both planner and fast kernels. */
struct MoePrefillFastTile {
    uint32_t slot;
    uint32_t pair_begin;
    uint32_t count;
    uint32_t pad;
};
static_assert(sizeof(MoePrefillFastTile) == 16u, "MoePrefillFastTile must stay 16 bytes");
static_assert(offsetof(MoePrefillFastTile, slot) == 0u && offsetof(MoePrefillFastTile, pair_begin) == 4u &&
              offsetof(MoePrefillFastTile, count) == 8u && offsetof(MoePrefillFastTile, pad) == 12u,
              "MoePrefillFastTile field offsets must match the grouped planner descriptor");

/* Single-warp INT32 accumulator safety bound: floor(INT32_MAX / (127 * 127)) & ~31 = 133120. */
static constexpr unsigned kMaxMoEW8A8KPad32 = 133120u;

/* Device-side grouped plan (all pointers are device pointers written by the planner). */
struct MoePrefillFastPlan {
    const MoePrefillFastTile *d_tiles;   /* bucket-major tile descriptors */
    const uint32_t *d_bucket_begin;      /* [3] first tile index of each bucket */
    const uint32_t *d_bucket_count;      /* [3] tile count of each bucket */
    const uint32_t *d_num_valid;         /* [1] number of routed (valid) pairs; required iff !skip_missing */
    const uint32_t *d_pair_ids;          /* sorted pair ids (pair = token * top_k + k) */
    uint32_t max_tiles;                  /* host upper bound on tiles in any bucket (grid.x) */
    uint32_t mma_tile_m;                 /* planner MMA tile height: <= 32 selects M_TILE 32, else 64 */
    uint32_t n_pairs;                    /* n_tokens * top_k */
    uint32_t top_k;
    uint32_t n_x_slots;
    bool x_is_sorted;                    /* true when activations were rotated into per-pair sorted rows */
    bool want_w8a8;                      /* bucket 0 may be populated */
    bool need_f16_mma;                   /* bucket 1 may be populated */
    bool need_simt;                      /* bucket 2 may be populated (packed GLU path then refuses) */
};

/* Prepared activations (same buffers the existing grouped kernels consume). */
struct MoePrefillFastActs {
    const int8_t *d_qx;                  /* bucket 0: INT8 rows, row stride k_pad32 bytes */
    unsigned k_pad32;                    /* pad32(pc_max) */
    const float *d_xsc;                  /* bucket 0: per-row INT8 scales (same row index as d_qx) */
    const uint16_t *d_x16;               /* bucket 1: FP16 rows */
    unsigned x16_stride;                 /* bucket 1: row stride in halves (cols, or pc_max when sorted) */
    const float *d_f16_sc;               /* bucket 1: per (token, x_slot) FP16 row scales, may be NULL */
};

/* Packed gate/up GLU epilogue for an MoE table whose rows are [gate; up] (or [up; gate] if swapped). */
struct MoePrefillFastGlu {
    uint32_t glu_op;                     /* FTQ_GLU_* (must not be FTQ_GLU_NONE) */
    float glu_alpha;
    float glu_limit;
    bool packed_swapped;                 /* FTQ_EPILOGUE_PACKED_SWAPPED */
    uint32_t bias_kind;                  /* up / primary branch: FTQ_BIAS_NONE, _BCAST or _EXPERT */
    const float *d_bias;
    ptrdiff_t bias_row_s;                /* elements; EXPERT stride between experts */
    uint32_t gate_bias_kind;             /* gate branch: FTQ_BIAS_NONE, _BCAST or _EXPERT */
    const float *d_gate_bias;
    ptrdiff_t gate_bias_row_s;
    const int32_t *d_ids;                /* raw routing ids [n_tokens, top_k] (EXPERT bias + missing-slot zeroing) */
    ptrdiff_t ids_slot_s;                /* elements */
    ptrdiff_t ids_tok_s;                 /* elements */
    const int32_t *d_expert_to_slot;     /* optional logical expert -> slot map */
    uint32_t n_logical_experts;
    float *d_y;                          /* [n_tokens, top_k, rows / 2] with element strides below */
    ptrdiff_t y_slot_s;
    ptrdiff_t y_tok_s;
    bool skip_missing;                   /* FTQ_MOE_SKIP_MISSING; when false unrouted pairs are zeroed */
};

/*
 * Plain grouped W8A8 Prefill (bucket 0). Drop-in replacement for the existing grouped W8A8 launcher:
 * identical arguments and output contract (writes d_y_rot rows when d_y_rot != NULL, else d_y).
 * Dispatches every FTQ_RATE20_CASES rate statically, plus (0, 0) and (0, -1) dynamic fallbacks.
 */
ftq_status launch_moe_grouped_w8a8_fast(
    const ::ftq_cuda_moe_table *tbl, uint32_t mma_tile_m, dim3 g_tiles,
    const MoePrefillFastTile *d_tiles, const uint32_t *d_bucket_begin, const uint32_t *d_bucket_count,
    const uint32_t *d_pair_ids, uint32_t top_k, uint32_t n_x_slots, bool x_is_sorted,
    const int8_t *d_qx, unsigned k_pad32, const float *d_xsc,
    float *d_y_rot, float *d_y, ptrdiff_t y_slot_stride, ptrdiff_t y_token_stride, cudaStream_t stream);

/*
 * Host-only eligibility predicate for the fused packed GLU Prefill path. Call it BEFORE planning and
 * activation preparation to decide whether to take the fused route. Requirements:
 *   glu_op != NONE, sm >= 8.0, !tbl->has_rot_out, tbl->rows % 32 == 0 (out_rows % 16 == 0),
 *   bias kinds in {NONE, BCAST, EXPERT}, want_w8a8 && !need_f16_mma && !need_simt
 *   (FP16 high-BPW / SIMT buckets fall through to the unfused route).
 */
bool moe_packed_glu_prefill_supported(
    const ::ftq_cuda_moe_table *tbl, bool want_w8a8, bool need_f16_mma, bool need_simt,
    uint32_t glu_op, uint32_t bias_kind, uint32_t gate_bias_kind);

/*
 * Fused packed gate/up + GLU grouped Prefill (W8A8 bucket 0). Launches the W8A8 kernel, then zeroes
 * unrouted pairs when !skip_missing. Reads only prepared scratch (never d_x), so x/y overlap is safe.
 * Sets *handled = false and enqueues NOTHING when the call is not eligible (the caller must then run
 * the unfused route); sets *handled = true once work has been enqueued.
 */
ftq_status launch_moe_grouped_packed_glu_prefill(
    const ::ftq_cuda_moe_table *tbl, const MoePrefillFastPlan &plan, const MoePrefillFastActs &acts,
    const MoePrefillFastGlu &glu, bool *handled, cudaStream_t stream);

/*
 * Plans, prepares and launches the fused packed gate/up + GLU Prefill through the same grouped planner and
 * activation preparation as the plain MoE GEMM (implemented in ftq_cuda_moe_gemm.cu). glu carries the routing
 * ids, output pointer and element strides already validated by the caller; x/y overlap is allowed. Sets
 * *handled = false and enqueues nothing when the fused route is not eligible.
 */
ftq_status try_launch_moe_prefill_packed_glu(
    ftq_cuda_ctx *ctx, const ::ftq_cuda_moe_table *tbl, uint32_t n_tokens, uint32_t top_k, uint32_t n_x_slots,
    const float *d_x, ptrdiff_t x_slot_s, ptrdiff_t x_tok_s, uint32_t gemm_flags,
    const MoePrefillFastGlu &glu, cudaStream_t stream, bool *handled);

} // namespace ftq_cuda_internal

#if !defined(_WIN32) && !defined(__CYGWIN__)
#  pragma GCC visibility pop
#endif

#endif /* FTQ_CUDA_MOE_PREFILL_FAST_CUH */
