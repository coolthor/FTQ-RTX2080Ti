// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Apple Metal Backend Public C API
 */
#ifndef FTQ_METAL_H
#define FTQ_METAL_H

#include "ftq.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ftq_metal_ctx       ftq_metal_ctx;
typedef struct ftq_metal_tensor    ftq_metal_tensor;
typedef struct ftq_metal_moe_table ftq_metal_moe_table;

/* Create a Metal execution context on the default system GPU device. */
FTQ_API ftq_status ftq_metal_create(ftq_metal_ctx **out_ctx);
/* Create a Metal execution context bound to a caller-owned id<MTLDevice> (retained until destroy). */
FTQ_API ftq_status ftq_metal_create_with_device(void *mtl_device, ftq_metal_ctx **out_ctx);
FTQ_API void       ftq_metal_destroy(ftq_metal_ctx *ctx);
FTQ_API const char *ftq_metal_device_name(const ftq_metal_ctx *ctx);
/* Borrow the underlying id<MTLDevice> (as void*) owned by ctx. */
FTQ_API void       *ftq_metal_device(const ftq_metal_ctx *ctx);

/* Upload a host ftq_tensor into Metal GPU buffers (copies into MTLStorageModeShared buffers). */
FTQ_API ftq_status ftq_metal_tensor_create(ftq_metal_ctx *ctx, const ftq_tensor *host_tensor,
                                           ftq_metal_tensor **out_tensor);

/* Zero-copy wrap of a caller-owned shared MTLBuffer containing a serialized .ftq blob
 * (payload and rotation signs are borrowed with zero copy; retains mtl_buf until destroy).
 * Note: Parses hdr64 and section metadata only; does NOT recompute full-blob CRC32.
 * Use ftq_blob_read() on host if full-blob CRC32 integrity verification is required. */
FTQ_API ftq_status ftq_metal_tensor_from_blob_buffer(ftq_metal_ctx *ctx, const uint8_t hdr64[64],
                                                     void *mtl_buf, size_t byte_offset,
                                                     uint64_t blob_bytes,
                                                     ftq_metal_tensor **out_tensor);

FTQ_API void       ftq_metal_tensor_destroy(ftq_metal_tensor *tensor);

/* Returns 1 if `w` uses an INT8 LUT with all tile rows strictly INT8-grid-eligible
 * (and verified overflow-free when built with FTQ_VERIFY_I8_OVERFLOW=ON),
 * eligible for Metal 4 INT8 matmul2d (W8A8), or 0 otherwise. */
FTQ_API int        ftq_metal_tensor_is_w8a8_eligible(const ftq_metal_tensor *w);

/* Execute m=1 fused GEMV: y[rows] = W * x[cols] (true FP32 accumulation on GPU).
 * Includes FWHT-128 rotation on x/y automatically when tensor flags specify rotation. */
FTQ_API ftq_status ftq_metal_gemv_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                      const float *x, float *y);

/* Execute m=1 fused GEMV with FP16 host I/O and overflow-safe FP32 tile accumulation. */
FTQ_API ftq_status ftq_metal_gemv_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                      const uint16_t *x, uint16_t *y);

/* Async command-buffer encoding APIs (do NOT commit or wait; caller owns mtl_cmd_buf).
 * Contract: mtl_cmd_buf must retain buffer references (standard [queue commandBuffer], NOT
 * commandBufferWithUnretainedReferences) because rotated/fallback paths allocate temporary scratch.
 *   - ftq_metal_set_encoder: Bind a caller-owned compute encoder to mtl_cmd_buf (or NULL to clear).
 *     When bound, async encode APIs dispatch into that encoder without calling endEncoding, using
 *     memoryBarrierWithResources between internal stages whenever is_concurrent != 0.
 *   - ftq_metal_encode_gemv_f16: FP16 [cols] -> FP16 [rows] in caller MTLBuffers (validates bounds,
 *     alignment, device match, and overlap including offset 0; handles rotation automatically).
 *   - ftq_metal_encode_gemv_f32: FP32 [cols] -> FP32 [rows] in caller MTLBuffers (overflow-safe true
 *     FP32 accumulation without FP16 I/O staging/clamping; handles rotation automatically).
 *   - ftq_metal_encode_dequant_i8: INT8 [out_rows, out_cols] + FP32 scales [out_rows] into MTLBuffers.
 *   - ftq_metal_encode_decode_f16: FP16 [out_rows, out_cols] into MTLBuffer. */
FTQ_API ftq_status ftq_metal_set_encoder(ftq_metal_ctx *ctx, void *mtl_cmd_buf,
                                         void *mtl_compute_encoder, uint32_t is_concurrent);
FTQ_API ftq_status ftq_metal_encode_gemv_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                             void *mtl_cmd_buf,
                                             void *mtl_buf_x, size_t off_x,
                                             void *mtl_buf_y, size_t off_y);
FTQ_API ftq_status ftq_metal_encode_gemv_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                             void *mtl_cmd_buf,
                                             void *mtl_buf_x, size_t off_x,
                                             void *mtl_buf_y, size_t off_y);
/* Direct-F32 dense GEMM on caller MTLBuffers (overflow-safe true FP32 accumulation by default).
 * FTQ_GEMM_ALLOW_W8A8 runs Metal 4 INT8 matmul2d (int8_t x int8_t -> int32_t) on M5 / Apple10+ Metal 4
 * devices when weights are W8A8-eligible and padded_cols <= 133120, and gracefully falls back to
 * FP16 (if FTQ_GEMM_ALLOW_FP16 is set and FP16-safe) or F32 on M1-M4 or ineligible weights.
 * Rejects FTQ_MOE_SKIP_MISSING, FTQ_GEMM_STRICT_INT8, and unknown bits with FTQ_ERROR_UNSUPPORTED.
 * Byte row strides == 0 default to tight cols*4 / rows*4; non-zero must be 4B-aligned. */
FTQ_API ftq_status ftq_metal_encode_gemm_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                             void *mtl_cmd_buf, uint32_t batch,
                                             void *mtl_buf_x, size_t off_x,
                                             ptrdiff_t x_row_stride_bytes,
                                             void *mtl_buf_y, size_t off_y,
                                             ptrdiff_t y_row_stride_bytes,
                                             uint32_t gemm_flags);
/* Batched dense GEMM with optional fused bias/residual add and dual/packed GLU epilogue.
 * Contract mirrors ftq_gemm_f32_with_epilogue / ftq_epilogue_desc (64B POD): epilogue == NULL delegates to
 * ftq_metal_encode_gemm_f32 (w_gate / bias / gate_bias buffers must then be NULL). Bias buffers are
 * float32 MTLBuffers (NULL with offset 0 when the matching kind is FTQ_BIAS_NONE); FTQ_BIAS_FULL may
 * alias y for an exact in-place residual or external up (same buffer/offset/stride,
 * FTQ_GLU_NONE or FTQ_EPILOGUE_EXT_UP). */
FTQ_API ftq_status ftq_metal_encode_gemm_f32_with_epilogue(
    ftq_metal_ctx *ctx, const ftq_metal_tensor *w, const ftq_metal_tensor *w_gate,
    void *mtl_cmd_buf, uint32_t batch,
    void *mtl_buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    void *mtl_buf_bias, size_t off_bias,
    void *mtl_buf_gate_bias, size_t off_gate_bias,
    const ftq_epilogue_desc *epilogue,
    void *mtl_buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);
FTQ_API ftq_status ftq_metal_encode_dequant_i8(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                               void *mtl_cmd_buf,
                                               void *mtl_buf_q8, size_t off_q8,
                                               ptrdiff_t dst_row_stride_bytes,
                                               void *mtl_buf_scales, size_t off_scales,
                                               uint32_t decode_flags);
FTQ_API ftq_status ftq_metal_encode_decode_f16(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                               void *mtl_cmd_buf,
                                               void *mtl_buf_f16, size_t off_f16,
                                               ptrdiff_t dst_row_stride_bytes,
                                               uint32_t decode_flags);
/* Device-side row gather: decodes logical rows mtl_buf_row_ids[0..n_rows-1] into mtl_buf_dst[n_rows, cols] (F32).
 * Supports FTQ_FLAG_ROW_TILE (1x128) and non-ROT_OUT_128 16x16 tensors.
 * Out-of-range row IDs (< 0 or >= rows) zero-fill the corresponding output row cleanly; rejects buffer overlaps. */
FTQ_API ftq_status ftq_metal_encode_get_rows_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                                 void *mtl_cmd_buf,
                                                 void *mtl_buf_row_ids, size_t off_row_ids,
                                                 uint32_t n_rows,
                                                 void *mtl_buf_dst, size_t off_dst,
                                                 ptrdiff_t dst_row_stride_bytes);

/* Async batched in-place FWHT-128 over [batch, padded_width] in caller MTLBuffers (does NOT commit/wait).
 * padded_width must be a non-zero multiple of 128. mtl_buf_signs may be NULL (omits sign flip);
 * otherwise it must hold at least padded_width / 8 bytes at off_signs and not overlap data. */
FTQ_API ftq_status ftq_metal_encode_fwht128_batch_f32(ftq_metal_ctx *ctx, void *mtl_cmd_buf,
                                                      void *mtl_buf_data, size_t off_data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      void *mtl_buf_signs, size_t off_signs,
                                                      int pre_sign);
FTQ_API ftq_status ftq_metal_encode_fwht128_batch_f16(ftq_metal_ctx *ctx, void *mtl_cmd_buf,
                                                      void *mtl_buf_data, size_t off_data,
                                                      uint32_t batch, uint32_t padded_width,
                                                      void *mtl_buf_signs, size_t off_signs,
                                                      int pre_sign);

/* Execute Metal decode of all tiles into FP32: logical [rows, cols], or [padded_rows, padded_cols]
 * when FTQ_DECODE_PADDED is set (must be combined with FTQ_DECODE_KEEP_ROTATED). */
FTQ_API ftq_status ftq_metal_decode_f32(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                        float *dst, uint32_t decode_flags);

/* Execute Metal dequantize to host INT8 [rows, cols] + FP32 row scales [rows] (stored domain).
 * Eligible INT8-grid rows keep stored_row_scale / 64 (overflowing rows fall back to per-row
 * absmax requantization when built with FTQ_VERIFY_I8_OVERFLOW=ON; with OFF, eligible grid
 * tile-rows clamp coarse+fine codes to [-127, 127] without scanning); off-grid tile-rows
 * always fall back to per-row absmax requantization. */
FTQ_API ftq_status ftq_metal_dequant_i8(ftq_metal_ctx *ctx, const ftq_metal_tensor *w,
                                        int8_t *dst_q8, float *dst_row_scales);

/* ---------- Mixture-of-Experts (MoE) ---------- */

/* Immutable MoE table borrowing n_slots .ftq blobs inside one caller shared MTLBuffer.
 * host_headers64: n_slots * 64 consecutive header bytes on host (one FTQ1 header per slot).
 *   - blob_stride_bytes > 0: >= 64, 8B-aligned; blob e starts at base_byte_offset + e * blob_stride_bytes.
 *   - blob_stride_bytes == 0: blobs are tightly packed sequentially using each header's exact serialized length.
 * All experts must share identical logical (rows, cols); rate, LUT kind, var-rate, and rotation flags may vary per slot.
 * Retains mtl_buf until destroy; copies small per-slot metadata (scales, row_meta, custom LUTs) into Metal buffers. */
FTQ_API ftq_status ftq_metal_moe_table_from_blob_buffer(
    ftq_metal_ctx *ctx,
    uint32_t n_slots,
    const uint8_t *host_headers64,
    void *mtl_buf,
    size_t base_byte_offset,
    uint64_t blob_stride_bytes,
    ftq_metal_moe_table **out_table);

#define FTQ_HAS_METAL_MOE_DYNAMIC 1u

/* Create a mutable MoE table with `max_slots` initially invalid slots backed by one caller-owned
 * shared MTLBuffer (retained until destroy). Every slot populated later must match `weight_class`
 * (v1 requires unrotated, static-rate, built-in-LUT classes so pipelines and fixed-stride per-slot
 * metadata pools are allocated and specialized once upfront). Callers may encode command buffers
 * before slots are populated (e.g. segmented SSD streaming arenas). */
FTQ_API ftq_status ftq_metal_moe_table_create_dynamic(
    ftq_metal_ctx *ctx,
    const ftq_moe_class_desc *weight_class,
    uint32_t max_slots,
    void *mtl_buf,
    ftq_metal_moe_table **out_table);

/* Populate or replace a single slot in a dynamic MoE table from a .ftq blob at `byte_offset` inside
 * the backing MTLBuffer (pass hdr64 == NULL to invalidate/evict the slot).
 * Validates header, format class, and all row scales before modifying slot metadata, so a non-OK
 * return leaves the previous slot state untouched. Thread-safe across disjoint slot indices; GPU-visibility
 * synchronization rests on the caller (no in-flight GPU work may read `slot` during the update). */
FTQ_API ftq_status ftq_metal_moe_table_update_slot(
    ftq_metal_moe_table *tbl,
    uint32_t slot,
    const uint8_t hdr64[64],
    size_t byte_offset,
    uint64_t max_blob_bytes);

FTQ_API void ftq_metal_moe_table_destroy(ftq_metal_moe_table *tbl);

/* Returns 1 if every valid slot in `tbl` is W8A8-eligible (INT8 LUT with all tile rows strictly
 * INT8-grid-eligible, and verified overflow-free when built with FTQ_VERIFY_I8_OVERFLOW=ON),
 * or 0 otherwise. */
FTQ_API int ftq_metal_moe_table_is_w8a8_eligible(const ftq_metal_moe_table *tbl);

/* Intra-layer shared hidden-side rotation introspection (returns 1 iff all n_slots share identical packed signs). */
FTQ_API int        ftq_metal_moe_table_has_shared_rot_in(const ftq_metal_moe_table *tbl);
FTQ_API int        ftq_metal_moe_table_has_shared_rot_out(const ftq_metal_moe_table *tbl);
FTQ_API ftq_status ftq_metal_moe_table_shared_signs_in(const ftq_metal_moe_table *tbl,
                                                       void **out_mtl_buf, size_t *out_byte_offset);
FTQ_API ftq_status ftq_metal_moe_table_shared_signs_out(const ftq_metal_moe_table *tbl,
                                                        void **out_mtl_buf, size_t *out_byte_offset);

/* Routing-driven MoE GEMM with zero host sync after table construction and direct F32 I/O in caller MTLBuffers.
 * Contract mirrors ftq_cuda_moe_gemm_f32_device and ftq_moe_gemm_desc (72B POD, byte strides, 0 = tight).
 * Accepts FTQ_MOE_SKIP_MISSING, FTQ_GEMM_ALLOW_FP16, and FTQ_GEMM_ALLOW_W8A8 (runs Metal 4 INT8 matmul2d
 * on M5 / Apple10+ Metal 4 devices when all slots are W8A8-eligible and pc_max <= 133120, falling back to
 * FP16 if FTQ_GEMM_ALLOW_FP16 is set and FP16-safe, else F32 on M1-M4 or ineligible tables);
 * rejects FTQ_GEMM_STRICT_INT8 and unknown bits with FTQ_ERROR_UNSUPPORTED.
 * mtl_buf_expert_to_slot must be NULL (with off_expert_to_slot == 0) iff desc->n_logical_experts == 0. */
FTQ_API ftq_status ftq_metal_encode_moe_gemm_f32(
    ftq_metal_ctx *ctx,
    const ftq_metal_moe_table *tbl,
    void *mtl_cmd_buf,
    const ftq_moe_gemm_desc *desc,
    void *mtl_buf_ids, size_t off_ids,
    void *mtl_buf_expert_to_slot, size_t off_expert_to_slot,
    void *mtl_buf_x, size_t off_x,
    void *mtl_buf_y, size_t off_y);

/* Routed MoE GEMM with optional fused bias/residual add and dual/packed GLU epilogue.
 * Contract mirrors ftq_cuda_moe_gemm_f32_device_with_epilogue: y[t, s, out_rows]; FTQ_BIAS_EXPERT is indexed by the
 * raw d_ids[t, s] value; missing pairs are zeroed (or left untouched with FTQ_MOE_SKIP_MISSING).
 * tbl_gate (dual GLU) must match tbl in rows, cols and slot count. */
FTQ_API ftq_status ftq_metal_encode_moe_gemm_f32_with_epilogue(
    ftq_metal_ctx *ctx, const ftq_metal_moe_table *tbl, const ftq_metal_moe_table *tbl_gate,
    void *mtl_cmd_buf, const ftq_moe_gemm_desc *desc,
    void *mtl_buf_ids, size_t off_ids,
    void *mtl_buf_expert_to_slot, size_t off_expert_to_slot,
    void *mtl_buf_x, size_t off_x,
    void *mtl_buf_bias, size_t off_bias,
    void *mtl_buf_gate_bias, size_t off_gate_bias,
    const ftq_epilogue_desc *epilogue,
    void *mtl_buf_y, size_t off_y);

#define FTQ_HAS_MOE_WEIGHTED_REDUCE 1

/* Routed MoE GEMM with fused per-slot FP32 weighting, top-k reduction across slots, and optional FP32 residual add:
 *   y[t, o] = (mtl_buf_residual ? residual[t, o] : 0) + sum_{s=0..top_k-1} probs[t, s] * (W_{id[t,s]} * x[t, sx])[o]
 * Output layout is [n_tokens, rows] FP32 (y_row_stride_bytes == 0 means tight rows * 4B).
 * probs layout is [n_tokens, top_k] FP32 (0 strides mean tight: slot=4B, token=top_k*slot).
 * Optional residual layout is [n_tokens, rows] FP32 (mtl_buf_residual == NULL disables residual add; off/stride must be 0).
 * Missing experts (id < 0 or unmapped slot) contribute 0.0f.
 * The output has no slot axis. Both desc y strides must be zero and FTQ_MOE_SKIP_MISSING is unsupported.
 * Requires unrotated, uniform fixed rate and LUT size, with a half2 LUT pool <= 65536 bytes.
 * For fine_bits 2, 3, 5 or 6 all experts must share a single built-in LUT.
 * Unsupported table layouts return FTQ_ERROR_UNSUPPORTED. */
FTQ_API ftq_status ftq_metal_encode_moe_gemm_f32_weighted_reduce(
    ftq_metal_ctx *ctx,
    const ftq_metal_moe_table *tbl,
    void *mtl_cmd_buf,
    const ftq_moe_gemm_desc *desc,
    void *mtl_buf_ids, size_t off_ids,
    void *mtl_buf_expert_to_slot, size_t off_expert_to_slot,
    void *mtl_buf_x, size_t off_x,
    void *mtl_buf_probs, size_t off_probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    void *mtl_buf_residual, size_t off_residual, uint64_t residual_row_stride_bytes,
    void *mtl_buf_y, size_t off_y, uint64_t y_row_stride_bytes);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_METAL_H */
