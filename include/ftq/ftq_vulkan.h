// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — Cross-Platform Vulkan Backend Public C11 API
 */
#ifndef FTQ_VULKAN_H
#define FTQ_VULKAN_H

#include "ftq.h"
#include <vulkan/vulkan_core.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_VULKAN_DLL)
#    define FTQ_VULKAN_API __declspec(dllexport)
#  elif defined(FTQ_USING_VULKAN_DLL)
#    define FTQ_VULKAN_API __declspec(dllimport)
#  else
#    define FTQ_VULKAN_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_VULKAN_API __attribute__((visibility("default")))
#  else
#    define FTQ_VULKAN_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FTQ_VULKAN_ABI_VERSION             1u
#define FTQ_VULKAN_EXTERNAL_DEFAULT        0u
#define FTQ_HAS_VULKAN_EPILOGUE            1u
#define FTQ_HAS_VULKAN_MOE_WEIGHTED_REDUCE 1u

#define FTQ_VULKAN_OP_FWHT                 0u
#define FTQ_VULKAN_OP_DECODE               1u
#define FTQ_VULKAN_OP_DEQUANT_I8           2u
#define FTQ_VULKAN_OP_GET_ROWS             3u
#define FTQ_VULKAN_OP_GEMV                 4u
#define FTQ_VULKAN_OP_GEMM                 5u
#define FTQ_VULKAN_OP_MOE_GEMM             6u

typedef struct ftq_vulkan_ctx       ftq_vulkan_ctx;
typedef struct ftq_vulkan_tensor    ftq_vulkan_tensor;
typedef struct ftq_vulkan_moe_table ftq_vulkan_moe_table;
typedef struct ftq_vulkan_encoder   ftq_vulkan_encoder;

/* Borrowed buffer slice passed to async encode APIs.
 * offset is the logical byte offset inside buffer; size is the accessible byte span starting at offset.
 * Note: buffer == VK_NULL_HANDLE denotes an absent optional buffer (must have offset == 0 && size == 0). */
typedef struct ftq_vulkan_buffer {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize size;
} ftq_vulkan_buffer;

static inline ftq_vulkan_buffer ftq_vulkan_buffer_make(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
    ftq_vulkan_buffer b;
    b.buffer = buffer;
    b.offset = offset;
    b.size = size;
    return b;
}

static inline ftq_vulkan_buffer ftq_vulkan_buffer_null(void) {
    ftq_vulkan_buffer b;
    b.buffer = VK_NULL_HANDLE;
    b.offset = 0;
    b.size = 0;
    return b;
}

/* Explicit Vulkan features enabled on the VkDevice (zero-initialize unused/reserved fields). */
typedef struct ftq_vulkan_features {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t shader_float16;
    uint32_t shader_int8;
    uint32_t storage_buffer_16bit;
    uint32_t storage_buffer_8bit;
    uint32_t subgroup_shuffle;
    uint32_t subgroup_arithmetic;
    uint32_t subgroup_size_control;
    uint32_t push_descriptor;
    uint32_t integer_dot_product;
    uint32_t cooperative_matrix;
    uint32_t vulkan_memory_model;
    uint32_t shader_int64;
    uint32_t reserved[4];
} ftq_vulkan_features;

static inline void ftq_vulkan_features_init(ftq_vulkan_features *f) {
    if (!f) return;
    uint8_t *p = (uint8_t *)f;
    for (size_t i = 0; i < sizeof(*f); ++i) p[i] = 0;
    f->struct_size = (uint32_t)sizeof(*f);
    f->abi_version = FTQ_VULKAN_ABI_VERSION;
}

/* External Vulkan device descriptor for zero-copy, zero-sync embedding (e.g. llama.cpp ggml-vulkan).
 * When created via ftq_vulkan_create_with_device(), FTQ never calls vkQueueSubmit, vkQueueWaitIdle,
 * or vkDeviceWaitIdle internally during async encode or tensor/table wrapping.
 * If compute_queue != VK_NULL_HANDLE and the caller invokes synchronous convenience APIs or
 * ftq_vulkan_tensor_create(), the caller must externally serialize any concurrent submissions on
 * compute_queue; command buffers passed to ftq_vulkan_encoder_begin() must belong to queue_family_index. */
typedef struct ftq_vulkan_external_device_desc {
    uint32_t                  struct_size;
    uint32_t                  abi_version;
    VkInstance                instance;
    VkPhysicalDevice          physical_device;
    VkDevice                  device;
    VkQueue                   compute_queue;      /* Optional (VK_NULL_HANDLE allowed for pure encoder mode) */
    uint32_t                  queue_family_index;
    uint32_t                  flags;              /* Must be FTQ_VULKAN_EXTERNAL_DEFAULT (0) */
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    PFN_vkGetDeviceProcAddr   get_device_proc_addr;
    ftq_vulkan_features       enabled_features;
} ftq_vulkan_external_device_desc;

static inline void ftq_vulkan_external_device_desc_init(ftq_vulkan_external_device_desc *d) {
    if (!d) return;
    uint8_t *p = (uint8_t *)d;
    for (size_t i = 0; i < sizeof(*d); ++i) p[i] = 0;
    d->struct_size = (uint32_t)sizeof(*d);
    d->abi_version = FTQ_VULKAN_ABI_VERSION;
    ftq_vulkan_features_init(&d->enabled_features);
}

typedef struct ftq_vulkan_device_info {
    uint32_t            struct_size;
    uint32_t            abi_version;
    char                device_name[256];
    uint8_t             device_uuid[16];
    uint32_t            vendor_id;
    uint32_t            device_id;
    uint32_t            api_version;
    uint32_t            driver_version;
    uint32_t            subgroup_size;
    uint32_t            max_compute_shared_memory_size;
    uint64_t            max_storage_buffer_range;
    uint64_t            min_storage_buffer_offset_alignment;
    uint32_t            max_push_constants_size;
    uint32_t            is_uma;
    uint32_t            is_external;
    ftq_vulkan_features active_features;
} ftq_vulkan_device_info;

static inline void ftq_vulkan_device_info_init(ftq_vulkan_device_info *info) {
    if (!info) return;
    uint8_t *p = (uint8_t *)info;
    for (size_t i = 0; i < sizeof(*info); ++i) p[i] = 0;
    info->struct_size = (uint32_t)sizeof(*info);
    info->abi_version = FTQ_VULKAN_ABI_VERSION;
}

/* ---------- Context Management ---------- */

/* Create a standalone Vulkan context.
 * device_index < 0 honors FTQ_VULKAN_DEVICE_UUID (32 hex chars, optional hyphens) or FTQ_VULKAN_DEVICE,
 * else prefers discrete GPUs before integrated GPUs. */
FTQ_VULKAN_API ftq_status  ftq_vulkan_create(int device_index, ftq_vulkan_ctx **out_ctx);
FTQ_VULKAN_API ftq_status  ftq_vulkan_create_by_uuid(const uint8_t device_uuid[16], ftq_vulkan_ctx **out_ctx);
FTQ_VULKAN_API ftq_status  ftq_vulkan_create_with_device(const ftq_vulkan_external_device_desc *desc,
                                                         ftq_vulkan_ctx **out_ctx);
/* Destroy ctx. Does NOT wait for GPU completion; all tensors, MoE tables, and encoders
 * created from ctx must be destroyed before calling ftq_vulkan_destroy(ctx). */
FTQ_VULKAN_API void        ftq_vulkan_destroy(ftq_vulkan_ctx *ctx);
FTQ_VULKAN_API const char *ftq_vulkan_device_name(const ftq_vulkan_ctx *ctx);
FTQ_VULKAN_API ftq_status  ftq_vulkan_get_device_info(const ftq_vulkan_ctx *ctx,
                                                      ftq_vulkan_device_info *out_info);

/* ---------- Async Encoder & Scratch Lifecycle ---------- */

/* Create/destroy an encoder holding per-recording descriptor arena and scratch allocations.
 * An encoder records into one caller VkCommandBuffer between begin() and end(), and keeps
 * temporary descriptors/scratch alive until retire() is called after ALL GPU work recorded
 * since the previous retire() has completed execution.
 * Async encode calls emit barriers between their own internal stages, but callers are
 * responsible for barriers before the first / between successive encode calls.
 * When set_scratch() is called, scratch.offset must be aligned to max(min_align, 16), and
 * repeated set_scratch() calls in the same recording must not alias active prior slices. */
FTQ_VULKAN_API ftq_status ftq_vulkan_encoder_create(ftq_vulkan_ctx *ctx, ftq_vulkan_encoder **out_enc);
FTQ_VULKAN_API void       ftq_vulkan_encoder_destroy(ftq_vulkan_encoder *enc);
FTQ_VULKAN_API ftq_status ftq_vulkan_encoder_begin(ftq_vulkan_encoder *enc, VkCommandBuffer cmd_buf);
FTQ_VULKAN_API ftq_status ftq_vulkan_encoder_set_scratch(ftq_vulkan_encoder *enc, ftq_vulkan_buffer scratch);
FTQ_VULKAN_API ftq_status ftq_vulkan_encoder_end(ftq_vulkan_encoder *enc);
FTQ_VULKAN_API ftq_status ftq_vulkan_encoder_retire(ftq_vulkan_encoder *enc);

/* Query upper-bound scratch workspace bytes & alignment for async encode calls.
 * Note: FTQ_VULKAN_OP_MOE_GEMM returns FTQ_ERROR_UNSUPPORTED; use ftq_vulkan_moe_workspace_size(). */
FTQ_VULKAN_API ftq_status ftq_vulkan_workspace_size(const ftq_vulkan_ctx *ctx, uint32_t op,
                                                    const ftq_vulkan_tensor *w, uint32_t batch,
                                                    uint32_t flags, size_t *out_bytes, size_t *out_align);
FTQ_VULKAN_API ftq_status ftq_vulkan_moe_workspace_size(const ftq_vulkan_ctx *ctx,
                                                        const ftq_vulkan_moe_table *tbl,
                                                        const ftq_moe_gemm_desc *desc,
                                                        size_t *out_bytes, size_t *out_align);

/* ---------- Tensor & MoE Table Management ---------- */

/* Upload a host ftq_tensor to Vulkan GPU memory (standalone contexts or external contexts with compute_queue). */
FTQ_VULKAN_API ftq_status ftq_vulkan_tensor_create(ftq_vulkan_ctx *ctx, const ftq_tensor *host_tensor,
                                                   ftq_vulkan_tensor **out_tensor);

/* Zero-copy wrap of a VkBuffer slice containing a serialized .ftq blob.
 * Parses hdr64 only (no device readback, no full-blob CRC32). Caller must keep blob_buf.buffer alive
 * and immutable until all GPU work referencing the tensor finishes and tensor_destroy() is called. */
FTQ_VULKAN_API ftq_status ftq_vulkan_tensor_from_blob_buffer(ftq_vulkan_ctx *ctx, const uint8_t hdr64[64],
                                                             ftq_vulkan_buffer blob_buf,
                                                             ftq_vulkan_tensor **out_tensor);
FTQ_VULKAN_API void       ftq_vulkan_tensor_destroy(ftq_vulkan_tensor *tensor);
FTQ_VULKAN_API int        ftq_vulkan_tensor_is_w8a8_eligible(const ftq_vulkan_tensor *w);

/* Immutable MoE table borrowing n_slots .ftq blobs inside one caller VkBuffer slice.
 * host_headers64: n_slots * 64 consecutive header bytes on host.
 * blob_stride_bytes == 0: sequential tight blobs; > 0: >= 64, 8B-aligned fixed stride.
 * Note: on external contexts with n_slots > 1, shared_rot_in/out conservatively report 0
 * because table creation never submits GPU work on external contexts. */
FTQ_VULKAN_API ftq_status ftq_vulkan_moe_table_from_blob_buffer(ftq_vulkan_ctx *ctx,
                                                                uint32_t n_slots,
                                                                const uint8_t *host_headers64,
                                                                ftq_vulkan_buffer blob_buf,
                                                                uint64_t blob_stride_bytes,
                                                                ftq_vulkan_moe_table **out_table);
FTQ_VULKAN_API void       ftq_vulkan_moe_table_destroy(ftq_vulkan_moe_table *tbl);
FTQ_VULKAN_API int        ftq_vulkan_moe_table_is_w8a8_eligible(const ftq_vulkan_moe_table *tbl);
FTQ_VULKAN_API int        ftq_vulkan_moe_table_has_shared_rot_in(const ftq_vulkan_moe_table *tbl);
FTQ_VULKAN_API int        ftq_vulkan_moe_table_has_shared_rot_out(const ftq_vulkan_moe_table *tbl);

/* ---------- Async Encode APIs (record into enc's bound VkCommandBuffer) ---------- */

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_fwht128_batch_f32(ftq_vulkan_encoder *enc,
                                                              ftq_vulkan_buffer data,
                                                              uint32_t batch, uint32_t padded_width,
                                                              ftq_vulkan_buffer signs, int pre_sign);
FTQ_VULKAN_API ftq_status ftq_vulkan_encode_fwht128_batch_f16(ftq_vulkan_encoder *enc,
                                                              ftq_vulkan_buffer data,
                                                              uint32_t batch, uint32_t padded_width,
                                                              ftq_vulkan_buffer signs, int pre_sign);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_decode_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                       ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes,
                                                       uint32_t decode_flags);
FTQ_VULKAN_API ftq_status ftq_vulkan_encode_decode_f16(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                       ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes,
                                                       uint32_t decode_flags);
FTQ_VULKAN_API ftq_status ftq_vulkan_encode_dequant_i8(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                       ftq_vulkan_buffer dst_q8, ptrdiff_t dst_row_stride_bytes,
                                                       ftq_vulkan_buffer dst_scales, uint32_t decode_flags);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_get_rows_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                         ftq_vulkan_buffer row_ids, uint32_t n_rows,
                                                         ftq_vulkan_buffer dst, ptrdiff_t dst_row_stride_bytes);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemv_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     ftq_vulkan_buffer x, ftq_vulkan_buffer y);
FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemv_f16(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     ftq_vulkan_buffer x, ftq_vulkan_buffer y);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemm_f32(ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w,
                                                     uint32_t batch,
                                                     ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
                                                     ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
                                                     uint32_t gemm_flags);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_gemm_f32_with_epilogue(
    ftq_vulkan_encoder *enc, const ftq_vulkan_tensor *w, const ftq_vulkan_tensor *w_gate,
    uint32_t batch,
    ftq_vulkan_buffer x, ptrdiff_t x_row_stride_bytes,
    ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue_desc *epilogue,
    ftq_vulkan_buffer y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer y);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl, const ftq_vulkan_moe_table *tbl_gate,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer bias, ftq_vulkan_buffer gate_bias,
    const ftq_epilogue_desc *epilogue,
    ftq_vulkan_buffer y);

FTQ_VULKAN_API ftq_status ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
    ftq_vulkan_encoder *enc, const ftq_vulkan_moe_table *tbl,
    const ftq_moe_gemm_desc *desc,
    ftq_vulkan_buffer ids, ftq_vulkan_buffer expert_to_slot,
    ftq_vulkan_buffer x, ftq_vulkan_buffer probs,
    uint64_t probs_slot_stride_bytes, uint64_t probs_token_stride_bytes,
    ftq_vulkan_buffer residual, uint64_t residual_row_stride_bytes,
    ftq_vulkan_buffer y, uint64_t y_row_stride_bytes);

/* ---------- Standalone Synchronous Convenience APIs ---------- */

FTQ_VULKAN_API ftq_status ftq_vulkan_gemv_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              const float *x, float *y);
FTQ_VULKAN_API ftq_status ftq_vulkan_gemv_f16(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              const uint16_t *x, uint16_t *y);
FTQ_VULKAN_API ftq_status ftq_vulkan_gemm_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                              uint32_t batch,
                                              const float *x, ptrdiff_t x_row_stride_bytes,
                                              float *y, ptrdiff_t y_row_stride_bytes,
                                              uint32_t gemm_flags);
FTQ_VULKAN_API ftq_status ftq_vulkan_decode_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                                float *dst, uint32_t decode_flags);
FTQ_VULKAN_API ftq_status ftq_vulkan_decode_f16(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                                uint16_t *dst, uint32_t decode_flags);
FTQ_VULKAN_API ftq_status ftq_vulkan_dequant_i8(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                                int8_t *dst_q8, float *dst_row_scales);
FTQ_VULKAN_API ftq_status ftq_vulkan_get_rows_f32(ftq_vulkan_ctx *ctx, const ftq_vulkan_tensor *w,
                                                  const int32_t *row_ids, uint32_t n_rows,
                                                  float *dst, ptrdiff_t dst_row_stride_bytes);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_VULKAN_H */
