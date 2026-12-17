// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

/*
 * FTQ — WebGPU Backend Public C11 API (portable webgpu.h: wgpu-native / Dawn / Web)
 */
#ifndef FTQ_WEBGPU_H
#define FTQ_WEBGPU_H

#include "ftq.h"
#include <webgpu/webgpu.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(FTQ_BUILDING_WEBGPU_DLL)
#    define FTQ_WEBGPU_API __declspec(dllexport)
#  elif defined(FTQ_USING_WEBGPU_DLL)
#    define FTQ_WEBGPU_API __declspec(dllimport)
#  else
#    define FTQ_WEBGPU_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define FTQ_WEBGPU_API __attribute__((visibility("default")))
#  else
#    define FTQ_WEBGPU_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ftq_webgpu_ctx    ftq_webgpu_ctx;
typedef struct ftq_webgpu_tensor ftq_webgpu_tensor;

/* Backend filter values for ftq_webgpu_adapter_desc.backend */
#define FTQ_WEBGPU_BACKEND_ANY     0u
#define FTQ_WEBGPU_BACKEND_METAL   1u
#define FTQ_WEBGPU_BACKEND_VULKAN  2u
#define FTQ_WEBGPU_BACKEND_D3D12   3u

/* Selection mask bits for ftq_webgpu_adapter_desc.flags */
#define FTQ_WEBGPU_SEL_BACKEND        (1u << 0)
#define FTQ_WEBGPU_SEL_VENDOR         (1u << 1)
#define FTQ_WEBGPU_SEL_DEVICE         (1u << 2)
#define FTQ_WEBGPU_SEL_NAME           (1u << 3)
#define FTQ_WEBGPU_SEL_INDEX          (1u << 4)
#define FTQ_WEBGPU_SEL_REQUIRE_UNIQUE (1u << 5)

/* Enabled device feature bitmask returned by ftq_webgpu_features() */
#define FTQ_WEBGPU_FEAT_SHADER_F16      (1u << 0)
#define FTQ_WEBGPU_FEAT_SUBGROUPS       (1u << 1)
#define FTQ_WEBGPU_FEAT_TIMESTAMP_QUERY (1u << 2)

/* Adapter selection descriptor (fixed POD layout; zero-tail verified). */
typedef struct ftq_webgpu_adapter_desc {
    uint32_t    struct_size;    /* Must equal sizeof(ftq_webgpu_adapter_desc) (or >=, zero-tail) */
    uint32_t    flags;          /* Bitmask of FTQ_WEBGPU_SEL_* */
    uint32_t    backend;        /* FTQ_WEBGPU_BACKEND_* when FTQ_WEBGPU_SEL_BACKEND is set */
    uint32_t    vendor_id;      /* PCI vendor ID when FTQ_WEBGPU_SEL_VENDOR is set (e.g. 0x10de) */
    uint32_t    device_id;      /* PCI device ID when FTQ_WEBGPU_SEL_DEVICE is set */
    uint32_t    adapter_index;  /* Adapter index in filtered/enumerated list when SEL_INDEX is set */
    uint64_t    reserved;       /* Must be 0 */
    const char *name_substring; /* Case-sensitive substring match on adapter device/name when SEL_NAME is set */
} ftq_webgpu_adapter_desc;

#if defined(__cplusplus)
static_assert(sizeof(ftq_webgpu_adapter_desc) == 32u + sizeof(const char *) ||
              sizeof(ftq_webgpu_adapter_desc) == ((32u + sizeof(const char *) + 7u) & ~7u),
              "ftq_webgpu_adapter_desc layout mismatch");
static_assert(offsetof(ftq_webgpu_adapter_desc, name_substring) == 32u,
              "ftq_webgpu_adapter_desc field offset mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ftq_webgpu_adapter_desc) == 32u + sizeof(const char *) ||
               sizeof(ftq_webgpu_adapter_desc) == ((32u + sizeof(const char *) + 7u) & ~7u),
               "ftq_webgpu_adapter_desc layout mismatch");
_Static_assert(offsetof(ftq_webgpu_adapter_desc, name_substring) == 32u,
               "ftq_webgpu_adapter_desc field offset mismatch");
#endif

static inline void ftq_webgpu_adapter_desc_init(ftq_webgpu_adapter_desc *desc) {
    if (!desc) return;
    desc->struct_size = (uint32_t)sizeof(ftq_webgpu_adapter_desc);
    desc->flags = 0u;
    desc->backend = FTQ_WEBGPU_BACKEND_ANY;
    desc->vendor_id = 0u;
    desc->device_id = 0u;
    desc->adapter_index = 0u;
    desc->reserved = 0u;
    desc->name_substring = NULL;
}

/* Create a WebGPU context using the default preferred hardware GPU adapter
 * (or FTQ_WEBGPU_ADAPTER env substring override if set). */
FTQ_WEBGPU_API ftq_status  ftq_webgpu_create(ftq_webgpu_ctx **out_ctx);
/* Create a WebGPU context on a specific adapter matching `desc`. */
FTQ_WEBGPU_API ftq_status  ftq_webgpu_create_selected(const ftq_webgpu_adapter_desc *desc,
                                                      ftq_webgpu_ctx **out_ctx);
/* Create a WebGPU context wrapping caller-owned instance, device, and optional queue
 * (if queue is NULL, obtains wgpuDeviceGetQueue(device)). Retains handles until destroy. */
FTQ_WEBGPU_API ftq_status  ftq_webgpu_create_with_device(WGPUInstance instance,
                                                         WGPUDevice device,
                                                         WGPUQueue queue,
                                                         ftq_webgpu_ctx **out_ctx);
FTQ_WEBGPU_API void        ftq_webgpu_destroy(ftq_webgpu_ctx *ctx);
FTQ_WEBGPU_API const char *ftq_webgpu_device_name(const ftq_webgpu_ctx *ctx);
FTQ_WEBGPU_API WGPUDevice  ftq_webgpu_device(const ftq_webgpu_ctx *ctx);
FTQ_WEBGPU_API WGPUQueue   ftq_webgpu_queue(const ftq_webgpu_ctx *ctx);
FTQ_WEBGPU_API uint32_t    ftq_webgpu_features(const ftq_webgpu_ctx *ctx);

/* Upload a validated host ftq_tensor to WebGPU storage buffers. */
FTQ_WEBGPU_API ftq_status  ftq_webgpu_tensor_create(ftq_webgpu_ctx *ctx,
                                                    const ftq_tensor *host_tensor,
                                                    ftq_webgpu_tensor **out_tensor);
FTQ_WEBGPU_API void        ftq_webgpu_tensor_destroy(ftq_webgpu_tensor *tensor);

/* ---------- Async Command-Encoder APIs ----------
 * Caller provides a valid WGPUCommandEncoder with NO active compute pass; FTQ opens/ends
 * internal compute passes as needed and does NOT call wgpuCommandEncoderFinish or submit.
 * All WGPUBuffer arguments must include Storage usage (and CopySrc/CopyDst as appropriate)
 * and satisfy 4-byte offset alignment (2-byte aligned for F16 I/O buffers when offset > 0). */

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_decode_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_decode_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes,
    uint32_t decode_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_fwht128_batch_f32(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder encoder,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_fwht128_batch_f16(
    ftq_webgpu_ctx *ctx, WGPUCommandEncoder encoder,
    WGPUBuffer buf_data, size_t off_data,
    uint32_t batch, uint32_t padded_width,
    WGPUBuffer buf_signs, size_t off_signs, int pre_sign);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_get_rows_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    WGPUBuffer buf_row_ids, size_t off_row_ids, uint32_t n_rows,
    WGPUBuffer buf_dst, size_t off_dst, ptrdiff_t dst_row_stride_bytes);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_gemv_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    WGPUBuffer buf_x, size_t off_x,
    WGPUBuffer buf_y, size_t off_y);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_gemv_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    WGPUBuffer buf_x, size_t off_x,
    WGPUBuffer buf_y, size_t off_y);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_gemm_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, WGPUCommandEncoder encoder,
    uint32_t batch,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_encode_gemm_f32_with_epilogue(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const ftq_webgpu_tensor *w_gate,
    WGPUCommandEncoder encoder, uint32_t batch,
    WGPUBuffer buf_x, size_t off_x, ptrdiff_t x_row_stride_bytes,
    WGPUBuffer buf_bias, size_t off_bias,
    WGPUBuffer buf_gate_bias, size_t off_gate_bias,
    const ftq_epilogue_desc *epilogue,
    WGPUBuffer buf_y, size_t off_y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

/* ---------- Synchronous Host Convenience APIs ---------- */

FTQ_WEBGPU_API ftq_status ftq_webgpu_decode_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w,
    float *dst, ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_decode_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w,
    uint16_t *dst, ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_fwht128_batch_f32(
    ftq_webgpu_ctx *ctx, float *data, uint32_t batch, uint32_t padded_width,
    const uint8_t *packed_signs, int pre_sign);

FTQ_WEBGPU_API ftq_status ftq_webgpu_fwht128_batch_f16(
    ftq_webgpu_ctx *ctx, uint16_t *data, uint32_t batch, uint32_t padded_width,
    const uint8_t *packed_signs, int pre_sign);

FTQ_WEBGPU_API ftq_status ftq_webgpu_get_rows_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w,
    const int32_t *row_ids, uint32_t n_rows,
    float *dst, ptrdiff_t dst_row_stride_bytes);

FTQ_WEBGPU_API ftq_status ftq_webgpu_gemv_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w,
    const float *x, float *y);

FTQ_WEBGPU_API ftq_status ftq_webgpu_gemv_f16(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w,
    const uint16_t *x, uint16_t *y);

FTQ_WEBGPU_API ftq_status ftq_webgpu_gemm_f32(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    float *y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

FTQ_WEBGPU_API ftq_status ftq_webgpu_gemm_f32_with_epilogue(
    ftq_webgpu_ctx *ctx, const ftq_webgpu_tensor *w, const ftq_webgpu_tensor *w_gate,
    uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    const void *bias, const void *gate_bias,
    const ftq_epilogue_desc *epilogue,
    float *y, ptrdiff_t y_row_stride_bytes,
    uint32_t gemm_flags);

#ifdef __cplusplus
}
#endif

#endif /* FTQ_WEBGPU_H */
