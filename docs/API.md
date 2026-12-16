# FTQ Public API Reference

## 1. C11 Core API ([include/ftq/ftq.h](../include/ftq/ftq.h))

### Introspection & Format Helpers
- `uint32_t ftq_abi_version(void)` — Returns `FTQ_ABI_VERSION` (`1`).
- `const char *ftq_version_string(void)` — Returns `"1.0.0"`.
- `uint32_t ftq_cpu_features(void)` — Bitmask of active runtime CPU ISAs (`FTQ_CPU_SCALAR`, `FTQ_CPU_NEON`, `FTQ_CPU_AVX2`, `FTQ_CPU_AVX512`).
- `ftq_status ftq_rate_info(uint16_t rate_q3, ftq_rate_spec *out_spec)` — Decomposes any `rate_q3 ∈ [8, 64]` (`1.000..8.000 bpw` @ `0.125` step) into `(nc, fine_bits, coarse_words, fine_words, tile_bytes, default_delta)`.
- `void ftq_format_init(ftq_format *fmt, uint32_t rows, uint32_t cols, uint16_t rate_q3)`
- `void ftq_encode_opts_init(ftq_encode_opts *opts)`
- `ftq_status ftq_encode_sizes(const ftq_format *fmt, const uint16_t *row_rates_q3, ftq_buffer_sizes *out_sizes)` — A NULL schedule uses the nominal rate for every tile row, matching the encoder. Supply the actual schedule for exact variable-rate sizes.
- `ftq_encode_sizes_upper_bound(fmt, out_sizes)` — Header-only allocation helper. For an unknown variable-rate schedule, reserves payload capacity at 8 bpw for every tile row. Static sizes are unchanged.
- `ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt, const ftq_encode_opts *opts, uint32_t n_workers, size_t *out_bytes, size_t *out_align)`
- `size_t ftq_lut_byte_size(uint8_t lut_kind)` — Returns `2048` (`FTQ_LUT_INT8_1024`, default `< 5.500 bpw`), `1024` (`FTQ_LUT_INT8_512`), `4096` (`FTQ_LUT_FP16_1024`, default `>= 5.500 bpw`), or `2048` (`FTQ_LUT_FP16_512`). Callers passing a custom INT8 LUT at `rate_q3 >= 44` after `ftq_format_init` must set `fmt.lut_kind` explicitly (`ftq_format_init` selects default from `rate_q3`, including `FTQ_FLAG_VAR_RATE` tensors via base `fmt.rate_q3`).
- `const void *ftq_builtin_lut_resolve(uint8_t lut_kind, uint16_t lut_id, uint16_t lut_version)` — Resolves a versioned built-in codebook pointer (e.g., `FTQ_LUT_ID_GAUSS_FIB`, `FTQ_LUT_VER_V1`); `ftq_tensor.lut` is always non-NULL in memory.

### Scale and fine-step refinement

The native encoder and both Python encoders default to **32 passes**. Set
`ftq_encode_opts.refine_iters` in C/C++, `EncodeOptions.refine_iters` in Rust,
or pass `refine_iters=2` to `ftq.encode` or `ftq.encode_torch` to reproduce
the former two-pass setting. Zero selects the current default. More passes
increase offline encoding time. The wire format and decoder are unchanged.

### Budgeted adaptive closure (CPU encoder)

Set `opts.quality = ftq_quality_adaptive(6)` before querying workspace and encoding.
C++ callers can pass the same value as the quality argument. Rust exposes
`sys::ftq_quality_adaptive(6)`. Presets `FTQ_QUALITY_ADAPTIVE_6` and
`FTQ_QUALITY_ADAPTIVE_32` select the same budgets. In Python use
`ftq.encode(weights, bpw=2, closure_budget=6)` with the default EXACT quality.
This option applies to the native CPU encoder only. The separate
`encode_torch` implementation does not use the CPU closure budget.

Budget zero selects unchanged EXACT. Values 2 through 32 cap extra passes per
tile after scale and fine-step refinement. Other budgets are invalid. One
reverse pass and one bounded forward pass are mandatory for nontrivial
searches. Every additional subset or fixed-state retry consumes one pass.
The encoder can stop early when the lower bounds cannot improve the best
closed cost. Workspace grows by 256 KiB per worker. The payload format,
decoder, and existing quality values are unchanged.

The solver searches the normalized, importance-weighted objective with pair
costs rounded down to multiples of 2^-40. Extreme costs outside its integer
range retain the EXACT path. A candidate must also improve the scaled,
weighted reconstruction error for this tile in the stored domain. With
rotations this includes transformed padding. With LDLQ the target includes
local error feedback, so this check does not guarantee a lower end-to-end
loss. Exhausting the budget provides no global optimality guarantee.

### Encode / Decode / Inference / Serialization
- `ftq_status ftq_encode_f32(const ftq_format *fmt, const ftq_encode_opts *opts, const float *src, ptrdiff_t src_row_stride_bytes, ftq_encode_out *out, const ftq_exec *exec)`
- `ftq_status ftq_decode_f32(const ftq_tensor *tensor, uint32_t tile_row_begin, uint32_t tile_row_end, float *dst, ptrdiff_t dst_row_stride_bytes, uint32_t decode_flags, const ftq_exec *exec)`
- `ftq_status ftq_decode_f16(...)` — Decodes directly to IEEE binary16 (`uint16_t`).
- `ftq_status ftq_get_rows_f32(const ftq_tensor *tensor, const int32_t *row_ids, uint32_t n_rows, float *dst, ptrdiff_t dst_row_stride_bytes, const ftq_exec *exec)` / `ftq_get_rows_f16(...)` — Gather-decodes arbitrary `row_ids` into dense rows for both `FTQ_FLAG_ROW_TILE` (`1×128`) and standard `16×16` tensors.
- `ftq_status ftq_dequant_i8(const ftq_tensor *tensor, uint32_t tile_row_begin, uint32_t tile_row_end, int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes, float *dst_row_scales, uint32_t decode_flags, const ftq_exec *exec)` — Materializes stored-domain `int8_t` codes + FP32 `dst_row_scales` (`FTQ_DECODE_DEFAULT` for logical `[rows, cols]`, or `FTQ_DECODE_PADDED` for full `[padded_rows, padded_cols]` rotated prefill GEMM). Grid rows use `stored_row_scale / 64` and saturate to `[-127, 127]` by default. With `FTQ_VERIFY_I8_OVERFLOW=ON`, overflowing rows use `absmax / 127`. Off-grid rows use that fallback in both builds.
- `ftq_status ftq_gemv_f32(const ftq_tensor *tensor, const float *x, float *y, const ftq_exec *exec)`
- `ftq_status ftq_gemm_f32(const ftq_tensor *tensor, uint32_t batch, const float *x, ptrdiff_t x_row_stride_bytes, float *y, ptrdiff_t y_row_stride_bytes, const ftq_exec *exec)`
- `void ftq_fwht128_f32(float *data, size_t n_blocks, const uint8_t *packed_signs, int pre_sign)`
- `ftq_status ftq_tensor_from_sections(const ftq_format *fmt, const ftq_section_spans *spans, ftq_tensor *out_tensor)` — Length-checked zero-copy view constructor for Safetensors / GGUF / custom loaders.
- `ftq_status ftq_blob_parse_header(const uint8_t hdr64[64], uint64_t blob_bytes, ftq_blob_layout *out_layout)` — Header-only offset parser enabling zero-copy GPU wrapping of device-resident `.ftq` blobs.
- `ftq_status ftq_blob_size / ftq_blob_write / ftq_blob_read(...)`

- `ftq_gemm_f32_with_epilogue` and the corresponding GPU dense epilogues support `FTQ_EPILOGUE_EXT_UP`. The matrix computes the gate. Pass the external up values as `bias` (BCAST or FULL), leave both gate pointers NULL, select a GLU, and disable packing. FULL can alias the output at exactly the same offset and stride.

Importance values must be finite. Diagonal weights and the diagonal of an LDLQ Hessian must be nonnegative. The native and Torch encoders normalize the vector by a common power of two before substituting `1e-6` for exactly zero entries. Positive entries retain their normalized value down to the smallest normal FP32 value, which also serves as the lower bound on underflow. Unrotated padding has zero weight.

### Caller-Owned Execution Context (`ftq_exec`)
- Pass `exec = NULL` for single-threaded execution with automatic scratch allocation.
- Pass a caller-owned `ws` buffer (sized via `ftq_workspace_size`) + `pfor` callback (or built-in `ftq_pool_create` / `ftq_pool_parallel_for`).

---

## 2. Apple Metal Backend ([include/ftq/ftq_metal.h](../include/ftq/ftq_metal.h))
- `ftq_metal_create` / `ftq_metal_create_with_device` (bind caller `id<MTLDevice>`) / `ftq_metal_destroy` / `ftq_metal_device_name` / `ftq_metal_device`
- `ftq_metal_tensor_create` / `ftq_metal_tensor_from_blob_buffer` (zero-copy `MTLBuffer` borrow) / `ftq_metal_tensor_destroy`
- `ftq_metal_gemv_f32` — True FP32-accumulated GPU GEMV with on-GPU warp-shuffle FWHT-128.
- `ftq_metal_gemv_f16` — Overflow-safe FP32-accumulated `S=16` (512 threads/TG, 32 K-streams) FP16 host GEMV.
- `ftq_metal_encode_gemv_f16` / `ftq_metal_encode_dequant_i8` / `ftq_metal_encode_decode_f16` / `ftq_metal_encode_fwht128_batch_f32` / `ftq_metal_encode_fwht128_batch_f16` — Asynchronous encoding onto a caller-owned `MTLCommandBuffer` (no forced wait).
- `ftq_metal_decode_f32` / `ftq_metal_dequant_i8` (logical `[rows, cols]`).
- `ftq_metal_encode_get_rows_f32(...)` — Gather-decodes arbitrary `row_ids` into `MTLBuffer` rows (`ROW_TILE` and standard `16×16` non-`ROT_OUT_128`).
- **MoE Shared Hidden-Side Rotation**: `ftq_metal_moe_table_has_shared_rot_in/out` and `ftq_metal_moe_table_shared_signs_in/out` detect/expose byte-identical expert rotation masks across an MoE table; `ftq_metal_moe_gemm*` and fused MoE epilogue automatically run a single unique FWHT-128 per token/expert input when `shared_rot_in` is active, and `FTQ_MOE_KEEP_ROT_OUT` skips per-expert post-FWHT when `shared_rot_out` holds so callers can apply a single post-combine FWHT.

---

## 3. NVIDIA CUDA Backend ([include/ftq/ftq_cuda.h](../include/ftq/ftq_cuda.h))
- `ftq_cuda_create` / `ftq_cuda_destroy` / `ftq_cuda_device_name`
- `ftq_cuda_tensor_create` / `ftq_cuda_tensor_from_device_ptrs` / `ftq_cuda_tensor_from_device_blob` (zero-copy external GPU memory borrow) / `ftq_cuda_tensor_destroy`
- `ftq_cuda_gemv_f16_device` — Zero-copy device-pointer FP16 GEMV with FP32 accumulation on caller `cudaStream_t` (`WARPS=8`, `sm_80/86/89/120`).
- `ftq_cuda_dequant_i8_device` / `ftq_cuda_decode_f16_device` — Async device-side FP16 decode (`FTQ_DECODE_DEFAULT` vs `FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED`) and W8A8 INT8 materialization on caller `cudaStream_t` with zero D2H copy.
- `ftq_cuda_fwht128_batch_f32_device` / `ftq_cuda_fwht128_batch_f16_device` — Batched device FWHT-128 reusing feature signs across rows.
- `ftq_cuda_quantize_x_i8_device` / `ftq_cuda_gemm_i8_device` — Per-token symmetric INT8 activation quantization (`FTQ_ACT_DTYPE_FP32=0x100u` / `FTQ_ACT_DTYPE_FP16=0x101u`, non-FTZ IEEE binary64 reduction & unnormalized FWHT-128 for `ROT_IN`) and pre-quantized INT8 GEMM (`ftq_act_i8_desc`, `ftq_act_i8_desc_init`, `FTQ_GEMM_STRICT_INT8`, zero-copy strided W8A8 & binary64 epilogue/ROT_OUT).
- `ftq_cuda_gemv_f32` / `ftq_cuda_decode_f32` / `ftq_cuda_dequant_i8`.
- `ftq_cuda_get_rows_f32_device(...)` — Device gather-decode for `FTQ_FLAG_ROW_TILE` (`1×128`) and standard `16×16` non-`ROT_OUT_128` tables on caller `cudaStream_t`.
- **MoE Shared Hidden-Side Rotation**: `ftq_cuda_moe_table_has_shared_rot_in/out`, `ftq_cuda_moe_table_shared_signs_in/out`, `FTQ_MOE_KEEP_ROT_OUT`, and single-FWHT fast paths in MoE decode/grouped prefill kernels.

---

### Weighted MoE reduction

The Metal and CUDA `*_moe_gemm_f32_weighted_reduce` APIs write one row per token. Set both descriptor output strides to zero and use the separate output row stride. Missing slots contribute zero, so an all-missing token receives the residual or zero. `FTQ_MOE_SKIP_MISSING` returns `FTQ_ERROR_UNSUPPORTED`.

Both require unrotated experts at one fixed rate. CUDA also requires at most 65,535 tokens, FP16 MMA eligibility and the same device half2 LUT pointer across experts. Metal requires uniform LUT size, a half2 LUT pool of at most 65,536 bytes and, for 2, 3, 5 or 6 fine bits, a single built-in LUT. On `FTQ_ERROR_UNSUPPORTED`, use per-slot MoE output and reduce separately with missing slots zeroed.

## 4. Python & Rust Bindings
- **Python (`bindings/python/ftq`)**: `ftq.encode(W, bpw=..., row_tile=..., lut_kind=..., custom_lut=...)`, `ftq.encode_torch(W_torch, bpw=..., row_tile=..., custom_lut=...)` (optional `torch>=2.10` extra; PyTorch + Triton CUDA / MPS GPU encoder supporting FP32/BF16/FP16/FP8/MXFP4/NVFP4), `t.decode()`, `t.get_rows(row_ids, dtype="f32"|"f16")`, `t.gemv(x)`, `t.dequant_i8(padded=...)`, `ftq.SafetensorsWriter` (including `shared_signs_in`, `shared_signs_out`, `rotation_group` deduplication) / `ftq.FtqBlobWriter` / unified `ftq.open_reader(path)`, and reference `ftq.nn.FTQLinear`. Automatically releases the Python GIL during C calls.
  - `FTQLinear` checkpoints retain the original FTQ blob and optional bias. Legacy INT8-only checkpoints require the matching padded layout and rotation flags. A single CPU input uses native GEMV. Batch and GPU calls decode the logical matrix to FP32 and cache it by default (4 bytes per logical weight). Pass `cache_decoded=False` to release that matrix after each call. The cache is excluded from checkpoints.
  - FP4 inputs require one scale per packed block, with matching leading dimensions. The block size is 32 for MXFP4 and 16 for NVFP4. `blob_size_for_format` requires integer dimensions in the positive uint32 range.
- **Rust (`bindings/rust/ftq` & `ftq-sys`)**: `OwnedTensor::encode_f32(...)`, `OwnedTensor::to_blob()` (`Vec<u64>`, 8-byte aligned), `TensorView::from_blob_u64(...)`, `view.decode_f32(...)`, `view.decode_f16(...)`, `view.dequant_i8(decode_flags)`, `view.gemv_f32(...)`.
