// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq_internal.hpp"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64))
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace ftq_internal {

/* ---------- Bit-Exact Scalar Reference Tile Decoder ---------- */
void decode_tile_f32_scalar(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb,
                            float fine_delta, const PairLutF32 &lut,
                            const float row_scales[16], float *dst, ptrdiff_t dst_stride_floats,
                            uint32_t valid_rows, uint32_t valid_cols) {
    const uint32_t coarse_words_n = nc >> 1;
    uint32_t cw[32];
    for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = load_le32(tile_bytes + 4u * w);

    const uint8_t *fine_base = tile_bytes + 4u * coarse_words_n;
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;

    for (uint32_t r = 0; r < valid_rows; r++) {
        const float sc = row_scales[r];
        uint8_t u[16];
        if (fb) ftq_unpack_fine_row16(fine_base, r, fb, u);
        float *out_row = dst + (ptrdiff_t)r * dst_stride_floats;

        if (nc == 32u) {
            /* Tail-biting fast path for nc == 32 (2, 3, 4, 5, 6, 7, 8 bpw): zero branch, 1 word/row! */
            uint32_t prev_lo = cw[(r - 1u) & 15u] & 0xFFFFu;
            uint64_t bits = ((uint64_t)prev_lo << 32) | (uint64_t)cw[r];
            for (uint32_t i = 0; i < 8u; i++) {
                uint16_t s = (uint16_t)((bits >> (28u - 4u * i)) & 0xFFFFu);
                float v0, v1;
                ftq_emit_pair_f32(lut, s, v0, v1);
                if (fb) {
                    v0 += fine_delta * ((float)u[2u * i]      - fhalf);
                    v1 += fine_delta * ((float)u[2u * i + 1u] - fhalf);
                }
                uint32_t c0 = 2u * i;
                if (c0 < valid_cols) out_row[c0] = v0 * sc;
                if (c0 + 1u < valid_cols) out_row[c0 + 1u] = v1 * sc;
            }
        } else {
            for (uint32_t i = 0; i < 8u; i++) {
                uint32_t j = r * 8u + i;
                uint16_t s = ftq_extract_state_tb(cw, ftq_pair_end_bit(j, nc), nc);
                float v0, v1;
                ftq_emit_pair_f32(lut, s, v0, v1);
                if (fb) {
                    v0 += fine_delta * ((float)u[2u * i]      - fhalf);
                    v1 += fine_delta * ((float)u[2u * i + 1u] - fhalf);
                }
                uint32_t c0 = 2u * i;
                if (c0 < valid_cols) out_row[c0] = v0 * sc;
                if (c0 + 1u < valid_cols) out_row[c0 + 1u] = v1 * sc;
            }
        }
    }
}

/* ---------- Scalar Fused GEMV for One 16-Row Tile-Row (Algebraic Split-Dot!) ---------- */
void gemv_tile_row_f32_scalar(const uint8_t *tile_row_bytes, uint32_t tiles_per_row,
                              uint32_t nc, uint32_t fb, float fine_delta,
                              const PairLutF32 &lut, const float row_scales[16],
                              const float *x, float y_out[16], uint32_t valid_rows) {
    const uint32_t coarse_words_n = nc >> 1;
    const uint32_t tile_bytes = 4u * (coarse_words_n + 8u * fb);
    const float fhalf = fb ? (float)((1u << fb) - 1u) * 0.5f : 0.0f;

    float acc_c[16] = {0};
    float acc_f[16] = {0};

    for (uint32_t tc = 0; tc < tiles_per_row; tc++) {
        const uint8_t *tb = tile_row_bytes + (size_t)tc * tile_bytes;
        const float *xp = x + (size_t)tc * 16u;
        uint32_t cw[32];
        for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = load_le32(tb + 4u * w);
        const uint8_t *fine_base = tb + 4u * coarse_words_n;

        for (uint32_t r = 0; r < valid_rows; r++) {
            float sc = 0.0f;
            if (nc == 32u) {
                uint32_t prev_lo = cw[(r - 1u) & 15u] & 0xFFFFu;
                uint64_t bits = ((uint64_t)prev_lo << 32) | (uint64_t)cw[r];
                for (uint32_t i = 0; i < 8u; i++) {
                    uint16_t s = (uint16_t)((bits >> (28u - 4u * i)) & 0xFFFFu);
                    float v0, v1;
                    ftq_emit_pair_f32(lut, s, v0, v1);
                    sc += v0 * xp[2u * i] + v1 * xp[2u * i + 1u];
                }
            } else {
                for (uint32_t i = 0; i < 8u; i++) {
                    uint16_t s = ftq_extract_state_tb(cw, ftq_pair_end_bit(r * 8u + i, nc), nc);
                    float v0, v1;
                    ftq_emit_pair_f32(lut, s, v0, v1);
                    sc += v0 * xp[2u * i] + v1 * xp[2u * i + 1u];
                }
            }
            acc_c[r] += sc;

            if (fb) {
                uint8_t u[16];
                ftq_unpack_fine_row16(fine_base, r, fb, u);
                float sf = 0.0f;
                for (uint32_t c = 0; c < 16u; c++) sf += ((float)u[c] - fhalf) * xp[c];
                acc_f[r] += sf;
            }
        }
    }

    for (uint32_t r = 0; r < valid_rows; r++) {
        float tot = acc_c[r];
        if (fb) tot += fine_delta * acc_f[r];
        y_out[r] = tot * row_scales[r];
    }
}

/* ---------- Runtime CPU ISA Dispatch ---------- */
static uint32_t detect_x86_features() {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t feats = FTQ_CPU_SCALAR;
    uint32_t ecx = 0;
#  if defined(_MSC_VER)
    int info[4];
    __cpuid(info, 1);
    ecx = (uint32_t)info[2];
#  else
    uint32_t eax = 0, ebx = 0, edx = 0;
    __cpuid(1, eax, ebx, ecx, edx);
#  endif
    bool osxsave = (ecx & (1u << 27)) != 0u;
    bool avx     = (ecx & (1u << 28)) != 0u;
    bool fma     = (ecx & (1u << 12)) != 0u;
    bool f16c    = (ecx & (1u << 29)) != 0u;
    if (f16c) feats |= FTQ_CPU_F16C;
    if (osxsave && avx) {
        uint64_t xcr0 = 0;
#  if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#  else
        uint32_t xlo = 0, xhi = 0;
        __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        xcr0 = ((uint64_t)xhi << 32) | xlo;
#  endif
        bool os_ymm = (xcr0 & 0x6u) == 0x6u;
        bool os_zmm = (xcr0 & 0xE6u) == 0xE6u;
        if (os_ymm) {
            uint32_t e7b = 0;
#  if defined(_MSC_VER)
            int info7[4];
            __cpuidex(info7, 7, 0);
            e7b = (uint32_t)info7[1];
#  else
            uint32_t e7a = 0, e7c = 0, e7d = 0;
            __cpuid_count(7, 0, e7a, e7b, e7c, e7d);
#  endif
            if ((e7b & (1u << 5)) && (e7b & (1u << 8)) && fma) feats |= FTQ_CPU_AVX2;
            if (os_zmm && (e7b & (1u << 16)) && (e7b & (1u << 17)) && (e7b & (1u << 30)) && (e7b & (1u << 31))) {
                feats |= FTQ_CPU_AVX512;
            }
        }
    }
    return feats;
#elif defined(__aarch64__) || defined(_M_ARM64)
    return FTQ_CPU_SCALAR | FTQ_CPU_NEON;
#else
    return FTQ_CPU_SCALAR;
#endif
}

static KernelTable init_kernel_table() {
    KernelTable kt{};
    kt.isa_bits         = FTQ_CPU_SCALAR;
    kt.decode_tile_f32  = decode_tile_f32_scalar;
    kt.gemv_tile_row_f32 = gemv_tile_row_f32_scalar;
    kt.fwht128_f32      = fwht128_f32_scalar;

    uint32_t hw = detect_x86_features();
#if defined(__aarch64__) || defined(_M_ARM64)
#  if defined(FTQ_HAVE_NEON)
    if (hw & FTQ_CPU_NEON) register_neon_kernels(kt);
#  endif
#elif defined(__x86_64__) || defined(_M_X64)
#  if defined(FTQ_HAVE_AVX2)
    if (hw & FTQ_CPU_AVX2) register_avx2_kernels(kt);
#  endif
#  if defined(FTQ_HAVE_AVX512)
    if (hw & FTQ_CPU_AVX512) register_avx512_kernels(kt);
#  endif
#endif
    (void)hw;
    return kt;
}

const KernelTable &get_kernels() {
    static const KernelTable table = init_kernel_table();
    return table;
}

} // namespace ftq_internal

/* ========================================================================= */
/* Public Decode / Dequant / GEMV / GEMM C APIs                              */
/* ========================================================================= */

namespace {

inline void run_pfor(const ftq_exec *ex, ftq_task_fn fn, void *ctx, uint32_t n_items) {
    if (n_items == 0u) return;
    if (ex && ex->pfor && n_items > 1u) {
        ex->pfor(ex->pfor_ctx, fn, ctx, n_items);
    } else {
        fn(ctx, 0u, n_items, 0u);
    }
}

struct TileRowInfo {
    uint64_t byte_offset;
    uint8_t  nc;
    uint8_t  fine_bits;
    uint32_t tile_bytes;
    float    fine_delta;
};

TileRowInfo get_tile_row_info(const ftq_tensor *t, uint32_t tr, uint32_t tiles_per_row) {
    TileRowInfo info{};
    ftq_rate_spec rs{};
    if (t->fmt.flags & FTQ_FLAG_VAR_RATE) {
        const ftq_row_meta &rm = t->row_meta[tr];
        ftq_rate_info(rm.rate_q3, &rs);
        info.byte_offset = rm.byte_offset;
        info.fine_delta  = (rm.fine_delta > 0.0f) ? rm.fine_delta : rs.default_delta;
        info.tile_bytes  = rs.tile_bytes;
    } else {
        ftq_rate_info(t->fmt.rate_q3, &rs);
        const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
        info.tile_bytes  = row_tile ? (2u * uint32_t(t->fmt.rate_q3)) : rs.tile_bytes;
        info.byte_offset = (uint64_t)tr * (uint64_t)tiles_per_row * info.tile_bytes;
        info.fine_delta  = (t->fmt.fine_delta > 0.0f) ? t->fmt.fine_delta : rs.default_delta;
    }
    info.nc = rs.nc;
    info.fine_bits = rs.fine_bits;
    return info;
}

static inline void decode_row128_tile_f32(const uint8_t *tile_bytes, uint32_t nc, uint32_t fb, float fine_delta,
                                          const ftq_internal::PairLutF32 &lut, float row_scale,
                                          float *dst, uint32_t valid_cols) {
    const float fcenter = fb ? (0.5f * (float)((1u << fb) - 1u)) : 0.0f;
    const uint8_t *fine_base = tile_bytes + nc;
    uint8_t urow[16];
    for (uint32_t g = 0; g < 8u; g++) {
        uint32_t c0 = g * 16u;
        if (c0 >= valid_cols) break;
        if (fb) ftq_internal::ftq_unpack_fine_group16<8u>(fine_base, g, fb, urow);
        for (uint32_t i = 0; i < 8u; i++) {
            uint32_t col = c0 + 2u * i;
            if (col >= valid_cols) break;
            uint32_t j = g * 8u + i;
            uint32_t end_b = ftq_internal::ftq_pair_end_bit(j, nc);
            uint16_t state = ftq_internal::ftq_extract_state_row128(tile_bytes, end_b, nc);
            float w0, w1;
            ftq_internal::ftq_emit_pair_f32(lut, state, w0, w1);
            if (fb) {
                w0 += fine_delta * ((float)urow[2u * i + 0u] - fcenter);
                w1 += fine_delta * ((float)urow[2u * i + 1u] - fcenter);
            }
            dst[col] = w0 * row_scale;
            if (col + 1u < valid_cols) dst[col + 1u] = w1 * row_scale;
        }
    }
}

struct DecodeCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    uint32_t tr_begin;
    uint32_t pr, pc, tiles_per_row;
    float *dst;
    ptrdiff_t dst_stride_floats;
    bool unrotate_in;
    bool decode_full_padded;
    bool row_tile;
};

void decode_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<DecodeCtx *>(vctx);
    if (c->row_tile) {
        const uint32_t decode_cols = c->decode_full_padded ? c->pc : c->t->fmt.cols;
        for (uint32_t idx = begin; idx < end; idx++) {
            uint32_t row = c->tr_begin + idx;
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            float *row_dst = c->dst + (ptrdiff_t)(row - c->tr_begin) * c->dst_stride_floats;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, c->lut, scale, row_dst + col0, vcols);
            }
            if (c->unrotate_in) {
                c->kt->fwht128_f32(row_dst, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
        return;
    }
    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t valid_rows = (row0 + 16u <= c->t->fmt.rows) ? 16u
                            : (row0 < c->t->fmt.rows ? (c->t->fmt.rows - row0) : 0u);
        uint32_t decode_rows = c->decode_full_padded ? 16u : valid_rows;
        if (decode_rows == 0u) continue;

        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);

        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
        float *row_dst = c->dst + (ptrdiff_t)(tr - c->tr_begin) * 16 * c->dst_stride_floats;

        for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
            uint32_t col0 = tc * FTQ_TILE_DIM;
            uint32_t vcols = c->decode_full_padded ? 16u
                           : ((col0 + 16u <= c->t->fmt.cols) ? 16u
                              : (col0 < c->t->fmt.cols ? (c->t->fmt.cols - col0) : 0u));
            if (vcols == 0u) continue;
            c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                   ri.nc, ri.fine_bits, ri.fine_delta, c->lut, scales,
                                   row_dst + col0, c->dst_stride_floats, decode_rows, vcols);
        }
        if (c->unrotate_in) {
            /* Inverse of R_in = H_128 diag(s_in): apply H_128 then diag(s_in) -> pre_sign = 0! */
            for (uint32_t r = 0; r < decode_rows; r++) {
                c->kt->fwht128_f32(row_dst + (ptrdiff_t)r * c->dst_stride_floats,
                                   c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
    }
}

struct DecodeRotOutBlkCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    uint32_t tr_begin;
    uint32_t n_cb;
    uint32_t tiles_per_row;
    uint32_t out_rows;
    uint32_t out_cols;
    bool unrotate_in;
    float *dst_f32;
    ptrdiff_t dst_stride_floats;
    uint16_t *dst_u16;
    ptrdiff_t dst_stride_u16;
    float *worker_scratch;
    uint32_t n_workers;
};

void decode_rot_out_blk_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DecodeRotOutBlkCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *blk_buf = c->worker_scratch + (size_t)wid * (FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK);

    for (uint32_t item = begin; item < end; item++) {
        const uint32_t rb = item / c->n_cb;
        const uint32_t cb = item % c->n_cb;
        const uint32_t tr_blk = c->tr_begin + rb * 8u;
        const uint32_t tc_blk = cb * 8u;
        const uint32_t n_tc = (c->tiles_per_row - tc_blk < 8u) ? (c->tiles_per_row - tc_blk) : 8u;
        const uint32_t blk_cols = n_tc * FTQ_TILE_DIM;

        for (uint32_t lt = 0; lt < 8u; lt++) {
            const uint32_t tr = tr_blk + lt;
            const uint32_t row0 = tr * FTQ_TILE_DIM;
            const TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
            float scales[16];
            for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);

            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            float *dst_tr = blk_buf + (size_t)lt * FTQ_TILE_DIM * blk_cols;
            for (uint32_t tc = 0; tc < n_tc; tc++) {
                c->kt->decode_tile_f32(tr_ptr + (size_t)(tc_blk + tc) * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, c->lut, scales,
                                       dst_tr + (size_t)tc * FTQ_TILE_DIM, (ptrdiff_t)blk_cols, 16u, 16u);
            }
            if (c->unrotate_in) {
                const uint8_t *s_in = c->t->signs_in ? (c->t->signs_in + (tc_blk * FTQ_TILE_DIM) / 8u) : nullptr;
                for (uint32_t r = 0; r < 16u; r++) {
                    c->kt->fwht128_f32(dst_tr + (size_t)r * blk_cols, 1u, s_in, 0);
                }
            }
        }

        const uint8_t *s_out = c->t->signs_out ? (c->t->signs_out + (tr_blk * FTQ_TILE_DIM) / 8u) : nullptr;
        if (c->kt->fwht128_cols_f32) {
            c->kt->fwht128_cols_f32(blk_buf, 1u, 0u, blk_cols, blk_cols, s_out, 0);
        } else {
            float col[FTQ_FWHT_BLOCK];
            for (uint32_t col_idx = 0; col_idx < blk_cols; col_idx++) {
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) col[i] = blk_buf[(size_t)i * blk_cols + col_idx];
                c->kt->fwht128_f32(col, 1u, s_out, 0);
                for (uint32_t i = 0; i < FTQ_FWHT_BLOCK; i++) blk_buf[(size_t)i * blk_cols + col_idx] = col[i];
            }
        }

        const uint32_t out_row_base = (tr_blk - c->tr_begin) * FTQ_TILE_DIM;
        const uint32_t col0 = tc_blk * FTQ_TILE_DIM;
        if (out_row_base >= c->out_rows || col0 >= c->out_cols) continue;
        const uint32_t max_r = (c->out_rows - out_row_base < FTQ_FWHT_BLOCK) ? (c->out_rows - out_row_base) : FTQ_FWHT_BLOCK;
        const uint32_t vcols = (c->out_cols - col0 < blk_cols) ? (c->out_cols - col0) : blk_cols;
        if (c->dst_f32) {
            const size_t row_bytes = (size_t)vcols * sizeof(float);
            for (uint32_t r = 0; r < max_r; r++) {
                std::memcpy(c->dst_f32 + (ptrdiff_t)(out_row_base + r) * c->dst_stride_floats + col0,
                            blk_buf + (size_t)r * blk_cols, row_bytes);
            }
        } else {
            for (uint32_t r = 0; r < max_r; r++) {
                const float *src_r = blk_buf + (size_t)r * blk_cols;
                uint16_t *out_r = c->dst_u16 + (ptrdiff_t)(out_row_base + r) * c->dst_stride_u16 + col0;
                if (c->kt->f32_to_f16_row) {
                    c->kt->f32_to_f16_row(src_r, out_r, vcols);
                } else {
                    for (uint32_t col = 0; col < vcols; col++) out_r[col] = ftq_internal::fp32_to_fp16(src_r[col]);
                }
            }
        }
    }
}

static ftq_status run_decode_rot_out_fused(const ftq_tensor *t, const ftq_internal::KernelTable &kt,
                                           uint32_t tile_row_begin, uint32_t tile_row_end,
                                           uint32_t pc, uint32_t out_rows, uint32_t out_cols,
                                           bool unrotate_in, float *dst_f32, ptrdiff_t dst_stride_floats,
                                           uint16_t *dst_u16, ptrdiff_t dst_stride_u16,
                                           const ftq_exec *exec) {
    if ((tile_row_begin % 8u) != 0u || (tile_row_end % 8u) != 0u) return FTQ_ERROR_INVALID_ARG;
    if (out_rows == 0u || out_cols == 0u) return FTQ_OK;

    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
    constexpr size_t kBlkElems = (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK;
    size_t tot_elems = 0, need_bytes = 0;
    if (!ftq_internal::safe_mul_size((size_t)nw, kBlkElems, &tot_elems) ||
        !ftq_internal::safe_mul_size(tot_elems, sizeof(float), &need_bytes))
        return FTQ_ERROR_BAD_SHAPE;

    float *scratch = nullptr;
    bool own_scratch = false;
    if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
        scratch = static_cast<float *>(exec->ws);
    } else {
        scratch = static_cast<float *>(std::malloc(need_bytes));
        if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
        own_scratch = true;
    }

    DecodeRotOutBlkCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ftq_internal::resolve_lut_f32(t, ctx.lut);
    ctx.tr_begin = tile_row_begin;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;
    ctx.n_cb = (ctx.tiles_per_row + 7u) / 8u;
    ctx.out_rows = out_rows;
    ctx.out_cols = out_cols;
    ctx.unrotate_in = unrotate_in;
    ctx.dst_f32 = dst_f32;
    ctx.dst_stride_floats = dst_stride_floats;
    ctx.dst_u16 = dst_u16;
    ctx.dst_stride_u16 = dst_stride_u16;
    ctx.worker_scratch = scratch;
    ctx.n_workers = nw;

    const uint32_t n_rb = (tile_row_end - tile_row_begin) / 8u;
    run_pfor(exec, decode_rot_out_blk_task, &ctx, n_rb * ctx.n_cb);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

struct CopyF32RowsCtx {
    const float *src;
    float *dst;
    uint32_t src_stride;
    ptrdiff_t dst_stride;
    uint32_t nrows;
    uint32_t ncols;
    uint32_t rows_per_item;
};

void copy_f32_rows_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<CopyF32RowsCtx *>(vctx);
    uint32_t r0 = begin * c->rows_per_item;
    uint32_t r1 = end * c->rows_per_item;
    if (r0 >= c->nrows) return;
    if (r1 > c->nrows) r1 = c->nrows;
    size_t row_bytes = (size_t)c->ncols * sizeof(float);
    for (uint32_t r = r0; r < r1; r++) {
        std::memcpy(c->dst + (ptrdiff_t)r * c->dst_stride, c->src + (size_t)r * c->src_stride, row_bytes);
    }
}

struct DecodeF16DirectCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    uint32_t tr_begin;
    uint32_t pc, tiles_per_row;
    uint32_t out_rows, out_cols;
    uint16_t *dst;
    ptrdiff_t dst_stride_u16;
    bool unrotate_in;
    bool decode_full_cols;
    bool row_tile;
    float *worker_scratch;
    uint32_t n_workers;
};

void decode_f16_direct_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DecodeF16DirectCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *tr_buf = c->worker_scratch + (size_t)wid * (c->row_tile ? 1u : FTQ_TILE_DIM) * c->pc;
    const uint32_t total_out = c->out_rows;
    const uint32_t row_origin = c->tr_begin * (c->row_tile ? 1u : FTQ_TILE_DIM);

    if (c->row_tile) {
        const uint32_t decode_cols = c->decode_full_cols ? c->pc : c->out_cols;
        for (uint32_t idx = begin; idx < end; idx++) {
            uint32_t row = c->tr_begin + idx;
            if (row >= row_origin + total_out) continue;
            uint32_t out_r = row - row_origin;
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, c->lut, scale, tr_buf + col0, vcols);
            }
            if (c->unrotate_in) {
                c->kt->fwht128_f32(tr_buf, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            uint16_t *out_r_ptr = c->dst + (ptrdiff_t)out_r * c->dst_stride_u16;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(tr_buf, out_r_ptr, c->out_cols);
            } else {
                for (uint32_t col = 0; col < c->out_cols; col++) out_r_ptr[col] = ftq_internal::fp32_to_fp16(tr_buf[col]);
            }
        }
        return;
    }

    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        if (row0 >= row_origin + total_out) continue;
        uint32_t out_r0 = row0 - row_origin;
        uint32_t valid_rows = (total_out - out_r0 < FTQ_TILE_DIM) ? (total_out - out_r0) : FTQ_TILE_DIM;
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < valid_rows; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        for (uint32_t r = valid_rows; r < 16u; r++) scales[r] = 0.0f;

        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
        for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
            uint32_t col0 = tc * FTQ_TILE_DIM;
            uint32_t vcols = c->decode_full_cols
                                 ? 16u
                                 : ((col0 + 16u <= c->out_cols) ? 16u
                                                                : (col0 < c->out_cols ? (c->out_cols - col0) : 0u));
            if (vcols == 0u) continue;
            c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                   ri.nc, ri.fine_bits, ri.fine_delta, c->lut, scales,
                                   tr_buf + col0, (ptrdiff_t)c->pc, valid_rows, vcols);
        }
        if (c->unrotate_in) {
            for (uint32_t r = 0; r < valid_rows; r++) {
                c->kt->fwht128_f32(tr_buf + (size_t)r * c->pc, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        }
        for (uint32_t r = 0; r < valid_rows; r++) {
            uint16_t *out_r = c->dst + (ptrdiff_t)(out_r0 + r) * c->dst_stride_u16;
            const float *src_r = tr_buf + (size_t)r * c->pc;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(src_r, out_r, c->out_cols);
            } else {
                for (uint32_t col = 0; col < c->out_cols; col++) out_r[col] = ftq_internal::fp32_to_fp16(src_r[col]);
            }
        }
    }
}

struct GemvCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    const ftq_internal::PairLutF32 *lut;
    uint32_t pr, pc, tiles_per_row;
    const float *x_rot;
    float *y_rot;
    bool keep_padded_rows;
};

void gemv_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t /*worker*/) {
    auto *c = static_cast<GemvCtx *>(vctx);
    for (uint32_t tr = begin; tr < end; tr++) {
        uint32_t row0 = tr * FTQ_TILE_DIM;
        uint32_t vrows = c->keep_padded_rows ? 16u
                       : ((row0 + 16u <= c->t->fmt.rows) ? 16u
                          : (row0 < c->t->fmt.rows ? (c->t->fmt.rows - row0) : 0u));
        if (vrows == 0u) continue;
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        float scales[16];
        for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
        float y16[16] = {0};
        c->kt->gemv_tile_row_f32(c->t->payload + ri.byte_offset, c->tiles_per_row,
                                 ri.nc, ri.fine_bits, ri.fine_delta, *c->lut, scales,
                                 c->x_rot, y16, vrows);
        for (uint32_t r = 0; r < vrows; r++) c->y_rot[row0 + r] = y16[r];
    }
}

} // namespace

extern "C" {

FTQ_API uint32_t ftq_cpu_features(void) {
    return ftq_internal::get_kernels().isa_bits;
}

FTQ_API ftq_status ftq_workspace_size(uint32_t op, const ftq_format *fmt,
                                      const ftq_encode_opts *opts, uint32_t n_workers,
                                      size_t *out_bytes, size_t *out_align) {
    ftq_status st = ftq_format_validate(fmt);
    if (st != FTQ_OK) return st;
    if (!out_bytes || !out_align) return FTQ_ERROR_INVALID_ARG;
    if (n_workers == 0u) n_workers = 1u;

    uint32_t pr = ftq_internal::padded_rows_for(*fmt);
    uint32_t pc = ftq_internal::padded_cols_for(*fmt);
    *out_align = 64u;

    if (op == FTQ_OP_DECODE) {
        /* Fused ROT_OUT uses n_workers * 128*128; decode_f16 direct uses n_workers * 16*pc;
         * unaligned padded ROT_IN decode_f32 uses pr * pc. */
        size_t need = 0, w_elems = 0, direct_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)n_workers, (size_t)FTQ_TILE_DIM * pc, &w_elems) ||
            !ftq_internal::safe_mul_size(w_elems, sizeof(float), &direct_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        need = direct_bytes;
        if (fmt->flags & FTQ_FLAG_ROT_OUT_128) {
            size_t rot_elems = 0, rot_bytes = 0;
            if (!ftq_internal::safe_mul_size((size_t)n_workers, (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK, &rot_elems) ||
                !ftq_internal::safe_mul_size(rot_elems, sizeof(float), &rot_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (rot_bytes > need) need = rot_bytes;
        } else if ((fmt->flags & FTQ_FLAG_ROT_IN_128) && (pc > fmt->cols || pr > fmt->rows)) {
            size_t elems = 0, tmp_bytes = 0;
            if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
                !ftq_internal::safe_mul_size(elems, sizeof(float), &tmp_bytes))
                return FTQ_ERROR_BAD_SHAPE;
            if (tmp_bytes > need) need = tmp_bytes;
        }
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_GEMV) {
        if (fmt->flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        size_t rc = 0, bytes = 0, need = 0;
        if (!ftq_internal::safe_add_size((size_t)pc, (size_t)pr, &rc) ||
            !ftq_internal::safe_mul_size(rc, sizeof(float), &bytes) ||
            !ftq_internal::safe_add_size(bytes, 128u, &need))
            return FTQ_ERROR_BAD_SHAPE;
        *out_bytes = need;
        return FTQ_OK;
    }
    if (op == FTQ_OP_ENCODE) {
        uint32_t qual = opts ? opts->quality : FTQ_QUALITY_EXACT;
        bool has_ldlq = opts && (opts->weight_kind == FTQ_WEIGHT_LDLQ);
        size_t per_worker = 0;
        if (qual == FTQ_QUALITY_EXACT || ftq_internal::closure_budget(qual)) {
            per_worker = ftq_internal::exact_worker_bytes(qual);
        } else if (qual > FTQ_QUALITY_FAST) {
            return FTQ_ERROR_INVALID_ARG;
        } else {
            size_t beam = (qual == FTQ_QUALITY_FAST) ? 512u : 2048u;
            per_worker = beam * (2u * sizeof(uint16_t) + 2u * sizeof(float) + 128u * sizeof(uint32_t) + 64u * 8u) + 4096u;
        }
        if (has_ldlq) {
            size_t ldlq_b = 0;
            if (!ftq_internal::safe_mul_size((size_t)16u * sizeof(float), (size_t)pc, &ldlq_b) ||
                !ftq_internal::safe_add_size(per_worker, ldlq_b + 64u, &per_worker))
                return FTQ_ERROR_BAD_SHAPE;
        }
        per_worker = (per_worker + 63u) & ~63ull;
        size_t elems = 0, w_bytes = 0, workers_bytes = 0, tmp = 0, total = 0;
        if (!ftq_internal::safe_mul_size((size_t)pr, (size_t)pc, &elems) ||
            !ftq_internal::safe_mul_size(elems, sizeof(float), &w_bytes) ||
            !ftq_internal::safe_mul_size((size_t)n_workers, per_worker, &workers_bytes) ||
            !ftq_internal::safe_add_size(w_bytes, workers_bytes, &tmp) ||
            !ftq_internal::safe_add_size(tmp, 4096u, &total))
            return FTQ_ERROR_BAD_SHAPE;
        *out_bytes = total;
        return FTQ_OK;
    }
    return FTQ_ERROR_INVALID_ARG;
}

FTQ_API ftq_status ftq_decode_f32(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  float *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_ERROR_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    uint32_t total_tr = pr / tr_step;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    uint32_t row0 = tile_row_begin * tr_step;
    uint32_t row1 = tile_row_end * tr_step;
    uint32_t out_rows = padded_out ? (row1 - row0)
                                   : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t out_cols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(float), out_cols,
                                                 out_rows ? out_rows : 1u);
    if (st != FTQ_OK) return st;

    bool need_rot_in  = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u);
    bool need_rot_out = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);

    const auto &kt = ftq_internal::get_kernels();
    if (need_rot_out) {
        return run_decode_rot_out_fused(t, kt, tile_row_begin, tile_row_end, pc, out_rows, out_cols,
                                        need_rot_in, dst, dst_row_stride_bytes / (ptrdiff_t)sizeof(float),
                                        nullptr, 0, exec);
    }

    DecodeCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ftq_internal::resolve_lut_f32(t, ctx.lut);
    ctx.tr_begin = tile_row_begin;
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
    ctx.row_tile = row_tile;

    /* If padded_cols > cols (or padded_rows > rows) with input rotation, decode full tiles into temp buffer first */
    bool need_tmp = need_rot_in && (pc > t->fmt.cols || pr > t->fmt.rows);
    float *tmp_buf = nullptr;
    bool own_tmp = false;

    if (need_tmp) {
        uint32_t sub_rows = (tile_row_end - tile_row_begin) * tr_step;
        size_t sub_elems = 0, need_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)sub_rows, (size_t)pc, &sub_elems) ||
            !ftq_internal::safe_mul_size(sub_elems, sizeof(float), &need_bytes))
            return FTQ_ERROR_BAD_SHAPE;
        if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            tmp_buf = static_cast<float *>(exec->ws);
        } else {
            tmp_buf = static_cast<float *>(std::malloc(need_bytes));
            if (!tmp_buf) return FTQ_ERROR_OUT_OF_MEMORY;
            own_tmp = true;
        }
        ctx.dst = tmp_buf;
        ctx.dst_stride_floats = (ptrdiff_t)pc;
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = true;
        run_pfor(exec, decode_tile_row_task, &ctx, tile_row_end - tile_row_begin);

        if (out_rows > 0u) {
            CopyF32RowsCtx cp{};
            cp.src = tmp_buf;
            cp.dst = dst;
            cp.src_stride = pc;
            cp.dst_stride = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
            cp.nrows = out_rows;
            cp.ncols = t->fmt.cols;
            cp.rows_per_item = 16u;
            run_pfor(exec, copy_f32_rows_task, &cp, (out_rows + cp.rows_per_item - 1u) / cp.rows_per_item);
        }
        if (own_tmp) std::free(tmp_buf);
    } else {
        ctx.dst = dst;
        ctx.dst_stride_floats = dst_row_stride_bytes / (ptrdiff_t)sizeof(float);
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_padded = need_rot_in || padded_out;
        run_pfor(exec, decode_tile_row_task, &ctx, tile_row_end - tile_row_begin);
    }
    return FTQ_OK;
}

FTQ_API ftq_status ftq_decode_f16(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                  uint32_t decode_flags, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (!dst) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) return FTQ_ERROR_INVALID_ARG;

    bool keep_rot   = (decode_flags & FTQ_DECODE_KEEP_ROTATED) != 0u;
    bool padded_out = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    if (padded_out && !keep_rot) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const uint32_t tr_step = row_tile ? 1u : FTQ_TILE_DIM;
    uint32_t total_tr = pr / tr_step;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    uint32_t row0 = tile_row_begin * tr_step;
    uint32_t row1 = tile_row_end * tr_step;
    uint32_t nrows = padded_out ? (row1 - row0)
                                : ((row0 < t->fmt.rows) ? ((row1 < t->fmt.rows ? row1 : t->fmt.rows) - row0) : 0u);
    uint32_t ncols = padded_out ? pc : t->fmt.cols;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(uint16_t), ncols,
                                                 nrows ? nrows : 1u);
    if (st != FTQ_OK) return st;
    if (nrows == 0u) return FTQ_OK;

    const bool need_rot_in  = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u);
    const bool need_rot_out = (!keep_rot) && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);
    const auto &kt = ftq_internal::get_kernels();
    const ptrdiff_t dstride_u16 = dst_row_stride_bytes / (ptrdiff_t)sizeof(uint16_t);

    if (!need_rot_out) {
        const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
        size_t per_worker_elems = 0, tot_elems = 0, need_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)tr_step, (size_t)pc, &per_worker_elems) ||
            !ftq_internal::safe_mul_size((size_t)nw, per_worker_elems, &tot_elems) ||
            !ftq_internal::safe_mul_size(tot_elems, sizeof(float), &need_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        float *scratch = nullptr;
        bool own_scratch = false;
        if (exec && exec->ws && exec->ws_bytes >= need_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<float *>(exec->ws);
        } else {
            scratch = static_cast<float *>(std::malloc(need_bytes));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }

        DecodeF16DirectCtx ctx{};
        ctx.t = t;
        ctx.kt = &kt;
        ftq_internal::resolve_lut_f32(t, ctx.lut);
        ctx.tr_begin = tile_row_begin;
        ctx.pc = pc;
        ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
        ctx.out_rows = nrows;
        ctx.out_cols = ncols;
        ctx.dst = dst;
        ctx.dst_stride_u16 = dstride_u16;
        ctx.unrotate_in = need_rot_in;
        ctx.decode_full_cols = need_rot_in || padded_out;
        ctx.row_tile = row_tile;
        ctx.worker_scratch = scratch;
        ctx.n_workers = nw;

        run_pfor(exec, decode_f16_direct_tile_row_task, &ctx, tile_row_end - tile_row_begin);
        if (own_scratch) std::free(scratch);
        return FTQ_OK;
    }

    return run_decode_rot_out_fused(t, kt, tile_row_begin, tile_row_end, pc, nrows, ncols,
                                    need_rot_in, nullptr, 0, dst, dstride_u16, exec);
}

namespace {
struct DequantI8Ctx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut_f32;
    int8_t lut_a_i8[FTQ_LUT_MAX_ENTRIES];
    int8_t lut_b_i8[FTQ_LUT_MAX_ENTRIES];
    uint32_t i8_shift;
    uint32_t i8_mask;
    uint32_t tr_begin;
    uint32_t out_rows;
    uint32_t out_cols;
    uint32_t pc;
    uint32_t tiles_per_row;
    int8_t *dst_q8;
    ptrdiff_t dst_row_stride_bytes;
    float *dst_row_scales;
    float *worker_scratch;       /* Pre-allocated [n_workers * 16 * out_cols] floats when absmax fallback needed */
    size_t worker_stride_floats; /* 16 * out_cols */
    uint32_t n_workers;
};

static void dequant_i8_tile_row_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<DequantI8Ctx *>(vctx);
    const uint32_t cols = c->out_cols;
    const uint32_t rows = c->out_rows;
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;

    for (uint32_t idx = begin; idx < end; idx++) {
        uint32_t tr = c->tr_begin + idx;
        uint32_t row0 = tr * FTQ_TILE_DIM;
        if (row0 >= rows) continue;
        uint32_t valid_rows = (rows - row0 < 16u) ? (rows - row0) : 16u;
        uint32_t out_row0 = idx * FTQ_TILE_DIM;
        TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
        const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;

        int half_step = 0;
        bool tile_row_i8_grid_eligible = ftq_internal::is_tile_row_i8_grid_eligible(
            c->t->fmt.lut_kind, ri.fine_bits, ri.fine_delta, &half_step);
        uint16_t row_absmax_mask = tile_row_i8_grid_eligible ? 0u : (uint16_t)((1u << valid_rows) - 1u);

        if (tile_row_i8_grid_eligible) {
            for (uint32_t r = 0; r < valid_rows; r++) {
                c->dst_row_scales[out_row0 + r] = ftq_internal::load_row_scale(c->t, row0 + r) * ftq_internal::FTQ_INT8_DYADIC_SCALE;
            }
            if (c->kt->dequant_i8_tile_row_grid) {
                c->kt->dequant_i8_tile_row_grid(
                    tr_ptr, c->tiles_per_row, ri.nc, ri.fine_bits, half_step,
                    c->lut_a_i8, c->lut_b_i8, c->i8_shift, c->i8_mask,
                    c->dst_q8 + (ptrdiff_t)out_row0 * c->dst_row_stride_bytes,
                    c->dst_row_stride_bytes, valid_rows, cols, &row_absmax_mask);
            } else {
                const uint32_t coarse_words_n = ri.nc >> 1;
                const int Lf_m1 = (1 << ri.fine_bits) - 1;
                for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                    uint32_t col0 = tc * 16u;
                    if (col0 >= cols) break;
                    uint32_t valid_cols = (cols - col0 < 16u) ? (cols - col0) : 16u;
                    const uint8_t *tb = tr_ptr + (size_t)tc * ri.tile_bytes;
                    uint32_t cw[32];
                    for (uint32_t w = 0; w < coarse_words_n; w++) cw[w] = ftq_internal::load_le32(tb + 4u * w);
                    const uint8_t *fine_base = tb + 4u * coarse_words_n;
                    for (uint32_t r = 0; r < valid_rows; r++) {
                        uint8_t u[16];
                        if (ri.fine_bits) ftq_internal::ftq_unpack_fine_row16(fine_base, r, ri.fine_bits, u);
                        int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_row_stride_bytes + col0;
                        for (uint32_t i = 0; i < 8u; i++) {
                            uint16_t s = (ri.nc == 32u)
                                ? (uint16_t)(((((uint64_t)(cw[(r - 1u) & 15u] & 0xFFFFu) << 32) | (uint64_t)cw[r]) >> (28u - 4u * i)) & 0xFFFFu)
                                : ftq_internal::ftq_extract_state_tb(cw, ftq_internal::ftq_pair_end_bit(r * 8u + i, ri.nc), ri.nc);
                            uint32_t h = (uint32_t)s * FTQ_FIB_HASH;
                            uint32_t m = (h >> c->i8_shift) & c->i8_mask;
                            int64_t q0 = (h & 0x00008000u) ? -(int64_t)c->lut_a_i8[m] : (int64_t)c->lut_a_i8[m];
                            int64_t q1 = (h & 0x80000000u) ? -(int64_t)c->lut_b_i8[m] : (int64_t)c->lut_b_i8[m];
                            if (ri.fine_bits) {
                                q0 += (int64_t)(2 * (int)u[2u * i] - Lf_m1) * (int64_t)half_step;
                                q1 += (int64_t)(2 * (int)u[2u * i + 1u] - Lf_m1) * (int64_t)half_step;
                            }
                            if (2u * i < valid_cols) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                if (q0 < -127 || q0 > 127) {
                                    row_absmax_mask |= (uint16_t)(1u << r);
                                    q0 = (q0 < -127) ? -127 : 127;
                                }
#else
                                if (q0 < -127) q0 = -127;
                                else if (q0 > 127) q0 = 127;
#endif
                                out_r[2u * i] = (int8_t)q0;
                            }
                            if (2u * i + 1u < valid_cols) {
#if defined(FTQ_VERIFY_I8_OVERFLOW)
                                if (q1 < -127 || q1 > 127) {
                                    row_absmax_mask |= (uint16_t)(1u << r);
                                    q1 = (q1 < -127) ? -127 : 127;
                                }
#else
                                if (q1 < -127) q1 = -127;
                                else if (q1 > 127) q1 = 127;
#endif
                                out_r[2u * i + 1u] = (int8_t)q1;
                            }
                        }
                    }
                }
            }
#if !defined(FTQ_VERIFY_I8_OVERFLOW)
            /* Without runtime overflow verification, SIMD kernels may still flag out-of-range
             * codes, but scratch is not allocated for eligible tile-rows; keep clamped grid codes. */
            row_absmax_mask = 0u;
#endif
        }
        if (row_absmax_mask != 0u) {
            /* Per-row absmax requantization fallback (off-grid tile rows, or rows whose
             * coarse+fine grid sum exceeded [-127, 127]). */
            float scales[16];
            for (uint32_t r = 0; r < 16u; r++) scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
            float *row_buf = c->worker_scratch + (size_t)wid * c->worker_stride_floats;
            for (uint32_t tc = 0; tc < c->tiles_per_row; tc++) {
                uint32_t col0 = tc * 16u;
                if (col0 >= cols) break;
                uint32_t valid_cols = (cols - col0 < 16u) ? (cols - col0) : 16u;
                c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, c->lut_f32, scales,
                                       row_buf + col0, (ptrdiff_t)cols, valid_rows, valid_cols);
            }
            for (uint32_t r = 0; r < valid_rows; r++) {
                if ((row_absmax_mask & (uint16_t)(1u << r)) == 0u) continue;
                const float *row = row_buf + (size_t)r * cols;
                int8_t *out_r = c->dst_q8 + (ptrdiff_t)(out_row0 + r) * c->dst_row_stride_bytes;
                if (c->kt->quantize_row_absmax_i8) {
                    c->kt->quantize_row_absmax_i8(row, out_r, cols, &c->dst_row_scales[out_row0 + r]);
                } else {
                    float mx = 0.0f;
                    for (uint32_t col = 0; col < cols; col++) {
                        float a = std::fabs(row[col]);
                        if (a > mx) mx = a;
                    }
                    ftq_internal::quantize_row_absmax_i8_from_absmax_scalar(
                        row, out_r, cols, mx, &c->dst_row_scales[out_row0 + r]);
                }
            }
        }
    }
}
} // namespace

FTQ_API ftq_status ftq_dequant_i8(const ftq_tensor *t, uint32_t tile_row_begin, uint32_t tile_row_end,
                                  int8_t *dst_q8, ptrdiff_t dst_row_stride_bytes,
                                  float *dst_row_scales, uint32_t decode_flags,
                                  const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (!dst_q8 || !dst_row_scales) return FTQ_ERROR_INVALID_ARG;
    if ((decode_flags & ~(FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED)) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    uint32_t total_tr = pr / FTQ_TILE_DIM;
    if (tile_row_end == 0u) tile_row_end = total_tr;
    if (tile_row_begin >= tile_row_end || tile_row_end > total_tr) return FTQ_ERROR_INVALID_ARG;

    const bool padded = (decode_flags & FTQ_DECODE_PADDED) != 0u;
    const uint32_t out_rows = padded ? pr : t->fmt.rows;
    const uint32_t out_cols = padded ? pc : t->fmt.cols;
    uint32_t row0 = tile_row_begin * FTQ_TILE_DIM;
    uint32_t row1 = tile_row_end * FTQ_TILE_DIM;
    uint32_t nrows = (row0 < out_rows) ? ((row1 < out_rows ? row1 : out_rows) - row0) : 0u;
    st = ftq_internal::validate_row_stride_bytes(dst_row_stride_bytes, sizeof(int8_t), out_cols,
                                                 nrows ? nrows : 1u);
    if (st != FTQ_OK) return st;
    if (nrows == 0u) return FTQ_OK;

    const uint32_t tiles_per_row = pc / FTQ_TILE_DIM;
#if defined(FTQ_VERIFY_I8_OVERFLOW)
    const uint32_t max_lut_abs_i8 = ftq_internal::max_lut_abs_i8_from_raw(
        t->fmt.lut_kind, t->fmt.lut_id, t->fmt.lut_version, t->lut);
#endif
    bool need_row_absmax_scratch = false;
    for (uint32_t tr = tile_row_begin; tr < tile_row_end; tr++) {
        TileRowInfo ri = get_tile_row_info(t, tr, tiles_per_row);
#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* Preallocate scratch workspace only when a tile-row is not grid_safe (off_grid or potential [-127, 127] overflow). */
        if (ftq_internal::classify_tile_row_i8_grid(
                t->fmt.lut_kind, ri.fine_bits, ri.fine_delta, max_lut_abs_i8) !=
            ftq_internal::I8GridClass::grid_safe) {
            need_row_absmax_scratch = true;
            break;
        }
#else
        if (!ftq_internal::is_tile_row_i8_grid_eligible(
                t->fmt.lut_kind, ri.fine_bits, ri.fine_delta)) {
            need_row_absmax_scratch = true;
            break;
        }
#endif
    }

    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;
    float *scratch = nullptr;
    bool own_scratch = false;
    size_t per_worker_floats = (size_t)FTQ_TILE_DIM * (size_t)out_cols;
    if (need_row_absmax_scratch) {
        size_t tot_floats = 0, tot_bytes = 0;
        if (!ftq_internal::safe_mul_size((size_t)nw, per_worker_floats, &tot_floats) ||
            !ftq_internal::safe_mul_size(tot_floats, sizeof(float), &tot_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        if (exec && exec->ws && exec->ws_bytes >= tot_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
            scratch = static_cast<float *>(exec->ws);
        } else {
            scratch = static_cast<float *>(std::malloc(tot_bytes));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    DequantI8Ctx ctx{};
    ctx.t = t;
    ctx.kt = &ftq_internal::get_kernels();
    if (ftq_internal::is_lut_int8(t->fmt.lut_kind)) {
        ftq_internal::resolve_lut_i8(t, ctx.lut_a_i8, ctx.lut_b_i8, &ctx.i8_shift, &ctx.i8_mask);
    }
    ftq_internal::resolve_lut_f32(t, ctx.lut_f32);
    ctx.tr_begin = tile_row_begin;
    ctx.out_rows = out_rows;
    ctx.out_cols = out_cols;
    ctx.pc = pc;
    ctx.tiles_per_row = tiles_per_row;
    ctx.dst_q8 = dst_q8;
    ctx.dst_row_stride_bytes = dst_row_stride_bytes;
    ctx.dst_row_scales = dst_row_scales;
    ctx.worker_scratch = scratch;
    ctx.worker_stride_floats = per_worker_floats;
    ctx.n_workers = nw;

    run_pfor(exec, dequant_i8_tile_row_task, &ctx, tile_row_end - tile_row_begin);
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

} // extern "C"

namespace {

ftq_status gemv_f32_validated(const ftq_tensor *t, const ftq_internal::PairLutF32 &lut,
                              const float *x, float *y, const ftq_exec *exec) {
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    uint32_t pr = ftq_internal::padded_rows_for(t->fmt);
    uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const auto &kt = ftq_internal::get_kernels();

    bool rot_in  = (t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    bool rot_out = (t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    bool aliases = ftq_internal::ranges_overlap(
        x, (uint64_t)t->fmt.cols * sizeof(float),
        y, (uint64_t)t->fmt.rows * sizeof(float));
    bool pad_x   = rot_in || (pc > t->fmt.cols) || aliases;
    bool pad_y   = rot_out || (pr > t->fmt.rows);

    size_t need = (pad_x ? (size_t)pc : 0u) * sizeof(float)
                + (pad_y ? (size_t)pr : 0u) * sizeof(float);
    uint8_t *scratch = nullptr;
    bool own_scratch = false;
    if (need > 0u) {
        if (exec && exec->ws && exec->ws_bytes >= need) {
            scratch = static_cast<uint8_t *>(exec->ws);
        } else {
            scratch = static_cast<uint8_t *>(std::malloc(need));
            if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;
            own_scratch = true;
        }
    }

    const float *x_use = x;
    float *y_use = y;
    size_t off = 0;
    if (pad_x) {
        float *xb = reinterpret_cast<float *>(scratch + off);
        off += (size_t)pc * sizeof(float);
        std::memcpy(xb, x, (size_t)t->fmt.cols * sizeof(float));
        if (pc > t->fmt.cols) std::memset(xb + t->fmt.cols, 0, (size_t)(pc - t->fmt.cols) * sizeof(float));
        if (rot_in) kt.fwht128_f32(xb, pc / FTQ_FWHT_BLOCK, t->signs_in, 1);
        x_use = xb;
    }
    if (pad_y) {
        y_use = reinterpret_cast<float *>(scratch + off);
        std::memset(y_use, 0, (size_t)pr * sizeof(float));
    }

    GemvCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ctx.lut = &lut;
    ctx.pr = pr;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / FTQ_TILE_DIM;
    ctx.x_rot = x_use;
    ctx.y_rot = y_use;
    ctx.keep_padded_rows = rot_out;

    run_pfor(exec, gemv_tile_row_task, &ctx, pr / FTQ_TILE_DIM);

    if (rot_out) {
        kt.fwht128_f32(y_use, pr / FTQ_FWHT_BLOCK, t->signs_out, 0);
    }
    if (pad_y) {
        std::memcpy(y, y_use, (size_t)t->fmt.rows * sizeof(float));
    }
    if (own_scratch) std::free(scratch);
    return FTQ_OK;
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_gemv_f32(const ftq_tensor *t, const float *x, float *y, const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    ftq_internal::PairLutF32 lut{};
    ftq_internal::resolve_lut_f32(t, lut);
    return gemv_f32_validated(t, lut, x, y, exec);
}

FTQ_API ftq_status ftq_gemm_f32(const ftq_tensor *t, uint32_t batch,
                                const float *x, ptrdiff_t x_row_stride_bytes,
                                float *y, ptrdiff_t y_row_stride_bytes,
                                const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (t->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    st = ftq_internal::validate_row_stride_bytes(x_row_stride_bytes, sizeof(float), t->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(y_row_stride_bytes, sizeof(float), t->fmt.rows, batch);
    if (st != FTQ_OK) return st;

    const uint64_t span_x_b = (uint64_t)(batch - 1u) * (uint64_t)x_row_stride_bytes + (uint64_t)t->fmt.cols * sizeof(float);
    const uint64_t span_y_b = (uint64_t)(batch - 1u) * (uint64_t)y_row_stride_bytes + (uint64_t)t->fmt.rows * sizeof(float);
    const bool xy_overlap = ftq_internal::byte_ranges_overlap(
        (uint64_t)(uintptr_t)x, span_x_b, (uint64_t)(uintptr_t)y, span_y_b);

    float *tmp_y = nullptr;
    if (xy_overlap) {
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)t->fmt.rows, &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        tmp_y = static_cast<float *>(std::malloc(tmp_bytes));
        if (!tmp_y) return FTQ_ERROR_OUT_OF_MEMORY;
    }

    ftq_internal::PairLutF32 lut{};
    ftq_internal::resolve_lut_f32(t, lut);

    for (uint32_t b = 0; b < batch; b++) {
        const float *xb = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(x) + (ptrdiff_t)b * x_row_stride_bytes);
        float *yb = xy_overlap
            ? (tmp_y + (size_t)b * t->fmt.rows)
            : reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
        st = gemv_f32_validated(t, lut, xb, yb, exec);
        if (st != FTQ_OK) {
            std::free(tmp_y);
            return st;
        }
    }

    if (xy_overlap) {
        const size_t row_bytes = (size_t)t->fmt.rows * sizeof(float);
        for (uint32_t b = 0; b < batch; b++) {
            const float *src_b = tmp_y + (size_t)b * t->fmt.rows;
            float *dst_b = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
            std::memcpy(dst_b, src_b, row_bytes);
        }
        std::free(tmp_y);
    }
    return FTQ_OK;
}

} // extern "C"

namespace {

static inline ftq_status validate_dense_bias_cpu(
    uint32_t kind, const void *ptr, uint64_t row_stride, uint64_t tok_stride,
    uint32_t out_rows, uint64_t *out_eff_stride) {
    *out_eff_stride = 0ull;
    if (kind == FTQ_BIAS_NONE) {
        if (ptr != nullptr || row_stride != 0ull || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if (ptr == nullptr || tok_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
    if (kind == FTQ_BIAS_BCAST) {
        if (row_stride != 0ull) return FTQ_ERROR_INVALID_ARG;
        return FTQ_OK;
    }
    if ((row_stride & 3ull) != 0ull) return FTQ_ERROR_BAD_ALIGNMENT;
    uint64_t min_b = (uint64_t)out_rows * sizeof(float);
    uint64_t eff = (row_stride == 0ull) ? min_b : row_stride;
    if (eff < min_b) return FTQ_ERROR_INVALID_ARG;
    if (eff > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_BAD_SHAPE;
    *out_eff_stride = eff;
    return FTQ_OK;
}

static inline ftq_status dense_bias_span_cpu(
    uint32_t kind, uint64_t eff_stride, uint32_t out_rows, uint32_t batch, uint64_t *out_span) {
    *out_span = 0ull;
    if (kind == FTQ_BIAS_NONE) return FTQ_OK;
    uint64_t min_b = (uint64_t)out_rows * sizeof(float);
    if (kind == FTQ_BIAS_BCAST) {
        *out_span = min_b;
        return FTQ_OK;
    }
    if (batch > 1u && (uint64_t)(batch - 1u) > (UINT64_MAX - min_b) / eff_stride) return FTQ_ERROR_BAD_SHAPE;
    uint64_t span = (batch > 1u ? (uint64_t)(batch - 1u) * eff_stride : 0ull) + min_b;
    if (span > (uint64_t)PTRDIFF_MAX) return FTQ_ERROR_BAD_SHAPE;
    *out_span = span;
    return FTQ_OK;
}

static inline float load_dense_bias_elem(
    const void *bias_ptr, uint32_t kind, uint64_t eff_stride, uint32_t b, uint32_t r) {
    if (kind == FTQ_BIAS_NONE) return 0.0f;
    const uint8_t *base = static_cast<const uint8_t *>(bias_ptr);
    if (kind == FTQ_BIAS_BCAST) {
        return reinterpret_cast<const float *>(base)[r];
    }
    const float *row = reinterpret_cast<const float *>(base + (size_t)b * (size_t)eff_stride);
    return row[r];
}

static inline float apply_glu_f32_cpu(uint32_t glu_op, float g, float u, float alpha, float limit) {
    switch (glu_op) {
        case FTQ_GLU_SWIGLU:
            return (g / (1.0f + std::exp(-g))) * u;
        case FTQ_GLU_GEGLU:
            return 0.5f * g * (1.0f + std::tanh(0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g))) * u;
        case FTQ_GLU_GEGLU_ERF:
            return 0.5f * g * (1.0f + std::erf(g * 0.70710678118654752440f)) * u;
        case FTQ_GLU_SWIGLU_OAI: {
            float a = (alpha != 0.0f) ? alpha : 1.702f;
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = std::fmin(g, lim);
            u = std::fmax(std::fmin(u, lim), -lim);
            return (g / (1.0f + std::exp(-g * a))) * (1.0f + u);
        }
        case FTQ_GLU_SWIGLU_CLAMP: {
            float lim = (limit != 0.0f) ? limit : 7.0f;
            g = std::fmin(g, lim);
            u = std::fmax(std::fmin(u, lim), -lim);
            return (g / (1.0f + std::exp(-g))) * u;
        }
        case FTQ_GLU_SITU: {
            float act = (alpha * std::tanh(g * (1.0f / alpha))) * (1.0f / (1.0f + std::exp(-g)));
            float lin = (limit > 0.0f) ? (limit * std::tanh(u * (1.0f / limit))) : u;
            return act * lin;
        }
        default:
            return u;
    }
}

} // namespace

extern "C" {

FTQ_API ftq_status ftq_gemm_f32_with_epilogue(
    const ftq_tensor *w, const ftq_tensor *w_gate, uint32_t batch,
    const float *x, ptrdiff_t x_row_stride_bytes,
    const void *bias, const void *gate_bias,
    const ftq_epilogue_desc *epilogue,
    float *y, ptrdiff_t y_row_stride_bytes,
    const ftq_exec *exec) {
    if (epilogue == nullptr) {
        if (w_gate != nullptr || bias != nullptr || gate_bias != nullptr) return FTQ_ERROR_INVALID_ARG;
        return ftq_gemm_f32(w, batch, x, x_row_stride_bytes, y, y_row_stride_bytes, exec);
    }

    ftq_status st = ftq_tensor_validate(w);
    if (st != FTQ_OK) return st;
    if (w->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;

    static_assert(sizeof(ftq_epilogue_desc) == 64u, "ftq_epilogue_desc must be 64 bytes");
    if (epilogue->struct_size < 64u || epilogue->struct_size > 4096u) return FTQ_ERROR_ABI_MISMATCH;
    const uint8_t *raw_ep = reinterpret_cast<const uint8_t *>(epilogue);
    for (uint32_t i = 64u; i < epilogue->struct_size; ++i) {
        if (raw_ep[i] != 0u) return FTQ_ERROR_UNSUPPORTED;
    }
    const uint32_t known_flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED |
                                 FTQ_EPILOGUE_EXT_UP;
    if ((epilogue->flags & ~known_flags) != 0u) return FTQ_ERROR_UNSUPPORTED;
    if ((epilogue->flags & FTQ_EPILOGUE_PACKED_SWAPPED) && !(epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    if (epilogue->glu_op > FTQ_GLU_SITU) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->glu_op == FTQ_GLU_SITU &&
        !(std::isfinite(epilogue->glu_alpha) && epilogue->glu_alpha > 0.0f &&
          std::isfinite(epilogue->glu_limit) && epilogue->glu_limit >= 0.0f)) {
        return FTQ_ERROR_INVALID_ARG;
    }
    if (epilogue->bias_dtype != 0u && epilogue->bias_dtype != FTQ_ACT_DTYPE_FP32) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->bias_kind > FTQ_BIAS_EXPERT || epilogue->gate_bias_kind > FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;
    if (epilogue->bias_kind == FTQ_BIAS_EXPERT || epilogue->gate_bias_kind == FTQ_BIAS_EXPERT) return FTQ_ERROR_UNSUPPORTED;

    const bool is_packed = (epilogue->flags & FTQ_EPILOGUE_PACKED_GATE_UP) != 0u;
    const bool is_swapped = (epilogue->flags & FTQ_EPILOGUE_PACKED_SWAPPED) != 0u;
    const bool external_up = (epilogue->flags & FTQ_EPILOGUE_EXT_UP) != 0u;
    if (external_up && (is_packed || epilogue->glu_op == FTQ_GLU_NONE ||
                        epilogue->bias_kind == FTQ_BIAS_NONE || epilogue->gate_bias_kind != FTQ_BIAS_NONE)) {
        return FTQ_ERROR_UNSUPPORTED;
    }
    uint32_t out_rows = w->fmt.rows;
    if (epilogue->glu_op == FTQ_GLU_NONE || external_up) {
        if (is_packed) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate != nullptr || epilogue->gate_bias_kind != FTQ_BIAS_NONE || gate_bias != nullptr) {
            return FTQ_ERROR_INVALID_ARG;
        }
    } else if (is_packed) {
        if (w_gate != nullptr) return FTQ_ERROR_INVALID_ARG;
        if ((w->fmt.rows & 1u) != 0u || w->fmt.rows < 2u) return FTQ_ERROR_BAD_SHAPE;
        out_rows = w->fmt.rows / 2u;
    } else {
        if (w_gate == nullptr) return FTQ_ERROR_INVALID_ARG;
        st = ftq_tensor_validate(w_gate);
        if (st != FTQ_OK) return st;
        if (w_gate->fmt.flags & FTQ_FLAG_ROW_TILE) return FTQ_ERROR_UNSUPPORTED;
        if (w_gate->fmt.rows != w->fmt.rows || w_gate->fmt.cols != w->fmt.cols) return FTQ_ERROR_BAD_SHAPE;
    }

    uint64_t eff_bias_stride = 0ull, eff_gbias_stride = 0ull;
    st = validate_dense_bias_cpu(epilogue->bias_kind, bias, epilogue->bias_row_stride_bytes,
                                 epilogue->bias_token_stride_bytes, out_rows, &eff_bias_stride);
    if (st != FTQ_OK) return st;
    st = validate_dense_bias_cpu(epilogue->gate_bias_kind, gate_bias, epilogue->gate_bias_row_stride_bytes,
                                 epilogue->gate_bias_token_stride_bytes, out_rows, &eff_gbias_stride);
    if (st != FTQ_OK) return st;

    if (batch > UINT32_MAX - 15u) return FTQ_ERROR_BAD_SHAPE;
    if (batch == 0u) return FTQ_OK;
    if (!x || !y) return FTQ_ERROR_INVALID_ARG;
    st = ftq_internal::validate_row_stride_bytes(x_row_stride_bytes, sizeof(float), w->fmt.cols, batch);
    if (st != FTQ_OK) return st;
    st = ftq_internal::validate_row_stride_bytes(y_row_stride_bytes, sizeof(float), out_rows, batch);
    if (st != FTQ_OK) return st;

    const uint64_t span_x_b = (uint64_t)(batch - 1u) * (uint64_t)x_row_stride_bytes + (uint64_t)w->fmt.cols * sizeof(float);
    const uint64_t span_y_b = (uint64_t)(batch - 1u) * (uint64_t)y_row_stride_bytes + (uint64_t)out_rows * sizeof(float);
    uint64_t span_bias_b = 0ull, span_gbias_b = 0ull;
    st = dense_bias_span_cpu(epilogue->bias_kind, eff_bias_stride, out_rows, batch, &span_bias_b);
    if (st != FTQ_OK) return st;
    st = dense_bias_span_cpu(epilogue->gate_bias_kind, eff_gbias_stride, out_rows, batch, &span_gbias_b);
    if (st != FTQ_OK) return st;

    if (bias != nullptr && ftq_internal::ranges_overlap(bias, span_bias_b, y, span_y_b)) {
        const bool exact_inplace = (bias == static_cast<const void *>(y)) &&
                                   (epilogue->bias_kind == FTQ_BIAS_FULL) &&
                                   (epilogue->glu_op == FTQ_GLU_NONE || external_up) &&
                                   (eff_bias_stride == (uint64_t)y_row_stride_bytes);
        if (!exact_inplace) return FTQ_ERROR_INVALID_ARG;
    }
    if (gate_bias != nullptr && ftq_internal::ranges_overlap(gate_bias, span_gbias_b, y, span_y_b)) {
        return FTQ_ERROR_INVALID_ARG;
    }

    const bool xy_overlap = ftq_internal::ranges_overlap(x, span_x_b, y, span_y_b);
    if (epilogue->glu_op == FTQ_GLU_NONE || external_up) {
        // In external-up mode GEMM produces the gate and the bias buffer supplies u.
        const auto combine = [&](float value, uint32_t b, uint32_t r) {
            float u = load_dense_bias_elem(bias, epilogue->bias_kind, eff_bias_stride, b, r);
            return external_up ? apply_glu_f32_cpu(epilogue->glu_op, value, u, epilogue->glu_alpha,
                                                  epilogue->glu_limit) : value + u;
        };
        const bool inplace_bias = (epilogue->bias_kind == FTQ_BIAS_FULL && bias == static_cast<const void *>(y));
        if (!xy_overlap && !inplace_bias) {
            st = ftq_gemm_f32(w, batch, x, x_row_stride_bytes, y, y_row_stride_bytes, exec);
            if (st != FTQ_OK) return st;
            if (epilogue->bias_kind != FTQ_BIAS_NONE) {
                for (uint32_t b = 0u; b < batch; ++b) {
                    float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
                    for (uint32_t r = 0u; r < out_rows; ++r) {
                        yb[r] = combine(yb[r], b, r);
                    }
                }
            }
            return FTQ_OK;
        }
        size_t tmp_elems = 0u, tmp_bytes = 0u;
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)out_rows, &tmp_elems) ||
            !ftq_internal::safe_mul_size(tmp_elems, sizeof(float), &tmp_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
        float *tmp_y = static_cast<float *>(std::malloc(tmp_bytes));
        if (!tmp_y) return FTQ_ERROR_OUT_OF_MEMORY;
        st = ftq_gemm_f32(w, batch, x, x_row_stride_bytes, tmp_y, (ptrdiff_t)((size_t)out_rows * sizeof(float)), exec);
        if (st == FTQ_OK) {
            for (uint32_t b = 0u; b < batch; ++b) {
                const float *src_b = tmp_y + (size_t)b * out_rows;
                float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
                for (uint32_t r = 0u; r < out_rows; ++r) {
                    yb[r] = combine(src_b[r], b, r);
                }
            }
        }
        std::free(tmp_y);
        return st;
    }

    size_t wu_elems = 0u, wu_bytes = 0u, wg_elems = 0u, wg_bytes = 0u, total_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)w->fmt.rows, &wu_elems) ||
        !ftq_internal::safe_mul_size(wu_elems, sizeof(float), &wu_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (!is_packed) {
        if (!ftq_internal::safe_mul_size((size_t)batch, (size_t)out_rows, &wg_elems) ||
            !ftq_internal::safe_mul_size(wg_elems, sizeof(float), &wg_bytes)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    if (!ftq_internal::safe_add_size(wu_bytes, wg_bytes, &total_bytes)) return FTQ_ERROR_BAD_SHAPE;
    float *tmp_wu = nullptr;
    bool own_wu = false;
    ftq_exec sub_exec_storage{};
    const ftq_exec *sub_exec = exec;
    if (exec && exec->ws && exec->ws_bytes >= total_bytes && (((uintptr_t)exec->ws & 3u) == 0u)) {
        tmp_wu = static_cast<float *>(exec->ws);
        /* Advance remaining workspace (aligned to 16B) for inner gemv_f32_validated if padded/rotated. */
        size_t used_aligned = (total_bytes + 15u) & ~size_t(15u);
        sub_exec_storage = *exec;
        if (exec->ws_bytes > used_aligned) {
            sub_exec_storage.ws = static_cast<uint8_t *>(exec->ws) + used_aligned;
            sub_exec_storage.ws_bytes = exec->ws_bytes - used_aligned;
        } else {
            sub_exec_storage.ws = nullptr;
            sub_exec_storage.ws_bytes = 0u;
        }
        sub_exec = &sub_exec_storage;
    } else {
        tmp_wu = static_cast<float *>(std::malloc(total_bytes));
        if (!tmp_wu) return FTQ_ERROR_OUT_OF_MEMORY;
        own_wu = true;
    }
    float *tmp_wg = is_packed ? nullptr : (tmp_wu + wu_elems);

    st = ftq_gemm_f32(w, batch, x, x_row_stride_bytes, tmp_wu, (ptrdiff_t)((size_t)w->fmt.rows * sizeof(float)), sub_exec);
    if (st == FTQ_OK && !is_packed) {
        st = ftq_gemm_f32(w_gate, batch, x, x_row_stride_bytes, tmp_wg, (ptrdiff_t)((size_t)out_rows * sizeof(float)), sub_exec);
    }
    if (st == FTQ_OK) {
        const uint32_t g_off = is_packed ? (is_swapped ? out_rows : 0u) : 0u;
        const uint32_t u_off = is_packed ? (is_swapped ? 0u : out_rows) : 0u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const float *wu_b = tmp_wu + (size_t)b * w->fmt.rows;
            const float *wg_b = is_packed ? wu_b : (tmp_wg + (size_t)b * out_rows);
            float *yb = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(y) + (ptrdiff_t)b * y_row_stride_bytes);
            for (uint32_t r = 0u; r < out_rows; ++r) {
                float g = wg_b[g_off + r] + load_dense_bias_elem(gate_bias, epilogue->gate_bias_kind, eff_gbias_stride, b, r);
                float u = wu_b[u_off + r] + load_dense_bias_elem(bias, epilogue->bias_kind, eff_bias_stride, b, r);
                yb[r] = apply_glu_f32_cpu(epilogue->glu_op, g, u, epilogue->glu_alpha, epilogue->glu_limit);
            }
        }
    }
    if (own_wu) std::free(tmp_wu);
    return st;
}

} // extern "C"

namespace {
struct GetRowsCtx {
    const ftq_tensor *t;
    const ftq_internal::KernelTable *kt;
    ftq_internal::PairLutF32 lut;
    const int32_t *row_ids;
    float *dst_f32;
    uint16_t *dst_u16;
    ptrdiff_t dst_stride_elems;
    uint32_t pc;
    uint32_t tiles_per_row;
    bool row_tile;
    bool need_rot_in;
    bool need_rot_out;
    float *worker_scratch;
    size_t per_worker_floats;
    uint32_t n_workers;
};

static void get_rows_task(void *vctx, uint32_t begin, uint32_t end, uint32_t worker_id) {
    auto *c = static_cast<GetRowsCtx *>(vctx);
    const uint32_t wid = (c->n_workers > 0u) ? (worker_id % c->n_workers) : 0u;
    float *wbuf = c->worker_scratch + (size_t)wid * c->per_worker_floats;
    const uint32_t valid_cols = c->t->fmt.cols;
    const uint32_t decode_cols = c->need_rot_in ? c->pc : valid_cols;

    for (uint32_t idx = begin; idx < end; ++idx) {
        const uint32_t row = (uint32_t)c->row_ids[idx];
        const float *src_row = wbuf;
        if (c->row_tile) {
            TileRowInfo ri = get_tile_row_info(c->t, row, c->tiles_per_row);
            float scale = ftq_internal::load_row_scale(c->t, row);
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; ++tc) {
                uint32_t col0 = tc * FTQ_ROW_TILE_COLS;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_ROW_TILE_COLS <= decode_cols) ? FTQ_ROW_TILE_COLS : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                decode_row128_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes, ri.nc, ri.fine_bits,
                                       ri.fine_delta, c->lut, scale, wbuf + col0, vcols);
            }
            if (c->need_rot_in) {
                c->kt->fwht128_f32(wbuf, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
        } else if (!c->need_rot_out) {
            const uint32_t tr = row / FTQ_TILE_DIM;
            const uint32_t r_in_tile = row % FTQ_TILE_DIM;
            const uint32_t row0 = tr * FTQ_TILE_DIM;
            TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
            float scales[16];
            for (uint32_t r = 0; r <= r_in_tile; ++r) {
                scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
            }
            const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
            for (uint32_t tc = 0; tc < c->tiles_per_row; ++tc) {
                uint32_t col0 = tc * FTQ_TILE_DIM;
                uint32_t vcols = (col0 < decode_cols)
                    ? ((col0 + FTQ_TILE_DIM <= decode_cols) ? FTQ_TILE_DIM : (decode_cols - col0))
                    : 0u;
                if (vcols == 0u) continue;
                c->kt->decode_tile_f32(tr_ptr + (size_t)tc * ri.tile_bytes,
                                       ri.nc, ri.fine_bits, ri.fine_delta, c->lut, scales,
                                       wbuf + col0, (ptrdiff_t)c->pc, r_in_tile + 1u, vcols);
            }
            float *target_row = wbuf + (size_t)r_in_tile * c->pc;
            if (c->need_rot_in) {
                c->kt->fwht128_f32(target_row, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            src_row = target_row;
        } else {
            float *row_out = wbuf;
            float *blk_buf = wbuf + c->pc;
            const uint32_t rb = row / FTQ_FWHT_BLOCK;
            const uint32_t r_in_blk = row % FTQ_FWHT_BLOCK;
            const uint32_t tr_blk = rb * 8u;
            const uint32_t n_cb = (c->tiles_per_row + 7u) / 8u;
            float col_tmp[FTQ_FWHT_BLOCK];
            for (uint32_t cb = 0; cb < n_cb; ++cb) {
                const uint32_t tc_blk = cb * 8u;
                const uint32_t n_tc = (c->tiles_per_row - tc_blk < 8u) ? (c->tiles_per_row - tc_blk) : 8u;
                const uint32_t blk_cols = n_tc * FTQ_TILE_DIM;
                for (uint32_t lt = 0; lt < 8u; ++lt) {
                    const uint32_t tr = tr_blk + lt;
                    const uint32_t row0 = tr * FTQ_TILE_DIM;
                    const TileRowInfo ri = get_tile_row_info(c->t, tr, c->tiles_per_row);
                    float scales[16];
                    for (uint32_t r = 0; r < 16u; ++r) {
                        scales[r] = ftq_internal::load_row_scale(c->t, row0 + r);
                    }
                    const uint8_t *tr_ptr = c->t->payload + ri.byte_offset;
                    float *dst_tr = blk_buf + (size_t)lt * FTQ_TILE_DIM * blk_cols;
                    for (uint32_t tc = 0; tc < n_tc; ++tc) {
                        c->kt->decode_tile_f32(tr_ptr + (size_t)(tc_blk + tc) * ri.tile_bytes,
                                               ri.nc, ri.fine_bits, ri.fine_delta, c->lut, scales,
                                               dst_tr + (size_t)tc * FTQ_TILE_DIM, (ptrdiff_t)blk_cols, 16u, 16u);
                    }
                }
                const uint8_t *s_out = c->t->signs_out ? (c->t->signs_out + rb * 16u) : nullptr;
                for (uint32_t col = 0; col < blk_cols; ++col) {
                    for (uint32_t r = 0; r < FTQ_FWHT_BLOCK; ++r) {
                        col_tmp[r] = blk_buf[(size_t)r * blk_cols + col];
                    }
                    c->kt->fwht128_f32(col_tmp, 1u, s_out, 0);
                    row_out[tc_blk * FTQ_TILE_DIM + col] = col_tmp[r_in_blk];
                }
            }
            if (c->need_rot_in) {
                c->kt->fwht128_f32(row_out, c->pc / FTQ_FWHT_BLOCK, c->t->signs_in, 0);
            }
            src_row = row_out;
        }

        if (c->dst_f32) {
            float *out_row = c->dst_f32 + (ptrdiff_t)idx * c->dst_stride_elems;
            std::memcpy(out_row, src_row, (size_t)valid_cols * sizeof(float));
        } else {
            uint16_t *out_row = c->dst_u16 + (ptrdiff_t)idx * c->dst_stride_elems;
            if (c->kt->f32_to_f16_row) {
                c->kt->f32_to_f16_row(src_row, out_row, valid_cols);
            } else {
                for (uint32_t col = 0; col < valid_cols; ++col) {
                    out_row[col] = ftq_internal::fp32_to_fp16(src_row[col]);
                }
            }
        }
    }
}

static ftq_status get_rows_impl(const ftq_tensor *t, const int32_t *row_ids, uint32_t n_rows,
                                float *dst_f32, uint16_t *dst_u16, ptrdiff_t dst_row_stride_bytes,
                                const ftq_exec *exec) {
    ftq_status st = ftq_tensor_validate(t);
    if (st != FTQ_OK) return st;
    if (exec && exec->pfor && exec->n_workers == 0u) return FTQ_ERROR_INVALID_ARG;
    if (n_rows == 0u) return FTQ_OK;
    if (!row_ids || (!dst_f32 && !dst_u16)) return FTQ_ERROR_INVALID_ARG;

    const size_t elem_sz = dst_u16 ? sizeof(uint16_t) : sizeof(float);
    const ptrdiff_t stride_b = (dst_row_stride_bytes == 0)
        ? (ptrdiff_t)((size_t)t->fmt.cols * elem_sz)
        : dst_row_stride_bytes;
    st = ftq_internal::validate_row_stride_bytes(stride_b, elem_sz, t->fmt.cols, n_rows);
    if (st != FTQ_OK) return st;

    void *dst_ptr = dst_f32 ? static_cast<void *>(dst_f32) : static_cast<void *>(dst_u16);
    const size_t ids_bytes = (size_t)n_rows * sizeof(int32_t);
    size_t span_dst_elems = 0u, dst_bytes = 0u;
    const size_t stride_elems_sz = (size_t)(stride_b / (ptrdiff_t)elem_sz);
    if (!ftq_internal::safe_mul_size((size_t)(n_rows - 1u), stride_elems_sz, &span_dst_elems) ||
        !ftq_internal::safe_add_size(span_dst_elems, (size_t)t->fmt.cols, &span_dst_elems) ||
        !ftq_internal::safe_mul_size(span_dst_elems, elem_sz, &dst_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }
    if (ftq_internal::ranges_overlap(row_ids, ids_bytes, dst_ptr, dst_bytes) ||
        ftq_internal::ranges_overlap(t->payload, (size_t)t->payload_bytes, dst_ptr, dst_bytes) ||
        ftq_internal::ranges_overlap(t->scales, (size_t)t->scales_bytes, dst_ptr, dst_bytes) ||
        (t->signs_in && ftq_internal::ranges_overlap(t->signs_in, (size_t)ftq_internal::padded_cols_for(t->fmt) / 8u, dst_ptr, dst_bytes)) ||
        (t->signs_out && ftq_internal::ranges_overlap(t->signs_out, (size_t)ftq_internal::padded_rows_for(t->fmt) / 8u, dst_ptr, dst_bytes))) {
        return FTQ_ERROR_INVALID_ARG;
    }

    for (uint32_t i = 0; i < n_rows; ++i) {
        if (row_ids[i] < 0 || (uint32_t)row_ids[i] >= t->fmt.rows) return FTQ_ERROR_INVALID_ARG;
    }

    const uint32_t pc = ftq_internal::padded_cols_for(t->fmt);
    const bool row_tile = (t->fmt.flags & FTQ_FLAG_ROW_TILE) != 0u;
    const bool need_rot_in = (t->fmt.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    const bool need_rot_out = !row_tile && ((t->fmt.flags & FTQ_FLAG_ROT_OUT_128) != 0u);
    const uint32_t nw = (exec && exec->pfor && exec->n_workers > 1u) ? exec->n_workers : 1u;

    size_t per_worker_floats = 0u;
    if (row_tile) {
        per_worker_floats = (size_t)pc;
    } else if (!need_rot_out) {
        if (!ftq_internal::safe_mul_size((size_t)FTQ_TILE_DIM, (size_t)pc, &per_worker_floats)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    } else {
        if (!ftq_internal::safe_add_size((size_t)pc, (size_t)FTQ_FWHT_BLOCK * FTQ_FWHT_BLOCK, &per_worker_floats)) {
            return FTQ_ERROR_BAD_SHAPE;
        }
    }
    size_t tot_floats = 0u, scratch_bytes = 0u;
    if (!ftq_internal::safe_mul_size((size_t)nw, per_worker_floats, &tot_floats) ||
        !ftq_internal::safe_mul_size(tot_floats, sizeof(float), &scratch_bytes)) {
        return FTQ_ERROR_BAD_SHAPE;
    }

    float *scratch = static_cast<float *>(std::malloc(scratch_bytes));
    if (!scratch) return FTQ_ERROR_OUT_OF_MEMORY;

    const auto &kt = ftq_internal::get_kernels();
    GetRowsCtx ctx{};
    ctx.t = t;
    ctx.kt = &kt;
    ftq_internal::resolve_lut_f32(t, ctx.lut);
    ctx.row_ids = row_ids;
    ctx.dst_f32 = dst_f32;
    ctx.dst_u16 = dst_u16;
    ctx.dst_stride_elems = stride_b / (ptrdiff_t)elem_sz;
    ctx.pc = pc;
    ctx.tiles_per_row = pc / (row_tile ? FTQ_ROW_TILE_COLS : FTQ_TILE_DIM);
    ctx.row_tile = row_tile;
    ctx.need_rot_in = need_rot_in;
    ctx.need_rot_out = need_rot_out;
    ctx.worker_scratch = scratch;
    ctx.per_worker_floats = per_worker_floats;
    ctx.n_workers = nw;

    run_pfor(exec, get_rows_task, &ctx, n_rows);
    std::free(scratch);
    return FTQ_OK;
}
} // namespace

extern "C" {

FTQ_API ftq_status ftq_get_rows_f32(const ftq_tensor *tensor,
                                    const int32_t *row_ids, uint32_t n_rows,
                                    float *dst, ptrdiff_t dst_row_stride_bytes,
                                    const ftq_exec *exec) {
    return get_rows_impl(tensor, row_ids, n_rows, dst, nullptr, dst_row_stride_bytes, exec);
}

FTQ_API ftq_status ftq_get_rows_f16(const ftq_tensor *tensor,
                                    const int32_t *row_ids, uint32_t n_rows,
                                    uint16_t *dst, ptrdiff_t dst_row_stride_bytes,
                                    const ftq_exec *exec) {
    return get_rows_impl(tensor, row_ids, n_rows, nullptr, dst, dst_row_stride_bytes, exec);
}

} // extern "C"
