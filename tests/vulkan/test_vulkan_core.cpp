// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"
#include "ftq/ftq_vulkan.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {
float fp16_to_f32_local(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 31u;
    uint32_t mant = h & 1023u;
    uint32_t bits;
    if (exp == 31u) bits = sign | 0x7F800000u | (mant << 13);
    else if (exp != 0u) bits = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant == 0u) bits = sign;
    else {
        exp = 113u;
        while ((mant & 1024u) == 0u) { mant <<= 1; exp--; }
        bits = sign | (exp << 23) | ((mant & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16_local(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t  exp  = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

ftq::OwnedTensor make_synthetic_tensor(uint32_t rows, uint32_t cols, uint16_t rate_q3,
                                       uint32_t flags, uint8_t lut_kind, uint8_t scale_kind,
                                       uint32_t seed) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, cols, rate_q3);
    t.fmt.flags = flags;
    t.fmt.lut_kind = (lut_kind == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind(rate_q3) : lut_kind;
    t.fmt.scale_kind = scale_kind;

    ftq_buffer_sizes sz{};
    ftq::check(ftq_encode_sizes(&t.fmt, nullptr, &sz));
    t.payload.resize(sz.payload_bytes);
    t.scales.resize(sz.scales_bytes);
    if (sz.signs_in_bytes) t.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) t.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) t.row_meta.resize(sz.row_meta_entries);

    uint32_t st = seed ^ 0x9e3779b9u;
    auto next_u32 = [&]() -> uint32_t {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        return st;
    };
    for (size_t i = 0; i < t.payload.size(); ++i) t.payload[i] = uint8_t(next_u32() & 0xFFu);
    if (scale_kind == FTQ_SCALE_FP32) {
        size_t nf = t.scales.size() / sizeof(float);
        auto *fp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < nf; ++i) fp[i] = 0.25f + 0.05f * float(next_u32() & 31u);
    } else {
        size_t nh = t.scales.size() / sizeof(uint16_t);
        auto *hp = reinterpret_cast<uint16_t *>(t.scales.data());
        for (size_t i = 0; i < nh; ++i) hp[i] = f32_to_fp16_local(0.25f + 0.05f * float(next_u32() & 31u));
    }
    for (size_t i = 0; i < t.signs_in.size(); ++i) t.signs_in[i] = uint8_t(next_u32() & 0xFFu);
    for (size_t i = 0; i < t.signs_out.size(); ++i) t.signs_out[i] = uint8_t(next_u32() & 0xFFu);
    return t;
}

void ref_fwht128_f32(float *x, const uint8_t *signs16, bool pre_sign) {
    if (signs16 && pre_sign) {
        for (int i = 0; i < 128; ++i) {
            if ((signs16[i >> 3] >> (i & 7)) & 1u) x[i] = -x[i];
        }
    }
    for (int step = 1; step < 128; step <<= 1) {
        for (int base = 0; base < 128; base += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = x[base + j];
                float b = x[base + j + step];
                x[base + j] = a + b;
                x[base + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
    if (signs16 && !pre_sign) {
        for (int i = 0; i < 128; ++i) {
            if ((signs16[i >> 3] >> (i & 7)) & 1u) x[i] = -x[i];
        }
    }
}

uint32_t find_host_coherent_mem(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct ExtHostBuf {
    VkDevice dev = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;

        ExtHostBuf() = default;
        bool init(VkPhysicalDevice pd, VkDevice d, VkDeviceSize sz, const VkPhysicalDeviceMemoryProperties &mp) {
        (void)pd;
        dev = d;
        size = sz;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, buf, &mr);
        uint32_t mt = find_host_coherent_mem(mp, mr.memoryTypeBits);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS) return false;
        if (vkMapMemory(dev, mem, 0, sz, 0, &mapped) != VK_SUCCESS) return false;
        std::memset(mapped, 0, size_t(sz));
        return true;
    }
    ~ExtHostBuf() {
        if (dev != VK_NULL_HANDLE) {
            if (mapped) vkUnmapMemory(dev, mem);
            if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
            if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
        }
    }
};
} // namespace

int ftq_test_vulkan_core(void) {
    ftq::ThreadPool pool(4);
    ftq_vulkan_ctx *vctx = nullptr;
    ftq_status vst = ftq_vulkan_create(-1, &vctx);
    if (vst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
        printf("[SKIP] Vulkan GPU unavailable (FTQ_ALLOW_NO_GPU=1)\n");
        return 0;
    }
    CHECK(vst == FTQ_OK && vctx != nullptr, "ftq_vulkan_create");

    ftq_vulkan_device_info dinfo{};
    dinfo.struct_size = sizeof(dinfo);
    CHECK(ftq_vulkan_get_device_info(vctx, &dinfo) == FTQ_OK, "ftq_vulkan_get_device_info");
    printf("[INFO] Vulkan GPU: %s (subgroup=%u, shmem=%u, push_desc=%u, fp16=%u, int8=%u, uma=%u)\n",
           dinfo.device_name, dinfo.subgroup_size, dinfo.max_compute_shared_memory_size,
           dinfo.active_features.push_descriptor, dinfo.active_features.shader_float16,
           dinfo.active_features.shader_int8, dinfo.is_uma);

    const uint32_t R = 128, C = 256;
    std::vector<float> W, x;
    ftq_test::make_bench_data(R, C, W, x);

    /* 1. Full 57-rate sweep (8..64) + all 4 LUTs + F16/F32 scales + odd shapes + all 4 rotation flags */
    for (uint16_t q3 = FTQ_RATE_Q3_MIN; q3 <= FTQ_RATE_Q3_MAX; ++q3) {
        uint8_t lk = static_cast<uint8_t>(q3 & 3u);
        uint8_t sk = (q3 & 1u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16;
        uint32_t flg = 0u;
        if (q3 % 5u == 1u) flg = FTQ_FLAG_ROT_IN_128;
        else if (q3 % 5u == 2u) flg = FTQ_FLAG_ROT_OUT_128;
        else if (q3 % 5u == 3u) flg = FTQ_FLAG_ROT_BOTH_128;
        bool is_key = (q3 == 8u || q3 == 16u || q3 == 20u || q3 == 24u || q3 == 32u || q3 == 40u || q3 == 48u || q3 == 64u);
        uint32_t mR = is_key ? ((q3 == 8u) ? 50u : ((q3 == 16u || q3 == 32u) ? 17u : R)) : 32u;
        uint32_t mC = is_key ? ((q3 == 8u) ? 70u : ((q3 == 16u || q3 == 32u) ? 19u : C)) : 32u;
        if (flg != 0u && !is_key) { mR = 128u; mC = 128u; }
        if (flg != 0u && (mR < 64u || mC < 64u)) { mR = R; mC = C; }

        ftq::OwnedTensor enc;
        if (q3 == 8u || q3 == 16u || q3 == 24u || q3 == 32u) {
            if (q3 == 8u)       { mR = 128u; mC = 128u; }
            else if (q3 == 16u) { mR = 32u;  mC = 128u; }
            else if (q3 == 24u) { mR = 17u;  mC = 19u;  }
            else                { mR = 128u; mC = 32u;  }
            enc = ftq::encode_f32(W.data(), mR, mC, q3, flg, FTQ_QUALITY_FAST, &pool, nullptr, lk, sk);
        } else {
            enc = make_synthetic_tensor(mR, mC, q3, flg, lk, sk, 1000u + q3);
        }
        auto tv = enc.view();
        ftq_vulkan_tensor *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vulkan_tensor_create");

        /* KEEP_ROTATED decode must be bit-identical to CPU */
        std::vector<float> cpu_rot((size_t)mR * mC), gpu_rot((size_t)mR * mC);
        CHECK(ftq_decode_f32(&tv, 0, 0, cpu_rot.data(), (ptrdiff_t)mC * sizeof(float),
                             FTQ_DECODE_KEEP_ROTATED, nullptr) == FTQ_OK, "cpu dec rot");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_rot.data(), FTQ_DECODE_KEEP_ROTATED) == FTQ_OK, "vk dec rot");
        CHECK(std::memcmp(cpu_rot.data(), gpu_rot.data(), cpu_rot.size() * sizeof(float)) == 0,
              "Vulkan KEEP_ROTATED decode_f32 bit-identical to CPU");

        /* Unrotated logical decode */
        std::vector<float> cpu_dec((size_t)mR * mC), gpu_dec((size_t)mR * mC);
        CHECK(ftq_decode_f32(&tv, 0, 0, cpu_dec.data(), (ptrdiff_t)mC * sizeof(float),
                             FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_dec.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk dec");
        double max_diff = 0.0, norm = 0.0;
        for (size_t i = 0; i < cpu_dec.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs((double)cpu_dec[i] - (double)gpu_dec[i]));
            norm = std::max(norm, std::fabs((double)cpu_dec[i]));
        }
        CHECK(max_diff <= 1e-5 * (1.0 + norm), "Vulkan unrotated decode_f32 matches CPU");

        /* F16 decode parity on subset */
        if ((q3 & 7u) == 0u) {
            std::vector<uint16_t> cpu_h((size_t)mR * mC), gpu_h((size_t)mR * mC);
            CHECK(ftq_decode_f16(&tv, 0, 0, cpu_h.data(), (ptrdiff_t)mC * sizeof(uint16_t),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dec f16");
            CHECK(ftq_vulkan_decode_f16(vctx, vt, gpu_h.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk dec f16");
            for (size_t i = 0; i < cpu_h.size(); ++i) {
                float fc = fp16_to_f32_local(cpu_h[i]);
                float fg = fp16_to_f32_local(gpu_h[i]);
                CHECK(std::fabs(fc - fg) <= 2e-3f * (1.0f + std::fabs(fc)), "Vulkan decode_f16 matches CPU");
            }
        }

        /* dequant_i8 parity on key rates */
        if (q3 == 8u || q3 == 16u || q3 == 20u || q3 == 24u || q3 == 32u || q3 == 40u || q3 == 48u || q3 == 64u) {
            std::vector<int8_t> cpu_q8((size_t)mR * mC), gpu_q8((size_t)mR * mC);
            std::vector<float> cpu_sc(mR), gpu_sc(mR);
            CHECK(ftq_dequant_i8(&tv, 0, 0, cpu_q8.data(), (ptrdiff_t)mC, cpu_sc.data(),
                                 FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu dq_i8");
            CHECK(ftq_vulkan_dequant_i8(vctx, vt, gpu_q8.data(), gpu_sc.data()) == FTQ_OK, "vk dq_i8");
            CHECK(std::memcmp(cpu_q8.data(), gpu_q8.data(), cpu_q8.size()) == 0,
                  "Vulkan dequant_i8 matches CPU bit-for-bit");
            for (uint32_t r = 0; r < mR; ++r) {
                CHECK(std::fabs(cpu_sc[r] - gpu_sc[r]) <= 1e-5f * (1.0f + std::fabs(cpu_sc[r])),
                      "Vulkan dequant_i8 scales match CPU");
            }
        }

        ftq_vulkan_tensor_destroy(vt);
    }

    /* 2. Custom LUT (INT8 & FP16), mixed var-rate, off-grid fine_delta, and FTQ_DECODE_PADDED */
    {
        uint16_t tile_row_rates_q3[2] = { 16u, 32u };
        ftq_encode_opts vo{};
        ftq_encode_opts_init(&vo);
        vo.quality = FTQ_QUALITY_FAST;
        vo.row_rates_q3 = tile_row_rates_q3;
        auto enc = ftq::encode_f32(W.data(), 32, 32, 32, FTQ_FLAG_VAR_RATE, FTQ_QUALITY_FAST, &pool, &vo,
                                   FTQ_LUT_INT8_1024, FTQ_SCALE_FP16);
        enc.row_meta[0].fine_delta = 0.0f;
        enc.row_meta[1].fine_delta = 0.1f;
        auto tv = enc.view();
        ftq_vulkan_tensor *vt = nullptr;
        CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk mixed var-rate");
        std::vector<int8_t> cq(32 * 32), gq(32 * 32);
        std::vector<float> cs(32), gs(32);
        CHECK(ftq_dequant_i8(&tv, 0, 0, cq.data(), 32, cs.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu var dq");
        CHECK(ftq_vulkan_dequant_i8(vctx, vt, gq.data(), gs.data()) == FTQ_OK, "vk var dq");
        if (std::memcmp(cq.data(), gq.data(), cq.size()) != 0) {
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; ++c) {
                    if (cq[r * 32 + c] != gq[r * 32 + c]) {
                        printf("[DBG mixed var-rate] r=%d c=%d cq=%d gq=%d cs=%.9g gs=%.9g\n",
                               r, c, (int)cq[r * 32 + c], (int)gq[r * 32 + c], cs[r], gs[r]);
                        break;
                    }
                }
            }
        }
        CHECK(std::memcmp(cq.data(), gq.data(), cq.size()) == 0, "Vulkan mixed var-rate dequant_i8 bit-identical");
        for (int r = 0; r < 32; ++r) {
            CHECK(std::fabs(cs[r] - gs[r]) <= 1e-5f * (1.0f + std::fabs(cs[r])), "Vulkan mixed var-rate scales");
        }
        ftq_vulkan_tensor_destroy(vt);

#if defined(FTQ_VERIFY_I8_OVERFLOW)
        /* Exact-grid overflow fallback parity (CPU vs Vulkan) when fine_delta = 4.0f pushes codes > [-127, 127] */
        {
            auto enc_ovf = ftq::encode_f32(W.data(), 17, 19, 24, 0, FTQ_QUALITY_FAST, &pool, nullptr, FTQ_LUT_INT8_1024);
            enc_ovf.fmt.fine_delta = 4.0f;
            auto tvo = enc_ovf.view();
            CHECK(ftq_vulkan_tensor_create(vctx, &tvo, &vt) == FTQ_OK, "vk grid overflow");
            std::vector<int8_t> coq(17 * 19), goq(17 * 19);
            std::vector<float> cos(17), gos(17);
            CHECK(ftq_dequant_i8(&tvo, 0, 0, coq.data(), 19, cos.data(), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu ovf dq");
            CHECK(ftq_vulkan_dequant_i8(vctx, vt, goq.data(), gos.data()) == FTQ_OK, "vk ovf dq");
            CHECK(std::memcmp(coq.data(), goq.data(), coq.size()) == 0, "Vulkan overflow fallback dequant_i8 bit-identical");
            for (int r = 0; r < 17; ++r) {
                CHECK(std::fabs(cos[r] - gos[r]) <= 1e-5f * (1.0f + std::fabs(cos[r])), "Vulkan overflow fallback scales");
            }
            ftq_vulkan_tensor_destroy(vt);
        }
#endif

        /* Padded decode */
        auto enc_p = ftq::encode_f32(W.data(), 17, 19, 32, 0, FTQ_QUALITY_FAST, &pool);
        auto tvp = enc_p.view();
        CHECK(ftq_vulkan_tensor_create(vctx, &tvp, &vt) == FTQ_OK, "vk padded");
        std::vector<float> cpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> gpu_pad(32 * 32, std::numeric_limits<float>::quiet_NaN());
        CHECK(ftq_decode_f32(&tvp, 0, 0, cpu_pad.data(), 32 * (ptrdiff_t)sizeof(float),
                             FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED, nullptr) == FTQ_OK, "cpu padded");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gpu_pad.data(), FTQ_DECODE_KEEP_ROTATED | FTQ_DECODE_PADDED) == FTQ_OK, "vk padded");
        CHECK(std::memcmp(cpu_pad.data(), gpu_pad.data(), cpu_pad.size() * sizeof(float)) == 0,
              "Vulkan FTQ_DECODE_PADDED bit-identical to CPU");
        ftq_vulkan_tensor_destroy(vt);

        /* Custom LUT */
        ftq_encode_opts co{};
        ftq_encode_opts_init(&co);
        co.quality = FTQ_QUALITY_FAST;
        co.fit_custom_lut = 1u;
        auto enc_c = ftq::encode_f32(W.data(), 32, 32, 16, 0, FTQ_QUALITY_FAST, &pool, &co, FTQ_LUT_INT8_1024);
        auto tvc = enc_c.view();
        CHECK(ftq_vulkan_tensor_create(vctx, &tvc, &vt) == FTQ_OK, "vk custom lut");
        std::vector<float> cc(32 * 32), gc(32 * 32);
        CHECK(ftq_decode_f32(&tvc, 0, 0, cc.data(), 32 * (ptrdiff_t)sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK, "cpu custom");
        CHECK(ftq_vulkan_decode_f32(vctx, vt, gc.data(), FTQ_DECODE_DEFAULT) == FTQ_OK, "vk custom");
        CHECK(std::memcmp(cc.data(), gc.data(), cc.size() * sizeof(float)) == 0, "Vulkan custom INT8 LUT decode bit-identical");
        ftq_vulkan_tensor_destroy(vt);
    }

    /* 3. ROW_TILE (1x128) & 16x16 get_rows_f32 (including out-of-range IDs and ROT_IN_128) */
    {
        for (uint32_t flg : {FTQ_FLAG_ROW_TILE, FTQ_FLAG_ROW_TILE | FTQ_FLAG_ROT_IN_128, 0u, FTQ_FLAG_ROT_IN_128}) {
            uint32_t rR = 19u, rC = 140u;
            std::vector<float> Wr((size_t)rR * rC);
            for (size_t i = 0; i < Wr.size(); ++i) Wr[i] = std::sin(float(i) * 0.13f);
            auto enc = ftq::encode_f32(Wr.data(), rR, rC, 16u, flg, FTQ_QUALITY_FAST, &pool);
            auto tv = enc.view();
            ftq_vulkan_tensor *vt = nullptr;
            CHECK(ftq_vulkan_tensor_create(vctx, &tv, &vt) == FTQ_OK, "vk get_rows tensor");

            std::vector<int32_t> ids = {0, 18, -1, 7, 100, 3};
            std::vector<int32_t> valid_ids = {0, 18, 0, 7, 0, 3};
            std::vector<float> ref(valid_ids.size() * rC, 0.0f);
            CHECK(ftq_get_rows_f32(&tv, valid_ids.data(), (uint32_t)valid_ids.size(), ref.data(),
                                   (ptrdiff_t)rC * sizeof(float), nullptr) == FTQ_OK, "cpu get_rows");
            std::fill(ref.begin() + 2 * rC, ref.begin() + 3 * rC, 0.0f);
            std::fill(ref.begin() + 4 * rC, ref.begin() + 5 * rC, 0.0f);

            std::vector<float> got(ids.size() * rC, 123.0f);
            CHECK(ftq_vulkan_get_rows_f32(vctx, vt, ids.data(), (uint32_t)ids.size(), got.data(), 0) == FTQ_OK,
                  "vk get_rows");
            for (size_t i = 0; i < got.size(); ++i) {
                CHECK(std::fabs(ref[i] - got[i]) <= 1e-5f * (1.0f + std::fabs(ref[i])), "Vulkan get_rows matches CPU");
            }
            ftq_vulkan_tensor_destroy(vt);
        }
    }

    /* 4. External VkDevice borrowing, non-zero offset from_blob_buffer (static & var-rate), encoder & scratch lifecycle */
    {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_ext";
        ai.apiVersion = (api_ver >= VK_API_VERSION_1_2) ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;

        std::vector<const char *> inst_exts;
        uint32_t n_iext = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, nullptr);
        std::vector<VkExtensionProperties> iexts(n_iext);
        vkEnumerateInstanceExtensionProperties(nullptr, &n_iext, iexts.data());
        auto has_iext = [&](const char *name) {
            for (const auto &e : iexts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
#ifdef __APPLE__
        if (has_iext(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#endif
        if (has_iext(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
        ici.enabledExtensionCount = uint32_t(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
        VkInstance ext_inst = VK_NULL_HANDLE;
        CHECK(vkCreateInstance(&ici, nullptr, &ext_inst) == VK_SUCCESS, "ext vkCreateInstance");

        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(ext_inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(ext_inst, &npd, pds.data());
        VkPhysicalDevice target_pd = VK_NULL_HANDLE;
        for (VkPhysicalDevice pd : pds) {
            VkPhysicalDeviceIDProperties idp{};
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 pd2{};
            pd2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            pd2.pNext = &idp;
            vkGetPhysicalDeviceProperties2(pd, &pd2);
            if (std::memcmp(idp.deviceUUID, dinfo.device_uuid, 16) == 0) {
                target_pd = pd;
                break;
            }
        }
        CHECK(target_pd != VK_NULL_HANDLE, "find matching external physical device by UUID");

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(target_pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(target_pd, &nqf, qfs.data());
        uint32_t qfi = UINT32_MAX;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        }
        CHECK(qfi != UINT32_MAX, "compute queue family");

        uint32_t ndext = 0;
        vkEnumerateDeviceExtensionProperties(target_pd, nullptr, &ndext, nullptr);
        std::vector<VkExtensionProperties> dexts(ndext);
        vkEnumerateDeviceExtensionProperties(target_pd, nullptr, &ndext, dexts.data());
        auto has_dext = [&](const char *name) {
            for (const auto &e : dexts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };
        std::vector<const char *> dev_exts;
        if (has_dext("VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
        bool has_16_8 = has_dext(VK_KHR_16BIT_STORAGE_EXTENSION_NAME) || api_ver >= VK_API_VERSION_1_2;

        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11;
        f11.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(target_pd, &f2);

        VkPhysicalDeviceVulkan12Features en12{};
        en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.shaderFloat16 = f12.shaderFloat16;
        en12.shaderInt8 = f12.shaderInt8;
        en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        VkPhysicalDeviceVulkan11Features en11{};
        en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        en11.pNext = &en12;
        VkPhysicalDeviceFeatures2 en2{};
        en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        en2.pNext = &en11;
        (void)has_16_8;

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo dqci{};
        dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        dqci.queueFamilyIndex = qfi;
        dqci.queueCount = 1;
        dqci.pQueuePriorities = &qprio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &en2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &dqci;
        dci.enabledExtensionCount = uint32_t(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        VkDevice ext_dev = VK_NULL_HANDLE;
        CHECK(vkCreateDevice(target_pd, &dci, nullptr, &ext_dev) == VK_SUCCESS, "ext vkCreateDevice");
        VkQueue ext_q = VK_NULL_HANDLE;
        vkGetDeviceQueue(ext_dev, qfi, 0, &ext_q);

        {
            ftq_vulkan_external_device_desc ed{};
            ftq_vulkan_external_device_desc_init(&ed);
            ed.instance = ext_inst;
            ed.physical_device = target_pd;
            ed.device = ext_dev;
            ed.compute_queue = VK_NULL_HANDLE; /* pure encoder mode! */
            ed.queue_family_index = qfi;
            ed.get_instance_proc_addr = vkGetInstanceProcAddr;
            ed.get_device_proc_addr = vkGetDeviceProcAddr;
            ed.enabled_features.shader_float16 = en12.shaderFloat16;
            ed.enabled_features.shader_int8 = en12.shaderInt8;
            ed.enabled_features.storage_buffer_8bit = en12.storageBuffer8BitAccess;
            ed.enabled_features.storage_buffer_16bit = en11.storageBuffer16BitAccess;
            ed.enabled_features.subgroup_shuffle = 1u;
            ed.enabled_features.push_descriptor = 0u; /* force descriptor-pool arena fallback */

            ftq_vulkan_ctx *ectx = nullptr;
            CHECK(ftq_vulkan_create_with_device(&ed, &ectx) == FTQ_OK && ectx != nullptr, "create_with_device");

            /* Serialize a VAR_RATE + ROT_BOTH_128 tensor (rows=64 pads to 128 -> 8 tile rows) into a .ftq blob at non-zero byte offset 80 */
            uint16_t row_rates[8] = {8u, 16u, 24u, 8u, 16u, 24u, 8u, 16u};
            ftq_encode_opts vo{};
            ftq_encode_opts_init(&vo);
            vo.quality = FTQ_QUALITY_FAST;
            vo.row_rates_q3 = row_rates;
            auto enc = ftq::encode_f32(W.data(), 64, 128, 32, FTQ_FLAG_VAR_RATE | FTQ_FLAG_ROT_BOTH_128,
                                       FTQ_QUALITY_FAST, &pool, &vo, FTQ_LUT_DEFAULT, FTQ_SCALE_FP16);
            auto tv = enc.view();
            uint64_t bsz = 0, bwritten = 0;
            CHECK(ftq_blob_size(&tv, &bsz) == FTQ_OK, "ftq_blob_size");
            std::vector<uint8_t> blob(bsz);
            CHECK(ftq_blob_write(&tv, blob.data(), blob.size(), &bwritten) == FTQ_OK && bwritten == bsz, "ftq_blob_write");

            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(target_pd, &mp);
            const VkDeviceSize blob_off = 80; /* non-zero offset (multiple of 16, may test byte_delta if align > 80) */
            ExtHostBuf blob_buf, dst_buf, fwht_buf, sign_buf, scratch_buf;
            CHECK(blob_buf.init(target_pd, ext_dev, blob_off + bsz + 64, mp), "blob ExtHostBuf");
            CHECK(dst_buf.init(target_pd, ext_dev, 64 * 128 * sizeof(float) + 256, mp), "dst ExtHostBuf");
            CHECK(fwht_buf.init(target_pd, ext_dev, 4 * 128 * sizeof(float) + 64, mp), "fwht ExtHostBuf");
            CHECK(sign_buf.init(target_pd, ext_dev, 16 + 64, mp), "sign ExtHostBuf");
            std::memcpy(static_cast<uint8_t *>(blob_buf.mapped) + blob_off, blob.data(), bsz);

            ftq_vulkan_tensor *bt = nullptr;
            CHECK(ftq_vulkan_tensor_from_blob_buffer(
                      ectx, blob.data(), ftq_vulkan_buffer_make(blob_buf.buf, blob_off, bsz), &bt) == FTQ_OK,
                  "tensor_from_blob_buffer");

            size_t ws_b = 0, ws_a = 64;
            CHECK(ftq_vulkan_workspace_size(ectx, FTQ_VULKAN_OP_DECODE, bt, 1, FTQ_DECODE_DEFAULT, &ws_b, &ws_a) == FTQ_OK,
                  "workspace_size decode");
            CHECK(scratch_buf.init(target_pd, ext_dev, std::max<size_t>(ws_b, 256), mp), "scratch ExtHostBuf");

            /* Prepare FWHT test data */
            std::vector<float> fdata(4 * 128), fref(4 * 128);
            for (size_t i = 0; i < fdata.size(); ++i) {
                fdata[i] = std::sin(0.07f * float(i));
                fref[i] = fdata[i];
            }
            uint8_t sbytes[16];
            for (int i = 0; i < 16; ++i) sbytes[i] = uint8_t(0x5au ^ (i * 13));
            std::memcpy(fwht_buf.mapped, fdata.data(), fdata.size() * sizeof(float));
            std::memcpy(sign_buf.mapped, sbytes, 16);
            for (uint32_t b = 0; b < 4; ++b) {
                ref_fwht128_f32(fref.data() + b * 128u, sbytes, true);
            }

            VkCommandPool cpool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.queueFamilyIndex = qfi;
            CHECK(vkCreateCommandPool(ext_dev, &cpci, nullptr, &cpool) == VK_SUCCESS, "ext vkCreateCommandPool");
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = cpool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            CHECK(vkAllocateCommandBuffers(ext_dev, &cbai, &cmd) == VK_SUCCESS, "ext vkAllocateCommandBuffers");

            VkCommandBufferBeginInfo cbbi{};
            cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            CHECK(vkBeginCommandBuffer(cmd, &cbbi) == VK_SUCCESS, "vkBeginCommandBuffer");

            ftq_vulkan_encoder *venc = nullptr;
            CHECK(ftq_vulkan_encoder_create(ectx, &venc) == FTQ_OK, "encoder_create");
            CHECK(ftq_vulkan_encoder_begin(venc, cmd) == FTQ_OK, "encoder_begin");
            CHECK(ftq_vulkan_encoder_set_scratch(venc, ftq_vulkan_buffer_make(scratch_buf.buf, 0, scratch_buf.size)) == FTQ_OK,
                  "encoder_set_scratch");
            CHECK(ftq_vulkan_encode_decode_f32(
                      venc, bt, ftq_vulkan_buffer_make(dst_buf.buf, 32, 64 * 128 * sizeof(float)),
                      0, FTQ_DECODE_DEFAULT) == FTQ_OK,
                  "encode_decode_f32");
            CHECK(ftq_vulkan_encode_fwht128_batch_f32(
                      venc, ftq_vulkan_buffer_make(fwht_buf.buf, 0, 4 * 128 * sizeof(float)),
                      4, 128, ftq_vulkan_buffer_make(sign_buf.buf, 0, 16), 1) == FTQ_OK,
                  "encode_fwht128_batch_f32");
            CHECK(ftq_vulkan_encoder_end(venc) == FTQ_OK, "encoder_end");
            CHECK(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");

            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            CHECK(vkQueueSubmit(ext_q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "ext vkQueueSubmit");
            CHECK(vkQueueWaitIdle(ext_q) == VK_SUCCESS, "ext vkQueueWaitIdle");
            CHECK(ftq_vulkan_encoder_retire(venc) == FTQ_OK, "encoder_retire");

            std::vector<float> cpu_dec(64 * 128);
            CHECK(ftq_decode_f32(&tv, 0, 0, cpu_dec.data(), 128 * sizeof(float), FTQ_DECODE_DEFAULT, nullptr) == FTQ_OK,
                  "cpu blob dec");
            const auto *gpu_dec = reinterpret_cast<const float *>(static_cast<const uint8_t *>(dst_buf.mapped) + 32);
            double md = 0.0, nm = 0.0;
            for (size_t i = 0; i < cpu_dec.size(); ++i) {
                md = std::max(md, std::fabs(double(cpu_dec[i]) - double(gpu_dec[i])));
                nm = std::max(nm, std::fabs(double(cpu_dec[i])));
            }
            CHECK(md <= 1e-5 * (1.0 + nm), "from_blob_buffer var-rate rotated decode_f32 matches CPU");

            const auto *gpu_fwht = reinterpret_cast<const float *>(fwht_buf.mapped);
            for (size_t i = 0; i < fref.size(); ++i) {
                CHECK(std::fabs(fref[i] - gpu_fwht[i]) <= 1e-5f * (1.0f + std::fabs(fref[i])),
                      "encoder fwht128_batch_f32 matches CPU");
            }

            ftq_vulkan_encoder_destroy(venc);
            ftq_vulkan_tensor_destroy(bt);
            vkDestroyCommandPool(ext_dev, cpool, nullptr);
            ftq_vulkan_destroy(ectx);
        }
        vkDestroyDevice(ext_dev, nullptr);
        vkDestroyInstance(ext_inst, nullptr);
    }

    ftq_vulkan_destroy(vctx);
    printf("[PASS] Vulkan Core (57 rates, rotations, var-rate, custom LUT, dequant_i8, get_rows, ext device, blob wrap, encoder)\n");
    return 0;
}
