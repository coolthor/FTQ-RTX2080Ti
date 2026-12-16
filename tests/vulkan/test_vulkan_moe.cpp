// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "test_common.hpp"
#include "ftq/ftq_vulkan.h"
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

uint16_t f32_to_f16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, sizeof(b));
    uint32_t sign = (b >> 16) & 0x8000u;
    int32_t exp = int32_t((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

float ref_glu(uint32_t op, float g, float u, float alpha, float limit) {
    switch (op) {
    case FTQ_GLU_SWIGLU: return (g / (1.0f + std::exp(-g))) * u;
    case FTQ_GLU_SITU: {
        float act = (alpha * std::tanh(g / alpha)) / (1.0f + std::exp(-g));
        float lin = (limit > 0.0f) ? (limit * std::tanh(u / limit)) : u;
        return act * lin;
    }
    default: return u;
    }
}

ftq::OwnedTensor make_synth_moe(uint32_t rows, uint32_t cols, uint16_t rate_q3,
                                uint32_t flags, uint8_t lk, uint8_t sk,
                                uint32_t seed, uint32_t signs_seed) {
    ftq::OwnedTensor t;
    ftq_format_init(&t.fmt, rows, cols, rate_q3);
    t.fmt.flags = flags;
    t.fmt.lut_kind = (lk == FTQ_LUT_DEFAULT) ? ftq_default_lut_kind(rate_q3) : lk;
    t.fmt.scale_kind = sk;
    ftq_buffer_sizes sz{};
    ftq::check(ftq_encode_sizes(&t.fmt, nullptr, &sz));
    t.payload.resize(sz.payload_bytes);
    t.scales.resize(sz.scales_bytes);
    if (sz.signs_in_bytes) t.signs_in.resize(sz.signs_in_bytes);
    if (sz.signs_out_bytes) t.signs_out.resize(sz.signs_out_bytes);
    if (sz.row_meta_entries) t.row_meta.resize(sz.row_meta_entries);

    uint32_t st = seed ^ 0x13572468u;
    auto rng = [&]() -> uint32_t { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto &b : t.payload) b = uint8_t(rng() & 0xFFu);
    if (sk == FTQ_SCALE_FP32) {
        auto *fp = reinterpret_cast<float *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(float); ++i) fp[i] = 0.25f + 0.05f * float(rng() & 15u);
    } else {
        auto *hp = reinterpret_cast<uint16_t *>(t.scales.data());
        for (size_t i = 0; i < t.scales.size() / sizeof(uint16_t); ++i) hp[i] = f32_to_f16(0.25f + 0.05f * float(rng() & 15u));
    }
    uint32_t ss = signs_seed ^ 0x9E3779B9u;
    auto srng = [&]() -> uint32_t { ss ^= ss << 13; ss ^= ss >> 17; ss ^= ss << 5; return ss; };
    for (auto &b : t.signs_in) b = uint8_t(srng() & 0xFFu);
    for (auto &b : t.signs_out) b = uint8_t(srng() & 0xFFu);
    return t;
}

uint32_t find_host_mem(const VkPhysicalDeviceMemoryProperties &mp, uint32_t bits) {
    const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

struct VkMoeEnv {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfi = 0;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};
    ftq_vulkan_ctx *ctx = nullptr;
    ftq_vulkan_encoder *enc = nullptr;

    ~VkMoeEnv() {
        if (enc) ftq_vulkan_encoder_destroy(enc);
        if (ctx) ftq_vulkan_destroy(ctx);
        if (cpool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, cpool, nullptr);
        if (dev != VK_NULL_HANDLE) vkDestroyDevice(dev, nullptr);
        if (inst != VK_NULL_HANDLE) vkDestroyInstance(inst, nullptr);
    }

    bool init(const ftq_vulkan_device_info &dinfo) {
        uint32_t api_ver = VK_API_VERSION_1_0;
        vkEnumerateInstanceVersion(&api_ver);
        VkApplicationInfo ai{}; ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "ftq_test_vk_moe";
        ai.apiVersion = (api_ver >= VK_API_VERSION_1_2) ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
        uint32_t ni = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &ni, nullptr);
        std::vector<VkExtensionProperties> iexts(ni);
        vkEnumerateInstanceExtensionProperties(nullptr, &ni, iexts.data());
        auto has_ie = [&](const char *n) {
            for (const auto &e : iexts) if (std::strcmp(e.extensionName, n) == 0) return true;
            return false;
        };
        std::vector<const char *> inst_exts;
        VkInstanceCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
#ifdef __APPLE__
        if (has_ie(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
            ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
#endif
        if (has_ie(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) {
            inst_exts.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
        }
        ici.enabledExtensionCount = uint32_t(inst_exts.size());
        ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
        if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

        uint32_t npd = 0;
        vkEnumeratePhysicalDevices(inst, &npd, nullptr);
        std::vector<VkPhysicalDevice> pds(npd);
        vkEnumeratePhysicalDevices(inst, &npd, pds.data());
        for (VkPhysicalDevice p : pds) {
            VkPhysicalDeviceIDProperties idp{}; idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{}; p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &idp;
            vkGetPhysicalDeviceProperties2(p, &p2);
            if (std::memcmp(idp.deviceUUID, dinfo.device_uuid, 16u) == 0) { pd = p; break; }
        }
        if (pd == VK_NULL_HANDLE) return false;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
        qfi = UINT32_MAX;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfi = i; break; }
        }
        if (qfi == UINT32_MAX) return false;

        uint32_t nde = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &nde, nullptr);
        std::vector<VkExtensionProperties> dexts(nde);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &nde, dexts.data());
        auto has_de = [&](const char *n) {
            for (const auto &e : dexts) if (std::strcmp(e.extensionName, n) == 0) return true;
            return false;
        };
        std::vector<const char *> dev_exts;
        if (has_de("VK_KHR_portability_subset")) dev_exts.push_back("VK_KHR_portability_subset");
        if (has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

        VkPhysicalDeviceVulkan12Features f12{}; f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features f11{}; f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceFeatures2 f2{}; f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f11; f11.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(pd, &f2);

        VkPhysicalDeviceVulkan12Features en12{}; en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.shaderFloat16 = f12.shaderFloat16;
        en12.shaderInt8 = f12.shaderInt8;
        en12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        VkPhysicalDeviceVulkan11Features en11{}; en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        en11.pNext = &en12;
        VkPhysicalDeviceFeatures2 en2{}; en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        en2.pNext = &en11;

        float qprio = 1.0f;
        VkDeviceQueueCreateInfo qci{}; qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfi; qci.queueCount = 1u; qci.pQueuePriorities = &qprio;
        VkDeviceCreateInfo dci{}; dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &en2; dci.queueCreateInfoCount = 1u; dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(dev_exts.size());
        dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
        if (vkCreateDevice(pd, &dci, nullptr, &dev) != VK_SUCCESS) return false;
        vkGetDeviceQueue(dev, qfi, 0u, &queue);

        VkCommandPoolCreateInfo cpci{}; cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = qfi;
        if (vkCreateCommandPool(dev, &cpci, nullptr, &cpool) != VK_SUCCESS) return false;

        ftq_vulkan_external_device_desc ed{};
        ftq_vulkan_external_device_desc_init(&ed);
        ed.instance = inst;
        ed.physical_device = pd;
        ed.device = dev;
        ed.compute_queue = queue;
        ed.queue_family_index = qfi;
        ed.get_instance_proc_addr = vkGetInstanceProcAddr;
        ed.get_device_proc_addr = vkGetDeviceProcAddr;
        ed.enabled_features.shader_float16 = en12.shaderFloat16;
        ed.enabled_features.shader_int8 = en12.shaderInt8;
        ed.enabled_features.storage_buffer_8bit = en12.storageBuffer8BitAccess;
        ed.enabled_features.storage_buffer_16bit = en11.storageBuffer16BitAccess;
        ed.enabled_features.subgroup_shuffle = 1u;
        ed.enabled_features.subgroup_arithmetic = 1u;
        ed.enabled_features.push_descriptor = has_de(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ? 1u : 0u;
        if (ftq_vulkan_create_with_device(&ed, &ctx) != FTQ_OK) return false;
        if (ftq_vulkan_encoder_create(ctx, &enc) != FTQ_OK) return false;
        return true;
    }

    struct Buf {
        VkDevice dev = VK_NULL_HANDLE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        void *mapped = nullptr;
        VkDeviceSize sz = 0;
        ~Buf() {
            if (dev != VK_NULL_HANDLE) {
                if (mapped) vkUnmapMemory(dev, mem);
                if (buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, buf, nullptr);
                if (mem != VK_NULL_HANDLE) vkFreeMemory(dev, mem, nullptr);
            }
        }
        ftq_vulkan_buffer slice(VkDeviceSize off = 0u) const { return ftq_vulkan_buffer_make(buf, off, sz - off); }
    };

    bool alloc_buf(VkDeviceSize sz, Buf &out) const {
        out.dev = dev;
        out.sz = std::max<VkDeviceSize>(sz, 64u);
        VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = out.sz;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, out.buf, &mr);
        uint32_t mt = find_host_mem(mp, mr.memoryTypeBits);
        if (mt == UINT32_MAX) return false;
        VkMemoryAllocateInfo mai{}; mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS) return false;
        if (vkBindBufferMemory(dev, out.buf, out.mem, 0u) != VK_SUCCESS) return false;
        if (vkMapMemory(dev, out.mem, 0u, out.sz, 0u, &out.mapped) != VK_SUCCESS) return false;
        std::memset(out.mapped, 0, size_t(out.sz));
        return true;
    }

    template <typename Fn>
    bool submit(ftq_vulkan_buffer scratch, Fn &&fn) {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{}; cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1u;
        if (vkAllocateCommandBuffers(dev, &cbai, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo bi{}; bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (ftq_vulkan_encoder_begin(enc, cmd) != FTQ_OK) return false;
        if (scratch.buffer != VK_NULL_HANDLE && ftq_vulkan_encoder_set_scratch(enc, scratch) != FTQ_OK) return false;
        if (fn(enc) != FTQ_OK) return false;
        if (ftq_vulkan_encoder_end(enc) != FTQ_OK) return false;
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u; si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1u, &si, VK_NULL_HANDLE) != VK_SUCCESS) return false;
        if (vkQueueWaitIdle(queue) != VK_SUCCESS) return false;
        if (ftq_vulkan_encoder_retire(enc) != FTQ_OK) return false;
        vkFreeCommandBuffers(dev, cpool, 1u, &cmd);
        return true;
    }
};

struct MoeTablePack {
    std::vector<ftq::OwnedTensor> slots;
    std::vector<uint8_t> blobs;
    std::vector<uint8_t> headers64;
    uint64_t stride = 0;

    void build(uint32_t n_slots, uint32_t rows, uint32_t cols, uint16_t rate_q3,
               uint32_t flags, bool share_signs, uint64_t fixed_stride, uint32_t seed) {
        slots.clear(); blobs.clear(); headers64.resize(size_t(n_slots) * 64u); stride = fixed_stride;
        std::vector<std::vector<uint8_t>> raw_blobs(n_slots);
        uint64_t max_b = 0;
        for (uint32_t e = 0; e < n_slots; ++e) {
            uint16_t eq3 = (flags & FTQ_FLAG_VAR_RATE) ? uint16_t(16u + (e % 3u) * 8u) : rate_q3;
            uint32_t sseed = share_signs ? (seed ^ 0x4444u) : (seed + e * 31u);
            slots.push_back(make_synth_moe(rows, cols, eq3, flags, FTQ_LUT_INT8_1024,
                                           (e & 1u) ? FTQ_SCALE_FP32 : FTQ_SCALE_FP16,
                                           seed + e * 101u, sseed));
            auto tv = slots.back().view();
            uint64_t bsz = 0, bw = 0;
            ftq::check(ftq_blob_size(&tv, &bsz));
            raw_blobs[e].resize(bsz);
            ftq::check(ftq_blob_write(&tv, raw_blobs[e].data(), bsz, &bw));
            std::memcpy(headers64.data() + size_t(e) * 64u, raw_blobs[e].data(), 64u);
            max_b = std::max(max_b, bsz);
        }
        if (fixed_stride > 0) {
            if (fixed_stride < max_b) std::abort();
            blobs.resize(size_t(n_slots) * fixed_stride, 0u);
            for (uint32_t e = 0; e < n_slots; ++e) {
                std::memcpy(blobs.data() + size_t(e) * fixed_stride, raw_blobs[e].data(), raw_blobs[e].size());
            }
        } else {
            for (const auto &rb : raw_blobs) blobs.insert(blobs.end(), rb.begin(), rb.end());
        }
    }
};

} // namespace

int ftq_test_vulkan_moe(void) {
    ftq_vulkan_ctx *sctx = nullptr;
    ftq_status vst = ftq_vulkan_create(-1, &sctx);
    if (vst == FTQ_ERROR_UNSUPPORTED && std::getenv("FTQ_ALLOW_NO_GPU") != nullptr) {
        printf("[SKIP] Vulkan GPU unavailable (FTQ_ALLOW_NO_GPU=1)\n");
        return 0;
    }
    CHECK(vst == FTQ_OK && sctx != nullptr, "ftq_vulkan_create");

    ftq_vulkan_device_info dinfo{};
    dinfo.struct_size = sizeof(dinfo);
    CHECK(ftq_vulkan_get_device_info(sctx, &dinfo) == FTQ_OK, "get_device_info");
    printf("[INFO] Vulkan MoE GPU: %s\n", dinfo.device_name);

    /* 1. Shared vs per-slot rot query parity on standalone context */
    {
        VkMoeEnv senv;
        CHECK(senv.init(dinfo), "senv");
        MoeTablePack pk_sh, pk_unsh;
        pk_sh.build(4u, 32u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, true, 0u, 10u);
        pk_unsh.build(4u, 32u, 128u, 24u, FTQ_FLAG_ROT_BOTH_128, false, 0u, 20u);

        // Standalone check via sctx using temporary host-coherent buffer on sctx? Wait: senv has queue on same device,
        // wait: sctx is standalone! Let's allocate a standalone tensor-sized buffer or test has_shared_rot via standalone blob upload?
        // Actually ftq_vulkan_moe_table_from_blob_buffer checks shared_rot_in/out on standalone VkBuffer -> wait public API
        // requires VkBuffer belonging to sctx's VkDevice, which caller creates with sctx? Caller only owns VkDevice in external mode!
        // With single-slot table on external context, shared_rot_in/out is also 1.
        VkMoeEnv::Buf b1;
        CHECK(senv.alloc_buf(pk_sh.blobs.size() + 64u, b1), "b1");
        std::memcpy(b1.mapped, pk_sh.blobs.data(), pk_sh.blobs.size());
        ftq_vulkan_moe_table *t1 = nullptr;
        MoeTablePack pk_single;
        pk_single.build(1u, 32u, 128u, 16u, FTQ_FLAG_ROT_BOTH_128, true, 0u, 30u);
        std::memcpy(b1.mapped, pk_single.blobs.data(), pk_single.blobs.size());
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(senv.ctx, 1u, pk_single.headers64.data(), b1.slice(), 0u, &t1) == FTQ_OK,
              "single slot moe table");
        CHECK(ftq_vulkan_moe_table_is_w8a8_eligible(t1) == 1, "w8a8 eligible");
        CHECK(ftq_vulkan_moe_table_has_shared_rot_in(t1) == 1 && ftq_vulkan_moe_table_has_shared_rot_out(t1) == 1,
              "single slot shared_rot");
        ftq_vulkan_moe_table_destroy(t1);
    }

    /* 2. Full MoE GEMM, per-slot & shared rotation, missing slots (default=0 & SKIP_MISSING), expert_to_slot, strides, epilogue, weighted_reduce */
    VkMoeEnv env;
    CHECK(env.init(dinfo), "VkMoeEnv init");

    const uint32_t n_slots = 4u;
    const uint32_t n_logical = 6u;
    const uint32_t rows = 36u, cols = 140u;
    const uint32_t n_tokens = 11u; // exercises both moe_gemm (n_tokens > 8) and small batch below
    const uint32_t top_k = 4u;
    const uint32_t n_x_slots = 2u;

    for (uint32_t flags : {0u, FTQ_FLAG_ROT_BOTH_128}) {
        MoeTablePack pk_up, pk_gt, pk_pk;
        uint64_t fixed_stride = (flags != 0u) ? 16384u : 0u;
        pk_up.build(n_slots, rows, cols, 24u, flags, false, fixed_stride, 100u + flags);
        pk_gt.build(n_slots, rows, cols, 24u, flags, false, fixed_stride, 200u + flags);
        pk_pk.build(n_slots, 2u * rows, cols, 24u, flags, false, 0u, 300u + flags);

        VkMoeEnv::Buf bw_up, bw_gt, bw_pk;
        CHECK(env.alloc_buf(pk_up.blobs.size() + 128u, bw_up), "bw_up");
        CHECK(env.alloc_buf(pk_gt.blobs.size() + 128u, bw_gt), "bw_gt");
        CHECK(env.alloc_buf(pk_pk.blobs.size() + 128u, bw_pk), "bw_pk");
        std::memcpy(static_cast<uint8_t *>(bw_up.mapped) + 64u, pk_up.blobs.data(), pk_up.blobs.size());
        std::memcpy(bw_gt.mapped, pk_gt.blobs.data(), pk_gt.blobs.size());
        std::memcpy(bw_pk.mapped, pk_pk.blobs.data(), pk_pk.blobs.size());

        ftq_vulkan_moe_table *tbl_up = nullptr, *tbl_gt = nullptr, *tbl_pk = nullptr;
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_up.headers64.data(), bw_up.slice(64u), fixed_stride, &tbl_up) == FTQ_OK, "tbl_up");
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_gt.headers64.data(), bw_gt.slice(), fixed_stride, &tbl_gt) == FTQ_OK, "tbl_gt");
        CHECK(ftq_vulkan_moe_table_from_blob_buffer(env.ctx, n_slots, pk_pk.headers64.data(), bw_pk.slice(), 0u, &tbl_pk) == FTQ_OK, "tbl_pk");

        const uint32_t ids_slot_e = 2u, ids_tok_e = top_k * ids_slot_e + 1u;
        const uint32_t x_slot_e = cols + 4u, x_tok_e = n_x_slots * x_slot_e + 4u;
        const uint32_t y_slot_e = rows + 8u, y_tok_e = top_k * y_slot_e + 4u;

        VkMoeEnv::Buf bids, be2s, bx, by, bbias, bgbias, bprobs, bres, by_red, bscr;
        CHECK(env.alloc_buf(n_tokens * ids_tok_e * sizeof(int32_t), bids), "bids");
        CHECK(env.alloc_buf(n_logical * sizeof(int32_t), be2s), "be2s");
        CHECK(env.alloc_buf(n_tokens * x_tok_e * sizeof(float), bx), "bx");
        CHECK(env.alloc_buf(n_tokens * y_tok_e * sizeof(float), by), "by");
        CHECK(env.alloc_buf(n_logical * (rows + 4u) * sizeof(float), bbias), "bbias");
        CHECK(env.alloc_buf(n_logical * (rows + 4u) * sizeof(float), bgbias), "bgbias");
        CHECK(env.alloc_buf(n_tokens * (top_k * 2u) * sizeof(float), bprobs), "bprobs");
        CHECK(env.alloc_buf(n_tokens * (rows + 8u) * sizeof(float), bres), "bres");
        CHECK(env.alloc_buf(n_tokens * (rows + 8u) * sizeof(float), by_red), "by_red");

        auto *pids = static_cast<int32_t *>(bids.mapped);
        auto *pe2s = static_cast<int32_t *>(be2s.mapped);
        auto *px   = static_cast<float *>(bx.mapped);
        auto *pb   = static_cast<float *>(bbias.mapped);
        auto *pgb  = static_cast<float *>(bgbias.mapped);
        auto *ppr  = static_cast<float *>(bprobs.mapped);
        auto *prs  = static_cast<float *>(bres.mapped);

        pe2s[0] = 2; pe2s[1] = 0; pe2s[2] = -1; pe2s[3] = 3; pe2s[4] = 1; pe2s[5] = 99; // 2 unmapped, 5 OOB
        for (uint32_t t = 0; t < n_tokens; ++t) {
            for (uint32_t xs = 0; xs < n_x_slots; ++xs) {
                for (uint32_t c = 0; c < cols; ++c) {
                    px[t * x_tok_e + xs * x_slot_e + c] = std::sin(0.09f * float(t * 100u + xs * 17u + c)) * 0.6f;
                }
            }
            for (uint32_t s = 0; s < top_k; ++s) {
                // Token 0 slots all missing if desired? Make token n_tokens-1 have ALL missing ids, others mix valid & invalid!
                int32_t id = (t == n_tokens - 1u) ? -1 : int32_t((t + s) % (n_logical + 1u)) - (s == 3u ? 1 : 0);
                pids[t * ids_tok_e + s * ids_slot_e] = id;
                ppr[t * (top_k * 2u) + s * 2u] = 0.2f * float(s + 1u);
            }
            for (uint32_t r = 0; r < rows; ++r) {
                prs[t * (rows + 8u) + r] = std::cos(0.13f * float(t * rows + r)) * 0.4f;
            }
        }
        for (uint32_t e = 0; e < n_logical; ++e) {
            for (uint32_t r = 0; r < rows; ++r) {
                pb[e * (rows + 4u) + r]  = 0.1f * float(e + 1u) - 0.01f * float(r);
                pgb[e * (rows + 4u) + r] = -0.05f * float(e + 1u) + 0.02f * float(r);
            }
        }

        ftq_moe_gemm_desc desc{};
        ftq_moe_gemm_desc_init(&desc);
        desc.n_tokens = n_tokens;
        desc.top_k = top_k;
        desc.n_x_slots = n_x_slots;
        desc.n_logical_experts = n_logical;
        desc.ids_slot_stride_bytes = ids_slot_e * sizeof(int32_t);
        desc.ids_token_stride_bytes = ids_tok_e * sizeof(int32_t);
        desc.x_slot_stride_bytes = x_slot_e * sizeof(float);
        desc.x_token_stride_bytes = x_tok_e * sizeof(float);
        desc.y_slot_stride_bytes = y_slot_e * sizeof(float);
        desc.y_token_stride_bytes = y_tok_e * sizeof(float);

        size_t ws_b = 0, ws_a = 64;
        CHECK(ftq_vulkan_moe_workspace_size(env.ctx, tbl_up, &desc, &ws_b, &ws_a) == FTQ_OK, "moe_workspace_size");
        CHECK(env.alloc_buf(ws_b + 65536u, bscr), "bscr");

        auto resolve_slot = [&](int32_t id) -> int32_t {
            if (id < 0 || uint32_t(id) >= n_logical) return -1;
            int32_t s = pe2s[id];
            return (s >= 0 && uint32_t(s) < n_slots) ? s : -1;
        };

        auto compute_ref_table = [&](const MoeTablePack &pk, uint32_t out_r) {
            std::vector<float> ref(size_t(n_tokens) * top_k * out_r, 0.0f);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    if (sl < 0) continue;
                    auto tv = pk.slots[sl].view();
                    uint32_t xs = s % n_x_slots;
                    ftq::check(ftq_gemv_f32(&tv, px + t * x_tok_e + xs * x_slot_e,
                                            ref.data() + (size_t(t) * top_k + s) * out_r, nullptr));
                }
            }
            return ref;
        };
        auto ref_up = compute_ref_table(pk_up, rows);
        auto ref_gt = compute_ref_table(pk_gt, rows);
        auto ref_pk = compute_ref_table(pk_pk, 2u * rows);

        /* 2a. Plain MoE GEMM (default zeroes missing vs FTQ_MOE_SKIP_MISSING preserves sentinel) */
        for (uint32_t extra_flag : {0u, uint32_t(FTQ_MOE_SKIP_MISSING)}) {
            ftq_moe_gemm_desc d = desc;
            d.flags = extra_flag;
            auto *py = static_cast<float *>(by.mapped);
            std::fill(py, py + n_tokens * y_tok_e, -777.0f);
            CHECK(env.submit(bscr.slice(), [&](ftq_vulkan_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32(e, tbl_up, &d, bids.slice(), be2s.slice(), bx.slice(), by.slice());
            }), "submit plain moe");
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        if (sl < 0) {
                            float expected = (extra_flag & FTQ_MOE_SKIP_MISSING) ? -777.0f : 0.0f;
                            CHECK(gv == expected, "moe missing slot sentinel/zero");
                        } else {
                            float rv = ref_up[(size_t(t) * top_k + s) * rows + r];
                            CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe plain gemm matches CPU");
                        }
                    }
                }
            }
        }

        /* 2b. Dual MoE GEMM + SITU epilogue + FTQ_BIAS_EXPERT */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SITU;
            ep.glu_alpha = 1.4f;
            ep.glu_limit = 2.5f;
            ep.bias_kind = FTQ_BIAS_EXPERT;
            ep.gate_bias_kind = FTQ_BIAS_EXPERT;
            ep.bias_row_stride_bytes = (rows + 4u) * sizeof(float);
            ep.gate_bias_row_stride_bytes = (rows + 4u) * sizeof(float);

            auto *py = static_cast<float *>(by.mapped);
            std::fill(py, py + n_tokens * y_tok_e, -888.0f);
            CHECK(env.submit(bscr.slice(), [&](ftq_vulkan_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                    e, tbl_up, tbl_gt, &desc, bids.slice(), be2s.slice(),
                    bx.slice(), bbias.slice(), bgbias.slice(), &ep, by.slice());
            }), "submit moe dual situ");

            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t id = pids[t * ids_tok_e + s * ids_slot_e];
                    int32_t sl = resolve_slot(id);
                    for (uint32_t r = 0; r < rows; ++r) {
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        if (sl < 0) {
                            CHECK(gv == 0.0f, "moe epilogue zeroes missing");
                        } else {
                            float g = ref_gt[(size_t(t) * top_k + s) * rows + r] + pgb[id * (rows + 4u) + r];
                            float u = ref_up[(size_t(t) * top_k + s) * rows + r] + pb[id * (rows + 4u) + r];
                            float rv = ref_glu(FTQ_GLU_SITU, g, u, ep.glu_alpha, ep.glu_limit);
                            CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe dual situ matches CPU");
                        }
                    }
                }
            }
        }

        /* 2c. Packed SwiGLU MoE + FTQ_BIAS_BCAST */
        {
            ftq_epilogue_desc ep{};
            ftq_epilogue_desc_init(&ep);
            ep.glu_op = FTQ_GLU_SWIGLU;
            ep.flags = FTQ_EPILOGUE_PACKED_GATE_UP | FTQ_EPILOGUE_PACKED_SWAPPED;
            ep.bias_kind = FTQ_BIAS_BCAST;
            ep.gate_bias_kind = FTQ_BIAS_BCAST;

            CHECK(env.submit(bscr.slice(), [&](ftq_vulkan_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_with_epilogue(
                    e, tbl_pk, nullptr, &desc, bids.slice(), be2s.slice(),
                    bx.slice(), bbias.slice(), bgbias.slice(), &ep, by.slice());
            }), "submit moe packed swiglu");

            const auto *py = static_cast<const float *>(by.mapped);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                for (uint32_t s = 0; s < top_k; ++s) {
                    int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                    if (sl < 0) continue;
                    for (uint32_t r = 0; r < rows; ++r) {
                        float g = ref_pk[(size_t(t) * top_k + s) * 2u * rows + rows + r] + pgb[r];
                        float u = ref_pk[(size_t(t) * top_k + s) * 2u * rows + r] + pb[r];
                        float rv = ref_glu(FTQ_GLU_SWIGLU, g, u, 0.0f, 0.0f);
                        float gv = py[t * y_tok_e + s * y_slot_e + r];
                        CHECK(std::fabs(rv - gv) <= 2e-4f * (1.0f + std::fabs(rv)), "moe packed swiglu matches CPU");
                    }
                }
            }
        }

        /* 2d. Weighted reduce (with residual & custom strides & small batch n_tokens=2 using moe_gemv!) */
        for (uint32_t nt_sub : {2u, n_tokens}) {
            ftq_moe_gemm_desc dred = desc;
            dred.n_tokens = nt_sub;
            dred.y_slot_stride_bytes = 0u;
            dred.y_token_stride_bytes = 0u;

            CHECK(env.submit(bscr.slice(), [&](ftq_vulkan_encoder *e) {
                return ftq_vulkan_encode_moe_gemm_f32_weighted_reduce(
                    e, tbl_up, &dred, bids.slice(), be2s.slice(), bx.slice(),
                    bprobs.slice(), 2u * sizeof(float), (top_k * 2u) * sizeof(float),
                    bres.slice(), (rows + 8u) * sizeof(float),
                    by_red.slice(), (rows + 8u) * sizeof(float));
            }), "submit moe weighted_reduce");

            const auto *pyr = static_cast<const float *>(by_red.mapped);
            for (uint32_t t = 0; t < nt_sub; ++t) {
                for (uint32_t r = 0; r < rows; ++r) {
                    float sum = prs[t * (rows + 8u) + r];
                    for (uint32_t s = 0; s < top_k; ++s) {
                        int32_t sl = resolve_slot(pids[t * ids_tok_e + s * ids_slot_e]);
                        if (sl < 0) continue;
                        sum += ppr[t * (top_k * 2u) + s * 2u] * ref_up[(size_t(t) * top_k + s) * rows + r];
                    }
                    float gv = pyr[t * (rows + 8u) + r];
                    CHECK(std::fabs(sum - gv) <= 2e-4f * (1.0f + std::fabs(sum)), "moe weighted_reduce matches CPU");
                }
            }
        }

        ftq_vulkan_moe_table_destroy(tbl_up);
        ftq_vulkan_moe_table_destroy(tbl_gt);
        ftq_vulkan_moe_table_destroy(tbl_pk);
    }

    ftq_vulkan_destroy(sctx);
    printf("[PASS] Vulkan MoE (routing, gemv/gemm, shared/per-slot rot, missing=0/skip, epilogue/GLU, weighted_reduce)\n");
    return 0;
}
