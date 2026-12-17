// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

#include "ftq/ftq.h"
#include <cstdio>

extern int ftq_test_cpu_codec(void);
extern int ftq_test_cpu_security_ldlq(void);

#if defined(FTQ_WITH_METAL)
extern int ftq_test_metal_suite(void);
#endif

#if defined(FTQ_WITH_CUDA)
extern int ftq_test_cuda_core(void);
extern int ftq_test_cuda_gemm_matrix(void);
extern int ftq_test_cuda_gemm_f32(void);
extern int ftq_test_cuda_gemm_i8(void);
extern int ftq_test_cuda_moe(void);
extern int ftq_test_cuda_moe_grouped(void);
#endif

#if defined(FTQ_WITH_WEBGPU)
extern int ftq_test_webgpu_suite(void);
#endif

#if defined(FTQ_WITH_VULKAN)
extern int ftq_test_vulkan_core(void);
extern int ftq_test_vulkan_gemm(void);
extern int ftq_test_vulkan_moe(void);
#endif

int main(void) {
    if (ftq_test_cpu_codec() != 0) return 1;
#if defined(FTQ_WITH_METAL)
    if (ftq_test_metal_suite() != 0) return 1;
#endif
#if defined(FTQ_WITH_CUDA)
    if (ftq_test_cuda_core() != 0) return 1;
    if (ftq_test_cuda_gemm_matrix() != 0) return 1;
    if (ftq_test_cuda_gemm_f32() != 0) return 1;
    if (ftq_test_cuda_gemm_i8() != 0) return 1;
    if (ftq_test_cuda_moe() != 0) return 1;
    if (ftq_test_cuda_moe_grouped() != 0) return 1;
#endif
#if defined(FTQ_WITH_WEBGPU)
    if (ftq_test_webgpu_suite() != 0) return 1;
#endif
#if defined(FTQ_WITH_VULKAN)
    if (ftq_test_vulkan_core() != 0) return 1;
    if (ftq_test_vulkan_gemm() != 0) return 1;
    if (ftq_test_vulkan_moe() != 0) return 1;
#endif
    if (ftq_test_cpu_security_ldlq() != 0) return 1;
    std::printf("\nALL FTQ TESTS PASSED!\n");
    return 0;
}
