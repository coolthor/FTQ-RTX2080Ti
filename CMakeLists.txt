# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

cmake_minimum_required(VERSION 3.22)
project(ftq VERSION 1.0.0 LANGUAGES C CXX)
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FTQCompilerCache)

if(APPLE)
    set(FTQ_DEFAULT_METAL ON)
else()
    set(FTQ_DEFAULT_METAL OFF)
endif()

option(FTQ_BUILD_SHARED "Build libftq as a shared library" ON)
option(FTQ_BUILD_STATIC "Build libftq_static as a static library" ON)
option(FTQ_BUILD_TESTS  "Build unit tests" ON)
option(FTQ_BUILD_TOOLS  "Build ftq-cli tool" ON)
option(FTQ_ENABLE_METAL "Build Metal backend (macOS Apple Silicon)" ${FTQ_DEFAULT_METAL})
option(FTQ_ENABLE_CUDA  "Build CUDA backend (NVIDIA GPU)" OFF)
option(FTQ_ENABLE_WEBGPU "Build WebGPU backend (wgpu-native / Dawn)" OFF)
set(FTQ_WEBGPU_PROVIDER "wgpu-native" CACHE STRING "WebGPU C ABI provider (wgpu-native)")
set(FTQ_WEBGPU_ROOT "" CACHE PATH "Root directory of the WebGPU SDK (include/webgpu, lib)")
option(FTQ_ENABLE_VULKAN "Build Vulkan backend (cross-platform GPU)" OFF)
option(FTQ_VERIFY_I8_OVERFLOW "Scan tensor payloads on load to verify reconstructed INT8 values fit in [-127, 127] when fine_bits >= 1 permits theoretical overflow" OFF)
option(FTQ_CUDA_LINEINFO "Generate CUDA device line info (-lineinfo)" ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(APPLE)
    set(FTQ_LIB_INSTALL_RPATH "@loader_path")
    set(FTQ_BIN_INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
elseif(UNIX)
    set(FTQ_LIB_INSTALL_RPATH "$ORIGIN")
    set(FTQ_BIN_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
endif()

function(ftq_apply_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /O2 /W4 /EHsc- /GR- /fp:precise)
    else()
        target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti -ffp-contract=off)
    endif()
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(${target} PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
endfunction()

function(ftq_apply_warn_flags target)
    if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:/O2 /W4 /fp:precise>)
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-O3 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off>)
    endif()
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(${target} PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
endfunction()

set(FTQ_CORE_SOURCES
    src/core/ftq_tables.cpp
    src/core/ftq_fwht.cpp
    src/core/ftq_decode.cpp
    src/core/ftq_encode.cpp
    src/core/ftq_pool.cpp
)

add_library(ftq_core OBJECT ${FTQ_CORE_SOURCES})
target_include_directories(ftq_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
ftq_apply_flags(ftq_core)

set(FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_core>)

# Per-ISA SIMD translation units (each compiled with its own ISA flags to avoid COMDAT bleed)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/neon/ftq_neon.cpp")
        add_library(ftq_neon OBJECT src/simd/neon/ftq_neon.cpp)
        target_include_directories(ftq_neon PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_neon)
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_NEON=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_neon>)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/avx2/ftq_avx2.cpp")
        add_library(ftq_avx2 OBJECT src/simd/avx2/ftq_avx2.cpp)
        target_include_directories(ftq_avx2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_avx2)
        if(MSVC)
            target_compile_options(ftq_avx2 PRIVATE /arch:AVX2)
        else()
            target_compile_options(ftq_avx2 PRIVATE -mavx2 -mfma -mbmi2)
        endif()
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_AVX2=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_avx2>)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/simd/avx512/ftq_avx512.cpp")
        add_library(ftq_avx512 OBJECT src/simd/avx512/ftq_avx512.cpp)
        target_include_directories(ftq_avx512 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
        ftq_apply_flags(ftq_avx512)
        if(MSVC)
            target_compile_options(ftq_avx512 PRIVATE /arch:AVX512)
        else()
            target_compile_options(ftq_avx512 PRIVATE -mavx512f -mavx512bw -mavx512vl -mavx512dq)
        endif()
        target_compile_definitions(ftq_core PRIVATE FTQ_HAVE_AVX512=1)
        list(APPEND FTQ_OBJECT_LIBS $<TARGET_OBJECTS:ftq_avx512>)
    endif()
endif()

find_package(Threads REQUIRED)

if(FTQ_BUILD_SHARED)
    if(WIN32)
        # Compile core sources directly with FTQ_BUILDING_DLL so __declspec(dllexport) is applied on MSVC/MinGW
        set(FTQ_SIMD_OBJS ${FTQ_OBJECT_LIBS})
        list(REMOVE_ITEM FTQ_SIMD_OBJS $<TARGET_OBJECTS:ftq_core>)
        add_library(ftq SHARED ${FTQ_CORE_SOURCES} ${FTQ_SIMD_OBJS})
        ftq_apply_flags(ftq)
        if(TARGET ftq_neon)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_NEON=1)
        endif()
        if(TARGET ftq_avx2)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_AVX2=1)
        endif()
        if(TARGET ftq_avx512)
            target_compile_definitions(ftq PRIVATE FTQ_HAVE_AVX512=1)
        endif()
    else()
        add_library(ftq SHARED ${FTQ_OBJECT_LIBS})
    endif()
    target_include_directories(ftq PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_definitions(ftq PRIVATE FTQ_BUILDING_DLL INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_DLL>)
    set_target_properties(ftq PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 1)
    target_link_libraries(ftq PRIVATE Threads::Threads)
    if(UNIX AND NOT APPLE)
        target_link_libraries(ftq PRIVATE m)
    endif()
endif()

if(FTQ_BUILD_STATIC)
    add_library(ftq_static STATIC ${FTQ_OBJECT_LIBS})
    target_include_directories(ftq_static PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_link_libraries(ftq_static PUBLIC Threads::Threads)
    if(UNIX AND NOT APPLE)
        target_link_libraries(ftq_static PUBLIC m)
    endif()
endif()

# Prefer linking GPU backends and tools against shared `ftq` when built so GPU shared libs
# never re-export duplicate core `_ftq_*` symbols and shared-only builds link cleanly.
if(FTQ_BUILD_SHARED)
    set(FTQ_GPU_LINK_TARGET ftq)
    set(FTQ_LINK_TARGET ftq)
elseif(FTQ_BUILD_STATIC)
    set(FTQ_GPU_LINK_TARGET ftq_static)
    set(FTQ_LINK_TARGET ftq_static)
else()
    message(FATAL_ERROR "At least one of FTQ_BUILD_SHARED or FTQ_BUILD_STATIC must be ON")
endif()

# Optional Apple Metal Backend
set(FTQ_METAL_SOURCES
    src/metal/ftq_metal_shaders_core.mm
    src/metal/ftq_metal_shaders_gemm.mm
    src/metal/ftq_metal_context.mm
    src/metal/ftq_metal_gemm.mm
    src/metal/ftq_metal_decode.mm
    src/metal/ftq_metal_moe_table.mm
    src/metal/ftq_metal_moe_gemm.mm
    src/metal/ftq_metal_epilogue.mm
)
if(FTQ_ENABLE_METAL AND APPLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/metal/ftq_metal_context.mm")
    enable_language(OBJCXX)
    add_library(ftq_metal SHARED ${FTQ_METAL_SOURCES})
    set_target_properties(ftq_metal PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_metal PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_include_directories(ftq_metal PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
    target_compile_options(ftq_metal PRIVATE -O3 -fobjc-arc -Wall -Wextra -Wno-unused-parameter)
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(ftq_metal PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
    target_link_libraries(ftq_metal PRIVATE ${FTQ_GPU_LINK_TARGET} "-framework Foundation" "-framework Metal")
endif()

# Optional NVIDIA CUDA Backend
set(FTQ_CUDA_SOURCES
    src/cuda/ftq_cuda_context.cu
    src/cuda/ftq_cuda_fwht.cu
    src/cuda/ftq_cuda_gemm.cu
    src/cuda/ftq_cuda_gemm_i8.cu
    src/cuda/ftq_cuda_gemm_fused.cu
    src/cuda/ftq_cuda_decode.cu
    src/cuda/ftq_cuda_moe_table.cu
    src/cuda/ftq_cuda_moe_gemm.cu
    src/cuda/ftq_cuda_moe_grouped.cu
    src/cuda/ftq_cuda_moe_prefill_fast.cu
)
if(FTQ_ENABLE_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/ftq_cuda_context.cu")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "80;86;89;120")
    endif()
    enable_language(CUDA)
    add_library(ftq_cuda SHARED ${FTQ_CUDA_SOURCES})
    set_target_properties(ftq_cuda PROPERTIES
        VERSION 2.1.0
        SOVERSION 2
        CUDA_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_include_directories(ftq_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core)
    target_compile_definitions(ftq_cuda PRIVATE FTQ_BUILDING_CUDA_DLL INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_CUDA_DLL>)
    if(FTQ_VERIFY_I8_OVERFLOW)
        target_compile_definitions(ftq_cuda PRIVATE FTQ_VERIFY_I8_OVERFLOW=1)
    endif()
    target_compile_options(ftq_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${FTQ_CUDA_LINEINFO}>>:-lineinfo>
    )
    target_link_libraries(ftq_cuda PRIVATE ${FTQ_GPU_LINK_TARGET})
endif()

# Optional WebGPU Backend
if(FTQ_ENABLE_WEBGPU AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/ftq_webgpu_context.cpp")
    if(NOT FTQ_WEBGPU_PROVIDER STREQUAL "wgpu-native")
        message(FATAL_ERROR "Unsupported FTQ_WEBGPU_PROVIDER='${FTQ_WEBGPU_PROVIDER}' (expected 'wgpu-native')")
    endif()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    set(_ftq_webgpu_hints)
    if(FTQ_WEBGPU_ROOT)
        list(APPEND _ftq_webgpu_hints "${FTQ_WEBGPU_ROOT}")
    endif()
    if(DEFINED ENV{FTQ_WEBGPU_ROOT} AND NOT "$ENV{FTQ_WEBGPU_ROOT}" STREQUAL "")
        list(APPEND _ftq_webgpu_hints "$ENV{FTQ_WEBGPU_ROOT}")
    endif()
    if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
        list(APPEND _ftq_webgpu_hints
            "$ENV{HOME}/.local/wgpu-native/v29.0.1.1"
            "$ENV{HOME}/.local/wgpu-native")
    endif()

    find_path(FTQ_WEBGPU_INCLUDE_DIR
        NAMES webgpu/webgpu.h
        HINTS ${_ftq_webgpu_hints}
        PATH_SUFFIXES include
    )
    find_library(FTQ_WEBGPU_LIBRARY
        NAMES wgpu_native
        HINTS ${_ftq_webgpu_hints}
        PATH_SUFFIXES lib lib64
    )
    if(NOT FTQ_WEBGPU_INCLUDE_DIR OR NOT FTQ_WEBGPU_LIBRARY)
        message(FATAL_ERROR "FTQ_ENABLE_WEBGPU=ON but wgpu-native was not found. Set -DFTQ_WEBGPU_ROOT=<sdk-dir>.")
    endif()
    get_filename_component(FTQ_WEBGPU_LIB_DIR "${FTQ_WEBGPU_LIBRARY}" DIRECTORY)

    set(FTQ_WGSL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/shaders")
    set(FTQ_WGSL_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/webgpu_generated")
    set(FTQ_WGSL_HEADER "${FTQ_WGSL_GEN_DIR}/ftq_wgsl_shaders.hpp")
    file(GLOB FTQ_WGSL_FILES CONFIGURE_DEPENDS "${FTQ_WGSL_DIR}/*.wgsl")
    add_custom_command(
        OUTPUT "${FTQ_WGSL_HEADER}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${FTQ_WGSL_GEN_DIR}"
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/embed_wgsl.py"
            --input_dir "${FTQ_WGSL_DIR}"
            --output_file "${FTQ_WGSL_HEADER}"
        DEPENDS ${FTQ_WGSL_FILES} "${CMAKE_CURRENT_SOURCE_DIR}/src/webgpu/embed_wgsl.py"
        COMMENT "Embedding FTQ WGSL shaders into ftq_wgsl_shaders.hpp"
        VERBATIM
    )
    add_custom_target(ftq_webgpu_shaders DEPENDS "${FTQ_WGSL_HEADER}")

    set(FTQ_WEBGPU_SOURCES
        src/webgpu/ftq_webgpu_provider_wgpu.cpp
        src/webgpu/ftq_webgpu_context.cpp
        src/webgpu/ftq_webgpu_decode.cpp
        src/webgpu/ftq_webgpu_gemm.cpp
        src/webgpu/ftq_webgpu_epilogue.cpp
        "${FTQ_WGSL_HEADER}"
    )
    add_library(ftq_webgpu SHARED ${FTQ_WEBGPU_SOURCES})
    add_dependencies(ftq_webgpu ftq_webgpu_shaders)
    set_target_properties(ftq_webgpu PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH};${FTQ_WEBGPU_LIB_DIR}"
    )
    ftq_apply_warn_flags(ftq_webgpu)
    target_include_directories(ftq_webgpu
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
            "${FTQ_WEBGPU_INCLUDE_DIR}"
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src/core
            "${FTQ_WGSL_GEN_DIR}"
    )
    target_compile_definitions(ftq_webgpu
        PRIVATE FTQ_BUILDING_WEBGPU_DLL
        INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_WEBGPU_DLL>
    )
    target_link_libraries(ftq_webgpu PRIVATE ${FTQ_GPU_LINK_TARGET} Threads::Threads "${FTQ_WEBGPU_LIBRARY}")
    if(APPLE)
        target_link_libraries(ftq_webgpu PRIVATE "-framework Foundation" "-framework Metal" "-framework QuartzCore")
    endif()
endif()

# Optional Cross-Platform Vulkan Backend
set(FTQ_VULKAN_SOURCES
    src/vulkan/ftq_vulkan_context.cpp
    src/vulkan/ftq_vulkan_encoder.cpp
    src/vulkan/ftq_vulkan_tensor.cpp
    src/vulkan/ftq_vulkan_fwht.cpp
    src/vulkan/ftq_vulkan_decode.cpp
    src/vulkan/ftq_vulkan_gemm.cpp
    src/vulkan/ftq_vulkan_moe.cpp
)
set(FTQ_VULKAN_SHADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_cols.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/fwht128_cols_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_f32.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/precompute_i8_row_params.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/decode_i8.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/check_i8_overflow.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/get_rows.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/copy_pad_2d.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/copy_pad_2d_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemv.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemv_f16.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/gemm_tiled.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/epilogue.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_route_map.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_fwht_pre.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_fwht_post.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_gemv.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_gemm.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_weighted_reduce.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_check_shared_signs.comp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/moe_zero_missing.comp
)
if(FTQ_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/ftq_vulkan_context.cpp")
    find_package(Vulkan REQUIRED)
    include(FTQVulkanShaders)
    ftq_vulkan_compile_shaders(
        FTQ_VULKAN_SPV_CPP
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/shaders/common"
        ${FTQ_VULKAN_SHADERS}
    )
    add_library(ftq_vulkan SHARED ${FTQ_VULKAN_SOURCES} ${FTQ_VULKAN_SPV_CPP})
    set_target_properties(ftq_vulkan PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        INSTALL_RPATH "${FTQ_LIB_INSTALL_RPATH}"
    )
    target_include_directories(ftq_vulkan PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_include_directories(ftq_vulkan PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/core
        ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan
        ${CMAKE_CURRENT_BINARY_DIR}/vulkan_spv
    )
    target_compile_definitions(ftq_vulkan PRIVATE FTQ_BUILDING_VULKAN_DLL
        INTERFACE $<$<BOOL:${WIN32}>:FTQ_USING_VULKAN_DLL>)
    ftq_apply_flags(ftq_vulkan)
    target_link_libraries(ftq_vulkan PRIVATE ${FTQ_GPU_LINK_TARGET} Vulkan::Vulkan)
endif()

if(FTQ_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_cli.cpp")
    add_executable(ftq-cli tools/ftq_cli.cpp)
    ftq_apply_warn_flags(ftq-cli)
    if(DEFINED FTQ_BIN_INSTALL_RPATH)
        set_target_properties(ftq-cli PROPERTIES INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH}")
    endif()
    target_link_libraries(ftq-cli PRIVATE ${FTQ_LINK_TARGET})
endif()

if(FTQ_BUILD_TOOLS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench.cpp")
    set(FTQ_BENCH_SOURCES tools/ftq_bench.cpp)
    if(TARGET ftq_metal AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_metal.mm")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_metal.mm)
    endif()
    if(TARGET ftq_cuda AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_cuda.cu")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_cuda.cu)
    endif()
    if(TARGET ftq_vulkan AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_vulkan.cpp")
        list(APPEND FTQ_BENCH_SOURCES tools/ftq_bench_vulkan.cpp)
    endif()
    add_executable(ftq-bench ${FTQ_BENCH_SOURCES})
    ftq_apply_warn_flags(ftq-bench)
    if(DEFINED FTQ_BIN_INSTALL_RPATH)
        set_target_properties(ftq-bench PROPERTIES INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH}")
    endif()
    target_include_directories(ftq-bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ftq-bench PRIVATE ${FTQ_LINK_TARGET} Threads::Threads)
    if(TARGET ftq_metal)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_METAL=1)
        target_compile_options(ftq-bench PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(ftq-bench PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_CUDA=1)
        target_compile_options(ftq-bench PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        target_link_libraries(ftq-bench PRIVATE ftq_cuda)
    endif()
    if(TARGET ftq_vulkan)
        target_compile_definitions(ftq-bench PRIVATE FTQ_BENCH_HAS_VULKAN=1)
        target_link_libraries(ftq-bench PRIVATE ftq_vulkan Vulkan::Vulkan)
    endif()
endif()

if(FTQ_BUILD_TOOLS AND TARGET ftq_webgpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu.cpp")
    set(FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu.cpp)
    if(TARGET ftq_metal AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu_metal.mm")
        list(APPEND FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu_metal.mm)
    endif()
    if(TARGET ftq_cuda AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/ftq_bench_webgpu_cuda.cu")
        list(APPEND FTQ_BENCH_WEBGPU_SOURCES tools/ftq_bench_webgpu_cuda.cu)
    endif()
    add_executable(ftq-bench-webgpu ${FTQ_BENCH_WEBGPU_SOURCES})
    ftq_apply_warn_flags(ftq-bench-webgpu)
    set_target_properties(ftq-bench-webgpu PROPERTIES
        BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        INSTALL_RPATH "${FTQ_BIN_INSTALL_RPATH};${FTQ_WEBGPU_LIB_DIR}"
    )
    target_include_directories(ftq-bench-webgpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ftq-bench-webgpu PRIVATE ${FTQ_LINK_TARGET} ftq_webgpu "${FTQ_WEBGPU_LIBRARY}" Threads::Threads)
    if(TARGET ftq_metal)
        target_compile_definitions(ftq-bench-webgpu PRIVATE FTQ_BENCH_HAS_METAL=1)
        target_compile_options(ftq-bench-webgpu PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
        target_link_libraries(ftq-bench-webgpu PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        target_compile_definitions(ftq-bench-webgpu PRIVATE FTQ_BENCH_HAS_CUDA=1)
        target_compile_options(ftq-bench-webgpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
        target_link_libraries(ftq-bench-webgpu PRIVATE ftq_cuda)
    endif()
endif()

if(FTQ_BUILD_TESTS)
    enable_testing()

    function(ftq_add_test_suite_obj obj_target)
        add_library(${obj_target} OBJECT ${ARGN})
        ftq_apply_warn_flags(${obj_target})
        target_link_libraries(${obj_target} PRIVATE ${FTQ_LINK_TARGET})
        target_include_directories(${obj_target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/common
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda
        )
    endfunction()

    function(ftq_add_ctest_suite test_name entry_symbol obj_target)
        add_executable(${test_name} tests/common/test_runner_main.cpp $<TARGET_OBJECTS:${obj_target}>)
        ftq_apply_warn_flags(${test_name})
        target_compile_definitions(${test_name} PRIVATE FTQ_TEST_ENTRY=${entry_symbol})
        target_link_libraries(${test_name} PRIVATE ${FTQ_LINK_TARGET} Threads::Threads ${ARGN})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    ftq_add_test_suite_obj(ftq_test_cpu_codec_obj tests/cpu/test_cpu_codec.cpp)
    ftq_add_test_suite_obj(ftq_test_cpu_security_obj tests/cpu/test_cpu_security_ldlq.cpp)
    ftq_add_ctest_suite(test_ftq_cpu_codec ftq_test_cpu_codec ftq_test_cpu_codec_obj)
    ftq_add_ctest_suite(test_ftq_cpu_security ftq_test_cpu_security_ldlq ftq_test_cpu_security_obj)

    set(FTQ_TEST_OBJECTS
        $<TARGET_OBJECTS:ftq_test_cpu_codec_obj>
        $<TARGET_OBJECTS:ftq_test_cpu_security_obj>
    )

    add_executable(test_ftq tests/test_ftq.cpp)
    ftq_apply_warn_flags(test_ftq)
    target_link_libraries(test_ftq PRIVATE ${FTQ_LINK_TARGET} Threads::Threads)

    if(TARGET ftq_metal)
        ftq_add_test_suite_obj(ftq_test_metal_obj tests/metal/test_metal_runner.cpp tests/test_metal_interop.mm tests/metal/test_metal_moe_dynamic.mm)
        set_source_files_properties(tests/test_metal_interop.mm tests/metal/test_metal_moe_dynamic.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        ftq_add_ctest_suite(test_ftq_metal ftq_test_metal_suite ftq_test_metal_obj ftq_metal "-framework Foundation" "-framework Metal")
        list(APPEND FTQ_TEST_OBJECTS $<TARGET_OBJECTS:ftq_test_metal_obj>)
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_METAL=1)
        target_link_libraries(test_ftq PRIVATE ftq_metal "-framework Foundation" "-framework Metal")
    endif()
    if(TARGET ftq_cuda)
        ftq_add_test_suite_obj(ftq_test_cuda_core_obj tests/cuda/test_cuda_core.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_matrix_obj tests/cuda/test_cuda_gemm_matrix.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_f32_obj tests/cuda/test_cuda_gemm_f32.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_gemm_i8_obj tests/cuda/test_cuda_gemm_i8.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_moe_obj tests/cuda/test_cuda_moe.cu)
        ftq_add_test_suite_obj(ftq_test_cuda_moe_grouped_obj tests/cuda/test_cuda_moe_grouped.cu)
        foreach(cuda_obj IN ITEMS
                ftq_test_cuda_core_obj ftq_test_cuda_gemm_matrix_obj
                ftq_test_cuda_gemm_f32_obj ftq_test_cuda_gemm_i8_obj ftq_test_cuda_moe_obj
                ftq_test_cuda_moe_grouped_obj)
            target_link_libraries(${cuda_obj} PRIVATE ftq_cuda)
        endforeach()
        ftq_add_ctest_suite(test_ftq_cuda_core ftq_test_cuda_core ftq_test_cuda_core_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_matrix ftq_test_cuda_gemm_matrix ftq_test_cuda_gemm_matrix_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_f32 ftq_test_cuda_gemm_f32 ftq_test_cuda_gemm_f32_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_gemm_i8 ftq_test_cuda_gemm_i8 ftq_test_cuda_gemm_i8_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_moe ftq_test_cuda_moe ftq_test_cuda_moe_obj ftq_cuda)
        ftq_add_ctest_suite(test_ftq_cuda_moe_grouped ftq_test_cuda_moe_grouped ftq_test_cuda_moe_grouped_obj ftq_cuda)
        list(APPEND FTQ_TEST_OBJECTS
            $<TARGET_OBJECTS:ftq_test_cuda_core_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_matrix_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_f32_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_gemm_i8_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_moe_obj>
            $<TARGET_OBJECTS:ftq_test_cuda_moe_grouped_obj>
        )
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_CUDA=1)
        target_link_libraries(test_ftq PRIVATE ftq_cuda)
    endif()
    if(TARGET ftq_webgpu AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/webgpu/test_webgpu.cpp")
        ftq_add_test_suite_obj(ftq_test_webgpu_obj tests/webgpu/test_webgpu.cpp)
        target_link_libraries(ftq_test_webgpu_obj PRIVATE ftq_webgpu)
        ftq_add_ctest_suite(test_ftq_webgpu ftq_test_webgpu_suite ftq_test_webgpu_obj ftq_webgpu "${FTQ_WEBGPU_LIBRARY}")
        set_target_properties(test_ftq_webgpu PROPERTIES
            BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        )
        list(APPEND FTQ_TEST_OBJECTS $<TARGET_OBJECTS:ftq_test_webgpu_obj>)
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_WEBGPU=1)
        target_link_libraries(test_ftq PRIVATE ftq_webgpu "${FTQ_WEBGPU_LIBRARY}")
        set_target_properties(test_ftq PROPERTIES
            BUILD_RPATH "${FTQ_WEBGPU_LIB_DIR}"
        )
    endif()
    if(TARGET ftq_vulkan)
        ftq_add_test_suite_obj(ftq_test_vulkan_core_obj tests/vulkan/test_vulkan_core.cpp)
        ftq_add_test_suite_obj(ftq_test_vulkan_gemm_obj tests/vulkan/test_vulkan_gemm.cpp)
        ftq_add_test_suite_obj(ftq_test_vulkan_moe_obj tests/vulkan/test_vulkan_moe.cpp)
        foreach(vk_obj IN ITEMS
                ftq_test_vulkan_core_obj ftq_test_vulkan_gemm_obj ftq_test_vulkan_moe_obj)
            target_link_libraries(${vk_obj} PRIVATE ftq_vulkan Vulkan::Vulkan)
        endforeach()
        ftq_add_ctest_suite(test_ftq_vulkan_core ftq_test_vulkan_core ftq_test_vulkan_core_obj ftq_vulkan Vulkan::Vulkan)
        ftq_add_ctest_suite(test_ftq_vulkan_gemm ftq_test_vulkan_gemm ftq_test_vulkan_gemm_obj ftq_vulkan Vulkan::Vulkan)
        ftq_add_ctest_suite(test_ftq_vulkan_moe ftq_test_vulkan_moe ftq_test_vulkan_moe_obj ftq_vulkan Vulkan::Vulkan)
        set_tests_properties(
            test_ftq_vulkan_core test_ftq_vulkan_gemm test_ftq_vulkan_moe
            PROPERTIES
                LABELS "vulkan;full"
                RESOURCE_LOCK gpu
        )
        set_property(TEST test_ftq_vulkan_core APPEND PROPERTY LABELS "smoke")
        list(APPEND FTQ_TEST_OBJECTS
            $<TARGET_OBJECTS:ftq_test_vulkan_core_obj>
            $<TARGET_OBJECTS:ftq_test_vulkan_gemm_obj>
            $<TARGET_OBJECTS:ftq_test_vulkan_moe_obj>
        )
        target_compile_definitions(test_ftq PRIVATE FTQ_WITH_VULKAN=1)
        target_link_libraries(test_ftq PRIVATE ftq_vulkan Vulkan::Vulkan)
    endif()
    target_sources(test_ftq PRIVATE ${FTQ_TEST_OBJECTS})

    set_tests_properties(test_ftq_cpu_codec PROPERTIES LABELS "cpu;smoke;full")
    set_tests_properties(test_ftq_cpu_security PROPERTIES LABELS "cpu;full")

    if(TARGET ftq_cuda)
        set_tests_properties(test_ftq_cuda_core PROPERTIES
            LABELS "cuda;smoke;full"
            ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
            RESOURCE_LOCK gpu
        )
        set_tests_properties(
            test_ftq_cuda_gemm_matrix
            test_ftq_cuda_gemm_f32
            test_ftq_cuda_gemm_i8
            test_ftq_cuda_moe
            test_ftq_cuda_moe_grouped
            PROPERTIES
                LABELS "cuda;full"
                ENVIRONMENT "CUDA_DEVICE_ORDER=PCI_BUS_ID"
                RESOURCE_LOCK gpu
        )
    endif()

    if(TARGET ftq_metal)
        set_tests_properties(test_ftq_metal PROPERTIES
            LABELS "metal;full"
            RESOURCE_LOCK gpu
        )
        add_test(NAME test_ftq_metal_smoke COMMAND test_ftq_metal)
        set_tests_properties(test_ftq_metal_smoke PROPERTIES
            LABELS "metal;smoke"
            ENVIRONMENT "FTQ_METAL_SECTION=15f"
            RESOURCE_LOCK gpu
        )
    endif()

    if(TARGET test_ftq_webgpu)
        set_tests_properties(test_ftq_webgpu PROPERTIES
            LABELS "webgpu;full"
            RESOURCE_LOCK gpu
        )
        add_test(NAME test_ftq_webgpu_smoke COMMAND test_ftq_webgpu)
        set_tests_properties(test_ftq_webgpu_smoke PROPERTIES
            LABELS "webgpu;smoke"
            ENVIRONMENT "FTQ_WEBGPU_SECTION=smoke"
            RESOURCE_LOCK gpu
        )
    endif()

    add_custom_target(ftq_smoke DEPENDS test_ftq_cpu_codec)
    if(TARGET test_ftq_cuda_core)
        add_dependencies(ftq_smoke test_ftq_cuda_core)
    endif()
    if(TARGET test_ftq_metal)
        add_dependencies(ftq_smoke test_ftq_metal)
    endif()
    if(TARGET test_ftq_webgpu)
        add_dependencies(ftq_smoke test_ftq_webgpu)
    endif()
    if(TARGET test_ftq_vulkan_core)
        add_dependencies(ftq_smoke test_ftq_vulkan_core)
    endif()
endif()

set(FTQ_INSTALL_TARGETS)
if(TARGET ftq)
    list(APPEND FTQ_INSTALL_TARGETS ftq)
endif()
if(TARGET ftq_static)
    list(APPEND FTQ_INSTALL_TARGETS ftq_static)
endif()
if(TARGET ftq_metal)
    list(APPEND FTQ_INSTALL_TARGETS ftq_metal)
endif()
if(TARGET ftq_cuda)
    list(APPEND FTQ_INSTALL_TARGETS ftq_cuda)
endif()
if(TARGET ftq_webgpu)
    list(APPEND FTQ_INSTALL_TARGETS ftq_webgpu)
endif()
if(TARGET ftq_vulkan)
    list(APPEND FTQ_INSTALL_TARGETS ftq_vulkan)
endif()
if(TARGET ftq-cli)
    list(APPEND FTQ_INSTALL_TARGETS ftq-cli)
endif()

if(FTQ_INSTALL_TARGETS)
    install(TARGETS ${FTQ_INSTALL_TARGETS}
        EXPORT ftqTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
    install(DIRECTORY include/ftq DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES LICENSE NOTICE LICENSING.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
    install(EXPORT ftqTargets
        FILE ftqTargets.cmake
        NAMESPACE ftq::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftq
    )
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ftqConfig.cmake"
        "include(CMakeFindDependencyMacro)\nfind_dependency(Threads)\nif(${FTQ_ENABLE_VULKAN})\n    find_dependency(Vulkan)\nendif()\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/ftqTargets.cmake\")\n")
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/ftqConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftq
    )
endif()
