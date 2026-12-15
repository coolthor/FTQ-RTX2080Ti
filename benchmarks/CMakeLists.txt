cmake_minimum_required(VERSION 3.20)
project(ftq_benchmarks LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(FTQ_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
list(APPEND CMAKE_MODULE_PATH "${FTQ_ROOT_DIR}/cmake")
include(FTQCompilerCache)
if(DEFINED ENV{FTQ_BUILD_DIR})
    set(_default_ftq_build_dir "$ENV{FTQ_BUILD_DIR}")
else()
    set(_default_ftq_build_dir "${FTQ_ROOT_DIR}/build")
endif()
set(FTQ_BUILD_DIR "${_default_ftq_build_dir}" CACHE PATH "Path to FTQ build directory (or parent preset build directory)")

if(DEFINED ENV{LLAMA_CPP_DIR})
    set(_default_llama_cpp_dir "$ENV{LLAMA_CPP_DIR}")
else()
    set(_default_llama_cpp_dir "")
endif()
set(LLAMA_CPP_DIR "${_default_llama_cpp_dir}" CACHE PATH "Path to llama.cpp source root")

if(NOT LLAMA_CPP_DIR OR NOT EXISTS "${LLAMA_CPP_DIR}/ggml/include/ggml.h")
    message(FATAL_ERROR "LLAMA_CPP_DIR must point to a llama.cpp checkout containing ggml/include/ggml.h (pass -DLLAMA_CPP_DIR=/path/to/llama.cpp)")
endif()

if(DEFINED ENV{LLAMA_BUILD_DIR})
    set(_default_llama_build_dir "$ENV{LLAMA_BUILD_DIR}")
else()
    set(_default_llama_build_dir "${LLAMA_CPP_DIR}/build")
endif()
set(LLAMA_BUILD_DIR "${_default_llama_build_dir}" CACHE PATH "Path to llama.cpp build directory")

get_filename_component(_ftq_build_abs "${FTQ_BUILD_DIR}" ABSOLUTE BASE_DIR "${FTQ_ROOT_DIR}")
get_filename_component(_llama_build_abs "${LLAMA_BUILD_DIR}" ABSOLUTE BASE_DIR "${FTQ_ROOT_DIR}")

set(_ftq_search_dirs "${_ftq_build_abs}" "${_ftq_build_abs}/Release")
if(NOT EXISTS "${_ftq_build_abs}/CMakeCache.txt")
    file(GLOB _ftq_child_dirs LIST_DIRECTORIES true "${_ftq_build_abs}/*")
    foreach(_dir IN LISTS _ftq_child_dirs)
        if(IS_DIRECTORY "${_dir}")
            list(APPEND _ftq_search_dirs "${_dir}" "${_dir}/Release")
        endif()
    endforeach()
endif()

set(FTQ_BENCH_BACKEND "AUTO" CACHE STRING "Benchmark GPU backend: AUTO, CUDA, or METAL")
set_property(CACHE FTQ_BENCH_BACKEND PROPERTY STRINGS AUTO CUDA METAL)

unset(FTQ_CUDA_LIBRARY CACHE)
unset(FTQ_METAL_LIBRARY CACHE)
unset(FTQ_LIBRARY CACHE)
find_library(FTQ_CUDA_LIBRARY NAMES ftq_cuda HINTS ${_ftq_search_dirs} NO_DEFAULT_PATH)
find_library(FTQ_METAL_LIBRARY NAMES ftq_metal HINTS ${_ftq_search_dirs} NO_DEFAULT_PATH)

unset(GGML_CUDA_LIBRARY CACHE)
unset(GGML_METAL_LIBRARY CACHE)
set(_llama_search_dirs
    "${_llama_build_abs}/bin"
    "${_llama_build_abs}"
    "${_llama_build_abs}/ggml/src"
    "${_llama_build_abs}/bin/Release"
)
find_library(GGML_CUDA_LIBRARY NAMES ggml-cuda HINTS ${_llama_search_dirs} NO_DEFAULT_PATH)
find_library(GGML_METAL_LIBRARY NAMES ggml-metal HINTS ${_llama_search_dirs} NO_DEFAULT_PATH)

if(FTQ_BENCH_BACKEND STREQUAL "CUDA")
    set(_use_cuda ON)
    set(_use_metal OFF)
elseif(FTQ_BENCH_BACKEND STREQUAL "METAL")
    set(_use_cuda OFF)
    set(_use_metal ON)
elseif(FTQ_CUDA_LIBRARY AND GGML_CUDA_LIBRARY)
    set(_use_cuda ON)
    set(_use_metal OFF)
elseif(APPLE AND FTQ_METAL_LIBRARY AND GGML_METAL_LIBRARY)
    set(_use_cuda OFF)
    set(_use_metal ON)
else()
    message(FATAL_ERROR
        "Could not auto-detect GPU backend libraries (CUDA: ftq_cuda + ggml-cuda, or macOS Metal: ftq_metal + ggml-metal) "
        "under FTQ_BUILD_DIR=${FTQ_BUILD_DIR} and LLAMA_BUILD_DIR=${LLAMA_BUILD_DIR}.")
endif()

if(_use_cuda)
    if(NOT FTQ_CUDA_LIBRARY)
        message(FATAL_ERROR "Could not find libftq_cuda under FTQ_BUILD_DIR=${FTQ_BUILD_DIR}.")
    endif()
    if(NOT GGML_CUDA_LIBRARY)
        message(FATAL_ERROR "Could not find libggml-cuda under LLAMA_BUILD_DIR=${LLAMA_BUILD_DIR}.")
    endif()
    get_filename_component(_ftq_lib_dir "${FTQ_CUDA_LIBRARY}" DIRECTORY)
    get_filename_component(_llama_lib_dir "${GGML_CUDA_LIBRARY}" DIRECTORY)
    set(_ftq_gpu_lib "${FTQ_CUDA_LIBRARY}")
    set(_ggml_gpu_lib ggml-cuda)
    set(_bench_backend_def FTQ_BENCH_USE_CUDA=1)
else()
    if(NOT FTQ_METAL_LIBRARY)
        message(FATAL_ERROR "Could not find libftq_metal under FTQ_BUILD_DIR=${FTQ_BUILD_DIR}.")
    endif()
    if(NOT GGML_METAL_LIBRARY)
        message(FATAL_ERROR "Could not find libggml-metal under LLAMA_BUILD_DIR=${LLAMA_BUILD_DIR}.")
    endif()
    get_filename_component(_ftq_lib_dir "${FTQ_METAL_LIBRARY}" DIRECTORY)
    get_filename_component(_llama_lib_dir "${GGML_METAL_LIBRARY}" DIRECTORY)
    set(_ftq_gpu_lib "${FTQ_METAL_LIBRARY}")
    set(_ggml_gpu_lib ggml-metal)
    set(_bench_backend_def FTQ_BENCH_USE_METAL=1)
endif()

find_library(FTQ_LIBRARY NAMES ftq HINTS "${_ftq_lib_dir}" ${_ftq_search_dirs} NO_DEFAULT_PATH)
if(NOT FTQ_LIBRARY)
    message(FATAL_ERROR "Could not find libftq under FTQ_BUILD_DIR=${FTQ_BUILD_DIR}.")
endif()

message(STATUS "FTQ libs: ${_ftq_lib_dir} (backend=${_bench_backend_def})")
message(STATUS "GGML libs: ${_llama_lib_dir}")

add_executable(bench_vs_gguf bench_vs_gguf.cpp)
target_compile_options(bench_vs_gguf PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(bench_vs_gguf PRIVATE ${_bench_backend_def})
target_include_directories(bench_vs_gguf PRIVATE
    "${FTQ_ROOT_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_link_directories(bench_vs_gguf PRIVATE
    "${_ftq_lib_dir}"
    "${_llama_lib_dir}"
)
target_link_libraries(bench_vs_gguf PRIVATE
    "${FTQ_LIBRARY}"
    "${_ftq_gpu_lib}"
    ggml
    ggml-base
    ggml-cpu
    ${_ggml_gpu_lib}
)
set_target_properties(bench_vs_gguf PROPERTIES
    BUILD_RPATH "${_ftq_lib_dir};${_llama_lib_dir}"
)

if(_use_metal)
    enable_language(OBJCXX)
    add_executable(bench_rowtile_moe_vs_gguf
        bench_rowtile_moe_vs_gguf.cpp
        bench_rowtile_moe_metal.mm
    )
    target_compile_options(bench_rowtile_moe_vs_gguf PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:OBJCXX>:-Wall -Wextra -Wpedantic -fobjc-arc>
    )
    target_link_libraries(bench_rowtile_moe_vs_gguf PRIVATE "-framework Foundation" "-framework Metal")
else()
    find_package(CUDAToolkit REQUIRED)
    add_executable(bench_rowtile_moe_vs_gguf
        bench_rowtile_moe_vs_gguf.cpp
    )
    target_compile_options(bench_rowtile_moe_vs_gguf PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(bench_rowtile_moe_vs_gguf PRIVATE CUDA::cudart)
endif()

target_compile_definitions(bench_rowtile_moe_vs_gguf PRIVATE ${_bench_backend_def})
target_include_directories(bench_rowtile_moe_vs_gguf PRIVATE
    "${FTQ_ROOT_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_link_directories(bench_rowtile_moe_vs_gguf PRIVATE
    "${_ftq_lib_dir}"
    "${_llama_lib_dir}"
)
target_link_libraries(bench_rowtile_moe_vs_gguf PRIVATE
    "${FTQ_LIBRARY}"
    "${_ftq_gpu_lib}"
    ggml
    ggml-base
    ggml-cpu
    ${_ggml_gpu_lib}
)
set_target_properties(bench_rowtile_moe_vs_gguf PROPERTIES
    BUILD_RPATH "${_ftq_lib_dir};${_llama_lib_dir}"
)
