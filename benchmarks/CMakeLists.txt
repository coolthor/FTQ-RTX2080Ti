cmake_minimum_required(VERSION 3.20)
project(ftq_benchmarks LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(FTQ_ROOT_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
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

file(GLOB _ftq_child_dirs LIST_DIRECTORIES true "${_ftq_build_abs}/*")
set(_ftq_search_dirs "${_ftq_build_abs}" "${_ftq_build_abs}/Release")
foreach(_dir IN LISTS _ftq_child_dirs)
    if(IS_DIRECTORY "${_dir}")
        list(APPEND _ftq_search_dirs "${_dir}" "${_dir}/Release")
    endif()
endforeach()

unset(FTQ_CUDA_LIBRARY CACHE)
unset(FTQ_LIBRARY CACHE)
find_library(FTQ_CUDA_LIBRARY NAMES ftq_cuda HINTS ${_ftq_search_dirs} NO_DEFAULT_PATH)
if(NOT FTQ_CUDA_LIBRARY)
    message(FATAL_ERROR "Could not find libftq_cuda under FTQ_BUILD_DIR=${FTQ_BUILD_DIR}. Build FTQ with CUDA enabled or point -DFTQ_BUILD_DIR to the preset build directory.")
endif()
get_filename_component(_ftq_lib_dir "${FTQ_CUDA_LIBRARY}" DIRECTORY)

find_library(FTQ_LIBRARY NAMES ftq HINTS "${_ftq_lib_dir}" ${_ftq_search_dirs} NO_DEFAULT_PATH)
if(NOT FTQ_LIBRARY)
    message(FATAL_ERROR "Could not find libftq under FTQ_BUILD_DIR=${FTQ_BUILD_DIR}.")
endif()

set(_llama_search_dirs
    "${_llama_build_abs}/bin"
    "${_llama_build_abs}"
    "${_llama_build_abs}/ggml/src"
    "${_llama_build_abs}/bin/Release"
)
unset(GGML_CUDA_LIBRARY CACHE)
find_library(GGML_CUDA_LIBRARY NAMES ggml-cuda HINTS ${_llama_search_dirs} NO_DEFAULT_PATH)
if(NOT GGML_CUDA_LIBRARY)
    message(FATAL_ERROR "Could not find libggml-cuda under LLAMA_BUILD_DIR=${LLAMA_BUILD_DIR}. Pass -DLLAMA_BUILD_DIR=/path/to/llama.cpp/build.")
endif()
get_filename_component(_llama_lib_dir "${GGML_CUDA_LIBRARY}" DIRECTORY)

message(STATUS "FTQ libs: ${_ftq_lib_dir}")
message(STATUS "GGML libs: ${_llama_lib_dir}")

add_executable(bench_vs_gguf bench_vs_gguf.cpp)
target_compile_options(bench_vs_gguf PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(bench_vs_gguf PRIVATE
    "${FTQ_ROOT_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_link_directories(bench_vs_gguf PRIVATE
    "${_ftq_lib_dir}"
    "${_llama_lib_dir}"
)
target_link_libraries(bench_vs_gguf PRIVATE
    ftq
    ftq_cuda
    ggml
    ggml-base
    ggml-cpu
    ggml-cuda
)
set_target_properties(bench_vs_gguf PROPERTIES
    BUILD_RPATH "${_ftq_lib_dir};${_llama_lib_dir}"
)
