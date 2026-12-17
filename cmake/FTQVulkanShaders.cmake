# SPDX-License-Identifier: AGPL-3.0-only
# Compile GLSL compute shaders (.comp) to SPIR-V and embed them as C++ translation units.

function(ftq_vulkan_compile_shaders OUT_SOURCES SHADER_DIR INCLUDE_DIR)
    find_program(FTQ_GLSLC_EXECUTABLE NAMES glslc
        HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)
    find_program(FTQ_GLSLANG_EXECUTABLE NAMES glslangValidator glslang
        HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)
    find_program(FTQ_SPIRV_VAL_EXECUTABLE NAMES spirv-val
        HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)
    find_program(FTQ_SPIRV_OPT_EXECUTABLE NAMES spirv-opt
        HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)

    if(NOT FTQ_GLSLC_EXECUTABLE AND NOT FTQ_GLSLANG_EXECUTABLE)
        message(FATAL_ERROR "FTQ_ENABLE_VULKAN requires glslc or glslangValidator in PATH or VULKAN_SDK")
    endif()

    set(GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/vulkan_spv")
    file(MAKE_DIRECTORY "${GEN_DIR}")

    file(GLOB COMMON_GLSL CONFIGURE_DEPENDS "${INCLUDE_DIR}/*.glsl")
    set(GENERATED_CPP_FILES)
    set(HEADER_DECLS "// Auto-generated embedded SPIR-V declarations\n#pragma once\n#include <cstdint>\n#include <cstddef>\nnamespace ftq_vulkan_spv {\n")

    foreach(SHADER_SRC IN LISTS ARGN)
        get_filename_component(SHADER_NAME "${SHADER_SRC}" NAME_WE)
        foreach(_VARIANT IN ITEMS "sg" "nosg")
            if(_VARIANT STREQUAL "sg")
                set(_SFX "")
                set(_DEF_ARGS)
            else()
                set(_SFX "_nosg")
                set(_DEF_ARGS "-DFTQ_NO_SUBGROUP=1")
            endif()
            set(SPV_OUT "${GEN_DIR}/${SHADER_NAME}${_SFX}.spv")
            set(CPP_OUT "${GEN_DIR}/spv_${SHADER_NAME}${_SFX}.cpp")
            set(SYM "k_${SHADER_NAME}${_SFX}")

            if(FTQ_GLSLC_EXECUTABLE)
                if(FTQ_SPIRV_VAL_EXECUTABLE)
                    add_custom_command(
                        OUTPUT "${SPV_OUT}"
                        COMMAND "${FTQ_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -fshader-stage=compute -I "${SHADER_DIR}" ${_DEF_ARGS} -O -o "${SPV_OUT}" "${SHADER_SRC}"
                        COMMAND "${FTQ_SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.2 "${SPV_OUT}"
                        DEPENDS "${SHADER_SRC}" ${COMMON_GLSL}
                        COMMENT "Compiling and validating Vulkan shader ${SHADER_NAME}${_SFX}.comp"
                        VERBATIM
                    )
                else()
                    add_custom_command(
                        OUTPUT "${SPV_OUT}"
                        COMMAND "${FTQ_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -fshader-stage=compute -I "${SHADER_DIR}" ${_DEF_ARGS} -O -o "${SPV_OUT}" "${SHADER_SRC}"
                        DEPENDS "${SHADER_SRC}" ${COMMON_GLSL}
                        COMMENT "Compiling Vulkan shader ${SHADER_NAME}${_SFX}.comp"
                        VERBATIM
                    )
                endif()
            else()
                set(_OPT_CMD)
                if(FTQ_SPIRV_OPT_EXECUTABLE)
                    set(_OPT_CMD COMMAND "${FTQ_SPIRV_OPT_EXECUTABLE}" -O "${SPV_OUT}" -o "${SPV_OUT}")
                endif()
                set(_VAL_CMD)
                if(FTQ_SPIRV_VAL_EXECUTABLE)
                    set(_VAL_CMD COMMAND "${FTQ_SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.2 "${SPV_OUT}")
                endif()
                add_custom_command(
                    OUTPUT "${SPV_OUT}"
                    COMMAND "${FTQ_GLSLANG_EXECUTABLE}" -V --target-env vulkan1.2 -S comp "-I${SHADER_DIR}" ${_DEF_ARGS} -o "${SPV_OUT}" "${SHADER_SRC}"
                    ${_OPT_CMD}
                    ${_VAL_CMD}
                    DEPENDS "${SHADER_SRC}" ${COMMON_GLSL}
                    COMMENT "Compiling Vulkan shader ${SHADER_NAME}${_SFX}.comp"
                    VERBATIM
                )
            endif()

            add_custom_command(
                OUTPUT "${CPP_OUT}"
                COMMAND "${CMAKE_COMMAND}"
                    "-DIN_SPV=${SPV_OUT}"
                    "-DOUT_CPP=${CPP_OUT}"
                    "-DSYM=${SYM}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
                DEPENDS "${SPV_OUT}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedSpv.cmake"
                COMMENT "Embedding SPIR-V for ${SHADER_NAME}${_SFX}"
                VERBATIM
            )

            list(APPEND GENERATED_CPP_FILES "${CPP_OUT}")
            string(APPEND HEADER_DECLS
                "extern const uint32_t ${SYM}_words[];\n"
                "extern const size_t ${SYM}_word_count;\n"
            )
        endforeach()
    endforeach()

    string(APPEND HEADER_DECLS "} // namespace ftq_vulkan_spv\n")
    file(WRITE "${GEN_DIR}/ftq_vulkan_spv_embedded.hpp" "${HEADER_DECLS}")

    set(${OUT_SOURCES} "${GENERATED_CPP_FILES}" PARENT_SCOPE)
endfunction()
