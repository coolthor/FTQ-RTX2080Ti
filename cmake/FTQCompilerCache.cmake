# Portable ccache launcher setup for FTQ and standalone FTQ subprojects.
# Avoids wrapping compilations twice if a parent project already configured
# RULE_LAUNCH_COMPILE (e.g. llama.cpp with GGML_CCACHE=ON).

option(FTQ_CCACHE "Use ccache compiler launcher when available" ON)

if(FTQ_CCACHE AND CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    get_property(_ftq_rule_launch GLOBAL PROPERTY RULE_LAUNCH_COMPILE)
    if(_ftq_rule_launch)
        message(STATUS "FTQ: ccache skipped because RULE_LAUNCH_COMPILE is already set (${_ftq_rule_launch})")
    else()
        find_program(FTQ_CCACHE_PROGRAM NAMES ccache)
        if(FTQ_CCACHE_PROGRAM)
            foreach(_ftq_lang IN ITEMS C CXX OBJCXX CUDA)
                if(NOT DEFINED CMAKE_${_ftq_lang}_COMPILER_LAUNCHER OR CMAKE_${_ftq_lang}_COMPILER_LAUNCHER STREQUAL "")
                    set(CMAKE_${_ftq_lang}_COMPILER_LAUNCHER "${FTQ_CCACHE_PROGRAM}")
                endif()
            endforeach()
            message(STATUS "FTQ: ccache enabled")
        else()
            message(STATUS "FTQ: ccache unavailable")
        endif()
    endif()
endif()
