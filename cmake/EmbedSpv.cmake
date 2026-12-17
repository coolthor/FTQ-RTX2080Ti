# SPDX-License-Identifier: AGPL-3.0-only
# Embed a binary .spv file as a C++ uint32_t array inside a generated source/header pair.
# Usage: cmake -DIN_SPV=... -DOUT_CPP=... -DSYM=... -P EmbedSpv.cmake

if(NOT DEFINED IN_SPV OR NOT DEFINED OUT_CPP OR NOT DEFINED SYM)
    message(FATAL_ERROR "EmbedSpv.cmake requires IN_SPV, OUT_CPP, SYM")
endif()

file(READ "${IN_SPV}" SPV_HEX HEX)
string(LENGTH "${SPV_HEX}" HEX_LEN)
math(EXPR REM "${HEX_LEN} % 8")
if(NOT REM EQUAL 0)
    message(FATAL_ERROR "SPIR-V size is not 4-byte aligned: ${IN_SPV}")
endif()
math(EXPR WORD_COUNT "${HEX_LEN} / 8")

# Little-endian 4-byte words (SPIR-V binary is always native u32 words matching host LE)
# Convert 8 hex chars (b0 b1 b2 b3) -> 0x(b3)(b2)(b1)(b0)u
string(REGEX REPLACE "([0-9a-fA-F][0-9a-fA-F])([0-9a-fA-F][0-9a-fA-F])([0-9a-fA-F][0-9a-fA-F])([0-9a-fA-F][0-9a-fA-F])"
    "0x\\4\\3\\2\\1u," WORDS_CSV "${SPV_HEX}")

file(WRITE "${OUT_CPP}" "// Auto-generated from ${IN_SPV} -- do not edit\n"
    "#include <cstdint>\n"
    "#include <cstddef>\n"
    "namespace ftq_vulkan_spv {\n"
    "extern const uint32_t ${SYM}_words[${WORD_COUNT}] = {\n"
    "${WORDS_CSV}\n"
    "};\n"
    "extern const size_t ${SYM}_word_count = ${WORD_COUNT}u;\n"
    "} // namespace ftq_vulkan_spv\n")
