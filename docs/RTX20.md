# FTQ on RTX 20-series cards

Tested on one RTX 2080 Ti with 22 GB (a memory-modded card; the model below uses about 11.8 GB), CUDA 12.4, `g++-13` as the host compiler.

## Build

```bash
cmake --preset linux-x64-cuda-turing
cmake --build --preset linux-x64-cuda-turing -j 4
```

For llama.cpp, use upstream's fork (<https://github.com/lifeiteng/llama.cpp>, branch `ftq`) and point it at this tree:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR=/path/to/this/repo
```

With GCC 14 or 15 as the default compiler we also needed `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_FLAGS=-mno-bmi2 -DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED`.

## Why it was slow

The matrix-core kernels multiply 16x8 tiles with a depth of 16 (half precision) or 32 (int8). Turing's matrix cores only accept a depth of 8 for half precision and an 8x8 tile with a depth of 16 for int8. Upstream therefore gates that path on `major >= 8`, and a 2080 Ti takes the scalar path.

| Upstream fragment | On `sm_75` here |
|---|---|
| `m16n8k16` f16 | `m16n8k8`, two calls |
| `m16n8k32` s8 | `m8n8k16`, four calls |

The code is in `src/cuda/ftq_cuda_internal.cuh`. Cards from `sm_80` up compile the same instructions as before.

## Results

All numbers are from the same RTX 2080 Ti with `Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf` on upstream's llama.cpp fork (`4e8364014`), four slots, 65,536 tokens of total context, no speculative decoding. VRAM in use: 11.8 GB.

### Speed (tokens per second)

| | Upstream `dc476305` | This fork, int8 off | This fork, int8 on (default) |
|---|---|---|---|
| One request, English / Chinese / code | 57.0 / 57.9 / 56.9 | 64.1 / 63.7 / 63.4 | 62.8 / 64.0 / 63.0 |
| Four requests at once, total | 64 | 114 | 107 |
| Reading an 8,000-token prompt | 650 | 1,813 | 1,799 |

"int8 off" is `GGML_CUDA_FTQ_W8A8=0`. Each cell is one benchmark run (median of three generations per language), so treat the gap between the two right-hand columns as noise.

A single request gains little. With one token at a time the engine uses table lookups instead of the matrix cores, and this fork does not change that path.

### Upstream's own CUDA tests

| Test | Upstream | This fork |
|---|---|---|
| `test_ftq_cuda_core` | fails | passes |
| `test_ftq_cuda_gemm_matrix` | fails | passes |
| `test_ftq_cuda_gemm_f32` | fails | passes |
| `test_ftq_cuda_gemm_i8` | fails | passes |
| `test_ftq_cuda_moe` | fails | passes, after one edit |
| `test_ftq_cuda_moe_grouped` | passes | passes |

"Upstream" here is `dc476305` plus the missing `#include <cstdio>` lines, with nothing else changed. The failures do not by themselves mean its answers are wrong on this card: `core` and `gemm_matrix` stop at a check that the int8 path is available, which upstream turns off below `sm_80`. We did not trace the other three. The edit is one line in `tests/cuda/test_cuda_moe.cu`, which expected the packed path to be unavailable below `sm_80`.

### Answer quality

144 fixed questions (classification, scoring, translation, extraction, rewriting), machine-scored, int8 off:

| Setting | Upstream | This fork |
|---|---|---|
| Thinking high, 1,024-token budget (1 run) | 119 | 116 |
| Thinking low, 1,024-token budget (1 run) | 114 | 118 |
| Thinking off (3 runs, different seeds) | 112, 112, 112 | 102, 110, 110 |

With thinking on there is no measurable difference. With thinking off this fork averages 4.7 questions fewer; a paired bootstrap over the questions gives a 95% interval of -10.3 to +1.0, so a small loss is possible and not ruled out. The faster path rounds weights and inputs to half precision before multiplying, where upstream's fallback on this card stays in single precision. We have not shown that this is the cause. If you run without thinking and need exact quotes copied from the input, compare both builds on your own data first.

The int8 path has not been through this exam.

## Not tested

- Other RTX 20-series cards, or a stock 11 GB 2080 Ti. At 11.8 GB this setup does not fit in 11 GB as configured.
- Cards from `sm_80` up. They should compile the same instructions as before, but we have not run them.
- Models other than the one above.
