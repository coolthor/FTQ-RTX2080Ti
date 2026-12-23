# FTQ on RTX 20-series cards

Tested on a single 22 GB RTX 2080 Ti (a memory-modded card; the model below uses about 11.8 GB) with CUDA 12.4 and `g++-13` as the host compiler.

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

| Upstream fragment | On `sm_75` (this fork) |
|---|---|
| `m16n8k16` f16 | `m16n8k8`, two calls |
| `m16n8k32` s8 | `m8n8k16`, four calls |

The code is in `src/cuda/ftq_cuda_internal.cuh`. Cards from `sm_80` up compile the same instructions as before.

## Results

All numbers are from the same RTX 2080 Ti with `Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf` on upstream's llama.cpp fork (`4e8364014`), four slots, 65,536 tokens of total context, no speculative decoding. VRAM in use: 11.8 GB.

### Speed (tokens per second)

| | Upstream `dc476305` | This fork, int8 off | This fork, int8 on (default) |
|---|---|---|---|
| One request, English / Chinese / code | 57.0 / 57.9 / 56.9 | 64.9 / 64.6 / 64.6 | 65.2 / 64.7 / 63.4 |
| Four requests at once, total | 64 | 119 | 112 |
| Reading an 8,000-token prompt | 650 | 1,854 | 1,895 |

"int8 off" is `GGML_CUDA_FTQ_W8A8=0`. The default column averages two benchmark runs and the others are one run each (median of three generations per language). Treat the gap between the two right-hand columns as noise.

A single request gains little. With one token at a time the engine uses table lookups instead of the matrix cores, and this fork does not change that path.

### Upstream's own CUDA tests

| Test | Upstream | This fork |
|---|---|---|
| `test_ftq_cuda_core` | fails | passes |
| `test_ftq_cuda_gemm_matrix` | fails | passes |
| `test_ftq_cuda_gemm_f32` | fails | passes |
| `test_ftq_cuda_gemm_i8` | fails | passes |
| `test_ftq_cuda_moe` | fails | passes, with one edit and one new case |
| `test_ftq_cuda_moe_grouped` | passes | passes |

"Upstream" here is `dc476305` plus the missing `#include <cstdio>` lines, with nothing else changed. The failures do not by themselves mean its answers are wrong on this card: `core` and `gemm_matrix` stop at a check that the int8 path is available, which upstream turns off below `sm_80`. We did not trace the other three. The edit in `tests/cuda/test_cuda_moe.cu` is one line that expected the packed path to be unavailable below `sm_80`.

### Accuracy

**A bug that zeroed the first expert layer.** Expert layers are grouped by bit rate, and only a few rates have a dedicated kernel. The rest go through a generic one, which in the half-precision path never read the codebook size and block size from the table. It wrote zeros and reported success. Turning int8 off is one way to end up there. The other needs no setting at all: llama.cpp only uses int8 for this model's experts when a batch has at least 128 tokens, so shorter prompts take the half-precision path by default. In this model it hit the first layer, whose experts are stored at 2.125 bits per weight. The code is upstream's and is still on its `main` branch as of `dc476305`; an unmodified build on a 2080 Ti takes the slower path and never reaches it. The fix is six lines in `src/cuda/ftq_cuda_moe_gemm.cu`, and `tests/cuda/test_cuda_moe.cu` now covers it: the new case fails without the fix and passes with it.

How far each build's next-token probabilities drift from the unmodified build (mean KL divergence on the same text, lower is closer):

| Build | Mean KL divergence |
|---|---|
| Unmodified, run twice | 0 |
| Unmodified, physical batch size changed to 128 | 0.0079 |
| This fork, int8 off, before the fix | 0.219 |
| This fork, int8 off | 0.0072 |
| This fork, int8 on (default) | 0.0113 |
| Unmodified, batches of 64 | 0.0080 |
| This fork, int8 on, batches of 64, before the fix | 0.220 |
| This fork, int8 on, batches of 64 | 0.0140 |

**Task eval.** 144 fixed questions (classification, scoring, translation, extraction, rewriting), scored by script:

| Setting | Upstream | This fork, int8 on (default) | This fork, int8 off |
|---|---|---|---|
| Thinking off (3 runs, different seeds) | 112, 112, 112 | 110, 110, 111 | 106, 112, 109 |
| Thinking low, 1,024-token budget (1 run) | 114 | 117 | not run |
| Thinking high, 1,024-token budget (1 run) | 119 | 119 | not run |

With thinking off, the default build answers 1.7 fewer questions correctly on average than upstream (95% interval from a paired bootstrap over the questions: -4.0 to +0.7), and int8 off answers 3.0 fewer (-6.3 to 0.0). No single question was right in all three upstream runs and wrong in all three of ours. A small loss is still possible, because the faster paths round weights and inputs to half precision or 8 bits where upstream's fallback on this card stays in single precision. Keep int8 on, and if your work depends on exact quotes, compare both builds on your own data first.

## Not tested

- Other RTX 20-series cards, or a stock 11 GB 2080 Ti. The four-slot setup above needs 11.8 GB. With one slot and 8,192 tokens of context (`-np 1 -c 8192`) the same build uses 10,154 MiB here, so it might fit on an 11 GB card, but we have not tried one.
- Cards from `sm_80` up. They should compile the same instructions as before, but we have not run them.
- Models other than the one above.
