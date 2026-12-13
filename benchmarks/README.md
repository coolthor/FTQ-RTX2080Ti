# FTQ vs GGUF Benchmarks

Concise benchmark suite comparing FTQ against bpw-equivalent GGUF quantization formats across full core-layer forward-pass graphs for **Qwen4-35B-A3B (`qwen4`)** and **Inkling-2-Mini (`inkling2-mini`)** on `ggml-cuda` and Apple `ggml-metal`:
- **Weight SQNR (`G-SQNR` / `F-SQNR` / `dSQNR`)**: parameter-weighted reconstruction SQNR across all physical projections of the model.
- **Layer Output Error (`G-Err%` / `F-Err%`)**: `M=1` relative L2 error (%) of the quantized core layer graph against the identical `F32` layer graph on GPU.
- **Full-Model Cold-VRAM Speed (`GGUF Decode` / `FTQ Decode` / `GGUF Prefill` / `FTQ Prefill`)**: full-model latency in milliseconds (`ms`), scaled by the exact active layer schedule (`30x` DeltaNet+MoE + `10x` Full-Attention+MoE for Qwen4-35B-A3B; `48x` layer visits for Inkling-2-Mini with looped layers `6..17`).

## Build

CUDA (Linux):
```bash
cmake -S benchmarks -B benchmarks/build -DCMAKE_BUILD_TYPE=Release \
  -DFTQ_BUILD_DIR=./build \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_BUILD_DIR=../llama.cpp/build-ftq

cmake --build benchmarks/build -j 8
```

Apple Metal (macOS arm64):
```bash
cmake -S benchmarks -B benchmarks/build -DCMAKE_BUILD_TYPE=Release \
  -DFTQ_BENCH_BACKEND=METAL \
  -DFTQ_BUILD_DIR=./build/macos-arm64 \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_BUILD_DIR=../llama.cpp/build

cmake --build benchmarks/build -j 4
```

## Quick Standalone Run (CPU-encoded)

```bash
# CUDA:
./benchmarks/build/bench_vs_gguf --gpu 0 --model all --prefill 128 --cold-mb 128 --iters 2

# Apple Metal (Unified Memory / SLC flush):
./benchmarks/build/bench_vs_gguf --model all --prefill 128 --cold-mb 256 --iters 3 --threads 4
```

## Full GPU-EXACT Model Comparison (Unrotated Default; pass `--hadamard` to enable FWHT-128)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py \
  --model qwen4 --out-dir benchmarks/.cache/qwen4_exact --dist gaussian

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py \
  --model inkling2-mini --out-dir benchmarks/.cache/inkling2_exact --dist gaussian

# Decode (M=1) + Prefill (M=512), W8A8 enabled by default on CUDA
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512
./benchmarks/build/bench_vs_gguf --gpu 0 --model inkling2-mini --blobs-dir benchmarks/.cache/inkling2_exact --prefill 512

# Optional: disable W8A8 MMA (or pass --hadamard for FWHT-128 standalone CPU runs)
GGML_CUDA_FTQ_W8A8=0 ./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --hadamard --prefill 128 --iters 2
```
