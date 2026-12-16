# FTQ vs GGUF Benchmarks

Concise benchmark suite comparing FTQ against GGUF quantization formats at their measured effective bpw across full core-layer forward-pass graphs for **Qwen4-35B-A3B (`qwen4`)** and **Inkling-2-Mini (`inkling2-mini`)** on `ggml-cuda` and Apple `ggml-metal`:

## Metric Definitions

- **Weight NMSE** is the sum of squared reconstruction errors divided by the sum of squared reference weights, weighted by the schedule. The left chart uses the recorded **weight SQNR** in dB, equivalent to `-10 log10(NMSE)`.
- **Layer Output Error (`G-Err%` / `F-Err%`)**: `M=1` relative $L_2$ error (%) of the quantized core layer graph against the identical `F32` layer graph on GPU ($\|\hat{y} - y\|_2 / \|y\|_2 \times 100\%$).
- **Decode output SNR** in dB is `20 log10(100 / L2%)` using the relative L2 percentage in the benchmark log. Both plots use the same dB scale. A negative value is retained when relative L2 exceeds 100%.
- **Schedule-scaled core-layer latency (`GGUF Decode` / `FTQ Decode` / `GGUF Prefill` / `FTQ Prefill`)**: synthetic graph time in milliseconds (`ms`), min of `--iters` runs after flushing `--cold-mb` of GPU cache, scaled by the active layer schedule (`30x` DeltaNet+MoE + `10x` Full-Attention+MoE for Qwen4-35B-A3B; `48x` layer visits for Inkling-2-Mini with looped layers `6..17`).

## Recorded Baseline Snapshot (README Charts)

**Eligibility.** Only native GGUF types are measured. A type must fit every projection without substitution. All 17 types fit Qwen4. Inkling accepts four (`Q4_0`, `IQ4_NL`, `Q5_0`, `Q8_0`). The 13 FTQ rates are measured independently on both models. Archived timing logs have paired columns. The chart reader retains the independent FTQ measurements, discards substituted GGUF values and ignores archived ratios and aggregates.

**Rate coverage.** The coverage plot counts distinct storage costs among the 17 baseline types. GGUF rates are rounded back to bytes per 256 weights from the printed G-BPW. FTQ rates come from `ftq-cli info` plus 16/K bits per weight for one FP16 scale per row, using unrotated 16×16 tiles and a built-in codebook. Container headers are excluded for both. Capability counts do not imply 57 quality measurements.

**Quality and compression.** [Qwen4 on RTX 4090](results/quality32_4090_qwen4.txt) and [Inkling on RTX 4090](results/quality32_4090_inkling2.txt) use 32 refinement passes, Gaussian weights, seed 42, and no Hadamard rotation. The snapshots contain independent native rows extracted from the original measurements. Columns give format, effective bpw, SQNR in dB, M=1 L2 error in percent and diagnostic timings. Qwen4 blobs were encoded on RTX 4090 and Inkling blobs on RTX PRO 6000. Both quality evaluations ran on RTX 4090 with one timing iteration, without requiring an idle GPU. Their timings are excluded from the performance charts.

**Inference performance (2 refinement passes).** The charts report milliseconds for each format at its effective bpw. The links below point to historical logs before filtering.

| Run | Qwen4 | Inkling |
| --- | --- | --- |
| RTX 4090 | [Log](results/cuda_4090_qwen4.txt) | [Log](results/cuda_4090_inkling2.txt) |
| M5 Ultra run 1 | [Log](results/metal_m5ultra_qwen4.txt) | [Log](results/metal_m5ultra_inkling2.txt) |
| M5 Ultra run 2 | [Log](results/metal_m5ultra_repeat_qwen4.txt) | [Log](results/metal_m5ultra_repeat_inkling2.txt) |
| Historical PRO 6000 | [Log](results/cuda_pro6000_qwen4.txt) | [Log](results/cuda_pro6000_inkling2.txt) |

**2026-12-16 measurements.** FTQ `a0729ae` and llama.cpp `e5832c6df`, one benchmark process, four host threads, Gaussian GPU-EXACT blobs, seed 42, Hadamard off. CUDA used `GGML_CUDA_FTQ_W8A8=1`. Both NVIDIA GPUs were idle before each 4090 run. Both Metal runs are shown because per-format timings varied. The PRO 6000 reference uses llama.cpp `227485738` and 10 iterations.

**Accuracy scope.** The reported M=1 error is measured against the F32 reference for the DeltaNet block on Qwen4 and the loop block on Inkling. Qwen4 latency also includes attention blocks. No matching M=512 error was recorded, so prefill timings alone cannot establish a quality-matched speedup.

Regenerate both themes and refresh the quality figures in the main README.

```bash
python3 benchmarks/generate_charts.py --results-dir benchmarks/results --out-dir docs/assets --update-readme README.md
```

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

## Full GPU-EXACT Model Comparison

The commands below use the current 32-pass default. To reproduce the earlier timing setup, add `--refine-iters 2` to both preparation commands. The benchmark's `--iters` controls timing repetitions independently. Add `--hadamard` to enable FWHT-128.

```bash
# On the recorded CUDA host, physical device 1 is the RTX 4090. Omit these exports on Metal.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 GGML_CUDA_FTQ_W8A8=1
PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py --force \
  --model qwen4 --out-dir benchmarks/.cache/qwen4_exact --dist gaussian

PYTHONPATH=bindings/python python benchmarks/prep_exact_gpu.py --force \
  --model inkling2-mini --out-dir benchmarks/.cache/inkling2_exact --dist gaussian

# Decode (M=1) + Prefill (M=512)
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4
./benchmarks/build/bench_vs_gguf --gpu 0 --model inkling2-mini --blobs-dir benchmarks/.cache/inkling2_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4

# Optional: disable W8A8 MMA (or pass --hadamard for FWHT-128 standalone CPU runs)
GGML_CUDA_FTQ_W8A8=0 ./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --blobs-dir benchmarks/.cache/qwen4_exact --prefill 512 --cold-mb 256 --iters 20 --threads 4
./benchmarks/build/bench_vs_gguf --gpu 0 --model qwen4 --hadamard --prefill 128 --iters 2
```

## Row-Trellis (`1×128`) & MoE Shared Hidden-Side Rotation vs GGUF

`bench_rowtile_moe_vs_gguf` extends the same cold-VRAM speed + GPU-EXACT fitting-error harness (`SQNR`, `dSQNR`, geometric-mean `MSE Red%`) to:

- **`embed`**: `token_embd.weight` (`[151936, 2048]`, `RotIn=OFF`) comparing `1×128` row-tile vs `16×16` tile vs GGUF (`M=1` and `M=512` `get_rows`).
- **`ngram`**: N-gram embedding table (`[262144, 512]`, `RotIn=OFF`) comparing `1×128` row-tile vs `16×16` tile vs GGUF (`M=1` and `M=512` `get_rows`).
- **`moe`**: `E=64, top_k=8` routed MoE (`gate/up` `[1024, 2048]` with shared `ROT_IN`, `down` `[2048, 1024]` with shared `ROT_OUT + KEEP_ROT_OUT`) comparing shared rotation vs per-expert rotation vs GGUF (`M=1` and `M=256`, `w8a8`).

```bash
# Generate GPU-EXACT blobs for all 13 rates
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=bindings/python python benchmarks/prep_rowtile_exact_gpu.py \
  --preset all --out-root benchmarks/.cache --dist gaussian

# Run standalone GPU + CPU comparison
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset embed --blobs-dir benchmarks/.cache/embed_exact --dist gaussian
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset ngram --blobs-dir benchmarks/.cache/ngram_exact --dist gaussian
./benchmarks/build/bench_rowtile_moe_vs_gguf --gpu 0 --preset moe   --blobs-dir benchmarks/.cache/moe_exact   --dist gaussian --prefill 256
```

Captured GPU-EXACT results (`gaussian`, `17` GGUF types):

| Hardware (Backend) | Suite | Mean `dSQNR` vs GGUF (MSE Red%) | vs Baseline (`16×16` / `per-expert`) | Result File |
| :--- | :--- | :--- | :--- | :--- |
| RTX PRO 6000 Blackwell (CUDA) | Row-Tile Embed `[151936, 2048]` | `+3.07 dB` (`-50.7%`, `2.03×` lower) | Quality `-0.28 dB`, `M=512` speed `1.56×` | [`cuda_pro6000_rowtile_embed.txt`](results/cuda_pro6000_rowtile_embed.txt) |
| RTX PRO 6000 Blackwell (CUDA) | Row-Tile N-gram `[262144, 512]` | `+3.09 dB` (`-50.9%`, `2.04×` lower) | Quality `-0.31 dB`, `M=512` speed `1.49×` | [`cuda_pro6000_rowtile_ngram.txt`](results/cuda_pro6000_rowtile_ngram.txt) |
| RTX PRO 6000 Blackwell (CUDA) | MoE Shared `ROT_IN` / `ROT_OUT+KRO` | `+3.35` / `+3.39 dB` (`-53.7%` / `-54.2%`) | `M=1` speed `1.12×` / `1.47×`, `M=256` `1.08×` / `1.09×` | [`cuda_pro6000_moe_shared_rot.txt`](results/cuda_pro6000_moe_shared_rot.txt) |
| Apple M5 Ultra (Metal) | Row-Tile Embed `[151936, 2048]` | `+3.07 dB` (`-50.7%`, `2.03×` lower) | Quality `-0.28 dB`, `M=512` speed `1.33×` | [`metal_m5ultra_rowtile_embed.txt`](results/metal_m5ultra_rowtile_embed.txt) |
| Apple M5 Ultra (Metal) | Row-Tile N-gram `[262144, 512]` | `+3.09 dB` (`-50.9%`, `2.04×` lower) | Quality `-0.31 dB`, `M=512` speed `1.20×` | [`metal_m5ultra_rowtile_ngram.txt`](results/metal_m5ultra_rowtile_ngram.txt) |
| Apple M5 Ultra (Metal) | MoE Shared `ROT_IN` / `ROT_OUT+KRO` | `+3.35` / `+3.39 dB` (`-53.7%` / `-54.2%`) | `M=1` speed `1.41×` / `1.18×`, `M=256` `1.04×` / `1.08×` | [`metal_m5ultra_moe_shared_rot.txt`](results/metal_m5ultra_moe_shared_rot.txt) |

