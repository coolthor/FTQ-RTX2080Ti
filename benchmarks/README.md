# FTQ vs GGUF Benchmarks

Concise benchmark suite comparing FTQ against bpw-equivalent GGUF quantization formats across full core-layer forward-pass graphs for **Qwen4-35B-A3B (`qwen4`)** and **Inkling-2-Mini (`inkling2-mini`)** on `ggml-cuda` and Apple `ggml-metal`:

## Metric Definitions

- **Normalized Weight MSE ($\text{NMSE}$) & Weight MSE Reduction**:
  - Defined per tensor or parameter-weighted across all physical projections as:
    $$\text{NMSE} = \frac{\sum_i (w_i - \hat{w}_i)^2}{\sum_i w_i^2 + \epsilon} = 10^{-\text{SQNR} / 10}$$
  - **Weight MSE Reduction** vs. a baseline GGUF format is $1 - \text{NMSE}_{\text{FTQ}} / \text{NMSE}_{\text{GGUF}}$ (equivalently **MSE reduction factor** $\text{NMSE}_{\text{GGUF}} / \text{NMSE}_{\text{FTQ}} = 10^{\text{dSQNR} / 10}$). A `+3.01 dB` gain corresponds to `2.0×` lower MSE (`-50%`).
- **Weight SQNR (`G-SQNR` / `F-SQNR` / `dSQNR`)**: $\text{SQNR} = 10 \log_{10}(\sum w^2 / \sum (w - \hat{w})^2)$ in dB, with $\text{dSQNR} = \text{SQNR}_{\text{FTQ}} - \text{SQNR}_{\text{GGUF}}$ (kept in raw stdout for table continuity).
- **Layer Output Error (`G-Err%` / `F-Err%`)**: `M=1` relative $L_2$ error (%) of the quantized core layer graph against the identical `F32` layer graph on GPU ($\|\hat{y} - y\|_2 / \|y\|_2 \times 100\%$).
- **Schedule-scaled core-layer latency (`GGUF Decode` / `FTQ Decode` / `GGUF Prefill` / `FTQ Prefill`)**: synthetic graph time in milliseconds (`ms`), min of `--iters` runs after flushing `--cold-mb` of GPU cache, scaled by the active layer schedule (`30x` DeltaNet+MoE + `10x` Full-Attention+MoE for Qwen4-35B-A3B; `48x` layer visits for Inkling-2-Mini with looped layers `6..17`).

## Recorded Baseline Snapshot (README Charts)

Each cell links to the 17 raw pairs for one model. Values are geometric means of GGUF time divided by FTQ time, in **decode / prefill** order. The last column gives the geometric mean of FTQ error divided by GGUF error for **Qwen4 / Inkling** at M=1. Lower error ratios are better.

| Device and run | Qwen4-35B-A3B | Inkling-2-Mini | Decode L2 error ratios |
| --- | --- | --- | --- |
| RTX 4090 · CUDA sm_89 | [0.99× / 1.04×](results/cuda_4090_qwen4.txt) | [0.83× / 1.01×](results/cuda_4090_inkling2.txt) | 0.616× / 0.622× |
| M5 Ultra · Metal run 1 | [0.98× / 1.12×](results/metal_m5ultra_qwen4.txt) | [0.97× / 1.18×](results/metal_m5ultra_inkling2.txt) | 0.638× / 0.665× |
| M5 Ultra · Metal run 2 | [1.01× / 1.21×](results/metal_m5ultra_repeat_qwen4.txt) | [0.91× / 1.06×](results/metal_m5ultra_repeat_inkling2.txt) | 0.638× / 0.665× |
| Historical RTX PRO 6000 · CUDA sm_120 | [0.67× / 1.06×](results/cuda_pro6000_qwen4.txt) | [0.60× / 1.02×](results/cuda_pro6000_inkling2.txt) | 0.616× / 0.622× |

**2026-12-16 measurements.** FTQ `a0729ae` and llama.cpp `e5832c6df`, one benchmark process, four host threads, Gaussian GPU-EXACT blobs, seed 42, Hadamard off. CUDA used `GGML_CUDA_FTQ_W8A8=1`. Both NVIDIA GPUs were idle before each 4090 run. Both Metal runs are shown because per-format timings varied. The PRO 6000 reference uses llama.cpp `227485738` and 10 iterations. The weight MSE chart still uses that reference.

**Accuracy scope.** The reported M=1 error is measured against the F32 reference for the DeltaNet block on Qwen4 and the loop block on Inkling. Qwen4 latency also includes attention blocks. No matching M=512 error was recorded, so prefill timings alone cannot establish a quality-matched speedup.

**Outliers.** IQ1_M prefill on the 4090 measured 8.72× for Qwen4 and 3.83× for Inkling. Excluding that pair gives approximately 0.915× and 0.932× respectively from the rounded row ratios. The charts and table retain all 17 pairs. Qwen4 Q6_K decode was 0.58× and 0.69× on Metal.

Regenerate both themes from the captures with:

```bash
python3 benchmarks/generate_charts.py --results-dir benchmarks/results --out-dir docs/assets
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

## Full GPU-EXACT Model Comparison (Unrotated Default; pass `--hadamard` to enable FWHT-128)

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

