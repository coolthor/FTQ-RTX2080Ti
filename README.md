# FTQ — Flexible Trellis Quantization

[![C11 ABI](https://img.shields.io/badge/ABI-C11_stable-2563eb)](#platform--integration-matrix)
[![License](https://img.shields.io/badge/License-AGPL--3.0--only_%7C_Commercial-0d9488)](#license)

Fine-grained **1.000 – 8.000 bpw** trellis quantization for LLMs and diffusion transformers — **57 bitrates in `0.125 bpw` steps**, per-row mixed precision, and native CPU, Apple Metal, and NVIDIA CUDA kernels behind a stable C11 ABI.

FTQ originated as a quantization format developed for [**ccv**](https://github.com/liuliu/ccv) to power [**Draw Things**](https://drawthings.ai/) and [**Local Code**](https://getlocalcode.app/), and has since been iterated on and optimized into this standalone repository.

[Benchmarks](#quality--compression) · [Why FTQ?](#why-ftq) · [Quick Start](#quick-start) · [Platforms](#platform--integration-matrix) · [Docs](#documentation) · [License](#license)

---

## Why FTQ?

- **57 Bitrates in One Format (`1.000 – 8.000 bpw`)**: Pick any `0.125 bpw` increment — or mix bitwidths per tile row (`FTQ_FLAG_VAR_RATE`) inside a single tensor — to hit exact VRAM budgets without format proliferation.
- **Lower Weight Error at the Same Size**: Tail-biting trellis coding achieves **53.8% lower geometric-mean weight MSE (`2.17×` lower MSE)** than 17 GGUF formats on Qwen4-35B-A3B (`GPU-EXACT`, unrotated).
- **Native Irregular Tensor Shapes**: `16×16` tiles support any multiple of `16` (and `128` with FWHT-128), avoiding the `QK_K=256` format fallbacks that bloat GGUF on shapes such as `K=1152`.
- **Direct Compressed Inference & Open Container**: Native **NEON / AVX2 / AVX-512**, **Apple Metal**, and **NVIDIA CUDA** (plus `W8A8` Tensor Core prefill), packaged as CRC-checked `.ftq` blobs or mmap-friendly **HuggingFace Safetensors v1**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bitrates-coverage-dark.svg">
  <img alt="FTQ 57 bitrates across 1.000-8.000 bpw vs discrete GGUF types" src="docs/assets/bitrates-coverage-light.svg" width="100%">
</picture>

---

## Quality & Compression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/quality-mse-bpw-dark.svg">
  <img alt="Normalized weight MSE vs effective BPW on Qwen4-35B-A3B and Inkling-2-Mini" src="docs/assets/quality-mse-bpw-light.svg" width="100%">
</picture>

- **Qwen4-35B-A3B (17 GGUF types)**: FTQ achieves lower weight MSE on every matched format (**`-53.8%` geomean weight MSE / `2.17×` reduction**; `-65.0%` vs `Q2_K`, `-51.4%` vs `Q3_K`, `-52.6%` vs `Q4_K`, `-53.5%` vs `Q5_K`, `-48.4%` vs `Q6_K`) and **`-38.4%` lower `M=1` core-layer L2 output error**.
- **Inkling-2-Mini (`K=1152`, 17 GGUF types)**: **`-33.8%` geomean weight MSE (`1.51×` reduction)** and **`-37.8%` lower layer L2 error**, even where GGUF fallback increases effective GGUF bpw at sub-3 bpw.
- **Metric Definition**: Charts plot **parameter-weighted Normalized Weight MSE** ($\text{NMSE} = \|W - \hat{W}\|_2^2 / \|W\|_2^2$, lower is better), derived identically from raw table `SQNR` ($\text{NMSE} = 10^{-\text{SQNR}/10}$). Measured with [`bench_vs_gguf`](benchmarks/README.md) on **synthetic Gaussian weights** (`GPU-EXACT`, Hadamard OFF); this evaluates weight reconstruction rather than downstream task perplexity.

---

## Inference Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speedup-vs-gguf-dark.svg">
  <img alt="Decode and Prefill speedup vs GGUF on RTX PRO 6000 CUDA and Apple M5 Ultra Metal" src="docs/assets/speedup-vs-gguf-light.svg" width="100%">
</picture>

- **Fast Low-Bit & Competitive Prefill (`M=512`)**: On **Apple M5 Ultra (`Metal`)**, FTQ averages **`1.14×` 17-type geomean prefill speedup** on Qwen4 (`1.01×–1.52×` across all 17 formats) and **`1.04×`** on Inkling-2-Mini. On **NVIDIA RTX 4090 (`CUDA`, `W8A8=ON`)**, FTQ reaches **`1.07×`** geomean prefill on Qwen4 (`1.28×–1.29×` at `IQ2_XS`/`IQ2_S`, `0.98×–0.99×` at `Q6_K`/`Q8_0`) and **`1.00×`** on Inkling-2-Mini; on **RTX PRO 6000 Blackwell (`CUDA`, `W8A8=ON`)**, it hits **`1.06×`** (`qwen4`) and **`1.02×`** (`inkling2-mini`).
- **Decode Tradeoff (`M=1`)**: Stateful trellis decoding runs at **`0.87×` geomean on Apple M5 Ultra Metal (`qwen4`) / `0.92×` (`inkling2-mini`)**, **`0.87×` (`qwen4`) / `0.78×` (`inkling2-mini`) on RTX 4090** (up to `0.98×` vs `IQ2_XXS`, `0.96×` vs `IQ2_S`/`IQ3_XXS`), and **`0.67×` (`qwen4`) / `0.60×` (`inkling2-mini`) on RTX PRO 6000** relative to `ggml`'s per-format MMVQ kernels, trading modest decode ALU overhead for substantially higher rate-distortion accuracy and 0.125-bpw flexibility.
- *Methodology*: Cold-VRAM latency (`256 MiB` flush, min of 10 iterations; 20 on M5 Ultra `qwen4`) over core-layer forward graphs scaled by model layer schedules (`llama.cpp @ 227485738`). Full 17-type tables and commands live in [benchmarks/README.md](benchmarks/README.md).

---

## Native Support for Irregular Tensor Shapes

When a tensor's inner dimension `K` is not a multiple of `256` — such as **Inkling-2-Mini** `experts.w2` (`K = 1152`) — `llama-quantize` silently falls back to larger legacy GGUF types, whereas FTQ quantizes `1152` natively (`1152 % 16 == 0`):

| Requested GGUF | Actual GGUF (`K=1152`) | FTQ Nominal | GGUF Eff. BPW | FTQ Eff. BPW | Weight MSE Reduction |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `IQ2_XXS` | `IQ4_NL` (`experts.w2`) | `2.000 bpw` | `2.855` | `2.009` (`-29.6%`) | `-12.2%` *(even at `-0.85 bpw`)* |
| `Q2_K` | `Q4_0` (`experts.w2`) | `2.625 bpw` | `3.234` | `2.634` (`-18.6%`) | **`-36.5%` (`1.57×`)** |
| `Q3_K` | `Q4_0` (`experts.w2`) | `3.375 bpw` | `3.783` | `3.384` (`-10.5%`) | **`-27.1%` (`1.37×`)** |
| `Q4_K` | `Q5_0` (`experts.w2`) | `4.500 bpw` | `4.825` | `4.509` (`-6.5%`) | **`-30.7%` (`1.44×`)** |
| `Q5_K` | `Q5_1` (`experts.w2`) | `5.500 bpw` | `5.663` | `5.509` (`-2.7%`) | **`-55.7%` (`2.26×`)** |
| `Q6_K` | `Q8_0` (`experts.w2`) | `6.500 bpw` | `7.192` | `6.509` (`-9.5%`) | **`-7.5%` (`1.08×`)** |

---

## Quick Start

```bash
# 1. Build (presets: macos-arm64 | linux-x64 | linux-x64-cuda | windows-msvc-cuda)
cmake --preset macos-arm64
cmake --build --preset macos-arm64 -j 4
./build/macos-arm64/ftq-cli info

# 2. Install Python runtime (+ optional PyTorch >= 2.10 Triton/MPS GPU encoder)
pip install ./bindings/python              # or: pip install "./bindings/python[torch]"
export FTQ_LIB_PATH=$PWD/build/macos-arm64/libftq.dylib
```

```python
import numpy as np, ftq

W = np.random.randn(128, 256).astype(np.float32)
t = ftq.encode(W, bpw=4.0, pool=ftq.ThreadPool(4))  # hadamard=True enables FWHT-128
y = t.gemv(np.random.randn(256).astype(np.float32))

# Container I/O via HuggingFace Safetensors v1 (zero-copy mmap reader)
w = ftq.SafetensorsWriter(); w.add_tensor("proj.weight", t); w.write("model.safetensors")
with ftq.open_reader("model.safetensors") as r:
    t2 = r.get_tensor("proj.weight")
```

<details>
<summary>Linux / Windows build presets, C++17 & Rust examples</summary>

- **Linux CPU / CUDA**: `cmake --preset linux-x64-cuda && cmake --build --preset linux-x64-cuda -j 4 && ctest --preset linux-x64-cuda`
- **Windows MSVC + CUDA**: `cmake --preset windows-msvc-cuda && cmake --build --preset windows-msvc-cuda -j 4`
- **C11 / C++17 & Rust**: see [docs/API.md](docs/API.md) and [`bindings/rust`](bindings/rust/Cargo.toml).
- **Security note**: when loading untrusted custom-quantized `3.0–5.375 bpw` blobs, configure with `-DFTQ_VERIFY_I8_OVERFLOW=ON` (see [docs/FORMAT.md](docs/FORMAT.md)).

</details>

---

## Platform & Integration Matrix

| Backend / Binding | Key Capabilities | Status |
| :--- | :--- | :--- |
| **CPU** (ARM64 NEON, x86 AVX2 / AVX-512) | Encode (`FAST`/`BALANCED`/`EXACT`), F32/F16 GEMV/GEMM, runtime ISA dispatch | Production |
| **Apple Metal** (`macOS arm64` / M-series) | Decode GEMV, Prefill GEMM (`F16` + M5 `W8A8`), MoE grouped GEMM, zero-copy buffer | Production |
| **NVIDIA CUDA** (Ampere / Ada / Blackwell `sm_120`) | Decode GEMV, Prefill (`F16` + `W8A8` Tensor Core), MoE + fused epilogues (`bias`, GLU) | Production |
| **Python / PyTorch & Rust** | NumPy + Safetensors I/O, PyTorch Triton/MPS GPU encoder + `FTQLinear`, Rust crate | Production |
| **Inference Engine Integrations** | Full GGUF type (`202`) + fused graphs in `llama.cpp` ([`ftq` branch](https://github.com/lifeiteng/llama.cpp/tree/ftq)); zero-copy C/CUDA/Metal device APIs ready for vLLM, SGLang, TensorRT-LLM, MLX, Candle | `llama.cpp` verified; C APIs for external engines |

---

## Documentation

- [benchmarks/README.md](benchmarks/README.md) — Benchmark methodology, metric formulas, raw results ([`benchmarks/results/`](benchmarks/results/)), and reproduction scripts.
- [docs/FORMAT.md](docs/FORMAT.md) — Bit-exact `.ftq` wire layout, tail-biting ring, plane-major fine bits, FWHT-128, and Safetensors v1 schema.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware co-design and multi-language architecture overview.
- [docs/API.md](docs/API.md) — C11, C++17, Metal, CUDA, Python, and Rust API reference.
- [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md).

## License

Dual-licensed under **GNU AGPL-3.0-only** (with [NOTICE](NOTICE)) or a **Commercial License**. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).
