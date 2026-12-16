# Tail-biting path search experiment

This standalone CPU benchmark compares two independent final-pass searches with
the public EXACT encoder. It includes the private encoder implementation in one
translation unit and links the remaining library objects from a static archive.
No production dispatch or file format changes are required.

## Reproduction

Run from the repository root with the two snapshots named in `run.py` in the
local Hugging Face cache. The script reads BF16 tensors directly and writes
sampled weights and per-tile results only into the ignored build directory.
Keep assertions enabled in the benchmark.

```sh
cmake -S . -B build/closure/native -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFTQ_BUILD_STATIC=ON -DFTQ_BUILD_TESTS=OFF -DFTQ_BUILD_TOOLS=OFF -DFTQ_ENABLE_METAL=OFF
cmake --build build/closure/native -j 4 --target ftq_static
clang++ -O3 -std=c++17 -Iinclude -Isrc/core benchmarks/closure/bench.cpp \
  build/closure/native/libftq_static.a -o build/closure/bench
python3 benchmarks/closure/run.py
python3 benchmarks/closure/summary.py build/closure/results.csv
clang++ -O3 -std=c++17 -DCLOSURE_BUDGET=32 -Iinclude -Isrc/core benchmarks/closure/bench.cpp \
  build/closure/native/libftq_static.a -o build/closure/bench32
python3 benchmarks/closure/run.py --deep
python3 benchmarks/closure/summary.py build/closure/deep.csv build/closure/results.csv
```

## Method

Each 16 × 128 slice is encoded independently with FP32 scales, the default
LUT, no rotation and unit importance. Scales and fine delta are frozen after
the baseline fit. The baseline replay must match the public encoder payload
byte for byte. All three payloads go through the public decoder. CSV error
fields are sums of squared errors per tile. The prefix `n` denotes the
row-normalized objective. Relative MSE reductions use sums of paired errors
over the same elements. Pooling gives higher weight to high-error samples.
The fallback calculation takes the smaller decoded error between each
method's selected tile and the baseline, with no new candidates.

* Multi-cut retains the original and tries three quarter-period offsets. Each
  offset preserves the eight-pair bit schedule. The recovered states are
  rotated back and packed in original order.
* Adaptive starts with the baseline upper bound. Let D(i,j) be the minimum
  cost from i to j. For each boundary subset B, minimize
  `p(i) + D(i,j) - p(j)` over independent i,j in B. This lower-bounds the
  closed optimum because the potential cancels when i equals j. Use half the
  difference of open forward and backward costs for p. A matching pair
  solves the subset. Otherwise split on a differing endpoint bit and visit
  subsets in lower-bound order. On the first mismatch, try fixing the state
  with minimum summed open costs if it differs from the baseline endpoint.
  Count the reverse pass, any fixed-state retry and all subset passes against
  the budget. Reuse the baseline open costs. Stop early when all surviving
  lower bounds reach the best feasible cost.
* Certificates apply to the sum of pair errors rounded down in units of
  2^-40, using the existing fine quantizer. The rounding allowance per tile
  is 64 or 128 such units, apart from floating-point evaluation. The claim
  excludes scale fitting, raw unnormalized SSE, and model quality. The
  summary checks every certified tile against multi-cut and checks that a
  larger budget preserves or improves the normalized objective.
* Timing estimates add measured incremental search time to public baseline
  encode time. They exclude diagnostic replay, retaining the forward costs,
  decoding, optional fallback checks and file I/O. They include the adaptive
  integer error table and scratch allocations. The two search paths run in
  fixed order. These are prototype cost estimates on small slices.

## Results on Apple M5 Ultra

FTQ revision `0c6ddc7`, CPU, four concurrent single-thread processes. We
sampled one slice each from Q, down, up and gate projections at layers 3,
15 and 31 in Qwen3-4B and Qwen3.5-4B. The same 49,152 original weights
were reused for both layouts and nine rates (1, 1.5, 2, 2.125, 2.5, 3,
4, 6 and 8 bpw). Both methods reduced pooled decoded MSE in all 24 slices.

| Group | Tiles | Multi-cut MSE reduction | Adaptive MSE reduction | Adaptive certified |
|---|---:|---:|---:|---:|
| All | 5184 | 3.486% | 4.959% | 63.7% |
| Qwen3-4B | 2592 | 3.204% | 4.684% | 64.2% |
| Qwen3.5-4B | 2592 | 4.798% | 6.233% | 63.3% |
| 1 × 128 | 3456 | 4.749% | 6.586% | 52.1% |
| 16 × 16 | 1728 | 2.170% | 3.262% | 87.0% |

The baseline MSE was 2.73767e-5. Estimated encoding cost relative to EXACT
was 2.23× for multi-cut and 2.43× for adaptive with six extra passes allowed.
Adaptive averaged 3.87 passes. Across 16 × 16 tiles the normalized objective
can favor a path with higher raw SSE because scales differ across rows.
Multi-cut regressed on 184 tiles and adaptive on 179 (relative tolerance
1e-7). Falling back to the original on raw SSE regressions increased overall
reductions to 3.682% and 5.083%, respectively.

On a paired subset of 384 tiles (Q at layer 3 and down at layer 15 for both
models, 1/2/4/8 bpw), raising the adaptive budget from 6 to 32 increased
certification from 64.6% to 97.1%, MSE reduction from 5.067% to 5.814%,
and estimated total encoding time by 18%. The comparison uses two separate
timing runs. These samples do not establish full-model perplexity changes
or GPU performance.

## Public CPU encoder check

After building the updated shared library, run the following from the repository
root with NumPy installed. Adjust the library path for your build.

```sh
PYTHONPATH=bindings/python FTQ_LIB_PATH=build/macos-arm64-dev/libftq.dylib \
  python3 benchmarks/closure/production.py --budget 6
```

This check uses the same library for both methods and times both public
encode calls, including Python wrapper overhead. It checks scales and fine
steps and rejects any decoded tile regression above 1e-15 absolute SSE.
The production solver uses an integer singleton subproblem for the seed
retry and checks scaled error at every improving closed candidate. Its
results can differ from the standalone prototype above.

On the same M5 Ultra, using four concurrent CPU calls and the two Qwen
snapshots above, the public API produced the following results across 5,184
tiles. Separate runs timed each budget with its own EXACT baseline while
the Metal regression suite was running. These timings describe this load
only. The measured SSE is from public decoding, with no tile regressions.

| Extra pass cap | MSE reduction | 1 × 128 | 16 × 16 | Improved tiles | Encode time / EXACT |
|---:|---:|---:|---:|---:|---:|
| 6 | 5.095% | 6.586% | 3.541% | 4301 | 2.38× |
| 32 | 5.568% | 7.401% | 3.658% | 4446 | 2.78× |
