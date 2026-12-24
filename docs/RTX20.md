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

## Faster llama.cpp setup

The results above use upstream's llama.cpp fork as-is. Two additions in [`tools/rtx20`](../tools/rtx20) make the same model faster on this card: a patch for the engine and a script that rewrites part of the model file. Both are optional.

**This setup needs more than 11 GB of VRAM.** Our 2080 Ti is a modded 22 GB card, and the rewritten file uses 12,732 MiB with four slots. Even with one slot and 8,192 tokens of context it uses 11,126 MiB, and a stock 11 GB card has 11,264 MiB in total, so we don't expect it to fit.

### Speed

All columns were measured on the same card with the power limit at 200 W. The Strata numbers are from the evening before the others. The first column uses the author's model file with our additions turned off. [Strata](https://github.com/Niko1221/Strata) 0.2.37 is a different inference engine, included for comparison. It ran a 19.9 GB 4-bit file of a different fine-tune of the same base model, so that column compares speed only.

| Tokens per second | This fork, as above | Patch and rewritten file | Strata 0.2.37 |
|---|---|---|---|
| Four requests at once, total (2 runs) | 120, 107 | 151, 144 | 118, 120 |
| One request, thinking off (24 prompts) | 66 | 76; 95 with MTP; 108 with a draft model | 129 |
| One request, thinking on (24 prompts) | 65 | 76; 93 with MTP; 105 with a draft model | 129 |
| Reading an 8,000-token prompt | 1,900 | 1,909 | 2,172 |
| VRAM, four slots of 16,384 tokens | 11,764 MiB | 12,732 MiB; about 13,800 MiB with MTP or a draft model | not comparable |

MTP and the draft model are two ways to guess ahead, covered in step 5. Strata ran with its own speculative decoding. We kept its usual setup with longer contexts and image input loaded, about 21 GB in all, so its VRAM is not comparable.

With a draft model, the gain for a single request depends on the text. JSON ran at about 170 tokens per second, while Chinese prose ran at about 70, which is slower than without one.

### Steps

1. Get the author's two files, the model (10.7 GB) and the n-gram table (11.5 GB), from [`FIT17/Qwen4-35B-A3B-FTQ-GGUF`](https://huggingface.co/FIT17/Qwen4-35B-A3B-FTQ-GGUF). The n-gram table stays in system memory, so plan for about 12 GB of free RAM.

2. Patch and build llama.cpp. Run this and step 3 from the root of this repo. The patch applies to commit `4e8364014` of upstream's [llama.cpp fork](https://github.com/lifeiteng/llama.cpp/tree/ftq).

   ```bash
   git -C /path/to/llama.cpp checkout 4e8364014
   git -C /path/to/llama.cpp apply "$PWD/tools/rtx20/llama.cpp-4e8364014.patch"
   ```

   Then change to `/path/to/llama.cpp`, run the llama.cpp `cmake` command from the top of this page, build the server, and come back to this repo:

   ```bash
   cmake --build build --target llama-server -j 4
   ```

3. Rewrite the dense layers. This takes under a minute, needs the Python packages `numpy` and `pyyaml`, and writes a second 11.9 GB file. The build in step 2 also produces the `libftq.so` that the script loads.

   ```bash
   export FTQ_LIB_PATH=/path/to/llama.cpp/build/bin/libftq.so
   python3 tools/rtx20/native_dense.py --llama-cpp /path/to/llama.cpp --ftq . \
     /path/to/models/Qwen4-35B-A3B-FTQ-10GiB-MTP.gguf /path/to/models/fast.gguf
   ```

4. Start the server. `-c` is the total context and is shared by the `-np` slots, so this gives four slots of 16,384 tokens each.

   ```bash
   cd /path/to/models
   /path/to/llama.cpp/build/bin/llama-server -m fast.gguf --ple ngram-Qwen4-35B-A3B-IQ4_NL.gguf -lzm off \
     -ngl 99 -np 4 -c 65536 --jinja -bs
   ```

   - `--ple` loads the n-gram table as a second model file.
   - `-lzm off` keeps that table in memory instead of reading rows from disk on demand.
   - `-bs` runs sampling on the GPU.

5. Optional: let the model guess ahead. The main model then checks several tokens in one pass, which speeds up single requests. Append one of these sets of flags to the command in step 4.

   The model file has a built-in guessing layer (MTP), so this needs no other download:

   ```
   --spec-type draft-mtp --spec-draft-n-max 1
   ```

   A separate draft model is faster for one user, but slows the server down when several requests run at once:

   ```
   -md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 4 --spec-draft-p-min 0.5
   ```

   | Tokens per second | No guessing | Built-in (MTP) | Draft model |
   |---|---|---|---|
   | One request, thinking off / on | 76 / 76 | 95 / 93 | 108 / 105 |
   | Four requests at once, total | 151, 144 | 146 | 98 |

   The draft model file is in [`maternion/Qwen4-35B-A3B-DFlash2-GGUF`](https://huggingface.co/maternion/Qwen4-35B-A3B-DFlash2-GGUF). Our numbers come from a different one, [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent), which we converted to a Q8_0 GGUF ourselves. In an earlier test, both ran at about the same speed.

### Long context

For one person with long documents, give the whole context to a single slot: `-np 1 -c 262144` in step 4, plus the MTP flags from step 5. That uses 18,956 MiB. Averages of two prompts per length, thinking off, replies of six short lines:

| Prompt | Wait before the reply | Reading (tokens per second) | Writing (tokens per second) |
|---|---|---|---|
| 7,500 tokens | 4 s | 1,857 | 102 |
| 31,500 tokens | 17 s | 1,848 | 97 |
| 63,500 tokens | 36 s | 1,768 | 92 |
| 127,000 tokens | 77 s | 1,652 | 87 |
| 200,000 tokens | 130 s | 1,538 | 80 |
| 255,000 tokens | 174 s | 1,461 | 75 |

We also hid six records and six near-identical decoys in each prompt and asked for the six. Correct records: 27 of 36 at 63,500 tokens and 33 of 36 at 127,000 (six runs each), 12 of 12 at 200,000 (two runs), and 17 of 18 at 255,000 (three runs). All but one of the misses were the matching decoy's number. We have not worked out whether the compression or the base model causes this.

With MTP off, 8-bit context storage (`-ctk q8_0 -ctv q8_0`) fits 524,288 tokens in 18,826 MiB. One 499,498-token prompt took 384 seconds to read, the reply came out at 48 tokens per second, and it got 5 of 6 records. Two runs at 255,000 tokens with that setting got 10 of 12. With `-ctk q4_0 -ctv q4_0` the server starts at 1,048,576 tokens and uses 20,384 MiB, but we only sent it a short prompt.

`-nkvo` keeps the context in system RAM. It also moves the attention work to the CPU, and writing drops to single digits, so choose a context that fits on the card.

### Behind a load balancer

Balancers written for vLLM send and read a few things that this version of llama-server handles differently. The patch covers them:

- **Thinking level in `chat_template_kwargs.reasoning_effort`.** `off` used to fail with this model, because the server also told the chat template that thinking was on.
- **`thinking_token_budget`.** This is vLLM's name for `reasoning_budget_tokens`. The server used to silently ignore it.
- **`max_model_len` in `/v1/models`.** It tells the balancer how much context one slot can take.
- **Null fields in earlier messages**, such as `"reasoning_content": null`. Many clients send a reply back exactly as they got it, and the next turn of a tool-calling conversation then failed.
- **Error codes.** A request that the chat template refuses now gets a 400. It used to get a 500, which makes a balancer think the server is broken.

Add `-a <name>` so the server answers to the model name your balancer uses, and `--metrics` if the balancer reads the load from there. With `--reasoning off`, replies skip thinking unless a request asks for it.

This checks a running server, needs only Python, and takes about a minute:

```bash
python3 tools/rtx20/lb_contract.py http://localhost:8080 <name>
```

We tested it behind our own balancer with text, images, tool calls, JSON output, and streaming.

### What changed

- **Dense layers in Q8_0.** Every token passes through all of them, and on Turing llama.cpp's own 8-bit kernels run them faster than table lookups do. The expert layers, which are most of the file, stay in FTQ.
- **Small batches on Turing.** Checking 2 to 8 tokens at once now uses the matrix cores. This is based on [sankerXD](https://github.com/sankerXD)'s open pull request [ggml-org/llama.cpp#35643](https://github.com/ggml-org/llama.cpp/pull/35643), extended to fewer columns with size thresholds tuned on this card.
- **One graph per batch shape.** With guessing on, the number of tokens to check changes every round, and each change used to rebuild the graph. The patch keeps up to 16 graphs. `LLAMA_SMALL_GRAPHS=0` turns this off.
- **Penalties on the GPU.** Repetition penalties combined with guessing used to push sampling back to the CPU. A top-k step in front of the penalties avoids that without changing the result.

### Stability

Our first version of the per-shape graphs crashed. The samplers only remembered the inputs of the graph that was built last, so when an older graph was reused, its random numbers were written into another graph's memory. Each graph now keeps its own inputs.

`tools/rtx20/same_seed.py` tests for this. Start the server with the draft model and save its replies, restart it with `LLAMA_SMALL_GRAPHS=0` and save them again, then compare the two files. Set `GGML_CUDA_DISABLE_GRAPHS=1` both times. That variable is about something else: it turns off CUDA's own graph capture, which rounds slightly differently and would make the replies differ anyway. With the fix, all 12 replies match. Before the fix, none did.

In the accuracy runs below, the rewritten file answered 2,160 questions with no crash and no failed request. Each setting ran its 720 questions on one server without a restart. The version before the fix crashed during its first 144.

### Accuracy

The same 144 questions as above, thinking off, four requests at a time, five runs per column with the same five seeds. The numbers are correct answers, averaged across runs:

| | Author's file, additions off | Rewritten file, no guessing | Rewritten file, MTP | Rewritten file, draft model |
|---|---|---|---|---|
| Classification (40) | 40.0 | 40.0 | 40.0 | 40.0 |
| Scoring (29) | 26.0 | 25.8 | 26.6 | 26.4 |
| Translation (25) | 2.8 | 4.4 | 2.6 | 3.4 |
| Extraction (25) | 18.4 | 19.2 | 20.0 | 18.8 |
| Rewriting (25) | 21.6 | 20.2 | 21.4 | 21.8 |
| **Total (144)** | **108.8** | **109.6** | **110.6** | **110.4** |

Pooled over the three settings, the rewritten file gets 1.4 more answers right than the author's file (95% interval from a paired bootstrap over the questions: -1.6 to +4.6). No task is clearly worse. The largest drop is in rewriting without guessing, 1.4 fewer, which is within the noise (-3.4 to +0.4). Translation scores are low for every build because each question has about 30 labels with length and exact-quote rules, and one miss fails the whole question.

We also tried smaller types for the dense layers. Q4_K for the lower-rate layers and Q5_K for the rest was faster (about 173 tokens per second in total for four requests, measured in another session), but over ten runs that file got about two fewer right in both scoring (23.9) and rewriting (19.7), so we don't recommend it. If you build your own variant, check each kind of task separately, because the total hid this loss: extraction went up by four at the same time.

## Not tested

- Other RTX 20-series cards, or a stock 11 GB 2080 Ti. The basic setup, with the author's file and none of the additions, needs 11.8 GB for four slots. With one slot and 8,192 tokens of context (`-np 1 -c 8192`) it uses 10,154 MiB here, so it might fit on an 11 GB card, but we have not tried one. The faster setup is larger and probably won't fit.
- Cards from `sm_80` up. They should compile the same instructions as before, but we have not run them.
- Models other than the one above, apart from a short check that this build also runs an ordinary 4-bit GGUF (`UD-IQ4_XS`) of a different fine-tune of the same base model. That file used 19,442 MiB with one 16K slot and wrote 71 to 87 tokens per second on three prompts, without guessing.
- With the faster setup: a prompt that fills 1,048,576 tokens, the accuracy questions with thinking on, and drivers or CUDA versions other than ours.
