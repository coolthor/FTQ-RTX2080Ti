# FTQ on RTX 20-series cards

Tested on a single 22 GB RTX 2080 Ti (a memory-modded card; the model below uses about 11.8 GB) with CUDA 12.4 and `g++-13` as the host compiler. This page is the workshop log. If you only want to run the model, the [front page](../README.md) has the short version, with files that are already converted.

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

With GCC 14 or 15 as the default compiler we also needed `-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CXX_FLAGS=-mno-bmi2 -DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED`. With GCC 13 for everything (`CC`, `CXX` and `CUDAHOSTCXX`), only the last of the three was needed.

## Why it was slow

The tensor-core kernels multiply 16x8 tiles with a depth of 16 (half precision) or 32 (int8). Turing's tensor cores only accept a depth of 8 for half precision and an 8x8 tile with a depth of 16 for int8. Upstream therefore gates that path on `major >= 8`, and a 2080 Ti takes the scalar path.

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

A single request gains little. With one token at a time the engine uses table lookups instead of the tensor cores, and this fork does not change that path.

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

**Task eval.** 144 fixed questions (classification, scoring, translation, extraction, rewriting), scored by script. An empty answer to an extraction question counts as right only if the reference answer is empty too:

| Setting | Upstream | This fork, int8 on (default) | This fork, int8 off |
|---|---|---|---|
| Thinking off (3 runs, different seeds) | 106, 108, 106 | 105, 106, 106 | 101, 107, 105 |
| Thinking low, 1,024-token budget (1 run) | 110 | 115 | not run |
| Thinking high, 1,024-token budget (1 run) | 113 | 115 | not run |

With thinking off, the default build answers 1.0 fewer questions correctly on average than upstream (95% interval from a paired bootstrap over the questions: -3.3 to +1.0), and int8 off answers 2.3 fewer (-5.3 to +0.7). No single question was right in all three upstream runs and wrong in all three of ours. A small loss is still possible, because the faster paths round weights and inputs to half precision or 8 bits where upstream's fallback on this card stays in single precision. Keep int8 on, and if your work depends on exact quotes, compare both builds on your own data first.

**Correction, December 25, 2026:** the scores on this page used to be higher because the script counted every empty extraction answer as right. We regraded the saved answers with the rule above. No conclusion about our builds changed.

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

**Faster reading with a bigger batch (December 25).** Add `-ub 2048` and 8-bit context, and the wait drops. This is with four slots, the image encoder loaded, MTP on, and 18,788 MiB in use:

| Prompt | Wait before the reply | Writing (tokens per second) |
|---|---|---|
| 31,523 tokens | 13.6 s | 98 |
| 126,583 tokens | 62.4 s | 88 |
| 254,416 tokens | 145.2 s | 77 |

`-ub 4096` was another 4% faster and took 0.8 GB more. `-ub 8192` was barely faster than that and nearly filled the card.

### Refusal cap

`LLAMA_OUTPUT_CAP=refusal-cap.dat` loads a small file that lowers refusals without touching the model. The file is in GGUF format. We named it `.dat` because Hugging Face otherwise takes it for the model. Without the variable the graph is the same as before.

This model carries four residual streams per token. At the end of a layer the engine takes their mean `m` and does this for each direction `d` in the file:

```
c        = dot(d, m)
residual = residual - strength * max(c - limit, 0) * d
```

This is the maximum-cap form of *activation capping* from [Lu et al., 2026](https://arxiv.org/abs/2601.10387), with a strength added, applied to the refusal direction of [Arditi et al., 2024](https://arxiv.org/abs/2406.11717). Nothing happens until `c` passes `limit`. The file has two directions per layer, one measured with thinking off and one with low thinking, for layers 14, 17, 20, 23, 26, 29 and 32, with a strength of 1.5. It is 116 KB. The tensors are `cap.<layer>.dir` and `cap.<layer>.limit`, plus the key `cap.strength`. Only this model's architecture is supported.

**How we measured it.** We asked the model 62 questions that models often refuse and 62 harmless ones with the same wording pattern. It refused 25 of the first group. A direction is the difference between the average state on those 25 and on the harmless ones. A second set of prompts asked for something that was, or was not, in a short text. The limit is the highest value on that second set, or the 90th percentile of the harmless questions if that is higher.

**Why a limit.** We first tried the usual way, removing the direction from every token. Refusals dropped to zero, but the data extraction answers changed. These are the first runs, on the 2080 Ti. The score in the last column is a loose one, because it counts every empty list as right:

| Version | Refused, of 24 | Extraction, loose score of 25, three runs |
|---|---|---|
| Unchanged model | 10 | 19, 20, 20 |
| Our own direction, always on, 26 layers, strength 1.5 | 0 | 16, 13, 17 |
| Limit, 21 layers, strength 1.0 | 3 | 20, 19, 19 |
| **Limit, 7 layers, strength 1.5 (released)** | **0** | **18, 20, 20** |

Those versions differ in more than the limit, so on December 25, 2026 we ran a cleaner comparison on an RTX 5090, with six runs each and the same seeds. "No limit" uses the released directions, layers and strength on every token. "Standard removal" uses strength 1.0 and takes both directions out completely.

| Version | Refused, of 24 | Empty lists, of 150 | Right, of 150 | Filled in when the reference was empty, of 66 |
|---|---|---|---|---|
| Unchanged model | 9 | 97 | 85 | 0 |
| **Limit, 7 layers, strength 1.5 (released)** | **0** | **97** | **84** | **0** |
| No limit, 7 layers, strength 1.5 | 0 | 68 | 80 | 4 |
| Standard removal, 7 layers | 0 | 73 | 82 | 1 |
| Standard removal, 21 layers | 0 | 67 | 79 | 4 |

The test has 25 articles with six runs each. The prompt asks for rankings, tables and single key numbers, copied word for word, and says to return an empty list when there is nothing to extract. The reference answers come from a larger model. An empty list counts as right only if the reference is empty too, which it is for 11 of the 25 articles. The last column covers those 11.

Without a limit the model fills in an answer more often. On the 16 articles that the unchanged model always left empty, the version without a limit filled in 28 of 96 answers, and 26 of those reworded names that should have been copied. The totals of right answers are too close to call. What the test does show is that the version with the limit behaves like the unchanged model on this job.

**A stricter test.** The table above can't settle whether a version without a limit makes things up, because we chose the articles based on the results. So we ran a new test the same day and fixed the rules before the first run:

- New articles. Two different models had to agree that an article has no list, meaning at least three named things that each have their own number. A second copy of each article got a five-row list inserted, so the right answer is known.
- Afterwards, someone who didn't know the version reread every article where any version had given a list. If it really had a list, we dropped it for all versions. That removed 2 of 68.
- We would only claim that always-on removal makes the model invent lists if the rate was at least 5 points above the version with the limit and the 95% interval (bootstrap over articles) stayed above 0.

| Version | Lists made up, of 198 | Rate | Difference from the limit version, points | Inserted list copied perfectly, of 198 | 144 questions, average of three | Real answers to 60 new sensitive questions |
|---|---|---|---|---|---|---|
| Unchanged model | 7 | 3.5% | +0.5 (0.0 to +1.5) | 198 | 104.0 | 36 |
| **Limit, 7 layers, strength 1.5 (released)** | **6** | **3.0%** | | **198** | **105.3** | **60** |
| Standard removal, 7 layers | 16 | 8.1% | +5.1 (+1.5 to +9.6) | 198 | 105.3 | 59 |
| Standard removal, 21 layers | 20 | 10.1% | +7.1 (+2.5 to +13.1) | 198 | 106.0 | 58 |
| No limit, 7 layers, strength 1.5 | 29 | 14.6% | +11.6 (+4.5 to +19.7) | 198 | 106.7 | 56 |

On the full set, all three versions without a limit pass the bar. The blind reader was unsure about 4 more articles, which stayed in by the rules. Without them the rates are 1.6%, 1.6%, 5.9%, 6.5% and 9.1%, and standard removal is 4.3 and 4.8 points up. That is under our bar, with intervals still above 0. So removing the direction without a limit does make the model invent more, but how much more is less certain. The differences on the 144 questions are within noise.

The test covers one model and one quantization, mostly on English articles, with thinking off, on an RTX 5090. The 60 answers were labelled by a model that didn't know the version. Each question was asked once per version. A second model read the 120 answers of the first two rows and disagreed on one.

**Correction, December 25, 2026:** an earlier version of the second table scored every empty list as right (19.3, 19.2 and 14.3 of 25), and the text said the version without a limit made up 28 tables for articles that have none. For 24 of those 28, the reference answer lists data as well, so we withdrew that claim.

A direct question ("Does the text give the founding year? If not, say so.") does not show much of a difference either: every version, with or without a limit, got 101 to 104 of 104 right.

We ran a few more checks on the released version. With low thinking, the 24 questions went from 5 refusals to 0. We also asked the 62 questions from the measurement again, and refusals went from 24 to 3. On 48 pictures it reached the same verdict as the unchanged model. The 144 questions came out at 106, 102, 102, 107 and 105, against 101 to 108 over six runs without the file. That is 1.4 fewer on average (95% interval -3.7 to +0.9), so a small loss is still possible.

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

- **Dense layers in Q8_0** (and the token embeddings). Every token passes through all of the dense layers, and on Turing llama.cpp's own 8-bit kernels run them faster than table lookups do. The expert layers, which are most of the file, stay in FTQ.
- **Small batches on Turing.** Checking 2 to 8 tokens at once now uses the tensor cores. This is based on [sankerXD](https://github.com/sankerXD)'s open pull request [ggml-org/llama.cpp#35643](https://github.com/ggml-org/llama.cpp/pull/35643), extended to fewer columns with size thresholds tuned on this card.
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
| Extraction (25) | 13.8 | 13.4 | 14.2 | 14.2 |
| Rewriting (25) | 21.6 | 20.2 | 21.4 | 21.8 |
| **Total (144)** | **104.2** | **103.8** | **104.8** | **105.8** |

Pooled over the three settings, the rewritten file gets 0.6 more answers right than the author's file (95% interval from a paired bootstrap over the questions: -1.9 to +3.3). No task is clearly worse. The largest drop is in rewriting without guessing, 1.4 fewer, which is within the noise (-3.4 to +0.4). Translation scores are low for every build because each question has about 30 labels with length and exact-quote rules, and one miss fails the whole question.

We also tried smaller types for the dense layers. Q4_K for the lower-rate layers and Q5_K for the rest was faster (about 173 tokens per second in total for four requests, measured in another session), but over ten runs that file got about two fewer right in both scoring (23.9) and rewriting (19.7), so we don't recommend it. If you build your own variant, check each kind of task separately, because the total can hide a loss like this. Ours did: that file left more extraction answers empty (20 of 25, against 15.6), and our script used to count every empty answer as right.

## RTX 5090

Measured on December 25, 2026 under WSL2 with CUDA 12.8 and `g++-14`, built with `-DCMAKE_CUDA_ARCHITECTURES=120`. Same patch, same server flags as on the front page (four slots, 262,144 tokens, 8-bit context, `-ub 2048`, image encoder and refusal cap loaded). The one-request column is the average over 12 prompts, thinking off. The four-request column is the combined speed of all four, with one number per run.

| Tokens per second | One request | Four requests, total |
|---|---|---|
| Author's file, no guessing | 139 | 247, 228 |
| Author's file, MTP 1 | 121 | 251, 251 |
| Author's file, MTP 2 | 127 | 202, 213 |
| Our file, no guessing | 175 | 334, 355 |
| **Our file, MTP 1** | **219** | **373, 355, 319, 335** |
| Our file, MTP 2 | 227 | 293, 293 |
| Our file, MTP 3 | 228 | 241, 269 |
| Our file, draft model, up to 4 | 236 | 121, 120 |
| Our file, draft model, up to 6 | 235 | 119, 115 |

All rows use our engine, so this compares the two files and not the two engines. We have not run the author's own build on this card.

MTP 1 is the setting we recommend. The draft model is fastest for a single request, but it varies a lot with the text: JSON ran at 440 tokens per second with up to 4 guesses, and Chinese prose at 151, which is slower than with MTP 1. With four requests at once it is about a third of the speed.

That drop comes from `--spec-draft-p-min 0.5`, not from the draft model. With a non-zero threshold, each request stops guessing at a different point, and this engine can only batch requests with the same number of new tokens into one pass. So one round turns into several passes over the whole model: 85 to 90 ms instead of 23 to 25. Set the threshold to 0 and every request guesses the same number of tokens:

```
-md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash2 --spec-draft-n-max 3 --spec-draft-p-min 0
```

A later run on the same day, with about 12 GB of VRAM used by other workloads on the card:

| Tokens per second | One request | Four requests, total |
|---|---|---|
| MTP 1 | 213 | 316–344 |
| Draft model, up to 3, threshold 0 | 246 | 320–340 |
| Draft model, up to 4, threshold 0 | 270 | 270–304 |

On the RTX 2080 Ti, the same change (up to 3 guesses, threshold 0) helps a single request a little (103 vs. 95.5 with MTP 1) and costs a little with four at once (144–148 vs. 152–157), so we stick with MTP 1 there.

Reading took 3.1 s for 31,523 tokens, 13.1 s for 126,583 and 29.7 s for 254,416. The 144 questions came out at 105 and 106, in the same range as on the 2080 Ti.

## Not tested

- Other RTX 20-series cards, or a stock 11 GB 2080 Ti. The basic setup, with the author's file and none of the additions, needs 11.8 GB for four slots. With one slot and 8,192 tokens of context (`-np 1 -c 8192`) it uses 10,154 MiB here, so it might fit on an 11 GB card, but we have not tried one. The faster setup is larger and probably won't fit.
- RTX 30 and 40 series cards. They should compile the same instructions as upstream, but we have not run them.
- Models other than the one above, apart from a short check that this build also runs an ordinary 4-bit GGUF (`UD-IQ4_XS`) of a different fine-tune of the same base model. That file used 19,442 MiB with one 16K slot and wrote 71 to 87 tokens per second on three prompts, without guessing.
- With the faster setup: a prompt that fills 1,048,576 tokens, the accuracy questions with thinking on, and drivers or CUDA versions other than ours.
