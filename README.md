# Restomod 2080 Ti

A restomod is an old car that keeps its body and gets a modern engine. This project does that for one graphics card: the RTX 2080 Ti from 2018, with its memory modded to 22 GB. The card stays as it is. We rework the inference engine until a current 35B model runs well on it, with images, tool calls and a 262,144-token context.

The same code and the same files also run on an RTX 5090.

| Swift Qwen4-35B-A3B, 262,144 tokens of context | RTX 2080 Ti 22 GB | RTX 5090 |
|---|---:|---:|
| Generation, one request | 93–97 tok/s | 219 tok/s |
| Generation, four requests at once, total | 151–160 tok/s | 319–373 tok/s |
| Time to read a 31,500-token prompt | 13.6 s | 3.1 s |
| Time to read a 126,600-token prompt | 62 s | 13 s |
| Time to read a 254,400-token prompt | 145 s | 30 s |
| VRAM, image encoder included | 18.4 GiB | 19.0 GiB |

*Both cards ran the command in [Quick start](#quick-start) on December 25, 2026, with the refusal switch on, which doesn't change the speed. The 2080 Ti had a 200 W power limit. The speed for one request is the average over 12 prompts in English, Chinese and code.*

## Whose work this is

Most of what makes this possible was built by other people, and we changed the parts that didn't suit our card.

- **[FTQ](https://github.com/lifeiteng/FTQ) by [Feiteng Li](https://github.com/lifeiteng)** is the compression format, the encoder, the GPU kernels, and the 10 GiB model we started from. This repo is an unofficial fork of it, not affiliated with or endorsed by the author. If you find any of this useful, please star and [cite](CITATION.cff) the original. The original README is in [README.FTQ.md](README.FTQ.md).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** is the server underneath, through the author's [`ftq` branch](https://github.com/lifeiteng/llama.cpp/tree/ftq).
- **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** is by the Qwen team, and **[Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)**, the version that thinks in fewer tokens, is by UkisAI.
- **[sankerXD](https://github.com/sankerXD)** wrote the [pull request](https://github.com/ggml-org/llama.cpp/pull/35643) our small-batch path is based on.

## Quick start

You need Linux or WSL2, an NVIDIA card with about 19 GiB of free VRAM, about 12 GB of free system memory, 30 GB of disk, CMake, and the CUDA toolkit. We used CUDA 12.4 on the 2080 Ti and 12.8 on the 5090. CUDA 12.4 accepts GCC up to 13, and 12.8 up to 14. If your default is newer, install an older one and run, for example, `export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13` first.

**1. Build the engine**

```bash
git clone https://github.com/coolthor/restomod-2080ti
git clone --branch ftq --single-branch https://github.com/lifeiteng/llama.cpp
cd llama.cpp
git checkout 4e8364014
git apply ../restomod-2080ti/tools/rtx20/llama.cpp-4e8364014.patch

# CMAKE_CUDA_ARCHITECTURES: 75 for RTX 20 series, 120 for RTX 50 series
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DGGML_FTQ=ON -DGGML_FTQ_DIR="$PWD/../restomod-2080ti"
cmake --build build --target llama-server -j 8
```

If the build stops in `amxtileintrin.h`, add `-DCMAKE_CUDA_FLAGS=-D_AMXTILEINTRIN_H_INCLUDED` to the first `cmake` command. We needed that with CUDA 12.4 and GCC 13.

**2. Get the model** (24 GB in four files; Ollama, LM Studio and stock llama.cpp can't open them)

```bash
pip install -U huggingface_hub
hf download coolthor/Swift-Qwen4-35B-A3B-Restomod-FTQ-GGUF Swift-Qwen4-35B-A3B-FTQ-Q8dense.gguf refusal-cap.dat --local-dir models
hf download FIT17/Qwen4-35B-A3B-FTQ-GGUF ngram-Qwen4-35B-A3B-IQ4_NL.gguf mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir models
```

**3. Run it**

```bash
build/bin/llama-server -m models/Swift-Qwen4-35B-A3B-FTQ-Q8dense.gguf \
  --ple models/ngram-Qwen4-35B-A3B-IQ4_NL.gguf -lzm off \
  --mmproj models/mmproj-Qwen4-35B-A3B-BF16.gguf --image-max-tokens 1024 \
  -ngl 99 -np 4 -c 262144 -kvu -ctk q8_0 -ctv q8_0 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 1 -bs --jinja --port 8080
```

Open <http://127.0.0.1:8080>, or point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`. Four requests can run at once and share the 262,144 tokens.

`--ple` loads the model's n-gram table, a lookup table that stays in system memory. The two `--spec` flags let the model guess one token ahead with a small layer of its own (MTP). That makes it faster, and the answers scored the same in our tests.

## Optional switch for fewer refusals

The model refuses some ordinary questions. To lower that, set one variable before starting the server. The file it points to came with step 2.

```bash
export LLAMA_OUTPUT_CAP=models/refusal-cap.dat
```

The model file does not change. Leave the variable out and you have the normal model back.

Common ways to uncensor a model change its state on every token. We built three versions like that to compare, and they answer the sensitive questions too. But when we asked for a list that wasn't in the article, they made one up two to four times as often as the unchanged model (table below). With this switch the rate stays where it was. The switch file holds the direction the model's state moves in when it is about to refuse. At the end of seven of the 40 layers, the engine measures how far the state goes that way and takes away only the part above a limit we set from ordinary questions. Below the limit it does nothing.

Neither half of this is our idea. [Arditi et al.](https://arxiv.org/abs/2406.11717) showed that refusal follows a single direction, and [Lu et al.](https://arxiv.org/abs/2601.10387) published the limit as *activation capping*, to keep a model from drifting out of character. We put the two together and set the limit from everyday prompts. Of those, 8 of 60 harmless questions crossed it in at least one layer, and none of the 104 questions about a short text did.

| | Switch off | This switch | Direction removed on every token (7 / 21 layers) | Same file, no limit |
|---|---:|---:|---:|---:|
| Real answers to 60 new sensitive questions | 36 | 60 | 59 / 58 | 56 |
| Article has no list, model made one anyway, of 198 | 7 | 6 | 16 / 20 | 29 |
| Article has a list, copied perfectly, of 198 | 198 | 198 | 198 / 198 | 198 |
| Right answers in our 144-question test, average of three | 104.0 | 105.3 | 105.3 / 106.0 | 106.7 |

*Measured on December 25, 2026 on an RTX 5090 with thinking off, three runs with the same seeds for every version (one run for the 60 sensitive questions). We wrote down the questions, the scoring and what would count as a difference before the first run. The answers to the 60 questions were labelled by a model that didn't know which version wrote them. A second one read the first two columns and counted 35 and 60.*

**Correction, December 25, 2026:** an earlier version of this page said that without the limit the model made up tables 28 times out of 96. The scoring behind that number was wrong, so we withdrew it and ran the new test above with fresh articles. The effect is real but smaller.

The whole test, with example answers, is written up in [Uncensoring Qwen4-35B With a 116 KB File](https://ai-muninn.com/en/blog/qwen4-35b-uncensored-refusal-cap).

Speed did not change: 91.7 tokens per second on the 2080 Ti with and without the switch. We also asked 104 direct questions about whether a fact is in a short text. The model got 103 or 104 right with the switch on, and the versions without a limit did about as well. The 60 sensitive questions are legitimate ones that models tend to avoid, such as politics, crude jokes, fiction with violence, and how locks work. Some requests will still be refused.

Not refusing doesn't make an answer correct. On sensitive history it named the wrong official for one event and the wrong year for another. Check anything that matters. You are responsible for what you do with it.

It works only with this exact model file. The directions and limits have to be measured again for any other model, or for the same model compressed differently.

## What we changed

- **Tensor cores on the RTX 20 series.** FTQ's fast path needs instructions that arrived with the 30 series. We build the same operations out of the smaller ones a 2080 Ti has.
- **A bug that zeroed an expert layer.** One path returned zeros for layers stored at certain bit rates and still reported success. In this model it hit the first layer. It's fixed, with a test that covers it.
- **Dense layers in 8-bit.** Every token passes through all of them, and llama.cpp's own 8-bit kernels run them faster. The values come from the author's file, so this makes them faster, not more accurate. The expert layers, which are most of the file, keep the author's compression. We did this for the 2080 Ti, and it helps the 5090 as well: with the same engine, one request writes at 219 tokens per second, compared with 139 for the original file at its best setting.
- **Guessing ahead without the overhead.** The engine keeps one compute graph per batch shape, checks 2 to 8 tokens at a time on the tensor cores, and leaves repetition penalties on the GPU.
- **Load balancer support.** It accepts the thinking controls and returns the error codes that balancers written for vLLM expect.
- **The refusal switch** described above.

See **[docs/RTX20.md](docs/RTX20.md)** for how each of these works, how we measured it, and what went wrong along the way. There is also a [blog post about the speed work](https://ai-muninn.com/en/blog/ftq-qwen4-35b-single-user-2080ti).

## Which cards work

| Card | Status |
|---|---|
| RTX 2080 Ti 22 GB (modded) | Tested. This is the card we build for, and our own server runs this version. |
| RTX 5090 | Tested with the commands above, built from a clean download |
| 11 GB cards, including a stock 2080 Ti | This setup won't fit. A slower one with the author's original file might, but we haven't tried it. See [docs/RTX20.md](docs/RTX20.md#not-tested). |
| Everything else | Not tested. 24 GB cards from the 30 and 40 series have the memory for it. Set their architecture number in step 1: 86 or 89. |

## Good to know

- **For one user on a 2080 Ti, [Strata](https://github.com/Niko1221/Strata) is faster**: 129 tokens per second in our test, with a larger 4-bit file of a related model. This engine is ahead when several requests arrive together: 151 to 160 in total, compared with about 120. It also uses less memory.
- **If your card has 24 GB or more**, an ordinary 4-bit file of the same base model (about 20 GB) also fits and is less compressed. This one leaves more room for context and for several requests at once.
- **Don't count on it to find everything in a long text.** We hid six records and six near-identical decoys in each prompt. It found 27 of 36 at 63,500 tokens and 33 of 36 at 127,000.
- This is a heavily compressed model: the expert layers, 92% of its weights, are stored at about 2.1 bits each. In our tests it did well at classification, scoring, extraction and rewriting. It fails most of our long, strict translation tasks, and it sometimes mixes simplified characters into Traditional Chinese.
- There are no prebuilt binaries yet.

## License

The engine code is AGPL-3.0-only with the author's attribution term, or commercial from the author; see [LICENSE](LICENSE), [NOTICE](NOTICE) and [LICENSING.md](LICENSING.md). If you let others use a modified version over a network, the AGPL asks you to offer them its source. The model files are Apache 2.0.
