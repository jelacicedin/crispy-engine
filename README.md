# 🥔 Crispy Engine

GPT-2 small (124M) inference from scratch in C++23. CPU only for now, validated layer by layer against PyTorch.

Crispy 🥔 engine loads `openai-community/gpt2` safetensors weights, tokenizes with its own byte-level BPE tokenizer, runs a fused-QKV transformer with a KV cache, and generates text from the terminal.

## Requirements

- Linux or WSL with GCC 16 (C++23 modules + `import std`), CMake ≥ 4.2, Ninja, OpenMP
- About 1 GB free for the model and build
- `uv` only for regenerating the test reference dump; `hf` CLI only for `fetch_gpt2.sh`

## Quick start

**1. Get the model** (pinned to one Hugging Face revision, lands in `models/gpt2/`):

```bash
bash scripts/fetch_gpt2.sh          # uses the Hugging Face `hf` CLI
pwsh scripts/fetch_gpt2.ps1        # Windows, plain HTTPS, no CLI needed
```

You need `model.safetensors`, `config.json`, `vocab.json`, and `merges.txt` in `models/gpt2/`.

**2. Build:**

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0"
cmake --build build --target crispy crispy_bench crispy_tests -j
```

The fortify flag works around a GCC 16 ICE while compiling the `std` module; drop it once GCC is fixed. The `CMAKE_EXPERIMENTAL_CXX_IMPORT_STD` key at the top of `CMakeLists.txt` is pinned to a CMake 4.2 GUID; update it if a newer CMake rejects it.

**3. Run:**

```bash
./build/apps/crispy/crispy
```

Chat mode keeps one transcript in the KV cache. Answers stop at the first newline. GPT-2 small is not instruction-tuned, so this is framed completion, not a useful assistant. Commands: `/reset`, `/quit`.

One-shot completion:

```bash
./build/apps/crispy/crispy --prompt "Hello, my name is" --max 60
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--model DIR` | `models/gpt2` | Model directory |
| `--prompt "TEXT"` | | Single completion, then exit |
| `--max N` | 60 | Maximum new tokens |
| `--temp F` | 0.7 | Temperature; 0 is greedy |
| `--top-k K` | 40 | Keep top K candidates; 0 keeps all |
| `--top-p P` | 0.9 | Nucleus cutoff |
| `--rep F` | 1.15 | Repetition penalty; 1 disables |
| `--seed N` | random | RNG seed |
| `--greedy` | | Shortcut for greedy (argmax) decoding |

## Benchmark

```bash
./build/apps/bench/crispy_bench --ctx 500 --decode 32
```

Prefills `ctx` synthetic tokens, then greedily decodes `decode` tokens, reporting prefill and decode throughput. `--model DIR` overrides the model path. Benchmark tables, thread scaling, and profiling notes live in `NOTES.md`.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

Reference tests compare against PyTorch dumps in `reference/`. Generate them once with the model in place:

```bash
uv run scripts/dump_reference.py
```

Without the dump, reference tests skip and unit tests still run.

## What's inside

| Path | Target / role |
|---|---|
| `tensor/` | `crispy_tensor`: F32 tensor with storage + shape/strides/offset views, broadcasting, transpose view, three-path matmul (contiguous, transposed, strided), SIMD pragmas |
| `tensor-loading/` | `crispy_loading`: safetensors reader with shape/offset validation, nlohmann JSON wrapper |
| `ops/` | `crispy_ops`: layer norm, linear, softmax, tanh-approx GELU, dot, argmax, sampler (temperature, top-k, top-p, repetition penalty) |
| `gpt2/` | `crispy_gpt2`: config/weight loading with shape checks, embeddings, attention, MLP, block, cached and uncached forward |
| `tokenization/` | `crispy_tokenization`: GPT-2 byte-level BPE encode/decode |
| `inference/` | `crispy_inference`: `Session` generation loop on top of the KV cache |
| `apps/crispy/` | CLI chat and completion |
| `apps/bench/` | Prefill/decode benchmark |
| `tests/` | GoogleTest suite |

## Validation and limits

- Layer-by-layer comparison with Hugging Face PyTorch CPU dumps; logits match within 1e-5 relative error and greedy decoding matches HF `generate(do_sample=False)`.
- Tokenizer matches `tiktoken` on the test prompts. The Unicode pre-tokenizer is approximate outside common blocks; ASCII is exact.
- CPU, float32, one sequence, GPT-2 small config only.
- Status: CPU inference complete; HIP kernel work is next, with notes in `NOTES.md` and the plan in `plan/gpt2-hip-project-plan.md`.

---

Original intent: untangle the dark mysterious web that is CUDA using C++ on a hands-on project. Planning and teaching is done by AI, implementation is mine insofar as it is possible. To err is human.
