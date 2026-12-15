26.10.2026 - Starting out the work


26.10.2026 - Finished Tour of C++ ch. 1 (basics), examples in sandbox/. Next: start ch. 2 (user-defined types). Build+run the open file with Ctrl+Shift+B.


27.10.2026 - In Tour of C++ ch. 3 (modularity). Finished ch. 2 (vector_struct.cpp, vector_class.cpp). Ch. 3 work is in sandbox/modularity/: Vector as a C++20 module (vector.cpp) used via `import Vector; import std;` from user.cpp; builds and links. Toolchain: GCC 16 + CMake + Ninja on Linux (CachyOS), `import std` via libstdc++; was Homebrew LLVM on the Mac; new .cpp files must be added to CMakeLists.txt. Ctrl+Shift+B builds+runs the open file (uses CMake if its folder has a CMakeLists.txt), F5 debugs with breakpoints. Next: continue ch. 3 (separate compilation, namespaces, error handling).

30.10.2026 - In Tour of C++ ch. 6 (essential operations), at 6.2 (copy and move). This is the chapter that makes the Tensor tractable: constructors/destructors and RAII, then value semantics, resource handling and operator overloading. Plan is to start serious engine work once ch. 6 is done.
sandbox/demo_autograd.cpp is a throwaway on the side -- 213 lines of reverse-mode autodiff (op set is just + - * / exp, tanh composed from exp), gradient-checked against central differences and trained on XOR -- written to answer "how hard would gradients be?", not part of the project.
Next: finish ch. 6, then the engine skeleton (CMake + GoogleTest via FetchContent, -fsanitize=address,undefined debug config), then the Tensor (shape, strides, offset, shared_ptr<Storage>, Rule of Zero).

30.10.2026 - Tour of C++ ch. 6, now at 6.4. sandbox/modularity/vector.cpp has the copy constructor, copy assignment and move constructor; move assignment is declared but not defined yet. Added .clang-format (LLVM style, 4-space indent), which clangd uses for formatting.
Next: define move assignment, finish ch. 6, then the engine skeleton as above.

08.11.2026 - Warm-up task 1 (safetensors loader) works. Layout: common/ (crispy_common: errors module, print_exception for nested exceptions), tensor/ (crispy_tensor: DType, size_of, TensorView), tensor-loading/ (safetensors_loader exe + json module wrapping nlohmann). Loader reads the file into a vector<std::byte> holding only the data section (offsets index it directly), parses the header into unordered_map<string, TensorInfo>, and getTensor(name) returns a TensorView (span into the container). Smoke test in main checks wte.weight dtype/shape/size, prints first floats, and that a missing name throws. Decided against mmap for now (simpler; weights get copied to GPU later anyway). Lessons: modules go in FILE_SET CXX_MODULES, never the plain source list; wrapped nlohmann only exports `json`, so structured bindings on items() fail (use key()/value()).
Next: parse dtype + validate data_offsets at load time; move Block/GPT2Weights out of tensor/ into the model code; then warm-up task 2 (minimal Tensor: shape, strides, offset, shared_ptr<Storage>, float32) together with the GoogleTest skeleton.

15.11.2026 - Warm-up task 2 almost done. Loader split into a library (crispy_loading, module safetensors) with dtype parsing and data_offsets/size validation at load time; gpt2/ module with Block/GPT2Weights + load_gpt2. GoogleTest via FetchContent, tests/ run through ctest (loader, gpt2 shapes, tensor). tensor/: numel, contiguous_strides, Storage (vector<float>), Tensor (shared_ptr<Storage> + shape/strides/offset, 2D operator(), from TensorView with dtype/size checks, recursive pretty-printer). F32 only on purpose: GPT-2 weights are all F32. Gotcha: CLion's "Add to targets" kept putting new files into crispy_common; keep it unchecked.
Next: finish task 2 with loading Python-dumped reference arrays (ndim + shape + raw f32) into a Tensor; then Phase 1: PyTorch reference-dump script and the first forward step (wte + wpe) validated against it.

08.12.2026 - GPT-2 hyperparameters now come from config.json: GPT2Config + load_config in the gpt2 module (not the loader: the loader is model-agnostic, config.json is GPT-2-specific; safetensors holds no hyperparameters, and n_head can't even be inferred from shapes). Validation: is_number_unsigned() and != 0, because nlohmann's get<size_t>() silently casts -12 and 7.9; throws naming the key; runtime_error if the file won't open. load_gpt2 now takes a const GPT2Config&. Config tests: the real file with hardcoded expected values, plus bad files in testdata/. dump_reference.py also hooks transformer.wpe -> wpe_out and transformer.drop -> embeds_out (the wte+wpe sum is a bare + in HF's forward, so it can't be hooked; dropout is the identity in eval). New tests/reference_test.cpp: wte_out must equal the rows wte.weight[tokens[t]] exactly. Lessons: ASSERT for checks later lines depend on, EXPECT otherwise; expected values in tests come from outside the code under test; if-init variables die after the if/else; auto copies, const auto& doesn't; path.string() on Windows. Full session notes in the knightec vault.
Next: fix the n_layer/n_head mix-up in the load_gpt2 loop and its test (both 12, so the test can't see it), plus the int/size_t warning; commit reference_test.cpp and the dump change; run HelloReference; then compute wte+wpe in C++ against embeds_out with a max-abs/max-rel compare helper.

09.12.2026 - Two forward steps validated against PyTorch. embedding(wte, wpe, span<const int32_t>) in the gpt2 module: exact match with embeds_out, plus tests for empty input, out-of-vocab and negative IDs, exactly 1024 and 1025 tokens. Block/GPT2Weights now hold Tensors, converted once in load_gpt2 (getTensor -> get_tensor, still returns a TensorView: the loader stays format-level, tokens are I32). Tensor: const operator() overloads returning float, 1D access, offset_ in the index, (shape, vector<float>) sink constructor, recursive N-D +/-, is_contiguous. layer_norm: two-pass mean/biased variance, rstd = 1/sqrt(var + eps) once per row; matches h.0.ln_1_out within 1e-5, plus hand-computed tests. dump_reference.py hooks block.ln_1 per block (transformer.ln_1 doesn't exist). Lessons: memcpy is dest first and counts bytes, float* arithmetic counts elements; source row = token ID, destination row = t; vector{n, 0.0} with braces is two elements; accumulate's type is its init value's; const doesn't reach through shared_ptr; return views never, owners always; epsilon once, inside the root. Full session notes in the knightec vault.
Next: attention (matmul with Conv1D [in, out] layout, split c_attn into Q/K/V and 12 heads of 64, causal mask, stable softmax, 1/sqrt(64)); a max-abs/max-rel compare helper.

10.12.2026 - Block 0 attention and MLP match PyTorch within 1e-4. matmul (hidden friend, i-k-j with row spans, 2D/contiguity/shape checks). broadcast_to(shape) as a stride-0 view; +/- broadcast b to a when shapes differ; contiguous fast paths now loop numel() and respect offset_. New ops module (ops/ops.cpp, crispy_ops): layer_norm, linear(x, W[, b]), softmax(span<float>) stable and in place, gelu (tanh approx, float + Tensor). Tensor::map(f) with template <std::invocable<float> F>, flat fast path or stride-aware map_rec. attention(qkv, C) in gpt2: per head q.k/sqrt(64) for s <= t (causal mask = loop bound), softmax over the prefix, weighted v into the head's columns. MLP(x, fc_w, fc_b, proj_w, proj_b) = linear -> gelu -> linear. Tests: c_attn, attn_out, mlp_out against the dump; 9 softmax and 8 gelu unit tests; 49 passing. fetch_gpt2.ps1 without the hf CLI. Lessons: access control is per class (members don't need friend); templates must be defined where used; overload sets can't be template arguments (wrap in a lambda); if constexpr is compile-time only; EXPECT_EQ is a statement; ASSERT only returns from the current function; max abs error, not mean signed error; h.0 is layer 0, not head 0; MLP = FFN; causal rows never change -> KV cache; watch copy-paste leftovers. Full session notes in the knightec vault.
Next: commit ops/CMakeLists.txt and tests/ops_test.cpp (untracked!); block() with both residuals against h.0.out; forward over 12 blocks + ln_f; logits = x . wte^T against logits; TEST_F fixture for the reference tests.

Future work (after generate() + CLI, before or alongside HIP): sampling in generate() - temperature, top-k, top-p, repetition penalty (greedy stays the deterministic mode for tests; GPT-2 small loops under greedy, e.g. "Johan: Hello, I'm Johan." repeated, matching HF exactly). Multithreading on CPU - OpenMP parallel for over matmul output rows (i, or j for the logits), attention heads, LayerNorm/MLP rows; expect ~4-8x on 8 cores, memory-bound at small T. Release builds need -DCMAKE_CXX_FLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0" until the GCC 16 ICE is sorted (vault note).

11.12.2026 - CPU inference complete. block() (ln_1 -> c_attn -> attention -> c_proj, residual; ln_2 -> MLP, residual), forward() over 12 blocks + ln_f, logits = x . wte^T via transpose() (view: shape and strides swapped) and a three-path matmul: contiguous i-k-j, b contiguous-transposed i-j-k dot products (no 150 MB copy of wte), strided fallback. Logits match PyTorch with relative error < 1e-5 and the same greedy token (argmax in ops). Tokenizer module (GPT2Tokenizer): bytes_to_unicode tables, vocab scatter + hole check, merges ranks, decode, encode with a hand-written GPT-2 pre-tokenizer + BPE; 12 tests match tiktoken exactly. Greedy generation matches HF generate() ("Hello, my name is John. I'm a writer, and I'm"); dump_reference.py now removes its hooks before generate(). Release build hits a GCC 16 ICE (fortified memcpy/snprintf in modules) -> -DCMAKE_CXX_FLAGS="-U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0"; 18.7 s vs 92 s Debug. Throwaway demo/ (crispy_demo): chat CLI with KV cache + sampling, ~13 tok/s single core. Lessons: transpose swaps shape AND strides; spans only along stride-1 dims; loop order follows layout; hidden friends need ADL on their class; vector{1, size_t} is one element; numeric_limits<float>::min() is the smallest positive; plain char is signed; relative tolerance for deep outputs; byte-level BPE (256 + 50000 merges + EOT = 50257); greedy degenerates, sampling fixes it. Full session notes in the knightec vault.
Next (14.12 plan): KVCache in gpt2 (preallocated [n_ctx, n_embd] k/v per layer + pos; forward(tokens, W, C, cache) for prefill and decode; test against uncached forward rows), sampling module (temperature, top-k, top-p, repetition penalty, RNG passed in), inference/ generate() with EOT/n_ctx stops and a streaming callback, apps/crispy CLI, then delete demo/. Commit ops/CMakeLists.txt (still untracked).

15.12.2026 - CPU benchmarks with apps/bench (crispy_bench --ctx N --decode 32): prefill N synthetic tokens, then 32 greedy decode steps at context ~N. RelWithDebInfo (-O2 -g, fortify off, frame pointers), single thread, WSL. Model loading not timed. Derived columns: prefill ms/tok = 1000 / prefill tok/s; "over ctx 1" = attention cost on top of the weights-only floor; prefill speedup = decode ms/tok / prefill ms/tok; total = prefill + decode time.

Baseline:

| ctx | prefill tokens | prefill time (s) | prefill tok/s | prefill ms/tok | decode tokens | decode time (s) | decode ms/tok | decode tok/s | decode ms/tok over ctx 1 | decode over ctx 1 (%) | prefill speedup per token vs decode | total timed (s) |
|----:|---------------:|-----------------:|--------------:|---------------:|--------------:|----------------:|--------------:|-------------:|-------------------------:|----------------------:|------------------------------------:|----------------:|
|   1 |              1 |            0.097 |          10.4 |           96.2 |            32 |           2.852 |          89.1 |         11.2 |                     +0.0 |                   +0% |                               0.93x |           2.949 |
| 200 |            200 |            7.580 |          26.4 |           37.9 |            32 |           2.901 |          90.6 |         11.0 |                     +1.5 |                   +2% |                               2.39x |          10.481 |
| 500 |            500 |           22.989 |          21.7 |           46.0 |            32 |           3.639 |         113.7 |          8.8 |                    +24.6 |                  +28% |                               2.47x |          26.628 |
| 900 |            900 |           53.185 |          16.9 |           59.1 |            32 |           4.633 |         144.8 |          6.9 |                    +55.7 |                  +63% |                               2.45x |          57.818 |
| 992 |            992 |           59.253 |          16.7 |           59.7 |            32 |           5.070 |         158.4 |          6.3 |                    +69.3 |                  +78% |                               2.65x |          64.323 |

After `inline` on Tensor::operator() and `#pragma omp simd` in tensor.cpp only (plain simd on the matmul axpy loop mult_float_span, reduction in span_dot_product; -fopenmp-simd on crispy_tensor and crispy_gpt2). The logits and q.k loops in gpt2.cpp's cached forward still have no pragma, so they are still serial reductions. Both changes in one run, so their shares are not separated:

|   1 |              1 |            0.082 |          12.2 |           82.0 |            32 |           2.216 |          69.2 |         14.4 |                     +0.0 |                   +0% |                               0.84x |           2.298 |
| 200 |            200 |            3.316 |          60.3 |           16.6 |            32 |           2.296 |          71.8 |         13.9 |                     +2.6 |                   +4% |                               4.33x |           5.612 |
| 500 |            500 |            9.326 |          53.6 |           18.7 |            32 |           2.652 |          82.9 |         12.1 |                    +13.7 |                  +20% |                               4.45x |          11.978 |
| 900 |            900 |           20.783 |          43.3 |           23.1 |            32 |           3.212 |         100.4 |         10.0 |                    +31.2 |                  +45% |                               4.35x |          23.995 |
| 992 |            992 |           24.630 |          40.3 |           24.8 |            32 |           3.111 |          97.2 |         10.3 |                    +28.0 |                  +40% |                               3.91x |          27.741 |

After also fixing gpt2.cpp's cached forward: `#pragma omp simd reduction` on the logits dot loop; the q.k loop reads contiguous spans (q row span hoisted out of the s loop, k via get_row_span(s).subspan(h*D, D)) with a simd reduction; the pragma on the strided v loop removed again (SSE has no gather, so it only got slower; an intermediate run with it in place and without the logits pragma was no faster and is left out):

| ctx | prefill tokens | prefill time (s) | prefill tok/s | prefill ms/tok | decode tokens | decode time (s) | decode ms/tok | decode tok/s | decode ms/tok over ctx 1 | decode over ctx 1 (%) | prefill speedup per token vs decode | total timed (s) |
|----:|---------------:|-----------------:|--------------:|---------------:|--------------:|----------------:|--------------:|-------------:|-------------------------:|----------------------:|------------------------------------:|----------------:|
|   1 |              1 |            0.055 |          18.3 |           54.6 |            32 |           1.814 |          56.7 |         17.6 |                     +0.0 |                   +0% |                               1.04x |           1.869 |
| 200 |            200 |            3.626 |          55.1 |           18.1 |            32 |           1.840 |          57.5 |         17.4 |                     +0.8 |                   +1% |                               3.17x |           5.466 |
| 500 |            500 |           10.415 |          48.0 |           20.8 |            32 |           2.319 |          72.5 |         13.8 |                    +15.8 |                  +28% |                               3.48x |          12.734 |
| 900 |            900 |           20.375 |          44.2 |           22.6 |            32 |           2.332 |          72.9 |         13.7 |                    +16.2 |                  +29% |                               3.22x |          22.707 |
| 992 |            992 |           24.497 |          40.5 |           24.7 |            32 |           2.361 |          73.8 |         13.6 |                    +17.1 |                  +30% |                               2.99x |          26.858 |

After the v loop reorder (s outer, d inner, 64 local sums, #pragma omp simd over a contiguous 64-float v_row span). Median of 3 runs. The first version used embedding_dim instead of head_embedding_dim in the subspan and failed 3 tests; these numbers are from the fixed code:

| ctx | prefill tokens | prefill time (s) | prefill tok/s | prefill ms/tok | decode tokens | decode time (s) | decode ms/tok | decode tok/s | decode ms/tok over ctx 1 | decode over ctx 1 (%) | prefill speedup per token vs decode | total timed (s) |
|----:|---------------:|-----------------:|--------------:|---------------:|--------------:|----------------:|--------------:|-------------:|-------------------------:|----------------------:|------------------------------------:|----------------:|
|   1 |              1 |            0.046 |          21.8 |           45.9 |            32 |           1.465 |          45.8 |         21.8 |                     +0.0 |                   +0% |                               1.00x |           1.511 |
| 200 |            200 |            3.137 |          63.8 |           15.7 |            32 |           1.553 |          48.5 |         20.6 |                     +2.7 |                   +6% |                               3.09x |           4.690 |
| 500 |            500 |            8.508 |          58.8 |           17.0 |            32 |           1.756 |          54.9 |         18.2 |                     +9.1 |                  +20% |                               3.23x |          10.264 |
| 900 |            900 |           17.792 |          50.6 |           19.8 |            32 |           2.084 |          65.1 |         15.4 |                    +19.3 |                  +42% |                               3.29x |          19.876 |
| 992 |            992 |           20.182 |          49.2 |           20.3 |            32 |           2.248 |          70.2 |         14.2 |                    +24.4 |                  +53% |                               3.45x |          22.430 |

After -march=native (tigerlake: AVX2, FMA, AVX-512 at 256-bit width) plus v_acc allocated once and zeroed with std::ranges::fill. Median of 3 runs:

| ctx | prefill tokens | prefill time (s) | prefill tok/s | prefill ms/tok | decode tokens | decode time (s) | decode ms/tok | decode tok/s | decode ms/tok over ctx 1 | decode over ctx 1 (%) | prefill speedup per token vs decode | total timed (s) |
|----:|---------------:|-----------------:|--------------:|---------------:|--------------:|----------------:|--------------:|-------------:|-------------------------:|----------------------:|------------------------------------:|----------------:|
|   1 |              1 |            0.041 |          24.6 |           40.7 |            32 |           1.362 |          42.6 |         23.5 |                     +0.0 |                   +0% |                               1.05x |           1.403 |
| 200 |            200 |            2.979 |          67.1 |           14.9 |            32 |           1.562 |          48.8 |         20.5 |                     +6.2 |                  +15% |                               3.28x |           4.541 |
| 500 |            500 |            8.623 |          58.0 |           17.2 |            32 |           1.821 |          56.9 |         17.6 |                    +14.3 |                  +34% |                               3.30x |          10.444 |
| 900 |            900 |           17.200 |          52.3 |           19.1 |            32 |           1.930 |          60.3 |         16.6 |                    +17.7 |                  +42% |                               3.16x |          19.130 |
| 992 |            992 |           19.473 |          50.9 |           19.6 |            32 |           2.119 |          66.2 |         15.1 |                    +23.6 |                  +55% |                               3.37x |          21.592 |

| measure | baseline | inline + tensor simd | + gpt2 fixes | + v reorder | + march=native | total speedup |
|---|---:|---:|---:|---:|---:|---:|
| decode ms/tok, ctx 1 | 89.1 | 69.2 | 56.7 | 45.8 | 42.6 | 2.09x |
| decode ms/tok, ctx 992 | 158.4 | 97.2 | 73.8 | 70.2 | 66.2 | 2.39x |
| attention cost at ctx 992 (decode ms/tok over ctx 1) | +69.3 | +28.0 | +17.1 | +24.4 | +23.6 | 2.9x less |
| prefill time, ctx 992 (s) | 59.3 | 24.6 | 24.5 | 20.2 | 19.5 | 3.05x |

```mermaid
xychart-beta
    title "Decode ms per token vs context (lower is better); lines: baseline, inline + tensor simd, + gpt2 fixes, + v reorder, + march=native"
    x-axis "context (tokens, uneven spacing)" ["1", "200", "500", "900", "992"]
    y-axis "ms / token" 0 --> 180
    line [89.1, 90.6, 113.7, 144.8, 158.4]
    line [69.2, 71.8, 82.9, 100.4, 97.2]
    line [56.7, 57.5, 72.5, 72.9, 73.8]
    line [45.8, 48.5, 54.9, 65.1, 70.2]
    line [42.6, 48.8, 56.9, 60.3, 66.2]
```

```mermaid
xychart-beta
    title "Prefill tokens per second vs prompt length (higher is better); lines: baseline, inline + tensor simd, + gpt2 fixes, + v reorder, + march=native"
    x-axis "prompt length (tokens, uneven spacing)" ["1", "200", "500", "900", "992"]
    y-axis "tokens / s" 0 --> 70
    line [10.4, 26.4, 21.7, 16.9, 16.7]
    line [12.2, 60.3, 53.6, 43.3, 40.3]
    line [18.3, 55.1, 48.0, 44.2, 40.5]
    line [21.8, 63.8, 58.8, 50.6, 49.2]
    line [24.6, 67.1, 58.0, 52.3, 50.9]
```

Profiles (perf, ctx 1 and ctx 992): at ctx 1 the hot spots were matmul (40% self) and the logits loop inlined into forward (37%). Annotated: the logits loop did mulps but four serial addss per 4 floats (in-order float reduction, a dependency chain); matmul's axpy loop was fully scalar (movss/mulss/addss/movss): -O2's very-cheap vectorizer won't add the runtime alias check between out_row and b_row. Everything SSE (xmm, 4 floats) because of -march=x86-64. At ctx 992, Tensor::operator() showed up as its own 10.5%: member functions defined in a class body inside a named module are NOT implicitly inline, so every cache.k/v(s, col) was a real call. Attention did ~10x fewer multiply-adds than matmul in prefill but took the same time. Baseline reading: decode = ~89 ms weight work + attention that grows with context (+69 ms at 992, 44% of the step), and prefill only beat decode by 2.4x per token. ctx 992 decoding faster than ctx 900 in the second run is noise: repeat runs and take the median before comparing small differences.
Reading the third run: the logits pragma took ctx 1 decode from ~69-75 to 56.7 ms; spans in q.k cut attention at 992 from +28 to +17 ms; prefill is unchanged (24.5 s) because it is matmul-bound and matmul was not touched. Decode is flat from 500 to 992 (72.5 / 72.9 / 73.8) after a jump from 200: either noise or the k/v caches outgrowing the CPU cache (~1.5 MB per layer each at 500 rows); unconfirmed, repeat runs first. Single runs vary by 5-10% (one run had ctx 1 slower than ctx 200), so a --repeat N option with median and spread in crispy_bench would make small changes measurable.
v reorder: prefill at ctx 992 24.5 to 20.2 s. -march=native: small gain (19.5 s, decode at ctx 1 42.6 ms), within noise. One GCC 16 ICE (segfault) compiling the std module with -march=native; a rebuild succeeded, so it is intermittent. All 80 tests pass with FMA.
Next: OpenMP threads (logits over v first), then matmul.
