//
// Checks against the PyTorch reference dump made by scripts/dump_reference.py.
// Created by Edin at 2026-12-08.
//
// TODO: move the HelloReference tests to a TEST_F fixture: load ref, model,
// config, load_gpt2 weights and tokens once in SetUpTestSuite (std::optional
// members), GTEST_SKIP in SetUp, plus a max_abs_err(ref, out) helper.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;
import ops;
import gpt2;
import tokenizer;

namespace {

// Copies a view's raw bytes into a typed vector. T must match view.dtype.
// Flat vector, row-major: element [t][c] of a {T, C} tensor sits at t * C + c.
template <typename T> std::vector<T> to_vector(const TensorView &view) {
    std::vector<T> out(view.data.size() / sizeof(T));
    std::memcpy(out.data(), view.data.data(), view.data.size());
    return out;
}

} // namespace

// Sanity check of the reference itself, before any C++ forward code exists:
// PyTorch's wte output for our tokens must be exactly the matching rows of
// wte.weight from our own model file. If this fails, the reference and the
// model don't belong together (different weights, tokens, or dump layout).
TEST(HelloReference, WteOutIsRowsOfWte) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};

    const TensorView tokens_view = ref.get_tensor("tokens");
    const TensorView wte_out_view = ref.get_tensor("wte_out");
    const TensorView wte_view = model.get_tensor("wte.weight");

    ASSERT_EQ(tokens_view.dtype, DType::I32);
    ASSERT_EQ(wte_out_view.dtype, DType::F32);

    const auto tokens = to_vector<std::int32_t>(tokens_view);
    const auto wte_out = to_vector<float>(wte_out_view); // {1, T, C}
    const auto wte = to_vector<float>(wte_view);         // {V, C}

    const std::size_t n_tokens = tokens.size();
    const std::size_t n_embd = wte_view.shape[1];
    ASSERT_EQ(wte_out_view.shape,
              (std::vector<std::size_t>{1, n_tokens, n_embd}));

    // An embedding lookup is a plain copy, so no tolerance: expect exactly 0.
    float max_abs_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        const auto token = static_cast<std::size_t>(tokens[t]);
        for (std::size_t c = 0; c < n_embd; ++c) {
            const float expected = wte_out[t * n_embd + c];
            const float actual = wte[token * n_embd + c];
            max_abs_err = std::max(max_abs_err, std::abs(expected - actual));
        }
    }
    EXPECT_EQ(max_abs_err, 0.0f);
}

TEST(HelloReference, WpeAndWteSums) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};

    // Reference part
    const TensorView ref_tokens_view = ref.get_tensor("tokens");
    const TensorView ref_embeds_view =
        ref.get_tensor("embeds_out"); // {1, 5, 768}

    // Model part
    const Tensor model_wte =
        Tensor(model.get_tensor("wte.weight")); // {50257, 768}
    const Tensor model_wpe =
        Tensor(model.get_tensor("wpe.weight")); // {1024, 768}
    const auto tokens = to_vector<std::int32_t>(ref_tokens_view);

    auto model_embeds = embedding(model_wte, model_wpe, tokens);
    const auto embeds = to_vector<float>(ref_embeds_view);

    const std::size_t n_tokens = tokens.size();
    const std::size_t n_embd = model_wte.shape()[1];

    float max_abs_err = 0.0f;
    constexpr auto EPSILON = 1e-5;
    for (std::size_t t = 0; t < n_tokens; ++t) { // From 0 to 4
        const auto token = static_cast<std::size_t>(tokens[t]);
        for (std::size_t c = 0; c < n_embd; ++c) { // From 0 to 767
            const float expected = embeds[t * n_embd + c];
            const float actual = model_embeds(t, c);
            max_abs_err = std::max(max_abs_err, std::abs(expected - actual));
        }
    }

    EXPECT_EQ(max_abs_err, 0.0f);
}
TEST(Embedding, EmptyTokensGiveEmptyTensor) {
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));

    const std::vector<std::int32_t> tokens{};
    auto embeds = embedding(wte, wpe, tokens);
    EXPECT_EQ(embeds.shape(), (std::vector<std::size_t>{0, 768}));
}

TEST(Embedding, TokenOutsideVocabThrows) {
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));

    const std::vector<std::int32_t> tokens{15496, 50257}; // vocab is 0..50256
    EXPECT_THROW(embedding(wte, wpe, tokens), std::runtime_error);
}

TEST(Embedding, NegativeTokenThrows) {
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));

    const std::vector<std::int32_t> tokens{-1};
    EXPECT_THROW(embedding(wte, wpe, tokens), std::runtime_error);
}

TEST(Embedding, FullContextFits) {
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));

    const std::vector<std::int32_t> tokens(1024, 0); // positions 0..1023
    auto embeds = embedding(wte, wpe, tokens);
    EXPECT_EQ(embeds.shape(), (std::vector<std::size_t>{1024, 768}));
}

TEST(Embedding, OverContextThrows) {
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));

    const std::vector<std::int32_t> tokens(1025, 0);
    EXPECT_THROW(embedding(wte, wpe, tokens), std::runtime_error);
}

TEST(HelloReference, LayerNormMatchesLn1) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};

    const TensorView ref_ln_view =
        ref.get_tensor("h.0.ln_1_out"); // {1, 5, 768}
    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    const auto ref_ln = to_vector<float>(ref_ln_view);

    const Tensor wte = Tensor(model.get_tensor("wte.weight"));
    const Tensor wpe = Tensor(model.get_tensor("wpe.weight"));
    const Tensor gamma = Tensor(model.get_tensor("h.0.ln_1.weight"));
    const Tensor beta = Tensor(model.get_tensor("h.0.ln_1.bias"));

    const auto embeds = embedding(wte, wpe, tokens);
    const auto ln = layer_norm(embeds, gamma, beta);

    const std::size_t n_tokens = tokens.size();
    const std::size_t n_embd = wte.shape()[1];
    ASSERT_EQ(ref_ln_view.shape,
              (std::vector<std::size_t>{1, n_tokens, n_embd}));
    ASSERT_EQ(ln.shape(), (std::vector<std::size_t>{n_tokens, n_embd}));

    float max_abs_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        for (std::size_t c = 0; c < n_embd; ++c) {
            const float expected = ref_ln[t * n_embd + c];
            max_abs_err = std::max(max_abs_err, std::abs(expected - ln(t, c)));
        }
    }
    EXPECT_LT(max_abs_err, 1e-5f) << "max abs err: " << max_abs_err;
}

TEST(LayerNorm, NormalizesRow) {
    // mean 2.5, biased var 1.25
    const Tensor x{std::vector<std::size_t>{1, 4},
                   std::vector<float>{1, 2, 3, 4}};
    const Tensor gamma{std::vector<std::size_t>{4},
                       std::vector<float>{1, 1, 1, 1}};
    const Tensor beta{std::vector<std::size_t>{4},
                      std::vector<float>{0, 0, 0, 0}};

    const auto out = layer_norm(x, gamma, beta);
    const float rstd = 1.0f / std::sqrt(1.25f + 1e-5f);
    for (std::size_t c = 0; c < 4; ++c) {
        EXPECT_NEAR(out(0, c), (static_cast<float>(c + 1) - 2.5f) * rstd,
                    1e-6f);
    }
}

TEST(LayerNorm, AppliesGammaAndBeta) {
    const Tensor x{std::vector<std::size_t>{1, 4},
                   std::vector<float>{1, 2, 3, 4}};
    const Tensor gamma{std::vector<std::size_t>{4},
                       std::vector<float>{2, 2, 2, 2}};
    const Tensor beta{std::vector<std::size_t>{4},
                      std::vector<float>{1, 1, 1, 1}};

    const auto out = layer_norm(x, gamma, beta);
    const float rstd = 1.0f / std::sqrt(1.25f + 1e-5f);
    for (std::size_t c = 0; c < 4; ++c) {
        const float norm = (static_cast<float>(c + 1) - 2.5f) * rstd;
        EXPECT_NEAR(out(0, c), norm * 2.0f + 1.0f, 1e-6f);
    }
}

TEST(LayerNorm, ConstantRowGivesBeta) {
    // var 0: epsilon keeps it finite, every value is 0 before the shift
    const Tensor x{std::vector<std::size_t>{1, 3}, std::vector<float>{7, 7, 7}};
    const Tensor gamma{std::vector<std::size_t>{3},
                       std::vector<float>{5, 5, 5}};
    const Tensor beta{std::vector<std::size_t>{3},
                      std::vector<float>{0.5f, -1, 2}};

    const auto out = layer_norm(x, gamma, beta);
    EXPECT_FLOAT_EQ(out(0, 0), 0.5f);
    EXPECT_FLOAT_EQ(out(0, 1), -1.0f);
    EXPECT_FLOAT_EQ(out(0, 2), 2.0f);
}

TEST(LayerNorm, RowsAreIndependent) {
    // second row is the first shifted by 100: same output
    const Tensor x{std::vector<std::size_t>{2, 4},
                   std::vector<float>{1, 2, 3, 4, 101, 102, 103, 104}};
    const Tensor gamma{std::vector<std::size_t>{4},
                       std::vector<float>{1, 1, 1, 1}};
    const Tensor beta{std::vector<std::size_t>{4},
                      std::vector<float>{0, 0, 0, 0}};

    const auto out = layer_norm(x, gamma, beta);
    for (std::size_t c = 0; c < 4; ++c) {
        EXPECT_NEAR(out(0, c), out(1, c), 1e-5f);
    }
}

TEST(LinearLayer, LinearLayerMatchesRef) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    auto C = load_gpt2_config(MODEL_CONFIG_PATH);

    const Tensor ref_attn_out =
        Tensor(ref.get_tensor("h.0.c_attn")); // {1, 5, 2304}
    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    const auto n_tokens = tokens.size();

    // Quick assertion for qkv attention dims
    ASSERT_EQ(ref_attn_out.shape(),
              (std::vector<std::size_t>{1, n_tokens, C.qkv_dim()}));

    const auto wte = Tensor(model.get_tensor("wte.weight"));
    const auto wpe = Tensor(model.get_tensor("wpe.weight"));
    const auto ln_1_w = Tensor(model.get_tensor("h.0.ln_1.weight"));
    const auto ln_1_b = Tensor(model.get_tensor("h.0.ln_1.bias"));
    const auto attn_w =
        Tensor(model.get_tensor("h.0.attn.c_attn.weight")); // [768, 2304]
    const auto attn_b =
        Tensor(model.get_tensor("h.0.attn.c_attn.bias")); // [2304]

    auto n_dim = wte.shape()[1];

    // QKV attention dims check
    ASSERT_EQ(attn_w.shape(), (std::vector{n_dim, C.qkv_dim()}));
    ASSERT_EQ(attn_b.shape(), (std::vector{C.qkv_dim()}));

    auto embeds = embedding(wte, wpe, tokens);
    auto ln = layer_norm(embeds, ln_1_w, ln_1_b);
    auto linear_out = linear(ln, attn_w, attn_b);

    // Equality checks between linear_out and ref_attn_out
    const auto ref_attn = to_vector<float>(ref.get_tensor("h.0.c_attn"));
    float max_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        for (std::size_t j = 0; j < C.qkv_dim(); ++j) {
            max_err = std::max(max_err, std::abs(ref_attn[t * C.qkv_dim() + j] -
                                                 linear_out(t, j)));
        }
    }
    EXPECT_LT(max_err, 1e-4f);
}

TEST(AttentionLayer, AttentionLayerMatchesRef) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    auto C = load_gpt2_config(MODEL_CONFIG_PATH);

    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    const auto n_tokens = tokens.size();

    // Quick assertion for qkv attention dims
    ASSERT_EQ(ref.get_tensor("h.0.attn_out").shape,
              (std::vector<std::size_t>{1, n_tokens, C.n_embd}));

    const auto wte = Tensor(model.get_tensor("wte.weight"));
    const auto wpe = Tensor(model.get_tensor("wpe.weight"));
    const auto ln_1_w = Tensor(model.get_tensor("h.0.ln_1.weight"));
    const auto ln_1_b = Tensor(model.get_tensor("h.0.ln_1.bias"));
    const auto attn_w =
        Tensor(model.get_tensor("h.0.attn.c_attn.weight")); // [768, 2304]
    const auto attn_b =
        Tensor(model.get_tensor("h.0.attn.c_attn.bias")); // [2304]
    const auto attn_proj_w = Tensor(model.get_tensor("h.0.attn.c_proj.weight"));
    const auto attn_proj_b = Tensor(model.get_tensor("h.0.attn.c_proj.bias"));

    auto embeds = embedding(wte, wpe, tokens);
    auto ln = layer_norm(embeds, ln_1_w, ln_1_b);
    auto qkv = linear(ln, attn_w, attn_b);
    auto heads = attention(qkv, C);
    auto out = linear(heads, attn_proj_w, attn_proj_b);

    // Equality checks between linear_out and ref_attn_out
    const auto ref_attn = to_vector<float>(ref.get_tensor("h.0.attn_out"));
    float max_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        for (std::size_t j = 0; j < C.n_embd; ++j) {
            max_err = std::max(
                max_err, std::abs(ref_attn[t * C.n_embd + j] - out(t, j)));
        }
    }
    EXPECT_LT(max_err, 1e-4f);
}
TEST(MLPLayer, MLPMatchesRef) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    SafeTensorsLoader model{CRISPY_DEFAULT_MODEL};
    const auto C = load_gpt2_config(MODEL_CONFIG_PATH);
    const auto W = load_gpt2_weights(model, C);
    const auto &b = W.h[0];

    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    const auto n_tokens = tokens.size();

    const auto ref_view = ref.get_tensor("h.0.mlp_out");
    ASSERT_EQ(ref_view.shape,
              (std::vector<std::size_t>{1, n_tokens, C.n_embd}));
    const auto ref_mlp = to_vector<float>(ref_view);

    // MLP input is ln_2 of the residual stream after attention
    const auto embeds = embedding(W.wte, W.wpe, tokens);
    const auto qkv =
        linear(layer_norm(embeds, b.ln_1_w, b.ln_1_b), b.attn_w, b.attn_b);
    const auto attn = linear(attention(qkv, C), b.attn_proj_w, b.attn_proj_b);
    const auto x = embeds + attn;
    const auto out = MLP(layer_norm(x, b.ln_2_w, b.ln_2_b), b.mlp_fc_w,
                         b.mlp_fc_b, b.mlp_proj_w, b.mlp_proj_b);

    float max_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        for (std::size_t j = 0; j < C.n_embd; ++j) {
            max_err = std::max(max_err,
                               std::abs(ref_mlp[t * C.n_embd + j] - out(t, j)));
        }
    }
    EXPECT_LT(max_err, 1e-4f);
}

TEST(FullForwardLogits, LogitsMatchRef) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    const auto n_tokens = tokens.size();
    const auto model = GPT2::load(GPT2_DIR);
    const auto model_logits = model.forward(tokens);
    const auto C = model.config();
    auto ref_logits_view = ref.get_tensor("logits");
    auto ref_logits = to_vector<float>(ref_logits_view);

    float max_err = 0.0f;
    for (std::size_t t = 0; t < n_tokens; ++t) {
        for (std::size_t j = 0; j < C.n_vocab; ++j) {
            max_err = std::max(max_err, std::abs(ref_logits[t * C.n_vocab + j] -
                                                 model_logits(t, j)));
        }
    }

    float max_abs_ref = 0;
    for (std::size_t i = 0; i < ref_logits.size(); ++i) {
        max_abs_ref = std::max(max_abs_ref, std::abs(ref_logits[i]));
    }

    auto relative_tolerance = max_err / max_abs_ref;
    EXPECT_LT(relative_tolerance, 1e-5f);

    // Greedy decoding test
    auto ref_next_token = argmax(
        std::span(ref_logits).subspan((n_tokens - 1) * C.n_vocab, C.n_vocab));
    auto model_next_token = argmax(model_logits.get_row_span(n_tokens - 1));
    EXPECT_EQ(ref_next_token, model_next_token);
}
TEST(Generation, GreedyMatchesRef) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    const auto model = GPT2::load(GPT2_DIR);
    const auto C = model.config();
    const GPT2Tokenizer tok{VOCAB_PATH, MERGES_PATH, C.n_vocab};

    // prompt + 10 greedy tokens from HF generate(do_sample=False)
    const auto expected = to_vector<std::int32_t>(ref.get_tensor("generated"));
    auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    ASSERT_LT(tokens.size(), expected.size());

    // Greedy loop: full forward each step, argmax of the last row, append
    while (tokens.size() < expected.size()) {
        const auto logits = model.forward(tokens);
        tokens.push_back(argmax(logits.get_row_span(tokens.size() - 1)));
    }

    std::printf(std::format("Got: {} and expected: {}", tok.decode(tokens),
                            tok.decode(expected))
                    .c_str());

    EXPECT_EQ(tokens, expected) << "  got:      " << tok.decode(tokens)
                                << "\n  expected: " << tok.decode(expected);
}

TEST(Generation, KVCacheGreedy) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    const auto model = GPT2::load(GPT2_DIR);
    const auto C = model.config();
    const GPT2Tokenizer tok{VOCAB_PATH, MERGES_PATH, C.n_vocab};
    KVCache cache = KVCache(model.config());
    // prompt + 10 greedy tokens from HF generate(do_sample=False)
    auto tokens_slow =
        std::vector<std::int32_t>{15496, 11,  616,  1438, 318, 1757, 13,  314,
                                  1101,  257, 6260, 11,   290, 314,  1101};
    auto tokens_cache = to_vector<std::int32_t>(ref.get_tensor("tokens"));
    std::size_t num_gen_tokens = tokens_slow.size();

    // Greedy loop: full forward each step, argmax of the last row, append

    auto logits_cache = model.forward(tokens_cache, cache); // Prefill
    while (tokens_cache.size() < num_gen_tokens) {
        tokens_cache.push_back(argmax(logits_cache.get_row_span(0)));
        logits_cache =
            model.forward(std::span{tokens_cache}.last(1), cache); // decode
    }

    std::printf(std::format("Got:[ {} ] and expected:[ {} ]",
                            tok.decode(tokens_cache), tok.decode(tokens_slow))
                    .c_str());

    EXPECT_EQ(tokens_cache, tokens_slow)
        << "  got:      " << tok.decode(tokens_cache)
        << "\n  expected: " << tok.decode(tokens_slow);
}

// Prefill through the cache must give the same logits as the last row of the
// uncached forward. Stricter than comparing argmax tokens.
TEST(Generation, PrefillMatchesUncached) {
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader ref{HELLO_REFERENCE_SAFETENSORS};
    const auto model = GPT2::load(GPT2_DIR);
    const auto C = model.config();
    KVCache cache{C};
    const auto tokens = to_vector<std::int32_t>(ref.get_tensor("tokens"));

    const auto fast_t = model.forward(tokens, cache); // [1, n_vocab]
    ASSERT_EQ(fast_t.shape(), (std::vector<std::size_t>{1, C.n_vocab}));
    EXPECT_EQ(cache.pos, tokens.size());

    const auto slow_t = model.forward(tokens); // [T, n_vocab]
    const auto fast = fast_t.get_row_span(0);
    const auto slow = slow_t.get_row_span(tokens.size() - 1);
    float max_err = 0.0f, max_abs = 0.0f;
    for (std::size_t v = 0; v < C.n_vocab; ++v) {
        max_err = std::max(max_err, std::abs(fast[v] - slow[v]));
        max_abs = std::max(max_abs, std::abs(slow[v]));
    }
    EXPECT_LT(max_err / max_abs, 1e-5f);
}
