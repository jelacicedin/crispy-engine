//
// Checks against the PyTorch reference dump made by scripts/dump_reference.py.
// Created by Edin at 2026-12-08.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;
import gpt2;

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
// TODO(you): the real Phase 1 step-one test.
//   1. Dump the embedding *sum* (wte + wpe) in dump_reference.py. The wte hook
//      above only sees the token half. Which module's output is exactly the
//      sum? (Look at GPT2Model.forward; in eval mode one module is a no-op.)
//   2. Write a compare helper returning max abs and max rel error, and decide
//      how relative error should behave when the reference value is ~0.
//   3. Compute wte + wpe in C++ and EXPECT the errors under a tolerance.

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
    auto C = load_config(GOOD_CONFIG_PATH);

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