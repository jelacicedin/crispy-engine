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
