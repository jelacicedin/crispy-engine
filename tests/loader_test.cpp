//
// Created by edinj on 2026-11-15.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;
import gpt2;

TEST(SafeTensorsLoader, WteHasExpectedShape) {
    auto C = load_gpt2_config(MODEL_CONFIG_PATH);
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    auto wte = loader.get_tensor("wte.weight");
    EXPECT_EQ(wte.dtype, DType::F32);
    EXPECT_EQ(wte.shape, (std::vector<std::size_t>{50257, 768}));
    EXPECT_EQ(wte.data.size(), 50257 * 768 * size_of(DType::F32));
}

TEST(SafeTensorsLoader, MissingTensorThrows) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    EXPECT_THROW(loader.get_tensor("does.not.exist"), std::runtime_error);
}

TEST(SafeTensorsLoader, MissingShapeThrows) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    EXPECT_THROW(loader.get_tensor("does.not.exist"), std::runtime_error);
}

TEST(SafeTensorsLoader, Gpt2HasExpectedShape) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    auto C = load_gpt2_config(MODEL_CONFIG_PATH);
    auto w = load_gpt2_weights(loader, C);

    EXPECT_EQ(w.h.size(), C.n_layer);
    EXPECT_EQ(w.wte.shape(), (std::vector{C.n_vocab, C.n_embd}));
    EXPECT_EQ(w.wpe.shape(), (std::vector{C.n_ctx, C.n_embd}));
    EXPECT_EQ(w.h[0].attn_w.shape(),
              (std::vector{C.n_embd, C.qkv_dim()})); // fused QKV
    EXPECT_EQ(w.h[11].mlp_proj_w.shape(), (std::vector{C.mlp_dim(), C.n_embd}));
    EXPECT_EQ(w.ln_f_w.shape(), (std::vector{C.n_embd}));
}

TEST(SafeTensorsLoader, WeightShapeMismatchThrows) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    auto C = load_gpt2_config(MODEL_CONFIG_PATH);
    C.n_embd = 384;
    EXPECT_THROW(load_gpt2_weights(loader, C), std::runtime_error);
}

TEST(SafeTensorsLoader, HelloReferenceDumpHasExpectedShapes) {
    // Check first that the reference even exists
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader loader{HELLO_REFERENCE_SAFETENSORS};

    TensorView tokens = loader.get_tensor("tokens");
    std::size_t n_tokens =
        tokens.shape[0]; // 5 for what should be "Hello, my name is"

    EXPECT_EQ(loader.get_tensor("logits").shape,
              (std::vector<size_t>{1, n_tokens, 50257}));
    for (int i = 0; i < 12; ++i) {
        EXPECT_EQ(loader.get_tensor(std::format("h.{}.out", i)).shape,
                  (std::vector<size_t>{1, 5, 768}));
    }
}

TEST(GPT2Config, GoodConfigLoadTest) {
    const GPT2Config config = load_gpt2_config(MODEL_CONFIG_PATH);
    EXPECT_EQ(config.n_vocab, 50257);
    EXPECT_EQ(config.n_ctx, 1024);
    EXPECT_EQ(config.n_head, 12);
    EXPECT_EQ(config.n_embd, 768);
    EXPECT_EQ(config.n_layer, 12);
    EXPECT_EQ(config.qkv_dim(), 2304);
    EXPECT_EQ(config.mlp_dim(), 3072);
    EXPECT_EQ(config.head_dim(), 64);
}

TEST(GPT2Config, BadConfigFloat) {
    EXPECT_THROW(load_gpt2_config(BAD_CONFIG_FLOAT_PATH), std::invalid_argument);
}

TEST(GPT2Config, MissingValueThrows) {
    EXPECT_THROW(load_gpt2_config(BAD_CONFIG_MISSING_VALUE_PATH),
                 std::invalid_argument);
}
TEST(GPT2Config, NegValueThrows) {
    EXPECT_THROW(load_gpt2_config(BAD_CONFIG_NEGATIVE_PATH), std::invalid_argument);
}
TEST(GPT2Config, StringValueThrows) {
    EXPECT_THROW(load_gpt2_config(BAD_CONFIG_STRING_PATH), std::invalid_argument);
}
TEST(GPT2Config, IndivisibleHeadDimThrows) {
    EXPECT_THROW(load_gpt2_config(BAD_CONFIG_INDIVISIBLE_PATH),
                 std::invalid_argument);
}
