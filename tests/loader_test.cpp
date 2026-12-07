//
// Created by edinj on 2026-11-15.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;
import gpt2;

TEST(SafeTensorsLoader, WteHasExpectedShape) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    auto wte = loader.getTensor("wte.weight");
    EXPECT_EQ(wte.dtype, DType::F32);
    EXPECT_EQ(wte.shape, (std::vector<std::size_t>{50257, 768}));
    EXPECT_EQ(wte.data.size(), 50257 * 768 * size_of(DType::F32));
}

TEST(SafeTensorsLoader, MissingTensorThrows) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    EXPECT_THROW(loader.getTensor("does.not.exist"), std::runtime_error);
}

TEST(SafeTensorsLoader, MissingShapeThrows) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    EXPECT_THROW(loader.getTensor("does.not.exist"), std::runtime_error);
}

TEST(SafeTensorsLoader, Gpt2HasExpectedShape) {
    SafeTensorsLoader loader{CRISPY_DEFAULT_MODEL};
    auto w = load_gpt2(loader);

    EXPECT_EQ(w.h.size(), 12);
    EXPECT_EQ(w.wte.shape, (std::vector<std::size_t>{50257, 768}));
    EXPECT_EQ(w.wpe.shape, (std::vector<std::size_t>{1024, 768}));
    EXPECT_EQ(w.h[0].attn_w.shape,
              (std::vector<std::size_t>{768, 2304})); // fused QKV
    EXPECT_EQ(w.h[11].mlp_proj_w.shape, (std::vector<std::size_t>{3072, 768}));
    EXPECT_EQ(w.ln_f_w.shape, (std::vector<std::size_t>{768}));
}

TEST(SafeTensorsLoader, HelloReferenceDumpHasExpectedShapes) {
    // Check first that the reference even exists
    if (!std::filesystem::exists(HELLO_REFERENCE_SAFETENSORS))
        GTEST_SKIP() << "run scripts/dump_reference.py first";

    SafeTensorsLoader loader{HELLO_REFERENCE_SAFETENSORS};

    TensorView tokens = loader.getTensor("tokens");
    std::size_t n_tokens =
        tokens.shape[0]; // 5 for what should be "Hello, my name is"

    EXPECT_EQ(loader.getTensor("logits").shape,
              (std::vector<size_t>{1, n_tokens, 50257}));
    for (int i = 0; i < 12; ++i) {
        EXPECT_EQ(loader.getTensor(std::format("h.{}.out", i)).shape,
                  (std::vector<size_t>{1, 5, 768}));
    }
}