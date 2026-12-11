//
// Created by Edin at 2026-12-10.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import tensor;
import ops;

TEST(Softmax, EqualInputsAreUniform) {
    std::vector<float> x{0, 0};
    softmax(x);
    EXPECT_FLOAT_EQ(x[0], 0.5f);
    EXPECT_FLOAT_EQ(x[1], 0.5f);
}

TEST(Softmax, SumsToOneAndKeepsOrder) {
    std::vector<float> x{1, 2, 3};
    softmax(x);
    EXPECT_NEAR(x[0] + x[1] + x[2], 1.0f, 1e-6f);
    EXPECT_LT(x[0], x[1]);
    EXPECT_LT(x[1], x[2]);
}

TEST(Softmax, MatchesHandComputed) {
    // e^0 / (e^0 + e^1), e^1 / (e^0 + e^1)
    std::vector<float> x{0, 1};
    softmax(x);
    const float e = std::exp(1.0f);
    EXPECT_NEAR(x[0], 1.0f / (1.0f + e), 1e-6f);
    EXPECT_NEAR(x[1], e / (1.0f + e), 1e-6f);
}

TEST(Softmax, LargeInputsDoNotOverflow) {
    // without the max subtraction: exp(1000) = inf, inf / inf = NaN
    std::vector<float> x{1000, 1000};
    softmax(x);
    EXPECT_FLOAT_EQ(x[0], 0.5f);
    EXPECT_FLOAT_EQ(x[1], 0.5f);
}

TEST(Softmax, ShiftInvariant) {
    std::vector<float> a{1, 2, 3};
    std::vector<float> b{101, 102, 103};
    softmax(a);
    softmax(b);
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], b[i], 1e-6f);
    }
}

TEST(Softmax, NegativeInfinityGivesZero) {
    std::vector<float> x{-std::numeric_limits<float>::infinity(), 0};
    softmax(x);
    EXPECT_FLOAT_EQ(x[0], 0.0f);
    EXPECT_FLOAT_EQ(x[1], 1.0f);
}

TEST(Softmax, SingleElementIsOne) {
    std::vector<float> x{42};
    softmax(x);
    EXPECT_FLOAT_EQ(x[0], 1.0f);
}

TEST(Softmax, EmptyIsNoOp) {
    std::vector<float> x;
    EXPECT_NO_THROW(softmax(x));
}

TEST(Softmax, OnlyTouchesTheSpan) {
    // attention passes a prefix: entries past it must stay untouched
    std::vector<float> x{0, 0, 7};
    softmax(std::span{x}.first(2));
    EXPECT_FLOAT_EQ(x[0], 0.5f);
    EXPECT_FLOAT_EQ(x[1], 0.5f);
    EXPECT_FLOAT_EQ(x[2], 7.0f);
}

// reference values: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
TEST(Gelu, ZeroIsZero) {
    EXPECT_FLOAT_EQ(gelu(0.0f), 0.0f);
}

TEST(Gelu, MatchesReferenceValues) {
    EXPECT_NEAR(gelu(1.0f), 0.8411920f, 1e-6f);
    EXPECT_NEAR(gelu(-1.0f), -0.1588080f, 1e-6f);
    EXPECT_NEAR(gelu(0.5f), 0.3457140f, 1e-6f);
    EXPECT_NEAR(gelu(-0.5f), -0.1542860f, 1e-6f);
    EXPECT_NEAR(gelu(2.0f), 1.9545977f, 1e-6f);
    EXPECT_NEAR(gelu(-3.0f), -0.0036374f, 1e-6f);
}

TEST(Gelu, LargePositivePassesThrough) {
    EXPECT_NEAR(gelu(10.0f), 10.0f, 1e-5f);
}

TEST(Gelu, LargeNegativeGoesToZero) {
    EXPECT_NEAR(gelu(-10.0f), 0.0f, 1e-5f);
}

TEST(Gelu, TensorKeepsShape) {
    const Tensor x{std::vector<std::size_t>{2, 3}, 1.0f};
    EXPECT_EQ(gelu(x).shape(), (std::vector<std::size_t>{2, 3}));
}

TEST(Gelu, TensorAppliesElementwise1D) {
    const Tensor x{std::vector<std::size_t>{3}, std::vector<float>{-1, 0, 1}};
    const auto out = gelu(x);
    EXPECT_FLOAT_EQ(out(0), gelu(-1.0f));
    EXPECT_FLOAT_EQ(out(1), gelu(0.0f));
    EXPECT_FLOAT_EQ(out(2), gelu(1.0f));
}

TEST(Gelu, TensorAppliesElementwise2D) {
    const Tensor x{std::vector<std::size_t>{2, 3},
                   std::vector<float>{-3, -1, 0, 0.5f, 1, 2}};
    const auto out = gelu(x);
    for (std::size_t t = 0; t < 2; ++t) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_FLOAT_EQ(out(t, c), gelu(x(t, c)));
        }
    }
}

TEST(Gelu, TensorDoesNotModifyInput) {
    const Tensor x{std::vector<std::size_t>{2}, std::vector<float>{-1, 1}};
    const auto out = gelu(x);
    EXPECT_FLOAT_EQ(x(0), -1.0f);
    EXPECT_FLOAT_EQ(x(1), 1.0f);
}
