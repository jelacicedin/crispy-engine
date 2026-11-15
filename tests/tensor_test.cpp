//
// Created by edinj on 2026-11-15.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;

constexpr float EPSILON = 1e-6;

TEST(TensorShapeTest, NumElCountsCorrectly) {
    std::vector<std::size_t> shape{2, 3, 4};
    EXPECT_EQ(numel(shape), 24);

    shape = {};
    EXPECT_EQ(numel(shape), 1);

    shape = {5};
    EXPECT_EQ(numel(shape), 5);
}

TEST(TensorShapeTest, ContiguousStridesWorksCorrectly) {
    std::vector<std::size_t> shape{2, 3, 4};
    EXPECT_EQ(contiguous_strides(shape), (std::vector<std::size_t>{12, 4, 1}));

    shape = {5};
    EXPECT_EQ(contiguous_strides(shape), (std::vector<std::size_t>{1}));
    shape = {};
    EXPECT_EQ(contiguous_strides(shape), (std::vector<std::size_t>{}));
}

TEST(TensorTest, ZeroAllocation) {
    std::vector<std::size_t> shape{2, 3};
    auto zeros = Tensor::zeros(shape);
    EXPECT_EQ(zeros.shape(), (std::vector<std::size_t>{2, 3}));
    shape = {2, 3, 4, 5};
    zeros = Tensor::zeros(shape);
    EXPECT_EQ(zeros.shape(), (std::vector<std::size_t>{2, 3, 4, 5}));
    shape = {};
    zeros = Tensor::zeros(shape);
    EXPECT_EQ(zeros.shape(), (std::vector<std::size_t>{}));
}

TEST(TensorTest, ElementModification) {
    const std::vector<std::size_t> shape{2, 3};
    auto zeros = Tensor::zeros(shape);
    zeros(1, 2) = 5;
    EXPECT_NEAR(zeros(1, 2), 5.0, EPSILON);
}

TEST(TensorTest, TensorPrinting) {
    const std::vector<std::size_t> shape{2, 3};
    auto zeros = Tensor::zeros(shape);
    zeros(1, 2) = 5;

    const auto actual_print = zeros.pretty_print();
    constexpr auto expected_print =
        "[[0.0000, 0.0000, 0.0000],\n [0.0000, 0.0000, 5.0000]]";
    EXPECT_EQ(actual_print, expected_print);
}

TEST(Tensor, FromTensorView) {
    constexpr std::array<float, 6> values{0, 1, 2, 3, 4, 5};
    const TensorView view{
        .dtype = DType::F32,
        .shape = {2, 3},
        .data = std::as_bytes(std::span{values}),
    };

    Tensor t{view};

    EXPECT_EQ(t.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_NEAR(t(0, 0), 0.0f, EPSILON);
    EXPECT_NEAR(t(0, 2), 2.0f, EPSILON);
    EXPECT_NEAR(t(1, 0), 3.0f,
                EPSILON); // row 1 starts at flat index 3: checks the strides
    EXPECT_NEAR(t(1, 2), 5.0f, EPSILON);
}

TEST(Tensor, FromTensorViewRejectsWrongDtype) {
    constexpr std::array<float, 6> values{};
    const TensorView view{.dtype = DType::F16,
                          .shape = {2, 3},
                          .data = std::as_bytes(std::span{values})};
    EXPECT_THROW(Tensor{view}, std::invalid_argument);
}

TEST(Tensor, FromTensorViewRejectsSizeMismatch) {
    constexpr std::array<float, 4> values{}; // 4 floats, but the shape says 6
    const TensorView view{.dtype = DType::F32,
                          .shape = {2, 3},
                          .data = std::as_bytes(std::span{values})};
    EXPECT_THROW(Tensor{view}, std::invalid_argument);
}