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

TEST(Tensor, SumRespectsStridesAndBroadcast) {
    const Tensor t{std::vector<std::size_t>{2, 3},
                   std::vector<float>{0, 1, 2, 3, 4, 5}};
    EXPECT_FLOAT_EQ(t.sum(), 15.0f);
    EXPECT_FLOAT_EQ(t.transpose().sum(), 15.0f);

    const Tensor col{std::vector<std::size_t>{2, 1}, std::vector<float>{1, 2}};
    EXPECT_FLOAT_EQ(col.broadcast_to({2, 3}).sum(), 9.0f);
}

TEST(Tensor, BroadcastsBothDirections) {
    const Tensor row{std::vector<std::size_t>{3}, std::vector<float>{1, 2, 3}};
    const Tensor mat{std::vector<std::size_t>{2, 3},
                     std::vector<float>{10, 20, 30, 40, 50, 60}};

    const auto row_plus_mat = row + mat;
    EXPECT_EQ(row_plus_mat.shape(), (std::vector<std::size_t>{2, 3}));
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            EXPECT_FLOAT_EQ(row_plus_mat(i, j), row(j) + mat(i, j));
        }
    }

    const auto row_minus_mat = row - mat;
    EXPECT_FLOAT_EQ(row_minus_mat(1, 2), 3.0f - 60.0f);

    const Tensor col{std::vector<std::size_t>{2, 1},
                     std::vector<float>{100, 200}};
    const auto outer = col + row;
    EXPECT_EQ(outer.shape(), (std::vector<std::size_t>{2, 3}));
    EXPECT_FLOAT_EQ(outer(1, 2), 203.0f);

    const Tensor mismatch{std::vector<std::size_t>{2, 2}, 0.0f};
    EXPECT_THROW(row + mismatch, std::invalid_argument);
}