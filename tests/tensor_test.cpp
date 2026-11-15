//
// Created by edinj on 2026-11-15.
//
#include <gtest/gtest.h> // #include must come BEFORE import std (GCC is picky about the order)
import std;
import safetensors;
import tensor;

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