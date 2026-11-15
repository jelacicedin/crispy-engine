//
// Created by edinj on 2026-11-08.
//
export module tensor;
import std;

export enum class DType : std::uint8_t {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
};

// Bytes per element
export constexpr std::size_t size_of(const DType t) {
    switch (t) {
    case DType::F64:
    case DType::I64:
        return 8;
    case DType::F32:
    case DType::I32:
        return 4;
    case DType::F16:
    case DType::BF16:
    case DType::I16:
        return 2;
    case DType::I8:
    case DType::U8:
    case DType::Bool:
        return 1;
    }
    std::unreachable();
}

export struct TensorView {
    DType dtype;
    std::vector<std::size_t> shape;
    std::span<const std::byte> data; // points into tensor_container_
};

export std::size_t
numel(const std::vector<std::size_t> &shape) // {2,3,4} -> 24, {} -> 1
{
    return std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                           std::multiplies<>{});
}
export std::vector<std::size_t>
contiguous_strides(const std::vector<std::size_t> &shape) {
    auto strides = std::vector{shape};
    strides.emplace_back(1);
    strides.erase(strides.begin());
    for (int i = strides.size() - 2; i >= 0; --i) {
        strides[i] = strides[i] * strides[i + 1];
    }
    return strides;
}
// {2,3,4} -> {12,4,1}: each stride is the product of all dimensions to its
// right
//
// export class Tensor {}