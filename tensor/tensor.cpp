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
    for (int i = static_cast<int>(strides.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i] * strides[i + 1];
    }
    return strides;
}
// {2,3,4} -> {12,4,1}: each stride is the product of all dimensions to its
// right
//

export struct Storage {
    std::vector<float> data;
};

export class Tensor {
    std::shared_ptr<Storage> storage_;
    std::vector<std::size_t> shape_, strides_;
    std::size_t offset_ = 0;

    // Recursive printing mechanism utilizing the call stack as the stack
    void print_rec(std::string &out, std::size_t dim,
                   std::size_t offset) const {
        if (dim == shape_.size() - 1) { // innermost: actual numbers
            out += '[';
            for (std::size_t i = 0; i < shape_[dim]; ++i) {
                if (i)
                    out += ", ";
                out += std::format("{:.4f}",
                                   storage_->data[offset + i * strides_[dim]]);
            }
            out += ']';
            return;
        }
        out += '[';
        for (std::size_t i = 0; i < shape_[dim]; ++i) {
            if (i)
                out += ",\n" + std::string(dim + 1, ' '); // indent by depth
            print_rec(out, dim + 1, offset + i * strides_[dim]);
        }
        out += ']';
    }

public:
    explicit Tensor(const std::vector<std::size_t> &shape)
        : shape_(shape), strides_(contiguous_strides(shape)) {
        storage_ = std::make_shared<Storage>();
        storage_->data = {std::vector<float>(numel(shape), 0.0)};
    }

    // Constructor from TensorView
    explicit Tensor(const TensorView &view)
        : shape_{view.shape}, strides_{contiguous_strides(view.shape)} {
        // Right now we only support f32, anything else throws
        if (view.dtype != DType::F32)
            throw std::invalid_argument{"Tensor only supports F32"};
        const auto n = numel(view.shape);
        if (view.data.size() != n * sizeof(float))
            throw std::invalid_argument{
                "TensorView byte size does not match shape"};
        storage_ = std::make_shared<Storage>();
        storage_->data.resize(n);
        std::memcpy(storage_->data.data(), view.data.data(), view.data.size());
    }

    // allocates numel(shape) floats
    static Tensor zeros(const std::vector<std::size_t> &shape) {
        return Tensor{shape};
    }

    const std::vector<std::size_t> &shape() const { return shape_; }
    // 2D first; generalize later
    float &operator()(std::size_t i, std::size_t j) const {
        auto index = i * strides_[0] + j * strides_[1];
        return storage_->data[index];
    }

    // TODO: for large tensors this must be improved to auto-shorten
    std::string pretty_print() const {
        std::string out;
        this->print_rec(out, 0, offset_);
        std::cout << out;
        return out;
    }
};