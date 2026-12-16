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

    static void add_rec(const Tensor &a, const Tensor &b, Tensor &out,
                        const std::size_t dim, const std::size_t off_a,
                        std::size_t off_b, const std::size_t off_out) {
        if (dim == a.shape_.size()) { // all indices fixed: one element
            out.storage_->data[off_out] =
                a.storage_->data[off_a] + b.storage_->data[off_b];
            return;
        }
        for (std::size_t i = 0; i < a.shape_[dim]; ++i) {
            add_rec(a, b, out, dim + 1, off_a + i * a.strides_[dim],
                    off_b + i * b.strides_[dim],
                    off_out + i * out.strides_[dim]);
        }
    }

    static void sub_rec(const Tensor &a, const Tensor &b, Tensor &out,
                        const std::size_t dim, const std::size_t off_a,
                        std::size_t off_b, const std::size_t off_out) {
        if (dim == a.shape_.size()) { // all indices fixed: one element
            out.storage_->data[off_out] =
                a.storage_->data[off_a] - b.storage_->data[off_b];
            return;
        }
        for (std::size_t i = 0; i < a.shape_[dim]; ++i) {
            sub_rec(a, b, out, dim + 1, off_a + i * a.strides_[dim],
                    off_b + i * b.strides_[dim],
                    off_out + i * out.strides_[dim]);
        }
    }
    template <std::invocable<float> F>
    static void map_rec(const Tensor &x, Tensor &out, const F &f,
                        const std::size_t dim, const std::size_t off_x,
                        const std::size_t off_out) {
        if (dim == x.shape_.size()) { // all indices fixed: one element
            out.storage_->data[off_out] = f(x.storage_->data[off_x]);
            return;
        }
        for (std::size_t i = 0; i < x.shape_[dim]; ++i) {
            map_rec(x, out, f, dim + 1, off_x + i * x.strides_[dim],
                    off_out + i * out.strides_[dim]);
        }
    }

    float sum_rec(const std::size_t dim, const std::size_t offset) const {
        if (dim == shape_.size()) {
            return storage_->data[offset];
        }
        float total = 0.0f;
        for (std::size_t i = 0; i < shape_[dim]; ++i) {
            total += sum_rec(dim + 1, offset + i * strides_[dim]);
        }
        return total;
    }

    bool is_contiguous() const {
        if (this->strides_ == contiguous_strides(this->shape())) {
            return true;
        }
        return false;
    }

    bool is_contiguous_transposed() const {
        if (this->strides_ ==
            std::vector{static_cast<std::size_t>(1), this->shape_[0]}) {
            return true;
        }
        return false;
    }

    // Take a float and a span and multiply the span with the float
    static void mult_float_span(const std::span<const float> input_span,
                                const std::span<float> output_span,
                                const float A) {
#pragma omp simd // SIMD vectorization hint to the compiler
        for (std::size_t k = 0; k < input_span.size(); ++k) {
            output_span[k] += A * input_span[k];
        }
    }

    inline static std::span<const float>
    get_row_span(const std::size_t row, // inlined for speed
                 const Tensor &matrix) {
        if (!matrix.is_contiguous()) {
            throw std::invalid_argument{
                std::format("Calculating row spans supported only for "
                            "contiguous matrices.")};
        }
        return {matrix.storage_->data.data() + matrix.offset_ +
                    row * matrix.strides_[0],
                matrix.shape_[1]};
    }
    inline static std::span<float> get_row_span(const std::size_t row,
                                                Tensor &matrix) {
        const auto view = get_row_span(row, std::as_const(matrix));
        return {const_cast<float *>(view.data()), view.size()};
    }
    static std::span<const float> get_column_span(const std::size_t column,
                                                  const Tensor &matrix) {
        if (!matrix.is_contiguous_transposed()) {
            throw std::invalid_argument{
                std::format("Calculating column spans supported only for "
                            "transposed contiguous matrices.")};
        }
        return {matrix.storage_->data.data() + matrix.offset_ +
                    column * matrix.strides_[1],
                matrix.shape_[0]};
    }

    static float span_dot_product(const std::span<const float> a,
                                  const std::span<const float> b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument{
                std::format("Could not get dot product of spans with sizes a: "
                            "{} and b: {}",
                            a.size(), b.size())};
        }
        float accumul = 0.0f;
#pragma omp simd reduction(                                                    \
        + : accumul) // SIMD vectorization hint to the compiler
        for (std::size_t i = 0; i < a.size(); ++i) {
            accumul += a[i] * b[i];
        }
        return accumul;
    }

public:
    explicit Tensor(const std::vector<std::size_t> &shape)
        : shape_(shape), strides_(contiguous_strides(shape)) {
        storage_ = std::make_shared<Storage>();
        storage_->data = {std::vector<float>(numel(shape), 0.0)};
    }

    explicit Tensor(const std::vector<std::size_t> &shape, const float value)
        : shape_(shape), strides_(contiguous_strides(shape)) {
        storage_ = std::make_shared<Storage>();
        storage_->data = {std::vector<float>(numel(shape), value)};
    }

    explicit Tensor(const std::vector<std::size_t> &shape,
                    std::vector<float> vals)
        : shape_(shape), strides_(contiguous_strides(shape)) {
        if (numel(shape) != vals.size()) {
            throw std::runtime_error(
                std::format("Specified vector could not be converted into "
                            "tensor of dimensions {}",
                            shape));
        }
        storage_ = std::make_shared<Storage>();
        storage_->data =
            std::move(vals); // std:reserve is unnecessary since std::move
                             // already moves the whole buffer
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

    template <std::invocable<float> F> Tensor map(F f) const {
        Tensor out(shape_);
        if (this->is_contiguous()) {
            // Simple flat walk over numel
            for (std::size_t k = 0; k < numel(shape_); ++k) {
                out.storage_->data[out.offset_ + k] =
                    f(storage_->data[offset_ + k]);
            }
        } else {
            map_rec(*this, out, f, 0, offset_, out.offset_);
        }
        return out;
    }

    // allocates numel(shape) floats
    static Tensor zeros(const std::vector<std::size_t> &shape) {
        return Tensor{shape};
    }

    const std::vector<std::size_t> &shape() const { return shape_; }

    // 2D first; generalize later
    inline float &operator()(const std::size_t i,
                             const std::size_t j) { // inlined for speed
        const auto index = i * strides_[0] + j * strides_[1] + offset_;
        return storage_->data[index];
    }

    // Const version, does copying of rvalue
    inline float operator()(const std::size_t i, const std::size_t j) const {
        const auto index = i * strides_[0] + j * strides_[1] + offset_;
        const float ret_data = storage_->data[index];
        return ret_data;
    }

    // 1D version
    inline float &operator()(const std::size_t i) {
        const auto index = i * strides_[0] + offset_;
        return storage_->data[index];
    }
    // Const version, does copying of rvalue
    inline float operator()(const std::size_t i) const {
        const auto index = i * strides_[0] + offset_;
        const float ret_data = storage_->data[index];
        return ret_data;
    }

    Tensor broadcast_to(const std::vector<std::size_t> &target) const {
        if (target.size() < shape_.size()) {
            throw std::invalid_argument{
                std::format("Cannot broadcast {} to {}.", shape_, target)};
        }

        const std::size_t lead = target.size() - shape_.size();
        std::vector<std::size_t> new_strides(target.size(), 0);

        for (std::size_t i = 0; i < target.size(); ++i) {
            if (i < lead)
                continue; // new leading dim: stride 0
            const std::size_t j = i - lead;
            if (shape_[j] == target[i]) {
                new_strides[i] = strides_[j];
            } else if (shape_[j] != 1) { // size 1 keeps stride 0
                throw std::invalid_argument{
                    std::format("Cannot broadcast {} to {}.", shape_, target)};
            }
        }

        Tensor out = *this; // shares storage_
        out.shape_ = target;
        out.strides_ = std::move(new_strides);
        return out;
    }

    static std::vector<std::size_t>
    broadcast_shape(const std::vector<std::size_t> &a,
                    const std::vector<std::size_t> &b) {
        const std::size_t rank = std::max(a.size(), b.size());
        std::vector<std::size_t> out(rank, 1);
        for (std::size_t i = 0; i < rank; ++i) {
            const std::size_t da =
                i + a.size() < rank ? 1 : a[i + a.size() - rank];
            const std::size_t db =
                i + b.size() < rank ? 1 : b[i + b.size() - rank];
            if (da != db && da != 1 && db != 1) {
                throw std::invalid_argument{
                    std::format("Cannot broadcast {} and {} together", a, b)};
            }
            out[i] = std::max(da, db);
        }
        return out;
    }

    // Friend operators for symmetric operations
    friend Tensor operator+(const Tensor &a, const Tensor &b) {
        if (a.shape_ == b.shape_) {
            Tensor out{a.shape_};
            if (a.is_contiguous() && b.is_contiguous()) {
                // Tensors are contiguous, use flat loop for sums
                for (std::size_t i = 0; i < numel(a.shape()); ++i) {
                    out.storage_->data[out.offset_ + i] =
                        a.storage_->data[a.offset_ + i] +
                        b.storage_->data[b.offset_ + i];
                }
            } else {
                // One or more tensors not contiguous, need to do recursion
                add_rec(a, b, out, 0, a.offset_, b.offset_, out.offset_);
            }
            return out;
        }

        try {
            const auto target = broadcast_shape(a.shape_, b.shape_);
            return a.broadcast_to(target) + b.broadcast_to(target);
        } catch (const std::exception &e) {
            throw std::invalid_argument{std::format(
                "Incompatible shapes for a + b: {} and {}. Error: {}", a.shape_,
                b.shape_, e.what())};
        }
    }

    friend Tensor operator-(const Tensor &a, const Tensor &b) {
        if (a.shape_ == b.shape_) {
            Tensor out{a.shape_};
            if (a.is_contiguous() && b.is_contiguous()) {
                // Tensors are contiguous, use flat loop for sums
                for (std::size_t i = 0; i < numel(a.shape()); ++i) {
                    out.storage_->data[out.offset_ + i] =
                        a.storage_->data[a.offset_ + i] -
                        b.storage_->data[b.offset_ + i];
                }
            } else {
                // One or more tensors not contiguous, need to do recursion
                sub_rec(a, b, out, 0, a.offset_, b.offset_, out.offset_);
            }
            return out;
        }

        try {
            const auto target = broadcast_shape(a.shape_, b.shape_);
            return a.broadcast_to(target) - b.broadcast_to(target);
        } catch (const std::exception &e) {
            throw std::invalid_argument{std::format(
                "Incompatible shapes for a - b: {} and {}. Error: {}", a.shape_,
                b.shape_, e.what())};
        }
    }

    float sum() const {
        if (is_contiguous()) {
            float total = 0.0f;
            for (std::size_t k = 0; k < numel(shape_); ++k) {
                total += storage_->data[offset_ + k];
            }
            return total;
        }
        return sum_rec(0, offset_);
    }

    // 2D x 2D Matrix multiplication
    friend Tensor matmul(const Tensor &a, const Tensor &b) {
        // Shape congruency checks
        // We have vector x matrix, matrix x matrix, matrix x vector.
        // All three must be supported.
        // We will NOT be doing any implicit transposing here.
        if (a.shape_.size() != 2 || b.shape_.size() != 2) {
            throw std::invalid_argument{
                "Objects must be two-dimensional for matrix multiplication"};
        }
        if (a.shape_[1] != b.shape_[0]) {
            throw std::invalid_argument{
                std::format("Could not multiply tensors with dims : {} and {}.",
                            a.shape_, b.shape_)};
        }
        // There are three cases
        // Either both a and b are contiguous,
        // or a is contiguous and b is contiguous transposed
        // or neither is contiguous (slowest case)

        // Matrices are congruent for multiplication, reserve data
        auto out = zeros(std::vector{a.shape_[0], b.shape_[1]});

        if (a.is_contiguous() && b.is_contiguous()) {
            // i k j multiplication by using spans
            for (std::size_t i = 0; i < a.shape_[0]; ++i) {
                for (std::size_t k = 0; k < b.shape_[0]; ++k) {
                    auto b_row_k = get_row_span(k, b);
                    const auto out_row_i = get_row_span(i, out);
                    mult_float_span(b_row_k, out_row_i, a(i, k));
                }
            }
        } else if (a.is_contiguous() && b.is_contiguous_transposed()) {
            // i j k multiplication by using spans
            for (std::size_t i = 0; i < a.shape_[0]; ++i) {
                for (std::size_t j = 0; j < b.shape_[1]; ++j) {
                    auto a_span = get_row_span(i, a);
                    auto b_span = get_column_span(j, b);
                    out(i, j) = span_dot_product(a_span, b_span);
                }
            }
        } else {
            // slow i j k multiplication
            for (std::size_t i = 0; i < a.shape_[0]; ++i) {
                for (std::size_t j = 0; j < b.shape_[1]; ++j) {
                    float sum = 0.0f;
                    for (std::size_t k = 0; k < a.shape_[1]; ++k) {
                        sum += a(i, k) * b(k, j);
                    }
                    out(i, j) = sum;
                }
            }
        }
        return out;
    }

    Tensor transpose() const {
        if (shape_.size() != 2) {
            throw std::invalid_argument{
                std::format("Transposing supported only for 2D matrices. You "
                            "passed matrix with shape {}.",
                            shape_)};
        }
        Tensor out = *this; // shares storage_
        std::swap(out.shape_[0], out.shape_[1]);
        std::swap(out.strides_[0], out.strides_[1]);
        return out;
    }

    std::span<const float> get_row_span(std::size_t i) const {
        return get_row_span(i, *this);
    }

    std::span<float> get_row_span(std::size_t i) {
        return get_row_span(i, *this);
    }

    // TODO: for large tensors this must be improved to auto-shorten
    std::string pretty_print() const {
        std::string out;
        this->print_rec(out, 0, offset_);
        std::cout << out;
        return out;
    }
};