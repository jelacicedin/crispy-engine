//
// Created by edinj on 2026-11-08.
//
export module safetensors;
import json;
import std;
import errors;
import tensor;

namespace {

// "F32" -> DType::F32, using the safetensors spelling
DType parse_dtype(const std::string_view s) {
    if (s == "F32")
        return DType::F32;
    if (s == "F16")
        return DType::F16;
    if (s == "BF16")
        return DType::BF16;
    if (s == "F64")
        return DType::F64;
    if (s == "I64")
        return DType::I64;
    if (s == "I32")
        return DType::I32;
    if (s == "I16")
        return DType::I16;
    if (s == "I8")
        return DType::I8;
    if (s == "U8")
        return DType::U8;
    if (s == "BOOL")
        return DType::Bool;
    throw std::invalid_argument{"Unknown dtype: " + std::string(s)};
}

} // namespace

struct TensorInfo {
    DType dtype; // F32, F16, ...
    std::vector<std::size_t> shape;
    std::size_t begin, end; // data_offsets, relative to container_
};

export class SafeTensorsLoader {
    std::vector<std::byte> tensor_bytes_container_;
    std::filesystem::path filepath_;
    std::uint64_t header_len_ = 0;
    std::streamsize total_len_ = 0;
    std::streamsize tensors_data_len_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
    int json_indent_level_ = 2;
    bool print_header_ = false;
    bool print_diag_ = false;
    nlohmann::json header_ = __null;

public:
    explicit SafeTensorsLoader(const std::filesystem::path &filepath,
                               const int json_indent_level = 2,
                               const bool print_header = false,
                               const bool print_diag = false)
        : filepath_{filepath}, json_indent_level_{json_indent_level},
          print_header_{print_header}, print_diag_{print_diag} {
        this->loadTensors();
    }
    void loadTensors() {
        std::ifstream f(filepath_, std::ios::binary);
        try {
            if (!f.good()) {
                throw std::runtime_error{
                    std::format("Cannot open file: {}.", filepath_.string())};
            }

            // Total tensor file byte length
            f.seekg(0, std::ios::end);
            total_len_ = f.tellg();
            f.seekg(0, std::ios::beg);
            if (print_diag_)
                std::println("Total length is {} bytes", total_len_);

            // Header length
            f.read(reinterpret_cast<char *>(&header_len_), sizeof header_len_);
            if (print_diag_)
                std::println("Header is {} bytes", header_len_);

            // Tensors-only length
            tensors_data_len_ = total_len_ - header_len_ - sizeof(header_len_);

            // Header pretty JSON printout
            std::string raw_json(header_len_, '\0');
            f.read(raw_json.data(), static_cast<std::streamsize>(header_len_));

            try {
                header_ = nlohmann::json::parse(raw_json);
                if (print_header_)
                    std::println("{}", header_.dump(json_indent_level_));

                // Parse the header
                for (const auto &item : header_.items()) {
                    const auto &name = item.key();
                    const auto &v = item.value();
                    if (name == "__metadata__")
                        continue; // optional string->string map, skip because
                                  // it is not a tensor
                    auto off = v["data_offsets"];

                    // Checking the offsets and data volume
                    auto shape = v["shape"].get<std::vector<std::size_t>>();
                    auto dtype = parse_dtype(v["dtype"].get<std::string>());
                    auto begin = off[0].get<std::size_t>();
                    auto end = off[1].get<std::size_t>();
                    const auto data_len =
                        static_cast<std::size_t>(tensors_data_len_);
                    // Check offsets
                    if (begin > end || end > data_len)
                        throw std::runtime_error{"Bad data offsets for " +
                                                 name};
                    // Check data volume
                    const std::size_t element_count =
                        std::accumulate(shape.begin(), shape.end(),
                                        std::size_t{1}, std::multiplies<>{});
                    auto expected_volume = end - begin;
                    auto actual_volume = element_count * size_of(dtype);
                    if (expected_volume != actual_volume)
                        throw std::runtime_error{std::format(
                            "Size mismatch for {}, expected {} but got {}.",
                            name, expected_volume, actual_volume)};
                    tensors_.emplace(name, TensorInfo{.dtype = dtype,
                                                      .shape = shape,
                                                      .begin = begin,
                                                      .end = end});
                }

            } catch (const std::exception &e) {
                std::string message = "Could not capture SafeTensors header: " +
                                      std::string(e.what());
                std::println("{}", message);
                throw;
            }

            // Load container
            tensor_bytes_container_.resize(tensors_data_len_);
            auto tensors_start_ = header_len_ + sizeof(header_len_);
            f.seekg(static_cast<long>(tensors_start_), std::ios::beg);
            f.read(reinterpret_cast<char *>(tensor_bytes_container_.data()),
                   tensors_data_len_);
            if (f.gcount() != tensors_data_len_)
                throw std::runtime_error{"Truncated tensor data"};
        } catch (std::exception &e) {
            std::throw_with_nested(std::runtime_error{
                std::format("Cannot read file: {}.", filepath_.string())});
        }
    }
    TensorView get_tensor(const std::string &name) const {
        // Seek through the unordered map
        const auto tensor_it = tensors_.find(name);
        if (tensor_it == tensors_.end()) {
            throw std::runtime_error{"Could not find tensor \"" + name + "\""};
        }
        const TensorInfo &tensor_info = tensor_it->second; // Getting the value

        // Get a pointer to the relevant data start and length via slicing
        auto tensor_data =
            std::span<const std::byte>{tensor_bytes_container_}.subspan(
                tensor_info.begin, tensor_info.end - tensor_info.begin);

        return TensorView{.dtype = tensor_info.dtype,
                          .shape = tensor_info.shape,
                          .data = tensor_data};
    }
};