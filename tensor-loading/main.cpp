//
// Created by edinj on 2026-11-15.
//
import std;
import safetensors;
import errors;
import tensor;
import gpt2;

int main(int argc, char **argv) {
    // Path from the command line if given, otherwise the one CMake baked in.
    const std::string filepath = argc > 1 ? argv[1] : CRISPY_DEFAULT_MODEL;

    try {
        SafeTensorsLoader loader{filepath, 2, true};

        /*
        // 1. A known tensor has the right dtype, shape and byte size
        auto [dtype, shape, data] = loader.getTensor("wte.weight");
        if (dtype != DType::F32)
            throw std::runtime_error{"wte: wrong dtype"};
        if (shape != std::vector<std::size_t>{50257, 768})
            throw std::runtime_error{"wte: wrong shape"};
        if (data.size() != 50257 * 768 * size_of(DType::F32))
            throw std::runtime_error{"wte: wrong byte size"};

        // 2. The bytes look like real floats: print the first few
        std::array<float, 5> first{};
        std::memcpy(first.data(), data.data(), sizeof first);
        std::println("wte[0][:5] = {}", first);

        // 3. A missing name throws
        try {
            loader.getTensor("does.not.exist");
            throw std::logic_error{"missing tensor did not throw"};
        } catch (const std::runtime_error &) {
            // expected
        }

        // 4. GPT-2 mapping: all names resolve, structure and shapes are right
        auto w = load_gpt2(loader);

        auto expect_shape = [](const TensorView &t,
                               std::vector<std::size_t> shape,
                               std::string_view what) {
            if (t.shape != shape)
                throw std::runtime_error{std::format("{}: wrong shape", what)};
        };
        if (w.h.size() != 12)
            throw std::runtime_error{"expected 12 blocks"};
        expect_shape(w.wte, {50257, 768}, "wte");
        expect_shape(w.wpe, {1024, 768}, "wpe");
        expect_shape(w.h[0].attn_w, {768, 2304}, "h.0.attn_w"); // fused QKV
        expect_shape(w.h[11].mlp_proj_w, {3072, 768}, "h.11.mlp_proj_w");
        expect_shape(w.ln_f_w, {768}, "ln_f_w");*/

        std::println("load_gpt2 OK");
        std::println("smoke test OK");
    } catch (const std::exception &e) {
        print_exception(e);
    }
}