//
// Created by edinj on 2026-11-15.
//
export module gpt2;
import std;
import tensor;
import safetensors;
import json;

struct Block {
    Tensor ln_1_w, ln_1_b;
    Tensor attn_w, attn_b, attn_proj_w, attn_proj_b;
    Tensor ln_2_w, ln_2_b;
    Tensor mlp_fc_w, mlp_fc_b, mlp_proj_w, mlp_proj_b;
};

export struct GPT2Config {
    std::size_t n_vocab, n_ctx, n_embd, n_head, n_layer;
    constexpr std::size_t head_dim() const { return n_embd / n_head; } // 64
    constexpr std::size_t qkv_dim() const { return 3 * n_embd; }       // 2304
    constexpr std::size_t mlp_dim() const { return 4 * n_embd; }       // 3072
};

// Load parameters from config.json in the model file
export GPT2Config load_config(const std::filesystem::path &path) {
    std::ifstream f(path);

    if (!f.is_open()) {
        throw std::runtime_error{"Cannot open json config file: " +
                                 path.string()};
    }
    const auto j = nlohmann::json::parse(f);
    auto get_size_t_from_json = [](const nlohmann::json &basic_j,
                                   const std::string &key) {
        if (!basic_j.contains(key)) {
            throw std::invalid_argument{
                std::format("Value {} not present in config.json", key)};
        }
        const auto &val = basic_j.at(key);
        if (val.is_number_unsigned() && val != 0) {
            return val.get<std::size_t>();
        }
        throw std::invalid_argument{
            std::format("Value {} in config.json is invalid or out of "
                        "permitted range: {}",
                        key, val.dump())};
    };
    return {
        .n_vocab = get_size_t_from_json(j, "vocab_size"),
        .n_ctx = get_size_t_from_json(j, "n_positions"),
        .n_embd = get_size_t_from_json(j, "n_embd"),
        .n_head = get_size_t_from_json(j, "n_head"),
        .n_layer = get_size_t_from_json(j, "n_layer"),
    };
}

struct GPT2Weights {
    Tensor wte, wpe;
    std::vector<Block> h; // 12 for gpt2-small
    Tensor ln_f_w, ln_f_b;
};

export GPT2Weights load_gpt2(const SafeTensorsLoader &loader,
                             const GPT2Config &gpt2_config) {
    // Architecturally dependent on GPT2 itself
    GPT2Weights weights{.wte = Tensor(loader.get_tensor("wte.weight")),
                        .wpe = Tensor(loader.get_tensor("wpe.weight")),
                        .ln_f_w = Tensor(loader.get_tensor("ln_f.weight")),
                        .ln_f_b = Tensor(loader.get_tensor("ln_f.bias"))};
    weights.h.reserve(gpt2_config.n_layer);
    for (std::size_t i = 0; i < gpt2_config.n_layer; i++) {
        auto t = [&](std::string_view suffix) {
            return Tensor(loader.get_tensor(std::format("h.{}.{}", i, suffix)));
        };
        weights.h.push_back(Block{
            .ln_1_w = t("ln_1.weight"),
            .ln_1_b = t("ln_1.bias"),
            .attn_w = t("attn.c_attn.weight"),
            .attn_b = t("attn.c_attn.bias"),
            .attn_proj_w = t("attn.c_proj.weight"),
            .attn_proj_b = t("attn.c_proj.bias"),
            .ln_2_w = t("ln_2.weight"),
            .ln_2_b = t("ln_2.bias"),
            .mlp_fc_w = t("mlp.c_fc.weight"),
            .mlp_fc_b = t("mlp.c_fc.bias"),
            .mlp_proj_w = t("mlp.c_proj.weight"),
            .mlp_proj_b = t("mlp.c_proj.bias"),
        });
    }
    return weights;
}

export Tensor layer_norm(const Tensor &input, const Tensor &gamma,
                         const Tensor &beta, const float epsilon = 1e-5) {
    const auto n_tokens = input.shape()[0];
    const auto n_embed = input.shape()[1];

    std::vector<float> mean_vec(n_tokens, 0.0);
    std::vector<float> var_vec(n_tokens, 0.0);

    // Mean
    for (std::size_t t = 0; t < n_tokens; ++t) {
        float mean = 0.0;
        for (std::size_t c = 0; c < n_embed; ++c) {
            mean += input(t, c);
        }
        mean = mean / n_embed;
        mean_vec[t] = mean;
    }
    // Var
    auto square = [](const float val) { return val * val; };
    for (std::size_t t = 0; t < n_tokens; ++t) {
        float var = 0.0;
        for (std::size_t c = 0; c < n_embed; ++c) {
            var += square(input(t, c) - mean_vec[t]);
        }
        var = var / n_embed;
        var_vec[t] = var;
    }

    auto norm_tensor = Tensor(input.shape());
    for (std::size_t t = 0; t < n_tokens; ++t) {
        auto rstd =
            1.0f /
            std::sqrt(var_vec[t] + epsilon); // once per row: 1 sqrt, 1 division
        for (std::size_t c = 0; c < n_embed; ++c) {
            norm_tensor(t, c) =
                (input(t, c) - mean_vec[t]) * rstd * gamma(c) + beta(c);
        }
    }
    return norm_tensor;
}

export Tensor
embedding(const Tensor &wte, const Tensor &wpe,
          const std::span<const std::int32_t>
              tokens) { // Note: by convention, spans are passed by value, not
                        // by reference, since they are already pointers
    const auto n_tokens = tokens.size();
    if (const auto n_ctx = wpe.shape()[0]; n_tokens > n_ctx) {
        throw std::runtime_error{std::format(
            "Passed {} tokens, which is more than the context size {}",
            n_tokens, n_ctx)};
    }

    const auto n_embd = wte.shape()[1];
    const auto vocab_size = wte.shape()[0];
    if (n_tokens == 0) {
        return Tensor{std::vector<std::size_t>{0, n_embd}};
    }

    // Reserve memory for embeds tensor
    auto embeds = Tensor{std::vector{n_tokens, n_embd}};

    // Do checks
    for (std::size_t t = 0; t < n_tokens; ++t) { // From 0 to 4
        const auto token = static_cast<std::size_t>(tokens[t]);
        // Range check
        if (token >= vocab_size) {
            throw std::runtime_error{std::format(
                "Token {} with ID {} is outside of the vocab range: {}.", t,
                token, vocab_size)};
        }
        for (std::size_t c = 0; c < n_embd; ++c) {
            embeds(t, c) = wte(token, c) + wpe(t, c);
        }
    }

    return embeds;
}

export Tensor linear(const Tensor &x, const Tensor &W) { return matmul(x, W); }

export Tensor linear(const Tensor &x, const Tensor &W, const Tensor &b) {
    if (b.shape().size() != 1 || b.shape()[0] != W.shape()[1]) {
        throw std::invalid_argument{std::format(
            "Bias tensor shape {} does not align with input shape {}",
            b.shape(), x.shape())};
    }
    return matmul(x, W) + b;
}
