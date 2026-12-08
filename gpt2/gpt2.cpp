//
// Created by edinj on 2026-11-15.
//
export module gpt2;
import std;
import tensor;
import safetensors;
import json;

struct Block {
    TensorView ln_1_w, ln_1_b;
    TensorView attn_w, attn_b, attn_proj_w, attn_proj_b;
    TensorView ln_2_w, ln_2_b;
    TensorView mlp_fc_w, mlp_fc_b, mlp_proj_w, mlp_proj_b;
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
    TensorView wte, wpe;
    std::vector<Block> h; // 12 for gpt2-small
    TensorView ln_f_w, ln_f_b;
};

export GPT2Weights load_gpt2(const SafeTensorsLoader &loader,
                             const std::filesystem::path &config_path) {
    // Architecturally dependent on GPT2 itself
    GPT2Weights weights{.wte = loader.getTensor("wte.weight"),
                        .wpe = loader.getTensor("wpe.weight"),
                        .ln_f_w = loader.getTensor("ln_f.weight"),
                        .ln_f_b = loader.getTensor("ln_f.bias")};
    GPT2Config gpt2_config = load_config(config_path);
    weights.h.reserve(gpt2_config.n_layer);
    for (int i = 0; i < gpt2_config.n_head; i++) {
        auto t = [&](std::string_view suffix) {
            return loader.getTensor(std::format("h.{}.{}", i, suffix));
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