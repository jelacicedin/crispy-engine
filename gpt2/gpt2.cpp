//
// Created by edinj on 2026-11-15.
//
export module gpt2;
import std;
import tensor;
import ops;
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

export Tensor attention(const Tensor &qkv, const GPT2Config &C) {
    if (qkv.shape().size() != 2 || qkv.shape()[1] != C.qkv_dim()) {
        throw std::invalid_argument{std::format(
            "attention expects [T, {}], got {}", C.qkv_dim(), qkv.shape())};
    }

    const std::size_t T = qkv.shape()[0];
    const std::size_t E = C.n_embd;     // 768
    const std::size_t D = C.head_dim(); // 64
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    Tensor out{std::vector{T, E}, 0.0f};
    std::vector<float> p(T); // one row of scores/probabilities

    for (std::size_t h = 0; h < C.n_head; ++h) {
        const std::size_t q0 = h * D;         // q columns of head h
        const std::size_t k0 = E + h * D;     // k columns
        const std::size_t v0 = 2 * E + h * D; // v columns

        for (std::size_t t = 0; t < T; ++t) {
            // scores: s only goes up to t, that's the causal mask
            for (std::size_t s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (std::size_t d = 0; d < D; ++d) {
                    dot += qkv(t, q0 + d) * qkv(s, k0 + d);
                }
                p[s] = dot * scale;
            }
            // inplace softmax over s = 0..t
            softmax(std::span{p}.first(t + 1));
            // weighted sum of v, written into head h's columns
            for (std::size_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (std::size_t s = 0; s <= t; ++s) {
                    acc += p[s] * qkv(s, v0 + d);
                }
                out(t, q0 + d) = acc;
            }
        }
    }
    return out;
}

export Tensor MLP(const Tensor &x, const Tensor &mlp_fc_w,
                  const Tensor &mlp_fc_b, const Tensor &mlp_proj_w,
                  const Tensor &mlp_proj_b) {
    // Project up
    auto out = gelu(linear(x, mlp_fc_w, mlp_fc_b));

    // Project back down
    out = linear(out, mlp_proj_w, mlp_proj_b);

    return out;
}

export Tensor block(const Tensor &x, const Block &bl, const GPT2Config &C) {
    // Effectively multihead causal attention (fused for gpt2)
    auto out = x + linear(attention(linear(layer_norm(x, bl.ln_1_w, bl.ln_1_b),
                                           bl.attn_w, bl.attn_b),
                                    C),
                          bl.attn_proj_w, bl.attn_proj_b);
    out = out + MLP(layer_norm(out, bl.ln_2_w, bl.ln_2_b), bl.mlp_fc_w,
                    bl.mlp_fc_b, bl.mlp_proj_w, bl.mlp_proj_b);
    return out;
}

export Tensor logits(const Tensor &x, const Tensor &wte) {
    return matmul(x, wte.transpose());
}

export Tensor forward(const std::span<const std::int32_t> &tokens,
                      const GPT2Weights &W, const GPT2Config &C) {
    // Embedding token dict and token position
    auto x = embedding(W.wte, W.wpe, tokens);

    // Pass through the blocks
    for (std::size_t i = 0; i < C.n_layer; ++i) {
        x = block(x, W.h[i], C);
    }

    // Projection back to vocabulary dims [T, n_vocab]
    x = layer_norm(x, W.ln_f_w, W.ln_f_b);
    return logits(x, W.wte);
}
