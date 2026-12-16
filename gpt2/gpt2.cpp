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
export GPT2Config load_gpt2_config(const std::filesystem::path &path) {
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
    const GPT2Config config{
        .n_vocab = get_size_t_from_json(j, "vocab_size"),
        .n_ctx = get_size_t_from_json(j, "n_positions"),
        .n_embd = get_size_t_from_json(j, "n_embd"),
        .n_head = get_size_t_from_json(j, "n_head"),
        .n_layer = get_size_t_from_json(j, "n_layer"),
    };
    if (config.n_embd % config.n_head != 0) {
        throw std::invalid_argument{std::format(
            "config.json: n_embd {} is not divisible by n_head {}",
            config.n_embd, config.n_head)};
    }
    return config;
}

struct GPT2Weights {
    Tensor wte, wpe;
    std::vector<Block> h; // 12 for gpt2-small
    Tensor ln_f_w, ln_f_b;
};

export GPT2Weights load_gpt2_weights(const SafeTensorsLoader &loader,
                                     const GPT2Config &gpt2_config) {
    const auto get = [&](const std::string &name,
                         std::initializer_list<std::size_t> shape) {
        Tensor tensor{loader.get_tensor(name)};
        const std::vector<std::size_t> expected(shape);
        if (tensor.shape() != expected) {
            throw std::runtime_error{std::format(
                "Weight {} has shape {}, expected {}", name, tensor.shape(),
                expected)};
        }
        return tensor;
    };
    const std::size_t E = gpt2_config.n_embd;

    // Architecturally dependent on GPT2 itself
    GPT2Weights weights{
        .wte = get("wte.weight", {gpt2_config.n_vocab, E}),
        .wpe = get("wpe.weight", {gpt2_config.n_ctx, E}),
        .h = {},
        .ln_f_w = get("ln_f.weight", {E}),
        .ln_f_b = get("ln_f.bias", {E})};
    weights.h.reserve(gpt2_config.n_layer);
    for (std::size_t i = 0; i < gpt2_config.n_layer; i++) {
        auto t = [&](const std::string &suffix,
                     std::initializer_list<std::size_t> shape) {
            return get(std::format("h.{}.{}", i, suffix), shape);
        };
        weights.h.push_back(Block{
            .ln_1_w = t("ln_1.weight", {E}),
            .ln_1_b = t("ln_1.bias", {E}),
            .attn_w = t("attn.c_attn.weight", {E, gpt2_config.qkv_dim()}),
            .attn_b = t("attn.c_attn.bias", {gpt2_config.qkv_dim()}),
            .attn_proj_w = t("attn.c_proj.weight", {E, E}),
            .attn_proj_b = t("attn.c_proj.bias", {E}),
            .ln_2_w = t("ln_2.weight", {E}),
            .ln_2_b = t("ln_2.bias", {E}),
            .mlp_fc_w = t("mlp.c_fc.weight", {E, gpt2_config.mlp_dim()}),
            .mlp_fc_b = t("mlp.c_fc.bias", {gpt2_config.mlp_dim()}),
            .mlp_proj_w = t("mlp.c_proj.weight", {gpt2_config.mlp_dim(), E}),
            .mlp_proj_b = t("mlp.c_proj.bias", {E}),
        });
    }
    return weights;
}

export Tensor
embedding(const Tensor &wte, const Tensor &wpe,
          const std::span<const std::int32_t> tokens,
          std::size_t start_pos =
              0) { // Note: by convention, spans are passed by value, not
                   // by reference, since they are already pointers
    const auto n_tokens = tokens.size();
    if (const auto n_ctx = wpe.shape()[0]; n_tokens + start_pos > n_ctx) {
        throw std::runtime_error{std::format(
            "Passed {} + {} tokens, which is more than the context size {}",
            n_tokens, start_pos, n_ctx)};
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
            embeds(t, c) = wte(token, c) + wpe(start_pos + t, c);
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
            // scores: s only goes up to t, lower triangular causal mask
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

// llama.cpp approach of passing state to model.forward
export struct KVCache {
    // preallocate [n_ctx, n_embd] k and v per layer
    explicit KVCache(const GPT2Config &C) {
        k.reserve(C.n_layer);
        v.reserve(C.n_layer);
        for (std::size_t c = 0; c < C.n_layer; ++c) {
            // Directly call the Tensor constructor with emplace_back
            k.emplace_back(std::vector{C.n_ctx, C.n_embd});
            v.emplace_back(std::vector{C.n_ctx, C.n_embd});
        }
    }
    std::size_t pos = 0;
    std::vector<Tensor> k, v; // one per layer
    void reset() { pos = 0; }
};

export class GPT2 {
    GPT2Config C_;
    GPT2Weights W_;
    GPT2(const GPT2Config &C, GPT2Weights W) : C_{C}, W_{std::move(W)} {}

public:
    static GPT2
    // config + weights
    load(const std::filesystem::path &model_dir) {
        if (!std::filesystem::exists(model_dir) ||
            !std::filesystem::is_directory(model_dir)) {
            throw std::invalid_argument{std::format(
                "{} is an invalid model directory.", model_dir.string())};
        }
        const auto C = load_gpt2_config(model_dir / "config.json");
        SafeTensorsLoader loader =
            SafeTensorsLoader(model_dir / "model.safetensors");
        auto W = load_gpt2_weights(loader,
                                   C); // not const: const can't be moved from
        return GPT2{C, std::move(W)};
    }

    // Uncached forward, the slow one
    Tensor forward(std::span<const std::int32_t> tokens) const {
        // Embedding token dict and token position
        auto x = embedding(W_.wte, W_.wpe, tokens);

        // Pass through the blocks
        for (std::size_t i = 0; i < C_.n_layer; ++i) {
            x = block(x, W_.h[i], C_);
        }

        // Projection back to vocabulary dims [T, n_vocab]
        x = layer_norm(x, W_.ln_f_w, W_.ln_f_b);
        return logits(x, W_.wte);
    }

    // Forward using KV cache, prefill + decode.
    // tokens: only the NEW tokens (positions cache.pos..cache.pos+n-1).
    // Returns [1, n_vocab]: logits after the last new token only.
    Tensor forward(const std::span<const std::int32_t> tokens,
                   KVCache &cache) const {
        if (tokens.empty()) {
            throw std::invalid_argument{
                "cached forward needs at least one token"};
        }
        const std::size_t embedding_dim = C_.n_embd;
        const std::size_t head_embedding_dim = C_.head_dim();
        const std::size_t n_new = tokens.size();

        // Embedding the tokens with respect to the cache
        auto x = embedding(W_.wte, W_.wpe, tokens,
                           cache.pos); // [n_new, embedding_dim]

        // Calculate qkv for cache and store it
        for (std::size_t l = 0; l < C_.n_layer; ++l) {
            const auto &block = W_.h[l];
            const auto qkv =
                linear(layer_norm(x, block.ln_1_w, block.ln_1_b), block.attn_w,
                       block.attn_b); // [n_new, 3*embedding_dim]

            for (std::size_t t = 0; t < n_new; ++t) {
                // Remember the memory layout of fused qkv:  [q | k | v], hence
                // embedding_dim and 2*embedding_dim
                for (std::size_t e = 0; e < embedding_dim; ++e) {
                    cache.k[l](cache.pos + t, e) = qkv(t, embedding_dim + e);
                    cache.v[l](cache.pos + t, e) =
                        qkv(t, 2 * embedding_dim + e);
                }
            }

            // Attention
            Tensor fused_attn_out =
                Tensor(std::vector{n_new, embedding_dim}, 0.0f);
            const float scale =
                1.0f / std::sqrt(static_cast<float>(head_embedding_dim));
            for (std::size_t t = 0; t < n_new; ++t) {
                // Heads are independent, each thread takes whole heads and
                // writes only that head's 64 columns of fused_attn_out
#pragma omp parallel for // Threading over heads
                for (std::size_t h = 0; h < C_.n_head; ++h) {
                    std::vector<float> probs(cache.pos + t + 1);
                    std::vector<float> v_acc(head_embedding_dim, 0.0f);
                    const auto q = qkv.get_row_span(t).subspan(
                        h * head_embedding_dim, head_embedding_dim);
                    for (std::size_t s = 0; s <= t + cache.pos; ++s) {
                        const auto k = cache.k[l].get_row_span(s).subspan(
                            h * head_embedding_dim, head_embedding_dim);
                        probs[s] = dot(q, k) * scale;
                    }
                    softmax(probs);
                    for (std::size_t s = 0; s <= t + cache.pos; ++s) {
                        const float p = probs[s];
                        const auto v_row = cache.v[l].get_row_span(s).subspan(
                            h * head_embedding_dim,
                            head_embedding_dim); // contiguous 64 floats
#pragma omp simd
                        for (std::size_t d = 0; d < head_embedding_dim; ++d) {
                            v_acc[d] += p * v_row[d];
                        }
                    }
                    for (std::size_t d = 0; d < head_embedding_dim; ++d) {
                        fused_attn_out(t, h * head_embedding_dim + d) =
                            v_acc[d];
                    }
                }
            }

            // Projection
            x = x +
                linear(fused_attn_out, block.attn_proj_w, block.attn_proj_b);
            x = x + MLP(layer_norm(x, block.ln_2_w, block.ln_2_b),
                        block.mlp_fc_w, block.mlp_fc_b, block.mlp_proj_w,
                        block.mlp_proj_b); // [n_new, embedding_dim]
        }
        cache.pos += n_new;
        // last row only logit calculation
        // Logits for this row only: dot with every wte row (weight tying).
        const auto xf = layer_norm(x, W_.ln_f_w, W_.ln_f_b);
        const auto xr = xf.get_row_span(n_new - 1); // last row
        std::vector<float> logits(C_.n_vocab);
#pragma omp parallel for // Threading of the for loop
        for (std::size_t v = 0; v < C_.n_vocab; ++v) {
            logits[v] = dot(xr, W_.wte.get_row_span(v));
        }
        return Tensor(std::vector<std::size_t>{1, C_.n_vocab}, logits);
    }

    const GPT2Config &config() const { return C_; }
};
