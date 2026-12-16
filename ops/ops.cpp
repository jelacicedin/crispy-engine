//
// Created by Edin Jelacic on 2026-12-10.
//
export module ops;

import tensor;
import std;

float constexpr SQRT_2_OVER_PI = 0.7978845608f;
float constexpr LAYER_NORM_EPSILON = 1e-5f;

void mean_var_calcs(const Tensor &input, const std::size_t &n_tokens,
                    const std::size_t &n_embed, std::vector<float> &mean_vec,
                    std::vector<float> &var_vec) {
    // Mean
    for (std::size_t t = 0; t < n_tokens; ++t) {
        float mean = 0.0;
        for (std::size_t c = 0; c < n_embed; ++c) {
            mean += input(t, c);
        }
        mean = mean / static_cast<float>(n_embed);
        mean_vec[t] = mean;
    }
    // Var
    auto square = [](const float val) { return val * val; };
    for (std::size_t t = 0; t < n_tokens; ++t) {
        float var = 0.0;
        for (std::size_t c = 0; c < n_embed; ++c) {
            var += square(input(t, c) - mean_vec[t]);
        }
        var = var / static_cast<float>(n_embed);
        var_vec[t] = var;
    }
}

export Tensor layer_norm(const Tensor &input, const Tensor &gamma,
                         const Tensor &beta) {
    const auto n_tokens = input.shape()[0];
    const auto n_embed = input.shape()[1];

    std::vector<float> mean_vec(n_tokens, 0.0);
    std::vector<float> var_vec(n_tokens, 0.0);
    mean_var_calcs(input, n_tokens, n_embed, mean_vec, var_vec);

    auto norm_tensor = Tensor(input.shape());
    for (std::size_t t = 0; t < n_tokens; ++t) {
        auto rstd =
            1.0f /
            std::sqrt(var_vec[t] +
                      LAYER_NORM_EPSILON); // once per row: 1 sqrt, 1 division
        for (std::size_t c = 0; c < n_embed; ++c) {
            norm_tensor(t, c) =
                (input(t, c) - mean_vec[t]) * rstd * gamma(c) + beta(c);
        }
    }
    return norm_tensor;
}

export Tensor layer_norm(const Tensor &input, const Tensor &gamma) {
    const auto n_tokens = input.shape()[0];
    const auto n_embed = input.shape()[1];

    std::vector<float> mean_vec(n_tokens, 0.0);
    std::vector<float> var_vec(n_tokens, 0.0);
    mean_var_calcs(input, n_tokens, n_embed, mean_vec, var_vec);

    auto norm_tensor = Tensor(input.shape());
    for (std::size_t t = 0; t < n_tokens; ++t) {
        auto rstd =
            1.0f /
            std::sqrt(var_vec[t] +
                      LAYER_NORM_EPSILON); // once per row: 1 sqrt, 1 division
        for (std::size_t c = 0; c < n_embed; ++c) {
            norm_tensor(t, c) = (input(t, c) - mean_vec[t]) * rstd * gamma(c);
        }
    }
    return norm_tensor;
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

// Stable softmax, in place: subtract max, exp, normalize.
export void softmax(std::span<float> x) {
    if (x.empty())
        return;

    const float max = std::ranges::max(x);
    float sum = 0.0f;
    for (float &v : x) {
        v = std::exp(v - max);
        sum += v;
    }
    for (float &v : x) {
        v /= sum;
    }
}

export float gelu(const float x) {
    return 0.5f * x *
           (1.0f + std::tanh(SQRT_2_OVER_PI * (x + 0.044715f * x * x * x)));
}

export Tensor gelu(const Tensor &x) {
    return x.map([](const float v) { return gelu(v); });
}

export std::int32_t argmax(const std::span<const float> logit) {
    if (logit.empty()) {
        throw std::invalid_argument{
            std::format("Invoked argmax on empty span.")};
    }
    const auto it = std::ranges::max_element(logit.begin(), logit.end());
    return std::distance(logit.begin(), it);
}

export float dot(const std::span<const float> a,
                 const std::span<const float> b) {
    float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
    for (std::size_t i = 0; i < a.size(); ++i)
        acc += a[i] * b[i];
    return acc;
}

// Sampling: logits -> one token id. Model-agnostic: only logits and history.
export struct SamplingParams {
    // <= 0 means greedy (argmax); everything below is then ignored
    float temperature = 0.7f;
    // keep the k highest logits; 0 = keep all
    std::size_t top_k = 40;
    // keep the smallest prefix of candidates whose probability mass reaches p
    float top_p = 0.9f;
    // CTRL-style penalty on recently seen tokens; 1 = off
    float repetition_penalty = 1.15f;
    // how many of the most recent tokens count as "seen"
    std::size_t repetition_window = 64;
    // tokens that are never penalized (e.g. newline, so answers can end)
    std::vector<std::int32_t> penalty_exempt{};
};

export class Sampler {
public:
    explicit Sampler(SamplingParams params,
                     std::uint32_t seed = std::random_device{}())
        : p_{std::move(params)}, rng_{seed} {}

    const SamplingParams &params() const { return p_; }

    // history: tokens so far (only used for the repetition penalty)
    std::int32_t sample(std::span<const float> logits_in,
                        std::span<const std::int32_t> history = {}) {
        if (logits_in.empty()) {
            throw std::invalid_argument{"sample: empty logits"};
        }
        if (p_.temperature <= 0.0f) {
            return argmax(logits_in);
        }

        // Copy: penalty and temperature modify the logits
        std::vector<float> logits(logits_in.begin(), logits_in.end());

        // Repetition penalty: positive logits shrink, negative ones grow
        // more negative; either way the token becomes less likely.
        if (p_.repetition_penalty != 1.0f) {
            const auto n = std::min(history.size(), p_.repetition_window);
            const std::unordered_set<std::int32_t> seen(history.end() - n,
                                                        history.end());
            for (const auto t : seen) {
                if (t < 0 || static_cast<std::size_t>(t) >= logits.size() ||
                    std::ranges::contains(p_.penalty_exempt, t)) {
                    continue;
                }
                float &l = logits[t];
                l = l > 0 ? l / p_.repetition_penalty
                          : l * p_.repetition_penalty;
            }
        }

        // Top-k: indices of the k highest logits, sorted descending
        const std::size_t k = p_.top_k == 0
                                  ? logits.size()
                                  : std::min(p_.top_k, logits.size());
        std::vector<std::int32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](auto a, auto b) { return logits[a] > logits[b]; });
        idx.resize(k);

        // Temperature, then softmax over the candidates only
        std::vector<float> probs(k);
        for (std::size_t i = 0; i < k; ++i) {
            probs[i] = logits[idx[i]] / p_.temperature;
        }
        softmax(probs);

        // Top-p: candidates are sorted, so this is a prefix. Always >= 1.
        std::size_t keep = 0;
        float mass = 0.0f;
        while (keep < k) {
            mass += probs[keep++];
            if (mass >= p_.top_p) {
                break;
            }
        }

        // discrete_distribution renormalizes the kept weights itself
        std::discrete_distribution<std::size_t> pick(probs.begin(),
                                                     probs.begin() + keep);
        return idx[pick(rng_)];
    }

private:
    SamplingParams p_;
    std::mt19937 rng_;
};
