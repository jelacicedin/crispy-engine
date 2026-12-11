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