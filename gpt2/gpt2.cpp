//
// Created by edinj on 2026-11-15.
//
export module gpt2;
import std;
import tensor;
import safetensors;

struct Block {
    TensorView ln_1_w, ln_1_b;
    TensorView attn_w, attn_b, attn_proj_w, attn_proj_b;
    TensorView ln_2_w, ln_2_b;
    TensorView mlp_fc_w, mlp_fc_b, mlp_proj_w, mlp_proj_b;
};

struct GPT2Weights {
    TensorView wte, wpe;
    std::vector<Block> h; // 12 for gpt2-small
    TensorView ln_f_w, ln_f_b;
};

export GPT2Weights load_gpt2(const SafeTensorsLoader &loader) {

    GPT2Weights weights{.wte = loader.getTensor("wte.weight"),
                        .wpe = loader.getTensor("wpe.weight"),
                        .ln_f_w = loader.getTensor("ln_f.weight"),
                        .ln_f_b = loader.getTensor("ln_f.bias")};
    weights.h.reserve(12);
    for (int i = 0; i < 12; i++) {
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