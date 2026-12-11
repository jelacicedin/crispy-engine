#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers", "safetensors", "numpy", "tiktoken"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Runs reference GPT-2 on a fixed prompt and dumps intermediates to reference/."""
import json
from pathlib import Path
import numpy as np
import tiktoken
import torch
from safetensors.numpy import save_file
from transformers import GPT2LMHeadModel, GPT2Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reference"
MODEL = ROOT / "models" / "gpt2"

# initialize dump temp
dumps = {}


def save(name):
    def hook(module, inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        dumps[name] = out.detach().numpy()

    return hook


def main():
    # Load the full GPT2 model with exactly the same weights as the C++ one
    pytorch_model = GPT2LMHeadModel.from_pretrained(MODEL).eval()

    # Check for existence of output folder
    OUT.mkdir(exist_ok=True)

    # Register hooks for storing forward inference tensors.
    t = pytorch_model.transformer
    hooks = [
        t.wte.register_forward_hook(save("wte_out")),
        t.wpe.register_forward_hook(save("wpe_out")),
        # Registering the dropout layer for the initial embeds, as it is the
        # only layer that accepts the x[t] = wpe(t) + wte(token[t]) without modification
        t.drop.register_forward_hook(save("embeds_out")),
    ]
    for i, block in enumerate(t.h):
        hooks += [
            block.ln_1.register_forward_hook(save(f"h.{i}.ln_1_out")),
            block.attn.register_forward_hook(save(f"h.{i}.attn_out")),
            block.mlp.register_forward_hook(save(f"h.{i}.mlp_out")),
            block.register_forward_hook(save(f"h.{i}.out")),
            block.attn.c_attn.register_forward_hook(save(f"h.{i}.c_attn")),
        ]

    # Find test sentence
    prompts = json.loads((ROOT / "testdata" / "prompts.json").read_text())
    # Initialize test sentence
    test_input_tokens = tiktoken.get_encoding("gpt2").encode(prompts["hello"])
    with torch.no_grad():
        logits = pytorch_model(torch.tensor([test_input_tokens])).logits
        for h in hooks:
            h.remove()
        # Greedy continuation of the same prompt: prompt + 10 new tokens
        out = pytorch_model.generate(torch.tensor([test_input_tokens]),
                                     max_new_tokens=10, do_sample=False,
                                     pad_token_id=50256)
    dumps["logits"] = logits.numpy()
    dumps["generated"] = out[0].numpy().astype(np.int32)
    # This is dumped only so that we can get the token count for c++ testing
    dumps["tokens"] = np.array(test_input_tokens, dtype=np.int32)

    save_file(dumps, OUT / "gpt2_hello.safetensors")


if __name__ == "__main__":
    main()
