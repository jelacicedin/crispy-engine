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
from pathlib import Path
from safetensors.numpy import save_file
from transformers import GPT2LMHeadModel, GPT2Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reference"
MODEL = ROOT / "models" / "gpt2"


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

    # initialize dump temp
    dumps = {}

    # Register hooks for storing forward inference tensors
    model.transformer.wte.register_forward_hook(save("wte_out"))
    for i, block in enumerate(model.transformer.h):
        block.attn.register_forward_hook(save(f"h.{i}.attn_out"))
        block.mlp.register_forward_hook(save(f"h.{i}.mlp_out"))
        block.register_forward_hook(save(f"h.{i}.out"))

    # Find test sentence
    prompts = json.loads((ROOT / "testdata" / "prompts.json").read_text())
    # Initialize test sentence
    test_input_tokens = tiktoken.get_encoding("gpt2").encode("Hello, my name is")

    with torch.no_grad():
        logits = model(torch.tensor([test_input_tokens])).logits
    dumps["logits"] = logits.numpy()

    save_file(dumps, OUT / "gpt2_hello.safetensors")


if __name__ == "__main__":
    main()
