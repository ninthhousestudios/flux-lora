"""Diagnostic: compare flux2_lora_targets names against actual model params."""

import os

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.environ["HF_HOME"], "hub"))
os.environ.setdefault("HF_XET_CACHE", os.path.join(os.environ["HF_HOME"], "xet"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

import torch
from diffusers import Flux2Pipeline

pipe = Flux2Pipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-base-9B", torch_dtype=torch.bfloat16
)
params = dict(pipe.transformer.named_parameters())

test_names = [
    "transformer_blocks.0.attn.to_q.weight",
    "transformer_blocks.0.attn.to_k.weight",
    "transformer_blocks.0.attn.to_v.weight",
    "transformer_blocks.0.attn.to_out.0.weight",
    "transformer_blocks.0.attn.to_add_out.weight",
    "transformer_blocks.0.attn.add_q_proj.weight",
    "transformer_blocks.0.ff.linear_in.weight",
    "transformer_blocks.0.ff.linear_out.weight",
    "transformer_blocks.0.ff_context.linear_in.weight",
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
    "single_transformer_blocks.0.attn.to_out.weight",
]
print("=== Target name check ===")
for n in test_names:
    found = n in params
    shape = params[n].shape if found else "MISSING"
    print(f"  {'OK' if found else 'XX'}  {n}  {shape}")

print()
print("=== Actual double_block.0 params ===")
for n in sorted(params):
    if n.startswith("transformer_blocks.0."):
        print(f"  {n}  {params[n].shape}")

print()
print("=== Actual single_block.0 params ===")
for n in sorted(params):
    if n.startswith("single_transformer_blocks.0."):
        print(f"  {n}  {params[n].shape}")
