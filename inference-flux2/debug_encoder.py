"""Check what text_encoder_out_layers the pipeline actually expects."""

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

print(f"text_encoder type: {type(pipe.text_encoder).__name__}")
print(f"text_encoder hidden size: {pipe.text_encoder.config.hidden_size}")
print(f"text_encoder num layers: {pipe.text_encoder.config.num_hidden_layers}")

for attr in ["text_encoder_out_layers", "_text_encoder_out_layers"]:
    val = getattr(pipe, attr, "NOT SET")
    print(f"pipe.{attr}: {val}")

# Check the transformer's expected input projection dim
for name, p in pipe.transformer.named_parameters():
    if "context_embedder" in name or "txt_in" in name or "text_proj" in name:
        print(f"  {name}  {p.shape}")

# Check model_index.json for configured layers
import json

cache_dir = os.environ["HF_HUB_CACHE"]
for root, dirs, files in os.walk(cache_dir):
    if "model_index.json" in files and "FLUX.2" in root:
        path = os.path.join(root, "model_index.json")
        with open(path) as f:
            idx = json.load(f)
        if "text_encoder_out_layers" in idx:
            print(
                f"model_index.json text_encoder_out_layers: {idx['text_encoder_out_layers']}"
            )
        else:
            print(f"model_index.json keys: {list(idx.keys())}")
        break
