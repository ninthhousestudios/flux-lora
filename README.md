# NHS Image Generation

Scripts for generating and training style LoRAs on [Flux.1 Dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), designed to run on RunPod GPU pods.

## Structure

```
inference/          Prompt-to-image generation scripts (RunPod)
  run_inference.py      Single-image generation, supports .md and .json input
  run_batch_inference.py  Batch previews (multiple seeds per prompt)
  pyproject.toml        Python deps (use `uv sync` to install)
  download-loras.sh     Pull LoRAs from HuggingFace

training/           LoRA training with ai-toolkit (RunPod)
  config.yaml           ai-toolkit training config
  setup.sh              One-time pod setup (clones ai-toolkit, installs deps)
  train.sh              Launches training run

docs/               Reference docs
  prompt-formats.md     Input file format spec (.md and .json)
```

## Quick start (inference)

On a RunPod GPU pod:

```bash
pip install uv
cd inference && uv sync

# Bare Flux1Dev, no LoRA
uv run run_inference.py -i prompts.md

# With a LoRA
uv run run_inference.py -i prompts.md --lora /workspace/lora/nhsvedic_style_lora.safetensors --scale 2.0

# Batch previews (4 seeds per prompt at 1024x1024)
uv run run_batch_inference.py -i prompts.md --lora nhsvedic_style_lora.safetensors --batch 4

# Stack two LoRAs
uv run run_batch_inference.py -i prompts.md --lora nhsvedic.safetensors --lora2 ammadevi.safetensors --scale2 1.0
```

## Quick start (training)

```bash
scp training/setup.sh training/train.sh training/config.yaml runpod:/workspace/
scp dataset/*.png dataset/*.txt runpod:/workspace/dataset/

# On the pod
export HF_TOKEN="your_token"
bash /workspace/setup.sh
bash /workspace/train.sh
```

See `training/README.md` for GPU cost estimates and full instructions.

## LoRA injection

Standard diffusers `load_lora_weights()` does not work with ai-toolkit-trained Flux LoRAs (loads without error but has no visible effect). These scripts use manual in-place weight injection instead — see `inference/run_inference.py:apply_lora_inplace()`.

## rsync to and from pod

install rsync on pod:
`apt-get update && apt-get install -y rsync`

rsync upload/download from local machine:

`--ssh`: ssh command that was used to ssh to pod

runpod-rsync.py \
    --ssh 'ssh root@154.54.102.48 -p 19654 -i ~/.ssh/id_ed25519' \
    --download /workspace/output/ ./output/

runpod-rsync.py \
    --ssh 'ssh root@154.54.102.48 -p 19654 -i ~/.ssh/id_ed25519' \
    --upload ./nhsvedic_style_lora.safetensors /workspace/lora/
