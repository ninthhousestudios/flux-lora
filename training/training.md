# LoRA Training Guide — NHS Style (nhsprom)

## Overview

Train a Flux Dev style LoRA using ai-toolkit on RunPod. 40 reference images (Midjourney), trigger word `nhsprom`.

## Cost & Time

| Item | Estimate |
|------|----------|
| GPU | A100 SXM 80GB (~$2/hr) |
| Setup time | ~10 min (clone, install, upgrade PyTorch, download model) |
| Training time | ~20-30 min (1500 steps) |
| **Total cost** | **~$1.00-$1.50** |

## Steps

### 1. Create RunPod Pod

- Go to runpod.io → GPU Cloud → Deploy
- GPU: **A100 SXM 80GB** (SXM is faster than PCIe)
- 1 GPU is sufficient
- Template: RunPod PyTorch 2.x (CUDA 12.x)
- Container disk: **50-80GB** (no volume needed)
- Start as **Jupyter Notebook** (gives web terminal + file browser)
- You will see "ALL data will be lost on Pod restart" — that's fine, download results before stopping

### 2. Create Tarballs (local machine)

```bash
cd /Users/josh/nhs

# Dataset — use COPYFILE_DISABLE to exclude macOS ._ metadata files
COPYFILE_DISABLE=1 tar czf lora/training_dataset.tar.gz -C lora/dataset .

# Scripts
tar czf lora/training_scripts.tar.gz -C lora/training setup.sh train.sh config.yaml
```

### 3. Upload to RunPod

- Use Jupyter file browser Upload button
- Upload both tarballs to the root (they'll land in `/root/`)

### 4. Extract & Setup

```bash
# Extract files
mkdir -p /workspace/dataset
tar xzf ~/training_dataset.tar.gz -C /workspace/dataset/
tar xzf ~/training_scripts.tar.gz -C /workspace/

# Set HuggingFace token (required for gated Flux Dev model)
export HF_TOKEN="hf_your_token_here"
use hf auth login to confirm you are logged in

# Run setup (clones ai-toolkit, installs deps, upgrades PyTorch)
bash /workspace/setup.sh
```

### 5. Train

```bash
bash /workspace/train.sh
```

Training will:
- Validate dataset (40 images, 40 captions)
- Load Flux Dev model
- Train for 1500 steps
- Generate sample images every 250 steps in `output/`
- Save LoRA checkpoints every 250 steps

### 6. Download Results

- Browse to `/workspace/ai-toolkit/output/nhsprom_style_lora/` in Jupyter file browser
- Download the `.safetensors` file — this is your trained LoRA
- Also grab sample images to review quality at different steps
- **Stop the pod** after downloading to stop charges

### 7. Use the LoRA

Upload `.safetensors` to HuggingFace, then use on Replicate:

```python
output = replicate.run(
    "lucataco/flux-dev-lora",
    input={
        "prompt": "nhsprom, a luminous yaksha guardian...",
        "hf_lora": "your-username/nhsprom-style-lora",
    }
)
```

## Issues We Hit & Fixes

### StableDiffusionPipeline loaded instead of Flux
- **Cause:** Missing `is_flux: true` in config.yaml model section
- **Fix:** Added `is_flux: true` under `model:` — tells ai-toolkit to use FluxPipeline

### `enable_gqa` error
- **Cause:** RunPod's default PyTorch 2.4.1 doesn't support `enable_gqa` kwarg in `scaled_dot_product_attention()`, but diffusers 0.37+ uses it
- **Fix:** Upgrade PyTorch: `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124`
- **Don't** downgrade diffusers — ai-toolkit needs newer diffusers for `WanTransformer3DModel` import

### `._` metadata files from macOS
- **Cause:** macOS tar includes `._` resource fork files, which ai-toolkit tries to read as images
- **Fix:** Use `COPYFILE_DISABLE=1` when creating tarballs, or delete them on the pod: `find /workspace/dataset -name '._*' -delete`
- **Impact:** Harmless — ai-toolkit skips them and finds the real images

### Warnings (safe to ignore)
- `add_prefix_space` tokenizer warning — cosmetic
- `torch_dtype is deprecated, use dtype` — cosmetic

## Config Reference

Key settings in `config.yaml`:

```yaml
model:
  name_or_path: "black-forest-labs/FLUX.1-dev"
  is_flux: true          # CRITICAL — without this, loads wrong pipeline
  quantize: false         # "true" saves VRAM; can set false on 80GB GPU

train:
  steps: 1500            # 1000-2000 for style LoRA
  lr: 1e-4               # safe default
  optimizer: adamw8bit
  noise_scheduler: flowmatch  # Flux uses flow matching, not DDPM
  dtype: bf16             # must be bf16 for Flux, not fp16

network:
  type: lora
  linear: 32             # rank — 32 is sweet spot for Flux style LoRA
  linear_alpha: 16       # typically rank / 2

sample:
  sampler: flowmatch     # must match noise_scheduler
  guidance_scale: 3.5
  sample_steps: 25
```
