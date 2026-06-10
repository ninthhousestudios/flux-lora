# NHS Image Generation

Scripts for generating and training style LoRAs, designed to run on RunPod GPU pods.

Three model targets:
- **Flux.1 Dev** (current, production) — [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- **FLUX.2 Klein 9B** (experimental) — [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
- **Qwen-Image 2.0** (experimental) — [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image)

Flux1 LoRAs are **not compatible** with Flux2 or Qwen-Image — different architectures, different VAEs, different text encoders. Each model requires its own trained LoRA.

## Structure

```
inference/              Flux1Dev inference (production)
  run_inference.py          Single-image generation, .md and .json input
  run_batch_inference.py    Batch previews (multiple seeds per prompt)
  pyproject.toml            Python deps (diffusers <0.33, torch <2.7)

inference-flux2/        FLUX.2-Klein-9B inference (experimental)
  run_inference.py          Same prompt formats, manual LoRA injection
  pyproject.toml            Python deps (diffusers >=0.38, torch >=2.6)

inference-qwen/         Qwen-Image 2.0 inference (experimental)
  run_inference.py          Same prompt formats, load_lora_weights() + manual fallback
  pyproject.toml            Python deps (diffusers >=0.38, torch >=2.6)

training/               LoRA training with ai-toolkit (RunPod)
  config.yaml               Flux1Dev training config
  config-flux2-klein.yaml   FLUX.2-Klein-9B training config
  config-qwen-image.yaml    Qwen-Image 2.0 training config
  setup.sh                  Flux1Dev pod setup
  setup-flux2.sh            FLUX.2 pod setup (PyTorch 2.6, diffusers >=0.38)
  setup-qwen.sh             Qwen-Image pod setup
  train.sh                  Launches training run (shared, model-agnostic)

docs/                   Reference docs
  prompt-formats.md         Input file format spec (.md and .json)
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
# Flux1Dev (production)
scp training/setup.sh training/train.sh training/config.yaml runpod:/workspace/

# FLUX.2-Klein (experimental)
scp training/setup-flux2.sh training/train.sh training/config-flux2-klein.yaml runpod:/workspace/

# Qwen-Image (experimental)
scp training/setup-qwen.sh training/train.sh training/config-qwen-image.yaml runpod:/workspace/

# Then on the pod (same for all models)
scp dataset/*.png dataset/*.txt runpod:/workspace/dataset/
export HF_TOKEN="your_token"
bash /workspace/setup*.sh        # whichever setup script you uploaded
bash /workspace/train.sh
```

See `training/README.md` for GPU cost estimates and full instructions.

## Quick start (inference — FLUX.2 / Qwen)

```bash
pip install uv
cd inference-flux2 && uv sync    # or inference-qwen

# Bare model, no LoRA
uv run run_inference.py -i prompts.md

# With LoRA
uv run run_inference.py -i prompts.md --lora /workspace/nhsvedic_flux2.safetensors --scale 2.0

# Qwen-Image: use --cfg to control true_cfg_scale (default 4.0)
cd ../inference-qwen && uv sync
uv run run_inference.py -i prompts.md --lora /workspace/nhsvedic_qwen.safetensors --cfg 4.0

# Qwen-Image: if load_lora_weights() silently fails, try manual injection
uv run run_inference.py -i prompts.md --lora nhsvedic_qwen.safetensors --inject-mode manual
```

## LoRA injection

Standard diffusers `load_lora_weights()` does not work with ai-toolkit-trained Flux LoRAs (loads without error but has no visible effect). The Flux1Dev and Flux2 scripts use manual in-place weight injection instead — see `inference/run_inference.py:apply_lora_inplace()`.

The Qwen-Image script tries `load_lora_weights()` first (which may work for Qwen since diffusers has native support), with `--inject-mode manual` as a fallback.

## Things to verify on first run (Flux2 / Qwen)

These scripts were written before testing on actual hardware. The following may need adjustment:

- **ai-toolkit model type flag:** The Flux2 config uses `is_flux: true`. ai-toolkit may require `is_flux2: true` or auto-detect from the model path. The Qwen config omits `is_flux` entirely — ai-toolkit may need an explicit model type flag. Check ai-toolkit docs/changelog for current config format.

- **LoRA key prefix (Flux2):** Manual injection strips `transformer.` from LoRA keys to match pipeline params. If 0 layers match on Flux2, the script prints diagnostic output. Compare LoRA key names against `pipe.transformer.named_parameters()` to find the right prefix.

- **LoRA scale sweet spot:** 2.0 is the starting default (proven on Flux1). Optimal scale will differ per model — start there and sweep 1.0–3.0.

- **Qwen-Image LoRA loading:** If `load_lora_weights()` silently fails (style has no visible effect), try `--inject-mode manual`. If manual also shows 0 matched layers, the key mapping needs adjustment.

- **Training step count:** Configs default to 3000 steps. Flux2 reportedly converges faster than Flux1 (where nhsvedic was best at 2750–3000). Check sample outputs at save checkpoints (every 250 steps) and stop early if it converges sooner.

- **VRAM:** Flux2-Klein-9B needs ~22GB; Qwen-Image needs ~24GB. Both fit a 4090/L40S but are tight. If OOM, try `quantize: true` in the training config or reduce resolution.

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
