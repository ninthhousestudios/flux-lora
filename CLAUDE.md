# NHS Style LoRA

## Inference: manual LoRA injection (IMPORTANT)

**Neither Replicate nor diffusers' `load_lora_weights()` works** with ai-toolkit-trained Flux LoRAs. The LoRA loads without errors but has zero visible effect.

**Working method:** Manual in-place weight injection. Load safetensors, compute `B @ A`, add directly to transformer parameters:

```python
from safetensors.torch import load_file

lora_sd = load_file("/workspace/nhsvedic_style_lora.safetensors")
params = dict(pipe.transformer.named_parameters())

for a_key in sorted(k for k in lora_sd if "lora_A" in k):
    b_key = a_key.replace("lora_A", "lora_B")
    param_name = a_key.replace("transformer.", "", 1).replace(".lora_A.weight", ".weight")
    param = params.get(param_name)
    if param is None:
        continue
    lora_a = lora_sd[a_key].to(device=param.device, dtype=param.dtype)
    lora_b = lora_sd[b_key].to(device=param.device, dtype=param.dtype)
    param.data.add_((lora_b @ lora_a) * scale)
```

**Scale:** 2.0 is the sweet spot. 0.5 (alpha/rank) = invisible. 3.0+ = loses coherence. 5.0 = noise.

**Key detail:** Strip `transformer.` prefix from LoRA keys to match pipeline parameter names. LoRA is applied once at startup, then all images use the baked-in weights.

## Datasets

- **nhsvedic** (27 images) → `dataset-nhsvedic/` — flat cel-shaded, crimson/black/orange
- **nhsglow** (22 images) → `dataset-nhsglow/` — painterly, psychedelic blue/cyan/purple/magenta

## Training config

`training/config.yaml` — rank 32, alpha 16, lr 1e-4, caption dropout 0.1. nhsvedic best at 2750-3000 steps.

## Captioning rule

Trigger word + factual content description only. Do NOT describe the style — let the trigger word bind to the style.
