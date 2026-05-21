# NHS LoRA Training

Train a Flux Dev style LoRA using ai-toolkit on RunPod.

## Estimates

| GPU | Time | Cost/hr | Total Cost |
|-----|------|---------|------------|
| A100 40GB | ~30 min | ~$1.50/hr | ~$0.75-$1.25 |
| A100 80GB | ~20 min | ~$2.00/hr | ~$0.65-$1.00 |
| RTX 4090 24GB | ~40 min | ~$0.70/hr | ~$0.45-$0.70 |

L40S actually works quite well. Seems as well as A100, half the cost.

Add 10-15 min for setup/downloads on first run.

## Steps

1. **Create RunPod pod**
   - Template: RunPod PyTorch 2.x
   - GPU: A100 40GB (recommended)
   - Container disk: 80GB+
   - Volume: 20GB+

2. **Upload files to pod**
   ```
   # Upload training scripts
   scp training/setup.sh training/train.sh training/config.yaml runpod:/workspace/

   # Upload dataset (images + captions)
   scp lora/*.png lora/*.txt runpod:/workspace/dataset/
   ```

3. **Run setup** (installs ai-toolkit, logs into HF)
   ```
   export HF_TOKEN="your_token"
   bash /workspace/setup.sh
   ```

4. **Run training**
   ```
   bash /workspace/train.sh
   ```

5. **Download results**
   - LoRA weights: `output/nhsprom_style_lora/*.safetensors`
   - Sample images generated every 250 steps in `output/`

## Training Parameters

- Trigger word: `nhsprom`
- Steps: 1500
- Learning rate: 1e-4
- LoRA rank: 32
- Resolution: 1024x1024
- Optimizer: AdamW8Bit
- Precision: bf16

## After Training

Upload the `.safetensors` file to HuggingFace, then use it for inference with `run_inference.py` or `run_batch_inference.py` (see `inference/` in this repo). These scripts use manual in-place weight injection — standard diffusers `load_lora_weights()` does not work with ai-toolkit-trained Flux LoRAs.

```bash
cd inference && uv sync
uv run run_inference.py -i prompts.md --lora /path/to/your_lora.safetensors --scale 2.0
```
