#!/bin/bash
# Run the LoRA training
#
# Usage: bash train.sh
#
# Make sure setup.sh has been run first and dataset is in /workspace/dataset/

set -e

echo "=== NHS LoRA Training ==="

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
unset HF_HUB_ENABLE_HF_TRANSFER

# Verify dataset
IMG_COUNT=$(ls /workspace/dataset/*.png 2>/dev/null | wc -l)
TXT_COUNT=$(ls /workspace/dataset/*.txt 2>/dev/null | wc -l)

echo "Dataset: $IMG_COUNT images, $TXT_COUNT captions"

if [ "$IMG_COUNT" -eq 0 ]; then
    echo "ERROR: No images found in /workspace/dataset/"
    echo "Upload your .png and .txt files first."
    exit 1
fi

if [ "$IMG_COUNT" -ne "$TXT_COUNT" ]; then
    echo "WARNING: Image count ($IMG_COUNT) != caption count ($TXT_COUNT)"
    echo "Every .png should have a matching .txt caption file."
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Run training
MODEL_PATH=$(python - <<'PY'
import yaml

with open("/workspace/config.yaml", "r") as f:
    config = yaml.safe_load(f)

print(config["config"]["process"][0]["model"]["name_or_path"])
PY
)

if [[ "$MODEL_PATH" == /workspace/* && ! -e "$MODEL_PATH" ]]; then
    echo "ERROR: Config model path does not exist:"
    echo "  $MODEL_PATH"
    echo ""
    echo "Expected FLUX.2-Klein model directory or checkpoint:"
    echo "  /workspace/models/flux2-klein-base"
    echo "  /workspace/models/flux2-klein-base/flux-2-klein-base-9b.safetensors"
    echo ""
    echo "Run setup-flux2.sh or download the model files before training."
    exit 1
fi

if [[ -d "$MODEL_PATH" && ! -f "$MODEL_PATH/flux-2-klein-base-9b.safetensors" ]]; then
    echo "ERROR: FLUX.2-Klein model directory is incomplete:"
    echo "  $MODEL_PATH"
    echo ""
    echo "Missing:"
    echo "  $MODEL_PATH/flux-2-klein-base-9b.safetensors"
    echo ""
    echo "Download the single-file checkpoint or set name_or_path directly to it."
    exit 1
fi

cd /workspace/ai-toolkit
echo ""
echo "Starting training... (estimated 2-2.5 hours on A100 80GB)"
echo "Sample images will be saved every 250 steps to output/"
echo ""

uv run python run.py /workspace/config.yaml

echo ""
echo "=== Training Complete ==="
echo ""
echo "Output LoRA weights are in: /workspace/ai-toolkit/output/nhsprom_style_lora/"
echo ""
echo "To download the LoRA:"
echo "  - Use RunPod file browser"
echo "  - Or: scp the output directory to your local machine"
echo "  - The .safetensors file is what you need for inference"
echo ""
echo "To test on Replicate:"
echo "  - Upload .safetensors to HuggingFace"
echo "  - Use flux-dev-lora model with lora_url pointing to your weights"
