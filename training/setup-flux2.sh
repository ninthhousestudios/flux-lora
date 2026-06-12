#!/bin/bash
# RunPod setup for FLUX.2-Klein LoRA training with ai-toolkit
#
# Prerequisites:
#   - RunPod GPU pod with RTX 4090 24GB / L40S / A100
#   - Template: RunPod PyTorch 2.x (CUDA 12.x)
#   - Disk: 80GB+ container disk, 20GB+ volume
#
# Usage:
#   1. Start a RunPod pod
#   2. Upload this script + config-flux2-klein.yaml + your dataset
#   3. Run: bash setup-flux2.sh
#   4. Then: bash train.sh

set -e

echo "=== NHS LoRA Training Setup (FLUX.2-Klein) ==="

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
unset HF_HUB_ENABLE_HF_TRANSFER

cd /workspace
if [ ! -d "ai-toolkit" ]; then
    echo "Cloning ai-toolkit..."
    git clone https://github.com/ostris/ai-toolkit.git
    cd ai-toolkit
    git submodule update --init --recursive
else
    echo "Updating ai-toolkit..."
    cd ai-toolkit
    git pull
    git submodule update --init --recursive
fi

echo "Installing dependencies..."
pip install -r requirements.txt

echo "Upgrading PyTorch, TorchVision, TorchAudio, and diffusers for FLUX.2 compatibility..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.38.0"

echo "Verifying Torch/TorchVision/TorchAudio/Transformers imports..."
python - <<'PY'
import torch
import torchvision
import torchaudio
from transformers import T5EncoderModel

print(f"torch {torch.__version__}")
print(f"torchvision {torchvision.__version__}")
print(f"torchaudio {torchaudio.__version__}")
print(f"T5EncoderModel {T5EncoderModel.__name__}")
PY

echo ""
echo "=== HuggingFace Login ==="
echo "You need a HF token with access to black-forest-labs/FLUX.2-klein-base-9B"
echo "Get one at: https://huggingface.co/settings/tokens"
echo ""
if [ -n "$HF_TOKEN" ]; then
    hf auth login --token "$HF_TOKEN"
    echo "Logged in with HF_TOKEN env var"
else
    echo "Set HF_TOKEN env var or run: huggingface-cli login"
fi

echo ""
echo "=== Qwen3 Text Encoder Download ==="
echo "Downloading Qwen/Qwen3-8B into the HuggingFace cache..."
hf download Qwen/Qwen3-8B

echo ""
echo "=== FLUX.2-Klein Model Download ==="
MODEL_DIR="/workspace/models/flux2-klein-base"
MODEL_FILE="$MODEL_DIR/flux-2-klein-base-9b.safetensors"
mkdir -p "$MODEL_DIR"
if [ -f "$MODEL_FILE" ]; then
    echo "Found existing model checkpoint: $MODEL_FILE"
else
    echo "Downloading FLUX.2-Klein single-file checkpoint..."
    hf download black-forest-labs/FLUX.2-klein-base-9B \
        flux-2-klein-base-9b.safetensors \
        --local-dir "$MODEL_DIR"
fi

echo ""
echo "=== Dataset Setup ==="
mkdir -p /workspace/dataset

FILE_COUNT=$(ls /workspace/dataset/*.png 2>/dev/null | wc -l)
if [ "$FILE_COUNT" -gt 0 ]; then
    echo "Found $FILE_COUNT images in /workspace/dataset/"
else
    echo "No images found in /workspace/dataset/"
    echo "Upload your images (.png) and captions (.txt) to /workspace/dataset/"
fi

cp /workspace/config-flux2-klein.yaml /workspace/config.yaml 2>/dev/null || true
cp /workspace/config-flux2-klein.yaml /workspace/ai-toolkit/config.yaml 2>/dev/null || true

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "  1. Upload images + captions to /workspace/dataset/"
echo "  2. Run: bash /workspace/train.sh"
