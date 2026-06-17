#!/bin/bash
# RunPod setup script for Flux LoRA training with ai-toolkit
#
# Prerequisites:
#   - RunPod GPU pod with A100 40GB (or 4090 24GB)
#   - Template: RunPod PyTorch 2.x (CUDA 12.x)
#   - Disk: 80GB+ container disk, 20GB+ volume
#
# Usage:
#   1. Start a RunPod pod
#   2. Open terminal
#   3. Upload this script + config.yaml + your dataset
#   4. Run: bash setup.sh
#   5. Then: bash train.sh

set -e

echo "=== NHS LoRA Training Setup ==="

# Install ai-toolkit
echo "Cloning ai-toolkit..."
cd /workspace
if [ ! -d "ai-toolkit" ]; then
    git clone https://github.com/ostris/ai-toolkit.git
    cd ai-toolkit
    git submodule update --init --recursive
else
    cd ai-toolkit
    git pull
    git submodule update --init --recursive
fi

pip install uv
uv venv
source .venv/bin/activate
echo "Installing dependencies..."
uv pip install -r requirements.txt

# Fix PyTorch version — ai-toolkit + diffusers need PyTorch 2.5+ for enable_gqa support.
# Install the matched torchvision/torchaudio wheels too; ai-toolkit imports torchaudio
# unconditionally through toolkit.config_modules.
echo "Upgrading PyTorch stack for Flux compatibility..."
uv pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

echo "Verifying Torch/TorchVision/TorchAudio imports..."
python - <<'PY'
import torch
import torchvision
import torchaudio

print(f"torch {torch.__version__}")
print(f"torchvision {torchvision.__version__}")
print(f"torchaudio {torchaudio.__version__}")
PY

# Login to HuggingFace (needed for gated Flux Dev model)
echo ""
echo "=== HuggingFace Login ==="
echo "You need a HF token with access to black-forest-labs/FLUX.1-dev"
echo "Get one at: https://huggingface.co/settings/tokens"
echo ""
if [ -n "$HF_TOKEN" ]; then
    huggingface-cli login --token "$HF_TOKEN"
    echo "Logged in with HF_TOKEN env var"
else
    echo "Set HF_TOKEN env var or run: huggingface-cli login"
fi

# Prepare dataset directory
echo ""
echo "=== Dataset Setup ==="
mkdir -p /workspace/dataset

# Check if dataset is already populated
FILE_COUNT=$(ls /workspace/dataset/*.png 2>/dev/null | wc -l)
if [ "$FILE_COUNT" -gt 0 ]; then
    echo "Found $FILE_COUNT images in /workspace/dataset/"
else
    echo "No images found in /workspace/dataset/"
    echo "Upload your images (.png) and captions (.txt) to /workspace/dataset/"
    echo "You can use: rsync, scp, or the RunPod file browser"
fi

# Copy config
cp /workspace/config.yaml /workspace/ai-toolkit/config.yaml 2>/dev/null || true

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "  1. Upload images + captions to /workspace/dataset/"
echo "  2. Run: bash /workspace/train.sh"
