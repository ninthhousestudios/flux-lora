#!/bin/bash
# Run the LoRA training
#
# Usage: bash train.sh
#
# Make sure setup.sh has been run first and dataset is in /workspace/dataset/

set -e

echo "=== NHS LoRA Training ==="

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
cd /workspace/ai-toolkit
echo ""
echo "Starting training... (estimated 2-2.5 hours on A100 80GB)"
echo "Sample images will be saved every 250 steps to output/"
echo ""

python run.py /workspace/config.yaml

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
