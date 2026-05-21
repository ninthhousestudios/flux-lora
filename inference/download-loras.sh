#!/usr/bin/env bash
# Download all LoRAs from HuggingFace to /workspace/lora/
# Run on RunPod: bash download-loras.sh

set -euo pipefail

DEST="/workspace/lora"
mkdir -p "$DEST"

REPOS=(
  "prometheus-en-croute/nhsvedic_lora"
)

for repo in "${REPOS[@]}"; do
  name="${repo##*/}"
  echo "Downloading $repo ..."
  uv run hf download "$repo" --local-dir "$DEST/$name" --include "*.safetensors"
  echo "  -> $DEST/$name/"
done

echo ""
echo "Done. LoRA files:"
find "$DEST" -name "*.safetensors" -printf "  %p\n"
