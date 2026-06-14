"""Batch image generation with Flux1Dev — preview workflow.

Generates multiple images per prompt in a single GPU forward pass at lower
resolution. Pick favorites, then regen at full res with run_inference.py.

Each image filename includes the seed, and a manifest.json maps every image
back to its prompt + generation params for easy regen.

Supports zero, one, or two LoRAs with independent scale control.

Setup on RunPod:
  1. pip install uv
  2. uv sync
  3. uv run hf auth login  (or set HF_TOKEN env var)

Usage:
  uv run run_batch_inference.py -i prompts.md
  uv run run_batch_inference.py -i prompts.md --lora nhsvedic_style_lora.safetensors
  uv run run_batch_inference.py -i prompts.md --lora nhsvedic_style_lora.safetensors --batch 4
  uv run run_batch_inference.py -i prompts.md --lora nhsvedic_style_lora.safetensors --lora2 ammadevi.safetensors --scale2 1.0
"""

import argparse
import json
import random
import os
import sys
import torch
from pathlib import Path

from run_inference import (
    resolve_lora,
    apply_lora_inplace,
    parse_prompts,
    STEPS,
    GUIDANCE,
    HF_LORA_REPO,
)

PREVIEW_WIDTH = 1200
PREVIEW_HEIGHT = 1536
BASE_SEED = random.randrange(1, 1000)
DEFAULT_OUTPUT = "/workspace/output"


def main():
    parser = argparse.ArgumentParser(
        description="Batch preview generation on Flux1Dev (optional LoRA)"
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Input prompt file (markdown)"
    )
    parser.add_argument(
        "--lora", required=False, help="Path to primary nhsvedic LoRA safetensors file"
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=2.0,
        help="Primary LoRA scale factor (default: 2.0)",
    )
    parser.add_argument(
        "--lora2",
        default=None,
        help="Path to second LoRA safetensors file (e.g. ammadevi)",
    )
    parser.add_argument(
        "--scale2",
        type=float,
        default=1.0,
        help="Second LoRA scale factor (default: 1.0)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Images per prompt, generated in one GPU pass (default: 4)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max prompts to process, 0=all (default: 0)",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=PREVIEW_WIDTH,
        help=f"Image width (default: {PREVIEW_WIDTH})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=PREVIEW_HEIGHT,
        help=f"Image height (default: {PREVIEW_HEIGHT})",
    )
    parser.add_argument(
        "--steps", type=int, default=STEPS, help=f"Inference steps (default: {STEPS})"
    )
    parser.add_argument(
        "--seed", type=int, default=BASE_SEED, help=f"Base seed (default: {BASE_SEED})"
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Prompt file not found: {args.input}")
        sys.exit(1)

    lora_path = None
    if args.lora:
        lora_path = resolve_lora(args.lora)
    lora2_path = None
    if args.lora2:
        lora2_path = resolve_lora(args.lora2)

    entries = parse_prompts(args.input)
    if not entries:
        print(f"ERROR: No prompts found in {args.input}")
        sys.exit(1)

    if args.limit > 0:
        entries = entries[: args.limit]

    # Output dir — includes LoRA name(s) so different checkpoints don't collide
    input_stem = Path(args.input).stem
    if lora_path:
        lora_stem = Path(lora_path).stem
        dir_name = (
            f"batch_{input_stem}_s{args.scale}_{args.width}x{args.height}_{lora_stem}"
        )
    else:
        dir_name = f"batch_{input_stem}_{args.width}x{args.height}"
    if lora2_path:
        lora2_stem = Path(lora2_path).stem
        dir_name += f"+{lora2_stem}_s{args.scale2}"
    run_dir = os.path.join(args.output, dir_name)
    os.makedirs(run_dir, exist_ok=True)

    # Load or create manifest
    manifest_path = os.path.join(run_dir, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    else:
        manifest = {}

    # Compute seeds for each prompt and check what's already done
    pending = []
    for entry in entries:
        seeds = [
            args.seed + hash(entry["id"]) % 10000 + j * 1000 for j in range(args.batch)
        ]
        filenames = [f"{entry['id']}_seed{s}.png" for s in seeds]
        if all(os.path.exists(os.path.join(run_dir, fn)) for fn in filenames):
            continue
        pending.append({"entry": entry, "seeds": seeds, "filenames": filenames})

    if not pending:
        print("All images already exist. Nothing to do.")
        return

    total_images = len(pending) * args.batch
    print(f"Prompt file: {args.input}", flush=True)
    if args.lora:
        print(f"LoRA: {lora_path} (scale={args.scale})", flush=True)
    if lora2_path:
        print(f"LoRA2: {lora2_path} (scale={args.scale2})", flush=True)
    print(f"Output: {run_dir}", flush=True)
    print(f"Prompts: {len(pending)} pending ({len(entries)} total)", flush=True)
    print(f"Images: {total_images} ({args.batch} per prompt, batched)", flush=True)
    print(f"Size: {args.width}x{args.height}, Steps: {args.steps}", flush=True)
    print(flush=True)

    # Load pipeline
    print("Loading Flux Dev pipeline...", flush=True)
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    print("  Pipeline loaded.", flush=True)

    # Apply primary LoRA
    if args.lora:
        print(f"Applying nhsvedic LoRA in-place (scale={args.scale})...", flush=True)
        applied = apply_lora_inplace(pipe, lora_path, args.scale)
        print(f"  Applied to {applied} layers.", flush=True)

    # Apply second LoRA if specified
    if lora2_path:
        print(f"Applying second LoRA in-place (scale={args.scale2})...", flush=True)
        applied2 = apply_lora_inplace(pipe, lora2_path, args.scale2)
        print(f"  Applied to {applied2} layers.", flush=True)
    print(flush=True)

    # Generate
    for i, item in enumerate(pending):
        entry = item["entry"]
        seeds = item["seeds"]
        filenames = item["filenames"]
        prompt = entry["prompt"]

        print(f"[{i + 1}/{len(pending)}] {entry['id']}", flush=True)
        print(f"  {prompt[:80]}...", flush=True)

        # Build batch: same prompt repeated, different generators
        prompts = [prompt] * args.batch
        generators = [torch.Generator("cuda").manual_seed(s) for s in seeds]

        images = pipe(
            prompts,
            num_inference_steps=args.steps,
            guidance_scale=GUIDANCE,
            width=args.width,
            height=args.height,
            generator=generators,
        ).images

        for img, fn, seed in zip(images, filenames, seeds):
            out_path = os.path.join(run_dir, fn)
            img.save(out_path)
            entry_manifest = {
                "id": entry["id"],
                "prompt": prompt,
                "seed": seed,
                "width": args.width,
                "height": args.height,
                "steps": args.steps,
                "guidance": GUIDANCE,
            }
            if lora_path:
                entry_manifest["lora"] = str(lora_path)
                entry_manifest["scale"] = args.scale
            if lora2_path:
                entry_manifest["lora2"] = str(lora2_path)
                entry_manifest["scale2"] = args.scale2
            manifest[fn] = entry_manifest

        # Write manifest after each prompt (crash-safe)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(
            f"  saved {args.batch} images (seeds: {', '.join(str(s) for s in seeds)})",
            flush=True,
        )

    print(f"\nDone! {total_images} images saved to {run_dir}/", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
