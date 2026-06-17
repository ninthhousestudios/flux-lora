"""Outpaint images to a wider aspect ratio using Flux.1-Fill-Dev.

Takes source images at 1024x1792 and extends them to 1400x1792 by generating
188px strips on each side, preserving the original content pixel-perfect.

Uses the nhsvedic LoRA during outpainting so the generated strips match the
style of the original images. Per-image prompts are pulled from manifest files.

Setup on RunPod:
  1. pip install uv
  2. uv sync
  3. uv run hf auth login  (or set HF_TOKEN env var)

Usage:
  uv run run_outpaint.py -i /workspace/nhsvedic-flux2
  uv run run_outpaint.py -i /workspace/nhsvedic-flux2 --lora /workspace/nhsvedic_style_lora.safetensors
  uv run run_outpaint.py -i /workspace/nhsvedic-flux2 --lora nhsvedic_style_lora.safetensors --scale 1.85
  uv run run_outpaint.py -i /workspace/nhsvedic-flux2 --width 1400 --overlap 48
"""

import argparse
import glob
import json
import os
import sys
import torch
from pathlib import Path
from PIL import Image
from safetensors.torch import load_file
from diffusers import FluxFillPipeline


SRC_WIDTH = 1024
SRC_HEIGHT = 1792
TARGET_WIDTH = 1400
TARGET_HEIGHT = 1792
STEPS = 28
GUIDANCE = 30
MASK_OVERLAP = 32

HF_LORA_REPO = "prometheus-en-croute/nhsvedic_lora"
DEFAULT_LORA_DIR = "/workspace/lora"
DEFAULT_OUTPUT = "/workspace/output/outpainted"

FALLBACK_PROMPTS = {
    "aditya-vivasvan-4_seed7501.png": (
        "nhsvedic A radiant woman standing beside her own dark silhouette that "
        "has peeled away and become a separate living figure. The bright woman is "
        "Samjna, clear consciousness, her skin luminous and her gaze focused like "
        "a beam of light on a single point, everything she looks at brilliantly "
        "lit, everything else in deep shadow. The dark double Chhaya mirrors her "
        "pose exactly but gazes in the opposite direction, tending to what the "
        "light cannot reach. Between them stands a blazing sun too intense to look "
        "at directly. Stark contrast of blinding focused light and soft encompassing "
        "shadow. Vedic painting style. No text."
    ),
}

GENERIC_PROMPT = (
    "nhsvedic Detailed illustration, vibrant colors, cosmic atmosphere, "
    "Vedic painting style. No text."
)


def resolve_lora(lora_arg: str | None) -> str | None:
    if lora_arg:
        if not os.path.exists(lora_arg):
            print(f"ERROR: LoRA not found: {lora_arg}")
            sys.exit(1)
        return lora_arg

    os.makedirs(DEFAULT_LORA_DIR, exist_ok=True)
    existing = glob.glob(
        os.path.join(DEFAULT_LORA_DIR, "**", "*.safetensors"), recursive=True
    )
    if existing:
        path = existing[0]
        print(f"Found cached LoRA: {path}", flush=True)
        return path

    print(f"Downloading LoRA from {HF_LORA_REPO}...", flush=True)
    try:
        from huggingface_hub import hf_hub_download, list_repo_files

        files = list_repo_files(HF_LORA_REPO)
        safetensors = [f for f in files if f.endswith(".safetensors")]
        if not safetensors:
            print(f"ERROR: No .safetensors files found in {HF_LORA_REPO}")
            sys.exit(1)

        path = hf_hub_download(HF_LORA_REPO, safetensors[0], local_dir=DEFAULT_LORA_DIR)
        print(f"  Downloaded to {path}", flush=True)
        return path
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Failed to download LoRA: {e}")
        sys.exit(1)


def apply_lora_inplace(pipe, lora_path: str, scale: float) -> int:
    lora_sd = load_file(lora_path)
    params = dict(pipe.transformer.named_parameters())
    applied = 0

    for a_key in sorted(k for k in lora_sd if "lora_A" in k):
        b_key = a_key.replace("lora_A", "lora_B")
        param_name = a_key.replace("transformer.", "", 1).replace(
            ".lora_A.weight", ".weight"
        )
        param = params.get(param_name)
        if param is None:
            continue
        lora_a = lora_sd[a_key].to(device=param.device, dtype=param.dtype)
        lora_b = lora_sd[b_key].to(device=param.device, dtype=param.dtype)
        param.data.add_((lora_b @ lora_a) * scale)
        applied += 1

    return applied


def load_prompts(input_dir: str) -> dict[str, str]:
    """Load per-image prompts from manifest JSON files in the input directory."""
    prompts = {}
    for manifest_path in sorted(glob.glob(os.path.join(input_dir, "manifest*.json"))):
        print(f"  Loading prompts from {os.path.basename(manifest_path)}", flush=True)
        with open(manifest_path) as f:
            manifest = json.load(f)
        for filename, meta in manifest.items():
            prompts[filename] = meta["prompt"]

    prompts.update(FALLBACK_PROMPTS)
    return prompts


def create_outpaint_inputs(
    src_image: Image.Image,
    target_width: int,
    target_height: int,
    overlap: int,
) -> tuple[Image.Image, Image.Image]:
    """Create the canvas and mask for outpainting.

    Returns (canvas, mask) where:
    - canvas: target-sized image with the source centered, black strips on sides
    - mask: white where the model should generate, black where it should keep
            with a soft overlap zone for seamless blending
    """
    src_w, src_h = src_image.size
    pad_left = (target_width - src_w) // 2
    pad_right = target_width - src_w - pad_left
    pad_top = (target_height - src_h) // 2
    pad_bottom = target_height - src_h - pad_top

    canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    canvas.paste(src_image, (pad_left, pad_top))

    # Mask: white = generate, black = keep
    mask = Image.new("L", (target_width, target_height), 0)
    mask_pixels = mask.load()

    for y in range(target_height):
        # Left strip
        for x in range(pad_left + overlap):
            if x < pad_left:
                mask_pixels[x, y] = 255
            else:
                # Gradient in overlap zone: 255 (generate) → 0 (keep)
                t = (x - pad_left) / overlap
                mask_pixels[x, y] = int(255 * (1 - t))

        # Right strip
        right_start = target_width - pad_right - overlap
        for x in range(right_start, target_width):
            if x >= target_width - pad_right:
                mask_pixels[x, y] = 255
            else:
                t = (x - right_start) / overlap
                mask_pixels[x, y] = int(255 * t)

        # Top strip (if padding vertically)
        if pad_top > 0:
            for x in range(target_width):
                for y2 in range(pad_top + overlap):
                    if y2 < pad_top:
                        mask_pixels[x, y2] = 255
                    else:
                        t = (y2 - pad_top) / overlap
                        val = int(255 * (1 - t))
                        mask_pixels[x, y2] = max(mask_pixels[x, y2], val)

        # Bottom strip (if padding vertically)
        if pad_bottom > 0:
            for x in range(target_width):
                bottom_start = target_height - pad_bottom - overlap
                for y2 in range(bottom_start, target_height):
                    if y2 >= target_height - pad_bottom:
                        mask_pixels[x, y2] = 255
                    else:
                        t = (y2 - bottom_start) / overlap
                        val = int(255 * t)
                        mask_pixels[x, y2] = max(mask_pixels[x, y2], val)

    return canvas, mask


def main():
    parser = argparse.ArgumentParser(
        description="Outpaint nhsvedic images to wider aspect ratio using Flux.1-Fill-Dev"
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Directory containing source PNG images and manifest JSON files",
    )
    parser.add_argument(
        "--lora",
        default=None,
        help="Path to LoRA safetensors file (auto-downloads if omitted)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.85,
        help="LoRA scale factor (default: 1.85, matching original generation)",
    )
    parser.add_argument("--no-lora", action="store_true", help="Run without any LoRA")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=TARGET_WIDTH,
        help=f"Target width (default: {TARGET_WIDTH})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=TARGET_HEIGHT,
        help=f"Target height (default: {TARGET_HEIGHT})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=MASK_OVERLAP,
        help=f"Mask overlap in pixels for blending (default: {MASK_OVERLAP})",
    )
    parser.add_argument(
        "--steps", type=int, default=STEPS, help=f"Inference steps (default: {STEPS})"
    )
    parser.add_argument(
        "--guidance",
        type=float,
        default=GUIDANCE,
        help=f"Guidance scale (default: {GUIDANCE})",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Max images to process, 0=all (default: 0)"
    )
    parser.add_argument(
        "--offload",
        action="store_true",
        help="Use CPU offload to reduce VRAM usage (slower, fits on 48GB cards)",
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Save canvas and mask images for debugging",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input):
        print(f"ERROR: Input directory not found: {args.input}")
        sys.exit(1)

    # Find source images
    src_images = sorted(glob.glob(os.path.join(args.input, "*.png")))
    src_images = [p for p in src_images if "manifest" not in os.path.basename(p)]
    if not src_images:
        print(f"ERROR: No PNG images found in {args.input}")
        sys.exit(1)

    # Load per-image prompts
    prompts = load_prompts(args.input)

    # Skip already-generated images
    os.makedirs(args.output, exist_ok=True)
    pending = [
        p
        for p in src_images
        if not os.path.exists(os.path.join(args.output, os.path.basename(p)))
    ]

    if args.limit > 0:
        pending = pending[: args.limit]

    if not pending:
        print("All images already exist. Nothing to do.")
        return

    # Report
    print(f"Source: {args.input}", flush=True)
    print(f"Output: {args.output}", flush=True)
    print(f"Target: {args.width}x{args.height}", flush=True)
    print(f"Overlap: {args.overlap}px", flush=True)
    print(f"Images: {len(pending)} pending ({len(src_images)} total)", flush=True)

    missing_prompts = [
        os.path.basename(p) for p in pending if os.path.basename(p) not in prompts
    ]
    if missing_prompts:
        print(
            f"WARNING: {len(missing_prompts)} images have no prompt, using generic:",
            flush=True,
        )
        for name in missing_prompts:
            print(f"  {name}", flush=True)
    print(flush=True)

    # Resolve LoRA
    lora_path = None
    if not args.no_lora:
        lora_path = resolve_lora(args.lora)

    # Load pipeline
    print("Loading Flux Fill Dev pipeline...", flush=True)
    pipe = FluxFillPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-Fill-dev",
        torch_dtype=torch.bfloat16,
    )
    if args.offload:
        pipe.enable_model_cpu_offload()
        print("  Pipeline loaded (CPU offload enabled).", flush=True)
    else:
        pipe = pipe.to("cuda")
        print("  Pipeline loaded.", flush=True)

    if lora_path:
        print(f"Applying LoRA weights in-place (scale={args.scale})...", flush=True)
        applied = apply_lora_inplace(pipe, lora_path, args.scale)
        print(f"  Applied to {applied} layers.", flush=True)
    print(flush=True)

    # Process images
    for i, src_path in enumerate(pending):
        name = os.path.basename(src_path)
        prompt = prompts.get(name, GENERIC_PROMPT)

        print(f"[{i + 1}/{len(pending)}] {name}", flush=True)
        print(f"  prompt: {prompt[:80]}...", flush=True)

        src_image = Image.open(src_path).convert("RGB")
        src_w, src_h = src_image.size

        if src_w == args.width and src_h == args.height:
            print("  already at target size, skipping", flush=True)
            continue

        canvas, mask = create_outpaint_inputs(
            src_image, args.width, args.height, args.overlap
        )

        if args.save_masks:
            debug_dir = os.path.join(args.output, "debug")
            os.makedirs(debug_dir, exist_ok=True)
            canvas.save(
                os.path.join(debug_dir, f"{name.replace('.png', '_canvas.png')}")
            )
            mask.save(os.path.join(debug_dir, f"{name.replace('.png', '_mask.png')}"))

        generator = torch.Generator("cuda").manual_seed(args.seed)

        result = pipe(
            prompt=prompt,
            image=canvas,
            mask_image=mask,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=generator,
        ).images[0]

        out_path = os.path.join(args.output, name)
        result.save(out_path)
        print(f"  saved → {out_path}", flush=True)

    print(f"\nDone! {len(pending)} images outpainted to {args.output}/", flush=True)


if __name__ == "__main__":
    main()
