"""SD 1.5 tiled upscaling with ControlNet Tile for oracle-card art.

DreamShaper 8 + ControlNet Tile at low denoise — enhances detail while
preserving the original composition.  Three source sizes:

  1024x1792  ->  2048x3584  (2x, one pass)
  1200x1536  ->  2400x3072  (2x, one pass)
   512x500   ->  2048x2000  (4x, two passes of 2x)

Setup on RunPod:
  1. pip install uv
  2. uv sync
  3. uv run python run_upscale.py --input /workspace/to-upscale

Usage:
  uv run python run_upscale.py --input /workspace/to-upscale
  uv run python run_upscale.py --input /workspace/to-upscale --output /workspace/upscaled
  uv run python run_upscale.py --input /workspace/to-upscale --denoise 0.30 --tile-size 512
  uv run python run_upscale.py --input /workspace/to-upscale --dirs 512x500
  uv run python run_upscale.py --input /workspace/to-upscale --resume
"""

import argparse
import json
import sys
import time
import torch
import numpy as np
from pathlib import Path
from PIL import Image

from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetImg2ImgPipeline,
    UniPCMultistepScheduler,
)

CHECKPOINT = "Lykon/dreamshaper-8"
CONTROLNET_TILE = "lllyasviel/control_v11f1e_sd15_tile"

DEFAULT_TILE_SIZE = 768
DEFAULT_OVERLAP = 128
DEFAULT_DENOISE = 0.28
DEFAULT_CN_SCALE = 0.85
DEFAULT_STEPS = 25
DEFAULT_GUIDANCE = 7.0
DEFAULT_OUTPUT = "/workspace/upscaled"

POSITIVE_PROMPT = "masterpiece, best quality, highly detailed, sharp focus"
NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, pixelated, noise, artifacts, jpeg artifacts"
)

UPSCALE_CONFIG = {
    "1024x1792": {"scale": 2, "passes": 1},
    "1200x1536": {"scale": 2, "passes": 1},
    "512x500": {"scale": 2, "passes": 2},
}


def load_pipeline(device="cuda"):
    print(f"Loading ControlNet: {CONTROLNET_TILE}", flush=True)
    controlnet = ControlNetModel.from_pretrained(
        CONTROLNET_TILE, torch_dtype=torch.float16
    )

    print(f"Loading checkpoint: {CHECKPOINT}", flush=True)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        CHECKPOINT,
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    return pipe


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------


def _tile_positions(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))
    if positions[-1] + tile_size < length:
        positions.append(length - tile_size)
    return sorted(set(positions))


def _gradient_mask(h, w, overlap):
    """2D blend mask — linear ramp over *overlap* pixels at every edge."""
    mask_h = np.ones(h, dtype=np.float64)
    mask_w = np.ones(w, dtype=np.float64)
    if overlap > 0:
        ramp = np.linspace(1.0 / (overlap + 1), 1.0, overlap)
        mask_h[:overlap] = np.minimum(mask_h[:overlap], ramp)
        mask_h[-overlap:] = np.minimum(mask_h[-overlap:], ramp[::-1])
        mask_w[:overlap] = np.minimum(mask_w[:overlap], ramp)
        mask_w[-overlap:] = np.minimum(mask_w[-overlap:], ramp[::-1])
    return (mask_h[:, None] * mask_w[None, :])[:, :, None]


def process_tiles(
    pipe,
    image,
    tile_size,
    overlap,
    denoise,
    cn_scale,
    steps,
    guidance,
    seed,
    prompt,
    neg_prompt,
):
    w, h = image.size

    # Pad to tile_size if image is smaller (reflects at edges)
    pad_w = max(0, tile_size - w)
    pad_h = max(0, tile_size - h)
    if pad_w > 0 or pad_h > 0:
        arr = np.array(image)
        arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        image = Image.fromarray(arr)
        w, h = image.size

    result = np.zeros((h, w, 3), dtype=np.float64)
    weights = np.zeros((h, w, 1), dtype=np.float64)

    xs = _tile_positions(w, tile_size, overlap)
    ys = _tile_positions(h, tile_size, overlap)
    total = len(xs) * len(ys)
    mask = _gradient_mask(tile_size, tile_size, overlap)

    print(f"    {len(xs)}x{len(ys)} = {total} tiles", flush=True)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    idx = 0
    for y in ys:
        for x in xs:
            idx += 1
            tile = image.crop((x, y, x + tile_size, y + tile_size))

            out = pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                image=tile,
                control_image=tile,
                strength=denoise,
                controlnet_conditioning_scale=cn_scale,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=gen,
            ).images[0]

            tile_np = np.array(out).astype(np.float64)
            result[y : y + tile_size, x : x + tile_size] += tile_np * mask
            weights[y : y + tile_size, x : x + tile_size] += mask

            if idx % 10 == 0 or idx == total:
                print(f"      tile {idx}/{total}", flush=True)

    result = (result / np.maximum(weights, 1e-8)).clip(0, 255).astype(np.uint8)
    orig_w = w - pad_w
    orig_h = h - pad_h
    return Image.fromarray(result[:orig_h, :orig_w])


# ---------------------------------------------------------------------------
# Per-image upscale (handles multi-pass)
# ---------------------------------------------------------------------------


def upscale_one(pipe, img, scale, passes, args):
    for p in range(passes):
        if passes > 1:
            print(f"    pass {p + 1}/{passes}", flush=True)

        target_w = ((img.width * scale + 7) // 8) * 8
        target_h = ((img.height * scale + 7) // 8) * 8
        upscaled = img.resize((target_w, target_h), Image.LANCZOS)
        print(f"    lanczos {img.size} -> {upscaled.size}", flush=True)

        img = process_tiles(
            pipe,
            upscaled,
            tile_size=args.tile_size,
            overlap=args.overlap,
            denoise=args.denoise,
            cn_scale=args.cn_scale,
            steps=args.steps,
            guidance=args.guidance,
            seed=args.seed,
            prompt=args.prompt,
            neg_prompt=args.neg_prompt,
        )
    return img


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="SD 1.5 tiled upscaling with ControlNet Tile"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Root dir with subdirs (1024x1792, 1200x1536, 512x500)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--denoise", type=float, default=DEFAULT_DENOISE)
    parser.add_argument("--cn-scale", type=float, default=DEFAULT_CN_SCALE)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default=POSITIVE_PROMPT)
    parser.add_argument("--neg-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--dirs", nargs="+", help="Only process specific subdirs")
    parser.add_argument(
        "--resume", action="store_true", help="Skip images already in output"
    )
    args = parser.parse_args()

    input_root = Path(args.input)
    if not input_root.is_dir():
        print(f"ERROR: not a directory: {input_root}")
        sys.exit(1)

    pipe = load_pipeline()
    manifest = []
    dirs = args.dirs or list(UPSCALE_CONFIG.keys())

    for dirname in dirs:
        src = input_root / dirname
        if not src.is_dir():
            print(f"\nSkipping {dirname} (not found)")
            continue

        cfg = UPSCALE_CONFIG.get(dirname)
        if not cfg:
            print(f"\nSkipping {dirname} (no config)")
            continue

        dst = Path(args.output) / dirname
        dst.mkdir(parents=True, exist_ok=True)
        total_scale = cfg["scale"] ** cfg["passes"]
        images = sorted(src.glob("*.png"))

        print(f"\n{'=' * 60}")
        print(f"{dirname}  ({len(images)} images, {total_scale}x)")
        print(f"{'=' * 60}")

        for i, img_path in enumerate(images):
            out_path = dst / img_path.name
            if args.resume and out_path.exists():
                print(f"  [{i + 1}/{len(images)}] {img_path.name} -- exists, skipping")
                continue

            print(f"\n  [{i + 1}/{len(images)}] {img_path.name}", flush=True)
            t0 = time.time()
            img = Image.open(img_path).convert("RGB")
            result = upscale_one(pipe, img, cfg["scale"], cfg["passes"], args)
            result.save(out_path)
            elapsed = time.time() - t0

            entry = {
                "source": str(img_path),
                "output": str(out_path),
                "source_size": list(img.size),
                "output_size": list(result.size),
                "total_scale": total_scale,
                "passes": cfg["passes"],
                "elapsed_s": round(elapsed, 1),
            }
            manifest.append(entry)
            print(
                f"    -> {out_path} ({result.size[0]}x{result.size[1]}) "
                f"[{elapsed:.1f}s]",
                flush=True,
            )

    manifest_path = Path(args.output) / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "params": {
                    "checkpoint": CHECKPOINT,
                    "controlnet": CONTROLNET_TILE,
                    "tile_size": args.tile_size,
                    "overlap": args.overlap,
                    "denoise": args.denoise,
                    "cn_scale": args.cn_scale,
                    "steps": args.steps,
                    "guidance": args.guidance,
                    "seed": args.seed,
                    "prompt": args.prompt,
                    "neg_prompt": args.neg_prompt,
                },
                "images": manifest,
            },
            f,
            indent=2,
        )

    print(f"\nDone. {len(manifest)} images processed.")
    print(f"Manifest: {manifest_path}")
    print(f"Output:   {args.output}")


if __name__ == "__main__":
    main()
