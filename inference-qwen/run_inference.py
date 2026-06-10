"""Generate images on RunPod using Qwen-Image 2.0, with optional LoRA.

Uses diffusers' load_lora_weights() — unlike Flux1Dev, this should work for
ai-toolkit-trained Qwen-Image LoRAs since diffusers has native support.
If it silently fails (style has no visible effect), fall back to manual
injection: set --inject-mode manual.

Setup on RunPod:
  1. pip install uv
  2. uv sync
  3. uv run hf auth login  (or set HF_TOKEN env var)

Usage:
  uv run run_inference.py -i prompts.md
  uv run run_inference.py -i prompts.md --lora /workspace/nhsvedic_qwen.safetensors
  uv run run_inference.py -i prompts.md --lora nhsvedic_qwen.safetensors --scale 2.0
  uv run run_inference.py -i prompts.md --lora nhsvedic_qwen.safetensors --inject-mode manual
"""

import argparse
import glob
import json
import os
import re
import sys
import torch
from pathlib import Path
from safetensors.torch import load_file
from diffusers import QwenImagePipeline


STEPS = 50
TRUE_CFG_SCALE = 4.0
WIDTH = 768
HEIGHT = 1344
BASE_SEED = 137

DEFAULT_LORA_DIR = "/workspace/lora"
DEFAULT_OUTPUT = "/workspace/output"


def apply_lora_standard(pipe, lora_path: str, scale: float):
    """Apply LoRA via diffusers' native load_lora_weights()."""
    pipe.load_lora_weights(lora_path)
    pipe.fuse_lora(lora_scale=scale)
    print(f"  Loaded and fused via load_lora_weights (scale={scale})", flush=True)


def apply_lora_manual(pipe, lora_path: str, scale: float) -> int:
    """Apply LoRA weights directly to transformer parameters in-place.

    Fallback if load_lora_weights() silently fails. The key prefix stripping
    may need adjustment — if zero layers match, inspect keys with:
      python -c "from safetensors.torch import load_file; print([k for k in load_file('...').keys() if 'lora_A' in k][:5])"
    and compare against: [k for k, _ in pipe.transformer.named_parameters()][:10]
    """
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

    if applied == 0:
        print(
            "WARNING: 0 LoRA layers matched. Key prefix likely differs for Qwen-Image.",
            flush=True,
        )
        sample_lora = [k for k in lora_sd if "lora_A" in k][:3]
        sample_param = list(params.keys())[:3]
        print(f"  LoRA keys sample: {sample_lora}", flush=True)
        print(f"  Param keys sample: {sample_param}", flush=True)

    return applied


def parse_json_manifest(path: str) -> list[dict]:
    with open(path) as f:
        manifest = json.load(f)

    entries = []
    for filename, meta in manifest.items():
        entries.append(
            {
                "id": filename.replace(".png", ""),
                "prompt": meta["prompt"],
                "seed": meta["seed"],
                "width": meta.get("width", WIDTH),
                "height": meta.get("height", HEIGHT),
                "steps": meta.get("steps", STEPS),
                "true_cfg": meta.get("true_cfg_scale", TRUE_CFG_SCALE),
            }
        )
    return entries


def parse_prompts(path: str) -> list[dict]:
    """Parse a prompt file. Supports three formats:

    Format 1 (checkbox + **Prompt:** label):
        ### [ ] some-id
        **Prompt:** nhsvedic ...

    Format 2 (emblem/promantheria style):
        ## Section Name
        **Prompt 1:**
        nhsvedic ...

    Format 3 (bare prompt under ### header):
        ### some-id
        nhsvedic ...
    """
    text = open(path).read()
    entries = []

    pattern1 = re.compile(
        r"### \[[ x]\] (\S+)\s*\n\s*\n"
        r"\*\*Prompt:\*\*\s*(.+?)(?=\n\s*\n\s*---|\n\s*\n\s*###|\Z)",
        re.DOTALL,
    )
    for m in pattern1.finditer(text):
        entries.append(
            {
                "id": m.group(1),
                "prompt": m.group(2).strip(),
            }
        )

    pattern3 = re.compile(
        r"### (?!\[)(\S+)\s*\n\s*\n(.+?)(?=\n\s*\n\s*---|\n\s*\n\s*###|\Z)",
        re.DOTALL,
    )
    for m in pattern3.finditer(text):
        prompt_text = m.group(2).strip()
        if prompt_text:
            entries.append(
                {
                    "id": m.group(1),
                    "prompt": prompt_text,
                }
            )

    if entries:
        return entries

    sections = re.split(r"\n## (.+)\n", text)
    for i in range(1, len(sections), 2):
        section_name = sections[i].strip()
        content = sections[i + 1] if i + 1 < len(sections) else ""
        section_id = re.sub(r"[^a-zA-Z0-9]+", "-", section_name).strip("-").lower()

        prompt_pattern = re.compile(
            r"\*\*Prompt \d+:\*\*\s*\n?(.+?)(?=\n\n\*\*Prompt|\n\n---|\Z)",
            re.DOTALL,
        )
        for j, m in enumerate(prompt_pattern.finditer(content), 1):
            prompt_text = m.group(1).strip()
            if prompt_text:
                entries.append(
                    {
                        "id": f"{section_id}-{j}",
                        "prompt": prompt_text,
                    }
                )

    return entries


def main():
    parser = argparse.ArgumentParser(
        description="Generate images with LoRA on Qwen-Image 2.0"
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Input prompt file (markdown or json)"
    )
    parser.add_argument("--lora", default=None, help="Path to LoRA safetensors file")
    parser.add_argument(
        "--scale", type=float, default=2.0, help="LoRA scale factor (default: 2.0)"
    )
    parser.add_argument(
        "--inject-mode",
        choices=["standard", "manual"],
        default="standard",
        help="LoRA injection method: standard (load_lora_weights) or manual (in-place weight injection)",
    )
    parser.add_argument(
        "--batch", type=int, default=1, help="Images per prompt (default: 1)"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Max prompts, 0=all (default: 0)"
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--width", type=int, default=WIDTH, help=f"Image width (default: {WIDTH})"
    )
    parser.add_argument(
        "--height", type=int, default=HEIGHT, help=f"Image height (default: {HEIGHT})"
    )
    parser.add_argument(
        "--steps", type=int, default=STEPS, help=f"Inference steps (default: {STEPS})"
    )
    parser.add_argument(
        "--seed", type=int, default=BASE_SEED, help=f"Base seed (default: {BASE_SEED})"
    )
    parser.add_argument(
        "--cfg",
        type=float,
        default=TRUE_CFG_SCALE,
        help=f"True CFG scale — Qwen-Image uses this instead of guidance_scale (default: {TRUE_CFG_SCALE})",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: Prompt file not found: {args.input}")
        sys.exit(1)

    lora_path = None
    if args.lora:
        if not os.path.exists(args.lora):
            print(f"ERROR: LoRA not found: {args.lora}")
            sys.exit(1)
        lora_path = args.lora

    is_json = args.input.endswith(".json")
    if is_json:
        entries = parse_json_manifest(args.input)
    else:
        entries = parse_prompts(args.input)
    if not entries:
        print(f"ERROR: No prompts found in {args.input}")
        sys.exit(1)

    if args.limit > 0:
        entries = entries[: args.limit]

    input_stem = Path(args.input).stem
    if lora_path:
        lora_stem = Path(lora_path).stem
        run_dir = os.path.join(
            args.output, f"{input_stem}_qwen_s{args.scale}_{lora_stem}"
        )
    else:
        run_dir = os.path.join(args.output, f"{input_stem}_qwen_bare")
    os.makedirs(run_dir, exist_ok=True)

    def image_exists(run_dir, filename):
        if os.path.exists(os.path.join(run_dir, filename)):
            return True
        if os.path.exists(run_dir):
            for d in os.listdir(run_dir):
                if os.path.isdir(os.path.join(run_dir, d)):
                    if os.path.exists(os.path.join(run_dir, d, filename)):
                        return True
        return False

    if is_json:
        pending = [e for e in entries if not image_exists(run_dir, f"{e['id']}.png")]
    else:
        pending = []
        for e in entries:
            all_exist = all(
                image_exists(run_dir, f"{e['id']}_{j + 1}.png")
                for j in range(args.batch)
            )
            if not all_exist:
                pending.append(e)

    if not pending:
        print("All images already exist. Nothing to do.")
        return

    total_images = len(pending) if is_json else len(pending) * args.batch
    print(f"Prompt file: {args.input}", flush=True)
    print(f"Model: Qwen-Image 2.0", flush=True)
    if lora_path:
        print(
            f"LoRA: {lora_path} (scale={args.scale}, mode={args.inject_mode})",
            flush=True,
        )
    else:
        print("LoRA: none (bare Qwen-Image)", flush=True)
    print(f"Output: {run_dir}", flush=True)
    print(f"Prompts: {len(pending)} pending ({len(entries)} total)", flush=True)
    print(f"Images: {total_images}", flush=True)
    print(f"CFG: {args.cfg}, Steps: {args.steps}", flush=True)
    print(flush=True)

    print("Loading Qwen-Image 2.0 pipeline...", flush=True)
    pipe = QwenImagePipeline.from_pretrained(
        "Qwen/Qwen-Image",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    print("  Pipeline loaded.", flush=True)

    if lora_path:
        print(f"Applying LoRA ({args.inject_mode})...", flush=True)
        if args.inject_mode == "standard":
            apply_lora_standard(pipe, lora_path, args.scale)
        else:
            applied = apply_lora_manual(pipe, lora_path, args.scale)
            print(f"  Applied to {applied} layers.", flush=True)
    print(flush=True)

    image_count = 0
    folder_num = 1
    existing_count = (
        sum(
            len([f for f in os.listdir(os.path.join(run_dir, d)) if f.endswith(".png")])
            for d in os.listdir(run_dir)
            if os.path.isdir(os.path.join(run_dir, d))
        )
        if os.path.exists(run_dir)
        else 0
    )
    folder_num = (existing_count // 100) + 1
    image_count = existing_count % 100

    current_folder = os.path.join(run_dir, f"batch-{folder_num:02d}")
    os.makedirs(current_folder, exist_ok=True)

    neg_prompt = "" if args.cfg <= 1.0 else "low quality, blurry, distorted"

    for i, entry in enumerate(pending):
        entry_id = entry["id"]
        prompt = entry["prompt"]
        print(f"[{i + 1}/{len(pending)}] {entry_id}", flush=True)
        print(f"  {prompt[:80]}...", flush=True)

        if is_json:
            if image_count >= 100:
                folder_num += 1
                image_count = 0
                current_folder = os.path.join(run_dir, f"batch-{folder_num:02d}")
                os.makedirs(current_folder, exist_ok=True)

            seed = entry["seed"]
            w = entry.get("width", args.width)
            h = entry.get("height", args.height)
            steps = entry.get("steps", args.steps)
            cfg = entry.get("true_cfg", args.cfg)
            generator = torch.Generator("cuda").manual_seed(seed)

            gen_kwargs = dict(
                prompt=prompt,
                negative_prompt=neg_prompt if cfg > 1.0 else "",
                num_inference_steps=steps,
                true_cfg_scale=cfg,
                width=w,
                height=h,
                generator=generator,
            )
            image = pipe(**gen_kwargs).images[0]

            out_path = os.path.join(current_folder, f"{entry_id}.png")
            image.save(out_path)
            image_count += 1
            print(
                f"  saved -> batch-{folder_num:02d}/ (seed={seed}, {w}x{h})", flush=True
            )
        else:
            for j in range(args.batch):
                already_exists = any(
                    os.path.exists(os.path.join(run_dir, d, f"{entry_id}_{j + 1}.png"))
                    for d in os.listdir(run_dir)
                    if os.path.isdir(os.path.join(run_dir, d))
                )
                if already_exists:
                    print(f"  {j + 1}/{args.batch} -- skipping (exists)", flush=True)
                    continue

                if image_count >= 100:
                    folder_num += 1
                    image_count = 0
                    current_folder = os.path.join(run_dir, f"batch-{folder_num:02d}")
                    os.makedirs(current_folder, exist_ok=True)

                seed = args.seed + hash(entry_id) % 10000 + j * 1000
                generator = torch.Generator("cuda").manual_seed(seed)

                gen_kwargs = dict(
                    prompt=prompt,
                    negative_prompt=neg_prompt,
                    num_inference_steps=args.steps,
                    true_cfg_scale=args.cfg,
                    width=args.width,
                    height=args.height,
                    generator=generator,
                )
                image = pipe(**gen_kwargs).images[0]

                out_path = os.path.join(current_folder, f"{entry_id}_{j + 1}.png")
                image.save(out_path)
                image_count += 1
                print(
                    f"  {j + 1}/{args.batch} saved -> batch-{folder_num:02d}/ (seed={seed})",
                    flush=True,
                )

    print(f"\nDone! {total_images} images saved to {run_dir}/batch-*/", flush=True)


if __name__ == "__main__":
    main()
