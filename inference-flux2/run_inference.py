"""Generate images on RunPod using FLUX.2-Klein-9B, with optional LoRA.

Uses manual in-place LoRA weight injection (same pattern as Flux1Dev scripts).
LoRAs must be trained on FLUX.2-klein-base-9B via ai-toolkit.

Setup on RunPod:
  1. pip install uv
  2. uv sync
  3. uv run hf auth login  (or set HF_TOKEN env var)

Usage:
  uv run run_inference.py -i prompts.md
  uv run run_inference.py -i prompts.md --lora /workspace/nhsvedic_flux2.safetensors
  uv run run_inference.py -i prompts.md --lora nhsvedic_flux2.safetensors --scale 1.0 --batch 2
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys
import random
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(os.environ["HF_HOME"], "hub"))
os.environ.setdefault("HF_XET_CACHE", os.path.join(os.environ["HF_HOME"], "xet"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)

import torch
from safetensors.torch import load_file
from diffusers import Flux2Pipeline


STEPS = 30
GUIDANCE = 2.5
WIDTH = 1200
HEIGHT = 1536
BASE_SEED = random.randrange(1, 1000)

DEFAULT_LORA_DIR = "/workspace/lora"
DEFAULT_OUTPUT = "/workspace/output"
DEFAULT_MODEL_PATH = "/workspace/models/flux2-klein-base"
DEFAULT_MODEL_FILE = f"{DEFAULT_MODEL_PATH}/flux-2-klein-base-9b.safetensors"
HF_MODEL_ID = "black-forest-labs/FLUX.2-klein-base-9B"
DEFAULT_DIFFUSERS_MODEL_PATH = "/workspace/models/flux2-klein-base-diffusers"
FLUX2_SYSTEM_MESSAGE = (
    "You are an assistant designed to generate superior images with the superior "
    "degree of image-text alignment based on textual prompts or user prompts."
)


def stable_prompt_seed(base_seed: int, entry_id: str, batch_index: int) -> int:
    digest = hashlib.blake2s(entry_id.encode("utf-8"), digest_size=4).digest()
    entry_offset = int.from_bytes(digest, "big") % 10000
    return base_seed + entry_offset + batch_index * 1000


def flux2_lora_targets(param_name: str) -> list[str | tuple[str, int]]:
    """Map ai-toolkit FLUX.2 LoRA keys to diffusers FLUX.2 parameter names."""
    patterns = [
        (
            r"double_blocks\.(\d+)\.img_attn\.proj\.weight$",
            lambda i: [f"transformer_blocks.{i}.attn.to_out.0.weight"],
        ),
        (
            r"double_blocks\.(\d+)\.txt_attn\.proj\.weight$",
            lambda i: [f"transformer_blocks.{i}.attn.to_add_out.weight"],
        ),
        (
            r"double_blocks\.(\d+)\.img_attn\.qkv\.weight$",
            lambda i: [
                (f"transformer_blocks.{i}.attn.to_q.weight", 0),
                (f"transformer_blocks.{i}.attn.to_k.weight", 1),
                (f"transformer_blocks.{i}.attn.to_v.weight", 2),
            ],
        ),
        (
            r"double_blocks\.(\d+)\.txt_attn\.qkv\.weight$",
            lambda i: [
                (f"transformer_blocks.{i}.attn.add_q_proj.weight", 0),
                (f"transformer_blocks.{i}.attn.add_k_proj.weight", 1),
                (f"transformer_blocks.{i}.attn.add_v_proj.weight", 2),
            ],
        ),
        (
            r"double_blocks\.(\d+)\.img_mlp\.0\.weight$",
            lambda i: [f"transformer_blocks.{i}.ff.linear_in.weight"],
        ),
        (
            r"double_blocks\.(\d+)\.img_mlp\.2\.weight$",
            lambda i: [f"transformer_blocks.{i}.ff.linear_out.weight"],
        ),
        (
            r"double_blocks\.(\d+)\.txt_mlp\.0\.weight$",
            lambda i: [f"transformer_blocks.{i}.ff_context.linear_in.weight"],
        ),
        (
            r"double_blocks\.(\d+)\.txt_mlp\.2\.weight$",
            lambda i: [f"transformer_blocks.{i}.ff_context.linear_out.weight"],
        ),
        (
            r"single_blocks\.(\d+)\.linear1\.weight$",
            lambda i: [f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"],
        ),
        (
            r"single_blocks\.(\d+)\.linear2\.weight$",
            lambda i: [f"single_transformer_blocks.{i}.attn.to_out.weight"],
        ),
    ]

    for pattern, target_factory in patterns:
        match = re.match(pattern, param_name)
        if match:
            return target_factory(match.group(1))
    return [param_name]


def patch_flux2_qwen3_prompt_encoder(pipe) -> bool:
    """Patch diffusers FLUX.2 Klein prompt encoding when it loads Qwen3.

    Matches ai-toolkit's encoding: bare user turn (no system message),
    add_generation_prompt=True, hidden state layers [9, 18, 27].
    """
    if "Qwen3" not in type(pipe.text_encoder).__name__:
        return False

    original_prompt_encoder = pipe._get_mistral_3_small_prompt_embeds

    QWEN3_HIDDEN_LAYERS = [9, 18, 27]

    def get_qwen3_prompt_embeds(
        text_encoder,
        tokenizer,
        prompt: str | list[str],
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        max_sequence_length: int = 512,
        system_message: str = "",
        hidden_states_layers: tuple[int] = None,
    ):
        dtype = text_encoder.dtype if dtype is None else dtype
        device = text_encoder.device if device is None else device
        prompts = [prompt] if isinstance(prompt, str) else prompt

        all_embeds = []
        for text in prompts:
            messages = [{"role": "user", "content": text}]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_sequence_length,
                enable_thinking=False,
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            output = text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            out = torch.stack(
                [output.hidden_states[k] for k in QWEN3_HIDDEN_LAYERS], dim=1
            )
            out = out.to(dtype=dtype, device=device)
            batch_size, num_channels, seq_len, hidden_dim = out.shape
            embeds = out.permute(0, 2, 1, 3).reshape(
                batch_size, seq_len, num_channels * hidden_dim
            )
            all_embeds.append(embeds)

        return torch.cat(all_embeds, dim=0)

    pipe._flux2_original_prompt_encoder = original_prompt_encoder
    pipe._get_mistral_3_small_prompt_embeds = get_qwen3_prompt_embeds
    return True


def apply_lora_inplace(pipe, lora_path: str, scale: float) -> int:
    """Apply LoRA weights directly to transformer parameters in-place.

    Same approach as the Flux1Dev scripts. The key prefix to strip may differ
    between Flux1 and Flux2 — if zero layers match, inspect the LoRA keys
    with: python -c "from safetensors.torch import load_file; print([k for k in load_file('...').keys() if 'lora_A' in k][:5])"
    and compare against: [k for k, _ in pipe.transformer.named_parameters()][:10]
    """
    lora_sd = load_file(lora_path)
    params = dict(pipe.transformer.named_parameters())
    applied = 0

    # Flux 2 ai-toolkit LoRAs use "diffusion_model." prefix;
    # Flux 1 used "transformer.". Try both to stay compatible.
    sample_key = next((k for k in lora_sd if "lora_A" in k), None)
    if sample_key is None:
        print("WARNING: No lora_A keys found in LoRA file.", flush=True)
        return 0

    if sample_key.startswith("diffusion_model."):
        prefix = "diffusion_model."
    elif sample_key.startswith("transformer."):
        prefix = "transformer."
    else:
        prefix = ""
    print(f"  Detected LoRA key prefix: '{prefix}'", flush=True)

    skipped = 0
    for a_key in sorted(k for k in lora_sd if "lora_A" in k):
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key not in lora_sd:
            skipped += 1
            continue
        param_name = a_key
        if prefix:
            param_name = param_name.replace(prefix, "", 1)
        param_name = param_name.replace(".lora_A.weight", ".weight")
        target_names = flux2_lora_targets(param_name)

        sample_target = target_names[0]
        sample_param_name = (
            sample_target[0] if isinstance(sample_target, tuple) else sample_target
        )
        sample_param = params.get(sample_param_name)
        if sample_param is None:
            skipped += 1
            continue

        lora_a = lora_sd[a_key].to(device=sample_param.device, dtype=torch.float32)
        lora_b = lora_sd[b_key].to(device=sample_param.device, dtype=torch.float32)
        delta = (lora_b @ lora_a) * scale

        matched = False
        for target in target_names:
            target_name = target[0] if isinstance(target, tuple) else target
            param = params.get(target_name)
            if param is None:
                continue

            target_delta = delta
            if isinstance(target, tuple):
                try:
                    target_delta = delta.chunk(len(target_names), dim=0)[target[1]]
                except RuntimeError:
                    continue

            if target_delta.shape != param.shape:
                continue

            param.data.add_(target_delta.to(device=param.device, dtype=param.dtype))
            applied += 1
            matched = True

        if not matched:
            skipped += 1

    if applied == 0:
        print(
            "WARNING: 0 LoRA layers matched. Dumping key samples for debugging.",
            flush=True,
        )
        sample_lora = [k for k in lora_sd if "lora_A" in k][:5]
        sample_param = list(params.keys())[:5]
        print(f"  LoRA keys:  {sample_lora}", flush=True)
        print(f"  Model keys: {sample_param}", flush=True)
    elif skipped:
        print(
            f"  Skipped {skipped} LoRA tensors with no matching model parameter.",
            flush=True,
        )

    return applied


def apply_lora_native(pipe, lora_path: str, scale: float) -> None:
    """Load and fuse a FLUX.2 LoRA through diffusers' converter/PEFT path."""
    pipe.load_lora_weights(lora_path, adapter_name="nhsvedic")
    pipe.fuse_lora(
        components=["transformer"], lora_scale=scale, adapter_names=["nhsvedic"]
    )
    pipe.unload_lora_weights()


def resolve_model_path(model_arg: str | None) -> str:
    """Return a diffusers-format directory or HF repo id for from_pretrained()."""
    if model_arg:
        if os.path.isfile(model_arg):
            print(
                "ERROR: This diffusers Flux2Pipeline cannot load single-file checkpoints.",
                flush=True,
            )
            print(f"Unsupported model file: {model_arg}", flush=True)
            print("", flush=True)
            print(
                "Use a diffusers-format model directory with model_index.json, or omit --model.",
                flush=True,
            )
            sys.exit(1)
        return model_arg

    if os.path.exists(os.path.join(DEFAULT_MODEL_PATH, "model_index.json")):
        return DEFAULT_MODEL_PATH
    if os.path.exists(os.path.join(DEFAULT_DIFFUSERS_MODEL_PATH, "model_index.json")):
        return DEFAULT_DIFFUSERS_MODEL_PATH

    if os.path.exists(DEFAULT_MODEL_FILE):
        print(
            "NOTE: Found the ai-toolkit single-file checkpoint, but Flux2Pipeline "
            "does not support from_single_file() in this diffusers build.",
            flush=True,
        )
        print(f"      Ignoring unsupported file: {DEFAULT_MODEL_FILE}", flush=True)

    return HF_MODEL_ID


def print_model_download_help() -> None:
    print("", flush=True)
    print(
        "To avoid repeated cache downloads, download the diffusers-format repo locally:",
        flush=True,
    )
    print(f"  mkdir -p {DEFAULT_DIFFUSERS_MODEL_PATH}", flush=True)
    print(
        "  hf download black-forest-labs/FLUX.2-klein-base-9B "
        f"--local-dir {DEFAULT_DIFFUSERS_MODEL_PATH}",
        flush=True,
    )
    print("", flush=True)
    print("To free disk on the pod first, check usage with:", flush=True)
    print("  du -h -d 1 /workspace | sort -h", flush=True)
    print("  du -h -d 1 /workspace/.cache/huggingface/hub | sort -h", flush=True)
    print("", flush=True)
    print("Common safe removals if you do not need old outputs/caches:", flush=True)
    print("  rm -rf /workspace/output/*", flush=True)
    print(
        "  rm -rf /workspace/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-base-9B",
        flush=True,
    )


def load_flux2_pipeline(model_path: str):
    return Flux2Pipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to("cuda")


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
                "guidance": meta.get("guidance", GUIDANCE),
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
        description="Generate images with LoRA on FLUX.2-Klein-9B"
    )
    parser.add_argument(
        "-i", "--input", required=True, help="Input prompt file (markdown or json)"
    )
    parser.add_argument("--lora", default=None, help="Path to LoRA safetensors file")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Diffusers-format model directory or HF id. Defaults to a local "
            "diffusers directory when present, otherwise the HF FLUX.2-Klein repo."
        ),
    )
    parser.add_argument(
        "--inject-mode",
        choices=["native", "manual"],
        default="manual",
        help="LoRA loading mode. manual applies ai-toolkit weights directly (default).",
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="LoRA scale factor (default: 1.0)"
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
        "--no-qwen3-patch",
        action="store_true",
        help="Skip the Qwen3 prompt encoder patch (use diffusers' native handling).",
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
            args.output, f"{input_stem}_flux2_s{args.scale}_{lora_stem}"
        )
    else:
        run_dir = os.path.join(args.output, f"{input_stem}_flux2_bare")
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

    def output_filename(entry_id, batch_index):
        if is_json and args.batch == 1:
            return f"{entry_id}.png"
        return f"{entry_id}_{batch_index + 1}.png"

    pending = []
    for e in entries:
        all_exist = all(
            image_exists(run_dir, output_filename(e["id"], j))
            for j in range(args.batch)
        )
        if not all_exist:
            pending.append(e)

    if not pending:
        print("All images already exist. Nothing to do.")
        return

    total_images = len(pending) * args.batch
    model_path = resolve_model_path(args.model)
    print(f"Prompt file: {args.input}", flush=True)
    print(f"Model: FLUX.2-Klein-9B", flush=True)
    print(f"Model path: {model_path}", flush=True)
    if model_path == HF_MODEL_ID:
        print("Model load mode: HF diffusers repo", flush=True)
        print_model_download_help()
    else:
        print("Model load mode: local diffusers directory", flush=True)
    if lora_path:
        print(f"LoRA: {lora_path} (scale={args.scale})", flush=True)
        print(f"LoRA injection: {args.inject_mode}", flush=True)
    else:
        print("LoRA: none (bare FLUX.2-Klein)", flush=True)
    print(f"Output: {run_dir}", flush=True)
    print(f"Prompts: {len(pending)} pending ({len(entries)} total)", flush=True)
    print(f"Images: {total_images}", flush=True)
    print(flush=True)

    print("Loading FLUX.2-Klein-9B pipeline...", flush=True)
    pipe = load_flux2_pipeline(model_path)
    print("  Pipeline loaded.", flush=True)
    if args.no_qwen3_patch:
        print("  Skipping Qwen3 prompt encoder patch (--no-qwen3-patch).", flush=True)
    elif patch_flux2_qwen3_prompt_encoder(pipe):
        print("  Patched Qwen3 prompt encoder for FLUX.2-Klein.", flush=True)

    if lora_path:
        if args.inject_mode == "native":
            print(
                f"Loading LoRA through diffusers/PEFT (scale={args.scale})...",
                flush=True,
            )
            apply_lora_native(pipe, lora_path, args.scale)
            print("  LoRA loaded and fused.", flush=True)
        else:
            print(f"Applying LoRA weights in-place (scale={args.scale})...", flush=True)
            applied = apply_lora_inplace(pipe, lora_path, args.scale)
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

    for i, entry in enumerate(pending):
        entry_id = entry["id"]
        prompt = entry["prompt"]
        print(f"[{i + 1}/{len(pending)}] {entry_id}", flush=True)
        print(f"  {prompt[:80]}...", flush=True)

        for j in range(args.batch):
            filename = output_filename(entry_id, j)
            already_exists = image_exists(run_dir, filename)
            if already_exists:
                print(f"  {j + 1}/{args.batch} -- skipping (exists)", flush=True)
                continue

            if image_count >= 100:
                folder_num += 1
                image_count = 0
                current_folder = os.path.join(run_dir, f"batch-{folder_num:02d}")
                os.makedirs(current_folder, exist_ok=True)

            if is_json:
                seed = entry["seed"] + j * 1000
                w = entry.get("width", args.width)
                h = entry.get("height", args.height)
                steps = entry.get("steps", args.steps)
                guidance = entry.get("guidance", GUIDANCE)
            else:
                seed = stable_prompt_seed(args.seed, entry_id, j)
                w = args.width
                h = args.height
                steps = args.steps
                guidance = GUIDANCE
            generator = torch.Generator("cuda").manual_seed(seed)

            image = pipe(
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=guidance,
                width=w,
                height=h,
                generator=generator,
            ).images[0]

            out_path = os.path.join(current_folder, filename)
            image.save(out_path)
            image_count += 1
            print(
                f"  {j + 1}/{args.batch} saved -> batch-{folder_num:02d}/ "
                f"(seed={seed}, {w}x{h})",
                flush=True,
            )

    print(f"\nDone! {total_images} images saved to {run_dir}/batch-*/", flush=True)


if __name__ == "__main__":
    main()
