# Staging — MoonSong Image Generation

Inference scripts and prompt files for generating MoonSong images with the nhsvedic LoRA on RunPod.

## Quick Start (RunPod)

```bash
pip install uv
uv sync
uv run hf auth login
uv run run_inference.py -i new-examples.md --scale 2.0
```

The script auto-downloads the LoRA from `prometheus-en-croute/nhsvedic_lora` on HuggingFace into `/workspace/lora/` on first run. No manual download or copy needed. Override with `--lora /path/to/file.safetensors` for a specific checkpoint.

## Files

- `run_inference.py` — main generation script. Loads Flux Dev, injects LoRA manually, runs prompts.
- `pyproject.toml` / `uv.lock` — Python dependencies (diffusers, safetensors, torch, huggingface_hub)

## Prompt File Formats

`run_inference.py` parses markdown prompts in these formats (all run in a single pass, so mixed-format files work):

1. **Checkbox format:** `### [ ] id` + `**Prompt:** ...` — tolerates double blank lines, does NOT require `**Interpretation:**`
2. **Simple format:** `### id` + bare prompt text + `---`
3. **Numbered format (fallback):** `## Section` + `**Prompt 1:** ...` — only used if formats 1 and 2 find nothing

