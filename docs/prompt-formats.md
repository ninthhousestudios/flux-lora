# Prompt File Formats

`run_inference.py` accepts both markdown (`.md`) and JSON (`.json`) prompt files.
`run_batch_inference.py` accepts markdown only.

## Markdown formats

The markdown parser (`parse_prompts`) tries three formats in order. Formats 1 and 3 run together; format 2 is a fallback if neither finds anything.

### Format 1: checkbox header + Prompt label

```markdown
### [ ] some-id

**Prompt:** nhsvedic a luminous crescent moon above ancient temple ruins...

---

### [ ] another-id

**Prompt:** nhsvedic a golden deity seated on a lotus throne...

---
```

- Header: `### [ ] <id>` or `### [x] <id>` (checkbox state is ignored)
- Body: `**Prompt:** <text>` on the next non-blank line
- Separator: `---` between entries (optional but recommended)
- The `id` becomes the output filename stem

### Format 2: numbered prompts under section headers (fallback)

```markdown
## Section Name

**Prompt 1:**
nhsvedic a vast cosmic ocean with seven islands of light...

**Prompt 2:**
nhsvedic a spiral galaxy seen from within, warm amber tones...
```

- Section header: `## <name>` (used to derive the id, e.g. `section-name-1`)
- Each prompt: `**Prompt N:**` followed by the prompt text
- Only used when formats 1 and 3 find nothing

### Format 3: bare prompt under header

```markdown
### moon-shukla-01

nhsvedic centered composition, a vast black sky with a barely visible new moon...

---

### moon-shukla-02

nhsvedic centered composition, a young waxing crescent moon against a black sky...

---
```

- Header: `### <id>` (no checkbox, no `**Prompt:**` label)
- Prompt text follows after a blank line
- Separator: `---` between entries

Formats 1 and 3 can coexist in the same file.

## JSON manifest format

Used with `run_inference.py` for exact regeneration of specific images with known seeds and dimensions.

```json
{
  "orient-who-stirs_seed4454.png": {
    "id": "orient-who-stirs",
    "prompt": "nhsvedic An abstract celestial landscape at the threshold...",
    "seed": 4454,
    "width": 1024,
    "height": 1792,
    "steps": 28,
    "guidance": 3.5,
    "scale": 2.0,
    "lora": "lora/nhsvedic_lora/nhsvedic_style_lora.safetensors"
  },
  "orient-who-stirs_seed5454.png": {
    "id": "orient-who-stirs",
    "prompt": "nhsvedic An abstract celestial landscape at the threshold...",
    "seed": 5454,
    "width": 1024,
    "height": 1792,
    "steps": 28,
    "guidance": 3.5,
    "scale": 2.0,
    "lora": "lora/nhsvedic_lora/nhsvedic_style_lora.safetensors"
  }
}
```

Each key is the output filename. Required fields per entry:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Base identifier (used in output filename) |
| `prompt` | string | Full prompt text |
| `seed` | int | Exact seed for reproducible generation |

Optional fields (fall back to CLI defaults if absent):

| Field | Default | Description |
|-------|---------|-------------|
| `width` | 768 | Image width in pixels |
| `height` | 1344 | Image height in pixels |
| `steps` | 28 | Inference steps |
| `guidance` | 3.5 | Guidance scale |

The `scale` and `lora` fields in the manifest are metadata only — the actual LoRA and scale are controlled by CLI args. These fields exist so `manifest.json` output from batch runs can be fed back for regeneration.

## When to use which

- **Markdown** for new prompt sets. Write prompts, run batch at low res, pick winners, regen at full res.
- **JSON manifest** for exact regeneration. The batch script writes `manifest.json` with every seed/param; feed it to `run_inference.py` to reproduce specific images at different settings.
