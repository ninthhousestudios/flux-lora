# Candle Inference Sketch

Replacing `run_inference.py` with a Rust binary using candle's existing Flux implementation.

## What candle already provides

From `~/soft/candle/candle-transformers/src/models/flux/`:

- `model.rs` — full Flux DiT architecture (double blocks, single blocks, RoPE, etc.)
- `autoencoder.rs` — VAE decoder (latents → pixels)
- `sampling.rs` — flow-matching schedule, denoising loop, latent unpacking

From `~/soft/candle/candle-transformers/src/models/`:

- `t5.rs` — T5 encoder (text → embeddings)
- `clip/text_model.rs` — CLIP text encoder

The existing `candle-examples/examples/flux/main.rs` already wires these together into a working text→image pipeline. It loads weights from safetensors via memory-mapping.

## What we'd need to add

### 1. LoRA injection

Same logic as the Python version, just in candle's API. The model is loaded via `VarBuilder` which gives you named tensors. After loading, iterate the LoRA safetensors and patch weights in place:

```rust
use candle::{Tensor, Device, DType};
use candle_nn::VarBuilder;
use safetensors::SafeTensors;

fn apply_lora(
    model_tensors: &mut HashMap<String, Tensor>,
    lora_path: &Path,
    scale: f64,
) -> Result<usize> {
    let lora_data = std::fs::read(lora_path)?;
    let lora = SafeTensors::deserialize(&lora_data)?;

    let mut applied = 0;
    let a_keys: Vec<_> = lora.names()
        .filter(|k| k.contains("lora_A"))
        .cloned()
        .collect();

    for a_key in &a_keys {
        let b_key = a_key.replace("lora_A", "lora_B");
        // Strip "transformer." prefix, same as Python version
        let param_name = a_key
            .replace("transformer.", "")
            .replace(".lora_A.weight", ".weight");

        let Some(param) = model_tensors.get_mut(&param_name) else {
            continue;
        };

        let lora_a = lora.tensor(&a_key)?.to_dtype(param.dtype())?;
        let lora_b = lora.tensor(&b_key)?.to_dtype(param.dtype())?;
        // B @ A, scaled, added to existing weight
        let delta = lora_b.matmul(&lora_a)? * scale;
        *param = (param.clone() + delta)?;
        applied += 1;
    }
    Ok(applied)
}
```

The tricky part: candle's `VarBuilder` loads weights into the model structs (Linear layers etc.) at construction time. You'd either:

- **(a)** Patch the raw tensors *before* constructing the model (intercept the VarBuilder), or
- **(b)** Walk the constructed model's Linear layers after the fact and mutate their weight tensors

Option (a) is cleaner. You'd load the safetensors into a HashMap, apply LoRA deltas, then wrap that HashMap in a VarBuilder to feed into `flux::model::Flux::new()`.

### 2. Prompt file parsing

Port the markdown/JSON parsing. This is straightforward Rust string processing — regex crate or a simple state machine.

### 3. Batch orchestration

The loop: for each prompt, encode text (T5 + CLIP), run denoising steps, decode VAE, save PNG. Candle's `image` crate support or the `image` crate directly for writing PNGs.

## Rough project structure

```
nhs-flux-infer/
├── Cargo.toml
├── src/
│   ├── main.rs          # CLI args, batch loop, output folders
│   ├── lora.rs          # apply_lora (above)
│   ├── prompts.rs       # markdown/JSON prompt parsing
│   └── pipeline.rs      # load T5, CLIP, Flux, VAE; expose generate()
```

Dependencies:
```toml
[dependencies]
candle-core = { path = "~/soft/candle/candle-core" }
candle-nn = { path = "~/soft/candle/candle-nn" }
candle-transformers = { path = "~/soft/candle/candle-transformers" }
clap = { version = "4", features = ["derive"] }
image = "0.25"
safetensors = "0.4"
regex = "1"
serde_json = "1"
hf-hub = "0.3"
anyhow = "1"

[features]
cuda = ["candle-core/cuda"]
```

## The pipeline in pseudocode

```
1. Parse CLI args (input file, lora path, scale, output dir, dimensions)
2. Load LoRA safetensors into HashMap (if provided)
3. Load Flux model weights from HF cache into HashMap
4. Apply LoRA deltas to Flux weights (B @ A * scale)
5. Construct Flux model from patched weights
6. Load T5 + CLIP models
7. Load VAE decoder

For each prompt:
  8.  Tokenize with T5 tokenizer → t5_emb
  9.  Tokenize with CLIP tokenizer → clip_emb
  10. Generate random noise (seeded)
  11. Compute timestep schedule (flow-matching, 28 steps)
  12. Denoise loop: flux.forward(img, txt, timesteps) repeatedly
  13. Unpack latents → VAE decode → pixel tensor
  14. Clamp to [0,255], save as PNG
```

Steps 8-14 are literally what candle's existing flux example does. The new work is steps 2-4 (LoRA) and wrapping it in a batch loop with prompt parsing.

## Open questions

- **VarBuilder mutation:** Candle's VarBuilder is designed for one-shot loading. Patching weights pre-construction means loading into a raw tensor map first, which the `unsafe { VarBuilder::from_mmaped_safetensors(...) }` path doesn't easily support. May need to use `VarBuilder::from_tensors()` instead (copies into RAM, loses mmap benefit for the transformer — but that's ~24GB you'd need in RAM/VRAM anyway).

- **Tokenizers:** The flux example uses the `tokenizers` crate (HuggingFace's Rust tokenizer). T5's tokenizer is a SentencePiece model — candle handles this, but verify it matches the Python tokenizer output exactly.

- **Image output:** Candle produces a raw tensor. Need `image` crate to write PNG. The existing example writes JPEG; switching to PNG is trivial.

- **HuggingFace auth:** The `hf-hub` crate handles token auth for gated models (Flux.1-dev is gated). Should work the same as Python's `huggingface_hub`.

## Effort estimate

- LoRA injection + VarBuilder wiring: ~1 day
- Prompt parsing port: ~half day
- Batch loop + output management: ~half day
- Testing against Python output (same seed → same image): ~1 day

Total: ~3 days of focused work, assuming no surprises with the VarBuilder approach.

## What you'd gain

- Single static binary (~50MB), no Python env on the pod
- Slightly faster startup (no torch import, no diffusers pipeline construction)
- Deeper understanding of the inference pipeline mechanics
- A codebase you can hack on without fighting Python dependency hell

## What you'd lose

- Easy access to diffusers ecosystem updates (new schedulers, optimizations)
- The Python script works today in ~435 lines; this is rewriting for education, not necessity
