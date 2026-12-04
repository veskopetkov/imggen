# imggen

RunPod serverless worker: ComfyUI + Krea2 (BigLoveKreaLife3 Q8_0 GGUF) with LoRAs.

- `Dockerfile` builds on `runpod/worker-comfyui`, pins ComfyUI and the Krea2 GGUF node.
- Models, VAE, text encoder and LoRAs are on a RunPod network volume (`/runpod-volume/models/...`), not in the image.
- Send API-format workflow JSON as `{"input": {"workflow": {...}}}`.

Volume layout:

    models/diffusion_models/BigLoveKreaLife3_Q8_0.gguf
    models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors
    models/vae/qwen_image_vae.safetensors
    models/loras/*.safetensors

## Request

```json
{"input": {
  "prompt": "((asda9sab_lite)), ...",
  "negative_prompt": "blurry, plastic skin",
  "size": 4,
  "lora": "asda9sab_xtralite_v7",
  "lora_strength": 0.95,
  "seed": 123
}}
```

- `prompt` required. `negative_prompt` optional; negatives only work when `cfg` > 1, so giving one sets `cfg` to 1.5 unless you pass `cfg`.
- `size` is megapixels: `2` (1168x1712), `4` (1696x2480, default) or `8` (2336x3424, untested, needs lots of VRAM). Portrait.
- `lora` is the file name without `.safetensors` (anything in `models/loras` on the volume). Omit for no LoRA.
- Passing a full `"workflow"` (API format) still works and bypasses the above.
