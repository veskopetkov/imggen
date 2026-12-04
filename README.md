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
