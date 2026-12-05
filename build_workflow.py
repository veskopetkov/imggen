"""Build the Krea2 text-to-image API workflow from simple parameters (pure python, no deps)."""
import os
import random

LORA_DIR = os.environ.get("LORA_DIR", "/runpod-volume/models/loras")
UNET = "BigLoveKreaLife3_Q8_0.gguf"
CLIP = "qwen3vl_4b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"

# (aspect, megapixels) -> (width, height). All multiples of 16. Portrait; landscape aspects swap them.
PORTRAIT = {
    "3:4": {2: (1232, 1632), 4: (1728, 2304), 8: (2464, 3280), 12: (3008, 4000), 16: (3456, 4608)},   # phone-photo ratio, default
    "2:3": {2: (1168, 1712), 4: (1696, 2480), 8: (2336, 3424), 12: (2832, 4240), 16: (3264, 4896)},   # tall, can look elongated in closeups
    "1:1": {2: (1408, 1408), 4: (2000, 2000), 8: (2832, 2832), 12: (3472, 3472), 16: (4000, 4000)},
}
LANDSCAPE = {"4:3": "3:4", "3:2": "2:3"}
ASPECTS = list(PORTRAIT) + list(LANDSCAPE)
DEFAULT_ASPECT = "3:4"
SIZE_MPS = (2, 4, 8, 12, 16)


def dims(size, aspect):
    if aspect in LANDSCAPE:
        w, h = PORTRAIT[LANDSCAPE[aspect]][size]
        return h, w
    return PORTRAIT[aspect][size]


def list_loras():
    try:
        return sorted(f[:-len(".safetensors")] for f in os.listdir(LORA_DIR) if f.endswith(".safetensors"))
    except OSError:
        return []


def build(params, loras=None):
    """params -> (api_workflow, error). error is a string or None."""
    prompt = params.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "'prompt' is required (non-empty string)"
    negative = params.get("negative_prompt") or ""
    if not isinstance(negative, str):
        return None, "'negative_prompt' must be a string"

    try:
        size = int(params.get("size", 4))
    except (TypeError, ValueError):
        return None, "'size' must be 2, 4, 8, 12 or 16 (megapixels)"
    if size not in SIZE_MPS:
        return None, "'size' must be 2, 4, 8, 12 or 16 (megapixels)"
    aspect = params.get("aspect") or DEFAULT_ASPECT
    if aspect not in ASPECTS:
        return None, f"'aspect' must be one of: {', '.join(ASPECTS)}"
    w, h = dims(size, aspect)
    try:
        shift = float(params.get("shift", 1.45))
    except (TypeError, ValueError):
        return None, "'shift' must be a number"

    lora = params.get("lora")
    if lora:
        if not isinstance(lora, str) or "/" in lora or "\\" in lora or lora.endswith(".safetensors"):
            return None, "'lora' is the file name without the extension, e.g. 'asda9sab_xtralite_v7'"
        available = loras if loras is not None else list_loras()
        if available and lora not in available:
            return None, f"unknown lora '{lora}'. available: {', '.join(available)}"
    try:
        strength = float(params.get("lora_strength", 0.95))
    except (TypeError, ValueError):
        return None, "'lora_strength' must be a number"

    # Negative prompts only act when cfg > 1 (cfg 1 skips the negative pass entirely).
    try:
        cfg = float(params["cfg"]) if "cfg" in params else (1.5 if negative.strip() else 1.0)
    except (TypeError, ValueError):
        return None, "'cfg' must be a number"

    seed = params.get("seed")
    seed = random.randint(0, 2**50) if seed is None else int(seed)

    model_src = ["1", 0]
    wf = {"1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": UNET}}}
    if lora:
        wf["18"] = {"class_type": "LoraLoaderModelOnly",
                    "inputs": {"model": ["1", 0], "lora_name": lora + ".safetensors", "strength_model": strength}}
        model_src = ["18", 0]
    wf.update({
        "3": {"class_type": "ModelSamplingFlux",
              "inputs": {"model": model_src, "max_shift": shift, "base_shift": shift, "width": w, "height": h}},
        "4": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "krea2", "device": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "7": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["4", 0], "prompt": prompt}},
        "19": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["4", 0], "prompt": negative}},
        "10": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "er_sde"}},
        "13": {"class_type": "BasicScheduler",
               "inputs": {"model": ["3", 0], "scheduler": "beta", "steps": 8, "denoise": 1.0}},
        "14": {"class_type": "CFGGuider",
               "inputs": {"model": ["3", 0], "positive": ["7", 0], "negative": ["19", 0], "cfg": cfg}},
        "15": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["11", 0], "guider": ["14", 0], "sampler": ["12", 0],
                          "sigmas": ["13", 0], "latent_image": ["10", 0]}},
        "16": {"class_type": "VAEDecode", "inputs": {"samples": ["15", 0], "vae": ["5", 0]}},
        "17": {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": "krea2"}},
    })
    return wf, None
