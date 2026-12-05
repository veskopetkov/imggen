"""Simple-parameter front end for worker-comfyui.

Input (all JSON):
  prompt           string, required
  negative_prompt  string, optional (needs cfg > 1; defaults cfg to 1.5 when given)
  size             2 | 4 | 8 | 12 | 16   megapixels, default 4
  aspect           3:4 (default) | 2:3 | 1:1 | 4:3 | 3:2
  shift            float, default 1.45 (higher = steadier structure but smoother skin)
  lora             LoRA file name without extension, optional
  lora_strength    float, default 0.95
  seed             int, optional
  cfg              float, optional (default 1.0, or 1.5 with a negative prompt)
  format           png | jpg, optional. Default png, but images too big for RunPod's ~20MB result
                   limit (16MP) are returned as q97 4:4:4 JPEG automatically.

If the input contains "workflow", it is passed through to worker-comfyui unchanged.
"""
import base64
import io

import runpod

import base_handler  # the original worker-comfyui /handler.py (renamed in the Dockerfile)
from build_workflow import build


MAX_B64_BYTES = 15_000_000  # RunPod results are capped around 20MB; stay well under


def _to_jpeg(images):
    from PIL import Image
    out = []
    for im in images:
        if im.get("type") != "base64":
            out.append(im)
            continue
        raw = base64.b64decode(im["data"].split(",", 1)[-1])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=97, subsampling=0, optimize=True)
        name = im.get("filename", "image.png").rsplit(".", 1)[0] + ".jpg"
        out.append({**im, "filename": name, "data": base64.b64encode(buf.getvalue()).decode()})
    return out


def _fit_output(result, fmt):
    if not isinstance(result, dict) or not result.get("images"):
        return result
    big = sum(len(i.get("data", "")) for i in result["images"] if i.get("type") == "base64") > MAX_B64_BYTES
    if fmt == "jpg" or (fmt != "png" and big):
        result["images"] = _to_jpeg(result["images"])
    return result


def handler(job):
    job_input = job.get("input") or {}
    if isinstance(job_input, dict) and "workflow" in job_input:
        return base_handler.handler(job)
    if not isinstance(job_input, dict):
        return {"error": "input must be a JSON object"}
    workflow, err = build(job_input)
    if err:
        return {"error": err}
    new_job = dict(job)
    new_job["input"] = {"workflow": workflow}
    fmt = str(job_input.get("format") or "").lower().replace("jpeg", "jpg")
    if fmt not in ("", "png", "jpg"):
        return {"error": "'format' must be png or jpg"}
    return _fit_output(base_handler.handler(new_job), fmt)


runpod.serverless.start({"handler": handler})
