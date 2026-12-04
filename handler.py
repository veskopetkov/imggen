"""Simple-parameter front end for worker-comfyui.

Input (all JSON):
  prompt           string, required
  negative_prompt  string, optional (needs cfg > 1; defaults cfg to 1.5 when given)
  size             2 | 4 | 8   megapixels, default 4 (portrait)
  lora             LoRA file name without extension, optional
  lora_strength    float, default 0.95
  seed             int, optional
  cfg              float, optional (default 1.0, or 1.5 with a negative prompt)

If the input contains "workflow", it is passed through to worker-comfyui unchanged.
"""
import runpod

import base_handler  # the original worker-comfyui /handler.py (renamed in the Dockerfile)
from build_workflow import build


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
    return base_handler.handler(new_job)


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
