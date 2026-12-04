# Krea2 (BigLoveKreaLife3 GGUF) ComfyUI worker for RunPod serverless.
# Models/LoRAs are NOT baked in: they live on a network volume mounted at /runpod-volume.
FROM runpod/worker-comfyui:5.11.0-base

# --- ComfyUI: pin to the commit used locally (has the Krea2 nodes; the base image ships 0.34.0) ---
ARG COMFYUI_COMMIT=4d988b647853f587173728cfda163d1f77501102
RUN set -eux; \
    pipi() { if command -v uv >/dev/null 2>&1; then uv pip install --python /opt/venv/bin/python "$@"; else /opt/venv/bin/python -m pip install "$@"; fi; }; \
    cd /comfyui; \
    git fetch --depth 1 origin "${COMFYUI_COMMIT}"; \
    git checkout -f FETCH_HEAD; \
    pipi -r requirements.txt; \
    pipi "transformers<5" "huggingface-hub<1.0"

# --- Krea2-capable GGUF loader node (fork), pinned ---
ARG GGUF_COMMIT=5c3588f1ee6bea0ec67673a18bebc7d641eb7492
RUN set -eux; \
    pipi() { if command -v uv >/dev/null 2>&1; then uv pip install --python /opt/venv/bin/python "$@"; else /opt/venv/bin/python -m pip install "$@"; fi; }; \
    git clone https://github.com/RealRebelAI/ComfyUI-GGUF_KREA-2.git /comfyui/custom_nodes/ComfyUI-GGUF_KREA-2; \
    cd /comfyui/custom_nodes/ComfyUI-GGUF_KREA-2; \
    git checkout "${GGUF_COMMIT}"; \
    pipi -r requirements.txt

# --- point ComfyUI at the network volume ---
COPY extra_model_paths.yaml /comfyui/extra_model_paths.yaml

# --- simple-parameter handler (prompt / negative_prompt / size / lora) wrapping the stock handler ---
RUN mv /handler.py /base_handler.py
COPY build_workflow.py /build_workflow.py
COPY rp_handler.py /handler.py
