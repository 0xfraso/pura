# Build with one of:
#   CPU:
#     docker build -t pura .
#
#   NVIDIA CUDA:
#     docker build \
#       --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 \
#       --build-arg ACCELERATOR=cuda \
#       --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 \
#       -t pura:cuda .
#
#   AMD ROCm:
#     docker build \
#       --build-arg BASE_IMAGE=rocm/dev-ubuntu-22.04:6.2 \
#       --build-arg ACCELERATOR=rocm \
#       --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/rocm6.2 \
#       -t pura:rocm .
#
# Runtime examples:
#   docker run --rm -p 8010:8010 pura
#   docker run --rm --gpus all -p 8010:8010 pura:cuda
#   docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video -p 8010:8010 pura:rocm

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ARG ACCELERATOR=cpu
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
ARG APP_HOME=/app
ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    TRANSFORMERS_CACHE=/models/huggingface \
    PURA_HOST=0.0.0.0 \
    PURA_PORT=8010 \
    PURA_ACCELERATOR=${ACCELERATOR} \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    ROC_ENABLE_PRE_VEGA=1

# CUDA and ROCm runtime images are Ubuntu-based and may not include Python.
# The default CPU image already includes Python, but this step is harmless and
# keeps all accelerator variants on the same installation path. ROCm images
# usually include rocminfo; install it when missing so Pura can report the best
# compatibility diagnostics and apply safe gfx overrides when needed.
RUN set -eux; \
    if command -v apt-get >/dev/null 2>&1; then \
        packages="ca-certificates"; \
        if ! command -v python >/dev/null 2>&1; then \
            packages="$packages python3 python3-pip python3-venv"; \
        fi; \
        if [ "${ACCELERATOR}" = "rocm" ] && ! command -v rocminfo >/dev/null 2>&1; then \
            packages="$packages rocminfo"; \
        fi; \
        apt-get update; \
        apt-get install -y --no-install-recommends $packages; \
        rm -rf /var/lib/apt/lists/*; \
    fi; \
    if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then \
        ln -sf /usr/bin/python3 /usr/local/bin/python; \
    fi; \
    if ! command -v pip >/dev/null 2>&1 && command -v pip3 >/dev/null 2>&1; then \
        ln -sf /usr/bin/pip3 /usr/local/bin/pip; \
    fi

WORKDIR ${APP_HOME}

RUN python -m pip install --upgrade pip setuptools wheel

# Install torch first so CPU/CUDA/ROCm builds can use the correct PyTorch
# wheel index. The default is CPU-only; CUDA/ROCm builds should override
# TORCH_INDEX_URL with the matching PyTorch wheel index.
RUN python -m pip install torch --index-url "${TORCH_INDEX_URL}"

# Pre-download the privacy-filter model before copying app code so changes to
# the app don't invalidate this layer's cache. Transformers comes from PyPI;
# torch comes from the accelerator-specific index installed above.
RUN python -m pip install transformers huggingface_hub && \
    printf '%s\n' \
        "from transformers import AutoTokenizer, AutoModelForTokenClassification" \
        "model_name = 'openai/privacy-filter'" \
        "print(f'Pre-downloading {model_name}...')" \
        "AutoTokenizer.from_pretrained(model_name)" \
        "AutoModelForTokenClassification.from_pretrained(model_name)" \
        "print('Model download complete.')" \
    > /tmp/download_model.py && \
    python /tmp/download_model.py

COPY pyproject.toml README.md ${APP_HOME}/
COPY pura ${APP_HOME}/pura
COPY pura.py ${APP_HOME}/pura.py

RUN python -m pip install .

EXPOSE 8010

ENTRYPOINT ["pura"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8010"]
