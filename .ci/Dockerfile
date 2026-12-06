FROM python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    HOME=/tmp TORCH_HOME=/models/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    WANDB_MODE=disabled COMET_MODE=DISABLED
COPY requirements.lock /opt/runtime/requirements.lock
RUN python -m pip install -r /opt/runtime/requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    --find-links https://data.pyg.org/whl/torch-2.0.1+cu118.html \
    && python -m pip check
WORKDIR /src
USER 65534:65534
