# syntax=docker/dockerfile:1.7

FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt requirements-gemini.txt ./
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r requirements-gemini.txt

COPY LICENSE .
COPY --chmod=755 docker/entrypoint.sh /usr/local/bin/boxer-entrypoint

EXPOSE 8000
ENTRYPOINT ["boxer-entrypoint"]
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]

FROM runtime AS gemini
ENV PIPELINE_MODE=gemini
COPY common/ ./common/
COPY gemini/ ./gemini/
COPY api/ ./api/
RUN python -c "from api import app; from gemini.pipeline import GeminiPipeline"

# Keep Boxer as the default target for the existing deployment.
FROM runtime AS boxer
ENV BOXER_REPO_PATH=/app/third_party/boxer
COPY requirements-core.txt .

ARG TORCH_VERSION=2.6.0
ARG TORCHVISION_VERSION=0.21.0
ARG PYTORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu124

RUN python -m pip install \
    --index-url "${PYTORCH_CUDA_INDEX_URL}" \
    "torch==${TORCH_VERSION}" \
    "torchvision==${TORCHVISION_VERSION}" \
    && python -m pip install -r requirements-core.txt \
    && python -c "import cv2; from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast, Owlv2ForObjectDetection, Owlv2Processor"

COPY common/ ./common/
COPY boxer/ ./boxer/
COPY api/ ./api/
