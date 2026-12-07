FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# CPU-only PyTorch: the default PyPI build for Linux pulls in several GB of CUDA libraries
RUN uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch torchaudio

# transformers is pinned to a main-branch commit until a release supports cohere_asr_v2
RUN uv pip install --system --no-cache \
    "transformers @ https://github.com/huggingface/transformers/archive/6c61289f4406a3a8292da5d7273bd07419a19fd3.tar.gz" \
    accelerate numpy starlette uvicorn python-multipart websockets

# Bake the Nano weights into the image so cold starts don't download them
ENV HF_HOME=/models
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('CohereLabs/cohere-transcribe-2.0-nano')"
ENV HF_HUB_OFFLINE=1

WORKDIR /app
COPY server.py index.html ./

EXPOSE 8080
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8080"]
