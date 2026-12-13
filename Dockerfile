# TEMPO web app. Needs an NVIDIA GPU with about 12 GB of memory and the NVIDIA Container Toolkit; see README, "Docker".
FROM python:3.12-slim

# ffmpeg converts uploads for the browser; git fetches the two packages that are not on PyPI
# gcc: on a Linux GPU, PyTorch compiles small pieces of code while it runs (Triton); tests without a GPU do not notice
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg gcc git libc6-dev libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch first and on its own: it is by far the largest part and changes least.
# The tests on GitHub build with .../whl/cpu, because their machines have no GPU.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url ${TORCH_INDEX}

# SAM 2 would otherwise download PyTorch a second time to build itself, and its optional CUDA part needs a compiler
ENV SAM2_BUILD_CUDA=0
COPY requirements.txt requirements-sam3.txt ./
RUN pip install --no-cache-dir setuptools wheel \
    && pip install --no-cache-dir --no-build-isolation -r requirements.txt \
    && pip install --no-cache-dir --no-deps -r requirements-sam3.txt

COPY src ./src
COPY scripts ./scripts

# Everything that must outlive the container is in these folders (volumes in compose.yaml)
RUN useradd --create-home --uid 1000 tempo \
    && mkdir -p data outputs models /home/tempo/.cache/huggingface \
    && chown -R tempo:tempo data outputs models /home/tempo/.cache
USER tempo
ENV HF_HOME=/home/tempo/.cache/huggingface PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
