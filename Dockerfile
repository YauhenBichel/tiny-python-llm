# tinypy-cpu: train, sample and evaluate tiny-python-llm on CPU, for a Kubernetes Job (yserver-platform apps/ml/job).
# Build:  docker build -t tinypy-cpu:$(git rev-parse --short HEAD) .     (tag by commit, never `latest`)
# Run:    docker run --rm -v "$PWD/work:/work" tinypy-cpu:<tag> train --config configs/smoke.toml --data /work/data --run /work/runs/smoke --device cpu
FROM ghcr.io/astral-sh/uv:0.12.24@sha256:3af4716e991d6956a41e573eab705d0ee08500cd829ed30293eb8472f372c65a AS uv

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

COPY --from=uv /uv /usr/local/bin/uv

# Torch first, from the CPU wheel index (about 200 MB instead of the 2 GB CUDA build), in its own layer.
ARG TORCH_VERSION=2.14.1
RUN uv venv /opt/venv \
 && uv pip install --python /opt/venv --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}"

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
RUN uv pip install --python /opt/venv ".[mlflow]" \
 && python -c "import torch, tinypy, mlflow; assert not torch.cuda.is_available()"

# A numeric non-root user, so runAsNonRoot can be checked without reading /etc/passwd.
RUN useradd --uid 10001 --user-group --no-create-home --home-dir /work tinypy \
 && mkdir -p /work && chown 10001:10001 /work
USER 10001:10001
WORKDIR /app

ENTRYPOINT ["tinypy"]
CMD ["--help"]
