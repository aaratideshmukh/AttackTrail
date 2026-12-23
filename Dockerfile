# AttackTrail in a container: CPU-only, runs as a non-root user, data mounted at /data.
#
#   docker build -t attacktrail .
#   docker run --rm -v "$PWD/data:/data" -v "$PWD/runs:/app/runs" attacktrail \
#       gnn /data/graphs/cadets --labels labels/cadets_e3.toml
#
# The container opens no network ports: every command reads files and writes files.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Below 2.16: PyTorch 2.16 removed torch.jit.script, which torch-geometric 2.8 still
# calls on import (see pyproject.toml).
RUN pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY labels ./labels
RUN pip install ".[gnn]"

RUN useradd --create-home --uid 1000 attacktrail && mkdir -p /app/runs \
    && chown attacktrail /app/runs
USER attacktrail

ENTRYPOINT ["attacktrail"]
CMD ["--help"]
