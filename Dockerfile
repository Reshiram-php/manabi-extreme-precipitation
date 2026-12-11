ARG PYTHON_VERSION=3.11.15
ARG UV_VERSION=0.13.5

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=600 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./

RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv export --frozen --no-dev --no-hashes --no-emit-project \
        --format requirements-txt \
        --output-file /tmp/locked-runtime.txt \
    && uv venv --python 3.11 /opt/venv \
    && uv pip install \
        --python /opt/venv/bin/python \
        --default-index https://pypi.org/simple \
        --constraints /tmp/locked-runtime.txt \
        fastapi==0.166.0 \
        pydantic==2.14.4 \
        uvicorn==0.56.0 \
        numpy==2.4.6 \
        onnxruntime==1.32.0

FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app/src" \
    ORT_DISABLE_TELEMETRY=1 \
    PATH="/opt/venv/bin:${PATH}"

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid appuser \
        --home-dir /app --no-create-home \
        --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY --chown=appuser:appuser api/__init__.py api/main.py ./api/
COPY --chown=appuser:appuser \
    src/manabi_precip/__init__.py \
    src/manabi_precip/inference.py \
    ./src/manabi_precip/
COPY --chown=appuser:appuser src/reference/scaling.py ./src/reference/scaling.py
COPY --chown=appuser:appuser \
    models/mlp02_final.onnx \
    models/mlp02_onnx_metadata.json \
    models/mlp02_final_metadata.json \
    models/mlp02_operating_threshold.json \
    ./models/
COPY --chown=appuser:appuser data/metadata/scaler.json ./data/metadata/scaler.json

RUN python -c "from manabi_precip.inference import MLP02Predictor; MLP02Predictor()"

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import http.client, json, sys; connection = http.client.HTTPConnection('127.0.0.1', 8000, timeout=3); connection.request('GET', '/health'); response = connection.getresponse(); healthy = response.status == 200 and json.loads(response.read()).get('status') == 'healthy'; connection.close(); sys.exit(0 if healthy else 1)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
