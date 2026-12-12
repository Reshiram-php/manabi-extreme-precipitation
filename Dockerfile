FROM python:3.11.15-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /code

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH"

COPY "pyproject.toml" "uv.lock" ".python-version" ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project \
        --format requirements-txt \
        --output-file /tmp/runtime-constraints.txt \
    && uv venv --python 3.11 /opt/venv \
    && uv pip install \
        --python /opt/venv/bin/python \
        --constraints /tmp/runtime-constraints.txt \
        fastapi pydantic uvicorn numpy onnxruntime \
    && rm /tmp/runtime-constraints.txt

COPY "predict.py" ./
COPY "models/mlp02_final.onnx" "./models/"
COPY "data/metadata/scaler.json" "./data/metadata/"

EXPOSE 8000

ENTRYPOINT ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]
