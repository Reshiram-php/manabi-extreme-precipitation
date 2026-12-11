# Deployment Notes

**Status:** Local inference-only Docker container implemented and verified from the repository root. No cloud provider has been selected or provisioned. No public endpoint exists.

## Local Container

The root `Dockerfile` and `.dockerignore` package the existing FastAPI inference service in a non-root, CPU-only container on port `8000`.

```powershell
docker build -t manabi-extreme-precipitation-api:1.0.0 .
docker run -d --name manabi-api -p 8000:8000 manabi-extreme-precipitation-api:1.0.0
Invoke-RestMethod http://127.0.0.1:8000/health
```

The image:

- uses Python `3.11.15` and a multi-stage `uv` build;
- installs only the FastAPI serving stack, NumPy, and ONNX Runtime; PyTorch is not in the runtime image;
- contains the API, ONNX inference modules, frozen scaler, final MLP-02 ONNX artifact, and source metadata;
- excludes training data, notebooks, tests, training scripts, reports, and development dependencies;
- runs as non-root `appuser`;
- exposes port `8000`;
- uses a `/health`-based Docker health check;
- measured `434,578,476` bytes (about 415 MiB), compared with roughly 1.56 GB for the earlier PyTorch runtime.

Service endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /` | Service name, API version, and model name |
| `GET /health` | Model and scaler initialization status |
| `POST /predict` | One observation with seven named features |
| `GET /docs` | Interactive OpenAPI documentation |

See the Docker section in the root [`README.md`](../README.md) for build, run, health-check, prediction, stop, and removal commands.

## Local Verification

The local container was verified for image build, healthy startup, `/`, `/health`, `/docs`, and `/predict`, non-root runtime, package contents, exclusion of project data/notebooks/tests/reports/training scripts, and unhealthy behavior when model loading fails. This is local verification only; it is not evidence of a cloud deployment.

## Not Implemented

- Cloud or Kubernetes manifests
- Public URL or ingress
- TLS termination
- Authentication or authorization
- Rate limiting
- Monitoring, alerting, or centralized logging
- Load or soak testing

`deployment/cloud/` and `deployment/evidence/` are not present because those deployment stages have not been implemented.

## Scope Reminder

The service returns next-day **extreme daily satellite precipitation** model scores and a frozen-threshold `yes`/`no` prediction for ManabÃ­, Ecuador. It is a retrospective statistical model, not an operational warning service. The sigmoid output is a class-weighted model score, not a calibrated probability.

Model and evaluation details:

- [`models/mlp02_final_metadata.json`](../models/mlp02_final_metadata.json)
- [`models/mlp02_onnx_metadata.json`](../models/mlp02_onnx_metadata.json)
