# Manabí Extreme Precipitation Prediction

<img src="figures/banner.jpg" alt="Manabí Extreme Precipitation Prediction banner" width="100%">

## Overview

End-to-end Deep Learning portfolio project for next-day **extreme daily precipitation**
prediction per grid cell in **Manabí, Ecuador**. The model uses the preceding seven days of
satellite precipitation context and is served by a FastAPI application running the exported
ONNX graph with ONNX Runtime.

> **Scope:** This project predicts next-day extreme daily satellite precipitation per grid cell.
> It is a retrospective statistical model, not an operational warning system.

**Project status:** MLP-02 is trained, exported to ONNX, and evaluated once on TEST. The FastAPI
service and the local CPU Docker image use ONNX Runtime for inference. Local Kubernetes manifests
(Deployment, Service, and HPA) and a Kind workflow are provided in `k8s/`.

## Problem Definition

For a target grid cell, the input is seven consecutive daily precipitation values from days
`t-6` through `t`, ordered oldest to newest. The binary label is `1` when next-day precipitation
at day `t+1` strictly exceeds that cell's historical 95th-percentile threshold (`q95_all`), and
`0` otherwise.

- **Prediction target:** next-day extreme daily satellite precipitation.
- **Intended use:** retrospective statistical one-day-ahead prediction and ML engineering demonstration.
- **Out of scope:** impact forecasting, numerical weather prediction, and real-time operational warning.
- **Model output:** one sigmoid model score, the frozen operating threshold, and a binary `yes`/`no`
  prediction. The score is ranking-oriented and is **not a calibrated probability**.

## Dataset

- **Primary source:** NASA GPM IMERG Final Run Daily V07 (`GPM_3IMERGDF`), DOI
  `10.5067/GPM/IMERGDF/DAY/07`, collection `C2723754864-GES_DISC`.
- **Coverage:** 1998-01-01 through 2025-09-30 on the IMERG 0.1° grid.
- **Spatial domain:** the official CONALI/SNGRE Manabí provincial polygon, intersected with the
  Natural Earth 10m Land v5.1.1 mask.
- **Target mask:** 158 polygon target cells; 157 are eligible land cells. Cell `G13C08` is the
  documented target-land conflict and is excluded from the eligible land set while the 158-cell
  target record is preserved.
- **Labels:** per-cell `q95_all` thresholds computed from TRAIN labels only. The label comparison
  is strict `>`.
- **Features:** `precip_lag_7d`, `precip_lag_6d`, `precip_lag_5d`, `precip_lag_4d`,
  `precip_lag_3d`, `precip_lag_2d`, `precip_lag_1d`.
- **Splits:** chronological TRAIN/VALIDATION partitions with purge gaps. The exported NPZ files
  store contiguous `sample_index` values but no dates or cell identifiers, so exact dates and purge
  placement are not independently verifiable. TEST was opened once after the operating threshold
  was frozen.
- **Export provenance:** the NPZ arrays were exported by the companion ETL repository
  [Reshiram-php/etl-manabi-precipitation](https://github.com/Reshiram-php/etl-manabi-precipitation).

| Split | Rows | Positives | Positive prevalence |
|---|---:|---:|---:|
| TRAIN | 1,145,786 | 57,302 | 5.0011% |
| VALIDATION | 228,278 | 8,508 | 3.7270% |
| TEST | 213,834 | 10,487 | 4.9043% |

<img src="figures/target_land_mask.svg" alt="Map of the Manabí study domain showing 157 eligible target land cells in green and one target-mask conflict cell, G13C08, in red" width="560">

*Geographic study area. The original polygon target mask contains 158 targets; 157 are eligible
land cells, and G13C08 is the documented conflict/exclusion. This figure represents the geographic
study domain, not a prediction output.*

## Exploratory Data Analysis

The target is strongly imbalanced: extreme precipitation represents 5.0011% of TRAIN rows and
3.7270% of VALIDATION rows. Accuracy would therefore be misleading, so Average Precision is the
primary metric.

<img src="figures/eda_class_distribution.png" alt="TRAIN and VALIDATION class distribution showing rare extreme precipitation events" width="620">

The seven features are consecutive daily precipitation lags, so they describe overlapping windows
rather than independent variables. The class-conditional distributions show that extreme cases
concentrate in the upper tail of the precipitation distribution, while still overlapping with
non-extreme cases.

<img src="figures/eda_feature_distributions.png" alt="Distributions of the seven scaled precipitation lag features" width="760">

<img src="figures/eda_positive_vs_negative.png" alt="Comparison of precipitation lag distributions for positive and negative extreme-event labels" width="760">

The lag correlation heatmap makes the temporal overlap explicit: adjacent days are strongly
related, which limits the value of treating the seven lags as independent signals.

<img src="figures/eda_correlation_heatmap.png" alt="Correlation heatmap of the seven precipitation lag features" width="560">

Extreme thresholds are cell-specific. The per-cell map shows why a single global precipitation
cutoff would mix different climatological regimes.

<img src="figures/eda_threshold_by_cell.png" alt="Per-cell q95 precipitation thresholds across the Manabí target grid" width="620">

The reference baselines confirm the difficulty: climatology has VALIDATION AP
`0.037270345806429` (the prevalence floor), while persistence using `precip_lag_1d` reaches AP
`0.10446080555855558` and ROC-AUC `0.7784318401194701`. Persistence carries signal, but it is not
sufficient on its own.

## Methodology

- **Reference baselines:** climatology (constant TRAIN prevalence) and persistence
  (score = `precip_lag_1d`), evaluated on the same VALIDATION rows.
- **Selected model:** MLP-02, a compact multilayer perceptron with hidden dimensions `(32, 16)`,
  ReLU activations, no dropout, and 801 parameters. Training and export use PyTorch; serving uses
  the exported ONNX graph with ONNX Runtime.
- **Training objective:** `BCEWithLogitsLoss` with the TRAIN positive-class weight
  `18.995567321777` (`57,302` positives and `1,088,484` negatives).
- **Final training:** 100% of TRAIN, seed `44`, 11 fixed epochs, Adam, learning rate `3e-4`, batch
  size `4096`, no weight decay, and no validation-based early stopping. The serialized artifact is
  `models/mlp02_final.pt`.
- **Preprocessing:** raw precipitation is transformed with a frozen `log1p` plus z-score scaler
  fitted on TRAIN (`mean = 0.7042658531080649`, `std = 1.0614416860653022`). Training arrays are
  already scaled and must not be rescaled.
- **ONNX contract:** input `features` has shape `(batch, 7)` and output `logit` has shape
  `(batch,)`; opset 17 and dynamic batch. The API applies the scaler and sigmoid.
- **Primary metric:** Average Precision (AP), the step-wise area under the precision-recall curve.
  ROC-AUC, log-loss, and Brier score are reported as secondary diagnostics.
- **Operating threshold:** the F1-maximizing threshold on VALIDATION is `0.6975905895233154`. It
  was frozen before TEST was read and is applied as `model_score >= threshold` to produce
  `prediction = "yes"`; otherwise `prediction = "no"`.

## Model Selection

The refactored notebook screens MLP variants on TRAIN/VALIDATION, then compares MLP-02 with the
existing X-10 model at matched seeds 42, 43, and 44. TEST is never opened in the notebook.

| Seed | MLP-02 VALIDATION AP | MLP-02 ROC-AUC | Best epoch |
|---:|---:|---:|---:|
| 42 | 0.11379988755117393 | 0.8133925404746882 | 17 |
| 43 | 0.1143486789560273 | 0.8139907630704828 | 3 |
| 44 | 0.11514323157270945 | 0.8141341795036865 | 11 |
| Mean | 0.11443059935997023 | 0.8138391610162858 | — |
| Sample SD | 0.0006754083982935327 | — | — |

X-10 achieved a mean AP of `0.11459409968784552`, only `0.000163500328` above MLP-02. That gap is
smaller than the observed seed variability and the per-seed direction is inconsistent, so the
simpler, smaller, and faster MLP-02 was selected. No statistical significance is claimed.

The final artifact uses seed 44, the highest observed VALIDATION AP among the matched seeds. Seed
selection was informed by VALIDATION, so the final scores are not an independent evaluation.

<img src="figures/mlp_architecture_comparison.png" alt="Comparison of the candidate MLP architectures" width="720">

## Evaluation

### VALIDATION

The table below is **VALIDATION** only and was used for model and seed selection.

| Model | AP | ROC-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| Climatology | 0.037270345806429 | 0.500000000000000 | 0.16103652478475347 | 0.03604359354201663 |
| Persistence | 0.10446080555855558 | 0.7784318401194701 | — | — |
| MLP-02, seed 44 (final) | 0.11514323157270945 | 0.8141341795036865 | 0.4634665548801422 | 0.1608981192111969 |

Matched-seed MLP-02 AP across seeds 42, 43, and 44 was mean `0.11443059935997023` with sample SD
`0.0006754083982935327` and range `0.11379988755117393` to `0.11514323157270945`.

The final model uses seed 44. Seed 44 was selected after observing the highest VALIDATION AP among
the matched seeds, so the final seed-44 metrics reproduce that selected run and are **not an
independent evaluation**. VALIDATION is a single reused set, and model/seed selection makes the
reported scores optimistic relative to unseen data.

Class-weighted scores inflate probabilities, so log-loss and Brier are transparency diagnostics
rather than calibrated frequencies. No post-hoc probability calibration is applied.

### TEST

TEST was evaluated once after the operating threshold was frozen on VALIDATION. It was not used
for model selection, seed selection, calibration, or threshold tuning.

| Split | Rows | Positives | Prevalence | AP | ROC-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST | 213,834 | 10,487 | 4.9043% | 0.16599632848875454 | 0.8225653348408997 | 0.5743240714073181 | 0.20659573376178741 |

At the frozen threshold `0.6975905895233154`:

| Precision | Recall | F1 | Predicted positive rate |
|---:|---:|---:|---:|
| 0.14568297790156337 | 0.6833222084485554 | 0.24016354983577987 | 23.0034% |

Confusion matrix: TN `161,324`, FP `42,023`, FN `3,321`, TP `7,166`.

The TEST AP is higher than VALIDATION AP, but the two splits have different prevalence and the
comparison is descriptive. This is a single held-out evaluation without confidence intervals, and
VALIDATION had already informed model and seed selection. The frozen threshold remains a project
decision, not a universally optimal operating point.

## How to Run

Requires Python `3.11.15` and `uv`. Training and ONNX export use CPU-only PyTorch; inference uses
ONNX Runtime.

```powershell
uv sync --frozen
```

### Start the API

```powershell
uv run uvicorn predict:app --host 127.0.0.1 --port 8000
```

Alternatively:

```powershell
uv run python predict.py
```

Interactive documentation is available at `http://localhost:8000/docs`.

### Request a prediction

```powershell
$body = '{"precip_lag_7d":0.0,"precip_lag_6d":1.0,"precip_lag_5d":2.0,"precip_lag_4d":3.0,"precip_lag_3d":4.0,"precip_lag_2d":5.0,"precip_lag_1d":6.0}'

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict `
  -Method Post -ContentType "application/json" -Body $body
```

Response:

```json
{
  "model_score": 0.716079831123352,
  "threshold": 0.6975905895233154,
  "prediction": "yes"
}
```

The request expects seven non-negative mm/day values in oldest-to-newest order. Missing, negative,
or non-finite values return HTTP `422`. The API returns `model_score` as a class-weighted model
score, not a calibrated probability, and the binary `prediction` is derived from the frozen
threshold.

### Evaluate TEST

```powershell
uv run python test.py
```

To also call a running API with the built-in example:

```powershell
uv run python test.py --url http://127.0.0.1:8000/predict
```

`test.py` is the one-shot TEST evaluation of the frozen ONNX artifact. It also reports the frozen
threshold and predicted positive rate.

### Retrain and re-export

```powershell
uv run python train.py
uv run python export_onnx.py
```

`train.py` regenerates `models/mlp02_final.pt` from 100% of TRAIN. `export_onnx.py` regenerates
`models/mlp02_final.onnx`, runs `onnx.checker`, and verifies ONNX Runtime logits against PyTorch on
synthetic inputs plus the head of VALIDATION. It prints the ONNX SHA-256 and a sample prediction.

### Notebook

The analysis notebook is in `notebooks/`. It uses TRAIN and VALIDATION only and never opens TEST.
Launch JupyterLab without adding it to the project environment:

```powershell
uv run --with jupyterlab jupyter lab notebooks/notebook.ipynb
```

### Docker

Docker only needs Docker Desktop; Python and `uv` are installed inside the image. The runtime image
serves the frozen ONNX model with ONNX Runtime and does not install PyTorch.

```powershell
docker build -t manabi-extreme-precipitation-api:1.0.0 .
docker run -d --name manabi-api -p 8000:8000 manabi-extreme-precipitation-api:1.0.0
```

Then open `http://localhost:8000/docs` or send the request shown above to
`http://localhost:8000/predict`.

Stop and remove the container:

```powershell
docker stop manabi-api
docker rm manabi-api
```

### Kubernetes (Kind)

The manifests in `k8s/` deploy two replicas behind a `NodePort` Service and scale between 2 and 10
replicas with a CPU-based Horizontal Pod Autoscaler. The image is loaded into a local Kind cluster,
so no registry is required.

Prerequisites: Docker Desktop, `kubectl`, and `kind`.

```powershell
kind create cluster --name manabi

docker build -t manabi-extreme-precipitation-api:1.0.0 .
kind load docker-image manabi-extreme-precipitation-api:1.0.0 --name manabi

kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods
```

Kind does not expose `NodePort` on the host, so forward it locally:

```powershell
kubectl port-forward service/manabi-extreme-precipitation-api 30080:8000
```

Then check the health endpoint and request a prediction:

```powershell
curl.exe http://localhost:30080/health
Invoke-RestMethod -Uri http://localhost:30080/predict `
  -Method Post -ContentType "application/json" -Body $body
```

Enable autoscaling by installing the metrics server and the HPA:

```powershell
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch -n kube-system deployment metrics-server --type=json --patch-file k8s/metrics-server-kind-patch.json
kubectl apply -f k8s/hpa.yaml
kubectl get hpa
```

Generate load in another terminal and watch the replicas scale:

```powershell
uv run python load_test.py
kubectl get hpa -w
```

Remove the resources and cluster:

```powershell
kubectl delete -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml
kind delete cluster --name manabi
```

## API Reference

| Endpoint | Purpose |
|---|---|
| `POST /predict` | One observation with seven named features |
| `GET /health` | Liveness and readiness probe target |
| `GET /docs` | Interactive OpenAPI documentation |
| `GET /openapi.json` | OpenAPI schema |

`POST /predict` expects a flat JSON object with the seven named features:

```json
{
  "precip_lag_7d": 0.0,
  "precip_lag_6d": 1.0,
  "precip_lag_5d": 2.0,
  "precip_lag_4d": 3.0,
  "precip_lag_3d": 4.0,
  "precip_lag_2d": 5.0,
  "precip_lag_1d": 6.0
}
```

The API response contains only `model_score`, `threshold`, and `prediction`; the raw logit is not
exposed.

## Docker Image Details

The image is CPU-only, exposes port `8000`, and installs only the serving dependencies:
FastAPI, Pydantic, Uvicorn, NumPy, and ONNX Runtime. It copies `predict.py`, the frozen ONNX model,
and the fitted scaler. PyTorch, training data, notebooks, reports, and test data are excluded from
the build context.

The container defines `GET /health` for Kubernetes liveness and readiness probes and `POST /predict`
for inference.

## Repository Structure

```text
manabi-extreme-precipitation/
├── README.md                  # Overview, results, and setup
├── LICENSE                    # MIT license
├── pyproject.toml             # Project config and dependencies
├── uv.lock                    # Locked dependency versions
├── .python-version            # Python 3.11.15
├── Dockerfile                 # CPU-only ONNX Runtime image
├── .dockerignore              # Excludes data, notebooks, and training artifacts
├── model.py                   # MLP-02 architecture
├── train.py                   # Final PyTorch training entry point
├── export_onnx.py             # ONNX export and parity validation
├── predict.py                 # FastAPI service using ONNX Runtime
├── test.py                    # One-shot TEST evaluation and optional API call
├── load_test.py               # Concurrent load test for the HPA
├── k8s/
│   ├── deployment.yaml        # Deployment with probes and resource limits
│   ├── service.yaml           # NodePort Service on port 30080
│   ├── hpa.yaml               # CPU-based Horizontal Pod Autoscaler
│   └── metrics-server-kind-patch.json  # Kind TLS patch for metrics-server
├── models/
│   ├── mlp02_final.pt         # Frozen PyTorch state dict
│   └── mlp02_final.onnx       # Frozen ONNX serving artifact
├── data/
│   ├── processed/             # Train, validation, and test NPZ files
│   └── metadata/              # Fitted scaler and per-cell thresholds
├── figures/                   # EDA, architecture, and evaluation plots
├── notebooks/                 # Exploratory and modeling notebook
└── reports/
    └── training/
        └── selected_mlp_config.json
```

## Reproducibility

- **Environment:** Python `3.11.15`; CPU-only PyTorch for training/export, ONNX Runtime for
  inference, and exact dependency versions from `uv.lock`.
- **Seed:** final artifact uses seed `44`.
- **Data:** TRAIN and VALIDATION arrays are used for fitting and selection; TEST was read once for
  the reported final evaluation and was not used for tuning.
- **Operating threshold:** `0.6975905895233154`, selected by F1 on VALIDATION and frozen in
  `predict.py`, `test.py`, and `export_onnx.py`.

| Asset | SHA-256 |
|---|---|
| `data/processed/train/train.npz` | `805b09e8360a32e2d2ebcd938a6facda704af047e7e2719714dde3a1711cea1e` |
| `data/processed/validation/validation.npz` | `b9a33eb7389b1a1d6942427aed1fe1dd8d01419ca605e482d75c18d080027985` |
| `data/processed/test/test.npz` | `59128a543f257cd84705d0e51fe668d494d1eefc040c2818d05ed87fb7e26b8c` |
| `data/metadata/scaler.json` | `29585c9bd5468e1458d9c6a94fc122ccbca05686a1d57048b676e360481c62e3` |
| `models/mlp02_final.pt` | `5fad12c2e51d32b16ab6b9c5644d075f56d7082a4a5d30f2666cd0b712e4e21e` |
| `models/mlp02_final.onnx` | `1118a199ad8255b7e5159186e49058bfd040f34a404b15a253e22aa50ba165ed` |

Rebuild and verify the artifact from the repository root:

```powershell
uv sync --frozen
uv run python train.py
uv run python export_onnx.py
uv run python test.py
```

The expected MLP-02 seed-44 VALIDATION metrics are AP `0.11514323157270945`, ROC-AUC
`0.8141341795036865`, log-loss `0.4634665548801422`, and Brier score `0.1608981192111969`.
These reproduce the selected run, but they are not an independent evaluation because VALIDATION
informed model and seed selection.

## Limitations and Future Work

- **Precipitation-only target.** Labels are satellite precipitation extremes; no hydrological,
  exposure, or damage data are used.
- **Single TEST evaluation.** TEST was opened once after the threshold freeze and was not used for
  tuning, but VALIDATION still influenced model and seed selection. The reported TEST metrics are
  one held-out estimate without confidence intervals.
- **No probability calibration.** The sigmoid output is a class-weighted model score, not a
  natural-prevalence risk probability. The binary `yes`/`no` prediction applies a frozen
  VALIDATION-selected threshold and is not an operational warning level.
- **Satellite-derived labels.** No INAMHI gauge validation is included.
- **Temporal assumptions.** The NPZ arrays cannot prove exact chronological ordering or purge
  placement.
- **Spatial validation is limited.** The current arrays do not carry cell identifiers, so
  spatial-block holdout evaluation is not yet available.
- **Local deployment only.** The Kubernetes manifests target a local Kind cluster. Authentication,
  rate limiting, TLS, monitoring, persistent storage, and cloud load balancing are not implemented.
  Load testing is limited to the included `load_test.py` HPA demo.

Future work includes external temporal or spatial holdout evaluation, probability-calibration
study, cost-sensitive threshold analysis, gauge-based validation, and a production deployment
workflow.

## Documentation

- [Analysis notebook](notebooks/notebook.ipynb)
- [Selected model configuration](reports/training/selected_mlp_config.json)
- [MIT License](LICENSE)
