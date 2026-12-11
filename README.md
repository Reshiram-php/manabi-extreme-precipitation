# Manabí Extreme Precipitation Prediction

<img src="figures/banner.svg" alt="Manabí Extreme Precipitation Prediction banner" width="100%">

## Overview

End-to-end Deep Learning portfolio project for next-day **extreme daily precipitation** prediction per grid cell in **Manabí, Ecuador**. The model uses the preceding seven days of satellite precipitation context and is exposed through a JSON CLI, a FastAPI service, and a local CPU Docker container.

> **Scope:** This project predicts next-day extreme daily satellite precipitation per grid cell. It is a retrospective statistical model, not an operational warning system.

**Project status:** MLP-02 is trained, exported to ONNX, and evaluated once on TEST. The JSON CLI and FastAPI service run with ONNX Runtime and return a frozen-threshold `yes`/`no` prediction alongside the logit and model score. The HTTP smoke-test script and local inference-only Docker image are implemented. Cloud/Kubernetes deployment is not implemented yet.

## Problem Definition

For a target grid cell, the input is seven consecutive daily precipitation values from days `t-6` through `t`, ordered oldest to newest. The binary label is `1` when next-day precipitation at day `t+1` strictly exceeds that cell's historical 95th-percentile threshold (`q95_all`), and `0` otherwise.

- **Prediction target:** next-day extreme daily satellite precipitation.
- **Intended use:** retrospective statistical one-day-ahead prediction and ML engineering demonstration.
- **Out of scope:** impact forecasting, numerical weather prediction, and real-time operational warning.
- **Model output:** one raw logit, one sigmoid model score, the frozen operating threshold, and a binary `yes`/`no` prediction. The score is ranking-oriented and is **not a calibrated probability**.

## Dataset

- **Primary source:** NASA GPM IMERG Final Run Daily V07 (`GPM_3IMERGDF`), DOI `10.5067/GPM/IMERGDF/DAY/07`, collection `C2723754864-GES_DISC`.
- **Coverage:** 1998-01-01 through 2025-09-30 on the IMERG 0.1° grid.
- **Spatial domain:** the official CONALI/SNGRE Manabí provincial polygon, intersected with the Natural Earth 10m Land v5.1.1 mask.
- **Target mask:** 158 polygon target cells; 157 are eligible land cells. Cell `G13C08` is the documented target-land conflict and is excluded from the eligible land set while the 158-cell target record is preserved.
- **Labels:** per-cell `q95_all` thresholds computed from TRAIN labels only. The label comparison is strict `>`.
- **Features:** `precip_lag_7d`, `precip_lag_6d`, `precip_lag_5d`, `precip_lag_4d`, `precip_lag_3d`, `precip_lag_2d`, `precip_lag_1d`.
- **Splits:** chronological TRAIN/VALIDATION partitions with purge gaps, as documented upstream. The exported NPZ files store contiguous `sample_index` values but no dates or cell identifiers, so exact dates and purge placement are not independently verifiable. TEST was opened once after the operating threshold was frozen.
- **Export provenance:** the NPZ arrays were exported by the companion ETL repository [Reshiram-php/etl-manabi-precipitation](https://github.com/Reshiram-php/etl-manabi-precipitation). The runtime hashes of the TRAIN, VALIDATION, and TEST arrays are pinned below.

| Split | Rows | Positive prevalence |
|---|---:|---:|
| TRAIN | 1,145,786 | 5.0011% |
| VALIDATION | 228,278 | 3.7270% |
| TEST | 213,834 | 4.9043% |

<img src="figures/target_land_mask.svg" alt="Map of the Manabí study domain showing 157 eligible target land cells in green and one target-mask conflict cell, G13C08, in red" width="560">

*Geographic study area. The original polygon target mask contains 158 targets; 157 are eligible land cells, and G13C08 is the documented conflict/exclusion. This figure represents the geographic study domain, not a prediction output.*

## Exploratory Data Analysis

The target is strongly imbalanced: extreme precipitation represents 5.0011% of TRAIN rows and 3.7270% of VALIDATION rows. Accuracy would therefore be misleading, so Average Precision is the primary metric.

<img src="figures/eda_class_distribution.png" alt="TRAIN and VALIDATION class distribution showing rare extreme precipitation events" width="620">

The seven features are consecutive daily precipitation lags, so they describe overlapping windows rather than independent variables. The class-conditional distributions show that extreme cases concentrate in the upper tail of the precipitation distribution, while still overlapping with non-extreme cases.

<img src="figures/eda_feature_distributions.png" alt="Distributions of the seven scaled precipitation lag features" width="760">

<img src="figures/eda_positive_vs_negative.png" alt="Comparison of precipitation lag distributions for positive and negative extreme-event labels" width="760">

The lag correlation heatmap makes the temporal overlap explicit: adjacent days are strongly related, which limits the value of treating the seven lags as independent signals.

<img src="figures/eda_correlation_heatmap.png" alt="Correlation heatmap of the seven precipitation lag features" width="560">

Extreme thresholds are cell-specific. The per-cell map shows why a single global precipitation cutoff would mix different climatological regimes.

<img src="figures/eda_threshold_by_cell.png" alt="Per-cell q95 precipitation thresholds across the Manabí target grid" width="620">

The reference baselines confirm the difficulty: climatology has VALIDATION AP `0.037270345806429` (the prevalence floor), while persistence using `precip_lag_1d` reaches AP `0.10446080555855558` and ROC-AUC `0.7784318401194701`. Persistence carries signal, but it is not sufficient on its own.

## Methodology

- **Reference baselines:** climatology (constant TRAIN prevalence) and persistence (score = `precip_lag_1d`), evaluated on the same VALIDATION rows.
- **Selected model:** MLP-02, a compact multilayer perceptron with hidden dimensions `(32, 16)`, ReLU activations, no dropout, no weight decay, and 801 parameters. Training and export use PyTorch; serving uses the exported ONNX graph with ONNX Runtime.
- **Training objective:** `BCEWithLogitsLoss` with positive class weight `18.99556734494433`.
- **Optimization:** Adam, learning rate `3e-4`, batch size `4096`, at most 20 epochs, early-stopping patience 3, and best-state selection by Average Precision on the last 10% of TRAIN rows. This is a row-count tail, not an independently verifiable date-boundary split.
- **Preprocessing:** raw precipitation is transformed with a frozen `log1p` plus z-score scaler fitted on TRAIN; training arrays are already scaled and must not be rescaled.
- **Primary metric:** Average Precision (AP), the step-wise area under the precision-recall curve. ROC-AUC, log-loss, and Brier score are reported as secondary diagnostics.
- **Operating threshold:** the F1-maximizing threshold on VALIDATION is `0.6975905895233154`. It was frozen before TEST was read and is applied as `model_score >= threshold` to produce `prediction = "yes"`; otherwise `prediction = "no"`.

## Model Selection

The initial MLP screen evaluated 8 configurations. A later expansion evaluated 10 MLP configurations plus seed-robustness runs. The final decision compared MLP-02 with the existing X-10 model at matched seeds 42, 43, and 44.

| Seed | MLP-02 VALIDATION AP | MLP-02 ROC-AUC |
|---:|---:|---:|
| 42 | 0.11379988755117393 | 0.8133925404746882 |
| 43 | 0.1143486789560273 | 0.8139907630704828 |
| 44 | 0.11514323157270945 | 0.8141341795036865 |
| Mean | 0.11443059935997023 | 0.8138391610162858 |
| Sample SD | 0.0006754083982935327 | — |

X-10 achieved a mean AP of `0.11459409968784552`, only `0.000163500328` above MLP-02. That gap is smaller than the observed seed variability and the per-seed direction is inconsistent, so the simpler, smaller, and faster MLP-02 was selected. No statistical significance is claimed.

The final artifact uses seed 44, the highest observed VALIDATION AP among the matched seeds. Seed selection was informed by VALIDATION, so the final scores are not an independent evaluation.

<img src="figures/mlp_architecture_comparison.png" alt="Comparison of the candidate MLP architectures" width="720">

## Evaluation

### VALIDATION

The table below is **VALIDATION** only and was used for model and seed selection.

| Model | AP | ROC-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|
| Climatology | 0.037270345806429 | 0.500000000000000 | 0.16103652478475347 | 0.03604359354201663 |
| Persistence | 0.10446080555855558 | 0.7784318401194701 | — | — |
| MLP-02, seed 44 (final) | 0.11514323157270945 | 0.8141341795036865 | 0.4634665548801422 | 0.1608981192111969 |

Matched-seed MLP-02 AP across seeds 42, 43, and 44 was mean `0.11443059935997023` with sample SD `0.0006754083982935327` and range `0.11379988755117393` to `0.11514323157270945`. A circular block-bootstrap diagnostic estimated a 95% AP interval of `0.08419520857209609` to `0.141609423380831`.

The final model uses seed 44. Seed 44 was selected after observing the highest VALIDATION AP among the matched seeds, so the final seed-44 metrics reproduce that selected run and are **not an independent evaluation**. VALIDATION is a single reused set, and model/seed selection makes the reported scores optimistic relative to unseen data.

Class-weighted scores inflate probabilities, so log-loss and Brier are transparency diagnostics rather than calibrated frequencies. No post-hoc probability calibration is applied.

### TEST

TEST was evaluated once after the operating threshold was frozen on VALIDATION. It was not used for model selection, seed selection, calibration, or threshold tuning.

| Split | Rows | Positives | Prevalence | AP | ROC-AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEST | 213,834 | 10,487 | 4.9043% | 0.16570360956998667 | 0.8224056661413658 | 0.5733464360237122 | 0.20527251064777374 |

At the frozen threshold `0.6975905895233154`:

| Precision | Recall | F1 | Predicted positive rate |
|---:|---:|---:|---:|
| 0.14842174531405888 | 0.6667302374368266 | 0.24279463851656366 | 22.0306% |

Confusion matrix: TN `163,230`, FP `40,117`, FN `3,495`, TP `6,992`.

The TEST AP is higher than VALIDATION AP, but the two splits have different prevalence and the comparison is descriptive. This is a single held-out evaluation without confidence intervals, and VALIDATION had already informed model and seed selection. The frozen threshold remains a project decision, not a universally optimal operating point.

## How to Run

There are two ways to run the project. The `uv` route is for local inference, testing, and retraining. The Docker route serves the frozen model and needs only Docker; the smoke-test script is optional and runs outside the container.

### Option A: uv

Requires Python `3.11.15` and `uv`. Training and ONNX export use CPU-only PyTorch; inference uses ONNX Runtime.

```powershell
uv sync --frozen
uv run python -m unittest discover -s tests -v
```

If you prefer a plain virtual environment instead of `uv`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

From the activated environment, use `python` instead of `uv run python` in the commands below.

#### CLI inference

Save this JSON as `input.json` and edit the seven values to try different inputs:

```json
{
  "input_kind": "raw",
  "features": {
    "precip_lag_7d": 0.0,
    "precip_lag_6d": 1.0,
    "precip_lag_5d": 2.0,
    "precip_lag_4d": 3.0,
    "precip_lag_3d": 4.0,
    "precip_lag_2d": 5.0,
    "precip_lag_1d": 6.0
  }
}
```

Then run:

```powershell
uv run python predict.py input.json
```

Expected output:

```json
{
  "logit": 0.8678695559501648,
  "model_score": 0.704302191734314,
  "threshold": 0.6975905895233154,
  "prediction": "yes",
  "input_kind": "raw",
  "model_name": "MLP-02"
}
```

`raw` input expects non-negative mm/day values. `scaled` input expects values that have already been transformed. `predict.py` processes one observation per invocation. `prediction` is `yes` when `model_score >= threshold`; `model_score` is not a calibrated probability.

#### API service

Start the service in one terminal:

```powershell
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In another terminal, check health and send the built-in example through HTTP:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
uv run python predict_test.py
```

`predict_test.py` sends the built-in example when `--input` is omitted. To send your own values, save the JSON above and run `uv run python predict_test.py --input input.json`; the script converts the CLI `features` object into the API request schema. The API returns the same JSON shown above. Interactive documentation is at `http://localhost:8000/docs`.

#### Optional retraining

To retrain the final artifact instead of using the frozen weights:

```powershell
uv run python train.py
```

Training requires the TRAIN/VALIDATION arrays and regenerates `models/mlp02_final.pt` plus `models/mlp02_final_metadata.json`. Re-export the serving artifact and validate numerical parity with:

```powershell
uv run python export_onnx.py
```

This regenerates `models/mlp02_final.onnx` and `models/mlp02_onnx_metadata.json`.

#### Notebooks

The analysis notebook is in `notebooks/`. Launch JupyterLab without adding it to the project environment:

```powershell
uv run --with jupyterlab jupyter lab notebooks/notebook.ipynb
```

### Option B: Docker

Docker only needs Docker Desktop; Python and `uv` are installed inside the image. The image serves the frozen ONNX model with ONNX Runtime and is inference-only; PyTorch is not installed in the runtime image.

```powershell
docker build -t manabi-extreme-precipitation-api:1.0.0 .
docker run -d --name manabi-api -p 8000:8000 manabi-extreme-precipitation-api:1.0.0
Invoke-RestMethod http://127.0.0.1:8000/health
```

Open `http://localhost:8000/docs` and use `POST /predict`. To send the built-in example from the host, run `uv run python predict_test.py`; this requires the `uv` environment from Option A.

`requirements.txt` is provided for compatibility; `pyproject.toml` and `uv.lock` are the primary dependency definition.

## API Reference

| Endpoint | Purpose |
|---|---|
| `GET /` | Service name, API version, and model name |
| `GET /health` | Model and scaler initialization status |
| `POST /predict` | One observation with seven named features |
| `GET /docs` | Interactive OpenAPI documentation |

`POST /predict` expects a flat JSON object: `input_kind` plus the seven named features. The script `predict_test.py` sends this request for you:

```powershell
$body = '{"input_kind":"raw","precip_lag_7d":0.0,"precip_lag_6d":1.0,"precip_lag_5d":2.0,"precip_lag_4d":3.0,"precip_lag_3d":4.0,"precip_lag_2d":5.0,"precip_lag_1d":6.0}'

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict `
  -Method Post -ContentType "application/json" -Body $body
```

Response:

```json
{
  "logit": 0.8678695559501648,
  "model_score": 0.704302191734314,
  "threshold": 0.6975905895233154,
  "prediction": "yes",
  "input_kind": "raw",
  "model_name": "MLP-02"
}
```

Invalid input returns HTTP `422`: missing or extra features, negative `raw` precipitation, non-finite numbers, or an invalid `input_kind`. An unavailable model, scaler, or threshold returns HTTP `503` or `500` as appropriate. The API returns `model_score` as a class-weighted model score, not a calibrated probability, and the binary `prediction` is derived from the frozen threshold.

## Docker Image Details

The image is CPU-only, runs as the non-root `appuser`, exposes port `8000`, and uses a `/health`-based Docker health check. It contains the API, inference modules, ONNX model, source metadata, scaler, frozen operating threshold, and locked runtime dependencies, but excludes PyTorch, training data, notebooks, tests, training scripts, and reports. The measured compressed image size is `434,578,492` bytes (about 415 MiB), down from roughly 1.56 GB for the earlier PyTorch runtime.

Stop and remove the container:

```powershell
docker stop manabi-api
docker rm manabi-api
```

Kubernetes and cloud deployment are not implemented yet.

## Repository Structure

```text
manabi-extreme-precipitation/
├── README.md                  # Overview, results, and setup
├── LICENSE                    # MIT license
├── pyproject.toml             # Project config and dependencies
├── uv.lock                    # Locked dependency versions
├── requirements.txt           # Pip-compatible dependency export
├── Dockerfile                 # CPU-only inference image
├── .dockerignore              # Excludes data, tests, and training code
├── train.py                   # PyTorch training entry point
├── export_onnx.py             # ONNX export and parity validation
├── predict.py                 # CLI inference (JSON input, yes/no output)
├── predict_test.py            # HTTP smoke test for the running API
├── evaluate_test.py           # One-shot TEST set evaluation
├── api/
│   └── main.py                # FastAPI inference service
├── src/
│   ├── manabi_precip/         # Core package (model, train, inference)
│   └── reference/             # Feature scaling utilities
├── models/                    # ONNX model, weights, metadata, threshold
├── data/
│   ├── processed/             # Train, validation, and test NPZ files
│   └── metadata/              # Fitted scaler and class weights
├── figures/                   # EDA, architecture, and evaluation plots
├── deployment/                # Deployment notes (cloud/ and evidence/)
├── notebooks/                 # Exploratory and modeling notebook
├── reports/                   # Training and evaluation reports
└── tests/                     # Unit and integration tests
```

## Reproducibility

- **Environment:** Python `3.11.15`; CPU-only PyTorch for training/export, ONNX Runtime for inference, and exact dependency versions from `uv.lock`.
- **Seed:** final artifact uses seed `44`.
- **Data:** TRAIN and VALIDATION arrays are used for fitting and selection; TEST was read once for the reported final evaluation and was not used for tuning.
- **Operating threshold:** `0.6975905895233154`, selected by F1 on VALIDATION and frozen in `models/mlp02_operating_threshold.json`.

| Asset | SHA-256 |
|---|---|
| `data/processed/train/train.npz` | `805b09e8360a32e2d2ebcd938a6facda704af047e7e2719714dde3a1711cea1e` |
| `data/processed/validation/validation.npz` | `b9a33eb7389b1a1d6942427aed1fe1dd8d01419ca605e482d75c18d080027985` |
| `data/processed/test/test.npz` | `59128a543f257cd84705d0e51fe668d494d1eefc040c2818d05ed87fb7e26b8c` |
| `data/metadata/scaler.json` | `29585c9bd5468e1458d9c6a94fc122ccbca05686a1d57048b676e360481c62e3` |
| `data/metadata/class_weights.json` | `727cd1544cbf89617a5a0b9e4d267229c0f4d4b3a48f458e9df888da56ac401c` |
| `models/mlp02_final.pt` | `30e8e523803ef8d271b4d7cd5f1fd11c54886d2193e41d550e6828744f328871` |
| `models/mlp02_final.onnx` | `9586dd3aa79951317b0dec81a18af85fecaa88082d95aa90445a20fb5513d7d6` |
| `models/mlp02_final_metadata.json` | `0d8dd0aece1567ed458150fde1be8f893357e1f9c7be2fef45fec7eb142818b3` |
| `models/mlp02_onnx_metadata.json` | `3497be4d29541f6dd877ce5dcfac9c59f8879714dfd03cb906b11854bb3dde25` |
| `models/mlp02_operating_threshold.json` | `fd84abcc413fd004b4830587802b1272a8fed7194ba032172b08a5c4c633db38` |

Rebuild and verify the artifact from the repository root:

```powershell
uv sync --frozen
uv run python -m unittest discover -s tests -v
uv run python train.py --seed 44 --validate-only
uv run python train.py --seed 44
uv run python export_onnx.py
```

`--validate-only` checks inputs, configuration, and metadata without writing artifacts. The second command regenerates `models/mlp02_final.pt` and its metadata; the final command regenerates the ONNX serving artifact and its parity metadata.

The expected MLP-02 seed-44 VALIDATION metrics are AP `0.11514323157270945`, ROC-AUC `0.8141341795036865`, log-loss `0.4634665548801422`, and Brier score `0.1608981192111969`. These reproduce the selected run, but they are not an independent evaluation because VALIDATION informed model and seed selection. The single TEST evaluation is recorded in `reports/final_test_metrics.json`; threshold provenance is in `reports/final_validation_threshold.json`; and `evaluate_test.py` is the evaluation script used for that run.

## Limitations and Future Work

- **Precipitation-only target.** Labels are satellite precipitation extremes; no hydrological, exposure, or damage data are used.
- **Single TEST evaluation.** TEST was opened once after the threshold freeze and was not used for tuning, but VALIDATION still influenced model and seed selection. The reported TEST metrics are one held-out estimate without confidence intervals.
- **No probability calibration.** The sigmoid output is a class-weighted model score, not a natural-prevalence risk probability. The binary `yes`/`no` prediction applies a frozen VALIDATION-selected threshold and is not an operational warning level.
- **Satellite-derived labels.** No INAMHI gauge validation is included.
- **Temporal assumptions.** Early stopping and the AP block bootstrap assume chronological NPZ row order, which the arrays cannot prove.
- **Spatial validation is limited.** The current arrays do not carry cell identifiers, so spatial-block holdout evaluation is not yet available.
- **Local serving only.** Cloud/Kubernetes deployment, authentication, rate limiting, TLS, monitoring, and load testing are not implemented.

Future work includes external temporal or spatial holdout evaluation, probability-calibration study, cost-sensitive threshold analysis, gauge-based validation, and a production deployment workflow.

## Documentation

- [Deployment notes](deployment/README.md)
- [Model metadata](models/mlp02_final_metadata.json)
- [ONNX export metadata](models/mlp02_onnx_metadata.json)
- [Operating threshold metadata](models/mlp02_operating_threshold.json)
- [Final VALIDATION threshold report](reports/final_validation_threshold.json)
- [Final TEST metrics](reports/final_test_metrics.json)
- [MIT License](LICENSE)
