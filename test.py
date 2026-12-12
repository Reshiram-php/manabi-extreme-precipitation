"""Evaluate the frozen MLP-02 ONNX artifact on TEST and optionally call the API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from predict import THRESHOLD, score_features

ROOT = Path(__file__).resolve().parent
TEST_PATH = ROOT / "data/processed/test/test.npz"
EXAMPLE = {
    "precip_lag_7d": 0.0,
    "precip_lag_6d": 1.0,
    "precip_lag_5d": 2.0,
    "precip_lag_4d": 3.0,
    "precip_lag_3d": 4.0,
    "precip_lag_2d": 5.0,
    "precip_lag_1d": 6.0,
}


def evaluate_test() -> dict[str, float | int]:
    with np.load(TEST_PATH, allow_pickle=False) as archive:
        features = archive["X"].astype(np.float32, copy=False)
        labels = archive["y"].astype(np.int64, copy=False)

    scores = score_features(features)
    clipped = np.clip(scores, 1e-7, 1.0 - 1e-7)

    return {
        "samples": int(labels.size),
        "positives": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "log_loss": float(log_loss(labels, clipped, labels=[0, 1])),
        "brier": float(brier_score_loss(labels, clipped)),
        "threshold": THRESHOLD,
        "predicted_positive_rate": float((scores >= THRESHOLD).mean()),
    }


def call_service(url: str) -> None:
    response = httpx.post(url, json=EXAMPLE, timeout=10.0)
    response.raise_for_status()
    print(json.dumps(response.json(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TEST and optionally call the API.")
    parser.add_argument("--url", default=None, help="prediction endpoint, e.g. http://127.0.0.1:8000/predict")
    args = parser.parse_args()

    print(json.dumps(evaluate_test(), indent=2))
    if args.url:
        call_service(args.url)


if __name__ == "__main__":
    main()
