"""FastAPI service for MLP-02 inference using ONNX Runtime."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "models/mlp02_final.onnx"
SCALER_PATH = ROOT / "data/metadata/scaler.json"

FEATURE_ORDER = (
    "precip_lag_7d",
    "precip_lag_6d",
    "precip_lag_5d",
    "precip_lag_4d",
    "precip_lag_3d",
    "precip_lag_2d",
    "precip_lag_1d",
)
THRESHOLD = 0.6975905895233154

with SCALER_PATH.open(encoding="utf-8") as handle:
    SCALER = json.load(handle)

session = ort.InferenceSession(str(ARTIFACT_PATH), providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name


def score_features(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_ORDER):
        raise ValueError(f"expected shape (rows, {len(FEATURE_ORDER)}), got {features.shape}")
    logits = np.asarray(
        session.run([OUTPUT_NAME], {INPUT_NAME: features})[0],
        dtype=np.float32,
    ).reshape(-1)

    scores = np.empty_like(logits)
    positive = logits >= 0
    scores[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    scores[~positive] = exp_logits / (1.0 + exp_logits)
    return scores


class Observation(BaseModel):
    precip_lag_7d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_6d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_5d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_4d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_3d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_2d: float = Field(..., ge=0.0, allow_inf_nan=False)
    precip_lag_1d: float = Field(..., ge=0.0, allow_inf_nan=False)


class Prediction(BaseModel):
    model_score: float
    threshold: float
    prediction: Literal["yes", "no"]


app = FastAPI(title="Manabi Extreme Precipitation Inference")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/predict", response_model=Prediction)
def predict(observation: Observation) -> Prediction:
    raw = np.array(
        [getattr(observation, name) for name in FEATURE_ORDER],
        dtype=np.float64,
    )
    scaled = ((np.log1p(raw) - SCALER["mean"]) / SCALER["std"]).astype(np.float32)
    score = float(score_features(scaled.reshape(1, -1))[0])

    return Prediction(
        model_score=score,
        threshold=THRESHOLD,
        prediction="yes" if score >= THRESHOLD else "no",
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
