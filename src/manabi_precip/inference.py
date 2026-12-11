"""Reusable CPU inference for the selected MLP-02 model."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
import onnxruntime as ort

from reference.scaling import GlobalObservationScaler

ROOT = Path(__file__).resolve().parents[2]
SOURCE_MODEL_PATH = ROOT / "models/mlp02_final.pt"
SOURCE_METADATA_PATH = ROOT / "models/mlp02_final_metadata.json"
MODEL_PATH = ROOT / "models/mlp02_final.onnx"
METADATA_PATH = ROOT / "models/mlp02_onnx_metadata.json"
SCALER_PATH = ROOT / "data/metadata/scaler.json"
OPERATING_THRESHOLD_PATH = ROOT / "models/mlp02_operating_threshold.json"

FEATURE_ORDER = (
    "precip_lag_7d",
    "precip_lag_6d",
    "precip_lag_5d",
    "precip_lag_4d",
    "precip_lag_3d",
    "precip_lag_2d",
    "precip_lag_1d",
)
EXPECTED_SELECTED_CONFIG_ID = "MLP-02"
EXPECTED_PARAMETER_COUNT = 801
DEFAULT_CHUNK_SIZE = 65_536
MODEL_SCORE_NOTE = (
    "The sigmoid output is a class-weighted model score, not a calibrated "
    "real-world probability of extreme precipitation."
)


class InputKind(str, Enum):
    """Explicit representation of incoming precipitation features."""

    RAW = "raw"
    SCALED = "scaled"


@dataclass(frozen=True)
class LoadedMLP02:
    """Loaded MLP-02 ONNX session plus validated metadata."""

    model: ort.InferenceSession
    metadata: dict[str, Any]
    onnx_metadata: dict[str, Any]
    feature_order: tuple[str, ...]
    artifact_sha256: str
    source_artifact_sha256: str


@dataclass(frozen=True)
class PredictionBatch:
    """Logits and model scores for one or more observations."""

    logits: np.ndarray
    model_scores: np.ndarray
    input_kind: InputKind
    feature_order: tuple[str, ...]
    observations: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_input_kind(value: InputKind | str) -> InputKind:
    if isinstance(value, InputKind):
        return value
    try:
        return InputKind(str(value).strip().lower())
    except ValueError as error:
        raise ValueError("input_kind must be 'raw' or 'scaled'") from error


def validate_feature_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise ValueError("feature columns must be a sequence of column names")
    requested = list(names)
    if any(not isinstance(name, str) for name in requested):
        raise ValueError("feature column names must be strings")
    duplicates = sorted({name for name in requested if requested.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate feature columns: {duplicates}")
    missing = sorted(set(FEATURE_ORDER) - set(requested))
    extra = sorted(set(requested) - set(FEATURE_ORDER))
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        raise ValueError(f"feature columns must match the seven-feature contract: {', '.join(details)}")
    return FEATURE_ORDER


def _normalize_records(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    if isinstance(records, Mapping):
        materialized = [records]
    elif isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("observations must be a mapping or a sequence of mappings")
    else:
        materialized = list(records)
    if not materialized:
        raise ValueError("at least one observation is required")
    for index, record in enumerate(materialized, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"observation {index} must be a mapping of feature names to values")
    return materialized


def records_to_feature_matrix(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> np.ndarray:
    materialized = _normalize_records(records)
    values: list[list[float]] = []
    for index, record in enumerate(materialized, start=1):
        validate_feature_names(list(record.keys()))
        row: list[float] = []
        for name in FEATURE_ORDER:
            value = record[name]
            if isinstance(value, (str, bytes, bool)):
                raise ValueError(f"observation {index}: {name} must be numeric")
            try:
                numeric = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"observation {index}: {name} must be numeric") from error
            if not math.isfinite(numeric):
                raise ValueError(f"observation {index}: {name} must be finite")
            row.append(numeric)
        values.append(row)
    return np.asarray(values, dtype=np.float64)


def load_scaler(scaler_path: Path | str = SCALER_PATH) -> GlobalObservationScaler:
    path = Path(scaler_path)
    if not path.is_file():
        raise FileNotFoundError(f"scaler metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    checks = {
        "pre_transform": payload.get("pre_transform") == "log1p",
        "n_features": int(payload.get("n_features", -1)) == len(FEATURE_ORDER),
        "fit_split": payload.get("fit_split") == "train",
        "scaler_name": payload.get("scaler_name") == "mlp_global_log1p_standard",
        "schema_version": payload.get("schema_version") == "1.0",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"frozen scaler metadata validation failed: {failed}")
    return GlobalObservationScaler.from_dict(payload)


def load_operating_threshold(
    threshold_path: Path | str = OPERATING_THRESHOLD_PATH,
) -> float:
    path = Path(threshold_path)
    if not path.is_file():
        raise FileNotFoundError(f"operating threshold metadata not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    threshold = payload.get("threshold")
    threshold_is_number = isinstance(threshold, (int, float)) and not isinstance(threshold, bool)
    threshold_value = float(threshold) if threshold_is_number else float("nan")
    checks = {
        "model_name": payload.get("model_name") == EXPECTED_SELECTED_CONFIG_ID,
        "score_field": payload.get("score_field") == "model_score",
        "comparison": payload.get("comparison") == ">=",
        "threshold_numeric": threshold_is_number,
        "threshold_finite": math.isfinite(threshold_value),
        "threshold_range": 0.0 <= threshold_value <= 1.0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"operating threshold metadata validation failed: {failed}")
    return float(threshold)


def load_mlp02_model(
    artifact_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
    source_metadata_path: Path | str = SOURCE_METADATA_PATH,
) -> LoadedMLP02:
    artifact = Path(artifact_path)
    metadata_file = Path(metadata_path)
    source_metadata_file = Path(source_metadata_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"model artifact not found: {artifact}")
    if not metadata_file.is_file():
        raise FileNotFoundError(f"model metadata not found: {metadata_file}")
    if not source_metadata_file.is_file():
        raise FileNotFoundError(f"source model metadata not found: {source_metadata_file}")

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    source_metadata = json.loads(source_metadata_file.read_text(encoding="utf-8"))
    architecture = source_metadata["architecture"]
    input_contract = source_metadata["input"]
    onnx_model = metadata["onnx_model"]
    onnx_input = onnx_model["input"]
    onnx_output = onnx_model["output"]
    source_checks = {
        "selected config": source_metadata.get("selected_config_id") == EXPECTED_SELECTED_CONFIG_ID,
        "input features": int(architecture.get("input_features", -1)) == len(FEATURE_ORDER),
        "hidden layers": architecture.get("hidden_layers") == [32, 16],
        "activation": architecture.get("hidden_activation") == "ReLU",
        "dropout": float(architecture.get("dropout", -1.0)) == 0.0,
        "output": architecture.get("output") == "one raw logit",
        "parameter count": int(architecture.get("parameter_count", -1)) == EXPECTED_PARAMETER_COUNT,
        "feature order": tuple(input_contract.get("feature_order", ())) == FEATURE_ORDER,
    }
    onnx_checks = {
        "selected config": metadata.get("selected_config_id") == EXPECTED_SELECTED_CONFIG_ID,
        "feature order": tuple(metadata.get("feature_order", ())) == FEATURE_ORDER,
        "input name": onnx_input.get("name") == "features",
        "input dtype": onnx_input.get("dtype") == "float32",
        "input shape": tuple(onnx_input.get("shape", ())) == ("batch", len(FEATURE_ORDER)),
        "output name": onnx_output.get("name") == "logit",
        "output dtype": onnx_output.get("dtype") == "float32",
        "output shape": tuple(onnx_output.get("shape", ())) == ("batch",),
        "source model hash": metadata.get("source_model", {}).get("sha256")
        == source_metadata.get("artifact", {}).get("sha256"),
        "source metadata hash": metadata.get("source_metadata", {}).get("sha256")
        == sha256_file(source_metadata_file),
    }
    failed = [name for name, passed in source_checks.items() if not passed]
    failed.extend(f"ONNX {name}" for name, passed in onnx_checks.items() if not passed)
    if failed:
        raise ValueError(f"model metadata validation failed: {failed}")

    artifact_sha256 = sha256_file(artifact)
    expected_sha256 = str(onnx_model.get("sha256", ""))
    if expected_sha256 and artifact_sha256 != expected_sha256:
        raise ValueError("model artifact SHA-256 does not match ONNX metadata")
    source_artifact_sha256 = str(metadata.get("source_model", {}).get("sha256", ""))
    source_artifact = Path(metadata.get("source_model", {}).get("path", SOURCE_MODEL_PATH))
    if not source_artifact.is_absolute():
        source_artifact = ROOT / source_artifact
    if source_artifact.is_file() and sha256_file(source_artifact) != source_artifact_sha256:
        raise ValueError("source model SHA-256 does not match ONNX metadata")

    try:
        model = ort.InferenceSession(
            str(artifact),
            providers=["CPUExecutionProvider"],
        )
    except Exception as error:
        raise ValueError(f"failed to load ONNX model: {error}") from error

    session_inputs = model.get_inputs()
    session_outputs = model.get_outputs()
    session_checks = {
        "one input": len(session_inputs) == 1,
        "input name": session_inputs and session_inputs[0].name == onnx_input["name"],
        "input type": session_inputs and session_inputs[0].type == "tensor(float)",
        "one output": len(session_outputs) == 1,
        "output name": session_outputs and session_outputs[0].name == onnx_output["name"],
        "output type": session_outputs and session_outputs[0].type == "tensor(float)",
    }
    failed = [name for name, passed in session_checks.items() if not passed]
    if failed:
        raise ValueError(f"ONNX session validation failed: {failed}")

    return LoadedMLP02(
        model=model,
        metadata=source_metadata,
        onnx_metadata=metadata,
        feature_order=FEATURE_ORDER,
        artifact_sha256=artifact_sha256,
        source_artifact_sha256=source_artifact_sha256,
    )


def prepare_features(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    input_kind: InputKind | str,
    scaler: GlobalObservationScaler | None = None,
) -> np.ndarray:
    kind = parse_input_kind(input_kind)
    matrix = records_to_feature_matrix(records)
    if kind is InputKind.RAW:
        if scaler is None:
            raise ValueError("raw inputs require the frozen scaler")
        matrix = scaler.transform(matrix)
    return np.ascontiguousarray(matrix, dtype=np.float32)


def sigmoid(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    output = np.empty_like(array, dtype=np.float64)
    positive = array >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-array[positive]))
    exp_values = np.exp(array[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output.astype(np.float32)


def predict_arrays(
    model: ort.InferenceSession,
    features: np.ndarray,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    array = np.ascontiguousarray(features, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(FEATURE_ORDER):
        raise ValueError(f"features must have shape (n, {len(FEATURE_ORDER)}), got {array.shape}")
    if array.shape[0] == 0:
        raise ValueError("at least one observation is required")
    if not np.isfinite(array).all():
        raise ValueError("features must contain only finite values")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    input_name = model.get_inputs()[0].name
    output_name = model.get_outputs()[0].name
    logits = np.empty(array.shape[0], dtype=np.float32)
    for start in range(0, array.shape[0], chunk_size):
        stop = min(start + chunk_size, array.shape[0])
        batch = array[start:stop]
        batch_logits = np.asarray(
            model.run([output_name], {input_name: batch})[0],
            dtype=np.float32,
        )
        if batch_logits.shape != (batch.shape[0],):
            raise ValueError(
                f"model returned shape {batch_logits.shape}, expected {(batch.shape[0],)}"
            )
        logits[start:stop] = batch_logits
    scores = sigmoid(logits)
    if not np.isfinite(logits).all() or not np.isfinite(scores).all():
        raise ValueError("model produced non-finite logits or scores")
    return logits, scores


class MLP02Predictor:
    """Load the final MLP-02 ONNX artifact once and predict named feature records."""

    def __init__(
        self,
        artifact_path: Path | str = MODEL_PATH,
        metadata_path: Path | str = METADATA_PATH,
        scaler_path: Path | str = SCALER_PATH,
        threshold_path: Path | str = OPERATING_THRESHOLD_PATH,
    ) -> None:
        loaded = load_mlp02_model(artifact_path, metadata_path)
        self.model = loaded.model
        self.metadata = loaded.metadata
        self.onnx_metadata = loaded.onnx_metadata
        self.feature_order = loaded.feature_order
        self.artifact_sha256 = loaded.artifact_sha256
        self.source_artifact_sha256 = loaded.source_artifact_sha256
        self.scaler = load_scaler(scaler_path)
        self.scaler_sha256 = sha256_file(Path(scaler_path))
        expected_scaler_sha256 = str(self.metadata.get("scaler_reference", {}).get("sha256", ""))
        if expected_scaler_sha256 and self.scaler_sha256 != expected_scaler_sha256:
            raise ValueError("scaler metadata SHA-256 does not match model metadata")
        self.operating_threshold = load_operating_threshold(threshold_path)
        self.threshold_sha256 = sha256_file(Path(threshold_path))

    def predict(
        self,
        records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        input_kind: InputKind | str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> PredictionBatch:
        kind = parse_input_kind(input_kind)
        features = prepare_features(records, kind, self.scaler)
        logits, scores = predict_arrays(self.model, features, chunk_size)
        return PredictionBatch(
            logits=logits,
            model_scores=scores,
            input_kind=kind,
            feature_order=self.feature_order,
            observations=features.shape[0],
        )
