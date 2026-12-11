"""Reusable training and evaluation logic for the selected MLP-02 model."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from torch import nn

from .model import MLP02

FEATURE_ORDER = (
    "precip_lag_7d",
    "precip_lag_6d",
    "precip_lag_5d",
    "precip_lag_4d",
    "precip_lag_3d",
    "precip_lag_2d",
    "precip_lag_1d",
)
CHUNK_SIZE = 262_144
PROBABILITY_EPSILON = 1e-7
EARLY_STOPPING_FRACTION = 0.10
EXPECTED_PARAMETER_COUNT = 801


@dataclass(frozen=True)
class TrainingProtocol:
    seed: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    min_delta: float
    pos_weight: float
    cpu_threads: int


@dataclass(frozen=True)
class DatasetBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    idx_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    idx_val: np.ndarray
    scaler: dict[str, Any]
    class_weights: dict[str, Any]


@dataclass
class TrainingResult:
    model: MLP02
    best_epoch: int
    best_train_tail_ap: float
    history: list[dict[str, float]]
    training_seconds: float
    fit_samples: int
    early_stop_samples: int


def load_protocol(config_path: Path, class_weights_path: Path, seed: int) -> TrainingProtocol:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    class_weights = json.loads(class_weights_path.read_text(encoding="utf-8"))
    architecture = config["architecture"]

    checks = {
        "selected config": config["selected_config_id"] == "MLP-02",
        "hidden layers": architecture["hidden_layers"] == [32, 16],
        "activation": architecture["hidden_activation"] == "ReLU",
        "dropout": float(architecture["dropout"]) == 0.0,
        "output": architecture["output"] == "one logit",
        "optimizer": architecture["optimizer"] == "Adam",
        "learning rate": float(architecture["learning_rate"]) == 3e-4,
        "loss": architecture["loss"] == "BCEWithLogitsLoss",
        "parameter count": int(architecture["parameter_count"]) == EXPECTED_PARAMETER_COUNT,
        "seed membership": seed in [int(value) for value in config["seeds"]],
        "early-stopping fraction": "10%" in str(architecture["early_stopping_data"]),
        "early-stopping split": "TRAIN" in str(architecture["early_stopping_data"]),
        "best-state criterion": "AP" in str(architecture["best_state_selection"]),
        "class-weight fit split": class_weights.get("fit_split") == "train",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"authoritative configuration validation failed: {failed}")

    config_pos_weight = float(architecture["positive_class_weight"])
    metadata_pos_weight = float(class_weights["pos_weight"])
    if config_pos_weight != metadata_pos_weight:
        raise ValueError("positive class weight disagrees between selected config and class-weight metadata")

    return TrainingProtocol(
        seed=seed,
        learning_rate=float(architecture["learning_rate"]),
        weight_decay=float(architecture["weight_decay"]),
        batch_size=int(architecture["batch_size"]),
        max_epochs=int(architecture["max_epochs"]),
        patience=int(architecture["early_stopping_patience"]),
        min_delta=float(architecture["early_stopping_tolerance"]),
        pos_weight=metadata_pos_weight,
        cpu_threads=int(architecture["cpu_threads"]),
    )


def _load_split(path: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"X", "y", "sample_index"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{name} split is missing arrays: {sorted(missing)}")
        X = np.asarray(archive["X"])
        y = np.asarray(archive["y"])
        sample_index = np.asarray(archive["sample_index"])
    return X, y, sample_index


def validate_split(
    X: np.ndarray,
    y: np.ndarray,
    sample_index: np.ndarray,
    name: str,
    expected_features: int = len(FEATURE_ORDER),
) -> None:
    if X.ndim != 2:
        raise ValueError(f"{name} X must be 2-dimensional, got shape {X.shape}")
    if X.shape[1] != expected_features:
        raise ValueError(f"{name} X must have {expected_features} features, got {X.shape[1]}")
    if X.shape[0] == 0:
        raise ValueError(f"{name} X is empty")
    if X.dtype != np.float32:
        raise ValueError(f"{name} X must be float32, got {X.dtype}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} X contains non-finite values")

    expected_shape = (X.shape[0],)
    if y.shape != expected_shape:
        raise ValueError(f"{name} y must have shape {expected_shape}, got {y.shape}")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"{name} y must have an integer dtype, got {y.dtype}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError(f"{name} y must contain only 0 and 1")

    if sample_index.shape != expected_shape:
        raise ValueError(f"{name} sample_index must have shape {expected_shape}, got {sample_index.shape}")
    if not np.issubdtype(sample_index.dtype, np.integer):
        raise ValueError(f"{name} sample_index must have an integer dtype, got {sample_index.dtype}")
    if np.unique(sample_index).size != sample_index.size:
        raise ValueError(f"{name} sample_index contains duplicates")


def validate_disjoint_indices(train_index: np.ndarray, validation_index: np.ndarray) -> None:
    overlap = np.intersect1d(train_index, validation_index, assume_unique=True)
    if overlap.size:
        raise ValueError(f"TRAIN and VALIDATION sample indices overlap: {overlap[:5].tolist()}")


def validate_metadata(
    scaler: dict[str, Any],
    class_weights: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    expected_pos_weight: float,
) -> None:
    if int(scaler.get("n_features", -1)) != len(FEATURE_ORDER):
        raise ValueError("scaler n_features does not match the seven-feature contract")
    if scaler.get("fit_split") != "train":
        raise ValueError("scaler must be documented as TRAIN-fitted")
    if scaler.get("pre_transform") != "log1p":
        raise ValueError("scaler pre_transform must be log1p")
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise ValueError("scaler mean/std are invalid")
    if class_weights.get("fit_split") != "train":
        raise ValueError("class weights must be documented as TRAIN-fitted")
    if int(class_weights.get("samples", -1)) != X_train.shape[0]:
        raise ValueError("class-weight sample count does not match TRAIN")
    if int(class_weights.get("positive", -1)) != int(y_train.sum()):
        raise ValueError("class-weight positive count does not match TRAIN")
    if float(class_weights["pos_weight"]) != expected_pos_weight:
        raise ValueError("class-weight pos_weight does not match the selected configuration")
    if not np.isfinite(float(class_weights["pos_weight"])):
        raise ValueError("pos_weight must be finite")


def load_and_validate_data(
    train_path: Path,
    validation_path: Path,
    scaler_path: Path,
    class_weights_path: Path,
    expected_pos_weight: float,
) -> DatasetBundle:
    X_train, y_train, idx_train = _load_split(train_path, "TRAIN")
    X_val, y_val, idx_val = _load_split(validation_path, "VALIDATION")
    validate_split(X_train, y_train, idx_train, "TRAIN")
    validate_split(X_val, y_val, idx_val, "VALIDATION")
    validate_disjoint_indices(idx_train, idx_val)

    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    class_weights = json.loads(class_weights_path.read_text(encoding="utf-8"))
    validate_metadata(scaler, class_weights, X_train, y_train, expected_pos_weight)

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        idx_train=idx_train,
        X_val=X_val,
        y_val=y_val,
        idx_val=idx_val,
        scaler=scaler,
        class_weights=class_weights,
    )


def dataset_summary(bundle: DatasetBundle) -> dict[str, Any]:
    return {
        "feature_order": list(FEATURE_ORDER),
        "train": {
            "samples": int(bundle.X_train.shape[0]),
            "features": int(bundle.X_train.shape[1]),
            "positives": int(bundle.y_train.sum()),
            "prevalence": float(bundle.y_train.mean()),
            "X_dtype": str(bundle.X_train.dtype),
            "y_dtype": str(bundle.y_train.dtype),
            "sample_index_dtype": str(bundle.idx_train.dtype),
            "sample_index_min": int(bundle.idx_train.min()),
            "sample_index_max": int(bundle.idx_train.max()),
        },
        "validation": {
            "samples": int(bundle.X_val.shape[0]),
            "features": int(bundle.X_val.shape[1]),
            "positives": int(bundle.y_val.sum()),
            "prevalence": float(bundle.y_val.mean()),
            "X_dtype": str(bundle.X_val.dtype),
            "y_dtype": str(bundle.y_val.dtype),
            "sample_index_dtype": str(bundle.idx_val.dtype),
            "sample_index_min": int(bundle.idx_val.min()),
            "sample_index_max": int(bundle.idx_val.max()),
        },
        "sample_indices_disjoint": True,
    }


def configure_determinism(seed: int, cpu_threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)


def predict_proba(model: MLP02, X: np.ndarray, chunk_size: int = CHUNK_SIZE) -> np.ndarray:
    model.eval()
    probabilities = np.empty(X.shape[0], dtype=np.float32)
    with torch.no_grad():
        for start in range(0, X.shape[0], chunk_size):
            stop = min(start + chunk_size, X.shape[0])
            batch = torch.from_numpy(X[start:stop])
            probabilities[start:stop] = torch.sigmoid(model(batch)).numpy()
    return probabilities


def evaluate_scores(y: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    clipped = np.clip(probabilities, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
    return {
        "average_precision": float(average_precision_score(y, probabilities)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "brier": float(brier_score_loss(y, clipped)),
    }


def train_mlp02(X_train: np.ndarray, y_train: np.ndarray, protocol: TrainingProtocol) -> TrainingResult:
    configure_determinism(protocol.seed, protocol.cpu_threads)
    n_train = X_train.shape[0]
    n_fit = int(n_train * (1.0 - EARLY_STOPPING_FRACTION))
    if not 0 < n_fit < n_train:
        raise ValueError("early-stopping split produced an empty TRAIN fit or tail")
    X_fit = torch.from_numpy(X_train[:n_fit])
    y_fit = torch.from_numpy(y_train[:n_fit].astype(np.float32))
    X_tail = X_train[n_fit:]
    y_tail = y_train[n_fit:]

    torch.manual_seed(protocol.seed)
    generator = torch.Generator().manual_seed(protocol.seed)
    model = MLP02()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(protocol.pos_weight, dtype=torch.float32)
    )

    best_ap = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(1, protocol.max_epochs + 1):
        model.train()
        permutation = torch.randperm(n_fit, generator=generator)
        total_loss = 0.0
        for start in range(0, n_fit, protocol.batch_size):
            batch_index = permutation[start:start + protocol.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(X_fit[batch_index]), y_fit[batch_index])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * batch_index.numel()

        tail_probabilities = predict_proba(model, X_tail)
        tail_ap = float(average_precision_score(y_tail, tail_probabilities))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / n_fit,
                "train_tail_ap": tail_ap,
            }
        )

        if tail_ap > best_ap + protocol.min_delta:
            best_ap = tail_ap
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= protocol.patience:
                break

    training_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("training completed without a best state")
    model.load_state_dict(best_state)
    model.eval()

    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        best_train_tail_ap=best_ap,
        history=history,
        training_seconds=training_seconds,
        fit_samples=n_fit,
        early_stop_samples=n_train - n_fit,
    )


def save_state_dict(model: MLP02, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
