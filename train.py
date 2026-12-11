"""Train the selected MLP-02 model once and export a CPU inference artifact."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from manabi_precip.training import (
    FEATURE_ORDER,
    dataset_summary,
    evaluate_scores,
    load_and_validate_data,
    load_protocol,
    predict_proba,
    save_state_dict,
    sha256_file,
    train_mlp02,
)

SELECTED_CONFIG_PATH = ROOT / "reports/training/selected_mlp_config.json"
MATCHED_SEED_REPORT_PATH = (
    ROOT
    / "reports/training/mlp02_vs_x10_matched_seeds/mlp02_vs_x10_report.md"
)
TRAIN_PATH = ROOT / "data/processed/train/train.npz"
VALIDATION_PATH = ROOT / "data/processed/validation/validation.npz"
SCALER_PATH = ROOT / "data/metadata/scaler.json"
CLASS_WEIGHTS_PATH = ROOT / "data/metadata/class_weights.json"
ARTIFACT_PATH = ROOT / "models/mlp02_final.pt"
METADATA_PATH = ROOT / "models/mlp02_final_metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the selected MLP-02 model once.")
    parser.add_argument(
        "--seed",
        type=int,
        default=44,
        help="Authorized final training seed (project-owner selection: 44).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the authoritative configuration and datasets, then exit without training.",
    )
    return parser.parse_args()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def print_dataset_summary(summary: dict[str, Any]) -> None:
    for split_name in ("train", "validation"):
        split = summary[split_name]
        print(
            f"{split_name.upper():10s} samples={split['samples']:,} "
            f"features={split['features']} positives={split['positives']:,} "
            f"prevalence={split['prevalence']:.8f} "
            f"dtypes=({split['X_dtype']}, {split['y_dtype']}, {split['sample_index_dtype']})"
        )
    print(f"Feature order: {summary['feature_order']}")
    print(f"TRAIN/VALIDATION sample indices disjoint: {summary['sample_indices_disjoint']}")


def main() -> None:
    args = parse_args()
    config = json.loads(SELECTED_CONFIG_PATH.read_text(encoding="utf-8"))
    feature_order = tuple(config["input_contract"]["feature_order"])
    if feature_order != FEATURE_ORDER:
        raise ValueError("selected feature order does not match the seven-feature contract")

    protocol = load_protocol(SELECTED_CONFIG_PATH, CLASS_WEIGHTS_PATH, args.seed)
    bundle = load_and_validate_data(
        TRAIN_PATH,
        VALIDATION_PATH,
        SCALER_PATH,
        CLASS_WEIGHTS_PATH,
        protocol.pos_weight,
    )
    summary = dataset_summary(bundle)

    print("Final MLP-02 training")
    print(f"Selected config: {config['selected_config_id']}")
    print(f"Seed: {protocol.seed}")
    print(
        f"Optimizer: Adam | lr={protocol.learning_rate} | weight_decay={protocol.weight_decay} | "
        f"batch_size={protocol.batch_size} | max_epochs={protocol.max_epochs}"
    )
    print(
        f"Loss: BCEWithLogitsLoss(pos_weight={protocol.pos_weight}) | "
        f"patience={protocol.patience} | min_delta={protocol.min_delta}"
    )
    print(
        f"Early stopping: last 10% of TRAIN rows | CPU threads={protocol.cpu_threads} | "
        f"device=cpu"
    )
    print_dataset_summary(summary)

    if args.validate_only:
        print("Validation-only mode: no training performed.")
        return

    result = train_mlp02(bundle.X_train, bundle.y_train, protocol)
    validation_probabilities = predict_proba(result.model, bundle.X_val)
    validation_metrics = evaluate_scores(bundle.y_val, validation_probabilities)
    tail_probabilities = predict_proba(result.model, bundle.X_train[result.fit_samples:])
    tail_metrics = evaluate_scores(bundle.y_train[result.fit_samples:], tail_probabilities)

    save_state_dict(result.model, ARTIFACT_PATH)
    artifact_sha256 = sha256_file(ARTIFACT_PATH)
    timestamp = datetime.now(timezone.utc).isoformat()

    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": "final_mlp02_training",
        "created_utc": timestamp,
        "model_family": config["selected_model_family"],
        "selected_config_id": config["selected_config_id"],
        "architecture": {
            "input_features": 7,
            "hidden_layers": [32, 16],
            "hidden_activation": "ReLU",
            "dropout": 0.0,
            "output": "one raw logit",
            "parameter_count": int(config["architecture"]["parameter_count"]),
        },
        "selected_seed": protocol.seed,
        "seed_source": (
            "Project-owner selection for final training. The authoritative matched-seed protocol "
            "used seeds 42, 43 and 44; seed 44 was explicitly selected for this final run."
        ),
        "training_protocol": {
            "optimizer": "Adam",
            "learning_rate": protocol.learning_rate,
            "weight_decay": protocol.weight_decay,
            "loss": "BCEWithLogitsLoss",
            "positive_class_weight": protocol.pos_weight,
            "batch_size": protocol.batch_size,
            "max_epochs": protocol.max_epochs,
            "early_stopping_patience": protocol.patience,
            "early_stopping_min_delta": protocol.min_delta,
            "early_stopping_fraction": 0.10,
            "early_stopping_data": "last 10% of TRAIN rows",
            "best_state_selection": "average precision on the TRAIN tail",
            "cpu_threads": protocol.cpu_threads,
        },
        "training_result": {
            "best_epoch": result.best_epoch,
            "trained_epochs": len(result.history),
            "early_stopped": len(result.history) < protocol.max_epochs,
            "best_train_tail_average_precision": result.best_train_tail_ap,
            "training_seconds": result.training_seconds,
            "fit_samples": result.fit_samples,
            "early_stopping_samples": result.early_stop_samples,
            "epoch_history": result.history,
        },
        "final_train_tail_metrics": {
            "average_precision": tail_metrics["average_precision"],
            "samples": result.early_stop_samples,
        },
        "final_validation_metrics": {
            **validation_metrics,
            "samples": int(bundle.X_val.shape[0]),
            "positives": int(bundle.y_val.sum()),
            "prevalence": float(bundle.y_val.mean()),
        },
        "probability_note": (
            "Sigmoid outputs from a class-weighted loss are model scores, not calibrated "
            "natural-prevalence risk probabilities."
        ),
        "operating_threshold": None,
        "confusion_matrix": None,
        "confusion_matrix_note": (
            "No authoritative global probability threshold exists; no threshold was "
            "derived from VALIDATION."
        ),
        "input": {
            "feature_order": list(feature_order),
            "dtype": "float32",
            "expected_shape": "List[batch_size, 7]",
            "preprocessing": "already log1p + TRAIN-fit global z-scored; do not rescale",
        },
        "scaler_reference": {
            "path": "data/metadata/scaler.json",
            "sha256": sha256_file(SCALER_PATH),
            "pre_transform": bundle.scaler["pre_transform"],
            "mean": float(bundle.scaler["mean"]),
            "std": float(bundle.scaler["std"]),
            "fit_split": bundle.scaler["fit_split"],
            "fit_samples": int(bundle.scaler["fit_samples"]),
            "n_features": int(bundle.scaler["n_features"]),
        },
        "class_weights_reference": {
            "path": "data/metadata/class_weights.json",
            "sha256": sha256_file(CLASS_WEIGHTS_PATH),
            "fit_split": bundle.class_weights["fit_split"],
            "samples": int(bundle.class_weights["samples"]),
            "positive": int(bundle.class_weights["positive"]),
            "pos_weight": float(bundle.class_weights["pos_weight"]),
        },
        "dataset": {
            **summary,
            "train_path": "data/processed/train/train.npz",
            "train_sha256": sha256_file(TRAIN_PATH),
            "validation_path": "data/processed/validation/validation.npz",
            "validation_sha256": sha256_file(VALIDATION_PATH),
        },
        "artifact": {
            "path": "models/mlp02_final.pt",
            "bytes": ARTIFACT_PATH.stat().st_size,
            "sha256": artifact_sha256,
            "format": "PyTorch state_dict saved with torch.save",
            "contents": "MLP02 state_dict tensors only; no optimizer state, datasets, or pickled custom objects",
            "load_instruction": (
                "Instantiate MLP02 from src/manabi_precip/model.py, then "
                "torch.load(path, map_location='cpu', weights_only=True) and load_state_dict."
            ),
        },
        "selected_config_reference": {
            "path": "reports/training/selected_mlp_config.json",
            "sha256": sha256_file(SELECTED_CONFIG_PATH),
        },
        "matched_seed_protocol_reference": {
            "path": "reports/training/mlp02_vs_x10_matched_seeds/mlp02_vs_x10_report.md",
            "sha256": sha256_file(MATCHED_SEED_REPORT_PATH),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
            "device": "cpu",
            "cpu_threads": protocol.cpu_threads,
        },
        "test_set": "not accessed by training; evaluated once after threshold freeze in reports/final_test_metrics.json",
        "notebook_executed": False,
    }

    write_json_atomic(METADATA_PATH, metadata)

    print("\nTraining complete")
    print(
        f"Best epoch: {result.best_epoch} | trained_epochs={len(result.history)} | "
        f"early_stopped={len(result.history) < protocol.max_epochs}"
    )
    print(f"Best TRAIN-tail AP: {result.best_train_tail_ap:.12f}")
    print(f"Final TRAIN-tail AP (best state): {tail_metrics['average_precision']:.12f}")
    print(
        f"VALIDATION AP={validation_metrics['average_precision']:.12f} | "
        f"ROC-AUC={validation_metrics['roc_auc']:.12f} | "
        f"log_loss={validation_metrics['log_loss']:.12f} | "
        f"Brier={validation_metrics['brier']:.12f}"
    )
    print(f"Artifact: {ARTIFACT_PATH} ({ARTIFACT_PATH.stat().st_size:,} bytes)")
    print(f"Artifact SHA-256: {artifact_sha256}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
