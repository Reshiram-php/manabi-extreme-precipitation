from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from manabi_precip.inference import MLP02Predictor, predict_arrays, sha256_file

VALIDATION_PATH = ROOT / "data" / "processed" / "validation" / "validation.npz"
TEST_PATH = ROOT / "data" / "processed" / "test" / "test.npz"
REPORTS_DIR = ROOT / "reports"
THRESHOLD_REPORT_PATH = REPORTS_DIR / "final_validation_threshold.json"
TEST_REPORT_PATH = REPORTS_DIR / "final_test_metrics.json"
PROBABILITY_EPSILON = 1e-7
VALIDATION_AP_TOLERANCE = 1e-6


def load_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["X"], data["y"].astype(np.int64), data["sample_index"]


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    index = int(np.argmax(f1))
    return float(thresholds[index]), float(f1[index])


def overall_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    clipped = np.clip(scores, PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
    positives = int(y.sum())
    return {
        "samples": int(y.shape[0]),
        "positives": positives,
        "negatives": int(y.shape[0] - positives),
        "prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "brier": float(brier_score_loss(y, clipped)),
    }


def threshold_metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, object]:
    predictions = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "predicted_positive_rate": float(predictions.mean()),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    predictor = MLP02Predictor()
    expected_validation_ap = float(
        predictor.metadata["final_validation_metrics"]["average_precision"]
    )

    X_validation, y_validation, sample_index_validation = load_split(VALIDATION_PATH)
    _, validation_scores = predict_arrays(predictor.model, X_validation)
    validation_overall = overall_metrics(y_validation, validation_scores)
    validation_ap_delta = abs(validation_overall["average_precision"] - expected_validation_ap)
    if validation_ap_delta > VALIDATION_AP_TOLERANCE:
        raise RuntimeError(
            "Validation Average Precision does not reproduce the frozen metadata: "
            f"observed={validation_overall['average_precision']}, expected={expected_validation_ap}"
        )

    threshold, threshold_f1 = best_f1_threshold(y_validation, validation_scores)
    validation_at_threshold = threshold_metrics(y_validation, validation_scores, threshold)
    threshold_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Frozen operating threshold selected on VALIDATION before the single TEST evaluation.",
        "selection_split": "validation",
        "selection_metric": "F1",
        "selection_method": (
            "Maximum F1 over sklearn.metrics.precision_recall_curve thresholds; "
            "first maximum in ascending threshold order."
        ),
        "selected_threshold": threshold,
        "selected_f1": threshold_f1,
        "validation": {
            "overall": validation_overall,
            "at_threshold": validation_at_threshold,
        },
        "hashes": {
            "validation_sha256": sha256_file(VALIDATION_PATH),
            "model_sha256": predictor.artifact_sha256,
            "metadata_sha256": sha256_file(ROOT / "models" / "mlp02_final_metadata.json"),
            "scaler_sha256": predictor.scaler_sha256,
        },
        "validation_ap_expected": expected_validation_ap,
        "validation_ap_absolute_delta": validation_ap_delta,
    }
    write_json(THRESHOLD_REPORT_PATH, threshold_payload)

    test_sha256_before = sha256_file(TEST_PATH)
    X_test, y_test, sample_index_test = load_split(TEST_PATH)
    _, test_scores = predict_arrays(predictor.model, X_test)
    test_sha256_after = sha256_file(TEST_PATH)

    test_payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Single held-out TEST evaluation of the frozen MLP-02 artifact.",
        "model": {
            "selected_config_id": predictor.metadata["selected_config_id"],
            "selected_seed": predictor.metadata["selected_seed"],
            "artifact_sha256": predictor.artifact_sha256,
            "metadata_sha256": threshold_payload["hashes"]["metadata_sha256"],
            "scaler_sha256": predictor.scaler_sha256,
            "probability_note": predictor.metadata["probability_note"],
        },
        "threshold_source": {
            "report": str(THRESHOLD_REPORT_PATH.relative_to(ROOT)).replace("\\", "/"),
            "selection_split": "validation",
            "selected_threshold": threshold,
            "selected_f1": threshold_f1,
        },
        "test": {
            "path": str(TEST_PATH.relative_to(ROOT)).replace("\\", "/"),
            "sha256_before": test_sha256_before,
            "sha256_after": test_sha256_after,
            "unchanged_during_evaluation": test_sha256_before == test_sha256_after,
            "shape": list(X_test.shape),
            "sample_index_min": int(sample_index_test.min()),
            "sample_index_max": int(sample_index_test.max()),
            "overall": overall_metrics(y_test, test_scores),
            "at_frozen_threshold": threshold_metrics(y_test, test_scores, threshold),
        },
        "validation_reference": {
            "overall": validation_overall,
            "at_frozen_threshold": validation_at_threshold,
            "average_precision_absolute_delta_test_minus_validation": float(
                overall_metrics(y_test, test_scores)["average_precision"]
                - validation_overall["average_precision"]
            ),
        },
        "checks": {
            "validation_ap_reproduced": True,
            "validation_ap_absolute_delta": validation_ap_delta,
            "test_sha256_unchanged": test_sha256_before == test_sha256_after,
            "threshold_frozen_before_test_load": THRESHOLD_REPORT_PATH.exists(),
            "test_row_count_matches_validation_observed": int(X_test.shape[0])
            == int(y_test.shape[0])
            == int(sample_index_test.shape[0]),
        },
        "limitations": [
            "Model scores are sigmoid outputs from a class-weighted BCE loss, not calibrated natural-prevalence probabilities.",
            "The operating threshold was selected on VALIDATION and applied once to TEST; TEST was not used for tuning.",
            "VALIDATION was already used during model and seed selection, so the threshold is not fully independent of model selection.",
            "This is a single held-out evaluation; no confidence intervals or bootstrap uncertainty are reported.",
        ],
    }
    write_json(TEST_REPORT_PATH, test_payload)

    print(json.dumps({
        "threshold": threshold,
        "validation": {
            "average_precision": validation_overall["average_precision"],
            "at_threshold": validation_at_threshold,
        },
        "test": {
            "samples": test_payload["test"]["overall"]["samples"],
            "positives": test_payload["test"]["overall"]["positives"],
            "average_precision": test_payload["test"]["overall"]["average_precision"],
            "roc_auc": test_payload["test"]["overall"]["roc_auc"],
            "log_loss": test_payload["test"]["overall"]["log_loss"],
            "brier": test_payload["test"]["overall"]["brier"],
            "at_frozen_threshold": test_payload["test"]["at_frozen_threshold"],
        },
        "reports": [
            str(THRESHOLD_REPORT_PATH),
            str(TEST_REPORT_PATH),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
