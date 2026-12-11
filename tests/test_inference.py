from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import predict as predict_module  # noqa: E402

from manabi_precip.inference import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    FEATURE_ORDER,
    METADATA_PATH,
    MODEL_PATH,
    OPERATING_THRESHOLD_PATH,
    SCALER_PATH,
    InputKind,
    MLP02Predictor,
    load_mlp02_model,
    load_operating_threshold,
    load_scaler,
    parse_input_kind,
    predict_arrays,
    prepare_features,
    records_to_feature_matrix,
    validate_feature_names,
)

PREDICT_SCRIPT = ROOT / "predict.py"
OUTPUT_FIELDS = {
    "logit",
    "model_score",
    "threshold",
    "prediction",
    "input_kind",
    "model_name",
}
EXPECTED_OPERATING_THRESHOLD = 0.6975905895233154


def make_record(offset: float = 0.0) -> dict[str, float]:
    return {name: offset + index for index, name in enumerate(FEATURE_ORDER)}


def raw_payload(offset: float = 0.0) -> dict[str, object]:
    return {"input_kind": "raw", "features": make_record(offset)}


def scaled_payload() -> dict[str, object]:
    return {
        "input_kind": "scaled",
        "features": {
            name: float(index) - 3.0
            for index, name in enumerate(FEATURE_ORDER)
        },
    }


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PREDICT_SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


class InferenceTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.predictor = MLP02Predictor()
        cls.records = [make_record(offset) for offset in (0.0, 10.0, 100.0)]

    def test_model_artifact_loads_with_expected_contract(self) -> None:
        loaded = load_mlp02_model()
        self.assertIsInstance(loaded.model, ort.InferenceSession)
        self.assertEqual(loaded.model.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(loaded.feature_order, FEATURE_ORDER)
        self.assertEqual(loaded.metadata["selected_config_id"], "MLP-02")
        self.assertEqual(loaded.artifact_sha256, self.predictor.artifact_sha256)
        self.assertEqual(loaded.source_artifact_sha256, self.predictor.source_artifact_sha256)
        self.assertEqual(
            loaded.onnx_metadata["onnx_model"]["sha256"],
            loaded.artifact_sha256,
        )
        self.assertEqual(
            loaded.onnx_metadata["source_model"]["sha256"],
            loaded.source_artifact_sha256,
        )
        self.assertLessEqual(
            loaded.onnx_metadata["validation"]["max_abs_logit_error"],
            loaded.onnx_metadata["validation"]["atol"],
        )

    def test_model_returns_one_raw_logit_per_row(self) -> None:
        logits, scores = predict_arrays(
            self.predictor.model,
            np.zeros((3, len(FEATURE_ORDER)), dtype=np.float32),
        )
        self.assertEqual(logits.shape, (3,))
        self.assertEqual(scores.shape, (3,))

    def test_onnx_session_exposes_expected_io_contract(self) -> None:
        session = self.predictor.model
        self.assertEqual([item.name for item in session.get_inputs()], ["features"])
        self.assertEqual([item.name for item in session.get_outputs()], ["logit"])

    def test_metadata_hash_mismatch_is_rejected(self) -> None:
        payload = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        payload["onnx_model"]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            bad_metadata = Path(directory) / "metadata.json"
            bad_metadata.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_mlp02_model(MODEL_PATH, bad_metadata)

    def test_frozen_scaler_loads_expected_statistics(self) -> None:
        scaler = load_scaler(SCALER_PATH)
        self.assertEqual(scaler.pre_transform, "log1p")
        self.assertAlmostEqual(scaler.mean, 0.7042658531080649)
        self.assertAlmostEqual(scaler.std, 1.0614416860653022)
        self.assertEqual(scaler.fit_observations, 8020502)

    def test_frozen_operating_threshold_loads_expected_value(self) -> None:
        threshold = load_operating_threshold()
        self.assertTrue(OPERATING_THRESHOLD_PATH.is_file())
        self.assertAlmostEqual(threshold, EXPECTED_OPERATING_THRESHOLD)
        self.assertAlmostEqual(self.predictor.operating_threshold, threshold)
        self.assertTrue(0.0 <= threshold <= 1.0)

    def test_single_observation_is_accepted(self) -> None:
        result = self.predictor.predict(self.records[0], InputKind.RAW)
        self.assertEqual(result.observations, 1)
        self.assertEqual(result.input_kind, InputKind.RAW)
        self.assertEqual(result.logits.shape, (1,))
        self.assertEqual(result.model_scores.shape, (1,))

    def test_batch_inference_preserves_row_count(self) -> None:
        result = self.predictor.predict(self.records, InputKind.RAW)
        self.assertEqual(result.observations, len(self.records))
        self.assertEqual(result.logits.shape, (len(self.records),))
        self.assertEqual(result.model_scores.shape, (len(self.records),))

    def test_named_columns_are_reordered_to_canonical_order(self) -> None:
        shuffled_names = list(reversed(FEATURE_ORDER))
        record = {name: float(index + 1) for index, name in enumerate(shuffled_names)}
        matrix = records_to_feature_matrix(record)
        expected = np.asarray([[record[name] for name in FEATURE_ORDER]], dtype=np.float64)
        np.testing.assert_array_equal(matrix, expected)

    def test_missing_feature_is_rejected(self) -> None:
        record = make_record()
        record.pop(FEATURE_ORDER[-1])
        with self.assertRaisesRegex(ValueError, "missing"):
            self.predictor.predict(record, InputKind.RAW)

    def test_extra_feature_is_rejected(self) -> None:
        record = make_record()
        record["unexpected_feature"] = 0.0
        with self.assertRaisesRegex(ValueError, "extra"):
            self.predictor.predict(record, InputKind.RAW)

    def test_duplicate_feature_columns_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_feature_names(list(FEATURE_ORDER) + [FEATURE_ORDER[0]])

    def test_non_numeric_value_is_rejected(self) -> None:
        record = make_record()
        record[FEATURE_ORDER[0]] = "wet"
        with self.assertRaisesRegex(ValueError, "numeric"):
            records_to_feature_matrix(record)

    def test_nan_and_infinite_values_are_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                record = make_record()
                record[FEATURE_ORDER[0]] = value
                with self.assertRaisesRegex(ValueError, "finite"):
                    records_to_feature_matrix(record)

    def test_negative_raw_precipitation_is_rejected(self) -> None:
        record = make_record()
        record[FEATURE_ORDER[0]] = -0.01
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.predictor.predict(record, InputKind.RAW)

    def test_negative_scaled_values_are_allowed(self) -> None:
        record = make_record()
        record[FEATURE_ORDER[0]] = -2.5
        features = prepare_features(record, InputKind.SCALED, self.predictor.scaler)
        self.assertEqual(features.shape, (1, len(FEATURE_ORDER)))
        self.assertTrue(np.isfinite(features).all())
        result = self.predictor.predict(record, InputKind.SCALED)
        self.assertTrue(np.isfinite(result.logits).all())

    def test_raw_preprocessing_matches_frozen_scaler_exactly(self) -> None:
        scaler_payload = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
        raw = np.asarray([[float(index) for index in range(len(FEATURE_ORDER))]], dtype=np.float64)
        expected = ((np.log1p(raw) - scaler_payload["mean"]) / scaler_payload["std"]).astype(np.float32)
        actual = prepare_features(self.records[0], InputKind.RAW, self.predictor.scaler)
        np.testing.assert_array_equal(actual, expected)

    def test_scaled_input_is_not_transformed(self) -> None:
        raw = np.asarray([[float(index) - 3.0 for index in range(len(FEATURE_ORDER))]], dtype=np.float32)
        record = {name: float(value) for name, value in zip(FEATURE_ORDER, raw[0])}
        actual = prepare_features(record, InputKind.SCALED, self.predictor.scaler)
        np.testing.assert_array_equal(actual, raw)

    def test_scores_are_finite_and_bounded(self) -> None:
        result = self.predictor.predict(self.records, InputKind.RAW)
        self.assertTrue(np.isfinite(result.logits).all())
        self.assertTrue(np.isfinite(result.model_scores).all())
        self.assertTrue(((result.model_scores >= 0.0) & (result.model_scores <= 1.0)).all())

    def test_model_scores_are_sigmoid_of_logits(self) -> None:
        result = self.predictor.predict(self.records, InputKind.RAW)
        expected = 1.0 / (1.0 + np.exp(-result.logits.astype(np.float64)))
        np.testing.assert_allclose(result.model_scores, expected, rtol=1e-6, atol=1e-7)

    def test_onnx_logits_match_source_pytorch_model(self) -> None:
        import torch

        from manabi_precip.inference import SOURCE_MODEL_PATH
        from manabi_precip.model import MLP02

        state_dict = torch.load(SOURCE_MODEL_PATH, map_location="cpu", weights_only=True)
        model = MLP02()
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        features = prepare_features(self.records, InputKind.RAW, self.predictor.scaler)
        onnx_logits, _ = predict_arrays(self.predictor.model, features)
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(features)).numpy()
        np.testing.assert_allclose(onnx_logits, torch_logits, rtol=1e-5, atol=1e-5)

    def test_chunk_size_does_not_change_predictions(self) -> None:
        full = self.predictor.predict(self.records, InputKind.RAW)
        chunked = self.predictor.predict(self.records, InputKind.RAW, chunk_size=1)
        np.testing.assert_array_equal(full.logits, chunked.logits)
        np.testing.assert_array_equal(full.model_scores, chunked.model_scores)

    def test_invalid_input_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "input_kind"):
            parse_input_kind("normalized")

    def test_predict_arrays_rejects_non_finite_features(self) -> None:
        features = np.zeros((2, len(FEATURE_ORDER)), dtype=np.float32)
        features[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            predict_arrays(self.predictor.model, features, DEFAULT_CHUNK_SIZE)

    def assert_output_payload(self, payload: dict[str, object], input_kind: str) -> None:
        self.assertEqual(set(payload), OUTPUT_FIELDS)
        self.assertEqual(payload["input_kind"], input_kind)
        self.assertEqual(payload["model_name"], "MLP-02")
        self.assertTrue(math.isfinite(payload["logit"]))
        self.assertTrue(math.isfinite(payload["model_score"]))
        self.assertTrue(0.0 <= payload["model_score"] <= 1.0)
        self.assertAlmostEqual(payload["threshold"], EXPECTED_OPERATING_THRESHOLD)
        self.assertEqual(
            payload["prediction"],
            "yes" if payload["model_score"] >= payload["threshold"] else "no",
        )
        self.assertAlmostEqual(
            payload["model_score"],
            1.0 / (1.0 + math.exp(-payload["logit"])),
            places=6,
        )

    def test_cli_writes_raw_json_output_file(self) -> None:
        payload = raw_payload()
        expected = self.predictor.predict(payload["features"], InputKind.RAW)
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stdout, "")
            body = json.loads(output_path.read_text(encoding="utf-8"))
            self.assert_output_payload(body, "raw")
            self.assertAlmostEqual(body["logit"], float(expected.logits[0]), places=7)
            self.assertAlmostEqual(body["model_score"], float(expected.model_scores[0]), places=7)

    def test_cli_prints_json_to_standard_output(self) -> None:
        payload = raw_payload()
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stderr, "")
            body = json.loads(completed.stdout)
            self.assert_output_payload(body, "raw")

    def test_cli_accepts_scaled_json_with_negative_values(self) -> None:
        payload = scaled_payload()
        expected = self.predictor.predict(payload["features"], InputKind.SCALED)
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 0, completed.stderr)
            body = json.loads(output_path.read_text(encoding="utf-8"))
            self.assert_output_payload(body, "scaled")
            self.assertAlmostEqual(body["logit"], float(expected.logits[0]), places=7)
            self.assertAlmostEqual(body["model_score"], float(expected.model_scores[0]), places=7)

    def test_cli_rejects_missing_features(self) -> None:
        payload = raw_payload()
        payload["features"].pop(FEATURE_ORDER[-1])
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("missing", completed.stderr)
            self.assertFalse(output_path.exists())

    def test_cli_rejects_additional_features(self) -> None:
        payload = raw_payload()
        payload["features"]["unexpected_feature"] = 1.0
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("extra", completed.stderr)
            self.assertFalse(output_path.exists())

    def test_cli_rejects_invalid_input_kind(self) -> None:
        payload = raw_payload()
        payload["input_kind"] = "normalized"
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("input_kind", completed.stderr)

    def test_cli_rejects_negative_raw_values(self) -> None:
        payload = raw_payload()
        payload["features"][FEATURE_ORDER[0]] = -0.5
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("non-negative", completed.stderr)
            self.assertFalse(output_path.exists())

    def test_cli_rejects_non_finite_numbers(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory:
                payload = raw_payload()
                payload["features"][FEATURE_ORDER[0]] = value
                input_path = Path(directory) / "input.json"
                write_json(input_path, payload)
                completed = run_cli(str(input_path))
                self.assertEqual(completed.returncode, 2)
                self.assertIn("finite", completed.stderr)

    def test_cli_rejects_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            input_path.write_text('{"input_kind": "raw",', encoding="utf-8")
            completed = run_cli(str(input_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("invalid JSON", completed.stderr)

    def test_cli_rejects_missing_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "missing.json"
            completed = run_cli(str(input_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("not found", completed.stderr)

    def test_cli_handles_output_writing_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            output_path.mkdir()
            write_json(input_path, raw_payload())
            completed = run_cli(str(input_path), "--output", str(output_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("ERROR:", completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)

    def test_cli_does_not_overwrite_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            write_json(input_path, raw_payload())
            before = input_path.read_text(encoding="utf-8")
            completed = run_cli(str(input_path), "--output", str(input_path))
            self.assertEqual(completed.returncode, 2)
            self.assertIn("differ", completed.stderr)
            self.assertEqual(input_path.read_text(encoding="utf-8"), before)

    def test_cli_reuses_one_predictor_and_preserves_feature_order(self) -> None:
        class CountingPredictor:
            init_count = 0
            predict_count = 0
            last_record_order: list[str] = []

            def __init__(self) -> None:
                type(self).init_count += 1
                self.metadata = {"selected_config_id": "MLP-02"}
                self.operating_threshold = EXPECTED_OPERATING_THRESHOLD

            def predict(self, records: dict[str, float], input_kind: str):
                type(self).predict_count += 1
                type(self).last_record_order = list(records)
                return SimpleNamespace(
                    logits=[0.25],
                    model_scores=[0.5621765],
                    input_kind=InputKind(input_kind),
                    observations=1,
                )

        payload = raw_payload()
        payload["features"] = dict(reversed(list(payload["features"].items())))
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            write_json(input_path, payload)
            with mock.patch.object(predict_module, "MLP02Predictor", CountingPredictor):
                code = predict_module.main([str(input_path), "--output", str(output_path)])
            self.assertEqual(code, 0)
            self.assertEqual(CountingPredictor.init_count, 1)
            self.assertEqual(CountingPredictor.predict_count, 1)
            self.assertEqual(CountingPredictor.last_record_order, list(FEATURE_ORDER))
            body = json.loads(output_path.read_text(encoding="utf-8"))
            self.assert_output_payload(body, "raw")


if __name__ == "__main__":
    unittest.main()
