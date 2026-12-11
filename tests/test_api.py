"""Focused tests for the MLP-02 FastAPI inference service."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for path in (ROOT, SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi.testclient import TestClient  # noqa: E402

from api.main import (  # noqa: E402
    API_VERSION,
    MODEL_NAME,
    SERVICE_NAME,
    create_app,
)
from manabi_precip.inference import (  # noqa: E402
    FEATURE_ORDER,
    MLP02Predictor,
    load_operating_threshold,
)

EXPECTED_OPERATING_THRESHOLD = load_operating_threshold()


def raw_payload() -> dict[str, object]:
    payload: dict[str, object] = {
        "input_kind": "raw",
    }
    payload.update({name: float(index + 0.5) for index, name in enumerate(FEATURE_ORDER)})
    return payload


def scaled_payload() -> dict[str, object]:
    payload: dict[str, object] = {
        "input_kind": "scaled",
    }
    payload.update({name: float(index) - 3.0 for index, name in enumerate(FEATURE_ORDER)})
    return payload


class ApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_context = TestClient(create_app())
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_context.__exit__(None, None, None)

    def test_root_endpoint(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "service": SERVICE_NAME,
                "api_version": API_VERSION,
                "model_name": MODEL_NAME,
            },
        )

    def test_health_reports_healthy_after_initialization(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "healthy",
                "model_initialized": True,
                "scaler_available": True,
            },
        )

    def test_raw_prediction_returns_expected_fields(self) -> None:
        response = self.client.post("/predict", json=raw_payload())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            set(body),
            {"logit", "model_score", "threshold", "prediction", "input_kind", "model_name"},
        )
        self.assertEqual(body["input_kind"], "raw")
        self.assertEqual(body["model_name"], "MLP-02")
        self.assertTrue(math.isfinite(body["logit"]))
        self.assertTrue(math.isfinite(body["model_score"]))
        self.assertTrue(0.0 <= body["model_score"] <= 1.0)
        self.assertAlmostEqual(body["threshold"], EXPECTED_OPERATING_THRESHOLD)
        self.assertEqual(
            body["prediction"],
            "yes" if body["model_score"] >= body["threshold"] else "no",
        )
        self.assertAlmostEqual(
            body["model_score"],
            1.0 / (1.0 + math.exp(-body["logit"])),
            places=6,
        )

    def test_scaled_prediction_accepts_negative_scaled_values(self) -> None:
        response = self.client.post("/predict", json=scaled_payload())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["input_kind"], "scaled")
        self.assertEqual(body["model_name"], "MLP-02")
        self.assertTrue(math.isfinite(body["logit"]))
        self.assertTrue(math.isfinite(body["model_score"]))
        self.assertAlmostEqual(body["threshold"], EXPECTED_OPERATING_THRESHOLD)
        self.assertIn(body["prediction"], {"yes", "no"})

    def test_missing_feature_is_rejected(self) -> None:
        payload = raw_payload()
        payload.pop(FEATURE_ORDER[-1])
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_extra_feature_is_rejected(self) -> None:
        payload = raw_payload()
        payload["unexpected_feature"] = 1.0
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_invalid_input_kind_is_rejected(self) -> None:
        payload = raw_payload()
        payload["input_kind"] = "normalized"
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_negative_raw_precipitation_is_rejected(self) -> None:
        payload = raw_payload()
        payload[FEATURE_ORDER[0]] = -0.01
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_nan_is_rejected(self) -> None:
        payload = raw_payload()
        payload[FEATURE_ORDER[0]] = float("nan")
        response = self.client.post(
            "/predict",
            content=json.dumps(payload),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)

    def test_infinity_is_rejected(self) -> None:
        payload = raw_payload()
        payload[FEATURE_ORDER[0]] = float("inf")
        response = self.client.post(
            "/predict",
            content=json.dumps(payload),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)

    def test_interactive_docs_are_available(self) -> None:
        response = self.client.get("/docs")
        self.assertEqual(response.status_code, 200)
        self.assertIn("swagger", response.text.lower())


class PredictorLifecycleTests(unittest.TestCase):
    def test_predictor_is_reused_and_initialized_once(self) -> None:
        class CountingPredictor:
            init_count = 0
            predict_count = 0
            last_feature_order: list[str] = []

            def __init__(self) -> None:
                self.scaler = object()
                self.operating_threshold = EXPECTED_OPERATING_THRESHOLD
                type(self).init_count += 1

            def predict(self, records: dict[str, float], input_kind: str):
                type(self).predict_count += 1
                type(self).last_feature_order = list(records)
                return SimpleNamespace(logits=[0.25], model_scores=[0.5621765])

        with TestClient(create_app(CountingPredictor)) as client:
            for _ in range(3):
                response = client.post("/predict", json=raw_payload())
                self.assertEqual(response.status_code, 200)

        self.assertEqual(CountingPredictor.init_count, 1)
        self.assertEqual(CountingPredictor.predict_count, 3)
        self.assertEqual(CountingPredictor.last_feature_order, list(FEATURE_ORDER))


class PredictorFailureTests(unittest.TestCase):
    def test_initialization_failure_reports_unhealthy_and_unavailable(self) -> None:
        def failing_factory():
            raise RuntimeError("C:\\private\\model-artifact.pt")

        with TestClient(create_app(failing_factory)) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 503)
            self.assertEqual(
                health.json(),
                {
                    "status": "unhealthy",
                    "model_initialized": False,
                    "scaler_available": False,
                },
            )
            predict = client.post("/predict", json=raw_payload())
            self.assertEqual(predict.status_code, 503)
            self.assertNotIn("C:\\", health.text)
            self.assertNotIn("Traceback", health.text)
            self.assertNotIn("private", health.text)

    def test_unexpected_inference_error_does_not_expose_details(self) -> None:
        class ExplodingPredictor:
            def __init__(self) -> None:
                self.scaler = object()

            def predict(self, records: dict[str, float], input_kind: str):
                raise RuntimeError("C:\\private\\inference-failure")

        with TestClient(create_app(ExplodingPredictor)) as client:
            response = client.post("/predict", json=raw_payload())

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Unexpected inference error"})
        self.assertNotIn("C:\\", response.text)
        self.assertNotIn("Traceback", response.text)
        self.assertNotIn("private", response.text)


if __name__ == "__main__":
    unittest.main()
