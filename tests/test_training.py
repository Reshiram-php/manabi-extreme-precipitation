"""Focused tests for the final MLP-02 training pipeline and exported artifact."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manabi_precip.model import MLP02
from manabi_precip.training import (
    FEATURE_ORDER,
    load_protocol,
    validate_disjoint_indices,
    validate_split,
)

ARTIFACT_PATH = ROOT / "models/mlp02_final.pt"
METADATA_PATH = ROOT / "models/mlp02_final_metadata.json"
SELECTED_CONFIG_PATH = ROOT / "reports/training/selected_mlp_config.json"
CLASS_WEIGHTS_PATH = ROOT / "data/metadata/class_weights.json"


class DataValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.X = rng.standard_normal((6, 7), dtype=np.float32)
        self.y = np.array([0, 1, 0, 1, 0, 0], dtype=np.int8)
        self.sample_index = np.arange(6, dtype=np.int32)

    def test_valid_split_is_accepted(self) -> None:
        validate_split(self.X, self.y, self.sample_index, "SYNTHETIC_SPLIT")

    def test_wrong_feature_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_split(self.X[:, :6], self.y, self.sample_index, "SYNTHETIC_SPLIT")

    def test_non_binary_labels_are_rejected(self) -> None:
        labels = self.y.copy()
        labels[0] = 2
        with self.assertRaises(ValueError):
            validate_split(self.X, labels, self.sample_index, "SYNTHETIC_SPLIT")

    def test_non_finite_features_are_rejected(self) -> None:
        features = self.X.copy()
        features[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_split(features, self.y, self.sample_index, "SYNTHETIC_SPLIT")

    def test_overlapping_sample_indices_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_disjoint_indices(
                np.array([0, 1, 2], dtype=np.int32),
                np.array([2, 3, 4], dtype=np.int32),
            )

    def test_seed_44_protocol_matches_authoritative_configuration(self) -> None:
        protocol = load_protocol(SELECTED_CONFIG_PATH, CLASS_WEIGHTS_PATH, 44)
        self.assertEqual(protocol.seed, 44)
        self.assertEqual(protocol.learning_rate, 3e-4)
        self.assertEqual(protocol.weight_decay, 0.0)
        self.assertEqual(protocol.batch_size, 4096)
        self.assertEqual(protocol.max_epochs, 20)
        self.assertEqual(protocol.patience, 3)
        self.assertEqual(protocol.min_delta, 1e-5)
        self.assertEqual(protocol.pos_weight, 18.99556734494433)
        self.assertEqual(protocol.cpu_threads, 6)

    def test_unlisted_seed_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_protocol(SELECTED_CONFIG_PATH, CLASS_WEIGHTS_PATH, 45)


@unittest.skipUnless(
    ARTIFACT_PATH.exists() and METADATA_PATH.exists(),
    "final MLP-02 artifact has not been generated",
)
class FinalArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        cls.model = MLP02()
        cls.state_dict = torch.load(ARTIFACT_PATH, map_location="cpu", weights_only=True)
        cls.model.load_state_dict(cls.state_dict)
        cls.model.eval()

    def test_artifact_loads_with_compatible_shapes(self) -> None:
        expected = MLP02().state_dict()
        self.assertEqual(set(self.state_dict), set(expected))
        for name, tensor in expected.items():
            self.assertEqual(tuple(self.state_dict[name].shape), tuple(tensor.shape))

    def test_artifact_has_801_parameters(self) -> None:
        self.assertEqual(sum(parameter.numel() for parameter in self.model.parameters()), 801)

    def test_cpu_forward_pass_is_finite(self) -> None:
        inputs = torch.linspace(-1.0, 1.0, steps=4 * 7, dtype=torch.float32).reshape(4, 7)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertEqual(logits.device.type, "cpu")
        self.assertTrue(torch.isfinite(logits).all())

    def test_artifact_sha256_matches_metadata(self) -> None:
        actual = hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest()
        self.assertEqual(actual, self.metadata["artifact"]["sha256"])

    def test_metadata_matches_selected_configuration(self) -> None:
        config = json.loads(SELECTED_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(self.metadata["selected_config_id"], "MLP-02")
        self.assertEqual(self.metadata["selected_config_id"], config["selected_config_id"])
        self.assertEqual(self.metadata["architecture"]["hidden_layers"], [32, 16])
        self.assertEqual(self.metadata["architecture"]["dropout"], 0.0)
        self.assertEqual(self.metadata["architecture"]["parameter_count"], 801)
        self.assertEqual(self.metadata["selected_seed"], 44)
        self.assertEqual(
            self.metadata["training_protocol"]["learning_rate"],
            config["architecture"]["learning_rate"],
        )
        self.assertEqual(
            self.metadata["training_protocol"]["positive_class_weight"],
            config["architecture"]["positive_class_weight"],
        )

    def test_saved_feature_order_is_correct(self) -> None:
        self.assertEqual(self.metadata["input"]["feature_order"], list(FEATURE_ORDER))

    def test_metadata_records_expected_dataset_counts(self) -> None:
        self.assertEqual(self.metadata["dataset"]["train"]["samples"], 1_145_786)
        self.assertEqual(self.metadata["dataset"]["validation"]["samples"], 228_278)
        self.assertTrue(self.metadata["dataset"]["sample_indices_disjoint"])


if __name__ == "__main__":
    unittest.main()

