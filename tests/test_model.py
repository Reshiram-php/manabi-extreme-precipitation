"""Structural tests for the selected MLP-02 architecture."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manabi_precip.model import MLP02


class MLP02StructureTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.model = MLP02()
        self.model.eval()

    def test_trainable_parameter_count_is_801(self) -> None:
        count = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        self.assertEqual(count, 801)

    def test_accepts_batch_of_seven_features(self) -> None:
        inputs = torch.linspace(-1.0, 1.0, steps=4 * 7, dtype=torch.float32).reshape(4, 7)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertEqual(tuple(logits.shape), (4,))

    def test_output_shape_for_batch_size_one(self) -> None:
        inputs = torch.zeros((1, 7), dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertEqual(tuple(logits.shape), (1,))

    def test_output_shape_for_larger_batch(self) -> None:
        inputs = torch.zeros((17, 7), dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertEqual(tuple(logits.shape), (17,))

    def test_forward_outputs_finite_float32_logits(self) -> None:
        inputs = torch.linspace(-2.0, 2.0, steps=5 * 7, dtype=torch.float32).reshape(5, 7)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(logits.dtype, torch.float32)

    def test_model_has_no_dropout_layers(self) -> None:
        self.assertFalse(any(isinstance(module, nn.Dropout) for module in self.model.modules()))

    def test_linear_dimensions_follow_selected_architecture(self) -> None:
        linear_layers = [module for module in self.model.modules() if isinstance(module, nn.Linear)]
        dimensions = [(layer.in_features, layer.out_features) for layer in linear_layers]
        self.assertEqual(dimensions, [(7, 32), (32, 16), (16, 1)])

    def test_cpu_forward_pass_succeeds(self) -> None:
        self.model.cpu()
        inputs = torch.zeros((3, 7), dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(inputs)
        self.assertEqual(logits.device.type, "cpu")
        self.assertEqual(tuple(logits.shape), (3,))

    def test_forward_returns_raw_logits_not_probabilities(self) -> None:
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()
            self.model.output.bias.fill_(10.0)
            logits = self.model(torch.zeros((2, 7), dtype=torch.float32))
        self.assertTrue(torch.all(logits > 5.0))


if __name__ == "__main__":
    unittest.main()
