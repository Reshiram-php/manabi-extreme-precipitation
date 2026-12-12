"""MLP-02 architecture for next-day extreme precipitation."""

from __future__ import annotations

import torch
from torch import nn

INPUT_FEATURES = 7
HIDDEN_DIMENSIONS = (32, 16)


class MLP02(nn.Module):
    """7 -> 32 -> 16 -> 1 MLP with ReLU activations and no dropout.

    ``forward`` receives a float32 tensor shaped ``(batch_size, 7)`` and returns
    raw logits shaped ``(batch_size,)``. It contains no preprocessing,
    postprocessing or dynamic control flow, so it can be exported to ONNX with
    ``dynamic_axes={0: "batch"}``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(INPUT_FEATURES, HIDDEN_DIMENSIONS[0])
        self.hidden2 = nn.Linear(HIDDEN_DIMENSIONS[0], HIDDEN_DIMENSIONS[1])
        self.output = nn.Linear(HIDDEN_DIMENSIONS[1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        return self.output(x).squeeze(-1)
