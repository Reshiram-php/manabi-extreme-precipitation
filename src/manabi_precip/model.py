"""Selected MLP-02 architecture for next-day extreme precipitation.

This module defines the architecture only. Training settings such as the
optimizer, learning rate, loss function, and positive class weight belong to
the future training pipeline and are intentionally not encoded here.
"""

from __future__ import annotations

import torch
from torch import nn

INPUT_FEATURES = 7
HIDDEN_DIMENSIONS = (32, 16)
OUTPUT_FEATURES = 1


class MLP02(nn.Module):
    """MLP-02: 7 -> 32 -> 16 -> 1 with ReLU activations and no dropout.

    Forward expects a float32 tensor shaped ``(batch_size, 7)`` and returns one
    raw logit per sample, shaped ``(batch_size,)``. ``BCEWithLogitsLoss`` can
    consume this output directly; sigmoid is not applied here.
    """

    def __init__(self) -> None:
        super().__init__()
        self.hidden1 = nn.Linear(INPUT_FEATURES, HIDDEN_DIMENSIONS[0])
        self.hidden2 = nn.Linear(HIDDEN_DIMENSIONS[0], HIDDEN_DIMENSIONS[1])
        self.output = nn.Linear(HIDDEN_DIMENSIONS[1], OUTPUT_FEATURES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits with shape ``(batch_size,)``."""
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        return self.output(x).squeeze(-1)
