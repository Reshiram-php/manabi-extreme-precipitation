"""Train the selected MLP-02 model and save its PyTorch state dict."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import MLP02

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data/processed/train/train.npz"
ARTIFACT_PATH = ROOT / "models/mlp02_final.pt"

SEED = 44
EPOCHS = 11
BATCH_SIZE = 4096
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.0
CPU_THREADS = 6


class PrecipitationDataset(Dataset):
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as archive:
            self.features = torch.from_numpy(archive["X"].astype(np.float32, copy=False))
            self.labels = torch.from_numpy(archive["y"].astype(np.float32, copy=False))

        if self.features.ndim != 2 or self.features.shape[1] != 7:
            raise ValueError(f"TRAIN features must have shape (n, 7), got {tuple(self.features.shape)}")
        if self.labels.shape != (self.features.shape[0],):
            raise ValueError("TRAIN labels do not match the number of rows")

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)

    dataset = PrecipitationDataset(TRAIN_PATH)
    positives = int(dataset.labels.sum().item())
    negatives = len(dataset) - positives
    pos_weight = torch.tensor(negatives / positives, dtype=torch.float32)

    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model = MLP02()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_function = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(
        f"TRAIN samples={len(dataset):,} positives={positives:,} "
        f"pos_weight={pos_weight.item():.12f}"
    )
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * features.shape[0]
        print(f"epoch={epoch}/{EPOCHS} loss={total_loss / len(dataset):.12f}")

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ARTIFACT_PATH)
    print(f"artifact={ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
