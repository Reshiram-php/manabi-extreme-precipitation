from __future__ import annotations

import math

import numpy as np

SUPPORTED_PRE_TRANSFORMS = ("none", "log1p")


class GlobalObservationScaler:
    def __init__(
        self,
        pre_transform: str,
        mean: float,
        std: float,
        fit_observations: int = 0,
    ) -> None:
        if pre_transform not in SUPPORTED_PRE_TRANSFORMS:
            raise ValueError(f"unsupported pre_transform: {pre_transform}")
        if not math.isfinite(mean) or not math.isfinite(std):
            raise ValueError("scaler parameters must be finite")
        if std <= 0.0:
            raise ValueError("scaler std must be positive")
        self.pre_transform = pre_transform
        self.mean = float(mean)
        self.std = float(std)
        self.fit_observations = int(fit_observations)

    @classmethod
    def fit(cls, values: np.ndarray, pre_transform: str = "none") -> "GlobalObservationScaler":
        if pre_transform not in SUPPORTED_PRE_TRANSFORMS:
            raise ValueError(f"unsupported pre_transform: {pre_transform}")
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0:
            raise ValueError("cannot fit scaler on empty values")
        flat = array.reshape(-1)
        if not np.all(np.isfinite(flat)):
            raise ValueError("scaler fit values must be finite")
        if pre_transform == "log1p":
            if np.any(flat < 0.0):
                raise ValueError("log1p requires non-negative values")
            transformed = np.log1p(flat)
        else:
            transformed = flat
        mean = float(transformed.mean())
        std = float(transformed.std(ddof=0))
        if not math.isfinite(mean) or not math.isfinite(std):
            raise ValueError("non-finite scaler statistics")
        if std == 0.0 or np.all(transformed == transformed.flat[0]):
            raise ValueError("zero standard deviation")
        return cls(pre_transform, mean, std, int(flat.size))

    def transform(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(array)):
            raise ValueError("transform values must be finite")
        if self.pre_transform == "log1p":
            if np.any(array < 0.0):
                raise ValueError("log1p requires non-negative values")
            transformed = np.log1p(array)
        else:
            transformed = array
        return (transformed - self.mean) / self.std

    def to_dict(self) -> dict[str, object]:
        return {
            "pre_transform": self.pre_transform,
            "mean": self.mean,
            "mean_hex": float(self.mean).hex(),
            "std": self.std,
            "std_hex": float(self.std).hex(),
            "ddof": 0,
            "fit_observations": self.fit_observations,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "GlobalObservationScaler":
        return cls(
            pre_transform=str(payload["pre_transform"]),
            mean=float(payload["mean"]),
            std=float(payload["std"]),
            fit_observations=int(payload.get("fit_observations", 0)),
        )
