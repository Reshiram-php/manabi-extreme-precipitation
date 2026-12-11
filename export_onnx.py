"""Export the frozen MLP-02 artifact to ONNX and validate numerical parity."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manabi_precip.model import MLP02  # noqa: E402

MODEL_PATH = ROOT / "models/mlp02_final.pt"
METADATA_PATH = ROOT / "models/mlp02_final_metadata.json"
ONNX_PATH = ROOT / "models/mlp02_final.onnx"
ONNX_METADATA_PATH = ROOT / "models/mlp02_onnx_metadata.json"
FEATURE_ORDER = (
    "precip_lag_7d",
    "precip_lag_6d",
    "precip_lag_5d",
    "precip_lag_4d",
    "precip_lag_3d",
    "precip_lag_2d",
    "precip_lag_1d",
)
OPSET_VERSION = 17
INPUT_NAME = "features"
OUTPUT_NAME = "logit"
ATOL = 1e-5
RTOL = 1e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model() -> tuple[MLP02, dict[str, Any], str]:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    checks = {
        "selected config": metadata.get("selected_config_id") == "MLP-02",
        "feature order": tuple(metadata.get("input", {}).get("feature_order", ())) == FEATURE_ORDER,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"model metadata validation failed: {failed}")

    source_sha256 = sha256_file(MODEL_PATH)
    expected_sha256 = str(metadata.get("artifact", {}).get("sha256", ""))
    if expected_sha256 and source_sha256 != expected_sha256:
        raise ValueError("model artifact SHA-256 does not match model metadata")

    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError("model artifact must contain a state dictionary")
    model = MLP02()
    model.load_state_dict(state_dict, strict=True)
    model.cpu()
    model.eval()
    return model, metadata, source_sha256


def export_model(model: MLP02) -> None:
    dummy = torch.zeros(1, len(FEATURE_ORDER), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={
            INPUT_NAME: {0: "batch"},
            OUTPUT_NAME: {0: "batch"},
        },
        dynamo=False,
    )


def validation_inputs() -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    return [
        np.zeros((1, len(FEATURE_ORDER)), dtype=np.float32),
        np.arange(len(FEATURE_ORDER), dtype=np.float32).reshape(1, -1),
        rng.normal(size=(16, len(FEATURE_ORDER))).astype(np.float32),
    ]


def validate_onnx(model: MLP02) -> dict[str, Any]:
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    max_abs_error = 0.0
    total_rows = 0

    for features in validation_inputs():
        total_rows += int(features.shape[0])
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(features)).detach().cpu().numpy().reshape(-1)
        onnx_logits = np.asarray(
            session.run([output_name], {input_name: features})[0],
            dtype=np.float32,
        ).reshape(-1)
        if onnx_logits.shape != torch_logits.shape:
            raise ValueError(
                f"ONNX output shape {onnx_logits.shape} does not match PyTorch {torch_logits.shape}"
            )
        np.testing.assert_allclose(onnx_logits, torch_logits, rtol=RTOL, atol=ATOL)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(onnx_logits - torch_logits))))

    return {
        "max_abs_logit_error": max_abs_error,
        "atol": ATOL,
        "rtol": RTOL,
        "validated_rows": total_rows,
    }


def build_onnx_metadata(
    metadata: dict[str, Any],
    source_sha256: str,
    validation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_config_id": metadata["selected_config_id"],
        "feature_order": list(FEATURE_ORDER),
        "source_model": {
            "path": "models/mlp02_final.pt",
            "sha256": source_sha256,
        },
        "source_metadata": {
            "path": "models/mlp02_final_metadata.json",
            "sha256": sha256_file(METADATA_PATH),
        },
        "onnx_model": {
            "path": "models/mlp02_final.onnx",
            "sha256": sha256_file(ONNX_PATH),
            "bytes": ONNX_PATH.stat().st_size,
            "opset": OPSET_VERSION,
            "input": {
                "name": INPUT_NAME,
                "dtype": "float32",
                "shape": ["batch", len(FEATURE_ORDER)],
            },
            "output": {
                "name": OUTPUT_NAME,
                "dtype": "float32",
                "shape": ["batch"],
            },
        },
        "runtime": {
            "onnxruntime_version": ort.__version__,
            "providers": ["CPUExecutionProvider"],
        },
        "validation": validation,
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
    }


def main() -> int:
    model, metadata, source_sha256 = load_model()
    export_model(model)
    validation = validate_onnx(model)
    onnx_metadata = build_onnx_metadata(metadata, source_sha256, validation)
    ONNX_METADATA_PATH.write_text(
        json.dumps(onnx_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ONNX model: {ONNX_PATH} ({ONNX_PATH.stat().st_size:,} bytes)")
    print(f"ONNX SHA-256: {onnx_metadata['onnx_model']['sha256']}")
    print(f"ONNX metadata: {ONNX_METADATA_PATH}")
    print(f"Max abs logit error: {validation['max_abs_logit_error']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
