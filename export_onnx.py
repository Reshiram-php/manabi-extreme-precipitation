"""Export the frozen MLP-02 artifact to ONNX and verify ONNX Runtime parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import MLP02

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models/mlp02_final.pt"
ONNX_PATH = ROOT / "models/mlp02_final.onnx"
SELECTED_CONFIG_PATH = ROOT / "reports/training/selected_mlp_config.json"
SCALER_PATH = ROOT / "data/metadata/scaler.json"
VALIDATION_PATH = ROOT / "data/processed/validation/validation.npz"

FEATURE_ORDER = (
    "precip_lag_7d",
    "precip_lag_6d",
    "precip_lag_5d",
    "precip_lag_4d",
    "precip_lag_3d",
    "precip_lag_2d",
    "precip_lag_1d",
)
INPUT_NAME = "features"
OUTPUT_NAME = "logit"
OPSET_VERSION = 17
ATOL = 1e-5
RTOL = 1e-5
THRESHOLD = 0.6975905895233154


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model() -> MLP02:
    selected_config = json.loads(SELECTED_CONFIG_PATH.read_text(encoding="utf-8"))
    if selected_config.get("selected_config_id") != "MLP-02":
        raise ValueError("selected_mlp_config.json does not select MLP-02")
    if tuple(selected_config["input_contract"]["feature_order"]) != FEATURE_ORDER:
        raise ValueError("selected config feature order does not match the export contract")

    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError("models/mlp02_final.pt must contain a state_dict")
    model = MLP02()
    model.load_state_dict(state_dict, strict=True)
    model.cpu()
    model.eval()
    return model


def export_model(model: MLP02) -> None:
    dummy = torch.zeros(1, len(FEATURE_ORDER), dtype=torch.float32)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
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


def validation_inputs() -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    inputs = [
        ("zeros", np.zeros((1, len(FEATURE_ORDER)), dtype=np.float32)),
        ("arange", np.arange(len(FEATURE_ORDER), dtype=np.float32).reshape(1, -1)),
        ("normal", rng.normal(size=(16, len(FEATURE_ORDER))).astype(np.float32)),
    ]
    if VALIDATION_PATH.exists():
        with np.load(VALIDATION_PATH, allow_pickle=False) as archive:
            inputs.append(("validation_head", archive["X"][:32].astype(np.float32, copy=True)))
    return inputs


def validate_onnx(model: MLP02) -> tuple[dict, dict, dict]:
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    if input_meta.name != INPUT_NAME or output_meta.name != OUTPUT_NAME:
        raise ValueError(
            f"unexpected ONNX names: input={input_meta.name!r}, output={output_meta.name!r}"
        )

    max_abs_error = 0.0
    validated_rows = 0
    sources = []
    for source, features in validation_inputs():
        with torch.no_grad():
            torch_logits = model(torch.from_numpy(features)).detach().cpu().numpy().reshape(-1)
        onnx_logits = np.asarray(
            session.run([OUTPUT_NAME], {INPUT_NAME: features})[0],
            dtype=np.float32,
        ).reshape(-1)
        if onnx_logits.shape != torch_logits.shape:
            raise ValueError(
                f"ONNX output shape {onnx_logits.shape} does not match PyTorch {torch_logits.shape}"
            )
        np.testing.assert_allclose(onnx_logits, torch_logits, rtol=RTOL, atol=ATOL)
        max_abs_error = max(max_abs_error, float(np.max(np.abs(onnx_logits - torch_logits))))
        validated_rows += int(features.shape[0])
        sources.append({"name": source, "rows": int(features.shape[0])})

    input_info = {
        "name": input_meta.name,
        "dtype": input_meta.type,
        "shape": [d if isinstance(d, str) else int(d) for d in input_meta.shape],
    }
    output_info = {
        "name": output_meta.name,
        "dtype": output_meta.type,
        "shape": [d if isinstance(d, str) else int(d) for d in output_meta.shape],
    }
    validation = {
        "max_abs_logit_error": max_abs_error,
        "atol": ATOL,
        "rtol": RTOL,
        "validated_rows": validated_rows,
        "sources": sources,
    }
    return validation, input_info, output_info


def sample_prediction() -> dict:
    scaler = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
    raw = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    scaled = ((np.log1p(raw) - scaler["mean"]) / scaler["std"]).astype(np.float32)
    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    logit = float(np.asarray(session.run([OUTPUT_NAME], {INPUT_NAME: scaled.reshape(1, -1)})[0]).reshape(-1)[0])
    score = float(1.0 / (1.0 + np.exp(-logit)))
    return {
        "raw_mm_per_day": raw.tolist(),
        "scaled_features": np.round(scaled, 6).tolist(),
        "logit": logit,
        "model_score": score,
        "threshold": THRESHOLD,
        "prediction": "yes" if score >= THRESHOLD else "no",
    }


def main() -> int:
    model = load_model()
    export_model(model)

    onnx_model = onnx.load(ONNX_PATH)
    onnx.checker.check_model(onnx_model)

    validation, input_info, output_info = validate_onnx(model)
    example = sample_prediction()
    print(f"ONNX model: {ONNX_PATH} ({ONNX_PATH.stat().st_size:,} bytes)")
    print(f"ONNX SHA-256: {sha256_file(ONNX_PATH)}")
    print(f"Input: {input_info}")
    print(f"Output: {output_info}")
    print(f"Max abs logit error: {validation['max_abs_logit_error']:.3e} "
          f"over {validation['validated_rows']} rows")
    print(f"Sample prediction: {json.dumps(example, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
