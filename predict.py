"""Command-line interface for MLP-02 JSON inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from manabi_precip.inference import (  # noqa: E402
    FEATURE_ORDER,
    MLP02Predictor,
    validate_feature_names,
)

INPUT_KINDS = ("raw", "scaled")
TOP_LEVEL_KEYS = ("input_kind", "features")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run MLP-02 inference on one JSON observation containing the seven "
            "named precipitation-lag features."
        )
    )
    parser.add_argument("input_json", type=Path, help="input JSON path")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="destination JSON path; prints the result to standard output when omitted",
    )
    return parser


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not a finite JSON number")


def read_input_json(path: Path) -> tuple[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"input JSON not found: {path}")

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"input JSON is not valid UTF-8: {path}") from error

    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in {path}: {error.msg} at line {error.lineno} column {error.colno}"
        ) from error
    except ValueError as error:
        raise ValueError(f"invalid JSON in {path}: {error}") from error

    if not isinstance(payload, dict):
        raise ValueError("input JSON must be an object")

    missing_keys = [key for key in TOP_LEVEL_KEYS if key not in payload]
    extra_keys = sorted(set(payload) - set(TOP_LEVEL_KEYS))
    if missing_keys:
        raise ValueError(f"input JSON is missing required top-level keys: {missing_keys}")
    if extra_keys:
        raise ValueError(f"input JSON has unexpected top-level keys: {extra_keys}")

    input_kind = payload["input_kind"]
    if not isinstance(input_kind, str) or input_kind not in INPUT_KINDS:
        raise ValueError("input_kind must be 'raw' or 'scaled'")

    features = payload["features"]
    if not isinstance(features, dict):
        raise ValueError("features must be a JSON object")

    validate_feature_names(list(features))
    record = {name: features[name] for name in FEATURE_ORDER}
    return input_kind, record


def build_output(
    predictor: Any,
    input_kind: str,
    record: dict[str, Any],
) -> dict[str, Any]:
    result = predictor.predict(record, input_kind=input_kind)
    if result.observations != 1:
        raise ValueError("predictor must return exactly one observation")
    if len(result.logits) != 1 or len(result.model_scores) != 1:
        raise ValueError("predictor must return exactly one logit and one model score")

    logit = float(result.logits[0])
    model_score = float(result.model_scores[0])
    threshold = float(predictor.operating_threshold)
    if not math.isfinite(logit) or not math.isfinite(model_score) or not math.isfinite(threshold):
        raise ValueError("model produced a non-finite logit, model score, or threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("operating threshold must be between 0 and 1")

    result_kind = getattr(result.input_kind, "value", result.input_kind)
    if result_kind != input_kind:
        raise ValueError("predictor returned an unexpected input kind")

    model_name = getattr(predictor, "metadata", {}).get("selected_config_id")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("predictor metadata does not define selected_config_id")

    return {
        "logit": logit,
        "model_score": model_score,
        "threshold": threshold,
        "prediction": "yes" if model_score >= threshold else "no",
        "input_kind": result_kind,
        "model_name": model_name,
    }


def render_output_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def write_output_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_output_json(payload), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.output is not None and args.input_json.resolve() == args.output.resolve():
            raise ValueError("output JSON must differ from input JSON")

        input_kind, record = read_input_json(args.input_json)
        predictor = MLP02Predictor()
        output = build_output(predictor, input_kind, record)

        if args.output is None:
            print(render_output_json(output), end="")
        else:
            write_output_json(args.output, output)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
