"""Send one example observation to the running FastAPI service."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

DEFAULT_URL = "http://127.0.0.1:8000/predict"
EXAMPLE_PAYLOAD = {
    "input_kind": "raw",
    "features": {
        "precip_lag_7d": 0.0,
        "precip_lag_6d": 1.0,
        "precip_lag_5d": 2.0,
        "precip_lag_4d": 3.0,
        "precip_lag_3d": 4.0,
        "precip_lag_2d": 5.0,
        "precip_lag_1d": 6.0,
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send one JSON observation to the running MLP-02 API."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"prediction endpoint (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="optional input JSON path; uses the built-in example when omitted",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="request timeout in seconds (default: 10)",
    )
    return parser


def read_payload(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"input JSON not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except UnicodeDecodeError as error:
        raise ValueError(f"input JSON is not valid UTF-8: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in {path}: {error.msg} at line {error.lineno} column {error.colno}"
        ) from error
    if not isinstance(payload, dict):
        raise ValueError("input JSON must be an object")
    return payload


def to_api_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if set(payload) != {"input_kind", "features"}:
        return payload
    features = payload["features"]
    if not isinstance(features, dict):
        raise ValueError("features must be a JSON object")
    return {"input_kind": payload["input_kind"], **features}


def post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    result = json.loads(body)
    if not isinstance(result, dict):
        raise ValueError("API response must be a JSON object")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = EXAMPLE_PAYLOAD if args.input is None else read_payload(args.input)
        result = post_json(args.url, to_api_payload(payload), args.timeout)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        print(f"HTTP {error.code}: {body}", file=sys.stderr)
        return 1
    except urllib.error.URLError as error:
        print(f"ERROR: could not reach {args.url}: {error.reason}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
