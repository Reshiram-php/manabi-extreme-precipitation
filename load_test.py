"""Concurrent load test for the Kubernetes deployment (used to trigger the HPA)."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

EXAMPLE = {
    "precip_lag_7d": 0.0,
    "precip_lag_6d": 1.0,
    "precip_lag_5d": 2.0,
    "precip_lag_4d": 3.0,
    "precip_lag_3d": 4.0,
    "precip_lag_2d": 5.0,
    "precip_lag_1d": 6.0,
}


def send_request(url: str, client: httpx.Client) -> int | str:
    try:
        return client.post(url, json=EXAMPLE, timeout=10.0).status_code
    except Exception as exc:  # noqa: BLE001 - report every failure in the summary
        return f"Error: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Send concurrent requests to the prediction API.")
    parser.add_argument("--url", default="http://localhost:30080/predict", help="prediction endpoint")
    parser.add_argument("--requests", type=int, default=1000, help="number of requests")
    parser.add_argument("--workers", type=int, default=50, help="concurrent workers")
    args = parser.parse_args()

    print(f"Sending {args.requests} requests with {args.workers} concurrent workers to {args.url}")
    print("Watch scaling with: kubectl get hpa -w")
    print("Watch pods with:    kubectl get pods -w\n")

    with httpx.Client() as client:
        start = time.time()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(send_request, args.url, client) for _ in range(args.requests)]
            results = [future.result() for future in as_completed(futures)]
        duration = time.time() - start

    successes = sum(1 for result in results if result == 200)
    print("Load test complete!")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Requests per second: {len(results) / duration:.2f}")
    print(f"Successful requests: {successes}")
    print(f"Failed requests: {len(results) - successes}")


if __name__ == "__main__":
    main()
