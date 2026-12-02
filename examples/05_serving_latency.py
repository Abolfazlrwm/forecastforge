"""Demo: how fast is the stateless serving API, really?

The serving docs deliberately refuse to guess fit budgets — the
``/metrics`` endpoint records observed cost instead. This demo is the
one-shot companion: it drives the real request path (pydantic parsing,
``TimeSeries`` validation, fit, predict, response serialization) through
FastAPI's TestClient and reports the latency distribution per model and
per history size, in the same markdown-table shape the docs publish.

Nothing here is cached or pre-fitted — every request carries its full
history and pays the whole fit, which is the ADR 0002 contract and the
honest cost model for the stateless design.

The numbers depend on the machine; the docs table that quotes this demo
names the hardware it ran on. Re-run it on yours and compare the shape
(if not the absolute values)::

    python examples/05_serving_latency.py

Requires the serving extra (``pip install "forecastforge[serving]"``);
runs entirely offline.
"""

from __future__ import annotations

import statistics
import time

import numpy as np
import pandas as pd

try:
    from fastapi.testclient import TestClient

    from forecastforge.serving import create_app
except ImportError as error:  # pragma: no cover - depends on the install
    raise SystemExit(
        "this demo needs the serving extra: pip install 'forecastforge[serving]'"
    ) from error

# --- the measurement grid -------------------------------------------------
HISTORY_SIZES = (500, 2_000, 10_000)
MODELS = ("naive", "seasonal_naive", "moving_average", "drift")
HORIZON = 5
WARMUP_REQUESTS = 5
MEASURED_REQUESTS = 30


def history_rows(n: int) -> list[dict[str, object]]:
    """Build a deterministic n-row history: a smooth wave plus noise."""
    rng = np.random.default_rng(2024)
    index = pd.date_range("2020-01-01", periods=n, freq="D")
    values = 100.0 + np.sin(np.arange(n) / 7.0) * 10.0 + rng.normal(0.0, 1.0, n)
    return [
        {"timestamp": ts.isoformat(), "close": round(float(value), 4)}
        for ts, value in zip(index, values, strict=True)
    ]


def main() -> None:
    app = create_app()
    client = TestClient(app)

    served = {model["name"] for model in client.get("/v1/models").json()}
    missing = [name for name in MODELS if name not in served]
    if missing:
        raise SystemExit(f"models not served by this build: {', '.join(missing)}")

    print(
        f"latency of POST /v1/forecast, {MEASURED_REQUESTS} measured requests "
        f"per cell after {WARMUP_REQUESTS} warmups, horizon {HORIZON}"
    )
    print()
    header = (
        "| history rows | model | p50 (ms) | p95 (ms) | mean (ms) | requests/s |"
    )
    print(header)
    print("| --- | --- | --- | --- | --- | --- |")

    for size in HISTORY_SIZES:
        series = history_rows(size)
        for name in MODELS:
            payload = {
                "series": series,
                "column": "close",
                "model": name,
                "model_params": {},
                "horizon": HORIZON,
            }
            for _ in range(WARMUP_REQUESTS):
                response = client.post("/v1/forecast", json=payload)
                if response.status_code != 200:
                    raise SystemExit(
                        f"{name} failed on {size} rows: "
                        f"{response.status_code} {response.text[:200]}"
                    )
            timings = []
            for _ in range(MEASURED_REQUESTS):
                started = time.perf_counter()
                response = client.post("/v1/forecast", json=payload)
                response.raise_for_status()
                timings.append((time.perf_counter() - started) * 1000.0)
            timings.sort()
            p50 = statistics.median(timings)
            p95 = timings[int(0.95 * (len(timings) - 1))]
            mean = statistics.fmean(timings)
            rate = 1000.0 / mean
            print(
                f"| {size:,} | {name} | {p50:.1f} | {p95:.1f} "
                f"| {mean:.1f} | {rate:.0f} |"
            )

    print()
    print(
        "note: TestClient timings include the full ASGI round trip and "
        "response validation; a network deployment adds its own transport "
        "latency on top. The same payload replayed returns the same "
        "response — the timings pay the fit every time, by design."
    )


if __name__ == "__main__":
    main()
