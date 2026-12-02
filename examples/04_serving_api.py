"""Demo: the stateless HTTP serving API and the batch monitoring reports.

Two ADRs on one dataset. First, ADR 0002: a FastAPI application is built
from the shared model catalog, a history is POSTed to ``/v1/forecast``,
and the response comes back with the provenance needed to audit it — the
model, the horizon, the history digest, and the forecast rows. The
server never stores anything between requests: every request carries its
own history, so the response is reproducible from the payload alone.

Then ADR 0003: the same history is split into a pinned reference window
and a recent window, and the batch monitors score it the way a
deployment's nightly schedule would — PSI for data drift, the
walk-forward backtester's own fold layout for forecast degradation, and
the documented alert thresholds applied to both reports.

The demo is fully offline and runs on the core install; the serving
extra (``pip install "forecastforge[serving]"``) adds FastAPI, and the
TestClient exercises the app without opening a socket. To serve real
HTTP instead, run ``uvicorn forecastforge.serving.app:app`` (or
``make serve``).

Run::

    python examples/04_serving_api.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation.backtest import BacktestConfig
from forecastforge.monitoring import (
    AlertThresholds,
    DriftMonitor,
    PerformanceMonitor,
    evaluate_alerts,
)
from forecastforge.models import Drift, MovingAverage, Naive, SeasonalNaive

# The example demonstrates the serving extra; without it the second half
# (monitoring) still works, and the script says so rather than crashing.
try:
    from fastapi.testclient import TestClient

    from forecastforge.serving import create_app
except ImportError as error:  # pragma: no cover - depends on the install
    raise SystemExit(
        "this demo needs the serving extra: pip install 'forecastforge[serving]'"
    ) from error

# --- the dataset both halves share ---------------------------------------
# A stationary 420-day synthetic path, split into a reference window
# (240 rows) and a recent window (180 rows) — both long enough for the
# fold layout below.
LENGTH = 420
REFERENCE_ROWS = 240

config = SyntheticConfig(seed=7, length=LENGTH)
frame = SyntheticSource(config).fetch(symbol="DEMO").frame
reference, recent = frame.iloc[:REFERENCE_ROWS], frame.iloc[REFERENCE_ROWS:]

print(f"history: {len(frame)} rows, {frame.index[0].date()} to {frame.index[-1].date()}")
print()

# --- ADR 0002: fit-per-request over HTTP ---------------------------------
app = create_app()
client = TestClient(app)

rows = [
    {"timestamp": ts.isoformat(), "close": round(float(value), 4)}
    for ts, value in recent["close"].items()
]
payload = {
    "series": rows,
    "column": "close",
    "model": "seasonal_naive",
    "model_params": {"season": 5},
    "horizon": 5,
}

response = client.post("/v1/forecast", json=payload)
if response.status_code != 200:
    raise SystemExit(f"forecast failed: {response.status_code} {response.text[:200]}")

body = response.json()
print("POST /v1/forecast ->", response.status_code)
print(f"  model          : {body['model']}")
print(
    f"  history rows   : {body['history_rows']} "
    f"(first {body['history_first']}, last {body['history_last']})"
)
print(f"  history sha256 : {body['history_sha256'][:16]}...")
print("  forecast       :")
for row in body["forecast"]:
    print(f"    {row['timestamp']}  {row['value']:.4f}")
print()

# A replay of the identical request must return the identical response —
# the stateless contract, checked rather than claimed.
replay = client.post("/v1/forecast", json=payload).json()
assert replay == body, "the replayed request produced a different response"
print("replay of the identical request -> identical response (stateless contract holds)")
print()

# The catalog endpoint reports what the running server can serve.
names = {model["name"] for model in client.get("/v1/models").json()}
print("GET /v1/models ->", ", ".join(sorted(names)))
print()

# --- ADR 0003: the batch monitors on the same history --------------------
# PSI over the features that should stay distributionally stable (the
# log-return, and the log of volume), with the bound chosen against the
# documented noise floor rather than zero.
drift_features = pd.DataFrame(
    {
        "log_return": np.log(frame["close"] / frame["close"].shift(1)),
        "log_volume": np.log(frame["volume"].astype(float)),
    }
).dropna()
drift_monitor = DriftMonitor(
    reference=drift_features.iloc[: REFERENCE_ROWS - 1], threshold=0.30
)
drift_report = drift_monitor.check(
    drift_features.iloc[-(LENGTH - REFERENCE_ROWS - 1) :], run_id="demo"
)
# Degradation: the walk-forward machinery scores both windows with the
# same fold layout, so the two MASE columns are comparable.
fold_config = BacktestConfig(initial_train=120, horizon=5, step=20)
models = {
    "naive": Naive(horizon=fold_config.horizon),
    "seasonal_naive": SeasonalNaive(season=5, horizon=fold_config.horizon),
    "moving_average": MovingAverage(window=20, horizon=fold_config.horizon),
    "drift": Drift(horizon=fold_config.horizon),
}
performance_monitor = PerformanceMonitor(
    reference=frame["close"].iloc[:REFERENCE_ROWS],
    models=models,
    config=fold_config,
)
performance_report = performance_monitor.score(
    frame["close"].iloc[REFERENCE_ROWS:], run_id="demo"
)

print(drift_report.to_markdown())
print()
print(performance_report.to_markdown())
print()

alerts = evaluate_alerts(
    drift=drift_report,
    performance=performance_report,
    thresholds=AlertThresholds(psi_max=0.30),
)
print(f"alerts: {len(alerts)}" if alerts else "alerts: none — all thresholds hold")
