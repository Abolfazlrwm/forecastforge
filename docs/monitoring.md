# Monitoring

!!! info "Status"

    **Implemented.** The batch machinery ships in
    `src/forecastforge/monitoring/` per
    [ADR 0003](adr/0003-monitor-via-batch-evaluation.md): the PSI drift
    monitor, the degradation monitor, the pinned reports, and the alert
    thresholds. Scheduling and alert delivery stay on the deployment's
    side of the boundary.

## What was built

Three monitors on one principle: the numbers monitoring shows must be
computed by the same audited code paths the evaluation stack uses, and
every report must pin its inputs so it can be reproduced.

| Monitor | Mechanism | Cadence |
| --- | --- | --- |
| System health | uvicorn access logs plus a Prometheus-format `/metrics` endpoint exposed by the serving app (pull model) | continuous |
| Data drift | scheduled PSI job over feature columns, recent window versus a pinned reference window | configurable (e.g. nightly) |
| Forecast performance | scheduled re-scoring of served histories with `forecastforge.evaluation.metrics` on the backtester's fold layout | configurable (e.g. weekly, or as ground truth lands) |

## Drift and performance reports

Both batch reports follow the provenance discipline the benchmark
reports already use: window boundaries, row counts, and a SHA-256 of
the exact frames the statistics were computed on
(`forecastforge.monitoring.provenance.frame_digest` is byte-for-byte the
same formula the market benchmark uses). A rerun that sees revised
history produces a changed digest instead of silently different numbers.

The drift job computes the population stability index in plain
NumPy/pandas against a reference window pinned at construction time:

```python
import pandas as pd
from forecastforge.monitoring import DriftMonitor, evaluate_alerts, AlertThresholds

monitor = DriftMonitor(reference_frame, threshold=0.25, bins=10)
report = monitor.check(recent_frame, run_id="nightly-2026-12-02")
print(report.to_markdown())
alerts = evaluate_alerts(drift=report, thresholds=AlertThresholds())
```

The performance job reuses the walk-forward layout — the same
`BacktestConfig`, the same `WalkForwardBacktester`, the same
`build_models` — so a degradation claim is reproducible with the audited
fold machinery rather than a side implementation:

```python
from forecastforge.monitoring import PerformanceMonitor

monitor = PerformanceMonitor(reference_series, models, backtest_config)
report = monitor.score(recent_series, run_id="weekly-2026-12-02")
print(report.to_markdown())
```

PSI's sampling noise floor scales with the bin count and the inverse
window sizes — roughly `(bins - 1) * (1/n_ref + 1/n_recent)` for an
unchanged distribution — so windows of a few hundred rows and 5-10 bins
are a sensible default pairing; the bound in `AlertThresholds` is chosen
against that floor, not against zero.

## Alerts

Alerts are thresholds on the batch report outputs, kept next to the
reports they guard (`forecastforge.monitoring.alerts.AlertThresholds`):

- PSI above its documented bound (default 0.25, the conventional
  significant-shift line),
- MASE degradation beyond a documented multiple of the reference
  window's MASE (default 1.5x),
- interval-coverage shortfall where intervals are served (default 80%).

`evaluate_alerts(drift=..., performance=..., thresholds=...)` turns
reports into `Alert` objects in a deterministic order. Alert delivery
uses the deployment's existing notification path; the library ships the
rules and the reports, not a pager.

## Logging

The structured configuration in `configs/logging.yaml` carries
request-scoped correlation IDs ([ADR 0002](adr/0002-serve-through-stateless-http.md)):
the serving API stamps every request with an `X-Request-ID` and the
logging filter exposes it as `%(correlation_id)s` on every record;
records outside a request carry the `-` placeholder, so one
configuration serves the CLI, the API, and the batch jobs. Aggregation
and retention belong to the deployment, not the library.

## Boundary

Monitoring runs on a schedule owned by the deployment (cron, an
orchestrator, or CI). The library provides the evaluation machinery,
the report formats, and the thresholds — deliberately not a resident
daemon.

## Rollout status

1. ✅ The PSI and performance batch jobs ship in
   `src/forecastforge/monitoring/`, network-free and tested against
   synthetic frames (`tests/monitoring/`).
2. ✅ The report rendering carries provenance digests, mirroring the
   benchmark report format.
3. ✅ The `/metrics` endpoint ships with the serving rollout, and the
   alert-threshold configuration ships in `alerts.py`.
