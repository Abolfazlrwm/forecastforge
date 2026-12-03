# Monitoring

!!! info "Status"

    **Implemented, with the deployment schedule wired.** The batch
    machinery ships in `src/forecastforge/monitoring/` per
    [ADR 0003](adr/0003-monitor-via-batch-evaluation.md): the PSI drift
    monitor, the degradation monitor, the pinned reports, and the alert
    thresholds. The schedule that owns them lives in the deployment's
    workflow (`.github/workflows/monitoring.yml` runs it nightly here);
    alert delivery stays on the deployment's notification path.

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
reports into `Alert` objects in a deterministic order.

### Delivery: the webhook sink

[ADR 0007](adr/0007-route-monitoring-alerts-through-webhooks.md) ships
the last mile as one generic mechanism:
`forecastforge.monitoring.routing.WebhookSink` POSTs the alerts' JSON
to an HTTP endpoint — Slack, Discord, an internal gateway, or any pager
that accepts a webhook. The payload mirrors the batch report's `alerts`
block (`monitor`, `subject`, `message`, `value`, `threshold`, in the
reports' order) plus the package version and a send timestamp; extra
headers carry the sink's own requirements:

```python
from forecastforge.monitoring import WebhookSink

sink = WebhookSink(
    "https://hooks.example.com/forecastforge",
    headers={"Authorization": "Bearer ..."},  # keep tokens in the deployment's config
)
delivery = sink.deliver(alerts)
delivery.delivered, delivery.status_code, delivery.detail
```

The contract is deliberately small and honest:

- **Delivery never raises.** The outcome comes back as a
  `WebhookDelivery` (`delivered`, `status_code`, `attempts`, `detail`,
  `alert_count`) the caller records, echoes, and pins into the batch
  summary — a sink that is down is a reported fact, not a crash.
- **Retries are bounded and short** (two attempts, one-second pause by
  default): the batch cadence is the real retry loop, and the next run
  re-evaluates the same thresholds anyway.
- **An empty alert list POSTs nothing**, so a sink operator sees real
  breaches only.
- **Zero new dependencies** — stdlib `urllib`, so the dependency-free
  core install still runs the whole monitoring stack.

The batch job wires it in directly:

```bash
python -m pipelines.monitoring_report \
    --webhook-url "$FORECASTFORGE_MONITORING_WEBHOOK" \
    --webhook-header "Authorization: Bearer $WEBHOOK_TOKEN"
```

or set `FORECASTFORGE_MONITORING_WEBHOOK` in the scheduler's
environment. The delivery outcome lands in `summary.json` (`webhook`:
url, delivered, status, attempts, detail), and the exit code still
reflects the alerts, not the delivery — the alert channel and the
delivery channel stay separable.

### Calibrating the PSI bound

The 0.25 default is the conventional reading for the tabular-data sizes
PSI is usually quoted at. The bound that guards *your* cadence has to
come from the noise floor of *your* window sizes — the docs' floor
formula `(bins - 1) * (1/n_ref + 1/n_recent)` gives the null mean, but
the null has a heavy tail. The nightly job in this repository calibrates
empirically (`pipelines/monitoring_report.py`): 3,000 same-window
permutations at its 299/203 sizes put the null median at 0.071 (the
formula's 0.073), p99 at 0.19, p99.9 at 0.25, and the maximum at 0.265 —
so the job runs with `psi_max = 0.30`, above the observed null maximum.
At nightly cadence that is roughly one false page per several years,
instead of one per year. Re-run the same permutation calibration on any
window-size change.

## Logging

The structured configuration in `configs/logging.yaml` carries
request-scoped correlation IDs ([ADR 0002](adr/0002-serve-through-stateless-http.md)):
the serving API stamps every request with an `X-Request-ID` and the
logging filter exposes it as `%(correlation_id)s` on every record;
records outside a request carry the `-` placeholder, so one
configuration serves the CLI, the API, and the batch jobs. Aggregation
and retention belong to the deployment, not the library.

## Monitoring served histories

The nightly job above runs over the synthetic demo series; the served
mode runs the same machinery over what the API actually served. Record
requests by setting the environment variable when the server starts:

```bash
FORECASTFORGE_SERVING_REQUEST_LOG=/var/log/ff/requests.jsonl \
    uvicorn forecastforge.serving.app:app
```

Then point the batch job at the log — locally or in the scheduled
workflow:

```bash
python -m pipelines.monitoring_report --request-log /var/log/ff/requests.jsonl
```

The job takes the most recent recorded request, rebuilds its history
frame, verifies the rebuild against the `history_sha256` the response
pinned, and runs the drift and degradation monitors on windows cut the
same way as the synthetic mode (reference 300 rows, recent 204). A log
shorter than the windows, or a record that fails the digest audit,
fails the run before any statistic is computed.

## Boundary

Monitoring runs on a schedule owned by the deployment (cron, an
orchestrator, or CI). The library provides the evaluation machinery,
the report formats, the thresholds, and the delivery mechanism — a
webhook sink the deployment points anywhere — but deliberately not a
resident daemon and not vendor integrations: an integration that needs
a bespoke payload wraps the sink in its own adapter.

## Rollout status

1. ✅ The PSI and performance batch jobs ship in
   `src/forecastforge/monitoring/`, network-free and tested against
   synthetic frames (`tests/monitoring/`).
2. ✅ The report rendering carries provenance digests, mirroring the
   benchmark report format.
3. ✅ The `/metrics` endpoint ships with the serving rollout, and the
   alert-threshold configuration ships in `alerts.py`.
4. ✅ The schedule exists and is exercised: `.github/workflows/`
   `monitoring.yml` runs `pipelines/monitoring_report.py` nightly, the
   job is deterministic and alert-clean on unchanged data (its 0.30 PSI
   bound is calibrated against the empirical null, see above), reports
   land as run artifacts, and a threshold breach fails the run — the
   workflow-failure notification is the alert channel.
5. ✅ The served-history mode ships: the serving API can record each
   `POST /v1/forecast` to a JSONL request log (opt-in via
   `FORECASTFORGE_SERVING_REQUEST_LOG`; the default records nothing),
   and the batch job reads it with
   `pipelines.monitoring_report --request-log <path>`. The job rebuilds
   the most recent served history, audits it against the
   `history_sha256` the response pinned (a tampered or truncated log
   fails the audit instead of changing the numbers), and cuts the same
   windows the synthetic mode cuts — the data source is the only thing
   that changes.
6. ✅ Delivery ships: `WebhookSink` routes fired alerts to an HTTP
   webhook ([ADR 0007](adr/0007-route-monitoring-alerts-through-webhooks.md)),
   the batch job takes `--webhook-url` / `--webhook-header` (with the
   `FORECASTFORGE_MONITORING_WEBHOOK` environment fallback), the
   delivery outcome is pinned into `summary.json`, and the sink is
   tested against a real local HTTP server (`tests/monitoring/`).
