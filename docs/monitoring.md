# Monitoring

!!! info "Status"

    **Designed — not yet implemented.** The architecture decision is
    recorded in [ADR 0003](adr/0003-monitor-via-batch-evaluation.md);
    this page is the implementation plan that ADR commits the
    monitoring layer to. `src/forecastforge/monitoring/` is reserved
    for it.

## What will be built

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
the exact frames the statistics were computed on. A rerun that sees
revised history produces a changed digest instead of silently
different numbers.

The drift job computes the population stability index in plain
NumPy/pandas against a reference window pinned at creation time; the
performance job reuses the walk-forward layout, so a degradation claim
is reproducible with the audited fold machinery rather than a side
implementation.

## Alerts

Alerts are thresholds on the batch report outputs, kept next to the
reports they guard:

- MASE degradation beyond a documented multiple of the reference
  window's spread,
- PSI above its documented bound,
- interval-coverage shortfall where intervals are served.

Alert delivery uses the deployment's existing notification path; the
library ships the rules and the reports, not a pager.

## Logging

The structured configuration in `configs/logging.yaml` gains
request-scoped correlation IDs once the serving layer exists
([ADR 0002](adr/0002-serve-through-stateless-http.md)); aggregation
and retention belong to the deployment, not the library.

## Boundary

Monitoring runs on a schedule owned by the deployment (cron, an
orchestrator, or CI). The library provides the evaluation machinery,
the report formats, and the thresholds — deliberately not a resident
daemon.

## Rollout checklist

1. Implement the PSI and performance batch jobs in
   `src/forecastforge/monitoring/`, network-free and tested against
   synthetic frames.
2. Ship the report rendering with provenance digests, mirroring the
   benchmark report format.
3. Wire the `/metrics` endpoint into the serving rollout and add the
   alert-threshold configuration.
