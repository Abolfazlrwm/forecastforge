# 0003. Monitor the serving layer with scheduled batch evaluation, not an always-on agent

## Status

Accepted (roadmap phase 8; the batch machinery is implemented in v0.8.0 —
see `src/forecastforge/monitoring/` and [docs/monitoring.md](../monitoring.md);
scheduling and alert delivery remain the deployment's side of the boundary)

## Context

Once forecasts are served (ADR 0002, phase 6), three things have to be
watched: whether the service is healthy, whether the data the service
receives still looks like the data the models were evaluated on, and
whether the forecasts themselves remain any good as ground truth
arrives. The `docs/monitoring.md` skeleton also names logging and
alerting.

ForecastForge's distinguishing asset is an audited evaluation stack:
metrics computed against hand-computed values, a backtester whose fold
boundaries are tested, and benchmark reports that pin their inputs by
digest. Monitoring that invented its own accuracy or drift
computations would create a second, unaudited way to score the same
models — exactly the kind of silent divergence the project elsewhere
refuses (the synthetic and market benchmarks share one `build_models`
for this reason).

The library also has no always-on infrastructure today. Its CI is
stateless, its reports are batch artifacts, and its deployment story
(phase 7) is a container around a stateless API.

Three approaches were considered:

1. **Batch evaluation jobs** on a schedule (cron or any external
   scheduler): reuse `forecastforge.evaluation` metrics and the
   backtester on rolling windows, compute drift statistics over
   feature columns, emit reports with the same provenance-digest
   discipline as the benchmark reports.
2. **An always-on in-process monitoring daemon** with streaming drift
   detectors and online state. Requires new dependency classes,
   long-lived mutable state, and a deployment shape the project does
   not otherwise have.
3. **A third-party APM/observability stack** as the primary
   mechanism. Vendor lock-in and a heavy operational footprint for a
   library that owns no infrastructure.

## Decision

Monitoring will be **scheduled batch evaluation that reuses the
existing, audited evaluation stack**, plus **standard pull-based
system metrics from the serving process**:

- **System health**: the serving application exposes the uvicorn
  access logs and a Prometheus-format `/metrics` endpoint (pull
  model). No custom agent, no push infrastructure.
- **Data drift**: a scheduled job compares the feature columns of the
  recent window against a pinned reference window using the
  population stability index (PSI), computed in plain NumPy/pandas —
  no new detector dependency — and emits a report that pins both
  windows by the same SHA-256 digest discipline the market benchmark
  uses.
- **Forecast performance**: as realized outcomes accumulate, a
  scheduled job re-scores served histories with
  `forecastforge.evaluation.metrics` on the same fold layout the
  backtester uses, so a degradation claim is reproducible with the
  audited code paths, not a side implementation.
- **Logging**: the structured logging configuration in
  `configs/logging.yaml` is extended with correlation IDs
  (request-scoped) and aggregation is left to the deployment.
- **Alerting**: thresholds on the batch report outputs (MASE
  degradation versus the reference window, PSI above a documented
  bound, interval-coverage shortfall) produce alerts through the
  deployment's existing notification path. The thresholds live in
  configuration next to the reports they guard.

## Consequences

**Positive:**

- One set of metric code paths serves both the benchmark reports and
  production monitoring, so "the number the monitor shows" and "the
  number the backtester computes" cannot silently diverge.
- Deterministic, reproducible monitoring artifacts: every drift or
  performance report pins its inputs by digest, matching the honesty
  discipline the project already applies to benchmarks.
- No always-on state, no new runtime dependency class, and a
  monitoring footprint a single container deployment can carry.

**Negative / trade-offs:**

- Monitoring granularity is the batch cadence, not real time: a drift
  event is detected on the next scheduled run, not the moment it
  starts. The interval is a configuration knob, and the system-health
  metrics from the serving process remain continuously pullable.
- The library gains no monitoring "runtime" of its own; scheduling
  lives outside it (cron, an orchestrator, or CI). This is a
  deliberate boundary: ForecastForge ships the evaluation machinery
  and report formats, not a scheduler.
- PSI on feature columns detects distribution shift, not arbitrary
  data-quality failures; the `TimeSeries` validation contract remains
  the first line of defense for structural issues.

**Implemented (v0.8.0).** `src/forecastforge/monitoring/` carries the batch
machinery: `psi.py` (the population stability index in plain NumPy),
`provenance.py` (the digest discipline shared with the benchmarks),
`drift.py` (the drift monitor and its pinned report), `performance.py`
(degradation scoring through the audited backtester), and `alerts.py`
(the threshold configuration and rules). The `/metrics` endpoint ships
with the serving app (ADR 0002); scheduling and alert delivery remain the
deployment's side of the boundary, and `docs/monitoring.md` documents the
shipped surface against this decision.
