# forecastforge.monitoring

Scheduled batch evaluation with pinned, reproducible reports (ADR 0003):
the population stability index for data drift, degradation re-scoring
through the audited walk-forward backtester, and the threshold rules that
turn the reports into alerts. Every report pins its inputs by the same
SHA-256 digest discipline the benchmarks use.

Scheduling lives with the deployment (cron, an orchestrator, or CI); the
library ships the machinery, the report formats, and the thresholds —
deliberately not a resident daemon. See [docs/monitoring.md](../monitoring.md)
for the monitors, the report formats, and the noise-floor guidance.

Alert delivery (ADR 0007): the webhook sink and its outcome record.

::: forecastforge.monitoring.routing

::: forecastforge.monitoring
