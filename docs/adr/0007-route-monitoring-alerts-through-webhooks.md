# 0007. Route monitoring alerts through a webhook sink the deployment points anywhere

## Status

Accepted (roadmap phase 8's last open item — alert delivery; implemented
in v0.12.0 — see `src/forecastforge/monitoring/routing.py` and
[docs/monitoring.md](../monitoring.md). The monitoring boundary is now
closed.)

## Context

ADR 0003 closed with one documented item: "alert routing beyond GitHub's
notifications stays with the operator." The library ships the thresholds
and the reports; `evaluate_alerts` turns a report into `Alert` objects;
and the scheduled job's exit code is the alert channel. The question
this ADR answers is **how much of delivery belongs in the library?**

Three positions present themselves:

1. **Stay out entirely** (the ADR 0003 position). The operator wires
   every notification themselves — but every deployment wires the same
   shape: POST the alerts somewhere, retry briefly, record the outcome.
   Shipping rules but not routing leaves the last mile as copy-paste
   boilerplate in every deployment that is not CI.
2. **Adopt integrations** (Slack SDK, SMTP, PagerDuty). Every integration
   drags a dependency tree the library does not carry for a single
   endpoint, hard-codes a vendor's payload format into a library whose
   reports are vendor-neutral, and multiplies the audit surface.
3. **One generic webhook sink.** A single POST-to-a-URL delivery path,
   stdlib-only, carrying the alerts' JSON exactly as the batch report
   records it. Slack, Discord, an internal gateway, and every pager
   accept a webhook; the vendor-specific shape is the sink's concern,
   configured by the deployment's URL and headers.

A second question: what does delivery failure mean? The batch job found
the alerts — its exit code already encodes that. A sink that is down
must not crash the job, and must not be silent either.

## Decision

Alert delivery ships as **one generic webhook sink** in
`forecastforge.monitoring.routing`, with no new dependency:

- **`WebhookSink(url, headers, timeout_seconds, attempts)`** POSTs the
  alerts' JSON to the configured endpoint. The payload mirrors the
  batch report's `alerts` block — `monitor`, `subject`, `message`,
  `value`, `threshold`, in the reports' deterministic order — plus the
  package version and a send timestamp, so a sink operator sees one
  format regardless of which monitor fired. Extra headers carry the
  sink's own requirements (`Authorization: Bearer …`, signing secrets);
  credentials stay in the deployment's configuration, never in the
  repository.
- **Delivery never raises.** The outcome comes back as a
  `WebhookDelivery` — `delivered`, `status_code`, `attempts`, `detail`,
  `alert_count` — that the caller records, echoes, and pins into the
  batch report's summary. A sink that is down is the deployment's
  breakage to see in the report, not a crash in the job that found the
  alerts.
- **Retries are bounded and short.** The default is two attempts with a
  one-second pause; the batch cadence (nightly, or a CI schedule) is
  the real retry loop, and the next run re-evaluates the same
  thresholds anyway. No exponential backoff ladder — the job's schedule
  owns long-horizon retry.
- **Empty alert lists POST nothing.** An all-clear run delivers no
  payload, so a sink operator sees real breaches only and the outcome
  record says "no alerts to deliver" rather than a false delivery.
- **The batch job grows the flags.** `pipelines/monitoring_report.py`
  takes `--webhook-url` (overriding the
  `FORECASTFORGE_MONITORING_WEBHOOK` environment variable) and
  repeatable `--webhook-header NAME: VALUE`; the delivery outcome is
  echoed on stdout, pinned into `summary.json`, and the exit code
  still reflects the alerts, not the delivery — the alert channel and
  the delivery channel stay separable.
- **CI is unchanged.** The scheduled workflow's failure notification
  remains the alert channel for this repository's own job; the sink is
  what a deployment wires when its alert channel is not CI.

## Consequences

- The monitoring boundary closes: PSI drift, degradation re-scoring,
  pinned reports, alert thresholds, served-history audits, and now
  delivery — the whole ADR 0003 design is implemented in the library.
- The library still ships no pager: the sink is a mechanism, the
  routing decision (which URL, which secret, which escalation policy)
  is the deployment's, expressed entirely in configuration.
- Zero new dependencies: the core install keeps running the whole
  monitoring stack — the CI claim about the dependency-free core
  survives, and the sink rides the same stdlib surface the digest
  discipline rides.
- Delivery outcomes are auditable artifacts: a summary.json carries
  what fired, what was delivered, to which URL, and how many attempts
  it took — the same pinned-record discipline the reports use.
- Vendor-specific payload shapes stay out: an integration that needs a
  bespoke body wraps the sink in its own adapter, outside the library.

## References

- [ADR 0003](0003-monitor-via-batch-evaluation.md) — the thresholds,
  reports, and the "delivery stays with the operator" boundary this
  ADR closes.
- [docs/monitoring.md](../monitoring.md) — the sink's configuration,
  the payload shape, and the batch job's flags.
- The scheduled job that wires reports to the sink:
  `pipelines/monitoring_report.py` in the repository root.
