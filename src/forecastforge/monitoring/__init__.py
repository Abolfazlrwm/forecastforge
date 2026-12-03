"""Monitoring: scheduled batch evaluation with pinned, reproducible reports.

Implemented per :doc:`ADR 0003 </adr/0003-monitor-via-batch-evaluation>`:
the numbers monitoring shows are computed by the same audited code paths
the evaluation stack uses — the population stability index for data
drift (in plain NumPy, no detector dependency) and the walk-forward
backtester plus :mod:`forecastforge.evaluation.metrics` for forecast
performance. Every report pins its inputs by SHA-256, so a rerun that
sees revised history produces a changed digest instead of silently
different numbers.

Components:

* :mod:`forecastforge.monitoring.psi` — the population stability index.
* :mod:`forecastforge.monitoring.drift` — the drift monitor and report.
* :mod:`forecastforge.monitoring.performance` — the degradation monitor
  and report, scoring with the backtester's own fold layout.
* :mod:`forecastforge.monitoring.alerts` — thresholds and the alert
  rules the deployment's scheduler applies to the reports.
* :mod:`forecastforge.monitoring.routing` — the webhook sink that
  routes fired alerts to an HTTP endpoint (ADR 0007); delivery never
  raises, the outcome comes back as a reportable record.

Monitoring runs on a schedule owned by the deployment (cron, an
orchestrator, or CI). The library provides the machinery, the report
formats, and the thresholds — deliberately not a resident daemon.
"""

from __future__ import annotations

from forecastforge.monitoring.alerts import Alert, AlertThresholds, evaluate_alerts
from forecastforge.monitoring.drift import ColumnDrift, DriftMonitor, DriftReport
from forecastforge.monitoring.performance import PerformanceMonitor, PerformanceReport
from forecastforge.monitoring.provenance import frame_digest, window_provenance
from forecastforge.monitoring.psi import population_stability_index
from forecastforge.monitoring.routing import WebhookDelivery, WebhookSink

__all__ = [
    "Alert",
    "AlertThresholds",
    "ColumnDrift",
    "DriftMonitor",
    "DriftReport",
    "PerformanceMonitor",
    "PerformanceReport",
    "WebhookDelivery",
    "WebhookSink",
    "evaluate_alerts",
    "frame_digest",
    "population_stability_index",
    "window_provenance",
]
