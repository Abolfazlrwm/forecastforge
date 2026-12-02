"""Alert thresholds and the rules that turn monitoring reports into alerts.

ADR 0003: alerting is thresholds on the batch report outputs, kept next to
the reports they guard. The library ships the rules and the reports — not
a pager; delivery belongs to the deployment's notification path. A
threshold breach becomes an :class:`Alert`, a plain data object the
scheduler can forward wherever it wants.
"""

from __future__ import annotations

from dataclasses import dataclass

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.drift import DriftReport
from forecastforge.monitoring.performance import PerformanceReport

__all__ = ["Alert", "AlertThresholds", "evaluate_alerts"]


@dataclass(frozen=True, slots=True)
class AlertThresholds:
    """The bounds the monitoring alerts are taken against.

    The defaults mirror the conventional readings documented in the
    monitoring docs: PSI above 0.25 is a significant shift, a MASE beyond
    1.5x the reference window is a degradation worth paging on, and served
    intervals are expected to cover at least their nominal level with a
    little slack.

    Raises:
        DataValidationError: If any bound is out of range.
    """

    psi_max: float = 0.25
    mase_degradation_multiple: float = 1.5
    interval_coverage_min: float = 0.8

    def __post_init__(self) -> None:
        if self.psi_max <= 0:
            raise DataValidationError(f"psi_max must be positive, got {self.psi_max}")
        if self.mase_degradation_multiple <= 0:
            raise DataValidationError(
                f"mase_degradation_multiple must be positive, got {self.mase_degradation_multiple}"
            )
        if not 0 < self.interval_coverage_min <= 1:
            raise DataValidationError(
                f"interval_coverage_min must be in (0, 1], got {self.interval_coverage_min}"
            )


@dataclass(frozen=True, slots=True)
class Alert:
    """One threshold breach, ready for a scheduler to deliver.

    Attributes:
        monitor: Which monitor raised it: ``"drift"``, ``"performance"``,
            or ``"coverage"``.
        subject: The column or model the breach is about.
        message: A one-line, human-readable description.
        value: The observed statistic.
        threshold: The bound it breached.
    """

    monitor: str
    subject: str
    message: str
    value: float
    threshold: float


def evaluate_alerts(
    *,
    drift: DriftReport | None = None,
    performance: PerformanceReport | None = None,
    thresholds: AlertThresholds | None = None,
) -> tuple[Alert, ...]:
    """Turn monitoring reports into alerts by applying the thresholds.

    Args:
        drift: A drift report from :class:`~forecastforge.monitoring.drift.DriftMonitor`,
            or ``None`` to skip the drift rules.
        performance: A performance report from
            :class:`~forecastforge.monitoring.performance.PerformanceMonitor`,
            or ``None`` to skip the performance and coverage rules.
        thresholds: The bounds to apply; ``None`` uses the defaults.

    Returns:
        The alerts in a deterministic order: drift alerts in the column
        order of the report, performance alerts in the model order, then
        coverage alerts.
    """
    bounds = thresholds if thresholds is not None else AlertThresholds()
    alerts: list[Alert] = []

    if drift is not None:
        alerts.extend(
            Alert(
                monitor="drift",
                subject=entry.column,
                message=(
                    f"feature '{entry.column}' drifted: PSI {entry.psi:.4f} "
                    f"exceeds the bound {bounds.psi_max}"
                ),
                value=entry.psi,
                threshold=bounds.psi_max,
            )
            for entry in drift.columns
            if entry.psi > bounds.psi_max
        )

    if performance is not None:
        for name in performance.models:
            ratio = performance.degradation[name]
            if ratio > bounds.mase_degradation_multiple:
                alerts.append(
                    Alert(
                        monitor="performance",
                        subject=name,
                        message=(
                            f"model '{name}' degraded: MASE ratio x{ratio:.3f} "
                            f"exceeds x{bounds.mase_degradation_multiple}"
                        ),
                        value=ratio,
                        threshold=bounds.mase_degradation_multiple,
                    )
                )
        coverage = performance.coverage
        if coverage is not None:
            alerts.extend(
                Alert(
                    monitor="coverage",
                    subject=name,
                    message=(
                        f"model '{name}' covers {coverage[name]:.1%} of outcomes, "
                        f"below the minimum {bounds.interval_coverage_min:.1%}"
                    ),
                    value=coverage[name],
                    threshold=bounds.interval_coverage_min,
                )
                for name in performance.models
                if name in coverage and coverage[name] < bounds.interval_coverage_min
            )

    return tuple(alerts)
