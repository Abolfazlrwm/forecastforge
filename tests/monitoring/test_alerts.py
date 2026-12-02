"""Tests for the alert thresholds and rules.

The thresholds are configuration, kept next to the reports they guard
(ADR 0003). Every rule below is exercised with a hand-built report so
the alert emission logic is pinned independently of the monitors.
"""

from __future__ import annotations

import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.alerts import Alert, AlertThresholds, evaluate_alerts
from forecastforge.monitoring.drift import ColumnDrift, DriftReport
from forecastforge.monitoring.performance import PerformanceReport

_PROVENANCE = {
    "label": "window",
    "rows": 10,
    "first": "2025-01-01T00:00:00",
    "last": "2025-01-10T00:00:00",
    "frame_sha256": "0" * 64,
}


def _drift_report(*psis: float) -> DriftReport:
    columns = tuple(
        ColumnDrift(column=f"f{i}", psi=psi, bins=10, threshold=0.25) for i, psi in enumerate(psis)
    )
    return DriftReport(
        run_id="nightly",
        reference=dict(_PROVENANCE),
        recent=dict(_PROVENANCE),
        columns=columns,
        threshold=0.25,
    )


def _performance_report(
    *ratios: float, coverage: dict[str, float] | None = None
) -> PerformanceReport:
    models = tuple(f"m{i}" for i in range(len(ratios)))
    reference_mase = dict.fromkeys(models, 1.0)
    recent_mase = dict(zip(models, ratios, strict=True))
    degradation = dict(zip(models, ratios, strict=True))
    return PerformanceReport(
        run_id="weekly",
        reference=dict(_PROVENANCE),
        recent=dict(_PROVENANCE),
        models=models,
        mase_reference=reference_mase,
        mase_recent=recent_mase,
        degradation=degradation,
        threshold_multiple=1.5,
        coverage=coverage,
    )


def test_thresholds_validate_their_bounds() -> None:
    with pytest.raises(DataValidationError, match="psi_max"):
        AlertThresholds(psi_max=0.0)
    with pytest.raises(DataValidationError, match="mase_degradation_multiple"):
        AlertThresholds(mase_degradation_multiple=-1.0)
    with pytest.raises(DataValidationError, match="interval_coverage_min"):
        AlertThresholds(interval_coverage_min=1.5)
    assert AlertThresholds().psi_max == 0.25
    assert AlertThresholds().mase_degradation_multiple == 1.5


def test_no_reports_produce_no_alerts() -> None:
    assert evaluate_alerts() == ()


def test_drift_alerts_fire_per_column_above_the_bound() -> None:
    report = _drift_report(0.05, 0.31, 0.10)
    alerts = evaluate_alerts(drift=report, thresholds=AlertThresholds(psi_max=0.25))
    assert len(alerts) == 1
    alert = alerts[0]
    assert isinstance(alert, Alert)
    assert alert.monitor == "drift"
    assert alert.subject == "f1"
    assert alert.value == pytest.approx(0.31)
    assert alert.threshold == pytest.approx(0.25)


def test_drift_bound_is_taken_from_the_thresholds() -> None:
    report = _drift_report(0.12)
    assert evaluate_alerts(drift=report, thresholds=AlertThresholds(psi_max=0.25)) == ()
    assert len(evaluate_alerts(drift=report, thresholds=AlertThresholds(psi_max=0.10))) == 1


def test_performance_alerts_fire_per_model_above_the_multiple() -> None:
    report = _performance_report(1.1, 2.0, 1.5)
    alerts = evaluate_alerts(performance=report, thresholds=AlertThresholds())
    assert len(alerts) == 1
    assert alerts[0].monitor == "performance"
    assert alerts[0].subject == "m1"
    # The strict bound: a ratio exactly at 1.5 is not a breach.
    assert evaluate_alerts(performance=_performance_report(1.5)) == ()


def test_coverage_alerts_fire_when_served_intervals_undercover() -> None:
    report = _performance_report(1.0, 1.2, coverage={"m0": 0.91, "m1": 0.6})
    alerts = evaluate_alerts(performance=report, thresholds=AlertThresholds())
    assert len(alerts) == 1
    assert alerts[0].monitor == "coverage"
    assert alerts[0].subject == "m1"


def test_alerts_arrive_in_a_deterministic_order() -> None:
    report_d = _drift_report(0.9, 0.8)
    report_p = _performance_report(3.0, 2.0)
    alerts = evaluate_alerts(drift=report_d, performance=report_p)
    assert [alert.monitor for alert in alerts] == ["drift", "drift", "performance", "performance"]
    assert [alert.subject for alert in alerts] == ["f0", "f1", "m0", "m1"]
