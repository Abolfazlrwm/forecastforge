"""Tests for the performance monitor.

The contract (ADR 0003): the monitor scores with the walk-forward
backtester's own fold layout and reads MASE off its summary — the
audited code paths — then reports the recent-to-reference degradation
ratio. These tests verify the wiring against the backtester's direct
output, not a reimplemented MASE.

A note on the fixtures: MASE is self-normalizing (the scale follows the
training window), so a shock that simply scales or shifts the whole
window raises every model's scale along with its error and the ratio
barely moves. The "degraded" fixture therefore embeds a volatility
regime change *inside* the scored window — the folds whose training
predates the shock carry a low scale and the post-shock folds produce
large errors, which is exactly the pattern the degradation bound is
meant to catch.
"""

from __future__ import annotations

import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.benchmark import BenchmarkConfig, build_models
from forecastforge.monitoring.performance import PerformanceMonitor
from forecastforge.monitoring.provenance import frame_digest

_FOLD_CONFIG = BacktestConfig(initial_train=120, horizon=5, step=10)


def _benchmark_models() -> dict:
    """The models the benchmarks build, minus the feature-requiring one.

    The performance monitor scores univariate served histories, so the
    LightGBM entry (which demands an exogenous frame) is excluded — the
    monitor enforces this boundary with its own error, tested below.
    """
    models = build_models(BenchmarkConfig(seeds=(3,), length=600, horizon=5, season=5))
    return {name: model for name, model in models.items() if not model.requires_features}


def _monitor(reference: pd.Series, *, threshold_multiple: float = 1.2) -> PerformanceMonitor:
    return PerformanceMonitor(
        reference,
        _benchmark_models(),
        _FOLD_CONFIG,
        threshold_multiple=threshold_multiple,
    )


def _volatility_regime_change(synthetic_close: pd.Series) -> pd.Series:
    """A calm first half followed by an eightfold-volatility second half."""
    calm = synthetic_close.iloc[320:420]
    shocked = synthetic_close.iloc[420:520]
    return pd.concat([calm, shocked.diff().fillna(0) * 8 + shocked])


@pytest.fixture
def reference_series(synthetic_close: pd.Series) -> pd.Series:
    """A 320-row slice of the shared synthetic series: the reference window."""
    return synthetic_close.iloc[:320]


@pytest.fixture
def recent_series(synthetic_close: pd.Series) -> pd.Series:
    """A window with a volatility regime change inside it."""
    return _volatility_regime_change(synthetic_close)


@pytest.fixture
def fresh_series(synthetic_close: pd.Series) -> pd.Series:
    """The calm window right after the reference, from the same generator."""
    return synthetic_close.iloc[400:600]


def test_reference_window_is_scored_on_construction(reference_series: pd.Series) -> None:
    monitor = _monitor(reference_series)
    assert set(monitor.reference_provenance) >= {"rows", "first", "last", "frame_sha256"}
    assert monitor.reference_provenance["rows"] == len(reference_series)
    # Every reference MASE is a positive number the ratios are defined against.
    assert all(score > 0 for score in monitor._reference_scores.values())


def test_score_reports_the_audited_backtester_mase(
    reference_series: pd.Series, recent_series: pd.Series
) -> None:
    monitor = _monitor(reference_series)
    report = monitor.score(recent_series, run_id="weekly-1")
    # Cross-check the recent MASE against a direct backtester run on the
    # same window — the monitor must not diverge from the audited path.
    direct = WalkForwardBacktester(_FOLD_CONFIG).run(recent_series, _benchmark_models())
    for name in report.models:
        assert report.mase_recent[name] == pytest.approx(float(direct.summary().loc[name, "mase"]))


def test_regime_change_produces_degradation_verdict(
    reference_series: pd.Series, recent_series: pd.Series
) -> None:
    monitor = _monitor(reference_series)
    report = monitor.score(recent_series, run_id="weekly-2")
    assert report.degraded
    # The dependency-free baselines carry the verdict: their degradation
    # is driven by the shock's noise structure, not by the statsmodels
    # version, so the two are asserted everywhere. How many of the
    # optional models also breach the bound varies with their library
    # versions and is deliberately not pinned.
    for name in ("naive", "drift"):
        assert report.degradation[name] > report.threshold_multiple


def test_stable_window_stays_healthy(reference_series: pd.Series, fresh_series: pd.Series) -> None:
    monitor = _monitor(reference_series, threshold_multiple=1.5)
    report = monitor.score(fresh_series, run_id="weekly-3")
    assert not report.degraded


def test_report_pins_the_recent_window_by_digest(
    reference_series: pd.Series, recent_series: pd.Series
) -> None:
    monitor = _monitor(reference_series)
    report = monitor.score(recent_series, run_id="weekly-4")
    pinned = frame_digest(recent_series.rename("value").to_frame())
    assert report.recent["frame_sha256"] == pinned


def test_markdown_render_shows_the_degradation_table(
    reference_series: pd.Series, recent_series: pd.Series
) -> None:
    monitor = _monitor(reference_series)
    text = monitor.score(recent_series, run_id="weekly-5").to_markdown()
    assert "`weekly-5`" in text
    assert "| model | MASE (reference) | MASE (recent) | degradation | verdict |" in text
    assert "degraded" in text


def test_monitor_rejects_invalid_configuration(reference_series: pd.Series) -> None:
    models = _benchmark_models()
    with pytest.raises(DataValidationError, match="empty"):
        PerformanceMonitor(reference_series, {}, _FOLD_CONFIG)
    with pytest.raises(DataValidationError, match="threshold_multiple"):
        PerformanceMonitor(reference_series, models, _FOLD_CONFIG, threshold_multiple=0.0)


def test_monitor_rejects_feature_requiring_models(reference_series: pd.Series) -> None:
    """Feature-requiring models cannot be scored on a univariate history."""
    from forecastforge.models.baselines import Naive

    class _FeatureHungry(Naive):
        """A baseline that declares the exogenous requirement.

        The main CI job installs dev only, so the catalog's LightGBM
        entry may be absent there; a local subclass pins the boundary
        deterministically in every environment.
        """

        requires_features = True

    models = dict(_benchmark_models())
    models["feature_hungry"] = _FeatureHungry(horizon=_FOLD_CONFIG.horizon)
    with pytest.raises(DataValidationError, match="feature-requiring"):
        PerformanceMonitor(reference_series, models, _FOLD_CONFIG)
