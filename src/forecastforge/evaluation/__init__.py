"""Forecast evaluation: metrics and walk-forward backtesting.

* :mod:`forecastforge.evaluation.metrics` — MAE, RMSE, sMAPE, MASE,
  directional accuracy, and interval coverage, each a pure function.
* :mod:`forecastforge.evaluation.backtest` — the leakage-safe walk-forward
  backtester that produces the tidy prediction frame every report is built
  from.
* :mod:`forecastforge.evaluation.compare` — best-first model ranking by a
  chosen metric and per-horizon-step error tables, built on that frame.
* :mod:`forecastforge.evaluation.conformal` — split-conformal prediction
  intervals calibrated on the backtester's residuals, per horizon step
  (ADR 0008).
* :mod:`forecastforge.evaluation.scoring` — proper scoring rules for the
  intervals and any other probabilistic forecast: pinball loss, the
  interval (Winkler) score, CRPS from a quantile grid, and the two-tail
  coverage breakdown.
"""

from __future__ import annotations

from forecastforge.evaluation.backtest import (
    BacktestConfig,
    BacktestResult,
    Fold,
    WalkForwardBacktester,
)
from forecastforge.evaluation.compare import METRICS, mae_by_step, rank_models
from forecastforge.evaluation.conformal import (
    ConformalCalibrator,
    quantile_index,
    validate_level,
)
from forecastforge.evaluation.metrics import (
    MetricSet,
    directional_accuracy,
    evaluate,
    interval_coverage,
    mae,
    mase,
    mase_scale,
    rmse,
    smape,
)
from forecastforge.evaluation.scoring import (
    CoverageBreakdown,
    IntervalScore,
    coverage_breakdown,
    crps_from_quantiles,
    interval_score,
    pinball_loss,
)

__all__ = [
    "METRICS",
    "BacktestConfig",
    "BacktestResult",
    "ConformalCalibrator",
    "CoverageBreakdown",
    "Fold",
    "IntervalScore",
    "MetricSet",
    "WalkForwardBacktester",
    "coverage_breakdown",
    "crps_from_quantiles",
    "directional_accuracy",
    "evaluate",
    "interval_coverage",
    "interval_score",
    "mae",
    "mae_by_step",
    "mase",
    "mase_scale",
    "pinball_loss",
    "quantile_index",
    "rank_models",
    "rmse",
    "smape",
    "validate_level",
]
