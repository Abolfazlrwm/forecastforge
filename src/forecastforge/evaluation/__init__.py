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

__all__ = [
    "METRICS",
    "BacktestConfig",
    "BacktestResult",
    "ConformalCalibrator",
    "Fold",
    "MetricSet",
    "WalkForwardBacktester",
    "directional_accuracy",
    "evaluate",
    "interval_coverage",
    "mae",
    "mae_by_step",
    "mase",
    "mase_scale",
    "quantile_index",
    "rank_models",
    "rmse",
    "smape",
    "validate_level",
]
