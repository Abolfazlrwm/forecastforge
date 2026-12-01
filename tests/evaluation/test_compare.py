"""Tests for the multi-model comparison reports.

The fixtures are deterministic: a noise-free linear trend means drift
forecasts the continuation exactly while naive falls behind by one slope
step per horizon step, so every ranking and every per-step error has a
hand-computable answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import (
    BacktestConfig,
    BacktestResult,
    WalkForwardBacktester,
)
from forecastforge.evaluation.compare import METRICS, mae_by_step, rank_models
from forecastforge.models import Drift, Naive

_SLOPE = 0.5


def _trend() -> pd.Series:
    """100, 100.5, 101, ... — a perfect trend with no noise."""
    index = pd.date_range("2024-01-01", periods=80, freq="D")
    return pd.Series(100.0 + _SLOPE * np.arange(80, dtype="float64"), index=index)


def _result() -> BacktestResult:
    config = BacktestConfig(horizon=5, initial_train=40, step=10, seasonal_period=5)
    models = {"naive": Naive(horizon=5), "drift": Drift(horizon=5)}
    return WalkForwardBacktester(config).run(_trend(), models)


class TestMaeByStep:
    def test_one_row_per_step_one_column_per_model(self) -> None:
        frame = mae_by_step(_result())
        assert list(frame.index) == [1, 2, 3, 4, 5]
        assert frame.index.name == "horizon"
        assert list(frame.columns) == ["naive", "drift"]

    def test_naive_error_grows_with_the_horizon_on_a_trend(self) -> None:
        frame = mae_by_step(_result())
        # The naive forecast repeats the last training value, so on a
        # 0.5-per-day trend its step-h error is exactly 0.5 * h.
        assert frame["naive"].round(10).tolist() == [0.5, 1.0, 1.5, 2.0, 2.5]

    def test_drift_holds_the_trend_at_every_step(self) -> None:
        frame = mae_by_step(_result())
        assert (frame["drift"] < 1e-8).all()


class TestRankModels:
    def test_drift_ranks_first_by_mae_on_a_trend(self) -> None:
        ranked = rank_models(_result(), metric="mae")
        assert ranked.index[0] == "drift"
        assert ranked.index[-1] == "naive"

    def test_directional_accuracy_ranks_descending(self) -> None:
        ranked = rank_models(_result(), metric="directional_accuracy")
        assert ranked["directional_accuracy"].is_monotonic_decreasing

    def test_summary_rows_are_complete(self) -> None:
        ranked = rank_models(_result(), metric="mae")
        assert list(ranked.columns) == [
            "mae",
            "rmse",
            "smape",
            "mase",
            "directional_accuracy",
        ]

    def test_unknown_metric_is_rejected(self) -> None:
        with pytest.raises(DataValidationError, match="unknown metric"):
            rank_models(_result(), metric="r2")

    def test_metrics_constant_covers_the_rankable_set(self) -> None:
        assert METRICS == (
            "mae",
            "rmse",
            "smape",
            "mase",
            "directional_accuracy",
        )


class TestEmptyResult:
    def _empty(self) -> BacktestResult:
        return BacktestResult(
            predictions=pd.DataFrame(),
            fold_scales=pd.Series(dtype="float64"),
            config=BacktestConfig(),
        )

    def test_mae_by_step_rejects_an_empty_result(self) -> None:
        with pytest.raises(DataValidationError, match="no predictions"):
            mae_by_step(self._empty())

    def test_rank_models_rejects_an_empty_result(self) -> None:
        with pytest.raises(DataValidationError, match="no predictions"):
            rank_models(self._empty())
