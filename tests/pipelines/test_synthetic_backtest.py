"""Tests for the end-to-end synthetic backtest pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation import BacktestResult
from forecastforge.models import Drift, MovingAverage, SeasonalNaive
from forecastforge.pipelines import PipelineConfig, PipelineResult, build_models, run


class TestBuildModels:
    def test_builds_every_baseline_at_the_requested_horizon(self) -> None:
        models = build_models(
            ("naive", "seasonal_naive", "moving_average", "drift"),
            horizon=3,
            seasonal_period=5,
            moving_average_window=10,
            drift_window=30,
        )
        assert list(models) == ["naive", "seasonal_naive", "moving_average", "drift"]
        for model in models.values():
            assert model.horizon == 3
        assert isinstance(models["seasonal_naive"], SeasonalNaive)
        assert models["seasonal_naive"].season == 5
        assert isinstance(models["moving_average"], MovingAverage)
        assert models["moving_average"].window == 10
        assert isinstance(models["drift"], Drift)
        assert models["drift"].window == 30

    def test_duplicates_are_dropped_in_request_order(self) -> None:
        models = build_models(("drift", "naive", "drift"), horizon=1)
        assert list(models) == ["drift", "naive"]

    def test_unknown_name_lists_the_available_models(self) -> None:
        with pytest.raises(DataValidationError, match="unknown model name 'arima'"):
            build_models(("naive", "arima"), horizon=1)

    def test_optional_models_are_not_available_in_the_pipeline(self) -> None:
        with pytest.raises(DataValidationError, match="ets"):
            build_models(("ets",), horizon=1)


class TestRun:
    def _small_config(self) -> PipelineConfig:
        return PipelineConfig(
            seed=7,
            length=160,
            initial_train=80,
            step=10,
            horizon=2,
            models=("naive", "drift"),
        )

    def test_run_returns_a_complete_result(self) -> None:
        outcome = run(self._small_config())
        assert isinstance(outcome, PipelineResult)
        assert isinstance(outcome.result, BacktestResult)
        assert outcome.result.models == ("naive", "drift")
        assert len(outcome.series) == 160
        assert outcome.series.metadata.symbol == "SPY"
        assert len(outcome.result.folds) == 8

    def test_summary_is_deterministic_for_a_fixed_seed(self) -> None:
        first = run(self._small_config()).result.summary()
        second = run(self._small_config()).result.summary()
        pd.testing.assert_frame_equal(first, second)

    def test_explicit_config_is_reflected_in_the_result(self) -> None:
        config = PipelineConfig(symbol="TEST", seed=1, length=150, initial_train=60, step=15)
        outcome = run(config)
        assert outcome.config is config
        assert outcome.series.metadata.symbol == "TEST"

    def test_rolling_window_pipeline(self) -> None:
        config = PipelineConfig(
            seed=3,
            length=180,
            initial_train=90,
            step=30,
            window=60,
            models=("moving_average",),
            moving_average_window=15,
        )
        outcome = run(config)
        assert outcome.result.models == ("moving_average",)
        assert len(outcome.result.folds) == 3

    def test_single_model_config(self) -> None:
        config = PipelineConfig(seed=2, length=120, initial_train=60, step=20, models=("naive",))
        outcome = run(config)
        assert outcome.result.models == ("naive",)

    def test_no_fitting_fold_is_rejected(self) -> None:
        config = PipelineConfig(seed=1, length=50, initial_train=80)
        with pytest.raises(DataValidationError, match="no fold fits"):
            run(config)

    def test_default_config_uses_the_documented_defaults(self) -> None:
        config = PipelineConfig()
        assert config.symbol == "SPY"
        assert config.seed == 42
        assert config.models == ("naive", "drift")

    def test_pydantic_rejects_an_empty_model_list(self) -> None:
        with pytest.raises(ValueError, match="models"):
            PipelineConfig(models=())

    def test_pydantic_rejects_non_positive_length(self) -> None:
        with pytest.raises(ValueError, match="length"):
            PipelineConfig(length=0)
