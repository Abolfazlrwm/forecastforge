"""End-to-end orchestration: synthetic data in, backtest report out.

The first pipeline wires the three implemented stages together in one
reproducible call: generate a validated series from a seed, run the
walk-forward backtester over it with a chosen set of baselines, and return
both. Everything downstream of the seed is deterministic, so two runs with
the same configuration produce the same table.

This is deliberately narrow. Feature engineering and the optional
statistical models are not wired in yet; the pipeline exists so that the
CLI has a single command that exercises the full implemented path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from forecastforge.core.errors import DataValidationError
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation import BacktestConfig, BacktestResult, WalkForwardBacktester
from forecastforge.models import Drift, Forecaster, MovingAverage, Naive, SeasonalNaive
from forecastforge.schemas import TimeSeries

__all__ = ["PipelineConfig", "PipelineResult", "build_models", "run"]

# Baseline names are handled by build_models below. The optional statsmodels
# and LightGBM forecasters stay out of the pipeline: they pull heavyweight
# dependencies into a path whose point is to run anywhere, and the benchmark
# module already covers them.


class PipelineConfig(BaseModel):
    """A reproducible synthetic backtest, from seed to metrics table.

    Args:
        symbol: Identifier recorded in the series metadata.
        seed: Generator seed; the whole run is a function of this value.
        length: Number of periods to generate.
        horizon: Rows forecast from each fold origin.
        initial_train: Rows available before the first forecast origin.
        step: Rows between consecutive forecast origins.
        gap: Embargoed rows between each training window and its origin.
        window: Rolling training-window length; ``None`` means expanding.
        seasonal_period: Season lag for the seasonal-naive model and the
            MASE scale.
        models: Baseline names to run; see ``build_models`` for the accepted
            names.
        moving_average_window: Trailing window for the moving-average model.
        drift_window: Trailing window for the drift model.
    """

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(default="SPY", min_length=1)
    seed: int = Field(default=42, ge=0)
    length: int = Field(default=504, gt=0)
    horizon: int = Field(default=1, gt=0)
    initial_train: int = Field(default=252, gt=0)
    step: int = Field(default=1, gt=0)
    gap: int = Field(default=0, ge=0)
    window: int | None = Field(default=None, gt=0)
    seasonal_period: int = Field(default=5, gt=0)
    models: tuple[str, ...] = Field(default=("naive", "drift"), min_length=1)
    moving_average_window: int = Field(default=20, gt=0)
    drift_window: int = Field(default=60, gt=0)


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Everything produced by one pipeline run.

    Attributes:
        config: The configuration that produced the run.
        series: The generated, validated series.
        result: The walk-forward backtest outcome.
    """

    config: PipelineConfig
    series: TimeSeries
    result: BacktestResult


def build_models(
    names: list[str] | tuple[str, ...],
    horizon: int,
    *,
    seasonal_period: int = 5,
    moving_average_window: int = 20,
    drift_window: int = 60,
) -> dict[str, Forecaster]:
    """Construct the named baselines at a shared horizon.

    Every model must be built with the horizon the backtester will use, so
    construction is centralised here: the callers cannot accidentally pair a
    ``horizon=1`` model with a ``horizon=5`` backtest.

    Args:
        names: Model names. Accepted: ``naive``, ``seasonal_naive``,
            ``moving_average``, ``drift``. Duplicates are dropped.
        horizon: Forecast horizon each model is constructed with.
        seasonal_period: Season length for ``seasonal_naive``.
        moving_average_window: Trailing window for ``moving_average``.
        drift_window: Trailing window for ``drift``.

    Returns:
        A mapping from model name to an unfitted forecaster, in request
        order.

    Raises:
        DataValidationError: If a name is unknown.
    """
    known: dict[str, Callable[[], Forecaster]] = {
        "naive": lambda: Naive(horizon=horizon),
        "seasonal_naive": lambda: SeasonalNaive(season=seasonal_period, horizon=horizon),
        "moving_average": lambda: MovingAverage(window=moving_average_window, horizon=horizon),
        "drift": lambda: Drift(window=drift_window, horizon=horizon),
    }
    models: dict[str, Forecaster] = {}
    for name in dict.fromkeys(names):
        factory = known.get(name)
        if factory is None:
            raise DataValidationError(
                f"unknown model name {name!r}; available models: {', '.join(sorted(known))}"
            )
        models[name] = factory()
    return models


def run(config: PipelineConfig | None = None) -> PipelineResult:
    """Generate a series from the config's seed and backtest the models on it.

    Args:
        config: The pipeline configuration; defaults to
            :class:`PipelineConfig`'s own defaults.

    Returns:
        A :class:`PipelineResult` bundling the config, the generated series,
        and the backtest outcome.

    Raises:
        DataValidationError: If the backtester's configuration is invalid or
            no fold fits in the generated series.
    """
    config = config or PipelineConfig()
    models = build_models(
        config.models,
        config.horizon,
        seasonal_period=config.seasonal_period,
        moving_average_window=config.moving_average_window,
        drift_window=config.drift_window,
    )
    source = SyntheticSource(config=SyntheticConfig(seed=config.seed, length=config.length))
    series = source.fetch(symbol=config.symbol)
    backtester = WalkForwardBacktester(
        BacktestConfig(
            horizon=config.horizon,
            initial_train=config.initial_train,
            step=config.step,
            gap=config.gap,
            window=config.window,
            seasonal_period=config.seasonal_period,
        )
    )
    result = backtester.run(series.target_series, models)
    return PipelineResult(config=config, series=series, result=result)
