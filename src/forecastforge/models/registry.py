"""The shared model catalog.

One factory mapping for every :class:`~forecastforge.models.base.Forecaster`
the package ships, keyed by the identifier used in reports, the CLI, the
serving API, and the monitoring jobs. ADR 0003 commits monitoring to
reusing "the same ``build_models``" as the benchmarks, and ADR 0002
commits the serving API to serving exactly the models the library can
evaluate — so the catalog lives here, in one place, and every consumer
constructs models from it.

The optional models (ETS, ARIMA, LightGBM) are *listed* regardless of
whether their dependency is installed; constructing one without its extra
raises :class:`~forecastforge.core.errors.MissingOptionalDependencyError`
naming the extra. Consumers decide how to react: the benchmark skips the
unavailable ones, the serving API maps the error to HTTP 503, and the
monitoring jobs surface it to the scheduler.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from forecastforge.models.base import Forecaster
from forecastforge.models.baselines import Drift, MovingAverage, Naive, SeasonalNaive
from forecastforge.models.gbm import LightGBMForecaster
from forecastforge.models.statistical import ARIMAForecaster, ETSForecaster

__all__ = ["ModelSpec", "model_catalog"]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """How to construct one model, and what the caller must provide for it.

    Args:
        name: The stable identifier used in reports, the CLI, and the API.
        build: The model class; called with the merged parameter mapping
            (defaults, caller overrides, and ``horizon``).
        default_params: Parameters the benchmarks use by default, e.g.
            ``ARIMAForecaster``'s ``(1, 1, 0)`` order. Callers may override
            any of them.
        extra: Name of the optional dependency extra the model requires,
            or ``None`` for the dependency-free baselines.
        requires_features: Whether :meth:`~forecastforge.models.base.Forecaster.fit`
            needs an exogenous feature frame.
        supports_intervals: Whether :meth:`~forecastforge.models.base.Forecaster.predict_interval`
            is available.
    """

    name: str
    build: Callable[..., Forecaster]
    default_params: Mapping[str, Any] = field(default_factory=dict)
    extra: str | None = None
    requires_features: bool = False
    supports_intervals: bool = False


def model_catalog() -> dict[str, ModelSpec]:
    """Return the model catalog, keyed by model identifier.

    A fresh mapping is returned on every call so callers cannot mutate the
    shared definitions. The order is stable: baselines first, then the
    optional statistical models, then LightGBM — the order every report
    and every API listing shows them in.

    Returns:
        Mapping of model name to its :class:`ModelSpec`.
    """
    return {
        "naive": ModelSpec(
            name="naive",
            build=Naive,
            requires_features=Naive.requires_features,
            supports_intervals=Naive.supports_intervals,
        ),
        "seasonal_naive": ModelSpec(
            name="seasonal_naive",
            build=SeasonalNaive,
            default_params={"season": 5},
            requires_features=SeasonalNaive.requires_features,
            supports_intervals=SeasonalNaive.supports_intervals,
        ),
        "moving_average": ModelSpec(
            name="moving_average",
            build=MovingAverage,
            default_params={"window": 20},
            requires_features=MovingAverage.requires_features,
            supports_intervals=MovingAverage.supports_intervals,
        ),
        "drift": ModelSpec(
            name="drift",
            build=Drift,
            default_params={"window": 20},
            requires_features=Drift.requires_features,
            supports_intervals=Drift.supports_intervals,
        ),
        "ets": ModelSpec(
            name="ets",
            build=ETSForecaster,
            extra="models",
            requires_features=ETSForecaster.requires_features,
            supports_intervals=ETSForecaster.supports_intervals,
        ),
        "arima": ModelSpec(
            name="arima",
            build=ARIMAForecaster,
            default_params={"order": (1, 1, 0)},
            extra="models",
            requires_features=ARIMAForecaster.requires_features,
            supports_intervals=ARIMAForecaster.supports_intervals,
        ),
        "lightgbm": ModelSpec(
            name="lightgbm",
            build=LightGBMForecaster,
            extra="models",
            requires_features=LightGBMForecaster.requires_features,
            supports_intervals=LightGBMForecaster.supports_intervals,
        ),
    }
