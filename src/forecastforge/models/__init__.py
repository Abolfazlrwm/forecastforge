"""Forecasting models and their shared interface.

Every model implements :class:`~forecastforge.models.base.Forecaster`: fit on
a history, predict the next ``horizon`` values. The horizon is fixed at
construction because a direct multi-horizon model builds one estimator per
step and needs to know ``h`` while fitting.

Available without any optional dependency:

* :class:`~forecastforge.models.baselines.Naive`
* :class:`~forecastforge.models.baselines.SeasonalNaive`
* :class:`~forecastforge.models.baselines.MovingAverage`
* :class:`~forecastforge.models.baselines.Drift`

Optional, behind the ``models`` extra:

* :class:`~forecastforge.models.statistical.ETSForecaster` (statsmodels)
* :class:`~forecastforge.models.statistical.ARIMAForecaster` (statsmodels)
* :class:`~forecastforge.models.gbm.LightGBMForecaster` (lightgbm)

The optional models are importable without their dependency installed; the
error is raised when you construct one, and it names the extra to install.

The shared model catalog (:func:`~forecastforge.models.registry.model_catalog`)
maps every model identifier to its factory, default parameters, and the extra
it requires. The benchmarks, the serving API, and the monitoring jobs all
construct models from that one catalog, so the model set cannot silently
diverge between evaluation and the phases built on it.

Uncertainty quantification rides on top of any of the above:
:class:`~forecastforge.models.conformal.ConformalForecaster` wraps a forecaster
with split-conformal prediction intervals calibrated on walk-forward residuals
(ADR 0008). It is re-exported through a module ``__getattr__`` rather than an
eager import — the evaluation stack it calibrates from imports this package
in turn, and an eager both-ways import closes a circular one (the wrapper's
own docstring records the mechanics).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forecastforge.models.base import Forecaster
from forecastforge.models.baselines import Drift, MovingAverage, Naive, SeasonalNaive
from forecastforge.models.registry import ModelSpec, model_catalog

if TYPE_CHECKING:  # pragma: no cover - typing only
    from forecastforge.models.conformal import ConformalForecaster

__all__ = [
    "ConformalForecaster",
    "Drift",
    "Forecaster",
    "ModelSpec",
    "MovingAverage",
    "Naive",
    "SeasonalNaive",
    "model_catalog",
]


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 module hook
    """Lazy-import the conformal wrapper.

    The wrapper imports the evaluation stack at module load, and the
    evaluation stack imports this package — eager both ways deadlocks the
    import machinery, so the one wrapper is resolved on first access,
    after both packages have fully initialized.
    """
    if name == "ConformalForecaster":
        # Lazy by design: the models↔evaluation import-cycle boundary.
        from forecastforge.models.conformal import (  # noqa: PLC0415
            ConformalForecaster,
        )

        return ConformalForecaster
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
