"""Conformalized forecasting: any model, now with prediction intervals.

The library's model contract reserves
:meth:`~forecastforge.models.base.Forecaster.predict_interval` for models
that can quantify their own uncertainty — but none of the shipped forecasters
can. Statistical models could sample their parametric error distribution,
yet that reintroduces the Gaussian and homoskedasticity assumptions a price
series breaks; gradient-boosted trees have nothing native at all.

:class:`ConformalForecaster` closes the gap for *every* model at once. It
wraps an arbitrary forecaster and, at fit time, runs the audited walk-forward
backtester over the history to collect the inner model's honest residuals —
each fold predicted from its training window alone — then calibrates
per-horizon-step split-conformal half-widths from them (see
:class:`~forecastforge.evaluation.conformal.ConformalCalibrator`). From then
on the wrapper behaves like any other model: ``fit`` on a history, ``predict``
the next ``horizon`` values, and ``predict_interval`` for the bounds whose
coverage guarantee comes from conformal math rather than a distributional
assumption.

The guarantee is exchangeability of the calibration residuals. Walk-forward
residuals of a dependent series violate the letter of that assumption, so the
stated coverage is approximate on such series; the calibrator's
:meth:`~forecastforge.evaluation.conformal.ConformalCalibrator.diagnose`
reports the calibration-set coverage so the gap stays visible. The design
trade-offs — why split conformal, why per-step widths, why a wrapper rather
than per-model implementations — are recorded in ADR 0008 and
[docs/intervals.md](../../docs/intervals.md).

Import note: this module depends on the evaluation stack, and the evaluation
stack depends on :mod:`forecastforge.models` — an eager re-export here would
close a circular import. :mod:`forecastforge.models` therefore exposes
:class:`ConformalForecaster` through a PEP 562 module ``__getattr__``, the
same lazy pattern the serving package uses for its optional FastAPI boundary.
``from forecastforge.models import ConformalForecaster`` works everywhere;
only the import machinery's order differs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.conformal import ConformalCalibrator, validate_level
from forecastforge.models.base import Forecaster

__all__ = ["ConformalForecaster"]


class ConformalForecaster(Forecaster):
    """Wrap a forecaster and give it conformal prediction intervals.

    Args:
        model: The forecaster to conformalize. May be fitted or not; the
            wrapper clones it and refits from scratch, so no state carries
            in and none leaks out.
        level: Default coverage level for :meth:`predict_interval`,
            strictly between 0 and 1.
        initial_train: Walk-forward calibration folds begin after this many
            rows of the fit history.
        step: Rows between consecutive calibration origins.
        gap: Embargoed rows withheld from each fold's training window, for
            the leakage discipline described by the backtester.
        window: Rolling calibration-window length; ``None`` is expanding.
        seasonal_period: Naive lag for the MASE scale. Unused by the
            intervals themselves; kept so the calibration config is a
            complete, shareable :class:`BacktestConfig`.
        strict: Whether an unattainable level raises (True) or falls back
            to the largest observed score (False). See
            :class:`~forecastforge.evaluation.conformal.ConformalCalibrator`.

    Attributes:
        supports_intervals: Always True — this is the class's reason to be.
        calibrator: The fitted calibrator, for diagnostics and custom
            levels (raises before :meth:`fit`).

    Raises:
        DataValidationError: If ``level`` is out of range, or any
            backtest-configuration value is invalid.

    Example::

        from forecastforge.models import ConformalForecaster, SeasonalNaive

        model = ConformalForecaster(SeasonalNaive(season=7, horizon=7), step=30)
        model.fit(history)
        point = model.predict()
        lower, upper = model.predict_interval(0.9)
    """

    name = "conformal"
    supports_intervals = True

    def __init__(
        self,
        model: Forecaster,
        *,
        level: float = 0.9,
        initial_train: int = 252,
        step: int = 1,
        gap: int = 0,
        window: int | None = None,
        seasonal_period: int = 1,
        strict: bool = True,
    ) -> None:
        super().__init__(horizon=model.horizon)
        self._level = validate_level(level)
        self._strict = strict
        # Clone through the base-class contract: the wrapper never assumes a
        # concrete constructor, only that cloning yields an unfitted twin.
        self._inner = model.clone()
        self._calibration_config = BacktestConfig(
            horizon=self.horizon,
            initial_train=initial_train,
            step=step,
            gap=gap,
            window=window,
            seasonal_period=seasonal_period,
        )
        self._calibrator: ConformalCalibrator | None = None

    @property
    def calibrator(self) -> ConformalCalibrator:
        """The fitted calibrator, for diagnostics and custom levels.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if self._calibrator is None:
            raise RuntimeError(f"{type(self).__name__}.calibrator accessed before fit()")
        return self._calibrator

    def _fit(self, series: pd.Series, features: pd.DataFrame | None) -> None:
        """Collect honest residuals, calibrate, then fit on the full history.

        The backtest runs first, over the full history: every fold sees only
        its own training window, so the residual set stays leakage-free. The
        inner model is then fitted once more on the whole series to produce
        the point forecast the intervals wrap.

        Raises:
            DataValidationError: If no fold fits in the series (the
                backtester's message names the offending configuration), or
                the inner model rejects the inputs.
        """
        result = WalkForwardBacktester(self._calibration_config).run(
            series, {self._inner.name: self._inner.clone()}, features=features
        )
        self._calibrator = ConformalCalibrator.from_backtest(
            result, self._inner.name, level=self._level, strict=self._strict
        )
        self._inner.fit(series, features)

    def _predict(self) -> NDArray[np.float64]:
        """Return the inner model's point forecast."""
        return self._inner.predict()

    def clone(self) -> ConformalForecaster:
        """Return an unfitted twin whose calibration state is cleared.

        The base-class clone deep-copies every attribute; the calibration
        scores are fitted state, so they must not leak into the twin — a
        cloned wrapper answers ``predict_interval`` only after its own fit
        has rebuilt them.

        Returns:
            An unfitted wrapper with the same configuration.
        """
        duplicate = super().clone()
        duplicate._calibrator = None
        return duplicate

    def predict_interval(
        self, level: float = 0.9
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return lower and upper bounds around the point forecast.

        The bounds are symmetric, one half-width per horizon step: the
        finite-sample-corrected conformal quantile of that step's absolute
        walk-forward residuals. A level other than the constructor's default
        is answered from the stored scores, not refitted.

        Args:
            level: Central coverage probability, strictly between 0 and 1.

        Returns:
            ``(lower, upper)`` arrays of length :attr:`horizon`.

        Raises:
            RuntimeError: If called before :meth:`fit` (inherited through
                :meth:`~forecastforge.models.base.Forecaster.predict`).
            DataValidationError: If ``level`` is out of range, or beyond
                the calibration sample's attainable ceiling in strict mode.
        """
        point = self.predict()
        return self.calibrator.bounds(point, level)

    def __repr__(self) -> str:
        """Name the wrapped model and the calibration configuration."""
        return (
            f"{type(self).__name__}({self._inner!r}, level={self._level}, "
            f"initial_train={self._calibration_config.initial_train}, "
            f"step={self._calibration_config.step})"
        )
