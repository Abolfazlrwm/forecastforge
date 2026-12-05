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

Serialization note: the wrapper's fitted state is JSON-shaped — the inner
model's own record nested under ``state["inner"]`` and the sorted calibration
scores under ``state["scores"]`` — so a fitted wrapper round-trips through
:func:`forecastforge.registry.serialization.save_model` and can be registered
and served (ADR 0006). The inner model must itself support the JSON round
trip: the baselines do, the estimator-backed models do not, and ``to_dict``
refuses the latter rather than emitting a record that cannot be restored.
The scores are floats in a JSON mapping keyed by horizon step, so a given
fitted state hashes to the same SHA-256 on every save — the digest
discipline the registry pins depends on it.

Import note: this module depends on the evaluation stack, and the evaluation
stack depends on :mod:`forecastforge.models` — an eager re-export here would
close a circular import. :mod:`forecastforge.models` therefore exposes
:class:`ConformalForecaster` through a PEP 562 module ``__getattr__``, the
same lazy pattern the serving package uses for its optional FastAPI boundary.
``from forecastforge.models import ConformalForecaster`` works everywhere;
only the import machinery's order differs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from forecastforge.core.errors import DataValidationError, TrackingError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.conformal import (
    MIN_BLOCK_FOLDS,
    ConformalCalibrator,
    validate_level,
)
from forecastforge.models.base import Forecaster
from forecastforge.models.registry import model_catalog

if TYPE_CHECKING:  # pragma: no cover - typing only
    from forecastforge.registry.serialization import SerializableForecaster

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
        block: Block length for block calibration on dependent residuals
            (ADR 0009): complete blocks of ``block`` consecutive folds
            become the exchangeable units, each scored by its maximum
            residual — wider bands, and a coverage guarantee that holds at
            the block level where per-residual exchangeability does not.
            ``None`` (the default) is plain split conformal.

    Attributes:
        supports_intervals: Always True — this is the class's reason to be.
        supports_serialization: Always True (given a serializable inner
            model) — the fitted state is the calibration scores, which are
            plain floats.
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
    supports_serialization = True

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
        block: int | None = None,
    ) -> None:
        super().__init__(horizon=model.horizon)
        self._level = validate_level(level)
        self._strict = strict
        # Fail fast on an invalid block length; the calibrator re-validates
        # at fit time against the fold count it actually sees.
        if block is not None and (
            not isinstance(block, int) or isinstance(block, bool) or block < MIN_BLOCK_FOLDS
        ):
            raise DataValidationError(
                f"block must be an integer of at least {MIN_BLOCK_FOLDS} consecutive "
                f"folds, got {block!r}"
            )
        self._block = block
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
            result,
            self._inner.name,
            level=self._level,
            strict=self._strict,
            block=self._block,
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

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration and fitted state as JSON-shaped data.

        The record mirrors the baselines' contract — ``config`` carries
        everything the constructor needs, ``state`` carries the fitted
        state — with the wrapper's two additions: the inner model's own
        record nested under ``state["inner"]`` (its identity, config, and
        fitted state, restorable through the shared catalog) and the
        per-step calibration scores under ``state["scores"]``, each list
        the sorted absolute residuals the calibrator stored.

        Returns:
            The JSON-shaped record :meth:`from_dict` restores.

        Raises:
            TrackingError: If called before :meth:`fit`, or the wrapped
                model does not support the JSON round trip (the
                estimator-backed models do not; refusing here keeps an
                unrestorable record from ever being written).
        """
        if not self._fitted or self._calibrator is None:
            raise TrackingError(f"{type(self).__name__} is not fitted; fit it before saving")
        if not type(self._inner).supports_serialization:
            raise TrackingError(
                f"the wrapped {type(self._inner).__name__} does not support JSON "
                "serialization; wrap a dependency-free baseline instead"
            )
        serializable_inner = cast("SerializableForecaster", self._inner)
        return {
            "config": {
                "horizon": self.horizon,
                "level": self._level,
                "initial_train": self._calibration_config.initial_train,
                "step": self._calibration_config.step,
                "gap": self._calibration_config.gap,
                "window": self._calibration_config.window,
                "seasonal_period": self._calibration_config.seasonal_period,
                "strict": self._strict,
                "block": self._block,
            },
            "state": {
                "inner": {
                    "model": type(self._inner).name,
                    **serializable_inner.to_dict(),
                },
                "scores": {
                    str(step): [float(value) for value in self._calibrator.scores[step]]
                    for step in self._calibrator.steps
                },
            },
        }

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> ConformalForecaster:
        """Restore a fitted wrapper from :meth:`to_dict` data.

        The inner model is restored first — through the shared catalog,
        the same dispatch :func:`~forecastforge.registry.serialization.load_model`
        uses — then the calibration scores rebuild a
        :class:`~forecastforge.evaluation.conformal.ConformalCalibrator`, which
        re-validates them (sorted, finite, one equal-length set per step).

        Args:
            record: The ``to_dict`` record; malformed or tampered shapes
                are rejected rather than silently restored.

        Returns:
            The fitted wrapper, ready to predict and to answer
            :meth:`predict_interval` from the restored scores.

        Raises:
            TrackingError: If the record's shape is wrong, the inner
                model is unknown or unrestorable, the declared horizon
                disagrees with the restored inner model's, or the score
                map does not cover every horizon step exactly once.
            DataValidationError: If the restored configuration values are
                out of range, or the scores fail the calibrator's
                validation.
        """
        try:
            config = record["config"]
            state = record["state"]
            inner_record = state["inner"]
            raw_scores = state["scores"]
        except (KeyError, TypeError) as error:
            raise TrackingError(
                f"malformed {cls.__name__} record: missing {error.args[0]!r}"
            ) from error
        inner_name = inner_record.get("model")
        catalog = model_catalog()
        if inner_name not in catalog:
            raise TrackingError(
                f"conformal record names inner model {inner_name!r}, "
                "which the catalog does not list"
            )
        inner_builder = cast("type[SerializableForecaster]", catalog[cast("str", inner_name)].build)
        if not getattr(inner_builder, "supports_serialization", False):
            raise TrackingError(
                f"conformal record names inner model {inner_name!r}, which does "
                "not support JSON restoration"
            )
        try:
            inner = inner_builder.from_dict(
                {"config": inner_record["config"], "state": inner_record["state"]}
            )
        except (KeyError, TypeError, ValueError) as error:
            raise TrackingError(
                f"the conformal record's inner {inner_name!r} state cannot be restored: {error}"
            ) from error
        horizon = int(config["horizon"])
        if inner.horizon != horizon:
            raise TrackingError(
                f"the conformal record declares horizon {horizon} but its inner "
                f"{inner_name!r} carries horizon {inner.horizon}"
            )
        if not isinstance(raw_scores, dict) or set(raw_scores) != {
            str(step) for step in range(1, horizon + 1)
        }:
            raise TrackingError(
                f"the calibration scores must cover horizon steps 1..{horizon} exactly once"
            )
        scores = {
            int(step): np.asarray(values, dtype="float64") for step, values in raw_scores.items()
        }
        model = cls(
            inner,
            level=float(config["level"]),
            initial_train=int(config["initial_train"]),
            step=int(config["step"]),
            gap=int(config["gap"]),
            window=None if config["window"] is None else int(config["window"]),
            seasonal_period=int(config["seasonal_period"]),
            strict=bool(config["strict"]),
            # Records written before block calibration carried no key; the
            # absence is the plain split-conformal configuration.
            block=None if config.get("block") is None else int(config["block"]),
        )
        # The constructor cloned the inner into an unfitted twin; the record's
        # fitted inner replaces it, and the rebuilt calibrator completes the
        # fitted state the clone must not carry. In block mode the stored
        # scores are fold-ordered residuals, and the block maxima are
        # re-derived from them exactly as at fit time.
        model._inner = inner
        model._calibrator = ConformalCalibrator(
            scores,
            level=float(config["level"]),
            strict=bool(config["strict"]),
            block=model._block,
        )
        model._fitted = True
        return model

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
        block = f", block={self._block}" if self._block is not None else ""
        return (
            f"{type(self).__name__}({self._inner!r}, level={self._level}, "
            f"initial_train={self._calibration_config.initial_train}, "
            f"step={self._calibration_config.step}{block})"
        )
