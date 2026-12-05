"""Split-conformal prediction intervals calibrated on walk-forward residuals.

A point forecast says "this is the most likely future"; an interval says
"the future lands between these two lines with probability at least
:math:`1-\\alpha`". The second statement is only honest if it comes with a
guarantee, and the classic guarantees (Gaussian errors, residual homoskedasticity)
are exactly the assumptions a price series breaks.

Conformal prediction sidesteps the assumptions. Split (aka holdout)
conformal calibration needs one thing only: a set of past forecasts made
*without seeing their targets*, and the absolute errors they made. Under
exchangeability of those errors, the interval built from the
:math:`k`-th smallest score with

.. math::

    k = \\lceil (n+1)(1-\\alpha) \\rceil

covers a new exchangeable outcome with probability at least
:math:`1-\\alpha`, no matter the score distribution — Gaussian or heavy-tailed,
skewed or symmetric. The proof is a counting argument, not a limit theorem,
so the guarantee holds at every sample size and every level.

ForecastForge already owns the missing ingredient: a walk-forward backtester
whose fold boundaries are tested for leakage. Every fold's prediction was
made from its training window alone, so the tidy frame of
:math:`(y_{\\text{true}}, y_{\\text{pred}})` rows it produces is exactly a
conformal calibration set. This module turns that frame into per-horizon-step
half-widths: step :math:`h` gets the conformal quantile of the step-:math:`h`
absolute residuals, because the errors of a direct multi-step forecast grow
with :math:`h` and one pooled width would under-cover long horizons.

Two honest limits, stated where the user reads the numbers rather than in a
paper:

* **Exchangeability, not independence of time.** Walk-forward residuals of a
  price series are autocorrelated, which violates the letter of the exchange-
  ability assumption. The guarantee is therefore approximate in practice; the
  module reports the calibration-set coverage next to the nominal level so the
  gap is visible instead of hidden. Block-conformal variants that restore the
  assumption are a documented future direction (ADR 0008).
* **Finite-sample floor.** With :math:`n` scores, a level needs
  :math:`\\lceil (n+1)(1-\\alpha)\\rceil \\le n` to be attainable, which caps
  the reachable level at :math:`n/(n+1)`. A level beyond the floor cannot be
  guaranteed from :math:`n` scores; by default the calibrator raises rather
  than publish a number its own math does not support. Passing
  ``strict=False`` falls back to the largest observed score and records the
  degradation in :meth:`ConformalCalibrator.diagnose`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestResult

__all__ = ["ConformalCalibrator", "quantile_index", "validate_level"]


def quantile_index(n: int, level: float) -> int:
    """Return the conformal quantile position for ``n`` scores at ``level``.

    The split-conformal guarantee holds when the interval uses the
    :math:`k`-th smallest calibration score with
    :math:`k = \\lceil (n+1)(1-\\alpha) \\rceil` and :math:`\\alpha = 1 -
    level`. The ceiling is the guarantee: it rounds *up*, so the interval
    errs on the wider side whenever ``(n+1) * level`` is not an integer.

    Args:
        n: Number of calibration scores; must be positive.
        level: Central coverage probability, strictly between 0 and 1.

    Returns:
        The one-based position :math:`k`, always at least 1 and at most
        ``n`` for levels the sample can support. A level above
        ``n / (n + 1)`` yields ``k > n`` — the caller decides between
        raising and falling back.

    Raises:
        DataValidationError: If ``n`` is not positive or ``level`` is
            outside the open interval (0, 1).
    """
    if n <= 0:
        raise DataValidationError(f"n must be positive, got {n}")
    if not 0.0 < level < 1.0:
        raise DataValidationError(f"level must be strictly between 0 and 1, got {level}")
    return math.ceil((n + 1) * level)


def validate_level(level: float) -> float:
    """Validate a coverage level and return it as a float.

    Shared by every interval surface — the calibrator, the wrapper model,
    the diagnostics — so one error message names the contract everywhere.

    Args:
        level: Candidate coverage probability.

    Returns:
        The level as a ``float``.

    Raises:
        DataValidationError: If ``level`` is not strictly between 0 and 1.
    """
    level = float(level)
    if not 0.0 < level < 1.0:
        raise DataValidationError(f"level must be strictly between 0 and 1, got {level}")
    return level


class ConformalCalibrator:
    """Per-horizon-step split-conformal half-widths from backtest residuals.

    Built with :meth:`from_backtest` from a
    :class:`~forecastforge.evaluation.backtest.BacktestResult`; the walk-forward
    folds are the calibration set, so nothing outside the audited evaluation
    stack is trusted. Immutable by convention: the stored scores never change,
    and every level is answered from the same scores.

    Attributes:
        level: The default coverage level used by :meth:`bounds` and
            :meth:`summary` when no explicit level is passed.
        scores: Absolute residuals per horizon step; ``scores[h]`` holds the
            :math:`|y_{\\text{true}} - y_{\\text{pred}}|` values of step
            ``h`` across all folds.
        strict: Whether unattainable levels raise (True, the default) or
            fall back to the largest observed score (False).
    """

    def __init__(
        self,
        scores: Mapping[int, NDArray[np.float64]],
        level: float = 0.9,
        strict: bool = True,
    ) -> None:
        """Validate and store the calibration scores.

        Args:
            scores: Absolute residuals keyed by one-based horizon step.
                Every step needs at least one score, and all steps must
                carry the same count — a backtest grid is complete by
                construction, and a ragged one would hide a bug.
            level: Default coverage level, strictly between 0 and 1.
            strict: Raise on unattainable levels instead of falling back.

        Raises:
            DataValidationError: If the score map is empty, ragged, or
                carries non-finite values, or the level is out of range.
        """
        self.level = validate_level(level)
        self.strict = strict
        if not scores:
            raise DataValidationError("scores must contain at least one horizon step")
        counts = {int(step): len(np.asarray(v)) for step, v in scores.items()}
        if len(set(counts.values())) != 1:
            raise DataValidationError(
                f"every horizon step must carry the same number of calibration scores, got {counts}"
            )
        self._n = next(iter(counts.values()))
        if self._n == 0:
            raise DataValidationError("every horizon step needs at least one score")
        self.scores: dict[int, NDArray[np.float64]] = {}
        for step, values in scores.items():
            arr = np.sort(np.asarray(values, dtype="float64"))
            if not np.isfinite(arr).all():
                raise DataValidationError(
                    f"calibration scores for step {step} contain non-finite values"
                )
            self.scores[int(step)] = arr

    @classmethod
    def from_backtest(
        cls,
        result: BacktestResult,
        model: str,
        level: float = 0.9,
        strict: bool = True,
    ) -> ConformalCalibrator:
        """Calibrate from a walk-forward backtest result.

        Args:
            result: The backtest output whose ``predictions`` frame holds one
                row per (fold, horizon step, model).
            model: The model name to calibrate; must be present in the result.
            level: Default coverage level, strictly between 0 and 1.
            strict: Raise on unattainable levels instead of falling back.

        Returns:
            A calibrator with one score set per horizon step in the result.

        Raises:
            DataValidationError: If ``model`` is absent, no rows are
                present, or the score sets are invalid.
        """
        subset = result.predictions[result.predictions["model"] == model]
        if subset.empty:
            available = ", ".join(result.models)
            raise DataValidationError(
                f"model {model!r} is not in this result; available: {available}"
            )
        scores: dict[int, NDArray[np.float64]] = {}
        for raw_step in sorted(subset["horizon"].unique()):
            step = int(raw_step)  # numpy integer from the tidy frame -> plain int
            group = subset[subset["horizon"] == raw_step]
            scores[step] = np.abs(
                group["y_true"].to_numpy(dtype="float64")
                - group["y_pred"].to_numpy(dtype="float64")
            )
        return cls(scores, level=level, strict=strict)

    # -- core queries ------------------------------------------------------

    @property
    def n_folds(self) -> int:
        """Number of calibration scores behind every horizon step."""
        return self._n

    @property
    def steps(self) -> tuple[int, ...]:
        """Horizon steps covered, in ascending order."""
        return tuple(sorted(self.scores))

    def _resolved(self, n: int, level: float) -> tuple[float, int, bool]:
        """Resolve a requested level to (score, position, degraded).

        Raises:
            DataValidationError: In strict mode when ``level`` exceeds the
                sample's attainable ceiling ``n / (n + 1)``.
        """
        k = quantile_index(n, level)
        if k > n:
            if self.strict:
                ceiling = n / (n + 1)
                raise DataValidationError(
                    f"level {level} is not attainable from {n} calibration "
                    f"scores: the finite-sample ceiling is {ceiling:.6f} "
                    f"(n / (n + 1)). Add more folds or pass strict=False to "
                    f"fall back to the largest observed score"
                )
            return float(n), n, True
        return float(k), k, False

    def half_width(self, step: int, level: float | None = None) -> float:
        """Conformal half-width for one horizon step.

        Args:
            step: One-based horizon step; must be covered by the calibrator.
            level: Coverage level for this query; defaults to the
                calibrator's stored level.

        Returns:
            The non-negative half-width: the ``k``-th smallest absolute
            residual at that step.

        Raises:
            DataValidationError: If the step is unknown, or the level is
                unattainable in strict mode.
        """
        if int(step) not in self.scores:
            known = ", ".join(str(s) for s in self.steps)
            raise DataValidationError(f"step {step} is not calibrated; calibrated steps: {known}")
        chosen_level = self.level if level is None else validate_level(level)
        score, _k, _degraded = self._resolved(self._n, chosen_level)
        return float(self.scores[int(step)][int(score) - 1])

    def bounds(
        self,
        point: NDArray[np.float64] | pd.Series[float],
        level: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Wrap a point forecast with per-step conformal intervals.

        Args:
            point: The point forecast, one value per horizon step.
            level: Coverage level for this query; defaults to the
                calibrator's stored level.

        Returns:
            ``(lower, upper)`` float arrays, symmetric around ``point``.

        Raises:
            DataValidationError: If ``point`` does not match the calibrated
                horizon, or the level is unattainable in strict mode.
        """
        values = np.asarray(point, dtype="float64").reshape(-1)
        if values.shape[0] != len(self.steps):
            raise DataValidationError(
                f"point forecast has {values.shape[0]} value(s) but the "
                f"calibrator covers {len(self.steps)} step(s)"
            )
        chosen_level = self.level if level is None else validate_level(level)
        widths = np.array(
            [self.half_width(step, chosen_level) for step in self.steps],
            dtype="float64",
        )
        return values - widths, values + widths

    # -- reporting ---------------------------------------------------------

    def summary(self, level: float | None = None) -> pd.DataFrame:
        """One row per horizon step with its half-width.

        Args:
            level: Coverage level for the reported half-widths; defaults to
                the calibrator's stored level.

        Returns:
            A frame with columns ``step`` (1-based), ``n_folds``,
            ``half_width``, and ``level``.
        """
        chosen_level = self.level if level is None else validate_level(level)
        rows = [
            {
                "step": step,
                "n_folds": self._n,
                "half_width": self.half_width(step, chosen_level),
                "level": chosen_level,
            }
            for step in self.steps
        ]
        return pd.DataFrame(rows, columns=["step", "n_folds", "half_width", "level"])

    def diagnose(self, level: float | None = None) -> dict[str, object]:
        """The numbers a reader needs to judge the interval.

        Returns the nominal level, the finite-sample quantile position, the
        calibration-set coverage the position implies, and whether the
        level had to be degraded. The calibration-set coverage is the
        fraction of calibration scores inside the interval; with the
        corrected quantile position it is ``k / n``, which sits at or above
        the nominal level by construction. It is a sanity check of the
        arithmetic, not a substitute for a held-out evaluation — an
        autocorrelated series can still cover a fresh origin less often
        than the calibration set suggests.

        Args:
            level: Coverage level to diagnose; defaults to the calibrator's
                stored level.

        Returns:
            A dict with ``level``, ``alpha``, ``n_scores``,
            ``quantile_index``, ``calibration_coverage``, and ``degraded``
            (with ``degradation_note`` when degraded).

        Raises:
            DataValidationError: If the level is unattainable in strict mode.
        """
        chosen_level = self.level if level is None else validate_level(level)
        score, k, degraded = self._resolved(self._n, chosen_level)
        report: dict[str, object] = {
            "level": chosen_level,
            "alpha": round(1.0 - chosen_level, 12),
            "n_scores": self._n,
            "quantile_index": k,
            "calibration_coverage": score / self._n,
            "degraded": degraded,
        }
        if degraded:
            report["degradation_note"] = (
                f"level {chosen_level} exceeds the attainable ceiling "
                f"{self._n / (self._n + 1):.6f}; the interval falls back to "
                f"the largest observed score and no longer guarantees the "
                f"nominal coverage"
            )
        return report
