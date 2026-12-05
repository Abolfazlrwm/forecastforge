"""Proper scoring rules for probabilistic forecasts.

A coverage number alone cannot rank two interval forecasts: a lazy 90%
interval and a sharp 90% interval can both cover at 90%, but only the
sharp one is useful. Proper scoring rules close that gap — the expected
score is minimized exactly by the true predictive distribution, so a
sharper well-calibrated interval always wins. This module implements the
three rules the probabilistic-forecasting literature treats as standard:

* the pinball (quantile) loss, the proper rule for a single quantile
  forecast and the M4/M5 quantile-track metric;
* the interval score of Gneiting & Raftery (2007), the proper rule for a
  central prediction interval — the same functional the literature also
  calls the Winkler score;
* the continuous ranked probability score (CRPS), approximated from a
  grid of predictive quantiles — twice the pinball loss integrated over
  the probability scale.

Every convention is stated in the function docstring because each of
these rules has at least two incompatible forms in the wild. The functions
are pure and take plain arrays, so they score anything that emits bounds —
a :class:`~forecastforge.evaluation.conformal.ConformalCalibrator`, its
serialized registry artifact, or a third-party forecaster.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.conformal import validate_level
from forecastforge.evaluation.metrics import _as_array, _paired

__all__ = [
    "CoverageBreakdown",
    "IntervalScore",
    "coverage_breakdown",
    "crps_from_quantiles",
    "interval_score",
    "pinball_loss",
]

# The trapezoid rule needs two levels, and the quantile grid needs one axis
# per observation and one per level — both floors are stated as named
# constants because the error messages and the guards must stay in sync.
_MIN_TAU_LEVELS: int = 2
_QUANTILE_GRID_NDIM: int = 2


@dataclass(frozen=True, slots=True)
class IntervalScore:
    """The interval score of a central prediction interval, summarized.

    Attributes:
        score: Mean interval score, in target units. A calibrated interval
            at ``level`` scores its mean width; every miss adds ``2 / alpha``
            times the miss distance beyond the band on top.
        level: The nominal coverage the intervals were built for, in (0, 1).
        alpha: ``1 - level``, the total nominal miscoverage share.
        coverage_pct: Share of outcomes inside the interval, in percent.
        mean_width: Mean of ``upper - lower``, in target units.
        n_observations: Number of scored predictions.
    """

    score: float
    level: float
    alpha: float
    coverage_pct: float
    mean_width: float
    n_observations: int

    def as_dict(self) -> dict[str, float]:
        """Return the score summary as a plain mapping, without the sample count."""
        values = asdict(self)
        values.pop("n_observations")
        return values


@dataclass(frozen=True, slots=True)
class CoverageBreakdown:
    """Coverage split into its two failure directions.

    ``interval_coverage`` collapses both tails into one percentage; this
    bundle keeps them apart, because a band that misses 20% of the time —
    always upward — is a biased band, not a calibrated one.

    Attributes:
        inside_pct: Share of outcomes inside ``[lower, upper]``, in percent.
        below_lower_pct: Share of outcomes below the lower bound, in percent.
        above_upper_pct: Share of outcomes above the upper bound, in percent.
        n_observations: Number of scored predictions.
    """

    inside_pct: float
    below_lower_pct: float
    above_upper_pct: float
    n_observations: int

    def as_dict(self) -> dict[str, float]:
        """Return the breakdown as a plain mapping, without the sample count."""
        values = asdict(self)
        values.pop("n_observations")
        return values


def pinball_loss(
    y_true: Sequence[float] | NDArray[np.float64],
    y_quantile: Sequence[float] | NDArray[np.float64],
    tau: float,
) -> float:
    """Mean pinball (quantile) loss of a quantile forecast at level ``tau``.

    The per-observation loss is ``rho_tau(u)`` with ``u = y - q`` and
    ``rho_tau(u) = tau * u`` when ``u >= 0`` (the forecast under-predicted)
    and ``(tau - 1) * u`` when ``u < 0`` (it over-predicted). At ``tau = 0.9``
    an under-prediction costs nine times an over-prediction of the same
    size, which is exactly the asymmetry a 0.9-quantile forecast promises.
    The rule is proper: its expectation is minimized by the true ``tau``
    quantile of the predictive distribution.

    Args:
        y_true: Observed values.
        y_quantile: The forecast ``tau``-quantile for each observation.
        tau: Quantile level, strictly between 0 and 1.

    Returns:
        The mean pinball loss, in target units.

    Raises:
        DataValidationError: If the inputs are empty, differ in length, or
            ``tau`` is outside ``(0, 1)``.
    """
    actual, predicted = _paired(y_true, y_quantile)
    level = validate_level(tau)
    error = actual - predicted
    loss = np.where(error >= 0.0, level * error, (level - 1.0) * error)
    return float(np.mean(loss))


def interval_score(
    y_true: Sequence[float] | NDArray[np.float64],
    lower: Sequence[float] | NDArray[np.float64],
    upper: Sequence[float] | NDArray[np.float64],
    level: float,
) -> IntervalScore:
    """Score central prediction intervals with Gneiting & Raftery's rule.

    The per-observation interval score at miscoverage ``alpha = 1 - level``
    is::

        IS_alpha = width + (2 / alpha) * (lower - y) * 1[y < lower]
                        + (2 / alpha) * (y - upper) * 1[y > upper]

    with ``width = upper - lower``. The rule is proper for the interval
    forecast: a sharp interval that holds its nominal coverage beats a wide
    one, and every miss pays ``2 / alpha`` times its distance beyond the
    band — at level 0.9, one unit past the edge costs twenty. This is the
    functional Gneiting & Raftery (2007) call the interval score and much
    of the applied literature calls the Winkler score; the score the M4
    competition used for its 95% prediction intervals is the mean of it
    scaled by ``1 / (1 + alpha / 2)``, a strictly monotone relabeling that
    preserves every ranking this function reports.

    Args:
        y_true: Observed values.
        lower: Lower bound of each interval.
        upper: Upper bound of each interval.
        level: The nominal coverage the intervals were built for, in (0, 1).

    Returns:
        An :class:`IntervalScore` bundle with the mean score, the realized
        coverage, and the mean width.

    Raises:
        DataValidationError: If the arrays differ in length, a lower bound
            exceeds its upper bound, or ``level`` is outside ``(0, 1)``.
    """
    validated = validate_level(level)
    alpha = 1.0 - validated
    actual, low = _paired(y_true, lower)
    high = _as_array(upper, name="upper")
    if high.shape != actual.shape:
        raise DataValidationError(
            f"upper must have the same length as y_true, got {high.shape[0]} and {actual.shape[0]}"
        )
    if (low > high).any():
        raise DataValidationError("lower bound exceeds upper bound for at least one interval")
    width = high - low
    penalty = (2.0 / alpha) * (np.maximum(low - actual, 0.0) + np.maximum(actual - high, 0.0))
    inside = (actual >= low) & (actual <= high)
    return IntervalScore(
        score=float(np.mean(width + penalty)),
        level=validated,
        alpha=alpha,
        coverage_pct=float(np.mean(inside) * 100.0),
        mean_width=float(np.mean(width)),
        n_observations=int(actual.size),
    )


def coverage_breakdown(
    y_true: Sequence[float] | NDArray[np.float64],
    lower: Sequence[float] | NDArray[np.float64],
    upper: Sequence[float] | NDArray[np.float64],
) -> CoverageBreakdown:
    """Split interval coverage into its two failure directions.

    A single coverage percentage hides the direction of the misses, and the
    direction is the diagnosis: 80% coverage with all misses above the upper
    bound means the band tracks a biased center, while 80% split evenly
    means the band is simply too narrow. Outcomes exactly on a bound count
    as inside, matching :func:`~forecastforge.evaluation.metrics.interval_coverage`.

    Args:
        y_true: Observed values.
        lower: Lower bound of each interval.
        upper: Upper bound of each interval.

    Returns:
        A :class:`CoverageBreakdown` with inside, below-lower, and
        above-upper shares in percent.

    Raises:
        DataValidationError: If the arrays differ in length, or a lower
            bound exceeds its upper bound.
    """
    actual, low = _paired(y_true, lower)
    high = _as_array(upper, name="upper")
    if high.shape != actual.shape:
        raise DataValidationError(
            f"upper must have the same length as y_true, got {high.shape[0]} and {actual.shape[0]}"
        )
    if (low > high).any():
        raise DataValidationError("lower bound exceeds upper bound for at least one interval")
    inside = (actual >= low) & (actual <= high)
    return CoverageBreakdown(
        inside_pct=float(np.mean(inside) * 100.0),
        below_lower_pct=float(np.mean(actual < low) * 100.0),
        above_upper_pct=float(np.mean(actual > high) * 100.0),
        n_observations=int(actual.size),
    )


def crps_from_quantiles(
    y_true: Sequence[float] | NDArray[np.float64],
    quantiles: Sequence[float] | NDArray[np.float64],
    taus: Sequence[float] | NDArray[np.float64],
) -> float:
    """Approximate the CRPS from a grid of predictive quantiles.

    The continuous ranked probability score is the integral of the squared
    difference between the predictive CDF and the step function of the
    outcome, and equals twice the pinball loss integrated over the whole
    probability scale::

        CRPS(F, y) = 2 * integral_0^1 rho_tau(y - q_tau) d_tau

    This function evaluates that integral with the trapezoid rule over the
    supplied ``taus`` grid, so the approximation is exact for any
    distribution whose quantile function is piecewise linear between grid
    points and converges to the true CRPS as the grid refines toward 0 and
    1. A degenerate (point-mass) forecast scored on a truncated grid
    returns ``2 * |y - c| * (tau_max^2 - tau_min^2) / 2`` — the deficit of
    the truncated tails, not a bug.

    Args:
        y_true: Observed values.
        quantiles: Array of shape ``(n, k)``; row ``i`` holds the ``k``
            predictive quantiles for ``y_true[i]``, in the same order as
            ``taus``.
        taus: The quantile levels, strictly increasing, each strictly
            between 0 and 1, at least two of them.

    Returns:
        The mean CRPS across the ``n`` observations, in target units.

    Raises:
        DataValidationError: If the shapes are inconsistent, ``taus`` is not
            strictly increasing with at least two interior levels, or any
            level falls outside ``(0, 1)``.
    """
    actual = _as_array(y_true, name="y_true")
    grid = np.asarray(quantiles, dtype="float64")
    if grid.ndim != _QUANTILE_GRID_NDIM:
        raise DataValidationError(
            f"quantiles must be a 2-D array of shape (n, k), got {grid.ndim}-D"
        )
    if grid.shape[0] != actual.shape[0]:
        raise DataValidationError(
            f"quantiles must have one row per y_true value, "
            f"got {grid.shape[0]} rows and {actual.shape[0]} observations"
        )
    levels = _as_array(taus, name="taus")
    if levels.shape[0] != grid.shape[1]:
        raise DataValidationError(
            f"taus must have one level per quantile column, "
            f"got {levels.shape[0]} levels and {grid.shape[1]} columns"
        )
    if levels.shape[0] < _MIN_TAU_LEVELS:
        raise DataValidationError("taus must contain at least two levels for the trapezoid rule")
    if (levels <= 0.0).any() or (levels >= 1.0).any():
        raise DataValidationError("every tau must be strictly between 0 and 1")
    if (np.diff(levels) <= 0.0).any():
        raise DataValidationError("taus must be strictly increasing")
    error = actual[:, None] - grid  # (n, k), broadcast over the grid
    loss = np.where(error >= 0.0, levels[None, :] * error, (levels[None, :] - 1.0) * error)
    # Trapezoid rule along the tau axis, written out because the quantile
    # grid is always 1-D here and a named formula beats a deprecated alias.
    integrated = np.sum(np.diff(levels)[None, :] * (loss[:, :-1] + loss[:, 1:]) / 2.0, axis=1)
    return float(np.mean(2.0 * integrated))
