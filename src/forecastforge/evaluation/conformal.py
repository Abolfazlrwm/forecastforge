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

**Blocking for dependent residuals (ADR 0009).** Walk-forward residuals of a
dependent series are autocorrelated, which violates the letter of the
exchangeability assumption — the guarantee is approximate in practice, and
empirically it under-covers (the acceptance test in this repo measured
0.83 against a nominal 0.90 on the deterministic fixture). The block mode
restores the guarantee at the level where it can hold: consecutive folds are
grouped into complete blocks of ``block`` folds, each block's score is the
*maximum* absolute residual inside it, and the conformal quantile runs over
the block scores. The exchangeable units are now blocks of consecutive
forecasts — a far weaker demand on a mixing series than per-residual
exchangeability — and covering a block score covers every residual inside
it, so the interval is honest for all ``block`` members of a fresh block.
The price is width: block half-widths are wider than split half-widths at
the same level, and the effective sample shrinks to ``n // block`` units,
so the attainable ceiling is ``m / (m + 1)`` for ``m`` blocks.

Three honest limits, stated where the user reads the numbers rather than in a
paper:

* **Exchangeability of blocks, not independence of time.** Block residuals
  of a strongly dependent series still violate the letter of the assumption,
  but at a scale the mixing condition can defend; the module reports the
  block count and the calibration-set coverage so the gap stays visible.
* **Finite-sample floor.** With :math:`m` block scores, a level needs
  :math:`\\lceil (m+1)(1-\\alpha)\\rceil \\le m` to be attainable, which caps
  the reachable level at :math:`m/(m+1)`. A level beyond the floor cannot be
  guaranteed from :math:`m` blocks; by default the calibrator raises rather
  than publish a number its own math does not support. Passing
  ``strict=False`` falls back to the largest observed block score and records
  the degradation in :meth:`ConformalCalibrator.diagnose`.
* **Complete blocks only.** A trailing partial block is dropped rather than
  mixed into the exchangeable units: a shorter block is not the same kind of
  unit, and pretending otherwise would smuggle the per-residual assumption
  back in through the tail.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestResult

__all__ = ["MIN_BLOCK_FOLDS", "ConformalCalibrator", "quantile_index", "validate_level"]

#: The shortest block that is a block: one fold per unit is plain split
#: conformal, which is the default mode, so blocking starts at two.
MIN_BLOCK_FOLDS: int = 2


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


def _step_id(value: object) -> int:
    """Accept NumPy integer labels, never silently round a step or alias True to 1."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise DataValidationError(f"horizon step must be a positive integer, got {value!r}")
    return int(value)


def _score_vector(values: NDArray[np.float64], step: int, *, ordered: bool) -> NDArray[np.float64]:
    """Own a validated snapshot so a caller cannot invalidate cached block maxima."""
    label = f"calibration scores for step {step}"
    try:
        scores = np.array(values, dtype="float64", copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise DataValidationError(f"{label} must be numeric") from error
    if scores.ndim != 1:
        raise DataValidationError(f"{label} must be one-dimensional")
    if not np.isfinite(scores).all():
        raise DataValidationError(f"{label} contain non-finite values")
    if (scores < 0).any():
        raise DataValidationError(f"{label} must be non-negative absolute residuals")
    if not ordered:
        scores.sort()
    scores.setflags(write=False)
    return scores


def _check_grid(result: BacktestResult, frame: pd.DataFrame) -> None:
    """Equal group lengths do not exclude a duplicated or substituted fold."""
    folds = result.fold_scales.index
    horizon = result.config.horizon
    message = "expected one row per fold and horizon step for the selected model"
    if not folds.is_unique or len(frame) != len(folds) * horizon:
        raise DataValidationError(message)
    for key in ("fold", "horizon"):
        if not pd.api.types.is_integer_dtype(frame[key]) or frame[key].isna().any():
            raise DataValidationError(message)
    if (
        not frame["fold"].isin(folds).all()
        or not frame["horizon"].between(1, horizon).all()
        or frame.duplicated(["fold", "horizon"]).any()
    ):
        raise DataValidationError(message)


class ConformalCalibrator:
    """Per-horizon-step split-conformal half-widths from backtest residuals.

    Built with :meth:`from_backtest` from a
    :class:`~forecastforge.evaluation.backtest.BacktestResult`; the walk-forward
    folds are the calibration set, so nothing outside the audited evaluation
    stack is trusted. Each score array is a read-only copy, so reusing the
    original input buffer cannot change the computation or a saved record.

    Args:
        scores: Absolute residuals keyed by one-based horizon step, in fold
            (time) order. Every step needs at least one score, and all steps
            must carry the same count — a backtest grid is complete by
            construction, and a ragged one would hide a bug.
        level: Default coverage level, strictly between 0 and 1.
        strict: Raise on unattainable levels instead of falling back.
        block: When set (an integer of at least 2), the exchangeable units
            are complete blocks of ``block`` consecutive folds and each
            block's score is the maximum absolute residual inside it
            (ADR 0009). ``None`` — the default — is plain split conformal:
            every fold is its own unit and the scores are treated in sorted
            order.

    Attributes:
        level: The default coverage level used by :meth:`bounds` and
            :meth:`summary` when no explicit level is passed.
        scores: Absolute residuals per horizon step; ``scores[h]`` holds the
            :math:`|y_{\\text{true}} - y_{\\text{pred}}|` values of step
            ``h`` across all folds — sorted in split mode, in fold order in
            block mode (the order the blocks read).
        strict: Whether unattainable levels raise (True, the default) or
            fall back to the largest observed score (False).
        block: The block length, or ``None`` for plain split conformal.

    Raises:
        DataValidationError: If the score map is empty, ragged, or
            has invalid steps or residual vectors, the level is out of range, or
            ``block`` is not a valid block length for the score counts.
    """

    def __init__(
        self,
        scores: Mapping[int, NDArray[np.float64]],
        level: float = 0.9,
        strict: bool = True,
        *,
        block: int | None = None,
    ) -> None:
        """Validate and store the calibration scores.

        In block mode the trailing partial block is dropped: only complete
        blocks of ``block`` consecutive folds become exchangeable units.

        Raises:
            DataValidationError: If the score map is empty, ragged, or
                has invalid steps or residual vectors, the level is out of range, or
                ``block`` leaves fewer than one complete block per step.
        """
        self.level = validate_level(level)
        self.strict = strict
        if block is not None and (
            not isinstance(block, int) or isinstance(block, bool) or block < MIN_BLOCK_FOLDS
        ):
            raise DataValidationError(
                f"block must be an integer of at least {MIN_BLOCK_FOLDS} consecutive folds, "
                f"got {block!r}"
            )
        self.block = block
        if not scores:
            raise DataValidationError("scores must contain at least one horizon step")
        self.scores: dict[int, NDArray[np.float64]] = {}
        for raw_step, values in scores.items():
            step = _step_id(raw_step)
            self.scores[step] = _score_vector(values, step, ordered=block is not None)
        counts = {step: len(arr) for step, arr in self.scores.items()}
        if len(set(counts.values())) != 1:
            raise DataValidationError(
                f"every horizon step must carry the same number of calibration scores, got {counts}"
            )
        self._n = next(iter(counts.values()))
        if self._n == 0:
            raise DataValidationError("every horizon step needs at least one score")
        if block is not None:
            if self._n < block:
                raise DataValidationError(
                    f"block calibration needs at least {block} complete folds, got {self._n}"
                )
            self._m = self._n // block
            self._block_scores: dict[int, NDArray[np.float64]] = {
                step: np.sort(arr[: self._m * block].reshape(self._m, block).max(axis=1))
                for step, arr in self.scores.items()
            }
        else:
            self._m = self._n
            self._block_scores = {}

    @classmethod
    def from_backtest(
        cls,
        result: BacktestResult,
        model: str,
        level: float = 0.9,
        strict: bool = True,
        *,
        block: int | None = None,
    ) -> ConformalCalibrator:
        """Calibrate from a walk-forward backtest result.

        Args:
            result: The backtest output whose ``predictions`` frame holds one
                row per (fold, horizon step, model).
            model: The model name to calibrate; must be present in the result.
            level: Default coverage level, strictly between 0 and 1.
            strict: Raise on unattainable levels instead of falling back.
            block: Block length for block calibration (ADR 0009); ``None`` is
                plain split conformal. The residuals are read in fold order,
                which is the order the blocks group.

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
        _check_grid(result, subset)
        scores: dict[int, NDArray[np.float64]] = {}
        for step in range(1, result.config.horizon + 1):
            group = subset[subset["horizon"] == step].sort_values("fold")
            # The constructor rejects non-finite residuals, including overflow.
            with np.errstate(over="ignore", invalid="ignore"):
                scores[step] = np.abs(
                    group["y_true"].to_numpy(dtype="float64")
                    - group["y_pred"].to_numpy(dtype="float64")
                )
        return cls(scores, level=level, strict=strict, block=block)

    # -- core queries ------------------------------------------------------

    @property
    def n_folds(self) -> int:
        """Number of calibration scores behind every horizon step."""
        return self._n

    @property
    def n_blocks(self) -> int | None:
        """Number of complete block units, or ``None`` in split mode."""
        return None if self.block is None else self._m

    @property
    def steps(self) -> tuple[int, ...]:
        """Horizon steps covered, in ascending order."""
        return tuple(sorted(self.scores))

    def _resolved(self, m: int, level: float) -> tuple[float, int, bool]:
        """Resolve a requested level to (score, position, degraded).

        The caller passes the effective unit count: ``n`` scores in split
        mode, ``m`` block maxima in block mode. The math is identical —
        only the unit changes.

        Raises:
            DataValidationError: In strict mode when ``level`` exceeds the
                sample's attainable ceiling ``m / (m + 1)``.
        """
        k = quantile_index(m, level)
        if k > m:
            if self.strict:
                ceiling = m / (m + 1)
                unit = (
                    f"{m} calibration blocks"
                    if self.block is not None
                    else f"{m} calibration scores"
                )
                raise DataValidationError(
                    f"level {level} is not attainable from {unit}: the finite-sample "
                    f"ceiling is {ceiling:.6f} (m / (m + 1)). Add more folds or pass "
                    "strict=False to fall back to the largest observed score"
                )
            return float(m), m, True
        return float(k), k, False

    def half_width(self, step: int, level: float | None = None) -> float:
        """Conformal half-width for one horizon step.

        In block mode the quantile runs over the block maxima: the
        ``k``-th smallest block score, whose coverage statement is about a
        fresh block of :attr:`block` consecutive folds (ADR 0009).

        Args:
            step: One-based horizon step; must be covered by the calibrator.
            level: Coverage level for this query; defaults to the
                calibrator's stored level.

        Returns:
            The non-negative half-width: the ``k``-th smallest score at that
            step — of the folded residuals in split mode, of the block
            maxima in block mode.

        Raises:
            DataValidationError: If the step is unknown, or the level is
                unattainable in strict mode.
        """
        step = _step_id(step)
        if step not in self.scores:
            known = ", ".join(str(s) for s in self.steps)
            raise DataValidationError(f"step {step} is not calibrated; calibrated steps: {known}")
        chosen_level = self.level if level is None else validate_level(level)
        score, _k, _degraded = self._resolved(self._m, chosen_level)
        source = self._block_scores if self.block is not None else self.scores
        return float(source[step][int(score) - 1])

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
                horizon, a point or bound is non-finite, or the level is
                unattainable in strict mode.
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
        if not np.isfinite(values).all():
            raise DataValidationError("point forecast must be finite")
        with np.errstate(over="ignore"):
            lower, upper = values - widths, values + widths
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise DataValidationError("interval bounds must be finite")
        return lower, upper

    # -- reporting ---------------------------------------------------------

    def summary(self, level: float | None = None) -> pd.DataFrame:
        """One row per horizon step with its half-width.

        Args:
            level: Coverage level for the reported half-widths; defaults to
                the calibrator's stored level.

        Returns:
            A frame with columns ``step`` (1-based), ``n_folds``,
            ``n_blocks`` (``None`` in split mode), ``half_width``, and
            ``level``.
        """
        chosen_level = self.level if level is None else validate_level(level)
        rows = [
            {
                "step": step,
                "n_folds": self._n,
                "n_blocks": self.n_blocks,
                "half_width": self.half_width(step, chosen_level),
                "level": chosen_level,
            }
            for step in self.steps
        ]
        return pd.DataFrame(rows, columns=["step", "n_folds", "n_blocks", "half_width", "level"])

    def diagnose(self, level: float | None = None) -> dict[str, object]:
        """The numbers a reader needs to judge the interval.

        Returns the nominal level, the finite-sample quantile position, the
        calibration-set coverage the position implies, and whether the
        level had to be degraded. The calibration-set coverage is the
        fraction of calibration units inside the interval — folds in split
        mode, complete blocks in block mode — and with the corrected
        quantile position it is ``k / n`` (or ``k / m``), which sits at or
        above the nominal level by construction. It is a sanity check of
        the arithmetic, not a substitute for a held-out evaluation — an
        autocorrelated series can still cover a fresh origin less often
        than the calibration set suggests.

        Args:
            level: Coverage level to diagnose; defaults to the calibrator's
                stored level.

        Returns:
            A dict with ``level``, ``alpha``, ``n_scores``, ``block``,
            ``n_blocks`` (``None`` in split mode), ``quantile_index``,
            ``calibration_coverage``, and ``degraded`` (with a
            ``degradation_note`` when degraded).

        Raises:
            DataValidationError: If the level is unattainable in strict mode.
        """
        chosen_level = self.level if level is None else validate_level(level)
        score, k, degraded = self._resolved(self._m, chosen_level)
        report: dict[str, object] = {
            "level": chosen_level,
            "alpha": round(1.0 - chosen_level, 12),
            "n_scores": self._n,
            "block": self.block,
            "n_blocks": self.n_blocks,
            "quantile_index": k,
            "calibration_coverage": score / self._m,
            "degraded": degraded,
        }
        if degraded:
            unit_note = (
                "the largest observed block score"
                if self.block is not None
                else "the largest observed score"
            )
            report["degradation_note"] = (
                f"level {chosen_level} exceeds the attainable ceiling "
                f"{self._m / (self._m + 1):.6f}; the interval falls back to "
                f"{unit_note} and no longer guarantees the nominal coverage"
            )
        return report
