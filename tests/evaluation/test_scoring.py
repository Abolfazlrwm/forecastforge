"""Tests for the proper scoring rules module.

Every rule is tested against hand-computed literal values — a test that
re-derives the implementation's own expression would prove nothing. The
CRPS tests lean on two closed forms chosen because their arithmetic is
checkable on paper: a degenerate (point-mass) forecast, whose truncated-
grid value the module docstring states exactly, and the uniform
distribution, whose CRPS is ``((y - a)^3 + (b - y)^3) / (3 (b - a)^2)`` for
``y`` inside ``(a, b)`` and ``(b - a) / 3 + (y - b)`` for ``y`` above ``b``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.conformal import ConformalCalibrator
from forecastforge.evaluation.metrics import interval_coverage
from forecastforge.evaluation.scoring import (
    IntervalScore,
    coverage_breakdown,
    crps_from_quantiles,
    interval_score,
    pinball_loss,
)
from forecastforge.models import Naive

# -- pinball_loss ------------------------------------------------------------


@pytest.mark.parametrize(
    ("y", "q", "tau", "expected"),
    [
        (10.0, 10.0, 0.5, 0.0),  # a perfect quantile forecast scores zero
        (10.0, 8.0, 0.9, 1.8),  # under-prediction pays tau * |u|
        (10.0, 12.0, 0.9, 0.2),  # over-prediction pays (1 - tau) * |u|
        (10.0, 8.0, 0.1, 0.2),  # mirrored at tau = 0.1
        (10.0, 12.0, 0.1, 1.8),
    ],
)
def test_pinball_loss_matches_hand_computed_values(
    y: float, q: float, tau: float, expected: float
) -> None:
    assert pinball_loss([y], [q], tau) == pytest.approx(expected)


def test_pinball_loss_is_the_mean_over_observations() -> None:
    # (1.8 + 0.2) / 2 — the asymmetry of tau = 0.9 in one number.
    assert pinball_loss([10.0, 10.0], [8.0, 12.0], 0.9) == pytest.approx(1.0)


def test_pinball_loss_rewards_the_higher_quantile_for_lying_high() -> None:
    # At tau = 0.99 over-prediction is nearly free (1% of the error), while
    # under-prediction costs 99x that — the promise a 0.99-quantile makes.
    under = pinball_loss([100.0], [90.0], 0.99)
    over = pinball_loss([100.0], [110.0], 0.99)
    assert under == pytest.approx(9.9)
    assert over == pytest.approx(0.1)
    assert under / over == pytest.approx(99.0)


@pytest.mark.parametrize("tau", [0.0, 1.0, -0.1, 1.1])
def test_pinball_loss_rejects_out_of_range_levels(tau: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        pinball_loss([1.0], [1.0], tau)


def test_pinball_loss_rejects_mismatched_lengths() -> None:
    with pytest.raises(DataValidationError, match="same length"):
        pinball_loss([1.0, 2.0], [1.0], 0.5)


def test_pinball_loss_rejects_empty_inputs() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        pinball_loss([], [], 0.5)


# -- interval_score ----------------------------------------------------------


def test_interval_score_of_a_calibrated_interval_is_its_width() -> None:
    # y inside [8, 12] at level 0.9: IS = width = 4, no penalty term.
    result = interval_score([10.0], [8.0], [12.0], 0.9)
    assert result.score == pytest.approx(4.0)
    assert result.coverage_pct == pytest.approx(100.0)
    assert result.mean_width == pytest.approx(4.0)
    assert result.level == pytest.approx(0.9)
    assert result.alpha == pytest.approx(0.1)
    assert result.n_observations == 1


def test_interval_score_penalizes_a_miss_by_two_over_alpha() -> None:
    # y = 5 sits 3 units below the band: IS = 4 + (2 / 0.1) * 3 = 64.
    below = interval_score([5.0], [8.0], [12.0], 0.9)
    # y = 15 sits 3 units above it: the penalty is symmetric.
    above = interval_score([15.0], [8.0], [12.0], 0.9)
    assert below.score == pytest.approx(64.0)
    assert above.score == pytest.approx(64.0)


def test_interval_score_averages_across_observations() -> None:
    result = interval_score([10.0, 15.0], [8.0, 8.0], [12.0, 12.0], 0.9)
    assert result.score == pytest.approx((4.0 + 64.0) / 2)
    assert result.coverage_pct == pytest.approx(50.0)
    assert result.mean_width == pytest.approx(4.0)
    assert result.n_observations == 2


def test_interval_score_counts_boundary_outcomes_as_inside() -> None:
    # y on a bound is covered, matching interval_coverage's convention.
    result = interval_score([8.0, 12.0], [8.0, 8.0], [12.0, 12.0], 0.9)
    assert result.coverage_pct == pytest.approx(100.0)
    assert result.score == pytest.approx(4.0)


def test_interval_score_penalty_scales_with_the_level() -> None:
    # level 0.5 -> alpha 0.5 -> factor 4: y = 0 is 2 units below [2, 4],
    # IS = 2 + 4 * 2 = 10.
    result = interval_score([0.0], [2.0], [4.0], 0.5)
    assert result.score == pytest.approx(10.0)
    assert result.alpha == pytest.approx(0.5)


def test_interval_score_sharpens_when_coverage_holds() -> None:
    # The property proper scoring exists for: two intervals at the same
    # level and the same realized coverage — the sharper one must score
    # strictly better (lower).
    wide = interval_score([10.0, 10.0], [0.0, 0.0], [20.0, 20.0], 0.9)
    sharp = interval_score([10.0, 10.0], [8.0, 8.0], [12.0, 12.0], 0.9)
    assert wide.coverage_pct == sharp.coverage_pct == pytest.approx(100.0)
    assert sharp.score < wide.score


def test_interval_score_as_dict_drops_the_sample_count() -> None:
    values = interval_score([10.0], [8.0], [12.0], 0.9).as_dict()
    assert set(values) == {"score", "level", "alpha", "coverage_pct", "mean_width"}
    assert IntervalScore.__slots__ is not None  # the dataclass stays slot-based


@pytest.mark.parametrize("level", [0.0, 1.0, -0.2, 1.2])
def test_interval_score_rejects_out_of_range_levels(level: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        interval_score([1.0], [0.0], [2.0], level)


def test_interval_score_rejects_inverted_bounds() -> None:
    with pytest.raises(DataValidationError, match="lower bound exceeds upper bound"):
        interval_score([1.0], [3.0], [2.0], 0.9)


def test_interval_score_rejects_mismatched_upper() -> None:
    with pytest.raises(DataValidationError, match="same length"):
        interval_score([1.0, 2.0], [0.0, 0.0], [2.0], 0.9)


def test_interval_score_rejects_empty_inputs() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        interval_score([], [], [], 0.9)


# -- coverage_breakdown ------------------------------------------------------


def test_coverage_breakdown_splits_the_two_tails() -> None:
    # Three covered, one above the band; the single percentage cannot say
    # which tail failed, the breakdown can.
    result = coverage_breakdown(
        [10.0, 10.0, 10.0, 13.0], [9.0, 9.0, 9.0, 11.0], [11.0, 11.0, 11.0, 12.0]
    )
    assert result.inside_pct == pytest.approx(75.0)
    assert result.below_lower_pct == pytest.approx(0.0)
    assert result.above_upper_pct == pytest.approx(25.0)
    assert result.n_observations == 4


def test_coverage_breakdown_counts_boundary_outcomes_as_inside() -> None:
    result = coverage_breakdown([9.0, 11.0, 15.0], [9.0, 9.0, 9.0], [11.0, 11.0, 11.0])
    assert result.inside_pct == pytest.approx(2.0 / 3 * 100.0)
    assert result.below_lower_pct == pytest.approx(0.0)
    assert result.above_upper_pct == pytest.approx(1.0 / 3 * 100.0)


def test_coverage_breakdown_exposes_one_sided_bias() -> None:
    # Every miss is upward: interval_coverage says 0%, the breakdown says
    # the bias lives in the upper tail alone.
    result = coverage_breakdown([12.0, 13.0, 14.0, 15.0], [9.0, 9.0, 9.0, 9.0], [11.0] * 4)
    assert result.inside_pct == pytest.approx(0.0)
    assert result.above_upper_pct == pytest.approx(100.0)
    assert result.below_lower_pct == pytest.approx(0.0)


def test_coverage_breakdown_agrees_with_interval_coverage() -> None:
    y = [10.0, 5.0, 15.0, 10.0]
    lower = [8.0, 8.0, 8.0, 8.0]
    upper = [12.0, 12.0, 12.0, 12.0]
    result = coverage_breakdown(y, lower, upper)
    assert result.inside_pct == pytest.approx(interval_coverage(y, lower, upper))
    assert result.inside_pct + result.below_lower_pct + result.above_upper_pct == pytest.approx(
        100.0
    )


def test_coverage_breakdown_as_dict_drops_the_sample_count() -> None:
    values = coverage_breakdown([10.0], [9.0], [11.0]).as_dict()
    assert set(values) == {"inside_pct", "below_lower_pct", "above_upper_pct"}


def test_coverage_breakdown_rejects_inverted_bounds() -> None:
    with pytest.raises(DataValidationError, match="lower bound exceeds upper bound"):
        coverage_breakdown([1.0], [3.0], [2.0])


def test_coverage_breakdown_rejects_empty_inputs() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        coverage_breakdown([], [], [])


# -- crps_from_quantiles ------------------------------------------------------


def test_crps_of_a_degenerate_forecast_on_a_truncated_grid_is_exact() -> None:
    # A point mass at c = 5 has q_tau = 5 for every tau, so the integrand is
    # linear in tau and the trapezoid rule is exact: for y = 10 > c,
    # CRPS = 2 * (y - c) * (0.9^2 - 0.1^2) / 2 = 5 * 0.8 = 4.
    assert crps_from_quantiles([10.0], [[5.0, 5.0, 5.0]], [0.1, 0.3, 0.9]) == pytest.approx(4.0)


def test_crps_of_a_degenerate_forecast_below_the_outcome_mirrors() -> None:
    # y = 3 < c = 5: rho = 2 * (1 - tau), integral over [0.1, 0.9] is 0.8,
    # CRPS = 2 * 0.8 = 1.6.
    assert crps_from_quantiles([3.0], [[5.0, 5.0]], [0.1, 0.9]) == pytest.approx(1.6)


def test_crps_of_a_degenerate_forecast_converges_to_the_absolute_error() -> None:
    # A point mass at c = 5 scored on [0.001, 0.999] returns exactly
    # 2 * 5 * (0.999^2 - 0.001^2) / 2 = 4.99 — the deficit of the truncated
    # tails — and the true CRPS |y - c| = 5 is the limit as the grid closes
    # in on 0 and 1.
    taus = np.linspace(0.001, 0.999, 999)
    assert crps_from_quantiles([10.0], np.full((1, 999), 5.0), taus) == pytest.approx(
        4.99, rel=1e-6
    )


def test_crps_of_a_uniform_forecast_matches_the_closed_form_inside() -> None:
    # CRPS(U(0, 10), 5) = (5^3 + 5^3) / (3 * 100) = 250 / 300 = 5/6.
    taus = np.linspace(0.001, 0.999, 999)
    grid = np.linspace(0.001, 0.999, 999) * 10.0  # the quantiles of U(0, 10)
    assert crps_from_quantiles([5.0], grid[None, :], taus) == pytest.approx(5.0 / 6.0, rel=1e-3)


def test_crps_of_a_uniform_forecast_matches_the_closed_form_above() -> None:
    # For y above b: CRPS(U(0, 10), 12) = (10 / 3) + (12 - 10) = 16/3.
    taus = np.linspace(0.001, 0.999, 999)
    grid = np.linspace(0.001, 0.999, 999) * 10.0
    assert crps_from_quantiles([12.0], grid[None, :], taus) == pytest.approx(16.0 / 3.0, rel=1e-3)


def test_crps_refines_downward_as_the_grid_thickens() -> None:
    # Missing probability mass costs score: a 3-point grid under a point
    # mass must score below the same forecast on a 999-point grid, and the
    # fine grid lands on the exact truncated-grid value 4.99.
    coarse = crps_from_quantiles([10.0], [[5.0, 5.0, 5.0]], [0.1, 0.3, 0.9])
    fine = crps_from_quantiles([10.0], np.full((1, 999), 5.0), np.linspace(0.001, 0.999, 999))
    assert coarse < fine
    assert fine == pytest.approx(4.99, rel=1e-6)


def test_crps_averages_across_observations() -> None:
    # Two independent point-mass forecasts: (4.0 + 1.6) / 2 = 2.8, using the
    # truncated-grid literals from the two tests above.
    quantiles = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])
    assert crps_from_quantiles([10.0, 3.0], quantiles, [0.1, 0.3, 0.9]) == pytest.approx(2.8)


def test_crps_is_zero_for_a_perfect_degenerate_forecast() -> None:
    # q = y everywhere: every pinball term vanishes on any grid.
    assert crps_from_quantiles([7.0], [[7.0, 7.0, 7.0]], [0.1, 0.5, 0.9]) == pytest.approx(0.0)


def test_crps_rejects_a_single_tau() -> None:
    with pytest.raises(DataValidationError, match="at least two levels"):
        crps_from_quantiles([1.0], [[0.5]], [0.5])


def test_crps_rejects_unsorted_taus() -> None:
    with pytest.raises(DataValidationError, match="strictly increasing"):
        crps_from_quantiles([1.0], [[0.5, 0.5]], [0.5, 0.4])


def test_crps_rejects_duplicate_taus() -> None:
    with pytest.raises(DataValidationError, match="strictly increasing"):
        crps_from_quantiles([1.0], [[0.5, 0.5]], [0.4, 0.4])


@pytest.mark.parametrize("edge", [0.0, 1.0, -0.1, 1.1])
def test_crps_rejects_out_of_range_taus(edge: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        crps_from_quantiles([1.0], [[0.5, 0.5]], [0.25, edge])


def test_crps_rejects_a_1d_quantile_array() -> None:
    with pytest.raises(DataValidationError, match="2-D array"):
        crps_from_quantiles([1.0, 2.0], [0.5, 0.5], [0.25, 0.75])


def test_crps_rejects_a_row_count_mismatch() -> None:
    with pytest.raises(DataValidationError, match="one row per y_true"):
        crps_from_quantiles([1.0, 2.0], [[0.5, 0.5]], [0.25, 0.75])


def test_crps_rejects_a_column_count_mismatch() -> None:
    with pytest.raises(DataValidationError, match="one level per quantile column"):
        crps_from_quantiles([1.0], [[0.5, 0.5]], [0.25, 0.5, 0.75])


# -- wiring with the conformal surface ----------------------------------------


def test_interval_score_and_breakdown_score_calibrator_bounds() -> None:
    """The literal 1..10 calibrator at level 0.9 has half_width 10.

    Forecasts 50 and 60 therefore carry bounds [40, 60] and [50, 70]. The
    outcome 55 lands inside the first, 75 misses 5 units above the second:
    scores 20 + (2/0.1) * 5 = 120, mean 70, coverage 50% in the upper tail.
    """
    calibrator = ConformalCalibrator({1: np.arange(1.0, 11.0)}, level=0.9)
    half = calibrator.half_width(1)
    assert half == pytest.approx(10.0)
    predictions = np.array([50.0, 60.0])
    lower = predictions - half
    upper = predictions + half
    result = interval_score([55.0, 75.0], lower, upper, 0.9)
    assert result.coverage_pct == pytest.approx(50.0)
    assert result.mean_width == pytest.approx(20.0)
    assert result.score == pytest.approx(70.0)
    breakdown = coverage_breakdown([55.0, 75.0], lower, upper)
    assert breakdown.above_upper_pct == pytest.approx(50.0)
    assert breakdown.below_lower_pct == pytest.approx(0.0)


def test_crps_scores_the_quantile_grid_implied_by_calibrator_levels() -> None:
    """Levels 0.5, 0.8, 0.9 on scores 1..10 give half-widths 6, 9, 10.

    The symmetric bounds at level L imply marginal quantiles at
    tau = (1 - L) / 2 and tau = (1 + L) / 2, so the grid reads
    taus [0.05, 0.1, 0.25, 0.75, 0.9, 0.95] against
    quantiles [40, 41, 44, 56, 59, 60] for the forecast 50. Hand-computed
    trapezoid of the pinball integrand sums to 1.18, CRPS = 2.36.
    """
    calibrator = ConformalCalibrator({1: np.arange(1.0, 11.0)}, level=0.9)
    levels = (0.5, 0.8, 0.9)
    half_widths = [calibrator.half_width(1, level) for level in levels]
    assert half_widths == pytest.approx([6.0, 9.0, 10.0])
    forecast = 50.0
    taus: list[float] = []
    quantiles: list[float] = []
    for level, half in zip(levels, half_widths, strict=True):
        taus.extend([(1.0 - level) / 2.0, (1.0 + level) / 2.0])
        quantiles.extend([forecast - half, forecast + half])
    order = np.argsort(taus)
    taus_arr = np.asarray(taus)[order]
    quantiles_arr = np.asarray(quantiles)[order]
    np.testing.assert_allclose(taus_arr, [0.05, 0.1, 0.25, 0.75, 0.9, 0.95])
    np.testing.assert_allclose(quantiles_arr, [40.0, 41.0, 44.0, 56.0, 59.0, 60.0])
    assert crps_from_quantiles([55.0], quantiles_arr[None, :], taus_arr) == pytest.approx(2.36)


def test_scoring_wiring_over_a_real_backtest(synthetic_close: pd.Series) -> None:
    """End to end: backtest -> calibrator -> scored bounds on the same folds.

    The bounds the calibrator produces for each horizon step are scored
    against the frame the backtester wrote; the structural claims are that
    coverage lands inside (0, 100] and that the interval score is bounded
    below by the mean width, because the score is width plus a non-negative
    penalty.
    """
    result = WalkForwardBacktester(BacktestConfig(horizon=3, initial_train=120, step=30)).run(
        synthetic_close, {"naive": Naive(horizon=3)}
    )
    calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.9)
    subset = result.predictions[result.predictions["model"] == "naive"]
    for step in calibrator.steps:
        step_frame = subset[subset["horizon"] == step]
        y_true = step_frame["y_true"].to_numpy(dtype="float64")
        y_pred = step_frame["y_pred"].to_numpy(dtype="float64")
        half = calibrator.half_width(step)
        scored = interval_score(y_true, y_pred - half, y_pred + half, 0.9)
        assert 0.0 < scored.coverage_pct <= 100.0
        assert scored.score >= scored.mean_width
        breakdown = coverage_breakdown(y_true, y_pred - half, y_pred + half)
        assert breakdown.inside_pct == pytest.approx(scored.coverage_pct)
