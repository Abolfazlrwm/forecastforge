"""Tests for the conformal calibration module.

The quantile arithmetic is tested against hand-computed literal values — a
test that recomputes ``ceil((n+1) * level)`` with the same expression as the
implementation would prove nothing. The wiring tests (residual extraction
from a backtest frame, level resolution, diagnostics) check structure and
ordering rather than re-deriving the same formula.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.conformal import (
    ConformalCalibrator,
    quantile_index,
    validate_level,
)
from forecastforge.models import Naive

# -- quantile_index ---------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "level", "expected"),
    [
        (10, 0.9, 10),  # ceil(11 * 0.9) = ceil(9.9)
        (10, 0.8, 9),  # ceil(11 * 0.8) = ceil(8.8)
        (10, 0.5, 6),  # ceil(11 * 0.5) = ceil(5.5)
        (1, 0.5, 1),  # ceil(2 * 0.5) = 1.0, exactly
        (19, 0.95, 19),  # ceil(20 * 0.95) = 19.0, exactly attainable
        (100, 0.99, 100),  # ceil(101 * 0.99) = ceil(99.99)
        (2, 0.34, 2),  # ceil(3 * 0.34) = ceil(1.02) = 2
    ],
)
def test_quantile_index_matches_hand_computed_values(n: int, level: float, expected: int) -> None:
    assert quantile_index(n, level) == expected


def test_quantile_index_always_rounds_up() -> None:
    # The ceiling is the guarantee: 3 * 0.5 = 1.5 must become 2, never 1.
    assert quantile_index(2, 0.5) == 2


@pytest.mark.parametrize("n", [0, -1, -10])
def test_quantile_index_rejects_non_positive_n(n: int) -> None:
    with pytest.raises(DataValidationError, match="n must be positive"):
        quantile_index(n, 0.9)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1])
def test_quantile_index_rejects_out_of_range_levels(level: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        quantile_index(10, level)


def test_validate_level_passes_floats_through() -> None:
    assert validate_level("0.9") == 0.9  # string levels are coerced
    assert validate_level(0.99) == 0.99


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5, -0.5])
def test_validate_level_rejects_out_of_range_levels(level: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        validate_level(level)


# -- construction -----------------------------------------------------------


def _step_scores(step: int) -> list[float]:
    """Ten literal absolute residuals for one step: step, 2*step, ..., 10*step.

    Multiples of the step index keep every step's score set distinct while
    the largest score of step ``h`` stays a hand-checkable ``10 * h``.
    """
    return [float(i + 1) * step for i in range(10)]


def test_calibrator_stores_scores_sorted_per_step() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    # 1..10 in any input order must land sorted: [1, 2, ..., 10].
    np.testing.assert_array_equal(calibrator.scores[1], np.arange(1.0, 11.0))


def test_calibrator_reports_n_and_steps() -> None:
    calibrator = ConformalCalibrator(
        {2: np.array(_step_scores(2)), 1: np.array(_step_scores(1))}, level=0.9
    )
    assert calibrator.n_folds == 10
    assert calibrator.steps == (1, 2)


def test_calibrator_rejects_empty_score_map() -> None:
    with pytest.raises(DataValidationError, match="at least one horizon step"):
        ConformalCalibrator({}, level=0.9)


def test_calibrator_rejects_ragged_steps() -> None:
    scores = {1: np.arange(5.0), 2: np.arange(6.0)}
    with pytest.raises(DataValidationError, match="same number of calibration scores"):
        ConformalCalibrator(scores, level=0.9)


def test_calibrator_rejects_non_finite_scores() -> None:
    scores = {1: np.array([1.0, np.nan, 3.0, 4.0, 5.0])}
    with pytest.raises(DataValidationError, match="non-finite"):
        ConformalCalibrator(scores, level=0.9)


# -- half-width queries -----------------------------------------------------


def test_half_width_is_the_hand_computed_conformal_quantile() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    # n=10 at level 0.9 -> k = ceil(11 * 0.9) = 10 -> the 10th smallest score.
    assert calibrator.half_width(1) == 10.0


def test_half_width_at_another_level_comes_from_the_same_scores() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    # n=10 at level 0.8 -> k = ceil(11 * 0.8) = 9 -> the 9th smallest score.
    assert calibrator.half_width(1, 0.8) == 9.0
    # The stored default level is untouched by an explicit query.
    assert calibrator.half_width(1) == 10.0


def test_half_widths_grow_strictly_with_level() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.5)
    # k = 6, 9, 10 for levels 0.5, 0.8, 0.9 with n = 10.
    assert calibrator.half_width(1, 0.5) == 6.0
    assert calibrator.half_width(1, 0.8) == 9.0
    assert calibrator.half_width(1, 0.9) == 10.0


def test_half_width_rejects_unknown_steps() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    with pytest.raises(DataValidationError, match="not calibrated"):
        calibrator.half_width(2)


# -- strict mode ------------------------------------------------------------


def test_strict_mode_raises_on_unattainable_levels() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    # n=10: the finite-sample ceiling is 10/11 = 0.909..., so 0.95 cannot be
    # guaranteed and strict mode refuses rather than publish a false number.
    with pytest.raises(DataValidationError, match="not attainable from 10"):
        calibrator.half_width(1, 0.95)


def test_lenient_mode_falls_back_to_the_largest_score() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9, strict=False)
    assert calibrator.half_width(1, 0.95) == 10.0  # the max of 1..10
    report = calibrator.diagnose(0.95)
    assert report["degraded"] is True
    assert "0.909" in str(report["degradation_note"])


def test_strict_flag_propagates_from_the_constructor() -> None:
    strict = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9, strict=True)
    with pytest.raises(DataValidationError):
        strict.diagnose(0.95)


# -- bounds -----------------------------------------------------------------


def test_bounds_are_symmetric_around_the_point_forecast() -> None:
    calibrator = ConformalCalibrator(
        {1: np.array(_step_scores(1)), 2: np.array(_step_scores(2))}, level=0.9
    )
    point = np.array([100.0, 200.0])
    lower, upper = calibrator.bounds(point)
    # Level 0.9 with n=10 -> k=10 -> each step's max score: 10 and 20.
    np.testing.assert_array_equal(lower, np.array([90.0, 180.0]))
    np.testing.assert_array_equal(upper, np.array([110.0, 220.0]))
    np.testing.assert_allclose(lower + upper, 2 * point)


def test_bounds_reject_a_mismatched_horizon() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    with pytest.raises(DataValidationError, match="covers 1 step"):
        calibrator.bounds(np.array([1.0, 2.0]))


def test_bounds_accept_a_pandas_series() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    lower, upper = calibrator.bounds(pd.Series([100.0]))
    assert float(lower[0]) == 90.0
    assert float(upper[0]) == 110.0


# -- diagnostics ------------------------------------------------------------


def test_diagnose_reports_the_finite_sample_math() -> None:
    calibrator = ConformalCalibrator({1: np.array(_step_scores(1))}, level=0.9)
    report = calibrator.diagnose()
    assert report["level"] == 0.9
    assert report["alpha"] == 0.1
    assert report["n_scores"] == 10
    assert report["quantile_index"] == 10  # ceil(11 * 0.9)
    # k / n: the calibration-set coverage implied by the quantile position.
    assert report["calibration_coverage"] == pytest.approx(10 / 10)
    assert report["degraded"] is False
    assert "degradation_note" not in report


def test_summary_frame_has_one_row_per_step() -> None:
    calibrator = ConformalCalibrator(
        {1: np.array(_step_scores(1)), 2: np.array(_step_scores(2))}, level=0.8
    )
    frame = calibrator.summary()
    assert list(frame.columns) == ["step", "n_folds", "n_blocks", "half_width", "level"]
    assert frame["step"].tolist() == [1, 2]
    assert (frame["n_folds"] == 10).all()
    assert (frame["n_blocks"].isna()).all()  # split mode: no block units
    assert (frame["level"] == 0.8).all()
    # n=10 at 0.8 -> k=9 -> step h's 9th smallest score: the 9th of
    # [h, 2h, ..., 10h] is 9h.
    assert frame["half_width"].tolist() == [9.0, 18.0]


# -- from_backtest wiring ---------------------------------------------------


def test_from_backtest_extracts_per_step_residuals(
    synthetic_close: pd.Series,
) -> None:
    series = synthetic_close
    result = WalkForwardBacktester(BacktestConfig(horizon=3, initial_train=120, step=30)).run(
        series, {"naive": Naive(horizon=3)}
    )
    calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.9)

    assert calibrator.n_folds == 16
    assert calibrator.steps == (1, 2, 3)

    # The wiring claim: each step's scores are that step's |y_true - y_pred|
    # across folds. Checked against the frame directly, step 2.
    subset = result.predictions[result.predictions["model"] == "naive"]
    step_two = subset[subset["horizon"] == 2]
    residuals = np.sort(
        np.abs(
            step_two["y_true"].to_numpy(dtype="float64")
            - step_two["y_pred"].to_numpy(dtype="float64")
        )
    )
    # k = ceil(17 * 0.9) = 16 -> the 16th smallest residual (index 15).
    assert calibrator.half_width(2) == pytest.approx(residuals[15])


def test_from_backtest_rejects_unknown_models(synthetic_close: pd.Series) -> None:
    result = WalkForwardBacktester(BacktestConfig(horizon=2, initial_train=120, step=60)).run(
        synthetic_close, {"naive": Naive(horizon=2)}
    )
    with pytest.raises(DataValidationError, match="'ghost' is not in this result"):
        ConformalCalibrator.from_backtest(result, "ghost")


def test_from_backtest_strict_guarde_answers_level_0_9(synthetic_close: pd.Series) -> None:
    """16 folds at level 0.9: k = ceil(17 * 0.9) = 16, exactly attainable."""
    result = WalkForwardBacktester(BacktestConfig(horizon=3, initial_train=120, step=30)).run(
        synthetic_close, {"naive": Naive(horizon=3)}
    )
    calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.9)
    assert calibrator.diagnose()["degraded"] is False
    with pytest.raises(DataValidationError, match="not attainable from 16"):
        calibrator.half_width(1, 0.95)  # ceil(17 * 0.95) = 17 > 16


# -- block mode: dependent residuals as block units (ADR 0009) ---------------


def _ordered_scores(step: int) -> list[float]:
    """Ten ordered absolute residuals: step, 2*step, ..., 10*step.

    The order is the fold order the blocks read; the ascending values make
    every hand-computed block maximum a literal.
    """
    return [float(i + 1) * step for i in range(10)]


def test_block_mode_groups_consecutive_folds_into_block_maxima() -> None:
    calibrator = ConformalCalibrator({1: np.array(_ordered_scores(1))}, level=0.8, block=2)
    assert calibrator.block == 2
    assert calibrator.n_blocks == 5
    assert calibrator.n_folds == 10
    # The stored scores stay in fold order — the order the blocks read.
    np.testing.assert_array_equal(calibrator.scores[1], np.arange(1.0, 11.0))
    # Blocks of two consecutive folds: [1,2],[3,4],[5,6],[7,8],[9,10]
    # -> maxima [2,4,6,8,10]; level 0.8 -> k = ceil(6 * 0.8) = 5 -> 10.
    assert calibrator.half_width(1) == 10.0


def test_block_half_width_at_a_lower_level_is_hand_computed() -> None:
    calibrator = ConformalCalibrator({1: np.array(_ordered_scores(1))}, level=0.5, block=2)
    # m=5 block maxima [2,4,6,8,10]; level 0.5 -> k = ceil(6 * 0.5) = 3 -> 6.
    assert calibrator.half_width(1) == 6.0


def test_block_mode_keeps_the_trailing_partial_block_out() -> None:
    calibrator = ConformalCalibrator(
        {1: np.array([float(i + 1) for i in range(11)])}, level=0.8, block=2
    )
    # 11 scores, blocks of two: five complete blocks, the lone [11] dropped.
    assert calibrator.n_folds == 11
    assert calibrator.n_blocks == 5
    assert calibrator.half_width(1) == 10.0


def test_block_mode_rejects_a_block_larger_than_the_sample() -> None:
    with pytest.raises(DataValidationError, match="at least 12 complete folds, got 10"):
        ConformalCalibrator({1: np.array(_ordered_scores(1))}, level=0.9, block=12)


@pytest.mark.parametrize("bad_block", [1, 0, -3, 1.5, "3", True])
def test_block_mode_rejects_invalid_block_lengths(bad_block: object) -> None:
    with pytest.raises(DataValidationError, match="at least 2 consecutive folds"):
        ConformalCalibrator({1: np.array(_ordered_scores(1))}, block=bad_block)


def test_block_ceiling_guard_names_the_blocks() -> None:
    calibrator = ConformalCalibrator({1: np.array(_ordered_scores(1))}, level=0.9, block=2)
    # m=5 blocks: the ceiling is 5/6 = 0.833, so 0.9 is unattainable in
    # strict mode and the message names blocks, not scores.
    with pytest.raises(DataValidationError, match="not attainable from 5 calibration blocks"):
        calibrator.half_width(1)


def test_block_lenient_mode_falls_back_to_the_largest_block() -> None:
    calibrator = ConformalCalibrator(
        {1: np.array(_ordered_scores(1))}, level=0.9, strict=False, block=2
    )
    assert calibrator.half_width(1) == 10.0
    report = calibrator.diagnose()
    assert report["degraded"] is True
    assert "largest observed block score" in report["degradation_note"]


def test_block_diagnose_reports_the_block_facts() -> None:
    calibrator = ConformalCalibrator(
        {1: np.array(_ordered_scores(1)), 2: np.array(_ordered_scores(2))},
        level=0.8,
        block=2,
    )
    report = calibrator.diagnose()
    assert report["n_scores"] == 10
    assert report["block"] == 2
    assert report["n_blocks"] == 5
    assert report["quantile_index"] == 5  # ceil(6 * 0.8)
    assert report["calibration_coverage"] == pytest.approx(5 / 5)


def test_block_summary_carries_the_block_column() -> None:
    calibrator = ConformalCalibrator({1: np.array(_ordered_scores(1))}, level=0.8, block=2)
    frame = calibrator.summary()
    assert (frame["n_blocks"] == 5).all()
    assert (frame["half_width"] == 10.0).all()


def test_from_backtest_block_reads_folds_in_time_order(
    synthetic_close: pd.Series,
) -> None:
    """The blocks group consecutive folds, verified against the frame."""
    result = WalkForwardBacktester(BacktestConfig(horizon=3, initial_train=120, step=30)).run(
        synthetic_close, {"naive": Naive(horizon=3)}
    )
    # 16 folds, blocks of two -> m=8 units; level 0.8 needs
    # k = ceil(9 * 0.8) = 8, exactly attainable.
    calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.8, block=2)
    assert calibrator.block == 2
    assert calibrator.n_folds == 16
    assert calibrator.n_blocks == 8

    # Hand computation straight from the frame: fold-ordered step-1
    # residuals, blocks of two consecutive folds, per-block maxima, and
    # k = 8 -> the largest block maximum.
    subset = result.predictions[result.predictions["model"] == "naive"]
    step_one = subset[subset["horizon"] == 1].sort_values("fold")
    residuals = np.abs(
        step_one["y_true"].to_numpy(dtype="float64") - step_one["y_pred"].to_numpy(dtype="float64")
    )
    maxima = residuals.reshape(8, 2).max(axis=1)
    assert calibrator.half_width(1) == pytest.approx(maxima.max())
    # And the split-mode answer comes from a different position of the
    # same residual set — the block quantile is never below the split
    # quantile here (the block maximum dominates its members).
    split = ConformalCalibrator.from_backtest(result, "naive", level=0.8)
    assert split.half_width(1) <= calibrator.half_width(1)


@pytest.mark.parametrize("block", [None, 2])
@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (np.array([-3.0, -2.0, -1.0, 0.0]), "non-negative"),
        (np.array([[1.0], [2.0]]), "one-dimensional"),
        (np.array(1.0), "one-dimensional"),
    ],
)
def test_scores_must_be_vectors_of_absolute_residuals(
    bad: np.ndarray, reason: str, block: int | None
) -> None:
    with pytest.raises(DataValidationError, match=reason):
        ConformalCalibrator({1: bad}, level=0.5, block=block)


@pytest.mark.parametrize("step", [True, 0, -1, 1.5])
def test_a_step_cannot_alias_another_horizon(step: object) -> None:
    scores = np.array([0.0, 1.0])
    with pytest.raises(DataValidationError, match="positive integer"):
        ConformalCalibrator({step: scores})
    calibrator = ConformalCalibrator({np.int64(1): scores}, level=0.5)
    with pytest.raises(DataValidationError, match="positive integer"):
        calibrator.half_width(step)


@pytest.mark.parametrize("block", [None, 2])
def test_stored_scores_do_not_track_caller_mutations(block: int | None) -> None:
    raw = np.array([3.0, 0.0, 2.0, 1.0])
    calibrator = ConformalCalibrator({1: raw}, level=0.5, block=block)
    stored = calibrator.scores[1].copy()
    width = calibrator.half_width(1)
    raw.fill(8.0)
    np.testing.assert_array_equal(calibrator.scores[1], stored)
    assert not calibrator.scores[1].flags.writeable
    assert calibrator.half_width(np.int64(1)) == width


@pytest.mark.parametrize("point", [np.nan, np.inf, -np.inf, np.finfo(float).max])
def test_bounds_must_be_finite_even_if_the_inputs_overflow(point: float) -> None:
    calibrator = ConformalCalibrator({1: np.array([np.finfo(float).max])}, level=0.5)
    with pytest.raises(DataValidationError, match="finite"):
        calibrator.bounds(np.array([point]))


@pytest.mark.parametrize("block", [None, 2])
@pytest.mark.parametrize("damage", ["duplicate", "foreign_fold", "missing_step", "missing_fold"])
def test_backtest_requires_the_complete_forecast_grid(
    synthetic_close: pd.Series, damage: str, block: int | None
) -> None:
    result = WalkForwardBacktester(BacktestConfig(horizon=2, initial_train=120, step=30)).run(
        synthetic_close, {"naive": Naive(horizon=2)}
    )
    frame = result.predictions.copy()
    if damage in {"duplicate", "foreign_fold"}:
        # Keep counts equal: length alone cannot prove that folds are aligned.
        frame.loc[0, "fold"] = 1 if damage == "duplicate" else 99
    elif damage == "missing_step":
        frame = frame[frame["horizon"] != 2]
    else:
        frame = frame[frame["fold"] != 0]
    result = replace(result, predictions=frame)
    with pytest.raises(DataValidationError, match=r"fold.*horizon"):
        ConformalCalibrator.from_backtest(result, "naive", block=block)


def test_row_order_and_other_models_do_not_change_blocks(synthetic_close: pd.Series) -> None:
    result = WalkForwardBacktester(BacktestConfig(horizon=2, initial_train=120, step=30)).run(
        synthetic_close, {"first": Naive(horizon=2), "second": Naive(horizon=2)}
    )
    before = ConformalCalibrator.from_backtest(result, "first", block=2, level=0.5)
    result = replace(result, predictions=result.predictions.iloc[::-1])
    after = ConformalCalibrator.from_backtest(result, "first", block=2, level=0.5)
    for step in before.steps:
        np.testing.assert_array_equal(after.scores[step], before.scores[step])
        assert after.half_width(step) == before.half_width(step)
