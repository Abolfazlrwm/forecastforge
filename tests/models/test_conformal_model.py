"""Tests for the conformalized forecaster wrapper.

Two concerns live here. The wrapper's *contract*: it is a Forecaster with
``supports_intervals = True`` whose point forecast is exactly the inner
model's, whose calibration rides the audited backtester, and whose guards
raise before fit. And the wrapper's *substance*: on the deterministic
synthetic fixture, a 90% interval must actually cover the outcomes of later
origins — the empirical claim the module exists to make, checked with a
generous acceptance band because the guarantee is exchangeability-based and
the fixture's residuals are autocorrelated.

A third concern is the wrapper's *portability*: the fitted state — the
inner model's record and the calibration scores — round-trips through the
registry serialization, so a fitted wrapper can be pinned, registered,
and served (ADR 0006). The refusals are tested as firmly as the round
trip: a record naming an unknown inner model, a horizon disagreement, or
an incomplete score map is rejected rather than silently restored.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from forecastforge.core.errors import DataValidationError, TrackingError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.conformal import ConformalCalibrator
from forecastforge.models import ConformalForecaster, Drift, Naive, SeasonalNaive
from forecastforge.models.base import Forecaster
from forecastforge.registry import load_model, save_model

# -- contract ---------------------------------------------------------------


@pytest.fixture
def fitted_model(synthetic_close: pd.Series) -> ConformalForecaster:
    """A fitted wrapper: 16 calibration folds, level 0.9."""
    model = ConformalForecaster(Naive(horizon=7), initial_train=120, step=30)
    model.fit(synthetic_close)
    return model


def test_wrapper_reports_itself_as_an_interval_model() -> None:
    model = ConformalForecaster(Naive(horizon=7))
    assert isinstance(model, Forecaster)
    assert model.supports_intervals is True
    assert model.name == "conformal"
    # The fitted state is the calibration score arrays plus the inner
    # model's record — both JSON-shaped, so the wrapper round-trips
    # through the registry serialization (ADR 0008, the recorded
    # follow-up its Consequences promised once the shape was proven).
    assert model.supports_serialization is True


def test_wrapper_inherits_the_inner_horizon() -> None:
    assert ConformalForecaster(Naive(horizon=7)).horizon == 7
    assert ConformalForecaster(Drift(horizon=5)).horizon == 5


def test_wrapper_refits_a_fitted_inner_model_from_scratch(
    synthetic_close: pd.Series,
) -> None:
    inner = Naive(horizon=3).fit(synthetic_close)  # already fitted on purpose
    model = ConformalForecaster(inner, initial_train=120, step=60)
    model.fit(synthetic_close)  # must not carry the inner fit's state
    assert model.calibrator.n_folds == 8


def test_point_forecast_is_the_inner_models(synthetic_close: pd.Series) -> None:
    wrapper = ConformalForecaster(Naive(horizon=7), initial_train=120, step=30)
    wrapper.fit(synthetic_close)
    inner = Naive(horizon=7).fit(synthetic_close)
    np.testing.assert_array_equal(wrapper.predict(), inner.predict())


def test_interval_brackets_the_point_forecast(fitted_model: ConformalForecaster) -> None:
    lower, upper = fitted_model.predict_interval(0.9)
    point = fitted_model.predict()
    assert lower.shape == (7,)
    assert upper.shape == (7,)
    assert (lower <= point).all()
    assert (point <= upper).all()


def test_interval_widths_grow_strictly_with_level(
    fitted_model: ConformalForecaster,
) -> None:
    # n = 16 folds: levels up to 16/17 = 0.941 are attainable.
    lower_80, upper_80 = fitted_model.predict_interval(0.8)
    lower_90, upper_90 = fitted_model.predict_interval(0.9)
    assert (upper_90 - lower_90 >= upper_80 - lower_80).all()
    # 0.9 needs k = ceil(17 * 0.9) = 16; 0.8 needs k = ceil(17 * 0.8) = 14.
    assert fitted_model.calibrator.diagnose(0.9)["quantile_index"] == 16
    assert fitted_model.calibrator.diagnose(0.8)["quantile_index"] == 14


# -- guards -----------------------------------------------------------------


def test_predict_interval_before_fit_raises(synthetic_close: pd.Series) -> None:
    model = ConformalForecaster(Naive(horizon=7), initial_train=120)
    with pytest.raises(RuntimeError, match="called before fit"):
        model.predict_interval()


def test_calibrator_before_fit_raises() -> None:
    model = ConformalForecaster(Naive(horizon=7))
    with pytest.raises(RuntimeError, match="accessed before fit"):
        _ = model.calibrator


@pytest.mark.parametrize("level", [0.0, 1.0, 1.2, -0.1])
def test_constructor_rejects_out_of_range_levels(level: float) -> None:
    with pytest.raises(DataValidationError, match="strictly between 0 and 1"):
        ConformalForecaster(Naive(horizon=7), level=level)


def test_clone_clears_the_calibration_state(
    synthetic_close: pd.Series,
) -> None:
    fitted = ConformalForecaster(Naive(horizon=7), initial_train=120, step=30)
    fitted.fit(synthetic_close)
    duplicate = fitted.clone()
    assert duplicate._fitted is False
    with pytest.raises(RuntimeError, match="accessed before fit"):
        _ = duplicate.calibrator  # the fitted scores must not leak into the twin
    duplicate.fit(synthetic_close)  # and the twin refits cleanly
    assert duplicate.calibrator.n_folds == 16


def test_repr_names_the_inner_model() -> None:
    text = repr(ConformalForecaster(Naive(horizon=7), level=0.8, step=30))
    assert "Naive(horizon=7)" in text
    assert "level=0.8" in text
    assert "step=30" in text


# -- strict mode through the wrapper ----------------------------------------


def test_lenient_wrapper_falls_back_and_records_degradation(
    synthetic_close: pd.Series,
) -> None:
    # 8 folds: the attainable ceiling is 8/9 = 0.889, so 0.95 needs leniency.
    model = ConformalForecaster(Naive(horizon=2), initial_train=120, step=60, strict=False)
    model.fit(synthetic_close)
    lower, upper = model.predict_interval(0.95)
    point = model.predict()
    assert (lower <= point).all()
    assert (point <= upper).all()
    assert model.calibrator.diagnose(0.95)["degraded"] is True


def test_strict_wrapper_refuses_unattainable_levels(
    synthetic_close: pd.Series,
) -> None:
    model = ConformalForecaster(Naive(horizon=2), initial_train=120, step=60)
    model.fit(synthetic_close)
    with pytest.raises(DataValidationError, match="not attainable from 8"):
        model.predict_interval(0.95)


# -- features pass-through --------------------------------------------------


class _FeatureAware(Forecaster):
    """A stub whose fit genuinely consumes an exogenous column."""

    name = "feature_aware"
    requires_features = True

    def __init__(self, *, horizon: int = 2) -> None:
        super().__init__(horizon=horizon)

    def _fit(self, series: pd.Series, features: pd.DataFrame | None) -> None:
        assert features is not None, "the stub is defined to require features"
        self._value = float(features["signal"].iloc[-1])

    def _predict(self) -> NDArray[np.float64]:
        return np.full(self.horizon, self._value, dtype="float64")


def test_wrapper_passes_features_to_calibration_and_final_fit(
    synthetic_close: pd.Series,
) -> None:
    series = synthetic_close
    features = pd.DataFrame({"signal": np.arange(len(series), dtype="float64")}, index=series.index)
    # 10 folds: origins 120 + 50k with horizon 2 need origin <= 597, so
    # k = 0..9; level 0.9 needs k = ceil(11 * 0.9) = 10, exactly attainable.
    model = ConformalForecaster(_FeatureAware(horizon=2), initial_train=120, step=50)
    model.fit(series, features=features)
    assert model.calibrator.n_folds == 10
    lower, upper = model.predict_interval(0.9)
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()
    # The stub forecasts its last seen feature value; the final fit saw row 599.
    assert model.predict()[0] == pytest.approx(599.0)


# -- the substance: empirical coverage ---------------------------------------


def test_ninety_percent_interval_covers_later_origins(
    synthetic_close: pd.Series,
) -> None:
    """Calibrate on rows 0..449, then walk origins 450..592.

    The wrapper is fitted on the first 450 rows (47 folds); its per-step
    half-widths are then applied to fresh SeasonalNaive forecasts from 143
    later origins. With exchangeability the expected coverage is at least
    0.9; the fixture's residuals are autocorrelated, so the acceptance band
    is generous ([0.78, 0.99]) — the point is to catch a broken calibration
    (empty widths, an off-by-one quantile), not to certify the guarantee.
    """
    series = synthetic_close
    model = ConformalForecaster(SeasonalNaive(season=7, horizon=7), initial_train=120, step=7)
    model.fit(series.iloc[:450])
    assert model.calibrator.n_folds == 47

    _lower, upper = model.predict_interval(0.9)
    widths = upper - model.predict()  # symmetric, so one side carries both

    covered = 0
    total = 0
    for t in range(450, 593):
        forecast = SeasonalNaive(season=7, horizon=7).fit(series.iloc[:t]).predict()
        actual = series.iloc[t : t + 7].to_numpy()
        inside = (actual >= forecast - widths) & (actual <= forecast + widths)
        covered += int(inside.sum())
        total += 7
    rate = covered / total

    assert 0.78 <= rate <= 0.99, f"empirical coverage {rate:.3f} outside the band"


def test_block_calibration_recovers_the_nominal_coverage(
    synthetic_close: pd.Series,
) -> None:
    """The substance of block calibration (ADR 0009): same fixture, same
    143 fresh origins, two calibrators built from one backtest result.

    The fixture's residuals are autocorrelated, and per-residual
    exchangeability under-covers: split conformal measures about 0.83
    against a nominal 0.90. Grouping consecutive folds into blocks of
    three and taking each block's maximum residual widens the bands — and
    the measured coverage moves above the nominal level, which is the
    entire point. Deterministic fixture, deterministic rates; the bands
    pin the documented behavior, not a hope.
    """
    series = synthetic_close
    result = WalkForwardBacktester(BacktestConfig(horizon=7, initial_train=120, step=7)).run(
        series.iloc[:450], {"seasonal_naive": SeasonalNaive(season=7, horizon=7)}
    )
    split = ConformalCalibrator.from_backtest(result, "seasonal_naive", level=0.9)
    block = ConformalCalibrator.from_backtest(result, "seasonal_naive", level=0.9, block=3)
    assert split.n_blocks is None
    assert block.n_blocks == 15

    def coverage(calibrator: object) -> float:
        widths = np.array([calibrator.half_width(s) for s in calibrator.steps])
        covered = 0
        total = 0
        for t in range(450, 593):
            forecast = SeasonalNaive(season=7, horizon=7).fit(series.iloc[:t]).predict()
            actual = series.iloc[t : t + 7].to_numpy()
            inside = (actual >= forecast - widths) & (actual <= forecast + widths)
            covered += int(inside.sum())
            total += 7
        return covered / total

    split_rate = coverage(split)
    block_rate = coverage(block)
    # Block half-widths dominate on this fixture: wider bands, better cover.
    assert all(block.half_width(s) >= split.half_width(s) for s in split.steps), (
        "block half-widths must not shrink below the split ones"
    )
    # The measured gap the exchangeability caveat admits, and its fix.
    assert 0.78 <= split_rate <= 0.88, f"split coverage {split_rate:.3f} outside the band"
    assert 0.88 <= block_rate <= 0.99, f"block coverage {block_rate:.3f} outside the band"
    assert block_rate > split_rate, "block calibration must beat split on this fixture"


# -- serialization: the record the registry pins -----------------------------


class _OpaqueForecaster(Forecaster):
    """A minimal forecaster that deliberately does not support serialization."""

    name = "opaque"

    def _fit(self, series: pd.Series, features: pd.DataFrame | None) -> None:
        self._last = float(series.iloc[-1])

    def _predict(self) -> NDArray[np.float64]:
        return np.full(self.horizon, self._last, dtype="float64")


@pytest.fixture
def saved_wrapper(synthetic_close: pd.Series, tmp_path: Path) -> tuple[ConformalForecaster, Path]:
    """A fitted wrapper saved to disk, with the file it was written to."""
    model = ConformalForecaster(Naive(horizon=7), initial_train=120, step=30)
    model.fit(synthetic_close)
    path = tmp_path / "conformal.json"
    save_model(model, path)
    return model, path


def test_record_shape_names_the_wrapper_and_the_inner(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    _model, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["model"] == "conformal"
    assert record["format_version"] == 2
    assert record["state"]["inner"]["model"] == "naive"
    assert set(record["state"]["scores"]) == {str(step) for step in range(1, 8)}
    # The timeline block is the wrapper's own forecast origin, which the
    # registry-backed serve reads to place the forecast on the calendar.
    assert "timeline" in record


def test_round_trip_restores_point_intervals_and_diagnostics(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    original, path = saved_wrapper
    restored = load_model(path)
    assert isinstance(restored, ConformalForecaster)
    assert restored.horizon == original.horizon
    np.testing.assert_array_equal(restored.predict(), original.predict())
    for level in (0.8, 0.9):
        lower, upper = original.predict_interval(level)
        rl, ru = restored.predict_interval(level)
        np.testing.assert_array_equal(rl, lower)
        np.testing.assert_array_equal(ru, upper)
    assert restored.calibrator.diagnose() == original.calibrator.diagnose()


def test_to_dict_before_fit_raises(tmp_path: Path) -> None:
    model = ConformalForecaster(Naive(horizon=3))
    with pytest.raises(TrackingError, match="not fitted"):
        model.to_dict()


def test_to_dict_refuses_a_non_serializable_inner(
    synthetic_close: pd.Series,
) -> None:
    model = ConformalForecaster(_OpaqueForecaster(horizon=2), initial_train=120, step=60)
    model.fit(synthetic_close)
    with pytest.raises(TrackingError, match="does not support JSON"):
        model.to_dict()


def test_from_dict_rejects_an_unknown_inner_model(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    _original, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["inner"]["model"] = "ghost"
    with pytest.raises(TrackingError, match="which the catalog does not list"):
        ConformalForecaster.from_dict({"config": record["config"], "state": record["state"]})


def test_from_dict_rejects_a_horizon_mismatch(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    _original, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    record["config"]["horizon"] = 9
    with pytest.raises(TrackingError, match="horizon"):
        ConformalForecaster.from_dict({"config": record["config"], "state": record["state"]})


def test_restoring_bad_residuals_never_yields_inverted_bounds(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    _original, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["scores"]["1"][0] = -1.0
    with pytest.raises(DataValidationError, match="non-negative"):
        ConformalForecaster.from_dict({"config": record["config"], "state": record["state"]})


def test_from_dict_rejects_an_incomplete_score_map(
    saved_wrapper: tuple[ConformalForecaster, Path],
) -> None:
    _original, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["scores"].pop("7")
    with pytest.raises(TrackingError, match="cover horizon steps"):
        ConformalForecaster.from_dict({"config": record["config"], "state": record["state"]})


# -- block calibration through the wrapper (ADR 0009) -------------------------


def test_block_wrapper_fits_and_reports_its_units(synthetic_close: pd.Series) -> None:
    # 68 folds (step=7) -> blocks of three leave 22 complete units, and
    # level 0.9 needs k = ceil(23 * 0.9) = 21, attainable.
    model = ConformalForecaster(Naive(horizon=7), initial_train=120, step=7, block=3)
    model.fit(synthetic_close)
    assert model.calibrator.block == 3
    assert model.calibrator.n_blocks == 22
    assert model.calibrator.n_folds == 68
    lower, upper = model.predict_interval()
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()


def test_block_wrapper_rejects_invalid_block_lengths() -> None:
    with pytest.raises(DataValidationError, match="at least 2 consecutive folds"):
        ConformalForecaster(Naive(horizon=7), block=1)


def test_block_wrapper_repr_names_the_block() -> None:
    text = repr(ConformalForecaster(Naive(horizon=7), block=4))
    assert "block=4" in text


def test_block_wrapper_round_trips_through_the_registry(
    synthetic_close: pd.Series, tmp_path: Path
) -> None:
    """The fold-ordered scores rebuild the same block maxima on restore."""
    original = ConformalForecaster(Naive(horizon=7), initial_train=120, step=7, block=3)
    original.fit(synthetic_close)
    path = tmp_path / "block-conformal.json"
    record = save_model(original, path)
    assert record["config"]["block"] == 3

    restored = load_model(path)
    assert isinstance(restored, ConformalForecaster)
    assert restored.calibrator.block == 3
    assert restored.calibrator.n_blocks == original.calibrator.n_blocks
    np.testing.assert_array_equal(restored.predict(), original.predict())
    np.testing.assert_array_equal(restored.predict_interval()[0], original.predict_interval()[0])
    np.testing.assert_array_equal(restored.predict_interval()[1], original.predict_interval()[1])
    assert restored.calibrator.diagnose() == original.calibrator.diagnose()


def test_a_pre_block_record_still_loads_as_split_conformal(
    saved_wrapper: tuple[ConformalForecaster, Path], tmp_path: Path
) -> None:
    """Backward compatibility in both directions.

    A 0.17.0 record carries no block key at all; a 0.18.0 split record
    carries ``block: null``. Both must restore as plain split conformal.
    """
    _original, path = saved_wrapper
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["config"]["block"] is None  # this release's split record
    restored = load_model(path)
    assert isinstance(restored, ConformalForecaster)
    assert restored.calibrator.block is None
    assert restored.calibrator.n_blocks is None
    np.testing.assert_array_equal(restored.predict_interval()[0], _original.predict_interval()[0])

    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy["config"].pop("block")  # exactly what 0.17.0 wrote
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
    from_legacy = load_model(legacy_path)
    assert isinstance(from_legacy, ConformalForecaster)
    assert from_legacy.calibrator.block is None
    np.testing.assert_array_equal(
        from_legacy.predict_interval()[0], _original.predict_interval()[0]
    )
