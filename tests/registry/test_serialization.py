"""Tests for fitted-model JSON serialization (ADR 0005).

The round trip is the registry's artifact story: a fitted baseline
serializes to one JSON file, the file pins its own digest, and the
restored model predicts exactly what the original did. The optional
estimator-backed models refuse the round trip rather than write a
degraded record.

The conformal wrapper (ADR 0008) round-trips too: its fitted state is the
calibration scores, nested with the inner model's own record. It resolves
through a wrapper map beside the flat catalog, and a tampered record —
unrestorable inner, ragged or non-finite scores — is refused rather than
silently restored.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError, TrackingError
from forecastforge.models import ConformalForecaster, Drift, MovingAverage, Naive, SeasonalNaive
from forecastforge.models.statistical import ETSForecaster
from forecastforge.registry import load_model, save_model


def _series(length: int = 60) -> pd.Series:
    """A deterministic series long enough for every baseline."""
    index = pd.date_range("2026-01-01", periods=length, freq="B")
    return pd.Series(
        100.0 + np.arange(length, dtype="float64") * 0.5 + np.sin(np.arange(length)),
        index=index,
    )


@pytest.mark.parametrize(
    ("model", "horizon"),
    [
        (Naive(horizon=5), 5),
        (SeasonalNaive(season=7, horizon=9), 9),
        (MovingAverage(window=20, horizon=4), 4),
        (Drift(window=20, horizon=7), 7),
        (Drift(window=None, horizon=2), 2),
    ],
    ids=["naive", "seasonal", "moving-average", "drift-windowed", "drift-full"],
)
def test_round_trip_restores_the_forecast(model: Naive, horizon: int, tmp_path: Path) -> None:
    original = model.fit(_series())
    path = tmp_path / "model.json"
    save_model(original, path)
    restored = load_model(path)
    assert type(restored) is type(original)
    assert restored.horizon == horizon
    np.testing.assert_array_equal(restored.predict(), original.predict())


def test_serialization_is_stable_for_a_fitted_state(tmp_path: Path) -> None:
    original = Drift(window=20, horizon=7).fit(_series())
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_model(original, first)
    save_model(original, second)
    digest_a = hashlib.sha256(first.read_bytes()).hexdigest()
    digest_b = hashlib.sha256(second.read_bytes()).hexdigest()
    assert digest_a == digest_b


def test_saved_record_carries_the_format_and_state(tmp_path: Path) -> None:
    original = Naive(horizon=3).fit(_series())
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["format"] == "forecastforge-model"
    assert record["format_version"] == 2
    assert record["model"] == "naive"
    assert record["config"] == {"horizon": 3}
    assert record["state"]["last_value"] == original.predict()[0]


def test_load_rejects_a_foreign_record(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text('{"model": "naive"}\n', encoding="utf-8")
    with pytest.raises(TrackingError, match="does not carry"):
        load_model(path)


def test_load_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(TrackingError, match="not valid JSON"):
        load_model(path)


def test_load_rejects_an_unknown_model(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    record = {
        "format": "forecastforge-model",
        "format_version": 1,
        "model": "martingale",
        "config": {},
        "state": {},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(TrackingError, match="catalog does not list"):
        load_model(path)


def test_save_rejects_an_unfitted_model(tmp_path: Path) -> None:
    with pytest.raises(TrackingError, match="not fitted"):
        save_model(Naive(horizon=1), tmp_path / "model.json")


def test_save_rejects_a_model_without_serialization_support(tmp_path: Path) -> None:
    pytest.importorskip("statsmodels")
    model = ETSForecaster(horizon=3).fit(_series())
    with pytest.raises(TrackingError, match="does not support JSON serialization"):
        save_model(model, tmp_path / "model.json")


def test_saved_record_carries_the_forecast_origin(tmp_path: Path) -> None:
    """Format v2 publishes the timeline registry-backed serving places forecasts on."""
    series = _series()
    original = Naive(horizon=4).fit(series)
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    timeline = record["timeline"]
    assert timeline["last"] == series.index[-1].isoformat()
    assert timeline["freq"] == "B"
    restored = load_model(path)
    assert restored._timeline_record() == timeline


def test_single_row_fit_serializes_without_a_timeline(tmp_path: Path) -> None:
    """A one-row history has an ambiguous cadence: honest absence, not a guess."""
    single = pd.Series([1.0], index=pd.DatetimeIndex(["2026-01-01"]))
    original = Naive(horizon=2).fit(single)
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "timeline" not in record
    restored = load_model(path)
    assert restored._timeline_record() is None
    np.testing.assert_array_equal(restored.predict(), original.predict())


def test_irregular_history_serializes_without_a_timeline(tmp_path: Path) -> None:
    """No inferable cadence, no timeline block — the serving layer refuses those."""
    irregular = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.DatetimeIndex(["2026-01-01", "2026-01-04", "2026-01-05", "2026-01-09"]),
    )
    original = Naive(horizon=2).fit(irregular)
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert "timeline" not in record


def test_load_accepts_a_version_1_record_without_a_timeline(tmp_path: Path) -> None:
    """Backward compatibility: pre-timeline artifacts still load and predict."""
    original = Naive(horizon=3).fit(_series())
    modern = tmp_path / "modern.json"
    save_model(original, modern)
    record = json.loads(modern.read_text(encoding="utf-8"))
    record["format_version"] = 1
    record.pop("timeline")
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    restored = load_model(legacy)
    assert restored._timeline_record() is None
    np.testing.assert_array_equal(restored.predict(), original.predict())


def test_load_rejects_an_unsupported_format_version(tmp_path: Path) -> None:
    original = Naive(horizon=2).fit(_series())
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["format_version"] = 999
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(TrackingError, match="unsupported model format version"):
        load_model(path)


def test_a_malformed_timeline_block_is_treated_as_absent(tmp_path: Path) -> None:
    """A corrupt block must never produce a silently wrong forecast stamp."""
    original = Naive(horizon=3).fit(_series())
    path = tmp_path / "model.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["timeline"] = {"last": "not-a-timestamp", "freq": "D"}
    path.write_text(json.dumps(record), encoding="utf-8")
    restored = load_model(path)
    assert restored._timeline_record() is None
    np.testing.assert_array_equal(restored.predict(), original.predict())


# -- the conformal wrapper: fitted scores as the artifact (ADR 0008) ----------


def _fitted_wrapper() -> ConformalForecaster:
    """A fitted wrapper whose calibration set has enough folds for 0.9.

    Level 0.9 needs ``ceil((n+1) * 0.9) <= n``, first satisfied at nine
    scores; the series is long enough for the folds the wrapper asks for.
    """
    model = ConformalForecaster(SeasonalNaive(season=7, horizon=5), initial_train=40, step=2)
    model.fit(_series(length=120))
    return model


def test_conformal_round_trip_restores_intervals(tmp_path: Path) -> None:
    """The wrapper dispatches through the wrapper map, not the flat catalog."""
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    save_model(original, path)
    restored = load_model(path)
    assert type(restored) is ConformalForecaster
    np.testing.assert_array_equal(restored.predict(), original.predict())
    lower, upper = original.predict_interval()
    rl, ru = restored.predict_interval()
    np.testing.assert_array_equal(rl, lower)
    np.testing.assert_array_equal(ru, upper)


def test_conformal_serialization_is_stable(tmp_path: Path) -> None:
    """A given fitted state hashes identically on every save."""
    original = _fitted_wrapper()
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    save_model(original, first)
    save_model(original, second)
    digest_a = hashlib.sha256(first.read_bytes()).hexdigest()
    digest_b = hashlib.sha256(second.read_bytes()).hexdigest()
    assert digest_a == digest_b


def test_conformal_record_nests_the_inner_record(tmp_path: Path) -> None:
    """The inner model rides inside the state, restorable through the catalog."""
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    record = save_model(original, path)
    inner = record["state"]["inner"]
    assert inner["model"] == "seasonal_naive"
    assert inner["config"]["season"] == 7
    assert len(inner["state"]["values"]) == 120
    # The scores are the sorted absolute residuals the calibrator stored.
    scores = record["state"]["scores"]
    assert set(scores) == {str(step) for step in range(1, 6)}
    for values in scores.values():
        assert values == sorted(values)
        assert all(value >= 0 for value in values)


def test_load_rejects_a_conformal_record_with_unrestorable_inner(tmp_path: Path) -> None:
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["inner"].pop("state")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(TrackingError, match="cannot be restored"):
        load_model(path)


def test_load_rejects_a_conformal_record_with_ragged_scores(tmp_path: Path) -> None:
    """The calibrator's equal-length rule survives the round trip."""
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["scores"]["2"] = record["state"]["scores"]["2"][:-1]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(TrackingError, match="cannot be restored"):
        load_model(path)


def test_load_rejects_a_conformal_record_with_nonfinite_scores(tmp_path: Path) -> None:
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["state"]["scores"]["1"][0] = float("inf")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(TrackingError, match="cannot be restored"):
        load_model(path)


def test_conformal_artifact_without_a_timeline_is_refused_by_the_serve_path(
    tmp_path: Path,
) -> None:
    """The wrapper record is v2 by construction; a stripped one cannot serve."""
    original = _fitted_wrapper()
    path = tmp_path / "conformal.json"
    save_model(original, path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("timeline")
    stripped = tmp_path / "stripped.json"
    stripped.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    restored = load_model(stripped)
    assert restored._timeline_record() is None


def test_failed_refit_cannot_publish_stale_predictions_under_a_new_origin(tmp_path: Path) -> None:
    model = MovingAverage(window=5, horizon=2).fit(_series())
    different_history = pd.Series([10.0, 20.0, 30.0], index=pd.date_range("2030-01-01", periods=3))
    with pytest.raises(DataValidationError, match="needs at least 5"):
        model.fit(different_history)

    artifact = tmp_path / "model.json"
    with pytest.raises(RuntimeError, match="before fit"):
        model.predict()
    with pytest.raises(TrackingError, match="not fitted"):
        save_model(model, artifact)
    assert not artifact.exists()

    good_history = pd.Series([10.0] * 5, index=pd.date_range("2030-02-01", periods=5))
    record = save_model(model.fit(good_history), artifact)
    assert record["timeline"]["last"] == good_history.index[-1].isoformat()
    np.testing.assert_array_equal(load_model(artifact).predict(), [10.0, 10.0])


def test_a_custom_holiday_calendar_is_not_published_as_a_plain_alias(tmp_path: Path) -> None:
    schedule = pd.offsets.CustomBusinessDay(holidays=["2030-01-07"])
    index = pd.date_range("2030-01-01", periods=4, freq=schedule)
    model = Naive().fit(pd.Series([1.0, 2.0, 3.0, 4.0], index=index))
    assert "timeline" not in save_model(model, tmp_path / "model.json")
