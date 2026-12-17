"""Tests for the lazy-import boundary and cadence fallback paths.

The serving package must stay importable on a core install (no fastapi):
the application is the point where the extra is required, and a missing
install raises the library's own error naming the extra to install.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import forecastforge.serving
from forecastforge.core.errors import MissingOptionalDependencyError
from forecastforge.serving.app import create_app
from forecastforge.serving.settings import ServingSettings


def test_serving_import_is_lazy_and_dependency_free() -> None:
    """`import forecastforge.serving` works without fastapi."""
    assert forecastforge.serving.__doc__ is not None


def test_create_app_without_fastapi_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing fastapi surfaces the canonical missing-extra error."""
    # Drop the already-imported application module, then put None in
    # sys.modules for fastapi: the next import raises ImportError, which
    # the lazy boundary converts into the actionable error.
    monkeypatch.delitem(sys.modules, "forecastforge.serving.app", raising=False)
    monkeypatch.setitem(sys.modules, "fastapi", None)
    with pytest.raises(MissingOptionalDependencyError, match=r"forecastforge\[serving\]"):
        forecastforge.serving.create_app()


def test_unknown_attribute_on_the_package() -> None:
    with pytest.raises(AttributeError):
        _ = forecastforge.serving.no_such_attribute


def _history(rows: int, freq: str = "D") -> list[dict[str, Any]]:
    index = pd.date_range("2025-06-01", periods=rows, freq=freq)
    values = 100.0 + np.arange(rows) * 0.05
    return [
        {"timestamp": stamp.isoformat(), "close": float(value)}
        for stamp, value in zip(index, values, strict=True)
    ]


def test_single_row_history_is_422() -> None:
    client = TestClient(create_app(ServingSettings()))
    response = client.post(
        "/v1/forecast",
        json={"series": _history(1), "model": "naive", "horizon": 3},
    )
    assert response.status_code == 422
    assert "cadence" in response.text


def test_irregular_cadence_falls_back_to_median_spacing() -> None:
    """A history with mixed gaps still forecasts on a resolvable cadence."""
    stamps = ["2025-06-01", "2025-06-02", "2025-06-03", "2025-06-04", "2025-06-05"]
    stamps += ["2025-06-08", "2025-06-09", "2025-06-10", "2025-06-11", "2025-06-12"]
    stamps += ["2025-06-16", "2025-06-17", "2025-06-18", "2025-06-19", "2025-06-20"]
    series = [
        {"timestamp": f"{stamp}T00:00:00Z", "close": 100.0 + i * 0.1}
        for i, stamp in enumerate(stamps)
    ]
    client = TestClient(create_app(ServingSettings()))
    response = client.post(
        "/v1/forecast",
        json={"series": series, "model": "naive", "horizon": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert [pd.Timestamp(row["timestamp"]).day for row in body["forecast"]] == [21, 22, 23]


def test_settings_reject_an_empty_header() -> None:
    with pytest.raises(ValueError, match="request_id_header"):
        ServingSettings(request_id_header="")


@pytest.mark.parametrize(
    ("offsets_us", "expected_us"),
    [([0, 250], [500, 750]), ([0, 200, 600], [900, 1200]), ([0, 1, 3], [4, 5])],
)
def test_forecast_continues_the_observed_gap_at_wire_precision(
    offsets_us: list[int], expected_us: list[int]
) -> None:
    origin = pd.Timestamp("2026-01-01", tz="UTC")
    series = [
        {"timestamp": (origin + pd.Timedelta(offset, unit="us")).isoformat(), "close": 1.0}
        for offset in offsets_us
    ]
    client = TestClient(create_app(ServingSettings()))
    response = client.post("/v1/forecast", json={"series": series, "model": "naive", "horizon": 2})
    assert response.status_code == 200, response.text
    assert [pd.Timestamp(row["timestamp"]) for row in response.json()["forecast"]] == [
        origin + pd.Timedelta(offset, unit="us") for offset in expected_us
    ]
