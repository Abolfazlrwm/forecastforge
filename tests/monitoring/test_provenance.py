"""Tests for the provenance digest discipline.

The monitoring digests must use the *same formula* as the benchmark
reports — one formula means a monitoring report and a benchmark report
that quote the same digest describe the same data (ADR 0003).
"""

from __future__ import annotations

import pandas as pd
import pytest

from forecastforge.evaluation.market_benchmark import _frame_digest
from forecastforge.monitoring.provenance import frame_digest, window_provenance


@pytest.fixture
def window() -> pd.DataFrame:
    """A small dated frame, the shape a monitoring window takes."""
    index = pd.date_range("2025-01-01", periods=10, freq="D")
    return pd.DataFrame({"close": range(10), "volume": [100.0 + i for i in range(10)]}, index=index)


def test_frame_digest_matches_the_benchmark_formula(window: pd.DataFrame) -> None:
    assert frame_digest(window) == _frame_digest(window)


def test_frame_digest_changes_with_the_values(window: pd.DataFrame) -> None:
    revised = window.copy()
    revised.iloc[0, 0] = -1.0
    assert frame_digest(revised) != frame_digest(window)


def test_frame_digest_changes_with_the_index(window: pd.DataFrame) -> None:
    shifted = window.copy()
    shifted.index = shifted.index.shift(1, freq="D")
    assert frame_digest(shifted) != frame_digest(window)


def test_window_provenance_pins_the_span(window: pd.DataFrame) -> None:
    block = window_provenance(window, label="reference")
    assert block["label"] == "reference"
    assert block["rows"] == 10
    assert block["first"] == "2025-01-01T00:00:00"
    assert block["last"] == "2025-01-10T00:00:00"
    assert block["frame_sha256"] == frame_digest(window)
