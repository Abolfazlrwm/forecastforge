"""Tests for the drift monitor and its pinned report.

The monitor's contract (ADR 0003): the reference window is pinned at
creation, every report pins both windows by digest, and a rerun that
sees revised history produces a changed digest instead of silently
different numbers.

The windows here are sized against PSI's sampling noise floor — with
quantile bins, an unchanged distribution still produces
PSI ≈ (k-1)·(1/n_ref + 1/n_recent) of pure noise, so the "stable" case
uses wide windows and 5 bins to stay well under the 0.25 bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.drift import DriftMonitor
from forecastforge.monitoring.provenance import frame_digest

_BINS = 5


@pytest.fixture
def reference() -> pd.DataFrame:
    """A stable reference window with two numeric feature columns."""
    index = pd.date_range("2025-01-01", periods=400, freq="D")
    rng = np.random.default_rng(11)
    return pd.DataFrame(
        {
            "ret": rng.normal(0.0, 0.01, 400),
            "vol": rng.uniform(0.05, 0.15, 400),
        },
        index=index,
    )


def test_monitor_pins_the_reference_digest(reference: pd.DataFrame) -> None:
    monitor = DriftMonitor(reference, bins=_BINS, run_id="train-2025")
    assert monitor.reference_provenance["frame_sha256"] == frame_digest(reference)
    assert monitor.reference_provenance["rows"] == 400


def test_stable_recent_window_stays_under_the_bound(reference: pd.DataFrame) -> None:
    monitor = DriftMonitor(reference, bins=_BINS)
    rng = np.random.default_rng(12)
    recent = pd.DataFrame(
        {
            "ret": rng.normal(0.0, 0.01, 300),
            "vol": rng.uniform(0.05, 0.15, 300),
        },
        index=pd.date_range("2026-01-01", periods=300, freq="D"),
    )
    report = monitor.check(recent, run_id="nightly-1")
    assert not report.drifted
    assert report.max_psi < report.threshold
    assert report.reference["frame_sha256"] == monitor.reference_provenance["frame_sha256"]


def test_shifted_recent_window_crosses_the_bound(reference: pd.DataFrame) -> None:
    monitor = DriftMonitor(reference, columns=("ret",), bins=_BINS)
    shifted = reference.iloc[-300:].copy()
    shifted["ret"] = shifted["ret"] + 0.05  # five reference std devs away
    report = monitor.check(shifted, run_id="nightly-2")
    assert report.drifted
    entry = report.columns[0]
    assert entry.column == "ret"
    assert entry.drifted
    assert entry.psi > entry.threshold


def test_report_pins_both_windows_and_changes_with_history(
    reference: pd.DataFrame,
) -> None:
    monitor = DriftMonitor(reference, columns=("ret",), bins=_BINS)
    recent = reference.iloc[-300:].rename(columns={"ret": "ret"})
    first = monitor.check(recent, run_id="nightly-3")
    assert first.recent["frame_sha256"] == frame_digest(recent)

    revised = recent.copy()
    revised.iloc[0, revised.columns.get_loc("ret")] = 99.0
    second = monitor.check(revised, run_id="nightly-3")
    assert second.recent["frame_sha256"] != first.recent["frame_sha256"]
    assert first.reference["frame_sha256"] == second.reference["frame_sha256"]


def test_markdown_render_lists_columns_and_verdicts(reference: pd.DataFrame) -> None:
    monitor = DriftMonitor(reference, bins=_BINS)
    report = monitor.check(reference.iloc[-300:], run_id="nightly-4")
    text = report.to_markdown()
    assert "`nightly-4`" in text
    for column in ("ret", "vol"):
        assert f"| {column} |" in text
    assert "stable" in text or "drifted" in text


def test_monitor_validates_its_own_configuration(reference: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError, match="empty"):
        DriftMonitor(reference.iloc[:0])
    with pytest.raises(DataValidationError, match="bins"):
        DriftMonitor(reference, bins=1)
    with pytest.raises(DataValidationError, match="threshold"):
        DriftMonitor(reference, threshold=0.0)
    with pytest.raises(DataValidationError, match="missing or non-numeric"):
        DriftMonitor(reference, columns=("ret", "not_a_column"))


def test_check_validates_the_recent_window(reference: pd.DataFrame) -> None:
    monitor = DriftMonitor(reference)
    with pytest.raises(DataValidationError, match="missing monitored columns"):
        monitor.check(
            pd.DataFrame(
                {"vol": [0.1, 0.2]}, index=pd.date_range("2025-05-01", periods=2, freq="D")
            )
        )
    with pytest.raises(DataValidationError, match="empty"):
        monitor.check(reference.iloc[:0])


def test_non_numeric_reference_columns_are_ignored() -> None:
    frame = pd.DataFrame(
        {"ret": [0.1, 0.2, 0.3], "label": ["a", "b", "c"]},
        index=pd.date_range("2025-01-01", periods=3, freq="D"),
    )
    monitor = DriftMonitor(frame)
    assert monitor.monitored_columns == ("ret",)
