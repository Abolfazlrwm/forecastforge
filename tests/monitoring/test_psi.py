"""Tests for the population stability index.

Every expected value here is computed by hand in the comment above the
assertion, like every other metric test in this repository. A PSI test
that recomputes PSI with the same expression as the implementation
proves nothing, so the numbers below are literal.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.psi import drift_frame_columns, population_stability_index


def test_psi_is_zero_for_identical_windows() -> None:
    values = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    # Same proportions in every bin -> every (a - e) * ln(a / e) term is 0.
    assert population_stability_index(values, values) == 0.0


def test_psi_matches_the_hand_computed_two_bin_case() -> None:
    reference = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    recent = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # The median splits both windows into two bins.
    # Reference proportions: 4/8 and 4/8, i.e. 0.5 and 0.5.
    # Recent proportions: 3/8 and 5/8, i.e. 0.375 and 0.625.
    # PSI = 0.125 * (ln 1.25 - ln 0.75) = 0.125 * ln(5/3) ≈ 0.0638532.
    expected = 0.125 * math.log(5.0 / 3.0)
    assert population_stability_index(reference, recent) == pytest.approx(expected, rel=1e-12)


def test_psi_is_symmetric_in_the_hand_computed_case() -> None:
    reference = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    recent = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # (a - e) * ln(a / e) is symmetric under swapping a and e.
    assert population_stability_index(reference, recent) == pytest.approx(
        population_stability_index(recent, reference), rel=1e-12
    )


def test_psi_detects_a_shift_from_a_constant_reference() -> None:
    reference = np.full(8, 5.0)
    recent = np.array([1.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    # A constant reference splits at the constant: the reference sits in
    # the upper bin, the entire recent window lands in the lower bin, so
    # both bins floor at 1e-6 and the index is large and finite.
    psi = population_stability_index(reference, recent)
    assert psi > 5.0
    assert math.isfinite(psi)


def test_psi_stays_finite_when_a_bin_empties() -> None:
    reference = np.arange(100, dtype="float64")
    recent = np.full(20, 5.0)  # everything crowds into one decile
    psi = population_stability_index(reference, recent)
    assert math.isfinite(psi)
    assert psi > 1.0


def test_psi_grows_with_distribution_distance() -> None:
    reference = np.arange(100, dtype="float64")
    mild = np.arange(20, 40, dtype="float64")  # small shift inside the range
    severe = np.arange(-100, -80, dtype="float64")  # entirely outside the range
    assert population_stability_index(reference, mild) < population_stability_index(
        reference, severe
    )


def test_psi_rejects_empty_and_non_finite_windows() -> None:
    with pytest.raises(DataValidationError, match="empty"):
        population_stability_index(np.array([]), np.array([1.0]))
    with pytest.raises(DataValidationError, match="empty"):
        population_stability_index(np.array([1.0]), np.array([]))
    with pytest.raises(DataValidationError, match="finite"):
        population_stability_index(np.array([1.0, np.nan]), np.array([1.0]))
    with pytest.raises(DataValidationError, match="finite"):
        population_stability_index(np.array([1.0]), np.array([np.inf]))


def test_psi_rejects_out_of_range_bins() -> None:
    values = np.arange(20, dtype="float64")
    with pytest.raises(DataValidationError, match="bins"):
        population_stability_index(values, values, bins=1)
    with pytest.raises(DataValidationError, match="bins"):
        population_stability_index(values, values, bins=101)


def test_drift_frame_columns_selects_numeric_columns() -> None:
    frame = pd.DataFrame(
        {
            "close": [1.0, 2.0],
            "label": ["a", "b"],
            "volume": [10.0, 20.0],
        }
    )
    assert drift_frame_columns(frame) == ["close", "volume"]
