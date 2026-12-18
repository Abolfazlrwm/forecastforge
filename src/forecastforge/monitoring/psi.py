"""The population stability index, in plain NumPy.

ADR 0003 commits data-drift monitoring to the population stability index
(PSI) computed without a new detector dependency: quantile bins are pinned
from the reference window, both windows are counted against those shared
edges, and the index sums ``(actual% - expected%) * ln(actual% / expected%)``
across bins. The function is deliberately small and testable — the expected
values in its tests are computed by hand, like every other metric in this
repository.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from forecastforge.core.errors import DataValidationError

__all__ = ["population_stability_index"]

# Proportions are floored before the logarithm so an empty bin yields a
# large but finite penalty instead of +/- infinity. The floor is a
# documented constant, not a magic knob.
_PROPORTION_FLOOR = 1e-6
_DEFAULT_BINS = 10
_MIN_BINS = 2
_MAX_BINS = 100
_MIN_UNIQUE_EDGES = 2


def _checked_series(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    """Return the values as a finite float array or raise the data error."""
    array = np.asarray(values, dtype="float64").reshape(-1)
    if array.size == 0:
        raise DataValidationError(f"{name} window is empty; PSI needs observations")
    if not np.isfinite(array).all():
        raise DataValidationError(
            f"{name} window contains NaN or infinite values; PSI needs finite data"
        )
    return array


def _bin_proportions(
    values: NDArray[np.float64], interior_edges: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Count ``values`` against shared bin edges and return proportions.

    ``np.digitize`` with ``right=False`` assigns ``x`` to bin ``i`` when
    ``interior_edges[i-1] <= x < interior_edges[i]``, so the last bin is
    closed on the right and nothing can fall outside the binning.
    """
    if interior_edges.size == 0:
        return np.ones(1, dtype="float64")
    indices = np.digitize(values, interior_edges, right=False)
    counts = np.bincount(indices, minlength=interior_edges.size + 1).astype("float64")
    total = float(counts.sum())
    proportions: NDArray[np.float64] = counts / total
    return proportions


def population_stability_index(
    reference: ArrayLike,
    recent: ArrayLike,
    *,
    bins: int = _DEFAULT_BINS,
) -> float:
    """Return the population stability index between two windows.

    Args:
        reference: The pinned reference window (typically the training or
            evaluation period the drift threshold was chosen against).
        recent: The window under test (typically the most recent period).
        bins: Quantile bins pinned from the reference window. The default
            of 10 matches the common PSI convention of deciles.

    Returns:
        The PSI value in nats. By the conventional reading used in
        :mod:`forecastforge.monitoring.alerts`: below 0.1 no shift,
        0.1-0.25 moderate shift, above 0.25 significant shift.

    Raises:
        DataValidationError: If either window is empty or contains
            non-finite values, or ``bins`` is out of range.

    Note:
        A *constant* reference window (all values identical) is split into
        a two-bin comparison at the constant's value: the reference
        occupies the upper bin, and recent values below the constant land
        in the lower bin. Recent values *above* a constant reference are
        invisible to quantile binning — PSI detects distribution shape
        shift, not arbitrary level failures; the ``TimeSeries`` validation
        contract remains the first line of defense for structural issues
        (ADR 0003).
    """
    expected_values = _checked_series(reference, name="reference")
    actual_values = _checked_series(recent, name="recent")
    if not _MIN_BINS <= bins <= _MAX_BINS:
        raise DataValidationError(f"bins must be between {_MIN_BINS} and {_MAX_BINS}, got {bins}")

    quantile_edges = np.quantile(expected_values, np.linspace(0.0, 1.0, bins + 1))
    unique_edges = np.unique(quantile_edges)
    if unique_edges.size >= _MIN_UNIQUE_EDGES + 1:
        interior_edges = unique_edges[1:-1]
    elif unique_edges.size == _MIN_UNIQUE_EDGES:
        # Two distinct quantiles: one interior edge splits the space.
        interior_edges = unique_edges[1:2]
    else:
        # Constant reference: split at the constant's value so a shifted
        # recent window is still detected from below.
        interior_edges = np.asarray([unique_edges[0]], dtype="float64")

    expected = _bin_proportions(expected_values, interior_edges)
    actual = _bin_proportions(actual_values, interior_edges)
    expected = np.maximum(expected, _PROPORTION_FLOOR)
    actual = np.maximum(actual, _PROPORTION_FLOOR)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_frame_columns(frame: pd.DataFrame) -> list[str]:
    """Return the numeric columns of a frame, the PSI-eligible ones.

    Args:
        frame: The window frame; monitoring compares feature columns.

    Returns:
        The numeric column names in frame order.
    """
    return [name for name in frame.columns if pd.api.types.is_numeric_dtype(frame[name])]
