"""Provenance digests for the monitoring reports.

Every monitoring report must pin the exact data its statistics were
computed on, with the same discipline the benchmark reports use
(ADR 0003): a SHA-256 over the frame serialized as CSV with its index.
A rerun that sees revised history produces a changed digest instead of
silently different numbers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

import pandas as pd

__all__ = ["frame_digest", "window_provenance"]


def frame_digest(frame: pd.DataFrame) -> str:
    """Return the SHA-256 digest that pins a frame's exact contents.

    The digest covers the values *and* the index, serialized as CSV — the
    identical formula the market benchmark uses for its provenance column
    (:func:`forecastforge.evaluation.market_benchmark._frame_digest`). One
    formula means a monitoring report and a benchmark report that quote the
    same digest really do describe the same data.

    Args:
        frame: The frame to pin. Its index must serialize to CSV, so a
            ``DatetimeIndex`` is expected.

    Returns:
        The hex digest.
    """
    return hashlib.sha256(frame.to_csv(index=True).encode("utf-8")).hexdigest()


def window_provenance(frame: pd.DataFrame, *, label: str) -> dict[str, Any]:
    """Return the provenance block a report records for one data window.

    Args:
        frame: The window's frame; its index must be a ``DatetimeIndex``.
        label: Human-readable role of the window, e.g. ``"reference"``.

    Returns:
        Mapping with the window's label, row count, first and last index
        stamps, and the :func:`frame_digest` SHA-256.
    """
    index = frame.index
    return {
        "label": label,
        "rows": len(frame),
        "first": index[0].isoformat(),
        "last": index[-1].isoformat(),
        "frame_sha256": frame_digest(frame),
    }


def provenance_lines(provenance: Mapping[str, Any]) -> str:
    """Render one provenance mapping as the report's markdown bullet list."""
    return (
        f"- **{provenance['label']}**: {provenance['rows']} rows, "
        f"{provenance['first']} → {provenance['last']}, "
        f"digest `{provenance['frame_sha256'][:16]}…`"
    )
