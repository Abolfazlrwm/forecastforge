"""The data-drift monitor: PSI over feature columns against a pinned reference.

ADR 0003: a scheduled job compares the feature columns of the recent window
against a reference window pinned at creation time, using the PSI from
:mod:`forecastforge.monitoring.psi`, and emits a report that pins both
windows by the same SHA-256 digest discipline the benchmarks use. Nothing
here recomputes a metric the evaluation stack already owns — PSI is the one
statistic monitoring introduces, and it lives in its own tested module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.provenance import provenance_lines, window_provenance
from forecastforge.monitoring.psi import drift_frame_columns, population_stability_index

__all__ = ["ColumnDrift", "DriftMonitor", "DriftReport"]

# The conventional PSI reading: below 0.1 no shift, 0.1-0.25 moderate,
# above 0.25 significant. The alert bound sits at the significant line.
DEFAULT_PSI_BOUND = 0.25
_MIN_BINS = 2
_MAX_BINS = 100


@dataclass(frozen=True, slots=True)
class ColumnDrift:
    """The PSI verdict for one feature column.

    Attributes:
        column: The feature column the PSI was computed on.
        psi: The population stability index between the two windows.
        bins: Number of quantile bins pinned from the reference window.
        threshold: The bound the verdict was taken against.
        drifted: Whether ``psi`` exceeds ``threshold``.
    """

    column: str
    psi: float
    bins: int
    threshold: float

    @property
    def drifted(self) -> bool:
        """Whether the column's PSI exceeds the bound."""
        return self.psi > self.threshold


@dataclass(frozen=True, slots=True)
class DriftReport:
    """The pinned, reproducible result of one drift check.

    The report embeds the provenance of *both* windows (row spans and the
    SHA-256 of the exact frames), so a rerun that sees revised history
    produces a changed digest instead of silently different numbers.

    Attributes:
        run_id: Caller-supplied identifier for the scheduled run (e.g. the
            cron label). No wall-clock is recorded inside the library; the
            deployment owns timestamps.
        reference: Provenance of the pinned reference window.
        recent: Provenance of the window under test.
        columns: One :class:`ColumnDrift` per checked column, in the order
            the columns appear in the frame.
        threshold: The PSI bound every verdict was taken against.
    """

    run_id: str
    reference: dict[str, Any]
    recent: dict[str, Any]
    columns: tuple[ColumnDrift, ...]
    threshold: float

    @property
    def drifted(self) -> bool:
        """Whether any checked column exceeds the PSI bound."""
        return any(entry.drifted for entry in self.columns)

    @property
    def max_psi(self) -> float:
        """The largest PSI across the checked columns."""
        return max(entry.psi for entry in self.columns)

    def to_markdown(self) -> str:
        """Render the report as the markdown format the docs show."""
        lines = [
            f"## Data drift report — run `{self.run_id}`",
            "",
            f"PSI bound: **{self.threshold}** · verdict: "
            f"**{'drifted' if self.drifted else 'stable'}**",
            "",
            provenance_lines(self.reference),
            provenance_lines(self.recent),
            "",
            "| column | bins | PSI | verdict |",
            "| --- | --- | --- | --- |",
        ]
        lines.extend(
            f"| {entry.column} | {entry.bins} | {entry.psi:.4f} | "
            f"{'drifted' if entry.drifted else 'stable'} |"
            for entry in self.columns
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DriftMonitor:
    """Compare recent feature columns against a pinned reference window.

    The reference frame is copied on construction and pinned by digest; a
    later :meth:`check` call cannot silently move the reference. This is
    the "reference window pinned at creation time" the ADR commits to.

    Args:
        reference: The reference window's frame. Its numeric columns are
            the monitored features; non-numeric columns are ignored.
        columns: Explicit column subset to monitor. ``None`` monitors
            every numeric column.
        threshold: The PSI bound a column must exceed to count as drifted.
        bins: Quantile bins pinned from the reference window.
        run_id: Label recorded in the reference provenance.

    Raises:
        DataValidationError: If ``reference`` is empty, or the requested
            columns select nothing numeric.
    """

    reference: pd.DataFrame
    columns: tuple[str, ...] | None = None
    threshold: float = DEFAULT_PSI_BOUND
    bins: int = 10
    run_id: str = "reference"

    def __post_init__(self) -> None:
        if len(self.reference) == 0:
            raise DataValidationError("reference window is empty")
        if not _MIN_BINS <= self.bins <= _MAX_BINS:
            raise DataValidationError(
                f"bins must be between {_MIN_BINS} and {_MAX_BINS}, got {self.bins}"
            )
        if self.threshold <= 0:
            raise DataValidationError(f"threshold must be positive, got {self.threshold}")
        numeric = tuple(drift_frame_columns(self.reference))
        if self.columns is not None:
            missing = [name for name in self.columns if name not in numeric]
            if missing:
                raise DataValidationError(
                    f"monitored columns are missing or non-numeric: {', '.join(missing)}"
                )
            monitored = self.columns
        else:
            monitored = numeric
        if not monitored:
            raise DataValidationError("reference window has no numeric columns to monitor")

    @property
    def monitored_columns(self) -> tuple[str, ...]:
        """The numeric columns this monitor checks, in frame order."""
        numeric = tuple(drift_frame_columns(self.reference))
        if self.columns is None:
            return numeric
        return self.columns

    @property
    def reference_provenance(self) -> dict[str, Any]:
        """The pinned reference window's provenance block."""
        return window_provenance(self.reference, label="reference")

    def check(self, recent: pd.DataFrame, *, run_id: str = "recent") -> DriftReport:
        """Compare one recent window against the pinned reference.

        Args:
            recent: The window under test. Must carry the same monitored
                columns as the reference.
            run_id: Label recorded for this check in the report.

        Returns:
            The pinned :class:`DriftReport`.

        Raises:
            DataValidationError: If ``recent`` is empty, or lacks any of
                the monitored columns, or carries non-finite values.
        """
        if len(recent) == 0:
            raise DataValidationError("recent window is empty")
        missing = [name for name in self.monitored_columns if name not in recent.columns]
        if missing:
            raise DataValidationError(
                f"recent window is missing monitored columns: {', '.join(missing)}"
            )
        checked = tuple(
            ColumnDrift(
                column=name,
                psi=population_stability_index(
                    self.reference[name].to_numpy(dtype="float64"),
                    recent[name].to_numpy(dtype="float64"),
                    bins=self.bins,
                ),
                bins=self.bins,
                threshold=self.threshold,
            )
            for name in self.monitored_columns
        )
        return DriftReport(
            run_id=run_id,
            reference=self.reference_provenance,
            recent=window_provenance(recent, label="recent"),
            columns=checked,
            threshold=self.threshold,
        )
