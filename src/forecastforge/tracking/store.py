"""The run store: create, list, and load tracked runs under one root.

ADR 0004: a store is a directory of run directories (default
``mlruns/``, already git-ignored). The store hands out open
:class:`~forecastforge.tracking.run.Run` objects and reads frozen
records back; it owns the run-id scheme — a UTC timestamp plus a short
digest suffix — so ids sort chronologically and never collide within a
second.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecastforge.tracking.run import Run, load_run_record

__all__ = ["DEFAULT_STORE_ROOT", "RunRecord", "RunStore"]

DEFAULT_STORE_ROOT = Path("mlruns")


class RunRecord:
    """A read-only view over a finished (or running) run's record.

    Attributes:
        run_id: The store-assigned identifier.
        name: The caller-assigned run name.
        status: ``running`` or ``finished``.
        started_utc / ended_utc: The record's stamps.
        params / metrics / tags: The recorded mappings.
        data: Data provenance blocks keyed by name (rows, columns,
            sha256 — the one digest formula).
        artifacts: Artifact blocks keyed by stored name (bytes, sha256).
    """

    def __init__(self, record: dict[str, Any]) -> None:
        self.run_id: str = record["run_id"]
        self.name: str = record["name"]
        self.status: str = record["status"]
        self.started_utc: str = record["started_utc"]
        self.ended_utc: str | None = record.get("ended_utc")
        self.params: dict[str, Any] = record["params"]
        self.metrics: dict[str, float] = record["metrics"]
        self.tags: dict[str, Any] = record["tags"]
        self.data: dict[str, dict[str, Any]] = record["data"]
        self.artifacts: dict[str, dict[str, Any]] = record["artifacts"]

    def metric_line(self) -> str:
        """A compact one-line metrics summary for table rendering."""
        if not self.metrics:
            return "-"
        return ", ".join(f"{name}={value:.4f}" for name, value in sorted(self.metrics.items()))


class RunStore:
    """The directory-backed experiment store.

    Args:
        root: The store root; ``mlruns/`` by default, which the
            repository's ``.gitignore`` already excludes.
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = Path(root) if root is not None else DEFAULT_STORE_ROOT

    @property
    def root(self) -> Path:
        """The store root the runs live under."""
        return self._root

    def start_run(
        self,
        name: str,
        *,
        params: dict[str, Any] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> Run:
        """Create a new run and return it open for logging.

        The id is ``<UTC timestamp to microseconds>-<8 hex>``: sortable
        by creation time even for runs created within the same second,
        and unique by the digest suffix over (name, timestamp).
        """
        if not name:
            raise ValueError("a run needs a non-empty name")
        now = datetime.now(UTC)
        stamp = now.strftime("%Y%m%dT%H%M%S") + f"-{now.microsecond:06d}"
        suffix = hashlib.sha256(f"{name}|{now.isoformat()}".encode()).hexdigest()[:8]
        run_id = f"{stamp}-{suffix}"
        directory = self._root / run_id
        if directory.exists():
            raise ValueError(f"run id {run_id} already exists; retry the call")
        return Run(directory, run_id, name, params=params, tags=tags)

    def list_runs(self) -> list[RunRecord]:
        """Return every recorded run, oldest first."""
        records: list[RunRecord] = []
        if not self._root.is_dir():
            return records
        for directory in sorted(self._root.iterdir()):
            if not (directory / "run.json").is_file():
                continue
            records.append(RunRecord(load_run_record(directory)))
        return records

    def load_run(self, run_id: str) -> RunRecord:
        """Load one run record by id.

        Raises:
            ValueError: If no run directory carries that id.
        """
        directory = self._root / run_id
        if not (directory / "run.json").is_file():
            raise ValueError(f"no run {run_id!r} under {self._root}")
        return RunRecord(load_run_record(directory))

    def latest(self) -> RunRecord | None:
        """The most recent run, or ``None`` when the store is empty."""
        runs = self.list_runs()
        return runs[-1] if runs else None


def summarize_store(root: Path | None = None) -> str:
    """Render the store as a markdown table (the ``runs list`` view)."""
    store = RunStore(root)
    lines = [
        "| run id | name | status | metrics |",
        "| --- | --- | --- | --- |",
    ]
    lines.extend(
        f"| `{record.run_id}` | {record.name} | {record.status} | {record.metric_line()} |"
        for record in store.list_runs()
    )
    return "\n".join(lines)
