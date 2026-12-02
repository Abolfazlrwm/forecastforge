"""A tracked run: parameters, metrics, tags, and digest-pinned artifacts.

ADR 0004 records the design: a run is a directory under the store root
carrying a ``run.json`` and an ``artifacts/`` folder, with every number
auditable by the same SHA-256 discipline the benchmarks, the monitoring
reports, and the serving API use. The class here is the writing side —
the store hands one out, the caller logs into it, and :meth:`Run.finish`
freezes it so the record cannot drift after the fact.

Usage::

    from forecastforge.tracking import RunStore

    store = RunStore()
    run = store.start_run("pipeline", params={"seed": 2024, "length": 504})
    run.log_frame(series_frame, "history")
    run.log_metric("mase", 0.98)
    run.finish()
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from forecastforge.core.errors import TrackingError
from forecastforge.monitoring.provenance import frame_digest

__all__ = ["RUN_RECORD_VERSION", "Run", "load_run_record"]

RUN_RECORD_VERSION = 1
_RECORD_NAME = "run.json"
_ARTIFACTS_DIR = "artifacts"


class Run:
    """A tracked experiment run, written incrementally to its directory.

    The run writes its record after every mutation, so a crash leaves a
    readable partial record with an explicit ``running`` status instead
    of nothing. :meth:`finish` flips the status to ``finished`` and
    freezes the run: any later logging raises :class:`TrackingError`.

    Args:
        directory: The run's directory inside the store root.
        run_id: The store-assigned identifier.
        name: The caller-assigned run name (e.g. ``"pipeline"``).
        params: Initial parameters.
        tags: Initial tags.
    """

    def __init__(
        self,
        directory: Path,
        run_id: str,
        name: str,
        params: dict[str, Any] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> None:
        self._directory = Path(directory)
        self._run_id = run_id
        self._name = name
        self._params: dict[str, Any] = dict(params or {})
        self._tags: dict[str, Any] = dict(tags or {})
        self._metrics: dict[str, float] = {}
        self._data: dict[str, dict[str, Any]] = {}
        self._artifacts: dict[str, dict[str, Any]] = {}
        self._finished = False
        self._started = datetime.now(UTC).isoformat(timespec="seconds")
        self._directory.mkdir(parents=True, exist_ok=True)
        (self._directory / _ARTIFACTS_DIR).mkdir(exist_ok=True)
        self._write_record()

    # --- identity ---------------------------------------------------------

    @property
    def run_id(self) -> str:
        """The store-assigned run identifier."""
        return self._run_id

    @property
    def name(self) -> str:
        """The caller-assigned run name."""
        return self._name

    @property
    def directory(self) -> Path:
        """The run's directory inside the store root."""
        return self._directory

    @property
    def finished(self) -> bool:
        """Whether the run has been frozen by :meth:`finish`."""
        return self._finished

    # --- logging ----------------------------------------------------------

    def log_param(self, name: str, value: Any) -> None:  # noqa: ANN401 - JSON-shaped by contract
        """Record one parameter. Parameters shape the run, so they are
        expected to be JSON-serializable."""
        self._require_open()
        self._params[name] = value
        self._write_record()

    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Record one or more named metrics (``float`` values)."""
        self._require_open()
        for name, value in metrics.items():
            self._metrics[name] = float(value)
        self._write_record()

    def set_tag(self, name: str, value: Any) -> None:  # noqa: ANN401 - JSON-shaped by contract
        """Record one free-form tag (a label a reader filters on)."""
        self._require_open()
        self._tags[name] = value
        self._write_record()

    def log_frame(self, frame: pd.DataFrame, name: str) -> None:
        """Pin a data frame's provenance by the store's one digest formula.

        The digest is :func:`forecastforge.monitoring.provenance.frame_digest`
        — the same SHA-256 over the same CSV serialization the benchmarks
        and monitoring reports quote — so a run's recorded data digest is
        comparable with any other digest the library publishes.
        """
        self._require_open()
        self._data[name] = {
            "rows": len(frame),
            "columns": [str(column) for column in frame.columns],
            "sha256": frame_digest(frame),
        }
        self._write_record()

    def log_artifact(self, path: Path, *, name: str | None = None) -> dict[str, Any]:
        """Copy a file into the run's ``artifacts/`` and pin its bytes.

        Args:
            path: The file to record.
            name: Name inside ``artifacts/``; defaults to the source
                file's name.

        Returns:
            The recorded artifact block (name, bytes, SHA-256), as also
            written into ``run.json``.
        """
        self._require_open()
        source = Path(path)
        if not source.is_file():
            raise TrackingError(f"artifact {source} is not a file")
        stored_name = name or source.name
        target = self._directory / _ARTIFACTS_DIR / stored_name
        if target.exists():
            raise TrackingError(f"artifact {stored_name!r} already exists in {self._run_id}")
        shutil.copy2(source, target)
        block = {
            "name": stored_name,
            "bytes": target.stat().st_size,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        }
        self._artifacts[stored_name] = block
        self._write_record()
        return block

    # --- freezing ---------------------------------------------------------

    def finish(self) -> None:
        """Freeze the run: ``finished`` status, ended stamp, record written.

        Further logging raises :class:`TrackingError`; the record on
        disk is what an auditor reads, and freezing is what makes it
        auditable.
        """
        self._require_open()
        self._finished = True
        self._write_record()

    # --- rendering --------------------------------------------------------

    def to_markdown(self) -> str:
        """Render the run's record as the markdown the CLI shows."""
        record = json.loads(self.record_text())
        lines = [f"## Run `{record['run_id']}` — {record['name']} ({record['status']})", ""]
        lines.append(f"started {record['started_utc']}, ended {record.get('ended_utc', '—')}")
        lines.append("")
        lines.append("| parameter | value |")
        lines.append("| --- | --- |")
        for name, value in record["params"].items():
            lines.append(f"| {name} | `{value}` |")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("| --- | --- |")
        for name, value in record["metrics"].items():
            lines.append(f"| {name} | {value:.6f} |")
        lines.append("")
        lines.append("| data | rows | sha256 |")
        lines.append("| --- | --- | --- |")
        for name, block in record["data"].items():
            lines.append(f"| {name} | {block['rows']} | `{block['sha256'][:16]}…` |")
        lines.append("")
        lines.append("| artifact | bytes | sha256 |")
        lines.append("| --- | --- | --- |")
        for name, block in record["artifacts"].items():
            lines.append(f"| {name} | {block['bytes']} | `{block['sha256'][:16]}…` |")
        return "\n".join(lines)

    # --- record -----------------------------------------------------------

    def record_text(self) -> str:
        """The run's ``run.json`` content as text."""
        return (self._directory / _RECORD_NAME).read_text(encoding="utf-8")

    def _require_open(self) -> None:
        if self._finished:
            raise TrackingError(
                f"run {self._run_id} is finished; its record is frozen and cannot be modified"
            )

    def _write_record(self) -> None:
        record = {
            "record_version": RUN_RECORD_VERSION,
            "run_id": self._run_id,
            "name": self._name,
            "status": "finished" if self._finished else "running",
            "started_utc": self._started,
            "params": _normalize(self._params),
            "metrics": self._metrics,
            "tags": _normalize(self._tags),
            "data": self._data,
            "artifacts": self._artifacts,
        }
        if self._finished:
            record["ended_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        (self._directory / _RECORD_NAME).write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _normalize(value: Any) -> Any:  # noqa: ANN401 - JSON-shaped by contract
    """Coerce values that JSON cannot carry into their string form."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def load_run_record(directory: Path) -> dict[str, Any]:
    """Load a run record from its directory, validating the schema.

    Raises:
        TrackingError: If the record is missing, unreadable, or carries
            an unsupported record version.
    """
    path = Path(directory) / _RECORD_NAME
    if not path.is_file():
        raise TrackingError(f"{path} does not exist; not a run directory")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise TrackingError(f"{path} is not valid JSON: {error.msg}") from error
    if not isinstance(record, dict) or record.get("record_version") != RUN_RECORD_VERSION:
        raise TrackingError(f"{path} carries an unsupported record schema")
    return record
