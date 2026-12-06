"""The served-request log: the data plumbing between serving and monitoring.

ADR 0003 leaves scheduling and aggregation on the deployment's side of the
boundary, but the aggregation needs the payloads — the uvicorn access log
records the request line, never the history rows, so a drift or degradation
report about *served* data needs the request bodies recorded somewhere. This
module is that plumbing, deliberately small and deliberately opt-in:

* The serving application writes one JSON line per ``POST /v1/forecast``
  when ``FORECASTFORGE_SERVING_REQUEST_LOG`` names a file, and records
  nothing when it does not — statelessness stays the default.
* The scheduled monitoring job reads the same JSONL, reconstructs the
  history frame, and verifies the record against the ``history_sha256``
  digest the response carried, so a truncated or hand-edited log fails
  the audit instead of silently changing the numbers.

The module imports nothing beyond the standard library and pandas, so the
monitoring side can read a log on a core install; the writing side lives
behind the ``serving`` extra.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from forecastforge.core.errors import DataValidationError

__all__ = [
    "RequestLogWriter",
    "ServedRequest",
    "frame_from_record",
    "read_request_log",
]

_RECORD_VERSION = 1
_REQUIRED_KEYS = frozenset(
    {"record_version", "ts", "model", "horizon", "column", "history_sha256", "rows"}
)


@dataclass(frozen=True, slots=True)
class ServedRequest:
    """One recorded ``POST /v1/forecast`` request.

    Attributes:
        ts: When the request was served (UTC ISO-8601).
        request_id: The correlation ID the response carried, or ``None``
            when the caller supplied none.
        model: The model identifier that was fitted.
        model_params: The constructor overrides the request carried.
        horizon: The requested forecast length.
        column: The history column that was forecast.
        history_sha256: The digest the response pinned the history with.
        rows: The history rows exactly as validated, in ascending
            timestamp order: ``{"timestamp": ..., "<column>": value}``.
    """

    ts: str
    model: str
    horizon: int
    column: str
    history_sha256: str
    rows: list[dict[str, Any]]
    request_id: str | None = None
    model_params: dict[str, Any] = field(default_factory=dict)


class RequestLogWriter:
    """Append served requests to a JSONL file, one record per line.

    The writer is created by the serving application when the request
    log path is configured; it appends and flushes per record so a
    crash loses at most the request being served, and the file stays
    readable by a concurrently running monitoring job.

    Appends are serialized by a per-writer lock. The synchronous forecast
    route runs on a thread pool, and a record carrying a long history is
    megabytes of JSON: neither Python's buffered text layer nor every
    filesystem promises that one ``write`` of that size lands as a single
    uninterrupted append, so two concurrent requests could otherwise
    interleave into a line no reader can parse. The lock makes one line
    per record a guarantee within the process; separate processes should
    log to separate files.
    """

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """The file the records are appended to."""
        return self._path

    def append(self, record: ServedRequest) -> None:
        """Append one record as a single JSON line and flush it."""
        payload = {
            "record_version": _RECORD_VERSION,
            "ts": record.ts,
            "request_id": record.request_id,
            "model": record.model,
            "model_params": record.model_params,
            "horizon": record.horizon,
            "column": record.column,
            "history_sha256": record.history_sha256,
            "rows": record.rows,
        }
        line = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()


def read_request_log(path: Path) -> Iterator[ServedRequest]:
    """Yield the recorded requests in file order.

    Raises:
        DataValidationError: If a line is not a valid record, so a
            truncated or hand-edited log surfaces at the reader instead
            of silently changing what the monitors compute.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise DataValidationError(
                    f"{path}:{number} is not valid JSON: {error.msg}"
                ) from error
            if not isinstance(payload, dict) or not payload.keys() >= _REQUIRED_KEYS:
                missing = sorted(_REQUIRED_KEYS - set(payload if isinstance(payload, dict) else {}))
                raise DataValidationError(
                    f"{path}:{number} is missing record fields: {', '.join(missing)}"
                )
            if payload["record_version"] != _RECORD_VERSION:
                raise DataValidationError(
                    f"{path}:{number} has record_version {payload['record_version']!r}; "
                    f"this reader understands {_RECORD_VERSION}"
                )
            yield ServedRequest(
                ts=str(payload["ts"]),
                model=str(payload["model"]),
                horizon=int(payload["horizon"]),
                column=str(payload["column"]),
                history_sha256=str(payload["history_sha256"]),
                rows=list(payload["rows"]),
                request_id=None if payload["request_id"] is None else str(payload["request_id"]),
                model_params=dict(payload["model_params"]),
            )


def frame_from_record(record: ServedRequest) -> pd.DataFrame:
    """Rebuild the history frame a request carried.

    The reconstruction mirrors the serving application's own builder —
    a UTC ``timestamp`` index and the carried numeric columns in their
    recorded order — so :func:`forecastforge.monitoring.provenance.frame_digest`
    of the result equals the record's ``history_sha256`` when the log is
    intact. That equality is the audit the monitoring job runs before it
    trusts a served window.
    """
    if not record.rows:
        raise DataValidationError(
            f"the served request at {record.ts} carries no rows; "
            "a monitoring window needs observations"
        )
    frame = pd.DataFrame(record.rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.set_index("timestamp")
    if record.column not in frame.columns:
        raise DataValidationError(
            f"the served request at {record.ts} does not carry its own "
            f"forecast column '{record.column}'"
        )
    return frame


def parse_record_ts(record: ServedRequest) -> datetime:
    """Parse a record's ``ts`` stamp into an aware datetime."""
    return pd.Timestamp(record.ts).to_pydatetime()
