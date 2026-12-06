"""Tests for the served-request log (the ADR 0003 data plumbing).

The recorder is opt-in: the default application records nothing, a
configured application writes one JSONL record per served forecast, and
the reader reconstructs a frame that digests byte-identically to the
``history_sha256`` the response carried — the property the monitoring
job's audit relies on.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forecastforge.core.errors import DataValidationError
from forecastforge.monitoring.provenance import frame_digest
from forecastforge.serving.app import create_app
from forecastforge.serving.request_log import (
    RequestLogWriter,
    ServedRequest,
    frame_from_record,
    read_request_log,
)
from forecastforge.serving.settings import ServingSettings


@pytest.fixture
def payload() -> dict[str, Any]:
    """A deterministic 120-row close history with a forecast request."""
    index = pd.date_range("2025-06-01", periods=120, freq="D")
    values = 100.0 + np.sin(np.arange(120) / 7.0) * 5.0
    rows = [
        {"timestamp": stamp.isoformat(), "close": round(float(value), 6)}
        for stamp, value in zip(index, values, strict=True)
    ]
    return {
        "series": rows,
        "column": "close",
        "model": "seasonal_naive",
        "model_params": {"season": 7},
        "horizon": 5,
    }


def test_default_application_records_nothing(payload: dict[str, Any]) -> None:
    client = TestClient(create_app(ServingSettings()))
    assert client.app.state.request_log is None  # type: ignore[union-attr]
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 200


def test_configured_application_records_one_line_per_forecast(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    log = tmp_path / "requests.jsonl"
    client = TestClient(create_app(ServingSettings(request_log_path=log)))
    assert client.app.state.request_log is not None  # type: ignore[union-attr]

    first = client.post("/v1/forecast", json=payload)
    assert first.status_code == 200
    second = client.post("/v1/forecast", json=payload)
    assert second.status_code == 200
    # Non-forecast routes record nothing.
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/models").status_code == 200

    records = list(read_request_log(log))
    assert len(records) == 2
    record = records[0]
    assert record.model == "seasonal_naive"
    assert record.column == "close"
    assert record.horizon == 5
    assert record.model_params == {"season": 7}
    assert record.request_id is not None
    assert len(record.rows) == 120


def test_reconstructed_frame_digests_like_the_response(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """The audit property: rebuild == the digest the response pinned."""
    log = tmp_path / "requests.jsonl"
    client = TestClient(create_app(ServingSettings(request_log_path=log)))
    response = client.post("/v1/forecast", json=payload)
    assert response.status_code == 200
    served_digest = response.json()["history_sha256"]

    record = next(iter(read_request_log(log)))
    assert record.history_sha256 == served_digest
    assert frame_digest(frame_from_record(record)) == served_digest


def test_reader_rejects_malformed_lines(tmp_path: Path) -> None:
    log = tmp_path / "requests.jsonl"
    writer = RequestLogWriter(log)
    writer.append(
        ServedRequest(
            ts="2026-01-01T00:00:00+00:00",
            model="naive",
            horizon=3,
            column="close",
            history_sha256="a" * 64,
            rows=[{"timestamp": "2026-01-01T00:00:00+00:00", "close": 1.0}],
        )
    )
    # A line that is not JSON at all.
    with log.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    with pytest.raises(DataValidationError, match="not valid JSON"):
        list(read_request_log(log))

    # A JSON line missing the required fields.
    intact = [line for line in log.read_text().splitlines() if line.startswith('{"record')]
    log.write_text("\n".join(intact) + "\n" + json.dumps({"model": "naive"}) + "\n")
    with pytest.raises(DataValidationError, match="missing record fields"):
        list(read_request_log(log))

    # A record from an unsupported schema version.
    record = json.loads(intact[0])
    record["record_version"] = 99
    log.write_text(json.dumps(record) + "\n")
    with pytest.raises(DataValidationError, match="record_version"):
        list(read_request_log(log))


def test_frame_from_record_rejects_missing_column(tmp_path: Path) -> None:
    record = ServedRequest(
        ts="2026-01-01T00:00:00+00:00",
        model="naive",
        horizon=3,
        column="close",
        history_sha256="a" * 64,
        rows=[{"timestamp": "2026-01-01T00:00:00+00:00", "open": 1.0}],
    )
    with pytest.raises(DataValidationError, match="does not carry its own"):
        frame_from_record(record)
    empty = ServedRequest(
        ts="2026-01-01T00:00:00+00:00",
        model="naive",
        horizon=3,
        column="close",
        history_sha256="a" * 64,
        rows=[],
    )
    with pytest.raises(DataValidationError, match="carries no rows"):
        frame_from_record(empty)


def test_concurrent_appends_keep_one_record_per_line(tmp_path: Path) -> None:
    """Records from concurrent request threads never interleave.

    The forecast route runs on a thread pool and a record with a long
    history is megabytes of JSON; the writer serializes appends so every
    line stays a complete record.
    """
    writer = RequestLogWriter(tmp_path / "served.jsonl")
    rows = [
        {"timestamp": f"2025-01-01T00:00:{i % 60:02d}", "close": float(i)} for i in range(5_000)
    ]
    threads_count = 8
    per_thread = 4

    def worker(number: int) -> None:
        for _ in range(per_thread):
            writer.append(
                ServedRequest(
                    ts="2026-01-01T00:00:00+00:00",
                    model="naive",
                    horizon=1,
                    column="close",
                    history_sha256=f"{number:064d}",
                    rows=rows,
                )
            )

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = list(read_request_log(writer.path))
    assert len(records) == threads_count * per_thread
    assert all(len(record.rows) == len(rows) for record in records)
