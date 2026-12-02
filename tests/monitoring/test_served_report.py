"""Tests for the served-history mode of the monitoring batch job.

The job's served mode reads a request log the serving application
wrote, audits the frame against the digest the response pinned, and
cuts the same windows the synthetic mode cuts — the data source is the
only thing that changes. The tests write real logs through the serving
app, so the whole chain (recorder → reader → audit → monitors) runs
network-free.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pipelines.monitoring_report import load_served_frame, run_report

from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.serving import create_app
from forecastforge.serving.settings import ServingSettings

_TOTAL_ROWS = 504
_REFERENCE_ROWS = 300
_RECENT_ROWS = 204


@pytest.fixture
def served_frame() -> pd.DataFrame:
    """The deterministic synthetic series the tests serve through the API."""
    return SyntheticSource(SyntheticConfig(seed=2024, length=_TOTAL_ROWS)).fetch(symbol="MON").frame


@pytest.fixture
def request_log(tmp_path: Path, served_frame: pd.DataFrame) -> Path:
    """A JSONL log written by the real serving application."""
    rows = [
        {
            "timestamp": stamp.isoformat(),
            **{
                name: float(value) for name, value in zip(served_frame.columns, values, strict=True)
            },
        }
        for stamp, values in zip(
            served_frame.index, served_frame.itertuples(index=False, name=None), strict=True
        )
    ]
    log = tmp_path / "requests.jsonl"
    client = TestClient(create_app(ServingSettings(request_log_path=log)))
    response = client.post(
        "/v1/forecast",
        json={
            "series": rows,
            "column": "close",
            "model": "seasonal_naive",
            "model_params": {"season": 5},
            "horizon": 5,
        },
    )
    assert response.status_code == 200, response.text[:200]
    return log


def test_load_served_frame_passes_the_digest_audit(request_log: Path) -> None:
    frame, digest = load_served_frame(request_log)
    assert len(frame) == _TOTAL_ROWS
    assert len(digest) == 64


def test_served_mode_writes_alert_clean_reports(tmp_path: Path, request_log: Path) -> None:
    out = tmp_path / "reports"
    exit_code = run_report(out_dir=out, run_id="served-test", seed=2024, request_log=request_log)
    assert exit_code == 0
    summary: dict[str, Any] = json.loads((out / "served-test" / "summary.json").read_text())
    assert summary["source"]["mode"] == "served"
    assert summary["source"]["rows"] == _TOTAL_ROWS
    assert summary["source"]["history_sha256"] == load_served_frame(request_log)[1]
    assert summary["alerts"] == []
    # Only the log-return is monitored when the served history carries no volume.
    drift_markdown = (out / "served-test" / "drift.md").read_text()
    assert "log_return" in drift_markdown


def test_digest_audit_fails_on_a_tampered_log(tmp_path: Path, request_log: Path) -> None:
    lines = request_log.read_text().splitlines()
    record = json.loads(lines[0])
    record["rows"] = record["rows"][:-1]  # drop one row: the digest no longer matches
    lines[0] = json.dumps(record)
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text("\n".join(lines) + "\n")
    with pytest.raises(SystemExit, match="digest audit failed"):
        load_served_frame(tampered)


def test_served_mode_rejects_a_short_history(tmp_path: Path, served_frame: pd.DataFrame) -> None:
    log = tmp_path / "short.jsonl"
    rows = [
        {
            "timestamp": stamp.isoformat(),
            "close": float(value),
        }
        for stamp, value in served_frame["close"].iloc[:200].items()
    ]
    client = TestClient(create_app(ServingSettings(request_log_path=log)))
    response = client.post(
        "/v1/forecast",
        json={
            "series": rows,
            "column": "close",
            "model": "naive",
            "model_params": {},
            "horizon": 5,
        },
    )
    assert response.status_code == 200
    with pytest.raises(SystemExit, match="needs at least"):
        run_report(out_dir=tmp_path / "out", run_id="short", seed=2024, request_log=log)


def test_empty_log_fails_with_guidance(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(SystemExit, match="carries no served requests"):
        load_served_frame(empty)
