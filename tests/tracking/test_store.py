"""Tests for the digest-pinned run store (ADR 0004).

The store's contract: a run records parameters, metrics, tags, data
provenance (the one digest formula), and artifacts (pinned by the
SHA-256 of their bytes); ``finish()`` freezes it, and any later
logging raises ``TrackingError``. The record on disk is the auditor's
object, so the tests read it back through the store, not through the
in-memory object.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import TrackingError
from forecastforge.monitoring.provenance import frame_digest
from forecastforge.tracking import Run, RunStore, load_run_record


@pytest.fixture
def frame() -> pd.DataFrame:
    """A small deterministic frame for provenance pinning."""
    index = pd.date_range("2026-01-01", periods=30, freq="B")
    return pd.DataFrame({"close": 100.0 + np.arange(30.0) * 0.1}, index=index)


def test_start_run_writes_a_running_record(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = store.start_run("pipeline", params={"seed": 2024}, tags={"surface": "cli"})
    record = load_run_record(run.directory)
    assert record["status"] == "running"
    assert record["name"] == "pipeline"
    assert record["params"] == {"seed": 2024}
    assert record["tags"] == {"surface": "cli"}
    assert record["run_id"] == run.run_id


def test_run_id_is_unique_and_sortable(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    ids = [store.start_run("pipeline").run_id for _ in range(5)]
    assert len(set(ids)) == 5
    assert ids == sorted(ids)


def test_log_metrics_and_frame_pin_by_the_one_formula(tmp_path: Path, frame: pd.DataFrame) -> None:
    store = RunStore(tmp_path)
    run = store.start_run("pipeline")
    run.log_metrics({"mase": 0.98, "mae": 1.25})
    run.log_frame(frame, "history")
    record = load_run_record(run.directory)
    assert record["metrics"] == {"mase": 0.98, "mae": 1.25}
    assert record["data"]["history"]["rows"] == 30
    assert record["data"]["history"]["sha256"] == frame_digest(frame)


def test_log_artifact_pins_the_bytes(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = store.start_run("pipeline")
    source = tmp_path / "report.md"
    source.write_text("# summary\nnumbers\n")
    block = run.log_artifact(source, name="summary.md")
    stored = run.directory / "artifacts" / "summary.md"
    assert stored.read_text() == source.read_text()
    assert block == {
        "name": "summary.md",
        "bytes": stored.stat().st_size,
        "sha256": hashlib.sha256(stored.read_bytes()).hexdigest(),
    }
    record = load_run_record(run.directory)
    assert record["artifacts"]["summary.md"] == block


def test_log_artifact_rejects_missing_file_and_duplicates(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = store.start_run("pipeline")
    with pytest.raises(TrackingError, match="not a file"):
        run.log_artifact(tmp_path / "does-not-exist.txt")
    source = tmp_path / "report.md"
    source.write_text("content")
    run.log_artifact(source, name="report.md")
    with pytest.raises(TrackingError, match="already exists"):
        run.log_artifact(source, name="report.md")


def test_finish_freezes_the_run(tmp_path: Path, frame: pd.DataFrame) -> None:
    store = RunStore(tmp_path)
    run = store.start_run("pipeline")
    run.log_frame(frame, "history")
    run.finish()
    record = load_run_record(run.directory)
    assert record["status"] == "finished"
    assert "ended_utc" in record
    with pytest.raises(TrackingError, match="frozen"):
        run.log_metrics({"mase": 1.0})
    with pytest.raises(TrackingError, match="frozen"):
        run.log_param("seed", 7)
    with pytest.raises(TrackingError, match="frozen"):
        run.set_tag("x", 1)
    with pytest.raises(TrackingError, match="frozen"):
        run.log_frame(frame, "history2")
    with pytest.raises(TrackingError, match="frozen"):
        run.finish()


def test_list_load_and_latest(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    empty = RunStore(tmp_path / "missing")
    assert empty.list_runs() == []
    assert empty.latest() is None
    first = store.start_run("pipeline", params={"i": 1})
    first.finish()
    second = store.start_run("compare", params={"i": 2})
    second.finish()
    assert [record.run_id for record in store.list_runs()] == [first.run_id, second.run_id]
    loaded = store.load_run(first.run_id)
    assert loaded.name == "pipeline"
    assert loaded.params == {"i": 1}
    assert loaded.status == "finished"
    assert store.latest().run_id == second.run_id
    with pytest.raises(ValueError, match="no run"):
        store.load_run("20200101T000000Z-deadbeef")


def test_load_run_record_rejects_malformed_records(tmp_path: Path) -> None:
    directory = tmp_path / "not-a-run"
    directory.mkdir()
    with pytest.raises(TrackingError, match="does not exist"):
        load_run_record(directory)
    (directory / "run.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(TrackingError, match="not valid JSON"):
        load_run_record(directory)
    (directory / "run.json").write_text(json.dumps({"record_version": 42}), encoding="utf-8")
    with pytest.raises(TrackingError, match="unsupported record schema"):
        load_run_record(directory)


def test_to_markdown_renders_the_record(tmp_path: Path, frame: pd.DataFrame) -> None:
    store = RunStore(tmp_path)
    run: Run = store.start_run("pipeline", params={"seed": 2024})
    run.log_frame(frame, "history")
    run.log_metrics({"mase": 0.987654})
    run.finish()
    markdown = run.to_markdown()
    assert run.run_id in markdown
    assert "finished" in markdown
    assert "mase" in markdown
    assert "0.987654" in markdown
    assert "history" in markdown
