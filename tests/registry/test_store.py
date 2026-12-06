"""Tests for the model registry (ADR 0005).

The registry's contract: a registered model is a versioned pointer to a
finished run's pinned artifact; nothing is copied, only finished runs
can back a registration, and ``verify`` re-hashes the pointed-to bytes
so drift between the registry pin, the run record, and the artifact on
disk is detectable. The record on disk is the auditor's object, so the
tests read it back through the registry, not through in-memory state.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastforge.core.errors import TrackingError
from forecastforge.models import Drift, MovingAverage, Naive, SeasonalNaive
from forecastforge.models.base import Forecaster
from forecastforge.registry import ModelRegistry, save_model
from forecastforge.tracking import RunStore


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    """A run-store root and a registry root under one tmp directory."""
    return tmp_path / "store", tmp_path / "registry"


def _pinned_model(directory: Path) -> Path:
    """A fitted, serialized drift model on disk (the artifact to pin)."""
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    series = pd.Series(100.0 + np.arange(60, dtype="float64"), index=index)
    model = Drift(window=20, horizon=7).fit(series)
    path = directory / "model.json"
    save_model(model, path)
    return path


@pytest.fixture
def seeded_run(roots: tuple[Path, Path], tmp_path: Path) -> tuple[RunStore, str]:
    """A finished run carrying one pinned ``model.json`` artifact."""
    store_root, _ = roots
    store = RunStore(store_root)
    run = store.start_run("pipeline", params={"model": "drift"}, tags={"surface": "test"})
    run.log_metrics({"mase": 0.51})
    run.log_artifact(_pinned_model(tmp_path), name="model.json")
    run.finish()
    return store, run.run_id


class TestRegister:
    def test_first_registration_appends_version_one(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        resolved = registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        assert resolved.version == 1
        assert resolved.run_id == run_id
        assert resolved.artifact == "model.json"
        assert len(resolved.sha256) == 64
        assert resolved.bytes > 0
        model = registry.show("spy-drift")
        assert model.latest_version == 1
        assert "T" in model.created_utc

    def test_versions_are_monotonic_per_model(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        first = registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        second = registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        assert (first.version, second.version) == (1, 2)
        assert registry.show("spy-drift").latest_version == 2

    def test_record_is_plain_json_on_disk(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register(
            "spy-drift", run_id, "model.json", store_root=store_root, tags={"asset": "SPY"}
        )
        record = json.loads(
            (registry_root / "spy-drift" / "model.json").read_text(encoding="utf-8")
        )
        assert record["registry_version"] == 1
        assert record["name"] == "spy-drift"
        assert record["tags"] == {"asset": "SPY"}
        assert record["versions"][0]["run_id"] == run_id

    def test_rejects_a_running_run(self, roots: tuple[Path, Path], tmp_path: Path) -> None:
        store_root, registry_root = roots
        store = RunStore(store_root)
        run = store.start_run("pipeline")
        run.log_artifact(_pinned_model(tmp_path), name="model.json")
        registry = ModelRegistry(registry_root)
        with pytest.raises(TrackingError, match="still running"):
            registry.register("spy-drift", run.run_id, "model.json", store_root=store_root)

    def test_rejects_a_missing_artifact(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        with pytest.raises(TrackingError, match="does not carry artifact"):
            registry.register("spy-drift", run_id, "summary.txt", store_root=store_root)

    def test_rejects_a_missing_run(self, roots: tuple[Path, Path]) -> None:
        _, registry_root = roots
        registry = ModelRegistry(registry_root)
        with pytest.raises(TrackingError, match="no run"):
            registry.register("spy-drift", "20260101T000000-000000-deadbeef", "model.json")

    def test_rejects_an_invalid_name(self, roots: tuple[Path, Path]) -> None:
        _, registry_root = roots
        registry = ModelRegistry(registry_root)
        for bad in ("", "UPPER", "has space", "../escape", ".hidden", "x" * 65):
            with pytest.raises(TrackingError, match="invalid"):
                registry.register(bad, "any-run", "model.json")


class TestLoadAndStages:
    def test_load_defaults_to_the_latest_version(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        assert registry.load("spy-drift").version == 2
        assert registry.load("spy-drift", version=1).version == 1

    def test_promote_and_load_by_stage(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        registry.promote("spy-drift", 1, "staging")
        registry.promote("spy-drift", 2, "production")
        assert registry.load("spy-drift", stage="staging").version == 1
        assert registry.load("spy-drift", stage="production").version == 2

    def test_load_by_unpromoted_stage_fails(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        with pytest.raises(TrackingError, match="no production pointer"):
            registry.load("spy-drift", stage="production")

    def test_promote_rejects_unknown_stage_and_version(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        with pytest.raises(TrackingError, match="stage must be"):
            registry.promote("spy-drift", 1, "archived")
        with pytest.raises(TrackingError, match="no version 9"):
            registry.promote("spy-drift", 9, "production")

    def test_version_and_stage_are_mutually_exclusive(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        with pytest.raises(ValueError, match="either version or stage"):
            registry.load("spy-drift", version=1, stage="production")

    def test_show_unknown_model_fails(self, roots: tuple[Path, Path]) -> None:
        _, registry_root = roots
        with pytest.raises(TrackingError, match="no model"):
            ModelRegistry(registry_root).show("ghost")


class TestList:
    def test_empty_registry_lists_nothing(self, roots: tuple[Path, Path]) -> None:
        _, registry_root = roots
        assert ModelRegistry(registry_root).list_models() == []

    def test_list_is_sorted_by_name(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("zz-model", run_id, "model.json", store_root=store_root)
        registry.register("aa-model", run_id, "model.json", store_root=store_root)
        names = [model.name for model in registry.list_models()]
        assert names == sorted(names)


class TestVerify:
    def test_a_fresh_registration_verifies(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        verification = registry.verify("spy-drift", store_root=store_root)
        assert verification.verdict == "verified"
        assert verification.expected_sha256 == verification.record_sha256
        assert verification.expected_sha256 == verification.actual_sha256

    def test_tampered_artifact_bytes_drift(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        artifact = store_root / run_id / "artifacts" / "model.json"
        artifact.write_text('{"tampered": true}\n', encoding="utf-8")
        verification = registry.verify("spy-drift", store_root=store_root)
        assert verification.verdict == "drifted"
        assert verification.actual_sha256 != verification.expected_sha256

    def test_edited_run_record_drift(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        record_path = store_root / run_id / "run.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["artifacts"]["model.json"]["sha256"] = "0" * 64
        record_path.write_text(json.dumps(record), encoding="utf-8")
        verification = registry.verify("spy-drift", store_root=store_root)
        assert verification.verdict == "drifted"
        assert verification.record_sha256 == "0" * 64

    def test_missing_artifact_reports_missing(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        (store_root / run_id / "artifacts" / "model.json").unlink()
        assert registry.verify("spy-drift", store_root=store_root).verdict == "missing"

    def test_missing_run_reports_missing(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        shutil.rmtree(store_root / run_id)
        assert registry.verify("spy-drift", store_root=store_root).verdict == "missing"

    def test_verify_unknown_version_fails(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        with pytest.raises(TrackingError, match="no version 5"):
            registry.verify("spy-drift", version=5, store_root=store_root)


class TestSerializationFlag:
    def test_baselines_declare_serialization_support(self) -> None:
        for model in (Naive, SeasonalNaive, MovingAverage, Drift):
            assert model.supports_serialization is True

    def test_forecaster_base_does_not(self) -> None:
        assert Forecaster.supports_serialization is False

    def test_naive_from_dict_restores_a_fitted_model(self) -> None:
        index = pd.date_range("2026-01-01", periods=10, freq="B")
        series = pd.Series(np.arange(10, dtype="float64"), index=index)
        original = Naive(horizon=3).fit(series)
        restored = Naive.from_dict(original.to_dict())
        assert restored._fitted is True
        assert (restored.predict() == original.predict()).all()


class TestLookupHardening:
    """Lookups validate the name and the record, not only registration."""

    @pytest.mark.parametrize("name", ["..", "../registry", "..\\outside", "Upper", ""])
    def test_invalid_names_are_refused_on_every_lookup(
        self, roots: tuple[Path, Path], name: str
    ) -> None:
        _, registry_root = roots
        registry = ModelRegistry(registry_root)
        with pytest.raises(TrackingError, match="is invalid"):
            registry.show(name)
        with pytest.raises(TrackingError, match="is invalid"):
            registry.load(name)
        with pytest.raises(TrackingError, match="is invalid"):
            registry.promote(name, 1, "production")

    def test_dot_dot_cannot_read_a_record_above_the_root(self, tmp_path: Path) -> None:
        """Regression: show('..') used to load <root>/../model.json."""
        registry_root = tmp_path / "inner" / "registry"
        registry_root.mkdir(parents=True)
        outside = {
            "registry_version": 1,
            "name": "outside",
            "created_utc": "2026-01-01T00:00:00+00:00",
            "latest_version": 0,
            "stages": {},
            "versions": [],
        }
        (tmp_path / "inner" / "model.json").write_text(json.dumps(outside), encoding="utf-8")
        with pytest.raises(TrackingError, match="is invalid"):
            ModelRegistry(registry_root).show("..")

    def test_malformed_record_raises_tracking_error_naming_the_file(
        self, roots: tuple[Path, Path]
    ) -> None:
        _, registry_root = roots
        directory = registry_root / "broken"
        directory.mkdir(parents=True)
        (directory / "model.json").write_text(
            json.dumps({"registry_version": 1, "name": "broken"}), encoding="utf-8"
        )
        registry = ModelRegistry(registry_root)
        with pytest.raises(TrackingError, match=r"model\.json is malformed: KeyError"):
            registry.show("broken")
        with pytest.raises(TrackingError, match="is malformed"):
            registry.list_models()

    def test_stage_pointing_at_a_missing_version_is_a_tracking_error(
        self, roots: tuple[Path, Path], seeded_run: tuple[RunStore, str]
    ) -> None:
        store_root, registry_root = roots
        _, run_id = seeded_run
        registry = ModelRegistry(registry_root)
        registry.register("spy-drift", run_id, "model.json", store_root=store_root)
        path = registry_root / "spy-drift" / "model.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["stages"] = {"production": 9}
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(TrackingError, match="has no version 9"):
            registry.load("spy-drift", stage="production")
