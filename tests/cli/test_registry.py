"""Tests for the ``registry`` CLI subcommand (ADR 0005).

The suite drives :func:`forecastforge.cli.main` directly, like the rest
of the CLI suite, and asserts the exit contract: ``0`` on success and
on a listed-but-empty registry, ``1`` on a failed registration or a
verification that does not verify, ``2`` on usage errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecastforge.cli import main
from forecastforge.models import Drift
from forecastforge.registry import save_model
from forecastforge.tracking import RunStore


@pytest.fixture
def workspace(tmp_path: Path) -> dict[str, Path]:
    """A finished run pinning a serialized model, plus both roots."""
    store_root = tmp_path / "mlruns"
    registry_root = tmp_path / "mlregistry"
    index = pd.date_range("2026-01-01", periods=60, freq="B")
    series = pd.Series(100.0 + np.arange(60, dtype="float64"), index=index)
    artifact = tmp_path / "model.json"
    save_model(Drift(window=20, horizon=7).fit(series), artifact)
    store = RunStore(store_root)
    run = store.start_run("pipeline", params={"model": "drift"})
    run.log_metrics({"mase": 0.51})
    run.log_artifact(artifact, name="model.json")
    run.finish()
    return {
        "store": store_root,
        "registry": registry_root,
        "run_id_path": store_root / run.run_id,
        "artifact": store_root / run.run_id / "artifacts" / "model.json",
    }


def _register(workspace: dict[str, Path]) -> int:
    """Register the fixture's run through the CLI."""
    return main(
        [
            "registry",
            "register",
            "spy-drift",
            workspace["run_id_path"].name,
            "model.json",
            "--store",
            str(workspace["store"]),
            "--registry-root",
            str(workspace["registry"]),
        ]
    )


class TestRegistryList:
    def test_empty_registry_lists_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["registry", "list", "--registry-root", str(tmp_path / "empty")]) == 0
        assert "no models registered" in capsys.readouterr().out

    def test_registered_model_is_listed(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _register(workspace) == 0
        capsys.readouterr()
        assert main(["registry", "list", "--registry-root", str(workspace["registry"])]) == 0
        out = capsys.readouterr().out
        assert "spy-drift" in out
        assert "v1 <- run" in out


class TestRegistryRegister:
    def test_register_reports_the_pointer_and_verifies(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _register(workspace) == 0
        out = capsys.readouterr().out
        assert "registered v1 <- run" in out
        assert "verify : spy-drift v1: verified" in out
        record = json.loads(
            (workspace["registry"] / "spy-drift" / "model.json").read_text(encoding="utf-8")
        )
        assert record["latest_version"] == 1

    def test_register_rejects_an_unknown_run(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert (
            main(
                [
                    "registry",
                    "register",
                    "spy-drift",
                    "20260101T000000-000000-deadbeef",
                    "model.json",
                    "--store",
                    str(workspace["store"]),
                    "--registry-root",
                    str(workspace["registry"]),
                ]
            )
            == 1
        )
        assert "error:" in capsys.readouterr().err

    def test_register_rejects_a_malformed_tag(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert (
            main(
                [
                    "registry",
                    "register",
                    "spy-drift",
                    workspace["run_id_path"].name,
                    "model.json",
                    "--store",
                    str(workspace["store"]),
                    "--registry-root",
                    str(workspace["registry"]),
                    "--tag",
                    "noequals",
                ]
            )
            == 1
        )
        assert "--tag expects key=value" in capsys.readouterr().err


class TestRegistryShow:
    def test_show_lists_versions_and_stages(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _register(workspace)
        capsys.readouterr()
        assert (
            main(
                [
                    "registry",
                    "promote",
                    "spy-drift",
                    "1",
                    "--stage",
                    "production",
                    "--registry-root",
                    str(workspace["registry"]),
                ]
            )
            == 0
        )
        capsys.readouterr()
        assert (
            main(["registry", "show", "spy-drift", "--registry-root", str(workspace["registry"])])
            == 0
        )
        out = capsys.readouterr().out
        assert "v1 <- run" in out
        assert "production: v1" in out

    def test_show_unknown_model_fails(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert (
            main(["registry", "show", "ghost", "--registry-root", str(workspace["registry"])]) == 1
        )
        assert "error:" in capsys.readouterr().err


class TestRegistryVerify:
    def test_verify_passes_on_agreement(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _register(workspace)
        capsys.readouterr()
        assert (
            main(
                [
                    "registry",
                    "verify",
                    "spy-drift",
                    "--store",
                    str(workspace["store"]),
                    "--registry-root",
                    str(workspace["registry"]),
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "verdict  : verified" in out
        assert workspace["run_id_path"].name in out  # the pointer line renders

    def test_verify_fails_on_drift(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _register(workspace)
        capsys.readouterr()
        artifact = workspace["artifact"]
        artifact.write_text('{"tampered": true}\n', encoding="utf-8")
        assert (
            main(
                [
                    "registry",
                    "verify",
                    "spy-drift",
                    "--store",
                    str(workspace["store"]),
                    "--registry-root",
                    str(workspace["registry"]),
                ]
            )
            == 1
        )
        assert "verdict  : drifted" in capsys.readouterr().out


class TestRegistryPromote:
    def test_promote_rejects_an_invalid_stage(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as excinfo:
            main(["registry", "promote", "spy-drift", "1", "--stage", "archived"])
        assert excinfo.value.code == 2

    def test_promote_rejects_an_unknown_version(
        self, workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]
    ) -> None:
        _register(workspace)
        capsys.readouterr()
        assert (
            main(
                [
                    "registry",
                    "promote",
                    "spy-drift",
                    "9",
                    "--stage",
                    "production",
                    "--registry-root",
                    str(workspace["registry"]),
                ]
            )
            == 1
        )
        assert "error:" in capsys.readouterr().err
