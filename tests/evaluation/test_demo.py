"""Tests for the interactive demo snapshot and page.

The demo is a reporting artifact like the benchmark, so the tests check the
things that must never silently break: the snapshot's shape, its determinism
(same config, same bytes — the page is committed), and the self-containment
of the generated page (the data inlined, the controls wired to it).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forecastforge.evaluation.demo import (
    DemoConfig,
    build_snapshot,
    main,
    render_page,
)


@pytest.fixture(scope="module")
def snapshot() -> dict:
    """One fast snapshot shared by the read-only tests."""
    return build_snapshot(DemoConfig.fast())


class TestSnapshot:
    """The data behind the page."""

    def test_top_level_keys(self, snapshot: dict) -> None:
        assert {
            "generated_by",
            "package_version",
            "config",
            "history",
            "tail_rows",
            "models",
            "folds",
            "fold_scales",
            "metrics",
            "per_step_mae",
            "drift",
        } <= set(snapshot)

    def test_config_block_pins_the_run(self, snapshot: dict) -> None:
        cfg = DemoConfig.fast()
        config = snapshot["config"]
        assert config["seed"] == cfg.seed
        assert config["length"] == cfg.length
        assert config["initial_train"] == cfg.initial_train
        assert config["horizon"] == cfg.horizon
        assert config["step"] == cfg.step

    def test_history_matches_config_length(self, snapshot: dict) -> None:
        assert len(snapshot["history"]["values"]) == snapshot["config"]["length"]
        assert len(snapshot["history"]["timestamps"]) == snapshot["config"]["length"]

    def test_folds_carry_predictions_for_every_model(self, snapshot: dict) -> None:
        models = set(snapshot["models"])
        assert models  # at least the dependency-free baselines
        for fold in snapshot["folds"]:
            assert len(fold["predictions"]) == len(models)
            assert set(fold["predictions"]) == models
            for series in fold["predictions"].values():
                assert len(series) == snapshot["config"]["horizon"]
            assert len(fold["actual"]) == snapshot["config"]["horizon"]

    def test_metrics_cover_every_model(self, snapshot: dict) -> None:
        assert set(snapshot["metrics"]) == set(snapshot["models"])
        for metrics in snapshot["metrics"].values():
            assert {"mae", "rmse", "mase", "smape", "directional_accuracy"} <= set(metrics)
            assert metrics["mae"] > 0.0

    def test_per_step_mae_has_one_entry_per_step(self, snapshot: dict) -> None:
        horizon = snapshot["config"]["horizon"]
        for model, steps in snapshot["per_step_mae"].items():
            assert len(steps) == horizon, model
            assert all(value >= 0.0 for value in steps)

    def test_drift_block_is_complete_and_in_band(self, snapshot: dict) -> None:
        drift = snapshot["drift"]
        assert drift["feature"] == "log_return"
        assert drift["psi"] >= 0.0
        assert {"stable", "moderate"} <= set(drift["bands"])
        # The demo series is one deterministic regime: its log returns must
        # read as stable-to-moderate, never a false "significant shift".
        assert drift["psi"] < drift["bands"]["moderate"]

    def test_models_are_the_pinned_set(self, snapshot: dict) -> None:
        # The baselines are always present; ETS rides along when its extra
        # is installed (it is in the all-extras environment that regenerates
        # the committed page).
        assert {"naive", "seasonal_naive", "moving_average", "drift"} <= set(snapshot["models"])


class TestDeterminism:
    """The committed page must be byte-stable across regenerations."""

    def test_same_config_same_bytes(self) -> None:
        first = render_page(build_snapshot(DemoConfig.fast()))
        second = render_page(build_snapshot(DemoConfig.fast()))
        assert first == second

    def test_json_snapshot_is_round_trippable(self, snapshot: dict) -> None:
        payload = json.dumps(snapshot, separators=(",", ":"))
        assert json.loads(payload) == snapshot


class TestPage:
    """The generated markdown page."""

    @pytest.fixture(scope="class")
    @classmethod
    def page(cls, snapshot: dict) -> str:
        return render_page(snapshot)

    def test_title_and_prose(self, page: str) -> None:
        assert page.startswith("# Interactive demo")
        assert "python -m forecastforge.evaluation.demo" in page
        assert "make demo-data" in page

    def test_data_is_inlined_not_fetched(self, page: str) -> None:
        # The page embeds the snapshot in an application/json script block;
        # it must not fetch anything at runtime.
        assert 'type="application/json" id="ff-data"' in page
        assert "fetch(" not in page
        assert "XMLHttpRequest" not in page

    def test_controls_and_panels_present(self, page: str) -> None:
        for element_id in (
            "ff-demo-root",
            "ff-models",
            "ff-fold",
            "ff-view-forecast",
            "ff-view-error",
            "ff-chart",
            "ff-cards",
            "ff-table-body",
            "ff-drift",
        ):
            assert f'id="{element_id}"' in page

    def test_no_unrendered_template_holes(self, page: str) -> None:
        # The template is .format()-ed: leftover braces from the template
        # layer or the JS layer's own braces escaping would show here.
        for hole in ("{json}", "{script}", "{version}", "{seed}", "{max_fold}"):
            assert hole not in page

    def test_page_size_is_reasonable(self, page: str) -> None:
        # Self-contained, but not bloated: well under a megabyte keeps the
        # docs site snappy.
        assert 10_000 < len(page) < 1_000_000


class TestMain:
    """The command-line entry point."""

    def test_writes_both_artifacts(self, tmp_path: Path) -> None:
        exit_code = main(["--fast", "--output-dir", str(tmp_path)])
        assert exit_code == 0
        json_path = tmp_path / "assets" / "demo_data.json"
        page_path = tmp_path / "demo.md"
        assert json_path.exists()
        assert page_path.exists()
        # The JSON file parses and carries the same shape as the module API.
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert "folds" in data
        # The page embeds the JSON payload.
        page_text = page_path.read_text(encoding="utf-8")
        assert 'id="ff-data"' in page_text

    def test_regeneration_is_byte_stable(self, tmp_path: Path) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        main(["--fast", "--output-dir", str(first)])
        main(["--fast", "--output-dir", str(second)])
        for relative in ("assets/demo_data.json", "demo.md"):
            assert (first / relative).read_bytes() == (second / relative).read_bytes(), relative
