"""Tests for the performance scaling report."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from forecastforge.evaluation.scaling import (
    ScalingConfig,
    main,
    render_markdown,
    run_scaling,
    save_report,
)


class TestRunScaling:
    """The measurement pass itself."""

    def test_returns_all_three_measurements(self) -> None:
        result = run_scaling(ScalingConfig.fast())

        assert len(result.feature_timings) == len(ScalingConfig.fast().feature_lengths)
        assert len(result.fold_timings) == len(ScalingConfig.fast().backtest_steps)
        assert len(result.latencies) > 0
        # Environment pins are present and non-empty.
        names = [name for name, _ in result.environment]
        assert {"Python", "Platform", "forecastforge", "numpy", "pandas"} <= set(names)

    def test_feature_timings_are_sane(self) -> None:
        result = run_scaling(ScalingConfig.fast())
        for timing in result.feature_timings:
            assert timing.rows > 0
            assert timing.ms > 0.0
            assert timing.rows_per_second > 0.0

    def test_fold_counts_are_measured_not_requested(self) -> None:
        result = run_scaling(ScalingConfig.fast())
        for timing in result.fold_timings:
            assert timing.folds > 0
            assert timing.seconds > 0.0
            # Cost per fold is derived from the measured values.
            assert timing.ms_per_fold == pytest.approx(
                timing.seconds * 1000.0 / timing.folds, rel=1e-9
            )

    def test_latency_lists_unavailable_models(self) -> None:
        result = run_scaling(ScalingConfig.fast())
        by_name = {lat.model: lat for lat in result.latencies}
        # The whole catalog is represented: available models carry a
        # positive latency, unavailable ones carry 0.0 and the flag.
        assert "naive" in by_name
        assert by_name["naive"].available
        assert by_name["naive"].ms > 0.0
        for latency in by_name.values():
            if not latency.available:
                assert latency.ms == 0.0


class TestRenderMarkdown:
    """The report page's content."""

    @pytest.fixture(scope="class")
    @classmethod
    def page_text(cls) -> str:
        result = run_scaling(ScalingConfig.fast())
        return render_markdown(result)

    def test_contains_all_three_sections(self, page_text: str) -> None:
        assert "## Feature pipeline throughput" in page_text
        assert "## Backtest wall time versus fold count" in page_text
        assert "## Per-model fit + predict latency" in page_text
        assert "## Environment" in page_text

    def test_references_the_benchmark_report(self, page_text: str) -> None:
        assert "assets/benchmark_results.md" in page_text

    def test_honest_machine_language(self, page_text: str) -> None:
        # The page never claims hardware-absolute numbers: it names the
        # machine class and points at regeneration.
        assert "make performance" in page_text
        assert "median" in page_text

    def test_latency_table_lists_every_model(self, page_text: str) -> None:
        result = run_scaling(ScalingConfig.fast())
        for latency in result.latencies:
            assert f"`{latency.model}`" in page_text


class TestMain:
    """The command-line entry point."""

    def test_writes_page_without_figure_in_fast_mode(self, tmp_path: Path) -> None:
        exit_code = main(["--fast", "--output-dir", str(tmp_path)])
        assert exit_code == 0
        page = tmp_path / "performance.md"
        assert page.exists()
        # --fast implies no plot: the figure must not exist.
        assert not (tmp_path / "assets" / "scaling_report.png").exists()
        text = page.read_text(encoding="utf-8")
        assert text.startswith("# ForecastForge performance report")
        # No placeholder-shaped holes anywhere in the page.
        assert not re.search(r"\{\{|\}\}|TODO|XXX", text)

    def test_writes_figure_when_plotting(self, tmp_path: Path) -> None:
        pytest.importorskip("matplotlib")
        # --fast implies no plot (see main), so the figure path is exercised
        # directly through save_report, the same split test_benchmark uses.
        result = run_scaling(ScalingConfig.fast())
        page, figure = save_report(result, tmp_path)
        assert page.exists()
        assert figure is not None
        assert figure == tmp_path / "assets" / "scaling_report.png"
        assert figure.exists()
        assert figure.stat().st_size > 0
