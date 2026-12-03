"""Tests for the real-market performance measurements.

The measurements are a reporting tool, so the tests check that they report
the right things — the provenance each measurement pins, the shape of the
timing tables, and the honesty rules (unavailable models listed, fold
counts measured) — rather than any particular number. The suite runs
network-free through an injected stub loader standing in for the Yahoo
connector, exactly the pattern the market benchmark tests use.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pytest

from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation import market_scaling
from forecastforge.evaluation.market_scaling import (
    MarketScalingConfig,
    render_markdown,
    run_market_scaling,
    save_report,
)
from forecastforge.schemas.time_series import TimeSeries

_STUB_SEED = 7
_STUB_LENGTH = 400
_STUB_SYMBOL = "STUB"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _stub_loader() -> Callable[[str], TimeSeries]:
    """Return a deterministic, network-free stand-in for the Yahoo connector."""
    source = SyntheticSource(config=SyntheticConfig(seed=_STUB_SEED, length=_STUB_LENGTH))

    def load(symbol: str) -> TimeSeries:
        return source.fetch(symbol=symbol)

    return load


def _tiny_config(**overrides: object) -> MarketScalingConfig:
    """Return a small configuration: short series, few repeats."""
    fields: dict[str, object] = {
        "symbols": (_STUB_SYMBOL,),
        "backtest_initial_train": 200,
        "backtest_step": 100,
        "repeats": 2,
    }
    fields.update(overrides)
    return MarketScalingConfig(**fields)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def tiny_result() -> object:
    """Run the tiny market scaling once and share it across the tests."""
    return run_market_scaling(_tiny_config(), loader=_stub_loader())


@pytest.fixture(scope="module")
def page_text(tiny_result: object) -> str:
    """Render the tiny run's report page once."""
    return render_markdown(tiny_result)  # type: ignore[arg-type]


class TestRunMarketScaling:
    """The measurement pass itself."""

    def test_one_timing_per_symbol(self, tiny_result: object) -> None:
        cfg = tiny_result.config  # type: ignore[attr-defined]
        assert len(tiny_result.timings) == len(cfg.symbols)  # type: ignore[attr-defined]
        assert [t.symbol for t in tiny_result.timings] == list(cfg.symbols)  # type: ignore[attr-defined]

    def test_provenance_is_pinned(self, tiny_result: object) -> None:
        for timing in tiny_result.timings:  # type: ignore[attr-defined]
            assert timing.source == "synthetic"  # the stub, honestly labelled
            assert timing.rows == _STUB_LENGTH
            assert _SHA256_PATTERN.match(timing.frame_sha256)
            assert timing.first
            assert timing.last

    def test_timings_are_sane(self, tiny_result: object) -> None:
        for timing in tiny_result.timings:  # type: ignore[attr-defined]
            assert timing.pipeline_ms > 0.0
            assert timing.rows_per_second > 0.0
            assert timing.backtest_seconds > 0.0
            assert timing.folds > 0
            assert timing.ms_per_fold == pytest.approx(
                timing.backtest_seconds * 1000.0 / timing.folds, rel=1e-9
            )

    def test_fold_count_is_measured(self, tiny_result: object) -> None:
        timing = tiny_result.timings[0]  # type: ignore[attr-defined]
        # 400 rows, initial window 200, step 100 -> the layout itself
        # determines the count; the measurement reports it, never assumes it.
        assert timing.folds > 1

    def test_latency_grid_covers_every_model_and_symbol(self, tiny_result: object) -> None:
        result = tiny_result  # type: ignore[attr-defined]
        pairs = {(lat.model, lat.symbol) for lat in result.latencies}
        for model in (
            "naive",
            "seasonal_naive",
            "moving_average",
            "drift",
            "ets",
            "arima",
            "lightgbm",
        ):
            for symbol in result.config.symbols:
                assert (model, symbol) in pairs
        # Available models carry a positive latency; unavailable ones None.
        for lat in result.latencies:
            if lat.ms is not None:
                assert lat.ms > 0.0

    def test_backtest_models_match_the_synthetic_set(self, tiny_result: object) -> None:
        result = tiny_result  # type: ignore[attr-defined]
        assert {"naive", "seasonal_naive", "moving_average", "drift"} <= set(result.models_backtest)


class TestDeterminismAndProvenance:
    """The same frame must carry the same digest across runs."""

    def test_frame_digest_is_stable(self) -> None:
        first = run_market_scaling(_tiny_config(), loader=_stub_loader())
        second = run_market_scaling(_tiny_config(), loader=_stub_loader())
        assert first.timings[0].frame_sha256 == second.timings[0].frame_sha256

    def test_different_data_changes_the_digest(self) -> None:
        loader_a = _stub_loader()

        other_source = SyntheticSource(config=SyntheticConfig(seed=99, length=_STUB_LENGTH))
        result_a = run_market_scaling(_tiny_config(), loader=loader_a)
        result_b = run_market_scaling(
            _tiny_config(), loader=lambda symbol: other_source.fetch(symbol=symbol)
        )
        assert result_a.timings[0].frame_sha256 != result_b.timings[0].frame_sha256


class TestRenderMarkdown:
    """The report page's content."""

    def test_contains_all_sections(self, page_text: str) -> None:
        for heading in (
            "## Data provenance",
            "## Feature pipeline throughput",
            "## Backtest cost per fold",
            "## Per-model fit + predict latency",
            "## Environment",
        ):
            assert heading in page_text

    def test_links_the_synthetic_report(self, page_text: str) -> None:
        assert "../performance.md" in page_text

    def test_provenance_carries_the_digest(self, page_text: str, tiny_result: object) -> None:
        digest = tiny_result.timings[0].frame_sha256[:16]  # type: ignore[attr-defined]
        assert f"`{digest}…`" in page_text

    def test_unavailable_models_are_listed(self, page_text: str) -> None:
        # LightGBM's presence in the grid depends on the installed extras;
        # either way it must be named, never silently dropped.
        assert "`lightgbm`" in page_text


class TestSaveReport:
    """The artifact writer."""

    def test_writes_page_and_optional_figure(self, tmp_path: Path) -> None:
        pytest.importorskip("matplotlib")
        result = run_market_scaling(_tiny_config(), loader=_stub_loader())
        page, figure = save_report(result, tmp_path)
        assert page == tmp_path / "market_performance.md"
        assert page.exists()
        assert figure == tmp_path / "market_performance.png"
        assert figure is not None
        assert figure.exists()
        assert figure.stat().st_size > 0


class TestMain:
    """The command-line entry point."""

    def test_fast_mode_writes_page_without_network(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The default loader hits Yahoo; point the module's loader factory at
        # the stub so this test proves the CLI path end to end without a
        # network dependency.
        monkeypatch.setattr(market_scaling, "_yfinance_loader", lambda cfg: _stub_loader())
        exit_code = market_scaling.main(
            ["--fast", "--no-plot", "--symbols", _STUB_SYMBOL, "--output-dir", str(tmp_path)]
        )
        assert exit_code == 0
        assert (tmp_path / "market_performance.md").exists()
