"""Tests for the real-market benchmark.

The benchmark is a reporting tool, so the tests check the reporting contract —
the models it claims to have run, the provenance that makes a run auditable,
and the honesty rules — rather than any particular accuracy number. The data
comes from the deterministic synthetic generator through an injected loader,
so the whole suite is network-free; the Yahoo connector itself is covered by
the data-source tests.

The load-bearing test is the consistency one: on the same series, the market
benchmark and the synthetic benchmark must produce identical pooled scores.
That is what "the same methodology" means here — not similar numbers, the
same numbers.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from forecastforge.core.errors import DataValidationError
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation.benchmark import BenchmarkConfig, build_models, run_benchmark
from forecastforge.evaluation.market_benchmark import (
    MarketBenchmarkConfig,
    MarketBenchmarkResult,
    main,
    render_markdown,
    run_market_benchmark,
    save_report,
)
from forecastforge.schemas.time_series import TimeSeries

# Small enough to run in well under a second, large enough for two folds.
_TINY = {
    "symbols": ("SPY", "QQQ"),
    "initial_train": 200,
    "step": 100,
}
_STUB_SEED = 7
_STUB_LENGTH = 400
_STUB_SYMBOL = "SPY"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _stub_loader() -> Callable[[str], TimeSeries]:
    """Return a deterministic, network-free stand-in for the Yahoo connector."""
    source = SyntheticSource(config=SyntheticConfig(seed=_STUB_SEED, length=_STUB_LENGTH))

    def load(symbol: str) -> TimeSeries:
        return source.fetch(symbol=symbol)

    return load


def _tiny_config(**overrides: object) -> MarketBenchmarkConfig:
    """Return the tiny configuration, with any field overridden."""
    fields = {**_TINY, **overrides}
    return MarketBenchmarkConfig(**fields)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def tiny_result() -> MarketBenchmarkResult:
    """Run the tiny market benchmark once and share it across the read-only tests."""
    return run_market_benchmark(_tiny_config(), loader=_stub_loader())


# -- configuration ---------------------------------------------------------


def test_an_empty_symbol_list_is_rejected() -> None:
    with pytest.raises(DataValidationError, match="at least one symbol"):
        _tiny_config(symbols=())


def test_duplicate_symbols_are_rejected() -> None:
    with pytest.raises(DataValidationError, match="symbols must be distinct"):
        _tiny_config(symbols=("SPY", "SPY"))


def test_a_non_positive_season_is_rejected() -> None:
    with pytest.raises(DataValidationError, match="season must be positive"):
        _tiny_config(season=0)


def test_the_backtest_config_uses_a_one_step_scale() -> None:
    # Use one-step in-sample errors for scaling; the scale lag is fixed even
    # when the seasonal baseline uses a different period — same as synthetic.
    config = _tiny_config(season=5)
    assert config.backtest_config.seasonal_period == 1
    assert config.season == 5


# -- the run ---------------------------------------------------------------


def test_every_symbol_and_model_contributes_one_row(tiny_result: MarketBenchmarkResult) -> None:
    metrics = tiny_result.metrics
    expected = len(_tiny_config().symbols) * len(tiny_result.models)
    assert len(metrics) == expected
    assert set(metrics["model"]) == set(tiny_result.models)
    assert set(metrics["symbol"]) == set(_tiny_config().symbols)


def test_the_summary_has_a_fold_spread_for_every_row(tiny_result: MarketBenchmarkResult) -> None:
    summary = tiny_result.summary()
    assert len(summary) == len(tiny_result.metrics)
    for column in ("fold_mase_mean", "fold_mase_std"):
        assert column in summary.columns
        assert summary[column].notna().all()


def test_the_fold_standard_deviation_is_defined_for_a_single_fold() -> None:
    # ddof=0 rather than ddof=1, otherwise a one-fold run reports NaN and the
    # table is unreadable — the same convention as the synthetic benchmark.
    result = run_market_benchmark(
        _tiny_config(symbols=(_STUB_SYMBOL,), step=199), loader=_stub_loader()
    )
    assert result.summary()["fold_mase_std"].notna().all()


def test_the_naive_fold_mean_is_close_to_one(tiny_result: MarketBenchmarkResult) -> None:
    # MASE is scaled by the naive error, so the naive model's own fold mean
    # must land near 1; a large deviation would mean scale and forecast are
    # measuring different things.
    summary = tiny_result.summary()
    naive = summary.loc[summary["model"] == "naive", "fold_mase_mean"]
    assert ((naive > 0.5) & (naive < 2.0)).all()


def test_the_summary_preserves_the_run_order(tiny_result: MarketBenchmarkResult) -> None:
    # Symbols outer, models inner — the rendering relies on this to keep each
    # symbol's section next to its provenance row.
    pairs = list(zip(tiny_result.summary()["symbol"], tiny_result.summary()["model"], strict=True))
    expected = [
        (symbol, model) for symbol in _tiny_config().symbols for model in tiny_result.models
    ]
    assert pairs == expected


def test_a_symbol_with_too_few_rows_is_rejected() -> None:
    short = SyntheticSource(config=SyntheticConfig(seed=1, length=100))
    with pytest.raises(DataValidationError, match="SPY"):
        run_market_benchmark(
            _tiny_config(symbols=(_STUB_SYMBOL,)),
            loader=lambda symbol: short.fetch(symbol=symbol),
        )


def test_the_model_set_matches_the_synthetic_benchmark(tiny_result: MarketBenchmarkResult) -> None:
    # Both benchmarks build their models through the same function; this test
    # fails if the two reports ever describe different model sets.
    synthetic = build_models(
        BenchmarkConfig(seeds=(1,), length=_STUB_LENGTH, initial_train=200, step=100)
    )
    assert set(synthetic) == set(tiny_result.models)


def test_same_series_produces_identical_scores_in_both_benchmarks() -> None:
    # The consistency guarantee: fed the same series, the market benchmark
    # and the synthetic benchmark must agree to the last bit. Any divergence
    # means one of them quietly changed the evaluation path.
    synthetic_result = run_benchmark(
        BenchmarkConfig(seeds=(_STUB_SEED,), length=_STUB_LENGTH, initial_train=200, step=100)
    )
    market_result = run_market_benchmark(
        _tiny_config(symbols=(_STUB_SYMBOL,)), loader=_stub_loader()
    )
    synthetic_scores = synthetic_result.metrics.set_index("model").drop(columns=["seed"])
    market_scores = market_result.metrics.set_index("model").drop(columns=["symbol"])
    pd.testing.assert_frame_equal(synthetic_scores.sort_index(), market_scores.sort_index())
    # The per-fold MASE must agree too: this is where a missing naive scale
    # or a different fold layout would show up first.
    synthetic_folds = (
        synthetic_result.fold_mase.rename(columns={"seed": "symbol"})
        .sort_values(["symbol", "model", "fold"])
        .reset_index(drop=True)
    )
    market_folds = market_result.fold_mase.sort_values(["symbol", "model", "fold"]).reset_index(
        drop=True
    )
    # The synthetic labels its folds with an int seed and the market one with
    # a string symbol; relabel the seed column to the market symbol and cast
    # to a common dtype before the comparison. The (model, fold, mase) values
    # are the real comparison — they must agree to the last bit.
    for frame in (synthetic_folds, market_folds):
        frame["symbol"] = _STUB_SYMBOL
    pd.testing.assert_frame_equal(synthetic_folds, market_folds)


# -- provenance -------------------------------------------------------------


def test_every_symbol_has_a_complete_provenance_record(
    tiny_result: MarketBenchmarkResult,
) -> None:
    assert {record["symbol"] for record in tiny_result.provenance} == set(_tiny_config().symbols)
    for record in tiny_result.provenance:
        assert record["rows"] == str(_STUB_LENGTH)
        assert record["source"] == "synthetic"  # the stub, honestly labelled
        assert record["first"]
        assert record["last"]
        assert record["fetched"]
        assert _SHA256_PATTERN.match(record["frame_sha256"])


def test_the_frame_digest_is_stable_across_runs() -> None:
    # Two runs over the same data must pin the same digest; otherwise a
    # rerun could silently measure a different dataset.
    first = run_market_benchmark(_tiny_config(symbols=(_STUB_SYMBOL,)), loader=_stub_loader())
    second = run_market_benchmark(_tiny_config(symbols=(_STUB_SYMBOL,)), loader=_stub_loader())
    assert first.provenance[0]["frame_sha256"] == second.provenance[0]["frame_sha256"]


def test_the_frame_digest_tracks_the_data() -> None:
    # A different series must produce a different digest, or the provenance
    # table would be decoration rather than evidence.
    other = SyntheticSource(config=SyntheticConfig(seed=8, length=_STUB_LENGTH))
    first = run_market_benchmark(_tiny_config(symbols=(_STUB_SYMBOL,)), loader=_stub_loader())
    second = run_market_benchmark(
        _tiny_config(symbols=(_STUB_SYMBOL,)), loader=lambda symbol: other.fetch(symbol=symbol)
    )
    assert first.provenance[0]["frame_sha256"] != second.provenance[0]["frame_sha256"]


# -- the report ------------------------------------------------------------


def test_the_report_has_a_section_per_symbol(tiny_result: MarketBenchmarkResult) -> None:
    text = render_markdown(tiny_result)
    assert "# ForecastForge real-market benchmark" in text
    for symbol in _tiny_config().symbols:
        assert f"## {symbol}" in text
    for model in tiny_result.models:
        assert f"| {model} |" in text
    assert "±" in text


def test_the_report_pins_the_data(tiny_result: MarketBenchmarkResult) -> None:
    text = render_markdown(tiny_result)
    for record in tiny_result.provenance:
        assert f"`{record['frame_sha256']}`" in text
        assert record["first"] in text
        assert record["last"] in text
    assert "Frame SHA-256" in text


def test_the_verdict_states_the_honesty_rule_and_its_caveat(
    tiny_result: MarketBenchmarkResult,
) -> None:
    text = render_markdown(tiny_result)
    assert "standard deviation below the naive mean" in text
    assert ("beats the naive forecast" in text) or ("No model beats" in text)
    assert "the measured naive row" in text or "the held-out naive row" in text
    # The overlapping-folds caveat must travel with the verdict, because the
    # fold spread is a description here, not an independent error bar.
    assert "descriptive" in text


def test_save_report_writes_the_table(tmp_path: Path) -> None:
    result = run_market_benchmark(_tiny_config(), loader=_stub_loader())
    table, figures = save_report(result, tmp_path, plot=False)
    assert table.exists()
    assert figures == []
    assert table.read_text(encoding="utf-8").startswith("# ForecastForge real-market benchmark")


def test_save_report_names_multi_symbol_figures(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = run_market_benchmark(_tiny_config(), loader=_stub_loader())
    table, figures = save_report(result, tmp_path)
    assert table.exists()
    names = {figure.name for figure in figures}
    assert names == {"market_benchmark_mase_SPY.png", "market_benchmark_mase_QQQ.png"}
    assert all(figure.stat().st_size > 0 for figure in figures)


def test_save_report_uses_the_clean_name_for_one_symbol(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    result = run_market_benchmark(_tiny_config(symbols=(_STUB_SYMBOL,)), loader=_stub_loader())
    _table, figures = save_report(result, tmp_path)
    assert [figure.name for figure in figures] == ["market_benchmark_mase.png"]


# -- the command line ------------------------------------------------------


def test_main_writes_a_report_and_returns_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "forecastforge.evaluation.market_benchmark._yfinance_loader",
        lambda config, *, force_refresh=False: _stub_loader(),
    )
    exit_code = main(
        [
            "--symbols",
            "SPY",
            "--initial-train",
            "200",
            "--step",
            "100",
            "--no-plot",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "market_benchmark_results.md").exists()
    captured = capsys.readouterr()
    assert "wrote" in captured.out
    assert "# ForecastForge real-market benchmark" in captured.out


def test_main_passes_the_refresh_flag_to_the_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, bool] = {}

    def fake_loader(
        config: MarketBenchmarkConfig, *, force_refresh: bool = False
    ) -> Callable[[str], TimeSeries]:
        captured["force_refresh"] = force_refresh
        return _stub_loader()

    monkeypatch.setattr("forecastforge.evaluation.market_benchmark._yfinance_loader", fake_loader)
    exit_code = main(
        [
            "--force-refresh",
            "--initial-train",
            "200",
            "--step",
            "100",
            "--no-plot",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    assert captured["force_refresh"] is True


def test_main_defaults_to_spy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    symbols_seen: list[str] = []

    def recording_loader(
        config: MarketBenchmarkConfig, *, force_refresh: bool = False
    ) -> Callable[[str], TimeSeries]:
        symbols_seen.extend(config.symbols)
        return _stub_loader()

    monkeypatch.setattr(
        "forecastforge.evaluation.market_benchmark._yfinance_loader", recording_loader
    )
    exit_code = main(
        ["--initial-train", "200", "--step", "100", "--no-plot", "--output-dir", str(tmp_path)]
    )
    assert exit_code == 0
    assert symbols_seen == ["SPY"]
