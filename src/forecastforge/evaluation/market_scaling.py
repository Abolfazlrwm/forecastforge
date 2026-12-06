"""Real-market performance measurements.

The scaling module prices the machinery on deterministic synthetic series;
this module repeats the same three measurements — feature-pipeline
throughput, backtest cost per fold, and per-model fit+predict latency —
over **real market history** fetched through the optional Yahoo Finance
connector, so the performance story covers the data the library is meant
for and not only the data it ships.

Because a market series is a vendor record rather than a seed, every
measurement pins its data exactly the way
:mod:`forecastforge.evaluation.market_benchmark` does: rows, window, fetch
date, and the SHA-256 of the exact frame the timings were computed on —
so a revision of adjusted history shows up as a changed hash instead of
silently different numbers.

Nothing here claims hardware portability. The report states the machine
class by pinning the environment, and the honest reading is in the
*ratios* — cost per fold across symbols, latency model-to-model — not the
absolute milliseconds.

Usage::

    python -m forecastforge.evaluation.market_scaling
    python -m forecastforge.evaluation.market_scaling --symbols SPY QQQ
    make performance-market     # needs [data,models,viz] and network

The Yahoo fetch is cached in ``data/raw`` by the connector, so a rerun
without ``--force-refresh`` costs no network.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

import forecastforge
from forecastforge.config._optional import optional_import
from forecastforge.data import YFinanceSource
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.evaluation.scaling import (
    build_backtest_models,
    feature_matrix,
    feature_pipeline,
    time_callable,
)
from forecastforge.features.pipeline import FeaturePipeline
from forecastforge.models import Forecaster
from forecastforge.models.registry import ModelSpec, model_catalog
from forecastforge.schemas.time_series import TimeSeries

__all__ = [
    "MarketScalingConfig",
    "MarketScalingResult",
    "ModelSymbolLatency",
    "SymbolTiming",
    "main",
    "render_markdown",
    "run_market_scaling",
    "save_report",
]

# Figures are built with matplotlib's object-oriented Figure API, never
# pyplot: pyplot instantiates the platform's GUI backend (Tk on a Windows
# desktop) just to save a PNG, registers the figure in global state, and
# is unsafe off the main thread. A bare Figure renders through Agg on
# savefig and is garbage-collected like any object.
_MPL_FIGURE = optional_import("matplotlib.figure")

# The latency grid covers the same models the synthetic scaling report
# does, in the same catalog order.
_LATENCY_MODELS = ("naive", "seasonal_naive", "moving_average", "drift", "ets", "arima", "lightgbm")

# Backtest model set: the dependency-free baselines plus ETS when installed,
# matching the synthetic scaling report's backtest set.
_BACKTEST_MODELS = ("naive", "seasonal_naive", "moving_average", "drift")
_OPTIONAL_BACKTEST_MODELS = ("ets",)


@dataclass(frozen=True, slots=True)
class MarketScalingConfig:
    """Sizes and fold layout for the real-market measurements.

    Args:
        symbols: Yahoo Finance symbols to measure, in report order.
        start: Download window start (ISO date string).
        end: Download window end; ``None`` means "up to now".
        cache_dir: Parquet cache directory for the connector.
        backtest_initial_train: Training window before the first fold.
        backtest_horizon: Horizon of every fold.
        backtest_step: Rows between origins; the fold count falls out of
            the data and is reported as measured.
        latency_horizon: Forecast horizon for the latency measurement.
        repeats: Timed repetitions per measurement, median reported, one
            untimed warm-up first.
    """

    symbols: tuple[str, ...] = ("SPY", "QQQ", "GLD")
    start: str = "2015-01-01"
    end: str | None = None
    cache_dir: Path = Path("data/raw")
    backtest_initial_train: int = 500
    backtest_horizon: int = 5
    backtest_step: int = 20
    latency_horizon: int = 5
    repeats: int = 5

    @classmethod
    def fast(cls) -> MarketScalingConfig:
        """Reduced sizes and repeats for the test suite; same shape."""
        return cls(
            symbols=("SPY",),
            backtest_initial_train=200,
            backtest_step=50,
            repeats=2,
        )


@dataclass(frozen=True, slots=True)
class SymbolTiming:
    """All timings for one real-market symbol, with its data provenance.

    Attributes:
        symbol: The Yahoo Finance symbol.
        source: The data source's own name (``yfinance``, or whatever the
            injected loader reports).
        rows: Row count of the fetched frame.
        first: First timestamp of the frame (ISO date).
        last: Last timestamp of the frame (ISO date).
        fetched: The date the frame was fetched (or re-read from cache).
        frame_sha256: SHA-256 of the exact frame, serialized the way
            :mod:`forecastforge.evaluation.market_benchmark` serializes it.
        pipeline_ms: Median milliseconds of one full feature-pipeline run.
        rows_per_second: Pipeline throughput from the same median.
        backtest_seconds: Median seconds of one full walk-forward run.
        folds: The number of folds actually scored.
        ms_per_fold: Backtest cost per fold from the same median.
    """

    symbol: str
    source: str
    rows: int
    first: str
    last: str
    fetched: str
    frame_sha256: str
    pipeline_ms: float
    rows_per_second: float
    backtest_seconds: float
    folds: int
    ms_per_fold: float


@dataclass(frozen=True, slots=True)
class ModelSymbolLatency:
    """One model's fit+predict latency on one symbol's frame.

    Attributes:
        model: The model's catalog identifier.
        symbol: The Yahoo Finance symbol.
        ms: Median milliseconds of one fit plus one predict, or ``None``
            when the model's extra is not installed.
    """

    model: str
    symbol: str
    ms: float | None


@dataclass(frozen=True, slots=True)
class MarketScalingResult:
    """Everything one real-market scaling run measured.

    Attributes:
        config: The configuration that produced the run.
        timings: One :class:`SymbolTiming` per symbol.
        latencies: One entry per (model, symbol) pair; models whose extra
            is missing carry ``None`` rather than being dropped.
        environment: The pin strings quoted in the report.
        models_backtest: The model identifiers the backtest ran.
    """

    config: MarketScalingConfig
    timings: tuple[SymbolTiming, ...]
    latencies: tuple[ModelSymbolLatency, ...]
    environment: tuple[tuple[str, str], ...]
    models_backtest: tuple[str, ...]


def _frame_digest(frame: pd.DataFrame) -> str:
    """Return the SHA-256 of ``frame`` as deterministically serialized CSV.

    The serialization formula is the market benchmark's own, so the same
    frame carries the same digest in both reports.
    """
    return hashlib.sha256(frame.to_csv(index=True).encode("utf-8")).hexdigest()


def _available(spec: ModelSpec) -> bool:
    """Return whether a catalog model's optional extra is installed."""
    if spec.extra is None:
        return True
    try:
        spec.build(horizon=1, **spec.default_params)
    except Exception:
        return False
    return True


def _yfinance_loader(config: MarketScalingConfig) -> Callable[[str], TimeSeries]:
    """Return the default data loader, backed by the cached Yahoo connector."""
    source = YFinanceSource(
        cache_dir=config.cache_dir,
        default_start=config.start,
        default_end=config.end,
    )

    def load(symbol: str) -> TimeSeries:
        return source.fetch(symbol=symbol)

    return load


def _measure_symbol(
    series: TimeSeries,
    cfg: MarketScalingConfig,
    catalog: dict[str, ModelSpec],
    backtest_names: Sequence[str],
) -> tuple[SymbolTiming, list[ModelSymbolLatency]]:
    """Run the three measurements over one symbol's frame.

    Args:
        series: The validated, fetched series.
        cfg: The run's configuration.
        catalog: The shared model catalog.
        backtest_names: The backtest model identifiers, resolved once for
            the whole run so every symbol scores the same set.

    Returns:
        The symbol's aggregate timing and its per-model latencies.
    """
    target = series.target_series
    features = feature_matrix(series).frame

    # 1. feature pipeline throughput — the same pipeline the synthetic
    # report runs, so the two numbers measure the same code path.
    pipeline = feature_pipeline()

    def apply_once(series: TimeSeries = series, pipeline: FeaturePipeline = pipeline) -> None:
        pipeline.apply(series)

    pipeline_seconds = time_callable(apply_once, cfg.repeats)

    # 2. backtest cost per fold on the real frame
    models = build_backtest_models(
        [catalog[name] for name in backtest_names], horizon=cfg.backtest_horizon
    )
    backtester = WalkForwardBacktester(
        BacktestConfig(
            initial_train=cfg.backtest_initial_train,
            horizon=cfg.backtest_horizon,
            step=cfg.backtest_step,
        )
    )

    def run_once(
        target: pd.Series = target,
        models: dict[str, Forecaster] = models,
        features: pd.DataFrame = features,
        backtester: WalkForwardBacktester = backtester,
    ) -> None:
        backtester.run(target, models, features=features)

    backtest_seconds = time_callable(run_once, cfg.repeats)
    folds = len(backtester.folds(len(target)))

    # 3. per-model fit+predict latency on the real frame
    latencies: list[ModelSymbolLatency] = []
    for name in _LATENCY_MODELS:
        spec = catalog[name]
        if not _available(spec):
            latencies.append(ModelSymbolLatency(model=name, symbol=series.metadata.symbol, ms=None))
            continue
        model = spec.build(horizon=cfg.latency_horizon, **spec.default_params)

        def fit_predict(model: Forecaster = model, target: pd.Series = target) -> None:
            model.fit(target, features)
            model.predict()

        ms = time_callable(fit_predict, cfg.repeats) * 1000.0
        latencies.append(ModelSymbolLatency(model=name, symbol=series.metadata.symbol, ms=ms))

    index = series.index
    timing = SymbolTiming(
        symbol=series.metadata.symbol,
        source=series.metadata.source,
        rows=len(series),
        first=str(index[0].date()),
        last=str(index[-1].date()),
        fetched=datetime.now(UTC).date().isoformat(),
        frame_sha256=_frame_digest(series.frame),
        pipeline_ms=pipeline_seconds * 1000.0,
        rows_per_second=len(series) / pipeline_seconds,
        backtest_seconds=backtest_seconds,
        folds=folds,
        ms_per_fold=backtest_seconds * 1000.0 / folds,
    )
    return timing, latencies


def run_market_scaling(
    config: MarketScalingConfig | None = None,
    *,
    loader: Callable[[str], TimeSeries] | None = None,
) -> MarketScalingResult:
    """Measure every real-market symbol and collect the results.

    Args:
        config: The symbols, fold layout, and repeats; defaults to
            :class:`MarketScalingConfig`.
        loader: Maps a symbol to a validated series. Defaults to the
            cached Yahoo connector; tests inject a stub to stay
            network-free.

    Returns:
        A :class:`MarketScalingResult` with provenance, timings, and the
        environment pins.
    """
    cfg = config or MarketScalingConfig()
    load = loader if loader is not None else _yfinance_loader(cfg)
    catalog = model_catalog()

    # The backtest model set is resolved once: every symbol scores the
    # same models, so the per-fold costs are comparable across symbols.
    backtest_names = [name for name in _BACKTEST_MODELS if name in catalog]
    backtest_names += [
        name
        for name in _OPTIONAL_BACKTEST_MODELS
        if catalog[name].extra is None or _available(catalog[name])
    ]

    timings: list[SymbolTiming] = []
    latencies: list[ModelSymbolLatency] = []
    for symbol in cfg.symbols:
        series = load(symbol)
        timing, symbol_latencies = _measure_symbol(series, cfg, catalog, backtest_names)
        timings.append(timing)
        latencies.extend(symbol_latencies)

    return MarketScalingResult(
        config=cfg,
        timings=tuple(timings),
        latencies=tuple(latencies),
        environment=_environment(),
        models_backtest=tuple(backtest_names),
    )


def _environment() -> tuple[tuple[str, str], ...]:
    """Collect the environment pins the report quotes verbatim."""
    versions = [
        ("Python", sys.version.split()[0]),
        ("Platform", f"{platform.system()} {platform.release()} {platform.machine()}"),
        ("forecastforge", forecastforge.__version__),
        ("numpy", np.__version__),
        ("pandas", pd.__version__),
    ]
    return tuple(versions)


def _fmt(value: float, digits: int) -> str:
    """Format one number with thousands separators and fixed digits."""
    return f"{value:,.{digits}f}"


def render_markdown(result: MarketScalingResult) -> str:
    """Render the real-market performance page.

    Args:
        result: A completed run.

    Returns:
        The markdown source of ``docs/assets/market_performance.md``.
    """
    cfg = result.config
    lines: list[str] = [
        "# ForecastForge real-market performance",
        "",
        "Generated by `python -m forecastforge.evaluation.market_scaling`. The",
        "same three measurements the",
        "[synthetic scaling report](../performance.md) makes — feature-pipeline",
        "throughput, backtest cost per fold, and per-model fit+predict latency —",
        "repeated over real market history fetched through the optional Yahoo",
        "Finance connector. Every measurement pins its data by SHA-256, the",
        "market benchmark's own digest formula, so a revision of adjusted",
        "history is detectable instead of silent.",
        "",
        "The numbers are wall-clock medians over",
        f"{cfg.repeats} timed repetitions after one untimed warm-up, on the",
        "machine the environment table pins. Absolute values transfer nowhere;",
        "the ratios — cost per fold across symbols, latency model-to-model —",
        "are the durable part.",
        "",
        "## Environment",
        "",
        "| Component | Version / value |",
        "| --- | --- |",
    ]
    for name, value in result.environment:
        lines.append(f"| {name} | {value} |")

    lines += [
        "",
        "## Data provenance",
        "",
        "| Symbol | Source | Rows | Window | Fetched | Frame SHA-256 |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for timing in result.timings:
        lines.append(
            f"| {timing.symbol} | {timing.source} | {timing.rows:,} |"
            f" {timing.first} → {timing.last} | {timing.fetched} |"
            f" `{timing.frame_sha256[:16]}…` |"
        )

    lines += [
        "",
        "## Feature pipeline throughput",
        "",
        "The causal pipeline — log returns, two rolling statistics, calendar",
        "features — applied end to end over each symbol's full frame.",
        "",
        "| Symbol | Rows | Milliseconds | Rows per second |",
        "| --- | ---: | ---: | ---: |",
    ]
    for timing in result.timings:
        lines.append(
            f"| {timing.symbol} | {timing.rows:,} | {_fmt(timing.pipeline_ms, 1)} |"
            f" {_fmt(timing.rows_per_second, 0)} |"
        )

    lines += [
        "",
        "## Backtest cost per fold",
        "",
        "One walk-forward run per symbol: the first training window is",
        f" {cfg.backtest_initial_train:,} rows, the horizon is",
        f" {cfg.backtest_horizon}, and the step is {cfg.backtest_step}. Models:",
        ", ".join(f"`{name}`" for name in result.models_backtest) + ".",
        "",
        "| Symbol | Folds | Seconds | Milliseconds per fold |",
        "| --- | ---: | ---: | ---: |",
    ]
    for timing in result.timings:
        lines.append(
            f"| {timing.symbol} | {timing.folds} | {_fmt(timing.backtest_seconds, 3)} |"
            f" {_fmt(timing.ms_per_fold, 1)} |"
        )

    lines += [
        "",
        "## Per-model fit + predict latency",
        "",
        "Each model fitted and asked for one "
        f"{cfg.latency_horizon}-step forecast on each symbol's full frame.",
        "Models whose extra is not installed are listed as not installed",
        "rather than dropped — the serving API can still be configured to",
        "serve them.",
        "",
        "| Model | " + " | ".join(timing.symbol for timing in result.timings) + " |",
        "| --- | " + " | ".join("---:" for _ in result.timings) + " |",
    ]
    for name in _LATENCY_MODELS:
        cells: list[str] = []
        for timing in result.timings:
            entry = next(
                (
                    lat
                    for lat in result.latencies
                    if lat.model == name and lat.symbol == timing.symbol
                ),
                None,
            )
            if entry is None or entry.ms is None:
                cells.append("*not installed*")
            else:
                cells.append(_fmt(entry.ms, 1))
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "The baselines are cheap by construction — one arithmetic expression",
        "per forecast — so the grid's spread is the honest price of each model",
        "class: the statistical models pay for their fit, LightGBM pays for its",
        "boosted trees. Nothing was tuned for speed here; the pipeline, the",
        "backtester, and the models are the production code paths, timed",
        "as-is.",
        "",
    ]
    return "\n".join(lines)


def save_report(
    result: MarketScalingResult, directory: Path, *, plot: bool = True
) -> tuple[Path, Path | None]:
    """Write the markdown page and, when asked, the figure.

    Args:
        result: A completed run.
        directory: Destination directory (``docs/assets``), created if
            missing.
        plot: Whether to draw the figure. Ignored when matplotlib is
            absent.

    Returns:
        The page path and the figure path (``None`` when no figure was
        drawn).
    """
    directory.mkdir(parents=True, exist_ok=True)
    page = directory / "market_performance.md"
    page.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    if not plot or _MPL_FIGURE is None:
        return page, None
    return page, _plot(result, directory / "market_performance.png")


def _require_figure_module() -> ModuleType:
    """Return the ``matplotlib.figure`` module or raise the fix-naming error."""
    if _MPL_FIGURE is None:
        raise ImportError(
            "matplotlib is required for the market performance plots. "
            'Install with: pip install -e ".[viz]"'
        )
    return _MPL_FIGURE


def _plot(result: MarketScalingResult, path: Path) -> Path:
    """Draw the throughput and latency panels into one figure.

    Args:
        result: A completed run.
        path: Destination image.

    Returns:
        ``path``, for chaining.
    """
    figure_module = _require_figure_module()
    figure = figure_module.Figure(figsize=(11.5, 4.2), layout="constrained")
    axes = figure.subplots(1, 2)

    symbols = [timing.symbol for timing in result.timings]
    throughput = [timing.rows_per_second for timing in result.timings]
    axes[0].bar(symbols, throughput, color="#0e7490", alpha=0.85)
    axes[0].set_title("Feature pipeline throughput", fontsize=11)
    axes[0].set_ylabel("rows per second")
    axes[0].grid(True, axis="y", alpha=0.3)

    latency_models = [
        name
        for name in _LATENCY_MODELS
        if any(lat.model == name and lat.ms is not None for lat in result.latencies)
    ]
    width = 0.8 / max(len(symbols), 1)
    x = np.arange(len(latency_models))
    for index, timing in enumerate(result.timings):
        values = [
            next(
                (
                    lat.ms
                    for lat in result.latencies
                    if lat.model == name and lat.symbol == timing.symbol
                ),
                0.0,
            )
            for name in latency_models
        ]
        axes[1].bar(
            x + index * width,
            values,
            width,
            label=timing.symbol,
            alpha=0.85,
        )
    axes[1].set_xticks(x + width * (len(symbols) - 1) / 2)
    axes[1].set_xticklabels(latency_models, rotation=30, ha="right", fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_title("Fit + predict latency (log scale)", fontsize=11)
    axes[1].set_ylabel("milliseconds")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(True, axis="y", alpha=0.3)

    figure.suptitle(
        "ForecastForge on real market history — wall-clock medians, data pinned by SHA-256",
        fontsize=12,
    )
    figure.savefig(path, dpi=150)
    return path


def _emit(text: str) -> None:
    """Write ``text`` to standard output.

    ``print`` is banned in the package by the lint configuration, and this
    is the one place a command-line report legitimately needs raw output.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the real-market measurements and write the report.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success, ``1`` when a symbol cannot be fetched.
    """
    parser = argparse.ArgumentParser(
        prog="python -m forecastforge.evaluation.market_scaling",
        description="Measure pipeline throughput, backtest cost, and latency on real market data.",
    )
    parser.add_argument("--symbols", nargs="+", default=list(MarketScalingConfig().symbols))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip the figure (useful on a machine without the viz extra)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="bypass the connector's Parquet cache and download fresh history",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="reduced repeats (used by the test suite to keep it quick)",
    )
    arguments = parser.parse_args(argv)

    fast = arguments.fast or os.environ.get("MARKET_SCALING_FAST", "").lower() in {
        "1",
        "true",
        "yes",
    }
    cfg = MarketScalingConfig.fast() if fast else MarketScalingConfig()
    cfg = MarketScalingConfig(
        symbols=tuple(arguments.symbols),
        start=cfg.start,
        end=cfg.end,
        cache_dir=cfg.cache_dir,
        backtest_initial_train=cfg.backtest_initial_train,
        backtest_horizon=cfg.backtest_horizon,
        backtest_step=cfg.backtest_step,
        latency_horizon=cfg.latency_horizon,
        repeats=cfg.repeats,
    )
    load = _force_refresh_loader(cfg) if arguments.force_refresh else _yfinance_loader(cfg)
    result = run_market_scaling(cfg, loader=load)
    page, figure = save_report(result, Path(arguments.output_dir), plot=not arguments.no_plot)
    _emit(f"wrote {page}")
    if figure is not None:
        _emit(f"wrote {figure}")
    return 0


def _force_refresh_loader(cfg: MarketScalingConfig) -> Callable[[str], TimeSeries]:
    """Return a loader that bypasses the connector's cache."""
    source = YFinanceSource(
        cache_dir=cfg.cache_dir,
        default_start=cfg.start,
        default_end=cfg.end,
    )

    def load(symbol: str) -> TimeSeries:
        return source.fetch(symbol=symbol, force_refresh=True)

    return load


if __name__ == "__main__":
    sys.exit(main())
