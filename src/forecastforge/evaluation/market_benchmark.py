"""Real-market model benchmark.

Runs the same forecasters, the same walk-forward layout, and the same
leakage-safe feature pipeline as the offline benchmark
(:mod:`forecastforge.evaluation.benchmark`) over real market history fetched
through the optional ``yfinance`` connector. The point is the same as the
synthetic benchmark's: state plainly what happens rather than crown a winner.
On real daily prices the naive forecast is at least as hard to beat as on the
synthetic paths, and a benchmark that hides that is worse than no benchmark.

Reproducibility works differently here. A synthetic series is defined by its
seed; market history is defined by the vendor's record at the moment it was
fetched. The report therefore pins its data: the symbol, the window, the row
count, and a SHA-256 of the exact frame used. Adjusted closes are revised
when new dividends or splits enter the vendor record, so a later rerun can
differ slightly; the hash makes any such revision detectable instead of
silent.

Nothing is tuned on the scored folds. The backtester only ever shows a model
the history at or before each fold's cutoff, and the hyperparameters are
fixed in :func:`forecastforge.evaluation.benchmark.build_models` — the same
function the synthetic benchmark uses, so the two reports always describe the
same model set.

Usage::

    python -m forecastforge.evaluation.market_benchmark
    python -m forecastforge.evaluation.market_benchmark --symbols SPY QQQ
    python -m forecastforge.evaluation.market_benchmark --start 2018-01-01

The Yahoo Finance connector needs the ``data`` extra, the optional
forecasters the ``models`` extra, and the figure the ``viz`` extra. With a
warm Parquet cache the module itself is network-free.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from forecastforge.core.errors import DataValidationError
from forecastforge.data.yfinance_source import YFinanceSource
from forecastforge.evaluation.backtest import BacktestConfig, BacktestResult, WalkForwardBacktester
from forecastforge.evaluation.benchmark import (
    _BAR_COLOR,
    _DIGITS,
    _GRID_COLOR,
    _METRICS,
    _REFERENCE_COLOR,
    _feature_matrix,
    _format,
    _models_for,
    _require_figure_module,
)
from forecastforge.evaluation.metrics import mae
from forecastforge.schemas.time_series import TimeSeries

__all__ = [
    "MarketBenchmarkConfig",
    "MarketBenchmarkResult",
    "main",
    "render_markdown",
    "run_market_benchmark",
    "save_report",
]

# MASE column precision: fold-level MASE needs more digits than a seed-level
# aggregate because a single real series has no cross-seed averaging behind it.
_MASE_DIGITS = 4

_PROVENANCE_COLUMNS = ("symbol", "source", "rows", "first", "last", "fetched", "frame_sha256")


@dataclass(frozen=True, slots=True)
class MarketBenchmarkConfig:
    """What to run and over which market window.

    Args:
        symbols: Ticker symbols accepted by the Yahoo Finance connector, e.g.
            ``("SPY",)``. Duplicates are rejected because they would silently
            double-weight one series in any cross-symbol reading.
        start: First date (inclusive, ISO string) of the download window.
        end: Last date (inclusive, ISO string); ``None`` means "up to now",
            which makes the run a dated snapshot rather than a fixed dataset.
        horizon: Forecast horizon in periods.
        initial_train: Rows in the first training window.
        step: Rows between forecast origins.
        gap: Embargo between the training window and the origin.
        season: Period the seasonal naive baseline uses. Five trading days is
            one week, the shortest calendar cycle in daily equity data.
        cache_dir: Directory for the Parquet cache used by the connector.

    The backtest layout, the one-step MASE scale, and the model set are the
    synthetic benchmark's, deliberately: the two reports are comparable by
    construction, and neither is tuned on the folds it scores.

    Raises:
        DataValidationError: If the symbol list or the fold layout is invalid.
    """

    symbols: tuple[str, ...] = ("SPY",)
    start: str = "2015-01-01"
    end: str | None = None
    horizon: int = 1
    initial_train: int = 500
    step: int = 20
    gap: int = 0
    season: int = 5
    cache_dir: Path = Path("data/raw")

    def __post_init__(self) -> None:
        if not self.symbols:
            raise DataValidationError("at least one symbol is required")
        if len(set(self.symbols)) != len(self.symbols):
            raise DataValidationError(f"symbols must be distinct, got {self.symbols}")
        if self.season <= 0:
            raise DataValidationError(f"season must be positive, got {self.season}")
        # Constructing the backtest config validates step, gap, and the rest.
        _ = self.backtest_config

    @property
    def backtest_config(self) -> BacktestConfig:
        """The fold layout these settings describe, identical to the synthetic one."""
        return BacktestConfig(
            horizon=self.horizon,
            initial_train=self.initial_train,
            step=self.step,
            gap=self.gap,
            # One-step scale on purpose, as in the synthetic benchmark: MASE
            # of 1.0 matches the in-sample scale, not a test-set guarantee.
            seasonal_period=1,
        )


@dataclass(frozen=True, slots=True)
class MarketBenchmarkResult:
    """Every per-symbol score, the per-fold MASE behind it, and the data provenance.

    Attributes:
        metrics: Long frame with one row per (symbol, model) holding the
            metrics pooled over that symbol's folds.
        fold_mase: Long frame with one row per (symbol, model, fold), used for
            the distribution plot and the fold-level spread in the table.
        models: Model names in the order they were run.
        config: The configuration that produced the run.
        provenance: One record per symbol: rows, window, fetch date, and the
            SHA-256 of the exact frame the scores were computed on.
    """

    metrics: pd.DataFrame
    fold_mase: pd.DataFrame
    models: tuple[str, ...]
    config: MarketBenchmarkConfig
    provenance: tuple[dict[str, str], ...]

    def n_folds(self, symbol: str | None = None) -> int:
        """Return the number of folds for ``symbol``, or the first symbol's count."""
        frame = self.fold_mase
        if symbol is not None:
            frame = frame.loc[frame["symbol"] == symbol]
        return int(frame["fold"].nunique())

    def summary(self) -> pd.DataFrame:
        """Return pooled metrics plus the fold-level MASE spread per (symbol, model).

        The fold mean and standard deviation use ``ddof=0`` so a single-fold
        run reports a defined spread of exactly zero instead of NaN. Row
        order follows the run order: config symbols outer, models inner.
        """
        fold_stats = self.fold_mase.groupby(["symbol", "model"], sort=False)["mase"].agg(
            fold_mase_mean="mean",
            # ddof=0 rather than ddof=1, matching the synthetic benchmark's
            # convention: a one-fold run reports a spread of exactly zero.
            fold_mase_std=lambda values: values.std(ddof=0),
        )
        # how="left" against the metrics frame preserves the run order, which
        # is already symbols-outer models-inner — no re-sort needed.
        return self.metrics.merge(
            fold_stats.reset_index(), on=["symbol", "model"], how="left", validate="one_to_one"
        )


def _per_fold_mase(result: BacktestResult, model: str, symbol: str) -> list[dict[str, object]]:
    """Return one row per fold holding ``MAE / scale`` for ``model``.

    Mirrors the synthetic benchmark's per-fold statistic; only the label
    column differs, because a real series has symbols where it has seeds.
    """
    subset = result.predictions[result.predictions["model"] == model]
    rows: list[dict[str, object]] = []
    for fold, group in subset.groupby("fold", sort=True):
        scale = float(result.fold_scales.loc[fold])
        rows.append(
            {
                "symbol": symbol,
                "model": model,
                "fold": int(cast("int", fold)),
                "mase": float(
                    mae(
                        group["y_true"].to_numpy(dtype="float64"),
                        group["y_pred"].to_numpy(dtype="float64"),
                    )
                    / scale
                ),
            }
        )
    return rows


def _frame_digest(frame: pd.DataFrame) -> str:
    """Return the SHA-256 of ``frame`` as deterministically serialized CSV.

    The digest pins the exact values the scores were computed on. It is
    computed over the CSV serialization rather than the Parquet cache file so
    it stays meaningful for any source, cached or injected.
    """
    return hashlib.sha256(frame.to_csv(index=True).encode("utf-8")).hexdigest()


def _provenance(time_series: TimeSeries) -> dict[str, str]:
    """Return the provenance record for one fetched series."""
    return {
        "symbol": time_series.metadata.symbol,
        "source": time_series.metadata.source,
        "rows": str(len(time_series)),
        "first": str(time_series.index[0].date()),
        "last": str(time_series.index[-1].date()),
        "fetched": datetime.now(UTC).date().isoformat(),
        "frame_sha256": _frame_digest(time_series.frame),
    }


def _yfinance_loader(
    config: MarketBenchmarkConfig, *, force_refresh: bool = False
) -> Callable[[str], TimeSeries]:
    """Return the default data loader, backed by the cached Yahoo connector.

    Args:
        config: Supplies the window and the cache directory.
        force_refresh: Bypass the Parquet cache and download fresh history.

    Returns:
        A callable mapping a symbol to a validated :class:`TimeSeries`.
    """
    source = YFinanceSource(
        cache_dir=config.cache_dir,
        default_start=config.start,
        default_end=config.end,
    )

    def load(symbol: str) -> TimeSeries:
        return source.fetch(symbol=symbol, force_refresh=force_refresh)

    return load


def run_market_benchmark(
    config: MarketBenchmarkConfig | None = None,
    *,
    loader: Callable[[str], TimeSeries] | None = None,
) -> MarketBenchmarkResult:
    """Run every model over every symbol.

    Args:
        config: Benchmark settings. Defaults to :class:`MarketBenchmarkConfig`.
        loader: Maps a symbol to a validated series. Defaults to the cached
            Yahoo Finance connector; tests inject deterministic series here,
            which keeps the whole suite network-free.

    Returns:
        The per-symbol scores, the per-fold MASE behind them, and the data
        provenance that makes the run auditable.

    Raises:
        DataError: If a symbol returns no data or too few rows for the fold
            layout.
    """
    cfg = config or MarketBenchmarkConfig()
    load = loader if loader is not None else _yfinance_loader(cfg)

    metric_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    provenance: list[dict[str, str]] = []
    models: tuple[str, ...] = ()

    for symbol in cfg.symbols:
        time_series = load(symbol)
        needed = cfg.initial_train + cfg.horizon
        if len(time_series) <= needed:
            raise DataValidationError(
                f"{symbol}: {len(time_series)} rows leave no out-of-sample rows after "
                f"initial_train={cfg.initial_train} and horizon={cfg.horizon}"
            )
        candidates = _models_for(horizon=cfg.horizon, season=cfg.season)
        if not models:
            models = tuple(candidates)
        result = WalkForwardBacktester(cfg.backtest_config).run(
            time_series.target_series, candidates, _feature_matrix(time_series).matrix
        )
        for name in candidates:
            metric_rows.append(
                {"symbol": symbol, "model": name, **result.metrics_for(name).as_dict()}
            )
            fold_rows.extend(_per_fold_mase(result, name, symbol))
        provenance.append(_provenance(time_series))

    return MarketBenchmarkResult(
        metrics=pd.DataFrame.from_records(metric_rows),
        fold_mase=pd.DataFrame.from_records(fold_rows),
        models=models,
        config=cfg,
        provenance=tuple(provenance),
    )


def render_markdown(result: MarketBenchmarkResult) -> str:
    """Render the market benchmark report as markdown.

    Args:
        result: A completed benchmark.

    Returns:
        A document with the data provenance, one table per symbol, and the
        honest reading of each — under the same one-standard-deviation rule
        as the synthetic benchmark, with the caveat that overlapping folds
        make the spread descriptive rather than inferential.
    """
    summary = result.summary()
    cfg = result.config
    header = [
        "# ForecastForge real-market benchmark",
        "",
        "Generated by `python -m forecastforge.evaluation.market_benchmark`. The models,",
        "the walk-forward layout, and the feature pipeline are the synthetic benchmark's;",
        "only the data is real. Nothing is tuned on the scored folds.",
        "",
        "## Data provenance",
        "",
        "Market history is a vendor record, not a seed. This table pins what was",
        "measured; the SHA-256 covers the exact frame used, so a later revision of",
        "adjusted history is detectable rather than silent.",
        "",
        "| Symbol | Source | Rows | First | Last | Fetched | Frame SHA-256 |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    rows = [
        "| {symbol} | {source} | {rows} | {first} | {last} | {fetched} | `{frame_sha256}` |".format(
            **record
        )
        for record in result.provenance
    ]

    body: list[str] = []
    for symbol in cfg.symbols:
        body.extend(
            [
                "",
                f"## {symbol}",
                "",
                "MASE is scaled by the one-step naive error on each fold's training",
                "window. Compare with the held-out naive row, not 1.0. The MASE column is the",
                "mean ± standard deviation across that symbol's folds; MAE, RMSE,",
                "sMAPE, and directional accuracy are pooled over all folds.",
                "",
                "| Model | MASE | MAE | RMSE | sMAPE (%) | Directional accuracy (%) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for model in result.models:
            scores = _row(summary, symbol, model)
            # MASE carries the fold spread, the one uncertainty measure a single
            # real series actually has. The pooled metrics are plain numbers:
            # they aggregate all folds, exactly as metrics_for defines them for
            # the synthetic benchmark, so the two tables stay comparable.
            cells = [
                _format(scores["fold_mase_mean"], scores["fold_mase_std"], digits=_MASE_DIGITS)
            ]
            cells.extend(
                f"{scores[metric]:.{_DIGITS[metric]}f}" for metric in _METRICS if metric != "mase"
            )
            body.append(f"| {model} | " + " | ".join(cells) + " |")
        body.extend(_verdict(result, symbol, summary))

    footer = [
        "",
        "## Reading the verdicts",
        "",
        "A model counts as better than naive only when its mean fold MASE is at",
        "least one fold standard deviation below the naive mean — the same rule",
        "the synthetic benchmark applies across seeds. One caveat travels with it",
        "here: the folds overlap (step " + str(cfg.step) + " between origins), so their spread",
        "describes where the errors landed, not an independent error bar. Treat",
        "the verdict as descriptive of this window, not as inferential evidence",
        "about the next one.",
        "",
        "On daily equity closes a near-random-walk structure is the expected",
        "result, not a failure: the synthetic report already showed what a",
        "random walk implies, and real prices look the same way. A benchmark",
        "that claimed otherwise would have to explain where the edge came from.",
        "",
    ]
    return "\n".join([*header, *rows, *body, *footer])


def _row(summary: pd.DataFrame, symbol: str, model: str) -> dict[str, float]:
    """Return the summary row for ``(symbol, model)`` as plain floats.

    Args:
        summary: The frame returned by :meth:`MarketBenchmarkResult.summary`.
        symbol: The symbol the row was computed for.
        model: The model the row was computed for.

    Returns:
        One ``{column: value}`` mapping, safe to format without pandas
        indexers (whose return types vary with the key).

    Raises:
        KeyError: If the (symbol, model) pair was never run.
    """
    mask = (summary["symbol"] == symbol) & (summary["model"] == model)
    selected = summary.loc[mask]
    if selected.empty:
        raise KeyError(f"no summary row for ({symbol!r}, {model!r})")
    return {
        str(column): float(value)
        for column, value in selected.iloc[0].items()
        if column not in ("symbol", "model")
    }


def _verdict(result: MarketBenchmarkResult, symbol: str, summary: pd.DataFrame) -> list[str]:
    """Return the honest verdict paragraphs for one symbol."""
    naive = _row(summary, symbol, "naive")
    naive_mean = naive["fold_mase_mean"]
    naive_std = naive["fold_mase_std"]
    threshold = naive_mean - naive_std
    qualifiers = [
        model
        for model in result.models
        if model != "naive" and _row(summary, symbol, model)["fold_mase_mean"] < threshold
    ]
    # "The closest" names the closest challenger — naive itself would make
    # "the closest is naive at its own score" read as nonsense on a window
    # where naive is strictly the minimum.
    best = min(
        (name for name in result.models if name != "naive"),
        key=lambda name: _row(summary, symbol, name)["fold_mase_mean"],
    )
    if qualifiers:
        winner = min(qualifiers, key=lambda name: _row(summary, symbol, name)["fold_mase_mean"])
        return [
            "",
            f"**{winner} beats the naive forecast on {symbol}.** Its mean fold MASE is "
            f"{_row(summary, symbol, winner)['fold_mase_mean']:.{_MASE_DIGITS}f} against "
            f"{naive_mean:.{_MASE_DIGITS}f} for naive, a gap wider than the "
            f"{naive_std:.{_MASE_DIGITS}f} fold-to-fold spread of naive itself. Read it as",
            "descriptive of this window and this cadence — overlapping folds make the",
            "spread a description, not a significance test.",
        ]
    return [
        "",
        f"**No model beats the naive forecast on {symbol}.** Naive scores "
        f"{naive_mean:.{_MASE_DIGITS}f} ± {naive_std:.{_MASE_DIGITS}f} and nothing is more than "
        f"one fold standard deviation below it; the closest is {best} at "
        f"{_row(summary, symbol, best)['fold_mase_mean']:.{_MASE_DIGITS}f}, which is a tie. "
        "That is what a near-random-walk price path implies, on synthetic data and off it.",
    ]


def _plot(result: MarketBenchmarkResult, symbol: str, path: Path) -> Path:
    """Draw the MASE summary and the per-fold distribution for ``symbol``.

    Args:
        result: A completed benchmark.
        symbol: The symbol whose folds the figure describes.
        path: Destination image.

    Returns:
        ``path``, for chaining.
    """
    figure_module = _require_figure_module()
    summary = result.summary()
    models = list(result.models)
    positions = np.arange(len(models), dtype="float64")

    figure = figure_module.Figure(figsize=(12.0, 4.8), layout="constrained")
    axes = figure.subplots(1, 2)

    left = axes[0]
    left.bar(
        positions,
        [_row(summary, symbol, model)["fold_mase_mean"] for model in models],
        yerr=[_row(summary, symbol, model)["fold_mase_std"] for model in models],
        capsize=4,
        color=_BAR_COLOR,
        edgecolor="white",
    )
    left.axhline(
        1.0, color=_REFERENCE_COLOR, linestyle="--", linewidth=1.2, label="naive (MASE = 1)"
    )
    left.set_xticks(positions, models, rotation=20)
    left.set_ylabel("MASE, mean ± std across folds")
    left.set_title("Mean MASE (lower is better)")
    left.grid(axis="y", color=_GRID_COLOR, linewidth=0.8, alpha=0.8)
    left.set_axisbelow(True)
    left.legend(frameon=False, fontsize=9)

    right = axes[1]
    distributions = [
        result.fold_mase.loc[
            (result.fold_mase["symbol"] == symbol) & (result.fold_mase["model"] == model),
            "mase",
        ].to_numpy(dtype="float64")
        for model in models
    ]
    right.boxplot(distributions, tick_labels=models, showfliers=False, widths=0.6)
    right.axhline(1.0, color=_REFERENCE_COLOR, linestyle="--", linewidth=1.2)
    right.set_ylabel("per-fold MASE")
    right.set_title("Distribution of per-fold MASE")
    right.grid(axis="y", color=_GRID_COLOR, linewidth=0.8, alpha=0.8)
    right.set_axisbelow(True)
    right.tick_params(axis="x", rotation=20)

    for axis in axes:
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")

    provenance = next(record for record in result.provenance if record["symbol"] == symbol)
    figure.suptitle(
        f"ForecastForge baselines on {symbol} daily closes "
        f"({provenance['first']} to {provenance['last']}, {provenance['rows']} rows)",
        fontsize=12,
    )
    figure.savefig(path, dpi=150)
    return path


def save_report(
    result: MarketBenchmarkResult, directory: Path, *, plot: bool = True
) -> tuple[Path, list[Path]]:
    """Write the markdown report and, when asked and possible, one figure per symbol.

    Args:
        result: A completed benchmark.
        directory: Destination directory, created if missing.
        plot: Whether to draw figures. Ignored when matplotlib is absent.

    Returns:
        The report path and the figure paths (empty when none were drawn).
    """
    directory.mkdir(parents=True, exist_ok=True)
    table = directory / "market_benchmark_results.md"
    # newline="\n" so a rerun on Windows produces the same bytes as one on
    # Linux, matching the synthetic report's convention.
    table.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    figures: list[Path] = []
    if not plot:
        return table, figures
    for record in result.provenance:
        symbol = record["symbol"]
        # The single-symbol run keeps the clean name; multi-symbol runs suffix
        # the file so a '/' in an exchange-qualified ticker cannot escape the
        # directory. Same sanitization as the connector's cache path.
        suffix = "" if len(result.provenance) == 1 else f"_{symbol.replace('/', '_')}"
        figures.append(_plot(result, symbol, directory / f"market_benchmark_mase{suffix}.png"))
    return table, figures


def _emit(text: str) -> None:
    """Write ``text`` to standard output.

    ``print`` is banned in the package by the lint configuration, and this is
    the one place a command-line report legitimately needs raw output.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Fetch the requested symbols, run the benchmark, and write the report.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success.
    """
    defaults = MarketBenchmarkConfig()
    parser = argparse.ArgumentParser(
        prog="python -m forecastforge.evaluation.market_benchmark",
        description="Benchmark every available forecaster on real market history.",
    )
    parser.add_argument("--symbols", nargs="+", default=list(defaults.symbols))
    parser.add_argument("--start", default=defaults.start)
    parser.add_argument("--end", default=defaults.end)
    parser.add_argument("--initial-train", type=int, default=defaults.initial_train)
    parser.add_argument("--step", type=int, default=defaults.step)
    parser.add_argument("--horizon", type=int, default=defaults.horizon)
    parser.add_argument("--season", type=int, default=defaults.season)
    parser.add_argument("--cache-dir", type=Path, default=defaults.cache_dir)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/assets"))
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip the figures (useful on a machine without the viz extra)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="bypass the Parquet cache and download fresh history",
    )
    arguments = parser.parse_args(argv)

    config = MarketBenchmarkConfig(
        symbols=tuple(arguments.symbols),
        start=arguments.start,
        end=arguments.end,
        horizon=arguments.horizon,
        initial_train=arguments.initial_train,
        step=arguments.step,
        season=arguments.season,
        cache_dir=arguments.cache_dir,
    )
    loader = _yfinance_loader(config, force_refresh=arguments.force_refresh)
    result = run_market_benchmark(config, loader=loader)
    _emit(render_markdown(result))
    table, figures = save_report(result, Path(arguments.output_dir), plot=not arguments.no_plot)
    _emit(f"wrote {table}")
    for figure in figures:
        _emit(f"wrote {figure}")
    if not figures and not arguments.no_plot:
        _emit('matplotlib is not installed, so the figures were skipped (pip install -e ".[viz]")')
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
