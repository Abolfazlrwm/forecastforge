"""Performance scaling report.

Measures how the library's two compute-heavy surfaces scale with the size of
the problem, over the same deterministic synthetic data every other report
uses, and writes the numbers down honestly — wall-clock medians, the exact
environment they were measured on, and no claims about machines this did not
run on.

Three measurements:

1. **Feature pipeline throughput** — the leakage-safe pipeline
   (:class:`~forecastforge.features.builtins.Returns`,
   :class:`~forecastforge.features.builtins.RollingStat`,
   :class:`~forecastforge.features.builtins.CalendarFeatures`) applied to
   series of growing length. Reported as milliseconds per run and rows per
   second.
2. **Backtest wall time versus fold count** — one fixed series, the fold
   step shortened so the same walk-forward run scores 6, then 17, then 51
   folds. Reported as seconds and milliseconds per fold.
3. **Per-model fit+predict latency** — each model in the shared catalog
   fitted once and asked for one forecast on a fixed-length series, median
   over repeats. This is the number the serving API's fit-per-request
   latency (ADR 0002) is made of.

Nothing here is a claim about hardware: every report pins the platform,
the interpreter, the numpy/pandas versions, and the package version, so a
rerun elsewhere can be compared on its own terms.

Usage::

    python -m forecastforge.evaluation.scaling
    python -m forecastforge.evaluation.scaling --fast      # CI smoke sizes
    make performance                                       # refresh docs/assets

The ``--fast`` mode runs reduced sizes with no figure so CI can smoke-check
the reporting tool the same way ``benchmark-fast`` does.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

import forecastforge
from forecastforge.config._optional import optional_import
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.features.builtins import CalendarFeatures, Returns, RollingStat
from forecastforge.features.frame import FeatureSet
from forecastforge.features.pipeline import FeaturePipeline
from forecastforge.models import Forecaster
from forecastforge.models.registry import ModelSpec, model_catalog
from forecastforge.schemas.time_series import TimeSeries

__all__ = [
    "FeatureTiming",
    "FoldTiming",
    "ModelLatency",
    "ScalingConfig",
    "ScalingResult",
    "build_backtest_models",
    "feature_matrix",
    "feature_pipeline",
    "main",
    "render_markdown",
    "run_scaling",
    "save_report",
    "time_callable",
]

# Figures are built with matplotlib's object-oriented Figure API, never
# pyplot: pyplot instantiates the platform's GUI backend (Tk on a Windows
# desktop) just to save a PNG, registers the figure in global state, and
# is unsafe off the main thread. A bare Figure renders through Agg on
# savefig and is garbage-collected like any object.
_MPL_FIGURE = optional_import("matplotlib.figure")

# The transforms every throughput measurement runs, in pipeline order.
_PIPELINE: tuple[object, ...] = (
    Returns(periods=1, log=True),
    RollingStat(window=20, stat="mean"),
    RollingStat(window=20, stat="std"),
    CalendarFeatures(components=("dayofweek", "month")),
)

# Backtest models: the dependency-free baselines, in catalog order, plus the
# optional statistical models when their extra is installed. LightGBM is
# deliberately left out — its per-fit cost would dominate the fold-count
# comparison and the point of that measurement is the fold machinery.
_BACKTEST_MODELS = ("naive", "seasonal_naive", "moving_average", "drift")
_OPTIONAL_BACKTEST_MODELS = ("ets",)

# Latency covers the whole catalog (available models only), LightGBM included:
# the serving API serves whatever is configured, so the honest latency table
# lists it alongside everything else.
_LATENCY_EXCLUDED = ()


@dataclass(frozen=True, slots=True)
class ScalingConfig:
    """Sizes and repeats for the scaling measurements.

    Args:
        seed: Seed for every synthetic series used. Fixed so the data is
            never a variable between repeats.
        feature_lengths: Series lengths for the pipeline throughput run.
        backtest_length: Series length for the fold-count run.
        backtest_initial_train: Training window before the first fold.
        backtest_horizon: Horizon of every fold in the fold-count run.
        backtest_steps: Steps between origins; each produces a different
            fold count on the same series (folds are reported as measured,
            never as requested).
        latency_length: Series length for the per-model latency run.
        latency_horizon: Forecast horizon for the latency run.
        repeats: Timed repetitions per measurement, after one untimed
            warm-up. The median of the repeats is reported.
    """

    seed: int = 7
    feature_lengths: tuple[int, ...] = (1_000, 5_000, 20_000)
    backtest_length: int = 1_500
    backtest_initial_train: int = 500
    backtest_horizon: int = 5
    backtest_steps: tuple[int, ...] = (200, 60, 20)
    latency_length: int = 1_000
    latency_horizon: int = 5
    repeats: int = 5

    @classmethod
    def fast(cls) -> ScalingConfig:
        """Reduced sizes for the CI smoke check: seconds, not minutes."""
        return cls(
            seed=7,
            feature_lengths=(500, 2_000),
            backtest_length=800,
            backtest_initial_train=300,
            backtest_horizon=5,
            backtest_steps=(200, 50),
            latency_length=400,
            latency_horizon=5,
            repeats=2,
        )


@dataclass(frozen=True, slots=True)
class FeatureTiming:
    """One throughput point of the feature pipeline measurement.

    Attributes:
        rows: Series length the pipeline ran on.
        ms: Median wall-clock milliseconds of one full ``apply()``.
        rows_per_second: ``rows / seconds`` from the same median.
    """

    rows: int
    ms: float
    rows_per_second: float


@dataclass(frozen=True, slots=True)
class FoldTiming:
    """One point of the backtest-versus-folds measurement.

    Attributes:
        step: The step between origins that produced this run.
        folds: The number of folds actually scored (measured, not requested).
        seconds: Median wall-clock seconds of one full backtest run.
        ms_per_fold: ``seconds * 1000 / folds`` for the same median.
    """

    step: int
    folds: int
    seconds: float
    ms_per_fold: float


@dataclass(frozen=True, slots=True)
class ModelLatency:
    """One per-model fit+predict latency point.

    Attributes:
        model: The model's catalog identifier.
        ms: Median wall-clock milliseconds of one fit plus one predict.
        available: Whether the model's extra was installed; a model that
            could not run is listed with ``ms`` 0.0 and ``available`` False
            rather than silently dropped.
    """

    model: str
    ms: float
    available: bool


@dataclass(frozen=True, slots=True)
class ScalingResult:
    """Everything one scaling run measured, plus the environment it ran in.

    Attributes:
        config: The configuration that produced the run.
        feature_timings: Pipeline throughput per series length.
        fold_timings: Backtest wall time per step (with measured folds).
        latencies: Fit+predict latency per model.
        environment: Pin strings — interpreter, platform, library versions —
            rendered into the report so numbers are comparable across runs.
        models_run: The model identifiers the backtest actually ran.
    """

    config: ScalingConfig
    feature_timings: tuple[FeatureTiming, ...]
    fold_timings: tuple[FoldTiming, ...]
    latencies: tuple[ModelLatency, ...]
    environment: tuple[tuple[str, str], ...]
    models_run: tuple[str, ...]


def _median(values: Sequence[float]) -> float:
    """Return the median of a non-empty sequence of durations."""
    return float(np.median(np.asarray(values, dtype="float64")))


def time_callable(fn: Callable[[], None], repeats: int) -> float:
    """Return the median wall-clock seconds of ``fn`` over ``repeats`` runs.

    One untimed warm-up runs first so the first call's import or cache
    effects never land in the reported number.
    """
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return _median(samples)


def _series(length: int, seed: int) -> TimeSeries:
    """Build one synthetic close-price series of the given length."""
    source = SyntheticSource(config=SyntheticConfig(seed=seed, length=length))
    ts: TimeSeries = source.fetch(symbol="SPY")
    return ts


def feature_pipeline() -> FeaturePipeline:
    """Build the fixed feature pipeline every throughput point runs."""
    return FeaturePipeline(list(_PIPELINE))  # type: ignore[arg-type]


def feature_matrix(series: TimeSeries) -> FeatureSet:
    """Build the exogenous feature frame the learned models require.

    The same causal pipeline the benchmark uses — proven leakage-safe by the
    feature tests — so the scaling measurements exercise the production code
    path, not a simplified one.
    """
    return feature_pipeline().apply(series)


def build_backtest_models(specs: Sequence[ModelSpec], horizon: int) -> dict[str, Forecaster]:
    """Instantiate the backtest model set from catalog specs."""
    models: dict[str, Forecaster] = {}
    for spec in specs:
        models[spec.name] = spec.build(horizon=horizon, **spec.default_params)
    return models


def run_scaling(config: ScalingConfig | None = None) -> ScalingResult:
    """Run every scaling measurement and collect the results.

    Args:
        config: The sizes and repeats to use; defaults to
            :class:`ScalingConfig`.

    Returns:
        A :class:`ScalingResult` with all three measurements and the
        environment pins.
    """
    cfg = config or ScalingConfig()

    # --- 1. feature pipeline throughput -----------------------------------
    feature_timings: list[FeatureTiming] = []
    for rows in cfg.feature_lengths:
        series = _series(rows, cfg.seed)
        pipeline = feature_pipeline()

        def apply_once(series: TimeSeries = series, pipeline: FeaturePipeline = pipeline) -> None:
            pipeline.apply(series)

        seconds = time_callable(apply_once, cfg.repeats)
        feature_timings.append(
            FeatureTiming(rows=rows, ms=seconds * 1000.0, rows_per_second=rows / seconds)
        )

    # --- 2. backtest wall time versus fold count --------------------------
    catalog = model_catalog()
    backtest_names = [name for name in _BACKTEST_MODELS if name in catalog]
    backtest_names += [
        name
        for name in _OPTIONAL_BACKTEST_MODELS
        if catalog[name].extra is None or _available(catalog[name])
    ]
    models_run: tuple[str, ...] = tuple(backtest_names)
    fold_timings: list[FoldTiming] = []
    for step in cfg.backtest_steps:
        series = _series(cfg.backtest_length, cfg.seed)
        models = build_backtest_models(
            [catalog[name] for name in backtest_names], horizon=cfg.backtest_horizon
        )
        features = feature_matrix(series)
        backtester = WalkForwardBacktester(
            BacktestConfig(
                initial_train=cfg.backtest_initial_train,
                horizon=cfg.backtest_horizon,
                step=step,
            )
        )

        def run_once(
            series: TimeSeries = series,
            models: dict[str, Forecaster] = models,
            features: pd.DataFrame = features.frame,
            backtester: WalkForwardBacktester = backtester,
        ) -> None:
            backtester.run(series.target_series, models, features=features)

        seconds = time_callable(run_once, cfg.repeats)
        folds = len(backtester.folds(len(series)))
        fold_timings.append(
            FoldTiming(
                step=step, folds=folds, seconds=seconds, ms_per_fold=seconds * 1000.0 / folds
            )
        )

    # --- 3. per-model fit+predict latency ---------------------------------
    series = _series(cfg.latency_length, cfg.seed)
    latency_features = feature_matrix(series).frame
    latencies: list[ModelLatency] = []
    for name, spec in catalog.items():
        if name in _LATENCY_EXCLUDED:
            continue
        if not _available(spec):
            latencies.append(ModelLatency(model=name, ms=0.0, available=False))
            continue
        model = spec.build(horizon=cfg.latency_horizon, **spec.default_params)

        def fit_predict(
            model: Forecaster = model,
            series: TimeSeries = series,
            features: pd.DataFrame = latency_features,
        ) -> None:
            model.fit(series.target_series, features)
            model.predict()

        ms = time_callable(fit_predict, cfg.repeats) * 1000.0
        latencies.append(ModelLatency(model=name, ms=ms, available=True))

    return ScalingResult(
        config=cfg,
        feature_timings=tuple(feature_timings),
        fold_timings=tuple(fold_timings),
        latencies=tuple(latencies),
        environment=_environment(),
        models_run=models_run,
    )


def _available(spec: ModelSpec) -> bool:
    """Return whether a catalog model's optional extra is installed.

    The catalog lists every model regardless of its extra; attempting to
    build one whose dependency is missing raises, so availability is
    probed by constructing and catching the error.
    """
    if spec.extra is None:
        return True
    try:
        spec.build(horizon=1, **spec.default_params)
    except Exception:
        return False
    return True


def _environment() -> tuple[tuple[str, str], ...]:
    """Collect the environment pins the report quotes verbatim."""
    versions = [
        ("Python", platform.python_version()),
        ("Platform", f"{platform.system()} {platform.release()} {platform.machine()}"),
        ("forecastforge", forecastforge.__version__),
        ("numpy", np.__version__),
        ("pandas", pd.__version__),
    ]
    return tuple(versions)


def _fmt(value: float, digits: int) -> str:
    """Format one number with thousands separators and fixed digits."""
    return f"{value:,.{digits}f}"


def render_markdown(result: ScalingResult) -> str:
    """Render the full performance report page.

    Args:
        result: A completed scaling run.

    Returns:
        The markdown source of ``docs/performance.md``.
    """
    cfg = result.config
    lines: list[str] = [
        "# ForecastForge performance report",
        "",
        "Generated by `python -m forecastforge.evaluation.scaling`. Every",
        "measurement below is a median over",
        f"{cfg.repeats} timed repetitions after one untimed warm-up, on the",
        "deterministic synthetic series this library ships — the same data the",
        "[benchmark](assets/benchmark_results.md) scores. The numbers are",
        "wall-clock, not promises: rerun `make performance` on your machine",
        "and compare on your own terms. The same measurements over real",
        "market closes live in the",
        "[real-market performance report](assets/market_performance.md).",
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
        "## Feature pipeline throughput",
        "",
        "The leakage-safe pipeline — log returns, two rolling statistics,",
        "calendar features — applied end to end. Throughput is roughly linear",
        "in rows: the per-row cost is the rolling windows, which do not care",
        "how long the series is.",
        "",
        "| Rows | Milliseconds | Rows per second |",
        "| ---: | ---: | ---: |",
    ]
    for feature_timing in result.feature_timings:
        lines.append(
            f"| {feature_timing.rows:,} | {_fmt(feature_timing.ms, 1)} |"
            f" {_fmt(feature_timing.rows_per_second, 0)} |"
        )

    lines += [
        "",
        "## Backtest wall time versus fold count",
        "",
        f"One series of {cfg.backtest_length:,} rows, the step between origins shortened so",
        "the same walk-forward run scores more folds. Wall time grows with the",
        "fold count at a roughly constant cost per fold — the backtester fits",
        "one model per fold, so the machinery itself adds little.",
        "",
        "Models: " + ", ".join(f"`{name}`" for name in result.models_run) + ".",
        "",
        "| Step | Folds | Seconds | Milliseconds per fold |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for fold_timing in result.fold_timings:
        lines.append(
            f"| {fold_timing.step} | {fold_timing.folds} | {_fmt(fold_timing.seconds, 3)} |"
            f" {_fmt(fold_timing.ms_per_fold, 1)} |"
        )

    lines += [
        "",
        "## Per-model fit + predict latency",
        "",
        "Each model fitted once and asked for one "
        f"{cfg.latency_horizon}-step forecast on a "
        f"{cfg.latency_length:,}-row series. This is the number the serving",
        "API's fit-per-request latency (ADR 0002) is made of: the stateless",
        "API pays exactly this cost on every request, by design.",
        "",
        "| Model | Milliseconds (fit + predict) |",
        "| --- | ---: |",
    ]
    for latency in result.latencies:
        cell = _fmt(latency.ms, 1) if latency.available else "*not installed*"
        lines.append(f"| `{latency.model}` | {cell} |")

    lines += [
        "",
        "Models marked *not installed* are listed because the serving API can",
        "be configured to serve them; their extra simply was not installed",
        "when this report was generated.",
        "",
        "## Reading the numbers",
        "",
        f"- These are medians of {cfg.repeats} repetitions on one machine, the one this page was",
        "  generated on. Absolute values transfer nowhere; the *ratios* —",
        "  cost per fold, throughput slope, model-to-model latency — are the",
        "  durable part.",
        "- The baselines are cheap by construction (one arithmetic expression",
        "  per forecast), so the latency table's spread is the honest price",
        "  of each model class: statistical models pay for their fit, LightGBM",
        "  pays for its boosted trees.",
        "- Nothing was tuned for speed here; the pipeline and the backtester",
        "  are the production code paths, timed as-is.",
        "",
    ]
    return "\n".join(lines)


def save_report(
    result: ScalingResult, directory: Path, *, plot: bool = True
) -> tuple[Path, Path | None]:
    """Write the markdown page and, when asked, the figure.

    Args:
        result: A completed scaling run.
        directory: The documentation root (``docs/``); the page lands in it
            and the figure in its ``assets/`` subdirectory, matching where
            every other report artifact lives.
        plot: Whether to draw the figure. Ignored when matplotlib is absent.

    Returns:
        The page path and the figure path (``None`` when no figure was drawn).
    """
    directory.mkdir(parents=True, exist_ok=True)
    page = directory / "performance.md"
    page.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    if not plot or _MPL_FIGURE is None:
        return page, None
    assets = directory / "assets"
    assets.mkdir(exist_ok=True)
    return page, _plot(result, assets / "scaling_report.png")


def _require_figure_module() -> ModuleType:
    """Return the ``matplotlib.figure`` module or raise the fix-naming error."""
    if _MPL_FIGURE is None:
        raise ImportError(
            'matplotlib is required for the scaling plots. Install with: pip install -e ".[viz]"'
        )
    return _MPL_FIGURE


def _plot(result: ScalingResult, path: Path) -> Path:
    """Draw the three scaling panels into one figure.

    Args:
        result: A completed scaling run.
        path: Destination image.

    Returns:
        ``path``, for chaining.
    """
    figure_module = _require_figure_module()
    fig = figure_module.Figure(figsize=(13.5, 4.2), layout="constrained")
    axes = fig.subplots(1, 3)

    rows = [t.rows for t in result.feature_timings]
    ms = [t.ms for t in result.feature_timings]
    axes[0].plot(rows, ms, marker="o", color="#4f46e5")
    axes[0].set_title("Feature pipeline", fontsize=11)
    axes[0].set_xlabel("series length (rows)")
    axes[0].set_ylabel("milliseconds per run")
    axes[0].grid(True, alpha=0.3)

    folds = [t.folds for t in result.fold_timings]
    seconds = [t.seconds for t in result.fold_timings]
    axes[1].plot(folds, seconds, marker="o", color="#0e7490")
    axes[1].set_title("Backtest vs folds", fontsize=11)
    axes[1].set_xlabel("walk-forward folds")
    axes[1].set_ylabel("seconds per run")
    axes[1].grid(True, alpha=0.3)

    names = [lat.model for lat in result.latencies if lat.available]
    values = [lat.ms for lat in result.latencies if lat.available]
    order = np.argsort(values)
    names = [names[i] for i in order]
    values = [values[i] for i in order]
    axes[2].barh(names, values, color="#4f46e5", alpha=0.85)
    axes[2].set_title("Fit + predict latency", fontsize=11)
    axes[2].set_xlabel("milliseconds")
    axes[2].grid(True, axis="x", alpha=0.3)

    fig.suptitle("ForecastForge scaling — wall-clock medians on synthetic series", fontsize=12)
    fig.savefig(path, dpi=150)
    return path


def _emit(text: str) -> None:
    """Write ``text`` to standard output.

    ``print`` is banned in the package by the lint configuration, and this
    is the one place a command-line report legitimately needs raw output.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scaling measurements and write the report.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success.
    """
    parser = argparse.ArgumentParser(
        prog="python -m forecastforge.evaluation.scaling",
        description="Measure pipeline throughput, backtest scaling, and model latency.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="skip the figure (useful on a machine without the viz extra)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="reduced sizes for CI smoke checks: seconds, no plot",
    )
    arguments = parser.parse_args(argv)

    fast = arguments.fast or os.environ.get("SCALING_FAST", "").lower() in {"1", "true", "yes"}
    config = ScalingConfig.fast() if fast else ScalingConfig()
    result = run_scaling(config)
    page, figure = save_report(
        result, Path(arguments.output_dir), plot=not arguments.no_plot and not fast
    )
    _emit(f"wrote {page}")
    if figure is not None:
        _emit(f"wrote {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
