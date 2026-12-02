"""The ForecastForge command-line interface.

Each subcommand drives one implemented stage end to end:

* ``info``      — package, runtime, environment, device, and seed summary.
* ``validate``  — load a CSV or Parquet file and check it against the
  :class:`~forecastforge.schemas.TimeSeries` contract.
* ``generate``  — write a deterministic synthetic OHLCV series to disk.
* ``features``  — run the demo feature pipeline over a file and report the
  warm-up region.
* ``backtest``  — walk-forward backtest the baselines over a file.
* ``forecast``  — fit the baselines on a file and forecast the next steps.
* ``pipeline``  — generate a series from a seed and backtest it in one call
  (see :mod:`forecastforge.pipelines`).
* ``runs``      — list or show tracked experiment runs (ADR 0004).
* ``registry``  — register, show, verify, and promote model versions that
  point into the run store (ADR 0005).

All commands run offline; none of them touch the network.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import tempfile
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import pandas as pd

import forecastforge
from forecastforge.config import get_environment, get_runtime_info, get_settings
from forecastforge.core.errors import DataError, DataValidationError, ForecastForgeError
from forecastforge.data import (
    SyntheticConfig,
    SyntheticSource,
    read_csv,
    read_parquet,
    write_csv,
    write_parquet,
)
from forecastforge.evaluation import (
    BacktestConfig,
    WalkForwardBacktester,
    mae_by_step,
    rank_models,
)
from forecastforge.features import (
    MACD,
    RSI,
    CalendarFeatures,
    FeaturePipeline,
    Lag,
    Returns,
    RollingStat,
    Volatility,
)
from forecastforge.pipelines import PipelineConfig, PipelineResult, build_models, run
from forecastforge.registry import ModelRegistry, Verification
from forecastforge.schemas import TimeSeries, TimeSeriesMetadata
from forecastforge.tracking import Run, RunStore, load_run_record

__all__ = ["build_parser", "main"]

# The demo feature pipeline from examples/02_features.py, reused so the CLI
# and the example demonstrate the same transforms on the same terms.
DEMO_PIPELINE = FeaturePipeline(
    [
        Lag([1, 5, 10]),
        RollingStat(window=20, stat="mean"),
        Returns(periods=1, log=True),
        Volatility(window=20),
        RSI(window=14),
        MACD(),
        CalendarFeatures(["dayofweek", "month_cyclic"]),
    ]
)


def _restore_sigpipe() -> None:
    """Die silently when the output pipe closes early.

    Python converts SIGPIPE into a ``BrokenPipeError`` flushed at shutdown,
    which prints a traceback when a reader such as ``head`` closes the pipe
    after the first lines. The default POSIX behavior -- exit quietly -- is
    what a CLI user expects. Windows has no SIGPIPE, so it is left alone.
    """
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)


def _emit(text: str) -> None:
    """Write ``text`` to standard output.

    ``print`` is banned in the package by the lint configuration, and the CLI
    is the place that legitimately needs raw output.
    """
    sys.stdout.write(text if text.endswith("\n") else f"{text}\n")


def _fail(text: str) -> None:
    """Write ``text`` to standard error as the command's failure reason."""
    sys.stderr.write(text if text.endswith("\n") else f"{text}\n")


def _split_models(raw: str) -> tuple[str, ...]:
    """Split a comma-separated model list, dropping blanks and duplicates."""
    names = tuple(dict.fromkeys(name.strip() for name in raw.split(",") if name.strip()))
    if not names:
        raise DataError("--models names at least one model")
    return names


def _read_frame(path: Path) -> pd.DataFrame:
    """Read a frame by file suffix; anything but CSV or Parquet is rejected."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".parquet":
        return read_parquet(path)
    raise DataError(f"unsupported file format {suffix!r}: use .csv or .parquet")


def _load_series(path: Path, target: str) -> TimeSeries:
    """Read ``path`` and wrap it in a validated :class:`TimeSeries`."""
    frame = _read_frame(path)
    metadata = TimeSeriesMetadata(symbol=path.stem, source="file")
    return TimeSeries(frame=frame, target=target, metadata=metadata)


def _future_index(index: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """Build the timestamps the next ``horizon`` forecasts land on.

    The cadence is the series' own frequency: the explicit ``freq`` attribute
    when the loader preserved one, otherwise the cadence pandas can infer from
    the timestamps. A series whose spacing is irregular cannot place its
    forecast on the calendar, so the command refuses rather than invent dates.

    Raises:
        DataValidationError: If no regular frequency can be established.
    """
    # pandas 4 will return a BaseOffset from infer_freq instead of a string;
    # both are accepted by pd.date_range. The transition warning is noise for
    # this call site, and an outright error under the strict pytest filter,
    # so it is scoped away for the duration of the call.
    pandas4_warning = getattr(pd.errors, "Pandas4Warning", Warning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pandas4_warning)
        try:
            freq = index.freqstr or pd.infer_freq(index)
        except ValueError:
            freq = None
    if freq is None:
        raise DataValidationError(
            "cannot infer a regular frequency from the series index; "
            "fill the missing periods or resample the series first"
        )
    return pd.date_range(start=index[-1], periods=horizon + 1, freq=freq)[1:]


def _write_frame(frame: pd.DataFrame, path: Path) -> Path:
    """Write ``frame`` to ``path``; the suffix picks CSV or Parquet."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return write_csv(frame, path)
    if suffix == ".parquet":
        return write_parquet(frame, path)
    raise DataError(f"unsupported output format {suffix!r}: use .csv or .parquet")


def _cmd_info(args: argparse.Namespace) -> int:
    """Report the package version and the resolved runtime configuration."""
    del args  # the info command takes no options
    settings = get_settings()
    runtime = get_runtime_info()
    _emit(f"ForecastForge {forecastforge.__version__}")
    _emit(f"Python       {runtime.python_version}")
    _emit(f"Platform     {runtime.platform_system} {runtime.platform_release}")
    _emit(f"Environment  {get_environment().value}")
    _emit(f"Device       {settings.resolved_device().value}")
    _emit(f"Random seed  {settings.random_seed}")
    _emit(f"CI run       {'yes' if runtime.is_ci else 'no'}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Load a file and validate it against the TimeSeries contract."""
    series = _load_series(Path(args.path), args.target)
    _emit(f"file      : {args.path}")
    _emit(f"rows      : {len(series)}")
    _emit(f"columns   : {', '.join(series.frame.columns)}")
    _emit(f"target    : {series.target}")
    _emit(f"range     : {series.index[0].date()} to {series.index[-1].date()}")
    _emit("validation: OK")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    """Generate a deterministic synthetic OHLCV series and write it to disk."""
    output = Path(args.output) if args.output else Path("data/raw") / f"{args.symbol.lower()}.csv"
    config = SyntheticConfig(
        seed=args.seed,
        length=args.length,
        frequency=args.frequency,
        start=pd.Timestamp(args.start),
    )
    series = SyntheticSource(config=config).fetch(symbol=args.symbol)
    _write_frame(series.frame, output)
    _emit(f"wrote {len(series)} rows ({args.symbol}, seed {args.seed}) to {output}")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    """Run the demo feature pipeline over a file and report the warm-up."""
    series = _load_series(Path(args.path), args.target)
    features = DEMO_PIPELINE.apply(series)
    _emit(f"series rows    : {len(features)}")
    _emit(f"feature columns: {len(features.features)}")
    for name in features.features:
        first_valid = features.frame[name].first_valid_index()
        # The frame's DatetimeIndex guarantees Timestamp labels; the stubs
        # type first_valid_index() as a broader scalar union.
        label = "never" if first_valid is None else str(cast("pd.Timestamp", first_valid).date())
        _emit(f"  {name:36s} first valid {label}")
    _emit(f"warm-up rows   : {features.warmup} of {len(features)}")
    usable = features.drop_warmup()
    share = len(usable) / len(features)
    _emit(f"usable rows    : {len(usable)} ({share:.0%} of the series)")
    _emit(f"complete       : {usable.is_complete}")
    if args.output:
        _write_frame(features.frame, Path(args.output))
        _emit(f"features written to {args.output}")
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    """Backtest the baselines over a file with the walk-forward harness."""
    series = _load_series(Path(args.path), args.target)
    models = build_models(
        _split_models(args.models),
        args.horizon,
        seasonal_period=args.seasonal_period,
        moving_average_window=args.ma_window,
        drift_window=args.drift_window,
    )
    backtester = WalkForwardBacktester(
        BacktestConfig(
            horizon=args.horizon,
            initial_train=args.initial_train,
            step=args.step,
            gap=args.gap,
            window=args.window,
            seasonal_period=args.seasonal_period,
        )
    )
    result = backtester.run(series.target_series, models)
    _emit(f"series : {len(series)} rows, {series.index[0].date()} to {series.index[-1].date()}")
    _emit(
        f"folds  : {len(result.folds)} (horizon {args.horizon}, step {args.step}, "
        f"gap {args.gap}, window {args.window or 'expanding'})"
    )
    _emit("")
    _emit(result.summary().round(4).to_string())
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    """Backtest the baselines and report the per-model comparison."""
    series = _load_series(Path(args.path), args.target)
    models = build_models(
        _split_models(args.models),
        args.horizon,
        seasonal_period=args.seasonal_period,
        moving_average_window=args.ma_window,
        drift_window=args.drift_window,
    )
    backtester = WalkForwardBacktester(
        BacktestConfig(
            horizon=args.horizon,
            initial_train=args.initial_train,
            step=args.step,
            gap=args.gap,
            window=args.window,
            seasonal_period=args.seasonal_period,
        )
    )
    result = backtester.run(series.target_series, models)
    ranked = rank_models(result, metric=args.metric)
    _emit(f"series : {len(series)} rows, {series.index[0].date()} to {series.index[-1].date()}")
    _emit(
        f"folds  : {len(result.folds)} (horizon {args.horizon}, step {args.step}, "
        f"gap {args.gap}, window {args.window or 'expanding'})"
    )
    _emit("")
    _emit(f"best   : {ranked.index[0]} by {args.metric}")
    _emit("")
    _emit(ranked.round(4).to_string())
    _emit("")
    _emit("MAE by horizon step (lower is better):")
    _emit(mae_by_step(result).round(4).to_string())
    if args.output:
        ranked = ranked.rename_axis("model")
        _write_frame(ranked, Path(args.output))
        _emit(f"ranking written to {args.output}")
    return 0


def _cmd_forecast(args: argparse.Namespace) -> int:
    """Fit the baselines on the full history and forecast the next steps."""
    series = _load_series(Path(args.path), args.target)
    models = build_models(
        _split_models(args.models),
        args.horizon,
        seasonal_period=args.seasonal_period,
        moving_average_window=args.ma_window,
        drift_window=args.drift_window,
    )
    stamps = _future_index(series.index, args.horizon)
    records: list[dict[str, object]] = []
    for name, model in models.items():
        model.fit(series.target_series)
        for step, value in enumerate(model.predict(), start=1):
            records.append(
                {
                    "model": name,
                    "step": step,
                    "timestamp": stamps[step - 1],
                    "forecast": float(value),
                }
            )
    frame = pd.DataFrame(records)
    display = frame.copy()
    display["timestamp"] = display["timestamp"].dt.strftime("%Y-%m-%d")
    display["forecast"] = display["forecast"].round(4)
    _emit(f"file    : {args.path}")
    _emit(f"history : {len(series)} rows, {series.index[0].date()} to {series.index[-1].date()}")
    _emit(f"horizon : {args.horizon} steps, {stamps[0].date()} to {stamps[-1].date()}")
    _emit("")
    _emit(display.to_string(index=False))
    if args.output:
        # The package's file convention carries timestamps in the index
        # column (write_csv keeps the index, read_csv restores it), so the
        # tidy frame ships with timestamp as its index rather than a column.
        _write_frame(frame.set_index("timestamp"), Path(args.output))
        _emit(f"forecasts written to {args.output}")
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    """Generate a series from a seed and backtest it in one call."""
    config = PipelineConfig(
        symbol=args.symbol,
        seed=args.seed,
        length=args.length,
        horizon=args.horizon,
        initial_train=args.initial_train,
        step=args.step,
        gap=args.gap,
        window=args.window,
        seasonal_period=args.seasonal_period,
        models=_split_models(args.models),
        moving_average_window=args.ma_window,
        drift_window=args.drift_window,
    )
    outcome = run(config)
    _emit(
        f"series : {len(outcome.series)} rows ({config.symbol}, seed {config.seed}, "
        f"{outcome.series.index[0].date()} to {outcome.series.index[-1].date()})"
    )
    _emit(f"folds  : {len(outcome.result.folds)} (horizon {config.horizon}, step {config.step})")
    _emit("")
    summary = outcome.result.summary()
    _emit(summary.round(4).to_string())
    if args.track:
        tracked = _track_pipeline(config, outcome, summary)
        _emit("")
        _emit(f"tracked: {tracked.run_id} (under {RunStore().root}/)")
    return 0


def _track_pipeline(config: PipelineConfig, outcome: PipelineResult, summary: pd.DataFrame) -> Run:
    """Write the pipeline run into the tracking store (ADR 0004)."""
    store = RunStore()
    tracked: Run = store.start_run(
        "pipeline",
        params={
            "command": "pipeline",
            "symbol": config.symbol,
            "seed": config.seed,
            "length": config.length,
            "horizon": config.horizon,
            "initial_train": config.initial_train,
            "step": config.step,
            "gap": config.gap,
            "window": config.window,
            "seasonal_period": config.seasonal_period,
            "models": ",".join(sorted(summary.index)),
            "moving_average_window": config.moving_average_window,
            "drift_window": config.drift_window,
        },
        tags={"component": "pipelines", "surface": "cli"},
    )
    tracked.log_frame(outcome.series.frame, "history")
    for model_name, row in summary.iterrows():
        tracked.log_metrics({f"{model_name}.{name}": float(value) for name, value in row.items()})
    with tempfile.TemporaryDirectory(prefix="forecastforge-track-") as tmp:
        artifact = Path(tmp) / "summary.txt"
        artifact.write_text(summary.round(6).to_string() + "\n", encoding="utf-8")
        tracked.log_artifact(artifact, name="summary.txt")
    tracked.finish()
    return tracked


def _add_file_options(parser: argparse.ArgumentParser) -> None:
    """Add the positional input file and target column shared by file commands."""
    parser.add_argument("path", type=Path, help="input file (.csv or .parquet)")
    parser.add_argument("--target", default="close", help="column to forecast (default: close)")


def _add_fold_options(parser: argparse.ArgumentParser) -> None:
    """Add the walk-forward fold layout shared by the backtesting commands.

    ``backtest``, ``compare``, and ``pipeline`` all describe their folds with
    the same five numbers, so they are declared once here instead of drifting
    apart in three copies.
    """
    parser.add_argument("--horizon", type=int, default=1, help="rows forecast per origin")
    parser.add_argument(
        "--initial-train",
        type=int,
        default=252,
        dest="initial_train",
        help="rows before the first origin",
    )
    parser.add_argument("--step", type=int, default=1, help="rows between origins")
    parser.add_argument("--gap", type=int, default=0, help="embargoed rows per fold")
    parser.add_argument("--window", type=int, default=None, help="rolling window length")


def _add_baseline_options(parser: argparse.ArgumentParser) -> None:
    """Add the shared baseline-model options to a subparser.

    ``backtest``, ``compare``, ``forecast``, and ``pipeline`` all drive the
    same baseline factory (see ``build_models``), so their model options are
    declared once here instead of drifting apart in four copies.
    """
    parser.add_argument(
        "--models",
        default="naive,drift",
        help="comma-separated baselines: naive, seasonal_naive, moving_average, drift",
    )
    parser.add_argument(
        "--seasonal-period",
        type=int,
        default=5,
        dest="seasonal_period",
        help="season lag for seasonal_naive and the MASE scale",
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=20,
        dest="ma_window",
        help="trailing window for moving_average",
    )
    parser.add_argument(
        "--drift-window",
        type=int,
        default=60,
        dest="drift_window",
        help="trailing window for drift",
    )


def _cmd_runs_list(args: argparse.Namespace) -> int:
    """List the recorded runs as a table."""
    store = RunStore(args.store)
    runs = store.list_runs()
    if not runs:
        _emit(f"no runs recorded under {store.root}/")
        return 0
    width = max(len(record.run_id) for record in runs)
    _emit(f"{'run id':<{width}}  {'name':<10}  {'status':<8}  metrics")
    for record in runs:
        _emit(
            f"{record.run_id:<{width}}  {record.name:<10}  {record.status:<8}"
            f"  {record.metric_line()}"
        )
    return 0


def _cmd_runs_show(args: argparse.Namespace) -> int:
    """Show one run's full record as JSON, the format the store writes."""
    store = RunStore(args.store)
    record = store.load_run(args.run_id)
    record_dict = load_run_record(store.root / args.run_id)
    _emit(f"# Run {record.run_id} — {record.name} ({record.status})")
    _emit("")
    _emit("```json")
    _emit(json.dumps(record_dict, indent=2, sort_keys=True))
    _emit("```")
    return 0


def _add_registry_root_option(parser: argparse.ArgumentParser) -> None:
    """Add the shared registry-root option to the registry children."""
    parser.add_argument(
        "--registry-root",
        type=Path,
        default=None,
        dest="registry_root",
        help="registry root (default: mlregistry)",
    )


def _cmd_registry_list(args: argparse.Namespace) -> int:
    """List the registered models as a table."""
    registry = ModelRegistry(args.registry_root)
    models = registry.list_models()
    if not models:
        _emit(f"no models registered under {registry.root}/")
        return 0
    width = max(len(model.name) for model in models)
    _emit(f"{'model':<{width}}  {'versions':<8}  {'staging':<9}  {'production':<10}  latest")
    for model in models:
        staging = f"v{model.stages['staging']}" if "staging" in model.stages else "-"
        production = f"v{model.stages['production']}" if "production" in model.stages else "-"
        latest = model.versions[-1].pointer_line() if model.versions else "-"
        _emit(
            f"{model.name:<{width}}  {len(model.versions):<8}  {staging:<9}"
            f"  {production:<10}  {latest}"
        )
    return 0


def _cmd_registry_show(args: argparse.Namespace) -> int:
    """Show one model's full registry record as JSON."""
    registry = ModelRegistry(args.registry_root)
    model = registry.show(args.name)
    if args.version is not None:
        resolved = model.version(args.version)
        _emit(f"# {resolved.model} v{resolved.version}")
        _emit("")
        _emit(resolved.pointer_line())
        _emit(f"registered {resolved.registered_utc}")
        if resolved.description:
            _emit(f"description: {resolved.description}")
        return 0
    _emit(f"# Model {model.name} ({len(model.versions)} version(s))")
    _emit("")
    for resolved in model.versions:
        _emit(resolved.pointer_line())
    for stage in ("staging", "production"):
        pointer = model.stage_version(stage)
        if pointer is not None:
            _emit(f"{stage}: v{pointer.version}")
    return 0


def _split_tags(raw: list[str]) -> dict[str, str]:
    """Parse repeated ``--tag key=value`` options into a mapping."""
    tags: dict[str, str] = {}
    for item in raw:
        if "=" not in item:
            raise DataError(f"--tag expects key=value, got {item!r}")
        key, value = item.split("=", 1)
        if not key:
            raise DataError(f"--tag expects key=value, got {item!r}")
        tags[key] = value
    return tags


def _cmd_registry_register(args: argparse.Namespace) -> int:
    """Register one version pointing at a run's pinned artifact."""
    registry = ModelRegistry(args.registry_root)
    resolved = registry.register(
        args.name,
        args.run_id,
        args.artifact,
        store_root=args.store,
        description=args.description,
        tags=_split_tags(args.tag or []),
    )
    _emit(f"registered {resolved.pointer_line()}")
    _emit(f"record: {registry.root / args.name / 'model.json'}")
    verification = registry.verify(args.name, version=resolved.version, store_root=args.store)
    _emit(f"verify : {verification.summary_line()}")
    return 0


def _cmd_registry_verify(args: argparse.Namespace) -> int:
    """Re-hash a version's artifact and compare every pin."""
    registry = ModelRegistry(args.registry_root)
    verification: Verification = registry.verify(
        args.name, version=args.version, store_root=args.store
    )
    _emit(f"model    : {verification.model} v{verification.version}")
    _emit(f"pointer  : run {verification.run_id}, artifact {verification.artifact!r}")
    _emit(f"pinned   : {verification.expected_sha256}")
    _emit(f"record   : {verification.record_sha256 or 'gone'}")
    _emit(f"bytes    : {verification.actual_sha256 or 'gone'}")
    _emit(f"verdict  : {verification.verdict}")
    return 0 if verification.verdict == "verified" else 1


def _cmd_registry_promote(args: argparse.Namespace) -> int:
    """Point a stage (staging or production) at a version."""
    registry = ModelRegistry(args.registry_root)
    resolved = registry.promote(args.name, args.version, args.stage)
    _emit(f"promoted {resolved.model} v{resolved.version} to {args.stage}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``forecastforge`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="forecastforge",
        description=(
            "Offline time-series forecasting utilities: validate data, generate "
            "deterministic synthetic series, engineer features, backtest baselines, "
            "compare them by metric, and forecast the steps ahead."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ForecastForge {forecastforge.__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    info = subparsers.add_parser("info", help="show the resolved runtime configuration")
    info.set_defaults(handler=_cmd_info)

    validate = subparsers.add_parser("validate", help="validate a CSV or Parquet file")
    _add_file_options(validate)
    validate.set_defaults(handler=_cmd_validate)

    generate = subparsers.add_parser(
        "generate", help="write a deterministic synthetic OHLCV series"
    )
    generate.add_argument("--symbol", default="SPY", help="ticker id recorded in metadata")
    generate.add_argument("--seed", type=int, default=42, help="generator seed (default: 42)")
    generate.add_argument("--length", type=int, default=504, help="rows to generate")
    generate.add_argument("--frequency", default="B", help="pandas offset alias (default: B)")
    generate.add_argument("--start", default="2015-01-02", help="first timestamp")
    generate.add_argument(
        "--output",
        help="destination file (.csv or .parquet); default data/raw/<symbol>.csv",
    )
    generate.set_defaults(handler=_cmd_generate)

    features = subparsers.add_parser("features", help="run the demo feature pipeline over a file")
    _add_file_options(features)
    features.add_argument("--output", help="write the feature frame to this file")
    features.set_defaults(handler=_cmd_features)

    backtest = subparsers.add_parser(
        "backtest", help="walk-forward backtest the baselines over a file"
    )
    _add_file_options(backtest)
    _add_fold_options(backtest)
    _add_baseline_options(backtest)
    backtest.set_defaults(handler=_cmd_backtest)

    compare = subparsers.add_parser(
        "compare", help="backtest the baselines and rank them by a metric"
    )
    _add_file_options(compare)
    _add_fold_options(compare)
    _add_baseline_options(compare)
    compare.add_argument(
        "--metric",
        default="mase",
        help="ranking metric: mae, rmse, smape, mase, directional_accuracy",
    )
    compare.add_argument(
        "--output",
        help="write the ranking table to this file (.csv or .parquet)",
    )
    compare.set_defaults(handler=_cmd_compare)

    forecast = subparsers.add_parser(
        "forecast", help="fit the baselines on a file and forecast the next steps"
    )
    _add_file_options(forecast)
    forecast.add_argument("--horizon", type=int, default=1, help="rows to forecast")
    _add_baseline_options(forecast)
    forecast.add_argument(
        "--output",
        help="write the tidy forecast frame to this file (.csv or .parquet)",
    )
    forecast.set_defaults(handler=_cmd_forecast)

    pipeline = subparsers.add_parser(
        "pipeline", help="generate a series from a seed and backtest it"
    )
    pipeline.add_argument("--symbol", default="SPY")
    pipeline.add_argument("--seed", type=int, default=42)
    pipeline.add_argument("--length", type=int, default=504)
    _add_fold_options(pipeline)
    _add_baseline_options(pipeline)
    pipeline.add_argument(
        "--track",
        action="store_true",
        help="record the run in the tracking store (mlruns/, ADR 0004)",
    )
    pipeline.set_defaults(handler=_cmd_pipeline)

    _add_runs_subcommand(subparsers)
    _add_registry_subcommand(subparsers)

    return parser


def _add_runs_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``runs`` subcommand and its list/show children."""
    runs = subparsers.add_parser("runs", help="list or show tracked experiment runs")
    runs_sub = runs.add_subparsers(dest="runs_command", required=True)
    runs_list = runs_sub.add_parser("list", help="one row per recorded run")
    runs_list.add_argument("--store", type=Path, default=None, help="store root (default: mlruns)")
    runs_list.set_defaults(handler=_cmd_runs_list)
    runs_show = runs_sub.add_parser("show", help="the full record of one run")
    runs_show.add_argument("run_id", help="the run identifier to show")
    runs_show.add_argument("--store", type=Path, default=None, help="store root (default: mlruns)")
    runs_show.set_defaults(handler=_cmd_runs_show)


def _add_registry_subcommand(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the ``registry`` subcommand and its five children."""
    registry = subparsers.add_parser(
        "registry",
        help="register, show, verify, and promote model versions (ADR 0005)",
    )
    registry_sub = registry.add_subparsers(dest="registry_command", required=True)

    registry_list = registry_sub.add_parser("list", help="one row per registered model")
    _add_registry_root_option(registry_list)
    registry_list.set_defaults(handler=_cmd_registry_list)

    registry_show = registry_sub.add_parser("show", help="one model's registry record")
    registry_show.add_argument("name", help="the model name to show")
    registry_show.add_argument("--version", type=int, default=None, help="show one version block")
    _add_registry_root_option(registry_show)
    registry_show.set_defaults(handler=_cmd_registry_show)

    registry_register = registry_sub.add_parser(
        "register", help="append a version pointing at a run's pinned artifact"
    )
    registry_register.add_argument("name", help="model name to register under")
    registry_register.add_argument("run_id", help="the finished run that produced the artifact")
    registry_register.add_argument(
        "artifact", help="artifact name inside the run's artifacts/ folder"
    )
    registry_register.add_argument(
        "--store", type=Path, default=None, help="run store root (default: mlruns)"
    )
    registry_register.add_argument("--description", default=None, help="free-form description")
    registry_register.add_argument(
        "--tag", action="append", default=[], metavar="KEY=VALUE", help="a tag (repeatable)"
    )
    _add_registry_root_option(registry_register)
    registry_register.set_defaults(handler=_cmd_registry_register)

    registry_verify = registry_sub.add_parser(
        "verify", help="re-hash a version's artifact and compare every pin"
    )
    registry_verify.add_argument("name", help="the model name to verify")
    registry_verify.add_argument(
        "--version", type=int, default=None, help="version to verify (default: latest)"
    )
    registry_verify.add_argument(
        "--store", type=Path, default=None, help="run store root (default: mlruns)"
    )
    _add_registry_root_option(registry_verify)
    registry_verify.set_defaults(handler=_cmd_registry_verify)

    registry_promote = registry_sub.add_parser(
        "promote", help="point a stage (staging or production) at a version"
    )
    registry_promote.add_argument("name", help="the model name to promote")
    registry_promote.add_argument("version", type=int, help="the version number to promote")
    registry_promote.add_argument(
        "--stage",
        choices=("staging", "production"),
        required=True,
        help="the stage to point at the version",
    )
    _add_registry_root_option(registry_promote)
    registry_promote.set_defaults(handler=_cmd_registry_promote)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when ``None``.

    Returns:
        ``0`` on success, ``1`` when a command fails with a data, file, or
        validation error. Usage errors exit with code ``2`` via argparse.
    """
    parser = build_parser()
    _restore_sigpipe()
    args = parser.parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except (ForecastForgeError, OSError) as error:
        _fail(f"error: {error}")
        return 1
