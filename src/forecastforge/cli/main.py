"""The ForecastForge command-line interface.

Each subcommand drives one implemented stage end to end:

* ``info``      — package, runtime, environment, device, and seed summary.
* ``validate``  — load a CSV or Parquet file and check it against the
  :class:`~forecastforge.schemas.TimeSeries` contract.
* ``generate``  — write a deterministic synthetic OHLCV series to disk.
* ``features``  — run the demo feature pipeline over a file and report the
  warm-up region.
* ``backtest``  — walk-forward backtest the baselines over a file.
* ``pipeline``  — generate a series from a seed and backtest it in one call
  (see :mod:`forecastforge.pipelines`).

All commands run offline; none of them touch the network.
"""

from __future__ import annotations

import argparse
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import pandas as pd

import forecastforge
from forecastforge.config import get_environment, get_runtime_info, get_settings
from forecastforge.core.errors import DataError, ForecastForgeError
from forecastforge.data import (
    SyntheticConfig,
    SyntheticSource,
    read_csv,
    read_parquet,
    write_csv,
    write_parquet,
)
from forecastforge.evaluation import BacktestConfig, WalkForwardBacktester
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
from forecastforge.pipelines import PipelineConfig, build_models, run
from forecastforge.schemas import TimeSeries, TimeSeriesMetadata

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
    _emit(outcome.result.summary().round(4).to_string())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``forecastforge`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="forecastforge",
        description=(
            "Offline time-series forecasting utilities: validate data, generate "
            "deterministic synthetic series, engineer features, and backtest baselines."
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
    validate.add_argument("path", type=Path, help="file to validate (.csv or .parquet)")
    validate.add_argument("--target", default="close", help="column to forecast (default: close)")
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
    features.add_argument("path", type=Path, help="input file (.csv or .parquet)")
    features.add_argument("--target", default="close", help="column to forecast (default: close)")
    features.add_argument("--output", help="write the feature frame to this file")
    features.set_defaults(handler=_cmd_features)

    backtest = subparsers.add_parser(
        "backtest", help="walk-forward backtest the baselines over a file"
    )
    backtest.add_argument("path", type=Path, help="input file (.csv or .parquet)")
    backtest.add_argument("--target", default="close", help="column to forecast (default: close)")
    backtest.add_argument("--horizon", type=int, default=1, help="rows forecast per origin")
    backtest.add_argument(
        "--initial-train",
        type=int,
        default=252,
        dest="initial_train",
        help="rows before the first origin",
    )
    backtest.add_argument("--step", type=int, default=1, help="rows between origins")
    backtest.add_argument("--gap", type=int, default=0, help="embargoed rows per fold")
    backtest.add_argument("--window", type=int, default=None, help="rolling window length")
    backtest.add_argument(
        "--seasonal-period",
        type=int,
        default=5,
        dest="seasonal_period",
        help="season lag for seasonal_naive and the MASE scale",
    )
    backtest.add_argument(
        "--models",
        default="naive,drift",
        help="comma-separated baselines: naive, seasonal_naive, moving_average, drift",
    )
    backtest.add_argument(
        "--ma-window",
        type=int,
        default=20,
        dest="ma_window",
        help="trailing window for moving_average",
    )
    backtest.add_argument(
        "--drift-window",
        type=int,
        default=60,
        dest="drift_window",
        help="trailing window for drift",
    )
    backtest.set_defaults(handler=_cmd_backtest)

    pipeline = subparsers.add_parser(
        "pipeline", help="generate a series from a seed and backtest it"
    )
    pipeline.add_argument("--symbol", default="SPY")
    pipeline.add_argument("--seed", type=int, default=42)
    pipeline.add_argument("--length", type=int, default=504)
    pipeline.add_argument("--horizon", type=int, default=1)
    pipeline.add_argument("--initial-train", type=int, default=252, dest="initial_train")
    pipeline.add_argument("--step", type=int, default=1)
    pipeline.add_argument("--gap", type=int, default=0)
    pipeline.add_argument("--window", type=int, default=None)
    pipeline.add_argument("--seasonal-period", type=int, default=5, dest="seasonal_period")
    pipeline.add_argument(
        "--models",
        default="naive,drift",
        help="comma-separated baselines: naive, seasonal_naive, moving_average, drift",
    )
    pipeline.add_argument("--ma-window", type=int, default=20, dest="ma_window")
    pipeline.add_argument("--drift-window", type=int, default=60, dest="drift_window")
    pipeline.set_defaults(handler=_cmd_pipeline)

    return parser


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
