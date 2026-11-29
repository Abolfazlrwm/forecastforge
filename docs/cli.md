# Command-line interface

The `forecastforge` console script drives the implemented stages from a
terminal. It ships with the package (no extra required) and every command
runs fully offline.

```bash
pip install forecastforge        # or: pip install -e .
forecastforge --help
```

## Commands

### `info`

The resolved runtime configuration: package version, Python and platform,
deployment environment, compute device, and the configured random seed.

```console
$ forecastforge info
ForecastForge 0.2.0
Python       3.12.16
Platform     Linux 6.8.0
Environment  development
Device       cpu
Random seed  42
CI run       no
```

### `validate`

Loads a CSV or Parquet file and checks it against the
[`TimeSeries`](api/schemas.md) contract: a sorted, unique `DatetimeIndex` and
finite numeric columns. Files failing the contract exit with code `1` and an
`error:` line on stderr, which makes the command usable in scripts.

```console
$ forecastforge validate data/raw/spy.csv
file      : data/raw/spy.csv
rows      : 504
columns   : open, high, low, close, volume
target    : close
range     : 2015-01-02 to 2016-12-16
validation: OK
```

### `generate`

Writes a deterministic synthetic OHLCV series. Same options, same bytes.

```bash
forecastforge generate --symbol SPY --seed 2024 --length 504 \
    --output data/raw/spy.csv
```

`--output` accepts `.csv` or `.parquet`; the default destination is
`data/raw/<symbol>.csv` under the current directory.

### `features`

Runs the demo feature pipeline (lags, rolling statistics, returns,
volatility, RSI, MACD, calendar features) over a file and reports when each
column becomes usable. `--output` writes the full feature frame.

```bash
forecastforge features data/raw/spy.csv --output data/interim/spy_features.parquet
```

### `backtest`

Walk-forward backtests the dependency-free baselines over a file. Model
names are `naive`, `seasonal_naive`, `moving_average`, and `drift`.

```bash
forecastforge backtest data/raw/spy.csv \
    --horizon 5 --initial-train 252 --step 5 --gap 1 \
    --models naive,drift
```

Key options: `--window N` switches from an expanding window to a rolling
one, `--seasonal-period` sets the season lag used by `seasonal_naive` and
the MASE scale, and `--ma-window` / `--drift-window` size those baselines.

### `pipeline`

Generates a series from a seed and backtests it in one call, through
[`forecastforge.pipelines`](api/pipelines.md):

```bash
forecastforge pipeline --seed 3 --length 600 --initial-train 252 \
    --horizon 1 --models naive,drift
```

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. |
| `1` | Data, file, or validation failure; the reason is printed as `error: ...` on stderr. |
| `2` | Usage error (unknown command or flag), reported by argparse. |
