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
ForecastForge 0.4.0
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
range     : 2015-01-02 to 2016-12-07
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

### `compare`

Backtests the chosen baselines against the same walk-forward folds and
prints the per-model comparison: the metrics table sorted best-first by
`--metric` (one of `mae`, `rmse`, `smape`, `mase`,
`directional_accuracy`; default `mase`), then the MAE of each model at
every horizon step pooled across folds — how far ahead of its origin each
model still holds its accuracy.

```console
$ forecastforge compare data/raw/spy.csv --horizon 5 --initial-train 252 \
      --step 5 --gap 1 --models naive,drift
series : 504 rows, 2015-01-02 to 2016-12-07
folds  : 50 (horizon 5, step 5, gap 1, window expanding)

best   : naive by mase

          mae    rmse   smape    mase  directional_accuracy
naive  1.6716  2.1267  1.5083  0.8014                  52.8
drift  1.6952  2.2182  1.5268  0.8132                  53.2

MAE by horizon step (lower is better):
model     naive   drift
horizon
1        1.4228  1.4484
2        1.5754  1.6523
3        1.7444  1.7222
4        1.7710  1.7396
5        1.8444  1.9134
```

Every metric ranks ascending — a lower error is better — except
`directional_accuracy`, which ranks descending because a higher share of
correctly signed changes wins. `--output` writes the sorted ranking table
as `.csv` or `.parquet`. Unknown model names, unknown metrics, unreadable
files, and series too short for a fold exit `1` with an `error:` line on
stderr, like the other commands.

### `forecast`

Fits the chosen baselines on the full history of a file and forecasts the
next `--horizon` steps. The forecast timestamps continue the series' own
cadence; a file whose timestamps are irregular is rejected rather than
forecast against invented dates.

```console
$ forecastforge forecast data/raw/spy.csv --horizon 2 --models naive,drift
file    : data/raw/spy.csv
history : 504 rows, 2015-01-02 to 2016-12-07
horizon : 2 steps, 2016-12-08 to 2016-12-09

model  step  timestamp  forecast
naive     1 2016-12-08  113.2944
naive     2 2016-12-09  113.2944
drift     1 2016-12-08  113.2733
drift     2 2016-12-09  113.2522
```

`--output` writes the tidy frame (one row per model and step, timestamps in
the index column, as the other file commands produce) to `.csv` or
`.parquet`:

```bash
forecastforge forecast data/raw/spy.csv --horizon 5 --models naive,drift \
    --output data/processed/spy_forecast.csv
```

The same baselines, option names, and error contract as `backtest` apply
here: unknown model names and unreadable files exit `1` with an `error:`
line on stderr.

### `pipeline`

Generates a series from a seed and backtests it in one call, through
[`forecastforge.pipelines`](api/pipelines.md):

```bash
forecastforge pipeline --seed 3 --length 600 --initial-train 252 \
    --horizon 1 --models naive,drift
```

Pass `--track` to record the run in the tracking store ([ADR
0004](adr/0004-track-runs-as-digest-pinned-directories.md)): parameters,
the generated series' provenance digest, every model's metrics, and the
summary table as an artifact land under `mlruns/`.

### `registry`

Registers, inspects, verifies, and promotes model versions that point
into the run store ([ADR 0005](adr/0005-register-models-as-pointers-to-runs.md)):

```bash
forecastforge registry list                                # one row per model
forecastforge registry show spy-drift                      # versions + stage pointers
forecastforge registry register spy-drift <run-id> model.json --tag asset=SPY
forecastforge registry verify spy-drift                    # exit 0 only when verified
forecastforge registry promote spy-drift 1 --stage production
```

`register` requires a finished run that carries the named artifact and
verifies as it registers; `verify` re-hashes the pointed-to bytes and
compares every pin (registry, run record, bytes on disk).

### `runs`

Lists or shows the tracked runs:

```bash
forecastforge runs list                    # one row per run
forecastforge runs show <run-id>           # the full record as JSON
forecastforge runs list --store other/     # a non-default store root
```

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success. |
| `1` | Data, file, or validation failure; the reason is printed as `error: ...` on stderr. |
| `2` | Usage error (unknown command or flag), reported by argparse. |

## One-command demo

From a repository checkout, `make demo` runs the whole flow in one command —
report the runtime, generate a series from a seed, validate it, engineer
features, backtest three baselines, and forecast five steps ahead — writing
every artifact under `data/demo/` (git-ignored). The run is deterministic:
the same seed produces the same numbers on every machine, which makes it a
usable smoke test of the installed console script.

```bash
make demo
```
