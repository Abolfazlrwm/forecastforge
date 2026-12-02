---
title: ForecastForge
description: Leakage-safe time-series forecasting, walk-forward evaluation, and a reproducible benchmark.
---

# ForecastForge

<p align="center">
  <img src="assets/logo.svg" alt="ForecastForge logo" width="112">
</p>

ForecastForge is an open-source Python library for time-series forecasting
work that has to be trustworthy: features that cannot leak the future, a
backtester whose fold boundaries are audited, metrics computed against
hand-computed values, and a benchmark that reports ties as ties.

> [!WARNING]
> **ForecastForge is beta.** Experiment tracking, a serving layer, and
> monitoring are not implemented yet. What is here — the data layer, feature
> engineering, models, and evaluation — is complete and tested, and the API
> may still change before 1.0.

## Run it in one minute

Every path below is fully offline and deterministic.

=== "pip (from PyPI)"

    ```bash
    pip install forecastforge
    forecastforge pipeline --seed 3 --length 600 \
        --initial-train 252 --models naive,drift
    ```

=== "pip (from a checkout)"

    ```bash
    git clone https://github.com/Abolfazlrwm/forecastforge.git
    cd forecastforge
    pip install -e ".[viz]"     # [viz] adds matplotlib for the demo figures
    python examples/03_backtesting.py
    ```

=== "Docker (no local install)"

    ```bash
    docker build -t forecastforge .
    docker run --rm forecastforge pipeline --seed 3 --length 600 \
        --initial-train 252 --models naive,drift
    ```

=== "One command, whole pipeline"

    ```bash
    make demo    # from a repository checkout; artifacts land in data/demo/
    ```

## See it run

![Fold layout of the walk-forward backtest and the MASE of each baseline against naive parity](assets/backtest_overview.png)

The figure is produced by `examples/03_backtesting.py`: fifty expanding
walk-forward folds over a 504-day synthetic series, a five-row horizon with a
one-row embargo, and the resulting MASE of each baseline. The benchmark run
behind [model comparison](model-comparison.md) adds the optional statistical
models and reports its result — including when the result is a tie.

![Mean MASE with the spread across seeds and the per-fold distribution for every model in the synthetic benchmark; the dashed line is naive parity](assets/benchmark_mase.png)

The benchmark figure spans all seven models across five seeded series; the
[full table](assets/benchmark_results.md) carries the numbers, and the
[real-market report](assets/market_benchmark_results.md) repeats the
methodology on SPY, QQQ, and GLD daily closes.

## What makes it different

- **Leakage safety is tested, not promised.** Every transform, and the
  backtester itself, is covered by tests that truncate and perturb the
  future — including two deliberately cheating models that prove the audit
  would catch a real leak.
- **Honest baselines and honest results.** Four dependency-free baselines
  ship with the library, and the benchmark states its tolerance for calling
  something a win. On a near-random-walk price path no model beats naive,
  and the repository says so rather than tuning until the table looks
  better.
- **A contract enforced in the base class.** The horizon is fixed at
  construction, and the fitted-before-predict and output-length checks live
  in `Forecaster` — so a new model cannot quietly bypass them.
- **Fully offline, fully reproducible.** Every demo runs from a seeded
  generator with no network access; the same seed produces the same numbers
  on any machine, which is what makes the demos usable as smoke tests.

## What works today

The pipeline runs end to end on offline data: generate a series, engineer
features, fit a model, backtest it, forecast ahead, and score it.

- **Data ingestion** ([`forecastforge.data`](data-pipeline.md)): a
  deterministic synthetic OHLCV generator, CSV and Parquet loaders that
  preserve a `DatetimeIndex`, and an optional Yahoo Finance connector behind
  the `[data]` extra.
- **Feature engineering** ([`forecastforge.features`](feature-engineering.md)):
  a `FeatureSet` container with an explicit warm-up count, seven causal
  transforms (lags, rolling statistics, returns, volatility, RSI, MACD,
  calendar features), and an ordered `FeaturePipeline`.
- **Models** ([`forecastforge.models`](api/models.md)): one `fit`/`predict`
  interface with the shared validation in the base class; four
  dependency-free baselines, plus optional ETS, ARIMA, and LightGBM
  forecasters behind the `[models]` extra.
- **Evaluation** ([`forecastforge.evaluation`](model-comparison.md)): MAE,
  RMSE, sMAPE, MASE, directional accuracy, and interval coverage; a
  walk-forward backtester with expanding and rolling windows, step size, and
  a gap embargo; a reproducible benchmark on synthetic paths
  (`make benchmark`), and the same methodology on real market closes
  (`make market-benchmark`).
- **Command line** ([`forecastforge.cli`](cli.md)): the same stages from a
  terminal — validate files, generate data, engineer features, backtest,
  and forecast the steps ahead, every failure scriptable via exit codes.

## Use cases

- **Benchmark a new forecaster** against the naive/seasonal/drift floor
  under identical, audited folds instead of a hand-rolled split.
- **Trust a backtest you did not write**: the harness carries leakage tests
  of its own, including negative controls.
- **Script data QA**: `forecastforge validate data.csv` checks a file
  against the `TimeSeries` contract and exits non-zero on failure.
- **Teach or review leakage-safe machine learning**: each stage's
  documentation explains the rule it enforces and why the rule exists.

## FAQ

**Is it production-ready?**
It is beta, and the warning above is the contract: the offline evaluation
scope is feature-complete and tested (497 tests, strict typing), but
experiment tracking, serving, and monitoring are planned phases, the API
may still change before 1.0, and the README's roadmap says so plainly.

**Which models are included?**
`Naive`, `SeasonalNaive`, `MovingAverage`, and `Drift` with no optional
dependencies; `ETSForecaster` and `ARIMAForecaster` (statsmodels) and
`LightGBMForecaster` behind the `[models]` extra. On the benchmark's
synthetic price paths — and on real SPY, QQQ, and GLD daily closes — none
of them beats naive, and both benchmarks report that rather than hiding it.

**Can I forecast my own CSV file?**
Yes — `forecastforge forecast data.csv --horizon 5 --output forecast.csv`.
The file needs a sorted `DatetimeIndex` and a regular cadence; `forecastforge
validate data.csv` tells you whether it qualifies before you forecast.

**How do I cite it?**
The repository carries `CITATION.cff`, so GitHub renders a "Cite this
repository" button with versioned metadata; see the README's *Citing
ForecastForge* section.

## Where to go next

- [Architecture](architecture.md) — the component boundaries and which are real.
- [Data pipeline](data-pipeline.md) — sources, loaders, and validation.
- [Feature engineering](feature-engineering.md) — the transform contract and leakage tests.
- [Model comparison](model-comparison.md) — metrics, backtesting, and the benchmark.
- [Command-line interface](cli.md) — the `forecastforge` console script.
- [Development](development.md) — local setup, tooling, and conventions.
- [Publishing](publishing.md) — how releases reach PyPI.
- [API reference](api/overview.md) — every public symbol.
