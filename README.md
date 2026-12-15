<p align="center">
  <img src="docs/assets/logo.svg" alt="ForecastForge logo" width="112">
</p>

# ForecastForge

[![PyPI - Version](https://img.shields.io/pypi/v/forecastforge)](https://pypi.org/project/forecastforge/)
[![PyPI - Python](https://img.shields.io/pypi/pyversions/forecastforge)](https://pypi.org/project/forecastforge/)
[![GitHub Release](https://img.shields.io/github/v/release/Abolfazlrwm/forecastforge)](https://github.com/Abolfazlrwm/forecastforge/releases/latest)
[![CI](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/ci.yml/badge.svg)](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/ci.yml)
[![Docs](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/docs.yml/badge.svg)](https://abolfazlrwm.github.io/forecastforge/)
[![CodeQL](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/security.yml/badge.svg)](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/security.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Abolfazlrwm/forecastforge/badge)](https://scorecard.dev/viewer/?uri=github.com/Abolfazlrwm/forecastforge)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Abolfazlrwm/forecastforge/main/badges/coverage.json)](https://github.com/Abolfazlrwm/forecastforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2A6DB2.svg)](https://mypy-lang.org/)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-yellow.svg)](https://www.conventionalcommits.org/en/v1.0.0/)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

> [!IMPORTANT]
> **Status: BETA.** The offline evaluation scope — data ingestion (synthetic
> source, file loaders, and an optional Yahoo Finance connector), a
> leakage-safe feature engineering framework, a forecaster interface with
> four baselines and three optional models, a walk-forward backtester, the
> reproducible synthetic and real-market benchmarks, a stateless HTTP
> serving API (with registry-backed serving), batch drift/performance
> monitoring (with webhook alert delivery), digest-pinned
> experiment tracking with a model registry, and a ten-command CLI — is
> feature-complete and heavily tested. The API may still change before 1.0.

**What to compare:** in the [saved SPY run](docs/assets/market_benchmark_results.md),
the naive model itself has mean fold MASE 1.6905. A value of 1.0 is the
training-window scale, not a guaranteed out-of-sample baseline. Compare models
against the actual naive row on the same folds. The [leakage tests](tests/features/test_leakage.py)
include a deliberately shifted feature to check that reading future values is detected.

## Install

ForecastForge is on PyPI (Python 3.12+):

```bash
pip install forecastforge
```

Optional extras: `"forecastforge[data]"` adds the Yahoo Finance connector and
the Parquet engine, `"forecastforge[models]"` adds the ETS/ARIMA/LightGBM
forecasters, `"forecastforge[viz]"` adds matplotlib for the demo figures, and
`"forecastforge[serving]"` adds FastAPI/uvicorn for the HTTP serving API.
To work on the code itself, clone the repository and install editable:

```bash
git clone https://github.com/Abolfazlrwm/forecastforge.git
cd forecastforge
pip install -e ".[dev,viz]"
```

The release chain is fully automated: an annotated `vX.Y.Z` tag builds the
distribution, attaches it to the GitHub release, and publishes it to PyPI —
see [docs/publishing.md](docs/publishing.md).

## See it in one command

Install the package, then run the deterministic demo pipeline — a 600-day
synthetic SPY-like series, a walk-forward backtest over 348 folds, and the
metrics table for two baseline forecasters. It runs offline in a few seconds:

```bash
forecastforge pipeline --seed 3 --length 600 --initial-train 252 --models naive,drift
```

```text
series : 600 rows (SPY, seed 3, 2015-01-02 to 2017-04-20)
folds  : 348 (horizon 1, step 1)

          mae    rmse   smape    mase  directional_accuracy
naive  1.1284  1.4244  0.7918  0.5214                0.0000
drift  1.1341  1.4289  0.7971  0.5245               53.4483
```

Every number is deterministic — the same command prints the same bytes on
your machine, in CI, and in the container. (The naive forecaster predicts no
change, so on a price path that almost never stands still its directional
score of 0.0 is the metric's documented honest zero, not a bug.) No
installation? The [interactive demo](https://abolfazlrwm.github.io/forecastforge/demo/)
runs a real seed-pinned backtest in the documentation site itself:

![Animated walkthrough of the interactive demo: scrubbing the fold slider, switching models, and flipping to the per-step error view](docs/assets/demo_screencast.gif)

## Project Goals

ForecastForge aims to be an open-source, production-grade platform for
building, evaluating, and operating time-series forecasting systems at
scale. Concretely, the project is working toward:

- A **composable pipeline** that takes raw data through ingestion,
  feature engineering, model training/evaluation, and serving as
  independently testable stages.
- A **reproducible experimentation workflow**, where every training run
  is tracked, versioned, and comparable against prior runs.
- A **maintainable codebase** that a distributed group of open-source
  contributors, not just its original authors, can safely extend.
- A **deployable serving layer** that exposes trained models through a
  documented, versioned API.
- **Built-in observability**, so that data drift and model degradation
  in production are detected rather than discovered by users.

## Guiding Principles

- **Reproducibility**: deterministic environments, pinned tooling, and
  versioned experiment artifacts.
- **Observability**: structured logging and experiment tracking as
  first-class citizens, not afterthoughts.
- **Maintainability**: strict linting, static typing, automated
  testing, and a documented architectural decision record (ADR) trail
  so the project remains legible as it grows and as contributors
  change.
- **Composability**: a pipeline-oriented architecture where ingestion,
  feature engineering, modeling, and serving are independently testable
  and independently deployable stages.
- **Openness**: a governance and contribution model (see
  [CONTRIBUTING.md](CONTRIBUTING.md) and
  [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)) that welcomes external
  maintainers, not just a single team.
- **Incrementalism**: each phase of the project is scoped narrowly so
  the engineering foundation is solid before higher-risk,
  higher-complexity work (data ingestion, feature engineering, and
  modeling) begins.

## Architecture Overview

The diagram below shows the **target architecture** and marks which stages
exist today. Ingestion, feature engineering, model training/evaluation,
serving, monitoring, experiment tracking, and the model registry are
implemented and tested.

```mermaid
flowchart TD
    subgraph sources["Data Sources"]
        A[Raw & External Data]
    end

    subgraph pipeline["ForecastForge Pipeline"]
        B["Ingestion<br/>(forecastforge.data)"]
        C["Feature Engineering<br/>(forecastforge.features)"]
        D["Model Training & Evaluation<br/>(forecastforge.models,<br/>forecastforge.evaluation)"]
        E["Experiment Tracking<br/>(forecastforge.tracking)"]
        F["Serving / Inference API<br/>(forecastforge.serving)"]
    end

    subgraph ops["Operations"]
        G["Monitoring<br/>(forecastforge.monitoring)"]
    end

    A --> B --> C --> D --> F
    D <--> E
    F --> G
    G -. feedback .-> B

    classDef implemented fill:#e6f2e6,stroke:#2e7d32,stroke-width:2px,color:#1b5e20;
    classDef planned fill:#f5f5f5,stroke:#999,stroke-dasharray: 4 3,color:#555;
    class B,C,D,E,F,G implemented;
```

Design principles guiding future implementation phases:

- Each stage will be a separately testable, independently importable
  subpackage under `src/forecastforge/` (see
  [Repository Layout](#repository-layout) below), orchestrated by
  pipeline definitions under `pipelines/`.
- Configuration will be environment-driven (`configs/`, `.env`) and
  validated with `pydantic`, rather than scattered as magic constants.
  See `configs/development.toml`, `configs/testing.toml`, and
  `configs/production.toml` for the environment overlay structure.
- Experiment and run artifacts will be tracked under `mlruns/`, with
  raw, interim, processed, and external datasets kept in clearly
  separated `data/` subdirectories to prevent accidental mutation of
  source data.
- Containerization (`docker/`, `docker-compose.yml`) formalizes the
  runtime environment: the CLI image predates the services, and the
  serving API image (ADR 0002) now exists alongside it.
- Significant, hard-to-reverse architectural choices are recorded as
  ADRs under [`docs/adr/`](docs/adr/); see
  [0001-use-src-layout.md](docs/adr/0001-use-src-layout.md) for the
  first example.

Full architectural documentation, including which stages are implemented,
lives in [docs/architecture.md](docs/architecture.md).

## Repository Layout

```
forecastforge/
├── .github/
│   ├── workflows/
│   │   ├── ci.yml            # Lint, type-check, test, wheel + Docker image smoke tests
│   │   ├── docs.yml          # Build and deploy the documentation site
│   │   ├── release.yml       # Build the distribution on tag push, attach to the release
│   │   └── security.yml      # CodeQL and pip-audit dependency scanning
│   ├── ISSUE_TEMPLATE/       # Bug report and feature request forms
│   ├── dependabot.yml        # Automated dependency updates
│   └── pull_request_template.md
├── src/
│   └── forecastforge/         # Installable Python package (src-layout)
│       ├── config/            # Settings loading & validation
│       ├── core/              # Shared domain types & interfaces
│       ├── common/            # Cross-cutting helpers (placeholder)
│       ├── utils/             # General-purpose utilities (placeholder)
│       ├── data/              # Data ingestion & access layer
│       ├── features/          # Leakage-safe feature engineering
│       ├── models/            # Forecaster interface, baselines, optional models
│       ├── evaluation/        # Metrics, walk-forward backtester, benchmark
│       ├── tracking/          # Digest-pinned run store (ADR 0004)
│       ├── registry/          # Model registry: pointers into the run store (ADR 0005)
│       ├── serving/           # Stateless HTTP serving API (FastAPI)
│       ├── monitoring/        # Drift & performance batch monitoring
│       ├── pipelines/         # Seed-to-backtest orchestration
│       ├── cli/               # Console-script entry point
│       └── schemas/           # Shared data/config schemas
├── tests/                     # Automated test suite (pytest)
├── docs/                      # Project documentation (also hosted on GitHub Pages)
│   ├── architecture.md
│   ├── development.md
│   ├── data-pipeline.md
│   ├── feature-engineering.md
│   ├── model-comparison.md
│   ├── serving.md
│   ├── monitoring.md
│   ├── api/                   # Generated API reference (mkdocstrings)
│   └── adr/                   # Architectural Decision Records
├── pipelines/                 # Deployment-side batch jobs (the ADR 0003 monitoring report)
├── notebooks/                 # Exploratory notebooks (not for production code)
├── docker/                    # Container build contexts
│   ├── Dockerfile             # CLI image: run the demos without installing anything
│   └── app/
│       └── Dockerfile         # Serving API image (ADR 0002): uvicorn on :8000
├── scripts/                   # Developer & operational scripts
│   ├── bootstrap.sh           # Local setup (POSIX)
│   └── bootstrap.ps1          # Local setup (Windows/PowerShell)
├── configs/                   # Application & logging configuration
│   ├── settings.toml          # Base settings
│   ├── development.toml       # Development overrides
│   ├── testing.toml           # Testing overrides
│   ├── production.toml        # Production overrides
│   └── logging.yaml           # Logging configuration
├── data/                      # Local data workspace (git-ignored contents)
│   ├── raw/                   # Immutable, original data
│   ├── interim/               # Intermediate, partially processed data
│   ├── processed/             # Final, model-ready datasets
│   └── external/              # Data sourced from third parties
├── models/                    # Serialized model artifacts (git-ignored)
├── mlruns/                    # Experiment tracking store (git-ignored)
├── mlregistry/                # Model registry records (git-ignored)
├── pyproject.toml             # Packaging, dependency, and tool configuration
├── mkdocs.yml                 # Documentation site configuration (Material)
├── Makefile                   # Common developer workflows
├── docker-compose.yml         # CLI run-once service + the serving API service
├── .pre-commit-config.yaml    # Pre-commit hook configuration
├── CONTRIBUTING.md            # Contribution guide
├── CODE_OF_CONDUCT.md         # Contributor Covenant v2.1
├── SECURITY.md                # Vulnerability reporting process
├── CHANGELOG.md               # Keep a Changelog-formatted history
├── CITATION.cff               # Citation metadata (GitHub "Cite this repository")
└── VERSION                    # Current project version
```


## Current Status

This repository is in the **deployment and release phase**: the pipeline,
the evaluation stack, the serving API, and the monitoring batch machinery
are implemented, tested, containerized, and published to PyPI on every
`v*` tag. What exists today:

- A `src`-layout Python package (`forecastforge`) with its full planned
  subpackage structure. The `core`, `schemas`, `data`, `features`, `models`,
  `evaluation`, `serving`, `monitoring`, `pipelines`, and `cli` subpackages
  and `tracking` are implemented.
- **Core exception hierarchy** (`forecastforge.core.errors`) and a
  **validated ``TimeSeries`` container** (`forecastforge.schemas`) with
  strict structural validation (sorted ``DatetimeIndex``, numeric/finite
  columns, optional gap detection).
- **Data ingestion layer** (`forecastforge.data`):
  * ``DataSource`` protocol + ``BaseDataSource`` for load → slice →
    validate → wrap.
  * Deterministic, fully-seeded **synthetic OHLCV generator**
    (`SyntheticSource`) used as the default offline dataset.
  * Optional **Yahoo Finance connector** (`YFinanceSource`) installed
    via the ``[data]`` extra, lazily imported and cached to Parquet.
  * CSV and Parquet **file loaders** that preserve a ``DatetimeIndex``.
- **Feature engineering framework** (`forecastforge.features`):
  * ``FeatureSet``, a container that keeps the strict index and target
    guarantees of ``TimeSeries`` while allowing NaN in generated columns,
    and reports the warm-up period as an explicit row count.
  * ``Transform`` base class with a checked contract: a transform declares
    the columns it produces and ``apply`` verifies them on every call.
  * Seven causal transforms: lags, rolling statistics, simple and log
    returns, annualised volatility, RSI, MACD, and calendar features with
    cyclic sine/cosine encodings.
  * ``FeaturePipeline`` for ordered composition, where later steps consume
    columns created by earlier ones.
  * A leakage test suite that truncates and perturbs the future for every
    transform, and is itself tested against three deliberately leaky
    implementations.
- **Forecasting models** (`forecastforge.models`):
  * ``Forecaster``, a fit/predict interface with the horizon fixed at
    construction, input validation and the fitted-before-predict guard
    implemented once in the base class.
  * Four dependency-free baselines: naive, seasonal naive, moving average,
    and drift.
  * Optional ``ETSForecaster``, ``ARIMAForecaster`` (statsmodels), and
    ``LightGBMForecaster`` (LightGBM) behind the ``[models]`` extra. They
    import cleanly without their dependency and raise a message naming the
    extra when constructed.
- **Evaluation** (`forecastforge.evaluation`):
  * MAE, RMSE, sMAPE, MASE, directional accuracy, and interval coverage, each
    a pure function tested against a hand-computed value.
  * ``WalkForwardBacktester`` with expanding and rolling windows, step size,
    and a gap embargo, returning a tidy frame of one row per
    ``(fold, horizon, model)``.
  * Leakage tests for the backtester itself: a structural audit, perturbation
    and truncation checks, and two negative controls that would catch a
    harness that could be fooled.
  * A reproducible benchmark (``make benchmark``) over five 2000-day synthetic
    paths that writes a markdown table and a figure to ``docs/assets/``.
- A modern `pyproject.toml`-based build (Hatchling) targeting Python
  3.12+.
- Linting and formatting via [Ruff](https://github.com/astral-sh/ruff);
  static type checking via [MyPy](https://mypy-lang.org/) in strict
  mode.
- A test harness via [pytest](https://docs.pytest.org/) with coverage
  reporting configured and enforced at an 85% floor.
- Continuous integration (`.github/workflows/ci.yml`) running Ruff,
  MyPy, and pytest on Python 3.12 and 3.13, a second job that installs the
  `[models]` extra so the optional-model tests really run, then building the
  wheel and importing it in a clean virtual environment, on every push and
  pull request.
- A security workflow (`.github/workflows/security.yml`) running CodeQL on
  every push and pull request plus a weekly `pip-audit` pass over the
  installed dependency set.
- A documentation site (Material for MkDocs) built in strict mode and
  published to [GitHub Pages](https://abolfazlrwm.github.io/forecastforge/)
  on every push to main, with a per-module API reference generated from the
  docstrings.
- A release chain that builds the sdist and wheel on a `v*` tag push,
  verifies them in a clean environment, attaches them (with SHA256 checksums)
  to the GitHub release with notes extracted from the changelog, and publishes
  the package to PyPI when the release goes out (see [docs/publishing.md](docs/publishing.md)).
- A CLI Docker image and a serving API image (`.github/workflows/ci.yml`
  builds and smoke-tests both, the latter over real HTTP) so the demos
  run without installing anything and the API boots without writing a
  Dockerfile.
- Pre-commit hooks, Dependabot, YAML issue forms, a pull request
  template, and community health files (`CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`).
- Environment-specific configuration overlays
  (`configs/development.toml`, `configs/testing.toml`,
  `configs/production.toml`).
- Bootstrap scripts (`scripts/bootstrap.sh`, `scripts/bootstrap.ps1`)
  automating local environment setup.

What does **not** exist yet (by design):

- TLS termination, rate limiting, and horizontal-scaling plumbing for the
  serving API — deployment infrastructure that stays outside the library
  and outside the images.

## What works today

The pipeline runs end to end on offline data: generate a series, engineer
features, fit a model, backtest it, forecast ahead, and score it. All of it
is **real, tested, and runnable**. The fastest way to see it is one command
from a checkout (artifacts land in the git-ignored `data/demo/`):

```bash
make demo
```

The same flow, without installing anything, through the CLI image:

```bash
docker build -t forecastforge .
docker run --rm forecastforge pipeline --seed 3 --length 600 --initial-train 252 --models naive,drift
```

And the serving API, without installing anything, through its own image:

```bash
docker build --file docker/app/Dockerfile --tag forecastforge-serving .
docker run --rm -p 8000:8000 forecastforge-serving
curl -s http://localhost:8000/v1/health
curl -s -X POST http://localhost:8000/v1/forecast -H 'Content-Type: application/json' \
    -d '{"series": [{"timestamp": "2026-12-01T00:00:00Z", "close": 100}, \
                     {"timestamp": "2026-12-02T00:00:00Z", "close": 101}], \
         "model": "naive", "horizon": 3}'
```

The first demo uses the deterministic synthetic generator (`SyntheticSource`)
to produce a ~2-year daily OHLCV series for a ticker, validates it through the
`TimeSeries` container, and plots it with the optional `[viz]` extra.

Run it yourself (after installing the optional visualization dependency):

```bash
pip install -e ".[viz]"
python examples/01_synthetic_data.py
```

The script validates the generated frame into a `TimeSeries` and writes its
plot to `docs/assets/synthetic_spy_demo.png`:

![Synthetic asset (SPY-like) - 504 days of deterministically generated daily OHLCV with regime shading](docs/assets/synthetic_spy_demo.png)

This demo exercises **only** the capabilities implemented so far:

- **Data generation**: a fully-seeded, reproducible synthetic OHLCV source.
- **Validation**: every generated frame is parsed into a validated `TimeSeries`
  (sorted `DatetimeIndex`, finite numeric columns).
- **Loading**: the same `TimeSeries` round-trips through the CSV and Parquet
  file loaders without loss of structure.

### Feature engineering

The second demo runs a `FeaturePipeline` over that same series. Each transform
is causal (the value at any row is computed only from rows at or before it),
and the pipeline reports how many leading rows are still warming up:

```bash
python examples/02_features.py
```

```text
Feature columns: 13
Warm-up rows  : 33 of 504
Usable rows   : 471 (93% of the series)
Complete      : True
```

The figure below is produced by that command. The shaded band is the warm-up
region: 33 rows where MACD's two smoothing stages have not yet accumulated
enough history, so no model may use them.

![Leakage-safe features on the synthetic series: price with a 20-day rolling mean, RSI(14), MACD with signal and histogram, and annualised 20-day volatility](docs/assets/feature_overview.png)

What this demo demonstrates:

- **Lags, rolling statistics, returns, volatility, RSI, MACD, and calendar
  features**: thirteen columns, all causal.
- **Explicit warm-up**: `FeatureSet.warmup` counts the unusable prefix
  instead of hiding it behind a fill or a silent row drop.
- **Verified leakage safety**: a dedicated test suite truncates and perturbs
  the future for every transform and asserts the past never changes.

### Forecasting and backtesting

Models implement one interface, fit on a history and predict the next
`horizon` values, and the walk-forward backtester hands each fold only the
rows at or before its cutoff:

```python
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation import BacktestConfig, WalkForwardBacktester
from forecastforge.models import Drift, Naive

series = SyntheticSource(config=SyntheticConfig(seed=3, length=600)).fetch(symbol="SPY")
result = WalkForwardBacktester(BacktestConfig(initial_train=252, horizon=1)).run(
    series.target_series, {"naive": Naive(), "drift": Drift(window=20)}
)
print(result.summary())
```

The third demo backtests the four dependency-free baselines over the same
series used by the other examples, fifty expanding folds with a five-row
horizon and a one-row embargo, and prints the metrics table plus the fold
layout:

```bash
python examples/03_backtesting.py
```

![Fold layout of the walk-forward backtest and the MASE of each baseline against naive parity](docs/assets/backtest_overview.png)

`make benchmark` compares every installed model over five deterministic
2000-day paths and writes [`docs/assets/benchmark_results.md`](docs/assets/benchmark_results.md)
and the figure below:

![Mean and per-fold MASE for each model across five synthetic paths](docs/assets/benchmark_mase.png)

Prefer to *see* a backtest run before installing anything? The
[interactive demo](https://abolfazlrwm.github.io/forecastforge/demo/) embeds a
real, seed-pinned walk-forward backtest into the documentation site: switch
models, scrub through folds, and watch how error grows with the horizon — all
client-side, no network, no external JavaScript. The animated walkthrough in
"See it in one command" above is captured by
[`scripts/demo_screencast.py`](scripts/demo_screencast.py) driving the page's
own controls in a headless browser — the same clicks a visitor makes.

**The measured result is that no model beats the naive forecast.** ARIMA scores
a mean MASE of 1.087 against naive's 1.088, a 0.001 difference on a 0.141
seed-to-seed spread, which is a tie, not a win. ETS and drift land within
noise, the moving average is three times worse, and LightGBM is worse still.
On a near-random-walk price path there is no exploitable structure to find, and
this repository says so rather than tuning until the table looks better. The
full table and the rules behind it are in
[docs/model-comparison.md](docs/model-comparison.md).

The same methodology runs on real prices:
`make market-benchmark` fetches daily closes through the optional Yahoo
Finance connector (`pip install 'forecastforge[data]'`) and benchmarks the
identical model set on SPY, QQQ, and GLD — 2,996 closes each, pinned by a
SHA-256 of the exact data in
[docs/assets/market_benchmark_results.md](docs/assets/market_benchmark_results.md).
On real prices, too, no model beats the naive forecast, and the report says
so rather than tuning until it doesn't.

How fast all of this runs on those real closes is measured too:
`make performance-market` repeats the scaling measurements — pipeline
throughput, backtest cost per fold, per-model fit+predict latency — over
SPY, QQQ, and GLD with the frames pinned by SHA-256, and writes
[docs/assets/market_performance.md](docs/assets/market_performance.md).

What this demonstrates:

- **A contract that cannot be quietly broken**: validation, the
  fitted-before-predict guard, and the output-length check live in the base
  class.
- **Leakage tests for the harness, not just the models**: the backtester is
  audited structurally, perturbed, truncated, and then tested against two
  deliberately cheating models to prove the audit would catch them.
- **Honest reporting**: the benchmark states its tolerance for calling
  something a win, and reports a tie as a tie.

### Prediction intervals

The model contract has always reserved `predict_interval`; in 0.16.0 the
promise is kept, without a Gaussian assumption anywhere: any forecaster can
be wrapped into an interval-emitting model whose bounds are calibrated on
the walk-forward backtester's own residuals — split conformal, per horizon
step, with the finite-sample-corrected quantile:

```python
from forecastforge.models import ConformalForecaster, SeasonalNaive

model = ConformalForecaster(SeasonalNaive(season=7, horizon=7), initial_train=120, step=10)
model.fit(series.target_series)
lower, upper = model.predict_interval(0.9)
model.calibrator.diagnose()
# {'level': 0.9, 'alpha': 0.1, 'n_scores': 48, 'quantile_index': 45,
#  'calibration_coverage': 0.9375, 'degraded': False}
```

The coverage guarantee is distribution-free and finite-sample, with the
honest limit stated up front: it assumes exchangeable residuals, and
autocorrelated series bend that — measured on the acceptance fixture,
split conformal covers about 0.83 of 143 fresh origins against a nominal
0.90. Since 0.18.0 there is a fix inside the same interface: `block=b`
calibrates on complete blocks of consecutive folds scored by their maximum
residual, which measures about 0.91 on the same origins at roughly 23%
wider bands. A level the sample cannot guarantee (the ceiling is
`n/(n+1)` — `m/(m+1)` for blocks) raises by default rather than publish a
false number. Since 0.17.0 the fitted
wrapper also serializes — pinned, registered, and served like any baseline,
with a registered conformal model answering its intervals over the
registry-backed API, the coverage level and calibration coverage quoted in
the response. Since 0.19.0 the bands are scored, not just trusted: the
proper scoring rules - pinball loss, the interval/Winkler score, CRPS from
a quantile grid - and a two-tail coverage breakdown ship in
`forecastforge.evaluation.scoring`, so a sharper well-calibrated band wins
under a rule that cannot be gamed by width. The math, the caveats, the
scoring walkthrough, and the acceptance-tested coverage walkthrough are in
[docs/intervals.md](docs/intervals.md); the design decisions are
[ADR 0008](docs/adr/0008-conformalize-with-walk-forward-residuals.md) and
[ADR 0009](docs/adr/0009-conformalize-dependent-residuals-with-blocks.md).

### Command line

The same stages run from a terminal through the `forecastforge` console
script that ships with the package. Every command works offline; data and
validation failures exit non-zero with an `error:` line, which makes them
scriptable:

```bash
forecastforge generate --symbol SPY --seed 2024 --length 504 --output data/raw/spy.csv
forecastforge validate data/raw/spy.csv
forecastforge features data/raw/spy.csv
forecastforge backtest data/raw/spy.csv --horizon 5 --initial-train 252 --step 5 --gap 1
forecastforge compare data/raw/spy.csv --horizon 5 --initial-train 252 --step 5 --gap 1
forecastforge forecast data/raw/spy.csv --horizon 5 --models naive,drift --output data/processed/spy_forecast.csv
forecastforge pipeline --seed 3 --length 600 --initial-train 252 --models naive,drift
```

`compare` ranks the baselines against the same folds by a chosen metric
(`--metric`, default `mase`) and shows how each model's error grows with
the horizon step. `forecast` fits the chosen baselines on the file's full
history and writes the steps ahead; a file with an irregular timestamp
cadence is rejected rather than forecast against invented dates.

The full option reference lives in [docs/cli.md](docs/cli.md) and on the
[documentation site](https://abolfazlrwm.github.io/forecastforge/cli/).

The repository's public-facing surfaces — this README, the documentation
site, the interactive demo, and the release engineering — are the phase 9
showcase; the serving layer, its containers, the monitoring schedule, the
model registry, registry-backed serving, and webhook alert delivery shipped
in v0.8.0–v0.12.0.

## Serving forecasts over HTTP

The pipeline above is also available as a **stateless HTTP API** (ADR 0002).
Every forecast request carries the history it should be computed from; the
server validates it with the same `TimeSeries` contract the CLI enforces,
fits the requested model per request, and returns the forecast. No fitted
state is ever stored, so a response is always reproducible from the payload
that produced it:

```bash
pip install "forecastforge[serving]"
uvicorn forecastforge.serving.app:app
```

```bash
curl -X POST http://127.0.0.1:8000/v1/forecast -H 'Content-Type: application/json' -d '{
  "series": [
    {"timestamp": "2025-11-24T00:00:00Z", "close": 452.1},
    {"timestamp": "2025-11-25T00:00:00Z", "close": 453.7},
    {"timestamp": "2025-11-26T00:00:00Z", "close": 451.2}
  ],
  "column": "close",
  "model": "drift",
  "model_params": {"window": 3},
  "horizon": 5
}'
```

The API self-documents at `/docs` (OpenAPI), exposes Prometheus-format
metrics at `/metrics` (scraped by the batch monitoring design in
[ADR 0003](docs/adr/0003-monitor-via-batch-evaluation.md)), and maps the
library's own error hierarchy onto HTTP statuses — malformed history is 422,
an unknown model is 404, a model whose extra is not installed is 503. Each
model accepts only the `model_params` that `GET /v1/models` lists for it,
within the published bounds, and request bodies are capped before parsing
(`FORECASTFORGE_SERVING_MAX_BODY_BYTES`). The
[monitoring docs](docs/monitoring.md) show the scheduled drift and
degradation jobs that sit on top.

## Citing ForecastForge

If ForecastForge contributes to work you publish, please cite it. The
repository carries [CITATION.cff](CITATION.cff), so GitHub renders a
"Cite this repository" button with the versioned metadata, and Zenodo or
other archivers can consume the same file.

## Development Workflow

```bash
# Clone the repository
git clone https://github.com/Abolfazlrwm/forecastforge.git
cd forecastforge

# One-shot environment setup: creates a venv, installs the package and
# dev dependencies, installs the pre-commit hook, and copies .env.example
# to .env if it doesn't already exist.
./scripts/bootstrap.sh        # macOS / Linux
# or
./scripts/bootstrap.ps1       # Windows / PowerShell

# Activate the environment in new shells
source .venv/bin/activate     # macOS / Linux
# or
. .venv/Scripts/Activate.ps1  # Windows / PowerShell
```

Day-to-day commands, all defined in the [Makefile](Makefile):

| Command | Purpose |
|---|---|
| `make install` | Editable-install the package with dev + docs dependencies, install pre-commit hook |
| `make lint` | Run Ruff lint checks |
| `make format` | Auto-format code with Ruff |
| `make typecheck` | Run MyPy in strict mode |
| `make test` | Run the pytest suite with coverage |
| `make demo` | Run the end-to-end offline demo through the CLI (writes `data/demo/`) |
| `make benchmark` | Run the offline model benchmark and refresh `docs/assets/` (needs `[models,viz]`) |
| `make performance` | Run the scaling measurements and refresh `docs/performance.md` (needs `[viz]`) |
| `make performance-market` | Run the scaling measurements over real market closes (needs `[data,models,viz]` and network) |
| `make demo-data` | Regenerate the interactive demo snapshot and page (`docs/demo.md`) |
| `make docs-build` | Build the documentation site into `site/` (needs `[docs]`) |
| `make docs-serve` | Serve the documentation site locally at 127.0.0.1:8000 |
| `make run-precommit` | Run all pre-commit hooks against the whole repo |
| `make clean` | Remove caches, build artifacts, and coverage output |

All `make` targets auto-detect the project virtualenv (`.venv/Scripts/python.exe`
on Windows, `.venv/bin/python` elsewhere) and fall back to `python` otherwise;
override the interpreter for every target with `PYTHON=...`. `make benchmark-fast`
and `make performance-fast` run reduced versions of their reports for CI smoke
checks.

Before opening a pull request, run:

```bash
make lint typecheck test run-precommit
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full contribution
workflow, including branching strategy, commit conventions, and the
pull request checklist, and [docs/development.md](docs/development.md)
for the extended development guide.

## Roadmap Summary

| Phase | Scope | Status |
|-------|-------|--------|
| 0 | Repository health: tooling, CI, packaging, docs, OSS hygiene | ✅ Completed |
| 1 | Data layer: schemas, validation, DataSource protocol, synthetic generator, file loaders, optional YFinance connector | ✅ Completed |
| 2 | Feature engineering framework: `FeatureSet`, causal transforms, pipeline, leakage tests | ✅ Completed |
| 3 | Models + evaluation framework: `Forecaster` interface, baselines, optional ETS/ARIMA/LightGBM, metrics, walk-forward backtester, benchmark | ✅ Completed |
| 4 | CLI / pipeline orchestration: `forecastforge` console script, seed-to-backtest `pipelines` module | ✅ Completed |
| 5 | Experiment tracking (digest-pinned run store + model registry, ADRs 0004 + 0005) | ✅ Completed |
| 6 | Serving layer / inference API (stateless HTTP, per ADR 0002) | ✅ Completed |
| 7 | Containerized deployment (CLI + serving images, compose, CI socket smoke, per ADR 0002) | ✅ Completed |
| 8 | Observability: batch drift/performance monitoring with pinned reports (per ADR 0003); alerting thresholds shipped | ✅ Completed |
| 9 | Showcase, documentation, and community onboarding: quickstart hero with pinned output, social preview card, discussions, templates, docs site | ✅ Completed |

This roadmap will evolve; significant architectural choices will be
captured as ADRs under [`docs/adr/`](docs/adr/) as they are made.
**All nine phases are completed — phase 9 closed with the showcase hero,
the social preview card, and the repository metadata refresh in v0.15.0.**

## Contributing

ForecastForge is intended to be maintained by multiple contributors.
Please read [CONTRIBUTING.md](CONTRIBUTING.md) for the branching
strategy, commit message convention (Conventional Commits), pull
request checklist, and coding standards, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) (Contributor Covenant v2.1)
for community expectations. Security issues should be reported per
[SECURITY.md](SECURITY.md) rather than filed as public issues.

## Support and Community

- **Questions and ideas:** open a thread in
  [GitHub Discussions](https://github.com/Abolfazlrwm/forecastforge/discussions).
- **Bugs and feature requests:** use the issue templates under
  [Issues](https://github.com/Abolfazlrwm/forecastforge/issues).
- **Security vulnerabilities:** follow the private reporting process in
  [SECURITY.md](SECURITY.md); please do not open a public issue.
- **Releases and distribution:** tagged releases are listed under
  [Releases](https://github.com/Abolfazlrwm/forecastforge/releases), and the
  publishing process is documented in [docs/publishing.md](docs/publishing.md).

There is no maintainer-funded support channel; response times are best-effort
and depend on volunteer capacity.

## License

ForecastForge is licensed under the [MIT License](LICENSE).
