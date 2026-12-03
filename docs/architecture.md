# Architecture

## Purpose

ForecastForge's system architecture: the major components, their
responsibilities, and how they interact, from data ingestion through to
model serving and monitoring.

## Current Status

**Implemented across all stages.** The data, feature, model, evaluation,
serving, monitoring, tracking, and registry stages are built and tested;
phase 5 is closed, and the two boundary extensions are too — registry-backed
serving (ADR 0006) and webhook alert delivery (ADR 0007) ship with 0.12.0.

| Stage | Package | Status |
|---|---|---|
| Configuration | `config` | Implemented |
| Core types and errors | `core` | Implemented |
| Data contracts | `schemas` | Implemented |
| Ingestion | `data` | Implemented |
| Feature engineering | `features` | Implemented |
| Models | `models` | Implemented |
| Evaluation | `evaluation` | Implemented |
| Tracking | `tracking` | Implemented (ADR 0004) |
| Model registry | `registry` | Implemented (ADR 0005) |
| Serving | `serving` | Implemented (ADR 0002) |
| Monitoring | `monitoring` | Implemented (ADR 0003) |
| Orchestration | `pipelines` | Implemented |
| Command line | `cli` | Implemented |

The root [README](https://github.com/Abolfazlrwm/forecastforge/blob/main/README.md) carries the target-architecture diagram, with
the implemented stages marked. The ADRs record the design decisions each
implemented stage was built on.

## Component boundaries

- **`config`** owns settings resolution and is the only place environment
  variables are read. Nothing else parses the environment.
- **`core`** holds the exception hierarchy. Every error the package raises
  deliberately derives from `ForecastForgeError`, so callers can catch
  library failures without also catching unrelated built-ins.
- **`schemas`** owns the data contract. Validation happens once, at the
  boundary, and is never re-derived downstream.
- **`data`** turns a symbol and a window into a validated `TimeSeries`.
  Sources are interchangeable behind the `DataSource` protocol.
- **`features`** turns a `TimeSeries` into a `FeatureSet`: the same timeline
  and target plus derived columns, which may contain NaN during warm-up.
  Transforms are causal and stateless; causality is verified by tests, not
  assumed.
- **`models`** turns a history into `horizon` future values behind the
  `Forecaster` interface. The base class owns validation, the
  fitted-before-predict guard, and the output-length check; subclasses write
  only `_fit` and `_predict`. Optional models resolve their dependency through
  `config._optional` and never make it a hard requirement of the package.
- **`evaluation`** owns the scoring boundary. It never sees more of the series
  than a fold is allowed to see, and the same guarantee is asserted by tests
  that perturb the future, truncate it, and hand the harness two deliberately
  cheating models. Metrics are pure functions of arrays so any reported number
  can be recomputed by hand.
- **`pipelines`** composes implemented stages into one reproducible call. The
  current pipeline is deliberately narrow: a synthetic series generated from a
  seed, backtested by the walk-forward harness. Wider composition (features,
  optional models) lands with the phases that own those integrations.
- **`cli`** is a thin dispatcher over the subpackages: it parses arguments,
  maps file suffixes to loaders, and reports failures as `error:` lines with
  non-zero exit codes. It contains no data logic of its own.

## Planned Contents

- **System context diagram**: ForecastForge's boundaries and its external
  dependencies (data sources, tracking backends, consumers of forecasts).
- **Data flow**: how data moves from raw sources through interim and
  processed stages into features, and from trained models into served
  predictions.
- **Pipeline orchestration model**: how pipeline stages are composed,
  scheduled, and retried, and what orchestration tooling (if any) is
  adopted, with the decision recorded as an ADR.
- **Deployment topology**: how components map onto the containers defined
  under `docker/` once those are implemented.
- **Cross-cutting concerns**: logging, error handling, and versioning
  conventions used across components.

See [docs/adr/](https://github.com/Abolfazlrwm/forecastforge/blob/main/docs/adr/) for the architectural decisions already made.
