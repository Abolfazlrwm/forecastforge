# 0002. Serve forecasts through a stateless HTTP API with fit-per-request semantics

## Status

Accepted (roadmap phase 6; implemented in v0.8.0 — see
`src/forecastforge/serving/` and [docs/serving.md](../serving.md))

## Context

The library's offline evaluation scope is complete, and the roadmap
names a serving layer as phase 6. A serving design has to answer three
questions before any code is written: what transports the forecasts,
how a served forecast relates to a fitted model, and how the serving
layer preserves the properties the library is built around —
leakage safety, determinism where possible, and auditability.

The `Forecaster` contract constrains the answer. A forecaster fixes its
horizon at construction, fits on a full history
(`fit(series, features=None) -> Self`), and predicts with no input at
all (`predict()` returns the next `horizon` steps after the training
origin). There is no incremental "absorb one new observation" path: a
forecaster that has seen data through yesterday can only forecast from
yesterday. Any serving design must therefore either refit on a fresh
history per request or serve forecasts pinned to a fixed training
snapshot.

Three approaches were considered:

1. **Stateless fit-per-request HTTP API.** The client sends the
   history; the server validates it against the `TimeSeries`
   contract, constructs the requested forecaster, fits, and returns
   the forecast. No fitted state is ever stored.
2. **Fitted-artifact serving.** A training job serializes fitted
   forecaster objects (pickle/joblib across optionally-installed
   dependencies); the API loads artifacts and serves their pinned
   forecasts. This depends on a model registry with versioning,
   staleness policy, and rollback — roadmap phase 5, which does not
   exist yet.
3. **gRPC service.** A typed binary contract with generated stubs.
   Heavier toolchain (protoc, codegen, non-HTTP debugging), and no
   consumer demand at this stage.

## Decision

Serving will be a **stateless HTTP API (REST, JSON) implemented with
FastAPI and uvicorn behind a `serving` extra
(`forecastforge[serving]`)**, and the primary serving semantics will
be **fit-per-request**: every `POST /v1/forecast` carries the full
history, the server validates it with the same code path the CLI uses,
fits the requested model, and returns the forecast.

The design is recorded now, before implementation, because it fixes
the contracts the planned phases build on:

- The artifact/registry layer (phase 5) can be designed against a
  stable serving surface instead of the reverse; a published-artifact
  endpoint (`GET`-style serving of a registry snapshot) can be added
  later as a second route without breaking the first.
- The Docker deployment (phase 7) targets a documented API rather
  than an implementation detail.
- The monitoring design (phase 8, ADR 0003) consumes this API's
  health and metric endpoints.

FastAPI is chosen for the transport because it produces a
self-describing OpenAPI schema from pydantic models (the API stays
documented without hand-maintained reference pages), because its
validation errors map cleanly onto the library's `DataValidationError`
contract, and because uvicorn is a battle-tested ASGI server that
runs unprivileged in the existing container pattern.

## Consequences

**Positive:**

- No staleness, no version skew, no artifact store: a forecast is
  always computed from the exact history the client supplied, which
  keeps the audit story intact end to end — the numbers a client
  receives are reproducible from the payload it sent.
- The whole existing validation and error hierarchy
  (`forecastforge.core.errors`) is reused as the API boundary;
  malformed input fails with the same messages the CLI produces.
- No new heavyweight dependency for the core package: fastapi and
  uvicorn live behind an optional extra, exactly like the `[models]`
  and `[data]` extras.
- Fit-per-request matches how the CLI already works, so the serving
  layer adds an interface, not a second evaluation semantics.

**Negative / trade-offs:**

- Requests carry the full history: payload size grows with the
  training window, and clients that forecast frequently re-send
  unchanged data. Mitigations are documented request limits (a
  maximum history length) and response compression; a batch interface
  already exists for the file-shaped case.
- Every request pays the fit cost. For the baselines this is trivial;
  for ETS/ARIMA it is modest; for LightGBM it is bounded but real.
  Latency budgets per model are documented, and an asynchronous
  queueing mode remains future work if a workload outgrows it.
- The registry-shaped serving (fitted artifacts, versioned models)
  is deferred, not abandoned; it returns as a second route once
  phase 5 exists.

**Implemented (v0.8.0).** `src/forecastforge/serving/` carries the API —
`app.py` (routes, middleware, error handlers), `schemas.py` (the pydantic
request/response contracts), model resolution through the shared model
catalog (`forecastforge.models.registry`), `metrics.py` (the Prometheus
text-format registry), `correlation.py` (request-scoped IDs), and
`settings.py` (the documented request limits). The `docker/app/` context
remains reserved for phase 7; `docs/serving.md` documents the shipped
surface against this decision.
