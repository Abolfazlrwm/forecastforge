# Serving

!!! info "Status"

    **Implemented and deployable.** The stateless HTTP API ships in
    `src/forecastforge/serving/` per
    [ADR 0002](adr/0002-serve-through-stateless-http.md), behind the
    `serving` extra, with its own container (`docker/app/Dockerfile`), a
    compose service, and a CI job that exercises the real HTTP surface.
    Registry-backed serving — serving a registered model's pinned fitted
    state — ships per [ADR 0006](adr/0006-serve-registered-models-through-the-api.md)
    (see [Registry-backed serving](#registry-backed-serving)).

## What was built

A stateless HTTP API (REST, JSON) served by FastAPI and uvicorn:

```bash
pip install "forecastforge[serving]"
uvicorn forecastforge.serving.app:app
```

Every forecast request carries the history it should be computed from;
the server fits the requested model per request and returns the forecast.
No fitted state is ever stored, so a response is always reproducible from
the request that produced it — the response pins the exact history frame
by the same SHA-256 digest discipline the benchmarks and monitoring
reports use (`history_sha256`).

## API surface

| Route | Purpose |
| --- | --- |
| `POST /v1/forecast` | Validate a history payload, fit the named model, return the `horizon`-step point forecast (and intervals where the model supports them). |
| `GET /v1/models` | List the model identifiers the server can serve, with which optional extra each requires and the `model_params` it accepts (type and bounds). |
| `GET /v1/health` | Liveness with package version, the model inventory, and the registry state. |
| `GET /metrics` | Prometheus-format process and request metrics (pull model). |
| `GET /v1/registry` | List the registered models and their version pointers (ADR 0006; opt-in). |
| `GET /v1/registry/{name}` | One registered model's full pointer record: versions, digests, stage pointers. |
| `POST /v1/registry/{name}/forecast` | Serve a registered model's pinned fitted state after re-verifying its digest (ADR 0006; opt-in). |
| `/docs`, `/openapi.json` | The self-describing schema the FastAPI/pydantic layer produces. |
| JSONL request log (opt-in) | With `FORECASTFORGE_SERVING_REQUEST_LOG=<path>` set, every stateless forecast is appended to that file — the data plumbing the monitoring served mode reads. Registry-backed forecasts are auditable through the registry itself and stay out of the log. |

A `POST /v1/forecast` request pins everything that determines the
answer — the history rows, the model name, the horizon, and the feature
columns when the model requires them:

```json
{
  "series": [
    {"timestamp": "2026-11-28T00:00:00Z", "close": 452.1},
    {"timestamp": "2026-11-29T00:00:00Z", "close": 453.7}
  ],
  "column": "close",
  "model": "drift",
  "model_params": {"window": 2},
  "horizon": 5
}
```

The response repeats the provenance the request pinned — model, horizon,
the index the forecast continues from, the history digest — followed by
the point forecast rows, so a client can audit the answer against its own
payload without trusting a server-side session.

`model_params` pass the serving **parameter policy**
(`forecastforge.serving.params`) before any model is built. Only the
parameters a model lists in `GET /v1/models` are accepted, each with
its declared type and inside its declared bounds; anything else is
HTTP 422 naming the parameter and what is accepted:

| Model | Servable `model_params` |
| --- | --- |
| `naive` | none |
| `seasonal_naive` | `season` (integer, ≥ 1) |
| `moving_average` | `window` (integer, ≥ 1) |
| `drift` | `window` (integer ≥ 2, or `null` for the whole history) |
| `ets` | `trend`, `seasonal` (`"add"`, `"mul"`, or `null`); `seasonal_periods` (integer 2–366, or `null`) |
| `arima` | `order` `[p, d, q]` with p, q ≤ 10 and d ≤ 2; `seasonal_order` `[P, D, Q, s]` with P, Q ≤ 3, D ≤ 1, s ≤ 366 |
| `lightgbm` | `num_boost_round` (1–1000), `learning_rate` (0 < x ≤ 1), `num_leaves` (2–256), `min_data_in_leaf` (1–10,000), `random_state` |

The upper bounds sit where a value drives per-request cost beyond what
the history cap already bounds. LightGBM's `extra_params` — forwarded
verbatim to `lightgbm.train` by the library, file-path parameters
included — is deliberately not servable, and `horizon` belongs in the
request's top-level field rather than in `model_params`. Integer
parameters accept integral floats (`7.0`) but not fractions or
booleans. The policy is a serving envelope only: library callers
constructing models directly are unaffected.

Models are constructed through the shared model catalog
(`forecastforge.models.registry.model_catalog`) — the same catalog the
benchmarks and the monitoring jobs build models from, so the API serves
exactly the models the library evaluates.

## Registry-backed serving

[ADR 0006](adr/0006-serve-registered-models-through-the-api.md) closes
the boundary ADR 0005 documented: a registered model — a digest-pinned
pointer into the run store — can be served through the API. The surface
is opt-in:

```bash
FORECASTFORGE_SERVING_REGISTRY=/srv/forecastforge/mlregistry \
FORECASTFORGE_SERVING_RUN_STORE=/srv/forecastforge/mlruns \
    uvicorn forecastforge.serving.app:app
```

Without the variables the routes answer HTTP 503 naming the setting to
set; with them, `POST /v1/registry/{name}/forecast` runs a four-step
path per request: **resolve** the pointer (a version number, a stage
pointer, or the latest version) → **verify** the pointed-to artifact by
re-hashing its bytes against both the registry pin and the run record's
pin → **restore** the fitted state with
`registry.load_model` → **predict**, returning the model's own forecast
on the timeline the artifact publishes:

```json
{
  "model": "spy-drift",
  "version": 2,
  "run_id": "20261202T091500-…",
  "artifact": "model.json",
  "sha256": "<64 hex chars — the digest that was verified>",
  "stage": "production",
  "horizon": 5,
  "forecast": [
    {"timestamp": "2026-12-04T00:00:00Z", "value": 453.9}
  ],
  "intervals": null,
  "interval_level": null,
  "interval_coverage": null
}
```

A registered **conformal model** (ADR 0008) answers with the three
interval fields populated: `intervals` carries one band per horizon step,
`interval_level` the coverage level the bounds answer at, and
`interval_coverage` the calibration-set coverage `k / n` behind that
level — the exchangeability caveat made machine-readable, since the
conformal guarantee is approximate on autocorrelated series. The bands
are the pinned artifact's own: they come from the calibration scores the
digest pins, so the interval a client sees is reproducible from the
bytes the registry verifies, exactly like the point forecast.

The design keeps the trust story airtight:

- **The request carries model selection only** — no history, no
  parameter overrides. The served values are the registered artifact's
  own; overriding parameters would break the digest discipline the
  serve-time verification pins, and carrying a history would invite the
  misreading that the values are computed from it.
- **Verification runs on every serve, not on a schedule.** A `drifted`
  or `missing` verdict refuses the serve with HTTP 500 naming the
  verdict and the three digests — the release-checksum discipline
  applied per request, so an artifact can never drift between audit
  and serve.
- **Timestamps come only from what the digest pins.** The model
  serialization format (v2) carries a `timeline` block — the forecast
  origin and cadence `fit()` records. Version 1 artifacts still load,
  and serving one is refused with HTTP 503 and a "re-save and
  re-register" message; a response never guesses a cadence.
- **Metrics and health carry the surface.**
  `ff_registry_forecasts_total{model}` and
  `ff_registry_forecast_duration_seconds{model}` (resolution +
  verification + predict — the honest per-serve cost) join the scrape;
  `/v1/health` reports `"registry": {"configured": …, "models": …}`.

Register only serialization-capable models for serving: the optional
estimator-backed models (ETS, ARIMA, LightGBM) do not serialize, and a
registration pointing at one answers HTTP 503 naming the constraint.
The conformal wrapper does serialize — its fitted state is the
calibration scores, with the inner model's own record nested in the
artifact ([intervals](intervals.md#serialization-the-fitted-wrapper-as-a-registry-artifact))
— so a registered wrapper serves both the point forecast and its
intervals, but its inner model must be one of the baselines for the
record to exist at all.

The stateless surface stays point-forecast-only by design: a conformal
fit per request would run an entire walk-forward backtest inside an
HTTP handler, and calibration belongs to a pinned artifact — the
registry surface is where intervals live.

## Validation and error mapping

The request needs sorted, unique timestamps and finite numeric values.
The stateless route continues an inferred regular calendar when possible.
For two observations it uses their single elapsed interval; for an irregular
history it uses the median elapsed interval, rounded down to microsecond
precision. A single observation cannot establish a cadence and returns 422.
This fallback applies only to stateless HTTP forecasts: the CLI requires a
regular calendar, and the registry does not invent one for a fitted artifact.

The error mapping is mechanical:

| Failure | HTTP status |
| --- | --- |
| Structural history violations (`DataValidationError`) | 422 |
| `model_params` outside the parameter policy, or an estimator refusing the history during the fit | 422, naming the parameter or the estimator's reason |
| Request body larger than `FORECASTFORGE_SERVING_MAX_BODY_BYTES` | 413, before the body is parsed |
| Unknown model identifier | 404 |
| Model behind an extra the server does not have installed (`MissingOptionalDependencyError`) | 503, with the extra to install in the message |
| History longer than the documented maximum | 413, before any fit runs |
| Registry-backed serving not configured (`RegistryNotConfiguredError`) | 503, naming `FORECASTFORGE_SERVING_REGISTRY` |
| Unknown registered model, version, or stage (`RegistryResolutionError`) | 404 |
| Registered artifact failed serve-time verification (`RegistryIntegrityError`) | 500, naming the verdict and the three digests — refused, not retried |
| Verified artifact cannot back a forecast (`RegistryUnserveableError`) | 503, with the fix named (non-serializable model, or a pre-timeline artifact) |
| `version` and `stage` both set, or an unknown stage name | 422 |

## Operational envelope

- **Request limits**: the maximum history length defaults to 100,000 rows,
  the maximum horizon to 128, and the maximum request body to 32 MiB;
  all are environment-overridable
  (`FORECASTFORGE_SERVING_MAX_HISTORY_ROWS`,
  `FORECASTFORGE_SERVING_MAX_HORIZON`,
  `FORECASTFORGE_SERVING_MAX_BODY_BYTES`). The body limit is enforced
  before any JSON is decoded — from `Content-Length` when declared, on
  the streamed bytes otherwise — so an oversize payload is refused with
  413 without being buffered; the row cap then bounds the fit itself.
- **Registry-backed serving** (ADR 0006): off by default;
  `FORECASTFORGE_SERVING_REGISTRY` turns the surface on and
  `FORECASTFORGE_SERVING_RUN_STORE` points verification at a relocated
  run store. Every serve re-hashes the artifact, so the registry root
  and the run store must be readable from the server process — the
  same volumes the batch registry audits read. The restored model is
  deserialized from the very buffer that was hashed, never from a
  second read of the file, and registry names from the URL are
  validated before they touch the filesystem (an invalid name is 404).
- **Fit cost**: baselines are trivial, ETS/ARIMA modest, LightGBM bounded
  but real. The `/metrics` endpoint's `ff_forecast_duration_seconds`
  summary records the observed per-model fit+predict cost instead of
  guessing budgets.
- **Container**: the `docker/app/` context builds an unprivileged image
  on the existing CLI-image pattern: the `serving` extra, uvicorn bound
  to :8000 with one worker, and a `HEALTHCHECK` against `/v1/health`.
  The compose file defines it as the `serving` service
  (`docker compose up serving`), and CI builds and smoke-tests the image
  over real HTTP on every push.
- **Served-request recording**: opt-in and off by default — the default
  application stores nothing at all, keeping the stateless contract.
  When the log is configured, the record carries the history rows, the
  model, the params, the horizon, and the `history_sha256`, and is
  written from the very frame the digest was computed over, so a
  reconstructed frame digests identically. Recording failures raise
  rather than silently dropping the record.
- **Observability**: access logs carry request-scoped correlation IDs
  (`X-Request-ID` in/out, wired into `configs/logging.yaml`), and the
  Prometheus-format `/metrics` endpoint is consumed by the monitoring
  design in [ADR 0003](adr/0003-monitor-via-batch-evaluation.md).
  `ff_process_rss_bytes` is the current resident memory (read from
  `/proc` on Linux) and `ff_process_peak_rss_bytes` the high-water
  mark; each is omitted where the platform cannot report it.

## Security and deployment

The serving API deliberately does not implement authentication or
authorization. Every route — forecasts, registry metadata, metrics,
health, and the interactive API documentation — is unauthenticated.
Keep the process on a private network or bind it to a trusted local
interface; for any shared or internet-facing deployment, put an
authenticated gateway or reverse proxy in front of it and terminate TLS
there. Apply network access controls, request/time limits, and separate
access policies for operational routes. The body-size, history-size,
and horizon limits and the parameter policy bound what one request can
cost; they are not authentication, rate limiting, or abuse protection.

When `FORECASTFORGE_SERVING_REQUEST_LOG` is enabled, each stateless
forecast record contains the submitted history rows as well as model
parameters and provenance. Store the JSONL file with restrictive
permissions, define retention, and protect backups. The registry and run
store are filesystem trust boundaries: keep them writable only by the
deployment operator and protect model artifacts from untrusted changes.
The registry's digest checks detect artifact drift; they do not replace
filesystem access controls.

## Observed latency

`examples/05_serving_latency.py` drives the real request path — payload
parsing, `TimeSeries` validation, fit, predict, response validation —
and reports the distribution per model and history size. Re-run it on
your hardware; the shape (near-linear in history length, baselines
indistinguishable because the request path dominates at small sizes) is
the reproducible part, not the absolute values.

Measured on a 2-vCPU x86_64 Linux container, Python 3.12, 30 requests
cell after 5 warmups, horizon 5:

| history rows | model | p50 (ms) | p95 (ms) | requests/s |
| --- | --- | --- | --- | --- |
| 500 | naive | 10.3 | 10.8 | 97 |
| 500 | seasonal_naive | 10.3 | 10.7 | 97 |
| 500 | moving_average | 10.5 | 11.0 | 95 |
| 500 | drift | 10.3 | 12.1 | 89 |
| 2,000 | naive | 21.0 | 22.3 | 44 |
| 2,000 | seasonal_naive | 21.7 | 22.3 | 42 |
| 2,000 | moving_average | 21.8 | 22.5 | 42 |
| 2,000 | drift | 22.0 | 22.4 | 42 |
| 10,000 | naive | 80.7 | 137.7 | 12 |
| 10,000 | seasonal_naive | 81.6 | 140.9 | 11 |
| 10,000 | moving_average | 81.2 | 139.1 | 11 |
| 10,000 | drift | 80.6 | 136.4 | 11 |

Every request pays the full fit — that is the stateless contract, and
the p95 spread at 10,000 rows is the honest price of it. A deployment
that wants tighter tail latency should cache *payload digests*
(`history_sha256` makes that safe: same digest, same response) rather
than fitted state.

## Rollout status

1. ✅ The API surface above ships in `src/forecastforge/serving/`, with
   network-free `TestClient` contract tests in `tests/serving/`.
2. ✅ The `docker/app/` image builds, boots, and answers real HTTP: CI's
   `serving-image` job runs it, waits for `/v1/health`, posts a real
   forecast, and checks the 404 mapping over a socket. The same smoke
   registers a model into a mounted registry fixture and serves it
   through `/v1/registry/…/forecast` (ADR 0006's surface, proven over
   real HTTP, not just TestClient).
3. ✅ The compose `serving` service (`docker-compose.yml`) exposes the
   API on `localhost:8000` with no volumes and no stored state.
4. ✅ Registry-backed serving ships per ADR 0006: resolve → verify →
   restore → serve, with the serve-time digest discipline and the
   timeline-carrying v2 artifact format.
5. ⏳ Horizontal scaling and a persistent-transport hardening (TLS,
   rate limits) belong to a real deployment; the stateless contract
   keeps them orthogonal to this code.
