# Serving

!!! info "Status"

    **Implemented and deployable.** The stateless HTTP API ships in
    `src/forecastforge/serving/` per
    [ADR 0002](adr/0002-serve-through-stateless-http.md), behind the
    `serving` extra, with its own container (`docker/app/Dockerfile`), a
    compose service, and a CI job that exercises the real HTTP surface
    (see [Rollout status](#rollout-status)).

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
| `GET /v1/models` | List the model identifiers the server can serve, with which optional extra each requires. |
| `GET /v1/health` | Liveness with package version and the model inventory. |
| `GET /metrics` | Prometheus-format process and request metrics (pull model). |
| `/docs`, `/openapi.json` | The self-describing schema the FastAPI/pydantic layer produces. |
| JSONL request log (opt-in) | With `FORECASTFORGE_SERVING_REQUEST_LOG=<path>` set, every served forecast is appended to that file — the data plumbing the monitoring served mode reads. |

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
  "model": "seasonal_naive",
  "model_params": {"season": 5},
  "horizon": 5
}
```

The response repeats the provenance the request pinned — model, horizon,
the index the forecast continues from, the history digest — followed by
the point forecast rows, so a client can audit the answer against its own
payload without trusting a server-side session.

Models are constructed through the shared model catalog
(`forecastforge.models.registry.model_catalog`) — the same catalog the
benchmarks and the monitoring jobs build models from, so the API serves
exactly the models the library evaluates.

## Validation and error mapping

The request boundary is the same `TimeSeries` contract the CLI
enforces: sorted `DatetimeIndex`, finite numeric values, a regular
cadence. The error mapping is mechanical:

| Failure | HTTP status |
| --- | --- |
| Structural history violations (`DataValidationError`) | 422 |
| Unknown model identifier | 404 |
| Model behind an extra the server does not have installed (`MissingOptionalDependencyError`) | 503, with the extra to install in the message |
| History longer than the documented maximum | 413, before any fit runs |

## Operational envelope

- **Request limits**: the maximum history length defaults to 100,000 rows
  and the maximum horizon to 128; both are environment-overridable
  (`FORECASTFORGE_SERVING_MAX_HISTORY_ROWS`,
  `FORECASTFORGE_SERVING_MAX_HORIZON`). Oversize requests fail fast with
  413 rather than inflating a fit.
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
   forecast, and checks the 404 mapping over a socket.
3. ✅ The compose `serving` service (`docker-compose.yml`) exposes the
   API on `localhost:8000` with no volumes and no stored state.
4. ⏳ Horizontal scaling and a persistent-transport hardening (TLS,
   rate limits) belong to a real deployment; the stateless contract
   keeps them orthogonal to this code.
