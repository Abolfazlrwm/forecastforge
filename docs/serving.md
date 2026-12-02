# Serving

!!! info "Status"

    **Implemented.** The stateless HTTP API ships in
    `src/forecastforge/serving/` per
    [ADR 0002](adr/0002-serve-through-stateless-http.md), behind the
    `serving` extra. The `docker/app/` container context is reserved for
    phase 7.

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
- **Container**: the reserved `docker/app/` context builds an
  unprivileged image on the existing pattern; the compose service lands
  with phase 7.
- **Observability**: access logs carry request-scoped correlation IDs
  (`X-Request-ID` in/out, wired into `configs/logging.yaml`), and the
  Prometheus-format `/metrics` endpoint is consumed by the monitoring
  design in [ADR 0003](adr/0003-monitor-via-batch-evaluation.md).

## Rollout status

1. ✅ The API surface above ships in `src/forecastforge/serving/`, with
   network-free `TestClient` contract tests in `tests/serving/`.
2. ⏳ The image build and an end-to-end API smoke gate on the CI push
   path land with the phase 7 container work.
3. ⏳ The compose service and the monitoring rollout wiring are phase 7
   and phase 8 deployment work ([ADR 0003](adr/0003-monitor-via-batch-evaluation.md)).
