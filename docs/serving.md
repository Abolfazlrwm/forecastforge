# Serving

!!! info "Status"

    **Designed — not yet implemented.** The architecture decision is
    recorded in [ADR 0002](adr/0002-serve-through-stateless-http.md);
    this page is the implementation plan that ADR commits the serving
    layer to. `src/forecastforge/serving/` and the `docker/app/`
    context are reserved for it.

## What will be built

A stateless HTTP API (REST, JSON) served by FastAPI and uvicorn behind
the `serving` extra:

```bash
pip install "forecastforge[serving]"
uvicorn forecastforge.serving.app:app
```

Every forecast request carries the history it should be computed from;
the server fits the requested model per request and returns the
forecast. No fitted state is ever stored, so a response is always
reproducible from the request that produced it.

## API sketch

| Route | Purpose |
| --- | --- |
| `POST /v1/forecast` | Validate a history payload, fit the named model, return the `horizon`-step point forecast (and intervals where the model supports them). |
| `GET /v1/models` | List the model identifiers the server can serve, with which optional extra each requires. |
| `GET /v1/health` | Liveness with package version and loaded-model inventory. |

A `POST /v1/forecast` request pins everything that determines the
answer — the history rows, the model name, the horizon, and the
feature columns when the model requires them:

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

The response repeats the provenance the request pinned — model,
horizon, the index the forecast continues from — followed by the
point forecast rows, so a client can audit the answer against its own
payload without trusting a server-side session.

## Validation and error mapping

The request boundary is the same `TimeSeries` contract the CLI
enforces: sorted `DatetimeIndex`, finite numeric values, a regular
cadence. The error mapping is mechanical:

| Failure | HTTP status |
| --- | --- |
| Structural history violations (`DataValidationError`) | 422 |
| Unknown model identifier | 404 |
| Model behind an extra the server does not have installed | 503, with the extra to install in the message |

## Operational envelope

- **Request limits**: a documented maximum history length and a
  per-model latency budget; oversize requests fail fast with 413
  rather than inflating a fit.
- **Fit cost**: baselines are trivial, ETS/ARIMA modest, LightGBM
  bounded but real; the budgets are documented per model rather than
  hidden.
- **Container**: the reserved `docker/app/` context builds an
  unprivileged image on the existing pattern; the compose service
  lands with phase 7.
- **Observability**: access logs plus a Prometheus-format
  `/metrics` endpoint, consumed by the monitoring design in
  [ADR 0003](adr/0003-monitor-via-batch-evaluation.md).

## Rollout checklist

1. Implement the API surface above in `src/forecastforge/serving/`,
   with `TestClient` tests that stay network-free.
2. Gate the image build and an end-to-end API smoke on the CI push
   path, like the CLI image today.
3. Wire the compose service (phase 7) and the metrics endpoint into
   the monitoring rollout (phase 8, ADR 0003).
