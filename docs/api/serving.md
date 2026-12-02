# forecastforge.serving

The stateless HTTP API (ADR 0002): every request carries the history it
should be computed from, the server validates it with the same
`TimeSeries` contract the CLI enforces, fits the requested model from the
shared catalog, and returns the forecast. No fitted state is ever stored.

Importing this package is dependency-free; building the application is
where the `serving` extra (fastapi, uvicorn) is required. Run the server
with `uvicorn forecastforge.serving.app:app` — see [docs/serving.md](../serving.md)
for the API surface, the error mapping, and the operational envelope.

::: forecastforge.serving.app
