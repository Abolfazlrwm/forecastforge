# forecastforge.serving

The stateless HTTP API (ADR 0002): every request carries the history it
should be computed from, the server validates it with the same
`TimeSeries` contract the CLI enforces, fits the requested model from the
shared catalog, and returns the forecast. No fitted state is ever stored.

Importing this package is dependency-free; building the application is
where the `serving` extra (fastapi, uvicorn) is required. Run the server
with `uvicorn forecastforge.serving.app:app` — see [docs/serving.md](../serving.md)
for the API surface, the error mapping, and the operational envelope.

Registry-backed serving (ADR 0006): the pointer resolution, the
serve-time digest verification, and the pinned-state forecast service.

::: forecastforge.serving.registry

The application, its routes, and the error mapping:

::: forecastforge.serving.app
