# 0006. Serve registered models through the stateless API's registry surface

## Status

Accepted (roadmap phase 6's integration half — the serving boundary's
documented extension; implemented in v0.12.0 — see
`src/forecastforge/serving/registry.py` and
[docs/serving.md](../serving.md). The serving boundary is now closed.)

## Context

ADR 0005 closed with one documented extension: "serving-backed registry
— resolving an ADR 0005 pointer, deserializing the pinned artifact,
serving it — is an operator's extension the boundary documents rather
than hides." The question this ADR answers is **what does it mean to
serve a registered model, and what keeps that trustworthy?**

Three designs present themselves:

1. **Refit the pinned configuration on carried history.** The request
   carries a history (as every ADR 0002 request does), the server
   rebuilds the model from the artifact's configuration, and fits. This
   makes the registry a parameter preset, not a model registry: the
   pinned fitted state — the thing the operator verified — is discarded,
   and the digest discipline guards a configuration while the served
   values come from somewhere else.
2. **Serve the pinned state without a timeline.** The server loads the
   artifact and returns raw values. Honest about the computation, but
   the response cannot place the values on a calendar, so every client
   grows its own timestamp inference — and the errors that follow.
3. **Serve the pinned state on the artifact's own timeline.** The
   forecast is the artifact's own: the fitted state the operator
   registered, and the stamps derived from the forecast origin
   `fit()` records. The response quotes the digest it served from.

The second question: what makes a serve trustworthy? The registry's
verification (`registry verify`) is a batch audit; between audits an
artifact can be deleted, truncated, or edited. A serve that trusts the
last audit is a serve that can drift silently.

## Decision

Registry-backed serving ships as an **opt-in surface on the stateless
API** — `GET /v1/registry`, `GET /v1/registry/{name}`,
`POST /v1/registry/{name}/forecast` — in
`forecastforge.serving.registry.RegistryService`:

- **Opt-in by configuration.** The surface activates when the deployment
  sets `FORECASTFORGE_SERVING_REGISTRY` (and optionally
  `FORECASTFORGE_SERVING_RUN_STORE`); without it the routes answer
  HTTP 503 naming the setting. The default application is unchanged:
  stateless, catalog-only, storing nothing.
- **The served forecast is the artifact's own.** The pointer resolves
  through a version number, a stage pointer, or the latest version; the
  request carries model selection only — no history, no parameter
  overrides. Overriding parameters would break the digest discipline
  the serve-time verification pins; carrying a history would invite the
  misreading that the values are computed from it.
- **Verification runs on every serve.** Before predicting, the
  pointed-to artifact is re-hashed against both the registry pin and
  the run record's pin. A `drifted` or `missing` verdict refuses the
  serve with HTTP 500 naming the verdict and the three digests — the
  release-checksum discipline applied per request, so an artifact can
  never drift between audit and serve.
- **The artifact publishes its own timeline.** The serialization format
  gains version 2 with a `timeline` block — the forecast origin and
  cadence `fit()` records on every model. Version 1 records still load
  (the fitted state is intact); a serve from one is refused with HTTP
  503 and a "re-save and re-register" message, so a response never
  guesses a cadence. Timestamps are derived only from what the digest
  pins.
- **Unserveable artifacts are named, not hidden.** A verified artifact
  whose model class does not support JSON restoration (the optional
  ETS/ARIMA/LightGBM models) answers HTTP 503 telling the operator to
  register a serialization-capable baseline.
- **The response quotes its provenance.** Model name, version, run id,
  artifact, the SHA-256 that was verified, the stage a stage-addressed
  request resolved through, and the forecast rows with their stamps —
  a client can audit the answer against the registry without touching
  the server.
- **The metrics surface grows two series.** `ff_registry_forecasts_total`
  and `ff_registry_forecast_duration_seconds` (the latter covering
  resolution, verification, and predict — the honest per-serve cost),
  keyed by the registered model name, which is bounded by the registry
  itself.
- **Health carries the registry state.** `/v1/health` reports whether
  the surface is configured and how many models the registry lists;
  an unreadable registry root is reported in the payload, never raised,
  so liveness stays honest.
- **The ADR 0003 request log is untouched.** Registry-backed forecasts
  do not append to the served-request log: the log's audit story is the
  stateless surface's carried histories, and a registry-backed forecast
  is auditable through the registry itself.

## Consequences

- The serving boundary closes: stateless fit-per-request (ADR 0002),
  containers and a CI socket smoke (0.9.0), and now the registry-backed
  surface (this ADR). The MLOps loop is end-to-end: fit → track → pin →
  register → promote → **serve** → monitor.
- A registered model becomes a deployment artifact, not only a record:
  the same digest discipline that verified a release wheel now verifies
  every forecast a registry-backed server produces.
- The registry stays a pointer set, not a copy: the serve reads the
  run's artifact in place, so the run record remains the single source
  of truth and `registry verify` stays meaningful after serving.
- Serialization carries one more responsibility: the timeline block is
  part of the artifact the digest pins, so a given fitted state still
  hashes reproducibly, and format bumps stay explicit
  (`SUPPORTED_FORMAT_VERSIONS`).
- Operational scope is still the deployment's: TLS termination, rate
  limiting, and horizontal scaling remain outside the library — this
  ADR closes the library-side boundary, not the deployment's.

## References

- [ADR 0002](0002-serve-through-stateless-http.md) — the stateless
  surface this extends, and the error-mapping table it grows four rows
  to.
- [ADR 0005](0005-register-models-as-pointers-to-runs.md) — the pointer
  model being served, and the boundary this ADR closes.
- [ADR 0003](0003-monitor-via-batch-evaluation.md) — the monitoring the
  request log covers, and why registry-backed forecasts stay out of it.
- [docs/serving.md](../serving.md) — the implemented surface, the
  configuration, and the tests.
