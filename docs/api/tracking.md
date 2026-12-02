# forecastforge.tracking

Digest-pinned run directories without a server (ADR 0004): a run is a
directory under the store root carrying a `run.json` and an
`artifacts/` folder; data frames are pinned by
`forecastforge.monitoring.provenance.frame_digest` — the one digest
formula every other component quotes — and artifacts by the SHA-256 of
their bytes. `Run.finish()` freezes a run so the record cannot drift
after the fact.

Part of the core install on purpose: tracking works wherever the
evaluation stack works, and depends on nothing beyond the standard
library and pandas. The model registry (phase 5's second half) builds
on these records. See [docs/tracking.md](../tracking.md) for the CLI
surface and the boundary.

::: forecastforge.tracking
