# 0005. Register models as digest-pinned pointers to the runs that produced them

## Status

Accepted (roadmap phase 5's second half — the model registry;
implemented in v0.11.0 — see `src/forecastforge/registry/` and
[docs/registry.md](../registry.md). Phase 5 is now closed.)

## Context

ADR 0004 shipped the tracking store and left one item open: "the model
registry — phase 5's second half, a registered model as a pointer to
the run that produced it." The question the registry has to answer is
**what is a registered model, and what makes a registration
trustworthy?**

A model registry in the wild usually means three things: a catalog of
named models, versioned artifacts per model, and a promotion workflow
(staging, production). The same three implementation families present
themselves as for tracking:

1. **Adopt a registry server (MLflow Model Registry, W&B Artifacts).**
   Same objections as ADR 0004 recorded for the tracking server: a
   heavyweight dependency tree, a client/server surface the other ADRs
   deliberately avoided, and an artifact-provenance format foreign to
   the repository's digest discipline.
2. **A copy-based registry.** `register` copies the artifact bytes into
   the registry directory. Convenient, but it forks the truth: the run's
   artifact and the registry's copy can drift apart silently, and an
   auditor has two digests where one would do.
3. **A pointer-based registry.** `register` records *where* the artifact
   lives (the run id and the artifact name inside it) plus the SHA-256
   the run already pinned, and copies nothing. The run record stays the
   single source of truth; the registry is a set of auditable pointers,
   and verification re-hashes the pointed-to bytes.

A second question: what *is* a model artifact? The run store records
whatever the caller pins — a summary table is an artifact, but it is not
a model. For a registered model to be loadable, the fitted model has to
serialize to a file the registry can point at. The dependency-free
baselines carry small, JSON-shaped fitted state (a last value, a slope,
a trailing mean, a season of values), so JSON serialization costs
nothing and adds no dependency; the optional ETS/ARIMA/LightGBM models
hold estimator objects that do not belong in a JSON record.

## Decision

The model registry will be a **file-backed set of digest-pinned
pointers into the run store**, in `forecastforge.registry`, with no
server, no copied artifacts, and no new runtime dependency:

- `ModelRegistry(root)` (default `mlregistry/`, git-ignored) holds one
  JSON record per model: `mlregistry/<name>/model.json` carries the
  model's description and tags, its version list, and its stage
  pointers. Plain text, diffable, greppable — the ADR 0004 layout
  discipline applied one level up.
- `registry.register(name, run_id, artifact)` validates that the run
  exists, is **finished** (only frozen records can back a registration
  — a running record can still drift), and carries the named artifact;
  then appends a version: the next integer for that model, the run id,
  the artifact name, and the artifact's recorded bytes and SHA-256.
  Nothing is copied.
- `registry.verify(name, version)` re-reads the pointed-to run record
  and artifact bytes and re-hashes them. A version verifies only when
  the registry pin, the run record's own pin, and the actual bytes on
  disk all agree — the same byte-level discipline as the release
  checksums.
- `registry.promote(name, version, stage)` moves the `staging` or
  `production` pointer; `registry.load(name)` returns the latest
  version, and `registry.load(name, stage="production")` returns the
  promoted one. The pointers are the registry's only mutable state;
  version records are append-only by construction.
- The baselines gain JSON serialization: `Forecaster` grows a
  `supports_serialization` flag, the four baselines implement
  `to_dict()` / `from_dict()` over their configuration and fitted
  state, and `registry.save_model` / `registry.load_model` round-trip a
  fitted model through a JSON file the caller can pin as a run
  artifact. The round trip is byte-stable for a given fitted state, so
  the pinned SHA-256 is reproducible.
- The CLI grows a `registry` subcommand (`registry list`, `registry
  show`, `registry register`, `registry verify`, `registry promote`)
  over the same option conventions as `runs`.

## Consequences

- The full path — fit → track → pin → register → verify → reload →
  predict — runs without a server: a fitted baseline serializes to
  JSON, the run pins its digest, the registry points at the run, and
  verification re-hashes the bytes the pointer names.
- Registration is an operator's deliberate act, not a side effect: the
  pipeline records runs, and `registry register` promotes a run's
  artifact into a named model. The two stores stay decoupled — a
  registry entry is only as durable as the run store it points into,
  and `verify` is how an operator notices a run directory that moved or
  was pruned.
- The registry is single-process, like the store; concurrent writers
  need a server, which stays outside the ADR boundary.
- Serving stays stateless (ADR 0002): a registered model is not a
  deployed model. A deployment that wants registry-backed serving
  resolves the pointer, deserializes, and serves — the boundary is
  documented, not hidden.
- Phase 5 closes: tracking and the registry ship together on the same
  digest discipline, and the roadmap's remaining work is out of the
  library's declared scope (TLS, rate limiting, alert routing — the
  operator's deployment).

## References

- [ADR 0004](0004-track-runs-as-digest-pinned-directories.md) — the run
  store the registry points into, and the freeze discipline register
  requires.
- [ADR 0002](0002-serve-through-stateless-http.md) — the stateless
  serving boundary registry-backed serving would extend.
- [docs/registry.md](../registry.md) — the implemented surface and its
  tests.
