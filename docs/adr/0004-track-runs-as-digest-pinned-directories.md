# 0004. Track experiment runs as digest-pinned directories, without a server

## Status

Accepted (roadmap phase 5's first half — the tracking store; implemented
in v0.10.0 — see `src/forecastforge/tracking/` and
[docs/tracking.md](../tracking.md). The model registry, the phase's
second half, stays open.)

## Context

The roadmap names experiment tracking as phase 5, and the architecture
diagram still marks `forecastforge.tracking` as the last planned
subpackage. Every other phase was built on the same discipline — the
benchmarks pin their data frames by SHA-256, the monitoring reports pin
their windows, the serving API pins the history it was computed from —
so the tracking design has to answer one question before any code is
written: **what is a run, and what makes a recorded run trustworthy?**

A tracking system has to record enough to reproduce and audit a result:
the parameters that shaped it, the metrics that came out of it, the
exact data it consumed, and any artifact it produced. Three approaches
were considered:

1. **Adopt MLflow (or a similar tracking server).** Full-featured UI
   and model-registry machinery. But it brings a heavyweight dependency
   tree into a package whose core currently runs on numpy and pandas
   alone, adds a client/server surface the ADR 0002 and 0003 designs
   deliberately avoided, and imposes an artifact layout the repository
   cannot reason about byte-for-byte. The repo's provenance discipline
   (digests over CSV serializations) is not MLflow's, so "what exactly
   did this run see" would have two answers instead of one.
2. **A SQLite-backed local store.** Queryable, compact. But it hides
   the runs behind a binary file a reviewer cannot inspect with `cat`,
   and the run content is small enough that a directory of text files
   costs nothing in practice.
3. **File-backed run directories.** One directory per run under
   `mlruns/`, carrying a `run.json` (metadata, parameters, metrics,
   tags, digests) and an `artifacts/` folder. Plain text, diffable,
   greppable, git-ignorable, and consumable by the same digest
   discipline every other component uses.

## Decision

Experiment tracking will be a **file-backed store of digest-pinned run
directories** in `forecastforge.tracking`, with no server, no new
runtime dependency beyond the standard library, and one digest formula:

- `RunStore(root)` (default `mlruns/`) creates, lists, and loads runs.
  Each run id is a UTC timestamp (to microseconds) plus a short digest
  suffix, so ids sort chronologically even for runs created within the
  same second, and never collide.
- `Run` records parameters, metrics, tags, data provenance (frames
  pinned by `forecastforge.monitoring.provenance.frame_digest` — the
  one formula), and artifacts (copied into `artifacts/` and pinned by
  SHA-256 of their bytes). `finish()` freezes the run; further logging
  raises `TrackingError`.
- The store is part of the core install: tracking must work wherever
  the evaluation stack works, so it depends on nothing optional.
- The CLI grows a `runs` subcommand (`runs list`, `runs show`) and the
  `pipeline` command grows `--track`, so a recorded run is one flag
  away from the existing orchestration.

The design deliberately mirrors the precedent the other components set:
a monitoring report, a benchmark table, and a tracked run all answer
"what data produced this number" with the same SHA-256 over the same
CSV serialization, so an auditor compares digests, not formats.

## Consequences

- Runs are inspectable without any client: `cat mlruns/<id>/run.json`
  is the whole record, and `runs list` is a thin formatter over it.
- Reproduction is checkable, not aspirational: re-running a tracked
  pipeline with the recorded parameters must regenerate the recorded
  data digest, and a mismatch is visible in the record itself.
- The store is not concurrent-write safe across processes (the
  deployment that needs that scales to a server, which the ADR
  boundary leaves open). Single-process and single-job usage — the
  CLI, the scheduled batch jobs — is the supported surface.
- The model registry (phase 5's second half) builds on this: a
  registered model becomes a pointer to the run that produced it and
  the artifact that run pinned, which the ADR 0002 serving design
  already reserved a route for.

## References

- [ADR 0002](0002-serve-through-stateless-http.md) — the serving
  surface a registry-backed artifact route would extend.
- [ADR 0003](0003-monitor-via-batch-evaluation.md) — the digest
  discipline tracking adopts for data provenance.
- [docs/tracking.md](../tracking.md) — the implemented surface and
  its tests.
