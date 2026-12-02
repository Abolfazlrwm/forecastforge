# Tracking

!!! info "Status"

    **Implemented.** The run store ships in `src/forecastforge/tracking/`
    per [ADR 0004](adr/0004-track-runs-as-digest-pinned-directories.md) —
    file-backed, digest-pinned, no server, no new dependency. The model
    registry (phase 5's second half) builds on these records and ships
    with it: see [docs/registry.md](registry.md) and
    [ADR 0005](adr/0005-register-models-as-pointers-to-runs.md).

## What was built

A run is a directory under the store root (default `mlruns/`, already
git-ignored) carrying a `run.json` and an `artifacts/` folder:

```python
from forecastforge.tracking import RunStore

store = RunStore()  # mlruns/
run = store.start_run("pipeline", params={"seed": 2024, "length": 504})
run.log_frame(history_frame, "history")  # provenance, pinned by digest
run.log_metrics({"naive.mase": 0.4801, "drift.mase": 0.4902})
run.log_artifact(Path("summary.txt"))  # pinned by the SHA-256 of its bytes
run.finish()  # freezes the record
```

Every number a run records is auditable by the same discipline the rest
of the library uses:

| What | How it is pinned |
| --- | --- |
| A data frame | `forecastforge.monitoring.provenance.frame_digest` — the one SHA-256-over-CSV formula the benchmarks, monitoring reports, and serving API quote |
| An artifact | copied into `artifacts/` and pinned by the SHA-256 of its bytes |
| The run itself | `finish()` freezes the record; further logging raises `TrackingError`, so the record cannot drift after the fact |

A crash mid-run leaves a readable partial record with an explicit
`running` status instead of nothing — which is how the record distinguishes
"finished and frozen" from "stopped partway".

## One digest formula

A monitoring report, a benchmark table, a served response, and a tracked
run all answer "what data produced this number" with the same SHA-256
over the same CSV serialization. An auditor compares digests, not
formats: if a run's recorded `history` digest matches a monitoring
report's reference digest, both computed over the same rows.

## The CLI

```bash
forecastforge pipeline --seed 3 --length 504 --track   # writes mlruns/
forecastforge runs list                                # one row per run
forecastforge runs show <run-id>                       # the full record
```

`--track` records the pipeline's parameters, the generated series
(provenance digest), every model's metrics, and the per-model summary
table as an artifact. `runs show` prints the record as JSON — the
format the store writes — so anything that can read `run.json` can
audit a run without this library installed.

## Boundary

The store is deliberately not a service: single-process usage (the CLI,
the batch jobs, a notebook) is the supported surface, and a deployment
that needs concurrent writers should front it with a server. The model
registry ([ADR 0005](adr/0005-register-models-as-pointers-to-runs.md))
is the file-backed pointer layer over these records; the serving design
in [ADR 0002](adr/0002-serve-through-stateless-http.md) stays
stateless, and a registry-backed deployment resolves the pointer
itself.

## Rollout status

1. ✅ `RunStore` / `Run` ship in `src/forecastforge/tracking/`, core
   install, no optional dependencies, covered by `tests/tracking/`.
2. ✅ The CLI carries `runs list`, `runs show`, and `pipeline --track`.
3. ✅ The API reference documents every public symbol
   ([api/tracking.md](api/tracking.md)).
4. ✅ The model registry (ADR 0005) — a registered model as a pointer
   to the run that produced it and the artifact that run pinned —
   ships in `src/forecastforge/registry/`, closing phase 5.
