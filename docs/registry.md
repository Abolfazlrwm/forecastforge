# Model registry

!!! info "Status"

    **Implemented.** The registry ships in `src/forecastforge/registry/`
    per [ADR 0005](adr/0005-register-models-as-pointers-to-runs.md) —
    file-backed pointers into the run store, no server, no copied
    artifacts, no new dependency. Phase 5 is closed: tracking (ADR 0004)
    and the registry together cover it.

## What was built

A registered model is a named, versioned **pointer** to a finished run
and to the artifact that run pinned. Nothing is copied — the run record
stays the single source of truth, and verification re-hashes the
pointed-to bytes:

```python
from forecastforge.registry import ModelRegistry, load_model, save_model

registry = ModelRegistry()  # mlregistry/
registry.register("spy-drift", run_id, "model.json", description="drift on SPY closes")
registry.verify("spy-drift")  # re-hash the pointed-to bytes
registry.promote("spy-drift", 1, "production")
registry.load("spy-drift", stage="production")  # the promoted version
```

The record lives at `mlregistry/<name>/model.json` — plain text, diffable,
`cat`-able, exactly like a run record:

| What | How it is pinned |
| --- | --- |
| A version | the run id, the artifact name, and the SHA-256 the run's frozen record carries |
| The pointed-to bytes | `verify()` re-hashes them; registry pin, run record, and bytes must all agree |
| A stage pointer | `staging` / `production` — the only mutable state; version blocks are append-only |

Registration is deliberately strict: the run must be **finished** (a
frozen record is what a registration can cite), and the artifact must be
in the run record. A `verify` verdict is `verified`, `drifted` (some
pair of registry pin / run record / bytes disagree — a tampered artifact
or an edited record), or `missing` (the pointer cannot be followed — a
pruned run directory).

## The full path: fit → track → pin → register → verify → reload → predict

The baselines serialize their fitted state to JSON, so a model artifact
is a real file the run can pin and the registry can point at:

```python
from forecastforge.models import Drift
from forecastforge.registry import load_model, save_model
from forecastforge.tracking import RunStore

model = Drift(window=20, horizon=7).fit(history)  # 1. fit
store = RunStore()  # 2. track
run = store.start_run("pipeline", params={"window": 20})
save_model(model, "model.json")  # 3. pin
run.log_artifact("model.json", name="model.json")
run.finish()

registry = ModelRegistry()  # 4-5. register + verify
registry.register("spy-drift", run.run_id, "model.json")
registry.verify("spy-drift")

restored = load_model(run.directory / "artifacts" / "model.json")  # 6. reload
restored.predict()  # 7. predict — identical values
```

The serialization is stable for a given fitted state, so the pinned
SHA-256 is reproducible: saving twice hashes the same. The optional
ETS/ARIMA/LightGBM models refuse the round trip rather than write a
degraded record — the baselines are the supported surface, and the error
names that plainly.

## The CLI

```bash
forecastforge registry list                                # one row per model
forecastforge registry show spy-drift                      # versions + stage pointers
forecastforge registry register spy-drift <run-id> model.json --tag asset=SPY
forecastforge registry verify spy-drift                    # exit 0 only when verified
forecastforge registry promote spy-drift 1 --stage production
```

`registry register` verifies as it registers, so a fresh registration
prints its own verdict; `registry verify` is scripted-friendly — exit
`0` only on `verified`.

## Serving a registered model

The boundary's other side is implemented too:
[ADR 0006](adr/0006-serve-registered-models-through-the-api.md) serves a
registered model through the API. The deployment sets
`FORECASTFORGE_SERVING_REGISTRY` (and, for a relocated run store,
`FORECASTFORGE_SERVING_RUN_STORE`), and:

```bash
curl -s http://localhost:8000/v1/registry | jq '.[].name'
curl -s -X POST http://localhost:8000/v1/registry/spy-drift/forecast \
    -H 'Content-Type: application/json' \
    -d '{"stage": "production"}'
```

Every serve re-hashes the pointed-to artifact against both pins —
the batch `registry verify` discipline applied per request — and the
response quotes the SHA-256 it served from, so a client can check it
against `registry show` without touching the server. The served forecast
continues the artifact's own timeline: the serialization format (v2)
carries the forecast origin and cadence `fit()` recorded, so the stamps
are derived only from what the digest pins. See
[docs/serving.md](serving.md) for the full surface, the error mapping,
and the refusal cases.

The serialization surface is not limited to the baselines: the conformal
wrapper ([intervals](intervals.md#serialization-the-fitted-wrapper-as-a-registry-artifact))
round-trips too, so a registered wrapper serves its prediction intervals
alongside the point forecast, with the coverage level and the
calibration-set coverage quoted in the response. The inner model must be
one of the serialization-capable baselines — a wrapper around ETS, ARIMA,
or LightGBM refuses to serialize rather than write an unrestorable
record.

## Boundary

Like the run store, the registry is deliberately not a service:
single-process usage is the supported surface, and concurrent writers
belong to a server deployment outside the ADR boundary. A registered
model *is* servable now: the serving API exposes the pointer resolution,
the serve-time verification, and the pinned-state forecast
([ADR 0006](adr/0006-serve-registered-models-through-the-api.md)) —
while the registry itself stays a directory of auditable pointers, and
the serve reads the run's artifact in place, so nothing is copied and
the run record remains the single source of truth.
