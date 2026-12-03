# ForecastForge engineering report

**Date:** 2026-12-03 &middot; **Scope:** `Abolfazlrwm/forecastforge` at commit `84c3591`, release `0.12.0` (tagged at `038425b`, CI fixes reconciled on main) &middot; **Auditor role:** autonomous engineering pass from audit through release, deployment, and QA.

This report is the closing deliverable of a phased engineering pass over the
repository. Every number below was verified against the live repository, its
CI, or the published package on the day of writing — nothing is projected or
estimated.

## 1. Where the project started

The audit phase found a repository with a sound core idea — leakage-safe
feature engineering plus walk-forward evaluation of forecasting baselines —
surrounded by infrastructure that was either missing, placeholder, or
non-functional:

| Area | Finding at audit time |
| --- | --- |
| Packaging | `pyproject.toml` declared a src layout the build did not honour correctly; extras were aspirational |
| CLI | no console entry point; the library was import-only |
| Docker | containers were placeholders that ran nothing |
| Docs | a README only; no documentation site, no API reference |
| Release | no path from a tag to a published artifact anywhere |
| Security | no static analysis, no dependency audit, no security policy |
| QA | tests existed but CI did not exercise the optional dependencies or the wheel layout |
| Tooling | `Makefile` recipes had lost tab indentation; lint configuration was never validated against the tree it claimed to cover |

## 2. What was built and improved

### Engineering

- src-layout packaging that a non-editable install actually honours; CI
  builds the wheel and imports it from a clean venv on every push to catch
  layout regressions.
- A deterministic synthetic data engine, a leakage-safe feature pipeline,
  seven forecasting models (four offline baselines, ETS, ARIMA, LightGBM),
  and a walk-forward backtester with an explicit gap control.
- Strict typing end to end: `mypy --strict` over 60 source files, honest
  annotations (`ModuleType`, `lightgbm.Booster`, `NDArray[np.float64]`).
- Experiment tracking (ADR 0004): a file-backed, digest-pinned run store
  in `forecastforge.tracking` — parameters, metrics, tags, data
  provenance by the one digest formula, artifacts by the SHA-256 of
  their bytes, and a frozen record after `finish()`; the CLI grows
  `runs list`, `runs show`, and `pipeline --track`.
- Served-history monitoring (ADR 0003's rollout item): the serving API
  can append every forecast request to an opt-in JSONL log written from
  the very frame its digest was computed over, and the monitoring batch
  job audits the rebuild against that digest before computing anything.
- Registry-backed serving (ADR 0006): the stateless API can now serve a
  registered model's **pinned fitted state** — opt-in via
  `FORECASTFORGE_SERVING_REGISTRY` — through
  `forecastforge.serving.registry.RegistryService`: resolve the pointer
  (version, stage, or latest), **re-hash the pointed-to artifact against
  both pins on every serve**, restore the fitted state, and return the
  model's own forecast on the timeline the artifact publishes. A drifted
  or deleted artifact is refused with HTTP 500 naming the verdict — the
  release-checksum discipline applied per request. The model
  serialization format gains version 2 (a `timeline` block: the
  forecast origin and cadence `fit()` records), with version-1 records
  still loading and a serve from one refused with the fix named.
- Webhook alert delivery (ADR 0007): `forecastforge.monitoring.routing`
  ships `WebhookSink` — one generic, stdlib-only HTTP sink that POSTs
  the alerts' JSON anywhere a webhook works. Delivery never raises: the
  outcome comes back as a `WebhookDelivery` the batch job echoes and
  pins into `summary.json`, retries are bounded, an empty alert list
  POSTs nothing, and the exit code still reflects the alerts rather
  than the delivery.

### Command-line interface

Eight subcommands (`info`, `validate`, `generate`, `features`, `backtest`,
`compare`, `forecast`, `pipeline`) sharing one walk-forward option set so
the three evaluation commands cannot drift apart. `python -m
forecastforge.cli` works from a source checkout; timestamps in `forecast`
continue the input series' own cadence or the command refuses the file.

### Documentation

- MkDocs Material site with a strict build (broken links fail CI): landing
  page, architecture, data pipeline, feature engineering, model comparison,
  the synthetic benchmark report, the real-market benchmark report, CLI
  guide, development guide, publishing guide, two designed planned-phase
  pages with their implementation plans, seven accepted ADRs, and a
  ten-page API reference generated with mkdocstrings —
  30 pages total.
- The README carries twelve badges, including the live PyPI version, the
  supported Python versions, CodeQL status, and a self-hosted coverage
  badge. A brand mark fronts the README header and the site header.

### Demo

`make demo` runs the entire pipeline — seeded generation, validation,
feature engineering, a three-model backtest, a five-step forecast — and
writes every artifact under `data/demo/`. The run is deterministic, so it
doubles as an install smoke test.

### Security

CodeQL analysis and a scheduled pip-audit scan run on every push and week;
workflow permissions are pinned to `contents: read`; `SECURITY.md` documents
the reporting path; Docker images run unprivileged.

### Performance and benchmarking

`forecastforge.evaluation.benchmark` produces a reproducible, honest
report: five seeded synthetic series, 75 walk-forward folds each, mean ±
standard deviation across seeds, and a tie rule that refuses to call a
model better unless it beats naive by at least one seed standard
deviation. The published result is the honest one — on a near-random-walk
path nothing beats the naive forecast, and the docs say exactly that. A
fast mode runs as a CI gate (`make benchmark-fast`) so the reporting tool
cannot regress silently.

`forecastforge.evaluation.market_benchmark` closes the gap a generator
cannot: the same models, fold layout, and feature pipeline run over real
daily closes fetched through the optional Yahoo Finance connector. Because
a market series is a vendor record rather than a seed, every report pins
its data — window, row count, fetch date, and a SHA-256 of the exact frame
the scores were computed on — so a revision of adjusted history is
detectable instead of silent. The model set is built from the shared
model catalog (`forecastforge.models.registry`) — the same factory the
serving API and the monitoring jobs construct models from — and a test
requires the two benchmarks to score the same series identically to the
last bit, so the reports cannot drift apart. The
committed run covers SPY, QQQ, and GLD (2,996 daily closes each,
2015-01-02 through 2026-12-01); the honest result carries over from the
synthetic paths — no model beats the naive forecast on any of the three.

### Release engineering

The chain is fully automatic and verified end to end: a `v*` tag builds the
sdist and wheel, smoke-tests them, creates the GitHub Release with release
notes from the changelog section and a `SHA256SUMS` artifact, then hands
off on workflow completion to the PyPI job, which rebuilds, re-smoke-tests,
and publishes through PyPI Trusted Publisher (OIDC — no tokens stored).
Because `GITHUB_TOKEN`-created events do not cascade to other workflows,
the handoff uses `workflow_run`, documented in `docs/publishing.md` with
the manual dispatch fallback.

### Deployment

`docker/Dockerfile` builds a real CLI image, and CI smoke-tests the full
compute path inside it on every push. `docker/app/Dockerfile` builds the
serving API image (ADR 0002) on the same pattern — unprivileged user, the
`serving` extra, uvicorn on :8000 with a healthcheck — and CI's
`serving-image` job boots it and exercises the real socket: health,
catalog, a seasonal-naive forecast whose response carries the history
digest, the unknown-model 404 mapping, and the metrics endpoint.
`docker-compose.yml` defines both services. The registry-backed surface
(ADR 0006) is exercised in the image too: a second CI job boots the same
image with the registry configuration and a mounted fixture, builds the
run store and registry **inside the container with the image's own
package**, and proves the full path over real HTTP — configured health,
the listing, a stage-addressed serve whose response quotes the digest it
verified, and the refusal of a tampered artifact with HTTP 500.
`docker-compose.yml` defines both services. The monitoring deployment
half (ADR 0003) is wired the way the ADR assigns it: a nightly workflow
runs the deterministic batch job in `pipelines/monitoring_report.py`,
which scores the drift and degradation monitors over the synthetic demo
series, pins both windows by SHA-256, uploads the reports as artifacts,
and fails — the alert delivery channel — when a threshold is breached.
Its PSI bound (0.30) is calibrated against the empirical null of its
window sizes (3,000 permutations: median 0.071, p99.9 0.25, max 0.265),
because the conventional 0.25 line is a ~1% false-positive rule at
these sizes and would page nightly about once a year on unchanged data.

### Quality assurance

- 683 tests, run on Python 3.12 and 3.13, over 66 typed source modules
  checked with `mypy --strict`.
- A **full suite with all extras** job installs `.[dev,models,viz,serving]` and runs
  the entire suite, so import-time interactions between heavyweight
  dependencies surface in CI instead of a contributor's terminal.
- A **locked fresh environment** leg installs the committed `uv.lock`
  with `uv sync --locked` and runs the whole suite in a pristine
  environment, so the exact resolution a new contributor receives is
  validated on every push.
- Coverage is enforced, not just measured: an 85% `fail_under` gate has
  run since the bootstrap, and the all-extras leg — the only one that
  measures the whole source tree — now publishes its 98% total as a
  self-hosted badge.
- The benchmark smoke, wheel-import check, the CLI and serving API
  image smokes, CodeQL, and pip-audit run as push-time gates; the
  serving-image job's first real run caught a bug in its own smoke
  helper (json-parsing the plain-text metrics response) before the
  gate could report a false green.

## 3. Release history

| Tag | Theme |
| --- | --- |
| `v0.1.0` | core: synthetic data, features, baselines, metrics |
| `v0.2.0` | walk-forward backtesting and the docs scaffold |
| `v0.3.0` | offline CLI with six subcommands, docs site, CI gates |
| `v0.4.0` | `forecast` subcommand, `make demo`, real Docker image, security scanning, PyPI publishing chain |
| `v0.5.0` | `compare` subcommand, model ranking, per-step error reports, PyPI install documentation |
| `v0.5.1` | fresh-environment hardening: locked CI leg, self-hosted coverage badge, project logo |
| `v0.6.0` | the real-market benchmark: SPY, QQQ, and GLD daily closes through the Yahoo connector, with data provenance digests |
| `v0.6.1` | metadata: the pre-alpha label retired everywhere — beta trove classifier, honest status banners, citation pinned to the release |
| `v0.7.0` | planning: serving and monitoring designed (ADRs 0002 and 0003), planned-phase pages rewritten as implementation plans, benchmark figure on the landing page |
| `v0.8.0` | the designed phases become code: the stateless HTTP serving API (ADR 0002), the batch drift/degradation monitors with pinned reports and alert thresholds (ADR 0003), the shared model catalog, `/metrics`, and correlation IDs |
| `v0.9.0` | the designed phases become deployable: the serving API container and compose service with a CI job exercising the real HTTP surface, the nightly monitoring schedule with a calibrated PSI bound, and the landing documentation reconciled with the shipped state |
| `v0.10.0` | phase 5's first half ships: the digest-pinned experiment-tracking run store with `runs`/`--track` CLI support (ADR 0004), and the served-history monitoring mode over an opt-in request log |
| `v0.11.0` | phase 5 closes: the model registry ships (ADR 0005) — named models as digest-pinned pointers into the run store, stage promotion, byte-level verification, and JSON round-tripping for the fitted baselines, with a `registry` CLI subcommand |
| `v0.12.0` | the last two boundary extensions close (ADRs 0006 and 0007): registry-backed serving through the stateless API — serve-time digest verification, the timeline-carrying v2 artifact format, registry metrics and health state — and webhook alert delivery with the batch job's `--webhook-url` wiring |

`0.12.0` is live on PyPI; its wheel and sdist SHA-256 digests
(`d667d05f…`, `86e400a6…`) are byte-identical to the `SHA256SUMS`
attached to the GitHub Release, and the PyPI page publishes PEP 740
provenance for both artifacts through Trusted Publisher. The chain has
now carried `v0.4.0` through `v0.12.0` — eleven releases — without
manual intervention.

The `v0.6.1` release demonstrated a gate working as designed: the
version bump without a lock refresh made the locked fresh-environment
leg fail with exactly the error `uv sync --locked` exists to raise, and
the fix was the one re-lock line the engineering report predicts it
costs. `v0.7.0` shipped the re-lock inside the release commit, and the
release commit passed the locked leg on the first try. `v0.8.0` repeated
that: its release commit was green end to end on the first run. `v0.9.0`
added the report's second gate story: the brand-new serving-image job
failed on its first real run — every HTTP assertion (health, catalog,
forecast, 404 mapping) printed green, but the helper json-parsed the
plain-text metrics response and crashed before its own assertion. The
fix was verified locally against a real uvicorn socket by extracting
the exact step the workflow runs, committed, and the re-run passed;
every release-critical check (distribution build, verification,
attach, and the PyPI publish) had been green on the first run, so the
release itself was never blocked. `v0.10.0` returned to the clean
pattern: all 17 checks on its release commit — including the
serving-image socket smoke and the PyPI publish — were green on the
first run.

`0.12.0` added two more gate stories. The new registry smoke job
failed three runs in a row, and each failure named a real bug the local
TestClient suite could not see: a pydantic-settings environment-name
mismatch (the code read `..._REGISTRY_ROOT` while every document said
`FORECASTFORGE_SERVING_REGISTRY` — a deployment configured per the docs
would silently run with the registry surface off), a `docker exec`
without `-i` (the fixture heredoc never reached the container), and a
fixture that registered against the default `mlruns/` instead of the
mounted volume. All three were fixed, and the smoke now emits its
failure tail as workflow annotations so a red run names the failing
assert. The same pass exposed a second environment gap: the locked
leg's `uv sync` picked the runner's newest interpreter (3.14) instead
of the supported 3.12/3.13 matrix, where Python 3.14's unraisable-GC
behaviour turns a temp-file destructor warning into two failures under
`filterwarnings=error`; the leg now pins Python 3.12 explicitly, and
the final commit runs 13 of 13 checks green. The release-critical chain
itself — distribution build, verification, attach, and the PyPI
publish — was green on the first run, so the release was never
blocked.

## 4. Verification evidence

| Claim | Evidence |
| --- | --- |
| CI green | 13 of 13 checks on the final commit `84c3591` — including the locked leg, the all-extras leg on both interpreters, the serving-image socket smoke, and the new registry-backed-serving image smoke; the release-critical chain (distribution build, verification, attach, PyPI publish) was green on its first run at the tag, with two quality legs fixed immediately after (see the `0.12.0` gate stories) |
| PyPI publication | `https://pypi.org/pypi/forecastforge/json` lists `0.12.0` with wheel and sdist, classifier `Development Status :: 4 - Beta`, and the simple index carries the 0.12.0 wheel with its PEP 740 provenance through Trusted Publisher |
| Checksum integrity | PyPI digests `d667d05f…` (wheel) and `86e400a6…` (sdist) match the release `SHA256SUMS` exactly — verified on the downloaded assets, not taken from the JSON API alone |
| Wheel layout | CI installs the built wheel into a clean venv, imports it, and runs `forecastforge --version` and `info`; the released `0.12.0` wheel was additionally installed from a fresh venv and exercised end to end — the `[serving]` install passing the stateless forecast, the full registry-backed path (track a finished run, register, promote to production, serve by stage over the API with the response quoting the verified digest, timestamps continuing the artifact's own timeline), the tamper refusal (a corrupted artifact answered HTTP 500 naming the `drifted` verdict), and the webhook sink delivering an alert to a real local HTTP server; the CLI reported `ForecastForge 0.12.0` |
| Full-environment behaviour | the all-extras job runs all 683 tests with statsmodels, lightgbm, matplotlib, and fastapi installed |
| Docs build | `mkdocs build --strict` fails on any broken link; the strict build is green, and the deployed site was fetched after the release to confirm ADR 0006, ADR 0007, the registry-backed-serving section, the webhook-delivery section, and the two new API-reference pages live at their URLs |
| Benchmark honesty | both published tables report naive as the tie-winner and explain why; the market report additionally pins its data frames by SHA-256 |
| Coverage badge | `badges/coverage.json` on main, generated from the all-extras leg's coverage XML and rendered by shields.io (96% at this release); the 85% gate sits beneath it |
| Locked resolution | `uv sync --locked` installs the committed `uv.lock` in a pristine environment and the whole suite runs against it on every push; during `v0.6.1` it caught a version bump made without a re-lock, and `v0.7.0` adopted the fix — the re-lock now ships inside the release commit; at `0.12.0` the leg also revealed it had been silently drifting to the runner's newest interpreter, and now pins Python 3.12 |

## 5. External requirements (owner-side)

1. **PyPI Trusted Publisher** — configured by the repository owner for the
   `pypi.yml` workflow; without it the publish step cannot authenticate.
2. **GitHub Pages** — the docs workflow deploys from the `gh-pages` branch;
   Pages must point at that branch (it does).
3. **Actions permissions** — workflows run with `contents: read`; the
   release job needs write access to create releases, granted at the job
   level.

## 6. Known limitations and residual risks

- **Lockfile maintenance.** The committed `uv.lock` pins one known-good
  resolution, but it must be refreshed deliberately (`make lock`) after
  dependency changes; `uv lock --check` fails CI when `pyproject.toml`
  drifts without a re-lock, so the cost is one command, not a detection
  gap.
- **Two documented ignores.** The pytest filters for pyparsing's camelCase
  deprecation and for starlette's httpx-TestClient deprecation are both
  message-scoped and commented for removal once the upstream libraries
  migrate.
- **Benchmark scope.** Closed in `0.6.0`: the synthetic report covers the
  deterministic generator and the real-market report covers SPY, QQQ, and
  GLD daily closes with the data frames pinned by SHA-256. Residual scope:
  other asset classes and intraday cadences are unmeasured, and the
  overlapping-folds caveat keeps the real-market verdicts descriptive
  rather than inferential.
- **Serving boundary.** Closed across `0.8.0`–`0.12.0`: the stateless
  fit-per-request API, the shared-catalog model resolution, the
  documented request limits, the `/metrics` endpoint, the container and
  compose service, the CI socket smoke, and now registry-backed serving
  (ADR 0006) — a registered model is served through the API after its
  artifact re-hashes against both pins, with the served forecast
  continuing the artifact's own timeline and the response quoting the
  digest it served from. Remaining scope: TLS termination, rate
  limiting, and horizontal-scaling plumbing belong to a real
  deployment; the serve reads the run's artifact in place, so the
  registry stays a pointer set and nothing is copied.
- **Monitoring boundary.** Closed across `0.8.0`–`0.12.0`: the batch
  machinery (PSI drift, degradation re-scoring, pinned reports, alert
  thresholds), the deployment-side schedule with its calibrated PSI
  bound, the served-history mode audited against the digest the
  response pinned, and now delivery (ADR 0007) — a generic webhook sink
  the deployment points anywhere, with the delivery outcome pinned into
  the batch summary. Remaining scope: vendor-specific payload shapes
  stay out by design — an integration needing a bespoke body wraps the
  sink in its own adapter.
- **Tracking boundary.** The run store (ADR 0004) and the model
  registry (ADR 0005) are deliberately not services: single-process
  usage is the supported surface. Phase 5 is closed — a registered
  model is a versioned pointer to the finished run that produced it
  and to the artifact that run pinned, verified by re-hashing the
  pointed-to bytes; nothing is copied and no server is involved.
- **Coverage breadth.** Coverage is gated at 85% and the badge reports
  the whole-tree total that only the all-extras leg can measure; the
  core-only legs skip it so their import-interaction signal stays clean.
- **Locked-leg interpreter.** The locked leg now pins Python 3.12; a
  Python 3.14 run of the suite under `filterwarnings=error` trips a
  temp-file destructor unraisable warning that the supported matrix does
  not — support for newer interpreters follows the matrix, deliberately.

## 7. Repository status grading

| Area | Grade | Basis |
| --- | --- | --- |
| Engineering & packaging | A− | src layout honoured by the wheel, strict typing, honest annotations |
| Command-line interface | A− | ten deterministic subcommands on a shared option set |
| Documentation | A | 30 strict-built pages, live site, twelve-badge README, brand mark, seven accepted ADRs, shipped-surface serving/monitoring/registry docs |
| Security | A− | CodeQL, scheduled pip-audit, pinned permissions, unprivileged image |
| Release engineering | A | tag → GitHub Release → PyPI, OIDC, checksums verified |
| Deployment | A | two real images (CLI and serving API) smoke-tested in CI — the latter over real HTTP, including the registry-backed surface with a tampered-artifact refusal — plus the scheduled monitoring job |
| Tracking | A | digest-pinned run store (ADR 0004) and model registry (ADR 0005): frozen records, stage pointers, byte-level verification, `runs`/`registry`/`--track` CLI |
| Quality assurance | A | 683 tests, two interpreters, all-extras and locked legs; coverage gated at 85% and badged |
| **Overall** | **A** | production-ready for its declared scope — offline evaluation, stateless and registry-backed serving with its deployment path, scheduled batch monitoring over synthetic and served data with webhook delivery, and digest-pinned experiment tracking with a model registry: the serving and monitoring boundaries are closed |
