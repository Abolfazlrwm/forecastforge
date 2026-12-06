# ForecastForge engineering report

**Date:** 2026-12-05 &middot; **Scope:** `Abolfazlrwm/forecastforge` at commit `af6173c`, release `0.18.0` (tagged at the same commit — every workflow green on its first attempt, 19 of 19 checks) &middot; **Auditor role:** autonomous engineering pass from audit through release, deployment, and QA.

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
- Strict typing end to end: `mypy --strict` over 72 source files, honest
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
- Prediction intervals (ADR 0008): `forecastforge.models.conformal.ConformalForecaster`
  wraps **any** forecaster and, at fit time, calibrates
  per-horizon-step split-conformal half-widths from the audited
  walk-forward backtester's own residuals — distribution-free,
  finite-sample (`k = ceil((n+1)(1-alpha))`), zero new dependencies. The
  contract's reserved `predict_interval` finally has an implementor, and
  `interval_coverage` a producer. The calibrator
  (`forecastforge.evaluation.conformal.ConformalCalibrator`) answers any
  level from the stored scores, reports `diagnose()` (nominal level,
  quantile position, calibration-set coverage, degradation), and refuses
  unattainable levels by default — the reachable ceiling is `n/(n+1)`,
  and a level beyond it raises rather than publish a number the math
  does not support. The exchangeability caveat is stated where the
  numbers are read, not hidden.
- Proper scoring rules (0.19.0): `forecastforge.evaluation.scoring` gives
  the conformal surface the evaluation toolkit the probabilistic-
  forecasting literature treats as standard, as pure array-in/array-out
  functions — `pinball_loss` (the M4/M5 quantile metric, with the
  `rho_tau` convention stated in the docstring), `interval_score`
  (Gneiting & Raftery 2007, the Winkler functional: a calibrated band
  scores its width, a miss pays `2/alpha` times its distance beyond the
  edge), `crps_from_quantiles` (twice the pinball loss trapezoid-
  integrated over the probability scale, exact for piecewise-linear
  quantile functions, guarded against unsorted, out-of-range, or
  single-level grids), and `coverage_breakdown` (coverage split into its
  two failure directions, because one percentage cannot say which tail
  failed). Every rule is tested against hand-computed literal values,
  including the CRPS closed forms for the degenerate and uniform
  predictive distributions, and the docs section works the seed-3
  numbers: level-0.8 bands score 9.506 against a mean width of 8.975,
  the 0.531 difference being the `2/alpha` price of exactly two misses.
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
  page, the interactive demo, architecture, data pipeline, feature
  engineering, model comparison, the synthetic benchmark report, the
  real-market benchmark report, the performance report, the
  prediction-intervals page, CLI guide, development guide, publishing
  guide, the serving, monitoring, tracking, and model-registry pages,
  eight accepted ADRs, and a fourteen-page API reference generated with
  mkdocstrings — 41 pages total.
- The site's first interactive page (`docs/demo.md`, generated by
  `forecastforge.evaluation.demo`) embeds a seed-pinned walk-forward
  backtest and renders it client-side with dependency-free JavaScript:
  model switcher, fold scrubber, per-step error view, a metric table
  whose rows switch the model, and the PSI drift badge over the
  log-return feature — the same stationary input the monitoring pipeline
  feeds it. Both artifacts (the page and its `demo_data.json`) are
  committed because regeneration is byte-stable, and the README and the
  landing page carry an animated walkthrough of it
  (`docs/assets/demo_screencast.gif`), captured by the committed
  `scripts/demo_screencast.py` driving the page's own controls in a
  headless browser — one command to regenerate after a demo change.
- The README carries thirteen badges, including the live PyPI version,
  the supported Python versions, CodeQL status, the OpenSSF Scorecard,
  and a self-hosted coverage badge. A brand mark fronts the README header and the site header.
- Phase 9 closed with the showcase pass: the README's first screen runs
  the deterministic pipeline and pins its exact output ("See it in one
  command"), with the demo screencast GIF in the hero and the deep
  section referencing it in prose so the animation is fetched once per
  page view; the block's determinism claim is verified, not asserted —
  the released wheel prints the pinned text byte-for-byte. A branded
  1280x640 social preview card (`docs/assets/social-preview.png`) is
  committed with its regenerator (`scripts/social_preview/`, Playwright
  screenshot of a committed HTML layout). The repository metadata
  states the shipped scope — description, fifteen topics, Discussions
  enabled — and the roadmap marks all nine phases completed. Uploading
  the card to GitHub's Social preview slot is the one remaining
  owner-side UI step (the REST API does not accept social-preview
  uploads).

### Demo

`make demo` runs the entire pipeline — seeded generation, validation,
feature engineering, a three-model backtest, a five-step forecast — and
writes every artifact under `data/demo/`. The run is deterministic, so it
doubles as an install smoke test.

### Security

CodeQL analysis and a scheduled pip-audit scan run on every push and week;
workflow permissions are pinned to `contents: read`; `SECURITY.md` documents
the reporting path; Docker images run unprivileged. The OpenSSF Scorecard
runs weekly (and on push) with results published to the Scorecard API and
uploaded to the Security tab as SARIF — the public badge reads the
published results, and the workflow itself is a supply-chain check subject
(`keyless-OIDC` auth, `persist-credentials: false`, top-level
`read-all`).

#### The 0.20.0 serving audit

A later pass re-audited the serving API as an attacker-facing surface
rather than a library wrapper. Four security findings, each reproduced
on `0.19.0` before the fix and each pinned by a regression test that
fails on the old code:

| Finding on `0.19.0` | Reproduction | Fix |
| --- | --- | --- |
| `model_params` reached constructors unfiltered, LightGBM `extra_params` forwarded verbatim to `lightgbm.train` | `extra_params` with a file-path parameter answered 200 | `forecastforge.serving.params` allowlist with types and bounds; 422 otherwise; published by `GET /v1/models` |
| No request-body limit; the row cap ran after full JSON decoding | — (design gap) | pure-ASGI limit before parsing, `FORECASTFORGE_SERVING_MAX_BODY_BYTES` |
| Registry names unvalidated on lookup | `ModelRegistry.show("..")` parsed `<root>/../model.json` | name validated on every lookup; 404 over HTTP |
| Verified artifact re-read from disk before restore | artifact swapped after `verify()` was served | hash one buffer, restore that buffer (`model_from_json`) |

Robustness findings fixed in the same release: `season=2.5` and
`window=2.5` answered 500 (crash inside predict), statsmodels refusals
answered 500, malformed registry records leaked `KeyError`, and the
README's runnable `curl` example answered 422.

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

`forecastforge.evaluation.scaling` prices the machinery: wall-clock medians
over timed repetitions after a warm-up, with the environment — interpreter,
platform, numpy/pandas versions — pinned in the report so numbers are
comparable on their own terms. Three measurements: the feature pipeline's
throughput over series of growing length, the backtester's cost per
walk-forward fold on one fixed series (folds reported as measured, never
as requested), and per-model fit+predict latency across the shared
catalog — the number the serving API's fit-per-request cost (ADR 0002) is
made of. Models whose extra is not installed are listed as *not
installed* rather than silently dropped, and a fast mode
(`make performance-fast`) runs in seconds as a CI gate in the
benchmark-smoke job, next to the demo-page smoke that builds the
interactive page in a scratch directory so a schema or determinism break
fails CI like any other gate.

`forecastforge.evaluation.market_scaling` repeats the same three
measurements over **real market history** — SPY, QQQ, and GLD daily
closes through the cached Yahoo connector — so the performance story
covers the data the library is meant for and not only the data it ships.
Every measurement pins its data exactly the way the market benchmark
does: rows, window, fetch date, and the SHA-256 of the exact frame (the
same digest formula, so one frame carries one digest in both reports).
The fold layout resolves once per run, so per-fold costs are comparable
across symbols; unavailable models are listed as *not installed* rather
than dropped; and the test suite runs network-free through an injected
stub loader — the market benchmark's own pattern. The measurement
helpers are public (`feature_pipeline`, `feature_matrix`,
`build_backtest_models`, `time_callable`), so the synthetic and
real-market numbers measuring the same code paths is visible in the
import graph, not asserted in prose.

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

- 876 collected tests (821 before this release; the scoring surface adds 55), run on Python 3.12 and 3.13, over 72 typed source modules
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
  measures the whole source tree — now publishes its 96% total as a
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
| `v0.13.0` | the project becomes easier to see and to price: the performance report (`forecastforge.evaluation.scaling` — pipeline throughput, cost per fold, per-model latency, environment pinned) and the docs site's first interactive page (`forecastforge.evaluation.demo` — a seed-pinned backtest rendered client-side, dependency-free JavaScript, byte-stable regeneration) |
| `v0.14.0` | the performance story moves from synthetic to real: the same three scaling measurements run over SPY, QQQ, and GLD daily closes with the frames pinned by SHA-256 (`forecastforge.evaluation.market_scaling`, `make performance-market`), and the interactive demo carries an animated walkthrough in the README (`docs/assets/demo_screencast.gif`, captured by the committed `scripts/demo_screencast.py`) |
| `v0.15.0` | phase 9 closes — the showcase, documentation, and community-onboarding phase: the README's first screen runs the deterministic pipeline and pins its exact output, the demo screencast moves to the hero, a branded 1280x640 social preview card joins the committed assets (regenerable from `scripts/social_preview/`), the GitHub description and topics state the shipped scope, Discussions is enabled, and the roadmap reads all nine phases completed. No library code changes — the package surface, tests, and dependencies are exactly 0.14.0's |
| `v0.16.0` | uncertainty quantification ships: split-conformal prediction intervals calibrated on the walk-forward backtester's own residuals — the contract's reserved `predict_interval` implemented once for every model through a wrapper (ADR 0008), finite-sample-corrected per-step widths, a strict attainability guard at the `n/(n+1)` ceiling, calibration-coverage diagnostics that keep the exchangeability caveat visible — plus the OpenSSF Scorecard workflow and its public badge, and the stale CHANGELOG link block repaired |
| `v0.17.0` | the uncertainty boundary's last deliberately-open item closes: the conformal wrapper serializes — the inner model's record and the per-step calibration scores round-trip through the registry serialization, digest-stable for the pins — so a fitted wrapper can be pinned, registered, and served like any baseline, and a registered conformal model now serves its prediction intervals over the registry-backed API with `interval_level` and `interval_coverage` quoting the honest numbers next to the bounds (ADR 0008 amended); the flat catalog, the benchmarks, and the stateless surface deliberately unchanged |
| `v0.18.0` | the exchangeability caveat gets its fix: block calibration (ADR 0009) — complete blocks of consecutive calibration folds become the exchangeable units, each scored by its maximum absolute residual, and the same finite-sample conformal quantile runs over the block scores; on the acceptance fixture split conformal measures ~0.83 against a nominal 0.90 and `b=3` measures ~0.91 on the same origins at ~23% wider bands, one counting argument, no randomness, no mutable state, and the serialization plus registry-served interval provenance carry it unchanged |
| `v0.20.0` | a fresh audit of the shipped HTTP surface, every finding reproduced against `0.19.0` first: `model_params` pass a per-model allowlist with bounds (LightGBM's verbatim `extra_params` are no longer reachable from an unauthenticated body) and `GET /v1/models` publishes it; request bodies are capped before parsing; registry lookups are confined to the root (`..` resolved outside it); registry-backed serving restores exactly the bytes it hashed (the verify-then-reread window closed); fractional hyperparameters and estimator refusals answer 422 instead of 500; the RSS metric reports current memory, with the peak separate; and the suite and `mypy --strict` pass on Windows |
| `v0.19.0` | the intervals get scored, not just trusted: the proper scoring rules ship in `forecastforge.evaluation.scoring` — pinball loss (the M4/M5 quantile metric), the interval/Winkler score of Gneiting & Raftery 2007 (a calibrated band scores its width, a miss pays `2/alpha` times its distance beyond the edge), CRPS approximated from a quantile grid by trapezoid-integrating twice the pinball loss, and the two-tail coverage breakdown — every rule tested against hand-computed literals including the degenerate and uniform CRPS closed forms, plus the scoped `uv.lock` fix that makes `make typecheck` work in the locked dev environment again |

`0.19.0` is live on PyPI; its wheel and sdist SHA-256 digests
(`4528f362…`, `09efb47f…`) are byte-identical to the `SHA256SUMS`
attached to the GitHub Release, and the PyPI simple index publishes both
artifacts through Trusted Publisher. The chain has now carried `v0.4.0`
through `v0.19.0` — eighteen releases — without manual intervention. The
released wheel was installed into a fresh venv from PyPI and exercised
the new surface end to end: the four scoring rules returned their
hand-computed literals (pinball 1.8, interval score 64, degenerate CRPS
4, the tail-split breakdown), and the distribution rebuilt from the clean
tag hashed identically to the published artifacts.

`0.17.0` added one gate story, recorded for what it teaches: the release
commit went red on CI's format check — not on code, but on the fenced
Python example this release added to `docs/intervals.md`, because ruff
formats markdown code blocks and the local pre-flight had scoped the
format check to `src` and `tests` while CI checks the whole tree. The
release chain itself (distribution build, verification, attach, and the
PyPI publish) was green on the first run, so the release was never
blocked; the comment-alignment fix landed one commit after
the tag, and the whole-tree scope is the lesson — 16 of 16 checks green
on the fix commit. The sdist that ships carries the pre-fix example, a
cosmetic difference worth stating precisely: the published wheel contains
no docs at all, and the report keeps the release pinned to the exact
bytes both registries verified.

`0.16.0` had its own upstream-drift gate story, honestly recorded: the
feature commit went red on the unlocked CI legs — opentelemetry 1.46.0
(pulled in by fastapi 0.165's `opentelemetry-api` dependency, freshly
resolved on PyPI that day) deprecated its `_logs` shim at import time,
and the strict `filterwarnings=error` policy turned it into a collection
error — while the locked leg stayed green the whole time, the lockfile
doing exactly its job. The fix was a message-scoped ignore filter, the
codebase's third, each commented for removal. The new Scorecard workflow
had its own parse failure caught the same way (`permissions: read` is
not a valid top-level value; `read-all` is), and both fixes were
verified green before the tag was cut.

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

`0.13.0` returned to the clean pattern, now at its largest size: all
18 checks on the release commit — CI on both interpreters, the locked
leg, the all-extras leg, the serving-image and registry smokes, the
benchmark smoke with its two new reporting-tool gates (the scaling
report's fast mode and the demo generator's scratch-directory build),
CodeQL, pip-audit, the Release build with its smoke tests and
`SHA256SUMS`, and the PyPI publish — were green on the first attempt
of every workflow, and the docs deploy carried the new interactive
demo and performance pages live at their URLs on the same push.
`0.14.0` kept the pattern: 18 of 18 checks on the release commit
`786a796`, every workflow green on its first attempt, the docs deploy
carrying the real-market performance page, its figure, and the demo
walkthrough GIF live at their URLs on the same push. `0.15.0` kept it
again at the same size — 18 of 18 checks on the release commit
`5aa4d7a`, every workflow green on its first attempt — with no library
code changed, so the release exercises the chain itself, not the
package.

## 4. Verification evidence

| Claim | Evidence |
| --- | --- |
| CI green | 19 of 19 checks on the release commit `89ba9cc` — CI on both interpreters, the locked leg, the all-extras leg, the serving-image and registry smokes, the benchmark smoke, CodeQL, pip-audit, the Scorecard analysis, the pages deploy, the coverage-badge update, the Release build, and the PyPI publish — every workflow green on its first attempt |
| PyPI publication | `https://pypi.org/pypi/forecastforge/json` lists `0.19.0` with wheel and sdist, classifier `Development Status :: 4 - Beta`, and the simple index carries both artifacts through Trusted Publisher |
| Checksum integrity | PyPI digests `4528f362…` (wheel) and `09efb47f…` (sdist) match the release `SHA256SUMS` exactly — verified against the JSON API, the downloaded `SHA256SUMS` asset, locally recomputed digests of both downloaded files, and a rebuild from the clean tag that hashed identically |
| Wheel layout | CI installs the built wheel into a clean venv, imports it, and runs `forecastforge --version`; the released `0.19.0` wheel was additionally installed into a fresh venv from PyPI and exercised end to end — the four scoring rules answered their hand-computed literals (pinball 1.8, interval score 64, degenerate CRPS 4), reporting version `0.19.0` |
| Full-environment behaviour | the all-extras job runs all 876 collected tests with statsmodels, lightgbm, matplotlib, and fastapi installed |
| Docs build | `mkdocs build --strict` fails on any broken link; the strict build is green, and the deployed site was fetched after the release to confirm the performance page, its figure, and the ADR pages live at their URLs (HTTP 200) |
| Benchmark honesty | both published tables report naive as the tie-winner and explain why; the market report additionally pins its data frames by SHA-256 |
| Coverage badge | `badges/coverage.json` on main, generated from the all-extras leg's coverage XML and rendered by shields.io (96% at this release); the 85% gate sits beneath it |
| Locked resolution | `uv sync --locked` installs the committed `uv.lock` in a pristine environment and the whole suite runs against it on every push; during `v0.6.1` it caught a version bump made without a re-lock, and `v0.7.0` adopted the fix — the re-lock now ships inside the release commit; at `0.12.0` the leg also revealed it had been silently drifting to the runner's newest interpreter, and now pins Python 3.12; at `0.16.0` the leg stayed green through an upstream deprecation that broke the unlocked legs — the lock is the environment the suite is tested against, and it held; at `0.19.0` the reverse lesson landed: the lock's `pandas-stubs 3.1.0` broke `make typecheck` locally while CI's pip-installed leg stayed green, and one scoped `uv lock --upgrade-package pandas-stubs` closed the divergence inside the release commit |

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
- **Three documented ignores.** The pytest filters for pyparsing's
  camelCase deprecation, for starlette's httpx-TestClient deprecation,
  and for opentelemetry's `_logs`-shim deprecation (which broke the
  unlocked legs at `0.16.0`) are all message-scoped and commented for
  removal once the upstream libraries migrate.
- **Benchmark scope.** Closed in `0.6.0`; priced in `0.13.0`; re-priced
  on real closes in `0.14.0`. The synthetic report covers the
  deterministic generator and the real-market report covers SPY, QQQ,
  and GLD daily closes with the data frames pinned by SHA-256; the
  scaling report pins the environment its wall-clock numbers were taken
  on, and the market-scaling report repeats its measurements over those
  real frames with the same digest discipline. Residual scope: other
  asset classes and intraday cadences are unmeasured, and the
  overlapping-folds caveat keeps the real-market verdicts descriptive
  rather than inferential; absolute scaling numbers transfer nowhere —
  the ratios (cost per fold, throughput slope, model-to-model latency)
  are the durable part.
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
- **Uncertainty boundary.** The conformal intervals' coverage guarantee
  is exchangeability-based, and `0.18.0` addresses the caveat at its
  source: block calibration (ADR 0009) changes the exchangeable unit to
  complete blocks of consecutive folds scored by their maximum residual —
  on the acceptance fixture, split conformal's ~0.83 empirical coverage
  against a nominal 0.90 becomes ~0.91 at ~23% wider bands, both numbers
  pinned by a test. The wrapper's fitted state (since `0.17.0`) travels
  the registry's digest-pinned path, with `interval_level` and
  `interval_coverage` quoting the honest numbers next to the served
  bounds. Remaining scope: EnbPI-style bootstrap aggregation and adaptive
  conformal inference stay rejected with recorded reasons (no random
  state, no mutable level behind a pinned artifact); the acceptance
  fixture's residuals remain autocorrelated, so block exchangeability is
  a defended approximation, not a theorem. Since `0.19.0` the bands are
  also scored, not just trusted: the proper scoring rules
  (`forecastforge.evaluation.scoring` — pinball, interval/Winkler, CRPS
  from a quantile grid) and the two-tail coverage breakdown rank bands by
  sharpness at equal coverage, so the lazy-band hiding spot coverage
  alone affords is closed; each rule is a pure function over plain
  arrays, tested against hand-computed literals and the CRPS closed
  forms, and scores anything that emits bounds — the calibrator, its
  registry artifact, or a third-party forecaster.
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
| Engineering & packaging | A− | src layout honoured by the wheel, strict typing, honest annotations, and uncertainty quantification that reuses the audited evaluation stack instead of a second scorer |
| Command-line interface | A− | ten deterministic subcommands on a shared option set |
| Documentation | A | 42 strict-built pages, live site, first interactive page with byte-stable regeneration and an animated walkthrough in the README hero, pinned-output quickstart, thirteen-badge README, brand mark, social preview card with its regenerator, nine accepted ADRs, shipped-surface serving/monitoring/registry/interval docs with the measured block-coverage table |
| Security | A− | CodeQL, scheduled pip-audit, OpenSSF Scorecard with a published badge and SARIF in the Security tab, pinned permissions, unprivileged image |
| Release engineering | A | tag → GitHub Release → PyPI, OIDC, checksums verified |
| Deployment | A | two real images (CLI and serving API) smoke-tested in CI — the latter over real HTTP, including the registry-backed surface with a tampered-artifact refusal — plus the scheduled monitoring job |
| Tracking | A | digest-pinned run store (ADR 0004) and model registry (ADR 0005): frozen records, stage pointers, byte-level verification, `runs`/`registry`/`--track` CLI |
| Quality assurance | A | 876 collected tests (821 → 876; the scoring surface carries 55 of the new items), two interpreters, all-extras and locked legs; coverage gated at 85% and badged; the scoring rules are tested against hand-computed literals and the CRPS closed forms, and the interval surface's serialization refusals and both coverage numbers are tested as firmly as its round trip |
| **Overall** | **A** | production-ready for its declared scope — offline evaluation, stateless and registry-backed serving with its deployment path, scheduled batch monitoring over synthetic and served data with webhook delivery, digest-pinned experiment tracking with a model registry, performance measured (not claimed) on both synthetic and real-market data, and uncertainty quantification whose exchangeability caveat has a measured fix shipped inside the same interface and whose bands are now ranked by proper scoring rules rather than trusted on coverage alone — the serving, monitoring, and uncertainty boundaries are closed, and all nine roadmap phases, including the showcase phase, are completed |
