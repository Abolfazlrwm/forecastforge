# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.20.0] - 2026-12-06

A security and robustness release for the serving API and the registry,
from a fresh audit of the shipped HTTP surface. Every defect below was
reproduced against `0.19.0` before it was fixed, and each fix carries a
regression test that fails on the old code.

### Security

- **`model_params` pass a serving parameter policy.** The stateless
  `POST /v1/forecast` route handed caller-supplied `model_params` straight
  to model constructors. That included LightGBM's `extra_params`, which
  the library forwards verbatim to `lightgbm.train` — native parameters
  that name files on the server among them — and unbounded cost knobs
  (`num_boost_round`, ARIMA orders, seasonal state counts) on an
  unauthenticated route. The new `forecastforge.serving.params` module
  allowlists each model's servable parameters with types and bounds;
  anything else is HTTP 422 naming the parameter and what is accepted.
  Library callers constructing models directly are unaffected.
- **Request-body size limit.** Uvicorn imposes no body limit and the row
  cap ran only after pydantic had decoded the whole payload. A pure-ASGI
  middleware now enforces `FORECASTFORGE_SERVING_MAX_BODY_BYTES`
  (default 32 MiB) before any JSON is decoded — from `Content-Length`
  when declared, on the streamed bytes otherwise — answering HTTP 413.
- **Registry lookups are confined to the registry root.**
  `ModelRegistry.show` / `load` / `promote` validated the model name only
  at registration, so `GET /v1/registry/{name}` resolved `..` (and, on
  Windows, backslash paths) outside the root. Names are now validated on
  every lookup; an invalid name is HTTP 404.
- **Registry-backed serving restores exactly the verified bytes.** The
  serve path re-hashed the artifact and then re-read the file to
  deserialize it, so the bytes served were not guaranteed to be the bytes
  verified — contradicting the documented "never drifts between audit and
  serve" guarantee. The artifact is now hashed once and restored from that
  same buffer through the new `forecastforge.registry.model_from_json`; a
  swap between the reads is refused as drifted (HTTP 500).

### Fixed

- Fractional or boolean integer hyperparameters (`season=2.5`,
  `window=2.5`, `horizon=True`, ...) passed the constructors' `<= 0`
  checks and crashed later inside `fit` / `predict` with an unrelated
  `TypeError` — HTTP 500 through the API. Constructors now reject them
  with `DataValidationError` (NumPy integers remain accepted).
- An estimator refusing the history or a parameter combination during the
  fit (statsmodels' `ValueError`, `LinAlgError`) answered HTTP 500; it is
  now HTTP 422 naming the model and the estimator's reason.
- A malformed registry record surfaced as a bare `KeyError`; it is now a
  `TrackingError` naming the file (HTTP 500 with that message on the
  listing route), and a stage pointing at an unregistered version is a
  `TrackingError` rather than a `KeyError`.
- `ff_process_rss_bytes` published `ru_maxrss` — a peak, not the current
  footprint, and scaled wrongly on macOS. It now reports current resident
  memory from `/proc/self/statm`; the high-water mark is published
  separately as `ff_process_peak_rss_bytes`. The call is platform-guarded,
  which also makes `mypy --strict` pass on Windows.
- `RequestLogWriter.append` serializes appends with a lock, so concurrent
  requests can never interleave a multi-megabyte record into an
  unparseable line (defensive: not reproduced on the audit machine).
- The benchmark and scaling reports drew their figures through `pyplot`,
  which instantiates the platform GUI backend (Tk on a Windows desktop)
  just to save a PNG and is unsafe off the main thread; on Windows the Tk
  objects were finalized from another thread and failed unrelated tests
  under the strict warning policy. Figures are now built with
  `matplotlib.figure.Figure`, which renders through Agg and holds no
  global state.
- A CLI test compared the reported output path with a hard-coded `/`,
  failing on Windows.
- The README's runnable `curl` example (and the request example in
  `docs/serving.md`) asked `seasonal_naive` for a 5-period season over a
  3-row history and answered HTTP 422; both now use a payload verified to
  return 200.
- The changelog's link table had no `[0.19.0]` entry and compared
  `[Unreleased]` from `v0.18.0`.

### Added

- `GET /v1/models` publishes each model's servable parameters
  (`parameters`: kind, bounds, choices, nullability), so clients discover
  the envelope instead of probing it.
- `FORECASTFORGE_SERVING_MAX_BODY_BYTES` setting (`ServingSettings.max_body_bytes`).
- `forecastforge.registry.model_from_json` — restore a model from JSON
  text already in memory.

### Changed

- `POST /v1/forecast` now refuses `model_params` the policy does not list
  (HTTP 422). Clients that sent LightGBM `extra_params`, or `horizon`
  inside `model_params` (previously silently ignored), must drop them.
  This is the only behaviour change for well-formed requests.

## [0.19.0] - 2026-12-05

Coverage alone cannot rank two interval forecasts — a lazy 90% band and a
sharp 90% band can both cover at 90%, and the lazy one hides behind the same
number. `0.19.0` closes that gap with the three proper scoring rules the
probabilistic-forecasting literature treats as standard, aimed squarely at
the conformal surface `0.16.0`–`0.18.0` built: a band now has to earn its
score, not just its coverage. Each rule is a pure, array-in/array-out
function with its convention stated in the docstring (every one of these
has at least two incompatible forms in the wild), and each is tested
against hand-computed literal values — including the CRPS closed forms for
the degenerate and uniform predictive distributions.

### Added

- **Proper scoring rules** (`forecastforge.evaluation.scoring`, re-exported
  from `forecastforge.evaluation`):
  - `pinball_loss(y_true, y_quantile, tau)` — the proper rule for a single
    quantile forecast and the M4/M5 quantile-track metric, with the
    documented `rho_tau(u) = u * (tau - 1{u < 0})` convention. At
    `tau = 0.9` an under-prediction costs nine times an over-prediction of
    the same size, which is exactly the asymmetry a 0.9-quantile promises.
  - `interval_score(y_true, lower, upper, level)` — the interval score of
    Gneiting & Raftery (2007), the functional much of the applied
    literature calls the Winkler score. A calibrated band scores its mean
    width; every miss pays `2 / alpha` times its distance beyond the edge
    (twenty per unit at level 0.9). Returns an `IntervalScore` bundle with
    the mean score, realized coverage, mean width, `level`, `alpha`, and
    the sample count, plus `as_dict()`.
  - `crps_from_quantiles(y_true, quantiles, taus)` — the continuous ranked
    probability score approximated from a `(n, k)` grid of predictive
    quantiles: twice the pinball loss integrated over the probability
    scale with the trapezoid rule. Exact for piecewise-linear quantile
    functions, converging to the true CRPS as the grid refines toward 0
    and 1; guards reject an unsorted, out-of-range, or single-level grid
    rather than return a silently wrong integral.
  - `coverage_breakdown(y_true, lower, upper)` — coverage split into its
    two failure directions (`inside_pct`, `below_lower_pct`,
    `above_upper_pct`), because 80% coverage with every miss above the
    upper bound is a biased band, not a calibrated one. Boundary outcomes
    count as inside, matching `interval_coverage`.
- **A worked, measured docs section**: [intervals.md](docs/intervals.md)
  gains "Scoring the intervals" with the seed-3 demo numbers — level-0.8
  bands on 16 origins score 9.506 against a mean width of 8.975, the
  0.531 difference being the `2 / alpha` price of exactly two misses, one
  per tail — and the implied-quantile-grid recipe that reads a symmetric
  band's edges as marginal quantiles to feed the CRPS (1.4937 on the same
  folds). The API reference picks the module up as its own section.
- **55 new tests** (821 → 876): every rule against hand-computed
  literals, the sharpening property that motivates proper scoring in the
  first place, the degenerate/uniform CRPS closed forms, the
  truncated-grid arithmetic, the guard paths, and a wiring test that
  scores `ConformalCalibrator` bounds over a real backtest frame.

### Fixed

- **`make typecheck` works in the locked dev environment again.** The
  committed `uv.lock` pinned `pandas-stubs 3.1.0.261029`, whose
  `DataFrameGroupBy.apply` overloads reject the `include_groups=` kwarg
  the demo snapshot builder passes — CI's pip-installed leg resolved the
  newer stubs and stayed green while a developer's locked environment
  failed. The lock now carries `pandas-stubs 3.1.2.261202`, one scoped
  `uv lock --upgrade-package` command; the CI world and the locked world
  type-check identically again.

## [0.18.0] - 2026-12-05

The exchangeability caveat ADR 0008 stated gets its fix: block calibration.
Consecutive calibration folds are grouped into complete blocks, each block
is scored by its maximum absolute residual, and the same finite-sample
conformal quantile runs over the block scores — the exchangeable unit
becomes a block of consecutive forecasts, which a strongly mixing series
can actually defend. On the acceptance fixture, split conformal measures
about 0.83 empirical coverage against a nominal 0.90; block calibration at
`b=3` measures about 0.91 on the same origins, at roughly 23% wider bands.
One counting argument, no randomness, no mutable state — and the whole
0.17.0 surface (serialization, registry-backed serving with interval
provenance) carries it unchanged.

### Added

- **Block calibration**
  ([ADR 0009](docs/adr/0009-conformalize-dependent-residuals-with-blocks.md)):
  `ConformalCalibrator` (constructor and `from_backtest`) takes `block` —
  an integer of at least two; `None` keeps plain split conformal exactly
  as 0.16.0 shipped it. Block mode stores the residuals in fold order
  (the order the blocks read), drops a trailing partial block rather than
  mix a shorter unit into the exchangeable set, exposes `block` and
  `n_blocks`, and resolves the attainability guard at the `m/(m+1)`
  ceiling of `m` blocks — the strict error names blocks, and the lenient
  degradation note names the largest observed block score. `diagnose()`
  gains `block` and `n_blocks` with coverage `k / m`; `summary()` gains an
  `n_blocks` column.
- **The wrapper's `block` parameter** (`forecastforge.models.conformal`):
  `ConformalForecaster(..., block=b)` calibrates on block units and
  validates the block length at construction. Serialization carries it in
  `config.block`; a 0.17.0 record without the key loads as split
  conformal, and a block record's fold-ordered scores rebuild identical
  block maxima on restore — digest-stable and registry-pinnable.
- **An acceptance test that pins the fix**: one backtest result, two
  calibrators, the same 143 fresh origins — split measures in [0.78,
  0.88], block measures in [0.88, 0.99] and strictly above split, so the
  numbers the docs quote cannot regress silently.

### Changed

- `summary()` returns an `n_blocks` column (`None` in split mode) and
  `diagnose()` includes `block` / `n_blocks` — additive shape changes.
- Docs: [intervals.md](docs/intervals.md) gains the block-calibration
  section with the measured coverage table and the width trade;
  [ADR 0009](docs/adr/0009-conformalize-dependent-residuals-with-blocks.md)
  records the decision and the rejected alternatives (EnbPI bootstrap
  aggregation, adaptive conformal inference); ADR 0008's status points to
  it.

## [0.17.0] - 2026-12-05

ADR 0008's recorded follow-up ships: the conformal wrapper serializes, so a
fitted wrapper can be pinned, registered, and served like any baseline — and
a registered conformal model now serves its prediction intervals through the
registry-backed API, with the coverage level and the calibration-set coverage
quoted next to the bounds. The last deliberately-open item of the uncertainty
boundary is closed; the flat model catalog, the benchmarks, and the stateless
surface are deliberately unchanged.

### Added

- **Wrapper serialization** (`forecastforge.models.conformal`):
  `ConformalForecaster` implements `to_dict` / `from_dict` and carries
  `supports_serialization = True`. The record keeps the baselines'
  contract — `config` for the constructor, `state` for the fitted state —
  with the inner model's own record nested under `state["inner"]`
  (restorable through the shared catalog) and the per-step calibration
  scores under `state["scores"]`. A wrapper around a model that does not
  support the JSON round trip (ETS, ARIMA, LightGBM) refuses to serialize
  rather than write an unrestorable record. The serialization is
  digest-stable: a given fitted state hashes to the same SHA-256 on every
  save, which is what the registry pins.
- **Served interval provenance** (`forecastforge.serving`):
  `RegistryForecastResponse` gains `interval_level` and
  `interval_coverage` — the coverage level the served bounds answer at
  and the calibration-set coverage `k / n` behind it, from the
  calibrator's `diagnose()`. The exchangeability caveat is now
  machine-readable: the honest number travels with the bounds, and a
  point-forecast artifact leaves all three interval fields unset.

### Changed

- The registry serialization resolves the wrapper through a dedicated
  wrapper map beside the flat model catalog
  (`forecastforge.registry.serialization._wrapper_catalog`): the
  catalog's `build` contract has no meaning for a wrapper whose first
  argument is another forecaster, and keeping the wrapper out means the
  benchmarks, the CLI model lists, and `GET /v1/models` stay exactly as
  they were. `save_model` and `load_model` dispatch through the union.
- `ConformalForecaster.from_dict` re-validates the restored state through
  the calibrator's own rules (equal-length, finite, sorted scores) and
  refuses records that name an unknown inner model, disagree with the
  inner model's horizon, or do not cover every horizon step exactly once.
- Docs: [intervals.md](docs/intervals.md) documents the record shape, the
  refusals, and the digest discipline; [serving.md](docs/serving.md) and
  [registry.md](docs/registry.md) document the served interval fields and
  the stateless surface's point-forecast-only rationale; ADR 0008's
  status records the amendment.

## [0.16.0] - 2026-12-05

The model contract's oldest unkept promise is kept: `predict_interval`
exists on every `Forecaster` and `interval_coverage` has a producer. The
mechanism is split-conformal calibration on the walk-forward backtester's
own residuals — distribution-free, finite-sample, zero new dependencies —
and the CI fleet gains an OpenSSF Scorecard leg with its public badge.

### Added

- **Conformal calibration** (`forecastforge.evaluation.conformal`):
  `ConformalCalibrator` turns a `BacktestResult` into per-horizon-step
  half-widths — step `h` gets the finite-sample-corrected conformal
  quantile `k = ceil((n+1)(1-alpha))` of step `h`'s absolute residuals, so
  the widths grow with the horizon the way multi-step errors do. The
  calibrator answers any level from the same stored scores (`half_width`
  and `bounds` take an explicit level), exposes `summary()` (one row per
  step) and `diagnose()` (nominal level, quantile position,
  calibration-set coverage `k/n`, and any degradation), and refuses
  unattainable levels by default: with `n` scores the reachable ceiling is
  `n/(n+1)`, and a level beyond it raises `DataValidationError` naming the
  ceiling rather than publish a number the math does not support —
  `strict=False` falls back to the largest observed score and records the
  degradation. The guarantee's honest limit is stated where the numbers
  are read: exchangeability of the residuals, which autocorrelated series
  bend, making the stated coverage approximate — reported, not hidden
  ([ADR 0008](docs/adr/0008-conformalize-with-walk-forward-residuals.md)).
- **The conformalized wrapper** (`forecastforge.models.conformal`):
  `ConformalForecaster` wraps any forecaster, runs the audited walk-forward
  backtester at fit time to collect the inner model's honest residuals,
  calibrates from them, and then behaves like every other model — the
  point forecast is exactly the inner model's, `predict_interval` wraps it
  with the calibrated bounds, `supports_intervals` is finally True for a
  shipped class, and `clone()` clears the calibration state so a twin
  refits from scratch. One implementation covers the baselines, the
  statistical models, and the gradient booster alike; per-model interval
  code would have had to be written, reviewed, and kept correct N times.
  Serialization stays opt-out (`supports_serialization` False) until the
  score arrays' JSON shape is tested. `forecastforge.models` re-exports
  the wrapper through a PEP 562 module `__getattr__` — the models↔evaluation
  import cycle is real, and eager both ways would deadlock (the same lazy
  pattern the serving package uses for its optional FastAPI boundary).
- **Interval documentation** ([docs/intervals.md](docs/intervals.md)): the
  mechanism, a runnable walkthrough whose printed numbers come from the
  documented command, the guarantee and where it bends, direct-calibrator
  usage for backtests that scored several models, and the design notes.
  `mkdocs` nav gains the page and ADR 0008; the API reference covers the
  new module; the README's feature tour gains a "Prediction intervals"
  section.
- **OpenSSF Scorecard** (`.github/workflows/scorecard.yml`): the repository
  is scored weekly (and on push) against the supply-chain checks — token
  permissions, pinned dependencies, release provenance, code review — with
  results published to the Scorecard API and uploaded to the Security tab
  as SARIF, and the public badge added to the README next to CodeQL. The
  workflow runs with `permissions: read` at the top level and grants
  `id-token: write` only to the analysis job, which is the keyless-OIDC
  boundary the action documents; no stored PAT anywhere.
- **Dependabot Actions bumps merged**: the github-actions group (PR #32)
  was squash-merged after a fully green CI run, keeping the fleet current.

### Changed

- The evaluation package exports `ConformalCalibrator`, `quantile_index`,
  and `validate_level`; the models package lazy-exports
  `ConformalForecaster`. Both `__init__` docstrings describe the new
  surface and the lazy boundary.
- The CHANGELOG's release link block, stale since 0.4.0, now carries a ref
  for every release through this one.

## [0.15.0] - 2026-12-03

Phase 9 — showcase, documentation, and community onboarding — closes with
this release. No library code changes: the package surface, its tests, and
its dependencies are exactly 0.14.0's, and the version bump is metadata so
the release chain can pin the showcase artifacts. Every visitor-facing
surface now states what shipped instead of what was planned.

### Added

- **Quickstart hero** ("See it in one command"): the README's first screen
  now shows the deterministic pipeline command and its exact output — the
  600-row synthetic series, the 348-fold walk-forward backtest, and the
  metrics table — captured from a real run and pinned as text, so the
  block cannot drift from what the command prints. The note under the
  table explains why the naive forecaster's directional score of 0.0 is
  the metric's documented honest zero rather than a defect, and points to
  the no-install interactive demo for visitors who would rather watch
  than install. The demo screencast GIF moved from deep in "What works
  today" to the hero; the deep section now references it in prose, so the
  533 KB animation is fetched once per page view instead of twice.
- **Social preview card** (`docs/assets/social-preview.png`, 1280x640):
  the branded share image GitHub renders behind repository links — logo,
  wordmark, the one-line scope statement, and the coverage/ADR chips on
  the site's indigo gradient. Regenerable with the committed
  `scripts/social_preview/render.py` (Playwright screenshot of the
  committed `card.html`, the same headless-browser technique as the demo
  screencast). Uploading it to GitHub remains a one-time owner-side UI
  step (Settings → General → Social preview); the REST API does not
  accept social-preview uploads, so it is documented here rather than
  automated.

### Changed

- **Repository metadata states the shipped scope.** The GitHub
  description no longer ends with "experiment tracking, serving, and
  monitoring are planned" — all three shipped in 0.8.0–0.12.0 — and now
  names digest-pinned tracking, the model registry, the stateless
  serving API, and scheduled drift monitoring alongside the offline
  evaluation scope. Seven topics were added (`mlops`, `fastapi`,
  `model-serving`, `experiment-tracking`, `model-registry`,
  `model-monitoring`, `drift-detection`) alongside the original eight,
  and GitHub Discussions is enabled for questions and ideas — the
  README's Support and Community section already pointed there.
- **Roadmap phase 9 marked completed.** The phase row carries the
  concrete deliverables — quickstart hero, social preview card,
  discussions, the existing issue/PR templates, and the docs site — and
  the roadmap paragraph now reads that all nine phases are completed.
  The "public showcase site remains planned" sentence is replaced by the
  statement that the public-facing surfaces are the showcase.

## [0.14.0] - 2026-12-03

The performance story moves from synthetic to real, and the docs site
gains motion. The same three scaling measurements — feature-pipeline
throughput, backtest cost per fold, and per-model fit+predict latency —
now run over real market history, and the interactive demo carries an
animated walkthrough in the README. No dependency changes; the market
measurements ride the existing `[data]` extra and are network-cached.

### Added

- **Real-market performance** (`forecastforge.evaluation.market_scaling`,
  `python -m forecastforge.evaluation.market_scaling`,
  `make performance-market`): the scaling measurements repeated over
  SPY, QQQ, and GLD daily closes fetched through the optional Yahoo
  Finance connector. Every measurement pins its data the market
  benchmark's way — rows, window, fetch date, and the SHA-256 of the
  exact frame (same digest formula, so one frame carries one digest in
  both reports) — and unavailable models are listed as not installed
  rather than dropped. Writes `docs/assets/market_performance.md` and a
  two-panel figure; the test suite runs network-free through an injected
  stub loader, and the fold layout is resolved once per run so per-fold
  costs are comparable across symbols.
- **Animated walkthrough** of the interactive demo
  (`docs/assets/demo_screencast.gif`): the README and the landing page
  now show the demo moving — fold scrub, model switches, the per-step
  error view — captured by the committed
  `scripts/demo_screencast.py` driving the page's own controls in a
  headless browser (Playwright + Pillow, no video encoder), so the GIF is
  one command to regenerate after a demo-page change.

### Changed

- The scaling module's measurement helpers are public now
  (`feature_pipeline`, `feature_matrix`, `build_backtest_models`,
  `time_callable`): the market report reuses them so the synthetic and
  real-market numbers measure the same code paths, and a reader can see
  that in the import graph rather than trusting it.
- The docs nav grows one entry — *Real-market performance* beside the
  other reports — and the synthetic performance page links it, so the
  two measurement sets read as one story.

## [0.13.0] - 2026-12-03

The project becomes easier to *see* and easier to *price*. Two new
reporting tools — both driven by the same production code paths the
benchmarks and the serving API run, both reproducible from a fixed seed —
join the documentation set, and the docs site gains its first interactive
page. No dependency changes; both tools ride the existing extras.

### Added

- **Performance report** (`forecastforge.evaluation.scaling`,
  `python -m forecastforge.evaluation.scaling`, `make performance`): wall-
  clock medians over repeats after a warm-up, pinning the exact environment
  (interpreter, platform, library versions) so numbers are comparable on
  their own terms. Three measurements: the leakage-safe feature pipeline's
  throughput over series of growing length, the walk-forward backtester's
  wall time as the fold count grows on one fixed series, and per-model
  fit+predict latency across the shared catalog — the number the serving
  API's fit-per-request cost (ADR 0002) is made of. The report writes
  `docs/performance.md` and a three-panel figure; models whose extra is
  not installed are listed as not installed rather than silently dropped.
  A fast mode (`make performance-fast`) runs in seconds as a CI gate.
- **Interactive demo** (`forecastforge.evaluation.demo`,
  `python -m forecastforge.evaluation.demo`, `make demo-data`): the
  documentation site's first click-through page. A seed-pinned synthetic
  series, a 12-fold walk-forward backtest over it, and the monitoring
  module's own PSI statistic are generated by the library, embedded into
  `docs/demo.md` as data, and rendered client-side by dependency-free
  JavaScript: switch models, scrub the fold slider, flip between the
  forecast view and the per-step error view, click a metric-table row to
  switch models, and read the drift badge — in both light and dark
  palettes. No network, no external JavaScript, no hand-written numbers;
  regenerating with the same arguments produces the same bytes, which is
  why the artifacts are committed.

### Changed

- The documentation nav grows two entries — *Interactive demo* beside the
  landing page and *Performance report* beside the benchmark pages — and
  the README and landing page link both.
- The benchmark-smoke CI job now also runs the scaling report's fast mode
  and builds the demo page in a scratch directory, so a schema or
  determinism break in either reporting tool fails CI like any other gate.

## [0.12.0] - 2026-12-03

The two boundary extensions the engineering report documented close, and
with them the library's declared MLOps loop is end-to-end: fit → track →
pin → register → **serve** → monitor → **deliver**. Nothing new to
install — both features ride the existing `serving` extra and the
stdlib.

### Added

- Registry-backed serving (ADR 0006): the serving API can now serve a
  **registered model's pinned fitted state**. Opt-in by configuration
  (`FORECASTFORGE_SERVING_REGISTRY`, with
  `FORECASTFORGE_SERVING_RUN_STORE` for a relocated run store); without
  the configuration the new routes answer HTTP 503 naming the setting.
  The surface: `GET /v1/registry`, `GET /v1/registry/{name}`, and
  `POST /v1/registry/{name}/forecast`, served by the new
  `forecastforge.serving.registry.RegistryService`. The request carries
  model selection only — a version number, a stage pointer, or the
  latest — never a history or parameter overrides: the served forecast
  is the artifact's own.
- **Serve-time verification.** Every registry-backed serve re-hashes
  the pointed-to artifact against both the registry pin and the run
  record's pin — the release-checksum discipline applied per request.
  A `drifted` or `missing` verdict refuses the serve with HTTP 500
  naming the verdict and the three digests, so an artifact can never
  drift between audit and serve. The response quotes the SHA-256 it
  served from, the run id, the artifact, and the stage it resolved.
- The model serialization format gains version 2 with a **`timeline`
  block**: the forecast origin and cadence `fit()` now records on every
  model, so a registry-backed forecast names the timestamps it
  continues. Version 1 artifacts still load (backward compatibility is
  tested); serving one is refused with HTTP 503 and a re-save /
  re-register message — a response never guesses a cadence. The
  timeline is derived only from what the digest pins.
- Four new serving errors with their HTTP mapping:
  `RegistryNotConfiguredError` (503), `RegistryResolutionError` (404),
  `RegistryIntegrityError` (500), `RegistryUnserveableError` (503).
  `/v1/health` now reports the registry state
  (`{"configured": ..., "models": ...}`), and `/metrics` grows
  `ff_registry_forecasts_total{model}` and
  `ff_registry_forecast_duration_seconds{model}` — the latter covering
  resolution, verification, and predict, the honest per-serve cost.
- Webhook alert delivery (ADR 0007): `forecastforge.monitoring.routing`
  ships `WebhookSink` — one generic HTTP sink that POSTs the alerts'
  JSON (the batch report's own `alerts` shape, plus package version and
  a send timestamp) anywhere a webhook works. stdlib-only, zero new
  dependencies. Delivery **never raises**: the outcome comes back as a
  `WebhookDelivery` (`delivered`, `status_code`, `attempts`, `detail`),
  retries are bounded (two attempts, one-second pause — the batch
  cadence is the real retry loop), and an empty alert list POSTs
  nothing.
- The monitoring batch job takes `--webhook-url` (overriding the
  `FORECASTFORGE_MONITORING_WEBHOOK` environment variable) and
  repeatable `--webhook-header NAME: VALUE`; the delivery outcome is
  echoed and pinned into `summary.json`, and the exit code still
  reflects the alerts, not the delivery.
- Two ADRs record the decisions: 0006 (registry-backed serving) and
  0007 (webhook alert routing).
- CI grows a `serving-image-registry` job: a second container runs with
  the registry env and a named volume, a fixture run store + registry
  is built inside the container with the image's own package, and the
  full path — health, listing, serve by stage, digest-pinned forecast,
  and the refusal of a tampered artifact (HTTP 500) — is proven over
  real HTTP.

### Changed

- `Forecaster.fit()` records the forecast origin and cadence (the
  timeline the v2 artifact format publishes); `clone()` deliberately
  does not carry it.
- The serving application factory is split into focused mount helpers
  (`_mount_registry_routes`, `_mount_error_handlers`,
  `_mount_observability_routes`) — behavior unchanged, OpenAPI now
  documents the three registry routes.
- Docs: ADR 0006 and 0007, a "Registry-backed serving" section on the
  serving page, a "Delivery: the webhook sink" section on the
  monitoring page, a "Serving a registered model" section on the
  registry page, the API reference for the two new modules, and the
  architecture status line — the serving and monitoring boundaries are
  now closed everywhere they were marked open.

## [0.11.0] - 2026-12-03

Phase 5 closes. The model registry — the second half the tracking ADR
deliberately left open — ships on the same discipline as everything
else: file-backed records, one digest formula, byte-level verification,
no server, no copied artifacts, no new dependency.

### Added

- The model registry (ADR 0005): `forecastforge.registry` — a
  file-backed set of named models (`ModelRegistry`, default
  `mlregistry/`, git-ignored) whose versions are **pointers** into the
  ADR 0004 run store: run id, artifact name, and the SHA-256 the run's
  frozen record already pinned. Nothing is copied; the run record stays
  the single source of truth. `verify()` re-hashes the pointed-to bytes
  and reports `verified` / `drifted` / `missing` — the release-checksum
  discipline applied to a model pointer. `promote()` moves the
  `staging` / `production` pointers; version blocks are append-only and
  registrations require a **finished** run, so a registration can only
  cite a frozen record.
- JSON round-tripping for the fitted baselines (ADR 0005's artifact
  story): `Forecaster` grows a `supports_serialization` flag, the four
  baselines implement `to_dict()` / `from_dict()` over their
  configuration and fitted state, and `registry.save_model` /
  `registry.load_model` round-trip a fitted model through one stable
  JSON file — the same fitted state hashes to the same SHA-256 on every
  save. The optional ETS/ARIMA/LightGBM models refuse the round trip
  with a clear error rather than writing a degraded record. The full
  path — fit, track, pin, register, verify, reload, predict — runs
  without a server, and reloaded models predict exactly what the
  originals did.
- A `registry` CLI subcommand (`registry list`, `registry show`,
  `registry register`, `registry verify`, `registry promote`) over the
  same option conventions as `runs`. `registry register` verifies as it
  registers; `registry verify` exits `0` only on `verified`, so a
  scripted audit can branch on the exit code.
- ADR 0005 records the decision: pointer-based over server-backed or
  copy-based registries, and why registration demands a frozen run.

### Changed

- Docs: the new [Model registry](https://abolfazlrwm.github.io/forecastforge/registry/)
  page, the `forecastforge.registry` API reference, ADR 0005, and
  reconciliation of the architecture, tracking, index, CLI, and README
  pages — phase 5 is now closed everywhere it was marked open.
- `pipeline --track`'s run records, the run store, and the registry
  share the `TrackingError` domain; nothing else changed on the
  tracking surface.

## [0.10.0] - 2026-12-03

Phase 5's first half ships — experiment tracking as a digest-pinned run
store — and the monitoring design's last rollout item closes: the batch
job can now run over what the API actually served. Both follow the same
discipline the rest of the library uses: one digest formula, opt-in
recording, auditable plain-text records.

### Added

- Experiment tracking (ADR 0004): `forecastforge.tracking` — a
  file-backed run store (`RunStore`, default `mlruns/`) whose runs
  record parameters, metrics, tags, data provenance, and artifacts.
  Data frames are pinned by `frame_digest`, the one SHA-256 formula
  the benchmarks, monitoring reports, and serving API quote; artifacts
  are copied into `artifacts/` and pinned by the SHA-256 of their
  bytes. `Run.finish()` freezes the record — further logging raises
  the new `TrackingError` — so a recorded run cannot drift after the
  fact. A crash leaves a readable `running` record instead of nothing.
  Core install, no server, no new dependency.
- A `runs` CLI subcommand (`runs list`, `runs show`) over the store,
  and a `--track` flag on `pipeline` that records the run end to end:
  the pipeline's parameters, the generated series' provenance digest,
  every model's metrics, and the summary table as an artifact.
  Run ids are UTC timestamps to microseconds plus a digest suffix, so
  they sort by creation time even within one second.
- ADR 0004 records the decision: file-backed digest-pinned directories
  over a tracking server or a SQLite store, and why.
- The served-history monitoring mode (ADR 0003's last rollout item):
  the serving API can append every `POST /v1/forecast` to a JSONL
  request log (`FORECASTFORGE_SERVING_REQUEST_LOG`; opt-in, the
  default records nothing and the stateless contract is untouched),
  and `pipelines.monitoring_report --request-log <path>` rebuilds the
  most recent served history, audits the rebuild against the
  `history_sha256` the response pinned, and cuts the same windows the
  synthetic mode cuts. A tampered, truncated, or short log fails the
  run before any statistic is computed.
- New tests across the chain: the recorder's opt-in behavior and
  digest round-trip, the served mode's audit and report output, the
  run store's lifecycle, freeze semantics, and malformed-record
  handling, and the CLI's `runs` commands and `--track` flow.

### Changed

- The landing page, README, architecture page, and API overview no
  longer describe tracking as a stub; the roadmap marks phase 5's
  tracking store as shipped with the model registry still open, and
  phase 7's container work as completed in v0.9.0.

## [0.9.0] - 2026-12-03

The designed phases become deployable: the serving API gets its own
container, compose service, and a CI job that exercises the real HTTP
surface; the monitoring machinery gets the deployment-side schedule the
ADR assigned to the deployment, with a calibrated alert threshold; and
the landing documentation stops describing phases 6 and 8 as future
work.

### Added

- Serving container (`docker/app/Dockerfile`): the stateless API image
  on the CLI image's pattern — unprivileged `forge` user, the `serving`
  extra, uvicorn bound to :8000 with one worker, and a `HEALTHCHECK`
  against `/v1/health`. No volumes and no stored state, matching the
  fit-per-request contract.
- A `serving` compose service (`docker-compose.yml`) exposing the API on
  `localhost:8000` with the documented environment overrides in comments.
- A CI `serving-image` job that builds the image, boots it, and
  smoke-tests the real socket: waits for `/v1/health`, lists the
  catalog, posts a seasonal-naive forecast and asserts the response
  shape and history digest, and checks the unknown-model 404 mapping.
- The monitoring schedule (ADR 0003's deployment half):
  `.github/workflows/monitoring.yml` runs nightly, executing
  `pipelines/monitoring_report.py` — a deterministic, offline batch job
  that scores the synthetic demo series with the drift monitor (PSI over
  stationary features: log-return and log-volume) and the performance
  monitor (the audited walk-forward folds), pins both windows by
  SHA-256, writes markdown reports plus a `summary.json`, and fails the
  run — the alert delivery channel — when any threshold is breached.
- The job's PSI bound is calibrated against the empirical null of its
  window sizes: 3,000 same-window permutations put the null median at
  0.071 (the docs' floor formula gives 0.073), p99.9 at 0.25, and the
  maximum at 0.265, so the job runs with `psi_max = 0.30`. The
  conventional 0.25 line is a ~1% false-positive rule at these sizes and
  would page nightly about once a year on unchanged data.
- `make monitoring-report` and `make serve` targets.
- `examples/04_serving_api.py`: both ADRs on one dataset — a POSTed
  forecast whose replay returns the byte-identical response (the
  stateless contract, checked), then the drift and degradation reports
  for the same history.
- `examples/05_serving_latency.py`: a latency benchmark over the real
  request path (parsing, validation, fit, predict, serialization) per
  model and history size, with the measured table published in the
  serving docs.
- Serving docs gained an "Observed latency" section: near-linear scaling
  in history length (~10 ms p50 at 500 rows, ~21 ms at 2,000, ~81 ms at
  10,000), baselines indistinguishable because the request path dominates
  at small sizes, measured on a named reference machine.

### Changed

- The landing page, README, and Dockerfile comments no longer claim
  serving, monitoring, or containers are future work; the FAQ counts the
  real test suite (586 tests).
- The monitoring docs gained a calibration section: the PSI bound must
  come from the noise floor of the deployment's own window sizes, and
  the null's heavy tail (not just the floor formula) decides the value.

## [0.8.0] - 2026-12-02

The designed phases become real code: the stateless HTTP serving API and
the batch monitoring machinery ship behind the documented ADR contracts,
so the roadmap's phases 6 and 8 close with the same audited discipline
the offline evaluation stack was built on.

### Added

- Serving (ADR 0002): a stateless HTTP API behind the new `serving`
  extra — `POST /v1/forecast` validates the carried history with the
  same `TimeSeries` contract the CLI enforces, constructs the requested
  model from the shared catalog, fits per request, and returns the
  forecast pinned by a history SHA-256. `GET /v1/models` lists the
  catalog with each model's extra requirement, `GET /v1/health` reports
  liveness, and the OpenAPI schema is generated from the pydantic
  contracts. The error mapping is mechanical: malformed history 422,
  unknown model 404, a model whose extra is not installed 503, and an
  oversize history 413 before any fit runs.
- Monitoring (ADR 0003): batch evaluation machinery in
  `forecastforge.monitoring` — the population stability index in plain
  NumPy (`psi`), a drift monitor whose reference window is pinned at
  construction (`drift`), degradation re-scoring through the audited
  walk-forward backtester (`performance`), reports that pin their inputs
  by the same SHA-256 formula the market benchmark uses (`provenance`),
  and threshold-based alert rules (`alerts`: PSI 0.25, MASE 1.5x,
  coverage 80%).
- A shared model catalog (`forecastforge.models.registry`) that maps
  every model identifier to its factory, defaults, and extra; the
  benchmark, the serving API, and the monitoring jobs all construct
  models from it, so the model set cannot silently diverge between
  evaluation and the phases built on it.
- Prometheus-format `/metrics` on the serving app — request counters,
  durations, and per-model forecast counters rendered in the standard
  exposition format with no monitoring client dependency.
- Request-scoped correlation IDs: the serving API stamps every request
  with an `X-Request-ID`, and `configs/logging.yaml` now carries
  `%(correlation_id)s` on every record.

### Changed

- The optional models raise the canonical
  `MissingOptionalDependencyError` (the type the data layer already
  uses) instead of `DataValidationError` when their extra is absent;
  the message is unchanged, and the serving API maps the error to 503.
- The benchmark's model set is built from the shared catalog; behavior
  is unchanged and pinned by tests.

## [0.7.0] - 2026-12-02

The planned phases get real designs: serving and monitoring are now
recorded architecture decisions with implementation plans, so the
roadmap's next phases start from a written contract instead of a blank
page.

### Added

- ADR 0002: forecasts will be served through a stateless HTTP API
  (FastAPI/uvicorn behind a `serving` extra) with fit-per-request
  semantics — every response is computed from the history the client
  sends, so no staleness, no artifact store, and the audit trail
  survives the network boundary intact.
- ADR 0003: monitoring will be scheduled batch evaluation that reuses
  the existing metrics and fold machinery — PSI drift reports and MASE
  degradation reports carrying the same provenance-digest discipline
  as the benchmarks, plus pull-based `/metrics` on the serving app.
- `docs/serving.md` and `docs/monitoring.md` are rewritten from
  skeletons into implementation plans: API sketch, error mapping,
  operational envelope, report formats, alert thresholds, and rollout
  checklists.
- The documentation landing page embeds the synthetic benchmark figure
  alongside the backtest overview.

### Changed

- The site nav renames the "Planned" group to "Planned phases" and
  lists both new ADRs under Decisions.

## [0.6.1] - 2026-12-02

A metadata release that retires the stale pre-alpha label: the engineering
report has graded the offline scope production-ready for two releases, and
now every label the project carries says the same thing.

### Changed

- The development-status classifier is `4 - Beta` (was `2 - Pre-Alpha`), so
  the PyPI project page states the same maturity the engineering report does.
- The README status banner, the docs landing page and its FAQ, and
  SECURITY.md describe beta honestly: the offline evaluation scope is
  feature-complete and tested; experiment tracking, serving, and monitoring
  remain planned phases; the API may still change before 1.0.
- `CITATION.cff` pins the released version (`0.6.1`) instead of lagging a
  release behind.
- The engineering report's grading table counts the documentation site's
  real page total (24) consistently with its own documentation section.

## [0.6.0] - 2026-12-02

The benchmark leaves the generator: the same models, walk-forward layout, and
feature pipeline now run over real market history, closing the one honest gap
the synthetic report could not — what happens on prices that nobody generated.

### Added

- `forecastforge.evaluation.market_benchmark`, a real-market benchmark module.
  It fetches daily closes through the optional Yahoo Finance connector (the
  `data` extra, cached to Parquet) and runs the identical evaluation path the
  synthetic benchmark uses — the model set is built by the same
  `build_models` call, and a test feeds both benchmarks the same series and
  requires identical scores to the last bit, so the two reports cannot drift.
- Data provenance in every market report: symbol, source, row count, window,
  fetch date, and a SHA-256 of the exact frame the scores were computed on.
  A market series is a vendor record rather than a seed, so the digest is
  what makes a rerun auditable — a revision of adjusted history shows up as
  a changed hash instead of silently different numbers.
- An honesty rule for a single series: a model counts as better than naive
  only when its mean fold MASE sits at least one fold standard deviation
  below the naive mean, with an explicit caveat that overlapping folds make
  the spread descriptive, not inferential.
- A CLI entry point (`python -m forecastforge.evaluation.market_benchmark`)
  with `--symbols`, `--start`, `--end`, and cache controls, plus a
  `make market-benchmark` target.
- A committed real-market report over SPY, QQQ, and GLD (2,996 daily closes
  each, 2015-01-02 through 2026-12-01), wired into the documentation site
  nav as "Real-market benchmark" and summarized in the README and the model
  comparison guide. The measured result matches the synthetic one: no model
  beats the naive forecast on any of the three.
- 24 network-free tests for the new module (497 total in the suite): config
  validation, result shape, provenance digests, rendering, the CLI, and the
  cross-benchmark consistency guarantee.

### Changed

- `forecastforge.evaluation.benchmark.build_models` now delegates to an
  internal `_models_for(horizon=, season=)` helper so both benchmarks build
  their model set from one place. The public signature and behaviour are
  unchanged.

## [0.5.1] - 2026-12-02

Fresh-environment hardening and QA visibility: CI now installs a committed
dependency lockfile in a pristine environment on every push, and the coverage
the suite has always enforced is published as a badge on the README.

### Added

- A "Full suite with all extras" CI job that installs `.[dev,models,viz]`
  and runs the entire test suite — not just the optional-model tests.
  Import-time interactions between the heavy dependencies (lightgbm's compat
  layer importing matplotlib, matplotlib importing pyparsing) can only
  surface in an environment that has all of them, which is exactly the
  state a contributor following the bootstrap ends up in.
- A self-hosted coverage badge. The all-extras CI leg — the only environment
  that can import the optional model modules and therefore the only one that
  measures the whole source tree — now captures coverage, and a small
  workflow converts its 3.12 coverage XML into a shields.io endpoint JSON
  committed under `badges/` after CI succeeds on main. No third-party
  coverage service and no repository secret involved, and the commit is
  skipped whenever the rounded percentage has not changed.
- A committed `uv.lock` and a "Locked fresh environment" CI leg:
  `uv sync --locked --extra dev --extra models --extra viz` installs one
  known-good resolution into a pristine environment and runs the whole test
  suite, and `uv lock --check` fails the leg when the lockfile is out of date
  with pyproject.toml. `make lock` and `make lock-check` wrap the same
  commands locally. This closes the detection gap behind three past
  fresh-environment breakages that stayed invisible until a clean-room
  install.
- A project logo: an indigo mark showing an observed path, its dashed
  forecast continuation, and the confidence cone over it. It appears in the
  README header and the documentation site header (`theme.logo`).

### Fixed

- The documentation landing page FAQ quoted a stale test count (448); it now
  says 473, the number the suite actually reports.
- Test collection on fresh environments: pyparsing >= 3.3 deprecation
  warnings raised inside matplotlib's fontconfig parser no longer fail the
  suite under the warnings-as-errors policy. The filter is message-scoped
  and documented for removal once matplotlib migrates to pyparsing's
  snake_case API.
- The LightGBM forecaster hands lightgbm contiguous arrays (its own memory
  guidance) instead of sliced views, removing the "np.ndarray subset"
  warning that the strict policy escalated into test failures.
- Ruff no longer silently excludes `src/forecastforge/models` from lint and
  format: a bare `models` pattern in `extend-exclude` matched the package
  directory of the same name. The annotations it had never seen are now
  brought up to the repo's own rules — `ModuleType` and
  `lightgbm.Booster` where `Any` stood in, and `NDArray[np.float64]`
  instead of bare `np.ndarray` across the evaluation and model modules.

## [0.5.0] - 2026-12-02

Model selection: the baselines can now be ranked against each other by any
report metric, and each model's error decay over the horizon is one command
away.

### Added

- A `compare` subcommand for the console script: backtest the chosen
  baselines against the same walk-forward folds, print the metrics table
  sorted best-first by `--metric` (one of `mae`, `rmse`, `smape`, `mase`,
  and `directional_accuracy`, default `mase`), then the MAE of each model
  at every horizon step pooled across folds. `--output` writes the sorted
  ranking table in the usual CSV/Parquet convention.
- `rank_models` and `mae_by_step` in the new
  `forecastforge.evaluation.compare` module — the pure functions behind the
  report — exported from `forecastforge.evaluation`.
- Documentation: PyPI badges (package version, supported Python versions,
  latest release) and the CodeQL badge on the README with a new Install
  section for the published package; a "pip (from PyPI)" path on the
  documentation landing page and in the API installation guide; the
  automated tag-to-PyPI release chain in `CONTRIBUTING.md`; the `compare`
  reference in the CLI guide and API pages.

### Changed

- The walk-forward fold options (`--horizon`, `--initial-train`, `--step`,
  `--gap`, `--window`) are declared once and shared by `backtest`,
  `compare`, and `pipeline`, so the three commands cannot drift apart.

## [0.4.0] - 2026-12-02

Distribution and demo: the library can now forecast forward from the
terminal, run without any local install, and reach PyPI once the publisher
is configured.

### Added

- A `forecast` subcommand for the console script: fit the chosen baselines
  on the full history of a CSV or Parquet file and forecast the next
  `--horizon` steps. Forecast timestamps continue the series' own cadence;
  a file whose timestamps are irregular is rejected rather than forecast
  against invented dates. `--output` writes a tidy frame (one row per model
  and step) in the same CSV/Parquet convention the other file commands use.
- `python -m forecastforge.cli`, so the CLI works from a source checkout
  without relying on the console-script entry point being on `PATH`.
- `make demo`: the whole pipeline in one command — runtime report, seeded
  generation, validation, feature engineering, a three-model backtest, and
  a five-step forecast — writing every artifact under `data/demo/`
  (git-ignored). The run is deterministic, so it doubles as an install
  smoke test.
- A real CLI Docker image (`docker/Dockerfile` with `.dockerignore`):
  `docker run --rm forecastforge pipeline ...` runs the demo without
  installing Python. The three placeholder Dockerfiles and the empty
  `docker-compose.yml` are replaced by the working image and a run-once
  compose service that mounts `data/`. CI builds and smoke-tests the image,
  so a broken Dockerfile fails the gate like a broken wheel does.
- A security workflow (`.github/workflows/security.yml`): CodeQL on every
  push to main and every pull request, plus a weekly `pip-audit` pass over
  the installed dependency set (core and every extra). The workflow starts
  with zero token permissions; only the CodeQL job gets
  `security-events: write`.
- A PyPI publishing workflow (`.github/workflows/pypi.yml`): when a GitHub
  release is published, the distribution is rebuilt, smoke-tested again,
  and uploaded through PyPI's Trusted Publisher (OIDC) — no API token is
  stored in the repository. The one-time setup is documented in
  `docs/publishing.md`.
- Release assets now include a `SHA256SUMS` checksum file next to the wheel
  and sdist.
- `docs/publishing.md`: the release chain, the exact Trusted Publisher
  fields, a TestPyPI dry-run recipe, and how the chain fails safely.
- A "Support and Community" section in the README, and a documentation
  landing page with install tabs, the demo figure, use cases, and an FAQ.

### Changed

- Private vulnerability reporting is enabled on the repository, and
  SECURITY.md no longer points at an unverifiable email address; the
  supported-versions table is version-generic.
- The CLI declares its shared option groups once — file options (`path`,
  `--target`) and baseline options (`--models`, `--seasonal-period`,
  `--ma-window`, `--drift-window`) — instead of copying them across
  `validate`, `features`, `backtest`, `forecast`, and `pipeline`.

## [0.3.0] - 2026-11-26

Phase 4: the orchestration layer. The library can now be driven end to end
from a terminal, entirely offline.

### Added

- A `forecastforge` console script (declared under `[project.scripts]`, built
  on argparse so no new dependency enters the core install) with six
  subcommands: `info`, `validate`, `generate`, `features`, `backtest`, and
  `pipeline`. Every command runs offline; data, file, and validation failures
  print `error: ...` on stderr and exit 1, usage errors exit 2, and SIGPIPE
  is restored so `forecastforge ... | head` exits quietly.
- A `forecastforge.pipelines` module: `PipelineConfig` (a frozen pydantic
  model), `build_models` (the shared baseline factory, so a model cannot be
  paired with a mismatched horizon), and `run`, which generates a validated
  synthetic series from a seed and walk-forward backtests the chosen
  baselines in one deterministic call.
- The CI and release wheel checks now run the console script from the
  installed wheel, since a broken entry point otherwise fails only on user
  machines.
- `docs/cli.md` with the full command reference, and API reference pages for
  the `cli` and `pipelines` modules.

### Changed

- The README, the docs index, and the architecture status table record the
  `cli` and `pipelines` subpackages as implemented; the roadmap marks phase
  4 complete. The package docstring no longer lists the CLI as planned.

## [0.2.0] - 2026-11-26

### Added

- A hosted documentation site: `mkdocs.yml` (Material for MkDocs, built in
  strict mode) with a landing page (`docs/index.md`) and per-module API
  reference pages under `docs/api/` generated from the docstrings. A new
  workflow (`.github/workflows/docs.yml`) builds and publishes the site to
  GitHub Pages on every push to main, and `make docs-build` / `make
  docs-serve` wrap the local workflow. The build fails on broken links, so a
  moved page cannot ship silently.
- `examples/03_backtesting.py`: a walk-forward backtest of the four
  dependency-free baselines over the same 504-day synthetic series as the
  other demos (50 expanding folds, a five-row horizon, a one-row embargo),
  printing the per-model metrics table and plotting the fold layout next to
  the resulting MASE scores (`docs/assets/backtest_overview.png`).
- `CITATION.cff`, so GitHub renders a "Cite this repository" button and
  archivers can consume the versioned metadata.
- The `Programming Language :: Python :: 3.13` classifier in the wheel
  metadata, matching what CI actually tests.

### Changed

- GitHub releases are now built from the tagged version's `CHANGELOG.md`
  section instead of a generic pointer at the file. A version bump without a
  changelog section, or with an empty one, fails the release workflow rather
  than publishing empty notes.
- Five repository-relative links in `docs/` (`../README.md`,
  `../CONTRIBUTING.md`, and two source files) resolved on GitHub but broke
  on the deployed documentation site; they now point at `blob/main` URLs,
  which work in both places.

## [0.1.1] - 2026-11-25

### Added

- A release workflow (`.github/workflows/release.yml`): pushing a `v*` tag
  builds the sdist and wheel, imports the wheel in a clean virtual
  environment, and attaches both files to the GitHub release.

### Changed

- The README opens with a prominent pre-alpha warning that names what is
  implemented and states that tracking, serving, and monitoring are not.
- The package description in `pyproject.toml` no longer calls the pre-alpha
  project "production-grade"; it names what the library actually provides.
- Prose pass over `README.md` and `docs/`: fewer em-dash constructions, and
  the repository-layout tree in the README is aligned again (its comment
  column had drifted by one space per line).

### Fixed

- SECURITY.md said there were no tagged releases yet and that data ingestion
  and model training do not exist. Both claims are out of date: `v0.1.0` was
  tagged in November, and the data, model, and evaluation layers are
  implemented. The page now describes the supported tag and the actual attack
  surface, including the optional Yahoo Finance connector.
- The package docstring in `src/forecastforge/__init__.py` still listed model
  training and evaluation as planned; it now lists them as implemented.
- ADR 0001 quoted the wheel target's original `packages = ["src"]` value,
  which 0.1.0 corrected to `packages = ["src/forecastforge"]` after the
  broken wheel layout was discovered; the ADR now names the corrected value.
- `scripts/bootstrap.sh` still required `python3.12` on PATH, the same defect
  the Makefile and pre-commit config had already shed. It honors `PYTHON_BIN`
  first and falls back from `python3.12` to `python3`.

## [0.1.0] - 2026-11-02

The first tagged release: repository foundation, the data layer, feature
engineering, forecasting models, and evaluation, with CI, packaging, and the
community health files.

### Added

- Initial repository foundation: `src`-layout Python package skeleton,
  `pyproject.toml` (Hatchling build, Ruff, MyPy, pytest configuration),
  `Makefile`, `.pre-commit-config.yaml`, `.editorconfig`, `.gitignore`,
  `LICENSE` (MIT), and an initial `README.md`.
- Minimal application configuration (`configs/settings.toml`,
  `configs/logging.yaml`) and environment template (`.env.example`).
- Placeholder `docker-compose.yml` for future local service orchestration.
- Directory scaffolding for `docs/`, `pipelines/`, `notebooks/`, `docker/`,
  `scripts/`, `data/{raw,interim,processed,external}/`, `models/`, and
  `mlruns/`.
- The full planned subpackage structure under `src/forecastforge/` (`config`,
  `core`, `common`, `utils`, `data`, `features`, `models`, `evaluation`,
  `tracking`, `serving`, `monitoring`, `pipelines`, `schemas`), each with a
  documented `__init__.py`.
- Documentation scaffolding under `docs/` (`architecture.md`,
  `development.md`, `data-pipeline.md`, `feature-engineering.md`,
  `model-comparison.md`, `serving.md`, `monitoring.md`) and a docs index
  (`docs/README.md`).
- First Architectural Decision Record: `docs/adr/0001-use-src-layout.md`.
- Continuous integration workflow (`.github/workflows/ci.yml`) running Ruff,
  MyPy, and pytest on push and pull request.
- Community health files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`
  (Contributor Covenant v2.1), `SECURITY.md`.
- Environment-specific configuration overlays: `configs/development.toml`,
  `configs/testing.toml`, `configs/production.toml`.
- Bootstrap scripts for local environment setup: `scripts/bootstrap.sh`
  (POSIX) and `scripts/bootstrap.ps1` (Windows).
- `VERSION` file tracking the current project version.
- A validated `TimeSeries` container (`forecastforge.schemas`) with strict
  structural validation: sorted `DatetimeIndex`, numeric and finite columns,
  optional gap detection.
- The data ingestion layer (`forecastforge.data`): a `DataSource` protocol
  with `BaseDataSource` handling load, slice, validate, and wrap; a
  deterministic, fully-seeded synthetic OHLCV generator (`SyntheticSource`)
  as the default offline dataset; an optional Yahoo Finance connector
  (`YFinanceSource`) behind the `[data]` extra, lazily imported and cached to
  Parquet; and CSV and Parquet file loaders that preserve a `DatetimeIndex`.
- The feature engineering framework (`forecastforge.features`): a `FeatureSet`
  container that keeps the strict index and target guarantees of `TimeSeries`
  while allowing NaN in generated columns and reporting the warm-up period as
  an explicit row count; a `Transform` base class with a checked output
  contract; seven causal transforms (lags, rolling statistics, simple and log
  returns, annualised volatility, RSI, MACD, and calendar features with
  cyclic encodings); and an ordered `FeaturePipeline` whose later steps
  consume columns created by earlier ones. A leakage test suite truncates and
  perturbs the future for every transform and is itself tested against three
  deliberately leaky implementations.
- The forecasting interface (`forecastforge.models`): a `Forecaster` base
  class that fixes the horizon at construction, validates the history, guards
  against predicting before fitting, and checks the output length, so a
  concrete model implements only `_fit` and `_predict`. Four dependency-free
  baselines (`Naive`, `SeasonalNaive`, `MovingAverage`, `Drift`) and three
  optional models behind the `[models]` extra (`ETSForecaster`,
  `ARIMAForecaster` via statsmodels, `LightGBMForecaster`). The optional
  models import cleanly without their dependency and raise a message naming
  the extra when constructed.
- The evaluation layer (`forecastforge.evaluation`): MAE, RMSE, sMAPE, MASE,
  directional accuracy, and interval coverage, each a pure function tested
  against a hand-computed value; a `WalkForwardBacktester` with expanding and
  rolling windows, step size, and a gap embargo, returning a tidy frame of
  one row per (fold, horizon, model); and a reproducible benchmark over five
  2000-day synthetic paths, runnable with `make benchmark`.
- Leakage tests for the backtester itself: a structural audit, a perturbation
  check, a truncation check, and two negative controls (a model that reads
  one row past its history and a model holding the answer key), with the
  audit itself tested against an off-by-one boundary.
- `python -m forecastforge.evaluation.benchmark` and `make benchmark`, which
  run offline and write `docs/assets/benchmark_results.md` and
  `docs/assets/benchmark_mase.png`.
- `tests/models/`, `tests/evaluation/`, and a CI job that installs the
  `[models]` extra so the optional-model tests run instead of skipping.
- A fast benchmark mode (`make benchmark-fast`: one seed, short series, no
  figure) and a CI benchmark smoke job that runs it on every push.
- The application configuration subsystem under `src/forecastforge/config/`:
  `settings.py` (a `pydantic-settings` `Settings` model with a cached
  singleton factory), `environment.py` (deployment environment detection),
  `paths.py` (project-relative path resolution), `runtime.py`
  (execution-context detection), `device.py` (CPU/CUDA/MPS device detection),
  and `seed.py` (deterministic seeding for Python, NumPy, and PyTorch, with
  graceful fallback when the latter two are not installed).
- `pydantic-settings` as a core dependency.
- A Configuration section in `docs/development.md` covering the hierarchy,
  TOML file mechanics, and environment variable overrides.
- A full `tests/config/` suite covering settings loading, environment/TOML/
  env-var precedence, path resolution, device detection fallback, and seed
  reproducibility.
- `examples/01_synthetic_data.py` and `examples/02_features.py` demo scripts,
  with the figures they generate under `docs/assets/`.

### Changed

- CI runs the full gate on Python 3.12 and 3.13, matching the local
  virtualenv instead of testing only the declared floor.
- The `[viz]` extra floor moved to matplotlib 3.9 for
  `Axes.boxplot(tick_labels=)`, which replaced the deprecated `labels`
  keyword.
- `Regime` changes the process rather than the price level: it gains a
  `volatility_shift` field, and `level_shift` is off by default and opt-in.
  Previously `level_shift` injected an additive shock into a single log
  return, producing a one-day jump of `exp(level_shift) - 1` (7 to 11 percent
  in the demo series) and a flat 20-row plateau in any rolling volatility
  series containing that row. Series generated without regimes are bit-for-bit
  unchanged.
- `configs/settings.toml` and its `development.toml` / `testing.toml` /
  `production.toml` overlays restructured to match the fields the new
  `Settings` model loads (`[project]`, `[logging]`, `[paths]`, `[defaults]`),
  removing the unused placeholder `[pipeline]` section.
- `.env.example` expanded with the full set of `FORECASTFORGE_*` variables
  corresponding to `Settings` fields.
- README expanded with badges, project goals, guiding principles, a Mermaid
  architecture diagram, the repository layout, a development workflow
  section, and a roadmap summary.

### Fixed

- Built wheels were not importable. `packages = ["src"]` in `pyproject.toml`
  archived every module under a `src/` prefix, so a non-editable install
  placed the code at `site-packages/src/forecastforge/`. Editable installs
  hid the problem, which is why it survived a green test suite; CI now builds
  the wheel and imports it in a clean virtual environment.
- Eleven URLs pointed at `github.com/forecastforge/forecastforge` instead of
  this repository, breaking the CI badge, the security advisory link, and the
  package metadata links.
- Calendar features read `index.day_of_week` / `index.day_of_year` instead of
  the `dayofweek` / `dayofyear` spellings that pandas 3 removed, so the
  calendar transform keeps working when pandas 3 is installed.
- Line endings normalised to LF via `.gitattributes`, so
  `ruff format --check` no longer fails on a Windows checkout using
  `core.autocrlf=true`.
- Optional numpy/PyTorch imports moved into a documented helper
  (`forecastforge.config._optional`) instead of lazy imports inside
  functions, removing three PLC0415 violations and the mypy
  `import-not-found` errors they caused.
- The coverage gate enforced nothing (`fail_under = 0`); it is now 85, with
  total coverage at 98 percent.
- Pre-commit pinned Ruff v0.5.5 while the lint config still referenced the
  removed ANN101/ANN102 rules, producing warnings on every run.
- The Makefile and pre-commit config hardcoded a `python3.12` interpreter;
  both now detect the virtualenv interpreter and fall back to `python`.

[Unreleased]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.20.0...HEAD
[0.20.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/Abolfazlrwm/forecastforge/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/Abolfazlrwm/forecastforge/releases/tag/v0.1.0
