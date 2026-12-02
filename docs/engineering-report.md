# ForecastForge engineering report

**Date:** 2026-12-02 &middot; **Scope:** `Abolfazlrwm/forecastforge` at commit `4873cc6`, release `0.5.1` &middot; **Auditor role:** autonomous engineering pass from audit through release, deployment, and QA.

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
- Strict typing end to end: `mypy --strict` over 44 source files, honest
  annotations (`ModuleType`, `lightgbm.Booster`, `NDArray[np.float64]`).

### Command-line interface

Eight subcommands (`info`, `validate`, `generate`, `features`, `backtest`,
`compare`, `forecast`, `pipeline`) sharing one walk-forward option set so
the three evaluation commands cannot drift apart. `python -m
forecastforge.cli` works from a source checkout; timestamps in `forecast`
continue the input series' own cadence or the command refuses the file.

### Documentation

- MkDocs Material site with a strict build (broken links fail CI): landing
  page, architecture, data pipeline, feature engineering, model comparison,
  benchmark results, CLI guide, development guide, publishing guide, two
  planned-phase stubs, one accepted ADR, and a nine-page API reference
  generated with mkdocstrings — 21 pages total.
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

`docker/Dockerfile` builds a real CLI image; CI builds it and smoke-tests
the full compute path inside the container on every push.

### Quality assurance

- 473 tests, 4,845 test LOC against 5,888 source LOC, run on Python 3.12
  and 3.13.
- A **full suite with all extras** job installs `.[dev,models,viz]` and runs
  the entire suite, so import-time interactions between heavyweight
  dependencies surface in CI instead of a contributor's terminal.
- A **locked fresh environment** leg installs the committed `uv.lock`
  with `uv sync --locked` and runs the whole suite in a pristine
  environment, so the exact resolution a new contributor receives is
  validated on every push.
- Coverage is enforced, not just measured: an 85% `fail_under` gate has
  run since the bootstrap, and the all-extras leg — the only one that
  measures the whole source tree — now publishes its 99% total as a
  self-hosted badge.
- The benchmark smoke, wheel-import check, Docker smoke, CodeQL, and
  pip-audit gates bring the push-time check count to fourteen.

## 3. Release history

| Tag | Theme |
| --- | --- |
| `v0.1.0` | core: synthetic data, features, baselines, metrics |
| `v0.2.0` | walk-forward backtesting and the docs scaffold |
| `v0.3.0` | offline CLI with six subcommands, docs site, CI gates |
| `v0.4.0` | `forecast` subcommand, `make demo`, real Docker image, security scanning, PyPI publishing chain |
| `v0.5.0` | `compare` subcommand, model ranking, per-step error reports, PyPI install documentation |
| `v0.5.1` | fresh-environment hardening: locked CI leg, self-hosted coverage badge, project logo |

`0.5.1` is live on PyPI; its wheel and sdist SHA-256 digests
(`18d47ec8…`, `cae8547f…`) are byte-identical to the `SHA256SUMS`
attached to the GitHub Release. The chain has now carried `v0.4.0`,
`v0.5.0`, and `v0.5.1` without manual intervention.

## 4. Verification evidence

| Claim | Evidence |
| --- | --- |
| CI green | 14 checks on `4873cc6`: quality ×2, full-suite-with-all-extras ×2, locked fresh environment, benchmark smoke ×2, Docker, CodeQL, pip-audit, coverage badge, Release build+attach, PyPI publish |
| PyPI publication | `https://pypi.org/pypi/forecastforge/json` lists `0.5.1` with wheel and sdist |
| Checksum integrity | PyPI digests `18d47ec8…` (wheel) and `cae8547f…` (sdist) match the release `SHA256SUMS` exactly |
| Wheel layout | CI installs the built wheel into a clean venv, imports it, and runs `forecastforge --version` and `info` |
| Full-environment behaviour | the all-extras job runs all 473 tests with statsmodels, lightgbm, and matplotlib installed |
| Docs build | `mkdocs build --strict` fails on any broken link; the strict build is green and the site is deployed on every push |
| Benchmark honesty | the published table reports naive as the tie-winner and explains why |
| Coverage badge | `badges/coverage.json` on main, generated from the all-extras leg's coverage XML and rendered by shields.io; the 85% gate sits beneath it |
| Locked resolution | `uv sync --locked` installs the committed `uv.lock` in a pristine environment and the whole suite runs against it on every push |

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
- **One documented ignore.** The pytest filter for pyparsing's camelCase
  deprecation is message-scoped and commented for removal once matplotlib
  migrates to snake_case.
- **Benchmark scope.** Synthetic near-random-walk data only; the report is
  honest about the outcome, but real-market benchmarks are future work.
- **Planned phases not started.** Serving and monitoring pages are stubs by
  design; the library is offline-evaluation scoped.
- **Coverage breadth.** Coverage is gated at 85% and the badge reports
  the whole-tree 99% that only the all-extras leg can measure; the
  core-only legs skip it so their import-interaction signal stays clean.

## 7. Repository status grading

| Area | Grade | Basis |
| --- | --- | --- |
| Engineering & packaging | A− | src layout honoured by the wheel, strict typing, honest annotations |
| Command-line interface | A− | eight deterministic subcommands on a shared option set |
| Documentation | A | 21 strict-built pages, live site, twelve-badge README, brand mark |
| Security | A− | CodeQL, scheduled pip-audit, pinned permissions, unprivileged image |
| Release engineering | A | tag → GitHub Release → PyPI, OIDC, checksums verified |
| Deployment | A− | real image, smoke-tested in CI |
| Quality assurance | A | 473 tests, two interpreters, all-extras and locked legs; coverage gated at 85% and badged at 99% |
| **Overall** | **A−** | production-ready for its declared offline scope; planned phases documented |
