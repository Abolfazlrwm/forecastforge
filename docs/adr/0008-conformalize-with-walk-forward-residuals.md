# 0008. Conformalize intervals with walk-forward residuals, not parametric error models

## Status

Accepted (post-roadmap work; shipped in v0.16.0 — see
`src/forecastforge/evaluation/conformal.py`, `src/forecastforge/models/conformal.py`,
and [docs/intervals.md](../intervals.md)). Amended in v0.17.0: the wrapper
serialization recorded below as "rejected for now" shipped — the fitted
state (the inner model's record plus the calibration scores) round-trips
through the registry serialization, and a registered wrapper serves its
intervals with the level and calibration coverage quoted in the response.
The exchangeability caveat this ADR states is addressed in
[ADR 0009](0009-conformalize-dependent-residuals-with-blocks.md) (v0.18.0):
block calibration changes the exchangeable unit to complete blocks of
consecutive folds.

## Context

The model contract has always reserved a place for uncertainty:
:meth:`~forecastforge.models.base.Forecaster.predict_interval` exists on
`Forecaster`, `supports_intervals` is a documented capability flag, and the
metrics module ships `interval_coverage` — a scoring function explicitly
documented as "only meaningful for models that emit intervals". No shipped
model implements the method. The hook is a promise the library never kept,
and `interval_coverage` has no producer.

Three ways to keep the promise were considered:

1. **Parametric intervals per model.** Statistical models could sample their
   fitted error distribution; baselines could assume Gaussian residuals.
   This reintroduces exactly the assumptions a price series breaks —
   residuals are heavy-tailed, heteroskedastic, and autocorrelated — and it
   multiplies implementations: one per model, each with its own subtle
   failure mode. The project's baselines exist precisely because they make
   no distributional claims.
2. **Bootstrap or ensemble methods (EnbPI-style).** Resample residuals
   (block bootstrap for the time dependence) per forecast. Sound, but it
   needs a resampling budget per query, new random state the library's
   determinism discipline then has to thread through, and a per-model
   integration all the same.
3. **Split conformal calibration on the walk-forward residuals the library
   already produces.** The backtester's folds are forecasts made without
   seeing their targets — a ready-made calibration set. Conformal quantiles
   carry a distribution-free, finite-sample guarantee: no Gaussian
   assumption, no resampling, one implementation for every model.

## Decision

Prediction intervals are **split-conformal intervals calibrated on the
walk-forward backtest residuals**, delivered as a wrapper rather than
per-model implementations.

- **The calibration set is the backtester's.**
  `ConformalCalibrator.from_backtest` reads a `BacktestResult` and takes
  each horizon step's absolute residuals
  `|y_true - y_pred|` across folds as its scores. The folds were built
  leakage-safe (ADR-tested boundaries), so the scores are honest errors of
  honest forecasts — nothing outside the audited evaluation stack is
  trusted, and no second evaluation path is created.
- **The wrapper is the product.** `ConformalForecaster` wraps any
  `Forecaster`, calibrates at fit time (backtest the inner model, then fit
  it on the full history), and implements `predict_interval` from the
  stored scores. One implementation covers every present and future model —
  baselines, statistical, gradient-boosted — and the capability flag
  `supports_intervals` finally has an implementor. Per-model interval code
  would have to be written, reviewed, and kept correct N times.
- **Per-step widths, not one pooled width.** A direct multi-step forecast's
  errors grow with the step; pooling all steps into one quantile would
  under-cover long horizons. Step `h` gets the conformal quantile of step
  `h`'s scores.
- **The finite-sample math is exact and guarded.** The interval uses the
  `k`-th smallest score with `k = ceil((n+1)(1-alpha))`, the position that
  makes the coverage guarantee a counting argument rather than a limit
  theorem. A level needs `k <= n` to be attainable, which caps the reachable
  level at `n/(n+1)`; by default an unattainable level raises
  (`strict=True`) rather than publish a number the math does not support,
  and `strict=False` documents its fallback to the largest observed score
  through `diagnose()`'s degradation record.
- **Diagnostics over vibes.** `diagnose()` reports the nominal level, the
  quantile position, the calibration-set coverage `k/n`, and any
  degradation. The docs and docstrings state the honest limit: the
  guarantee assumes exchangeable residuals, and walk-forward residuals of a
  dependent series violate the letter of that assumption, so stated
  coverage is approximate in practice — visible through the reported
  numbers, not hidden behind them.

Rejected for now, recorded for later: block-conformal variants that restore
exchangeability (EnbPI, adaptive conformal inference). Wrapper serialization
was also recorded here as unproven; it shipped in v0.17.0 — the fitted state
is the score arrays, JSON-shaping them proved to be exactly the mechanical
step predicted, and the registry-backed serve now delivers the intervals
with their provenance. The block-conformal direction shipped in v0.18.0 as
block calibration ([ADR 0009](0009-conformalize-dependent-residuals-with-blocks.md))
in a form that keeps the counting argument, the determinism, and the pinned-
artifact discipline: EnbPI's resampling budget and adaptive conformal's
mutable level remain rejected for the reasons recorded there.

## Consequences

- Every model in the library can carry prediction intervals: a one-line
  wrap turns `Naive`, `SeasonalNaive`, `Drift`, the statistical models, or
  the gradient booster into an interval-emitting forecaster.
- `interval_coverage` finally has a producer, and the model contract's
  `predict_interval` hook is kept rather than aspirational.
- The stated coverage is honest but approximate on autocorrelated series;
  the calibration-set coverage is reported next to the nominal level so the
  gap is measurable. Block-conformal variants are the natural follow-up and
  fit inside the same calibrator interface.
- The models↔evaluation import cycle is managed with a PEP 562 lazy
  re-export in `forecastforge.models` (the same pattern the serving package
  uses for its optional FastAPI boundary) — the wrapper imports the
  evaluation stack, the evaluation stack imports the models package, and
  eager both ways would deadlock the import machinery.
- Zero new dependencies: the whole feature is numpy arithmetic over the
  existing backtester output, and the dependency-free core claim survives.
- Serving and monitoring are untouched in this iteration: a served payload
  carries point forecasts only. Interval delivery over the API is a
  documented future direction once the registry story for the wrapper's
  fitted state exists.

## References

- [ADR 0003](0003-monitor-via-batch-evaluation.md) — the "reuse the audited
  evaluation stack, never build a second scorer" principle this ADR applies
  to uncertainty.
- Vovk, Gammerman, Shafer (2005), *Algorithmic Learning in a Random World*
  — the conformal prediction framework and the finite-sample guarantee.
- Papadopoulos et al. (2002), *Inductive confidence machines for regression*
  — the split (inductive) variant used here, trading a held-out calibration
  set for train-time tractability.
- Xu & Xie (2021), *Conformal prediction interval for time series* (ICML)
  — the EnbPI line of work; the natural next step when block methods are
  taken up.
- Barber, Candès, Ramdas, Tibshirani (2023), *Conformal prediction beyond
  exchangeability* — the reference for relaxing the assumption the docs
  name as the method's honest limit.
- [docs/intervals.md](../intervals.md) — the user-facing walkthrough.
