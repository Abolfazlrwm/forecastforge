# 0009. Conformalize dependent residuals with block maxima, not per-fold exchangeability

## Status

Accepted (post-roadmap work; shipped in v0.18.0 — see
`forecastforge.evaluation.conformal`'s block mode,
`forecastforge.models.conformal`'s `block` parameter, and
[docs/intervals.md](../intervals.md))

## Context

ADR 0008 delivered split-conformal intervals calibrated on the walk-forward
backtester's residuals, and stated the honest limit up front: the guarantee
assumes exchangeable calibration errors, and walk-forward residuals of a
dependent series violate the letter of that assumption. "Approximate in
practice" was measurable, and the measurement was uncomfortable: on the
deterministic fixture, split conformal's empirical coverage over 143 fresh
origins is about **0.83 against a nominal 0.90** — the autocorrelation the
caveat admits is not a rounding error.

Three ways to restore the coverage were considered:

1. **EnbPI-style bootstrap aggregation.** Resample the calibration residuals
   (block bootstrap for the time dependence) and aggregate quantiles across
   replicates. Sound in the literature, but it needs a resampling budget per
   interval, a new random state the library's determinism discipline then has
   to thread through serialization and the registry, and the resulting width
   is an average of quantiles whose coverage claim is asymptotic, not a
   counting argument.
2. **Adaptive Conformal Inference.** Maintain a time-varying effective level
   updated by each realized coverage miss. Genuinely responsive to regime
   shift, but it makes the interval a *state* that changes with the order
   observations arrive in — which fights the artifact discipline: a served
   interval must be reproducible from pinned bytes, and a mutable level is
   exactly the kind of hidden state the registry refuses.
3. **Block calibration.** Keep the split-conformal math — one counting
   argument, no randomness, no mutable state — but change the exchangeable
   unit: group consecutive folds into complete blocks of `b` folds, score
   each block by its *maximum* absolute residual, and run the same
   finite-sample quantile `k = ceil((m+1)(1-alpha))` over the `m` block
   scores. Blocks of consecutive forecasts are the exchangeability claim a
   strongly mixing series can actually defend, and covering a block maximum
   covers every residual inside it.

## Decision

Block calibration ships as a mode of the existing calibrator, not a second
one: `ConformalCalibrator` (and `ConformalForecaster`, and
`from_backtest`) take `block` — an integer of at least two, `None` meaning
plain split conformal exactly as 0.16.0 shipped it.

- **The unit is the complete block.** A trailing partial block is dropped,
  not mixed in: a shorter block is not the same kind of unit, and pretending
  otherwise would smuggle the per-residual assumption back in through the
  tail. The stored scores stay in fold order in block mode — the order the
  blocks read — and `n_blocks` reports the effective unit count.
- **The math is the same math.** The quantile position, the strict
  attainability guard (now at the `m/(m+1)` ceiling of `m` blocks), the
  lenient fallback and its degradation note, and the diagnostics shape all
  carry over; `diagnose()` gains `block` and `n_blocks` and its coverage is
  `k/m` — the fraction of blocks the interval covers.
- **The guarantee is block-level and wider.** A fresh block exchangeable
  with the calibration blocks is covered at the nominal rate, which covers
  every residual in it; the price is width, measured on the fixture at
  about 23% wider bands on average for the block length that restores
  coverage.
- **Serialization carries it.** The wrapper's record gains a `block` config
  key (`null` for split mode); 0.17.0 records without the key load as split
  conformal, and a block record's fold-ordered scores rebuild identical
  block maxima on restore — digest-stable, registry-pinnable, servable with
  the same `interval_level` / `interval_coverage` provenance.

Rejected for now, recorded for later: EnbPI-style bootstrap aggregation
(no random state, no per-query resampling budget, exact finite-sample
statement instead of an asymptotic one) and adaptive conformal inference
(no mutable level behind a pinned artifact). Both revisit this decision if
the deployment story ever tolerates randomized or stateful intervals.

## Consequences

- On the acceptance fixture, block calibration with `b=3` measures about
  **0.91** empirical coverage against the same nominal 0.90 where split
  measures **0.83** — the caveat's gap is closed at the price of wider
  bands, and both numbers are pinned by a test so they cannot regress
  silently.
- The block length is an explicit user choice with a real trade-off (fewer
  effective units shrink the attainable level ceiling; wider bands), not a
  hidden default: `None` keeps every existing behavior, number, and record
  exactly as 0.17.0 shipped them.
- The finite-sample floor bites sooner: with `m` blocks a level beyond
  `m/(m+1)` raises in strict mode, so a deployment that wants 0.95 at
  `b=3` needs at least 19 complete calibration folds.
- The block maxima are monotone in the residuals they dominate, so a block
  interval is never narrower than the split interval computed from the same
  residuals at a comparable quantile position — verified on the fixture and
  stated as an empirical property of the construction, not a theorem.
