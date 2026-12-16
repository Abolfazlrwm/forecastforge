# Prediction intervals

!!! info "Status"

    **Implemented.** Split-conformal intervals calibrated on the
    walk-forward backtester's residuals, per
    [ADR 0008](adr/0008-conformalize-with-walk-forward-residuals.md):
    `forecastforge.evaluation.conformal.ConformalCalibrator` holds the math,
    `forecastforge.models.ConformalForecaster` wraps any forecaster with it.
    Zero new dependencies.

## What was built

A point forecast says "this is the most likely future". An interval says
"the future lands between these two lines with probability at least
`1 - alpha`" — and that second sentence is only honest if it comes with a
guarantee. The classic guarantees (Gaussian errors, constant variance) are
exactly the assumptions a price series breaks, so ForecastForge builds its
intervals on conformal prediction instead: a distribution-free, finite-sample
guarantee that needs only a set of past forecasts made *without seeing their
targets*, and the absolute errors they made.

The library already owned that set. The walk-forward backtester's folds are
forecasts made from each fold's training window alone, scored against
targets strictly after it — a ready-made calibration set. Every fold's
absolute residual is one calibration score, and the interval uses the
`k`-th smallest score per horizon step with
`k = ceil((n+1)(1-alpha))`, the position that turns coverage into a
counting argument rather than a limit theorem.

```python
import pandas as pd
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.models import ConformalForecaster, SeasonalNaive

series = (
    SyntheticSource(config=SyntheticConfig(seed=3, length=600)).fetch(symbol="SPY").target_series
)

model = ConformalForecaster(SeasonalNaive(season=7, horizon=7), initial_train=120, step=10)
model.fit(series)

point = model.predict()  # the inner model's forecast, unchanged
lower, upper = model.predict_interval(0.9)  # 90% conformal bounds, per step

print(model.calibrator.summary().round(2))
print(model.calibrator.diagnose())
# {'level': 0.9, 'alpha': 0.1, 'n_scores': 48, 'quantile_index': 45,
#  'calibration_coverage': 0.9375, 'degraded': False}
```

The wrapper is a full `Forecaster`: `fit` on a history, `predict` the next
`horizon` values, cloneable, composable with the backtester — the point
forecast is exactly the inner model's, and the intervals ride alongside it.

## How the guarantee works, and where it bends

The coverage statement is: if a *new* error is exchangeable with the
calibration errors, the interval covers it with probability at least
`1 - alpha` — at every sample size, for any score distribution. Two honest
limits, stated where the numbers are read rather than in a paper:

- **Exchangeability bends on dependent series.** Walk-forward residuals of
  a price series are autocorrelated, which violates the letter of the
  assumption; the stated coverage is then approximate. The gap is
  measurable rather than hidden: `diagnose()` reports the calibration-set
  coverage next to the nominal level, and the acceptance-tested suite
  walks fresh origins to check the widths actually cover
  (`tests/models/test_conformal_model.py`). On the deterministic fixture
  the measured gap is real — split conformal covers about **0.83** of 143
  fresh origins against a nominal 0.90. Block calibration (below) closes
  it.
- **A level needs scores to be attainable.** With `n` calibration scores
  the reachable ceiling is `n/(n+1)`: a level beyond it cannot be
  guaranteed from the sample. By default the calibrator raises rather than
  publish a number its own math does not support
  (`DataValidationError` naming the ceiling); `strict=False` falls back to
  the largest observed score and records the degradation in
  `diagnose()["degraded"]`.

## When the residuals are dependent: block calibration

The fix for the under-coverage above keeps the split-conformal math — one
counting argument, no randomness, no mutable state — and changes the
exchangeable unit instead ([ADR 0009](adr/0009-conformalize-dependent-residuals-with-blocks.md)):
consecutive folds are grouped into complete blocks of `block` folds, each
block's score is the *maximum* absolute residual inside it, and the same
finite-sample quantile runs over the `m` block scores. Blocks of consecutive
forecasts are the exchangeability claim a mixing series can defend, and
covering a block maximum covers every residual inside it — the guarantee is
block-level, and the price is width.

```python
from forecastforge.models import ConformalForecaster, SeasonalNaive

model = ConformalForecaster(SeasonalNaive(season=7, horizon=7), initial_train=120, step=10, block=3)
model.fit(series)
model.calibrator.diagnose()
# {'level': 0.9, 'alpha': 0.1, 'n_scores': 48, 'block': 3, 'n_blocks': 16,
#  'quantile_index': 16, 'calibration_coverage': 1.0, 'degraded': False}
```

The measured effect on the acceptance fixture — same backtest, same 143
fresh origins, both calibrators from one result — is pinned by a test:

| Calibration | Empirical coverage (nominal 0.90) |
| --- | --- |
| split (per-fold units) | ~0.83 |
| block, `b=3` | ~0.91 |

Three properties worth reading before choosing a `block`:

- **Compare widths on your data.** On this fixture the block bands were
  about 23% wider on average (9% to 54% per step). A block maximum dominates
  its members, but dropping an incomplete block and changing the quantile
  rank can change the comparison on another data set.
- **The floor bites sooner.** With `m` blocks the attainable ceiling is
  `m/(m+1)`; 0.95 needs 19 complete block units — 57 calibration folds at
  `b=3`.
- **Complete blocks only.** A trailing partial block is dropped, not mixed
  into the units — a shorter block is not the same kind of unit.

The mode rides every surface the wrapper already has: serialization (the
record gains `config.block`; 0.17.0 records without the key load as split
conformal), registry-backed serving with the same
`interval_level` / `interval_coverage` provenance, and the acceptance test
that pins both coverage numbers so they cannot regress silently.

## Using the calibrator directly

The wrapper runs the backtester for you. To calibrate from a backtest you
already ran — for example one that scored several models — build the
calibrator from the result:

```python
from forecastforge.data import SyntheticConfig, SyntheticSource
from forecastforge.evaluation import BacktestConfig, ConformalCalibrator, WalkForwardBacktester
from forecastforge.models import Naive, SeasonalNaive

series = SyntheticSource(SyntheticConfig(seed=3, length=600)).fetch(symbol="SPY").target_series
models = {"naive": Naive(horizon=7), "seasonal": SeasonalNaive(season=7, horizon=7)}
result = WalkForwardBacktester(BacktestConfig(horizon=7, initial_train=120, step=30)).run(
    series, models
)
calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.9)
point_forecast = models["naive"].clone().fit(series).predict()
lower, upper = calibrator.bounds(point_forecast)
assert (lower <= point_forecast).all() and (point_forecast <= upper).all()
```

The example has 16 folds and seven horizon steps per model. A selected model
needs **exactly one prediction per fold and horizon step**. Reordering the
rows is fine. Dropping a row and duplicating another is not, even if the
counts still match. Check the model's rows against `result.fold_scales.index`
and the horizon in `result.config` before calibrating an edited backtest.

When passing residuals directly, use a positive integer key for each step
and a one-dimensional array of finite, non-negative absolute errors. Each
array is copied and made read-only. Reusing the original buffer cannot change
later bounds or the fitted record. If the point or either bound is non-finite,
`bounds` raises `DataValidationError` instead of returning an unusable range.

`half_width(step, level)` reuses these scores, so there is no need to refit to
compare two **attainable** levels. With only 16 folds, 90% is supported in
split mode; 95% needs at least 19 folds. Use `summary()` for the widths and
`interval_coverage` on **new** observations to evaluate the forecast.

## Scoring the intervals

Coverage alone cannot rank two interval forecasts: a lazy 90% band and a
sharp 90% band can both cover at 90%, and the lazy one hides behind the
same number. The proper scoring rules in
`forecastforge.evaluation.scoring` close that gap — each rule is built so
its expectation is minimized exactly by the true predictive distribution,
which makes a sharper well-calibrated band win, always. Three rules ship:

- **`pinball_loss(y_true, y_quantile, tau)`** — the proper rule for a
  single quantile forecast and the M4/M5 quantile-track metric. It prices
  the asymmetry a quantile promises: at `tau = 0.9` an under-prediction
  costs nine times an over-prediction of the same size.
- **`interval_score(y_true, lower, upper, level)`** — the interval score of
  Gneiting & Raftery (2007), the same functional much of the applied
  literature calls the Winkler score. A calibrated band scores its width;
  every miss pays `2 / alpha` times its distance beyond the edge — at
  level 0.9, one unit past the edge costs twenty.
- **`crps_from_quantiles(y_true, quantiles, taus)`** — the continuous
  ranked probability score approximated from a grid of predictive
  quantiles: twice the pinball loss integrated over the probability scale
  with the trapezoid rule. Exact for piecewise-linear quantile functions;
  converges to the true CRPS as the grid refines toward 0 and 1.

And one diagnostic that reads the misses rather than averaging them:
**`coverage_breakdown`** splits a coverage percentage into its two failure
directions, because 80% coverage with every miss above the upper bound is a
biased band, not a calibrated one.

The following example checks the arithmetic on the calibration folds. It is
not an estimate of coverage on unseen data. It uses the `result` from the
direct example above:

```python
import numpy as np
from forecastforge.evaluation import (
    ConformalCalibrator,
    coverage_breakdown,
    crps_from_quantiles,
    interval_score,
    pinball_loss,
)

calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.8)
frame = result.predictions[result.predictions["model"] == "naive"]
step7 = frame[frame["horizon"] == 7]
y_true = step7["y_true"].to_numpy(dtype="float64")
y_pred = step7["y_pred"].to_numpy(dtype="float64")
half = calibrator.half_width(7)  # 4.4875 on the seed-3 demo series

scored = interval_score(y_true, y_pred - half, y_pred + half, 0.8)
# IntervalScore(score=9.506, level=0.8, alpha=0.2, coverage_pct=87.5,
#               mean_width=8.975, n_observations=16)
breakdown = coverage_breakdown(y_true, y_pred - half, y_pred + half)
# {'inside_pct': 87.5, 'below_lower_pct': 6.25, 'above_upper_pct': 6.25}
```

Read the two numbers together: the band covered 87.5% against a nominal
80%, and the score (9.506) sits just above the mean width (8.975) — the
0.531 difference is exactly the `2 / alpha` price of the two misses, one
per tail, priced symmetrically.

The CRPS needs more than two quantiles. The calibrator's bounds answer any
level from the same stored scores, so a symmetric quantile grid falls out
by querying several levels and reading each band's edges as the implied
marginal quantiles at `(1 - L) / 2` and `(1 + L) / 2`:

```python
levels = (0.5, 0.8, 0.9)
taus, quantiles = [], []
for level in levels:
    h = calibrator.half_width(7, level)
    taus += [(1 - level) / 2, (1 + level) / 2]
    quantiles += [y_pred - h, y_pred + h]
order = np.argsort(taus)
taus = np.asarray(taus)[order]
quantiles = np.asarray(quantiles)[order].T  # shape (n_observations, k)

crps_from_quantiles(y_true, quantiles, taus)  # 1.4937 on the same folds
```

The rules take plain arrays, so they score anything that emits bounds —
the calibrator, its serialized registry artifact, or a third-party
forecaster. `interval_coverage` stays the one-number summary;
`coverage_breakdown` and the scores are what you reach for when the single
number starts hiding the shape of the misses.

## Design notes

- **Per-step widths, not one pooled width.** A direct multi-step forecast's
  errors grow with the step; pooling all steps into one quantile would
  under-cover long horizons. Step `h` gets the conformal quantile of step
  `h`'s scores.
- **One wrapper, every model.** Per-model interval code would have to be
  written, reviewed, and kept correct N times; the wrapper implements the
  contract's reserved `predict_interval` once, for every present and future
  forecaster — baselines, statistical models, and the gradient booster
  alike.
- **The lazy re-export.** The wrapper imports the evaluation stack and the
  evaluation stack imports the models package, so
  `forecastforge.models` exposes `ConformalForecaster` through a PEP 562
  module `__getattr__` (the same pattern the serving package uses for its
  optional FastAPI boundary). `from forecastforge.models import
  ConformalForecaster` works everywhere.

## Serialization: the fitted wrapper as a registry artifact

The wrapper's fitted state is JSON-shaped, so a fitted wrapper round-trips
through the registry serialization and can be pinned, registered, and served
like any baseline (ADR 0008's recorded follow-up, now proven). The record
keeps the baselines' contract — `config` for the constructor, `state` for the
fitted state — with two additions:

- `state["inner"]` nests the inner model's own record (its identity, config,
  and fitted state), restorable through the shared model catalog;
- `state["scores"]` maps each horizon step to its absolute residuals. Split
  mode stores them sorted. Block mode preserves fold order so the same
  consecutive blocks can be recovered when loading the model.

```python
from forecastforge.registry import load_model, save_model

save_model(model, "spy-conformal.json")  # one UTF-8 JSON file, digest-stable
restored = load_model("spy-conformal.json")
restored.predict_interval()  # the same bounds, from the same scores
```

Two refusals keep the record honest. A wrapper around a model that does not
support the JSON round trip (ETS, ARIMA, LightGBM) refuses to serialize
rather than write a record that cannot be restored — the dependency-free
baselines are the intended inner models. And a tampered record is refused at
load time: an unknown inner model, a horizon disagreement with the inner
model, or a score map that does not cover every horizon step exactly once is
rejected, and the calibrator's own validation re-runs on the restored scores
(equal-length vectors of finite, non-negative values).

The digest discipline carries over unchanged: a given fitted state hashes to
the same SHA-256 on every save, which is exactly what the registry pins.
`supports_serialization` is True on the wrapper; the flat model catalog is
deliberately unchanged — the wrapper resolves through a dedicated dispatch in
`forecastforge.registry.serialization`, so the benchmarks, the CLI model
lists, and the stateless serving surface stay exactly as they are.

### Serving the intervals

A registered conformal model serves its intervals through the
[registry-backed serving](serving.md#registry-backed-serving) surface: the
serve re-hashes the artifact against both pins, restores the fitted scores,
and the response carries the per-step bands plus two provenance fields —
`interval_level` (the coverage level the bounds answer at) and
`interval_coverage` (the calibration-set coverage `k / n` behind that level).
That last field is the exchangeability caveat made machine-readable: the
honest number travels with the bounds, so a client can see the approximation
instead of trusting a nominal level blindly. A point-forecast artifact leaves
all three interval fields unset.
