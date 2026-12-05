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
  (`tests/models/test_conformal_model.py`). Block-conformal variants
  (EnbPI and successors) are the documented next step and fit inside the
  same calibrator interface.
- **A level needs scores to be attainable.** With `n` calibration scores
  the reachable ceiling is `n/(n+1)`: a level beyond it cannot be
  guaranteed from the sample. By default the calibrator raises rather than
  publish a number its own math does not support
  (`DataValidationError` naming the ceiling); `strict=False` falls back to
  the largest observed score and records the degradation in
  `diagnose()["degraded"]`.

## Using the calibrator directly

The wrapper runs the backtester for you. To calibrate from a backtest you
already ran — for example one that scored several models — build the
calibrator from the result:

```python
from forecastforge.evaluation import ConformalCalibrator, WalkForwardBacktester, BacktestConfig
from forecastforge.models import Naive, SeasonalNaive, Drift

result = WalkForwardBacktester(BacktestConfig(horizon=7, initial_train=120, step=30)).run(
    series, {"naive": Naive(horizon=7), "seasonal": SeasonalNaive(season=7, horizon=7)}
)

calibrator = ConformalCalibrator.from_backtest(result, "naive", level=0.9)
lower, upper = calibrator.bounds(point_forecast)
```

Any level is answered from the same stored scores — `half_width(step, level)`
recomputes the quantile position, so comparing 80% and 95% widths costs
nothing. `summary()` returns one row per horizon step; `interval_coverage`
(from `forecastforge.evaluation.metrics`) scores a fresh interval against
realized outcomes when ground truth arrives.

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
- `state["scores"]` maps each horizon step to the sorted absolute residuals
  the calibrator stored, the arrays every interval is answered from.

```python
from forecastforge.registry import load_model, save_model

save_model(model, "spy-conformal.json")   # one UTF-8 JSON file, digest-stable
restored = load_model("spy-conformal.json")
restored.predict_interval()               # the same bounds, from the same scores
```

Two refusals keep the record honest. A wrapper around a model that does not
support the JSON round trip (ETS, ARIMA, LightGBM) refuses to serialize
rather than write a record that cannot be restored — the dependency-free
baselines are the intended inner models. And a tampered record is refused at
load time: an unknown inner model, a horizon disagreement with the inner
model, or a score map that does not cover every horizon step exactly once is
rejected, and the calibrator's own validation re-runs on the restored scores
(equal-length per step, finite).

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
