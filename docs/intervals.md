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
- **Serialization stays out for now.** The fitted state is score arrays;
  `supports_serialization` remains False until JSON-shaping them is tested.
  A registered model that carries intervals is a documented future
  direction (ADR 0008, Consequences).
