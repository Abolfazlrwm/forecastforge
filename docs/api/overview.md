# API reference

Every public symbol is documented here, generated from the docstrings in the
source tree. The package is split by stage:

| Module | Contents |
|---|---|
| [`forecastforge.config`](config.md) | Settings model, environment detection, paths, device, seeding |
| [`forecastforge.core`](core.md) | The exception hierarchy shared across stages |
| [`forecastforge.data`](data.md) | Sources, loaders, and the synthetic generator |
| [`forecastforge.schemas`](schemas.md) | The validated `TimeSeries` container |
| [`forecastforge.features`](features.md) | Transforms, `FeatureSet`, and `FeaturePipeline` |
| [`forecastforge.models`](models.md) | The `Forecaster` interface, baselines, optional models |
| [`forecastforge.evaluation`](evaluation.md) | Metrics, the walk-forward backtester, and the benchmark |
| [`forecastforge.pipelines`](pipelines.md) | Seed-to-backtest orchestration and the batch monitoring job |
| [`forecastforge.serving`](serving.md) | The stateless HTTP API (ADR 0002), behind the `serving` extra |
| [`forecastforge.monitoring`](monitoring.md) | Batch drift/degradation monitors with pinned reports (ADR 0003) |
| [`forecastforge.tracking`](tracking.md) | The digest-pinned run store (ADR 0004) |

## Install

```bash
# From PyPI
pip install forecastforge            # core, fully offline
pip install "forecastforge[data]"    # + Yahoo Finance connector and Parquet engine
pip install "forecastforge[models]"  # + statsmodels and LightGBM forecasters
pip install "forecastforge[viz]"     # + matplotlib for the example figures

# From a repository checkout
pip install -e ".[dev,viz]"          # everything needed to develop and run the demos
```

The optional models import cleanly without their dependency and raise an
error naming the extra when you construct one.
