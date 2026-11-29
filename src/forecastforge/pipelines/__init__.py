"""Pipeline orchestration.

The implemented pipeline composes the data and evaluation stages into one
reproducible call: :func:`forecastforge.pipelines.run` generates a validated
synthetic series from a seed and runs the walk-forward backtester over it
with a chosen set of baselines.

Typical usage::

    from forecastforge.pipelines import PipelineConfig, run

    result = run(PipelineConfig(seed=3, length=600, models=("naive", "drift")))
    print(result.result.summary())
"""

from __future__ import annotations

from forecastforge.pipelines.synthetic_backtest import (
    PipelineConfig,
    PipelineResult,
    build_models,
    run,
)

__all__ = ["PipelineConfig", "PipelineResult", "build_models", "run"]
