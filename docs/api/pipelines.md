# forecastforge.pipelines

One reproducible call from seed to metrics table: `run` generates a
validated synthetic series and walk-forward backtests the chosen baselines
over it. `build_models` is the shared baseline factory, so a model can never
be paired with a mismatched horizon.

::: forecastforge.pipelines.synthetic_backtest
