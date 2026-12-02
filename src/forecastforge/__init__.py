"""ForecastForge: an open-source time-series forecasting library.

Implemented:
  * Core exception hierarchy and validated ``TimeSeries`` container.
  * Structural validation (sorted DatetimeIndex, numeric/finite/NaN checks,
    optional gap detection).
  * Data ingestion layer: ``DataSource`` protocol, deterministic synthetic
    OHLCV generator, optional Yahoo Finance connector (cached to Parquet),
    and CSV/Parquet file loaders.
  * Feature engineering: ``FeatureSet`` container, causal transforms (lags,
    rolling statistics, returns, volatility, RSI, MACD, calendar features),
    and an ordered ``FeaturePipeline`` with a leakage test suite.
  * Forecasting models: a ``Forecaster`` base class with the shared
    fit/predict contract, four dependency-free baselines, and optional
    ETS, ARIMA, and LightGBM forecasters behind the ``[models]`` extra.
  * Evaluation: MAE, RMSE, sMAPE, MASE, directional accuracy, interval
    coverage, a leakage-safe walk-forward backtester, and a reproducible
    benchmark.
  * Serving (ADR 0002): a stateless HTTP API behind the ``[serving]``
    extra — fit-per-request semantics, the ``TimeSeries`` contract at the
    boundary, an OpenAPI schema, Prometheus-format ``/metrics``, and
    request-scoped correlation IDs.
  * Monitoring (ADR 0003): batch evaluation machinery — population
    stability index for data drift, degradation re-scoring through the
    audited backtester, reports that pin their inputs by SHA-256, and
    threshold-based alert rules.
  * Experiment tracking (ADR 0004): a digest-pinned run store —
    parameters, metrics, data provenance, and artifacts under ``mlruns/``.
  * Model registry (ADR 0005): named models as digest-pinned pointers
    into the run store, with stage promotion and byte-level verification,
    plus JSON round-tripping for the fitted baselines.
  * Orchestration: a seed-to-backtest ``pipelines`` module and the
    ``forecastforge`` console script (``info``, ``validate``, ``generate``,
    ``features``, ``backtest``, ``compare``, ``forecast``, ``pipeline``,
    ``runs``, ``registry``).

This module exposes package metadata so that the package is importable and
its version can be introspected by tooling (pip, build backends, CI, docs).
"""

from __future__ import annotations

from importlib import metadata

try:
    __version__: str = metadata.version("forecastforge")
except metadata.PackageNotFoundError:  # pragma: no cover
    # Package is not installed (e.g. running from a source checkout without
    # `pip install -e .`). Fall back to a development sentinel version.
    __version__ = "0.0.0.dev0"

__all__ = ["__version__"]
