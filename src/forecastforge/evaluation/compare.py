"""Multi-model comparison reports built on a walk-forward backtest.

One :meth:`WalkForwardBacktester.run` call already evaluates every model
against the same folds, and
:meth:`~forecastforge.evaluation.backtest.BacktestResult.summary` reduces
the tidy prediction frame to one metrics row per model. The two reports
here complete the comparison picture the CLI's ``compare`` command prints:

* :func:`rank_models` — the summary rows ordered best-first by a chosen
  metric, so the headline question ("which model should I ship?") has a
  deterministic answer instead of an eyeballed table.
* :func:`mae_by_step` — one MAE per horizon step per model, pooled across
  folds, showing how each model's accuracy decays as it forecasts further
  ahead of its origin.
"""

from __future__ import annotations

import pandas as pd

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestResult

#: Metrics where a lower value is better. ``directional_accuracy`` is the
#: only metric scored in percent, where a higher share of correctly signed
#: changes wins, so it ranks the other way around.
_LOWER_IS_BETTER: frozenset[str] = frozenset({"mae", "rmse", "smape", "mase"})

#: Every metric the ranking accepts, in the order the summary prints them.
METRICS: tuple[str, ...] = (
    "mae",
    "rmse",
    "smape",
    "mase",
    "directional_accuracy",
)


def mae_by_step(result: BacktestResult) -> pd.DataFrame:
    """Return the MAE of every model at every horizon step.

    Args:
        result: A backtest result with at least one prediction row.

    Returns:
        A frame indexed by horizon step (1-based, matching the ``horizon``
        column of the prediction frame) with one column per model in the
        result's insertion order. Each cell pools that model's absolute
        errors at that step across every fold, so row ``h`` answers "how
        much does the model miss when it forecasts ``h`` steps past its
        origin?".

    Raises:
        DataValidationError: If the result contains no predictions.
    """
    if result.predictions.empty:
        raise DataValidationError(
            "the backtest result has no predictions; run the backtester first"
        )
    errors = result.predictions.assign(
        _abs_error=(result.predictions["y_true"] - result.predictions["y_pred"]).abs()
    )
    pooled = errors.pivot_table(
        index="horizon",
        columns="model",
        values="_abs_error",
        aggfunc="mean",
        sort=True,
    )
    # pivot_table orders columns alphabetically; the comparison reports keep
    # the order the models were declared in, matching the summary table.
    return pooled.reindex(columns=list(result.models))


def rank_models(result: BacktestResult, metric: str = "mase") -> pd.DataFrame:
    """Return the summary metrics ordered best-first by ``metric``.

    Args:
        result: A backtest result with at least one model.
        metric: One of :data:`METRICS`. Every metric ranks ascending — a
            lower error is better — except ``directional_accuracy``, which
            ranks descending because a higher share of correctly signed
            changes is better.

    Returns:
        The summary frame (one metrics row per model, indexed by model
        name) sorted from the best model to the worst, so ``frame.index[0]``
        names the winner.

    Raises:
        DataValidationError: If ``metric`` is not a known metric, or the
            result contains no predictions.
    """
    if result.predictions.empty:
        raise DataValidationError(
            "the backtest result has no predictions; run the backtester first"
        )
    if metric not in METRICS:
        raise DataValidationError(f"unknown metric {metric!r}; available: {', '.join(METRICS)}")
    # predictions non-empty means at least one model contributed rows, so the
    # summary has one row per model and only needs ordering here.
    return result.summary().sort_values(metric, ascending=metric in _LOWER_IS_BETTER)
