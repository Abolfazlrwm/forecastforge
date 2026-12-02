"""The forecast-performance monitor: re-scoring with the audited machinery.

ADR 0003: as realized outcomes accumulate, a scheduled job re-scores
served histories with :mod:`forecastforge.evaluation.metrics` on the same
fold layout the backtester uses, so a degradation claim is reproducible
with the audited code paths rather than a side implementation. This
module therefore contains no metric math at all — it runs the
:class:`~forecastforge.evaluation.backtest.WalkForwardBacktester` and
reads MASE off its summary, then reports the recent-to-reference
degradation ratio per model.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import pandas as pd

from forecastforge.core.errors import DataValidationError
from forecastforge.evaluation.backtest import BacktestConfig, WalkForwardBacktester
from forecastforge.models.base import Forecaster
from forecastforge.monitoring.provenance import provenance_lines, window_provenance

__all__ = ["PerformanceMonitor", "PerformanceReport"]

#: The default degradation bound: a model is "degraded" when its recent
#: MASE exceeds the reference window's MASE by this multiple.
DEFAULT_DEGRADATION_MULTIPLE = 1.5


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    """The pinned result of one performance re-scoring run.

    Attributes:
        run_id: Caller-supplied identifier for the scheduled run.
        reference: Provenance of the reference window (row span, digest).
        recent: Provenance of the window under test.
        models: Model names in the order they were scored.
        mase_reference: MASE per model on the reference window.
        mase_recent: MASE per model on the recent window.
        degradation: ``mase_recent / mase_reference`` per model.
        threshold_multiple: The bound the verdicts were taken against.
        coverage: Optional per-model interval coverage on the recent
            window, present when served models support intervals.
    """

    run_id: str
    reference: dict[str, Any]
    recent: dict[str, Any]
    models: tuple[str, ...]
    mase_reference: dict[str, float]
    mase_recent: dict[str, float]
    degradation: dict[str, float]
    threshold_multiple: float
    coverage: Mapping[str, float] | None = None

    @property
    def degraded(self) -> bool:
        """Whether any model exceeds the degradation bound."""
        return any(ratio > self.threshold_multiple for ratio in self.degradation.values())

    def to_markdown(self) -> str:
        """Render the report as the markdown format the docs show."""
        lines = [
            f"## Forecast performance report — run `{self.run_id}`",
            "",
            f"Degradation bound: **x{self.threshold_multiple}** of the reference "
            f"MASE · verdict: **{'degraded' if self.degraded else 'healthy'}**",
            "",
            provenance_lines(self.reference),
            provenance_lines(self.recent),
            "",
            "| model | MASE (reference) | MASE (recent) | degradation | verdict |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in self.models:
            ratio = self.degradation[name]
            lines.append(
                f"| {name} | {self.mase_reference[name]:.4f} | "
                f"{self.mase_recent[name]:.4f} | x{ratio:.3f} | "
                f"{'degraded' if ratio > self.threshold_multiple else 'healthy'} |"
            )
        return "\n".join(lines)


class PerformanceMonitor:
    """Re-score a served history against a pinned reference window.

    Args:
        reference: The reference window's target series — the period the
            current MASE baselines were measured on, typically at model
            acceptance time.
        models: The model set to score, keyed by name. Pass the same
            mapping :func:`~forecastforge.evaluation.benchmark.build_models`
            produces, so monitoring scores exactly the models the
            benchmarks ran (the one-catalog discipline, ADR 0003).
        config: The walk-forward fold layout. The same layout is applied
            to the reference and the recent window, so the two MASE
            columns are comparable.
        threshold_multiple: The degradation bound for the verdict.

    Raises:
        DataValidationError: If ``models`` is empty or the reference
            window is too short for the requested fold layout.
    """

    def __init__(
        self,
        reference: pd.Series,
        models: Mapping[str, Forecaster],
        config: BacktestConfig,
        *,
        threshold_multiple: float = DEFAULT_DEGRADATION_MULTIPLE,
    ) -> None:
        if not models:
            raise DataValidationError("the model set is empty; monitoring needs models to score")
        if threshold_multiple <= 0:
            raise DataValidationError(
                f"threshold_multiple must be positive, got {threshold_multiple}"
            )
        feature_models = sorted(name for name, model in models.items() if model.requires_features)
        if feature_models:
            raise DataValidationError(
                "the performance monitor scores univariate served histories; "
                "exclude feature-requiring models ("
                + ", ".join(feature_models)
                + ") or wire a feature pipeline first"
            )
        self._models = dict(models)
        self._config = config
        self._threshold = threshold_multiple
        self._reference_frame = reference.rename("value").to_frame()
        self._reference_scores = self._score(self._reference_frame)
        if any(score <= 0 for score in self._reference_scores.values()):
            raise DataValidationError(
                "the reference window produced a non-positive MASE; "
                "degradation ratios are undefined against it"
            )

    @property
    def reference_provenance(self) -> dict[str, Any]:
        """The pinned reference window's provenance block."""
        return window_provenance(self._reference_frame, label="reference")

    def _score(self, series_frame: pd.DataFrame) -> dict[str, float]:
        """Run the audited backtester over one window and return its MASE.

        The backtester clones every model per fold, so the same model
        instances can be re-scored window after window without one run's
        fitted state bleeding into the next.
        """
        result = WalkForwardBacktester(self._config).run(series_frame["value"], self._models)
        summary = result.summary()
        if "mase" not in summary.columns:
            raise DataValidationError("the backtester summary carries no MASE column")
        scores: dict[str, float] = {}
        for name in self._models:
            if name not in summary.index:
                raise DataValidationError(f"model '{name}' is missing from the backtest summary")
            scores[name] = float(cast("float", summary.loc[name, "mase"]))
        return scores

    def score(self, recent: pd.Series, *, run_id: str = "recent") -> PerformanceReport:
        """Score one recent window and compare it with the reference.

        Args:
            recent: The recent window's target series, with realized
                outcomes the models can be scored against.
            run_id: Label recorded for this run in the report.

        Returns:
            The pinned :class:`PerformanceReport`.

        Raises:
            DataValidationError: If the recent window violates the fold
                layout or a model fails to score.
        """
        recent_frame = recent.rename("value").to_frame()
        recent_scores = self._score(recent_frame)
        degradation = {
            name: recent_scores[name] / self._reference_scores[name] for name in self._models
        }
        return PerformanceReport(
            run_id=run_id,
            reference=self.reference_provenance,
            recent=window_provenance(recent_frame, label="recent"),
            models=tuple(self._models),
            mase_reference=dict(self._reference_scores),
            mase_recent=recent_scores,
            degradation=degradation,
            threshold_multiple=self._threshold,
        )
