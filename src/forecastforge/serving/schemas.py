"""The request and response contracts of the serving API.

The ADR pins the request shape: a forecast request carries everything
that determines the answer — the history rows, the model, its
parameters, the horizon, and the feature columns when the model requires
them. The response repeats that provenance plus the forecast, so a
client can audit the answer against its own payload without trusting a
server-side session.

These models are the FastAPI/pydantic layer; the structural time-series
checks (sorted ``DatetimeIndex``, finiteness, cadence) stay with
:class:`~forecastforge.schemas.time_series.TimeSeries` — the same code
path the CLI enforces, per the ADR.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "ForecastRequest",
    "ForecastResponse",
    "ForecastRow",
    "IntervalRow",
    "ModelDescriptor",
]


class HistoryRow(BaseModel):
    """One history observation: a timestamp plus numeric column values.

    Extra fields are collected verbatim, so a row may carry a ``close``
    price and any covariates the caller needs. Every extra value must be
    numeric — categorical or null extras are rejected here, before the
    structural validation runs.
    """

    model_config = ConfigDict(extra="allow")

    timestamp: datetime = Field(description="Observation timestamp (ISO 8601).")

    def numeric_extras(self) -> dict[str, float]:
        """Return the extra fields, coerced to floats.

        Raises:
            ValueError: If an extra field is not numeric.
        """
        extras = self.model_extra or {}
        values: dict[str, float] = {}
        for name, raw in extras.items():
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"column '{name}' must be numeric, got {type(raw).__name__}")
            values[name] = float(raw)
        return values


class ForecastRequest(BaseModel):
    """Everything that determines one forecast, in one payload."""

    model_config = ConfigDict(extra="forbid")

    series: list[HistoryRow] = Field(
        min_length=1,
        description="The history to fit on, in ascending timestamp order.",
    )
    column: str = Field(
        default="close",
        min_length=1,
        description="The history column to forecast.",
    )
    model: str = Field(
        min_length=1,
        description="Model identifier from the catalog (see GET /v1/models).",
    )
    model_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor overrides for the model, e.g. {'season': 5}.",
    )
    horizon: int = Field(
        ge=1,
        description="How many future periods to forecast.",
    )
    features: list[dict[str, float]] | None = Field(
        default=None,
        description=(
            "Exogenous rows aligned to the series, required by models with "
            "'requires_features': true (see GET /v1/models)."
        ),
    )

    @field_validator("series")
    @classmethod
    def _require_numeric_extras(cls, value: list[HistoryRow]) -> list[HistoryRow]:
        for row in value:
            try:
                row.numeric_extras()
            except ValueError as error:
                raise ValueError(str(error)) from error
        return value


class ForecastRow(BaseModel):
    """One forecast point: the timestamp it continues the index with."""

    timestamp: datetime
    value: float


class IntervalRow(BaseModel):
    """One prediction-interval band, when the model supports intervals."""

    timestamp: datetime
    lower: float
    upper: float


class ModelDescriptor(BaseModel):
    """One servable model, as GET /v1/models reports it."""

    name: str
    extra: str | None = Field(description="The optional extra the model needs, if any.")
    requires_features: bool
    supports_intervals: bool
    default_params: dict[str, Any]


class ForecastResponse(BaseModel):
    """The forecast plus the provenance needed to audit it.

    ``history_sha256`` pins the exact frame the forecast was computed on,
    with the same digest discipline the benchmark and monitoring reports
    use — the response is reproducible from the request that produced it.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    horizon: int
    column: str
    history_rows: int
    history_first: datetime
    history_last: datetime
    history_sha256: str
    forecast: list[ForecastRow]
    intervals: list[IntervalRow] | None = None
    model_params: dict[str, Any]
