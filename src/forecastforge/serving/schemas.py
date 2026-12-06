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

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "ForecastRequest",
    "ForecastResponse",
    "ForecastRow",
    "HistoryRow",
    "IntervalRow",
    "ModelDescriptor",
    "ParameterDescriptor",
    "RegisteredModelDescriptor",
    "RegistryForecastRequest",
    "RegistryForecastResponse",
    "RegistryVersionDescriptor",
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


class ParameterDescriptor(BaseModel):
    """One parameter a ``POST /v1/forecast`` request may set in ``model_params``.

    The serving API accepts only the parameters each model lists here,
    each within the stated bounds (see :mod:`forecastforge.serving.params`).
    """

    kind: str = Field(description="'integer', 'number', 'choice', or 'integer_tuple'.")
    description: str
    nullable: bool = Field(description="Whether JSON null is accepted.")
    minimum: float | None = Field(default=None, description="Lower bound, when bounded.")
    exclusive_minimum: bool | None = Field(
        default=None, description="Whether the lower bound itself is refused."
    )
    maximum: float | None = Field(default=None, description="Inclusive upper bound.")
    choices: list[str] | None = Field(default=None, description="Accepted values of a choice.")
    items: list[list[int]] | None = Field(
        default=None,
        description="Inclusive [minimum, maximum] per position of an integer tuple.",
    )


class ModelDescriptor(BaseModel):
    """One servable model, as GET /v1/models reports it."""

    name: str
    extra: str | None = Field(description="The optional extra the model needs, if any.")
    requires_features: bool
    supports_intervals: bool
    default_params: dict[str, Any]
    parameters: dict[str, ParameterDescriptor] = Field(
        default_factory=dict,
        description="The model_params this server accepts for the model, with their bounds.",
    )


class RegistryVersionDescriptor(BaseModel):
    """One registered version, as the registry routes report it.

    ``sha256`` is the full digest the version pins — the same value a
    successful forecast response quotes, so a client can check the two
    agree without touching the registry itself.
    """

    version: int
    run_id: str
    artifact: str
    sha256: str
    bytes: int
    registered_utc: str
    description: str | None = None
    tags: dict[str, Any] = Field(default_factory=dict)


class RegisteredModelDescriptor(BaseModel):
    """One registered model, as GET /v1/registry and GET /v1/registry/{name} report it."""

    name: str
    description: str | None = None
    tags: dict[str, Any] = Field(default_factory=dict)
    latest_version: int
    stages: dict[str, int]
    versions: list[RegistryVersionDescriptor]


class RegistryForecastRequest(BaseModel):
    """A registry-backed forecast request: model selection, nothing else.

    The request deliberately carries no history and no model overrides:
    the served forecast is the pinned artifact's own, on the timeline the
    artifact publishes (ADR 0006). Carrying a history would invite the
    misreading that the values are computed from it; overriding params
    would break the digest discipline the serve-time verification pins.
    Resolution is by ``version`` number or ``stage`` pointer — passing
    both is rejected — and by the latest version when neither is given.
    """

    model_config = ConfigDict(extra="forbid")

    version: int | None = Field(
        default=None,
        ge=1,
        description="A specific registered version to serve.",
    )
    stage: str | None = Field(
        default=None,
        description=(
            "A stage pointer to resolve ('staging' or 'production'), set by registry promotion."
        ),
    )

    @model_validator(mode="after")
    def _require_one_selector(self) -> RegistryForecastRequest:
        if self.version is not None and self.stage is not None:
            raise ValueError("pass either version or stage, not both")
        if self.stage is not None and self.stage not in ("staging", "production"):
            raise ValueError(f"stage must be 'staging' or 'production', got {self.stage!r}")
        return self


class RegistryForecastResponse(BaseModel):
    """A registry-backed forecast and its full pointer provenance.

    ``sha256`` is the artifact digest the serve-time verification checked;
    ``stage`` repeats the pointer a stage-addressed request resolved
    through. The forecast continues the artifact's own timeline, so the
    rows are reproducible from the pinned bytes alone.

    When the served artifact emits prediction intervals (a registered
    conformal model, ADR 0008), ``intervals`` carries the per-step bands
    and ``interval_level`` / ``interval_coverage`` quote their provenance:
    the coverage level the bounds answer at, and the calibration-set
    coverage ``k / n`` behind that level — the honest number next to the
    nominal one, since the conformal guarantee is approximate on
    autocorrelated series. A point-forecast artifact leaves all three
    unset.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    version: int
    run_id: str
    artifact: str
    sha256: str
    stage: str | None = None
    horizon: int
    forecast: list[ForecastRow]
    intervals: list[IntervalRow] | None = None
    interval_level: float | None = None
    interval_coverage: float | None = None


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
