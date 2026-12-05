"""The stateless HTTP serving API (ADR 0002).

Every ``POST /v1/forecast`` carries the full history it should be
computed from; the server validates it with the same ``TimeSeries``
contract the CLI uses, constructs the requested model from the shared
catalog, fits per request, and returns the forecast. No fitted state is
ever stored, so a response is always reproducible from the request that
produced it.

Run it with::

    pip install "forecastforge[serving]"
    uvicorn forecastforge.serving.app:app

Routes:

* ``POST /v1/forecast`` — fit-per-request forecast.
* ``GET /v1/models`` — the servable catalog with each model's extra.
* ``GET /v1/health`` — liveness, package version, model inventory.
* ``GET /metrics`` — Prometheus-format process and request metrics
  (consumed by the monitoring design in ADR 0003).
* ``GET /v1/registry`` / ``GET /v1/registry/{name}`` — the registered
  models and their version pointers (ADR 0006, opt-in).
* ``POST /v1/registry/{name}/forecast`` — serve a registered model's
  pinned fitted state: the pointer is resolved, the artifact re-hashed
  against both pins, and the forecast continues the artifact's own
  timeline. A registered conformal model (ADR 0008) also serves its
  prediction intervals, quoted with the level and the calibration
  coverage they answer at.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.status import HTTP_413_CONTENT_TOO_LARGE
from starlette.types import ASGIApp

from forecastforge import __version__
from forecastforge.core.errors import (
    DataValidationError,
    ForecastForgeError,
    MissingOptionalDependencyError,
)
from forecastforge.models.base import Forecaster
from forecastforge.models.registry import ModelSpec, model_catalog
from forecastforge.monitoring.provenance import frame_digest
from forecastforge.registry import RegisteredModel
from forecastforge.schemas.time_series import TimeSeries, TimeSeriesMetadata
from forecastforge.serving import correlation
from forecastforge.serving.errors import (
    HistoryTooLargeError,
    RegistryIntegrityError,
    RegistryNotConfiguredError,
    RegistryResolutionError,
    RegistryUnserveableError,
    UnknownModelError,
)
from forecastforge.serving.metrics import default_registry
from forecastforge.serving.registry import RegistryService
from forecastforge.serving.request_log import RequestLogWriter, ServedRequest
from forecastforge.serving.schemas import (
    ForecastRequest,
    ForecastResponse,
    ForecastRow,
    IntervalRow,
    ModelDescriptor,
    RegisteredModelDescriptor,
    RegistryForecastRequest,
    RegistryForecastResponse,
    RegistryVersionDescriptor,
)
from forecastforge.serving.settings import ServingSettings

__all__ = ["app", "create_app"]

logger = logging.getLogger("forecastforge.serving")

_METRIC_HELP = {
    "ff_http_requests_total": "HTTP requests handled by the serving API.",
    "ff_http_request_duration_seconds": "Per-request handling duration.",
    "ff_process_uptime_seconds": "Seconds since the serving process started.",
    "ff_process_rss_bytes": "Resident memory of the serving process.",
    "ff_forecasts_total": "Forecasts produced, by model.",
    "ff_forecast_duration_seconds": "Forecast fit+predict duration, by model.",
    "ff_registry_forecasts_total": "Registry-backed forecasts served, by registered model.",
    "ff_registry_forecast_duration_seconds": (
        "Registry-backed serve duration — resolution, verification, and predict — by model."
    ),
    "ff_build_info": "Package version the server is running.",
}

_STARTED_AT = time.monotonic()
_MIN_CADENCE_ROWS = 2
_SECONDS_PER_DAY = 86_400

#: Route label keys keep the metrics series bounded: the raw path would
#: create one series per distinct URL as histories differ per request.
_ROUTE_LABELS = {
    "/v1/forecast": "forecast",
    "/v1/models": "models",
    "/v1/health": "health",
    "/metrics": "metrics",
}


def _route_label(path: str) -> str:
    """The bounded route label for a request path.

    Registry routes are collapsed onto one label the same way: their
    paths carry model names, which would multiply series per model.
    """
    known = _ROUTE_LABELS.get(path)
    if known is not None:
        return known
    if path.startswith("/v1/registry"):
        return "registry"
    return "other"


def _mount_registry_routes(application: FastAPI) -> None:
    """Mount the ADR 0006 registry surface on the application.

    Split out of :func:`create_app` so the factory stays readable: the
    registry surface is one coherent feature — a listing, a detail, and
    a serve route — sharing one descriptor conversion.
    """

    def registry_service() -> RegistryService:
        service: RegistryService = application.state.registry_service
        return service

    def descriptor(source: RegisteredModel) -> RegisteredModelDescriptor:
        """Convert a registry record view into its response schema."""
        return RegisteredModelDescriptor(
            name=source.name,
            description=source.description,
            tags=dict(source.tags),
            latest_version=source.latest_version,
            stages=dict(source.stages),
            versions=[
                RegistryVersionDescriptor(
                    version=version.version,
                    run_id=version.run_id,
                    artifact=version.artifact,
                    sha256=version.sha256,
                    bytes=version.bytes,
                    registered_utc=version.registered_utc,
                    description=version.description,
                    tags=dict(version.tags),
                )
                for version in source.versions
            ],
        )

    @application.get(
        "/v1/registry",
        response_model=list[RegisteredModelDescriptor],
        responses={503: {"description": "Registry-backed serving is not configured"}},
    )
    def registry_models() -> list[RegisteredModelDescriptor]:
        """List the registered models and their version pointers (ADR 0006)."""
        return [descriptor(model) for model in registry_service().list_models()]

    @application.get(
        "/v1/registry/{name}",
        response_model=RegisteredModelDescriptor,
        responses={
            404: {"description": "Unknown registered model"},
            503: {"description": "Registry-backed serving is not configured"},
        },
    )
    def registry_model(name: str) -> RegisteredModelDescriptor:
        """One registered model's full pointer record."""
        return descriptor(registry_service().show(name))

    @application.post(
        "/v1/registry/{name}/forecast",
        response_model=RegistryForecastResponse,
        responses={
            404: {"description": "Unknown model, version, or stage"},
            422: {"description": "version and stage are both set, or the stage is unknown"},
            500: {"description": "Serve-time verification refused: drifted or missing artifact"},
            503: {
                "description": (
                    "Registry-backed serving is not configured, or the artifact "
                    "cannot back a forecast"
                )
            },
        },
    )
    def registry_forecast(name: str, request: RegistryForecastRequest) -> RegistryForecastResponse:
        """Serve a registered model: resolve, verify, restore, predict.

        The response is the pinned artifact's own forecast, continuing
        the artifact's timeline, quoted with the digest that was served.
        """
        service = registry_service()
        started = time.perf_counter()
        registration = service.serve(name, version=request.version, stage=request.stage)
        values = registration.model.predict()
        stamps = service.forecast_stamps(registration)
        elapsed = time.perf_counter() - started
        default_registry.inc(
            "ff_registry_forecasts_total",
            help_text=_METRIC_HELP["ff_registry_forecasts_total"],
            labels={"model": name},
        )
        default_registry.observe(
            "ff_registry_forecast_duration_seconds",
            help_text=_METRIC_HELP["ff_registry_forecast_duration_seconds"],
            labels={"model": name},
            value=elapsed,
        )
        intervals: list[IntervalRow] | None = None
        if type(registration.model).supports_intervals:
            lower, upper = registration.model.predict_interval()
            intervals = [
                IntervalRow(timestamp=stamp, lower=float(low), upper=float(high))
                for stamp, low, high in zip(stamps, lower, upper, strict=True)
            ]
            interval_level, interval_coverage = _interval_provenance(registration.model)
        else:
            interval_level, interval_coverage = None, None
        return RegistryForecastResponse(
            model=registration.record.model,
            version=registration.record.version,
            run_id=registration.record.run_id,
            artifact=registration.record.artifact,
            sha256=registration.record.sha256,
            stage=registration.stage,
            horizon=registration.model.horizon,
            forecast=[
                ForecastRow(timestamp=stamp, value=float(value))
                for stamp, value in zip(stamps, values, strict=True)
            ],
            intervals=intervals,
            interval_level=interval_level,
            interval_coverage=interval_coverage,
        )


class _CorrelationMiddleware(BaseHTTPMiddleware):
    """Stamp a correlation ID on every request and echo it back."""

    def __init__(self, app: ASGIApp, header: str) -> None:
        super().__init__(app)
        self._header = header

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        incoming = request.headers.get(self._header) or ""
        correlation_id = (
            correlation.set_correlation_id(incoming)
            if incoming
            else correlation.new_correlation_id()
        )
        response = await call_next(request)
        response.headers[self._header] = correlation_id
        return response


class _MetricsMiddleware(BaseHTTPMiddleware):
    """Record request count and duration, and log the access line."""

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        route = _route_label(request.url.path)
        started = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - started
        status = str(response.status_code)
        default_registry.inc(
            "ff_http_requests_total",
            help_text=_METRIC_HELP["ff_http_requests_total"],
            labels={"route": route, "method": request.method, "status": status},
        )
        default_registry.observe(
            "ff_http_request_duration_seconds",
            help_text=_METRIC_HELP["ff_http_request_duration_seconds"],
            labels={"route": route},
            value=duration,
        )
        logger.info(
            "%s %s -> %s in %.3fs",
            request.method,
            request.url.path,
            response.status_code,
            duration,
        )
        return response


def _record_request(
    application: FastAPI,
    request: ForecastRequest,
    response: ForecastResponse,
    frame: pd.DataFrame,
) -> None:
    """Append the served request to the configured log, when recording is on.

    The rows are serialized from the very frame the digest was computed
    over, so a reconstructed frame digests identically — the property the
    monitoring job's audit relies on. A recording failure raises rather
    than silently dropping the record: the deployment asked for the log,
    and losing one is the deployment's breakage, not the caller's.
    """
    writer: RequestLogWriter | None = getattr(application.state, "request_log", None)
    if writer is None:
        return
    rows = [
        {
            "timestamp": stamp.isoformat(),
            **{name: float(value) for name, value in zip(frame.columns, values, strict=True)},
        }
        for stamp, values in zip(frame.index, frame.itertuples(index=False, name=None), strict=True)
    ]
    writer.append(
        ServedRequest(
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
            request_id=correlation.current_correlation_id(),
            model=response.model,
            model_params=response.model_params,
            horizon=response.horizon,
            column=response.column,
            history_sha256=response.history_sha256,
            rows=rows,
        )
    )


def _history_frame(request: ForecastRequest) -> pd.DataFrame:
    """Build the history frame exactly as the client sent it.

    Raises:
        DataValidationError: If no usable target column is present, or a
            row is malformed.
    """
    rows: list[dict[str, Any]] = []
    for row in request.series:
        try:
            values = row.numeric_extras()
        except ValueError as error:
            raise DataValidationError(str(error)) from error
        rows.append({"timestamp": row.timestamp, **values})
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.set_index("timestamp")
    if request.column not in frame.columns:
        raise DataValidationError(
            f"column '{request.column}' is not in the payload columns: "
            f"{', '.join(name for name in frame.columns if name != request.column)}"
        )
    return frame


def _forecast_payload(request: ForecastRequest, settings: ServingSettings) -> TimeSeries:
    """Validate the request into a :class:`TimeSeries`.

    The structural checks (sorted unique ``DatetimeIndex``, finiteness)
    run inside :class:`TimeSeries` — the same contract the CLI enforces —
    so the API boundary produces the same errors the CLI produces.
    """
    if len(request.series) > settings.max_history_rows:
        raise HistoryTooLargeError(
            f"history carries {len(request.series)} rows; the documented maximum "
            f"is {settings.max_history_rows}"
        )
    if request.horizon > settings.max_horizon:
        raise DataValidationError(
            f"horizon {request.horizon} exceeds the documented maximum {settings.max_horizon}"
        )
    frame = _history_frame(request)
    covariates: tuple[str, ...] = ()
    if request.features is not None:
        if len(request.features) != len(request.series):
            raise DataValidationError(
                f"features carry {len(request.features)} rows for "
                f"{len(request.series)} history rows; they must align"
            )
        feature_names = sorted({name for row in request.features for name in row})
        if not feature_names:
            raise DataValidationError("features were sent but carry no columns")
        feature_frame = pd.DataFrame(request.features, index=frame.index)
        frame = frame.join(feature_frame)
        covariates = tuple(feature_names)
    return TimeSeries(
        frame=frame,
        target=request.column,
        metadata=TimeSeriesMetadata(symbol="http", source="serving-api"),
        covariates=covariates,
    )


def _build_forecaster(request: ForecastRequest, spec: ModelSpec) -> Forecaster:
    """Construct the requested model from the shared catalog.

    Unknown identifiers raise :class:`UnknownModelError` (HTTP 404); a
    model behind an uninstalled extra raises
    :class:`MissingOptionalDependencyError` (HTTP 503, with the extra to
    install); invalid ``model_params`` surface as
    :class:`DataValidationError` (HTTP 422).
    """
    if request.model not in model_catalog():
        raise UnknownModelError(
            f"unknown model '{request.model}'; the catalog carries "
            f"{', '.join(sorted(model_catalog()))}"
        )
    params = dict(spec.default_params)
    params.update(request.model_params)
    params["horizon"] = request.horizon
    try:
        return spec.build(**params)
    except TypeError as error:
        raise DataValidationError(f"invalid model_params for '{request.model}': {error}") from error


def _mount_error_handlers(application: FastAPI) -> None:
    """Mount the ADR 0002 + ADR 0006 error mapping on the application.

    The mapping lives in one table the module docstring carries; the
    handlers implement it row by row.
    """

    @application.exception_handler(DataValidationError)
    async def _data_validation_handler(request: Request, exc: DataValidationError) -> Response:
        return Response(status_code=422, content=str(exc), media_type="text/plain")

    @application.exception_handler(UnknownModelError)
    async def _unknown_model_handler(request: Request, exc: UnknownModelError) -> Response:
        return Response(status_code=404, content=str(exc), media_type="text/plain")

    @application.exception_handler(MissingOptionalDependencyError)
    async def _missing_extra_handler(
        request: Request, exc: MissingOptionalDependencyError
    ) -> Response:
        return Response(status_code=503, content=str(exc), media_type="text/plain")

    @application.exception_handler(HistoryTooLargeError)
    async def _history_too_large_handler(request: Request, exc: HistoryTooLargeError) -> Response:
        return Response(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            content=str(exc),
            media_type="text/plain",
        )

    @application.exception_handler(RegistryNotConfiguredError)
    async def _registry_not_configured_handler(
        request: Request, exc: RegistryNotConfiguredError
    ) -> Response:
        return Response(status_code=503, content=str(exc), media_type="text/plain")

    @application.exception_handler(RegistryResolutionError)
    async def _registry_resolution_handler(
        request: Request, exc: RegistryResolutionError
    ) -> Response:
        return Response(status_code=404, content=str(exc), media_type="text/plain")

    @application.exception_handler(RegistryIntegrityError)
    async def _registry_integrity_handler(
        request: Request, exc: RegistryIntegrityError
    ) -> Response:
        logger.error("registry-backed serve refused: %s", exc)
        return Response(status_code=500, content=str(exc), media_type="text/plain")

    @application.exception_handler(RegistryUnserveableError)
    async def _registry_unserveable_handler(
        request: Request, exc: RegistryUnserveableError
    ) -> Response:
        return Response(status_code=503, content=str(exc), media_type="text/plain")


def _mount_observability_routes(application: FastAPI) -> None:
    """Mount the liveness and metrics routes (ADR 0002 + ADR 0003)."""

    @application.get("/v1/health")
    def health() -> dict[str, Any]:
        """Liveness with the package version and the model inventory.

        The registry state rides along so a probe can see whether
        registry-backed serving is on and how many models it lists; a
        registry that cannot be read is reported, never raised — the
        liveness answer stays 200 and the failure shows in the payload.
        """
        registry_service: RegistryService = application.state.registry_service
        registry_state: dict[str, Any] = {"configured": registry_service.configured}
        if registry_service.configured:
            try:
                registry_state["models"] = len(registry_service.list_models())
            except (ForecastForgeError, OSError) as error:
                registry_state["models"] = None
                registry_state["error"] = f"registry root is not readable: {error}"
        return {
            "status": "ok",
            "version": __version__,
            "models": sorted(model_catalog()),
            "registry": registry_state,
        }

    @application.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> Response:
        """Prometheus-format metrics; scraped, never pushed (ADR 0003)."""
        default_registry.set(
            "ff_process_uptime_seconds",
            help_text=_METRIC_HELP["ff_process_uptime_seconds"],
            value=time.monotonic() - _STARTED_AT,
        )
        rss = _resident_memory_bytes()
        if rss is not None:
            default_registry.set(
                "ff_process_rss_bytes",
                help_text=_METRIC_HELP["ff_process_rss_bytes"],
                value=float(rss),
            )
        default_registry.set(
            "ff_build_info",
            help_text=_METRIC_HELP["ff_build_info"],
            labels={"version": __version__},
            value=1.0,
        )
        return Response(content=default_registry.render(), media_type="text/plain; version=0.0.4")


def create_app(settings: ServingSettings | None = None) -> FastAPI:
    """Build the serving application.

    Args:
        settings: Request limits and identity knobs; ``None`` reads the
            environment defaults.

    Returns:
        The FastAPI application. Module-level ``app`` is
        ``create_app()`` with the environment's settings.
    """
    resolved = settings if settings is not None else ServingSettings()
    application = FastAPI(
        title="ForecastForge Serving API",
        description=(
            "Stateless, fit-per-request forecasts. Every request carries the "
            "history it should be computed from (ADR 0002); no fitted state "
            "is ever stored."
        ),
        version=__version__,
    )
    application.add_middleware(_CorrelationMiddleware, header=resolved.request_id_header)
    application.add_middleware(_MetricsMiddleware)
    # Opt-in served-request recording (ADR 0003's data plumbing): None by
    # default, so the default application stores nothing at all.
    application.state.request_log = (
        RequestLogWriter(resolved.request_log_path)
        if resolved.request_log_path is not None
        else None
    )
    # Opt-in registry-backed serving (ADR 0006): None by default, so the
    # default application serves the catalog only and the registry routes
    # answer 503 naming the setting to set.
    application.state.registry_service = RegistryService(
        resolved.registry_root, store_root=resolved.run_store
    )
    _mount_registry_routes(application)
    _mount_error_handlers(application)
    _mount_observability_routes(application)

    @application.post(
        "/v1/forecast",
        response_model=ForecastResponse,
        responses={
            404: {"description": "Unknown model identifier"},
            413: {"description": "History exceeds the documented maximum"},
            422: {"description": "History violates the TimeSeries contract"},
            503: {"description": "Model's optional extra is not installed"},
        },
    )
    def forecast(request: ForecastRequest) -> ForecastResponse:
        """Fit the named model on the carried history and return the forecast."""
        catalog = model_catalog()
        spec = catalog.get(request.model)
        if spec is None:
            raise UnknownModelError(
                f"unknown model '{request.model}'; the catalog carries {', '.join(sorted(catalog))}"
            )
        if spec.requires_features and request.features is None:
            raise DataValidationError(
                f"model '{request.model}' requires exogenous features; "
                "send them in the 'features' field"
            )
        time_series = _forecast_payload(request, resolved)
        forecaster = _build_forecaster(request, spec)
        history = time_series.target_series
        started = time.perf_counter()
        if spec.requires_features:
            forecaster.fit(history, features=time_series.frame[list(time_series.covariates)])
        else:
            forecaster.fit(history)
        values = forecaster.predict()
        elapsed = time.perf_counter() - started
        default_registry.inc(
            "ff_forecasts_total",
            help_text=_METRIC_HELP["ff_forecasts_total"],
            labels={"model": request.model},
        )
        default_registry.observe(
            "ff_forecast_duration_seconds",
            help_text=_METRIC_HELP["ff_forecast_duration_seconds"],
            labels={"model": request.model},
            value=elapsed,
        )
        index = time_series.index
        future_index = pd.date_range(
            start=index[-1], periods=request.horizon + 1, freq=_cadence(index)
        )[1:]
        intervals: list[IntervalRow] | None = None
        if spec.supports_intervals:
            lower, upper = forecaster.predict_interval()
            intervals = [
                IntervalRow(timestamp=stamp, lower=float(low), upper=float(high))
                for stamp, low, high in zip(future_index, lower, upper, strict=True)
            ]
        response = ForecastResponse(
            model=request.model,
            horizon=request.horizon,
            column=request.column,
            history_rows=len(time_series),
            history_first=index[0].to_pydatetime(),
            history_last=index[-1].to_pydatetime(),
            history_sha256=frame_digest(time_series.frame),
            forecast=[
                ForecastRow(timestamp=stamp, value=float(value))
                for stamp, value in zip(future_index, values, strict=True)
            ],
            intervals=intervals,
            model_params=dict(request.model_params),
        )
        _record_request(application, request, response, time_series.frame)
        return response

    @application.get("/v1/models", response_model=list[ModelDescriptor])
    def models() -> list[ModelDescriptor]:
        """List the models the catalog carries, and what each requires."""
        return [
            ModelDescriptor(
                name=spec.name,
                extra=spec.extra,
                requires_features=spec.requires_features,
                supports_intervals=spec.supports_intervals,
                default_params=dict(spec.default_params),
            )
            for spec in model_catalog().values()
        ]

    return application


def _cadence(index: pd.DatetimeIndex) -> str:
    """Return the index cadence the forecast continues it with.

    Raises:
        DataValidationError: When the cadence cannot be inferred from at
            least two consecutive stamps.
    """
    if len(index) < _MIN_CADENCE_ROWS:
        raise DataValidationError(
            "the history carries a single row; the forecast cadence is ambiguous"
        )
    # The future-behavior option returns an offset object instead of a
    # string and, being set, also silences pandas' migration warning;
    # ``freqstr`` gives the same string the old behavior returned.
    with pd.option_context("future.infer_freq_returns_offset", True):
        inferred = pd.infer_freq(index)
    if inferred is None:
        return _median_spacing(index)
    return str(getattr(inferred, "freqstr", inferred))


def _median_spacing(index: pd.DatetimeIndex) -> str:
    """Fall back to the median spacing as a pandas offset string."""
    deltas = (index[1:] - index[:-1]).to_numpy()
    median = pd.Timedelta(np.median(deltas))
    if median <= pd.Timedelta(0):
        raise DataValidationError("history timestamps are not strictly increasing")
    seconds = median.total_seconds()
    if seconds % _SECONDS_PER_DAY == 0 and seconds >= _SECONDS_PER_DAY:
        return f"{int(seconds // _SECONDS_PER_DAY)}D"
    return f"{int(seconds * 1000)}ms"


def _interval_provenance(model: Forecaster) -> tuple[float | None, float | None]:
    """The level and calibration coverage a served interval quotes, when known.

    Only the conformal wrapper (ADR 0008) can answer: its calibrator's
    ``diagnose`` reports the nominal level and the calibration-set
    coverage ``k / n`` the quantile position implies — the honest number
    published next to the bounds so a client can see the approximation
    the exchangeability caveat admits. Any other interval-capable model
    serves bounds without provenance rather than invented numbers.

    The import is local for the same reason the wrapper map in the
    registry serialization is: the wrapper pulls the evaluation stack,
    and this module must import cleanly for a point-forecast-only
    deployment.
    """
    from forecastforge.models.conformal import ConformalForecaster  # noqa: PLC0415

    if not isinstance(model, ConformalForecaster):
        return None, None
    diagnostics = model.calibrator.diagnose()
    return (
        float(cast("float", diagnostics["level"])),
        float(cast("float", diagnostics["calibration_coverage"])),
    )


def _resident_memory_bytes() -> int | None:
    """Return the process RSS, or ``None`` where the platform cannot."""
    try:
        # Platform-dependent module: kept lazy so the package imports on
        # platforms without it (the metric is simply omitted there).
        import resource  # noqa: PLC0415

        # ru_maxrss is KiB on Linux and bytes on macOS; the serving docs
        # say which platform the deployment runs on, and Linux containers
        # are the ADR's deployment shape.
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:  # pragma: no cover - platform-dependent
        return None


#: The application uvicorn runs by default.
app = create_app()
