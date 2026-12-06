"""Operational settings for the serving application.

The ADR's operational envelope is explicit: a documented maximum history
length and a documented horizon cap, overridable from the environment so
a deployment can tune them without touching code. Everything else about
the API is fixed by the ADR, not configurable.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["ServingSettings"]


class ServingSettings(BaseSettings):
    """The request limits and identity knobs of the serving application.

    Attributes:
        max_history_rows: The longest history a request may carry. Longer
            histories fail fast with HTTP 413 rather than inflating a fit.
        max_horizon: The longest horizon a request may ask for; beyond it
            the request is rejected with HTTP 422. Bounds the response and
            keeps the documented per-model latency budgets meaningful.
        max_body_bytes: The largest request body the server reads, in
            bytes. Enforced before the JSON is parsed — from the
            ``Content-Length`` header when present and on the streamed
            bytes otherwise — so an oversize payload is refused with HTTP
            413 without being buffered or decoded. The default (32 MiB)
            leaves headroom over a maximum-length history with covariates.
        request_id_header: The header callers use to propagate a
            correlation ID (ADR 0003).
        request_log_path: When set, every successfully served
            ``POST /v1/forecast`` is appended to this JSONL file — one
            line per request, carrying the history rows and the
            ``history_sha256`` digest the response pinned. This is the
            data plumbing ADR 0003's served-history monitoring reads;
            recording is opt-in and the default records nothing, so
            statelessness stays the default.
        registry_root: When set, registry-backed serving (ADR 0006) is
            on: the routes under ``/v1/registry`` resolve registered
            models against this root, re-hash the pointed-to artifact,
            and serve the pinned fitted state. ``None`` keeps the
            surface unconfigured — the routes answer HTTP 503 naming
            this setting.
        run_store: The run store registry pointers resolve into;
            ``None`` uses the library default (``mlruns/``). Verification
            and the artifact path read the same root, so a deployment
            with a relocated run store sets this once.

    Environment override:
        ``FORECASTFORGE_SERVING_MAX_HISTORY_ROWS``,
        ``FORECASTFORGE_SERVING_MAX_HORIZON``,
        ``FORECASTFORGE_SERVING_MAX_BODY_BYTES``,
        ``FORECASTFORGE_SERVING_REQUEST_ID_HEADER``,
        ``FORECASTFORGE_SERVING_REQUEST_LOG``,
        ``FORECASTFORGE_SERVING_REGISTRY``, and
        ``FORECASTFORGE_SERVING_RUN_STORE``.

    Raises:
        ValueError: If any bound is out of range; the server refuses to
            start with an unsafe limit.
    """

    model_config = SettingsConfigDict(
        env_prefix="FORECASTFORGE_SERVING_",
        frozen=True,
        extra="ignore",
        # Init calls keep using the field names; the aliases above decide
        # the environment variable names.
        populate_by_name=True,
    )

    max_history_rows: int = 100_000
    max_horizon: int = 128
    max_body_bytes: int = 32 * 1024 * 1024
    request_id_header: str = "X-Request-ID"
    request_log_path: Path | None = None
    # The registry fields are aliased explicitly: the documented names in
    # the ADR and the docs are FORECASTFORGE_SERVING_REGISTRY and
    # FORECASTFORGE_SERVING_RUN_STORE, not the prefix-plus-field-name
    # spellings the default would compute (..._REGISTRY_ROOT, ..._RUN_STORE).
    registry_root: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("FORECASTFORGE_SERVING_REGISTRY"),
    )
    run_store: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("FORECASTFORGE_SERVING_RUN_STORE"),
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> ServingSettings:
        if self.max_history_rows <= 0:
            raise ValueError(f"max_history_rows must be positive, got {self.max_history_rows}")
        if self.max_horizon <= 0:
            raise ValueError(f"max_horizon must be positive, got {self.max_horizon}")
        if self.max_body_bytes <= 0:
            raise ValueError(f"max_body_bytes must be positive, got {self.max_body_bytes}")
        if not self.request_id_header:
            raise ValueError("request_id_header must be a non-empty header name")
        return self
