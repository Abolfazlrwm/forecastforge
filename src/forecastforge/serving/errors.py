"""Serving-specific failures and their HTTP mapping.

The ADR 0002 error mapping is mechanical and lives here in one table the
exception handlers implement:

======================================  =============
Failure                                 HTTP status
======================================  =============
Structural violations of the            422
``TimeSeries`` contract
(``DataValidationError``)
Unknown model identifier                404
(:class:`UnknownModelError`)
Model behind an extra the server        503
does not have
(:class:`MissingOptionalDependencyError`)
History longer than the documented      413
maximum (:class:`HistoryTooLargeError`)
Registry-backed serving is not          503
configured (``RegistryNotConfiguredError``)
Unknown registered model, version, or   404
stage (``RegistryResolutionError``)
Registered artifact failed its digest   500
verification (``RegistryIntegrityError``)
Registered artifact cannot back a       503
forecast (``RegistryUnserveableError``)
======================================  =============
"""

from __future__ import annotations

from forecastforge.core.errors import ForecastForgeError

__all__ = [
    "HistoryTooLargeError",
    "RegistryIntegrityError",
    "RegistryNotConfiguredError",
    "RegistryResolutionError",
    "RegistryUnserveableError",
    "UnknownModelError",
]


class UnknownModelError(ForecastForgeError):
    """Raised when a request names a model the catalog does not carry.

    Mapped to HTTP 404: the model is not something this server knows at
    any configuration, so it is a lookup failure, not a validation one.
    """


class HistoryTooLargeError(ForecastForgeError):
    """Raised when a history payload exceeds the documented maximum.

    Mapped to HTTP 413: the request is rejected before any fit so an
    oversize payload cannot inflate a worker (the ADR's fail-fast
    requirement).
    """


class RegistryNotConfiguredError(ForecastForgeError):
    """Raised when a registry route is hit without a configured registry.

    Registry-backed serving (ADR 0006) is opt-in: the deployment sets
    ``FORECASTFORGE_SERVING_REGISTRY`` to its registry root. Mapped to
    HTTP 503 with the exact setting to set, so a missing configuration
    reads as the deployment's state rather than as a client error.
    """


class RegistryResolutionError(ForecastForgeError):
    """Raised when a registry pointer cannot be resolved.

    Unknown model name, unknown version, or a stage pointer that is not
    set. Mapped to HTTP 404: the lookup failed against this deployment's
    registry, the same reading as an unknown catalog model.
    """


class RegistryIntegrityError(ForecastForgeError):
    """Raised when a registered artifact fails its serve-time verification.

    Before a registered model is served, the artifact's bytes are re-hashed
    against both the registry pin and the run record's pin — the release
    checksum discipline applied per request. A ``drifted`` or ``missing``
    verdict refuses the serve with HTTP 500: the deployment's model supply
    is broken and must be fixed (re-register or restore the run), not
    retried. The message names the verdict so an operator's search finds it.
    """


class RegistryUnserveableError(ForecastForgeError):
    """Raised when a verified artifact still cannot back a forecast.

    Two causes, both configuration-level: the artifact's model class does
    not support JSON restoration (only the baselines do), or the artifact
    predates the timeline-carrying format and carries no forecast origin.
    Mapped to HTTP 503 with the fix named in the message.
    """
