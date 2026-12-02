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
======================================  =============
"""

from __future__ import annotations

from forecastforge.core.errors import ForecastForgeError

__all__ = ["HistoryTooLargeError", "UnknownModelError"]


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
