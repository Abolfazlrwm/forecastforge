"""Request-scoped correlation IDs for the serving layer.

ADR 0003 commits the structured logging configuration to correlation IDs
once the serving layer exists. A middleware stamps every request with an
ID — taken from the caller's ``X-Request-ID`` header when present,
generated otherwise — and a logging filter makes it available to every
log record emitted while that request is being handled.
"""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

__all__ = [
    "CORRELATION_HEADER",
    "CorrelationIdFilter",
    "current_correlation_id",
    "new_correlation_id",
    "reset_correlation_id",
    "set_correlation_id",
]

#: The HTTP header callers use to propagate their own correlation ID.
CORRELATION_HEADER = "X-Request-ID"

_CORRELATION_ID: ContextVar[str] = ContextVar("forecastforge_correlation_id", default="-")

# A correlation ID travels in a log field and an HTTP header; it stays
# short, printable, and free of control characters.
_MAX_CORRELATION_LENGTH = 64


def set_correlation_id(value: str) -> str:
    """Set the correlation ID for the current request context.

    Args:
        value: The caller's ID. Whitespace is stripped, control characters
            are dropped, and anything longer than 64 characters is
            truncated, so hostile headers cannot inflate log lines.

    Returns:
        The sanitized value that was actually set.
    """
    cleaned = "".join(char for char in value.strip() if char.isprintable())
    cleaned = cleaned[:_MAX_CORRELATION_LENGTH] or "-"
    _CORRELATION_ID.set(cleaned)
    return cleaned


def current_correlation_id() -> str:
    """Return the correlation ID of the current context (``-`` if unset)."""
    return _CORRELATION_ID.get()


def new_correlation_id() -> str:
    """Generate and set a fresh correlation ID for the current context."""
    return set_correlation_id(uuid.uuid4().hex[:16])


def reset_correlation_id() -> None:
    """Reset the correlation ID to the unset placeholder (``-``).

    Tests and non-request code paths use this to leave the context the
    way they found it; the middleware never needs to call it.
    """
    _CORRELATION_ID.set("-")


class CorrelationIdFilter(logging.Filter):
    """Logging filter that injects ``correlation_id`` into every record.

    Attach this filter to the handler whose formatter uses
    ``%(correlation_id)s``. Records emitted outside a request carry the
    ``-`` placeholder, so the same configuration serves the CLI and the
    API.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = current_correlation_id()
        return True
