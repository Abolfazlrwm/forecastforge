"""Model serving and inference API layer.

Implemented per :doc:`ADR 0002 </adr/0002-serve-through-stateless-http>`:
a stateless HTTP API (REST, JSON) built on FastAPI and uvicorn, with
fit-per-request semantics — every request carries the full history it
should be computed from, the server validates it with the same
``TimeSeries`` contract the CLI enforces, fits the requested model from
the shared catalog, and returns the forecast. No fitted state is ever
stored, so a response is reproducible from the payload that produced it.

Nothing in this package is imported eagerly: the optional ``fastapi``
dependency (the ``serving`` extra) is only required when the application
is actually built, so a plain ``import forecastforge`` keeps working on
a core install.

Usage::

    pip install "forecastforge[serving]"
    uvicorn forecastforge.serving.app:app
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from forecastforge.core.errors import MissingOptionalDependencyError

if TYPE_CHECKING:  # pragma: no cover - import-time safety
    from fastapi import FastAPI

    from forecastforge.serving.app import create_app
    from forecastforge.serving.settings import ServingSettings

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 module hook
    """Lazy-import the FastAPI application machinery.

    Keeps ``import forecastforge.serving`` dependency-free; building the
    app is the point where the extra is required, and a missing install
    raises the library's own error naming the extra to install.
    """
    if name == "create_app":
        try:
            # Lazy by design: this is the boundary the optional extra guards.
            from forecastforge.serving.app import create_app  # noqa: PLC0415
        except ImportError as error:
            raise MissingOptionalDependencyError(
                "the serving API needs the 'serving' extra "
                "(fastapi and uvicorn); install it with: "
                "pip install 'forecastforge[serving]'"
            ) from error
        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
