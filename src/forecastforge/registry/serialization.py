"""JSON round-tripping for fitted models: the artifact a registry points at.

A registered model is only as good as the artifact behind it, so the
dependency-free baselines serialize their configuration and fitted
state to JSON (:meth:`~forecastforge.models.base.Forecaster.to_dict` /
``from_dict``) and this module wraps the round trip in the file
discipline the rest of the library uses: one UTF-8 JSON file, a
declared format and version, and a stable serialization so a given
fitted state hashes to the same SHA-256 on every save.

The optional estimator-backed models (ETS, ARIMA, LightGBM) do not
support the JSON round trip; :func:`save_model` refuses them with a
clear error rather than writing a degraded record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, cast

from forecastforge.core.errors import TrackingError
from forecastforge.models.base import Forecaster
from forecastforge.models.registry import model_catalog

__all__ = ["MODEL_FORMAT", "MODEL_FORMAT_VERSION", "load_model", "save_model"]

MODEL_FORMAT = "forecastforge-model"
MODEL_FORMAT_VERSION = 1


class SerializableForecaster(Protocol):
    """The structural contract the JSON round trip needs.

    The baselines declare the :attr:`supports_serialization` flag and
    implement the pair; the protocol exists so this module can call
    them without weakening :class:`~forecastforge.models.base.Forecaster`
    for every other model.
    """

    def to_dict(self) -> dict[str, Any]:
        """The configuration and fitted state as JSON-shaped data."""
        ...

    @classmethod
    def from_dict(cls, record: dict[str, Any]) -> Forecaster:
        """Restore a fitted model from :meth:`to_dict` data."""
        ...


def save_model(model: Forecaster, path: Path) -> dict[str, Any]:
    """Serialize a fitted model to a JSON file.

    Args:
        model: A fitted model whose class supports serialization (the
            baselines do; the optional models raise).
        path: Destination file. Parent directories are created.

    Returns:
        The written record, as also stored on disk.

    Raises:
        TrackingError: If the model is unfitted, its class does not
            support serialization, or its name is not in the catalog.
    """
    if not model._fitted:
        raise TrackingError(f"{type(model).__name__} is not fitted; fit it before saving")
    if not type(model).supports_serialization:
        raise TrackingError(
            f"{type(model).__name__} does not support JSON serialization; "
            "the dependency-free baselines do"
        )
    name = type(model).name
    if name not in model_catalog():
        raise TrackingError(f"model {name!r} is not in the shared catalog")
    serializable = cast("SerializableForecaster", model)
    record: dict[str, Any] = {
        "format": MODEL_FORMAT,
        "format_version": MODEL_FORMAT_VERSION,
        "model": name,
        **serializable.to_dict(),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def load_model(path: Path) -> Forecaster:
    """Restore a fitted model from a file :func:`save_model` wrote.

    Args:
        path: The serialized model file.

    Returns:
        The fitted model, ready to :meth:`~forecastforge.models.base.Forecaster.predict`.

    Raises:
        TrackingError: If the file is unreadable, carries an unknown
            format or model, or its class cannot restore the state.
    """
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise TrackingError(f"{path} is not valid JSON: {error.msg}") from error
    if not isinstance(record, dict) or record.get("format") != MODEL_FORMAT:
        raise TrackingError(f"{path} does not carry a {MODEL_FORMAT!r} record")
    if record.get("format_version") != MODEL_FORMAT_VERSION:
        raise TrackingError(f"{path} carries an unsupported model format version")
    name = record.get("model")
    catalog = model_catalog()
    if name not in catalog:
        raise TrackingError(f"{path} names model {name!r}, which the catalog does not list")
    builder_class = cast("type[SerializableForecaster]", catalog[name].build)
    if not getattr(builder_class, "supports_serialization", False):
        raise TrackingError(f"model {name!r} does not support JSON restoration")
    try:
        return builder_class.from_dict({"config": record["config"], "state": record["state"]})
    except (KeyError, TypeError, ValueError) as error:
        raise TrackingError(
            f"{path} carries a {name!r} record that cannot be restored: {error}"
        ) from error
