"""JSON round-tripping for fitted models: the artifact a registry points at.

A registered model is only as good as the artifact behind it, so the
dependency-free baselines serialize their configuration and fitted
state to JSON (:meth:`~forecastforge.models.base.Forecaster.to_dict` /
``from_dict``) and this module wraps the round trip in the file
discipline the rest of the library uses: one UTF-8 JSON file, a
declared format and version, and a stable serialization so a given
fitted state hashes to the same SHA-256 on every save.

Format version 2 adds the ``timeline`` block — the forecast origin and
cadence ``fit()`` recorded — which registry-backed serving reads to
place a served model's forecast on the calendar. Version 1 records
(from before the timeline existed) still load: the block is simply
absent, and the serving layer refuses such an artifact with an explicit
"re-save and re-register" message instead of guessing a cadence.

The flat catalog is not the whole dispatch: the conformal wrapper
(:class:`~forecastforge.models.conformal.ConformalForecaster`, ADR 0008)
serializes too — its fitted state is the calibration score arrays, and
the inner model's own record is nested inside the state. It is resolved
through a dedicated wrapper map rather than the shared model catalog,
because the catalog's ``build`` contract (merged constructor params)
has no meaning for a wrapper whose first argument is another forecaster
— and keeping it out means the benchmarks, the CLI model lists, and the
stateless serving surface stay exactly as they are.

The optional estimator-backed models (ETS, ARIMA, LightGBM) do not
support the JSON round trip; :func:`save_model` refuses them with a
clear error rather than writing a degraded record. The wrapper refuses
them as its inner model for the same reason: a conformal record around
an unrestorable state would itself be unrestorable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, cast

import pandas as pd

from forecastforge.core.errors import TrackingError
from forecastforge.models.base import Forecaster
from forecastforge.models.registry import model_catalog

__all__ = [
    "MODEL_FORMAT",
    "MODEL_FORMAT_VERSION",
    "SUPPORTED_FORMAT_VERSIONS",
    "load_model",
    "model_from_json",
    "save_model",
]

MODEL_FORMAT = "forecastforge-model"
MODEL_FORMAT_VERSION = 2
#: Versions :func:`load_model` accepts. Version 1 predates the timeline
#: block and loads without one; version 2 is what :func:`save_model` writes.
SUPPORTED_FORMAT_VERSIONS = (1, 2)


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


def _wrapper_catalog() -> dict[str, type[SerializableForecaster]]:
    """The wrapper models the JSON round trip supports, beyond the flat catalog.

    The import is local on purpose: the wrapper pulls the evaluation
    stack (its fitted state comes from the backtester), and this module
    must stay importable from every consumer that only touches
    baselines. A future wrapper that round-trips joins this map.
    """
    from forecastforge.models.conformal import ConformalForecaster  # noqa: PLC0415

    return {"conformal": cast("type[SerializableForecaster]", ConformalForecaster)}


def save_model(model: Forecaster, path: Path) -> dict[str, Any]:
    """Serialize a fitted model to a JSON file.

    Args:
        model: A fitted model whose class supports serialization — the
            dependency-free baselines and the conformal wrapper do; the
            optional estimator-backed models raise.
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
    if name not in model_catalog() and name not in _wrapper_catalog():
        raise TrackingError(f"model {name!r} is not in the shared catalog")
    serializable = cast("SerializableForecaster", model)
    record: dict[str, Any] = {
        "format": MODEL_FORMAT,
        "format_version": MODEL_FORMAT_VERSION,
        "model": name,
        **serializable.to_dict(),
    }
    timeline = model._timeline_record()
    if timeline is not None:
        record["timeline"] = timeline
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
    return model_from_json(path.read_text(encoding="utf-8"), source=str(path))


def model_from_json(text: str, *, source: str = "<memory>") -> Forecaster:
    """Restore a fitted model from the JSON text :func:`save_model` writes.

    :func:`load_model` reads a file and delegates here. Callers that have
    already read — and verified — the bytes call this directly, so the
    model they restore is built from exactly the bytes they checked: the
    registry-backed serving path hashes an artifact once and deserializes
    that same buffer, leaving no window for the file to change between
    the digest check and the restore.

    Args:
        text: The serialized record.
        source: Where the text came from, used in error messages.

    Returns:
        The fitted model.

    Raises:
        TrackingError: If the text is not a valid record, names an
            unknown or non-restorable model, or its state cannot be
            restored.
    """
    try:
        record = json.loads(text)
    except json.JSONDecodeError as error:
        raise TrackingError(f"{source} is not valid JSON: {error.msg}") from error
    if not isinstance(record, dict) or record.get("format") != MODEL_FORMAT:
        raise TrackingError(f"{source} does not carry a {MODEL_FORMAT!r} record")
    if record.get("format_version") not in SUPPORTED_FORMAT_VERSIONS:
        raise TrackingError(f"{source} carries an unsupported model format version")
    name = record.get("model")
    catalog = model_catalog()
    if name in catalog:
        builder_class = cast("type[SerializableForecaster]", catalog[name].build)
    elif name in _wrapper_catalog():
        builder_class = _wrapper_catalog()[name]
    else:
        raise TrackingError(f"{source} names model {name!r}, which the catalog does not list")
    if not getattr(builder_class, "supports_serialization", False):
        raise TrackingError(f"model {name!r} does not support JSON restoration")
    try:
        model = builder_class.from_dict({"config": record["config"], "state": record["state"]})
    except (KeyError, TypeError, ValueError) as error:
        raise TrackingError(
            f"{source} carries a {name!r} record that cannot be restored: {error}"
        ) from error
    _restore_timeline(model, record.get("timeline"))
    return model


def _restore_timeline(model: Forecaster, timeline: Any) -> None:  # noqa: ANN401 - JSON-shaped
    """Attach a saved ``timeline`` block back onto a restored model.

    A version-1 record carries no block, and a block that fails to parse
    is treated as absent rather than fatal: the fitted state itself is
    intact, and the serving layer — the only reader that needs the
    timeline — refuses an artifact without one, so a malformed block can
    never produce a silently wrong forecast stamp.
    """
    if not isinstance(timeline, dict) or "last" not in timeline or "freq" not in timeline:
        return
    try:
        stamp = pd.Timestamp(timeline["last"])
        offset = pd.tseries.frequencies.to_offset(timeline["freq"])
    except (TypeError, ValueError):
        return
    if stamp is None or offset is None:
        return
    model._train_last = stamp
    model._train_freq = offset
