"""The model registry: named models as digest-pinned pointers into the run store.

Implemented per :doc:`ADR 0005
</adr/0005-register-models-as-pointers-to-runs>`: a registered model is
a versioned pointer to the finished run that produced it and to the
artifact that run pinned. Nothing is copied — the run record stays the
single source of truth, and
:meth:`~forecastforge.registry.store.ModelRegistry.verify` re-hashes
the pointed-to bytes so drift is detectable. The baselines serialize to
JSON (:func:`~forecastforge.registry.serialization.save_model` /
:func:`~forecastforge.registry.serialization.load_model`), so the full
path — fit, track, pin, register, verify, reload, predict — runs
without a server and without copying bytes.

Usage::

    from forecastforge.registry import ModelRegistry, load_model, save_model

    registry = ModelRegistry()  # mlregistry/
    registry.register("spy-drift", run_id, "model.json")
    registry.verify("spy-drift")
    registry.promote("spy-drift", 1, "production")
    model = load_model(path)  # the serialized fitted model
"""

from __future__ import annotations

from forecastforge.registry.record import (
    REGISTRY_RECORD_VERSION,
    STAGES,
    ModelVersionRecord,
    RegisteredModel,
)
from forecastforge.registry.serialization import (
    MODEL_FORMAT,
    MODEL_FORMAT_VERSION,
    load_model,
    model_from_json,
    save_model,
)
from forecastforge.registry.store import DEFAULT_REGISTRY_ROOT, ModelRegistry, Verification

__all__ = [
    "DEFAULT_REGISTRY_ROOT",
    "MODEL_FORMAT",
    "MODEL_FORMAT_VERSION",
    "REGISTRY_RECORD_VERSION",
    "STAGES",
    "ModelRegistry",
    "ModelVersionRecord",
    "RegisteredModel",
    "Verification",
    "load_model",
    "model_from_json",
    "save_model",
]
