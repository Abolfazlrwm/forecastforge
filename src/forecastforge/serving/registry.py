"""Registry-backed serving: resolve, verify, load, serve (ADR 0006).

The ADR 0005 boundary documents the operator's extension this module
implements: a registered model — a digest-pinned pointer into the run
store — is served through the API by resolving the pointer, re-hashing
the pointed-to bytes against both pins, restoring the fitted state from
those same bytes with
:func:`forecastforge.registry.serialization.model_from_json`, and returning
the model's own forecast. Nothing is copied and nothing is refitted: a
registry-backed forecast is exactly the artifact's, on the timeline the
artifact publishes, which is what makes it auditable and reproducible.

The verification discipline is the headline. A batch registry check
(``forecastforge registry verify``) audits on demand; the serving path
re-checks on *every* serve, so a drifted or deleted artifact is refused
at request time — the release checksum discipline applied per forecast —
and the response quotes the SHA-256 it served from.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from forecastforge.core.errors import TrackingError
from forecastforge.models.base import Forecaster
from forecastforge.registry import ModelRegistry, ModelVersionRecord, RegisteredModel
from forecastforge.registry.serialization import model_from_json
from forecastforge.serving.errors import (
    RegistryIntegrityError,
    RegistryNotConfiguredError,
    RegistryResolutionError,
    RegistryUnserveableError,
)
from forecastforge.tracking.store import DEFAULT_STORE_ROOT

__all__ = ["RegistryService", "ServedRegistration"]


@dataclass(frozen=True, slots=True)
class ServedRegistration:
    """Everything a registry-backed response quotes about its origin.

    Attributes:
        record: The resolved registry version record (model, version,
            run id, artifact name, SHA-256).
        model: The restored fitted forecaster, ready to predict.
        stage: The stage pointer the request resolved through, when it
            did; ``None`` for latest- or version-numbered resolution.
    """

    record: ModelVersionRecord
    model: Forecaster
    stage: str | None


class RegistryService:
    """The serving-side read path over the ADR 0005 registry.

    Args:
        root: The registry root; ``None`` leaves registry-backed serving
            unconfigured, and every route answers HTTP 503 naming the
            setting to set.
        store_root: The run store the registry's pointers resolve into;
            ``None`` uses the library default (``mlruns/``). Verification
            and the artifact path read the same root, so the two always
            agree inside one deployment.
    """

    def __init__(self, root: Path | None, *, store_root: Path | None = None) -> None:
        self._root = root
        self._store_root = store_root
        self._registry = ModelRegistry(root) if root is not None else None

    @property
    def configured(self) -> bool:
        """Whether a registry root backs this deployment."""
        return self._registry is not None

    def _require_configured(self) -> ModelRegistry:
        if self._registry is None:
            raise RegistryNotConfiguredError(
                "registry-backed serving is not configured on this deployment; "
                "set FORECASTFORGE_SERVING_REGISTRY to the registry root "
                "(the directory holding the registered models)"
            )
        return self._registry

    def list_models(self) -> list[RegisteredModel]:
        """The registered models, as read-only record views.

        Raises:
            RegistryIntegrityError: A record under the root is unreadable
                or malformed — the deployment's model supply is broken.
        """
        registry = self._require_configured()
        try:
            return registry.list_models()
        except TrackingError as error:
            raise RegistryIntegrityError(f"the registry cannot be listed: {error}") from error

    def show(self, name: str) -> RegisteredModel:
        """One model's full registry record."""
        registry = self._require_configured()
        try:
            return registry.show(name)
        except TrackingError as error:
            raise RegistryResolutionError(str(error)) from error

    def serve(
        self,
        name: str,
        *,
        version: int | None = None,
        stage: str | None = None,
    ) -> ServedRegistration:
        """Resolve, verify, and load one registered model for serving.

        The pointer resolves through a stage, a version number, or the
        latest version (in that order of specificity). The pointed-to
        artifact is then re-hashed — registry pin, run-record pin, and
        actual bytes must agree — and restored into a fitted forecaster.

        Raises:
            RegistryNotConfiguredError: No registry root is configured.
            RegistryResolutionError: The model, version, or stage does
                not resolve in this registry.
            RegistryIntegrityError: The verification verdict is
                ``drifted`` or ``missing`` — the serve is refused.
            RegistryUnserveableError: The artifact is verified but its
                model class does not support JSON restoration, or it
                predates the timeline-carrying format and cannot place
                its forecast on the calendar.
        """
        registry = self._require_configured()
        try:
            resolved = registry.load(name, version=version, stage=stage)
        except (TrackingError, ValueError) as error:
            raise RegistryResolutionError(str(error)) from error

        verification = registry.verify(name, version=resolved.version, store_root=self._store_root)
        if verification.verdict != "verified":
            raise RegistryIntegrityError(
                f"{name} v{resolved.version} failed serve-time verification "
                f"(verdict: {verification.verdict}); the serve is refused. "
                f"registry pin {verification.expected_sha256[:12]}…, run record "
                f"{(verification.record_sha256 or 'none')[:12]}…, bytes "
                f"{(verification.actual_sha256 or 'none')[:12]}… — re-register "
                "the version or restore the run's artifact"
            )

        artifact_path = self._artifact_path(resolved)
        # Restore from the exact bytes that are hashed here, never from a
        # second read of the file: verify() above proves the pins agree,
        # and this re-hash proves the buffer being deserialized is the
        # pinned one. A swap between the two reads is refused, not served.
        try:
            payload = artifact_path.read_bytes()
        except OSError as error:
            raise RegistryIntegrityError(
                f"{name} v{resolved.version} passed verification but its artifact "
                f"could not be read for restore: {error}"
            ) from error
        if hashlib.sha256(payload).hexdigest() != resolved.sha256:
            raise RegistryIntegrityError(
                f"{name} v{resolved.version} changed between verification and restore "
                "(verdict: drifted); the serve is refused — re-register the version "
                "or restore the run's artifact"
            )
        try:
            model = model_from_json(payload.decode("utf-8"), source=str(artifact_path))
        except UnicodeDecodeError as error:
            raise RegistryIntegrityError(
                f"{name} v{resolved.version} is verified but its artifact is not UTF-8 JSON"
            ) from error
        except TrackingError as error:
            message = str(error)
            if "does not support JSON restoration" in message:
                raise RegistryUnserveableError(
                    f"{name} v{resolved.version} is verified but cannot back a "
                    f"forecast: {message} — register a serialization-capable "
                    "baseline for serving"
                ) from error
            raise RegistryIntegrityError(
                f"{name} v{resolved.version} is verified but its artifact "
                f"cannot be restored: {message}"
            ) from error

        if model._timeline_record() is None:
            raise RegistryUnserveableError(
                f"{name} v{resolved.version} is verified but its artifact predates "
                "the timeline-carrying format (model format v2) and carries no "
                "forecast origin — re-save the model and register the new artifact"
            )
        return ServedRegistration(record=resolved, model=model, stage=stage)

    def forecast_stamps(self, registration: ServedRegistration) -> pd.DatetimeIndex:
        """The calendar a served model's forecast continues.

        Derived from the artifact's own timeline block: the training
        origin and the cadence ``fit()`` recorded. This is what keeps a
        registry-backed forecast honest — the stamps come from the very
        artifact the digest pins, not from anything the caller sent.
        """
        timeline = registration.model._timeline_record()
        if timeline is None:  # pragma: no cover - serve() refuses first
            raise RegistryUnserveableError(
                "the artifact carries no forecast origin; it cannot be served"
            )
        horizon = registration.model.horizon
        stamps = pd.date_range(
            start=pd.Timestamp(timeline["last"]),
            periods=horizon + 1,
            freq=timeline["freq"],
        )
        return stamps[1:]

    def _artifact_path(self, resolved: ModelVersionRecord) -> Path:
        """The artifact file a resolved pointer names.

        The verification just proved the bytes exist and match, so a
        missing file here is a race the discipline already caught. The
        path resolves under the same store root verification used.
        """
        store_root = self._store_root if self._store_root is not None else DEFAULT_STORE_ROOT
        return Path(store_root) / resolved.run_id / "artifacts" / resolved.artifact
