"""The model registry: named models as digest-pinned pointers into the run store.

ADR 0005: a registered model is one directory under the registry root
(default ``mlregistry/``, git-ignored) carrying a ``model.json`` whose
version blocks point into the ADR 0004 run store — run id, artifact
name, and the SHA-256 the run's frozen record already pinned. Nothing
is copied: the run record stays the single source of truth, and
:meth:`ModelRegistry.verify` re-hashes the pointed-to bytes so drift is
detectable. The stage pointers (``staging``, ``production``) are the
only mutable state; version blocks are append-only by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecastforge.core.errors import TrackingError
from forecastforge.registry.record import (
    REGISTRY_RECORD_VERSION,
    STAGES,
    ModelVersionRecord,
    RegisteredModel,
)
from forecastforge.tracking.store import DEFAULT_STORE_ROOT, RunStore

__all__ = ["DEFAULT_REGISTRY_ROOT", "ModelRegistry", "Verification"]

DEFAULT_REGISTRY_ROOT = Path("mlregistry")

_RECORD_NAME = "model.json"

# A model name is a directory name under the registry root: lowercase,
# filesystem-safe, bounded. The first character must be alphanumeric,
# which also rejects "." and "..".
_NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


@dataclass(frozen=True)
class Verification:
    """The result of one :meth:`ModelRegistry.verify` call.

    Attributes:
        model / version / run_id / artifact: The pointer that was checked.
        expected_sha256: The digest the registry pinned at registration.
        record_sha256: The digest the run's record carries now (``None``
            when the run or its artifact block is gone).
        actual_sha256: The digest of the bytes on disk (``None`` when the
            artifact file is gone).
        verdict: ``verified`` when registry pin, run record, and bytes
            all agree; ``drifted`` when any two disagree; ``missing``
            when the pointer cannot be followed at all.
    """

    model: str
    version: int
    run_id: str
    artifact: str
    expected_sha256: str
    record_sha256: str | None
    actual_sha256: str | None
    verdict: str

    def summary_line(self) -> str:
        """A compact one-line verdict for CLI rendering."""
        detail = {
            "verified": "registry pin, run record, and bytes agree",
            "drifted": "the pinned digest and the artifact bytes disagree",
            "missing": "the pointer cannot be followed; the artifact is gone",
        }[self.verdict]
        return f"{self.model} v{self.version}: {self.verdict} — {detail}"


class ModelRegistry:
    """The directory-backed model registry.

    Args:
        root: The registry root; ``mlregistry/`` by default, which the
            repository's ``.gitignore`` excludes alongside ``mlruns/``.
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = Path(root) if root is not None else DEFAULT_REGISTRY_ROOT

    @property
    def root(self) -> Path:
        """The registry root the models live under."""
        return self._root

    def register(
        self,
        name: str,
        run_id: str,
        artifact: str,
        *,
        store_root: Path | None = None,
        description: str | None = None,
        tags: dict[str, Any] | None = None,
    ) -> ModelVersionRecord:
        """Append one version pointing at a run's pinned artifact.

        The run must exist in the store and be finished — a frozen
        record is the auditable object a registration can cite — and
        must carry the named artifact. The version block records the
        run's own digest for the artifact; nothing is copied.

        Args:
            name: The model name to register under (created on first
                use). Lowercase, filesystem-safe, at most 64 characters.
            run_id: The run that produced the artifact.
            artifact: The artifact's name inside the run's ``artifacts/``.
            store_root: The run store root; ``mlruns/`` by default.
            description: A free-form model/version description.
            tags: Free-form tags a reader filters on.

        Returns:
            The newly appended version record.

        Raises:
            TrackingError: If the name is invalid, the run is missing or
                still running, or the artifact is not in the run record.
        """
        self._require_name(name)
        run_record = self._load_run(run_id, store_root)
        artifact_blocks = run_record.artifacts
        if artifact not in artifact_blocks:
            known = ", ".join(sorted(artifact_blocks)) or "none"
            raise TrackingError(
                f"run {run_id} does not carry artifact {artifact!r}; it records: {known}"
            )
        block = artifact_blocks[artifact]

        record = self._load_or_init(name, description=description, tags=tags)
        version_number = record["latest_version"] + 1
        record["latest_version"] = version_number
        record["versions"].append(
            {
                "version": version_number,
                "run_id": run_id,
                "artifact": artifact,
                "sha256": block["sha256"],
                "bytes": block["bytes"],
                "registered_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "description": description,
                "tags": dict(tags or {}),
            }
        )
        self._write(name, record)
        return ModelVersionRecord(name, record["versions"][-1])

    def list_models(self) -> list[RegisteredModel]:
        """Return every registered model, sorted by name."""
        models: list[RegisteredModel] = []
        if not self._root.is_dir():
            return models
        for directory in sorted(self._root.iterdir()):
            if not (directory / _RECORD_NAME).is_file():
                continue
            models.append(self._view(directory))
        return models

    def show(self, name: str) -> RegisteredModel:
        """Load one model's full record.

        Raises:
            TrackingError: If ``name`` is not a valid model name, no
                model is registered under it, or its record is
                malformed.
        """
        # The name becomes a path component under the root. Validating it
        # on every lookup — not only at registration — is what keeps a
        # caller-supplied name (the serving API's URL segment) from
        # resolving ".." or, on Windows, a backslash path outside the root.
        self._require_name(name)
        directory = self._root / name
        if not (directory / _RECORD_NAME).is_file():
            raise TrackingError(f"no model {name!r} under {self._root}")
        return self._view(directory)

    def load(
        self,
        name: str,
        *,
        version: int | None = None,
        stage: str | None = None,
    ) -> ModelVersionRecord:
        """Resolve one version: the latest, a numbered one, or a stage's.

        Args:
            name: The registered model's name.
            version: A specific version number.
            stage: A stage pointer (``staging`` or ``production``) to
                resolve instead of a version number.

        Returns:
            The resolved version record.

        Raises:
            ValueError: If ``version`` and ``stage`` are both given.
            TrackingError: If the model, version, or stage is unknown.
        """
        if version is not None and stage is not None:
            raise ValueError("pass either version or stage, not both")
        model = self.show(name)
        try:
            if stage is not None:
                resolved = model.stage_version(stage)
                if resolved is None:
                    raise TrackingError(
                        f"model {name!r} has no {stage} pointer; promote a version first"
                    )
                return resolved
            return model.version(version)
        except KeyError as error:
            # A stage pointing at an unregistered version is a broken
            # record, reported in the registry's own error type.
            raise TrackingError(str(error.args[0])) from error

    def promote(self, name: str, version: int, stage: str) -> ModelVersionRecord:
        """Point a stage at a version.

        Args:
            name: The registered model's name.
            version: The version number to promote.
            stage: ``staging`` or ``production``.

        Returns:
            The promoted version record.

        Raises:
            TrackingError: If the model or version is unknown, or the
                stage is not one the registry manages.
        """
        if stage not in STAGES:
            raise TrackingError(f"stage must be one of {', '.join(STAGES)}; got {stage!r}")
        model = self.show(name)
        try:
            resolved = model.version(version)
        except KeyError as error:
            raise TrackingError(str(error)) from error
        record = self._load_record(self._root / name)
        record.setdefault("stages", {})[stage] = version
        self._write(name, record)
        return resolved

    def verify(
        self,
        name: str,
        *,
        version: int | None = None,
        store_root: Path | None = None,
    ) -> Verification:
        """Re-hash a version's pointed-to artifact and compare every pin.

        A version verifies only when the registry pin, the run record's
        own pin, and the actual bytes in the run's ``artifacts/`` folder
        all agree — the release-checksum discipline applied to a model
        pointer.

        Returns:
            A :class:`Verification` whose ``verdict`` is ``verified``,
            ``drifted``, or ``missing``. A gone run record or artifact
            block is ``missing``, not an exception, so a scripted
            ``registry verify`` can branch on the verdict.

        Raises:
            TrackingError: If the model or version is not registered.
        """
        resolved = self.load(name, version=version)
        expected = resolved.sha256
        run_directory = Path(store_root) if store_root is not None else DEFAULT_STORE_ROOT
        record_path = run_directory / resolved.run_id / "run.json"
        record_sha256: str | None = None
        actual_sha256: str | None = None
        if record_path.is_file():
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record_sha256 = record.get("artifacts", {}).get(resolved.artifact, {}).get("sha256")
            except json.JSONDecodeError:
                record_sha256 = None
            artifact_path = run_directory / resolved.run_id / "artifacts" / resolved.artifact
            if artifact_path.is_file():
                actual_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

        if record_sha256 is None or actual_sha256 is None:
            verdict = "missing"
        elif expected == record_sha256 == actual_sha256:
            verdict = "verified"
        else:
            verdict = "drifted"
        return Verification(
            model=resolved.model,
            version=resolved.version,
            run_id=resolved.run_id,
            artifact=resolved.artifact,
            expected_sha256=expected,
            record_sha256=record_sha256,
            actual_sha256=actual_sha256,
            verdict=verdict,
        )

    # --- internals ---------------------------------------------------------

    @staticmethod
    def _require_name(name: str) -> None:
        if not _NAME_PATTERN.fullmatch(name):
            raise TrackingError(
                f"model name {name!r} is invalid: use lowercase letters, digits, "
                "dots, dashes, or underscores, starting alphanumeric, at most 64 characters"
            )

    @staticmethod
    def _load_run(run_id: str, store_root: Path | None) -> Any:  # noqa: ANN401 - RunRecord view
        store = RunStore(store_root)
        try:
            record = store.load_run(run_id)
        except (TrackingError, ValueError, OSError) as error:
            raise TrackingError(f"no run {run_id!r} under {store.root}: {error}") from error
        if record.status != "finished":
            raise TrackingError(
                f"run {run_id} is still {record.status}; only finished runs can "
                "back a registration — finish it first"
            )
        return record

    def _load_or_init(
        self,
        name: str,
        *,
        description: str | None,
        tags: dict[str, Any] | None,
    ) -> dict[str, Any]:
        directory = self._root / name
        path = directory / _RECORD_NAME
        if path.is_file():
            record = self._load_record(directory)
            if description is not None:
                record["description"] = description
            if tags:
                record["tags"] = {**record.get("tags", {}), **tags}
            return record
        return {
            "registry_version": REGISTRY_RECORD_VERSION,
            "name": name,
            "description": description,
            "tags": dict(tags or {}),
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "latest_version": 0,
            "stages": {},
            "versions": [],
        }

    def _view(self, directory: Path) -> RegisteredModel:
        """Load a record and wrap it in its read-only view.

        A record missing a field or carrying a wrongly typed one raises
        :class:`TrackingError` naming the file, instead of leaking a
        bare ``KeyError`` from the view's constructor.
        """
        record = self._load_record(directory)
        try:
            return RegisteredModel(record)
        except (KeyError, TypeError, ValueError) as error:
            raise TrackingError(
                f"{directory / _RECORD_NAME} is malformed: {type(error).__name__}: {error}"
            ) from error

    def _load_record(self, directory: Path) -> dict[str, Any]:
        path = directory / _RECORD_NAME
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise TrackingError(f"{path} is not valid JSON: {error.msg}") from error
        if not isinstance(record, dict) or record.get("registry_version") != (
            REGISTRY_RECORD_VERSION
        ):
            raise TrackingError(f"{path} carries an unsupported registry schema")
        return record

    def _write(self, name: str, record: dict[str, Any]) -> None:
        """Write ``model.json`` atomically: temp file, then replace."""
        directory = self._root / name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / _RECORD_NAME
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)
