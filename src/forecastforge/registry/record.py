"""Read-only views over the registry's records.

A registered model is one directory under the registry root carrying a
``model.json``; the JSON is the auditor's object, and the classes here
are its typed readers — the same pattern the run store's
:class:`~forecastforge.tracking.store.RunRecord` follows. Version
blocks are append-only by construction; the stage pointers are the
record's only mutable state.
"""

from __future__ import annotations

from typing import Any

__all__ = ["REGISTRY_RECORD_VERSION", "STAGES", "ModelVersionRecord", "RegisteredModel"]

REGISTRY_RECORD_VERSION = 1

#: The stages ``ModelRegistry.promote`` accepts, in promotion order.
STAGES: tuple[str, ...] = ("staging", "production")


class ModelVersionRecord:
    """One registered version: a pointer into the run store.

    Attributes:
        model: The registered model's name.
        version: The per-model monotonic version number (1-based).
        run_id: The run that produced the artifact (ADR 0004 store).
        artifact: The artifact's name inside that run's ``artifacts/``.
        sha256: The artifact digest, copied from the run's frozen record
            at registration time.
        bytes: The artifact's byte count at registration time.
        registered_utc: When the version was registered.
        description / tags: The caller's free-form annotations.
    """

    def __init__(self, model: str, block: dict[str, Any]) -> None:
        self.model: str = model
        self.version: int = int(block["version"])
        self.run_id: str = block["run_id"]
        self.artifact: str = block["artifact"]
        self.sha256: str = block["sha256"]
        self.bytes: int = int(block["bytes"])
        self.registered_utc: str = block["registered_utc"]
        self.description: str | None = block.get("description")
        self.tags: dict[str, Any] = dict(block.get("tags") or {})

    def pointer_line(self) -> str:
        """A compact one-line description for table rendering."""
        return (
            f"v{self.version} <- run {self.run_id} ({self.artifact}, "
            f"{self.bytes} bytes, sha256 {self.sha256[:12]}…)"
        )


class RegisteredModel:
    """A read-only view over one model's ``model.json`` record.

    Attributes:
        name: The registered model's name (its directory name).
        description / tags: The model-level annotations.
        created_utc: When the model was first registered.
        versions: The version records, oldest first.
        stages: The promotion pointers — a mapping from ``staging`` /
            ``production`` to a version number.
        latest_version: The highest registered version number.
    """

    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record
        self.name: str = record["name"]
        self.description: str | None = record.get("description")
        self.tags: dict[str, Any] = dict(record.get("tags") or {})
        self.created_utc: str = record["created_utc"]
        self.versions: list[ModelVersionRecord] = [
            ModelVersionRecord(record["name"], block) for block in record["versions"]
        ]
        self.stages: dict[str, int] = {
            stage: int(version) for stage, version in (record.get("stages") or {}).items()
        }
        self.latest_version: int = int(record["latest_version"])

    def version(self, number: int | None = None) -> ModelVersionRecord:
        """Resolve one version record; the latest when ``None``.

        Raises:
            KeyError: If the version number is not registered.
        """
        if number is None:
            number = self.latest_version
        for candidate in self.versions:
            if candidate.version == number:
                return candidate
        raise KeyError(f"model {self.name!r} has no version {number}")

    def stage_version(self, stage: str) -> ModelVersionRecord | None:
        """The version a stage pointer names, or ``None`` when unset."""
        number = self.stages.get(stage)
        return None if number is None else self.version(number)
