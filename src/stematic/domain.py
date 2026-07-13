from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


SUPPORTED_INPUT_EXTENSIONS = frozenset(
    {".aac", ".aiff", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"}
)


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """A user-selectable separation model."""

    model_id: str
    label: str
    description: str
    download_note: str


MODELS: tuple[ModelChoice, ...] = (
    ModelChoice(
        model_id="model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        label="Vocals + instrumental",
        description="Cleanest vocal / karaoke split (BS-RoFormer)",
        download_note="The first run downloads the ~640 MB RoFormer model once.",
    ),
)

MODEL_BY_ID: dict[str, ModelChoice] = {model.model_id: model for model in MODELS}
DEFAULT_MODEL_ID = MODELS[0].model_id


def model_for_id(model_id: str) -> ModelChoice | None:
    """Return the registered model for an id, or None for an unknown id."""
    return MODEL_BY_ID.get(model_id)


@dataclass(frozen=True, slots=True)
class SeparationRequest:
    input_path: Path
    output_dir: Path
    model_dir: Path
    model_id: str = DEFAULT_MODEL_ID
    output_format: str = "WAV"
    output_subtype: str = "PCM_24"
    prepared_input_path: Path | None = None

    @property
    def processing_input_path(self) -> Path:
        return self.prepared_input_path or self.input_path

    def validate(self) -> None:
        if not self.input_path.is_file():
            raise ValueError(f"Audio file does not exist: {self.input_path}")
        if self.input_path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
            raise ValueError(f"Unsupported audio type: {self.input_path.suffix or 'unknown'}")
        if self.output_format.upper() != "WAV":
            raise ValueError("The MVP supports WAV output only.")
        if self.output_subtype.upper() not in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"}:
            raise ValueError("Unsupported WAV output subtype.")
        if self.prepared_input_path is not None:
            if not self.prepared_input_path.is_file():
                raise ValueError(f"Prepared audio does not exist: {self.prepared_input_path}")
            if self.prepared_input_path.suffix.lower() != ".wav":
                raise ValueError("Prepared audio must use the canonical WAV format.")


class StemKind(StrEnum):
    NAMED = "named"
    UNIDENTIFIED = "unidentified"
    GROUPED = "grouped"


@dataclass(frozen=True, slots=True)
class ActivityRange:
    start_seconds: float
    end_seconds: float

    def validate(self) -> None:
        if not math.isfinite(self.start_seconds) or self.start_seconds < 0:
            raise ValueError("Activity start must be a finite non-negative value.")
        if not math.isfinite(self.end_seconds) or self.end_seconds <= self.start_seconds:
            raise ValueError("Activity end must be greater than its start.")

    def to_dict(self) -> dict[str, float]:
        self.validate()
        return {"start_seconds": self.start_seconds, "end_seconds": self.end_seconds}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ActivityRange:
        result = cls(float(value["start_seconds"]), float(value["end_seconds"]))
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    overall: float | None = None
    content: float | None = None
    isolation: float | None = None
    artifact_free: float | None = None

    def validate(self) -> None:
        for name in ("overall", "content", "isolation", "artifact_free"):
            _validate_score(getattr(self, name), f"Quality metric {name}")

    def to_dict(self) -> dict[str, float]:
        self.validate()
        return {
            name: value
            for name in ("overall", "content", "isolation", "artifact_free")
            if (value := getattr(self, name)) is not None
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> QualityMetrics:
        value = value or {}
        result = cls(
            overall=_optional_float(value.get("overall")),
            content=_optional_float(value.get("content")),
            isolation=_optional_float(value.get("isolation")),
            artifact_free=_optional_float(value.get("artifact_free")),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class AudioContentMetrics:
    sample_count: int
    sample_rate: int
    channels: int
    duration_seconds: float
    rms_dbfs: float | None
    peak_dbfs: float | None
    active_seconds: float
    active_fraction: float
    clipped_sample_fraction: float
    sample_format: str = "unknown"
    is_valid: bool = True
    error: str | None = None

    def validate(self) -> None:
        for name in ("sample_count", "sample_rate", "channels"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative.")
        for name in ("duration_seconds", "active_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative value.")
        for name in ("rms_dbfs", "peak_dbfs"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite when provided.")
        for name in ("active_fraction", "clipped_sample_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one.")
        if not self.sample_format.strip():
            raise ValueError("sample_format cannot be empty.")
        if self.is_valid:
            if self.sample_count == 0 or self.sample_rate == 0 or self.channels == 0:
                raise ValueError("Valid audio metrics require samples, a sample rate, and channels.")
            if self.error is not None:
                raise ValueError("Valid audio metrics cannot contain an error.")
        elif not self.error or not self.error.strip():
            raise ValueError("Invalid audio metrics require an error description.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "sample_count": self.sample_count,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
            "rms_dbfs": self.rms_dbfs,
            "peak_dbfs": self.peak_dbfs,
            "active_seconds": self.active_seconds,
            "active_fraction": self.active_fraction,
            "clipped_sample_fraction": self.clipped_sample_fraction,
            "sample_format": self.sample_format,
            "is_valid": self.is_valid,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AudioContentMetrics:
        is_valid = value.get("is_valid", True)
        if not isinstance(is_valid, bool):
            raise ValueError("is_valid must be a boolean.")
        result = cls(
            sample_count=int(value["sample_count"]),
            sample_rate=int(value["sample_rate"]),
            channels=int(value["channels"]),
            duration_seconds=float(value["duration_seconds"]),
            rms_dbfs=_optional_float(value.get("rms_dbfs")),
            peak_dbfs=_optional_float(value.get("peak_dbfs")),
            active_seconds=float(value["active_seconds"]),
            active_fraction=float(value["active_fraction"]),
            clipped_sample_fraction=float(value["clipped_sample_fraction"]),
            sample_format=str(value.get("sample_format", "unknown")),
            is_valid=is_valid,
            error=str(value["error"]) if value.get("error") is not None else None,
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class StemRelations:
    grouped_from: tuple[str, ...] = ()
    related_to: tuple[str, ...] = ()
    derived_from: str | None = None

    def validate(self, stem_id: str) -> None:
        for name, values in (
            ("grouped_from", self.grouped_from),
            ("related_to", self.related_to),
        ):
            if any(not value.strip() for value in values):
                raise ValueError(f"{name} contains an empty stem ID.")
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contains a duplicate stem ID.")
            if stem_id in values:
                raise ValueError(f"A stem cannot include itself in {name}.")
        if self.derived_from is not None:
            if not self.derived_from.strip():
                raise ValueError("derived_from cannot be empty.")
            if self.derived_from == stem_id:
                raise ValueError("A stem cannot be derived from itself.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "grouped_from": list(self.grouped_from),
            "related_to": list(self.related_to),
            "derived_from": self.derived_from,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> StemRelations:
        value = value or {}
        return cls(
            grouped_from=tuple(str(item) for item in value.get("grouped_from", ())),
            related_to=tuple(str(item) for item in value.get("related_to", ())),
            derived_from=(
                str(value["derived_from"]) if value.get("derived_from") is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class StemResult:
    stem_id: str
    source_id: str
    display_name: str
    path: Path
    source_family: str | None = None
    kind: StemKind = StemKind.NAMED
    name_confidence: float | None = None
    quality: QualityMetrics = field(default_factory=QualityMetrics)
    content_metrics: AudioContentMetrics | None = None
    activity_ranges: tuple[ActivityRange, ...] = ()
    instance_index: int | None = None
    relations: StemRelations = field(default_factory=StemRelations)
    output_format: str = "WAV"

    def validate(self) -> None:
        for name in ("stem_id", "source_id", "display_name", "output_format"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty.")
        if self.source_family is not None and not self.source_family.strip():
            raise ValueError("source_family cannot be empty when provided.")
        _validate_score(self.name_confidence, "Naming confidence")
        self.quality.validate()
        if self.content_metrics is not None:
            self.content_metrics.validate()
        if self.instance_index is not None and self.instance_index < 1:
            raise ValueError("Instance index must be one or greater.")
        previous_end = -1.0
        for activity in self.activity_ranges:
            activity.validate()
            if activity.start_seconds < previous_end:
                raise ValueError("Activity ranges must be ordered and non-overlapping.")
            previous_end = activity.end_seconds
        self.relations.validate(self.stem_id)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "stem_id": self.stem_id,
            "source_id": self.source_id,
            "display_name": self.display_name,
            "source_family": self.source_family,
            "kind": self.kind.value,
            "name_confidence": self.name_confidence,
            "quality": self.quality.to_dict(),
            "content_metrics": (
                self.content_metrics.to_dict() if self.content_metrics is not None else None
            ),
            "activity_ranges": [item.to_dict() for item in self.activity_ranges],
            "instance_index": self.instance_index,
            "relations": self.relations.to_dict(),
            "path": str(self.path),
            "output_format": self.output_format.upper(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StemResult:
        result = cls(
            stem_id=str(value["stem_id"]),
            source_id=str(value["source_id"]),
            display_name=str(value["display_name"]),
            source_family=(
                str(value["source_family"]) if value.get("source_family") is not None else None
            ),
            kind=StemKind(str(value.get("kind", StemKind.NAMED.value))),
            name_confidence=_optional_float(value.get("name_confidence")),
            quality=QualityMetrics.from_dict(value.get("quality")),
            content_metrics=(
                AudioContentMetrics.from_dict(value["content_metrics"])
                if value.get("content_metrics") is not None
                else None
            ),
            activity_ranges=tuple(
                ActivityRange.from_dict(item) for item in value.get("activity_ranges", ())
            ),
            instance_index=(
                int(value["instance_index"]) if value.get("instance_index") is not None else None
            ),
            relations=StemRelations.from_dict(value.get("relations")),
            path=Path(str(value["path"])),
            output_format=str(value.get("output_format", "WAV")).upper(),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class SeparationResult:
    files: tuple[StemResult, ...]
    model_id: str
    job_id: str | None = None
    manifest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "files": [item.to_dict() for item in self.files],
            "model_id": self.model_id,
            "job_id": self.job_id,
            "manifest_path": str(self.manifest_path) if self.manifest_path is not None else None,
        }

    def validate(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id cannot be empty.")
        if self.job_id is not None and not self.job_id.strip():
            raise ValueError("job_id cannot be empty when provided.")
        stem_ids: set[str] = set()
        for item in self.files:
            item.validate()
            if item.stem_id in stem_ids:
                raise ValueError(f"Duplicate stem ID: {item.stem_id}")
            stem_ids.add(item.stem_id)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SeparationResult:
        result = cls(
            files=tuple(StemResult.from_dict(item) for item in value.get("files", ())),
            model_id=str(value["model_id"]),
            job_id=str(value["job_id"]) if value.get("job_id") is not None else None,
            manifest_path=(
                Path(str(value["manifest_path"]))
                if value.get("manifest_path") is not None
                else None
            ),
        )
        result.validate()
        return result


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _validate_score(value: float | None, name: str) -> None:
    if value is None:
        return
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one.")
