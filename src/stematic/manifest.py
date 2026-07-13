from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from stematic import __version__
from stematic.domain import (
    AudioContentMetrics,
    QualityMetrics,
    SeparationRequest,
    SeparationResult,
    StemResult,
)
from stematic.protocol import PROTOCOL_VERSION
from stematic.stem_validation import ContentThresholds, RejectedStem, ValidatedSeparation


MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    path: Path
    filename: str
    size_bytes: int
    modified_ns: int
    sha256: str

    def validate(self) -> None:
        if not self.filename.strip() or self.size_bytes < 0 or self.modified_ns < 0:
            raise ValueError("Source identity contains invalid file metadata.")
        if len(self.sha256) != 64 or any(value not in "0123456789abcdef" for value in self.sha256):
            raise ValueError("Source SHA-256 is invalid.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "path": str(self.path),
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "modified_ns": self.modified_ns,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> SourceIdentity:
        result = cls(
            path=Path(str(value["path"])),
            filename=str(value["filename"]),
            size_bytes=int(value["size_bytes"]),
            modified_ns=int(value["modified_ns"]),
            sha256=str(value["sha256"]),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class RuntimeRecord:
    application_version: str
    python_version: str
    operating_system: str
    backend_id: str
    model_id: str
    protocol_version: int
    device: str
    packages: dict[str, str]

    def validate(self) -> None:
        for name in (
            "application_version",
            "python_version",
            "operating_system",
            "backend_id",
            "model_id",
            "device",
        ):
            if not getattr(self, name).strip():
                raise ValueError(f"Runtime field {name} cannot be empty.")
        if self.protocol_version <= 0:
            raise ValueError("Protocol version must be positive.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "application_version": self.application_version,
            "python_version": self.python_version,
            "operating_system": self.operating_system,
            "backend_id": self.backend_id,
            "model_id": self.model_id,
            "protocol_version": self.protocol_version,
            "device": self.device,
            "packages": dict(sorted(self.packages.items())),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> RuntimeRecord:
        packages = value.get("packages", {})
        if not isinstance(packages, dict):
            raise ValueError("Runtime packages must be an object.")
        result = cls(
            application_version=str(value["application_version"]),
            python_version=str(value["python_version"]),
            operating_system=str(value["operating_system"]),
            backend_id=str(value["backend_id"]),
            model_id=str(value["model_id"]),
            protocol_version=int(value["protocol_version"]),
            device=str(value["device"]),
            packages={str(name): str(version) for name, version in packages.items()},
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class ProcessingSettings:
    output_format: str
    output_subtype: str
    prepared_sample_rate: int
    prepared_channels: int
    prepared_duration_seconds: float
    validation_thresholds: dict[str, float]

    def validate(self) -> None:
        if not self.output_format.strip():
            raise ValueError("Output format cannot be empty.")
        if not self.output_subtype.strip():
            raise ValueError("Output subtype cannot be empty.")
        if self.prepared_sample_rate <= 0 or self.prepared_channels <= 0:
            raise ValueError("Prepared stream settings must be positive.")
        if self.prepared_duration_seconds <= 0:
            raise ValueError("Prepared duration must be positive.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "output_format": self.output_format,
            "output_subtype": self.output_subtype,
            "prepared_sample_rate": self.prepared_sample_rate,
            "prepared_channels": self.prepared_channels,
            "prepared_duration_seconds": self.prepared_duration_seconds,
            "validation_thresholds": self.validation_thresholds,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ProcessingSettings:
        thresholds = value.get("validation_thresholds", {})
        if not isinstance(thresholds, dict):
            raise ValueError("Validation thresholds must be an object.")
        result = cls(
            output_format=str(value["output_format"]),
            output_subtype=str(value.get("output_subtype", "unknown")),
            prepared_sample_rate=int(value["prepared_sample_rate"]),
            prepared_channels=int(value["prepared_channels"]),
            prepared_duration_seconds=float(value["prepared_duration_seconds"]),
            validation_thresholds={str(name): float(number) for name, number in thresholds.items()},
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class ManifestStem:
    stem: StemResult
    relative_path: str

    def to_dict(self) -> dict[str, Any]:
        return {"relative_path": self.relative_path, "stem": self.stem.to_dict()}

    @classmethod
    def from_dict(cls, value: dict[str, Any], manifest_dir: Path) -> ManifestStem:
        relative_path = str(value["relative_path"])
        resolved_path = _resolve_relative_path(manifest_dir, relative_path)
        stem = replace(StemResult.from_dict(value["stem"]), path=resolved_path)
        stem.validate()
        return cls(stem, relative_path)


@dataclass(frozen=True, slots=True)
class RejectedManifestStem:
    stem: ManifestStem
    codes: tuple[str, ...]
    reasons: tuple[str, ...]
    quality: QualityMetrics
    content_metrics: AudioContentMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem.to_dict(),
            "codes": list(self.codes),
            "reasons": list(self.reasons),
            "quality": self.quality.to_dict(),
            "content_metrics": self.content_metrics.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any], manifest_dir: Path) -> RejectedManifestStem:
        codes = tuple(str(item) for item in value.get("codes", ()))
        reasons = tuple(str(item) for item in value.get("reasons", ()))
        if not codes or not reasons:
            raise ValueError("Rejected stem records require codes and reasons.")
        return cls(
            stem=ManifestStem.from_dict(value["stem"], manifest_dir),
            codes=codes,
            reasons=reasons,
            quality=QualityMetrics.from_dict(value.get("quality")),
            content_metrics=AudioContentMetrics.from_dict(value["content_metrics"]),
        )


@dataclass(frozen=True, slots=True)
class ResultManifest:
    schema_version: int
    job_id: str
    created_at: str
    source: SourceIdentity
    runtime: RuntimeRecord
    settings: ProcessingSettings
    accepted_stems: tuple[ManifestStem, ...]
    rejected_stems: tuple[RejectedManifestStem, ...]

    def validate(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported result manifest schema {self.schema_version}; "
                f"expected {MANIFEST_SCHEMA_VERSION}."
            )
        if not self.job_id.strip():
            raise ValueError("Manifest job ID cannot be empty.")
        datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        self.source.validate()
        self.runtime.validate()
        self.settings.validate()
        stem_ids = [item.stem.stem_id for item in self.accepted_stems]
        if len(stem_ids) != len(set(stem_ids)):
            raise ValueError("Manifest contains duplicate accepted stem IDs.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "job_id": self.job_id,
            "created_at": self.created_at,
            "source": self.source.to_dict(),
            "runtime": self.runtime.to_dict(),
            "settings": self.settings.to_dict(),
            "accepted_stems": [item.to_dict() for item in self.accepted_stems],
            "rejected_stems": [item.to_dict() for item in self.rejected_stems],
        }

    def to_separation_result(self, manifest_path: Path) -> SeparationResult:
        result = SeparationResult(
            files=tuple(item.stem for item in self.accepted_stems),
            model_id=self.runtime.model_id,
            job_id=self.job_id,
            manifest_path=manifest_path.resolve(),
        )
        result.validate()
        return result


def write_result_manifest(
    request: SeparationRequest,
    backend_id: str,
    validated: ValidatedSeparation,
    *,
    job_id: str | None = None,
    created_at: datetime | None = None,
) -> SeparationResult:
    request.validate()
    output_dir = request.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    job_id = job_id or str(uuid.uuid4())
    created_at = created_at or datetime.now(UTC)
    manifest_path = output_dir / f"{request.input_path.stem}.{job_id[:8]}.stematic.json"
    manifest = ResultManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        job_id=job_id,
        created_at=created_at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
        source=_source_identity(request.input_path),
        runtime=_runtime_record(backend_id, request.model_id),
        settings=_processing_settings(request),
        accepted_stems=tuple(
            ManifestStem(stem, _relative_output_path(stem.path, output_dir))
            for stem in validated.accepted.files
        ),
        rejected_stems=tuple(
            _rejected_manifest_stem(stem, output_dir) for stem in validated.rejected
        ),
    )
    data = manifest.to_dict()
    temporary_path = manifest_path.with_suffix(".part.json")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary_path, manifest_path)
    loaded = load_result_manifest(manifest_path)
    return loaded.to_separation_result(manifest_path)


def load_result_manifest(path: Path) -> ResultManifest:
    path = path.resolve()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Result manifest must contain a JSON object.")
        schema_version = int(value["schema_version"])
        if schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported result manifest schema {schema_version}; "
                f"expected {MANIFEST_SCHEMA_VERSION}."
            )
        manifest = ResultManifest(
            schema_version=schema_version,
            job_id=str(value["job_id"]),
            created_at=str(value["created_at"]),
            source=SourceIdentity.from_dict(value["source"]),
            runtime=RuntimeRecord.from_dict(value["runtime"]),
            settings=ProcessingSettings.from_dict(value["settings"]),
            accepted_stems=tuple(
                ManifestStem.from_dict(item, path.parent)
                for item in value.get("accepted_stems", ())
            ),
            rejected_stems=tuple(
                RejectedManifestStem.from_dict(item, path.parent)
                for item in value.get("rejected_stems", ())
            ),
        )
        manifest.validate()
        return manifest
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid result manifest: {exc}") from exc


def _source_identity(path: Path) -> SourceIdentity:
    path = path.resolve()
    stat = path.stat()
    return SourceIdentity(path, path.name, stat.st_size, stat.st_mtime_ns, _sha256_file(path))


def _runtime_record(backend_id: str, model_id: str) -> RuntimeRecord:
    package_names = ("audio-separator", "numpy", "soundfile", "torch")
    packages: dict[str, str] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return RuntimeRecord(
        application_version=__version__,
        python_version=platform.python_version(),
        operating_system=platform.platform(),
        backend_id=backend_id,
        model_id=model_id,
        protocol_version=PROTOCOL_VERSION,
        device=_device_label(),
        packages=packages,
    )


def _processing_settings(request: SeparationRequest) -> ProcessingSettings:
    info = sf.info(request.processing_input_path)
    return ProcessingSettings(
        output_format=request.output_format.upper(),
        output_subtype=request.output_subtype.upper(),
        prepared_sample_rate=info.samplerate,
        prepared_channels=info.channels,
        prepared_duration_seconds=info.frames / info.samplerate,
        validation_thresholds={
            name: float(value) for name, value in asdict(ContentThresholds()).items()
        },
    )


def _rejected_manifest_stem(stem: RejectedStem, output_dir: Path) -> RejectedManifestStem:
    return RejectedManifestStem(
        stem=ManifestStem(stem.stem, _relative_output_path(stem.stem.path, output_dir)),
        codes=tuple(code.value for code in stem.codes),
        reasons=stem.reasons,
        quality=stem.quality,
        content_metrics=stem.content_metrics,
    )


def _relative_output_path(path: Path, output_dir: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(output_dir).as_posix()
    except ValueError as exc:
        raise ValueError(f"Stem output is outside the job output folder: {resolved}") from exc


def _resolve_relative_path(manifest_dir: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError("Manifest stem path must be relative.")
    base = manifest_dir.resolve()
    resolved = (base / relative).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("Manifest stem path escapes the result folder.")
    return resolved


def _device_label() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"cuda:{torch.cuda.get_device_name(0)}"
    except (ImportError, RuntimeError):
        pass
    return "cpu"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
