from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeAlias

from stematic.domain import (
    ActivityRange,
    AudioContentMetrics,
    QualityMetrics,
    SeparationResult,
    StemResult,
)


PROTOCOL_VERSION = 1
EVENT_PREFIX = "STEMATIC_EVENT:"


class ProtocolError(ValueError):
    """Raised when worker data does not match the supported protocol."""


class WorkerEventKind(StrEnum):
    STARTED = "started"
    PROGRESS = "progress"
    CANDIDATE_DISCOVERED = "candidate_discovered"
    STEM_ACCEPTED = "stem_accepted"
    STEM_REJECTED = "stem_rejected"
    WARNING = "warning"
    FAILURE = "failure"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class StartedPayload:
    input_name: str
    model_id: str

    def validate(self) -> None:
        _require_text(self.input_name, "input_name")
        _require_text(self.model_id, "model_id")

    def to_dict(self) -> dict[str, str]:
        self.validate()
        return {"input_name": self.input_name, "model_id": self.model_id}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StartedPayload:
        return cls(
            input_name=_require_text(value.get("input_name"), "input_name"),
            model_id=_require_text(value.get("model_id"), "model_id"),
        )


@dataclass(frozen=True, slots=True)
class ProgressPayload:
    stage: str

    def validate(self) -> None:
        _require_text(self.stage, "stage")

    def to_dict(self) -> dict[str, str]:
        self.validate()
        return {"stage": self.stage}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ProgressPayload:
        return cls(stage=_require_text(value.get("stage"), "stage"))


@dataclass(frozen=True, slots=True)
class CandidatePayload:
    candidate_id: str
    display_name: str
    source_family: str | None = None
    confidence: float | None = None
    activity_ranges: tuple[ActivityRange, ...] = ()

    def validate(self) -> None:
        _require_text(self.candidate_id, "candidate_id")
        _require_text(self.display_name, "display_name")
        if self.source_family is not None:
            _require_text(self.source_family, "source_family")
        _validate_score(self.confidence, "confidence")
        for activity in self.activity_ranges:
            activity.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "candidate_id": self.candidate_id,
            "display_name": self.display_name,
            "source_family": self.source_family,
            "confidence": self.confidence,
            "activity_ranges": [item.to_dict() for item in self.activity_ranges],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CandidatePayload:
        confidence = value.get("confidence")
        result = cls(
            candidate_id=_require_text(value.get("candidate_id"), "candidate_id"),
            display_name=_require_text(value.get("display_name"), "display_name"),
            source_family=_optional_text(value.get("source_family"), "source_family"),
            confidence=_optional_number(confidence, "confidence"),
            activity_ranges=tuple(
                ActivityRange.from_dict(_require_mapping(item, "activity range"))
                for item in _require_list(value.get("activity_ranges", []), "activity_ranges")
            ),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class AcceptedStemPayload:
    stem: StemResult

    def validate(self) -> None:
        self.stem.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"stem": self.stem.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AcceptedStemPayload:
        stem = StemResult.from_dict(_require_mapping(value.get("stem"), "stem"))
        stem.validate()
        return cls(stem)


@dataclass(frozen=True, slots=True)
class RejectedStemPayload:
    candidate_id: str
    reason: str
    quality: QualityMetrics = QualityMetrics()
    content_metrics: AudioContentMetrics | None = None

    def validate(self) -> None:
        _require_text(self.candidate_id, "candidate_id")
        _require_text(self.reason, "reason")
        self.quality.validate()
        if self.content_metrics is not None:
            self.content_metrics.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "candidate_id": self.candidate_id,
            "reason": self.reason,
            "quality": self.quality.to_dict(),
            "content_metrics": (
                self.content_metrics.to_dict() if self.content_metrics is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RejectedStemPayload:
        result = cls(
            candidate_id=_require_text(value.get("candidate_id"), "candidate_id"),
            reason=_require_text(value.get("reason"), "reason"),
            quality=QualityMetrics.from_dict(
                _require_mapping(value.get("quality", {}), "quality")
            ),
            content_metrics=(
                AudioContentMetrics.from_dict(
                    _require_mapping(value["content_metrics"], "content_metrics")
                )
                if value.get("content_metrics") is not None
                else None
            ),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class WarningPayload:
    code: str
    detail: str

    def validate(self) -> None:
        _require_text(self.code, "code")
        _require_text(self.detail, "detail")

    def to_dict(self) -> dict[str, str]:
        self.validate()
        return {"code": self.code, "detail": self.detail}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WarningPayload:
        return cls(
            code=_require_text(value.get("code"), "code"),
            detail=_require_text(value.get("detail"), "detail"),
        )


@dataclass(frozen=True, slots=True)
class FailurePayload:
    code: str
    detail: str
    retryable: bool

    def validate(self) -> None:
        _require_text(self.code, "code")
        _require_text(self.detail, "detail")
        if not isinstance(self.retryable, bool):
            raise ProtocolError("retryable must be a boolean.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"code": self.code, "detail": self.detail, "retryable": self.retryable}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FailurePayload:
        retryable = value.get("retryable")
        if not isinstance(retryable, bool):
            raise ProtocolError("retryable must be a boolean.")
        return cls(
            code=_require_text(value.get("code"), "code"),
            detail=_require_text(value.get("detail"), "detail"),
            retryable=retryable,
        )


@dataclass(frozen=True, slots=True)
class CompletedPayload:
    result: SeparationResult

    def validate(self) -> None:
        self.result.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {"result": self.result.to_dict()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompletedPayload:
        result = SeparationResult.from_dict(_require_mapping(value.get("result"), "result"))
        result.validate()
        return cls(result)


WorkerPayload: TypeAlias = (
    StartedPayload
    | ProgressPayload
    | CandidatePayload
    | AcceptedStemPayload
    | RejectedStemPayload
    | WarningPayload
    | FailurePayload
    | CompletedPayload
)


_PAYLOAD_TYPES: dict[WorkerEventKind, type[WorkerPayload]] = {
    WorkerEventKind.STARTED: StartedPayload,
    WorkerEventKind.PROGRESS: ProgressPayload,
    WorkerEventKind.CANDIDATE_DISCOVERED: CandidatePayload,
    WorkerEventKind.STEM_ACCEPTED: AcceptedStemPayload,
    WorkerEventKind.STEM_REJECTED: RejectedStemPayload,
    WorkerEventKind.WARNING: WarningPayload,
    WorkerEventKind.FAILURE: FailurePayload,
    WorkerEventKind.COMPLETED: CompletedPayload,
}


@dataclass(frozen=True, slots=True)
class WorkerEvent:
    kind: WorkerEventKind
    message: str
    payload: WorkerPayload
    progress: float | None = None
    protocol_version: int = PROTOCOL_VERSION

    def validate(self) -> None:
        if isinstance(self.protocol_version, bool) or not isinstance(self.protocol_version, int):
            raise ProtocolError("protocol_version must be an integer.")
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"Unsupported worker protocol version {self.protocol_version}; "
                f"expected {PROTOCOL_VERSION}."
            )
        _require_text(self.message, "message")
        if not isinstance(self.kind, WorkerEventKind):
            raise ProtocolError("kind must be a supported WorkerEventKind.")
        expected_type = _PAYLOAD_TYPES[self.kind]
        if not isinstance(self.payload, expected_type):
            raise ProtocolError(
                f"Event {self.kind.value} requires payload {expected_type.__name__}."
            )
        self.payload.validate()
        if self.progress is not None:
            if isinstance(self.progress, bool) or not isinstance(self.progress, (int, float)):
                raise ProtocolError("progress must be a number or null.")
            if not math.isfinite(self.progress) or not 0 <= self.progress <= 1:
                raise ProtocolError("progress must be between zero and one.")
        if self.kind is WorkerEventKind.COMPLETED and self.progress != 1.0:
            raise ProtocolError("A completed event must report progress 1.0.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        result: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "kind": self.kind.value,
            "message": self.message,
            "payload": self.payload.to_dict(),
        }
        if self.progress is not None:
            result["progress"] = self.progress
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WorkerEvent:
        if not isinstance(value, Mapping):
            raise ProtocolError("Worker event must be an object.")
        version = value.get("protocol_version")
        if isinstance(version, bool) or not isinstance(version, int):
            raise ProtocolError("Worker event is missing an integer protocol_version.")
        if version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"Unsupported worker protocol version {version}; expected {PROTOCOL_VERSION}."
            )
        try:
            kind = WorkerEventKind(_require_text(value.get("kind"), "kind"))
        except ValueError as exc:
            raise ProtocolError(f"Unknown worker event kind: {value.get('kind')!r}.") from exc
        payload_data = _require_mapping(value.get("payload"), "payload")
        payload_type = _PAYLOAD_TYPES[kind]
        try:
            payload = payload_type.from_dict(payload_data)
        except (ProtocolError, KeyError, TypeError, ValueError) as exc:
            raise ProtocolError(f"Invalid {kind.value} payload: {exc}") from exc
        progress = _optional_number(value.get("progress"), "progress")
        event = cls(
            kind=kind,
            message=_require_text(value.get("message"), "message"),
            payload=payload,
            progress=progress,
            protocol_version=version,
        )
        event.validate()
        return event

    @classmethod
    def started(cls, input_name: str, model_id: str) -> WorkerEvent:
        return cls(
            WorkerEventKind.STARTED,
            "Preparing your track…",
            StartedPayload(input_name, model_id),
            0.02,
        )

    @classmethod
    def reporting(
        cls,
        message: str,
        progress: float | None,
        *,
        stage: str = "separation",
    ) -> WorkerEvent:
        return cls(WorkerEventKind.PROGRESS, message, ProgressPayload(stage), progress)

    @classmethod
    def accepted(cls, stem: StemResult) -> WorkerEvent:
        return cls(
            WorkerEventKind.STEM_ACCEPTED,
            f"Accepted {stem.display_name}.",
            AcceptedStemPayload(stem),
        )

    @classmethod
    def rejected(
        cls,
        candidate_id: str,
        reason: str,
        quality: QualityMetrics,
        content_metrics: AudioContentMetrics,
    ) -> WorkerEvent:
        return cls(
            WorkerEventKind.STEM_REJECTED,
            "Rejected an unusable stem.",
            RejectedStemPayload(candidate_id, reason, quality, content_metrics),
        )

    @classmethod
    def failed(cls, detail: str, *, retryable: bool = True) -> WorkerEvent:
        return cls(
            WorkerEventKind.FAILURE,
            "Separation failed",
            FailurePayload("separation_failed", detail, retryable),
        )

    @classmethod
    def completed(cls, result: SeparationResult) -> WorkerEvent:
        message = "Your stems are ready." if result.files else "No useful stems were produced."
        return cls(
            WorkerEventKind.COMPLETED,
            message,
            CompletedPayload(result),
            1.0,
        )


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ProtocolError(f"{name} must be an object.")
    return value


def _require_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ProtocolError(f"{name} must be a list.")
    return value


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(f"{name} must be a non-empty string.")
    return value


def _optional_text(value: Any, name: str) -> str | None:
    return None if value is None else _require_text(value, name)


def _optional_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{name} must be a number or null.")
    return float(value)


def _validate_score(value: float | None, name: str) -> None:
    if value is None:
        return
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ProtocolError(f"{name} must be between zero and one.")
