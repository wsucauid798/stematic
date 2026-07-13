from pathlib import Path

import pytest

from stematic.domain import (
    ActivityRange,
    QualityMetrics,
    SeparationResult,
    StemKind,
    StemResult,
)
from stematic.protocol import (
    PROTOCOL_VERSION,
    AcceptedStemPayload,
    CandidatePayload,
    CompletedPayload,
    FailurePayload,
    ProgressPayload,
    ProtocolError,
    RejectedStemPayload,
    StartedPayload,
    WarningPayload,
    WorkerEvent,
    WorkerEventKind,
)


def _stem(tmp_path: Path) -> StemResult:
    return StemResult(
        stem_id="stem:voice:1",
        source_id="source:voice:1",
        display_name="Lead voice",
        source_family="voice",
        kind=StemKind.NAMED,
        name_confidence=0.92,
        quality=QualityMetrics(content=0.98),
        activity_ranges=(ActivityRange(3.0, 14.5),),
        path=tmp_path / "lead-voice.wav",
    )


def test_every_protocol_payload_round_trips(tmp_path: Path) -> None:
    stem = _stem(tmp_path)
    result = SeparationResult((stem,), "test-model")
    events = (
        WorkerEvent(
            WorkerEventKind.STARTED,
            "Starting",
            StartedPayload("song.wav", "test-model"),
            0.0,
        ),
        WorkerEvent(
            WorkerEventKind.PROGRESS,
            "Analyzing",
            ProgressPayload("analysis"),
            0.25,
        ),
        WorkerEvent(
            WorkerEventKind.CANDIDATE_DISCOVERED,
            "Found a candidate",
            CandidatePayload(
                "candidate:voice:1",
                "Lead voice",
                "voice",
                0.84,
                (ActivityRange(3.0, 14.5),),
            ),
        ),
        WorkerEvent(
            WorkerEventKind.STEM_ACCEPTED,
            "Accepted Lead voice",
            AcceptedStemPayload(stem),
        ),
        WorkerEvent(
            WorkerEventKind.STEM_REJECTED,
            "Rejected empty source",
            RejectedStemPayload(
                "candidate:empty",
                "No meaningful audio",
                QualityMetrics(content=0.01),
            ),
        ),
        WorkerEvent(
            WorkerEventKind.WARNING,
            "Using a broad label",
            WarningPayload("low_label_confidence", "The source family is more reliable."),
        ),
        WorkerEvent(
            WorkerEventKind.FAILURE,
            "Separation failed",
            FailurePayload("inference_failed", "The model stopped.", True),
        ),
        WorkerEvent(
            WorkerEventKind.COMPLETED,
            "Complete",
            CompletedPayload(result),
            1.0,
        ),
    )

    for event in events:
        assert WorkerEvent.from_dict(event.to_dict()) == event


def test_protocol_rejects_missing_version() -> None:
    with pytest.raises(ProtocolError, match="protocol_version"):
        WorkerEvent.from_dict(
            {
                "kind": "progress",
                "message": "Working",
                "payload": {"stage": "analysis"},
            }
        )


def test_protocol_rejects_future_version() -> None:
    event = WorkerEvent.reporting("Working", 0.5).to_dict()
    event["protocol_version"] = PROTOCOL_VERSION + 1

    with pytest.raises(ProtocolError, match="Unsupported worker protocol version"):
        WorkerEvent.from_dict(event)


def test_protocol_rejects_wrong_payload_for_kind(tmp_path: Path) -> None:
    event = WorkerEvent.accepted(_stem(tmp_path)).to_dict()
    event["payload"] = {"stage": "analysis"}

    with pytest.raises(ProtocolError, match="Invalid stem_accepted payload"):
        WorkerEvent.from_dict(event)


def test_protocol_rejects_progress_outside_unit_interval() -> None:
    event = WorkerEvent.reporting("Working", 0.5).to_dict()
    event["progress"] = 1.2

    with pytest.raises(ProtocolError, match="between zero and one"):
        WorkerEvent.from_dict(event)
