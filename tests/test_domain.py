from pathlib import Path

import pytest

from stematic.domain import (
    ActivityRange,
    QualityMetrics,
    SeparationRequest,
    SeparationResult,
    StemKind,
    StemRelations,
    StemResult,
)


def test_request_accepts_supported_audio(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    audio.write_bytes(b"RIFF")
    request = SeparationRequest(audio, tmp_path / "out", tmp_path / "models")
    request.validate()
    assert request.output_subtype == "PCM_24"


def test_request_rejects_unsupported_wav_subtype(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    audio.write_bytes(b"RIFF")
    request = SeparationRequest(
        audio,
        tmp_path / "out",
        tmp_path / "models",
        output_subtype="DOUBLE",
    )

    with pytest.raises(ValueError, match="Unsupported WAV output subtype"):
        request.validate()


def test_request_rejects_unknown_extension(tmp_path: Path) -> None:
    audio = tmp_path / "track.txt"
    audio.write_text("not audio")
    request = SeparationRequest(audio, tmp_path / "out", tmp_path / "models")
    with pytest.raises(ValueError, match="Unsupported audio type"):
        request.validate()


def test_request_exposes_prepared_processing_input(tmp_path: Path) -> None:
    source = tmp_path / "track.mp3"
    source.write_bytes(b"source")
    prepared = tmp_path / "track.wav"
    prepared.write_bytes(b"prepared")
    request = SeparationRequest(
        source,
        tmp_path / "out",
        tmp_path / "models",
        prepared_input_path=prepared,
    )

    request.validate()

    assert request.input_path == source
    assert request.processing_input_path == prepared


def test_named_stem_round_trips_with_activity_and_quality(tmp_path: Path) -> None:
    stem = StemResult(
        stem_id="stem:lead-vocal",
        source_id="source:lead-vocal",
        display_name="Lead vocal",
        source_family="voice",
        kind=StemKind.NAMED,
        name_confidence=0.96,
        quality=QualityMetrics(overall=0.88, content=0.99, isolation=0.81),
        activity_ranges=(ActivityRange(4.2, 18.5), ActivityRange(24.0, 51.3)),
        path=tmp_path / "lead-vocal.wav",
    )

    restored = StemResult.from_dict(stem.to_dict())

    assert restored == stem


def test_unidentified_repeated_source_round_trips(tmp_path: Path) -> None:
    stem = StemResult(
        stem_id="stem:unknown:2",
        source_id="source:unknown:2",
        display_name="Unidentified source 2",
        path=tmp_path / "unknown-2.wav",
        kind=StemKind.UNIDENTIFIED,
        instance_index=2,
        activity_ranges=(ActivityRange(12.0, 19.0),),
        relations=StemRelations(related_to=("stem:unknown:1",)),
    )

    restored = StemResult.from_dict(stem.to_dict())

    assert restored.kind is StemKind.UNIDENTIFIED
    assert restored.instance_index == 2
    assert restored.relations.related_to == ("stem:unknown:1",)


def test_grouped_and_derived_relationships_round_trip(tmp_path: Path) -> None:
    grouped = StemResult(
        stem_id="stem:backing-group",
        source_id="source:backing-group",
        display_name="Backing instruments",
        source_family="instrumental",
        kind=StemKind.GROUPED,
        path=tmp_path / "backing.wav",
        relations=StemRelations(
            grouped_from=("stem:guitar", "stem:keys"),
            derived_from="stem:instrumental",
        ),
    )
    result = SeparationResult((grouped,), "test-model")

    restored = SeparationResult.from_dict(result.to_dict())

    assert restored == result
    assert restored.files[0].relations.grouped_from == ("stem:guitar", "stem:keys")


def test_confidence_must_be_calibrated_range(tmp_path: Path) -> None:
    stem = StemResult(
        stem_id="stem:vocal",
        source_id="source:vocal",
        display_name="Vocal",
        path=tmp_path / "vocal.wav",
        name_confidence=1.1,
    )

    with pytest.raises(ValueError, match="Naming confidence"):
        stem.validate()


def test_result_rejects_duplicate_stem_ids(tmp_path: Path) -> None:
    first = StemResult("same", "source:one", "One", tmp_path / "one.wav")
    second = StemResult("same", "source:two", "Two", tmp_path / "two.wav")

    with pytest.raises(ValueError, match="Duplicate stem ID"):
        SeparationResult((first, second), "test-model").validate()
