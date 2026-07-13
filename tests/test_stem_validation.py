from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stematic.domain import SeparationResult, StemResult
from stematic.protocol import RejectedStemPayload, WorkerEvent
from stematic.stem_validation import RejectionCode, validate_separation_result


SAMPLE_RATE = 1_000
DURATION_SECONDS = 2
SAMPLE_COUNT = SAMPLE_RATE * DURATION_SECONDS


def _write(path: Path, waveform: np.ndarray, *, subtype: str = "FLOAT") -> None:
    sf.write(path, waveform, SAMPLE_RATE, subtype=subtype)


def _expected_audio(tmp_path: Path) -> Path:
    path = tmp_path / "prepared.wav"
    _write(path, np.zeros((SAMPLE_COUNT, 2), dtype=np.float32))
    return path


def _result(path: Path) -> SeparationResult:
    return SeparationResult(
        (StemResult("stem:test", "source:test", "Test source", path),),
        "test-model",
    )


def test_useful_stem_receives_metrics_quality_and_activity_ranges(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    waveform = np.zeros((SAMPLE_COUNT, 2), dtype=np.float32)
    waveform[200:600] = 0.2
    waveform[1_000:1_400] = 0.1
    stem_path = tmp_path / "useful.wav"
    _write(stem_path, waveform)

    validated = validate_separation_result(_result(stem_path), expected)

    assert not validated.rejected
    stem = validated.accepted.files[0]
    assert stem.content_metrics is not None
    assert stem.content_metrics.is_valid
    assert stem.content_metrics.sample_format == "FLOAT"
    assert stem.content_metrics.active_seconds == pytest.approx(0.8)
    assert stem.content_metrics.active_fraction == pytest.approx(0.4)
    assert stem.quality.content is not None and stem.quality.content > 0
    assert [(item.start_seconds, item.end_seconds) for item in stem.activity_ranges] == [
        (0.2, 0.6),
        (1.0, 1.4),
    ]
    assert StemResult.from_dict(stem.to_dict()) == stem


def test_silent_stem_is_rejected_with_measurements(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    stem_path = tmp_path / "silent.wav"
    _write(stem_path, np.zeros((SAMPLE_COUNT, 2), dtype=np.float32))

    validated = validate_separation_result(_result(stem_path), expected)

    assert not validated.accepted.files
    rejected = validated.rejected[0]
    assert RejectionCode.SILENT in rejected.codes
    assert rejected.content_metrics.is_valid
    assert rejected.content_metrics.sample_format == "FLOAT"
    assert rejected.content_metrics.rms_dbfs is None
    assert rejected.content_metrics.active_seconds == 0
    event = WorkerEvent.rejected(
        rejected.stem.source_id,
        " ".join(rejected.reasons),
        rejected.quality,
        rejected.content_metrics,
    )
    restored = WorkerEvent.from_dict(event.to_dict())
    assert isinstance(restored.payload, RejectedStemPayload)
    assert restored.payload.content_metrics == rejected.content_metrics


def test_nearly_empty_low_level_stem_is_rejected(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    waveform = np.zeros((SAMPLE_COUNT, 2), dtype=np.float32)
    waveform[:100] = 0.002
    stem_path = tmp_path / "nearly-empty.wav"
    _write(stem_path, waveform)

    validated = validate_separation_result(_result(stem_path), expected)

    assert RejectionCode.NEARLY_EMPTY in validated.rejected[0].codes
    assert RejectionCode.SILENT not in validated.rejected[0].codes


def test_truncated_stem_is_rejected(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    stem_path = tmp_path / "short.wav"
    _write(stem_path, np.full((400, 2), 0.1, dtype=np.float32))

    validated = validate_separation_result(_result(stem_path), expected)

    assert RejectionCode.TRUNCATED in validated.rejected[0].codes


def test_severely_clipped_stem_is_rejected(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    waveform = np.full((SAMPLE_COUNT, 2), 0.1, dtype=np.float32)
    waveform[:100] = 1.0
    stem_path = tmp_path / "clipped.wav"
    _write(stem_path, waveform)

    validated = validate_separation_result(_result(stem_path), expected)

    rejected = validated.rejected[0]
    assert RejectionCode.CLIPPED in rejected.codes
    assert rejected.content_metrics.clipped_sample_fraction == pytest.approx(0.05)
    assert rejected.quality.artifact_free == 0


def test_missing_stem_is_rejected_as_invalid(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)

    validated = validate_separation_result(_result(tmp_path / "missing.wav"), expected)

    rejected = validated.rejected[0]
    assert RejectionCode.INVALID_AUDIO in rejected.codes
    assert not rejected.content_metrics.is_valid
    assert rejected.content_metrics.sample_format == "unknown"
    assert rejected.content_metrics.error


def test_non_finite_samples_are_rejected_as_invalid(tmp_path: Path) -> None:
    expected = _expected_audio(tmp_path)
    waveform = np.full((SAMPLE_COUNT, 2), 0.1, dtype=np.float32)
    waveform[500, 0] = np.nan
    stem_path = tmp_path / "nan.wav"
    _write(stem_path, waveform)

    validated = validate_separation_result(_result(stem_path), expected)

    rejected = validated.rejected[0]
    assert RejectionCode.INVALID_AUDIO in rejected.codes
    assert "non-finite" in (rejected.content_metrics.error or "")
