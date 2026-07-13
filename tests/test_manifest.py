from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stematic.domain import (
    ActivityRange,
    AudioContentMetrics,
    QualityMetrics,
    SeparationRequest,
    SeparationResult,
    StemKind,
    StemResult,
)
from stematic.manifest import (
    MANIFEST_SCHEMA_VERSION,
    load_result_manifest,
    write_result_manifest,
)
from stematic.stem_validation import RejectedStem, RejectionCode, ValidatedSeparation


def _metrics(*, active: float, valid: bool = True) -> AudioContentMetrics:
    return AudioContentMetrics(
        sample_count=2_000 if valid else 0,
        sample_rate=1_000 if valid else 0,
        channels=2 if valid else 0,
        duration_seconds=2.0 if valid else 0.0,
        rms_dbfs=-20.0 if valid else None,
        peak_dbfs=-3.0 if valid else None,
        active_seconds=active,
        active_fraction=active / 2.0,
        clipped_sample_fraction=0.0,
        sample_format="PCM_24" if valid else "unknown",
        is_valid=valid,
        error=None if valid else "Unreadable output.",
    )


def _job(tmp_path: Path) -> tuple[SeparationRequest, ValidatedSeparation]:
    source = tmp_path / "source.mp3"
    source.write_bytes(b"source identity")
    prepared = tmp_path / "prepared.wav"
    sf.write(prepared, np.zeros((2_000, 2), dtype=np.float32), 1_000, subtype="FLOAT")
    output = tmp_path / "result"
    output.mkdir()
    accepted_path = output / "lead.wav"
    rejected_path = output / "empty.wav"
    sf.write(accepted_path, np.full((2_000, 2), 0.1, dtype=np.float32), 1_000)
    sf.write(rejected_path, np.zeros((2_000, 2), dtype=np.float32), 1_000)
    accepted = StemResult(
        stem_id="stem:lead",
        source_id="source:lead",
        display_name="Lead voice",
        source_family="voice",
        kind=StemKind.NAMED,
        name_confidence=0.93,
        quality=QualityMetrics(content=0.9, artifact_free=1.0),
        content_metrics=_metrics(active=1.5),
        activity_ranges=(ActivityRange(0.2, 1.7),),
        path=accepted_path,
    )
    rejected_stem = StemResult(
        "stem:empty",
        "source:empty",
        "Unidentified source",
        rejected_path,
        kind=StemKind.UNIDENTIFIED,
    )
    rejected = RejectedStem(
        stem=rejected_stem,
        codes=(RejectionCode.SILENT,),
        reasons=("The stem contains no meaningful signal.",),
        quality=QualityMetrics(content=0.0, artifact_free=1.0),
        content_metrics=_metrics(active=0.0),
    )
    request = SeparationRequest(
        source,
        output,
        tmp_path / "models",
        model_id="model:test",
        prepared_input_path=prepared,
    )
    return request, ValidatedSeparation(
        SeparationResult((accepted,), request.model_id),
        (rejected,),
    )


def test_manifest_round_trips_complete_job_without_filename_parsing(tmp_path: Path) -> None:
    request, validated = _job(tmp_path)

    result = write_result_manifest(
        request,
        "test-backend",
        validated,
        job_id="12345678-abcd-4321-abcd-1234567890ab",
        created_at=datetime(2026, 7, 14, 3, 0, tzinfo=UTC),
    )
    manifest = load_result_manifest(result.manifest_path)

    assert result.job_id == "12345678-abcd-4321-abcd-1234567890ab"
    assert result.manifest_path.name == "source.12345678.stematic.json"
    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.created_at == "2026-07-14T03:00:00Z"
    assert manifest.source.filename == "source.mp3"
    assert len(manifest.source.sha256) == 64
    assert manifest.runtime.backend_id == "test-backend"
    assert manifest.runtime.model_id == "model:test"
    assert manifest.runtime.application_version == "0.1.0"
    assert manifest.settings.prepared_sample_rate == 1_000
    assert manifest.settings.prepared_channels == 2
    assert manifest.settings.output_subtype == "PCM_24"
    assert manifest.accepted_stems[0].relative_path == "lead.wav"
    assert manifest.accepted_stems[0].stem.display_name == "Lead voice"
    assert manifest.accepted_stems[0].stem.content_metrics.sample_format == "PCM_24"
    assert manifest.accepted_stems[0].stem.activity_ranges == (ActivityRange(0.2, 1.7),)
    assert manifest.rejected_stems[0].codes == ("silent",)
    assert manifest.rejected_stems[0].content_metrics.active_seconds == 0
    assert not list(request.output_dir.glob("*.part.json"))


def test_manifest_relative_paths_survive_moving_result_folder(tmp_path: Path) -> None:
    request, validated = _job(tmp_path)
    result = write_result_manifest(request, "test-backend", validated)
    moved = tmp_path / "moved-result"
    shutil.copytree(request.output_dir, moved)
    moved_manifest_path = moved / result.manifest_path.name

    moved_manifest = load_result_manifest(moved_manifest_path)
    reconstructed = moved_manifest.to_separation_result(moved_manifest_path)

    assert reconstructed.files[0].path == (moved / "lead.wav").resolve()
    assert reconstructed.manifest_path == moved_manifest_path.resolve()


def test_manifest_rejects_path_that_escapes_result_folder(tmp_path: Path) -> None:
    request, validated = _job(tmp_path)
    result = write_result_manifest(request, "test-backend", validated)
    data = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    data["accepted_stems"][0]["relative_path"] = "../outside.wav"
    result.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="escapes the result folder"):
        load_result_manifest(result.manifest_path)


def test_manifest_rejects_unknown_schema_version(tmp_path: Path) -> None:
    request, validated = _job(tmp_path)
    result = write_result_manifest(request, "test-backend", validated)
    data = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    data["schema_version"] = MANIFEST_SCHEMA_VERSION + 1
    result.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported result manifest schema"):
        load_result_manifest(result.manifest_path)


def test_manifest_loads_schema_one_records_created_before_subtype_metadata(
    tmp_path: Path,
) -> None:
    request, validated = _job(tmp_path)
    result = write_result_manifest(request, "test-backend", validated)
    data = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    data["settings"].pop("output_subtype")
    data["accepted_stems"][0]["stem"]["content_metrics"].pop("sample_format")
    result.manifest_path.write_text(json.dumps(data), encoding="utf-8")

    manifest = load_result_manifest(result.manifest_path)

    assert manifest.settings.output_subtype == "unknown"
    assert manifest.accepted_stems[0].stem.content_metrics.sample_format == "unknown"
