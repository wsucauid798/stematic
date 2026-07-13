from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stematic.backends.base import BackendCapabilities, SeparatorBackend
from stematic.domain import SeparationRequest, SeparationResult, StemKind, StemResult
from stematic.evaluation import (
    COLLECTION_SCHEMA_VERSION,
    REPORT_FILENAME,
    load_evaluation_collection,
    load_evaluation_report,
    measure_reconstruction,
    run_evaluation_collection,
)


SAMPLE_RATE = 8_000


class ReferenceBackend(SeparatorBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities("reference-fixture", False, True, ("WAV",))

    def separate(self, request: SeparationRequest, report_progress) -> SeparationResult:
        waveform, sample_rate = sf.read(
            request.processing_input_path,
            dtype="float32",
            always_2d=True,
        )
        lead_path = request.output_dir / "lead.wav"
        bed_path = request.output_dir / "bed.wav"
        sf.write(lead_path, waveform * 0.25, sample_rate, subtype="PCM_24")
        sf.write(bed_path, waveform * 0.75, sample_rate, subtype="PCM_24")
        report_progress(0.9, "Fixture separation complete")
        return SeparationResult(
            (
                StemResult(
                    "fixture:lead",
                    "fixture-source:lead",
                    "Lead",
                    lead_path,
                    source_family="test",
                    kind=StemKind.NAMED,
                    name_confidence=1.0,
                ),
                StemResult(
                    "fixture:bed",
                    "fixture-source:bed",
                    "Bed",
                    bed_path,
                    source_family="test",
                    kind=StemKind.GROUPED,
                    name_confidence=1.0,
                ),
            ),
            request.model_id,
        )


class FailingBackend(SeparatorBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities("failing-fixture", False, True, ("WAV",))

    def separate(self, request: SeparationRequest, report_progress) -> SeparationResult:
        raise RuntimeError("Deliberate evaluation failure")


def _collection(tmp_path: Path, *, references: bool = True) -> Path:
    tracks = tmp_path / "tracks"
    tracks.mkdir(parents=True)
    time = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    mono = 0.1 * np.sin(2 * np.pi * 220 * time)
    waveform = np.column_stack((mono, mono))
    sf.write(tracks / "mix.wav", waveform, SAMPLE_RATE, subtype="FLOAT")
    sf.write(tracks / "lead.wav", waveform * 0.25, SAMPLE_RATE, subtype="FLOAT")
    value = {
        "schema_version": COLLECTION_SCHEMA_VERSION,
        "collection_id": "test-collection",
        "description": "Synthetic evaluation fixture.",
        "cases": [
            {
                "case_id": "synthetic-mix",
                "source": "tracks/mix.wav",
                "traits": ["synthetic", "reference-stems"],
                "references": (
                    [
                        {"label": "Lead", "path": "tracks/lead.wav"},
                        {"label": "Missing source", "path": "tracks/lead.wav"},
                    ]
                    if references
                    else []
                ),
            }
        ],
    }
    path = tmp_path / "collection.v1.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_loads_versioned_collection_and_resolves_portable_paths(tmp_path: Path) -> None:
    path = _collection(tmp_path)

    collection = load_evaluation_collection(path)

    case = collection.cases[0]
    assert collection.collection_id == "test-collection"
    assert collection.source_path(case) == (tmp_path / "tracks" / "mix.wav").resolve()
    assert collection.reference_path(case.references[0]).name == "lead.wav"


def test_collection_rejects_assets_outside_its_folder(tmp_path: Path) -> None:
    path = _collection(tmp_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["cases"][0]["source"] = "../outside.wav"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="stay within the collection"):
        load_evaluation_collection(path)


def test_collection_rejects_unknown_schema_version(tmp_path: Path) -> None:
    path = _collection(tmp_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["schema_version"] = COLLECTION_SCHEMA_VERSION + 1
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported evaluation collection schema"):
        load_evaluation_collection(path)


def test_runner_records_reconstruction_content_runtime_and_references(tmp_path: Path) -> None:
    collection_path = _collection(tmp_path / "collection")
    progress: list[tuple[str, float | None, str]] = []

    report, report_path = run_evaluation_collection(
        collection_path,
        tmp_path / "run",
        tmp_path / "models",
        model_id="fixture-model",
        backend_factory=ReferenceBackend,
        progress_sink=lambda *event: progress.append(event),
    )

    case = report["cases"][0]
    assert report_path.name == REPORT_FILENAME
    assert report["summary"] == pytest.approx(
        {"total": 1, "completed": 1, "failed": 0, "elapsed_seconds": report["summary"]["elapsed_seconds"]}
    )
    assert case["status"] == "completed"
    assert case["runtime"]["backend_id"] == "reference-fixture"
    assert len(case["accepted_stems"]) == 2
    assert not case["rejected_stems"]
    assert case["reconstruction"]["available"]
    assert case["reconstruction"]["shared_gain"] == pytest.approx(1.0, abs=1e-5)
    assert case["reconstruction"]["scale_aligned_snr_db"] > 80
    assert case["reference_metrics"][0]["status"] == "matched"
    assert case["reference_metrics"][0]["scale_aligned_snr_db"] > 80
    assert case["reference_metrics"][1]["status"] == "unmatched"
    assert progress[-1] == ("synthetic-mix", 1.0, "Evaluation complete")
    assert load_evaluation_report(report_path) == report
    assert not list(report_path.parent.glob("*.part.json"))


def test_runner_records_case_failure_and_writes_report(tmp_path: Path) -> None:
    collection_path = _collection(tmp_path / "collection", references=False)

    report, report_path = run_evaluation_collection(
        collection_path,
        tmp_path / "run",
        tmp_path / "models",
        backend_factory=FailingBackend,
    )

    assert report["summary"]["failed"] == 1
    assert report["cases"][0]["status"] == "failed"
    assert report["cases"][0]["failure"]["message"] == "Deliberate evaluation failure"
    assert report_path.is_file()


def test_runner_rejects_unknown_case_selection(tmp_path: Path) -> None:
    collection_path = _collection(tmp_path / "collection", references=False)

    with pytest.raises(ValueError, match="Unknown evaluation case ID"):
        run_evaluation_collection(
            collection_path,
            tmp_path / "run",
            tmp_path / "models",
            selected_case_ids=("missing",),
            backend_factory=ReferenceBackend,
        )


def test_reconstruction_reports_unavailable_without_accepted_stems(tmp_path: Path) -> None:
    result = measure_reconstruction(tmp_path / "unused.wav", ())

    assert not result["available"]
    assert result["accepted_stem_count"] == 0


def test_report_rejects_unknown_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 999,
                "cases": [],
                "summary": {"total": 0},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported evaluation report schema"):
        load_evaluation_report(path)
