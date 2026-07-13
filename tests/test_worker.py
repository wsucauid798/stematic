from pathlib import Path

import numpy as np
import soundfile as sf

from stematic.backends.base import BackendCapabilities, SeparatorBackend
from stematic.domain import SeparationRequest, SeparationResult, StemKind, StemResult
from stematic.protocol import CompletedPayload, FailurePayload, WorkerEvent, WorkerEventKind
from stematic.stem_validation import ValidatedSeparation
from stematic.worker import run_job


class FakeBackend(SeparatorBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_id="fake",
            supports_source_queries=False,
            variable_output_count=True,
            output_formats=("WAV",),
        )

    def separate(self, request: SeparationRequest, report_progress):
        report_progress(0.5, "Separating…")
        vocal = request.output_dir / "song_(Vocals).wav"
        instrumental = request.output_dir / "song_(Instrumental).wav"
        return SeparationResult(
            (
                StemResult("stem:vocals", "source:vocals", "Vocals", vocal, "voice"),
                StemResult(
                    "stem:instrumental",
                    "source:instrumental",
                    "Instrumental",
                    instrumental,
                    StemKind.GROUPED,
                ),
            ),
            request.model_id,
        )


class SilentBackend(SeparatorBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities("silent", False, True, ("WAV",))

    def separate(self, request: SeparationRequest, report_progress):
        request.output_dir.mkdir(parents=True, exist_ok=True)
        output = request.output_dir / "silent.wav"
        sf.write(output, np.zeros((1_000, 2), dtype=np.float32), 1_000, subtype="FLOAT")
        return SeparationResult(
            (StemResult("stem:silent", "source:silent", "Silent", output),),
            request.model_id,
        )


def test_worker_emits_stable_protocol(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    events: list[WorkerEvent] = []
    request = SeparationRequest(audio, tmp_path / "out", tmp_path / "models")

    exit_code = run_job(
        request,
        FakeBackend,
        events.append,
        lambda value: value,
        lambda result, _path: ValidatedSeparation(result, ()),
        lambda _request, _backend_id, validated: validated.accepted,
    )

    assert exit_code == 0
    assert [event.kind for event in events] == [
        WorkerEventKind.STARTED,
        WorkerEventKind.PROGRESS,
        WorkerEventKind.PROGRESS,
        WorkerEventKind.PROGRESS,
        WorkerEventKind.PROGRESS,
        WorkerEventKind.STEM_ACCEPTED,
        WorkerEventKind.STEM_ACCEPTED,
        WorkerEventKind.COMPLETED,
    ]
    completed = events[-1].payload
    assert isinstance(completed, CompletedPayload)
    assert completed.result.files[0].display_name == "Vocals"


def test_worker_reports_validation_error(tmp_path: Path) -> None:
    events: list[WorkerEvent] = []
    request = SeparationRequest(tmp_path / "missing.wav", tmp_path / "out", tmp_path / "models")

    exit_code = run_job(
        request,
        FakeBackend,
        events.append,
        lambda value: value,
        lambda result, _path: ValidatedSeparation(result, ()),
        lambda _request, _backend_id, validated: validated.accepted,
    )

    assert exit_code == 1
    assert events[-1].kind is WorkerEventKind.FAILURE
    assert isinstance(events[-1].payload, FailurePayload)
    assert "does not exist" in events[-1].payload.detail


def test_worker_reports_rejected_silent_output_and_completes_with_no_stems(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "song.wav"
    sf.write(audio, np.zeros((1_000, 2), dtype=np.float32), 1_000, subtype="FLOAT")
    events: list[WorkerEvent] = []
    request = SeparationRequest(audio, tmp_path / "out", tmp_path / "models")

    exit_code = run_job(request, SilentBackend, events.append, lambda value: value)

    assert exit_code == 0
    assert WorkerEventKind.STEM_REJECTED in [event.kind for event in events]
    completed = events[-1]
    assert completed.kind is WorkerEventKind.COMPLETED
    assert completed.message == "No useful stems were produced."
    assert isinstance(completed.payload, CompletedPayload)
    assert not completed.payload.result.files
    assert completed.payload.result.manifest_path is not None
    assert completed.payload.result.manifest_path.is_file()
