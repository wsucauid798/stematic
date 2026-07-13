from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

from stematic.backends.base import BackendCapabilities, SeparatorBackend
from stematic.controller import AppController
from stematic.domain import SeparationRequest, SeparationResult, StemKind, StemResult
from stematic.manifest import load_result_manifest
from stematic.protocol import EVENT_PREFIX, CompletedPayload, WorkerEvent, WorkerEventKind
from stematic.worker import run_job


class MilestoneBackend(SeparatorBackend):
    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_id="milestone-fixture",
            supports_source_queries=True,
            variable_output_count=True,
            output_formats=("WAV",),
        )

    def separate(self, request: SeparationRequest, report_progress) -> SeparationResult:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        waveform, sample_rate = sf.read(
            request.processing_input_path,
            dtype="float32",
            always_2d=True,
        )
        count = len(waveform)
        saxophone = np.full_like(waveform, 0.06)
        percussion = np.zeros_like(waveform)
        percussion[count // 5 : count // 2] = 0.08
        percussion[3 * count // 4 : 9 * count // 10] = 0.05
        unidentified = np.full_like(waveform, 0.025)
        silent = np.zeros_like(waveform)
        paths = {
            "saxophone": request.output_dir / "source-a.wav",
            "percussion": request.output_dir / "source-b.wav",
            "unidentified": request.output_dir / "source-c.wav",
            "silent": request.output_dir / "source-empty.wav",
        }
        for name, audio in (
            ("saxophone", saxophone),
            ("percussion", percussion),
            ("unidentified", unidentified),
            ("silent", silent),
        ):
            sf.write(paths[name], audio, sample_rate, subtype="PCM_24")
        report_progress(0.9, "Separated four discovered candidates")
        return SeparationResult(
            (
                StemResult(
                    "fixture:saxophone",
                    "candidate:saxophone",
                    "Tenor saxophone",
                    paths["saxophone"],
                    source_family="wind",
                    kind=StemKind.NAMED,
                    name_confidence=0.89,
                ),
                StemResult(
                    "fixture:percussion",
                    "candidate:percussion",
                    "Hand percussion",
                    paths["percussion"],
                    source_family="percussion",
                    kind=StemKind.GROUPED,
                    name_confidence=0.76,
                ),
                StemResult(
                    "fixture:unknown",
                    "candidate:unknown",
                    "Unidentified source",
                    paths["unidentified"],
                    kind=StemKind.UNIDENTIFIED,
                ),
                StemResult(
                    "fixture:empty",
                    "candidate:empty",
                    "Empty candidate",
                    paths["silent"],
                    kind=StemKind.UNIDENTIFIED,
                ),
            ),
            request.model_id,
        )


def test_first_milestone_runs_through_worker_manifest_controller_and_qml(
    tmp_path: Path,
) -> None:
    app = QApplication.instance() or QApplication([])
    source = tmp_path / "dynamic-source.wav"
    sample_rate = 8_000
    seconds = 3
    time = np.arange(sample_rate * seconds, dtype=np.float32) / sample_rate
    mono = 0.15 * np.sin(2 * np.pi * 220 * time)
    sf.write(source, np.column_stack((mono, mono)), sample_rate, subtype="FLOAT")
    request = SeparationRequest(source, tmp_path / "outputs", tmp_path / "models")
    events: list[WorkerEvent] = []

    exit_code = run_job(request, MilestoneBackend, events.append)

    assert exit_code == 0
    assert WorkerEventKind.STEM_REJECTED in [event.kind for event in events]
    completed_event = events[-1]
    assert completed_event.kind is WorkerEventKind.COMPLETED
    assert isinstance(completed_event.payload, CompletedPayload)
    assert len(completed_event.payload.result.files) == 3

    controller = AppController()
    for event in events:
        controller._handle_worker_line(EVENT_PREFIX + json.dumps(event.to_dict()))
    app.processEvents()

    assert [item["displayName"] for item in controller.resultStems] == [
        "Tenor saxophone",
        "Hand percussion",
        "Unidentified source",
    ]
    assert [item["kindLabel"] for item in controller.resultStems] == [
        "Named stem",
        "Grouped stem",
        "Unidentified",
    ]
    assert all(item["qualityState"] == "Checks passed" for item in controller.resultStems)
    assert all(item["activityText"] != "Activity not measured" for item in controller.resultStems)
    assert all(Path(path).name != "source-empty.wav" for path in controller.resultFiles)

    manifest_path = Path(controller.manifestPath)
    manifest = load_result_manifest(manifest_path)
    assert manifest.runtime.backend_id == "milestone-fixture"
    assert manifest.settings.output_subtype == "PCM_24"
    assert len(manifest.accepted_stems) == 3
    assert len(manifest.rejected_stems) == 1
    assert manifest.rejected_stems[0].codes == ("silent",)
    assert {str(item.stem.path) for item in manifest.accepted_stems} == set(
        controller.resultFiles
    )

    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("controller", controller)
    qml = Path(__file__).parents[1] / "src" / "stematic" / "qml" / "Main.qml"
    engine.load(str(qml))
    app.processEvents()

    assert engine.rootObjects()
    assert engine.rootObjects()[0].property("renderedResultCount") == 3
