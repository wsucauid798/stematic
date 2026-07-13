import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

pytest.importorskip("PySide6")

from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtWidgets import QApplication

from stematic.controller import AppController
from stematic.domain import (
    AudioContentMetrics,
    QualityMetrics,
    SeparationResult,
    StemKind,
    StemResult,
)
from stematic.main import _application_icon_path, _configure_application_branding
from stematic.protocol import EVENT_PREFIX, WorkerEvent


def test_main_qml_loads() -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("controller", controller)
    qml = Path(__file__).parents[1] / "src" / "stematic" / "qml" / "Main.qml"
    engine.load(str(qml))
    app.processEvents()
    assert engine.rootObjects()


def test_packaged_branding_configures_all_windows_icon_sizes() -> None:
    app = QApplication.instance() or QApplication([])
    icon_path = _application_icon_path()

    _configure_application_branding(app)

    assert icon_path.is_file()
    assert (icon_path.parent / "stematic.svg").is_file()
    assert (icon_path.parent / "stematic-1024.png").is_file()
    assert [(size.width(), size.height()) for size in app.windowIcon().availableSizes()] == [
        (16, 16),
        (24, 24),
        (32, 32),
        (48, 48),
        (64, 64),
        (128, 128),
        (256, 256),
    ]


def test_file_picker_path_runs_under_qapplication(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "stematic.controller.QFileDialog.getOpenFileName",
        lambda *_args, **_kwargs: (str(audio), "Audio files"),
    )
    controller = AppController()

    controller.chooseAudio()
    app.processEvents()

    assert controller.inputPath == str(audio.resolve())


def test_controller_consumes_variable_completed_results(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()
    result = SeparationResult(
        (
            StemResult(
                "one",
                "source:one",
                "Saxophone",
                tmp_path / "sax.wav",
                source_family="wind",
                kind=StemKind.NAMED,
                name_confidence=0.91,
                quality=QualityMetrics(content=0.88, isolation=0.72),
                content_metrics=AudioContentMetrics(
                    sample_count=44_100,
                    sample_rate=44_100,
                    channels=2,
                    duration_seconds=1.0,
                    rms_dbfs=-18.0,
                    peak_dbfs=-3.0,
                    active_seconds=0.8,
                    active_fraction=0.8,
                    clipped_sample_fraction=0.0,
                    sample_format="PCM_24",
                ),
            ),
            StemResult("two", "source:two", "Unidentified source", tmp_path / "other.wav"),
            StemResult("three", "source:three", "Hand percussion", tmp_path / "hand.wav"),
        ),
        "dynamic-test-model",
        job_id="test-job",
        manifest_path=tmp_path / "result.stematic.json",
    )
    line = EVENT_PREFIX + json.dumps(WorkerEvent.completed(result).to_dict())

    controller._handle_worker_line(line)
    app.processEvents()

    assert controller.resultFiles == [str(item.path) for item in result.files]
    assert len(controller.resultStems) == 3
    assert controller.resultStems[0]["displayName"] == "Saxophone"
    assert controller.resultStems[0]["sourceFamily"] == "Wind"
    assert controller.resultStems[0]["confidenceText"] == "91% naming confidence"
    assert controller.resultStems[0]["qualityState"] == "Checks passed"
    assert controller.resultStems[0]["activityText"] == "80% active"
    assert controller.resultStems[1]["kindLabel"] == "Named stem"
    assert controller.resultStems[1]["path"] == str(tmp_path / "other.wav")
    assert controller.manifestPath == str(result.manifest_path)
    assert controller.status == "Your stems are ready."


def test_qml_instantiates_a_row_for_each_dynamic_result(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()
    stems = tuple(
        StemResult(
            f"stem:{index}",
            f"source:{index}",
            f"Fixture {index}",
            tmp_path / f"fixture-{index}.wav",
            kind=(StemKind.NAMED, StemKind.GROUPED, StemKind.UNIDENTIFIED)[index],
        )
        for index in range(3)
    )
    controller._handle_worker_line(
        EVENT_PREFIX + json.dumps(WorkerEvent.completed(SeparationResult(stems, "fixture")).to_dict())
    )
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("controller", controller)
    qml = Path(__file__).parents[1] / "src" / "stematic" / "qml" / "Main.qml"
    engine.load(str(qml))
    app.processEvents()

    root = engine.rootObjects()[0]

    assert root.property("renderedResultCount") == 3


@pytest.mark.parametrize("count", [0, 1, 8])
def test_controller_result_view_handles_zero_one_or_many_stems(tmp_path, count: int) -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()
    stems = tuple(
        StemResult(
            f"stem:{index}",
            f"source:{index}",
            f"Source {index}",
            tmp_path / f"source-{index}.wav",
            kind=StemKind.UNIDENTIFIED if index % 2 else StemKind.GROUPED,
        )
        for index in range(count)
    )

    controller._handle_worker_line(
        EVENT_PREFIX + json.dumps(WorkerEvent.completed(SeparationResult(stems, "fixture")).to_dict())
    )
    app.processEvents()

    assert len(controller.resultStems) == count
    assert len(controller.resultFiles) == count


def test_controller_fails_safely_on_malformed_worker_event() -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()

    controller._handle_worker_line(EVENT_PREFIX + "{not valid json")
    app.processEvents()

    assert controller.status == "Worker communication error"
    assert "invalid data" in controller.detail


def test_controller_rejects_incompatible_protocol_version() -> None:
    app = QApplication.instance() or QApplication([])
    controller = AppController()
    event = WorkerEvent.reporting("Working", 0.5).to_dict()
    event["protocol_version"] = 999

    controller._handle_worker_line(EVENT_PREFIX + json.dumps(event))
    app.processEvents()

    assert controller.status == "Worker communication error"
    assert "Unsupported worker protocol version" in controller.detail
