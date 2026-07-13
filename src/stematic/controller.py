from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import Property, QProcess, QStandardPaths, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog

from stematic.domain import MODELS, SUPPORTED_INPUT_EXTENSIONS, StemKind, StemResult
from stematic.protocol import (
    EVENT_PREFIX,
    AcceptedStemPayload,
    CompletedPayload,
    FailurePayload,
    ProtocolError,
    RejectedStemPayload,
    WarningPayload,
    WorkerEvent,
    WorkerEventKind,
)


class AppController(QProcess):
    viewChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._models = MODELS
        self._model_index = 0
        self._input_path = ""
        self._output_folder = str(Path.home() / "Music" / "Stematic")
        self._status = "Waiting for audio"
        self._detail = "Select or drop a supported audio file."
        self._progress = 0.0
        self._indeterminate = False
        self._busy = False
        self._cancel_requested = False
        self._protocol_failed = False
        self._result_files: list[str] = []
        self._result_stems: list[dict[str, object]] = []
        self._manifest_path = ""
        self._stdout_buffer = ""
        self._stderr_buffer = ""

        self.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.readyReadStandardOutput.connect(self._read_stdout)
        self.readyReadStandardError.connect(self._read_stderr)
        self.finished.connect(self._process_finished)
        self.errorOccurred.connect(self._process_error)

    @Property(str, notify=viewChanged)
    def inputPath(self) -> str:
        return self._input_path

    @Property(str, notify=viewChanged)
    def inputName(self) -> str:
        return Path(self._input_path).name if self._input_path else "Drop a song here"

    @Property(str, notify=viewChanged)
    def outputFolder(self) -> str:
        return self._output_folder

    @Property(str, notify=viewChanged)
    def status(self) -> str:
        return self._status

    @Property(str, notify=viewChanged)
    def detail(self) -> str:
        return self._detail

    @Property(float, notify=viewChanged)
    def progress(self) -> float:
        return self._progress

    @Property(bool, notify=viewChanged)
    def indeterminate(self) -> bool:
        return self._indeterminate

    @Property(bool, notify=viewChanged)
    def busy(self) -> bool:
        return self._busy

    @Property(bool, notify=viewChanged)
    def canStart(self) -> bool:
        return bool(self._input_path and self._output_folder and not self._busy)

    @Property("QStringList", notify=viewChanged)
    def resultFiles(self) -> list[str]:
        return self._result_files

    @Property("QVariantList", notify=viewChanged)
    def resultStems(self) -> list[dict[str, object]]:
        return self._result_stems

    @Property(str, notify=viewChanged)
    def manifestPath(self) -> str:
        return self._manifest_path

    @Property("QStringList", notify=viewChanged)
    def modelLabels(self) -> list[str]:
        return [model.label for model in self._models]

    @Property("QStringList", notify=viewChanged)
    def modelDescriptions(self) -> list[str]:
        return [model.description for model in self._models]

    @Property(int, notify=viewChanged)
    def modelIndex(self) -> int:
        return self._model_index

    @Property(str, notify=viewChanged)
    def currentModelSummary(self) -> str:
        return self._models[self._model_index].description

    @Slot(int)
    def setModelIndex(self, index: int) -> None:
        if self._busy or not (0 <= index < len(self._models)) or index == self._model_index:
            return
        self._model_index = index
        if self._input_path:
            self._detail = self._ready_detail()
        self.viewChanged.emit()

    def _ready_detail(self) -> str:
        model = self._models[self._model_index]
        return f"{model.description} • WAV"

    @Slot()
    def chooseAudio(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            None,
            "Choose a song",
            str(Path.home() / "Music"),
            "Audio files (*.wav *.mp3 *.flac *.m4a *.aac *.ogg *.opus *.wma *.aiff)",
        )
        if selected:
            self._set_input(Path(selected))

    @Slot()
    def chooseOutputFolder(self) -> None:
        selected = QFileDialog.getExistingDirectory(None, "Choose output folder", self._output_folder)
        if selected:
            self._output_folder = selected
            self.viewChanged.emit()

    @Slot("QVariant")
    def setDroppedFile(self, value: object) -> None:
        url = value if isinstance(value, QUrl) else QUrl(str(value))
        path = Path(url.toLocalFile() if url.isLocalFile() else str(value))
        self._set_input(path)

    def _set_input(self, path: Path) -> None:
        if not path.is_file():
            self._status = "That file could not be found"
            self._detail = str(path)
        elif path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
            self._status = "That audio type is not supported yet"
            self._detail = "Try WAV, MP3, FLAC, M4A, AAC, OGG, OPUS, WMA, or AIFF."
        else:
            self._input_path = str(path.resolve())
            self._status = "Ready to separate"
            self._detail = self._ready_detail()
            self._result_files = []
            self._result_stems = []
            self._manifest_path = ""
            self._progress = 0.0
        self.viewChanged.emit()

    @Slot()
    def startSeparation(self) -> None:
        if not self.canStart:
            return
        output = Path(self._output_folder)
        output.mkdir(parents=True, exist_ok=True)
        app_data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        model_dir = Path(app_data) / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        model = self._models[self._model_index]
        self._busy = True
        self._cancel_requested = False
        self._protocol_failed = False
        self._result_files = []
        self._result_stems = []
        self._manifest_path = ""
        self._progress = 0.01
        self._indeterminate = False
        self._status = "Starting…"
        self._detail = model.download_note
        self._stdout_buffer = ""
        self._stderr_buffer = ""
        self.viewChanged.emit()

        arguments = [
            "-m",
            "stematic.worker",
            "--input",
            self._input_path,
            "--output",
            self._output_folder,
            "--model-dir",
            str(model_dir),
            "--model",
            model.model_id,
        ]
        self.start(sys.executable, arguments)

    @Slot()
    def cancel(self) -> None:
        if not self._busy:
            return
        self._cancel_requested = True
        self._status = "Cancelling…"
        self._detail = "Stopping the worker safely."
        self.viewChanged.emit()
        self.terminate()
        QTimer.singleShot(2500, self._kill_if_running)

    def _kill_if_running(self) -> None:
        if self.state() != QProcess.ProcessState.NotRunning:
            self.kill()

    @Slot()
    def openOutputFolder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(self._output_folder))

    def _read_stdout(self) -> None:
        self._stdout_buffer += bytes(self.readAllStandardOutput()).decode("utf-8", errors="replace")
        lines = self._stdout_buffer.splitlines(keepends=True)
        self._stdout_buffer = ""
        for line in lines:
            if not line.endswith(("\n", "\r")):
                self._stdout_buffer = line
                continue
            self._handle_worker_line(line.strip())

    def _read_stderr(self) -> None:
        self._stderr_buffer += bytes(self.readAllStandardError()).decode("utf-8", errors="replace")
        self._stderr_buffer = self._stderr_buffer[-12000:]

    def _handle_worker_line(self, line: str) -> None:
        if not line.startswith(EVENT_PREFIX) or self._protocol_failed:
            return
        try:
            raw_event = json.loads(line[len(EVENT_PREFIX) :])
            event = WorkerEvent.from_dict(raw_event)
        except (json.JSONDecodeError, ProtocolError) as exc:
            self._handle_protocol_error(str(exc))
            return
        self._status = event.message
        progress = event.progress
        self._indeterminate = progress is None and event.kind is WorkerEventKind.PROGRESS
        if progress is not None:
            self._progress = max(0.0, min(1.0, float(progress)))
        if event.kind is WorkerEventKind.STEM_ACCEPTED:
            payload = event.payload
            assert isinstance(payload, AcceptedStemPayload)
            path = str(payload.stem.path)
            if path not in self._result_files:
                self._result_files.append(path)
                self._result_stems.append(_stem_view(payload.stem))
        elif event.kind is WorkerEventKind.COMPLETED:
            payload = event.payload
            assert isinstance(payload, CompletedPayload)
            self._result_files = [str(item.path) for item in payload.result.files]
            self._result_stems = [_stem_view(item) for item in payload.result.files]
            self._manifest_path = (
                str(payload.result.manifest_path)
                if payload.result.manifest_path is not None
                else ""
            )
            if self._result_files:
                self._detail = f"Saved {len(self._result_files)} WAV files to {self._output_folder}"
            else:
                self._detail = "The generated outputs did not contain enough usable audio."
        elif event.kind is WorkerEventKind.STEM_REJECTED:
            payload = event.payload
            assert isinstance(payload, RejectedStemPayload)
            self._detail = payload.reason
        elif event.kind is WorkerEventKind.WARNING:
            payload = event.payload
            assert isinstance(payload, WarningPayload)
            self._detail = payload.detail
        elif event.kind is WorkerEventKind.FAILURE:
            payload = event.payload
            assert isinstance(payload, FailurePayload)
            self._detail = payload.detail
        self.viewChanged.emit()
    def _handle_protocol_error(self, detail: str) -> None:
        self._protocol_failed = True
        self._indeterminate = False
        self._status = "Worker communication error"
        self._detail = f"The separation worker sent invalid data: {detail}"
        self.viewChanged.emit()
        if self.state() != QProcess.ProcessState.NotRunning:
            self.terminate()

    def _process_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        if self._stdout_buffer:
            self._handle_worker_line(self._stdout_buffer.strip())
            self._stdout_buffer = ""
        self._busy = False
        self._indeterminate = False
        if self._protocol_failed:
            self._progress = 0.0
        elif self._cancel_requested:
            self._status = "Cancelled"
            self._detail = "Your original audio was not changed."
            self._progress = 0.0
        elif exit_code != 0 and self._status not in {"Cancelled"}:
            if not self._status or self._status in {"Starting…", "Preparing your track…"}:
                self._status = "Separation failed"
            if self._stderr_buffer and self._detail.startswith("The first run"):
                self._detail = self._stderr_buffer.strip().splitlines()[-1]
        self.viewChanged.emit()

    def _process_error(self, _error: QProcess.ProcessError) -> None:
        if self._cancel_requested:
            return
        self._busy = False
        self._indeterminate = False
        self._status = "Could not start the separation worker"
        self._detail = self.errorString()
        self.viewChanged.emit()


def _stem_view(stem: StemResult) -> dict[str, object]:
    stem.validate()
    family = stem.source_family.replace("_", " ").title() if stem.source_family else "Unknown family"
    kind_label = {
        StemKind.NAMED: "Named stem",
        StemKind.GROUPED: "Grouped stem",
        StemKind.UNIDENTIFIED: "Unidentified",
    }[stem.kind]
    confidence = (
        f"{stem.name_confidence:.0%} naming confidence"
        if stem.name_confidence is not None
        else "Name not yet confirmed"
    )
    quality_parts: list[str] = []
    for label, value in (
        ("Overall", stem.quality.overall),
        ("Content", stem.quality.content),
        ("Isolation", stem.quality.isolation),
        ("Artifact check", stem.quality.artifact_free),
    ):
        if value is not None:
            quality_parts.append(f"{label} {value:.0%}")
    metrics = stem.content_metrics
    checks_passed = metrics is not None and metrics.is_valid
    return {
        "stemId": stem.stem_id,
        "displayName": stem.display_name,
        "sourceFamily": family,
        "kind": stem.kind.value,
        "kindLabel": kind_label,
        "confidenceText": confidence,
        "qualityState": "Checks passed" if checks_passed else "Not measured",
        "qualityText": " · ".join(quality_parts) if quality_parts else "No quality scores yet",
        "activityText": (
            f"{metrics.active_fraction:.0%} active"
            if metrics is not None and metrics.is_valid
            else "Activity not measured"
        ),
        "fileName": stem.path.name,
        "path": str(stem.path),
        "outputFormat": stem.output_format.upper(),
    }
