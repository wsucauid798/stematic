from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from stematic.audio_preparation import prepare_audio
from stematic.backends.audio_separator_backend import AudioSeparatorBackend
from stematic.backends.base import SeparatorBackend
from stematic.domain import DEFAULT_MODEL_ID, SeparationRequest, SeparationResult
from stematic.manifest import write_result_manifest
from stematic.protocol import EVENT_PREFIX, WorkerEvent
from stematic.stem_validation import ValidatedSeparation, validate_separation_result

EventSink = Callable[[WorkerEvent], None]
BackendFactory = Callable[[], SeparatorBackend]
RequestPreparer = Callable[[SeparationRequest], SeparationRequest]
ResultValidator = Callable[[SeparationResult, Path], ValidatedSeparation]
ManifestWriter = Callable[[SeparationRequest, str, ValidatedSeparation], SeparationResult]


def emit_json(event: WorkerEvent) -> None:
    print(f"{EVENT_PREFIX}{json.dumps(event.to_dict(), ensure_ascii=False)}", flush=True)


def run_job(
    request: SeparationRequest,
    backend_factory: BackendFactory = AudioSeparatorBackend,
    event_sink: EventSink = emit_json,
    request_preparer: RequestPreparer | None = None,
    result_validator: ResultValidator = validate_separation_result,
    manifest_writer: ManifestWriter = write_result_manifest,
) -> int:
    try:
        request.validate()
        event_sink(WorkerEvent.started(request.input_path.name, request.model_id))
        event_sink(
            WorkerEvent.reporting(
                "Preparing audio…",
                0.04,
                stage="audio_preparation",
            )
        )
        request = (request_preparer or _prepare_request_audio)(request)
        backend = backend_factory()

        def report(progress: float | None, message: str) -> None:
            event_sink(WorkerEvent.reporting(message, progress))

        result = backend.separate(request, report)
        event_sink(WorkerEvent.reporting("Validating the output stems…", 0.96, stage="validation"))
        validated = result_validator(result, request.processing_input_path)
        event_sink(WorkerEvent.reporting("Saving the result manifest…", 0.98, stage="manifest"))
        completed_result = manifest_writer(
            request,
            backend.capabilities.backend_id,
            validated,
        )
        for rejected in validated.rejected:
            event_sink(
                WorkerEvent.rejected(
                    rejected.stem.source_id,
                    " ".join(rejected.reasons),
                    rejected.quality,
                    rejected.content_metrics,
                )
            )
        for stem in completed_result.files:
            event_sink(WorkerEvent.accepted(stem))
        event_sink(WorkerEvent.completed(completed_result))
        return 0
    except Exception as exc:  # Worker boundary must turn every failure into protocol data.
        traceback.print_exc(file=sys.stderr)
        event_sink(WorkerEvent.failed(_friendly_error(exc)))
        return 1


def _prepare_request_audio(request: SeparationRequest) -> SeparationRequest:
    prepared = prepare_audio(
        request.input_path,
        request.model_dir.parent / "audio-cache",
    )
    return replace(request, prepared_input_path=prepared.prepared_path)


def _friendly_error(exc: Exception) -> str:
    text = str(exc).strip()
    if not text:
        return "Separation failed unexpectedly."
    lowered = text.lower()
    if "out of memory" in lowered:
        return "The model ran out of memory. Close other heavy apps and try a shorter track."
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stematic inference worker")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    request = SeparationRequest(
        input_path=args.input.resolve(),
        output_dir=args.output.resolve(),
        model_dir=args.model_dir.resolve(),
        model_id=args.model,
    )
    return run_job(request)


if __name__ == "__main__":
    raise SystemExit(main())
