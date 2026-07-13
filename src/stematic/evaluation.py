from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import soundfile as sf

from stematic.audio_preparation import prepare_audio
from stematic.backends.audio_separator_backend import AudioSeparatorBackend
from stematic.backends.base import SeparatorBackend
from stematic.domain import DEFAULT_MODEL_ID, SeparationRequest, StemResult
from stematic.manifest import load_result_manifest, write_result_manifest
from stematic.stem_validation import validate_separation_result


COLLECTION_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
REPORT_FILENAME = "evaluation-report.v1.json"
_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

BackendFactory = Callable[[], SeparatorBackend]
ProgressSink = Callable[[str, float | None, str], None]


@dataclass(frozen=True, slots=True)
class ReferenceStem:
    label: str
    relative_path: Path

    def validate(self) -> None:
        if not self.label.strip():
            raise ValueError("Reference stem label cannot be empty.")
        _validate_relative_path(self.relative_path, "Reference stem")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    relative_source_path: Path
    traits: tuple[str, ...]
    references: tuple[ReferenceStem, ...] = ()

    def validate(self) -> None:
        if not _CASE_ID.fullmatch(self.case_id):
            raise ValueError(f"Invalid evaluation case ID: {self.case_id}")
        _validate_relative_path(self.relative_source_path, "Evaluation source")
        if not self.traits or any(not trait.strip() for trait in self.traits):
            raise ValueError(f"Evaluation case {self.case_id} requires non-empty traits.")
        labels: set[str] = set()
        for reference in self.references:
            reference.validate()
            key = reference.label.casefold()
            if key in labels:
                raise ValueError(f"Duplicate reference label in {self.case_id}: {reference.label}")
            labels.add(key)


@dataclass(frozen=True, slots=True)
class EvaluationCollection:
    collection_id: str
    description: str
    cases: tuple[EvaluationCase, ...]
    base_dir: Path

    def validate(self) -> None:
        if not self.collection_id.strip() or not self.description.strip():
            raise ValueError("Evaluation collection ID and description are required.")
        if not self.cases:
            raise ValueError("Evaluation collection must contain at least one case.")
        case_ids: set[str] = set()
        for case in self.cases:
            case.validate()
            if case.case_id in case_ids:
                raise ValueError(f"Duplicate evaluation case ID: {case.case_id}")
            case_ids.add(case.case_id)

    def source_path(self, case: EvaluationCase) -> Path:
        return _resolve_collection_path(self.base_dir, case.relative_source_path)

    def reference_path(self, reference: ReferenceStem) -> Path:
        return _resolve_collection_path(self.base_dir, reference.relative_path)


def load_evaluation_collection(path: Path) -> EvaluationCollection:
    path = path.resolve()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Evaluation collection must contain a JSON object.")
        schema_version = int(value["schema_version"])
        if schema_version != COLLECTION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported evaluation collection schema {schema_version}; "
                f"expected {COLLECTION_SCHEMA_VERSION}."
            )
        raw_cases = value["cases"]
        if not isinstance(raw_cases, list):
            raise ValueError("Evaluation cases must be an array.")
        cases: list[EvaluationCase] = []
        for raw_case in raw_cases:
            if not isinstance(raw_case, dict):
                raise ValueError("Each evaluation case must be an object.")
            raw_references = raw_case.get("references", [])
            if not isinstance(raw_references, list):
                raise ValueError("Evaluation references must be an array.")
            cases.append(
                EvaluationCase(
                    case_id=str(raw_case["case_id"]),
                    relative_source_path=Path(str(raw_case["source"])),
                    traits=tuple(str(item) for item in raw_case["traits"]),
                    references=tuple(
                        ReferenceStem(str(item["label"]), Path(str(item["path"])))
                        for item in raw_references
                    ),
                )
            )
        collection = EvaluationCollection(
            collection_id=str(value["collection_id"]),
            description=str(value["description"]),
            cases=tuple(cases),
            base_dir=path.parent,
        )
        collection.validate()
        return collection
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid evaluation collection: {exc}") from exc


def run_evaluation_collection(
    collection_path: Path,
    output_dir: Path,
    model_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    selected_case_ids: Sequence[str] = (),
    backend_factory: BackendFactory = AudioSeparatorBackend,
    progress_sink: ProgressSink | None = None,
) -> tuple[dict[str, Any], Path]:
    collection = load_evaluation_collection(collection_path)
    selected = _select_cases(collection, selected_case_ids)
    output_dir = output_dir.resolve()
    model_dir = model_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    started_at = datetime.now(UTC)
    case_reports: list[dict[str, Any]] = []

    for case in selected:
        started = time.perf_counter()
        try:
            report = _run_evaluation_case(
                collection,
                case,
                output_dir,
                model_dir,
                model_id,
                backend_factory,
                progress_sink,
            )
        except Exception as exc:
            report = {
                "case_id": case.case_id,
                "status": "failed",
                "traits": list(case.traits),
                "source": case.relative_source_path.as_posix(),
                "elapsed_seconds": time.perf_counter() - started,
                "failure": {"type": type(exc).__name__, "message": str(exc) or repr(exc)},
            }
        else:
            report["elapsed_seconds"] = time.perf_counter() - started
        case_reports.append(report)

    finished_at = datetime.now(UTC)
    completed = sum(item["status"] == "completed" for item in case_reports)
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run_id": run_id,
        "collection_id": collection.collection_id,
        "started_at": _iso_utc(started_at),
        "finished_at": _iso_utc(finished_at),
        "model_id": model_id,
        "cases": case_reports,
        "summary": {
            "total": len(case_reports),
            "completed": completed,
            "failed": len(case_reports) - completed,
            "elapsed_seconds": (finished_at - started_at).total_seconds(),
        },
    }
    report_path = output_dir / REPORT_FILENAME
    write_evaluation_report(report_path, report)
    return report, report_path


def _run_evaluation_case(
    collection: EvaluationCollection,
    case: EvaluationCase,
    output_dir: Path,
    model_dir: Path,
    model_id: str,
    backend_factory: BackendFactory,
    progress_sink: ProgressSink | None,
) -> dict[str, Any]:
    source_path = collection.source_path(case)
    if not source_path.is_file():
        raise FileNotFoundError(f"Evaluation source does not exist: {source_path}")
    case_output_dir = output_dir / case.case_id
    case_output_dir.mkdir(parents=True, exist_ok=True)
    _report_progress(progress_sink, case.case_id, 0.02, "Preparing audio")
    prepared = prepare_audio(source_path, model_dir.parent / "audio-cache")
    request = SeparationRequest(
        input_path=source_path,
        output_dir=case_output_dir,
        model_dir=model_dir,
        model_id=model_id,
        prepared_input_path=prepared.prepared_path,
    )
    backend = backend_factory()

    def progress(value: float | None, message: str) -> None:
        _report_progress(progress_sink, case.case_id, value, message)

    separated = backend.separate(request, progress)
    _report_progress(progress_sink, case.case_id, 0.96, "Validating stems")
    validated = validate_separation_result(separated, prepared.prepared_path)
    completed_result = write_result_manifest(
        request,
        backend.capabilities.backend_id,
        validated,
    )
    if completed_result.manifest_path is None:
        raise RuntimeError("Evaluation job did not produce a result manifest.")
    manifest = load_result_manifest(completed_result.manifest_path)
    reconstruction = measure_reconstruction(prepared.prepared_path, completed_result.files)
    references = _measure_references(
        collection,
        case,
        completed_result.files,
        model_dir.parent / "audio-cache",
    )
    _report_progress(progress_sink, case.case_id, 1.0, "Evaluation complete")
    return {
        "case_id": case.case_id,
        "status": "completed",
        "traits": list(case.traits),
        "source": case.relative_source_path.as_posix(),
        "source_sha256": manifest.source.sha256,
        "source_duration_seconds": manifest.settings.prepared_duration_seconds,
        "result_manifest": completed_result.manifest_path.relative_to(output_dir).as_posix(),
        "runtime": manifest.runtime.to_dict(),
        "accepted_stems": [_content_summary(item.stem) for item in manifest.accepted_stems],
        "rejected_stems": [
            {
                **_content_summary(item.stem.stem),
                "codes": list(item.codes),
                "reasons": list(item.reasons),
            }
            for item in manifest.rejected_stems
        ],
        "reconstruction": reconstruction,
        "reference_metrics": references,
        "failure": None,
    }


def measure_reconstruction(source_path: Path, stems: Sequence[StemResult]) -> dict[str, Any]:
    if not stems:
        return {
            "available": False,
            "reason": "No accepted stems were available for reconstruction.",
            "accepted_stem_count": 0,
        }
    statistics = _sum_comparison_statistics(source_path, [stem.path for stem in stems])
    return {
        "available": True,
        "reason": None,
        "accepted_stem_count": len(stems),
        **_statistics_metrics(statistics),
    }


def _measure_references(
    collection: EvaluationCollection,
    case: EvaluationCase,
    stems: Sequence[StemResult],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    by_name = {stem.display_name.casefold(): stem for stem in stems}
    results: list[dict[str, Any]] = []
    for reference in case.references:
        reference_path = collection.reference_path(reference)
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference stem does not exist: {reference_path}")
        stem = by_name.get(reference.label.casefold())
        if stem is None:
            results.append(
                {
                    "reference_label": reference.label,
                    "reference": reference.relative_path.as_posix(),
                    "matched_stem_id": None,
                    "status": "unmatched",
                }
            )
            continue
        prepared_reference = prepare_audio(reference_path, cache_dir)
        statistics = _sum_comparison_statistics(prepared_reference.prepared_path, [stem.path])
        results.append(
            {
                "reference_label": reference.label,
                "reference": reference.relative_path.as_posix(),
                "matched_stem_id": stem.stem_id,
                "status": "matched",
                **_statistics_metrics(statistics),
            }
        )
    return results


@dataclass(frozen=True, slots=True)
class _ComparisonStatistics:
    value_count: int
    source_energy: float
    reconstruction_energy: float
    cross_energy: float
    raw_error_energy: float
    source_sum: float
    reconstruction_sum: float


def _sum_comparison_statistics(
    source_path: Path,
    stem_paths: Sequence[Path],
) -> _ComparisonStatistics:
    with ExitStack() as stack:
        source = stack.enter_context(sf.SoundFile(source_path))
        stem_files = [stack.enter_context(sf.SoundFile(path)) for path in stem_paths]
        for stem_file, stem_path in zip(stem_files, stem_paths, strict=True):
            if stem_file.samplerate != source.samplerate or stem_file.channels != source.channels:
                raise ValueError(f"Audio stream does not match the evaluation source: {stem_path}")
        count = 0
        source_energy = reconstruction_energy = cross_energy = raw_error = 0.0
        source_sum = reconstruction_sum = 0.0
        while True:
            source_block = source.read(65_536, dtype="float64", always_2d=True)
            if not len(source_block):
                break
            reconstruction = np.zeros_like(source_block)
            for stem_file, stem_path in zip(stem_files, stem_paths, strict=True):
                stem_block = stem_file.read(len(source_block), dtype="float64", always_2d=True)
                if len(stem_block) != len(source_block):
                    raise ValueError(f"Stem duration does not match the evaluation source: {stem_path}")
                reconstruction += stem_block
            difference = source_block - reconstruction
            count += source_block.size
            source_energy += float(np.sum(source_block * source_block))
            reconstruction_energy += float(np.sum(reconstruction * reconstruction))
            cross_energy += float(np.sum(source_block * reconstruction))
            raw_error += float(np.sum(difference * difference))
            source_sum += float(np.sum(source_block))
            reconstruction_sum += float(np.sum(reconstruction))
        if any(len(stem_file.read(1, always_2d=True)) for stem_file in stem_files):
            raise ValueError("A stem is longer than the evaluation source.")
    if count == 0:
        raise ValueError("Cannot measure reconstruction for empty audio.")
    return _ComparisonStatistics(
        count,
        source_energy,
        reconstruction_energy,
        cross_energy,
        raw_error,
        source_sum,
        reconstruction_sum,
    )


def _statistics_metrics(statistics: _ComparisonStatistics) -> dict[str, Any]:
    gain = (
        statistics.cross_energy / statistics.reconstruction_energy
        if statistics.reconstruction_energy > 0
        else 0.0
    )
    aligned_error = max(
        statistics.source_energy
        - (2 * gain * statistics.cross_energy)
        + (gain * gain * statistics.reconstruction_energy),
        0.0,
    )
    centered_source = max(
        statistics.source_energy - statistics.source_sum**2 / statistics.value_count,
        0.0,
    )
    centered_reconstruction = max(
        statistics.reconstruction_energy
        - statistics.reconstruction_sum**2 / statistics.value_count,
        0.0,
    )
    centered_cross = (
        statistics.cross_energy
        - statistics.source_sum * statistics.reconstruction_sum / statistics.value_count
    )
    correlation_denominator = math.sqrt(centered_source * centered_reconstruction)
    return {
        "sample_value_count": statistics.value_count,
        "shared_gain": gain,
        "shared_gain_db": _amplitude_db(gain),
        "raw_snr_db": _ratio_db(statistics.source_energy, statistics.raw_error_energy),
        "scale_aligned_snr_db": _ratio_db(statistics.source_energy, aligned_error),
        "scale_aligned_error_dbfs": _power_db(aligned_error / statistics.value_count),
        "correlation": (
            max(-1.0, min(1.0, centered_cross / correlation_denominator))
            if correlation_denominator > 0
            else None
        ),
    }


def _content_summary(stem: StemResult) -> dict[str, Any]:
    metrics = stem.content_metrics
    return {
        "stem_id": stem.stem_id,
        "display_name": stem.display_name,
        "source_family": stem.source_family,
        "kind": stem.kind.value,
        "name_confidence": stem.name_confidence,
        "quality": stem.quality.to_dict(),
        "content_metrics": metrics.to_dict() if metrics is not None else None,
        "activity_range_count": len(stem.activity_ranges),
        "output_format": stem.output_format,
    }


def write_evaluation_report(path: Path, report: dict[str, Any]) -> None:
    validate_evaluation_report(report)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.json")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_evaluation_report(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid evaluation report: {exc}") from exc
    validate_evaluation_report(value)
    return value


def validate_evaluation_report(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("Evaluation report must contain a JSON object.")
    if value.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported evaluation report schema {value.get('schema_version')}; "
            f"expected {REPORT_SCHEMA_VERSION}."
        )
    cases = value.get("cases")
    summary = value.get("summary")
    if not isinstance(cases, list) or not isinstance(summary, dict):
        raise ValueError("Evaluation report cases and summary are required.")
    if any(item.get("status") not in {"completed", "failed"} for item in cases):
        raise ValueError("Evaluation report contains an invalid case status.")
    if summary.get("total") != len(cases):
        raise ValueError("Evaluation report summary does not match its cases.")


def _select_cases(
    collection: EvaluationCollection,
    selected_case_ids: Sequence[str],
) -> tuple[EvaluationCase, ...]:
    if not selected_case_ids:
        return collection.cases
    requested = set(selected_case_ids)
    known = {case.case_id for case in collection.cases}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"Unknown evaluation case ID: {', '.join(unknown)}")
    return tuple(case for case in collection.cases if case.case_id in requested)


def _resolve_collection_path(base_dir: Path, relative_path: Path) -> Path:
    _validate_relative_path(relative_path, "Evaluation asset")
    base = base_dir.resolve()
    resolved = (base / relative_path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Evaluation asset escapes the collection folder: {relative_path}")
    return resolved


def _validate_relative_path(path: Path, label: str) -> None:
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"{label} path must stay within the collection folder: {path}")


def _ratio_db(signal_energy: float, error_energy: float) -> float | None:
    if signal_energy <= 0 or error_energy <= 0:
        return None
    return 10 * math.log10(signal_energy / error_energy)


def _power_db(power: float) -> float | None:
    return 10 * math.log10(power) if power > 0 else None


def _amplitude_db(amplitude: float) -> float | None:
    return 20 * math.log10(abs(amplitude)) if amplitude else None


def _iso_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _report_progress(
    sink: ProgressSink | None,
    case_id: str,
    progress: float | None,
    message: str,
) -> None:
    if sink is not None:
        sink(case_id, progress, message)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Stematic evaluation collection")
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--case", action="append", default=[], dest="case_ids")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def print_progress(case_id: str, progress: float | None, message: str) -> None:
        percent = f" {progress:.0%}" if progress is not None else ""
        print(f"[{case_id}]{percent} {message}", flush=True)

    try:
        report, path = run_evaluation_collection(
            args.collection,
            args.output,
            args.model_dir,
            model_id=args.model,
            selected_case_ids=args.case_ids,
            progress_sink=print_progress,
        )
    except Exception as exc:
        print(f"Evaluation could not start: {exc}", file=sys.stderr)
        return 2
    print(f"Evaluation report: {path}")
    return 1 if report["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
