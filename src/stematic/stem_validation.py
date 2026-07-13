from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np
import soundfile as sf

from stematic.domain import (
    ActivityRange,
    AudioContentMetrics,
    QualityMetrics,
    SeparationResult,
    StemResult,
)


class RejectionCode(StrEnum):
    INVALID_AUDIO = "invalid_audio"
    TRUNCATED = "truncated"
    SILENT = "silent"
    NEARLY_EMPTY = "nearly_empty"
    CLIPPED = "clipped"


@dataclass(frozen=True, slots=True)
class ContentThresholds:
    frame_seconds: float = 0.1
    activity_threshold_dbfs: float = -50.0
    silence_peak_dbfs: float = -80.0
    nearly_empty_rms_dbfs: float = -55.0
    minimum_active_seconds: float = 0.25
    minimum_output_seconds: float = 0.5
    minimum_duration_ratio: float = 0.98
    duration_tolerance_seconds: float = 0.1
    clipping_amplitude: float = 0.999
    maximum_clipped_fraction: float = 0.01

    def validate(self) -> None:
        if self.frame_seconds <= 0:
            raise ValueError("Frame duration must be positive.")
        if self.minimum_active_seconds < 0 or self.minimum_output_seconds < 0:
            raise ValueError("Minimum durations cannot be negative.")
        if not 0 < self.minimum_duration_ratio <= 1:
            raise ValueError("Minimum duration ratio must be between zero and one.")
        if self.duration_tolerance_seconds < 0:
            raise ValueError("Duration tolerance cannot be negative.")
        if not 0 < self.clipping_amplitude <= 1:
            raise ValueError("Clipping amplitude must be between zero and one.")
        if not 0 <= self.maximum_clipped_fraction <= 1:
            raise ValueError("Maximum clipped fraction must be between zero and one.")


@dataclass(frozen=True, slots=True)
class RejectedStem:
    stem: StemResult
    codes: tuple[RejectionCode, ...]
    reasons: tuple[str, ...]
    quality: QualityMetrics
    content_metrics: AudioContentMetrics


@dataclass(frozen=True, slots=True)
class ValidatedSeparation:
    accepted: SeparationResult
    rejected: tuple[RejectedStem, ...]


@dataclass(frozen=True, slots=True)
class _MeasuredContent:
    metrics: AudioContentMetrics
    activity_ranges: tuple[ActivityRange, ...]


def validate_separation_result(
    result: SeparationResult,
    expected_audio_path: Path,
    *,
    thresholds: ContentThresholds = ContentThresholds(),
) -> ValidatedSeparation:
    thresholds.validate()
    expected_info = sf.info(expected_audio_path)
    expected_duration = expected_info.frames / expected_info.samplerate
    accepted: list[StemResult] = []
    rejected: list[RejectedStem] = []
    for stem in result.files:
        validation = validate_stem(stem, expected_duration, thresholds=thresholds)
        if isinstance(validation, StemResult):
            accepted.append(validation)
        else:
            rejected.append(validation)
    accepted_result = SeparationResult(tuple(accepted), result.model_id)
    accepted_result.validate()
    return ValidatedSeparation(accepted_result, tuple(rejected))


def validate_stem(
    stem: StemResult,
    expected_duration: float,
    *,
    thresholds: ContentThresholds = ContentThresholds(),
) -> StemResult | RejectedStem:
    thresholds.validate()
    measured = _measure_content(stem.path, thresholds)
    metrics = measured.metrics
    quality = _quality_from_metrics(metrics, thresholds)
    codes: list[RejectionCode] = []
    reasons: list[str] = []

    if not metrics.is_valid:
        codes.append(RejectionCode.INVALID_AUDIO)
        reasons.append(metrics.error or "The audio file is invalid.")
    else:
        minimum_expected_duration = max(
            thresholds.minimum_output_seconds,
            (expected_duration * thresholds.minimum_duration_ratio)
            - thresholds.duration_tolerance_seconds,
        )
        if metrics.duration_seconds < minimum_expected_duration:
            codes.append(RejectionCode.TRUNCATED)
            reasons.append(
                f"The stem is only {metrics.duration_seconds:.2f}s for a "
                f"{expected_duration:.2f}s source."
            )
        if metrics.peak_dbfs is None or metrics.peak_dbfs <= thresholds.silence_peak_dbfs:
            codes.append(RejectionCode.SILENT)
            reasons.append("The stem contains no meaningful signal.")
        elif (
            metrics.active_seconds < thresholds.minimum_active_seconds
            and (metrics.rms_dbfs is None or metrics.rms_dbfs <= thresholds.nearly_empty_rms_dbfs)
        ):
            codes.append(RejectionCode.NEARLY_EMPTY)
            reasons.append("The stem contains too little active audio to be useful.")
        if metrics.clipped_sample_fraction > thresholds.maximum_clipped_fraction:
            codes.append(RejectionCode.CLIPPED)
            reasons.append(
                f"The stem has {metrics.clipped_sample_fraction:.2%} clipped samples."
            )

    if codes:
        return RejectedStem(stem, tuple(codes), tuple(reasons), quality, metrics)
    return replace(
        stem,
        quality=replace(
            stem.quality,
            content=quality.content,
            artifact_free=quality.artifact_free,
        ),
        content_metrics=metrics,
        activity_ranges=measured.activity_ranges,
    )


def _measure_content(path: Path, thresholds: ContentThresholds) -> _MeasuredContent:
    try:
        with sf.SoundFile(path) as audio:
            sample_rate = audio.samplerate
            channels = audio.channels
            sample_count = audio.frames
            sample_format = audio.subtype
            if sample_rate <= 0 or channels <= 0 or sample_count <= 0:
                raise RuntimeError("The audio stream has no usable samples.")
            frame_size = max(1, round(thresholds.frame_seconds * sample_rate))
            sum_squares = 0.0
            scalar_sample_count = 0
            peak = 0.0
            clipped_samples = 0
            has_non_finite = False
            active_frames: list[bool] = []
            activity_level = 10 ** (thresholds.activity_threshold_dbfs / 20)
            for block in audio.blocks(
                blocksize=frame_size,
                dtype="float32",
                always_2d=True,
            ):
                finite = np.isfinite(block)
                if not bool(finite.all()):
                    has_non_finite = True
                    block = np.where(finite, block, 0.0)
                block64 = block.astype(np.float64, copy=False)
                block_sum_squares = float(np.sum(block64 * block64))
                sum_squares += block_sum_squares
                scalar_sample_count += block.size
                peak = max(peak, float(np.max(np.abs(block))))
                clipped_samples += int(np.count_nonzero(np.abs(block) >= thresholds.clipping_amplitude))
                frame_rms = math.sqrt(block_sum_squares / block.size)
                active_frames.append(frame_rms >= activity_level)
    except (OSError, RuntimeError, ValueError) as exc:
        return _MeasuredContent(_invalid_metrics(str(exc)), ())

    duration = sample_count / sample_rate
    rms = math.sqrt(sum_squares / scalar_sample_count) if scalar_sample_count else 0.0
    ranges = _activity_ranges(active_frames, frame_size, sample_count, sample_rate)
    active_seconds = sum(item.end_seconds - item.start_seconds for item in ranges)
    metrics = AudioContentMetrics(
        sample_count=sample_count,
        sample_rate=sample_rate,
        channels=channels,
        duration_seconds=duration,
        rms_dbfs=_to_dbfs(rms),
        peak_dbfs=_to_dbfs(peak),
        active_seconds=active_seconds,
        active_fraction=min(active_seconds / duration, 1.0),
        clipped_sample_fraction=(clipped_samples / scalar_sample_count),
        sample_format=sample_format,
        is_valid=not has_non_finite,
        error="The audio contains non-finite samples." if has_non_finite else None,
    )
    metrics.validate()
    return _MeasuredContent(metrics, ranges)


def _activity_ranges(
    active_frames: list[bool],
    frame_size: int,
    sample_count: int,
    sample_rate: int,
) -> tuple[ActivityRange, ...]:
    ranges: list[ActivityRange] = []
    start_frame: int | None = None
    for index, active in enumerate((*active_frames, False)):
        if active and start_frame is None:
            start_frame = index
        elif not active and start_frame is not None:
            start_sample = start_frame * frame_size
            end_sample = min(index * frame_size, sample_count)
            ranges.append(ActivityRange(start_sample / sample_rate, end_sample / sample_rate))
            start_frame = None
    return tuple(ranges)


def _quality_from_metrics(
    metrics: AudioContentMetrics,
    thresholds: ContentThresholds,
) -> QualityMetrics:
    if not metrics.is_valid or metrics.peak_dbfs is None or metrics.rms_dbfs is None:
        return QualityMetrics(content=0.0, artifact_free=0.0)
    level_span = -25.0 - thresholds.silence_peak_dbfs
    level_score = _clamp((metrics.rms_dbfs - thresholds.silence_peak_dbfs) / level_span)
    activity_score = _clamp(metrics.active_seconds / max(thresholds.minimum_active_seconds, 1e-9))
    content_score = _clamp(level_score * (0.5 + (0.5 * activity_score)))
    artifact_score = 1.0 - _clamp(
        metrics.clipped_sample_fraction / max(thresholds.maximum_clipped_fraction, 1e-9)
    )
    return QualityMetrics(content=content_score, artifact_free=artifact_score)


def _invalid_metrics(error: str) -> AudioContentMetrics:
    return AudioContentMetrics(
        sample_count=0,
        sample_rate=0,
        channels=0,
        duration_seconds=0.0,
        rms_dbfs=None,
        peak_dbfs=None,
        active_seconds=0.0,
        active_fraction=0.0,
        clipped_sample_fraction=0.0,
        sample_format="unknown",
        is_valid=False,
        error=error or "The audio file could not be read.",
    )


def _to_dbfs(value: float) -> float | None:
    return None if value <= 0 else 20 * math.log10(value)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
