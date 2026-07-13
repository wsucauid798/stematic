from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from stematic.domain import ActivityRange, SUPPORTED_INPUT_EXTENSIONS


PREPARATION_VERSION = 1
PREPARED_SAMPLE_RATE = 44_100
PREPARED_CHANNELS = 2


@dataclass(frozen=True, slots=True)
class AudioStreamInfo:
    duration_seconds: float
    sample_rate: int
    channels: int
    sample_count: int
    codec: str
    container: str
    bit_rate_kbps: int | None = None

    def validate(self) -> None:
        if not math.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("Audio duration must be a finite positive value.")
        if self.sample_rate <= 0:
            raise ValueError("Audio sample rate must be positive.")
        if self.channels <= 0:
            raise ValueError("Audio channel count must be positive.")
        if self.sample_count <= 0:
            raise ValueError("Audio sample count must be positive.")
        if not self.codec.strip() or not self.container.strip():
            raise ValueError("Audio codec and container cannot be empty.")
        if self.bit_rate_kbps is not None and self.bit_rate_kbps <= 0:
            raise ValueError("Audio bit rate must be positive when provided.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "duration_seconds": self.duration_seconds,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_count": self.sample_count,
            "codec": self.codec,
            "container": self.container,
            "bit_rate_kbps": self.bit_rate_kbps,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AudioStreamInfo:
        result = cls(
            duration_seconds=float(value["duration_seconds"]),
            sample_rate=int(value["sample_rate"]),
            channels=int(value["channels"]),
            sample_count=int(value["sample_count"]),
            codec=str(value["codec"]),
            container=str(value["container"]),
            bit_rate_kbps=(
                int(value["bit_rate_kbps"])
                if value.get("bit_rate_kbps") is not None
                else None
            ),
        )
        result.validate()
        return result


@dataclass(frozen=True, slots=True)
class PreparedAudio:
    source_path: Path
    prepared_path: Path
    content_hash: str
    cache_key: str
    source_stream: AudioStreamInfo
    prepared_stream: AudioStreamInfo
    cache_hit: bool

    def load_waveform(self, *, mono: bool = False) -> np.ndarray:
        waveform, sample_rate = sf.read(
            self.prepared_path,
            dtype="float32",
            always_2d=True,
        )
        if sample_rate != self.prepared_stream.sample_rate:
            raise RuntimeError("Prepared audio sample rate no longer matches its metadata.")
        if waveform.shape != (
            self.prepared_stream.sample_count,
            self.prepared_stream.channels,
        ):
            raise RuntimeError("Prepared audio shape no longer matches its metadata.")
        if mono:
            return waveform.mean(axis=1, dtype=np.float32)
        return waveform

    def seconds_for_sample(self, sample_index: int) -> float:
        if not 0 <= sample_index <= self.prepared_stream.sample_count:
            raise IndexError("Sample index is outside the prepared audio timeline.")
        return sample_index / self.prepared_stream.sample_rate

    def frame_range(
        self,
        frame_index: int,
        frame_size: int,
        *,
        hop_size: int | None = None,
    ) -> ActivityRange:
        if frame_index < 0:
            raise ValueError("Frame index cannot be negative.")
        if frame_size <= 0:
            raise ValueError("Frame size must be positive.")
        hop_size = frame_size if hop_size is None else hop_size
        if hop_size <= 0:
            raise ValueError("Hop size must be positive.")
        start_sample = frame_index * hop_size
        if start_sample >= self.prepared_stream.sample_count:
            raise IndexError("Frame starts outside the prepared audio timeline.")
        end_sample = min(start_sample + frame_size, self.prepared_stream.sample_count)
        return ActivityRange(
            self.seconds_for_sample(start_sample),
            self.seconds_for_sample(end_sample),
        )


def prepare_audio(
    source_path: Path,
    cache_dir: Path,
    *,
    ffmpeg_path: Path | None = None,
) -> PreparedAudio:
    source_path = source_path.resolve()
    if not source_path.is_file():
        raise ValueError(f"Audio file does not exist: {source_path}")
    if source_path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f"Unsupported audio type: {source_path.suffix or 'unknown'}")

    content_hash = _sha256_file(source_path)
    cache_key = hashlib.sha256(
        f"{PREPARATION_VERSION}\0{content_hash}\0{source_path.name}".encode("utf-8")
    ).hexdigest()[:24]
    entry_dir = cache_dir.resolve() / cache_key
    entry_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = entry_dir / f"{source_path.stem}.wav"
    metadata_path = entry_dir / "metadata.json"

    cached = _read_cached_audio(
        source_path,
        prepared_path,
        metadata_path,
        content_hash,
        cache_key,
    )
    if cached is not None:
        return cached

    ffmpeg_path = (ffmpeg_path or resolve_ffmpeg()).resolve()
    temporary_path = entry_dir / f"{source_path.stem}.part.wav"
    temporary_path.unlink(missing_ok=True)
    command = [
        str(ffmpeg_path),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ar",
        str(PREPARED_SAMPLE_RATE),
        "-ac",
        str(PREPARED_CHANNELS),
        "-c:a",
        "pcm_f32le",
        str(temporary_path),
    ]
    process = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if process.returncode != 0 or not temporary_path.is_file():
        temporary_path.unlink(missing_ok=True)
        detail = "\n".join(process.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"FFmpeg could not prepare the audio file.\n{detail}")

    prepared_stream = _inspect_prepared_audio(temporary_path)
    source_stream = _parse_source_stream(process.stderr, prepared_stream)
    os.replace(temporary_path, prepared_path)
    _write_metadata(
        metadata_path,
        content_hash=content_hash,
        cache_key=cache_key,
        source_stream=source_stream,
        prepared_stream=prepared_stream,
    )
    return PreparedAudio(
        source_path=source_path,
        prepared_path=prepared_path,
        content_hash=content_hash,
        cache_key=cache_key,
        source_stream=source_stream,
        prepared_stream=prepared_stream,
        cache_hit=False,
    )


def resolve_ffmpeg() -> Path:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "The bundled FFmpeg runtime is not installed. Run scripts\\setup.ps1."
        ) from exc
    path = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    if not path.is_file():
        raise RuntimeError(f"The bundled FFmpeg executable is missing: {path}")
    return path


def _read_cached_audio(
    source_path: Path,
    prepared_path: Path,
    metadata_path: Path,
    content_hash: str,
    cache_key: str,
) -> PreparedAudio | None:
    if not prepared_path.is_file() or not metadata_path.is_file():
        return None
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        if data.get("preparation_version") != PREPARATION_VERSION:
            return None
        if data.get("content_hash") != content_hash or data.get("cache_key") != cache_key:
            return None
        source_stream = AudioStreamInfo.from_dict(data["source_stream"])
        prepared_stream = AudioStreamInfo.from_dict(data["prepared_stream"])
        actual_stream = _inspect_prepared_audio(prepared_path)
        if actual_stream != prepared_stream:
            return None
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, RuntimeError):
        return None
    return PreparedAudio(
        source_path=source_path,
        prepared_path=prepared_path,
        content_hash=content_hash,
        cache_key=cache_key,
        source_stream=source_stream,
        prepared_stream=prepared_stream,
        cache_hit=True,
    )


def _inspect_prepared_audio(path: Path) -> AudioStreamInfo:
    info = sf.info(path)
    result = AudioStreamInfo(
        duration_seconds=info.frames / info.samplerate,
        sample_rate=info.samplerate,
        channels=info.channels,
        sample_count=info.frames,
        codec="pcm_f32le",
        container="wav",
    )
    result.validate()
    if result.sample_rate != PREPARED_SAMPLE_RATE or result.channels != PREPARED_CHANNELS:
        raise RuntimeError("Prepared audio does not match the canonical stream format.")
    if info.subtype != "FLOAT":
        raise RuntimeError("Prepared audio is not 32-bit floating-point PCM.")
    return result


def _parse_source_stream(stderr: str, fallback: AudioStreamInfo) -> AudioStreamInfo:
    input_section = stderr.split("Output #0", 1)[0]
    duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", input_section)
    audio_match = re.search(
        r"Audio:\s*([^,\s]+).*?(\d+)\s+Hz,\s*([^,\r\n]+)",
        input_section,
        flags=re.IGNORECASE,
    )
    container_match = re.search(r"Input #0,\s*([^,]+)", input_section)
    bitrate_match = re.search(r"bitrate:\s*(\d+)\s*kb/s", input_section, re.IGNORECASE)

    duration = fallback.duration_seconds
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        duration = (int(hours) * 3600) + (int(minutes) * 60) + float(seconds)
    sample_rate = int(audio_match.group(2)) if audio_match else fallback.sample_rate
    channels = _parse_channel_count(audio_match.group(3)) if audio_match else fallback.channels
    codec = audio_match.group(1) if audio_match else "unknown"
    container = container_match.group(1).strip() if container_match else "unknown"
    result = AudioStreamInfo(
        duration_seconds=duration,
        sample_rate=sample_rate,
        channels=channels or fallback.channels,
        sample_count=max(1, round(duration * sample_rate)),
        codec=codec,
        container=container,
        bit_rate_kbps=int(bitrate_match.group(1)) if bitrate_match else None,
    )
    result.validate()
    return result


def _parse_channel_count(value: str) -> int | None:
    value = value.strip().lower()
    if value == "mono":
        return 1
    if value == "stereo":
        return 2
    channel_match = re.search(r"(\d+)\s+channels?", value)
    if channel_match:
        return int(channel_match.group(1))
    surround_match = re.match(r"(\d+)\.(\d+)", value)
    if surround_match:
        return int(surround_match.group(1)) + int(surround_match.group(2))
    return None


def _write_metadata(
    path: Path,
    *,
    content_hash: str,
    cache_key: str,
    source_stream: AudioStreamInfo,
    prepared_stream: AudioStreamInfo,
) -> None:
    data = {
        "preparation_version": PREPARATION_VERSION,
        "content_hash": content_hash,
        "cache_key": cache_key,
        "source_stream": source_stream.to_dict(),
        "prepared_stream": prepared_stream.to_dict(),
    }
    temporary_path = path.with_suffix(".part.json")
    temporary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary_path, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
