from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from stematic.audio_preparation import (
    PREPARED_CHANNELS,
    PREPARED_SAMPLE_RATE,
    prepare_audio,
    resolve_ffmpeg,
)


FORMATS = (
    (".aac", ("-c:a", "aac")),
    (".aiff", ("-c:a", "pcm_s16be")),
    (".flac", ("-c:a", "flac")),
    (".m4a", ("-c:a", "aac")),
    (".mp3", ("-c:a", "libmp3lame")),
    (".ogg", ("-c:a", "libvorbis")),
    (".opus", ("-c:a", "libopus")),
    (".wav", ("-c:a", "pcm_s16le")),
    (".wma", ("-c:a", "wmav2")),
)


def _generate_source(path: Path, codec_arguments: tuple[str, ...], frequency: int = 440) -> None:
    process = subprocess.run(
        [
            str(resolve_ffmpeg()),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={frequency}:duration=0.25:sample_rate=22050",
            "-ac",
            "1",
            *codec_arguments,
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if process.returncode != 0:
        raise RuntimeError(process.stderr)


@pytest.mark.parametrize(("extension", "codec_arguments"), FORMATS)
def test_supported_formats_share_one_canonical_preparation(
    tmp_path: Path,
    extension: str,
    codec_arguments: tuple[str, ...],
) -> None:
    source = tmp_path / f"source{extension}"
    _generate_source(source, codec_arguments)
    original_bytes = source.read_bytes()
    original_modified = source.stat().st_mtime_ns

    prepared = prepare_audio(source, tmp_path / "cache")
    cached = prepare_audio(source, tmp_path / "cache")

    assert prepared.cache_hit is False
    assert cached.cache_hit is True
    assert cached.prepared_path == prepared.prepared_path
    assert prepared.prepared_path.name == "source.wav"
    assert prepared.prepared_stream.sample_rate == PREPARED_SAMPLE_RATE
    assert prepared.prepared_stream.channels == PREPARED_CHANNELS
    expected_source_rate = 48_000 if extension == ".opus" else 22_050
    assert prepared.source_stream.sample_rate == expected_source_rate
    assert prepared.source_stream.channels == 1
    assert source.read_bytes() == original_bytes
    assert source.stat().st_mtime_ns == original_modified

    stereo = prepared.load_waveform()
    mono = prepared.load_waveform(mono=True)
    assert stereo.dtype == np.float32
    assert stereo.shape == (prepared.prepared_stream.sample_count, PREPARED_CHANNELS)
    assert mono.shape == (prepared.prepared_stream.sample_count,)


def test_frame_ranges_map_to_the_prepared_timeline(tmp_path: Path) -> None:
    source = tmp_path / "timeline.wav"
    _generate_source(source, ("-c:a", "pcm_s16le"))
    prepared = prepare_audio(source, tmp_path / "cache")

    first = prepared.frame_range(0, 4_410, hop_size=2_205)
    second = prepared.frame_range(1, 4_410, hop_size=2_205)

    assert first.start_seconds == 0
    assert first.end_seconds == pytest.approx(0.1)
    assert second.start_seconds == pytest.approx(0.05)
    assert second.end_seconds == pytest.approx(0.15)


def test_cache_key_changes_when_source_content_changes(tmp_path: Path) -> None:
    source = tmp_path / "changing.wav"
    _generate_source(source, ("-c:a", "pcm_s16le"), frequency=220)
    first = prepare_audio(source, tmp_path / "cache")
    _generate_source(source, ("-c:a", "pcm_s16le"), frequency=880)

    second = prepare_audio(source, tmp_path / "cache")

    assert second.cache_key != first.cache_key
    assert second.content_hash != first.content_hash
    assert second.prepared_path != first.prepared_path


def test_invalid_audio_does_not_promote_a_partial_cache_file(tmp_path: Path) -> None:
    source = tmp_path / "broken.mp3"
    source.write_bytes(b"not audio")
    cache = tmp_path / "cache"

    with pytest.raises(RuntimeError, match="FFmpeg could not prepare"):
        prepare_audio(source, cache)

    assert not list(cache.rglob("*.part.wav"))
