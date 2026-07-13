import os
import sys
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from stematic.backends.audio_separator_backend import (
    ModelDownload,
    _ensure_ffmpeg_available,
    _ensure_model_available,
    _enforce_wav_subtype,
    _normalise_output_file,
)
from stematic.domain import StemKind


def test_normalises_relative_vocal_output(tmp_path: Path) -> None:
    result = _normalise_output_file("song_(Vocals).wav", tmp_path)
    assert result.display_name == "Vocals"
    assert result.source_family == "voice"
    assert result.kind is StemKind.NAMED
    assert result.path == (tmp_path / "song_(Vocals).wav").resolve()


def test_normalises_instrumental_output(tmp_path: Path) -> None:
    result = _normalise_output_file(tmp_path / "song_(Instrumental).wav", tmp_path)
    assert result.display_name == "Instrumental"
    assert result.kind is StemKind.GROUPED


def test_no_vocal_output_is_instrumental(tmp_path: Path) -> None:
    result = _normalise_output_file(tmp_path / "song_(No_Vocals).wav", tmp_path)
    assert result.display_name == "Instrumental"


def test_unknown_output_remains_a_valid_unidentified_source(tmp_path: Path) -> None:
    result = _normalise_output_file(tmp_path / "song_(Layer).wav", tmp_path)
    assert result.display_name == "Unidentified source"
    assert result.kind is StemKind.UNIDENTIFIED
    assert result.name_confidence is None


def test_converts_float_wav_to_explicit_24_bit_pcm(tmp_path: Path) -> None:
    path = tmp_path / "stem.wav"
    waveform = np.linspace(-0.5, 0.5, 44_100 * 2, dtype=np.float32).reshape(-1, 2)
    sf.write(path, waveform, 44_100, subtype="FLOAT")
    float_size = path.stat().st_size

    _enforce_wav_subtype(path.name, tmp_path, "PCM_24")

    info = sf.info(path)
    assert info.format == "WAV"
    assert info.subtype == "PCM_24"
    assert path.stat().st_size < float_size
    assert not (tmp_path / "stem.part.wav").exists()


def test_exposes_bundled_ffmpeg_only_to_worker(tmp_path: Path, monkeypatch) -> None:
    bundled = tmp_path / "bundled-ffmpeg.exe"
    bundled.write_bytes(b"ffmpeg")
    monkeypatch.setattr("shutil.which", lambda _name: None)
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=lambda: str(bundled)),
    )
    monkeypatch.setenv("PATH", "original-path")

    _ensure_ffmpeg_available(tmp_path / "models")

    exposed = tmp_path / "models" / ".tools" / "ffmpeg.exe"
    assert exposed.read_bytes() == b"ffmpeg"
    assert os.environ["PATH"].startswith(str(exposed.parent) + os.pathsep)


class FakeResponse:
    def __init__(self, chunks: list[bytes], status_code: int = 200) -> None:
        self.chunks = chunks
        self.status_code = status_code

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        assert chunk_size == 1024 * 1024
        return iter(self.chunks)


def test_model_download_reports_progress_and_promotes_partial(tmp_path: Path) -> None:
    events: list[tuple[float | None, str]] = []
    calls: list[dict] = []

    def get(_url, **kwargs):
        calls.append(kwargs)
        return FakeResponse([b"abc", b"def"])

    _ensure_model_available(
        tmp_path,
        "model.ckpt",
        lambda progress, message: events.append((progress, message)),
        download=ModelDownload(
            "https://example.test/model",
            6,
            hashlib.sha256(b"abcdef").hexdigest(),
        ),
        http_get=get,
    )

    assert (tmp_path / "model.ckpt").read_bytes() == b"abcdef"
    assert not (tmp_path / "model.ckpt.part").exists()
    assert calls[0]["headers"] == {}
    assert any("100%" in message for _, message in events)


def test_model_download_resumes_existing_partial(tmp_path: Path) -> None:
    (tmp_path / "model.ckpt.part").write_bytes(b"abc")
    calls: list[dict] = []

    def get(_url, **kwargs):
        calls.append(kwargs)
        return FakeResponse([b"def"], status_code=206)

    _ensure_model_available(
        tmp_path,
        "model.ckpt",
        lambda *_args: None,
        download=ModelDownload(
            "https://example.test/model",
            6,
            hashlib.sha256(b"abcdef").hexdigest(),
        ),
        http_get=get,
    )

    assert (tmp_path / "model.ckpt").read_bytes() == b"abcdef"
    assert calls[0]["headers"] == {"Range": "bytes=3-"}
