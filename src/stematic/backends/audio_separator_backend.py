from __future__ import annotations

import logging
import os
import shutil
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import soundfile as sf

from stematic.backends.base import BackendCapabilities, ProgressCallback, SeparatorBackend
from stematic.domain import SeparationRequest, SeparationResult, StemKind, StemResult


@dataclass(frozen=True, slots=True)
class ModelDownload:
    url: str
    size: int
    sha256: str


MODEL_DOWNLOADS = {
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": ModelDownload(
        url=(
            "https://huggingface.co/1Mohammad/model_bs_roformer/resolve/main/"
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt?download=true"
        ),
        size=639_331_213,
        sha256="5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
    )
}


class AudioSeparatorBackend(SeparatorBackend):
    """Adapter around python-audio-separator; no vendor types escape this module."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend_id="python-audio-separator",
            supports_source_queries=False,
            variable_output_count=False,
            output_formats=("WAV",),
        )

    def separate(
        self,
        request: SeparationRequest,
        report_progress: ProgressCallback,
    ) -> SeparationResult:
        request.validate()
        request.output_dir.mkdir(parents=True, exist_ok=True)
        request.model_dir.mkdir(parents=True, exist_ok=True)
        _ensure_ffmpeg_available(request.model_dir)

        report_progress(0.08, "Preparing the separation model…")
        # Models with a pinned download entry stream with visible progress here.
        # Other models are fetched by the engine during load_model below.
        pre_downloaded = request.model_id in MODEL_DOWNLOADS
        _ensure_model_available(request.model_dir, request.model_id, report_progress)

        report_progress(0.60, "Starting the inference engine…")
        Separator = _load_separator_class()
        separator = Separator(
            output_dir=str(request.output_dir),
            output_format=request.output_format,
            model_file_dir=str(request.model_dir),
            log_level=logging.INFO,
            use_autocast=_cuda_available(),
            use_soundfile=True,
        )

        if pre_downloaded:
            report_progress(0.68, "Loading the separation model…")
        else:
            report_progress(
                None,
                "Loading the model… the first run downloads it (a few minutes).",
            )
        separator.load_model(model_filename=request.model_id)
        report_progress(None, f"Separating on {_inference_device_label()}…")
        output_files = separator.separate(str(request.processing_input_path))
        for value in output_files:
            _enforce_wav_subtype(value, request.output_dir, request.output_subtype)
        report_progress(0.94, "Checking the output stems…")

        files = tuple(
            _normalise_output_file(value, request.output_dir, index=index)
            for index, value in enumerate(output_files, start=1)
        )
        if not files:
            raise RuntimeError("The inference engine did not return any output files.")
        missing = [str(item.path) for item in files if not item.path.is_file()]
        if missing:
            raise RuntimeError(f"The inference engine reported missing output: {', '.join(missing)}")
        return SeparationResult(files=files, model_id=request.model_id)


def _load_separator_class() -> Any:
    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise RuntimeError(
            "The separation engine is not installed. Run scripts\\setup.ps1, then try again."
        ) from exc
    return Separator


def _inference_device_label() -> str:
    try:
        import torch

        if _cuda_available():
            return torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError):
        pass
    return "CPU"


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError):
        return False


def _ensure_ffmpeg_available(model_dir: Path) -> None:
    """Expose the wheel-bundled FFmpeg to this worker without changing system PATH."""
    if shutil.which("ffmpeg"):
        return
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "The bundled FFmpeg runtime is not installed. Run scripts\\setup.ps1, then try again."
        ) from exc

    source = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    tools_dir = model_dir / ".tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    target = tools_dir / "ffmpeg.exe"
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    os.environ["PATH"] = f"{tools_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def _ensure_model_available(
    model_dir: Path,
    model_id: str,
    report_progress: ProgressCallback,
    *,
    download: ModelDownload | None = None,
    http_get: Callable[..., Any] | None = None,
) -> None:
    """Download the checkpoint with visible progress and resume support."""
    download = download or MODEL_DOWNLOADS.get(model_id)
    if download is None:
        return

    target = model_dir / model_id
    if target.is_file() and target.stat().st_size == download.size:
        report_progress(0.58, "RoFormer model is ready.")
        return
    if target.exists():
        target.unlink()

    partial = target.with_name(f"{target.name}.part")
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset > download.size:
        partial.unlink()
        offset = 0

    if http_get is None:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("The model downloader is not installed. Run scripts\\setup.ps1.") from exc
        http_get = requests.get

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    downloaded = offset
    _report_download_progress(downloaded, download.size, report_progress)
    with http_get(
        download.url,
        headers=headers,
        stream=True,
        timeout=(15, 120),
    ) as response:
        response.raise_for_status()
        if offset and response.status_code != 206:
            offset = 0
            downloaded = 0
        mode = "ab" if offset else "wb"
        with partial.open(mode) as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                output.write(chunk)
                downloaded += len(chunk)
                _report_download_progress(downloaded, download.size, report_progress)

    actual_size = partial.stat().st_size
    if actual_size != download.size:
        raise RuntimeError(
            f"Model download stopped at {actual_size / 1_000_000:.1f} MB of "
            f"{download.size / 1_000_000:.1f} MB. Try again to resume."
        )
    report_progress(0.58, "Verifying the RoFormer model…")
    actual_hash = _sha256_file(partial)
    if actual_hash != download.sha256:
        partial.unlink()
        raise RuntimeError("The downloaded model failed its SHA-256 integrity check. Please retry.")
    os.replace(partial, target)
    report_progress(0.58, "RoFormer model download complete.")


def _report_download_progress(
    downloaded: int,
    total: int,
    report_progress: ProgressCallback,
) -> None:
    fraction = min(downloaded / total, 1.0)
    progress = 0.10 + (0.48 * fraction)
    percent = round(fraction * 100)
    report_progress(
        progress,
        f"Downloading RoFormer model… {percent}% "
        f"({downloaded / 1_000_000:.0f}/{total / 1_000_000:.0f} MB)",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_output_file(
    value: str | Path,
    output_dir: Path,
    *,
    index: int = 1,
) -> StemResult:
    path = Path(value)
    if not path.is_absolute():
        path = output_dir / path
    path = path.resolve()
    name = path.stem.lower()
    if "instrument" in name or "no_vocal" in name:
        stem = "instrumental"
        display_name = "Instrumental"
        source_family = "instrumental"
        kind = StemKind.GROUPED
    elif "vocal" in name:
        stem = "vocals"
        display_name = "Vocals"
        source_family = "voice"
        kind = StemKind.NAMED
    else:
        stem = "unidentified"
        display_name = "Unidentified source"
        source_family = None
        kind = StemKind.UNIDENTIFIED
    return StemResult(
        stem_id=f"baseline:{stem}:{index}",
        source_id=f"source:{stem}:{index}",
        display_name=display_name,
        source_family=source_family,
        kind=kind,
        name_confidence=1.0 if kind is not StemKind.UNIDENTIFIED else None,
        path=path,
        output_format=path.suffix.lstrip(".").upper() or "WAV",
    )


def _enforce_wav_subtype(value: str | Path, output_dir: Path, subtype: str) -> None:
    path = Path(value)
    if not path.is_absolute():
        path = output_dir / path
    path = path.resolve()
    info = sf.info(path)
    subtype = subtype.upper()
    if info.format != "WAV":
        raise RuntimeError(f"Expected a WAV stem before subtype conversion: {path}")
    if info.subtype == subtype:
        return
    temporary = path.with_name(f"{path.stem}.part{path.suffix}")
    temporary.unlink(missing_ok=True)
    try:
        with sf.SoundFile(path) as source, sf.SoundFile(
            temporary,
            mode="w",
            samplerate=source.samplerate,
            channels=source.channels,
            format="WAV",
            subtype=subtype,
        ) as output:
            for block in source.blocks(blocksize=65_536, dtype="float32", always_2d=True):
                output.write(block)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
