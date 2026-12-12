import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.features.vision.schemas import MediaDescriptionResponse

logger = logging.getLogger(__name__)


class AudioTranscriptionError(RuntimeError):
    """Raised when Whisper fails to load or transcribe audio."""


class CorruptedAudioError(ValueError):
    """Raised when audio input is empty or unreadable."""


def _default_whisper_loader(model_size: str) -> tuple[Any, str]:
    import torch
    from faster_whisper import WhisperModel

    cache_dir = Path(__file__).resolve().parents[3] / "data" / "whisper"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        try:
            model = WhisperModel(
                model_size,
                device="cuda",
                compute_type="float16",
                download_root=str(cache_dir),
            )
            return model, "cuda"
        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning("Whisper CUDA initialization fell back to CPU: %s", exc)

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        download_root=str(cache_dir),
    )
    return model, "cpu"


class AudioDescriber:
    """Lazy singleton wrapper around faster-whisper for local audio descriptions."""

    def __init__(
        self,
        model_size: str | None = None,
        loader: Callable[[str], tuple[Any, str]] | None = None,
    ) -> None:
        self.model_size = model_size or settings.whisper_model_size
        self._loader = loader
        self._model: Any = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def ensure_loaded(self) -> tuple[Any, str]:
        if self._model is not None:
            return self._model, self._device
        with self._lock:
            if self._model is not None:
                return self._model, self._device
            try:
                loader = self._loader or _default_whisper_loader
                model, device = loader(self.model_size)
                self._model = model
                self._device = device
                return self._model, self._device
            except Exception as exc:
                raise AudioTranscriptionError(f"Failed to load Whisper '{self.model_size}': {exc}") from exc

    def describe_audio(
        self,
        audio_bytes: bytes | None = None,
        file_path: str | None = None,
        file_name: str = "audio.mp3",
    ) -> MediaDescriptionResponse:
        started = time.perf_counter()
        cleanup_path: Path | None = None
        target_path: Path | None = None

        if file_path and Path(file_path).is_file():
            target_path = Path(file_path)
        elif audio_bytes:
            suffix = Path(file_name).suffix or ".mp3"
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="dmr_aud_", suffix=suffix)
            cleanup_path = Path(tmp_name)
            with os.fdopen(tmp_fd, "wb") as handle:
                handle.write(audio_bytes)
            target_path = cleanup_path
        else:
            raise CorruptedAudioError("Audio payload is empty and local path is unavailable.")

        try:
            model, device = self.ensure_loaded()
            with self._infer_lock:
                try:
                    segments_iter, info = model.transcribe(str(target_path), vad_filter=True)
                    segments = list(segments_iter)
                except Exception as exc:
                    raise AudioTranscriptionError(f"Audio transcription failed: {exc}") from exc
        finally:
            if cleanup_path is not None:
                cleanup_path.unlink(missing_ok=True)

        duration = round(float(getattr(info, "duration", 0.0) or 0.0), 1)
        lang = str(getattr(info, "language", "unknown") or "unknown")
        transcript_lines = [
            f"[{int(seg.start // 60)}:{int(seg.start % 60):02d}] {seg.text.strip()}"
            for seg in segments
            if getattr(seg, "text", "").strip()
        ]
        plain_text = " ".join(
            getattr(seg, "text", "").strip() for seg in segments if getattr(seg, "text", "").strip()
        ).strip()

        if plain_text:
            preview = plain_text if len(plain_text) <= 200 else plain_text[:197].rstrip() + "..."
            short_caption = f"Audio ({lang}, {duration}s): {preview}"
            detailed = f"Audio transcription ({lang}, {duration}s): " + " ".join(transcript_lines)
        else:
            short_caption = f"Instrumental or ambient audio clip ({duration}s, no spoken speech detected)."
            detailed = f"Audio file '{file_name}' ({duration}s). No clear spoken words were detected in the track."

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return MediaDescriptionResponse(
            media_category="AUDIO",
            model_name=f"faster-whisper-{self.model_size}",
            provider="local-faster-whisper",
            device=device,
            short_caption=short_caption,
            detailed_description=detailed,
            is_ai_generated=True,
            processing_time_ms=elapsed_ms,
        )


default_audio_describer = AudioDescriber()
