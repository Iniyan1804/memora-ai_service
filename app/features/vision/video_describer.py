import io
import logging
import time

import av
from PIL import Image

from app.core.config import settings
from app.features.transcription.audio_describer import (
    AudioTranscriptionError,
    CorruptedAudioError,
    default_audio_describer,
)
from app.features.vision.captioner import CaptioningServiceError, default_captioner
from app.features.vision.schemas import MediaDescriptionResponse
from app.features.vision.video_utils import (
    CorruptedVideoError,
    _resolved_video_path,
    sample_video_frames,
)

logger = logging.getLogger(__name__)


def _format_timestamp(seconds: float) -> str:
    total = max(0, round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _encode_png(image: Image.Image) -> bytes:
    resized = image.copy()
    resized.thumbnail((960, 960))
    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


def describe_video_content(
    video_bytes: bytes | None = None,
    file_path: str | None = None,
    file_name: str = "video.mp4",
) -> MediaDescriptionResponse:
    started = time.perf_counter()
    frames, _w, _h = sample_video_frames(
        video_bytes=video_bytes,
        file_path=file_path,
        file_name=file_name,
        max_frames=settings.video_max_keyframes,
    )

    timeline_notes: list[str] = []
    unique_captions: list[str] = []
    seen_lower: set[str] = set()
    device_used = "cpu"

    for ts, frame in frames:
        res = default_captioner.describe_from_bytes(_encode_png(frame), detail_level="short")
        device_used = res.device
        cap = (res.short_caption or "").strip()
        if not cap:
            continue
        timeline_notes.append(f"[{_format_timestamp(ts)}] {cap}")
        norm = cap.lower().rstrip(".")
        if norm not in seen_lower:
            seen_lower.add(norm)
            unique_captions.append(cap.rstrip("."))

    if not unique_captions:
        raise CaptioningServiceError("Unable to generate captions from sampled video frames.")

    short_caption = unique_captions[0] + "."
    if len(unique_captions) > 1:
        short_caption = f"Video showing {unique_captions[0].lower()} and {unique_captions[1].lower()}."
        if len(short_caption) > 260:
            short_caption = unique_captions[0] + "."

    detailed = " ".join(timeline_notes)
    voice_summary = _extract_video_voice_transcript(
        video_bytes=video_bytes,
        file_path=file_path,
        file_name=file_name,
    )
    if voice_summary:
        detailed = f"{detailed}\n\nSpoken Voice / Audio: {voice_summary}"

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return MediaDescriptionResponse(
        media_category="VIDEO",
        model_name=settings.florence_model_id,
        provider="local-florence-2-video",
        device=device_used,
        short_caption=short_caption,
        detailed_description=detailed,
        is_ai_generated=True,
        processing_time_ms=elapsed_ms,
    )


def _extract_video_voice_transcript(
    video_bytes: bytes | None,
    file_path: str | None,
    file_name: str,
) -> str:
    """Safely transcribe spoken audio from a video track when speech is present."""
    try:
        with _resolved_video_path(file_path=file_path, video_bytes=video_bytes, file_name=file_name) as src_path:
            with av.open(str(src_path)) as container:
                if not container.streams.audio:
                    return ""
            audio_res = default_audio_describer.describe_audio(
                file_path=str(src_path),
                file_name=file_name,
            )
            detail = (audio_res.detailed_description or "").strip()
            if not detail or detail.startswith("No clear speech detected"):
                return ""
            return detail
    except (AudioTranscriptionError, CorruptedAudioError, CorruptedVideoError, OSError, av.AVError) as exc:
        logger.debug("Optional video audio transcription skipped for %s: %s", file_name, exc)
        return ""


__all__ = ["CorruptedVideoError", "describe_video_content"]
