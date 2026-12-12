from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.features.transcription.audio_describer import (
    AudioTranscriptionError,
    CorruptedAudioError,
    default_audio_describer,
)
from app.features.vision.schemas import MediaDescriptionResponse

router = APIRouter(prefix="/api/v1/transcription", tags=["transcription"])


@router.post("/describe-audio", response_model=MediaDescriptionResponse)
def describe_audio(
    file: Annotated[UploadFile | None, File()] = None,
    file_path: Annotated[str | None, Form()] = None,
    file_name: Annotated[str, Form()] = "audio.mp3",
) -> MediaDescriptionResponse:
    audio_bytes = file.file.read() if file is not None else None
    resolved_name = (file.filename if file and file.filename else file_name) or "audio.mp3"
    try:
        return default_audio_describer.describe_audio(
            audio_bytes=audio_bytes,
            file_path=file_path,
            file_name=resolved_name,
        )
    except CorruptedAudioError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except AudioTranscriptionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
