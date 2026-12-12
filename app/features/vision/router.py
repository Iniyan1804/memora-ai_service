from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status

from app.features.vision.captioner import CaptioningServiceError, default_captioner
from app.features.vision.detector import (
    CorruptedImageError,
    DetectionServiceError,
    default_detector,
)
from app.features.vision.face_detector import FaceDetectionServiceError, default_face_detector
from app.features.vision.schemas import (
    FaceDetectionResponse,
    ImageDescriptionResponse,
    MediaDescriptionResponse,
    ObjectDetectionResponse,
)
from app.features.vision.video_describer import CorruptedVideoError, describe_video_content
from app.features.vision.video_transcoder import (
    extract_video_thumbnail_jpeg,
    transcode_to_browser_mp4,
)

router = APIRouter(prefix="/api/v1/vision", tags=["vision"])


@router.post("/detect-objects", response_model=ObjectDetectionResponse)
def detect_objects(
    file: Annotated[UploadFile, File(...)],
    confidence: Annotated[float | None, Query(ge=0.05, le=0.95)] = None,
    max_detections: Annotated[int | None, Query(ge=1, le=300)] = None,
) -> ObjectDetectionResponse:
    image_bytes = file.file.read()
    try:
        return default_detector.detect_from_bytes(
            image_bytes,
            confidence,
            max_detections,
        )
    except CorruptedImageError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except DetectionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/describe-image", response_model=ImageDescriptionResponse)
def describe_image(
    file: Annotated[UploadFile, File(...)],
    detail_level: Annotated[Literal["both", "short", "detailed"], Query()] = "both",
) -> ImageDescriptionResponse:
    image_bytes = file.file.read()
    try:
        return default_captioner.describe_from_bytes(image_bytes, detail_level=detail_level)
    except CorruptedImageError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
    except CaptioningServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/describe-video", response_model=MediaDescriptionResponse)
def describe_video(
    file: Annotated[UploadFile | None, File()] = None,
    file_path: Annotated[str | None, Form()] = None,
    file_name: Annotated[str, Form()] = "video.mp4",
) -> MediaDescriptionResponse:
    video_bytes = file.file.read() if file is not None else None
    resolved_name = (file.filename if file and file.filename else file_name) or "video.mp4"
    try:
        return describe_video_content(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=resolved_name,
        )
    except CorruptedVideoError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CaptioningServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/detect-faces", response_model=FaceDetectionResponse)
def detect_faces(
    file: Annotated[UploadFile, File(...)],
) -> FaceDetectionResponse:
    image_bytes = file.file.read()
    try:
        return default_face_detector.detect_from_image_bytes(image_bytes)
    except CorruptedImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FaceDetectionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/detect-video-faces", response_model=FaceDetectionResponse)
def detect_video_faces(
    file: Annotated[UploadFile | None, File()] = None,
    file_path: Annotated[str | None, Form()] = None,
    file_name: Annotated[str, Form()] = "video.mp4",
) -> FaceDetectionResponse:
    video_bytes = file.file.read() if file is not None else None
    resolved_name = (file.filename if file and file.filename else file_name) or "video.mp4"
    try:
        return default_face_detector.detect_from_video(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=resolved_name,
        )
    except CorruptedVideoError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FaceDetectionServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/transcode-video")
def transcode_video(
    file: Annotated[UploadFile | None, File()] = None,
    file_path: Annotated[str | None, Form()] = None,
    file_name: Annotated[str, Form()] = "video.mp4",
) -> Response:
    video_bytes = file.file.read() if file is not None else None
    resolved_name = (file.filename if file and file.filename else file_name) or "video.mp4"
    try:
        mp4_bytes = transcode_to_browser_mp4(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=resolved_name,
        )
        return Response(content=mp4_bytes, media_type="video/mp4")
    except CorruptedVideoError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/video-thumbnail")
def extract_video_thumbnail(
    file: Annotated[UploadFile | None, File()] = None,
    file_path: Annotated[str | None, Form()] = None,
    file_name: Annotated[str, Form()] = "video.mp4",
) -> Response:
    video_bytes = file.file.read() if file is not None else None
    resolved_name = (file.filename if file and file.filename else file_name) or "video.mp4"
    try:
        jpeg_bytes = extract_video_thumbnail_jpeg(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=resolved_name,
        )
        return Response(content=jpeg_bytes, media_type="image/jpeg")
    except CorruptedVideoError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
