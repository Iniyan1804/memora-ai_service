from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.features.ingestion.document_describer import (
    CorruptedDocumentError,
    describe_document_bytes,
)
from app.features.vision.captioner import CaptioningServiceError
from app.features.vision.schemas import MediaDescriptionResponse

router = APIRouter(prefix="/api/v1/ingestion", tags=["ingestion"])


@router.post("/describe-document", response_model=MediaDescriptionResponse)
def describe_document(
    file: Annotated[UploadFile, File(...)],
    mime_type: Annotated[str | None, Form()] = None,
) -> MediaDescriptionResponse:
    doc_bytes = file.file.read()
    file_name = file.filename or "document.pdf"
    resolved_mime = mime_type or file.content_type
    try:
        return describe_document_bytes(doc_bytes, file_name=file_name, mime_type=resolved_mime)
    except CorruptedDocumentError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CaptioningServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
