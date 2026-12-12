from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.features.embeddings.embedder import (
    EmbeddingBatchResult,
    EmbeddingServiceError,
    default_embedder,
)

router = APIRouter(prefix="/api/v1/embeddings", tags=["embeddings"])


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=64)


@router.post("/embed", response_model=EmbeddingBatchResult)
def embed_texts(payload: EmbedRequest) -> EmbeddingBatchResult:
    try:
        return default_embedder.embed_texts(payload.texts)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EmbeddingServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
