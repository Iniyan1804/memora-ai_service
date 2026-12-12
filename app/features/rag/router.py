from fastapi import APIRouter

from app.features.rag.synthesizer import (
    RagAnswerRequest,
    RagAnswerResponse,
    synthesize_rag_answer,
)

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


@router.post("/answer", response_model=RagAnswerResponse)
def generate_rag_answer(payload: RagAnswerRequest) -> RagAnswerResponse:
    return synthesize_rag_answer(payload)
