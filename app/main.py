import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.features.embeddings.router import router as embeddings_router
from app.features.ingestion.router import router as ingestion_router
from app.features.rag.router import router as rag_router
from app.features.transcription.router import router as transcription_router
from app.features.vision.captioner import CaptioningServiceError, default_captioner
from app.features.vision.router import router as vision_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    if settings.florence_load_on_startup:
        try:
            default_captioner.ensure_loaded()
        except CaptioningServiceError as exc:
            logger.warning("Florence-2 startup preload deferred: %s", exc)
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.include_router(vision_router)
app.include_router(ingestion_router)
app.include_router(transcription_router)
app.include_router(embeddings_router)
app.include_router(rag_router)


@app.get("/health", tags=["system"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}
