import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings

logger = logging.getLogger(__name__)


class EmbeddingServiceError(RuntimeError):
    """Raised when the embedding model fails to load or encode text."""


class EmbeddingBatchResult(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_name: str = Field(serialization_alias="modelName")
    device: str
    dimensions: int
    embeddings: list[list[float]]
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")


def _default_embedder_loader(model_id: str) -> tuple[Any, Any, str]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model = model.to(device)
    except RuntimeError as exc:
        logger.warning("Moving %s to %s failed (%s); falling back to CPU.", model_id, device, exc)
        device = "cpu"
        model = model.to("cpu")
    model.eval()
    return model, tokenizer, device


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


class BgeM3Embedder:
    """Lazy-loaded singleton wrapper for multilingual BAAI/bge-m3 dense embeddings."""

    def __init__(
        self,
        model_id: str | None = None,
        loader: Callable[[str], tuple[Any, Any, str]] | None = None,
    ) -> None:
        self.model_id = model_id or settings.embedding_model
        self._loader = loader
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def ensure_loaded(self) -> tuple[Any, Any, str]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer, self._device
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self._model, self._tokenizer, self._device
            try:
                loader = self._loader or _default_embedder_loader
                model, tokenizer, device = loader(self.model_id)
                self._model = model
                self._tokenizer = tokenizer
                self._device = device
                return self._model, self._tokenizer, self._device
            except Exception as exc:
                raise EmbeddingServiceError(
                    f"Failed to load embedding model '{self.model_id}': {exc}"
                ) from exc

    def embed_texts(self, texts: list[str]) -> EmbeddingBatchResult:
        cleaned = [(t or "").strip() for t in texts]
        if not cleaned or any(not t for t in cleaned):
            raise ValueError("All input texts for embedding must be non-empty.")

        started = time.perf_counter()
        model, tokenizer, device = self.ensure_loaded()

        with self._infer_lock:
            vectors = self._encode_batch(model, tokenizer, device, cleaned)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        dim = len(vectors[0]) if vectors else 0
        return EmbeddingBatchResult(
            model_name=self.model_id,
            device=self._device,
            dimensions=dim,
            embeddings=vectors,
            processing_time_ms=elapsed_ms,
        )

    def _encode_batch(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        texts: list[str],
    ) -> list[list[float]]:
        try:
            return self._forward_on_device(model, tokenizer, device, texts)
        except RuntimeError as exc:
            if device == "cuda" and "out of memory" in str(exc).lower():
                logger.warning("CUDA OOM during %s embedding; retrying on CPU.", self.model_id)
                torch.cuda.empty_cache()
                model = model.to("cpu")
                self._device = "cpu"
                return self._forward_on_device(model, tokenizer, "cpu", texts)
            raise EmbeddingServiceError(f"Embedding inference failed: {exc}") from exc
        except Exception as exc:
            raise EmbeddingServiceError(f"Embedding inference failed: {exc}") from exc

    @staticmethod
    def _forward_on_device(
        model: Any,
        tokenizer: Any,
        device: str,
        texts: list[str],
    ) -> list[list[float]]:
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        if hasattr(encoded, "to"):
            encoded = encoded.to(device)
        else:
            encoded = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            hidden = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.last_hidden_state
            cls_vecs = hidden[:, 0]
            if hasattr(cls_vecs, "detach"):
                arr = cls_vecs.detach().cpu().numpy().astype(np.float32)
            else:
                arr = np.asarray(cls_vecs, dtype=np.float32)

        return [_l2_normalize(row).tolist() for row in arr]


default_embedder = BgeM3Embedder()
