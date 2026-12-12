from typing import Any

import numpy as np
import pytest
import torch
from fastapi import HTTPException

from app.features.embeddings.embedder import BgeM3Embedder, EmbeddingServiceError
from app.features.embeddings.router import EmbedRequest, embed_texts
from app.features.rag.router import generate_rag_answer
from app.features.rag.synthesizer import RagAnswerRequest, RetrievedMemoryContext


class _FakeTokenizer:
    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 512,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        batch = []
        for idx, text in enumerate(texts):
            # Deterministic features separating sunset/beach from office/code
            low = text.lower()
            v0 = 1.0 if ("sunset" in low or "beach" in low or "சூரிய" in low) else 0.1
            v1 = 1.0 if ("project" in low or "expo" in low or "hardware" in low) else 0.1
            batch.append([v0, v1, float(idx + 1) * 0.01, 0.2])
        return {"input_ids": torch.tensor(batch, dtype=torch.float32)}


class _FakeModel:
    def to(self, device: str) -> "_FakeModel":
        return self

    def eval(self) -> None:
        return None

    def __call__(self, **kwargs: Any) -> tuple[torch.Tensor]:
        # Expand (batch, 4) -> (batch, 2, 4) hidden state so CLS [:, 0] captures the features
        feats = kwargs["input_ids"]
        hidden = feats.unsqueeze(1).repeat(1, 2, 1)
        return (hidden,)


def test_bge_m3_embedder_normalizes_and_clusters_multilingual_text(monkeypatch) -> None:
    embedder = BgeM3Embedder(
        model_id="BAAI/bge-m3",
        loader=lambda _: (_FakeModel(), _FakeTokenizer(), "cpu"),
    )
    res = embedder.embed_texts([
        "Golden sunset at the beach with friends",
        "சூரிய அஸ்தமனம் beach sunset",
        "Hardware prototype project expo presentation",
    ])
    assert res.model_name == "BAAI/bge-m3"
    assert res.dimensions == 4
    assert len(res.embeddings) == 3

    v_en, v_ta, v_expo = [np.array(e, dtype=np.float32) for e in res.embeddings]
    assert np.isclose(np.linalg.norm(v_en), 1.0, atol=1e-4)
    assert float(np.dot(v_en, v_ta)) > float(np.dot(v_en, v_expo))

    monkeypatch.setattr("app.features.embeddings.router.default_embedder", embedder)
    route_res = embed_texts(EmbedRequest(texts=["beach sunset"]))
    assert len(route_res.embeddings) == 1

    with pytest.raises(HTTPException) as blank_exc:
        embed_texts(EmbedRequest(texts=["   "]))
    assert blank_exc.value.status_code == 422

    broken = BgeM3Embedder(loader=lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
    with pytest.raises(EmbeddingServiceError):
        broken.embed_texts(["test"])


def test_rag_synthesizer_qa_and_chronological_story_reconstruction(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    memories = [
        RetrievedMemoryContext(
            media_file_id="id-2",
            file_name="expo_demo.mp4",
            media_category="VIDEO",
            captured_at="2026-03-14T15:30:00Z",
            place_hint="PSG College Auditorium",
            people=["Arjun"],
            objects=["laptop"],
            short_caption="Hardware prototype demo on stage.",
            detailed_description="Spoken Voice / Audio: Explaining our memory reconstruction prototype.",
            personal_notes=["Won second prize at the sixth semester expo."],
            similarity_score=0.91,
        ),
        RetrievedMemoryContext(
            media_file_id="id-1",
            file_name="morning_bus.jpg",
            media_category="IMAGE",
            captured_at="2026-03-14T08:15:00Z",
            place_hint="Campus Bus",
            short_caption="Friends carrying project boxes on the morning bus.",
            similarity_score=0.84,
        ),
    ]

    qa_res = generate_rag_answer(
        RagAnswerRequest(query="What happened at the expo?", mode="qa", memories=memories)
    )
    assert qa_res.grounded_count == 2
    assert qa_res.used_external_llm is False
    assert "[1]" in qa_res.answer
    assert "expo_demo.mp4" in qa_res.answer
    assert "Won second prize" in qa_res.answer

    story_res = generate_rag_answer(
        RagAnswerRequest(query="Reconstruct my expo day", mode="story", memories=memories)
    )
    # Story mode sorts chronologically: 08:15 morning_bus.jpg appears before 15:30 expo_demo.mp4
    assert story_res.answer.index("morning_bus.jpg") < story_res.answer.index("expo_demo.mp4")

    empty_res = generate_rag_answer(RagAnswerRequest(query="Unknown trip", mode="qa", memories=[]))
    assert empty_res.grounded_count == 0
    assert "No matching memories" in empty_res.answer
