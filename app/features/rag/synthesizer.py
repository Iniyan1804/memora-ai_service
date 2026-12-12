import os
import time
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field


class RetrievedMemoryContext(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    media_file_id: str = Field(alias="mediaFileId")
    file_name: str = Field(alias="fileName")
    media_category: str = Field(alias="mediaCategory")
    captured_at: str | None = Field(default=None, alias="capturedAt")
    place_hint: str | None = Field(default=None, alias="placeHint")
    people: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    short_caption: str | None = Field(default=None, alias="shortCaption")
    detailed_description: str | None = Field(default=None, alias="detailedDescription")
    personal_notes: list[str] = Field(default_factory=list, alias="personalNotes")
    similarity_score: float = Field(default=0.0, alias="similarityScore")


class RagAnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: Literal["qa", "story"] = "qa"
    memories: list[RetrievedMemoryContext] = Field(default_factory=list)


class RagAnswerResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    answer: str
    model_name: str = Field(serialization_alias="modelName")
    provider: str
    grounded_count: int = Field(serialization_alias="groundedCount")
    used_external_llm: bool = Field(serialization_alias="usedExternalLlm")
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")


def _build_grounded_prompt(query: str, mode: str, memories: list[RetrievedMemoryContext]) -> str:
    evidence_blocks: list[str] = []
    for idx, mem in enumerate(memories, start=1):
        lines = [
            f"[{idx}] File: {mem.file_name} ({mem.media_category})",
            f"    Captured/Date: {mem.captured_at or 'Unknown date'}",
        ]
        if mem.place_hint:
            lines.append(f"    Location: {mem.place_hint}")
        if mem.people:
            lines.append(f"    People: {', '.join(mem.people)}")
        if mem.objects:
            lines.append(f"    Objects: {', '.join(mem.objects)}")
        if mem.short_caption:
            lines.append(f"    AI Summary: {mem.short_caption}")
        if mem.detailed_description:
            lines.append(f"    Details / Transcript: {mem.detailed_description}")
        if mem.personal_notes:
            lines.append(f"    User Personal Notes: {' | '.join(mem.personal_notes)}")
        evidence_blocks.append("\n".join(lines))

    task_instruction = (
        "Reconstruct a warm, chronological narrative story connecting these memories, citing sources as [1], [2], etc."
        if mode == "story"
        else "Answer the user's question accurately using ONLY the retrieved memories below, citing sources as [1], [2], etc. If the evidence does not contain an answer, say so clearly."
    )
    return (
        f"You are MEMORA, a grounded personal memory reconstruction assistant.\n"
        f"{task_instruction}\n\n"
        f"User Query: {query}\n\n"
        f"Retrieved Memories:\n" + "\n\n".join(evidence_blocks)
    )


def _try_ollama_generation(prompt: str) -> tuple[str, str] | None:
    ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "").strip()
    if not ollama_url or not ollama_model:
        return None
    try:
        resp = httpx.post(
            f"{ollama_url.rstrip('/')}/api/generate",
            json={"model": ollama_model, "prompt": prompt, "stream": False},
            timeout=25.0,
        )
        resp.raise_for_status()
        text = str(resp.json().get("response", "")).strip()
        if text:
            return text, f"ollama/{ollama_model}"
    except httpx.HTTPError:
        return None
    return None


def _try_openai_generation(prompt: str) -> tuple[str, str] | None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    model_name = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip()
    try:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        if choices:
            text = str(choices[0].get("message", {}).get("content", "")).strip()
            if text:
                return text, f"openai/{model_name}"
    except httpx.HTTPError:
        return None
    return None


def _format_local_grounded_synthesis(
    query: str,
    mode: str,
    memories: list[RetrievedMemoryContext],
) -> str:
    if not memories:
        return (
            f'No matching memories were found in your indexed library for "{query}". '
            "Try scanning more folders, generating AI descriptions, or adding personal notes."
        )

    ordered = (
        sorted(memories, key=lambda m: (m.captured_at is None, m.captured_at or ""))
        if mode == "story"
        else memories
    )

    if mode == "story":
        intro = (
            f'Memory Reconstruction for "{query}" (grounded in {len(ordered)} retrieved memory item(s)):\n'
        )
        paragraphs: list[str] = [intro]
        for idx, mem in enumerate(ordered, start=1):
            when = mem.captured_at[:10] if mem.captured_at and len(mem.captured_at) >= 10 else "an unrecorded date"
            where = f" at {mem.place_hint}" if mem.place_hint else ""
            who = f" featuring {', '.join(mem.people)}" if mem.people else ""
            core = (
                mem.personal_notes[0]
                if mem.personal_notes
                else (mem.detailed_description or mem.short_caption or f"Recorded {mem.media_category.lower()} file ({mem.file_name}).")
            )
            paragraphs.append(
                f"[{idx}] On {when}{where}{who} ({mem.file_name}): {core}"
            )
        return "\n\n".join(paragraphs)

    header = f'Found {len(ordered)} relevant memory item(s) for "{query}":'
    bullets: list[str] = [header]
    for idx, mem in enumerate(ordered, start=1):
        meta_parts: list[str] = [mem.media_category]
        if mem.captured_at:
            meta_parts.append(mem.captured_at[:10])
        if mem.place_hint:
            meta_parts.append(mem.place_hint)
        if mem.people:
            meta_parts.append("People: " + ", ".join(mem.people))
        if mem.objects:
            meta_parts.append("Objects: " + ", ".join(mem.objects[:4]))

        summary_pieces: list[str] = []
        if mem.personal_notes:
            summary_pieces.append(f"Your note: {mem.personal_notes[0]}")
        if mem.short_caption:
            summary_pieces.append(mem.short_caption)
        if mem.detailed_description and mem.detailed_description != mem.short_caption:
            snippet = mem.detailed_description[:240]
            if len(mem.detailed_description) > 240:
                snippet += "..."
            summary_pieces.append(snippet)

        detail_text = " — ".join(summary_pieces) if summary_pieces else "Indexed media file."
        bullets.append(
            f"[{idx}] {mem.file_name} ({' · '.join(meta_parts)}, {round(mem.similarity_score * 100)}% match): {detail_text}"
        )
    return "\n\n".join(bullets)


def synthesize_rag_answer(payload: RagAnswerRequest) -> RagAnswerResponse:
    started = time.perf_counter()
    if not payload.memories:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RagAnswerResponse(
            answer=_format_local_grounded_synthesis(payload.query, payload.mode, []),
            model_name="grounded-local-rag",
            provider="local-memory-synthesizer",
            grounded_count=0,
            used_external_llm=False,
            processing_time_ms=elapsed_ms,
        )

    prompt = _build_grounded_prompt(payload.query, payload.mode, payload.memories)
    llm_result = _try_ollama_generation(prompt) or _try_openai_generation(prompt)
    if llm_result is not None:
        answer_text, model_label = llm_result
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RagAnswerResponse(
            answer=answer_text,
            model_name=model_label,
            provider="rag-llm",
            grounded_count=len(payload.memories),
            used_external_llm=True,
            processing_time_ms=elapsed_ms,
        )

    answer_text = _format_local_grounded_synthesis(payload.query, payload.mode, payload.memories)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return RagAnswerResponse(
        answer=answer_text,
        model_name="grounded-local-rag",
        provider="local-memory-synthesizer",
        grounded_count=len(payload.memories),
        used_external_llm=False,
        processing_time_ms=elapsed_ms,
    )
