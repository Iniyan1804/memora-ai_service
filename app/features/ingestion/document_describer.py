import io
import re
import time
from pathlib import Path

from app.features.vision.captioner import default_captioner
from app.features.vision.schemas import MediaDescriptionResponse


class CorruptedDocumentError(ValueError):
    """Raised when a document file is empty or cannot be parsed."""


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _summarize_extracted_text(
    text: str,
    file_name: str,
    doc_kind: str,
    page_count: int | None = None,
) -> tuple[str, str]:
    normalized_lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = _clean_whitespace(" ".join(normalized_lines))
    words = joined.split()
    word_count = len(words)

    if word_count == 0:
        raise CorruptedDocumentError(f"No readable text or visual content found in {file_name}.")

    sentences = re.split(r"(?<=[.!?])\s+", joined)
    lead_summary = " ".join(sentences[:2]).strip()
    if len(lead_summary) > 220:
        lead_summary = lead_summary[:217].rstrip() + "..."

    page_part = f", {page_count} page(s)" if page_count else ""
    short_caption = f"{doc_kind}{page_part} (~{word_count} words): {lead_summary}"
    if len(short_caption) > 280:
        short_caption = short_caption[:277].rstrip() + "..."

    excerpt = joined[:1200].rstrip()
    if len(joined) > 1200:
        excerpt += "..."

    detailed = f"{doc_kind} '{file_name}'{page_part}, {word_count} words. Summary & excerpt: {excerpt}"
    return short_caption, detailed


def describe_document_bytes(
    doc_bytes: bytes,
    file_name: str = "document.pdf",
    mime_type: str | None = None,
) -> MediaDescriptionResponse:
    if not doc_bytes:
        raise CorruptedDocumentError("Document payload is empty.")

    started = time.perf_counter()
    ext = Path(file_name).suffix.lower()

    if ext == ".pdf" or (mime_type and "pdf" in mime_type.lower()):
        short_caption, detailed, provider, model_name, device = _describe_pdf(doc_bytes, file_name)
    elif ext == ".docx" or (mime_type and "wordprocessingml" in mime_type.lower()):
        text = _extract_docx_text(doc_bytes)
        short_caption, detailed = _summarize_extracted_text(text, file_name, "Word document")
        provider = "local-docx-extractor"
        model_name = "python-docx"
        device = "cpu"
    else:
        text = _decode_plain_text(doc_bytes)
        label = "Markdown note" if ext == ".md" else "Text document"
        short_caption, detailed = _summarize_extracted_text(text, file_name, label)
        provider = "local-text-extractor"
        model_name = "text-summarizer"
        device = "cpu"

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return MediaDescriptionResponse(
        media_category="DOCUMENT",
        model_name=model_name,
        provider=provider,
        device=device,
        short_caption=short_caption,
        detailed_description=detailed,
        is_ai_generated=True,
        processing_time_ms=elapsed_ms,
    )


def _describe_pdf(doc_bytes: bytes, file_name: str) -> tuple[str, str, str, str, str]:
    import fitz

    try:
        pdf = fitz.open(stream=doc_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError(f"Unable to read PDF '{file_name}': {exc}") from exc

    try:
        page_count = pdf.page_count
        chunks: list[str] = []
        for idx in range(min(page_count, 10)):
            page_text = pdf.load_page(idx).get_text("text") or ""
            if page_text.strip():
                chunks.append(page_text)

        combined = "\n".join(chunks).strip()
        if combined:
            short_cap, detailed = _summarize_extracted_text(
                combined, file_name, "PDF document", page_count=page_count
            )
            return short_cap, detailed, "local-pdf-extractor", "pymupdf", "cpu"

        # Scanned PDF fallback: render page 1 and describe visually using Florence-2
        if page_count <= 0:
            raise CorruptedDocumentError(f"PDF '{file_name}' has no pages.")
        pix = pdf.load_page(0).get_pixmap(dpi=150)
        png_bytes = pix.tobytes("png")
        vision_res = default_captioner.describe_from_bytes(png_bytes, detail_level="both")
        short_cap = f"Scanned PDF ({page_count} page(s)): {vision_res.short_caption}"
        detailed = (
            f"Scanned PDF document '{file_name}' ({page_count} page(s)). "
            f"Page 1 visual summary: {vision_res.detailed_description}"
        )
        return (
            short_cap,
            detailed,
            "local-florence-2-pdf-vision",
            vision_res.model_name,
            vision_res.device,
        )
    finally:
        pdf.close()


def _extract_docx_text(doc_bytes: bytes) -> str:
    from docx import Document

    try:
        doc = Document(io.BytesIO(doc_bytes))
    except Exception as exc:
        raise CorruptedDocumentError(f"Unable to read DOCX file: {exc}") from exc

    parts = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)


def _decode_plain_text(doc_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            decoded = doc_bytes.decode(encoding)
            if "\u0000" in decoded:
                continue
            return decoded
        except UnicodeDecodeError:
            continue
    return doc_bytes.decode("utf-8", errors="ignore")
