# AI Service (FastAPI + Celery)

Feature-based Python AI service for the Digital Memory Reconstruction Engine.

## Directory Structure

```text
ai-service/
├── app/
│   ├── core/          # Settings & shared configuration
│   ├── worker/        # Celery background worker setup
│   ├── providers/     # Swappable AI provider abstraction (OpenAI / Gemini / Local)
│   └── features/      # Feature-based AI modules
│       ├── ingestion/
│       ├── ocr/
│       ├── transcription/
│       ├── vision/
│       ├── embeddings/
│       ├── reconstruction/
│       └── rag/
└── tests/
```

## Phase 1 vs Phase 2 Dependencies

- `requirements.txt`: Core FastAPI, Pydantic, Celery, Redis, PostgreSQL/pgvector, MinIO, Pillow, Pytest, Ruff (installed in `.venv`).
- `requirements-ml.txt`: Heavy ML/vision/audio libraries (`sentence-transformers`, `paddleocr`, `faster-whisper`, `opencv-python-headless`, LLM SDKs) kept separate for Phase 2.
