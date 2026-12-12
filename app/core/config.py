from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Digital Memory Reconstruction AI Service"
    database_url: str = "postgresql://memory_user:change_me_postgres_password@localhost:5432/memory_engine"
    redis_url: str = "redis://localhost:6379/0"
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "change_me_minio_password"
    minio_bucket: str = "memories"
    ai_provider: str = "openai"
    embedding_model: str = "BAAI/bge-m3"
    yolo_model_name: str = "yolov8n.pt"
    yolo_confidence_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45
    yolo_max_detections: int = 100
    florence_model_id: str = "microsoft/Florence-2-base"
    florence_provider: str = "local-florence-2"
    florence_load_on_startup: bool = True
    florence_max_new_tokens: int = 256
    video_max_keyframes: int = 4
    video_face_max_keyframes: int = 16
    whisper_model_size: str = "base"
    face_model_name: str = "buffalo_l"
    face_min_confidence: float = 0.62
    face_min_size_px: int = 36


settings = Settings()
