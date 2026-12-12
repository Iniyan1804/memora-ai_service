from pydantic import BaseModel, ConfigDict, Field


class DetectedObjectItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    label: str
    category: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_x1: float = Field(serialization_alias="bboxX1")
    bbox_y1: float = Field(serialization_alias="bboxY1")
    bbox_x2: float = Field(serialization_alias="bboxX2")
    bbox_y2: float = Field(serialization_alias="bboxY2")
    norm_x1: float = Field(ge=0.0, le=1.0, serialization_alias="normX1")
    norm_y1: float = Field(ge=0.0, le=1.0, serialization_alias="normY1")
    norm_x2: float = Field(ge=0.0, le=1.0, serialization_alias="normX2")
    norm_y2: float = Field(ge=0.0, le=1.0, serialization_alias="normY2")


class ObjectDetectionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_name: str = Field(serialization_alias="modelName")
    image_width: int = Field(serialization_alias="imageWidth")
    image_height: int = Field(serialization_alias="imageHeight")
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")
    detections: list[DetectedObjectItem]


class ImageDescriptionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_name: str = Field(serialization_alias="modelName")
    provider: str = "local-florence-2"
    device: str
    short_caption: str = Field(serialization_alias="shortCaption")
    detailed_description: str = Field(serialization_alias="detailedDescription")
    is_ai_generated: bool = Field(default=True, serialization_alias="isAiGenerated")
    image_width: int = Field(serialization_alias="imageWidth")
    image_height: int = Field(serialization_alias="imageHeight")
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")


class MediaDescriptionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    media_category: str = Field(serialization_alias="mediaCategory")
    model_name: str = Field(serialization_alias="modelName")
    provider: str
    device: str
    short_caption: str = Field(serialization_alias="shortCaption")
    detailed_description: str = Field(serialization_alias="detailedDescription")
    is_ai_generated: bool = Field(default=True, serialization_alias="isAiGenerated")
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")


class DetectedFaceItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    bbox_x1: float = Field(serialization_alias="bboxX1")
    bbox_y1: float = Field(serialization_alias="bboxY1")
    bbox_x2: float = Field(serialization_alias="bboxX2")
    bbox_y2: float = Field(serialization_alias="bboxY2")
    norm_x1: float = Field(ge=0.0, le=1.0, serialization_alias="normX1")
    norm_y1: float = Field(ge=0.0, le=1.0, serialization_alias="normY1")
    norm_x2: float = Field(ge=0.0, le=1.0, serialization_alias="normX2")
    norm_y2: float = Field(ge=0.0, le=1.0, serialization_alias="normY2")
    confidence: float = Field(ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, serialization_alias="qualityScore")
    embedding: list[float]
    crop_jpeg_base64: str = Field(serialization_alias="cropJpegBase64")
    frame_time_seconds: float | None = Field(default=None, serialization_alias="frameTimeSeconds")


class FaceDetectionResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_name: str = Field(serialization_alias="modelName")
    device: str
    image_width: int = Field(serialization_alias="imageWidth")
    image_height: int = Field(serialization_alias="imageHeight")
    processing_time_ms: float = Field(serialization_alias="processingTimeMs")
    faces: list[DetectedFaceItem]
