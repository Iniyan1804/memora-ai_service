import io
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import settings
from app.features.vision.schemas import DetectedObjectItem, ObjectDetectionResponse

logger = logging.getLogger(__name__)

_MAX_IMAGE_BYTES = 100 * 1024 * 1024  # 100 MB guard

_CATEGORY_MAP: dict[str, str] = {
    "person": "people",
    "bicycle": "vehicles",
    "car": "vehicles",
    "motorcycle": "vehicles",
    "airplane": "vehicles",
    "bus": "vehicles",
    "train": "vehicles",
    "truck": "vehicles",
    "boat": "vehicles",
    "bird": "animals",
    "cat": "animals",
    "dog": "animals",
    "horse": "animals",
    "sheep": "animals",
    "cow": "animals",
    "elephant": "animals",
    "bear": "animals",
    "zebra": "animals",
    "giraffe": "animals",
    "banana": "food",
    "apple": "food",
    "sandwich": "food",
    "orange": "food",
    "broccoli": "food",
    "carrot": "food",
    "hot dog": "food",
    "pizza": "food",
    "donut": "food",
    "cake": "food",
    "chair": "furniture",
    "couch": "furniture",
    "potted plant": "furniture",
    "bed": "furniture",
    "dining table": "furniture",
    "toilet": "furniture",
    "tv": "electronics",
    "laptop": "electronics",
    "mouse": "electronics",
    "remote": "electronics",
    "keyboard": "electronics",
    "cell phone": "electronics",
    "microwave": "appliances",
    "oven": "appliances",
    "toaster": "appliances",
    "sink": "appliances",
    "refrigerator": "appliances",
    "traffic light": "outdoor",
    "fire hydrant": "outdoor",
    "stop sign": "outdoor",
    "parking meter": "outdoor",
    "bench": "outdoor",
    "building": "buildings",
    "house": "buildings",
    "skyscraper": "buildings",
    "tower": "buildings",
}


class CorruptedImageError(ValueError):
    """Raised when an input image cannot be decoded safely."""


class DetectionServiceError(RuntimeError):
    """Raised when the underlying YOLO inference fails."""


def categorize_label(label: str) -> str:
    return _CATEGORY_MAP.get(label.strip().lower(), "objects")


def decode_image_safely(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise CorruptedImageError("Empty image payload")
    if len(image_bytes) > _MAX_IMAGE_BYTES:
        raise CorruptedImageError("Image payload exceeds 100 MB limit")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        if rgb.width <= 0 or rgb.height <= 0:
            raise CorruptedImageError("Image has invalid dimensions")
        return rgb
    except CorruptedImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CorruptedImageError(f"Corrupted or unreadable image file: {exc}") from exc


class YoloObjectDetector:
    """Thread-safe wrapper around Ultralytics YOLO inference."""

    def __init__(
        self,
        model_name: str | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_name = model_name or settings.yolo_model_name
        self._model_loader = model_loader
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                if self._model_loader is not None:
                    self._model = self._model_loader(self.model_name)
                else:
                    config_dir = Path(__file__).resolve().parents[3] / "data" / "ultralytics"
                    config_dir.mkdir(parents=True, exist_ok=True)
                    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
                    from ultralytics import YOLO

                    self._model = YOLO(self.model_name)
                return self._model
            except Exception as exc:
                logger.exception("Failed to initialize YOLO model %s", self.model_name)
                raise DetectionServiceError(f"Failed to load YOLO model '{self.model_name}': {exc}") from exc

    def detect_from_bytes(
        self,
        image_bytes: bytes,
        confidence_threshold: float | None = None,
        max_detections: int | None = None,
    ) -> ObjectDetectionResponse:
        img = decode_image_safely(image_bytes)
        conf = (
            confidence_threshold
            if confidence_threshold is not None
            else settings.yolo_confidence_threshold
        )
        max_det = max_detections if max_detections is not None else settings.yolo_max_detections

        started = time.perf_counter()
        model = self._get_model()

        try:
            results = model.predict(
                source=img,
                conf=conf,
                iou=settings.yolo_iou_threshold,
                max_det=max_det,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("YOLO inference error for %s", self.model_name)
            raise DetectionServiceError(f"Object detection inference failed: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        detections: list[DetectedObjectItem] = []

        if results:
            first = results[0]
            names: dict[int, str] = getattr(first, "names", None) or getattr(model, "names", {}) or {}
            boxes = getattr(first, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_list = _to_list(boxes.xyxy)
                conf_list = _to_list(boxes.conf)
                cls_list = _to_list(boxes.cls)

                w = float(img.width)
                h = float(img.height)

                for coords, score, cls_idx in zip(xyxy_list, conf_list, cls_list):
                    label = str(names.get(int(cls_idx), f"class_{int(cls_idx)}")).strip()
                    score_val = max(0.0, min(1.0, float(score)))
                    x1 = max(0.0, min(w, float(coords[0])))
                    y1 = max(0.0, min(h, float(coords[1])))
                    x2 = max(x1, min(w, float(coords[2])))
                    y2 = max(y1, min(h, float(coords[3])))

                    detections.append(
                        DetectedObjectItem(
                            label=label,
                            category=categorize_label(label),
                            confidence=round(score_val, 4),
                            bbox_x1=round(x1, 2),
                            bbox_y1=round(y1, 2),
                            bbox_x2=round(x2, 2),
                            bbox_y2=round(y2, 2),
                            norm_x1=round(x1 / w, 4),
                            norm_y1=round(y1 / h, 4),
                            norm_x2=round(x2 / w, 4),
                            norm_y2=round(y2 / h, 4),
                        )
                    )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return ObjectDetectionResponse(
            model_name=self.model_name,
            image_width=img.width,
            image_height=img.height,
            processing_time_ms=elapsed_ms,
            detections=detections,
        )


def _to_list(tensor_or_seq: Any) -> list[Any]:
    if hasattr(tensor_or_seq, "tolist"):
        return tensor_or_seq.tolist()
    return list(tensor_or_seq)


default_detector = YoloObjectDetector()
