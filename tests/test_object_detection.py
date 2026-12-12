import io
from dataclasses import dataclass

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.features.vision.detector import (
    CorruptedImageError,
    YoloObjectDetector,
    categorize_label,
)
from app.features.vision.router import detect_objects
from app.features.vision.router import router as vision_router


@dataclass
class _FakeBoxes:
    xyxy: list[list[float]]
    conf: list[float]
    cls: list[int]

    def __len__(self) -> int:
        return len(self.cls)


class _FakeResult:
    def __init__(self) -> None:
        self.names = {0: "person", 1: "bicycle", 2: "car", 16: "dog", 53: "pizza", 56: "chair"}
        self.boxes = _FakeBoxes(
            xyxy=[
                [10.0, 20.0, 110.0, 220.0],
                [120.0, 40.0, 280.0, 200.0],
                [5.0, 150.0, 85.0, 230.0],
            ],
            conf=[0.9234, 0.8511, 0.782],
            cls=[0, 2, 1],
        )


class _FakeYoloModel:
    def __init__(self) -> None:
        self.names = {0: "person", 1: "bicycle", 2: "car"}

    def predict(self, **kwargs):  # type: ignore[no-untyped-def]
        return [_FakeResult()]


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 150, 180)).save(buf, format="PNG")
    return buf.getvalue()


def test_detector_extracts_multiple_objects_and_normalizes_boxes() -> None:
    detector = YoloObjectDetector(model_name="yolov8n-test", model_loader=lambda _: _FakeYoloModel())
    res = detector.detect_from_bytes(_make_png_bytes(320, 240))

    assert res.model_name == "yolov8n-test"
    assert res.image_width == 320
    assert res.image_height == 240
    assert len(res.detections) == 3

    first = res.detections[0]
    assert first.label == "person"
    assert first.category == "people"
    assert first.confidence == 0.9234
    assert first.bbox_x1 == 10.0
    assert first.bbox_y2 == 220.0
    assert 0.0 <= first.norm_x1 <= first.norm_x2 <= 1.0
    assert 0.0 <= first.norm_y1 <= first.norm_y2 <= 1.0

    labels = [d.label for d in res.detections]
    assert labels == ["person", "car", "bicycle"]
    assert categorize_label("dog") == "animals"
    assert categorize_label("pizza") == "food"
    assert categorize_label("chair") == "furniture"
    assert categorize_label("building") == "buildings"


def test_detector_rejects_corrupted_or_empty_image() -> None:
    detector = YoloObjectDetector(model_name="yolov8n-test", model_loader=lambda _: _FakeYoloModel())
    with pytest.raises(CorruptedImageError):
        detector.detect_from_bytes(b"")
    with pytest.raises(CorruptedImageError):
        detector.detect_from_bytes(b"not-a-valid-image-payload")


def test_router_detect_objects_handles_valid_and_corrupted_uploads(monkeypatch) -> None:
    fake_detector = YoloObjectDetector(model_name="yolov8n-test", model_loader=lambda _: _FakeYoloModel())
    monkeypatch.setattr("app.features.vision.router.default_detector", fake_detector)

    assert vision_router.prefix == "/api/v1/vision"

    # Empty / corrupted upload -> HTTP 422
    bad_upload = UploadFile(filename="broken.jpg", file=io.BytesIO(b"corrupt"))
    with pytest.raises(HTTPException) as exc_info:
        detect_objects(file=bad_upload, confidence=None, max_detections=None)
    assert exc_info.value.status_code == 422

    # Valid upload -> ObjectDetectionResponse
    ok_upload = UploadFile(filename="scene.png", file=io.BytesIO(_make_png_bytes(320, 240)))
    resp = detect_objects(file=ok_upload, confidence=None, max_detections=None)
    assert resp.model_name == "yolov8n-test"
    assert len(resp.detections) == 3
    assert resp.detections[0].label == "person"
    assert resp.detections[1].label == "car"
