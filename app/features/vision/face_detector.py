import base64
import io
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.core.config import settings
from app.features.vision.detector import decode_image_safely
from app.features.vision.schemas import DetectedFaceItem, FaceDetectionResponse
from app.features.vision.video_utils import sample_video_frames

logger = logging.getLogger(__name__)


class FaceDetectionServiceError(RuntimeError):
    """Raised when InsightFace fails to initialize or run inference."""


def _register_torch_cuda_dlls() -> None:
    try:
        import torch

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except ImportError:
        pass


def _default_face_loader(model_name: str) -> tuple[Any, str]:
    _register_torch_cuda_dlls()
    root_dir = Path(__file__).resolve().parents[3] / "data" / "insightface"
    root_dir.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        try:
            app = FaceAnalysis(
                name=model_name,
                root=str(root_dir),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            app.prepare(ctx_id=0, det_size=(640, 640))
            return app, "cuda"
        except (RuntimeError, ValueError, OSError) as exc:
            logger.warning("InsightFace CUDA initialization fell back to CPU: %s", exc)

    app = FaceAnalysis(
        name=model_name,
        root=str(root_dir),
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app, "cpu"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _compute_quality_score(bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> float:
    h, w = bgr.shape[:2]
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    crop = bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    area_score = min(1.0, (ix2 - ix1) * (iy2 - iy1) / (160.0 * 160.0))
    sharp_score = min(1.0, sharpness / 250.0)
    return round(0.45 * area_score + 0.55 * sharp_score, 4)


def _crop_face_jpeg_base64(
    rgb_image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> str:
    w, h = rgb_image.size
    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * 0.25
    pad_y = bh * 0.25
    cx1 = max(0, round(x1 - pad_x))
    cy1 = max(0, round(y1 - pad_y))
    cx2 = min(w, round(x2 + pad_x))
    cy2 = min(h, round(y2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return ""
    crop = rgb_image.crop((cx1, cy1, cx2, cy2))
    crop.thumbnail((160, 160))
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _normalize_embedding(raw: Any) -> list[float]:
    arr = np.asarray(raw, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return [round(float(v), 6) for v in arr.tolist()]


class InsightFaceDetector:
    """Lazy singleton wrapper around InsightFace (RetinaFace + ArcFace buffalo_l)."""

    def __init__(
        self,
        model_name: str | None = None,
        loader: Callable[[str], tuple[Any, str]] | None = None,
    ) -> None:
        self.model_name = model_name or settings.face_model_name
        self._loader = loader
        self._app: Any = None
        self._device = "cpu"
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def ensure_loaded(self) -> tuple[Any, str]:
        if self._app is not None:
            return self._app, self._device
        with self._lock:
            if self._app is not None:
                return self._app, self._device
            try:
                loader = self._loader or _default_face_loader
                app, device = loader(self.model_name)
                self._app = app
                self._device = device
                logger.info("Loaded InsightFace (%s) on %s", self.model_name, device)
                return self._app, self._device
            except Exception as exc:
                raise FaceDetectionServiceError(
                    f"Failed to load InsightFace model '{self.model_name}': {exc}"
                ) from exc

    def _extract_faces_from_pil(
        self,
        rgb_image: Image.Image,
        frame_time_seconds: float | None = None,
    ) -> list[DetectedFaceItem]:
        app, _device = self.ensure_loaded()
        bgr = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
        w, h = rgb_image.size

        with self._infer_lock:
            try:
                raw_faces = app.get(bgr)
            except Exception as exc:
                raise FaceDetectionServiceError(f"Face inference failed: {exc}") from exc

        results: list[DetectedFaceItem] = []
        for face in raw_faces or []:
            conf = float(getattr(face, "det_score", 0.0))
            if conf < settings.face_min_confidence:
                continue
            bbox = getattr(face, "bbox", None)
            emb = getattr(face, "normed_embedding", None)
            if emb is None:
                emb = getattr(face, "embedding", None)
            if bbox is None or emb is None:
                continue

            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            if (x2 - x1) < settings.face_min_size_px or (y2 - y1) < settings.face_min_size_px:
                continue

            quality = _compute_quality_score(bgr, x1, y1, x2, y2)
            crop_b64 = _crop_face_jpeg_base64(rgb_image, x1, y1, x2, y2)
            results.append(
                DetectedFaceItem(
                    bbox_x1=round(x1, 2),
                    bbox_y1=round(y1, 2),
                    bbox_x2=round(x2, 2),
                    bbox_y2=round(y2, 2),
                    norm_x1=_clamp01(x1 / w) if w > 0 else 0.0,
                    norm_y1=_clamp01(y1 / h) if h > 0 else 0.0,
                    norm_x2=_clamp01(x2 / w) if w > 0 else 0.0,
                    norm_y2=_clamp01(y2 / h) if h > 0 else 0.0,
                    confidence=round(conf, 4),
                    quality_score=quality,
                    embedding=_normalize_embedding(emb),
                    crop_jpeg_base64=crop_b64,
                    frame_time_seconds=frame_time_seconds,
                )
            )
        results.sort(key=lambda item: (item.quality_score, item.confidence), reverse=True)
        return results

    def detect_from_image_bytes(self, image_bytes: bytes) -> FaceDetectionResponse:
        img = decode_image_safely(image_bytes)
        started = time.perf_counter()
        faces = self._extract_faces_from_pil(img, frame_time_seconds=None)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return FaceDetectionResponse(
            model_name=self.model_name,
            device=self._device,
            image_width=img.width,
            image_height=img.height,
            processing_time_ms=elapsed_ms,
            faces=faces,
        )

    def detect_from_video(
        self,
        video_bytes: bytes | None = None,
        file_path: str | None = None,
        file_name: str = "video.mp4",
    ) -> FaceDetectionResponse:
        started = time.perf_counter()
        frames, width, height = sample_video_frames(
            video_bytes=video_bytes,
            file_path=file_path,
            file_name=file_name,
            max_frames=settings.video_face_max_keyframes,
        )
        all_faces: list[DetectedFaceItem] = []
        for ts, frame in frames:
            all_faces.extend(self._extract_faces_from_pil(frame, frame_time_seconds=ts))

        # Prefer sharp, well-framed detections and dedup near-identical vectors within the clip
        deduped: list[DetectedFaceItem] = []
        for candidate in sorted(all_faces, key=lambda f: (f.quality_score, f.confidence), reverse=True):
            cand_vec = np.asarray(candidate.embedding, dtype=np.float32)
            duplicate = False
            for kept in deduped:
                sim = float(np.dot(cand_vec, np.asarray(kept.embedding, dtype=np.float32)))
                if sim >= 0.62:
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(candidate)

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return FaceDetectionResponse(
            model_name=self.model_name,
            device=self._device,
            image_width=width,
            image_height=height,
            processing_time_ms=elapsed_ms,
            faces=deduped,
        )


default_face_detector = InsightFaceDetector()
