import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
from PIL import Image


class CorruptedVideoError(ValueError):
    """Raised when a video file cannot be opened or contains no readable frames."""


@contextmanager
def _resolved_video_path(
    file_path: str | None = None,
    video_bytes: bytes | None = None,
    file_name: str = "video.mp4",
) -> Iterator[Path]:
    if file_path:
        candidate = Path(file_path)
        if candidate.is_file():
            yield candidate
            return

    if not video_bytes:
        raise CorruptedVideoError("Video payload is empty and local path is unavailable.")

    suffix = Path(file_name).suffix or ".mp4"
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="dmr_vid_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(video_bytes)
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def sample_video_frames(
    video_bytes: bytes | None = None,
    file_path: str | None = None,
    file_name: str = "video.mp4",
    max_frames: int = 4,
) -> tuple[list[tuple[float, Image.Image]], int, int]:
    """Sample evenly spaced RGB frames (timestamp_seconds, PIL.Image) from a video."""
    with _resolved_video_path(file_path=file_path, video_bytes=video_bytes, file_name=file_name) as p:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise CorruptedVideoError("Unable to open video container.")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0:
                fps = 24.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            count = max(1, max_frames)
            if total_frames > 0:
                ratios = [0.15, 0.40, 0.65, 0.85] if count == 4 else [
                    (i + 0.5) / count for i in range(count)
                ]
                indices = sorted({min(total_frames - 1, max(0, int(total_frames * r))) for r in ratios})
            else:
                indices = [0]

            sampled: list[tuple[float, Image.Image]] = []
            for frame_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sampled.append((round(frame_idx / fps, 1), Image.fromarray(rgb)))

            if not sampled:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise CorruptedVideoError("No decodable frames found in video.")
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                sampled.append((0.0, Image.fromarray(rgb)))

            return sampled, width, height
        finally:
            cap.release()
