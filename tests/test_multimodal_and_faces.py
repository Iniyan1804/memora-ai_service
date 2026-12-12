import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import fitz
import numpy as np
import pytest
from docx import Document
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.features.ingestion.document_describer import (
    CorruptedDocumentError,
    describe_document_bytes,
)
from app.features.ingestion.router import describe_document
from app.features.transcription.audio_describer import AudioDescriber, CorruptedAudioError
from app.features.transcription.router import describe_audio
from app.features.vision.captioner import FlorenceImageCaptioner
from app.features.vision.detector import CorruptedImageError
from app.features.vision.face_benchmark import (
    LabeledFaceSample,
    evaluate_clustering_thresholds,
)
from app.features.vision.face_detector import InsightFaceDetector
from app.features.vision.router import (
    describe_video,
    detect_faces,
    detect_video_faces,
    extract_video_thumbnail,
    transcode_video,
)
from app.features.vision.video_describer import describe_video_content
from app.features.vision.video_transcoder import (
    extract_video_thumbnail_jpeg,
    transcode_to_browser_mp4,
)


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(110, 140, 175)).save(buf, format="PNG")
    return buf.getvalue()


def _make_temp_mp4(tmp_path: Path) -> Path:
    vid_path = tmp_path / "sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (160, 120))
    for i in range(15):
        frame = np.full((120, 160, 3), fill_value=(40 + i * 5, 90, 140), dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return vid_path


@dataclass
class _FakeFaceObj:
    bbox: list[float]
    det_score: float
    normed_embedding: np.ndarray


class _FakeFaceApp:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def get(self, bgr_image: np.ndarray) -> list[_FakeFaceObj]:
        if self.should_fail:
            raise RuntimeError("insightface crash")
        return [
            _FakeFaceObj(
                bbox=[40.0, 30.0, 150.0, 140.0],
                det_score=0.95,
                normed_embedding=np.array([0.8, 0.6, 0.0], dtype=np.float32),
            ),
            # Too small (< min size) -> filtered out cleanly
            _FakeFaceObj(
                bbox=[10.0, 10.0, 22.0, 22.0],
                det_score=0.91,
                normed_embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            ),
        ]


def test_describe_document_handles_pdf_docx_txt_and_corrupted() -> None:
    # PDF via PyMuPDF
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text((72, 72), "Mysore Trip Itinerary. Visiting the palace courtyard on Saturday.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    pdf_res = describe_document_bytes(pdf_bytes, file_name="mysore.pdf", mime_type="application/pdf")
    assert pdf_res.media_category == "DOCUMENT"
    assert "Mysore Trip Itinerary" in pdf_res.short_caption
    assert "palace courtyard" in pdf_res.detailed_description

    # DOCX via python-docx
    docx_buf = io.BytesIO()
    d = Document()
    d.add_paragraph("Project Expo Notes: Hardware prototype testing at PSG College.")
    d.save(docx_buf)
    docx_res = describe_document_bytes(docx_buf.getvalue(), file_name="expo.docx")
    assert docx_res.media_category == "DOCUMENT"
    assert "Project Expo Notes" in docx_res.short_caption

    # Plain TXT
    txt_res = describe_document_bytes(b"Grocery list: apples, bread, coffee beans.", file_name="list.txt")
    assert "Grocery list" in txt_res.short_caption

    # Corrupted PDF via router -> HTTP 422
    with pytest.raises(CorruptedDocumentError):
        describe_document_bytes(b"", file_name="empty.pdf")

    bad_upload = UploadFile(filename="broken.pdf", file=io.BytesIO(b"not-a-pdf"))
    with pytest.raises(HTTPException) as exc:
        describe_document(file=bad_upload)
    assert exc.value.status_code == 422


def test_describe_video_and_detect_video_faces(tmp_path: Path, monkeypatch) -> None:
    vid_path = _make_temp_mp4(tmp_path)

    class _MockProc:
        def __call__(self, text: str, images: Image.Image, return_tensors: str = "pt") -> dict[str, Any]:
            return {"input_ids": text, "pixel_values": images.size}

        def batch_decode(self, ids: list[str], skip_special_tokens: bool = False) -> list[str]:
            return ids

        def post_process_generation(self, text: str, task: str, image_size: tuple[int, int]) -> dict[str, str]:
            return {task: "People walking across an outdoor courtyard."}

    class _TensorLike:
        def to(self, *args: Any, **kwargs: Any) -> "_TensorLike":
            return self

    class _FakeProcWrap(_MockProc):
        def __call__(self, text: str, images: Image.Image, return_tensors: str = "pt") -> dict[str, Any]:
            return {"input_ids": _TensorLike(), "pixel_values": _TensorLike()}

    class _FakeModel:
        def generate(self, **kwargs: Any) -> list[str]:
            return ["caption"]

    fake_captioner = FlorenceImageCaptioner(
        model_id="microsoft/Florence-2-base",
        loader=lambda _: (_FakeModel(), _FakeProcWrap(), "cpu", None),
    )
    monkeypatch.setattr("app.features.vision.video_describer.default_captioner", fake_captioner)

    vid_res = describe_video_content(file_path=str(vid_path), file_name="sample.mp4")
    assert vid_res.media_category == "VIDEO"
    assert "courtyard" in vid_res.short_caption.lower()
    assert "[0:00]" in vid_res.detailed_description

    bad_vid_upload = UploadFile(filename="broken.mp4", file=io.BytesIO(b"not-a-video"))
    with pytest.raises(HTTPException) as bad_exc:
        describe_video(file=bad_vid_upload)
    assert bad_exc.value.status_code == 422

    # Video faces
    fake_face_detector = InsightFaceDetector(loader=lambda _: (_FakeFaceApp(), "cuda"))
    monkeypatch.setattr("app.features.vision.router.default_face_detector", fake_face_detector)
    face_res = detect_video_faces(file_path=str(vid_path), file_name="sample.mp4")
    assert face_res.model_name == "buffalo_l"
    assert len(face_res.faces) == 1
    assert face_res.faces[0].frame_time_seconds is not None


def test_transcode_video_produces_browser_h264_mp4(tmp_path: Path) -> None:
    vid_path = _make_temp_mp4(tmp_path)
    mp4_bytes = transcode_to_browser_mp4(file_path=str(vid_path), file_name="sample.mp4")
    assert len(mp4_bytes) > 100
    assert b"ftyp" in mp4_bytes[:32]

    resp = transcode_video(file_path=str(vid_path), file_name="sample.mp4")
    assert resp.media_type == "video/mp4"
    assert len(resp.body) > 100

    bad_upload = UploadFile(filename="bad.mp4", file=io.BytesIO(b"corrupt"))
    with pytest.raises(HTTPException) as bad_exc:
        transcode_video(file=bad_upload)
    assert bad_exc.value.status_code == 422

    jpeg_bytes = extract_video_thumbnail_jpeg(file_path=str(vid_path), file_name="sample.mp4")
    assert jpeg_bytes[:2] == b"\xff\xd8"

    thumb_resp = extract_video_thumbnail(file_path=str(vid_path), file_name="sample.mp4")
    assert thumb_resp.media_type == "image/jpeg"
    assert thumb_resp.body[:2] == b"\xff\xd8"

    bad_thumb_upload = UploadFile(filename="bad.mp4", file=io.BytesIO(b"corrupt"))
    with pytest.raises(HTTPException) as bad_thumb_exc:
        extract_video_thumbnail(file=bad_thumb_upload)
    assert bad_thumb_exc.value.status_code == 422

    # Video + audio container transcodes both H.264 video and AAC audio with accurate duration
    av_path = tmp_path / "av_clip.mkv"
    with av.open(str(av_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=24)
        v_stream.width = 320
        v_stream.height = 240
        v_stream.pix_fmt = "yuv420p"
        a_stream = container.add_stream("mp3", rate=44100)
        for i in range(24):
            v_frame = av.VideoFrame.from_ndarray(
                np.full((240, 320, 3), i * 8, dtype=np.uint8),
                format="rgb24",
            ).reformat(format="yuv420p")
            for pkt in v_stream.encode(v_frame):
                container.mux(pkt)
        for _ in range(20):
            a_frame = av.AudioFrame.from_ndarray(
                np.zeros((1, 1152), dtype=np.float32),
                format="fltp",
                layout="mono",
            )
            a_frame.sample_rate = 44100
            for pkt in a_stream.encode(a_frame):
                container.mux(pkt)
        for pkt in v_stream.encode(None):
            container.mux(pkt)
        for pkt in a_stream.encode(None):
            container.mux(pkt)

    av_out = transcode_to_browser_mp4(file_path=str(av_path), file_name="av_clip.mkv")
    with av.open(io.BytesIO(av_out)) as out_container:
        stream_info = [(s.type, s.codec_context.name) for s in out_container.streams]
        assert ("video", "h264") in stream_info
        assert ("audio", "aac") in stream_info
        out_vid = out_container.streams.video[0]
        assert out_vid.duration is not None and out_vid.time_base is not None
        assert 0.8 <= float(out_vid.duration * out_vid.time_base) <= 1.3


def test_face_detector_image_crop_and_router_errors(monkeypatch) -> None:
    detector = InsightFaceDetector(loader=lambda _: (_FakeFaceApp(), "cuda"))
    res = detector.detect_from_image_bytes(_make_png_bytes(320, 240))
    assert res.device == "cuda"
    assert len(res.faces) == 1
    face = res.faces[0]
    assert face.confidence == 0.95
    assert len(face.embedding) == 3
    assert len(face.crop_jpeg_base64) > 10

    with pytest.raises(CorruptedImageError):
        detector.detect_from_image_bytes(b"invalid-bytes")

    monkeypatch.setattr("app.features.vision.router.default_face_detector", detector)
    ok_upload = UploadFile(filename="group.png", file=io.BytesIO(_make_png_bytes()))
    ok_resp = detect_faces(file=ok_upload)
    assert len(ok_resp.faces) == 1

    monkeypatch.setattr(
        "app.features.vision.router.default_face_detector",
        InsightFaceDetector(loader=lambda _: (_FakeFaceApp(should_fail=True), "cpu")),
    )
    err_upload = UploadFile(filename="group.png", file=io.BytesIO(_make_png_bytes()))
    with pytest.raises(HTTPException) as srv_exc:
        detect_faces(file=err_upload)
    assert srv_exc.value.status_code == 503


def test_video_face_detection_and_clustering_benchmark(tmp_path: Path) -> None:
    vid_path = _make_temp_mp4(tmp_path)

    class _MultiPersonVideoApp:
        def get(self, _bgr: np.ndarray) -> list[_FakeFaceObj]:
            return [
                _FakeFaceObj(
                    bbox=[30.0, 20.0, 100.0, 95.0],
                    det_score=0.94,
                    normed_embedding=np.array([0.99, 0.14, 0.0], dtype=np.float32),
                ),
                _FakeFaceObj(
                    bbox=[90.0, 25.0, 150.0, 90.0],
                    det_score=0.90,
                    normed_embedding=np.array([0.0, 0.12, 0.99], dtype=np.float32),
                ),
            ]

    detector = InsightFaceDetector(loader=lambda _: (_MultiPersonVideoApp(), "cpu"))
    vid_res = detector.detect_from_video(file_path=str(vid_path), file_name="sample.mp4")
    assert len(vid_res.faces) == 2
    assert all(f.frame_time_seconds is not None for f in vid_res.faces)

    # Quantitative accuracy sweep across similarity thresholds
    samples = [
        LabeledFaceSample("Arjun", [0.98, 0.18, 0.0, 0.0], quality_score=0.92),
        LabeledFaceSample("Arjun", [0.95, 0.30, 0.0, 0.0], quality_score=0.84),
        LabeledFaceSample("Arjun", [0.91, 0.39, 0.12, 0.0], quality_score=0.30),  # lower-quality angle
        LabeledFaceSample("Priya", [0.0, 0.10, 0.98, 0.17], quality_score=0.90),
        LabeledFaceSample("Priya", [0.0, 0.15, 0.96, 0.24], quality_score=0.86),
        LabeledFaceSample("Vikram", [0.42, 0.0, 0.0, 0.91], quality_score=0.88),
    ]
    metrics = evaluate_clustering_thresholds(samples, thresholds=[0.40, 0.50, 0.60])
    at_50 = next(m for m in metrics if m.threshold == 0.50)
    assert at_50.false_merges == 0
    assert at_50.cluster_purity == 1.0
    assert at_50.pairwise_f1 >= 0.95


def test_audio_describer_and_router(tmp_path: Path, monkeypatch) -> None:
    @dataclass
    class _Seg:
        start: float
        text: str

    @dataclass
    class _Info:
        duration: float
        language: str

    class _FakeWhisper:
        def transcribe(self, path: str, vad_filter: bool = True) -> tuple[list[_Seg], _Info]:
            return [_Seg(start=1.2, text="Hello from Mysore station.")], _Info(duration=8.4, language="en")

    describer = AudioDescriber(model_size="base", loader=lambda _: (_FakeWhisper(), "cuda"))
    audio_file = tmp_path / "memo.wav"
    audio_file.write_bytes(b"RIFF....")
    res = describer.describe_audio(file_path=str(audio_file), file_name="memo.wav")
    assert res.media_category == "AUDIO"
    assert res.device == "cuda"
    assert "Hello from Mysore station" in res.short_caption

    with pytest.raises(CorruptedAudioError):
        describer.describe_audio(audio_bytes=b"", file_path=None)

    monkeypatch.setattr("app.features.transcription.router.default_audio_describer", describer)
    bad_upload = UploadFile(filename="empty.mp3", file=io.BytesIO(b""))
    with pytest.raises(HTTPException) as bad_exc:
        describe_audio(file=bad_upload)
    assert bad_exc.value.status_code == 422

    def _broken(_size: str) -> tuple[Any, str]:
        raise RuntimeError("whisper missing")

    monkeypatch.setattr(
        "app.features.transcription.router.default_audio_describer",
        AudioDescriber(loader=_broken),
    )
    ok_upload = UploadFile(filename="voice.wav", file=io.BytesIO(b"RIFF1234"))
    with pytest.raises(HTTPException) as srv_exc:
        describe_audio(file=ok_upload)
    assert srv_exc.value.status_code == 503
