import io
from typing import Any

import pytest
import torch
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.features.vision.captioner import (
    CAPTION_PROMPT,
    DETAILED_CAPTION_PROMPT,
    CaptioningServiceError,
    FlorenceImageCaptioner,
)
from app.features.vision.detector import CorruptedImageError
from app.features.vision.router import describe_image


class _FakeTensor:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
        self.calls.append({"args": args, "kwargs": kwargs})
        return self


class _FakeProcessor:
    def __init__(self) -> None:
        self.prompts_seen: list[str] = []

    def __call__(self, text: str, images: Image.Image, return_tensors: str = "pt") -> dict[str, Any]:
        self.prompts_seen.append(text)
        return {
            "input_ids": _FakeTensor(text),
            "pixel_values": _FakeTensor((images.width, images.height)),
        }

    def batch_decode(self, generated_ids: list[str], skip_special_tokens: bool = False) -> list[str]:
        return generated_ids

    def post_process_generation(
        self,
        generated_text: str,
        task: str,
        image_size: tuple[int, int],
    ) -> dict[str, str]:
        if task == CAPTION_PROMPT:
            return {task: "<s>A brick building with trees in front.</s>"}
        return {
            task: (
                "<s>The image shows a brick building beside several green trees "
                "under a bright daytime sky.</s>"
            )
        }


class _FakeFlorenceModel:
    def __init__(self, fail_first_cuda_oom: bool = False, always_fail: bool = False) -> None:
        self.device_history: list[str] = []
        self.fail_first_cuda_oom = fail_first_cuda_oom
        self.always_fail = always_fail
        self.current_device = "cpu"

    def to(self, *args: Any, **kwargs: Any) -> "_FakeFlorenceModel":
        target = kwargs.get("device") or (args[0] if args else "cpu")
        self.current_device = str(target)
        self.device_history.append(self.current_device)
        return self

    def generate(self, input_ids: _FakeTensor, **kwargs: Any) -> list[str]:
        if self.always_fail:
            raise RuntimeError("inference crashed")
        if self.fail_first_cuda_oom and self.current_device == "cuda":
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return [str(input_ids.payload)]


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(110, 140, 175)).save(buf, format="PNG")
    return buf.getvalue()


def test_captioner_generates_short_and_detailed_captions_and_loads_once() -> None:
    load_calls = 0
    processor = _FakeProcessor()
    model = _FakeFlorenceModel()

    def fake_loader(model_id: str) -> tuple[Any, Any, str, Any]:
        nonlocal load_calls
        load_calls += 1
        return model, processor, "cpu", torch.float32

    captioner = FlorenceImageCaptioner(
        model_id="microsoft/Florence-2-base",
        provider="local-florence-2",
        loader=fake_loader,
    )

    first = captioner.describe_from_bytes(_make_png_bytes(400, 300), detail_level="both")
    second = captioner.describe_from_bytes(_make_png_bytes(640, 480), detail_level="short")

    assert load_calls == 1
    assert first.model_name == "microsoft/Florence-2-base"
    assert first.provider == "local-florence-2"
    assert first.device == "cpu"
    assert first.is_ai_generated is True
    assert first.short_caption == "A brick building with trees in front."
    assert (
        first.detailed_description
        == "The image shows a brick building beside several green trees under a bright daytime sky."
    )
    assert first.image_width == 400
    assert first.image_height == 300
    assert processor.prompts_seen == [CAPTION_PROMPT, DETAILED_CAPTION_PROMPT, CAPTION_PROMPT]
    assert second.short_caption == "A brick building with trees in front."


def test_captioner_falls_back_to_cpu_on_cuda_oom() -> None:
    processor = _FakeProcessor()
    model = _FakeFlorenceModel(fail_first_cuda_oom=True).to("cuda")

    captioner = FlorenceImageCaptioner(
        model_id="microsoft/Florence-2-base",
        loader=lambda _: (model, processor, "cuda", torch.float16),
    )

    res = captioner.describe_from_bytes(_make_png_bytes(), detail_level="both")
    assert res.device == "cpu"
    assert model.device_history[-1] == "cpu"
    assert res.short_caption != ""
    assert res.detailed_description != ""


def test_captioner_rejects_corrupted_images_and_raises_service_error_on_failure() -> None:
    captioner = FlorenceImageCaptioner(
        loader=lambda _: (_FakeFlorenceModel(), _FakeProcessor(), "cpu", torch.float32)
    )
    with pytest.raises(CorruptedImageError):
        captioner.describe_from_bytes(b"")
    with pytest.raises(CorruptedImageError):
        captioner.describe_from_bytes(b"corrupted-payload")

    failing_captioner = FlorenceImageCaptioner(
        loader=lambda _: (
            _FakeFlorenceModel(always_fail=True),
            _FakeProcessor(),
            "cpu",
            torch.float32,
        )
    )
    with pytest.raises(CaptioningServiceError):
        failing_captioner.describe_from_bytes(_make_png_bytes())


def test_router_describe_image_handles_success_corrupted_and_service_errors(monkeypatch) -> None:
    fake_captioner = FlorenceImageCaptioner(
        loader=lambda _: (_FakeFlorenceModel(), _FakeProcessor(), "cpu", torch.float32)
    )
    monkeypatch.setattr("app.features.vision.router.default_captioner", fake_captioner)

    ok_upload = UploadFile(filename="temple.png", file=io.BytesIO(_make_png_bytes(500, 350)))
    ok_resp = describe_image(file=ok_upload, detail_level="both")
    assert ok_resp.model_name == "microsoft/Florence-2-base"
    assert ok_resp.short_caption == "A brick building with trees in front."
    assert ok_resp.is_ai_generated is True

    bad_upload = UploadFile(filename="broken.png", file=io.BytesIO(b"not-an-image"))
    with pytest.raises(HTTPException) as bad_exc:
        describe_image(file=bad_upload, detail_level="both")
    assert bad_exc.value.status_code == 422

    def broken_loader(_: str) -> tuple[Any, Any, str, Any]:
        raise RuntimeError("model weights unavailable")

    monkeypatch.setattr(
        "app.features.vision.router.default_captioner",
        FlorenceImageCaptioner(loader=broken_loader),
    )
    err_upload = UploadFile(filename="good.png", file=io.BytesIO(_make_png_bytes()))
    with pytest.raises(HTTPException) as srv_exc:
        describe_image(file=err_upload, detail_level="both")
    assert srv_exc.value.status_code == 503
