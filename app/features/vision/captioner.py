import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from app.core.config import settings
from app.features.vision.detector import CorruptedImageError, decode_image_safely
from app.features.vision.schemas import ImageDescriptionResponse

logger = logging.getLogger(__name__)

CAPTION_PROMPT = "<CAPTION>"
DETAILED_CAPTION_PROMPT = "<DETAILED_CAPTION>"


class CaptioningServiceError(RuntimeError):
    """Raised when Florence-2 model loading or caption generation fails."""


def _select_device_and_dtype() -> tuple[str, Any]:
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def _default_florence_loader(model_id: str) -> tuple[Any, Any, str, Any]:
    cache_dir = Path(__file__).resolve().parents[3] / "data" / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))

    from transformers import AutoModelForCausalLM, AutoProcessor

    device, dtype = _select_device_and_dtype()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
            attn_implementation="eager",
        ).to(device)
    except Exception as exc:
        if device == "cuda":
            logger.warning("Failed loading Florence-2 on CUDA (%s); falling back to CPU.", exc)
            import torch

            torch.cuda.empty_cache()
            device = "cpu"
            dtype = torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(device)
        else:
            raise

    model.eval()
    return model, processor, device, dtype


class FlorenceImageCaptioner:
    """Singleton wrapper loading microsoft/Florence-2-base once at startup."""

    def __init__(
        self,
        model_id: str | None = None,
        provider: str | None = None,
        loader: Callable[[str], tuple[Any, Any, str, Any]] | None = None,
    ) -> None:
        self.model_id = model_id or settings.florence_model_id
        self.provider = provider or settings.florence_provider
        self._loader = loader
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def ensure_loaded(self) -> tuple[Any, Any, str, Any]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor, self._device, self._dtype

        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._model, self._processor, self._device, self._dtype
            try:
                loader = self._loader or _default_florence_loader
                model, processor, device, dtype = loader(self.model_id)
                self._model = model
                self._processor = processor
                self._device = device
                self._dtype = dtype
                logger.info("Loaded %s on %s", self.model_id, device)
                return self._model, self._processor, self._device, self._dtype
            except Exception as exc:
                logger.exception("Failed to initialize Florence-2 model %s", self.model_id)
                raise CaptioningServiceError(
                    f"Failed to load Florence-2 model '{self.model_id}': {exc}"
                ) from exc

    def describe_from_bytes(
        self,
        image_bytes: bytes,
        detail_level: str = "both",
    ) -> ImageDescriptionResponse:
        img = decode_image_safely(image_bytes)
        model, processor, device, dtype = self.ensure_loaded()
        started = time.perf_counter()

        level = (detail_level or "both").strip().lower()
        try:
            with self._infer_lock:
                short_caption = ""
                detailed_description = ""

                if level in ("both", "short"):
                    short_caption = self._run_task(model, processor, device, dtype, img, CAPTION_PROMPT)
                if level in ("both", "detailed"):
                    detailed_description = self._run_task(
                        model, processor, device, dtype, img, DETAILED_CAPTION_PROMPT
                    )
        except CorruptedImageError:
            raise
        except Exception as exc:
            if _is_cuda_oom(exc):
                logger.warning("CUDA OOM during Florence-2 inference; retrying on CPU fallback")
                return self._retry_on_cpu(img, level, started)
            logger.exception("Florence-2 inference failed")
            raise CaptioningServiceError(f"Image description inference failed: {exc}") from exc

        if not detailed_description and short_caption:
            detailed_description = short_caption
        if not short_caption and detailed_description:
            short_caption = detailed_description.split(".")[0].strip()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ImageDescriptionResponse(
            model_name=self.model_id,
            provider=self.provider,
            device=self._device,
            short_caption=short_caption,
            detailed_description=detailed_description,
            is_ai_generated=True,
            image_width=img.width,
            image_height=img.height,
            processing_time_ms=elapsed_ms,
        )

    def _run_task(
        self,
        model: Any,
        processor: Any,
        device: str,
        dtype: Any,
        image: Image.Image,
        task_prompt: str,
    ) -> str:
        import torch

        inputs = processor(text=task_prompt, images=image, return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)

        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=settings.florence_max_new_tokens,
                num_beams=3,
                do_sample=False,
            )

        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed = processor.post_process_generation(
            generated_text,
            task=task_prompt,
            image_size=(image.width, image.height),
        )
        raw_val = parsed.get(task_prompt, "") if isinstance(parsed, dict) else str(parsed)
        return str(raw_val).replace("<s>", "").replace("</s>", "").strip()

    def _retry_on_cpu(self, image: Image.Image, level: str, started: float) -> ImageDescriptionResponse:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            with self._lock:
                self._device = "cpu"
                self._dtype = torch.float32
                if self._model is not None and hasattr(self._model, "to"):
                    self._model = self._model.to(device="cpu", dtype=torch.float32)

            with self._infer_lock:
                short_caption = ""
                detailed_description = ""
                if level in ("both", "short"):
                    short_caption = self._run_task(
                        self._model, self._processor, self._device, self._dtype, image, CAPTION_PROMPT
                    )
                if level in ("both", "detailed"):
                    detailed_description = self._run_task(
                        self._model,
                        self._processor,
                        self._device,
                        self._dtype,
                        image,
                        DETAILED_CAPTION_PROMPT,
                    )
        except Exception as exc:
            raise CaptioningServiceError(f"GPU out of memory and CPU fallback failed: {exc}") from exc

        if not detailed_description and short_caption:
            detailed_description = short_caption
        if not short_caption and detailed_description:
            short_caption = detailed_description.split(".")[0].strip()

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ImageDescriptionResponse(
            model_name=self.model_id,
            provider=self.provider,
            device=self._device,
            short_caption=short_caption,
            detailed_description=detailed_description,
            is_ai_generated=True,
            image_width=image.width,
            image_height=image.height,
            processing_time_ms=elapsed_ms,
        )


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


default_captioner = FlorenceImageCaptioner()
