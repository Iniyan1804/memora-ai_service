from abc import ABC, abstractmethod


class AIProvider(ABC):
    """Base interface for swappable vision and text LLM providers."""

    @abstractmethod
    async def analyze_image(self, image_bytes: bytes, prompt: str) -> str:
        """Analyze an image with a vision-capable model."""

    @abstractmethod
    async def generate_text(self, prompt: str) -> str:
        """Generate structured text or reasoning output."""
