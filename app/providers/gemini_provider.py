from app.providers.base import AIProvider


class GeminiProvider(AIProvider):
    async def analyze_image(self, image_bytes: bytes, prompt: str) -> str:
        raise NotImplementedError("Gemini vision provider not yet implemented")

    async def generate_text(self, prompt: str) -> str:
        raise NotImplementedError("Gemini text provider not yet implemented")
