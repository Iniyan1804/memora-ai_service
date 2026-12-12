from app.providers.base import AIProvider


class OpenAIProvider(AIProvider):
    async def analyze_image(self, image_bytes: bytes, prompt: str) -> str:
        raise NotImplementedError("OpenAI vision provider not yet implemented")

    async def generate_text(self, prompt: str) -> str:
        raise NotImplementedError("OpenAI text provider not yet implemented")
