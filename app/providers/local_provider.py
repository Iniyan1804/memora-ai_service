from app.providers.base import AIProvider


class LocalModelProvider(AIProvider):
    async def analyze_image(self, image_bytes: bytes, prompt: str) -> str:
        raise NotImplementedError("Local vision provider not yet implemented")

    async def generate_text(self, prompt: str) -> str:
        raise NotImplementedError("Local text provider not yet implemented")
