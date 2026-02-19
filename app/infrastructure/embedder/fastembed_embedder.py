from fastembed import TextEmbedding

from app.core.config import settings
from app.domain.interfaces.embedder import EmbedderRepository


class FastEmbedEmbedder(EmbedderRepository):
    def __init__(self):
        self.model = TextEmbedding(settings.fastembed_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [embedding.tolist() for embedding in self.model.embed(texts)]
