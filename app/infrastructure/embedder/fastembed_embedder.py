from fastembed import TextEmbedding

from app.core.config import settings
from app.domain.interfaces.embedder import Embedder


class FastEmbedEmbedder(Embedder):
    def __init__(self):
        self.model = TextEmbedding(settings.embedding_deployment)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [embedding.tolist() for embedding in self.model.embed(texts)]
