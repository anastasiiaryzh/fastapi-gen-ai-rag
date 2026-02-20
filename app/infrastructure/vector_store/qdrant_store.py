from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import settings
from app.domain.entities.chunk import Chunk
from app.domain.interfaces.vector_store import VectorStoreRepository


class QdrantStore(VectorStoreRepository):
    def __init__(self, url: str, collection_name: str):
        self.client = QdrantClient(url=url)
        self._collection_name = collection_name

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def create_collection(self) -> None:
        if not self.client.collection_exists(collection_name=self._collection_name):
            self.client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_size, distance=Distance.COSINE
                ),
            )

    def store(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None:
        if not chunks:
            return
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=embedding,
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                },
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]
        self.client.upsert(collection_name=self._collection_name, points=points)

    def count(self) -> int:
        if not self.client.collection_exists(self._collection_name):
            return 0
        return self.client.count(collection_name=self._collection_name).count

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Chunk]:
        results = self.client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        chunks = []
        for r in results.points:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            if text:
                chunks.append(
                    Chunk(
                        text=text,
                        source=payload.get("source", ""),
                        page_number=payload.get("page_number", 0),
                        chunk_id=str(r.id),
                    )
                )
        return chunks
