from abc import ABC, abstractmethod
from typing import List

from app.domain.entities.chunk import Chunk


class VectorStoreRepository(ABC):
    @property
    @abstractmethod
    def collection_name(self) -> str: ...

    @abstractmethod
    def create_collection(self) -> None: ...

    @abstractmethod
    def store(self, chunks: List[Chunk], embeddings: List[List[float]]) -> None: ...

    @abstractmethod
    def search(self, query_vector: List[float], top_k: int = 5) -> List[Chunk]: ...

    @abstractmethod
    def count(self) -> int: ...
