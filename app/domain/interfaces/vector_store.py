from abc import ABC, abstractmethod
from typing import List

from qdrant_client.models import Document


class VectorStoreRepository(ABC):
    @abstractmethod
    def store(self, documents: List[Document], embeddings: List[List[float]]) -> None: ...

    @abstractmethod
    def search(self, query_vector: List[float], top_k: int) -> List[Document]: ...
