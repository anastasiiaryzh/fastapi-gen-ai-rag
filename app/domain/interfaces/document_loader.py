from abc import ABC, abstractmethod

from app.domain.entities.chunk import Chunk


class DocumentLoader(ABC):
    @abstractmethod
    def load_and_chunk(self, path: str, source: str) -> list[Chunk]: ...
