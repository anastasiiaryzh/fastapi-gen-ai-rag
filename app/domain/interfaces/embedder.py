from abc import ABC, abstractmethod


class EmbedderRepository(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...
