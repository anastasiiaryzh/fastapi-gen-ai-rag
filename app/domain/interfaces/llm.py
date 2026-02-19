from abc import ABC, abstractmethod


class LLMRepository(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def generate(self, system_prompt: str, context: str, question: str) -> str: ...
