from abc import ABC, abstractmethod
from typing import List


class LLMRepository(ABC):
    @abstractmethod
    def embed(self, text: str) -> List[float]: ...

    @abstractmethod
    def generate(self, system_prompt: str, context: str, question: str) -> str: ...
