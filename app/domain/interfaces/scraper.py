from abc import ABC, abstractmethod

from app.domain.entities.chunk import Chunk


class Scraper(ABC):
    @abstractmethod
    async def scrape_and_chunk(self, source: str) -> list[Chunk]: ...
