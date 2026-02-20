from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    page_number: int
    chunk_id: str
