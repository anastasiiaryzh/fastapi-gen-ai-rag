from dataclasses import dataclass, field

from app.domain.interfaces.embedder import EmbedderRepository
from app.infrastructure.vector_store.qdrant_store import QdrantStore


@dataclass
class AgentDeps:
    embedder: EmbedderRepository
    stores: list[QdrantStore]
    sources: list[str] = field(default_factory=list)