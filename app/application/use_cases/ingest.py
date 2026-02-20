from app.domain.interfaces.document_loader import DocumentLoader
from app.domain.interfaces.embedder import Embedder
from app.domain.interfaces.vector_store import VectorStoreRepository


class IngestUseCase:
    def __init__(
        self,
        loader: DocumentLoader,
        embedder: Embedder,
        store: VectorStoreRepository,
    ) -> None:
        self._loader = loader
        self._embedder = embedder
        self._store = store

    def execute(self, file_path: str, source: str) -> int:
        self._store.create_collection()
        print(f"  Chunking {file_path} ...")
        chunks = self._loader.load_and_chunk(file_path, source)
        print(f"  Embedding {len(chunks)} chunks ...")
        embeddings = self._embedder.embed_documents([chunk.text for chunk in chunks])
        self._store.store(chunks=chunks, embeddings=embeddings)
        return len(chunks)
