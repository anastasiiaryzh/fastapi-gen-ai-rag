import os

from app.application.use_cases.ingest import IngestUseCase
from app.core.config import settings
from app.infrastructure.chunker.pdf_chunker import PdfChunker
from app.infrastructure.embedder.fastembed_embedder import FastEmbedEmbedder
from app.infrastructure.vector_store.qdrant_store import QdrantStore

_base_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "../../.."))


def seed_if_empty() -> None:
    for doc in settings.seed_documents:
        store = QdrantStore(url=settings.qdrant_url, collection_name=doc.collection)
        store.create_collection()
        if store.count() > 0:
            print(f"Collection '{doc.collection}' already populated, skipping.")
            continue
        full_path = os.path.join(_base_path, doc.path)
        print(f"Seeding '{doc.collection}' from {doc.path} ...")
        use_case = IngestUseCase(
            loader=PdfChunker(),
            embedder=FastEmbedEmbedder(),
            store=store,
        )
        count = use_case.execute(full_path, doc.source)
        print(f"Done! Indexed {count} chunks into '{doc.collection}'.")
