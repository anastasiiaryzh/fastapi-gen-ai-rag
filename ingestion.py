import os

from app.infrastructure.chunker.pdf_chunker import PdfChunker
from app.infrastructure.embedder.fastembed_embedder import FastEmbedEmbedder
from app.infrastructure.vector_store.qdrant_store import QdrantStore
from app.core.config import settings


def fast_ingest(pdf_path: str, source :str, collection_name: str) -> None:
    embedder = FastEmbedEmbedder()

    loader = PdfChunker()
    chunks = loader.load_and_chunk(pdf_path)
    payloads = [{"text": chunk, "source": source} for chunk in chunks]

    print(f"Embedding {len(chunks)} chunks...")
    vectors = embedder.embed(chunks)

    store = QdrantStore(url=settings.qdrant_url, collection_name=collection_name)
    store.create_collection()
    store.store(vectors=vectors, payloads=payloads)

    print(f"Done! Indexed {len(chunks)} chunks into '{collection_name}'.")


base_path = os.path.dirname(os.path.abspath(__file__))

pdf1 = os.path.join(base_path, "app", "data", "Annual_report", "KPN Jaarverslag.pdf")
pdf2 = os.path.join(base_path, "app", "data", "HR_CLA", "KPN CLA 2024-2025 EN apr 2024.pdf")

fast_ingest(pdf1, "KPN integrated annual report 2024", "kpn_annual_report")
fast_ingest(pdf2, "KPN CLA 2024-2025", "kpn_recruitment")
