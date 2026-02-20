from app.application.use_cases.ingest import IngestUseCase
from app.application.use_cases.rag import RAGUseCase
from app.core.config import settings
from app.infrastructure.chunker.pdf_chunker import PdfChunker
from app.infrastructure.embedder.fastembed_embedder import FastEmbedEmbedder
from app.infrastructure.scraper.web_scraper import WebScraper
from app.infrastructure.vector_store.qdrant_store import QdrantStore

_stores = [
    QdrantStore(url=settings.qdrant_url, collection_name=collection)
    for collection in dict.fromkeys(doc.collection for doc in settings.seed_documents)
]
_rag_use_case = RAGUseCase(
    embedder=FastEmbedEmbedder(),
    stores=_stores,
    scraper=WebScraper(),
    gpt_deployment=settings.gpt_deployment,
    azure_endpoint=settings.endpoint,
    api_version=settings.api_version,
    api_key=settings.api_key,
    mine_domains=settings.mine_domains,
)


def get_rag_use_case() -> RAGUseCase:
    return _rag_use_case


def get_ingest_use_case(collection_name: str) -> IngestUseCase:
    store = QdrantStore(url=settings.qdrant_url, collection_name=collection_name)
    return IngestUseCase(
        loader=PdfChunker(),
        embedder=FastEmbedEmbedder(),
        store=store,
    )
