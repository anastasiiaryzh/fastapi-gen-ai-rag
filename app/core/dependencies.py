from openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

from app.core.config import settings
from app.domain.services.agent import AgentService
from app.infrastructure.embedder.fastembed_embedder import FastEmbedEmbedder
from app.infrastructure.llm.llm_client import LLMClient
from app.infrastructure.vector_store.qdrant_store import QdrantStore

azure_openai_client = AzureOpenAI(
    api_key=settings.api_key,
    api_version=settings.api_version,
    azure_endpoint=settings.endpoint,
)

embed_model = AzureOpenAIEmbedding(
    model=settings.embedding_deployment,
    deployment_name=settings.embedding_deployment,
    api_key=settings.api_key,
    azure_endpoint=settings.endpoint,
    api_version=settings.api_version,
)

_llm_client = LLMClient(
    client=azure_openai_client,
    gpt_deployment=settings.gpt_deployment,
    embedding_deployment=settings.embedding_deployment,
)

_stores = [
    QdrantStore(url=settings.qdrant_url, collection_name="kpn_annual_report"),
    QdrantStore(url=settings.qdrant_url, collection_name="kpn_recruitment"),
]

_agent_service = AgentService(embedder=FastEmbedEmbedder(), stores=_stores)


def get_agent_service() -> AgentService:
    return _agent_service

