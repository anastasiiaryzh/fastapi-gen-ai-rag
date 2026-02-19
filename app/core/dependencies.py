from openai import AzureOpenAI
from llama_index.embeddings.azure_openai import AzureOpenAIEmbedding

from app.core.config import settings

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

