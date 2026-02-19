from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.azure import AzureProvider

from app.api.v1.schemas.chat import ChatResponse
from app.core.config import settings
from app.domain.entities.agent_deps import AgentDeps
from app.domain.interfaces.embedder import EmbedderRepository
from app.infrastructure.vector_store.qdrant_store import QdrantStore

class AgentService:
    def __init__(self, embedder: EmbedderRepository, stores: list[QdrantStore]) -> None:
        self._embedder = embedder
        self._stores = stores

        model = OpenAIChatModel(
            settings.gpt_deployment,
            provider=AzureProvider(
                azure_endpoint=settings.endpoint,
                api_version=settings.api_version,
                api_key=settings.api_key,
            ),
        )

        self._agent: Agent[AgentDeps, str] = Agent(
            model=model,
            deps_type=AgentDeps,
            system_prompt=(
                "You are a helpful assistant that answers questions about KPN documents. "
                "You have separate search tools for each document source. "
                "Choose the most relevant source tool(s) based on the question before answering. "
                "If the context doesn't contain relevant information, say so honestly."
                "Return as human readable answer"
            ),
        )

        def _make_search_tool(store: QdrantStore):
            async def search(ctx: RunContext[AgentDeps], query: str) -> str:
                query_vector = ctx.deps.embedder.embed([query])[0]
                result = store.search(query_vector)
                ctx.deps.sources.extend(result["sources"])
                if not result["context"]:
                    return "No relevant documents found."
                return "\n\n---\n\n".join(result["context"])

            search.__name__ = f"search_{store.collection_name}"
            search.__doc__ = f"Search the {store.collection_name} collection for relevant context matching the query."
            return search

        for store in self._stores:
            self._agent.tool(_make_search_tool(store))

    async def answer(self, question: str) -> ChatResponse:
        deps = AgentDeps(embedder=self._embedder, stores=self._stores)
        result = await self._agent.run(question, deps=deps)
        return ChatResponse(answer=result.output, sources=list(set(deps.sources)))
