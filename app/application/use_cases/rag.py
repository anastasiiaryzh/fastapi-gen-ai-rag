from dataclasses import dataclass, field

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.azure import AzureProvider

from app.domain.entities.answer import AnswerResult, Source
from app.domain.interfaces.embedder import Embedder
from app.domain.interfaces.vector_store import VectorStoreRepository


@dataclass
class _AgentDeps:
    embedder: Embedder
    stores: list[VectorStoreRepository]
    sources: list[Source] = field(default_factory=list)


class RAGUseCase:
    def __init__(
        self,
        embedder: Embedder,
        stores: list[VectorStoreRepository],
        gpt_deployment: str,
        azure_endpoint: str,
        api_version: str,
        api_key: str,
    ) -> None:
        self._embedder = embedder
        self._stores = stores

        model = OpenAIChatModel(
            gpt_deployment,
            provider=AzureProvider(
                azure_endpoint=azure_endpoint,
                api_version=api_version,
                api_key=api_key,
            ),
        )

        self._agent: Agent[_AgentDeps, str] = Agent(
            model=model,
            deps_type=_AgentDeps,
            system_prompt=(
                "You are a helpful assistant that answers questions about KPN documents. "
                "You have separate search tools for each document source. "
                "Choose the most relevant source tool(s) based on the question before answering. "
                "If the context doesn't contain relevant information, say so honestly. "
                "Return a human readable answer."
            ),
        )

        def _make_search_tool(store: VectorStoreRepository):
            async def search(ctx: RunContext[_AgentDeps], query: str) -> str:
                query_vector = ctx.deps.embedder.embed_documents([query])[0]
                chunks = store.search(query_vector)
                ctx.deps.sources.extend(Source(source=chunk.source, page_number=chunk.page_number) for chunk in chunks)
                if not chunks:
                    return "No relevant documents found."
                return "\n\n---\n\n".join(chunk.text for chunk in chunks)

            search.__name__ = f"search_{store.collection_name}"
            search.__doc__ = (
                f"Search the {store.collection_name} collection "
                "for relevant context matching the query."
            )
            return search

        for store in self._stores:
            self._agent.tool(_make_search_tool(store))

    async def answer(self, question: str) -> AnswerResult:
        deps = _AgentDeps(embedder=self._embedder, stores=self._stores)
        result = await self._agent.run(question, deps=deps)
        return AnswerResult(answer=result.output, sources=list(set(deps.sources)))
