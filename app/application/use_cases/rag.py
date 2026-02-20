import re
from dataclasses import dataclass, field

import numpy as np
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.azure import AzureProvider

from app.core.config import MineDomain
from app.domain.entities.answer import AnswerResult, Source
from app.domain.entities.chunk import Chunk
from app.domain.interfaces.embedder import Embedder
from app.domain.interfaces.scraper import Scraper
from app.domain.interfaces.vector_store import VectorStoreRepository


@dataclass
class _AgentDeps:
    embedder: Embedder
    stores: list[VectorStoreRepository]
    sources: list[Source] = field(default_factory=list)


def _cosine_top_k(
    query_vec: list[float],
    chunk_vecs: list[list[float]],
    chunks: list[Chunk],
    k: int = 5,
) -> list[Chunk]:
    q = np.array(query_vec, dtype=float)
    q /= np.linalg.norm(q) + 1e-10
    scored = []
    for vec, chunk in zip(chunk_vecs, chunks):
        v = np.array(vec, dtype=float)
        v /= np.linalg.norm(v) + 1e-10
        scored.append((float(np.dot(q, v)), chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:k]]


class RAGUseCase:
    def __init__(
        self,
        embedder: Embedder,
        stores: list[VectorStoreRepository],
        scraper: Scraper,
        gpt_deployment: str,
        azure_endpoint: str,
        api_version: str,
        api_key: str,
        mine_domains: list[MineDomain] | None = None,
    ) -> None:
        self._embedder = embedder
        self._stores = stores
        self._scraper = scraper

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
                "You also have web mining tools that crawl live websites for up-to-date information. "
                "Choose the most relevant tool(s) based on the question before answering. "
                "If the context doesn't contain relevant information, say so honestly. "
                "Return a human readable answer."
            ),
        )

        def _make_search_tool(store: VectorStoreRepository):
            async def search(ctx: RunContext[_AgentDeps], query: str) -> str:
                query_vector = ctx.deps.embedder.embed_documents([query])[0]
                chunks = store.search(query_vector)
                ctx.deps.sources.extend(
                    Source(source=chunk.source, page_number=chunk.page_number)
                    for chunk in chunks
                )
                if not chunks:
                    return "No relevant documents found."
                return "\n\n---\n\n".join(chunk.text for chunk in chunks)

            search.__name__ = f"search_{store.collection_name}"
            search.__doc__ = (
                f"Search the {store.collection_name} collection "
                "for relevant context matching the query."
            )
            return search

        def _make_mine_tool(domain_config: MineDomain, scraper: Scraper):
            async def mine(ctx: RunContext[_AgentDeps], query: str) -> str:
                chunks = await scraper.scrape_and_chunk(source=domain_config.domain)
                if not chunks:
                    return "No content found on domain."
                query_vector = ctx.deps.embedder.embed_documents([query])[0]
                chunk_vectors = ctx.deps.embedder.embed_documents(
                    [c.text for c in chunks]
                )
                top_chunks = _cosine_top_k(query_vector, chunk_vectors, chunks)
                ctx.deps.sources.extend(
                    Source(source=chunk.source, page_number=chunk.page_number)
                    for chunk in top_chunks
                )
                return "\n\n---\n\n".join(chunk.text for chunk in top_chunks)

            safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", domain_config.domain)
            mine.__name__ = f"mine_{safe_name}"
            mine.__doc__ = (
                f"Mine {domain_config.domain} for live web content relevant to the query. "
                f"Crawls up to {domain_config.max_pages} pages."
            )
            return mine

        for store in self._stores:
            self._agent.tool(_make_search_tool(store))

        for domain_config in mine_domains or []:
            self._agent.tool(_make_mine_tool(domain_config, scraper))

    async def answer(self, question: str) -> AnswerResult:
        deps = _AgentDeps(embedder=self._embedder, stores=self._stores)
        result = await self._agent.run(question, deps=deps)
        return AnswerResult(answer=result.output, sources=list(set(deps.sources)))
