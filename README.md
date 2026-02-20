# KPN RAG API

A multi-agent Retrieval-Augmented Generation (RAG) system for intelligent querying over KPN documents. Built with FastAPI, Pydantic-AI, Qdrant, and Azure OpenAI.

---

<img width="1029" height="703" alt="image" src="https://github.com/user-attachments/assets/c782bd0d-b150-485b-82bd-64bcf217e6e1" />


## Architecture

The system follows **Clean Architecture** with separation between layers:

```
app/
├── api/v1/            # Transport layer — HTTP endpoints, request/response schemas
├── application/       # Use cases — RAG pipeline, ingestion, seeding
├── domain/            # Core entities and interfaces (no external deps)
└── infrastructure/    # Implementations — vector store, embedder, scraper, chunker
```

Each layer depends only inward. Infrastructure implements domain interfaces, so swapping Qdrant for Pinecone or FastEmbed for Azure Embeddings requires changing only the infrastructure layer.

### System Overview

```mermaid
graph TD
    User([User]) -->|HTTP POST /api/v1/chat| API[FastAPI Endpoint]
    User -->|Chat UI| Chainlit[Chainlit UI /ui]
    Chainlit --> API

    API --> RAG[RAGUseCase]

    subgraph Application["Application Layer"]
        RAG -->|on startup| Ingest[IngestUseCase]
        RAG --> Agent[Pydantic-AI Agent]
    end

    subgraph Infrastructure["Infrastructure Layer"]
        Ingest --> PdfChunker[PDF Chunker]
        Ingest --> Embedder[FastEmbed\nBAAI/bge-small-en-v1.5]
        Ingest --> Qdrant[(Qdrant\nVector Store)]

        Agent -->|search tool| Qdrant
        Agent -->|mine tool| Scraper[Web Scraper\nCrawl4ai]
        Scraper --> Embedder
        Agent -->|generate answer| AzureOpenAI[Azure OpenAI\nGPT-4.1]
    end

    AzureOpenAI -->|answer + sources| API
```

### Request Data Flow

```mermaid
sequenceDiagram
    participant U as User
    participant API as FastAPI
    participant Agent as Pydantic-AI Agent
    participant Qdrant as Qdrant
    participant Web as Web Scraper
    participant LLM as Azure OpenAI GPT-4.1

    U->>API: POST /chat {"question": "..."}
    API->>Agent: run(question)
    Agent->>Agent: select tools based on question

    alt document search
        Agent->>Qdrant: embed query → cosine search (top-5)
        Qdrant-->>Agent: matching chunks + metadata
    end

    alt web mining
        Agent->>Web: BFS crawl domain (max depth 2)
        Web->>Web: chunk + embed content
        Web-->>Agent: top-5 relevant chunks
    end

    Agent->>LLM: question + retrieved context
    LLM-->>Agent: answer
    Agent-->>API: answer + sources
    API-->>U: {"answer": "...", "sources": [...]}
```

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Web framework | FastAPI | Async-native, excellent DI, automatic OpenAPI docs |
| LLM orchestration | Pydantic-AI | Type-safe agent framework, structured tool calls |
| LLM provider | Azure OpenAI (GPT-4.1) | Enterprise SLA, GDPR-compliant EU regions |
| Vector database | Qdrant | High-performance, self-hostable, cosine similarity |
| Embeddings | FastEmbed (BAAI/bge-small-en-v1.5) | See note below |
| Web scraping | Crawl4ai | Async BFS crawler with depth/page-count controls |
| Chat UI | Chainlit | Zero-boilerplate chat interface, streaming support |
| Containerisation | Docker + Compose | Reproducible local and cloud deployments |

---

## Key Architectural Decisions & Trade-offs

**Multi-collection Qdrant store** — documents are split across named collections (`kpn_annual_report`, `kpn_recruitment`). Each collection maps to a dedicated search tool exposed to the agent. This prevents cross-document noise and keeps retrieval targeted, at the cost of slightly more complex tooling setup.

**Agent-driven retrieval (not static RAG)** — instead of a fixed retrieve-then-generate chain, a Pydantic-AI agent decides at runtime which tools (document search, web mining) to invoke. This handles mixed queries naturally ("what does the annual report say about growth, and is there recent news about it?") but adds LLM round-trips per call.

**Web mining as a live tool** — Crawl4ai scrapes domains on each query rather than pre-indexing them. This keeps web content always fresh but increases latency for web-mining queries (BFS crawl + embed on the fly).

**FastEmbed for embeddings** — local CPU-based inference, no API dependency or rate limits. Trade-off: lower embedding quality than large proprietary models (384-dim vs 1536-dim for `text-embedding-3-small`), but sufficient for domain-specific KPN documents.

---

## Why Local Embeddings Instead of Azure

The initial plan was to use the Azure OpenAI embedding model (e.g. `text-embedding-ada-002`) via the `llama-index-embeddings-azure-openai` integration. During development the Azure deployment hit its **TPM (tokens-per-minute) rate limit** while ingesting the KPN annual report — a large PDF that produces hundreds of chunks in a single batch. The ingestion pipeline failed mid-way through the document and retrying only reproduced the error.

Rather than spending time tuning batch sizes and retry back-off for a development deployment, the decision was made to switch to **FastEmbed with `BAAI/bge-small-en-v1.5`** — a lightweight model that runs locally inside the container with zero rate limits and no extra API cost. The `Embedder` domain interface means swapping back to Azure embeddings in production is a single infrastructure-class change; no application or domain code needs touching.

---

## Running Locally

**Prerequisites:** Docker + Docker Compose, an Azure OpenAI resource with GPT-4.1 deployed.

```bash
# 1. Clone and configure
cp .env.example .env
# Fill in API_KEY, ENDPOINT, GPT_DEPLOYMENT in .env

# 2. Start services (it takes time because of the local embedding model)
docker compose up

# 3. API            → http://localhost:8000
#    Chat UI        → http://localhost:8000/ui
#    OpenAPI docs   → http://localhost:8000/docs
```

Documents are seeded automatically on first startup from the PDFs in `app/data/`.

### Running the Web Scraper Without Docker

To use the web scraper, run the application directly on the host machine:

```bash
# 1. Install dependencies
pip install -e ".[dev]"    # or: pip install -r requirements.txt

# 2. Start Qdrant separately (still via Docker)
docker compose up qdrant -d

# 3. Copy and fill in your .env
cp .env.example .env
# Set API_KEY, ENDPOINT, GPT_DEPLOYMENT, and QDRANT_URL=http://localhost:6333

# 4. Run the app
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 5. API            → http://localhost:8000
#    Chat UI        → http://localhost:8000/ui
#    OpenAPI docs   → http://localhost:8000/docs
```

### API Usage

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What is KPN revenue in 2024?"}'
```

```json
{
  "answer": "KPN reported revenue of ...",
  "sources": [
    {"source": "KPN integrated annual report 2024", "page_number": 42}
  ]
}
```

---

## Deploying on Azure

The local Docker Compose setup maps directly onto Azure managed services — the application code needs no changes, only infrastructure configuration.

### Azure Architecture

```mermaid
graph TD
    User([User]) --> APIM[Azure API Management\nauth / rate limiting]

    subgraph Azure["Azure"]
        APIM --> ACA[Azure Container Apps\nfastapi-gen-ai-rag]
        ACA --> ACAdrant[Azure Container Apps\nQdrant]
        ACA --> AOAI[Azure OpenAI\nGPT-4.1 + Embeddings]
        ACA --> Blob[Azure Blob Storage\nPDF documents]
        ACA --> KV[Azure Key Vault\nsecrets]
        ACA --> ACR[Azure Container Registry\napp image]
    end
```

### Migration Steps

1. **Container Registry** — push the app image to **Azure Container Registry (ACR)**.

2. **Qdrant** — run the `qdrant/qdrant` container as a second **Azure Container App** in the same environment (shared VNet, private ingress). Alternatively replace Qdrant with **Azure AI Search** — only the `QdrantStore` infrastructure class needs replacing.

3. **App deployment** — deploy the FastAPI app to **Azure Container Apps** with:
   - `QDRANT_URL` pointing to the Qdrant Container App's internal URL
   - Secrets sourced from **Azure Key Vault** via managed identity

4. **Embeddings** — with a production-tier Azure OpenAI quota (or after requesting a TPM increase), switch `EMBEDDING_DEPLOYMENT` to an Azure OpenAI embedding deployment and swap `FastEmbedEmbedder` for `AzureOpenAIEmbedding` from `llama-index-embeddings-azure-openai`.

5. **Documents** — upload PDFs to **Azure Blob Storage** and update the seed paths in config to read from the mounted volume or a Blob-backed path.

6. **Gateway** — front the Container App with **Azure API Management** for auth, throttling, and usage analytics.

### Azure Services Summary

| Service | Purpose |
|---------|---------|
| Azure Container Apps (×2) | App runtime + Qdrant |
| Azure Container Registry | Image storage |
| Azure OpenAI | GPT-4.1 + embedding model |
| Azure Blob Storage | PDF document storage |
| Azure Key Vault | Secrets management |
| Azure API Management | Gateway, auth, rate limiting |

---

## Project Structure

```
.
├── app/
│   ├── api/v1/
│   │   ├── endpoints/chat.py     # POST /chat handler
│   │   ├── schemas/chat.py       # Request / response models
│   │   ├── ui.py                 # Chainlit integration
│   │   └── router.py
│   ├── application/use_cases/
│   │   ├── rag.py                # Agent + tool creation, answer generation
│   │   ├── ingest.py             # Chunk → embed → store pipeline
│   │   └── seed.py               # Startup document seeding
│   ├── domain/
│   │   ├── entities/             # Chunk, AnswerResult
│   │   └── interfaces/           # IEmbedder, IVectorStore, IScraper, IDocumentLoader
│   ├── infrastructure/
│   │   ├── embedder/fastembed_embedder.py
│   │   ├── vector_store/qdrant_store.py
│   │   ├── scraper/web_scraper.py
│   │   └── chunker/pdf_chunker.py
│   ├── core/
│   │   ├── config.py             # Pydantic-settings configuration
│   │   └── dependencies.py       # FastAPI DI wiring
│   └── data/                     # Seed PDFs
├── main.py                       # App entry point
├── Dockerfile
├── docker-compose.yaml
└── pyproject.toml
```
