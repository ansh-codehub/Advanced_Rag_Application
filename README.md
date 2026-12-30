<div align="center">

# 📚 Advanced RAG Assistant

### Intelligent document search. Context-aware answers. Transparent retrieval.

**An advanced Retrieval-Augmented Generation application powered by Python, LangChain, Streamlit, and local embeddings.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white&style=for-the-badge)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white&style=for-the-badge)](https://streamlit.io/) [![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge)](https://www.langchain.com/) [![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-4B8BBE?style=for-the-badge)](https://github.com/facebookresearch/faiss)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/) [![OpenRouter](https://img.shields.io/badge/OpenRouter-LLM-6366F1?style=for-the-badge)](https://openrouter.ai/) [![Pinecone](https://img.shields.io/badge/Pinecone-Optional-111827?style=for-the-badge)](https://www.pinecone.io/)

[Features](#features) · [Architecture](#architecture) · [Quick Start](#getting-started) · [Configuration](#configuration-reference) · [Troubleshooting](#troubleshooting)

</div>

---

> [!NOTE]
> Document ingestion, chunking, local embeddings, and FAISS indexing have been exercised locally. End-to-end answer generation still requires validation. This is a portfolio and educational project, not a production security boundary.

## Overview

Advanced RAG Assistant enables you to upload PDF, DOCX, and TXT files, index their contents, and ask conversational questions grounded in retrieved evidence. Rather than relying on a single similarity search, it combines **multi-query rewriting**, **dense semantic retrieval**, **BM25 keyword retrieval**, **reciprocal rank fusion (RRF)**, **parent-child chunk recovery**, **cross-encoder reranking**, and **context refinement** before sending selected passages to an OpenRouter-hosted LLM.

The application separates offline document indexing from query-time retrieval. The Streamlit UI provides document uploads, index management, chat history, source labels, and an optional retrieval-debug panel.

## Features

| Retrieval | Generation & application |
| :--- | :--- |
| Hybrid dense + BM25 search | OpenRouter chat completion |
| Multi-query expansion + RRF | Numbered evidence and source labels |
| Parent-child chunk recovery | Sliding-window conversation memory |
| Cross-encoder reranking | Streamlit retrieval diagnostics |
| Local MiniLM embeddings | PDF, DOCX and TXT uploads |

<details>
<summary><b>Explore all capabilities</b></summary>


- **Multi-format ingestion:** PDF (`PyPDFLoader`), DOCX (`Docx2txtLoader`), and UTF-8 TXT (`TextLoader`), with normalization and source metadata.
- **Parent-child chunking:** Shorter child chunks improve search granularity; larger parent chunks supply answer context.
- **Local embeddings:** `sentence-transformers/all-MiniLM-L6-v2` through LangChain Hugging Face integrations (384 dimensions, CPU by default).
- **Configurable vector backend:** FAISS locally by default, with optional Pinecone integration.
- **Hybrid retrieval:** Dense similarity + BM25 keyword results combined with reciprocal rank fusion.
- **Multi-query retrieval:** An OpenRouter chat model rewrites the question using recent conversation context; the original question is always retained.
- **Deduplicated parent recovery:** Child hits are mapped to larger parent passages by `parent_id`.
- **Cross-encoder reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores query/passage pairs; a simpler keyword-overlap fallback is supported.
- **Context refinement:** Configurable relevance filtering and maximum character budget.
- **Short-term conversation memory:** A configurable sliding window of recent exchanges.
- **Retrieval diagnostics:** See query variants, hybrid retrieval results, reranked passages, and final context.
- **Document management:** Build, update, and clear the vector index through Streamlit.

</details>

---

## Architecture

```mermaid
flowchart TD
    subgraph IDX["01 · Document indexing"]
        A[PDF / DOCX / TXT] --> B[Document loading and text cleanup]
        B --> C[Parent chunks]
        C --> D[Child chunks]
        D --> E[Local MiniLM embeddings]
        E --> F[(FAISS or Pinecone)]
        C --> G[(JSON document store)]
        D --> G
    end
    subgraph QA["02 · Question answering"]
        H[Question + recent chat history] --> I[LLM query variants]
        I --> J[Dense similarity search]
        I --> K[BM25 keyword search]
        F --> J
        G --> K
        J --> L[Reciprocal rank fusion]
        K --> L
        L --> M[Recover parent passages]
        G --> M
        M --> N[Cross-encoder or keyword reranking]
        N --> O[Relevance filter + context budget]
        O --> P[OpenRouter chat model]
        H --> P
        P --> Q[Answer + source labels]
    end
```

### Retrieval at a glance

| Parent chunk | Child chunk | Embedding size | Query variants |
| :---: | :---: | :---: | :---: |
| 1,600 chars | 400 chars | 384 dimensions | Up to 3 + original |

### Retrieval logic

1. **Query rewriting:** `generate_query_variants()` generates alternative search phrasings using recent conversation history. The original user query is always retained. If the LLM call fails, retrieval continues with the original query.
2. **Hybrid search:** Each query is searched against FAISS/Pinecone and BM25. The current code invokes these searches sequentially, not concurrently.
3. **Reciprocal rank fusion:** `fuse_results()` sums `1 / (60 + zero_based_rank)` across result lists and deduplicates by `chunk_id`. The top `HYBRID_TOP_K` child chunks are retained.
4. **Parent recovery:** `recover_parents()` uses `parent_id` metadata to restore longer passages and remove duplicate parent hits.
5. **Reranking:** The cross-encoder scores `(question, passage)` pairs, retaining the highest-ranked `RERANK_TOP_K` documents. If the model fails to load, a keyword-overlap scorer acts as a fallback.
6. **Context refinement:** Passages below `MIN_RERANK_SCORE` are filtered, then `MAX_CONTEXT_CHARS` limits the included content. If all passages fall below the threshold, the strongest candidate is retained.
7. **Grounded answer generation:** `ANSWER_PROMPT` instructs the OpenRouter chat model to answer only using numbered evidence blocks such as `[1]` and `[2]`.

Source labels are built from filename, PDF page number, or a heuristically detected section. The output is prompted to cite sources; citations are **not independently verified for factual support**.

## Technology stack

| Layer | Technologies |
| --- | --- |
| User interface | Streamlit |
| RAG and document abstractions | LangChain, LangChain Core, LangChain Community |
| Chat model | OpenRouter through `ChatOpenAI` and its OpenAI-compatible API |
| Embeddings | `langchain-huggingface`, `sentence-transformers` |
| Vector database | FAISS (`faiss-cpu`), optional Pinecone |
| Keyword search | `BM25Retriever`, `rank-bm25` |
| Reranking | Sentence Transformers CrossEncoder or keyword fallback |
| Document loaders | `pypdf`, `docx2txt` |
| Session memory | LangChain `InMemoryChatMessageHistory` |
| Persistence | Local FAISS index and JSON parent/child document store |

## Repository structure

```text
Advanced_Rag_Application/
├── app.py                           # Streamlit application
├── config.py                        # Environment configuration and paths
├── llm_client.py                    # OpenRouter chat and local embeddings
├── requirements.txt                 # Python dependencies
├── .env.example                     # Configuration template
├── scripts/
│   ├── build_index.py               # CLI index builder (see known issues)
│   └── generate_sample_documents.py # Generate fictional PDF/DOCX examples
├── src/
│   ├── __init__.py
│   ├── ingestion.py                 # Load, clean, annotate documents
│   ├── chunking.py                  # Parent-child splitting and identifiers
│   ├── indexing.py                  # FAISS/Pinecone and JSON persistence
│   ├── retrieval.py                 # Multi-query, dense/BM25 search, RRF
│   ├── reranking.py                 # Cross-encoder and fallback reranking
│   ├── refinement.py                # Relevance, context budget, citations
│   ├── memory.py                    # Session conversation history
│   └── rag_pipeline.py              # Complete answer pipeline
└── data/documents/                  # Input files; ignored by Git
```

The generated `vectorstore/` directory is also Git-ignored. It holds the FAISS index and `doc_store.json`. Do not commit it, especially when indexing private content.

## Getting started

### Prerequisites

- Python 3.12 is the environment used during development; use a compatible Python 3 installation.
- An [OpenRouter](https://openrouter.ai/) API key for query rewriting and chat answers.
- Internet access for the initial Hugging Face model download and ongoing OpenRouter requests.
- Sufficient disk space and RAM for the downloaded embedding and reranker models.
- No Pinecone account is required for the default FAISS backend.

### 1. Clone and install

```bash
git clone https://github.com/ansh-codehub/Advanced_Rag_Application.git
cd Advanced_Rag_Application
python3 -m venv .venv
source .venv/bin/activate                 # Linux/macOS
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env`, supplying your own credentials:

```dotenv
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENAI_CHAT_MODEL=openrouter/free
OPENAI_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB=faiss
```

`openrouter/free` is an OpenRouter model router. Availability, limits, and supported parameters depend on its current underlying providers. Choose a specific supported model if necessary.

Despite the legacy variable name `OPENAI_EMBEDDING_MODEL`, the value above selects a **local Hugging Face embedding model**, not the OpenAI embedding API.

> [!CAUTION]
> Never commit API keys or `.env`. A `.gitignore` entry is provided, but rotate any credentials that have already been exposed.

### 3. Add or generate documents

Place supported `.pdf`, `.docx`, and `.txt` files inside `data/documents/`. The loader scans that folder **non-recursively**.

For a demo, generate sample documents:

```bash
python scripts/generate_sample_documents.py
```

This produces a fictional TechNova employee handbook (PDF), NovaCloud product guide (PDF), and security policy (DOCX). These are **sample materials, not real company policies**.

Alternatively, use Streamlit's upload widget and click **Save uploaded files**.

### 4. Start the application

```bash
streamlit run app.py
```

Open **http://localhost:8501**, select **FAISS**, and click **Build Vector DB**. When indexing completes, ask a question. Turn on **Show Retrieval Details** in the sidebar to see the retrieval pipeline in action.

Example questions for the fictional TechNova files:

- What does the security policy say about multi-factor authentication?
- How many days of paid annual leave do employees receive?
- What are the NovaCloud pricing tiers?
- How quickly should employees report a security incident?

### 5. Optional checks

```bash
python -m compileall -q src app.py config.py llm_client.py
python -c "from llm_client import get_embedding_model; print('Dimensions:', len(get_embedding_model().embed_query('Hello world')))"
python -c "from src.rag_pipeline import load_pipeline; print('Pipeline keys:', list(load_pipeline().keys()))"
```

The MiniLM model returns **384-dimensional** embeddings. Pipeline loading requires an existing vector index and should expose `vector_store`, `keyword_retriever`, and `parent_lookup`.

## Configuration reference

<details>
<summary><b>View all environment variables</b></summary>

| Environment variable | Default/example | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | empty | Authentication for chat model |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Chat API endpoint |
| `OPENAI_CHAT_MODEL` | `openrouter/free` | Chat model ID |
| `OPENAI_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model ID |
| `VECTOR_DB` | `faiss` | `faiss` or `pinecone` |
| `PINECONE_API_KEY` | empty | Needed only for Pinecone |
| `PINECONE_INDEX_NAME` | `advanced-rag` | Pinecone index name |
| `PINECONE_NAMESPACE` | `default` | Pinecone namespace |
| `PARENT_CHUNK_SIZE` / `PARENT_CHUNK_OVERLAP` | `1600` / `200` | Parent splitting, characters |
| `CHILD_CHUNK_SIZE` / `CHILD_CHUNK_OVERLAP` | `400` / `60` | Child splitting, characters |
| `NUM_QUERY_VARIANTS` | `3` | Alternative queries; original also kept |
| `VECTOR_TOP_K` / `BM25_TOP_K` | `6` / `6` | Results per query and search strategy |
| `HYBRID_TOP_K` | `10` | Fused child-result limit |
| `RERANK_TOP_K` | `4` | Reranked parent-result limit |
| `RERANKER` | `cross-encoder` | Set to `simple` for keyword reranking |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `MIN_RERANK_SCORE` | `-4.0` | Relevance cutoff |
| `MAX_CONTEXT_CHARS` | `8000` | Context character budget (passage text) |
| `MEMORY_WINDOW` | `4` | Recent chat exchanges included |
| `LLM_TEMPERATURE` | `0.0` | Optional chat temperature |

</details>

### FAISS vs. Pinecone

FAISS is local and works without a managed vector database. To use Pinecone, supply its credentials and **provision a matching index**. The MiniLM embedding model produces **384-dimensional** vectors, so the Pinecone index must be configured for that dimension. Changing embedding models requires rebuilding indexes; do not mix vector dimensions.

> [!WARNING]
> **Build Vector DB** clears the previous selected index before rebuilding. **Clear / Rebuild** removes index data. With Pinecone selected, these operations can delete data in the configured namespace; use a dedicated development namespace.

## Known limitations

<details>
<summary><b>Implementation notes, security considerations and known issues</b></summary>


1. **CLI index script needs two fixes.** In `scripts/build_index.py`, `load_documents_from_folders` should be `load_documents_from_folder` (singular), and `stats['childern']` should be `stats['children']`. Use the **Streamlit Build Vector DB** button until the script is corrected.
2. **No committed automated tests.** `pytest` is installed through `requirements.txt`, but there is no `tests/` directory in the reviewed repository. End-to-end chat and backend-switching behavior still need automated validation.
3. **Citation reliability is prompt-based.** The prompt asks the model to use `[1]`, `[2]`, etc. The app does not verify sentence-level attribution.
4. **Source metadata is heuristic.** PDF page labels originate from loader metadata; inferred DOCX/TXT sections may be incomplete.
5. **Conversation memory is session-local.** History is not persisted across application restarts.
6. **Embedding models download on first use.** Hub warnings about unauthenticated public downloads do not necessarily indicate an error.
7. **FAISS deserialization is trusted-local-only.** The code uses `allow_dangerous_deserialization=True` when loading FAISS. Never load index files received from untrusted sources.
8. **Confidentiality consideration.** Default embeddings run locally, but the selected answer context is transmitted to OpenRouter for chat completion. Review provider data policies before ingesting sensitive documents.
9. **Upload handling is not hardened for untrusted public deployment.** The UI writes files using the supplied upload filename. Add filename sanitization, user authentication, quotas, and isolation before public deployment.
10. **No production-grade retrieval evaluation yet.** No benchmark scores (recall, precision, MRR, groundedness, latency) are reported in this repository.

</details>

---

## Troubleshooting

| Symptom | Suggested action |
| --- | --- |
| `No index yet` | Add documents and click **Build Vector DB** |
| Hugging Face invalid repository ID | Use `sentence-transformers/all-MiniLM-L6-v2`; do not pass an OpenRouter `:free` ID to local embeddings |
| OpenRouter 401 | Check the key and `OPENROUTER_BASE_URL` |
| OpenRouter 400/504 | Check model availability or provider health; keep embeddings local |
| FAISS cannot load index | Check `vectorstore/faiss/` and `vectorstore/doc_store.json`, then rebuild if needed |
| Pinecone dimension mismatch | Provision the index with 384 dimensions for MiniLM |
| First chat query is slow | The cross-encoder or embedding model may be downloading/initializing |

<details>
<summary><b>Module responsibilities</b></summary>


| Module | Role |
| --- | --- |
| `src/ingestion.py` | Load, normalize, and annotate documents |
| `src/chunking.py` | Build parent/child chunks and lookup IDs |
| `src/indexing.py` | Build, update, delete, and load index + document store |
| `src/retrieval.py` | Query expansion, BM25, vector similarity, RRF, parent recovery |
| `src/reranking.py` | Cross-encoder scoring and keyword fallback |
| `src/refinement.py` | Relevance filtering, context-budget enforcement, source formatting |
| `src/memory.py` | Sliding-window conversation memory |
| `src/rag_pipeline.py` | Coordinate the full question-answer pipeline |
| `app.py` | UI, uploads, chat transcript, diagnostics |

</details>

## Roadmap

- [ ] Unit and integration tests, CI lint and security checks
- [ ] Retrieval-quality evaluation and citation verification
- [ ] Robust document deletion and persistent conversation storage
- [ ] Concurrent retriever calls
- [ ] Authenticated deployment

---

## Maintainer

Developed by **[ansh-codehub](https://github.com/ansh-codehub)**. See the [repository](https://github.com/ansh-codehub/Advanced_Rag_Application) to follow development or report issues.

<div align="center">

**Built with Python · Designed to explore advanced RAG techniques**

[Back to top](#-advanced-rag-assistant)

</div>
