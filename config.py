
import os
from pathlib import Path
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent

load_dotenv(PROJECT_ROOT / ".env", override=True)


# Environment variable helpers
def _get_int(name: str, default: int) -> int:
    """Read an integer setting from the environment."""

    raw_value = os.getenv(name)

    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return int(raw_value)

    except ValueError:
        print(
            f"[config] '{name}={raw_value}' is not an integer. "
            f"Using default: {default}"
        )
        return default


def _get_float(name: str, default: float) -> float:
    """Read a floating-point setting from the environment."""

    raw_value = os.getenv(name)

    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return float(raw_value)

    except ValueError:
        print(
            f"[config] '{name}={raw_value}' is not a number. "
            f"Using default: {default}"
        )
        return default


# --------------------------------------------------
# Project directories
# --------------------------------------------------

DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
FAISS_DIR = VECTORSTORE_DIR / "faiss"
DOC_STORE_PATH = VECTORSTORE_DIR / "doc_store.json"


# --------------------------------------------------
# OpenRouter configuration
# --------------------------------------------------

OPENROUTER_API_KEY = os.getenv(
    "OPENROUTER_API_KEY", ""
).strip()

OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL",
    "https://openrouter.ai/api/v1"
).strip()

OPENAI_CHAT_MODEL = os.getenv(
    "OPENAI_CHAT_MODEL",
    "openrouter/free"
)

OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

LLM_TEMPERATURE = _get_float(
    "LLM_TEMPERATURE", 0.0
)


# --------------------------------------------------
# Vector database configuration
# --------------------------------------------------

VECTOR_DB = os.getenv(
    "VECTOR_DB", "faiss"
).strip().lower()

PINECONE_API_KEY = os.getenv(
    "PINECONE_API_KEY", ""
).strip()

PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME", "advanced-rag"
)

PINECONE_NAMESPACE = os.getenv(
    "PINECONE_NAMESPACE", "default"
)


# --------------------------------------------------
# Parent-child chunking
# --------------------------------------------------

PARENT_CHUNK_SIZE = _get_int(
    "PARENT_CHUNK_SIZE", 1600
)

PARENT_CHUNK_OVERLAP = _get_int(
    "PARENT_CHUNK_OVERLAP", 200
)

CHILD_CHUNK_SIZE = _get_int(
    "CHILD_CHUNK_SIZE", 400
)

CHILD_CHUNK_OVERLAP = _get_int(
    "CHILD_CHUNK_OVERLAP", 60
)


# --------------------------------------------------
# Retrieval pipeline
# --------------------------------------------------

NUM_QUERY_VARIANTS = _get_int(
    "NUM_QUERY_VARIANTS", 3
)

# Backward compatibility with existing modules
NUM_QUERY_VARIENTS = NUM_QUERY_VARIANTS

VECTOR_TOP_K = _get_int("VECTOR_TOP_K", 6)

BM25_TOP_K = _get_int("BM25_TOP_K", 6)

HYBRID_TOP_K = _get_int("HYBRID_TOP_K", 10)


# --------------------------------------------------
# Reranking configuration
# --------------------------------------------------

RERANK_TOP_K = _get_int("RERANK_TOP_K", 4)

MIN_RERANK_SCORE = _get_float(
    "MIN_RERANK_SCORE", -4.0
)

RERANKER = os.getenv(
    "RERANKER", "cross-encoder"
).strip().lower()

CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# --------------------------------------------------
# Context and conversation memory
# --------------------------------------------------

MAX_CONTEXT_CHARS = _get_int(
    "MAX_CONTEXT_CHARS", 8000
)

MEMORY_WINDOW = _get_int(
    "MEMORY_WINDOW", 4
)


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

def check_openrouter_key() -> None:
    """Validate OpenRouter credentials."""

    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY is missing. "
            "Add your API key to the .env file."
        )


def check_pinecone_config() -> None:
    """Validate Pinecone configuration."""

    if not PINECONE_API_KEY:
        raise ValueError(
            "PINECONE_API_KEY is missing."
        )

    if not PINECONE_INDEX_NAME:
        raise ValueError(
            "PINECONE_INDEX_NAME is missing."
        )


# --------------------------------------------------
# Application settings summary
# --------------------------------------------------

def describe_settings() -> dict:
    """Return configuration details for Streamlit."""

    return {
        "Chat Model": OPENAI_CHAT_MODEL,
        "Embedding Model": OPENAI_EMBEDDING_MODEL,
        "VectorDB": VECTOR_DB,
        "Parent Chunk Size": PARENT_CHUNK_SIZE,
        "Child Chunk Size": CHILD_CHUNK_SIZE,
        "Query Variants": NUM_QUERY_VARIANTS,
        "Vector Top K": VECTOR_TOP_K,
        "BM25 Top K": BM25_TOP_K,
        "Hybrid Top K": HYBRID_TOP_K,
        "Rerank Top K": RERANK_TOP_K,
        "Memory Window": MEMORY_WINDOW,
        "Temperature": LLM_TEMPERATURE,
    }
