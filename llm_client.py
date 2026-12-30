
from functools import lru_cache

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

import config


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    """Create or reuse the OpenRouter chat model."""

    config.check_openrouter_key()

    return ChatOpenAI(
        model=config.OPENAI_CHAT_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        timeout=120,
        max_retries=3
    )


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Create or reuse the local embedding model."""

    return HuggingFaceEmbeddings(
        model_name=config.OPENAI_EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )
