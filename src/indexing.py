
import json
import logging
import shutil
from typing import Dict, List, Tuple

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

import config
from llm_client import get_embedding_model
from src.chunking import split_documents

logger = logging.getLogger(__name__)


def _documents_to_dicts(documents: List[Document]) -> List[dict]:
    """Convert LangChain Documents into JSON-friendly dictionaries."""

    return [
        {
            "page_content": doc.page_content,
            "metadata": doc.metadata
        }
        for doc in documents
    ]


def _dicts_to_documents(items: List[dict]) -> List[Document]:
    """Convert dictionaries back into LangChain Documents."""

    return [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in items
    ]


def save_doc_store(
    parents: List[Document],
    children: List[Document]
) -> None:
    """Save parent and child chunks to disk."""

    config.VECTORSTORE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    payload = {
        "parents": _documents_to_dicts(parents),
        "children": _documents_to_dicts(children)
    }

    config.DOC_STORE_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8"
    )

    logger.info(
        "Saved %d parents and %d children to %s",
        len(parents),
        len(children),
        config.DOC_STORE_PATH
    )


def load_doc_store() -> Tuple[List[Document], List[Document]]:
    """Load parent and child chunks from disk."""

    if not config.DOC_STORE_PATH.exists():
        return [], []

    payload = json.loads(
        config.DOC_STORE_PATH.read_text(encoding="utf-8")
    )

    parents = _dicts_to_documents(
        payload.get("parents", [])
    )

    children = _dicts_to_documents(
        payload.get("children", [])
    )

    return parents, children


def create_vector_store(children: List[Document]) -> VectorStore:
    """Embed child chunks and create the vector database."""

    if not children:
        raise ValueError("There are no chunks to index.")

    embeddings = get_embedding_model()

    if config.VECTOR_DB == "faiss":

        store = _faiss_class().from_documents(
            children,
            embeddings
        )

        config.FAISS_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        store.save_local(str(config.FAISS_DIR))

        return store

    if config.VECTOR_DB == "pinecone":

        config.check_pinecone_config()

        PineconeVectorStore = _pinecone_class()

        return PineconeVectorStore.from_documents(
            children,
            embeddings,
            index_name=config.PINECONE_INDEX_NAME,
            namespace=config.PINECONE_NAMESPACE
        )

    raise ValueError(
        f"Unknown VECTOR_DB '{config.VECTOR_DB}'. "
        "Please use either faiss or pinecone."
    )


def load_vector_store() -> VectorStore:
    """Load an existing vector database."""

    embeddings = get_embedding_model()

    if config.VECTOR_DB == "faiss":

        if not (config.FAISS_DIR / "index.faiss").exists():
            raise FileNotFoundError("No FAISS index found.")

        # Only load trusted, locally generated FAISS indexes.
        return _faiss_class().load_local(
            str(config.FAISS_DIR),
            embeddings,
            allow_dangerous_deserialization=True
        )

    if config.VECTOR_DB == "pinecone":

        config.check_pinecone_config()

        PineconeVectorStore = _pinecone_class()

        return PineconeVectorStore.from_existing_index(
            index_name=config.PINECONE_INDEX_NAME,
            embedding=embeddings,
            namespace=config.PINECONE_NAMESPACE
        )

    raise ValueError(
        f"Unknown VECTOR_DB '{config.VECTOR_DB}'."
    )


def _faiss_class():
    """Import FAISS only when required."""

    from langchain_community.vectorstores import FAISS

    return FAISS


def _pinecone_class():
    """Import Pinecone only when required."""

    try:
        from langchain_pinecone import PineconeVectorStore

        return PineconeVectorStore

    except ImportError as e:
        raise ImportError(
            "VECTOR_DB=pinecone requires langchain-pinecone."
        ) from e


def build_index(documents: List[Document]) -> Dict[str, int]:
    """Build the complete index from scratch."""

    if not documents:
        raise ValueError("No documents to index available.")

    # Split documents into parent and child chunks.
    parents, children = split_documents(documents)

    if not children:
        raise ValueError("No child chunks were generated.")

    logger.info(
        "Generated %d parent chunks and %d child chunks",
        len(parents),
        len(children)
    )

    # Remove the previous index.
    clear_index()

    # Create and save the vector database.
    create_vector_store(children)

    # Save parent and child chunks for retrieval.
    save_doc_store(parents, children)

    stats = {
        "documents": len(documents),
        "parents": len(parents),
        "children": len(children)
    }

    logger.info("Index built successfully: %s", stats)

    return stats


def update_index(documents: List[Document]) -> Dict[str, int]:
    """Add new documents without indexing duplicate chunks."""

    if not documents:
        raise ValueError("No documents available to update.")

    if not index_exists():
        return build_index(documents)

    existing_parents, existing_children = load_doc_store()

    if not existing_children:
        return build_index(documents)

    new_parents, new_children = split_documents(documents)

    known_chunk_ids = {
        doc.metadata["chunk_id"]
        for doc in existing_children
    }

    known_parent_ids = {
        doc.metadata["parent_id"]
        for doc in existing_parents
    }

    children_to_add = [
        doc for doc in new_children
        if doc.metadata["chunk_id"] not in known_chunk_ids
    ]

    parents_to_add = [
        doc for doc in new_parents
        if doc.metadata["parent_id"] not in known_parent_ids
    ]

    if not children_to_add:
        return {
            "added_children": 0,
            "skipped_children": len(new_children)
        }

    store = load_vector_store()

    if config.VECTOR_DB == "pinecone":

        store.add_documents(
            children_to_add,
            namespace=config.PINECONE_NAMESPACE
        )

    else:

        store.add_documents(children_to_add)

        store.save_local(str(config.FAISS_DIR))

    save_doc_store(
        existing_parents + parents_to_add,
        existing_children + children_to_add
    )

    return {
        "added_children": len(children_to_add),
        "skipped_children": (
            len(new_children) - len(children_to_add)
        )
    }


def clear_index() -> None:
    """Delete the existing index."""

    if config.VECTOR_DB == "pinecone":
        _clear_pinecone_namespace()

    if config.FAISS_DIR.exists():
        shutil.rmtree(config.FAISS_DIR)

    if config.DOC_STORE_PATH.exists():
        config.DOC_STORE_PATH.unlink()

    logger.info("Index cleared.")


def _clear_pinecone_namespace() -> None:
    """Delete vectors from the configured Pinecone namespace."""

    try:
        from pinecone import Pinecone

        pinecone = Pinecone(
            api_key=config.PINECONE_API_KEY
        )

        index = pinecone.Index(
            config.PINECONE_INDEX_NAME
        )

        index.delete(
            delete_all=True,
            namespace=config.PINECONE_NAMESPACE
        )

    except Exception as e:
        logger.warning(
            "Could not clear Pinecone namespace: %s",
            e
        )
        raise


def index_exists() -> bool:
    """Check whether an index is available."""

    if not config.DOC_STORE_PATH.exists():
        return False

    if config.VECTOR_DB == "faiss":
        return (
            (config.FAISS_DIR / "index.faiss").exists()
            and
            (config.FAISS_DIR / "index.pkl").exists()
        )

    if config.VECTOR_DB == "pinecone":
        return True

    return False


def index_summary() -> Dict[str, object]:
    """Return indexing statistics for the Streamlit sidebar."""

    parents, children = load_doc_store()

    filenames = sorted({
        doc.metadata.get("filename", "?")
        for doc in parents
    })

    return {
        "parents": len(parents),
        "children": len(children),
        "files": filenames
    }
