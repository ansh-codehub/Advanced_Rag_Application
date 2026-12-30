
import logging
from typing import Dict, List

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from llm_client import get_chat_model
from src.chunking import build_parent_lookup
from src.indexing import load_doc_store, load_vector_store
from src.memory import format_history, get_recent_messages
from src.refinement import describe_source, refine_context
from src.reranking import rerank_documents
from src.retrieval import (
    build_keyword_retriever,
    generate_query_variants,
    hybrid_retrieve,
    recover_parents,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Answer generation prompt
# --------------------------------------------------

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant answering questions about internal "
            "company documents.\n\n"
            "Rules:\n"
            "- Answer ONLY using the context below.\n"
            "- If the context does not contain the answer, say so plainly "
            "instead of guessing.\n"
            "- Mention the source numbers you used, like [1] or [2].\n"
            "- Keep the answer clear and concise.\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


# --------------------------------------------------
# Load retrieval pipeline
# --------------------------------------------------

def load_pipeline() -> Dict[str, object]:
    """
    Load the vector store, BM25 retriever and parent lookup.
    """

    parents, children = load_doc_store()

    if not children:
        raise FileNotFoundError(
            "No indexed documents found. Build the vector database first."
        )

    vector_store = load_vector_store()

    keyword_retriever = build_keyword_retriever(children)

    parent_lookup = build_parent_lookup(parents)

    logger.info(
        "Pipeline loaded successfully: %d parents, %d children",
        len(parents),
        len(children),
    )

    return {
        "vector_store": vector_store,
        "keyword_retriever": keyword_retriever,
        "parent_lookup": parent_lookup,
    }


# --------------------------------------------------
# Complete Advanced RAG pipeline
# --------------------------------------------------

def answer_question(
    question: str,
    pipeline: Dict[str, object],
    memory: InMemoryChatMessageHistory,
) -> Dict[str, object]:

    if not question or not question.strip():
        raise ValueError("Please type a question first.")

    question = question.strip()

    # Step 1: Format conversation history
    history_text = format_history(memory)

    # Step 2: Generate multiple query variants
    queries = generate_query_variants(
        question,
        history_text,
    )

    # Step 3: Hybrid retrieval (semantic + BM25)
    candidate_children = hybrid_retrieve(
        queries,
        pipeline["vector_store"],
        pipeline["keyword_retriever"],
    )

    # Handle empty retrieval results
    if not candidate_children:
        return {
            "answer": (
                "I could not find anything related to that "
                "in the indexed documents."
            ),
            "sources": [],
            "debug": {
                "original_query": question,
                "generated_queries": queries,
                "retrieved": [],
                "reranked": [],
                "final_context": [],
            },
        }

    # Step 4: Recover larger parent chunks
    candidate_parents = recover_parents(
        candidate_children,
        pipeline["parent_lookup"],
    )

    # Step 5: Rerank candidate documents
    reranked = rerank_documents(
        question,
        candidate_parents,
    )

    # Step 6: Refine the retrieved context
    selected, context_text = refine_context(reranked)

    # Step 7: Generate the final answer
    if not selected or not context_text.strip():
        answer = (
            "I could not find sufficient relevant information "
            "in the indexed documents to answer your question."
        )
    else:
        answer = generate_answer(
            question,
            context_text,
            memory,
        )

    # Step 8: Generate source citations
    sources = [
        describe_source(document)
        for document in selected
    ]

    # Step 9: Return answer and debugging information
    return {
        "answer": answer,
        "sources": sources,
        "debug": {
            "original_query": question,
            "generated_queries": queries,
            "retrieved": summarise_documents(candidate_children),
            "reranked": summarise_documents(reranked),
            "final_context": summarise_documents(selected),
        },
    }


# --------------------------------------------------
# LLM answer generation
# --------------------------------------------------

def generate_answer(
    question: str,
    context_text: str,
    memory: InMemoryChatMessageHistory,
) -> str:
    """
    Generate a grounded answer using the OpenRouter chat model.
    """

    try:
        chain = (
            ANSWER_PROMPT
            | get_chat_model()
            | StrOutputParser()
        )

        return chain.invoke(
            {
                "question": question,
                "context": context_text,
                "history": get_recent_messages(memory),
            }
        )

    except Exception:
        logger.exception("Answer generation failed.")

        return (
            "Sorry, the API request failed. "
            "Please try again later."
        )


# --------------------------------------------------
# Retrieval debugging information
# --------------------------------------------------

def summarise_documents(
    documents: List[Document],
    preview_chars: int = 300,
) -> List[dict]:
    """
    Convert documents into compact debugging summaries.
    """

    summaries = []

    for document in documents:

        score = document.metadata.get("rerank_score")

        summaries.append(
            {
                "source": describe_source(document),
                "score": (
                    round(score, 3)
                    if score is not None
                    else None
                ),
                "preview": (
                    document.page_content[:preview_chars].strip()
                ),
            }
        )

    return summaries
