
import logging
import re
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def load_document(file_path: str | Path) -> List[Document]:
    """Load a single PDF, TXT or DOCX file."""

    path = Path(file_path)
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: '{extension}'."
        )

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if extension == ".pdf":
        loader = PyPDFLoader(str(path))

    elif extension == ".docx":
        loader = Docx2txtLoader(str(path))

    else:
        loader = TextLoader(str(path), encoding="utf-8")

    documents = loader.load()
    cleaned_documents = []

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

        if doc.page_content.strip():
            cleaned_documents.append(doc)

    if not cleaned_documents:
        logger.warning(
            "No readable text found in %s. Skipping it.",
            path.name
        )
        return []

    return add_metadata(cleaned_documents, path)


def load_documents_from_folder(
    folder_path: str | Path
) -> List[Document]:
    """Load all supported documents inside a folder."""

    folder = Path(folder_path)

    if not folder.is_dir():
        logger.warning(
            "Document folder does not exist or is not a directory: %s",
            folder
        )
        return []

    all_documents: List[Document] = []

    for file_path in sorted(folder.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            all_documents.extend(load_document(file_path))

        except Exception as e:
            logger.warning(
                "Could not load %s: %s",
                file_path.name,
                e
            )

    logger.info(
        "Loaded %d document pages from %s",
        len(all_documents),
        folder
    )

    return all_documents


def clean_text(text: str) -> str:
    """Clean noise from extracted document text."""

    if not text:
        return ""

    # Join hyphenated words split across lines.
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Remove repeated spaces and tabs.
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive line breaks.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def add_metadata(
    documents: List[Document],
    path: Path
) -> List[Document]:
    """Attach source information for document citations."""

    for document in documents:

        document.metadata["source"] = str(path)
        document.metadata["filename"] = path.name
        document.metadata["doc_type"] = (
            path.suffix.lower().lstrip(".")
        )

        if "page" in document.metadata:
            document.metadata["page_number"] = (
                int(document.metadata["page"]) + 1
            )

    return documents


def guess_section(text: str) -> str:
    """Identify a possible section heading in document text."""

    for raw_line in text.split("\n")[:15]:

        line = raw_line.strip()

        if not (3 < len(line) <= 70):
            continue

        if line.endswith((".", ",", ";", ":")):
            continue

        if len(line.split()) > 8:
            continue

        looks_numbered = (
            re.match(
                r"^\d+(\.\d+)*[.)]?\s+\S",
                line
            ) is not None
        )

        if line.isupper() or line.istitle() or looks_numbered:

            return re.sub(
                r"^\d+(\.\d+)*[.)]?\s+",
                "",
                line
            ).strip()

    return ""
