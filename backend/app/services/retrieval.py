from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings


@dataclass
class Document:
    id: str
    title: str
    category: str
    source: str
    last_updated: str
    content: str
    path: str


@dataclass
class RetrievalResult:
    document: Document
    score: float


class Retriever:
    """
    Loads local Markdown knowledge-base documents and exposes a retrieve() API.

    The starter implementation returns documents in a simple, deterministic way.
    Candidates should decide how ranking / relevance should work.
    """

    def __init__(self, documents_dir: str | Path) -> None:
        self.documents_dir = Path(documents_dir)
        self._documents: list[Document] | None = None

    def load_documents(self) -> list[Document]:
        if self._documents is not None:
            return self._documents

        documents: list[Document] = []
        if not self.documents_dir.exists():
            self._documents = documents
            return documents

        for path in sorted(self.documents_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            meta, body = _parse_front_matter(text)
            documents.append(
                Document(
                    id=meta.get("id", path.stem),
                    title=meta.get("title", path.stem.replace("_", " ").title()),
                    category=meta.get("category", "general"),
                    source=meta.get("source", "TRA demo knowledge base"),
                    last_updated=meta.get("last_updated", "unknown"),
                    content=body.strip(),
                    path=str(path),
                )
            )

        self._documents = documents
        return documents

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        """
        Return candidate documents for a query.

        TODO: Implement retrieval
        The current behavior returns the first top_k documents with a placeholder score.
        """
        documents = self.load_documents()
        # Placeholder: no relevance ranking yet.
        selected = documents[: max(top_k, 0)]
        return [RetrievalResult(document=doc, score=0.0) for doc in selected]


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Parse a simple YAML-like front matter block delimited by --- lines."""
    if not text.startswith("---"):
        return {}, text

    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text

    meta: dict[str, str] = {}
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip('"').strip("'")

    return meta, parts[2]


@lru_cache
def get_retriever() -> Retriever:
    settings = get_settings()
    return Retriever(settings.documents_dir)
