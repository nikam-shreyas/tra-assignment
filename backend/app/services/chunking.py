"""Knowledge-base document parsing and chunking.

Documents are split on `##` headings. That boundary is not arbitrary: each
section in this corpus is a self-contained answer to one question, which makes it
both a good retrieval unit today and a sensible embedding unit later.

`Document` and `Chunk` live here rather than in retrieval.py so the retriever can
import them without a circular dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.services.text import slugify, tokenize

# A chunk smaller than this carries too little signal to rank on its own and is
# folded into the preceding section instead.
MIN_CHUNK_TOKENS = 12

_H2_RE = re.compile(r"^##\s+(?P<heading>.+?)\s*$", re.MULTILINE)
_H1_RE = re.compile(r"^#\s+.+?$\n?", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^>.*$\n?", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    category: str
    source: str
    last_updated: str
    content: str
    path: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    heading: str
    text: str
    tokens: tuple[str, ...] = field(default=())

    @property
    def heading_tokens(self) -> tuple[str, ...]:
        return tuple(tokenize(f"{self.doc_title} {self.heading}"))


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Parse the simple YAML-like front matter block delimited by `---` lines."""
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


def load_document(path: Path) -> Document:
    """Read one Markdown file into a Document."""
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    return Document(
        id=meta.get("id", path.stem.replace("_", "-")),
        title=meta.get("title", path.stem.replace("_", " ").title()),
        category=meta.get("category", "general"),
        source=meta.get("source", "TRA demo knowledge base"),
        last_updated=meta.get("last_updated", "unknown"),
        content=body.strip(),
        path=str(path),
    )


def strip_boilerplate(body: str) -> str:
    """
    Remove the H1 and the disclaimer blockquote that opens every document.

    Both are identical across the corpus. Left in, they add the same terms to
    every preamble chunk, which drags scores toward each other and makes the
    relevance floor harder to place.
    """
    without_quotes = _BLOCKQUOTE_RE.sub("", body)
    without_h1 = _H1_RE.sub("", without_quotes)
    return without_h1.strip()


def chunk_document(document: Document, min_tokens: int = MIN_CHUNK_TOKENS) -> list[Chunk]:
    """Split one document into ranked-retrieval units, one per `##` section."""
    body = strip_boilerplate(document.content)
    if not body:
        return []

    matches = list(_H2_RE.finditer(body))
    sections: list[tuple[str, str]] = []

    # Text before the first `##` (or the whole body when there are no headings)
    # becomes a section titled after the document itself.
    preamble_end = matches[0].start() if matches else len(body)
    preamble = body[:preamble_end].strip()
    if preamble:
        sections.append((document.title, preamble))

    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if text:
            sections.append((match.group("heading"), text))

    if not sections:
        return []

    merged = _merge_small_sections(sections, min_tokens)
    return _build_chunks(document, merged)


def _merge_small_sections(
    sections: list[tuple[str, str]], min_tokens: int
) -> list[tuple[str, str]]:
    """Fold sections below `min_tokens` into the previous one (or the next, if first)."""
    merged: list[tuple[str, str]] = []
    for heading, text in sections:
        if len(tokenize(text)) < min_tokens and merged:
            prev_heading, prev_text = merged[-1]
            merged[-1] = (prev_heading, f"{prev_text}\n\n## {heading}\n{text}")
        else:
            merged.append((heading, text))

    # A short leading section has no predecessor to merge into; fold it forward.
    if len(merged) > 1 and len(tokenize(merged[0][1])) < min_tokens:
        first_heading, first_text = merged.pop(0)
        next_heading, next_text = merged[0]
        merged[0] = (next_heading, f"## {first_heading}\n{first_text}\n\n{next_text}")

    return merged


def _build_chunks(document: Document, sections: list[tuple[str, str]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen_ids: set[str] = set()

    for heading, text in sections:
        base_id = f"{document.id}#{slugify(heading)}"
        chunk_id = base_id
        suffix = 2
        while chunk_id in seen_ids:  # duplicate headings within one document
            chunk_id = f"{base_id}-{suffix}"
            suffix += 1
        seen_ids.add(chunk_id)

        # Heading terms repeat once in the body token stream so a section whose
        # topic lives only in its title is still reachable.
        tokens = tuple(tokenize(f"{heading} {text}"))
        chunks.append(
            Chunk(
                id=chunk_id,
                doc_id=document.id,
                doc_title=document.title,
                heading=heading,
                text=text,
                tokens=tokens,
            )
        )

    return chunks
