"""Citation mapping.

Turns the `[n]` markers a model writes into the `sources` array the API returns.

Two rules do the real work:

* **Drop uncited passages.** `sources` must describe what the answer actually
  used, not what retrieval happened to fetch. Returning all four retrieved
  chunks would make every answer look four-times better sourced than it is.
* **Renumber what survives.** If the model cites only passage 3, the reply shows
  `[3]` above a one-item list. Markers are renumbered in order of first
  appearance so `[n]` always indexes the rendered list.

What this cannot do: verify that a cited passage actually supports the sentence
it is attached to. The mapping is structural, not semantic. A model that cites
a real passage for a claim that passage does not make will pass through here
looking perfectly grounded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.services.chunking import Chunk
from app.services.text import snippet

# `(?!\()` skips Markdown links like `[1](http://…)`, where the bracketed number
# is link text rather than a citation.
_MARKER_RE = re.compile(r"\[(\d+)\](?!\()")
_ORPHANED_SPACE_RE = re.compile(r"[^\S\n]{2,}")
# `[^\S\n]` rather than `\s`: `\s` matches newlines, so a line beginning with
# any of this punctuation was being pulled onto the previous line and the
# paragraph break between them deleted.
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[^\S\n]+([.,;:!?])")


@dataclass(frozen=True)
class CitedSource:
    id: str
    doc_id: str
    title: str
    heading: str
    snippet: str

    @classmethod
    def from_chunk(cls, chunk: Chunk) -> "CitedSource":
        return cls(
            id=chunk.id,
            doc_id=chunk.doc_id,
            title=chunk.doc_title,
            heading=chunk.heading,
            snippet=snippet(chunk.text),
        )


@dataclass(frozen=True)
class CitationResult:
    answer: str
    sources: list[CitedSource]
    grounded: bool


def map_citations(answer: str, chunks: list[Chunk]) -> CitationResult:
    """
    Resolve `[n]` markers against the passages that were sent to the model.

    `chunks` must be in the same order they were numbered in the prompt —
    that ordering is the citation contract.
    """
    if not answer:
        return CitationResult(answer="", sources=[], grounded=False)

    # Context passages are numbered from 1 in the prompt; [0] is never valid.
    by_number = {index: chunk for index, chunk in enumerate(chunks, start=1)}

    cited_order: list[int] = []
    for match in _MARKER_RE.finditer(answer):
        number = int(match.group(1))
        if number in by_number and number not in cited_order:
            cited_order.append(number)

    renumbered = {old: new for new, old in enumerate(cited_order, start=1)}

    def replace(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number in renumbered:
            return f"[{renumbered[number]}]"
        # Out of range, or [0]: the model invented it. Strip the marker rather
        # than leaving a citation that points at nothing.
        return ""

    text = _MARKER_RE.sub(replace, answer)
    text = _tidy(text)

    sources = [CitedSource.from_chunk(by_number[old]) for old in cited_order]
    return CitationResult(answer=text, sources=sources, grounded=bool(sources))


def _tidy(text: str) -> str:
    """Clean up the whitespace a stripped marker leaves behind."""
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _ORPHANED_SPACE_RE.sub(" ", text)
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()
