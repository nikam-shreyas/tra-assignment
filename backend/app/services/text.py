"""Shared text helpers: sanitisation, tokenisation, slugs.

Kept in one module so the retriever and the API layer tokenise identically — a
query scored with different rules than the index is a silent relevance bug.
"""

from __future__ import annotations

import re
import unicodedata

# Deliberately small. An aggressive stopword list would strip terms that carry
# meaning in this domain ("can I", "not collectible", "offer in compromise").
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does",
        "for", "from", "had", "has", "have", "how", "i", "if", "in", "is", "it",
        "its", "me", "my", "of", "on", "or", "que", "so", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "to", "was", "were",
        "what", "when", "where", "which", "who", "will", "with", "you", "your",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")

# Everything in the C0/C1 control ranges except tab, newline and carriage return,
# plus the zero-width characters that survive naive whitespace stripping.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_ZERO_WIDTH_RE = re.compile(
    r"[​-‏  ‪-‮⁠-⁤﻿]"
)
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_VERTICAL_WS_RE = re.compile(r"\n{3,}")


def sanitize_user_text(value: str) -> str:
    """
    Normalise untrusted input before it reaches storage, scoring, or a prompt.

    Removes control characters and zero-width padding, NFKC-normalises so
    look-alike unicode collapses to its ASCII form, and squeezes runs of
    whitespace. Newlines survive (users paste multi-line questions), but runs of
    three or more collapse to two.
    """
    if not value:
        return ""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = _CONTROL_RE.sub("", normalized)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    normalized = _VERTICAL_WS_RE.sub("\n\n", normalized)
    return normalized.strip()


def tokenize(text: str) -> list[str]:
    """
    Lowercase alphanumeric tokens with stopwords removed.

    Retrieval is embedding-based, so this is no longer a scoring function. It
    survives as the "does this query carry any signal at all?" test used to
    reject empty and stopword-only input before it reaches the vector search,
    and as the feature extractor for the offline test embedder.
    """
    if not text:
        return []

    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def slugify(value: str) -> str:
    """Stable, URL-safe fragment used to build chunk ids."""
    slug = _SLUG_STRIP_RE.sub("-", unicodedata.normalize("NFKC", value).lower()).strip("-")
    return slug or "section"


def snippet(text: str, limit: int = 180) -> str:
    """First `limit` characters of a chunk, cut on a word boundary."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit].rsplit(" ", 1)[0]
    return f"{cut}…"
