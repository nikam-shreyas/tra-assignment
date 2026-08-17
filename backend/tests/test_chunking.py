"""T2 — document parsing and chunking."""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.chunking import (
    Document,
    chunk_document,
    load_document,
    parse_front_matter,
    strip_boilerplate,
)

KB_PATHS = sorted(get_settings().documents_path.glob("*.md"))


def make_document(content: str, doc_id: str = "doc", title: str = "Doc Title") -> Document:
    return Document(
        id=doc_id,
        title=title,
        category="general",
        source="test",
        last_updated="2026-01-01",
        content=content,
        path="/tmp/doc.md",
    )


class TestParseFrontMatter:
    def test_extracts_metadata_and_body(self):
        meta, body = parse_front_matter('---\nid: abc\ntitle: "A Title"\n---\n\nBody here.')
        assert meta == {"id": "abc", "title": "A Title"}
        assert body.strip() == "Body here."

    def test_no_front_matter_returns_whole_text(self):
        meta, body = parse_front_matter("Just a body.")
        assert meta == {}
        assert body == "Just a body."

    def test_unterminated_front_matter_is_not_treated_as_metadata(self):
        meta, body = parse_front_matter("---\nid: abc\nno closing delimiter")
        assert meta == {}

    def test_lines_without_a_colon_are_skipped(self):
        meta, _ = parse_front_matter("---\nid: abc\ngarbage line\n---\nbody")
        assert meta == {"id": "abc"}

    def test_body_containing_horizontal_rules_survives(self):
        # maxsplit=2 means `---` used as a Markdown rule inside the body is safe.
        meta, body = parse_front_matter("---\nid: abc\n---\nintro\n\n---\n\noutro")
        assert meta == {"id": "abc"}
        assert "outro" in body


class TestStripBoilerplate:
    def test_removes_h1(self):
        assert "# Title" not in strip_boilerplate("# Title\n\nBody text.")

    def test_removes_blockquote_disclaimer(self):
        body = "> **Disclaimer:** demo content.\n> Not advice.\n\n# Title\n\nReal text."
        result = strip_boilerplate(body)
        assert "Disclaimer" not in result
        assert "Real text." in result

    def test_leaves_body_headings_intact(self):
        assert "## Section" in strip_boilerplate("# Title\n\n## Section\n\ntext")


class TestChunkDocument:
    def test_splits_on_h2_headings(self):
        body = " ".join(f"distinctword{n}" for n in range(20))
        doc = make_document(
            f"# Title\n\n{body}\n\n"
            f"## First Section\n\n{body}\n\n"
            f"## Second Section\n\n{body}\n\n"
            f"## Third Section\n\n{body}\n"
        )
        chunks = chunk_document(doc)
        assert len(chunks) == 4  # preamble + 3 sections
        assert [c.heading for c in chunks] == [
            "Doc Title",
            "First Section",
            "Second Section",
            "Third Section",
        ]

    def test_document_without_headings_yields_one_chunk(self):
        doc = make_document("# Title\n\n" + "Body sentence with sufficient length. " * 5)
        chunks = chunk_document(doc)
        assert len(chunks) == 1
        assert chunks[0].heading == "Doc Title"

    def test_empty_document_yields_no_chunks(self):
        assert chunk_document(make_document("")) == []
        assert chunk_document(make_document("# Title\n\n> only a disclaimer\n")) == []

    def test_small_sections_are_merged_into_the_previous(self):
        doc = make_document(
            "## Big Section\n\n" + "word " * 40 + "\n\n## Tiny\n\ntoo short\n"
        )
        chunks = chunk_document(doc)
        assert len(chunks) == 1
        assert "too short" in chunks[0].text

    def test_chunk_ids_are_namespaced_by_document(self):
        chunks = chunk_document(make_document("## Core Idea\n\n" + "word " * 40, doc_id="my-doc"))
        assert chunks[0].id == "my-doc#core-idea"

    def test_duplicate_headings_get_distinct_ids(self):
        doc = make_document(
            "## Same\n\n" + "word " * 40 + "\n\n## Same\n\n" + "other " * 40
        )
        ids = [c.id for c in chunk_document(doc)]
        assert len(ids) == len(set(ids))

    def test_tokens_include_heading_terms(self):
        chunks = chunk_document(make_document("## Levy Rules\n\n" + "word " * 40))
        assert "levy" in chunks[0].tokens


class TestRealKnowledgeBase:
    def test_knowledge_base_directory_is_not_empty(self):
        assert KB_PATHS, "no Markdown documents found in the packaged knowledge base"

    @pytest.mark.parametrize("path", KB_PATHS, ids=lambda p: p.stem)
    def test_every_document_produces_chunks(self, path):
        chunks = chunk_document(load_document(path))
        assert len(chunks) >= 1

    @pytest.mark.parametrize("path", KB_PATHS, ids=lambda p: p.stem)
    def test_front_matter_supplies_a_real_id_and_title(self, path):
        doc = load_document(path)
        assert doc.id and doc.id != path.stem  # front matter uses hyphens, stem uses underscores
        assert doc.title and doc.title != path.stem

    @pytest.mark.parametrize("path", KB_PATHS, ids=lambda p: p.stem)
    def test_disclaimer_never_leaks_into_a_chunk(self, path):
        for chunk in chunk_document(load_document(path)):
            assert "Disclaimer" not in chunk.text

    @pytest.mark.parametrize("path", KB_PATHS, ids=lambda p: p.stem)
    def test_no_chunk_is_unreasonably_large(self, path):
        # Oversized chunks blow the prompt budget and dilute relevance scoring.
        for chunk in chunk_document(load_document(path)):
            assert len(chunk.text) < 4000, f"{chunk.id} is {len(chunk.text)} chars"

    def test_chunk_ids_are_unique_across_the_whole_corpus(self):
        ids = [c.id for p in KB_PATHS for c in chunk_document(load_document(p))]
        assert len(ids) == len(set(ids))
