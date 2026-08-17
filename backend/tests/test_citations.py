"""T8 — mapping `[n]` markers onto the sources array."""

from __future__ import annotations

import pytest

from app.services.chunking import Chunk
from app.services.citations import CitedSource, map_citations


def make_chunk(n: int) -> Chunk:
    """A recognisable chunk whose every field encodes its position."""
    return Chunk(
        id=f"doc-{n}#section-{n}",
        doc_id=f"doc-{n}",
        doc_title=f"Document {n}",
        heading=f"Heading {n}",
        text=f"Body text for passage number {n}, long enough to snippet.",
        tokens=(f"body{n}", f"passage{n}"),
    )


@pytest.fixture
def chunks() -> list[Chunk]:
    """Four passages, numbered 1-4 in the prompt."""
    return [make_chunk(n) for n in range(1, 5)]


class TestBasicResolution:
    def test_single_marker_yields_one_source(self, chunks):
        result = map_citations("Interest keeps accruing [1].", chunks)
        assert result.grounded is True
        assert len(result.sources) == 1
        assert result.sources[0].id == chunks[0].id
        assert "[1]" in result.answer

    def test_two_markers_yield_two_sources_in_citation_order(self, chunks):
        result = map_citations("First claim [1]. Second claim [2].", chunks)
        assert [s.id for s in result.sources] == [chunks[0].id, chunks[1].id]
        assert result.answer == "First claim [1]. Second claim [2]."

    def test_source_carries_chunk_metadata_and_a_snippet(self, chunks):
        result = map_citations("Claim [2].", chunks)
        source = result.sources[0]
        assert isinstance(source, CitedSource)
        assert source.id == "doc-2#section-2"
        assert source.doc_id == "doc-2"
        assert source.title == "Document 2"  # from doc_title, not the chunk heading
        assert source.heading == "Heading 2"
        assert source.snippet
        assert "passage number 2" in source.snippet


class TestUncitedPassagesAreDropped:
    def test_only_the_cited_passage_is_returned(self, chunks):
        # sources must describe what the answer used, not what retrieval fetched.
        result = map_citations("Only this one matters [2].", chunks)
        assert len(result.sources) == 1
        assert result.sources[0].id == chunks[1].id

    def test_unused_chunks_never_appear(self, chunks):
        result = map_citations("Claim [1].", chunks)
        returned = {s.id for s in result.sources}
        assert returned == {chunks[0].id}
        assert not returned & {c.id for c in chunks[1:]}


class TestRenumbering:
    def test_lone_third_citation_becomes_one(self, chunks):
        # The bug this prevents: rendering `[3]` above a one-item source list.
        result = map_citations("Supported by the third passage [3].", chunks)
        assert result.answer == "Supported by the third passage [1]."
        assert "[3]" not in result.answer
        assert len(result.sources) == 1
        assert result.sources[0].id == chunks[2].id  # identity, not just count

    def test_renumbers_in_order_of_first_appearance(self, chunks):
        result = map_citations("Later passage [4] then earlier [2].", chunks)
        assert result.answer == "Later passage [1] then earlier [2]."
        assert [s.id for s in result.sources] == [chunks[3].id, chunks[1].id]

    def test_repeated_citation_yields_one_source_but_keeps_both_markers(self, chunks):
        result = map_citations("Claim [3]. Related claim [3].", chunks)
        assert result.answer == "Claim [1]. Related claim [1]."
        assert len(result.sources) == 1
        assert result.sources[0].id == chunks[2].id

    @pytest.mark.parametrize(
        ("answer", "expected_text", "expected_indices"),
        [
            ("a [1] b [2] c [3]", "a [1] b [2] c [3]", [0, 1, 2]),
            ("a [2] b [4]", "a [1] b [2]", [1, 3]),
            ("a [4] b [3] c [2] d [1]", "a [1] b [2] c [3] d [4]", [3, 2, 1, 0]),
            ("a [2] b [1] c [2]", "a [1] b [2] c [1]", [1, 0]),
        ],
    )
    def test_markers_always_index_the_rendered_list(
        self, chunks, answer, expected_text, expected_indices
    ):
        result = map_citations(answer, chunks)
        assert result.answer == expected_text
        assert [s.id for s in result.sources] == [chunks[i].id for i in expected_indices]


class TestInvalidMarkers:
    def test_out_of_range_marker_is_stripped_without_error(self, chunks):
        result = map_citations("Claim [9].", chunks)
        assert "[9]" not in result.answer
        assert result.sources == []

    def test_zero_is_not_a_valid_citation(self, chunks):
        # Passages are numbered from 1 in the prompt, so [0] indexes nothing.
        result = map_citations("Claim [0].", chunks)
        assert "[0]" not in result.answer
        assert result.sources == []

    @pytest.mark.parametrize("marker", ["[0]", "[5]", "[9]", "[42]", "[100]"])
    def test_invalid_markers_alone_leave_the_answer_ungrounded(self, chunks, marker):
        result = map_citations(f"An unsupported claim {marker}.", chunks)
        assert result.grounded is False
        assert result.sources == []

    def test_valid_marker_survives_alongside_an_invalid_one(self, chunks):
        result = map_citations("Real claim [1]. Invented claim [9].", chunks)
        assert result.grounded is True
        assert [s.id for s in result.sources] == [chunks[0].id]
        assert "[9]" not in result.answer
        assert "[1]" in result.answer

    def test_invalid_marker_does_not_shift_renumbering(self, chunks):
        result = map_citations("a [9] b [3] c [0] d [2]", chunks)
        assert result.answer == "a b [1] c d [2]"
        assert [s.id for s in result.sources] == [chunks[2].id, chunks[1].id]


class TestGroundedFlag:
    def test_answer_without_markers_is_not_grounded(self, chunks):
        answer = "I could not find this in the knowledge base."
        result = map_citations(answer, chunks)
        assert result.grounded is False
        assert result.sources == []
        assert result.answer == answer

    def test_empty_answer(self, chunks):
        result = map_citations("", chunks)
        assert result.answer == ""
        assert result.sources == []
        assert result.grounded is False

    def test_marker_with_no_chunks_at_all(self):
        result = map_citations("Claim [1].", [])
        assert result.grounded is False
        assert result.sources == []
        assert "[1]" not in result.answer

    def test_grounded_is_true_exactly_when_sources_exist(self, chunks):
        assert map_citations("x [1]", chunks).grounded is True
        assert map_citations("x [9]", chunks).grounded is False


class TestFalsePositiveAvoidance:
    def test_markdown_link_is_not_a_citation(self, chunks):
        # `(?!\()` — the bracketed number is link text, not a marker.
        answer = "See [1](https://example.test) for details."
        result = map_citations(answer, chunks)
        assert result.sources == []
        assert result.grounded is False
        assert "[1](https://example.test)" in result.answer

    @pytest.mark.parametrize("bracketed", ["[note]", "[a1]", "[1a]", "[]", "[TODO]"])
    def test_non_numeric_brackets_are_untouched(self, chunks, bracketed):
        answer = f"A sentence with {bracketed} inside."
        result = map_citations(answer, chunks)
        assert result.answer == answer
        assert result.sources == []

    def test_link_and_real_citation_coexist(self, chunks):
        result = map_citations("See [2](https://example.test) and also [2].", chunks)
        assert [s.id for s in result.sources] == [chunks[1].id]
        assert result.answer == "See [2](https://example.test) and also [1]."


class TestWhitespaceTidying:
    def test_no_double_space_left_by_a_stripped_marker(self, chunks):
        result = map_citations("Some claim [9] ends here.", chunks)
        assert "  " not in result.answer
        assert result.answer == "Some claim ends here."

    def test_no_space_before_punctuation_after_stripping(self, chunks):
        result = map_citations("Some claim [9].", chunks)
        assert result.answer == "Some claim."

    @pytest.mark.parametrize("punct", [".", ",", ";", ":", "!", "?"])
    def test_space_before_punctuation_is_removed(self, chunks, punct):
        result = map_citations(f"Some claim [9]{punct} more", chunks)
        assert f" {punct}" not in result.answer

    def test_paragraph_breaks_survive(self, chunks):
        answer = "First paragraph, supported [1].\n\nSecond paragraph, supported [2]."
        result = map_citations(answer, chunks)
        assert result.answer == answer
        assert "\n\n" in result.answer

    def test_paragraph_break_survives_a_stripped_marker(self, chunks):
        answer = "First paragraph [9].\n\nSecond paragraph [1]."
        result = map_citations(answer, chunks)
        assert result.answer == "First paragraph.\n\nSecond paragraph [1]."

    def test_bulleted_list_keeps_its_line_structure(self, chunks):
        answer = "Options:\n\n- First option [1]\n- Second option [2]\n"
        result = map_citations(answer, chunks)
        assert result.answer == "Options:\n\n- First option [1]\n- Second option [2]"

    def test_paragraph_break_before_punctuation_is_not_collapsed(self, chunks):
        # KNOWN DEFECT (real bug in citations.py, not a test artefact):
        # _SPACE_BEFORE_PUNCT_RE is r"\s+([.,;:!?])" and `\s` matches newlines,
        # so any paragraph or list line that *begins* with one of that
        # punctuation set is yanked up onto the end of the previous line and
        # the blank line between paragraphs is destroyed. The tidy step should
        # only ever eat horizontal whitespace (as _ORPHANED_SPACE_RE correctly
        # does with `[^\S\n]`).
        answer = "A first paragraph [1]\n\n...and a continuation [2]"
        result = map_citations(answer, chunks)
        assert result.answer == "A first paragraph [1]\n\n...and a continuation [2]"
