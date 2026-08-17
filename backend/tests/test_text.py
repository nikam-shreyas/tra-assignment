"""T1 — text utilities."""

from __future__ import annotations

import pytest

from app.services.text import sanitize_user_text, slugify, snippet, tokenize


class TestSanitizeUserText:
    def test_strips_surrounding_whitespace(self):
        assert sanitize_user_text("  hello  ") == "hello"

    def test_empty_and_whitespace_only(self):
        assert sanitize_user_text("") == ""
        assert sanitize_user_text("   \t  ") == ""

    @pytest.mark.parametrize("control", ["\x00", "\x07", "\x1b", "\x7f"])
    def test_removes_control_characters(self, control):
        assert sanitize_user_text(f"pay{control}ment") == "payment"

    @pytest.mark.parametrize("zero_width", ["​", "‎", "⁠", "﻿"])
    def test_removes_zero_width_characters(self, zero_width):
        assert sanitize_user_text(f"pay{zero_width}ment") == "payment"

    def test_preserves_ordinary_punctuation(self):
        text = "What is an IRS payment plan? It's $1,200 — really!"
        assert sanitize_user_text(text) == text

    def test_preserves_single_newlines_but_collapses_runs(self):
        assert sanitize_user_text("a\nb") == "a\nb"
        assert sanitize_user_text("a\n\n\n\n\nb") == "a\n\nb"

    def test_collapses_horizontal_whitespace(self):
        assert sanitize_user_text("a     b\t\tc") == "a b c"

    def test_nfkc_normalises_lookalikes(self):
        # Fullwidth characters collapse to their ASCII equivalents, so a query
        # cannot dodge tokenisation by using a different unicode form.
        assert sanitize_user_text("ｐａｙｍｅｎｔ") == "payment"

    @pytest.mark.parametrize(
        "value",
        ["  hello  ", "a\x00b", "ｐａｙ​ment", "a\n\n\n\nb", ""],
    )
    def test_is_idempotent(self, value):
        once = sanitize_user_text(value)
        assert sanitize_user_text(once) == once


class TestTokenize:
    def test_lowercases_and_splits(self):
        assert tokenize("Payment PLAN") == ["payment", "plan"]

    def test_drops_stopwords(self):
        assert tokenize("what is an IRS payment plan") == ["irs", "payment", "plan"]

    def test_keeps_digits(self):
        # Form numbers are among the most discriminating terms a real tax corpus
        # would contain, so digits must survive tokenisation.
        assert tokenize("form 1040 and 433") == ["form", "1040", "433"]

    def test_single_letter_form_suffix_handling_is_asymmetric(self):
        """Documents a known limitation rather than asserting desired behaviour.

        "a" is a stopword and "f" is not, so Form 433-A silently loses its
        suffix while Form 433-F keeps it. Harmless today — the demo knowledge
        base contains no form numbers at all — but loading real IRS content
        would need a tokeniser exception for form identifiers, otherwise
        433-A and 433 collide while 433-F stays distinct.
        """
        assert tokenize("form 433-A") == ["form", "433"]
        assert tokenize("form 433-F") == ["form", "433", "f"]

    def test_empty_and_punctuation_only(self):
        assert tokenize("") == []
        assert tokenize("   ") == []
        assert tokenize("!!! ??? ---") == []

    def test_stopword_only_query_yields_nothing(self):
        assert tokenize("the and of is it") == []

    def test_acronyms_pass_through_untouched(self):
        # Synonym expansion was removed with the keyword retriever. Embeddings
        # resolve "OIC" to the Offer in Compromise document on their own.
        assert tokenize("OIC") == ["oic"]


class TestSlugify:
    def test_collapses_spaces_and_punctuation(self):
        assert slugify("Who might consider a payment plan?") == "who-might-consider-a-payment-plan"

    def test_is_stable_for_the_same_input(self):
        heading = "Offer in Compromise (OIC)"
        assert slugify(heading) == slugify(heading)

    def test_strips_leading_and_trailing_separators(self):
        assert slugify("  --Core idea--  ") == "core-idea"

    def test_falls_back_for_unsluggable_input(self):
        assert slugify("!!!") == "section"
        assert slugify("") == "section"


class TestSnippet:
    def test_returns_short_text_unchanged(self):
        assert snippet("short text", 100) == "short text"

    def test_collapses_internal_whitespace(self):
        assert snippet("a\n\n  b", 100) == "a b"

    def test_truncates_on_a_word_boundary(self):
        result = snippet("alpha beta gamma delta epsilon", 14)
        assert result.endswith("…")
        assert "delt" not in result
