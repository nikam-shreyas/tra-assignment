"""T0 — configuration and on-disk asset resolution.

The original `documents_dir = "app/data/documents"` was resolved against the
process working directory, so launching uvicorn from anywhere but `backend/`
pointed the retriever at a directory that did not exist. `load_documents()`
returned an empty list for a missing directory without raising, so the app
started cleanly and answered every question with no sources.
"""

from __future__ import annotations

from pathlib import Path

from app.config import Settings, get_settings


class TestDocumentsPath:
    def test_resolves_to_an_existing_directory(self):
        assert get_settings().documents_path.is_dir()

    def test_contains_the_packaged_markdown_files(self):
        assert list(get_settings().documents_path.glob("*.md"))

    def test_is_independent_of_the_working_directory(self, monkeypatch, tmp_path):
        """The regression test for the inherited bug."""
        baseline = Settings().documents_path
        monkeypatch.chdir(tmp_path)
        assert Settings().documents_path == baseline
        assert Settings().documents_path.is_dir()

    def test_absolute_override_is_used_verbatim(self, tmp_path):
        settings = Settings(documents_dir=str(tmp_path))
        assert settings.documents_path == tmp_path

    def test_relative_override_resolves_against_the_backend_directory(self):
        settings = Settings(documents_dir="app/data/documents")
        assert settings.documents_path.is_dir()
        assert settings.documents_path.is_absolute()


class TestCorsOrigins:
    def test_splits_and_strips(self):
        settings = Settings(cors_origins="http://a.test , http://b.test")
        assert settings.cors_origin_list == ["http://a.test", "http://b.test"]

    def test_ignores_empty_entries(self):
        assert Settings(cors_origins="http://a.test,,").cors_origin_list == ["http://a.test"]

    def test_empty_string_yields_no_origins(self):
        assert Settings(cors_origins="").cors_origin_list == []


class TestDefaults:
    def test_defaults_to_mock_with_no_env_file_or_variables(self, monkeypatch):
        """A clean checkout must not reach a paid provider by accident.

        `Settings()` normally reads backend/.env, so this isolates the declared
        defaults from whatever the developer has configured locally.
        """
        for name in ("LLM_PROVIDER", "LLM_API_KEY", "OPENAI_API_KEY", "EMBEDDING_API_KEY"):
            monkeypatch.delenv(name, raising=False)

        settings = Settings(_env_file=None)
        assert settings.llm_provider == "mock"
        assert settings.llm_api_key == ""
        assert settings.has_embedding_credentials is False

    def test_relevance_thresholds_are_ordered(self):
        settings = Settings()
        assert 0 < settings.retrieval_refuse_score < settings.retrieval_grounded_score <= 1.0

    def test_session_windows_are_sane(self):
        settings = Settings()
        assert settings.session_ttl_seconds <= settings.session_absolute_max_seconds
        assert settings.max_turns >= 1
        assert settings.max_message_chars > 0

    def test_settings_are_cached(self):
        assert get_settings() is get_settings()
