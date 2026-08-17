from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Absolute anchor for on-disk assets: .../backend/app
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR / ".env", BACKEND_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TRA Tax Resolution Assistant"
    # CORS origins for the Next.js frontend during local development
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    llm_provider: str = "mock"
    # OPENAI_API_KEY is the conventional name and is accepted as an alias so an
    # existing shell/.env works without being renamed.
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("llm_api_key", "openai_api_key"),
    )
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = ""
    llm_timeout_seconds: float = 30.0
    # 3 retries after the initial attempt, with exponential backoff between
    # them (0.5s, 1.0s, 2.0s). See services/retry.py for why there is no jitter.
    llm_max_retries: int = 3
    retry_base_seconds: float = 0.5
    llm_max_output_tokens: int = 700
    llm_temperature: float = 0.2

    # Embeddings. Defaults mirror the LLM block so a single OPENAI_API_KEY
    # configures both, but they are separate fields because the two services do
    # not have to live at the same provider (Anthropic, for instance, has no
    # embeddings endpoint).
    embedding_provider: str = ""  # empty -> follow llm_provider
    embedding_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("embedding_api_key", "openai_api_key"),
    )
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = ""
    embedding_timeout_seconds: float = 30.0
    embedding_batch_size: int = 64
    embedding_max_retries: int = 3
    # Document vectors are cached here so a restart neither re-embeds nor re-bills.
    embedding_cache_path: str = ""

    # Knowledge base. Empty means "use the packaged documents"; a relative value is
    # resolved against the backend directory, never against the process CWD.
    documents_dir: str = ""

    # Retrieval
    retrieval_top_k: int = 4
    # Cosine-similarity bands. Calibrated against text-embedding-3-small using
    # tests/fixtures/scope_queries.py, not guessed:
    #   observed max out-of-scope = 0.200
    #   observed min in-scope     = 0.332
    #
    # >= grounded_score  -> answer from context and cite sources
    # >= refuse_score    -> weak match: general tax knowledge, no citations
    # <  refuse_score    -> out of scope: refuse without calling the LLM
    #
    # test_retrieval.py asserts the calibration set still separates around these,
    # so editing a document or swapping models cannot move the gate silently.
    retrieval_grounded_score: float = 0.30
    retrieval_refuse_score: float = 0.25

    # Sessions
    session_ttl_seconds: int = 3600  # sliding idle window
    session_absolute_max_seconds: int = 28800  # hard cap regardless of activity
    session_store_max: int = 1000
    session_lock_timeout_seconds: float = 20.0
    max_message_chars: int = 2000

    # Exchanges replayed into the prompt as conversation history. This is a
    # direct cost lever: every turn kept here is re-sent on every subsequent
    # request, so 20 turns means the tail of a long conversation carries ~20
    # question/answer pairs of context per call.
    max_turns: int = 20

    # Hard lifetime cap on exchanges per session. Refusals count, deliberately —
    # otherwise off-topic input would be an unmetered way to keep a session
    # alive. Once reached the caller must mint a new session, which is itself
    # rate limited below.
    session_max_total_turns: int = 20

    # Session minting is unauthenticated, so this is the only thing standing
    # between an attacker and an unbounded supply of fresh model budgets.
    session_rate_limit_per_minute: int = 5
    # Only enable behind a proxy that overwrites the header. Exposed directly,
    # X-Forwarded-For is caller-controlled and trusting it disables the limit.
    trust_forwarded_for: bool = False

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def documents_path(self) -> Path:
        """
        Absolute path to the knowledge base.

        The previous CWD-relative default silently resolved to a non-existent
        directory whenever uvicorn was launched from anywhere but backend/, which
        loaded zero documents without any error.
        """
        if not self.documents_dir:
            return APP_DIR / "data" / "documents"

        configured = Path(self.documents_dir)
        if configured.is_absolute():
            return configured
        return BACKEND_DIR / configured

    @property
    def embedding_cache_file(self) -> Path:
        if self.embedding_cache_path:
            configured = Path(self.embedding_cache_path)
            return configured if configured.is_absolute() else BACKEND_DIR / configured
        return BACKEND_DIR / ".cache" / "embeddings.json"

    @property
    def resolved_embedding_provider(self) -> str:
        """Embedding provider, defaulting to whatever the LLM is configured for."""
        return (self.embedding_provider or self.llm_provider or "mock").strip().lower()

    @property
    def has_embedding_credentials(self) -> bool:
        return bool(self.embedding_api_key) and self.resolved_embedding_provider not in {
            "",
            "mock",
            "demo",
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
