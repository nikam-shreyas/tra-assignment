"""T7 — language model providers.

Every test in this module is offline. The only way an `OpenAICompatibleLLMClient`
is constructed here is with an explicit `transport=httpx.MockTransport(...)`, so
no test can reach a real provider even though backend/.env carries a live key.
`get_llm_client` tests substitute `Settings` wholesale rather than reading the
environment, for the same reason.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.services.llm import (
    LLMConfigurationError,
    LLMError,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    get_llm_client,
)

# pytest.ini sets asyncio_mode = auto, so async tests need no marker and the
# sync tests in this module must not inherit one.

MESSAGES = [
    {"role": "system", "content": "You are a TRA assistant."},
    {"role": "user", "content": "How do I set up a payment plan?"},
]


def completion(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class RecordingTransport(httpx.MockTransport):
    """MockTransport that keeps every request and counts the calls."""

    def __init__(self, steps):
        self.requests: list[httpx.Request] = []
        self._steps = list(steps)

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            # The last step repeats, so a single entry covers "always fails".
            step = self._steps[min(len(self.requests) - 1, len(self._steps) - 1)]
            if isinstance(step, BaseException):
                raise step
            status, body = step
            # Built fresh per call: an httpx.Response cannot be replayed.
            return httpx.Response(status, json=body)

        super().__init__(handler)

    @property
    def calls(self) -> int:
        return len(self.requests)


def transport_returning(*steps) -> RecordingTransport:
    """Transport playing back `(status, body)` steps or exceptions, in order."""
    return RecordingTransport(steps)


def json_response(status: int, body: dict | None = None) -> tuple[int, dict]:
    return (status, body if body is not None else {})


def make_client(transport: httpx.MockTransport, **kwargs) -> OpenAICompatibleLLMClient:
    """Every client in this suite goes through here, so none can hit the network."""
    kwargs.setdefault("api_key", "test-key")
    kwargs.setdefault("model", "gpt-4o-mini")
    return OpenAICompatibleLLMClient(transport=transport, **kwargs)


@pytest.fixture
def no_sleep(monkeypatch):
    """Record retry backoff without actually waiting for it."""
    delays: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(seconds, *args, **kwargs):
        delays.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


class TestGenerateHappyPath:
    async def test_returns_stripped_content(self):
        transport = transport_returning(json_response(200, completion("  Answer [1].  ")))
        assert await make_client(transport).generate(MESSAGES) == "Answer [1]."

    async def test_request_is_well_formed(self):
        transport = transport_returning(json_response(200, completion("ok")))
        client = make_client(
            transport,
            api_key="sk-secret",
            model="gpt-4o-mini",
            temperature=0.7,
            max_output_tokens=123,
        )
        await client.generate(MESSAGES)

        request = transport.requests[0]
        assert request.method == "POST"
        assert str(request.url).endswith("/chat/completions")
        assert request.headers["Authorization"] == "Bearer sk-secret"

        body = json.loads(request.content)
        assert body["model"] == "gpt-4o-mini"
        assert body["messages"] == MESSAGES
        assert body["temperature"] == 0.7
        assert body["max_tokens"] == 123

    async def test_default_base_url_is_openai(self):
        transport = transport_returning(json_response(200, completion("ok")))
        await make_client(transport).generate(MESSAGES)
        assert str(transport.requests[0].url) == "https://api.openai.com/v1/chat/completions"

    @pytest.mark.parametrize(
        "base_url",
        ["https://x.test/v1", "https://x.test/v1/", "https://x.test/v1///"],
    )
    async def test_base_url_is_respected_and_slash_normalised(self, base_url):
        transport = transport_returning(json_response(200, completion("ok")))
        await make_client(transport, base_url=base_url).generate(MESSAGES)
        assert str(transport.requests[0].url) == "https://x.test/v1/chat/completions"


class TestRetries:
    async def test_500_then_200_succeeds(self, no_sleep):
        transport = transport_returning(
            json_response(500), json_response(200, completion("recovered"))
        )
        assert await make_client(transport).generate(MESSAGES) == "recovered"
        assert transport.calls == 2

    async def test_two_500s_raise(self, no_sleep):
        transport = transport_returning(json_response(500))
        client = make_client(transport, max_retries=1)
        with pytest.raises(LLMError):
            await client.generate(MESSAGES)
        assert transport.calls == client.max_retries + 1 == 2

    async def test_backoff_grows_per_attempt(self, no_sleep):
        transport = transport_returning(json_response(500))
        with pytest.raises(LLMError):
            await make_client(transport, max_retries=2).generate(MESSAGES)
        assert no_sleep == [0.5, 1.0]

    async def test_429_is_retried(self, no_sleep):
        # Rate limiting is transient, unlike the rest of the 4xx range.
        transport = transport_returning(
            json_response(429), json_response(200, completion("after backoff"))
        )
        assert await make_client(transport).generate(MESSAGES) == "after backoff"
        assert transport.calls == 2

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    async def test_client_errors_are_not_retried(self, status, no_sleep):
        # Retrying a bad key or a malformed request spends money to fail again.
        transport = transport_returning(json_response(status))
        with pytest.raises(LLMError):
            await make_client(transport, max_retries=3).generate(MESSAGES)
        assert transport.calls == 1
        assert no_sleep == []

    async def test_status_code_is_populated(self, no_sleep):
        transport = transport_returning(json_response(401))
        with pytest.raises(LLMError) as excinfo:
            await make_client(transport).generate(MESSAGES)
        assert excinfo.value.status_code == 401

    async def test_status_code_is_populated_for_server_errors(self, no_sleep):
        transport = transport_returning(json_response(503))
        with pytest.raises(LLMError) as excinfo:
            await make_client(transport).generate(MESSAGES)
        assert excinfo.value.status_code == 503


class TestTransportFailures:
    async def test_timeout_surfaces_as_llm_error(self, no_sleep):
        transport = transport_returning(httpx.TimeoutException("too slow"))
        with pytest.raises(LLMError, match="timed out"):
            await make_client(transport).generate(MESSAGES)
        assert transport.calls == 2

    async def test_connect_error_surfaces_as_llm_error(self, no_sleep):
        transport = transport_returning(httpx.ConnectError("refused"))
        with pytest.raises(LLMError, match="failed"):
            await make_client(transport).generate(MESSAGES)

    async def test_transient_connect_error_then_success(self, no_sleep):
        transport = transport_returning(
            httpx.ConnectError("refused"), json_response(200, completion("ok"))
        )
        assert await make_client(transport).generate(MESSAGES) == "ok"


class TestMalformedResponses:
    """A provider hiccup must not surface as KeyError/IndexError/TypeError."""

    @pytest.mark.parametrize(
        "body",
        [
            {},
            {"choices": []},
            {"choices": [{}]},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": ""}}]},
            {"choices": [{"message": {"content": "   \n\t "}}]},
            {"choices": None},
            {"choices": "not-a-list"},
            {"choices": [{"message": {"content": 42}}]},
        ],
    )
    async def test_bad_body_raises_llm_error(self, body, no_sleep):
        transport = transport_returning(json_response(200, body))
        with pytest.raises(LLMError):
            await make_client(transport).generate(MESSAGES)


class TestConstructionAndGuards:
    async def test_empty_message_list_raises(self):
        transport = transport_returning(json_response(200, completion("ok")))
        with pytest.raises(LLMError):
            await make_client(transport).generate([])
        assert transport.calls == 0, "an empty prompt must never reach the provider"

    def test_empty_api_key_raises_configuration_error(self):
        with pytest.raises(LLMConfigurationError):
            OpenAICompatibleLLMClient(api_key="", model="gpt-4o-mini")

    def test_negative_max_retries_is_clamped(self):
        transport = transport_returning(json_response(200, completion("ok")))
        assert make_client(transport, max_retries=-5).max_retries == 0


class TestMockLLMClient:
    async def test_emits_a_citation_for_numbered_context(self):
        # This is what lets the citation pipeline be exercised without a key.
        messages = [
            {
                "role": "system",
                "content": (
                    "Context:\n"
                    "[1] Payment Plans — Installment Agreements\n"
                    "[2] Penalties — Failure to File\n"
                ),
            },
            {"role": "user", "content": "How do I set up a payment plan?"},
        ]
        answer = await MockLLMClient().generate(messages)
        assert "[1]" in answer
        assert "Payment Plans — Installment Agreements" in answer

    async def test_no_context_returns_text_without_a_bogus_citation(self):
        messages = [
            {"role": "system", "content": "You are a TRA assistant. Be concise."},
            {"role": "user", "content": "What is the capital of France?"},
        ]
        answer = await MockLLMClient().generate(messages)
        assert answer.strip()
        assert "[1]" not in answer

    async def test_is_deterministic(self):
        client = MockLLMClient()
        first = await client.generate(MESSAGES)
        second = await client.generate(MESSAGES)
        assert first == second

    async def test_handles_missing_system_and_user_messages(self):
        assert (await MockLLMClient().generate([{"role": "user", "content": "hi"}])).strip()


class TestGetLLMClient:
    @pytest.fixture(autouse=True)
    def clear_client_cache(self):
        get_llm_client.cache_clear()
        yield
        get_llm_client.cache_clear()

    @staticmethod
    def _use(monkeypatch, **kwargs):
        monkeypatch.setattr(
            "app.services.llm.get_settings", lambda: Settings(**kwargs)
        )

    @pytest.mark.parametrize("provider", ["mock", "", "demo", "MOCK", " mock "])
    def test_mock_providers_return_the_mock_client(self, monkeypatch, provider):
        self._use(monkeypatch, llm_provider=provider, llm_api_key="")
        assert isinstance(get_llm_client(), MockLLMClient)

    @pytest.mark.parametrize(
        "provider", ["openai", "openai_compatible", "compatible", "OpenAI"]
    )
    def test_openai_with_key_returns_the_http_client(self, monkeypatch, provider):
        self._use(monkeypatch, llm_provider=provider, llm_api_key="sk-test")
        client = get_llm_client()
        assert isinstance(client, OpenAICompatibleLLMClient)
        assert client.api_key == "sk-test"

    def test_settings_are_threaded_into_the_client(self, monkeypatch):
        self._use(
            monkeypatch,
            llm_provider="openai",
            llm_api_key="sk-test",
            llm_model="gpt-4.1",
            llm_base_url="https://gateway.test/v1/",
            llm_timeout_seconds=12.5,
            llm_max_retries=3,
            llm_max_output_tokens=256,
            llm_temperature=0.9,
        )
        client = get_llm_client()
        assert client.model == "gpt-4.1"
        assert client.base_url == "https://gateway.test/v1"
        assert client.timeout_seconds == 12.5
        assert client.max_retries == 3
        assert client.max_output_tokens == 256
        assert client.temperature == 0.9

    def test_openai_without_key_raises_rather_than_faking_it(self, monkeypatch):
        # Regression: the original code silently returned MockLLMClient here,
        # serving "This is a mock LLM response" to real users.
        self._use(monkeypatch, llm_provider="openai", llm_api_key="")
        with pytest.raises(LLMConfigurationError):
            get_llm_client()

    @pytest.mark.parametrize("provider", ["anthropic", "gpt4", "ollama", "azure"])
    def test_unknown_provider_raises(self, monkeypatch, provider):
        self._use(monkeypatch, llm_provider=provider, llm_api_key="sk-test")
        with pytest.raises(LLMConfigurationError):
            get_llm_client()
