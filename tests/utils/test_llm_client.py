"""Unit tests for :mod:`smart_ai.utils.llm_client`."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from smart_ai.utils.llm_client import (
    BaseLLMClient,
    LLMClientError,
    OpenRouterClient,
    get_llm_client,
)

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


@respx.mock
def test_generate_returns_assistant_content() -> None:
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "openai/gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )
    )

    client = OpenRouterClient(model="openai/gpt-4o-mini", api_key="secret")

    assert client.generate("sys", "user") == "Hello!"
    assert route.called
    request = route.calls[0].request
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["model"] == "openai/gpt-4o-mini"
    assert body["temperature"] == 0.2
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user"},
    ]


@respx.mock
def test_generate_wraps_provider_errors() -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
    )

    client = OpenRouterClient(model="openai/gpt-4o-mini", api_key="bad")

    with pytest.raises(LLMClientError):
        client.generate("sys", "user")


@respx.mock
def test_generate_raises_on_empty_choices() -> None:
    respx.post(CHAT_URL).mock(return_value=httpx.Response(200, json={"choices": []}))

    client = OpenRouterClient(model="m", api_key="k")

    with pytest.raises(LLMClientError):
        client.generate("sys", "user")


@respx.mock
def test_generate_raises_on_null_content() -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": None}}]},
        )
    )

    client = OpenRouterClient(model="m", api_key="k")

    with pytest.raises(LLMClientError):
        client.generate("sys", "user")


def test_api_key_defaults_to_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")

    assert OpenRouterClient(model="m").api_key == "env-key"


def test_get_llm_client_returns_openrouter_client() -> None:
    client = get_llm_client(
        {"provider": "openrouter", "model": "openai/gpt-4o-mini", "temperature": 0.5}
    )

    assert isinstance(client, OpenRouterClient)
    assert isinstance(client, BaseLLMClient)
    assert client.model == "openai/gpt-4o-mini"
    assert client.temperature == 0.5


def test_get_llm_client_defaults_to_openrouter() -> None:
    assert isinstance(get_llm_client({"model": "m"}), OpenRouterClient)


def test_get_llm_client_passes_configured_api_base() -> None:
    client = get_llm_client(
        {
            "provider": "openrouter",
            "model": "m",
            "api_base": "https://gateway.internal/v1",
        }
    )

    assert isinstance(client, OpenRouterClient)
    assert client.api_base == "https://gateway.internal/v1"


def test_get_llm_client_unknown_provider_raises() -> None:
    with pytest.raises(NotImplementedError):
        get_llm_client({"provider": "anthropic", "model": "m"})
