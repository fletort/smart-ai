"""Unit tests for :mod:`smart_ai.utils.llm_client`."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
import respx

from smart_ai.utils.llm_client import (
    BaseLLMClient,
    LLMClientError,
    OpenRouterClient,
    get_llm_client,
)
from smart_ai.utils.repo_tools import REPO_TOOL_SCHEMAS

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


def _tool_call_response(
    name: str, arguments: dict[str, Any], call_id: str = "call_1"
) -> dict[str, Any]:
    """Return an OpenRouter completion requesting a single ``name`` call."""
    return {
        "model": "openai/gpt-4o-mini",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


def _content_response(text: str) -> dict[str, Any]:
    """Return an OpenRouter completion carrying a final assistant message."""
    return {
        "model": "openai/gpt-4o-mini",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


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


@respx.mock
def test_generate_with_tools_dispatches_calls_and_returns_answer() -> None:
    route = respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200, json=_tool_call_response("read_file", {"path": "a.py"})
            ),
            httpx.Response(
                200, json=_content_response("## Technical Specification\n\nDone")
            ),
        ]
    )
    executed: list[tuple[str, dict[str, Any]]] = []

    def executor(name: str, arguments: dict[str, Any]) -> str:
        executed.append((name, arguments))
        return "file contents"

    client = OpenRouterClient(model="openai/gpt-4o-mini", api_key="secret")

    answer = client.generate_with_tools("sys", "user", REPO_TOOL_SCHEMAS, executor)

    assert answer.startswith("## Technical Specification")
    assert executed == [("read_file", {"path": "a.py"})]
    assert route.call_count == 2
    first_body = json.loads(route.calls[0].request.content)
    assert first_body["tool_choice"] == "auto"
    assert [tool["function"]["name"] for tool in first_body["tools"]] == [
        "list_files",
        "read_file",
        "search_text",
    ]
    second_body = json.loads(route.calls[1].request.content)
    assert [message["role"] for message in second_body["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    tool_message = second_body["messages"][-1]
    assert tool_message["tool_call_id"] == "call_1"
    assert tool_message["content"] == "file contents"


@respx.mock
def test_generate_with_tools_forces_answer_after_max_turns() -> None:
    route = respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(200, json=_tool_call_response("list_files", {})),
            httpx.Response(200, json=_tool_call_response("list_files", {})),
            httpx.Response(200, json=_content_response("forced")),
        ]
    )
    client = OpenRouterClient(model="m", api_key="k")

    answer = client.generate_with_tools(
        "sys", "user", REPO_TOOL_SCHEMAS, lambda _name, _args: "ok", max_turns=2
    )

    assert answer == "forced"
    assert route.call_count == 3
    assert "tools" not in json.loads(route.calls[2].request.content)


@respx.mock
def test_generate_with_tools_tolerates_non_json_arguments() -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": "not-json",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            httpx.Response(200, json=_content_response("done")),
        ]
    )
    executed: list[dict[str, Any]] = []

    def executor(_name: str, arguments: dict[str, Any]) -> str:
        executed.append(arguments)
        return "ok"

    client = OpenRouterClient(model="m", api_key="k")

    answer = client.generate_with_tools("sys", "user", REPO_TOOL_SCHEMAS, executor)

    assert answer == "done"
    assert executed == [{}]


@respx.mock
def test_generate_with_tools_logs_each_invocation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    respx.post(CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200, json=_tool_call_response("search_text", {"query": "x"})
            ),
            httpx.Response(200, json=_content_response("done")),
        ]
    )
    client = OpenRouterClient(model="m", api_key="k")

    with caplog.at_level(logging.INFO):
        client.generate_with_tools(
            "sys", "user", REPO_TOOL_SCHEMAS, lambda _n, _a: "ok"
        )

    assert "calling search_text" in caplog.text
    assert "Tool loop finished" in caplog.text


@respx.mock
def test_generate_with_tools_raises_on_empty_final_message() -> None:
    respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": None}}]}
        )
    )
    client = OpenRouterClient(model="m", api_key="k")

    with pytest.raises(LLMClientError):
        client.generate_with_tools(
            "sys", "user", REPO_TOOL_SCHEMAS, lambda _n, _a: "ok"
        )


def test_base_client_generate_with_tools_requires_override() -> None:
    class MinimalClient(BaseLLMClient):
        """Provider implementing only the mandatory ``generate`` hook."""

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return ""

    with pytest.raises(NotImplementedError):
        MinimalClient().generate_with_tools("sys", "user", [], lambda _n, _a: "")
