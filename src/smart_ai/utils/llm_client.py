"""Provider-agnostic LLM client factory for Smart-AI.

The workflow code only depends on :class:`BaseLLMClient`; concrete providers
are resolved from configuration by :func:`get_llm_client`. This keeps workflow
prompts completely decoupled from any given vendor, so new providers
(Anthropic, OpenAI, Ollama, ...) can be added later by extending the factory
without touching the workflows themselves.
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import litellm

logger = logging.getLogger(__name__)

#: Default OpenRouter API base URL.
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
#: Provider name as used in ``llm.provider``.
OPENROUTER_PROVIDER = "openrouter"
#: Sampling temperature applied when the configuration omits it.
DEFAULT_TEMPERATURE = 0.2
#: Default bound on the number of tool-calling turns before forcing an answer.
DEFAULT_MAX_TOOL_TURNS = 6


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Return ``obj``'s ``name`` for either a mapping or an object."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails."""


class BaseLLMClient(ABC):
    """Abstract interface every Smart-AI LLM provider must implement."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model answer for the given system and user prompts."""
        raise NotImplementedError

    def generate_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        max_turns: int = DEFAULT_MAX_TOOL_TURNS,
    ) -> str:
        """Return the final answer after a bounded tool-calling exchange.

        Providers implementing OpenAI-compatible tool calling override this
        method. The base implementation only signals the missing capability, so
        subclasses that implement :meth:`generate` alone keep working.

        Args:
            system_prompt: The system prompt steering the exchange.
            user_prompt: The user prompt the model must answer.
            tools: OpenAI-compatible tool declarations to expose to the model.
            tool_executor: Callback running one ``(name, arguments)`` tool call.
            max_turns: Upper bound on tool-calling turns before a forced answer.

        Raises:
            NotImplementedError: Always, in the base implementation.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support tool calling."
        )


class OpenRouterClient(BaseLLMClient):
    """OpenRouter provider backed by LiteLLM's unified completion API.

    The endpoint, credentials and generation parameters all come from
    configuration, so no vendor detail is hardcoded in the workflow code.

    Attributes:
        model: Model slug sent to OpenRouter (``vendor/model``).
        temperature: Sampling temperature applied to every request.
        api_key: The resolved OpenRouter API key.
        api_base: The resolved provider API base URL.
    """

    def __init__(
        self,
        model: str,
        temperature: float = DEFAULT_TEMPERATURE,
        api_key: str | None = None,
        *,
        api_base: str | None = None,
    ) -> None:
        """Build the client, resolving credentials and endpoint defaults.

        Args:
            model: Model slug as configured (``vendor/model``).
            temperature: Sampling temperature for every completion.
            api_key: OpenRouter API key; falls back to the
                ``OPENROUTER_API_KEY`` environment variable.
            api_base: Provider API base URL; falls back to
                ``OPENROUTER_API_BASE`` and then to
                :data:`OPENROUTER_API_BASE`.
        """
        self.model = model
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.api_base = api_base or os.environ.get(
            "OPENROUTER_API_BASE", OPENROUTER_API_BASE
        )

    def _completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Run one completion, exposing ``tools`` when provided.

        Raises:
            LLMClientError: If the provider call fails.
        """
        kwargs: dict[str, Any] = {
            "model": f"{OPENROUTER_PROVIDER}/{self.model}",
            "messages": messages,
            "temperature": self.temperature,
            "api_key": self.api_key,
            "api_base": self.api_base,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        try:
            return litellm.completion(**kwargs)
        except Exception as exc:
            raise LLMClientError(f"OpenRouter completion failed: {exc}") from exc

    @staticmethod
    def _first_message(response: Any) -> Any:
        """Return the first completion message.

        Raises:
            LLMClientError: If the response carries no completion choice.
        """
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMClientError("OpenRouter returned no completion choices.")
        return getattr(choices[0], "message", None)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the assistant message content for the two prompts."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        response = self._completion(messages)
        content = getattr(self._first_message(response), "content", None)
        if not content:
            raise LLMClientError("OpenRouter returned an empty assistant message.")

        usage = getattr(response, "usage", None)
        logger.info(
            "LLM completion succeeded (model=%s, tokens=%s).",
            getattr(response, "model", self.model),
            usage,
        )
        return content

    def generate_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        max_turns: int = DEFAULT_MAX_TOOL_TURNS,
    ) -> str:
        """Answer ``user_prompt`` after a bounded multi-turn tool-calling loop.

        Each turn runs one completion exposing ``tools``; every requested call
        is dispatched through ``tool_executor`` and its output appended as a
        ``tool`` message. Once ``max_turns`` tool turns have been consumed
        without a final answer, one tool-free completion forces a conclusion.

        Raises:
            LLMClientError: If the provider call fails or the model returns an
                empty final message.
        """
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for turn in range(1, max_turns + 1):
            response = self._completion(messages, tools=tools)
            message = self._first_message(response)
            tool_calls = getattr(message, "tool_calls", None) or []
            if not tool_calls:
                content = getattr(message, "content", None)
                if not content:
                    raise LLMClientError(
                        "OpenRouter returned an empty assistant message."
                    )
                logger.info(
                    "Tool loop finished after %d turn(s) (model=%s).",
                    turn,
                    getattr(response, "model", self.model),
                )
                return content
            messages.append(self._assistant_message(message, tool_calls))
            for call in tool_calls:
                name, arguments, call_id = self._parse_tool_call(call)
                logger.info("Tool turn %d: calling %s with %s.", turn, name, arguments)
                output = tool_executor(name, arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": output,
                    }
                )

        logger.warning(
            "Reached max_turns=%d without a final answer; forcing a tool-free "
            "completion.",
            max_turns,
        )
        response = self._completion(messages)
        content = getattr(self._first_message(response), "content", None)
        if not content:
            raise LLMClientError(
                "OpenRouter returned an empty final answer after the tool loop."
            )
        return content

    @staticmethod
    def _assistant_message(message: Any, tool_calls: list[Any]) -> dict[str, Any]:
        """Serialize an assistant message carrying ``tool_calls`` back to the API."""
        return {
            "role": "assistant",
            "content": _field(message, "content"),
            "tool_calls": [
                {
                    "id": _field(call, "id"),
                    "type": "function",
                    "function": {
                        "name": _field(_field(call, "function"), "name"),
                        "arguments": _field(_field(call, "function"), "arguments")
                        or "{}",
                    },
                }
                for call in tool_calls
            ],
        }

    @staticmethod
    def _parse_tool_call(call: Any) -> tuple[str, dict[str, Any], str]:
        """Return ``(name, arguments, call_id)`` for one tool call.

        Non-JSON or non-object arguments degrade to ``{}`` so a malformed call
        cannot abort the loop; the tool then reports a recoverable error.
        """
        function = _field(call, "function")
        name = _field(function, "name") or ""
        raw_arguments = _field(function, "arguments") or "{}"
        try:
            arguments = json.loads(raw_arguments)
        except TypeError, ValueError:
            logger.warning(
                "Tool %r returned non-JSON arguments %r; using {}.", name, raw_arguments
            )
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        call_id = _field(call, "id") or name
        return name, arguments, call_id


def get_llm_client(llm_config: dict[str, Any]) -> BaseLLMClient:
    """Return the LLM client described by ``llm_config``.

    Args:
        llm_config: The ``llm`` section of the effective configuration
            (``provider``, ``model``, ``temperature``).

    Raises:
        NotImplementedError: If the configured provider is not supported.
    """
    provider = (llm_config or {}).get("provider", OPENROUTER_PROVIDER)
    if provider == OPENROUTER_PROVIDER:
        return OpenRouterClient(
            model=llm_config["model"],
            temperature=llm_config.get("temperature", DEFAULT_TEMPERATURE),
            api_base=llm_config.get("api_base"),
        )
    raise NotImplementedError(f"Unsupported LLM provider: {provider!r}")
