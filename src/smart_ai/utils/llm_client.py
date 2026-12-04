"""Provider-agnostic LLM client factory for Smart-AI.

The workflow code only depends on :class:`BaseLLMClient`; concrete providers
are resolved from configuration by :func:`get_llm_client`. This keeps workflow
prompts completely decoupled from any given vendor, so new providers
(Anthropic, OpenAI, Ollama, ...) can be added later by extending the factory
without touching the workflows themselves.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import litellm

logger = logging.getLogger(__name__)

#: Default OpenRouter API base URL.
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
#: Provider name as used in ``llm.provider``.
OPENROUTER_PROVIDER = "openrouter"
#: Sampling temperature applied when the configuration omits it.
DEFAULT_TEMPERATURE = 0.2


class LLMClientError(RuntimeError):
    """Raised when an LLM provider call fails."""


class BaseLLMClient(ABC):
    """Abstract interface every Smart-AI LLM provider must implement."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model answer for the given system and user prompts."""
        raise NotImplementedError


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

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the assistant message content for the two prompts."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            response = litellm.completion(
                model=f"{OPENROUTER_PROVIDER}/{self.model}",
                messages=messages,
                temperature=self.temperature,
                api_key=self.api_key,
                api_base=self.api_base,
            )
        except Exception as exc:
            raise LLMClientError(f"OpenRouter completion failed: {exc}") from exc

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMClientError("OpenRouter returned no completion choices.")
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if not content:
            raise LLMClientError("OpenRouter returned an empty assistant message.")

        usage = getattr(response, "usage", None)
        logger.info(
            "LLM completion succeeded (model=%s, tokens=%s).",
            getattr(response, "model", self.model),
            usage,
        )
        return content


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
