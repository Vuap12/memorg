"""Model-provider interface for memorg.

memorg needs two things from a model provider: text embeddings (for the
vector index and semantic search) and chat completions (for summaries,
entity extraction and context optimisation). :class:`LLMClient` is that
interface. :class:`OpenAIClient` implements it on top of the ``openai``
SDK; any other provider (a local model, an in-house gateway, another
vendor's SDK) can be used by subclassing :class:`LLMClient`.

Every memorg component that used to take an ``openai_client`` still
accepts a raw ``AsyncOpenAI`` (or compatible) object; it is wrapped in
:class:`OpenAIClient` automatically by :func:`as_llm_client`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class LLMClient(ABC):
    """The two model operations memorg relies on.

    Implementations must be safe to call concurrently from asyncio code.
    """

    @abstractmethod
    async def embed(self, text: str, *, model: str) -> List[float]:
        """Return the embedding vector for ``text``.

        The vector length must match the ``vector_dim`` of the vector store
        memorg writes to.
        """

    @abstractmethod
    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        json_mode: bool = False,
    ) -> str:
        """Return the assistant's reply to ``messages`` as plain text.

        ``messages`` use the ``{"role": ..., "content": ...}`` shape.
        When ``json_mode`` is true the caller expects the reply to be a
        JSON object; providers without a JSON mode may ignore the flag,
        and memorg falls back gracefully if the reply does not parse.
        """


class OpenAIClient(LLMClient):
    """:class:`LLMClient` backed by an ``openai.AsyncOpenAI`` client.

    Works with anything exposing the same ``embeddings.create`` and
    ``chat.completions.create`` coroutines, including ``AsyncAzureOpenAI``
    and OpenAI-compatible servers reached through ``base_url``.
    """

    def __init__(self, client: Any = None, **client_kwargs: Any):
        if client is None:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(**client_kwargs)
        elif client_kwargs:
            raise TypeError("pass either an existing client or client keyword arguments, not both")
        self.client = client

    async def embed(self, text: str, *, model: str) -> List[float]:
        response = await self.client.embeddings.create(model=model, input=text)
        return response.data[0].embedding

    async def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        json_mode: bool = False,
    ) -> str:
        kwargs: Dict[str, Any] = {"model": model, "messages": messages}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = await self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def as_llm_client(client: Any) -> Optional[LLMClient]:
    """Return ``client`` as an :class:`LLMClient`.

    ``None`` stays ``None`` (components that can run without a model accept
    it); an :class:`LLMClient` is returned unchanged; anything else is treated
    as an OpenAI-SDK-shaped client and wrapped in :class:`OpenAIClient`.
    """
    if client is None or isinstance(client, LLMClient):
        return client
    return OpenAIClient(client)


__all__ = ["LLMClient", "OpenAIClient", "as_llm_client"]
