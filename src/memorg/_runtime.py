"""Shared CLI and MCP startup. Library callers can still build MemorgSystem directly."""

import os

import openai

from .llm import LLMClient
from .main import MemorgSystem
from .model_config import DEFAULT_CHAT_MODEL, DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL
from .storage.sqlite_storage import SQLiteStorageAdapter
from .vector_store.usearch_vector_store import USearchVectorStore


class ProviderConfigError(ValueError):
    """A missing or invalid provider setting."""


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ProviderConfigError(f"Please set {name} environment variable")
    return value


def _embedding_dim() -> int:
    value = os.getenv("MEMORG_EMBEDDING_DIM")
    if value is None:
        return DEFAULT_EMBEDDING_DIM
    if not value.strip().isdecimal() or int(value) <= 0:
        raise ProviderConfigError("MEMORG_EMBEDDING_DIM must be a positive integer")
    return int(value)


def make_system(
    db_path: str, *, api_key: str | None = None, llm_client: LLMClient | None = None
) -> MemorgSystem:
    """Select a client and its model names before opening the matching vector index."""
    chat_model = DEFAULT_CHAT_MODEL
    embedding_model = DEFAULT_EMBEDDING_MODEL
    dim = DEFAULT_EMBEDDING_DIM
    if llm_client is not None:
        client = llm_client
    else:
        provider = (os.getenv("MEMORG_LLM_PROVIDER") or "openai").strip().lower()
        dim = _embedding_dim()
        if provider == "azure":
            # Azure uses a different deployment per operation. A client-wide
            # azure_deployment would pin both requests to the same deployment.
            chat_model = _required("AZURE_OPENAI_CHAT_DEPLOYMENT")
            embedding_model = _required("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
            client = openai.AsyncAzureOpenAI(
                api_key=_required("AZURE_OPENAI_API_KEY"),
                azure_endpoint=_required("AZURE_OPENAI_ENDPOINT"),
                api_version=_required("AZURE_OPENAI_API_VERSION"),
            )
        elif provider == "openai":
            chat_model = os.getenv("MEMORG_CHAT_MODEL") or DEFAULT_CHAT_MODEL
            embedding_model = os.getenv("MEMORG_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
            key = api_key or _required("OPENAI_API_KEY")
            url = os.getenv("OPENAI_BASE_URL")
            client = openai.AsyncOpenAI(api_key=key, base_url=url)
        else:
            raise ProviderConfigError("MEMORG_LLM_PROVIDER must be openai or azure")

    return MemorgSystem(
        storage=SQLiteStorageAdapter(db_path),
        vector_store=USearchVectorStore(db_path, vector_dim=dim),
        openai_client=client,
        chat_model=chat_model,
        embedding_model=embedding_model,
        embedding_dim=dim,
    )
