"""memorg.llm: the provider interface and the OpenAI implementation."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from memorg import LLMClient, MemorgSystem, OpenAIClient
from memorg.llm import as_llm_client
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import USearchVectorStore

DIM = 8


class FakeProvider(LLMClient):
    """A non-OpenAI provider: no `.embeddings` or `.chat.completions` attributes."""

    def __init__(self):
        self.embed_calls = []
        self.chat_calls = []

    async def embed(self, text, *, model):
        self.embed_calls.append((text, model))
        return [float(len(text) % 7 + 1)] + [0.5] * (DIM - 1)

    async def chat(self, messages, *, model, json_mode=False):
        self.chat_calls.append((messages, model, json_mode))
        return json.dumps([{"name": "memorg", "type": "PRODUCT"}]) if json_mode else "ok"


def _openai_shaped():
    client = AsyncMock()
    client.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])
    )
    client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))]
        )
    )
    return client


async def test_openai_client_embed_and_chat():
    raw = _openai_shaped()
    llm = OpenAIClient(raw)

    assert await llm.embed("text", model="emb") == [0.1, 0.2]
    raw.embeddings.create.assert_awaited_once_with(model="emb", input="text")

    assert await llm.chat([{"role": "user", "content": "hi"}], model="m") == "hello"
    raw.chat.completions.create.assert_awaited_once_with(
        model="m", messages=[{"role": "user", "content": "hi"}]
    )


async def test_openai_client_json_mode_sets_response_format():
    raw = _openai_shaped()
    await OpenAIClient(raw).chat([], model="m", json_mode=True)
    assert raw.chat.completions.create.await_args.kwargs["response_format"] == {
        "type": "json_object"
    }


async def test_openai_client_none_content_becomes_empty_string():
    raw = _openai_shaped()
    raw.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
    )
    assert await OpenAIClient(raw).chat([], model="m") == ""


def test_as_llm_client():
    provider = FakeProvider()
    assert as_llm_client(None) is None
    assert as_llm_client(provider) is provider
    wrapped = as_llm_client(_openai_shaped())
    assert isinstance(wrapped, OpenAIClient)


def test_openai_client_rejects_client_and_kwargs():
    with pytest.raises(TypeError):
        OpenAIClient(_openai_shaped(), api_key="x")


def _system(tmp_path, **kwargs):
    db = str(tmp_path / "m.db")
    return MemorgSystem(
        storage=SQLiteStorageAdapter(db),
        vector_store=USearchVectorStore(db, vector_dim=DIM),
        **kwargs,
    )


def test_memorg_system_requires_exactly_one_client(tmp_path):
    with pytest.raises(TypeError):
        _system(tmp_path)
    with pytest.raises(TypeError):
        _system(tmp_path, openai_client=_openai_shaped(), llm_client=FakeProvider())


async def test_memorg_system_runs_on_a_non_openai_provider(tmp_path):
    provider = FakeProvider()
    system = _system(tmp_path, llm_client=provider, embedding_model="local-emb")
    assert system.llm is provider

    session = await system.create_session("u1", {})
    conversation = await system.start_conversation(session.id)
    topic = await system.context_store.create_topic(conversation.id, "t")
    await system.add_exchange(topic.id, "What is memorg?", "A memory layer.")
    results = await system.search_context("memorg")

    assert results
    assert ("User: What is memorg?\nSystem: A memory layer.", "local-emb") in provider.embed_calls
    assert any(json_mode for _, _, json_mode in provider.chat_calls)

    item = await system.create_memory_item("a note", "document")
    assert item.embedding is not None
