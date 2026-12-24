"""Tests for memorg.memory.manager.GenericMemoryManager, with the OpenAI client mocked."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import tiktoken

from memorg.memory.core import MemoryType
from memorg.memory.manager import GenericMemoryManager
from memorg.memory.store import HierarchicalMemoryStore
from memorg.storage.sqlite_storage import SQLiteStorageAdapter

_EMBEDDING = [0.5] * 8


@pytest.fixture
def openai_client():
    client = AsyncMock()
    client.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(embedding=_EMBEDDING)])
    )
    client.chat = Mock()
    client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))]
        )
    )
    return client


@pytest.fixture
def manager(tmp_path, monkeypatch, openai_client):
    # The retrieval and window components load a tiktoken encoding, which
    # downloads it on first use. These tests do not count tokens.
    monkeypatch.setattr(
        tiktoken, "encoding_for_model", lambda model: Mock(encode=lambda text: text.split())
    )
    storage = SQLiteStorageAdapter(str(tmp_path / "memorg.db"))
    store = HierarchicalMemoryStore(storage, AsyncMock(), openai_client)
    return GenericMemoryManager(store, openai_client)


async def test_create_item(manager, openai_client):
    item = await manager.create_item(
        "remember this", MemoryType.DOCUMENT, parent_id="p-1",
        metadata={"source": "test"}, tags=["a"],
    )

    openai_client.embeddings.create.assert_awaited_once_with(
        model="text-embedding-ada-002", input="remember this"
    )
    assert item.embedding == _EMBEDDING
    stored = await manager.memory_store.retrieve(item.id)
    assert stored.content == "remember this"
    assert stored.parent_id == "p-1"
    assert stored.metadata == {"source": "test"}
    assert stored.tags == ["a"]


async def test_create_item_without_embedding_when_it_fails(manager, openai_client):
    openai_client.embeddings.create.side_effect = RuntimeError("no network")
    item = await manager.create_item("text", MemoryType.TOPIC)
    assert item.embedding is None
    assert (await manager.memory_store.retrieve(item.id)).content == "text"


async def test_create_item_logs_warning_when_embedding_fails(manager, openai_client, caplog):
    openai_client.embeddings.create.side_effect = RuntimeError("bad api key")

    with caplog.at_level(logging.WARNING, logger="memorg.memory.manager"):
        item = await manager.create_item("text", MemoryType.TOPIC)

    assert item.embedding is None
    assert any(
        record.levelno == logging.WARNING and "bad api key" in record.getMessage()
        for record in caplog.records
    )


async def test_update_importance(manager):
    item = await manager.create_item("text", MemoryType.TOPIC)
    assert await manager.update_importance(item.id, 0.8)
    assert (await manager.memory_store.retrieve(item.id)).importance_score == 0.8
    assert await manager.update_importance("missing", 0.8) is False


async def test_add_and_remove_tags(manager):
    item = await manager.create_item("text", MemoryType.CUSTOM, tags=["a"])

    assert await manager.add_tags(item.id, ["a", "b", "c"])
    assert sorted((await manager.memory_store.retrieve(item.id)).tags) == ["a", "b", "c"]

    assert await manager.remove_tags(item.id, ["b", "missing"])
    assert sorted((await manager.memory_store.retrieve(item.id)).tags) == ["a", "c"]

    assert await manager.add_tags("missing", ["a"]) is False
    assert await manager.remove_tags("missing", ["a"]) is False


async def test_search_filters_by_type_and_tags(manager):
    budget_topic = await manager.create_item("budget review", MemoryType.TOPIC, tags=["work"])
    await manager.create_item("budget notes", MemoryType.CUSTOM, tags=["work"])
    await manager.create_item("budget for holidays", MemoryType.TOPIC, tags=["home"])
    await manager.create_item("holiday plans", MemoryType.TOPIC, tags=["work"])
    # The store's semantic search is not under test here.
    manager.memory_store.vector_store.search_nearest.return_value = []

    everything = await manager.search("budget")
    assert len(everything) == 3

    results = await manager.search("budget", item_types=[MemoryType.TOPIC], tags=["work"])
    assert [result.entity.id for result in results] == [budget_topic.id]
